"""The steps from raw data to a checked adata file, one after the other and without a window. New in Python.

:func:`next_step` says what comes next for an experiment. It reads this from the adata file and its history, never from a
list of its own, so steps that a person does in the window count as well, and a change makes the steps after it due again:

1. ``register``: all raw files are there (:func:`raw_problem`). It starts at once if the program that copied them has said so
   (:func:`note_copied`), else when they have not changed for a while.
2. ``judge``: is the registration good? The answer is stored in the adata file. If not, a better two-photon registration is
   calculated. It replaces one that was made here if it holds up. Else it is kept beside the adata file (:func:`suggested`), so
   that a person can compare the two.
3. ``activity``: a person has saved ROIs.
4. ``check``: the adata file against the raw data.

Between them a person is needed for the ROIs, and where the program finds something wrong (:func:`to_check`). Nothing that a
person has saved is replaced, an adata file that calliopy has not made itself is left alone, and a registration that a person has
made changes only when a person saves another one.

:func:`run_chain` does one round over a list of experiments. It keeps a small file for each of them in the folder
:data:`FOLDER` of the adata root. Several computers can do this at the same time.
"""

from __future__ import annotations

import contextlib
import datetime
import json
import logging
import os
import re
import socket
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from ..explog import exp_log_rows
from ..io import Adata, MatStruct, load_mat, read_history, recording, save_mat, write_adata
from ..projmeta._struct import as_cell_list
from ..protect import save_records
from ..twophoton import Averaging
from ..twophoton._activity import _as_items
from . import _dispatch, _regcheck
from ._site import Site, file_state

__all__ = ["Next", "ToCheck", "confirm_registration", "next_step", "note_copied", "raw_problem", "run_chain", "suggested", "to_check", "try_again"]

log = logging.getLogger(__name__)

FOLDER = "_calliopy_chain"
"""Folder in the adata root with one file for each experiment."""
QUIET_S = 3600.0
"""Raw files count as complete if none of them has changed for this long."""
PATIENCE_S = 24 * 3600.0
"""After this long a person is told that an experiment waits for files or a server."""
TRIES = 2
"""A step that fails is tried this often before a person is told."""
JUDGE, CONFIRM = "Judge registration", "Confirm registration"
ACTIVITY, CHECK, PASSED = "Calculate activity", "Check adata", "Mark check as passed"
VERDICT = "registration_verdict"
_PASSED = "The check has passed."
_BY_PERSON = ("Fix registration", "Undo the last registration fix", "Save a new widefield registration", "Copy registration")
_IMAGES = (".bin", ".wid", ".roi")
_BESIDE = {".bin": ".ini", ".roi": ".wii"}
_TAIL = 4096
_BEAT_S, _DEAD_S = 60.0, 900.0


class Next(NamedTuple):
    """What comes next for an experiment."""

    step: str
    """Done by the program: ``register``, ``judge``, ``activity``, ``check``. A person is needed: ``registration``, ``cells``,
    ``result``, ``problem``. Nothing to do: ``wait``, ``done``, ``other`` (not made by calliopy)."""
    text: str = ""
    """Why, for the user."""

    @property
    def automatic(self) -> bool:
        return self.step in _RUN

    @property
    def person(self) -> bool:
        return self.step in PERSON


PERSON = ("registration", "cells", "result", "problem")


# ---------------------------------------------------------------------------------- what comes next
def _last(history: Sequence[Mapping], which: Callable[[Mapping], bool]) -> int:
    return max((i for i, e in enumerate(history) if which(e)), default=-1)


def _makes_registration(entry: Mapping) -> bool:
    return any(v in ("dx", "dy") or v.startswith(("tform", "first_frame")) for v in entry["variables"])


def _changes_cells(entry: Mapping) -> bool:
    new_file = any(v == "dx" or v.startswith("first_frame") for v in entry["variables"])  # its ROIs are empty
    return "ROIs" in entry["removed"] or "ROIs" in entry["variables"] and entry["step"] != ACTIVITY and not new_file


def _calculates_activity(entry: Mapping) -> bool:
    return entry["step"] == ACTIVITY and "ROIs" in entry["variables"]


def _registration_entry(history: Sequence[Mapping]) -> int:
    return _last(history, _makes_registration)


def _rois(adata: Adata) -> list[Mapping]:
    """The ROIs of all layers that have pixels."""
    if "ROIs" not in adata.variables:
        return []
    items = [s for layer in as_cell_list(adata["ROIs"]) for s in _as_items(layer)]
    return [s for s in items if any(np.size(s.get(k, ())) for k in ("indices", "indices_ch525"))]


def _number(value: Any) -> float:
    try:
        return float(np.ravel(np.asarray(value, dtype=np.float64))[0])
    except (TypeError, ValueError, IndexError):
        return float("nan")


def _status(site: Site, exp_id: int) -> float:
    """Raw data status in the ExpLog, NaN: none."""
    table = site.exp_log_of(exp_id)
    rows = exp_log_rows(table, exp_id)
    if rows.size == 0:
        raise LookupError(f"no experiment {exp_id} in the ExpLog")
    return _number(np.asarray(table["rawdatastatus"], dtype=object)[rows[0]])


def _channels_problem(site: Site, exp_id: int) -> str:
    """Why an experiment with two channels has to wait for a person; empty if it is known which one is the primary one."""
    if names := site.unknown_channels(exp_id):
        return (f"{' and '.join(names)} were recorded, and its exp group code does not say which is the primary channel. Register data asks "
                "for it.")
    try:
        site.check_channels(exp_id)
    except ValueError as err:
        return f"{err}."
    return ""


def next_step(site: Site, exp_id: int) -> Next:
    """What comes next for an experiment, from its adata file. Whether the raw files are complete is not looked at."""
    exp_id = int(exp_id)
    if _status(site, exp_id) >= 1:
        return Next("done", "The check has passed and is saved in ExpLog.")
    path = site.adata_path(exp_id)
    origin = int(site.exp_info(exp_id)["site_id"])
    first = None if origin == exp_id else site.adata_path(origin)
    if not path.is_file():
        if first is not None and not first.is_file() and any(".wid" in f or ".roi" in f for f in site.file_types(exp_id)):
            return Next("wait", f"The first experiment of the site, {origin}, is not registered yet.")
        problem = _channels_problem(site, exp_id)
        return Next("problem", problem) if problem else Next("register")

    adata = Adata(path)
    names = set(adata.variables)
    history = read_history(path)
    if not history or not history[0]["step"].startswith("Register ") or not history[0]["variables"]:
        return Next("other", "The adata file was not made by calliopy.")
    if "mean_data" in names:
        return Next("done", "This is a z stack.")
    registered = _registration_entry(history)
    if registered < 0:
        return Next("other", "The adata file has no registration.")
    n = np.size(np.asarray(adata["fnames"], dtype=object)) if "fnames" in names else None
    if n is not None and n != site.stack_ids(exp_id).size:
        return Next("problem", f"It was registered with {n} stacks, and ExpLog has {site.stack_ids(exp_id).size} now. "
                               "To register it again, delete its adata file.")

    judged = _last(history, lambda e: e["step"] in (JUDGE, CONFIRM))
    entry = history[registered]
    if judged < registered:
        if entry["settings"].get("automatic") or not entry["step"].startswith(_BY_PERSON):
            return Next("judge")
    elif history[judged]["step"] == JUDGE and history[judged]["settings"].get("verdict") != "good":
        return Next("registration", _text_of_verdict(adata))

    rois = _rois(adata)
    if not rois:
        return Next("cells", "The registration is good. Select the ROIs.")
    unsure = sum(_number(s.get("doubtful", 0)) == 1 for s in rois)
    if unsure:
        return Next("cells", f"{unsure} ROIs are marked as doubtful. Look at them and save.")
    cells = _last(history, _changes_cells)
    calculated = _last(history, _calculates_activity)
    if calculated < max(cells, registered):
        problem = _channels_problem(site, exp_id)
        return Next("problem", problem) if problem else Next("activity")
    checked = _last(history, lambda e: e["step"] in (CHECK, PASSED))
    if checked < max(calculated, cells, registered):
        if first is not None and (not first.is_file() or not _rois(Adata(first))):
            return Next("wait", f"The first experiment of the site, {origin}, has no ROIs to compare with yet.")
        problem = _channels_problem(site, exp_id)
        return Next("problem", problem) if problem else Next("check")
    if history[checked]["step"] == CHECK and not history[checked]["settings"].get("passed"):
        return Next("result", _text_of_check(adata))
    return Next("done", _PASSED)


def _text_of_verdict(adata: Adata) -> str:
    found = adata[VERDICT] if VERDICT in adata.variables else {}
    return str(found.get("text", "")) if isinstance(found, Mapping) else ""


def _text_of_check(adata: Adata) -> str:
    check = adata["check_raw"] if "check_raw" in adata.variables else {}
    parts = [f"{what} {np.min(np.asarray(check[k], dtype=np.float64)):.4f}" for k, what in (
        ("act_similarity", "activity"), ("roi_similarity", "ROIs"), ("img_similarity", "images")) if np.size(check.get(k, ()))]
    wrong = int(np.sum(np.asarray(check.get("rois_wrong", 0), dtype=np.float64)))
    return ("The adata check failed." + (" Similarity: " + ", ".join(parts) + "." if parts else "")
            + (f" The activity of {wrong} ROI{'s' * (wrong > 1)} is not that of the raw data." if wrong else ""))


# ---------------------------------------------------------------------------------- raw files
def _raw_files(site: Site, exp_id: int) -> dict[str, int]:
    """Name and size of all raw files of an experiment."""
    stacks = set(site.stack_ids(exp_id).tolist())
    out = {}
    with contextlib.suppress(FileNotFoundError), os.scandir(site.raw_data_folder(exp_id)) as files:
        for f in files:
            m = re.match(r"S1-T(\d+)", f.name)
            if m and int(m[1]) in stacks and not f.name.endswith("-DELETE"):
                out[f.name] = f.stat().st_size
    return dict(sorted(out.items()))


def _ends_empty(path: Path) -> bool:
    """Whether the end of a file is only zeros: a copy that has not finished has its full size already."""
    with open(path, "rb") as f:
        f.seek(max(0, os.fstat(f.fileno()).st_size - _TAIL))
        return not any(f.read())


def raw_problem(site: Site, exp_id: int, files: Mapping[str, int] | None = None) -> str:
    """What is missing in the raw files of an experiment; empty if they are complete.

    Every stack needs images, of the same kinds as the other stacks, and the ``.lvd`` file. ``files``: name and size of the
    files, if they are known already.
    """
    files = _raw_files(site, exp_id) if files is None else files
    kinds: dict[int, set[str]] = {}
    for stack in site.stack_ids(exp_id).tolist():
        ends = {m[1] for name in files if (m := re.match(rf"S1-T{stack}(?!\d)(.*)$", name))}
        if not ends:
            return f"Stack {stack} has no raw files."
        if ".lvd" not in ends:
            return f"Stack {stack} has no .lvd file."
        kinds[stack] = {e for e in ends if e.endswith(_IMAGES)}
        for e in kinds[stack]:
            beside = _BESIDE.get(e[-4:])
            if beside and e[:-4] + beside not in ends:
                return f"Stack {stack} has no {e[:-4] + beside} file."
    every = set.union(*kinds.values())
    for stack, have in kinds.items():
        if every - have:
            return f"Stack {stack} has no file {', '.join(sorted(every - have))}, but other stacks of the experiment do."
    folder = site.raw_data_folder(exp_id)
    for name in files:
        if name.endswith((*_IMAGES, ".lvd")) and (not files[name] or _ends_empty(folder / name)):
            return f"{name} is not complete."
    return ""


def note_copied(site: Site, stack_id: int, files: Mapping[str, int]) -> None:
    """Say that all raw files of a stack were copied and compared with the originals: nobody has to wait whether more come.

    For the program that copies recordings to the raw data folder, after its last file. ``files``: name and size of each.
    """
    _write(site.adata_dir / FOLDER / "copied" / f"{int(stack_id)}.json", {"files": dict(files)})


def note_without(site: Site, stack_id: int, computers: Sequence[str]) -> None:
    """Say that a stack is being copied although these recording computers could not be read, so that files of it can be missing."""
    _write(site.adata_dir / FOLDER / "copied" / f"{int(stack_id)}.json", {"without": list(computers)})


def copied_without(site: Site, exp_id: int) -> list[str]:
    """The recording computers that could not be read when an experiment was copied, and were not read since."""
    folder = site.adata_dir / FOLDER / "copied"
    return sorted({c for s in site.stack_ids(exp_id).tolist() for c in _read(folder / f"{s}.json").get("without", ())})


def _copied(site: Site, exp_id: int, files: Mapping[str, int]) -> bool:
    """Whether all stacks of an experiment were noted as copied, with the files that are there now."""
    noted: dict[str, int] = {}
    for stack in site.stack_ids(exp_id).tolist():
        found = _read(site.adata_dir / FOLDER / "copied" / f"{stack}.json").get("files")
        if not found:
            return False
        noted.update(found)
    return noted == dict(files)


# ---------------------------------------------------------------------------------- the steps
def _register(site: Site, exp_id: int) -> None:
    _dispatch.register_exp(site, exp_id)


def _made_by_itself(path: Path) -> bool:
    """Whether the registration in an adata file is the first one of :func:`run_chain`, and nobody has selected ROIs on it yet."""
    history = read_history(path)
    entry = history[_registration_entry(history)]
    return bool(entry["settings"].get("automatic")) and entry["step"].startswith("Register ") and not _rois(Adata(path))


def _judge(site: Site, exp_id: int) -> None:
    """Judge a registration, and calculate a better two-photon one if it is bad.

    The better one replaces a registration that :func:`run_chain` has made, if it holds up. One that a person has made stays.
    """
    path = site.adata_path(exp_id)
    before = file_state(path)
    check = _regcheck.load_check(site, exp_id)
    if isinstance(check, _regcheck.NotRegistered):
        raise RuntimeError(check.reason)  # noqa: TRY004 - not a wrong type, but an experiment without a registration
    if isinstance(check, _regcheck.WidefieldCheck):
        bad = [p for p in check.pairs if p.status == "FAILED" or p.status not in ("SUCCESS", "ORIGIN") and not p.similarity >= 0.5]
        kind = "fix" if bad else "good"
        text = " ".join(f"The images do not match ({p.name}, similarity {p.similarity:.2f})." for p in bad)
    else:
        found = _regcheck.suggest(site, check)
        kind, text = found.kind, found.text
        if kind == "fix":
            new = _regcheck.register_robust(site, check, found.plan)
            if file_state(path) != before:
                raise RuntimeError(f"{path.name} was changed during the calculation")
            doubt = _regcheck.doubts(new, found.plan)
            if not doubt and _made_by_itself(path):
                _regcheck.save_registration(path, new)
                before = file_state(path)
                kind, text = "good", f"The first registration was not good, and was replaced with the second one.\n{text}"
            else:
                _keep_suggestion(site, exp_id, new)
                if doubt:
                    text += f"\nThe new one is in doubt too: {doubt}."
    if file_state(path) != before:
        raise RuntimeError(f"{path.name} was changed during the calculation")
    write_adata(path, {VERDICT: MatStruct(verdict=kind, text=text)}, JUDGE, settings={"verdict": kind})


def _activity(site: Site, exp_id: int) -> None:
    from ._twophoton import has_roi_activity
    from ._widefield import calc_widefield_act_exp

    if any(k in site.exp_info(exp_id) for k in _dispatch._WID_FIELDS):
        calc_widefield_act_exp(site, exp_id, overwrite=True)
    else:
        _dispatch.calc_act(site, exp_id, override=has_roi_activity(site.adata_path(exp_id)))


def _check(site: Site, exp_id: int) -> None:
    from ._widefield import _wid_check

    path = site.adata_path(exp_id)
    if int(site.exp_info(exp_id)["site_id"]) == exp_id and "first_frame_ch525" in Adata(path).variables:
        # MATLAB asks a person whether the two channels fit. This has been judged with the registration (step 2).
        with recording(channels_fit="as judged with the registration"):
            _wid_check(site, exp_id, img_similarity=1.0)
        return
    _dispatch.adata_check(site, exp_id, recheck=True)


_RUN = {"register": _register, "judge": _judge, "activity": _activity, "check": _check}
_ORDER = ("check", "activity", "judge", "register")
"""What a person has worked on already goes first."""


# ---------------------------------------------------------------------------------- the registration that is suggested
_SIDE = ("dx", "dy", "template", "act_map", "template_sec", "act_map_sec")


def _side_file(site: Site, exp_id: int) -> Path:
    return _state_file(site, exp_id).with_name(f"{int(exp_id)}-registration.h5")


def _made_at(path: Path) -> str:
    """Which registration is in an adata file: its entry in the history."""
    history = read_history(path)
    k = _registration_entry(history)
    return f"{k} {history[k]['time']}" if k >= 0 else ""


def _keep_suggestion(site: Site, exp_id: int, new: _regcheck.NewRegistration) -> None:
    def cells(values):
        out = np.empty((1, len(values)), dtype=object)
        out[0, :] = values
        return out

    def table(matches):  # a row for each frame: its number, then a value per layer
        return np.array([[f, *values] for f, values in matches.items()], dtype=np.float64).reshape(len(matches), 1 + len(new.dx))

    images = {**new.images, "dx": new.dx, "dy": new.dy}
    path = _side_file(site, exp_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_mat(path, {**{k: cells(images[k]) for k in _SIDE if k in images}, "match": new.match,
                    "match_old": table(new.matches[0]), "match_new": table(new.matches[1]),
                    "layers": float(new.averaging.layers), "frames": float(new.averaging.frames),
                    "instead_of": _made_at(site.adata_path(exp_id))})


def suggested(site: Site, exp_id: int) -> _regcheck.NewRegistration | None:
    """The better registration that :func:`run_chain` has calculated for the one in the adata file, if there is one."""
    path = _side_file(site, exp_id)
    if not path.is_file():
        return None
    got = load_mat(path)
    if got["instead_of"] != _made_at(site.adata_path(exp_id)):
        return None  # another registration was saved since
    images = MatStruct((k, as_cell_list(got[k])) for k in _SIDE if k in got)
    for k in ("dx", "dy"):
        images[k] = [np.asarray(v, dtype=np.float64).reshape(-1, 1) for v in images[k]]
    old, new = ({int(row[0]): row[1:].tolist() for row in np.asarray(got[k], dtype=np.float64).reshape(-1, 1 + len(images["dx"]))}
                for k in ("match_old", "match_new"))
    return _regcheck.NewRegistration(images["dx"], images["dy"], images, Averaging(bool(got["layers"]), int(got["frames"])),
                                     np.asarray(got["match"], dtype=np.float64).reshape(2, -1), (old, new))


def confirm_registration(site: Site, exp_id: int) -> None:
    """A person has looked at the registration in the adata file and says that it is good."""
    write_adata(site.adata_path(exp_id), {VERDICT: MatStruct(verdict="good", text="Confirmed by a person.")}, CONFIRM)


# ---------------------------------------------------------------------------------- the file of an experiment
def _state_file(site: Site, exp_id: int) -> Path:
    return site.adata_dir / FOLDER / site.adata_path(exp_id).parent.parent.name / f"{int(exp_id)}.json"


def _read(path: Path) -> dict[str, Any]:
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):  # none yet, or it is written at this moment
        return {}
    return found if isinstance(found, dict) else {}


def _write(path: Path, state: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(f"{path.name}.{socket.gethostname()}-{os.getpid()}")
    new.write_text(json.dumps(state, indent=1), encoding="utf-8")
    os.replace(new, path)


class _Busy(Exception):
    """Another computer works on the experiment."""


@contextlib.contextmanager
def _lock(path: Path) -> Iterator[None]:
    """Only one program works on an experiment. The lock of one that was stopped is no longer renewed, and does not count."""
    lock = path.with_suffix(".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            probe = path.with_suffix(f".{socket.gethostname()}-{os.getpid()}")  # the time of the file server
            probe.touch()
            try:
                age = probe.stat().st_mtime - lock.stat().st_mtime
            except FileNotFoundError:
                age = 0.0
            finally:
                probe.unlink()
            if age < _DEAD_S:
                raise _Busy from None
            lock.unlink(missing_ok=True)
    else:
        raise _Busy
    os.write(fd, f"{socket.gethostname()} {os.getpid()}".encode())
    os.close(fd)
    ended = threading.Event()

    def beat():
        while not ended.wait(_BEAT_S):
            with contextlib.suppress(OSError):
                os.utime(lock)

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        ended.set()
        thread.join()
        with contextlib.suppress(OSError):
            lock.unlink()


# ---------------------------------------------------------------------------------- one round
def _stamp(path: Path) -> list | None:
    state = file_state(path)
    return None if state is None else [state[0], round(state[1], 3)]


def _look(site: Site, exp_id: int, state: dict[str, Any], quiet: float) -> Next:
    """What comes next, with what earlier rounds have found out. Changes ``state``."""
    now, path = time.time(), site.adata_path(exp_id)
    stamp, status = _stamp(path), _status(site, exp_id)
    status = None if np.isnan(status) else int(status)
    seen = {"adata": stamp, "status": status, "stacks": site.stack_ids(exp_id).tolist()}
    if any(state.get(k) != v for k, v in seen.items()):
        state.update(seen, tries=0, error="", failing=None)
    elif state.get("step") in ("registration", "cells", "result", "done", "other"):
        return Next(state["step"], state.get("text", ""))
    if state.get("tries", 0) >= TRIES:
        return Next("problem", state.get("error", ""))
    step = next_step(site, exp_id)
    if step.step != "register":
        return step
    files = _raw_files(site, exp_id)
    if state.get("files") != files:
        state.update(files=files, files_since=now)
    if files and not any(f.endswith(_IMAGES) for f in files) and now - state["files_since"] >= quiet:
        return Next("done", "It has no images.")
    missing = raw_problem(site, exp_id, files)
    if missing:
        waited = now - state["files_since"] >= PATIENCE_S
        return Next("problem" if waited else "wait", missing)
    if now - state["files_since"] < quiet and not _copied(site, exp_id, files):
        return Next("wait", "The raw files are complete. It waits a while, in case more are copied.")
    return step


def _note(site: Site, exp_id: int, state: dict[str, Any], found: Next) -> None:
    path = _state_file(site, exp_id)
    before = _read(path)
    if (state.get("step"), state.get("text")) != tuple(found) or "since" not in state:
        state.update(step=found.step, text=found.text, since=datetime.datetime.now().isoformat(timespec="seconds"))
    folder = site.adata_path(exp_id).parent
    state.update(exp=int(exp_id), user=folder.parent.name, mouse=folder.name, project=site.project(exp_id))
    if state != before:
        _write(path, state)


def _advance(site: Site, exp_id: int, quiet: float, stop: Callable[[], bool]) -> Next:
    """Do steps of one experiment until it has to wait."""
    file = _state_file(site, exp_id)
    with _lock(file):
        state = _read(file)
        done = None
        while True:
            found = _look(site, exp_id, state, quiet)
            if done == found.step:
                state.update(tries=TRIES, error=f"The step '{done}' ended without a result. See the log.")
                found = Next("problem", state["error"])
            _note(site, exp_id, state, found)
            if not found.automatic or stop():
                return found
            log.info("exp %d: %s", exp_id, found.step)
            try:
                with recording(automatic=True):
                    _RUN[found.step](site, exp_id)
            except Exception as err:
                log.exception("exp %d: %s failed", exp_id, found.step)
                state["error"] = f"{found.step}: {err}"
                if isinstance(err, OSError):  # a file server that is away: not the fault of the experiment
                    state["failing"] = state.get("failing") or time.time()
                    state["tries"] = TRIES if time.time() - state["failing"] >= PATIENCE_S else 0
                else:
                    state["tries"] = state.get("tries", 0) + 1
                _note(site, exp_id, state, Next("problem", state["error"]) if state["tries"] >= TRIES else found)
                return found
            finally:
                save_records()
            done = found.step


def run_chain(site: Site, exp_ids: Iterable[int], *, quiet: float = QUIET_S, stop: Callable[[], bool] = lambda: False) -> dict[int, Next]:
    """One round: every step that can be done now, for each of the experiments.

    Parameters
    ----------
    site
        Data locations and ExpLog.
    exp_ids
        Experiments to look at. Experiments that wait for files need another round later.
    quiet
        Seconds for which the raw files must not have changed. The first round only notes their sizes.
    stop
        Asked between steps; True ends the round. A step that has begun is finished.

    Returns
    -------
    dict
        What comes next for each experiment afterwards; those another computer works on are left out.
    """
    _note_round(site)
    found: dict[int, Next] = {}
    for e in dict.fromkeys(int(e) for e in exp_ids):
        if stop():
            return found
        try:
            file = _state_file(site, e)
            with _lock(file):
                state = _read(file)
                found[e] = _look(site, e, state, quiet)
                _note(site, e, state, found[e])
        except _Busy:
            continue
        except Exception as err:  # one experiment must not stop the others
            log.exception("exp %d", e)
            found[e] = Next("problem", str(err))
            with contextlib.suppress(OSError, LookupError):
                _note(site, e, _read(_state_file(site, e)), found[e])
    waiting: set[int] = set()
    todo = sorted((e for e, n in found.items() if n.automatic), key=lambda e: (_ORDER.index(found[e].step), e))
    while todo:
        for e in todo:
            if stop():
                return found
            _note_round(site)
            try:
                found[e] = _advance(site, e, quiet, stop)
            except _Busy:
                waiting.add(e)
            except Exception as err:  # its files or notes cannot be read at this moment: the next round tries it again
                log.exception("exp %d", e)
                found[e] = Next("problem", str(err))
        # an experiment may have waited for the first one of its site
        done = set(todo)
        todo = []
        for e, n in list(found.items()):
            if n.step == "wait" and e not in done and e not in waiting and not n.text.startswith(("Stack", "The raw")):
                with contextlib.suppress(Exception):  # the next round says it
                    if next_step(site, e).automatic:
                        todo.append(e)
        waiting |= set(todo)
    save_records()
    return found


# ---------------------------------------------------------------------------------- for the window
class ToCheck(NamedTuple):
    """An experiment that waits for a person."""

    exp_id: int
    user: str
    mouse: str
    project: str
    step: str
    """``registration``, ``cells``, ``result`` or ``problem``."""
    text: str
    since: str
    """``YYYY-MM-DDTHH:MM:SS``."""


def to_check(site: Site, user: str = "") -> list[ToCheck]:
    """Experiments that wait for a person, those of one ``user`` or of all, the longest waiting first."""
    root = site.adata_dir / FOLDER
    out = []
    for file in sorted(root.glob(f"{user or '*'}/*.json")):
        s = _read(file)
        if s.get("step") in PERSON:
            out.append(ToCheck(int(s["exp"]), s["user"], s["mouse"], s["project"], s["step"], s["text"], s["since"]))
    return sorted(out, key=lambda t: (t.since, t.exp_id))


def _note_round(site: Site) -> None:
    name = socket.gethostname()  # a file for each, so that a computer that has stopped is not hidden by the others
    _write(site.adata_dir / FOLDER / f"last_round_{name}.json",
           {"time": datetime.datetime.now().isoformat(timespec="seconds"), "computer": name})


def last_rounds(site: Site) -> dict[str, str]:
    """When :func:`run_chain` last began to work on something, ``YYYY-MM-DDTHH:MM:SS``, for each computer, the latest first."""
    found = [_read(p) for p in (site.adata_dir / FOLDER).glob("last_round_*.json")]
    times = {str(f["computer"]): str(f["time"]) for f in found if "computer" in f and "time" in f}
    return dict(sorted(times.items(), key=lambda t: t[1], reverse=True))


def is_used(site: Site) -> bool:
    """Whether :func:`run_chain` has ever run for this adata folder."""
    return (site.adata_dir / FOLDER).is_dir()


def unsaved_checks(site: Site, user: str = "") -> dict[int, int]:
    """Results of adata checks that are not saved in ExpLog yet: 1 for passed, 0 for failed, by ExpID.

    :func:`run_chain` cannot save them if nobody is signed in to the ExpLog where it runs.
    """
    out = {}
    for file in sorted((site.adata_dir / FOLDER).glob(f"{user or '*'}/*.json")):
        s = _read(file)
        if s.get("status") is None and (s.get("step") == "result" or s.get("text") == _PASSED):
            out[int(s["exp"])] = int(s["step"] != "result")
    return out


def note_saved(site: Site, status: Mapping[int, int]) -> None:
    """The results of :func:`unsaved_checks` were saved in ExpLog."""
    for e, value in status.items():
        file = _state_file(site, e)
        with contextlib.suppress(_Busy), _lock(file):
            _write(file, {**_read(file), "status": int(value)})


def look_again(site: Site, exp_id: int) -> None:
    """Note what comes next for an experiment after a person has done something. The next round does it."""
    file = _state_file(site, exp_id)
    with contextlib.suppress(_Busy), _lock(file):
        state = _read(file)
        if state:
            _note(site, exp_id, state, _look(site, exp_id, state, QUIET_S))


def try_again(site: Site, exp_id: int) -> None:
    """Forget that a step of an experiment has failed: the next round tries it again."""
    file = _state_file(site, exp_id)
    with contextlib.suppress(_Busy), _lock(file):
        state = _read(file)
        now = datetime.datetime.now().isoformat(timespec="seconds")
        state.update(tries=0, error="", failing=None, files=None, step="wait", text="It is tried again in the next round.", since=now)
        _write(file, state)
