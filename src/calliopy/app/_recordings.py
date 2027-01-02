"""Primary backup in the calliopy window: recordings that are still only on the recording computers (new in Python).

:mod:`calliopy.backup` copies and compares. This is what the window needs around it: which folders a setup records into
(``Site.recordings``), which experiments have files there, and whether a recording is complete afterwards.

- Nobody has to say where a recording is: the folders of all recording computers are listed at the same time, and every file of the
  recording that is found is copied. Images and aux files can be on different computers. Listing is light; copying is not, and begins
  only after a person has confirmed.
- A computer that cannot be read, or does not answer in ``ANSWER_S`` seconds, is named and holds up nothing. Only if the last recordings
  of the mouse had files from it is there a warning that the new one can have some there too.
- The check goes the other way: from everything that is in the folders of the recording computers to the raw data, whoever recorded it.
- Only one window at a time copies on one computer: two would write the same unfinished file.
"""

from __future__ import annotations

import contextlib
import datetime
import logging
import os
import socket
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .. import backup
from .._progress import report
from ..explog import get_exp_log_part
from ..explog._client import is_client
from . import _chain
from ._crash import _lock
from ._dispatch import ExpResult
from ._site import RECENT_DAYS, Site, recorded_on

__all__ = ["Checked", "Found", "Lack", "check", "copy", "find", "one_at_a_time"]

log = logging.getLogger(__name__)

ANSWER_S = 20.0
"""How long to wait for the lists of files. A computer that is off can take minutes to fail."""
BEFORE, ENOUGH = 5, 3
"""With how many of the last recordings of a mouse a new one is compared, and how many there have to be."""
SAMPLE = 64 << 10
"""Bytes that are compared at the beginning, in the middle and at the end of files that differ only in their time."""
WAIT_S = 2.0
"""How often to look whether another window has finished."""


class Found(NamedTuple):
    """What :func:`find` has found.

    ``files``: by experiment and stack, all files on the recording computers, for the experiments that have something to do.
    ``sizes``: bytes to read there, by experiment. ``computers``: those that the files of each experiment are on. ``there``:
    experiments whose files are all in the raw data already. ``nowhere``: experiments with a stack of which no file was found, also
    not in the raw data. ``away``: computers that cannot be read, and why. ``unusual``: kinds of files that an experiment of ``files``
    lacks although the last recordings of the mouse had them (:func:`_lacking`). ``expected``: computers of ``away`` from which the last
    recordings of the mouse were copied, by experiment.
    """

    files: dict[int, dict[int, list[Path]]]
    sizes: dict[int, int]
    computers: dict[int, list[str]]
    there: list[int]
    nowhere: list[int]
    away: dict[str, str]
    unusual: dict[int, list[str]]
    expected: dict[int, list[str]]


def _lacking(stacks: Sequence[int], names: Sequence[str]) -> list[str]:
    """Kinds of files, such as ``.eye``, that some stack lacks although all of the last recordings of the mouse have them.

    ``names``: all files of the mouse. The last ``BEFORE`` stacks before these count, if there are at least ``ENOUGH``.
    """
    kinds: dict[int, set[str]] = {s: set() for s in stacks}
    for name in names:
        s = backup.stack_of(name)
        kinds.setdefault(s, set()).add(name.partition(f"T{s}")[2])
    before = sorted(s for s in kinds if s < min(stacks))[-BEFORE:]
    if len(before) < ENOUGH:
        return []
    return sorted(set.intersection(*(kinds[s] for s in before)) - set.intersection(*(kinds[s] for s in stacks)))


def _expected(site: Site, stacks: Sequence[int], names: Sequence[str], away: Sequence[str]) -> list[str]:
    """The computers of ``away`` from which one of the last recordings of the mouse was copied, but not yet these stacks."""
    if not away:
        return []
    known = {backup.stack_of(name) for name in names}
    before = sorted(s for s in known if s < min(stacks))[-BEFORE:]
    had = {c for s in before for c in _chain.copied_from(site, s)}
    return [c for c in away if c in had and any(c not in _chain.copied_from(site, s) for s in stacks)]


def _listed(site: Site, read: Callable[[Sequence[Path]], dict]) -> tuple[dict[str, dict], dict[str, str]]:
    """What ``read`` says about the folders of each recording computer, and the computers that cannot be read, with the reason."""
    got: dict[str, dict | OSError] = {}

    def look(computer, folders):
        try:
            got[computer] = read(folders)
        except OSError as err:
            got[computer] = err

    threads = [threading.Thread(target=look, args=item, name="calliopy-recordings", daemon=True) for item in site.recordings.items()]
    for t in threads:
        t.start()
    end = time.monotonic() + ANSWER_S
    for t in threads:
        t.join(max(0.0, end - time.monotonic()))
    now = {computer: got.get(computer, OSError(f"no answer in {ANSWER_S:g} s")) for computer in site.recordings}
    return ({c: files for c, files in now.items() if not isinstance(files, OSError)},
            {c: str(err) for c, err in now.items() if isinstance(err, OSError)})


def _files(folder: Path) -> dict[str, backup._File]:
    """The recorded files in a folder by name, without the addition of files that are marked for deletion."""
    out = {}
    with os.scandir(folder) as files:
        for f in files:
            if backup.stack_of(f.name) is not None and f.is_file():
                st = f.stat()
                out[f.name.removesuffix(backup.DELETE)] = backup._File(Path(f.path), st.st_size, st.st_mtime_ns)
    return out


def _server(folder: Path) -> dict[str, int]:
    """Name and size of the files in a folder of the raw data; empty if there is no such folder."""
    with contextlib.suppress(FileNotFoundError):
        return {name: f.size for name, f in _files(folder).items()}
    return {}


def find(site: Site, exp_ids: Sequence[int]) -> Found:
    """Look for the files of experiments on all recording computers.

    Raises
    ------
    ConnectionError
        The raw data folder cannot be reached.
    """
    if not site.raw_data_dir.is_dir():
        raise ConnectionError("the raw data folder cannot be reached, so nothing was done")
    stacks = {int(e): site.stack_ids(int(e)).tolist() for e in exp_ids}
    every = [s for of_exp in stacks.values() for s in of_exp]
    found, away = _listed(site, lambda folders: backup.files_of_stacks(folders, every))
    listed: dict[Path, dict[str, int]] = {}
    out = Found({}, {}, {}, [], [], away, {}, {})
    for e, of_exp in stacks.items():
        folder = site.raw_data_folder(e)
        server = listed[folder] if folder in listed else listed.setdefault(folder, _server(folder))
        have = {backup.stack_of(name) for name in server}
        here = {s: files for s in of_exp if (files := [p for by_stack in found.values() for p in by_stack[s]])}
        if any(s not in here and s not in have for s in of_exp):
            out.nowhere.append(e)
        if expected := _expected(site, of_exp, list(server), list(away)):
            out.expected[e] = expected
        if not here:
            continue
        sizes = {p: p.stat().st_size for files in here.values() for p in files}
        new = {p: n for p, n in sizes.items() if server.get(p.name) != n}
        if new:
            out.files[e], out.sizes[e] = here, sum(new.values())
            out.computers[e] = [c for c, by_stack in found.items() if any(by_stack[s] for s in of_exp)]
            if lacks := _lacking(of_exp, [*server, *(p.name for p in sizes)]):
                out.unusual[e] = lacks
        else:
            out.there.append(e)
    return out


@contextlib.contextmanager
def one_at_a_time(site: Site) -> Iterator[None]:
    """Wait until no other window on this computer copies, whoever has opened it."""
    folder = site.adata_dir / _chain.FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    told = False
    with open(folder / f"primary_backup-{socket.gethostname()}.lock", "ab") as file:  # the system lets go of it if calliopy ends
        while not _lock(file):
            if not told:
                log.info("Another calliopy on this computer is copying recordings. This one goes on when that experiment is done")
                told = True
            time.sleep(WAIT_S)
        yield


def _copy(site: Site, exp_id: int, files: Mapping[int, Sequence[Path]]) -> list[int]:
    """Copy the files of an experiment; the stacks. Raises with everything that went wrong."""
    wrong: list[str] = []

    def tell(level: str, text: str) -> None:
        log.log({"ERROR": logging.ERROR, "WARN": logging.WARNING}.get(level, logging.INFO), "%s", text)
        if level == "ERROR":
            wrong.append(text)

    connection = site.connection if is_client(site.connection) else None  # user and mouse as they are now
    who = None
    if connection is None:
        table, folder = site.exp_log_of(exp_id), site.raw_data_folder(exp_id)
        gone = np.asarray(table["expid"]) == exp_id
        if (np.asarray(table["datadeleted"], dtype=object)[gone].astype(str) == "1").any():
            raise RuntimeError("its data are deleted according to the ExpLog")
        who = dict.fromkeys(files, (folder.parent.name, folder.name))
    good = backup.primary_backup((), list(files), [site.raw_data_dir], files=files, exp_log=connection, who=who, log=tell, progress=report)
    if not all(good.values()):
        left = ", ".join(str(s) for s, ok in good.items() if not ok)
        raise RuntimeError(" ".join(wrong[:5]) or f"stack {left} is not in the raw data; the info area says why")
    return list(good)


def copy(site: Site, exp_id: int, files: Mapping[int, Sequence[Path]], computers: Sequence[str] = (), away: Sequence[str] = ()) -> list[ExpResult]:
    """Copy the files of an experiment into the raw data and compare each copy (:func:`calliopy.backup.primary_backup`).

    ``computers``: those that the files are on, kept for :attr:`Found.expected` of later recordings. ``away``: those that could not be
    read, for the message. Raises ``RuntimeError`` if the recording is not complete in the raw data afterwards: images and aux files can
    come from different computers, so the files that were found need not be all.
    """
    with one_at_a_time(site):
        stacks = _copy(site, exp_id, files)
    if problem := _chain.raw_problem(site, exp_id):
        raise RuntimeError(f"All files that were found are copied, but the recording is not complete. {problem}"
                           + (f" Not reachable: {', '.join(away)}." if away else ""))
    try:
        names = _server(site.raw_data_folder(exp_id))
        for s in stacks:
            _chain.note_copied(site, s, {n: size for n, size in names.items() if backup.stack_of(n) == s}, computers)
    except OSError as err:  # the next steps then wait until the files have not changed for a while
        log.warning("it could not be noted that exp %d was copied: %s", exp_id, err)
    return [ExpResult(exp_id, ("primary_backup",), None, None)]


# ---------------------------------------------------------------------------------- check
class Lack(NamedTuple):
    """An experiment with files on the recording computers that are not in the raw data.

    ``missing``: their names. ``differ``: names of files that are in the raw data with another content. ``size``: bytes of ``missing``.
    ``whole``: nothing of these recordings is in the raw data. ``old``: that, and recorded more than ``RECENT_DAYS`` days ago, so they can
    be in an archive.
    """

    exp_id: int
    user: str
    mouse: str
    computers: list[str]
    missing: list[str]
    differ: list[str]
    size: int
    whole: bool
    old: bool


class Checked(NamedTuple):
    """What :func:`check` has found.

    ``computers``: those that were read. ``away``: those that could not be read, and why. ``stacks``, ``files``: how many recordings and
    files were compared. ``lacks``: what is not in the raw data, by user, mouse and experiment. ``unknown``: stacks that the ExpLog does
    not have, so that nobody knows where they belong, with their computers.
    """

    computers: list[str]
    away: dict[str, str]
    stacks: int
    files: int
    lacks: list[Lack]
    unknown: dict[int, list[str]]


class _Recording(NamedTuple):
    exp_id: int
    user: str
    mouse: str
    day: datetime.date | None
    deleted: bool  # all data, according to the ExpLog
    images_deleted: bool  # raw data status 2


def _in_exp_log(site: Site, stacks: Sequence[int]) -> dict[int, _Recording]:
    """What the ExpLog says about stacks of any user."""
    if is_client(site.connection):  # by mouse: far fewer requests than by experiment
        mice = sorted({str(r["animalid"]) for r in site.connection.stacks(list(stacks))}) if stacks else []
        tables = [get_exp_log_part(site.connection, animal=m) for m in mice]
    else:
        tables = [site.exp_log()]
    wanted, out = set(stacks), {}
    for t in tables:
        status = t["rawdatastatus"] if "rawdatastatus" in t else [None] * len(t["stackid"])
        for stack, e, user, mouse, day, gone, s in zip(t["stackid"], t["expid"], t["pi"], t["animalid"], t["stackdate"], t["datadeleted"],
                                                       status, strict=True):
            if int(stack) in wanted:
                out[int(stack)] = _Recording(int(e), str(user), str(mouse), recorded_on(day), str(gone).strip().lower() in ("1", "1.0", "true"),
                                             str(s).strip() in ("2", "2.0"))
    return out


def _same(a: backup._File, b: backup._File) -> bool:
    """Whether two files are the same: size and time, and with another time the content at three places. Reads next to nothing."""
    if a.size != b.size:
        return False
    if abs(a.time_ns - b.time_ns) <= backup.SAME_TIME_S * 1e9:
        return True
    with open(a.path, "rb") as f, open(b.path, "rb") as g:
        for at in (0, a.size // 2, max(0, a.size - SAMPLE)):
            f.seek(at)
            g.seek(at)
            if f.read(SAMPLE) != g.read(SAMPLE):
                return False
    return True


def check(site: Site) -> Checked:
    """Is everything that is on the recording computers in the raw data (``check_backup.m``)? Of all users. Nothing is written.

    Compares name, size and time of each file, as MATLAB, and of files with another time some of the content. Light enough for
    computers that are recording. Files whose data were deleted according to the ExpLog are not missing.

    Raises
    ------
    ConnectionError
        The raw data folder cannot be reached.
    """
    if not site.raw_data_dir.is_dir():
        raise ConnectionError("the raw data folder cannot be reached, so nothing was checked")
    found, away = _listed(site, lambda folders: {f.path: f for folder in folders for f in _files(folder).values()})
    by_stack: dict[int, list[tuple[str, backup._File]]] = {}
    for computer, files in found.items():
        for f in files.values():
            by_stack.setdefault(backup.stack_of(f.path.name), []).append((computer, f))
    known = _in_exp_log(site, sorted(by_stack))
    on = lambda files: [c for c in found if any(c == computer for computer, _ in files)]
    unknown = {s: on(files) for s, files in sorted(by_stack.items()) if s not in known}
    of_exp: dict[int, list[int]] = {}
    for s in sorted(known):
        if not known[s].deleted:
            of_exp.setdefault(known[s].exp_id, []).append(s)
    server: dict[tuple[str, str], dict[str, backup._File]] = {}
    lacks, today = [], datetime.date.today()
    for e, stacks in of_exp.items():
        r = known[stacks[0]]
        if (r.user, r.mouse) not in server:
            folder = site.raw_data_dir / backup._folder(r.user, "user", stacks[0]) / backup._folder(r.mouse, "mouse", stacks[0])
            try:
                server[r.user, r.mouse] = _files(folder)
            except FileNotFoundError:
                server[r.user, r.mouse] = {}
        there = server[r.user, r.mouse]
        mine = [(c, f) for s in stacks for c, f in by_stack[s]]
        missing = [(c, f) for c, f in mine if f.path.name not in there and not (r.images_deleted and f.path.name.endswith(_chain._IMAGES))]
        differ = [(c, f) for c, f in mine if f.path.name in there and not _same(f, there[f.path.name])]
        if missing or differ:
            nothing = not any(backup.stack_of(name) in stacks for name in there)
            old = nothing and r.day is not None and (today - r.day).days > RECENT_DAYS
            lacks.append(Lack(e, r.user, r.mouse, on(missing + differ), sorted(f.path.name for _, f in missing),
                              sorted(f.path.name for _, f in differ), sum(f.size for _, f in missing), nothing, old))
    lacks.sort(key=lambda x: (x.user, x.mouse, x.exp_id))
    return Checked(list(found), away, len(known), sum(len(by_stack[s]) for s in known), lacks, unknown)
