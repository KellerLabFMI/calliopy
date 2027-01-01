"""Copy new recordings into the backup, and check that they are in it (``primary_backup.m``, ``check_backup.m``, ``01_DataManagement``).

The person who has recorded starts it, usually with a button of the acquisition program, when the recordings of the day are done.
Nothing here starts by itself.

    <destination>/<user>/<mouse>/S1-T350012_ch525.wid        all files of a recording beside each other

- A recording is only read. In the backup only files are added: nothing is written over, renamed or deleted, neither here nor there.
- A file is copied under another name (``.part``), compared with the original, and only then gets its own name. So a file with its own
  name is complete.
- User and mouse are those of the ExpLog. A stack that is not in it is not copied, and is reported.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from .explog import get_exp_log, get_exp_log_part
from .explog._client import is_client
from .protect import DELETE, new_raw_file

__all__ = ["add_raw_file", "check_backup", "files_of_stacks", "primary_backup", "stack_of"]

CHUNK = 4 << 20
SAME_TIME_S = 2.0  # some file servers keep the time of a file only to 2 s
_STACK = re.compile(r"[A-Za-z0-9-]*[A-Za-z-](\d+)(?=[._])")  # S1-T350012_ch525.wid, S1-T350012.lvd
_UNFINISHED = (".part", ".partial", ".tmp")
_NO_FOLDER = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

logger = logging.getLogger(__name__)
Log = Callable[[str, str], Any]
Progress = Callable[[float], Any]


class _Place(NamedTuple):
    folder: Path  # <user>/<mouse>
    deleted: bool  # the ExpLog says that the data were deleted


class _File(NamedTuple):
    path: Path
    size: int
    time_ns: int


# ---------------------------------------------------------------------------------- what, and where to
def stack_of(name: str) -> int | None:
    """The stack ID in the name of a recorded file; None if it is no finished file of a recording."""
    m = _STACK.match(name)
    return int(m[1]) if m and not name.endswith(_UNFINISHED) else None


def files_of_stacks(folders: Iterable[str | os.PathLike], stacks: Iterable[int]) -> dict[int, list[Path]]:
    """The files of stacks in folders with recorded data, by stack ID; subfolders are not searched.

    The names begin with a prefix and the stack ID (``S1-T350012_ch525.wid``). Unfinished files are left out. MATLAB took every
    file with the number anywhere in its name.
    """
    wanted: dict[int, list[Path]] = {int(s): [] for s in stacks}
    for folder in folders:
        for entry in os.scandir(folder):
            if (stack := stack_of(entry.name)) in wanted and entry.is_file():
                wanted[stack].append(Path(entry.path))
    return {s: sorted(files) for s, files in wanted.items()}


def _recorded(data_paths: Any) -> list[str]:
    """The folders of this computer in the acquisition program's list (a JSON file), or the folders themselves."""
    if not isinstance(data_paths, (str, os.PathLike)):
        return [os.fspath(f) for f in data_paths]
    if Path(data_paths).is_dir():
        return [os.fspath(data_paths)]
    programs = json.loads(Path(data_paths).read_text(encoding="utf-8"))["programs"]
    return list(dict.fromkeys(f["path"] for p in programs if p.get("here") for f in p["folders"]))


def _folder(name: str, what: str, stack: int) -> str:
    name = re.sub(r"\s+", "", name)  # as MATLAB
    if not name or name.strip(".") == "" or _NO_FOLDER.search(name):
        raise ValueError(f"stack {stack}: {name!r} is no {what} that can be the name of a folder")
    return name


def _places(connection: Any, stacks: Sequence[int]) -> dict[int, _Place]:
    """User and mouse of each stack that is in the ExpLog."""
    if is_client(connection):
        experiments = sorted({int(row["expid"]) for row in connection.stacks(list(stacks))})
        tables = [get_exp_log_part(connection, exp_id=e) for e in experiments]
    else:
        tables = [get_exp_log(connection=connection)]
    wanted, out = set(stacks), {}
    for t in tables:
        deleted = [str(v).strip().lower() in ("1", "1.0", "true") for v in np.asarray(t["datadeleted"], dtype=object)]
        for stack, user, mouse, gone in zip(t["stackid"], t["pi"], t["animalid"], deleted, strict=True):
            if int(stack) in wanted:
                place = Path(_folder(str(user), "user", int(stack)), _folder(str(mouse), "mouse", int(stack)))
                out[int(stack)] = _Place(place, gone)
    return out


class _Work:
    """What both functions begin with: files, places, destinations."""

    def __init__(self, what, data_paths, stacks, destinations, files, exp_log, who, log, progress):
        self.log = log or (lambda level, text: logger.log({"ERROR": 40, "WARN": 30}.get(level, 20), text))
        self._progress, self._done, self._all = progress or (lambda part: None), 0, 0
        self.stacks = sorted({int(s) for s in stacks})
        self.good = dict.fromkeys(self.stacks, False)
        self.destinations = [Path(d) for d in destinations]
        if not self.destinations:
            raise ValueError(f"no backup folder is given, nothing was {what}")
        for d in self.destinations:
            if not d.is_dir():  # never made here: the server may be away
                raise FileNotFoundError(f"the backup folder cannot be reached: {d}. Nothing was {what}")
        if exp_log is None and who is None:
            raise ValueError("neither the ExpLog nor the user and mouse of each stack is given")
        found = files_of_stacks(_recorded(data_paths), self.stacks) if files is None else {int(s): [Path(p) for p in f] for s, f in files.items()}
        self.files = {s: [_look(p) for p in found.get(s, ())] for s in self.stacks}
        if exp_log is not None:
            self.places = _places(exp_log, self.stacks)
        else:
            self.places = {int(s): _Place(Path(_folder(str(u), "user", s), _folder(str(m), "mouse", s)), False)
                           for s, (u, m) in who.items() if int(s) in self.good}
        self.todo = []
        for s in self.stacks:
            if not self.files[s]:
                self.log("WARN", f"Stack {s}: no files here")
            elif s not in self.places:
                self.log("ERROR", f"Stack {s}: not in the ExpLog, so it was not {what}. Export the lab notes, then start again")
            else:
                names = [f.path.name.lower() for f in self.files[s]]
                if twice := sorted({n for n in names if names.count(n) > 1}):
                    self.log("ERROR", f"Stack {s}: two files with the same name, so it was not {what}: {', '.join(twice)}")
                    continue
                self.todo.append(s)

    def begin(self, size: int) -> None:
        self._all = size

    def step(self, size: int) -> None:
        self._done += size
        self._progress(min(1.0, self._done / self._all) if self._all else 1.0)


def _look(path: Path) -> _File:
    st = os.stat(path)
    return _File(path, st.st_size, st.st_mtime_ns)


def _size(n: float) -> str:
    return f"{n / 1e9:,.1f} GB" if n >= 1e8 else f"{n / 1e6:,.1f} MB"


def _hash(path: str | os.PathLike, step: Callable[[int], None]) -> str:
    h = hashlib.blake2b()
    with open(path, "rb") as f:
        while data := f.read(CHUNK):
            h.update(data)
            step(len(data))
    return h.hexdigest()


def _unlike(file: _File, there: Path, whole: bool, step: Callable[[int], None]) -> str:
    """How the file in the backup differs from the one here, empty if it does not."""
    st = there.stat()
    if st.st_size != file.size:
        return f"it has {st.st_size:,} bytes in the backup, {file.size:,} here"
    if not whole and abs(st.st_mtime_ns - file.time_ns) <= SAME_TIME_S * 1e9:
        return ""
    return "" if _hash(file.path, step) == _hash(there, step) else "it has the same size but another content in the backup"


def _in_backup(target: Path) -> Path | None:
    """The file in the backup, also if it is marked for deletion there."""
    return next((p for p in (target, target.with_name(target.name + DELETE)) if p.exists()), None)


# ---------------------------------------------------------------------------------- backup
def primary_backup(data_paths: str | os.PathLike | Iterable[str | os.PathLike], stacks: Iterable[int], destinations: Iterable[str | os.PathLike], *,
                   files: Mapping[int, Iterable[str | os.PathLike]] | None = None, exp_log: Any = None,
                   who: Mapping[int, tuple[str, str]] | None = None, whole: bool = True, log: Log | None = None,
                   progress: Progress | None = None) -> dict[int, bool]:
    """Copy the files of recordings into each destination (``primary_backup.m``, ``01_DataManagement``).

    Parameters
    ----------
    data_paths
        Folders with recorded data on this computer, or the JSON file in which the acquisition program lists them
        (``{"programs": [{"here": true, "folders": [{"path": ...}]}]}``). Used only without ``files``.
    stacks
        Stack IDs to copy.
    destinations
        Folders of the backup. They must exist; the folders ``<user>/<mouse>`` in them are made.
    files
        All files of each stack. Without it they are looked for by their names in ``data_paths`` (:func:`files_of_stacks`).
    exp_log
        Connection or client for :mod:`calliopy.explog`: user (``pi``) and mouse of each stack. Only stacks in the ExpLog are copied.
    who
        Without ``exp_log``: ``{stack: (user, mouse)}``.
    whole
        Read each copy again and compare its checksum with that of the original. False: only the sizes.
    log, progress
        Get ``(level, text)`` with the level INFO, OK, WARN or ERROR, and the part that is done, 0 to 1.

    Returns
    -------
    dict
        For each stack: whether all of its files are in every destination.

    Raises
    ------
    FileNotFoundError
        A destination cannot be reached. Nothing was copied.
    OSError
        There is not enough space. Nothing was copied.

    Differences from MATLAB
    -----------------------
    - Takes stacks and folders; MATLAB took a project and experiments, with the folders of the project definition, and asked
      whether they are right.
    - A copy is written under another name first and compared by default. MATLAB compared only if asked to, and a copy that was
      cut off kept its name and was taken for complete the next time.
    - A file in the backup with the same name is compared with the one here; another content is an error. MATLAB skipped it with a warning.
    - Files are found by the stack ID at the beginning of the name. MATLAB took each file with the number anywhere in its name.
    - Data that are deleted according to the ExpLog are not copied again.
    - Space is needed only for files that are not there yet. No mail is sent.
    """
    w = _Work("copied", data_paths, stacks, destinations, files, exp_log, who, log, progress)
    for s in [s for s in w.todo if w.places[s].deleted]:
        w.log("WARN", f"Stack {s}: its data are deleted according to the ExpLog, so it was not copied")
        w.todo.remove(s)
    jobs = [(s, f, d / w.places[s].folder / f.path.name) for s in w.todo for d in w.destinations for f in w.files[s]]
    new = [(f, target) for _, f, target in jobs if _in_backup(target) is None]
    for d in w.destinations:
        need, free = sum(f.size for f, target in new if target.is_relative_to(d)), shutil.disk_usage(d).free
        w.log("INFO", f"To copy to {d}: {_size(need)}, {_size(free)} free")
        if need > free:
            raise OSError(f"not enough space in {d}: {_size(need)} to copy, {_size(free)} free. Nothing was copied")
    w.begin(sum(f.size for f, _ in new) * (2 if whole else 1))
    bad: dict[int, int] = dict.fromkeys(w.todo, 0)
    copied = dict(bad)
    for s, f, target in jobs:
        try:
            there = _in_backup(target)
            if there is not None:
                if why := _unlike(f, there, False, lambda n: None):
                    raise ValueError(f"{why}. It was not replaced: {there}")
                continue
            _copy(f, target, whole, w.step)
            copied[s] += 1
            w.log("OK", f"{f.path.name}: copied{' and compared' if whole else ''}, {_size(f.size)}")
        except (OSError, ValueError) as err:
            bad[s] += 1
            w.log("ERROR", f"{f.path.name}: not in the backup. {err}")
            if not any(d.is_dir() for d in w.destinations if target.is_relative_to(d)):
                raise ConnectionError(f"the backup folder cannot be reached any more: {err}") from err
    for s in w.todo:
        w.good[s] = not bad[s]
        n = len(w.files[s]) * len(w.destinations)
        w.log("ERROR" if bad[s] else "OK", f"Stack {s}, {w.places[s].folder.as_posix()}: {copied[s]} copied, {n - copied[s] - bad[s]} there already"
              + (f", {bad[s]} with an error" if bad[s] else ""))
    _sum_up(w)
    return w.good


def _copy(file: _File, target: Path, whole: bool, step: Callable[[int], None]) -> None:
    h = hashlib.blake2b()
    with new_raw_file(target) as part:
        with open(file.path, "rb") as f, open(part, "wb") as g:
            while data := f.read(CHUNK):
                h.update(data)
                g.write(data)
                step(len(data))
            g.flush()
            os.fsync(g.fileno())
        if _look(file.path) != file:
            raise ValueError("It was written to meanwhile. Start again when the recording has ended")
        if os.stat(part).st_size != file.size or whole and _hash(part, step) != h.hexdigest():
            raise ValueError("The copy is not the same as the original and was deleted. Start again")
        os.utime(part, ns=(file.time_ns, file.time_ns))


def _sum_up(w: _Work) -> None:
    left = [s for s, good in w.good.items() if not good]
    w.log("WARN" if left else "OK", f"{len(w.good) - len(left)} of {len(w.good)} stacks are completely in the backup"
          + (f". Not complete: {', '.join(map(str, left))}" if left else ""))


# ---------------------------------------------------------------------------------- check
def check_backup(data_paths: str | os.PathLike | Iterable[str | os.PathLike], stacks: Iterable[int], destinations: Iterable[str | os.PathLike], *,
                 files: Mapping[int, Iterable[str | os.PathLike]] | None = None, exp_log: Any = None,
                 who: Mapping[int, tuple[str, str]] | None = None, whole: bool = True, log: Log | None = None,
                 progress: Progress | None = None) -> dict[int, bool]:
    """Compare the files of recordings with those in the backup (part of ``check_backup.m``, ``01_DataManagement``). Nothing is written.

    Parameters and return value are those of :func:`primary_backup`. ``whole``: compare the content; otherwise sizes and times, and
    the content only of files whose times differ.

    Differences from MATLAB
    -----------------------
    - Looks from the files on this computer: is each of them in every destination, and the same? What MATLAB found by going through
      all storage places is not done: too many copies, data of another mouse's folder, data that should be deleted, and
      ``.bin`` files that are too small for their ``.lvd``.
    """
    w = _Work("checked", data_paths, stacks, destinations, files, exp_log, who, log, progress)
    w.begin(2 * len(w.destinations) * sum(f.size for s in w.todo for f in w.files[s]) if whole else 0)
    for s in w.todo:
        wrong = 0
        for target, f in [(d / w.places[s].folder / f.path.name, f) for d in w.destinations for f in w.files[s]]:
            there = _in_backup(target)
            try:
                why = "it is missing in the backup" if there is None else _unlike(f, there, whole, w.step)
            except OSError as err:
                why = f"it could not be compared: {err}"
            if why:
                wrong += 1
                w.log("ERROR", f"{f.path.name}: {why} ({target.parent})")
        w.good[s] = not wrong
        if not wrong:
            w.log("OK", f"Stack {s}, {w.places[s].folder.as_posix()}: {len(w.files[s])} files, all in the backup")
    _sum_up(w)
    return w.good


# ---------------------------------------------------------------------------------- a single file under another name
def add_raw_file(source: str | os.PathLike, target: str | os.PathLike) -> bool:
    """Copy one file into the raw data as ``target``, compare the copy with ``source``, and only then give it its name (new in Python).

    For files that come from elsewhere and have to be renamed. True: it was copied. False: the same file was there already, for example
    from an attempt that was interrupted later. ``source`` is only read.

    Raises
    ------
    FileExistsError
        There is another file with this name. It is not changed.
    ValueError
        ``source`` was written to meanwhile, or the copy is not the same. There is no ``target`` then.
    """
    file, target = _look(Path(source)), Path(target)
    if (there := _in_backup(target)) is not None:
        if why := _unlike(file, there, False, lambda n: None):
            raise FileExistsError(f"{there} is another file ({why.replace('in the backup', 'there')}). It was not replaced")
        return False
    _copy(file, target, True, lambda n: None)
    return True
