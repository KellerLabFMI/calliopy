"""Folders in which calliopy must not change files.

Two rules, both for everything that runs in this Python process, whichever function writes:

- **Raw data** (:func:`protect_raw_data`): nothing is created, changed, renamed or deleted. This is
  always on for the raw data folder of a :class:`calliopy.app.Site` and for the one in the
  environment variable ``CALLIOPY_RAW_DATA_DIR``.
- **Existing files** (:func:`protect_existing`): new files can be made, but a file that calliopy did
  not make itself cannot be changed, replaced, renamed or deleted. For trying calliopy out on real data.

There are two exceptions: :func:`mark_for_deletion` adds ``-DELETE`` to the name of a raw file, and
:func:`new_raw_file` lets the backup (:mod:`calliopy.backup`) add a file that is not there yet.

A file that is read-only is not replaced either (:func:`check_write`), although the system would allow that on Linux.

A write that is refused raises :class:`ProtectedError` before anything has happened to the file.

There is no function that takes a protection away again. The check sits below all functions that write
(Python's audit events, and ``h5py.File``, which opens files without them). Other programs are not
stopped, also not those that calliopy starts.
"""

from __future__ import annotations

import atexit
import contextlib
import getpass
import json
import logging
import os
import re
import socket
import stat
import sys
import threading
import time
from collections.abc import Callable, Iterator
from functools import wraps

__all__ = ["ProtectedError", "check_write", "keep_changeable", "lock_files", "mark_for_deletion", "new_raw_file", "protect_existing", "protect_raw_data", "save_records"]

log = logging.getLogger(__name__)

RECORDS = "_calliopy_testing"
_OWN = (RECORDS, "_calliopy_chain")  # folders in which all files are calliopy's own; the second is that of calliopy.app.run_chain
"""Folder in a folder with protected files: which files calliopy has made there."""

DELETE = "-DELETE"
"""Added to the name of a raw file that can be deleted."""

_WRITES = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_MTIME_S = 2.0  # file servers round and delay it


class ProtectedError(PermissionError):
    """calliopy must not change this file."""


# ---------------------------------------------------------------------------------- paths
def _key(path: str) -> str:
    """One spelling for a path: absolute, upper and lower case as the system has it, servers without their domain."""
    return _server(os.path.normcase(os.path.abspath(path)))


def _server(path: str) -> str:
    """``\\\\server.some.where\\share`` and ``\\\\?\\UNC\\server\\share`` as ``\\\\server\\share``."""
    if path.startswith("\\\\"):
        path = re.sub(r"^\\\\\?\\(unc\\)?", lambda m: "\\\\" if m[1] else "", path)
        path = re.sub(r"^(\\\\[^\\.]*[a-z][^\\.]*)\.[^\\]*", r"\1", path)
    return path


def _keys(path: str) -> list[str]:
    """The path as it is written, and where it really is (links, network drives)."""
    keys = [_key(path)]
    with contextlib.suppress(OSError, ValueError):
        real = _key(os.path.realpath(path))
        if real not in keys:
            keys.append(real)
    return keys


def _roots(folder: str | os.PathLike) -> list[str]:
    text = os.path.abspath(os.fspath(folder))
    # a server that is switched off would hold this up for a long time
    return [_key(text)] if text.startswith("\\\\") else _keys(text)


def _below(key: str, root: str) -> str | None:
    """Path of ``key`` in ``root`` (``''`` for the folder itself), None when it is elsewhere."""
    if key == root:
        return ""
    start = root if root.endswith(os.sep) else root + os.sep
    return key[len(start):] if key.startswith(start) else None


# ---------------------------------------------------------------------------------- files that calliopy has made
def _stamp(path: str) -> tuple[int, float] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_size, st.st_mtime


class _Existing:
    """A folder whose existing files are protected, with the files made by calliopy.

    Each process writes a record of its own, one line for each state in which it left a file. A
    file counts as made by calliopy only in such a state: if another program has written it
    since, it is protected, unless calliopy has opened it there (:func:`keep_changeable`).
    """

    def __init__(self, folder: str | os.PathLike, only: str | os.PathLike | None = None):
        self.folder, self.roots = os.path.abspath(os.fspath(folder)), _roots(folder)
        self.only = None if only is None else _roots(only)
        self.records = os.path.join(self.folder, RECORDS)
        self.made: dict[str, set[tuple[int, float]]] = {}  # by path in the folder
        self.open: dict[str, str] = {}  # written by this process since the last save_records
        self.folders: set[str] = set()
        self.kept: set[str] = set()  # in whatever state they are
        self.file = os.path.join(self.records, f"{_who()}-{time.time_ns()}-{os.getpid()}.jsonl")
        self.read: dict[str, int] = {}

    def below(self, keys: list[str]) -> str | None:
        if self.only is not None and all(_below(k, r) is None for k in keys for r in self.only):
            return None
        return next((b for k in keys for r in self.roots if (b := _below(k, r)) is not None), None)

    def read_records(self) -> None:
        """What other processes have made; only what is new since the last time."""
        try:
            files = [e for e in os.scandir(self.records) if e.name.endswith(".jsonl")]
        except OSError:
            return
        for entry in files:
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                with open(entry.path, encoding="utf-8") as f:
                    f.seek(self.read.get(entry.name, 0))
                    lines = f.readlines()
                    self.read[entry.name] = f.tell()
                for line in lines:
                    item = json.loads(line)
                    if item.get("kept"):
                        self.kept.add(item["file"])
                        continue
                    self.made.setdefault(item["file"], set()).add((int(item["size"]), float(item["time"])))

    def ours(self, name: str, path: str) -> bool:
        if name in self.open or name in self.folders or name in self.kept:
            return True
        now = _stamp(path)

        def known():
            return now is not None and any(
                size == now[0] and abs(t - now[1]) <= _MTIME_S for size, t in self.made.get(name, ()))

        if known():
            return True
        self.read_records()
        return name in self.kept or known()

    def keep(self, name: str) -> None:
        if name not in self.kept:
            self.kept.add(name)
            self.write([json.dumps({"file": name, "kept": True}) + "\n"])

    def save(self) -> None:
        """Write down the state in which this process has left its files."""
        lines = []
        for name, path in list(self.open.items()):
            now = _stamp(path)
            if now is not None:
                self.made.setdefault(name, set()).add(now)
                lines.append(json.dumps({"file": name, "size": now[0], "time": now[1]}) + "\n")
            del self.open[name]
        self.write(lines)

    def write(self, lines: list[str]) -> None:
        if lines:
            try:
                os.makedirs(self.records, exist_ok=True)
                with open(self.file, "a", encoding="utf-8") as f:
                    f.writelines(lines)
            except OSError as err:
                log.warning("files made by calliopy cannot be noted down, and will be protected next time: %s", err)


def _who() -> str:
    try:
        return re.sub(r"\W+", "_", getpass.getuser())
    except Exception:  # noqa: BLE001 - no user name in the environment
        return "user"


# ---------------------------------------------------------------------------------- the check
_raw: list[str] = []
_existing: list[_Existing] = []
_locks: dict[str, Callable[[str], str]] = {}  # by folder: why a file in it is locked, "" if it is not
_lock = threading.RLock()
_marking = threading.local()  # .names: the one rename that mark_for_deletion is doing in this thread
_adding = threading.local()  # .names: the unfinished and the final name of the file that new_raw_file is adding in this thread
_installed = False


def _refuse_raw(path: str) -> None:
    raise ProtectedError(f"calliopy never writes to raw data: {path}")


def _is_added(path: str, folder: bool) -> bool:
    """``path`` is the unfinished file that :func:`new_raw_file` is adding, or a folder above it."""
    part, _ = getattr(_adding, "names", None) or (None, None)
    return part is not None and (not os.path.lexists(path) and _below(os.path.dirname(part), path) is not None if folder else path == part)


def _check(path: str, *, folder: bool = False, note: bool = True) -> None:
    """Raise ProtectedError if ``path`` must not be written.

    ``folder``: it is a folder. ``note``: the write happens now, so what is made belongs to calliopy.
    """
    if not _raw and not _existing:
        return
    path = os.path.abspath(path)
    keys = _keys(path)
    if any(_below(k, r) is not None for k in keys for r in _raw) and not _is_added(path, folder):
        _refuse_raw(path)
    for place in _existing:
        name = place.below(keys)
        if name is None or name.split(os.sep)[0] in _OWN:
            continue
        with _lock:
            if os.path.lexists(path) and not place.ours(name, path):
                what = "folder" if os.path.isdir(path) else "file"
                raise ProtectedError(
                    f"this {what} exists already: {path}. calliopy is set up to make new files here, "
                    "but it does not change those that it has not made itself, or that another program has changed since")
            if note and folder:
                place.folders.add(name)
            elif note:
                place.open[name] = path


def _text(path) -> str | None:
    """The path of an event as text; None for an open file (a number)."""
    if path is None or isinstance(path, int):
        return None
    return os.fsdecode(path)


def _at(path, dir_fd=-1) -> str | None:
    """The path of an event that may be relative to an open folder (not on Windows)."""
    path = _text(path)
    if path is not None and isinstance(dir_fd, int) and dir_fd >= 0 and not os.path.isabs(path):
        with contextlib.suppress(OSError):
            return os.path.join(os.readlink(f"/proc/self/fd/{dir_fd}"), path)
    return path


def _on_open(path, _mode, flags) -> None:
    if flags & _WRITES and (p := _text(path)) is not None:
        _check(p)


def _on_mkdir(path, _mode=0, dir_fd=-1) -> None:
    p = _at(path, dir_fd)
    if p is not None and not os.path.isdir(p):  # it fails by itself, as makedirs(exist_ok=True) expects
        _check(p, folder=True)


def _on_change(path, *args) -> None:
    """Deleting, permissions and times. The last number is the open folder, if there is one."""
    p = _at(path, args[-1] if args else -1)
    if p is not None:
        _check(p)


def _holds_protected(path: str) -> bool:
    """A protected folder is this one, or somewhere in it."""
    roots = [*_raw, *(r for place in _existing for r in place.roots)]
    return any(_below(r, k) is not None for k in _keys(path) for r in roots)


def _on_rename(source, target, source_fd=-1, target_fd=-1) -> None:
    a, b = _at(source, source_fd), _at(target, target_fd)
    if a is not None and b is not None and (a, b) == getattr(_adding, "names", None):
        if os.path.lexists(b):
            _refuse_raw(b)
        return
    if a is not None and b is not None and (a, b) != getattr(_marking, "names", None):
        if _holds_protected(a):
            raise ProtectedError(f"calliopy does not rename a folder with protected data: {a}")
        folder = os.path.isdir(a)
        _check(a, folder=folder)
        _check(b, folder=folder)


def _on_link(source, target, *_args) -> None:
    """A link in a protected folder is something new there; one to a file there is a way to write to it."""
    for p in (_text(source), _text(target)):
        if p is not None:
            _check(p)


def _on_rmtree(path, dir_fd=None) -> None:
    p = _at(path, -1 if dir_fd is None else dir_fd)
    if p is None:
        return
    if _holds_protected(p):
        raise ProtectedError(f"calliopy does not delete a folder with protected data: {p}")
    if any(_below(k, r) is not None for k in _keys(p) for r in (*_raw, *(r for e in _existing for r in e.roots))):
        for folder, _folders, files in os.walk(p):
            for name in (*files, ""):
                _check(os.path.join(folder, name) if name else folder, note=False)


def _on_copy(_source, target, *_args) -> None:
    if (p := _text(target)) is not None:
        _check(p)


_EVENTS: dict[str, Callable[..., None]] = {
    "open": _on_open, "os.mkdir": _on_mkdir, "os.rename": _on_rename, "os.link": _on_link, "os.symlink": _on_copy,
    "shutil.rmtree": _on_rmtree, "_winapi.CopyFile2": _on_copy,
    **dict.fromkeys(("os.remove", "os.rmdir", "os.chmod", "os.chown", "os.utime"), _on_change),
    **dict.fromkeys(("os.truncate", "os.setxattr", "os.removexattr"), lambda path, *_: _on_change(path)),
}


def _hook(event: str, args: tuple) -> None:
    on = _EVENTS.get(event)
    if on is not None:
        on(*args)


def _install() -> None:
    """Look at every write from now on. Python does not let this be taken away again."""
    global _installed
    if _installed:
        return
    _installed = True
    import h5py

    open_file = h5py.File.__init__

    @wraps(open_file)
    def checked(self, name, mode="r", *args, **kwargs):
        if mode != "r" and isinstance(name, (str, bytes, os.PathLike)):
            _check(os.fsdecode(name))
        open_file(self, name, mode, *args, **kwargs)

    h5py.File.__init__ = checked
    sys.addaudithook(_hook)
    atexit.register(save_records)


# ---------------------------------------------------------------------------------- for others
def protect_raw_data(*folders: str | os.PathLike) -> None:
    """From now on nothing in these folders can be created, changed, renamed or deleted."""
    with _lock:
        _install()
        _raw.extend(r for f in folders for r in _roots(f) if r not in _raw)


def protect_existing(folder: str | os.PathLike, *, only: str | os.PathLike | None = None) -> None:
    """From now on only files that calliopy has made can be changed in this folder.

    ``only``: a folder in it; what is elsewhere in ``folder`` can be changed.

    What calliopy makes is noted down in its folder :data:`RECORDS`, so that it can be changed later
    and by others too, for example the score sheet of a new mouse.
    """
    with _lock:
        _install()
        new = _Existing(folder, only)
        if not any(set(place.roots) & set(new.roots) and place.only in (None, new.only) for place in _existing):
            _existing.append(new)


def lock_files(folder: str | os.PathLike, why: Callable[[str], str]) -> None:
    """Existing files in ``folder`` for which ``why(path)`` gives a reason cannot be changed by the functions of calliopy.

    Unlike the two rules above, only :func:`check_write` asks for it, which all functions of calliopy that change adata files
    call: ``why`` may have to look into the ExpLog. A later ``why`` for the same folder replaces the earlier one.
    """
    with _lock:
        _locks.update(dict.fromkeys(_roots(folder), why))


def check_write(path: str | os.PathLike) -> None:
    """Raise :class:`ProtectedError` if ``path`` cannot be written, before a long calculation for it."""
    path = os.path.abspath(os.fspath(path))
    _check(path, note=False)
    if _locks and os.path.lexists(path):
        keys = _keys(path)
        for why in {w for root, w in list(_locks.items()) if any(_below(k, root) is not None for k in keys)}:
            if reason := why(path):
                raise ProtectedError(reason)
    with contextlib.suppress(FileNotFoundError):
        mode = os.stat(path).st_mode
        if stat.S_ISREG(mode) and not mode & stat.S_IWUSR:
            raise ProtectedError(f"{os.path.basename(path)} is locked (read-only). Metafiles are locked when a posting or a paper uses them: "
                                 "to change the data, make a new merged dataset")


def keep_changeable(path: str | os.PathLike) -> None:
    """Let another program change a file that calliopy has made, without protecting it afterwards.

    Call it before the file is opened in that program, for example a score sheet in Excel. Raises
    :class:`ProtectedError` if calliopy itself must not write ``path``.
    """
    check_write(path)
    path = os.path.abspath(os.fspath(path))
    with _lock:
        for place in _existing:
            name = place.below(_keys(path))
            if name is not None:
                place.keep(name)


def mark_for_deletion(path: str | os.PathLike) -> str:
    """Add ``-DELETE`` to the name of a raw file and return the new path. The file itself is not changed.

    This is all that calliopy can do to raw data. Not in a testing version.

    Raises
    ------
    ProtectedError
        Files are protected with :func:`protect_existing`, as in a testing version.
    FileExistsError
        There is a file with the new name already.
    ValueError
        It is not a file, or it is marked already.
    """
    path = os.path.abspath(os.fspath(path))
    if _existing:
        raise ProtectedError(f"the testing version of calliopy does not mark raw data for deletion: {path}")
    if not os.path.isfile(path) or os.path.islink(path) or path.endswith(DELETE):
        raise ValueError(f"not a file that can be marked for deletion: {path}")
    if os.path.lexists(path + DELETE):
        raise FileExistsError(f"there is already a file {path + DELETE}")
    _marking.names = (path, path + DELETE)
    try:
        os.rename(path, path + DELETE)
    finally:
        _marking.names = None
    return path + DELETE


@contextlib.contextmanager
def new_raw_file(path: str | os.PathLike) -> Iterator[str]:
    """Add a file to the raw data. Yields the name under which it has to be written; at the end it gets the name ``path``.

    Nothing that is there already is changed: an existing ``path`` is refused, before and after the writing. If the block
    raises, what was written is deleted. Only a file that an earlier, interrupted call on this computer left unfinished
    is written over; its name ends with ``.part``. Missing folders are made.

    Raises
    ------
    FileExistsError
        There is a file ``path``, or somebody has made one meanwhile.
    """
    path = os.path.abspath(os.fspath(path))
    part = f"{path}.{socket.gethostname()}.part"
    if getattr(_adding, "names", None):
        raise RuntimeError("another raw file is being added")
    if os.path.lexists(path):
        raise FileExistsError(f"there is already a file {path}")
    _adding.names = (part, path)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            yield part
            if os.path.lexists(path):
                raise FileExistsError(f"another program has made {path} meanwhile")
            os.rename(part, path)  # Windows refuses it too if there is such a file
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(part)
            raise
    finally:
        _adding.names = None


def save_records() -> None:
    """Note down the files that this process has made. Also done when Python ends."""
    with _lock:
        for place in _existing:
            place.save()

