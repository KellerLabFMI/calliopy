"""Changing a data file as a whole or not at all."""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from os import PathLike
from pathlib import Path

from ..protect import check_write
from ._guard import changing

__all__ = ["whole"]

_now = threading.local()  # .copies: path -> copy, of the files that this thread is changing
_MTIME_S = 2.0  # file servers round and delay the time of a file
_REPLACE_TRIES = 5  # a virus scanner or the file server can hold a file for a moment


@contextmanager
def whole(path: str | PathLike) -> Iterator[Path]:
    """Yield a copy of ``path`` to change; it takes the place of the file at the end.

    HDF5 changes a file in place, and one that is cut off there (crash, power or network failure) may be unreadable
    as a whole. So the copy is changed instead, in the same folder. If anything fails, the file is as it was.
    Within ``whole(path)``, another ``whole(path)`` of the same thread gets the same copy.

    Raises
    ------
    calliopy.protect.ProtectedError
        ``path`` must not be changed.
    PermissionError
        Another program has the file open (Windows).
    RuntimeError
        Another program has changed the file meanwhile.
    """
    path = Path(path)
    copies = _now.__dict__.setdefault("copies", {})
    key = os.path.abspath(path)
    if key in copies:
        yield copies[key]
        return
    with changing():
        check_write(path)
        before = path.stat()
        fd, name = tempfile.mkstemp(suffix=".tmp", prefix=f".{path.stem}_", dir=path.parent)
        os.close(fd)
        copy = Path(name)
        try:
            shutil.copyfile(path, copy)
            copies[key] = copy
            try:
                yield copy
            finally:
                del copies[key]
            with copy.open("r+b") as f:
                os.fsync(f.fileno())  # all of it is on the disk before the old file goes
            if _changed(before, path.stat()):
                raise RuntimeError(f"{path.name} was changed by another program at the same time. Nothing was saved; try again")
            _replace(copy, path)
        except BaseException:
            copy.unlink(missing_ok=True)
            raise


def _changed(before: os.stat_result, now: os.stat_result) -> bool:
    return now.st_size != before.st_size or abs(now.st_mtime - before.st_mtime) > _MTIME_S


def _replace(copy: Path, path: Path) -> None:
    for left in reversed(range(_REPLACE_TRIES)):
        try:
            os.replace(copy, path)
            return
        except PermissionError as err:
            if not left:
                raise PermissionError(f"{path.name} is open in another program or cannot be written. Nothing was saved: {err}") from err
            time.sleep(0.2)
