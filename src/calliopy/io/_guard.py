"""No thread is stopped in the middle of changing a file.

A program that ends while it writes a file loses what it was about to save, and leaves the unfinished copy beside the file
(:func:`calliopy.io._whole.whole`). All functions
of :mod:`calliopy.io` that write a MAT-file or an HDF5 file do it within :func:`changing`. To end a thread that may write,
call :func:`stop_writing`, wait while :func:`is_writing`, and end the program: what the thread has begun to
write is finished then, and it begins nothing new.
"""

from __future__ import annotations

import threading
import weakref
from collections.abc import Iterator
from contextlib import contextmanager

__all__ = ["WritingStoppedError", "changing", "is_writing", "stop_writing"]

_lock = threading.Lock()
_depth: dict[threading.Thread, int] = {}  # threads that change a file now
_stopped: weakref.WeakSet[threading.Thread] = weakref.WeakSet()


class WritingStoppedError(RuntimeError):
    """This thread was stopped and must not begin to write a file."""


@contextmanager
def changing() -> Iterator[None]:
    """While a file is changed. Raises :class:`WritingStoppedError` in a thread that was stopped before."""
    me = threading.current_thread()
    with _lock:
        if me in _stopped and me not in _depth:
            raise WritingStoppedError("calliopy was told to stop this step: nothing was saved")
        _depth[me] = _depth.get(me, 0) + 1
    try:
        yield
    finally:
        with _lock:
            _depth[me] -= 1
            if not _depth[me]:
                del _depth[me]


def stop_writing(thread: threading.Thread) -> None:
    """From now on ``thread`` begins no file. What it is writing at the moment it can finish."""
    with _lock:
        _stopped.add(thread)


def is_writing(thread: threading.Thread) -> bool:
    """``thread`` is changing a file now."""
    with _lock:
        return thread in _depth
