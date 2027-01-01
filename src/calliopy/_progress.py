"""How far a long calculation is, for whoever runs it.

A calculation calls :func:`report` with the share that is done. Nothing happens unless the one who started it
listens with :func:`following`, in the same thread. The functions in between need no argument for it.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager

__all__ = ["following", "part", "report"]

_here = threading.local()


@contextmanager
def following(tell: Callable[[float], None]) -> Iterator[None]:
    """Within this, ``tell(share)`` is called with what this thread reports, 0 to 1."""
    before = getattr(_here, "tell", None)
    _here.tell = tell
    try:
        yield
    finally:
        _here.tell = before


def report(share: float) -> None:
    """This share (0 to 1) of the calculation is done."""
    tell = getattr(_here, "tell", None)
    if tell is not None:
        tell(share)


@contextmanager
def part(begin: float, end: float) -> Iterator[None]:
    """What is reported within this is the part from ``begin`` to ``end`` of the whole."""
    tell = getattr(_here, "tell", None)
    if tell is None:
        yield
        return
    with following(lambda share: tell(begin + share * (end - begin))):
        yield
