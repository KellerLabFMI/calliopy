"""A window that reads, calculates and writes in a thread of its own, so that it can be used meanwhile."""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import Any

from PySide6.QtCore import QTimer

from .. import _qt as qt
from ..labstyle import ProblemStrip, StatusDot

log = logging.getLogger("calliopy.roiquest")


class WorkWindow(qt.Window):
    """A window with ``state`` and ``problems``. One thing after the other is done beside it; ``threaded`` = False: before :meth:`work` returns (tests)."""

    state: StatusDot
    problems: ProblemStrip

    def __init__(self, title: str, threaded: bool):
        super().__init__(title)
        self.threaded = threaded
        self._pool = ThreadPoolExecutor(1, "roiquest")
        self._waiting: list[tuple[Future, Callable[[Any], None], str, Callable[[], None]]] = []
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self.poll)

    def work(self, fn: Callable[[], Any], done: Callable[[Any], None], what: str, over: Callable[[], None] = lambda: None) -> None:
        """Run ``fn`` in a thread, then ``over()``, and ``done(result)`` if there was no error, here."""
        if not self.threaded:
            try:
                result = fn()
            except Exception as err:  # noqa: BLE001 - shown
                over()
                self.problem(what, err)
            else:
                over()
                done(result)
            return
        self._waiting.append((self._pool.submit(fn), done, what, over))
        self.state.set_status("active", what)

    def poll(self) -> None:
        for job in [j for j in self._waiting if j[0].done()]:
            self._waiting.remove(job)
            future, done, what, over = job
            over()
            if (err := future.exception()) is not None:
                self.problem(what, err)
            else:
                done(future.result())
        self.show_state()

    def finish_work(self) -> None:
        """Return when nothing is being done any more."""
        while self._waiting:
            wait([job[0] for job in self._waiting])
            self.poll()

    def stop_work(self) -> None:
        """What has not begun is not done any more."""
        self._timer.stop()
        self._pool.shutdown(wait=False, cancel_futures=True)

    def problem(self, what: str, err: Exception | str) -> None:
        """An error that stays until it is acknowledged."""
        log.error("ROIs, %s: %s", what, err, exc_info=err if isinstance(err, Exception) else None)
        self.problems.add(f"{what}: {err}")

    def show_state(self) -> None:
        """Say what is being done, or what state the work is in."""
        raise NotImplementedError
