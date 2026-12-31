"""Jobs of the calliopy window: long steps that run one after the other beside it (new in Python).

A job is one step (Register data, Calculate activity, ...) on some experiments. :class:`JobList` runs the
jobs in one thread, one experiment after the other, and estimates how long they take: from the size of
the raw files and the speed that was measured on the last experiments of the same kind. Nothing here
uses Qt.
"""

from __future__ import annotations

import datetime
import logging
import subprocess
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ..dataviewer import follow_opening
from ..io._guard import is_writing, stop_writing
from ._dispatch import ExpResult

__all__ = ["Job", "JobList", "ViewerOpening", "duration_text"]

log = logging.getLogger(__name__)

WAITING, RUNNING, DONE, STOPPED, FAILED = "waiting", "running", "done", "stopped", "failed"

FIRST_SPEED = {"register": 5e-9, "new registration": 1.3e-8}
"""Seconds per byte before anything was measured on this computer: a two-photon recording of 24 GB on a file server took 111 s.
A new registration of as much was estimated from made-up data."""
SAVES_NOTHING = {"new registration"}
"""Kinds of jobs that change no file: they count for the speed if they have a result."""
OTHER_SPEED = 2.0
"""Factor between two speeds above which the new one counts alone: the code, the file server or the recordings have changed."""


def duration_text(seconds: float | None) -> str:
    """``'12 min'``, ``'1 h 20 min'``, or ``'time unknown'`` for None."""
    if seconds is None:
        return "time unknown"
    minutes = max(1, round(seconds / 60))
    hours, minutes = divmod(minutes, 60)
    return " ".join(f"{n} {unit}" for n, unit in ((hours, "h"), (minutes, "min")) if n)


@dataclass(eq=False)
class Job:
    """One step on some experiments.

    ``run(exp_id)`` does the work and returns the results of that experiment, or raises. ``kind``: jobs of
    the same kind have the same speed. ``whose``: animal or project, for the list. ``sizes(exp_ids)`` gives
    the bytes to read per experiment, 0 where nothing is left to do. ``path_of(exp_id)`` is the file that
    the step changes: only an experiment that changed it counts for the speed, see also ``SAVES_NOTHING``. ``done(results)`` is for the window.
    """

    title: str
    kind: str
    exp_ids: list[int]
    run: Callable[[int], Sequence[ExpResult]]
    whose: str = ""
    stop_on_error: bool = True
    sizes: Callable[[Sequence[int]], Mapping[int, int]] | None = None
    path_of: Callable[[int], Path] | None = None
    done: Callable[[list[ExpResult]], None] | None = None
    state: str = WAITING
    stopping: bool = False
    results: list[ExpResult] = field(default_factory=list)
    n_done: int = 0
    began: float = 0.0
    """When the present experiment began (``time.monotonic``)."""
    ended: datetime.datetime | None = None
    size_of: Mapping[int, int] = field(default_factory=dict)

    @property
    def active(self) -> bool:
        """Waiting or running."""
        return self.state in (WAITING, RUNNING)

    @property
    def left(self) -> list[int]:
        """Experiments that are not finished, the present one first."""
        return self.exp_ids[self.n_done:] if self.active else []


class ViewerOpening:
    """A data viewer that opens, for the list of jobs. It does not wait for the jobs: the viewer is a program of its own."""

    title = "Data viewer"
    stopping = False

    def __init__(self, exp_id: int):
        self.exp_ids = [exp_id]
        self.viewer: subprocess.Popen | None = None
        self.what, self.percent = "Starting", None
        self.ended = False
        self.error: Exception | None = None

    def follow(self) -> None:
        """Until the viewer closes, take over how far it is."""
        def tell(what, percent):
            self.what, self.percent, self.ended = what or self.what, percent, what is None

        opened = follow_opening(self.viewer.stdout, tell)
        code = self.viewer.wait()
        if code and not opened:
            self.error = RuntimeError(f"the data viewer did not open (exit code {code}); the reason is in the console")
        self.ended = True

    def stop(self) -> None:
        """Close the viewer."""
        if self.viewer is not None:
            self.viewer.stdin.close()


class JobList:
    """Runs jobs one after the other in a thread of its own.

    Parameters
    ----------
    tell : callable
        ``tell(job)`` after a job has ended. It is called in the thread of the jobs.
    speeds : dict
        Seconds per byte for each kind of job. Changed while jobs run; keep it for the next time.
    threaded : bool
        False: :meth:`add` runs the job and returns afterwards (tests).
    """

    def __init__(self, tell: Callable[[Job], None], speeds: dict[str, float] | None = None, *, threaded: bool = True):
        self.tell, self.threaded = tell, threaded
        self.speeds = {} if speeds is None else speeds
        self.jobs: list[Job] = []  # in the order in which they were added
        self._lock = threading.Lock()
        self._works = False
        self._thread: threading.Thread | None = None  # in which the jobs run

    # ------------------------------------------------------------------ list
    def active(self) -> list[Job]:
        """The running job and the waiting ones, in the order in which they run."""
        with self._lock:
            return [j for j in self.jobs if j.active]

    @property
    def works(self) -> bool:
        """Some job runs or waits, or ``tell`` was not called yet for one that has ended."""
        with self._lock:
            return self._works

    def held(self, exp_ids: Iterable[int], kind: str | None = None) -> dict[int, str]:
        """Those of ``exp_ids`` that a running or waiting job (of this ``kind``) still has, with its title."""
        left = {e: j.title for j in self.active() if kind in (None, j.kind) for e in j.left}
        return {int(e): left[int(e)] for e in exp_ids if int(e) in left}

    def add(self, job: Job) -> None:
        """Put a job at the end of the list; it starts when those before it have ended."""
        with self._lock:
            self.jobs.append(job)
            start, self._works = not self._works, True
        if not self.threaded:
            self._measure(job)
            self._work()
            return
        threading.Thread(target=self._measure, args=(job,), name="calliopy-sizes", daemon=True).start()
        if start:
            self._thread = threading.Thread(target=self._work, name="calliopy-jobs", daemon=True)
            self._thread.start()

    def remove(self, job: Job) -> None:
        """Take a job off the list. One that runs stops after the present experiment and stays in the list."""
        with self._lock:
            if job.state == RUNNING:
                job.stopping = True
            elif job in self.jobs:
                self.jobs.remove(job)

    def stop(self) -> None:
        """Take all jobs off the list, before calliopy ends. A file that is being saved is finished (:meth:`saving`);
        after that the running job saves nothing more, also not the present experiment."""
        for job in reversed(self.active()):
            self.remove(job)
        if self._thread is not None:
            stop_writing(self._thread)

    def saving(self) -> bool:
        """The running job is changing a file now."""
        return self._thread is not None and is_writing(self._thread)

    def forget_ended(self, keep: int) -> None:
        """Leave only the last ``keep`` jobs that have ended."""
        with self._lock:
            ended = [j for j in self.jobs if not j.active]
            for job in ended[:max(0, len(ended) - keep)]:
                self.jobs.remove(job)

    # ------------------------------------------------------------------ work
    def _measure(self, job: Job) -> None:
        if job.sizes is not None:
            try:
                job.size_of = dict(job.sizes(job.exp_ids))
            except Exception as err:  # noqa: BLE001 - only the time is not known then
                log.debug("sizes of the raw files of %s: %s", job.title, err)

    def _next(self) -> Job | None:
        with self._lock:
            job = next((j for j in self.jobs if j.state == WAITING), None)
            if job is None:
                self._works = False
            else:
                job.began, job.state = time.monotonic(), RUNNING
            return job

    def _work(self) -> None:
        while (job := self._next()) is not None:
            error = None
            for exp_id in job.exp_ids:
                if job.stopping or (error is not None and job.stop_on_error):
                    break
                job.began, before = time.monotonic(), self._stamp(job, exp_id)
                try:
                    results = list(job.run(exp_id) or [])
                except Exception as err:  # noqa: BLE001 - shown in the window
                    results = [ExpResult(exp_id, (), None, err)]
                error = next((r.error for r in results if r.error is not None), None)
                if error is None and (bool(results) if job.kind in SAVES_NOTHING else self._stamp(job, exp_id) != before):
                    self._learn(job, exp_id, time.monotonic() - job.began)
                job.results += results
                job.n_done += 1
            job.ended = datetime.datetime.now()
            job.state = (STOPPED if job.n_done < len(job.exp_ids) and job.stopping else
                         FAILED if any(r.error is not None for r in job.results) else DONE)
            self.tell(job)

    @staticmethod
    def _stamp(job: Job, exp_id: int):
        try:
            return job.path_of(exp_id).stat().st_mtime_ns if job.path_of else None
        except (OSError, LookupError):
            return None

    # ------------------------------------------------------------------ time
    def _learn(self, job: Job, exp_id: int, seconds: float) -> None:
        size = job.size_of.get(exp_id, 0)
        if size > 0:
            new = seconds / size
            old = self.speeds.get(job.kind, new)
            similar = old / OTHER_SPEED <= new <= old * OTHER_SPEED
            self.speeds[job.kind] = (old + new) / 2 if similar else new

    def _expected(self, job: Job, exp_id: int) -> float | None:
        size, speed = job.size_of.get(exp_id), self.speeds.get(job.kind, FIRST_SPEED.get(job.kind))
        if size == 0:
            return 0.0
        return None if size is None or speed is None else size * speed

    def time_left(self, job: Job) -> float | None:
        """Seconds until ``job`` is done, with all that run before it; None if that is not known."""
        total = 0.0
        for j in self.active():
            exp_ids = j.left[:1] if j.stopping else j.left
            for i, e in enumerate(exp_ids):
                expected = self._expected(j, e)
                if expected is None:
                    return None
                if i == 0 and j.state == RUNNING:
                    expected = max(0.0, expected - (time.monotonic() - j.began))
                total += expected
            if j is job:
                break
        return total
