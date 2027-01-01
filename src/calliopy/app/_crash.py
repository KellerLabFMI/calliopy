"""What calliopy was doing when its window stopped responding, or when it closed by itself.

While calliopy is open it has three files in a folder of this computer, and they are deleted when it is closed as usual:

  <computer>_<process>.open    held open by this process, so that another one sees that it is still there
  <computer>_<process>.json    who uses it, its version, and the last steps
  <computer>_<process>.txt     where each thread was, written by :mod:`faulthandler` when the window stood still
                               for ``STILL_S`` or the program was ended by an error in compiled code

Files that are left over are from a calliopy that did not close as usual: :func:`left_over` reads them at the next start.

The window calls :meth:`Watch.beat` every second. So only the window counts, and not how long something takes in another
thread. ``faulthandler`` writes from a thread without Python, also while compiled code lets no other Python code run.
Nothing here uses Qt.
"""

from __future__ import annotations

import contextlib
import datetime
import faulthandler
import json
import logging
import os
import re
import socket
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from . import _report as report

__all__ = ["CRASH", "Crash", "Watch", "left_over", "on_console_closed"]

log = logging.getLogger(__name__)

CRASH = "crash"
"""Kind of an entry in the log of a person, beside those of :mod:`calliopy.app._userfiles`."""
STILL_S = 5.0
"""Seconds without an answer of the window until the threads are written down: Windows calls it "Not responding" then, and some
people close it."""
FROZEN_S = 20.0
"""Seconds that count as a freeze if the window goes on afterwards."""
ALIVE_S = 60.0  # how often the time of the .json file is set: until then calliopy was there
FROZE, CLOSED, RESTARTED = "stopped responding", "closed by itself", "was open when the computer was restarted"
_THREAD = re.compile(r"^(Current thread|Thread) 0x([0-9a-fA-F]+)")
_FRAME = re.compile(r'^  File "(.*)", line (\d+|\?\?\?) in (.*)$')
_IDLE = ("python/threading.py", "python/queue.py", "python/selectors.py")


def _awake() -> float:
    """Seconds of a clock that stands still while the computer sleeps."""
    if sys.platform == "win32":
        import ctypes

        now = ctypes.c_uint64()
        if ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(now)):
            return now.value / 1e7
    return time.monotonic()  # on Linux it does


def _started() -> float:
    """When the computer was started, as ``time.time()``."""
    if sys.platform == "win32":
        import ctypes

        ask = ctypes.windll.kernel32.GetTickCount64
        ask.restype = ctypes.c_uint64
        return time.time() - ask() / 1000
    return time.time() - time.clock_gettime(getattr(time, "CLOCK_BOOTTIME", time.CLOCK_MONOTONIC))


def _lock(file: IO) -> bool:
    """Hold ``file`` until it is closed or the process ends; False when another one holds it."""
    try:
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def on_console_closed(call: Callable[[], None]) -> Any:
    """``call()`` when the person closes the black window that calliopy was started from, signs out or shuts down (Windows).
    Windows ends the program right after it. Returns what has to be kept as long as calliopy is open."""
    import ctypes

    def handler(event: int) -> bool:
        if event in (2, 5, 6):  # CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT
            call()
        return False

    kept = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint32)(handler)
    ctypes.windll.kernel32.SetConsoleCtrlHandler(kept, True)
    return kept


# ---------------------------------------------------------------------------------- what is known afterwards
@dataclass(frozen=True)
class Crash:
    """A freeze or a sudden close. It can be reported like a :class:`~calliopy.app._report.Problem`."""

    what: str
    """``FROZE``, ``CLOSED`` or ``RESTARTED``."""
    time: datetime.datetime
    """When calliopy was last seen."""
    doing: tuple[str, ...] = ()
    steps: tuple[str, ...] = ()
    stacks: str = ""
    """What ``faulthandler`` has written. It has folders of this computer: for the log, not for a report."""
    window_thread: int = 0
    versions: str = ""
    user: str = ""
    """Whose log it belongs to; empty when nobody was signed in yet."""
    version: str = ""
    process: str = ""
    seconds: float = 0
    """How long the window stood still, if it went on afterwards."""

    def threads(self) -> list[tuple[bool, list[str]]]:
        """Each thread that did something: whether it is the one of the window (or the one with the error), and its places, outermost first."""
        found: list[tuple[bool, list[str]]] = []
        for line in self.stacks.splitlines():
            if head := _THREAD.match(line):
                failed = head[1] == "Current thread"
                found.append((failed or int(head[2], 16) == self.window_thread, []))
            elif found and (frame := _FRAME.match(line)):
                place = report.place(frame[1])
                text = f"{place}, line {frame[2]}, in {frame[3]}" if place else report.LAB
                if not found[-1][1] or found[-1][1][-1] != text:
                    found[-1][1].append(text)
        found = [(main, places[::-1]) for main, places in found
                 if places and (main or (not places[0].startswith(_IDLE) and any(p.startswith("calliopy/") for p in places)))]
        return sorted(found, key=lambda t: not t[0])

    def error(self) -> str:
        """What the system says about an error in compiled code."""
        said = [line for line in self.stacks.splitlines() if line.startswith(("Windows fatal exception:", "Fatal Python error:"))]
        return said[-1].partition(": ")[2] if said and self.what == CLOSED else ""

    @property
    def places(self) -> list[str]:
        """Where it happened, outermost first, then what else was running."""
        out: list[str] = []
        for i, (_, places) in enumerate(self.threads()[:3]):
            most = report.FRAMES if i == 0 else 6
            out += [*(["", "at the same time:"] if i else []), *(["..."] if len(places) > most else []), *places[-most:]]
        return out

    @property
    def of_the_lab(self) -> bool:
        threads = self.threads()
        own = [p for p in threads[0][1] if not p.startswith("python/")] if threads else []
        return bool(own) and own[-1] == report.LAB

    def __str__(self) -> str:
        threads = self.threads()
        at = next((p for p in reversed(threads[0][1]) if p.startswith("calliopy/")), "") if threads and threads[0][0] else ""
        why = ", ".join(t for t in (self.error(), re.sub(r", line [\d?]+", "", at)) if t)
        return f"calliopy {self.what}" + (f" ({why})" if why else "")

    def entry(self) -> dict[str, Any]:
        """For the log of the person."""
        entry = {"time": self.time.isoformat(timespec="seconds"), "kind": CRASH, "doing": list(self.doing),
                 "text": str(self) + (f", for {self.seconds:.0f} s" if self.seconds else ""),
                 "steps": list(self.steps), "stacks": self.stacks}
        return {k: v for k, v in entry.items() if v}


# ---------------------------------------------------------------------------------- while calliopy is open
class Watch:
    """Keeps the files of this process in ``folder``. Everything can be called at any time; before :meth:`begin`
    and after :meth:`end` only the steps are remembered."""

    def __init__(self, folder: str | os.PathLike, version: str = ""):
        self.folder = Path(folder)
        self.process = f"{socket.gethostname().partition('.')[0].lower()}_{os.getpid()}"
        self._state: dict[str, Any] = {"user": "", "version": version, "versions": report.versions(), "computer_started": _started(),
                                       "window_thread": threading.main_thread().ident, "doing": [], "steps": []}
        self._steps: deque[str] = deque(maxlen=15)
        self._changes = threading.RLock()
        self._open: IO | None = None
        self._stacks: IO | None = None
        self._last = self._alive = 0.0

    def _file(self, kind: str) -> Path:
        return self.folder / f"{self.process}.{kind}"

    def begin(self) -> None:
        """From now on the window has to call :meth:`beat`. calliopy can be used if this does not work."""
        with self._changes:
            try:
                self.folder.mkdir(parents=True, exist_ok=True)
                self._open = open(self._file("open"), "ab")  # noqa: SIM115 - open as long as the program
                _lock(self._open)
                self._stacks = open(self._file("txt"), "wb")  # noqa: SIM115
                self._write()
                faulthandler.enable(self._stacks)
            except (OSError, RuntimeError) as err:
                log.warning("freezes and sudden closes are not recorded: %s", err)
                self._close()
                return
            self._last = _awake()
            self._arm()

    def _arm(self) -> None:
        faulthandler.dump_traceback_later(STILL_S, file=self._stacks)

    def _write(self) -> None:
        if self._open is None:
            return
        file, new = self._file("json"), self._file("new")
        with contextlib.suppress(OSError):  # a virus scanner can hold the file for a moment; the next change writes it
            new.write_text(json.dumps(self._state), encoding="utf-8")
            os.replace(new, file)
            self._alive = time.monotonic()

    def _change(self, **values: Any) -> None:
        with self._changes:
            if any(self._state[k] != v for k, v in values.items()):
                self._state.update(values)
                self._write()

    def step(self, text: str) -> None:
        """Something that the person or a job did, without names of people, mice or experiments. It is on the disk when this returns."""
        with self._changes:
            self._steps.append(f"{datetime.datetime.now():%H:%M:%S}  {text}")
            self._change(steps=list(self._steps))

    def user(self, name: str) -> None:
        """Whose log a crash belongs to."""
        self._change(user=name)

    def beat(self, doing: Sequence[str] = ()) -> Crash | None:
        """The window responds. Returns the freeze that has just ended, if there was one."""
        with self._changes:
            if self._open is None or self._stacks is None:
                return None
            now = _awake()
            still, self._last = now - self._last, now
            faulthandler.cancel_dump_traceback_later()
            froze = None
            if os.fstat(self._stacks.fileno()).st_size:  # also after sleep, and after an error that Windows could handle
                if still >= FROZEN_S:
                    froze = self._crash(still)
                self._stacks.seek(0)
                self._stacks.truncate()
            self._arm()
            self._change(doing=list(doing))
            if time.monotonic() - self._alive > ALIVE_S:
                with contextlib.suppress(OSError):
                    os.utime(self._file("json"))
                self._alive = time.monotonic()
            return froze

    def _crash(self, still: float) -> Crash | None:
        try:
            return _read(self._file("json"), datetime.datetime.now(), still)
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def end(self) -> None:
        """calliopy closes as it should. If the window does not respond at this moment, the files stay: somebody has closed it therefore."""
        with self._changes:
            if self._open is None:
                return
            frozen = _awake() - self._last >= STILL_S
            faulthandler.cancel_dump_traceback_later()
            faulthandler.disable()
            self._close()
            if not frozen:
                _delete(self._file("open"))

    def _close(self) -> None:
        for file in (self._stacks, self._open):
            if file is not None:
                file.close()
        self._stacks = self._open = None


def _delete(held: Path) -> None:
    for kind in ("json", "txt", "new", "open"):
        with contextlib.suppress(OSError):
            held.with_suffix(f".{kind}").unlink(missing_ok=True)


# ---------------------------------------------------------------------------------- the next start
def _read(state_file: Path, when: datetime.datetime | None = None, seconds: float = 0) -> Crash:
    state = json.loads(state_file.read_text(encoding="utf-8"))
    stacks_file = state_file.with_suffix(".txt")
    stacks = stacks_file.read_text(encoding="utf-8", errors="replace") if stacks_file.is_file() else ""
    if when is None:
        last = max(f.stat().st_mtime for f in (state_file, stacks_file) if f.is_file())
        when = datetime.datetime.fromtimestamp(last)
    fatal = stacks.rfind("Windows fatal exception:"), stacks.rfind("Fatal Python error:")
    if max(fatal) >= 0:
        what, stacks = CLOSED, stacks[max(fatal):]
    elif stacks.strip():
        what = FROZE
    else:
        what = RESTARTED if _started() > state["computer_started"] + 60 else CLOSED
    return Crash(what, when, tuple(state["doing"]), tuple(state["steps"]), stacks, int(state["window_thread"]),
                 str(state["versions"]), str(state["user"]), str(state["version"]), state_file.stem.rpartition("_")[2], seconds)


def left_over(folder: str | os.PathLike) -> list[Crash]:
    """What happened to each calliopy that did not close as usual, the last one at the end. Its files are deleted."""
    found = []
    for held in sorted(Path(folder).glob("*.open")):
        try:
            with open(held, "ab") as file:
                if not _lock(file):  # is open
                    continue
                with contextlib.suppress(ValueError, KeyError, TypeError, FileNotFoundError):  # ended while it began
                    found.append(_read(held.with_suffix(".json")))
        except OSError as err:
            log.warning("what happened to a calliopy that did not close cannot be read: %s", err)
            continue
        _delete(held)
    return sorted(found, key=lambda crash: crash.time)
