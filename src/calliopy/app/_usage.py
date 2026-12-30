"""How long a step took and how much memory it needed, for the log."""

from __future__ import annotations

import ctypes
import sys
import threading
import time
from typing import Self

_EVERY = 0.25  # seconds between two looks at the memory


class _Counters(ctypes.Structure):
    """``PROCESS_MEMORY_COUNTERS_EX`` of Windows."""

    _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32)] + [
        (name, ctypes.c_size_t) for name in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
            "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
            "PrivateUsage")]


def memory_in_use() -> int | None:
    """Bytes that this program has for itself, None if the system does not say.

    Files that are only mapped (the raw data of an open viewer) are not counted: the system takes
    their memory back when another program needs it.
    """
    try:
        if sys.platform == "win32":
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.GetCurrentProcess.restype = ctypes.c_void_p
            ask = kernel.K32GetProcessMemoryInfo
            ask.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Counters), ctypes.c_uint32]
            counters = _Counters(cb=ctypes.sizeof(_Counters))
            if not ask(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return None
            return int(counters.PrivateUsage)
        with open("/proc/self/status", encoding="ascii") as fh:
            return next(int(line.split()[1]) * 1024 for line in fh if line.startswith("RssAnon"))
    except (OSError, AttributeError, StopIteration):
        return None


class Usage:
    """``with Usage() as used: ...``, then ``str(used)``: time and largest memory of the whole program."""

    def __enter__(self) -> Self:
        self.seconds = 0.0
        self.before = self.peak = memory_in_use()
        self._began = time.monotonic()
        self._end = threading.Event()
        self._thread = threading.Thread(target=self._watch, name="calliopy-memory", daemon=True)
        self._thread.start()
        return self

    def _look(self) -> None:
        now = memory_in_use()
        if now is not None:
            self.peak = max(self.peak or 0, now)

    def _watch(self) -> None:
        while not self._end.wait(_EVERY):
            self._look()

    def __exit__(self, *exc) -> None:
        self._end.set()
        self._thread.join()
        self._look()
        self.seconds = time.monotonic() - self._began

    def __str__(self) -> str:
        text = f"{self.seconds:.0f} s"
        if self.before is None or self.peak is None:
            return text
        return f"{text}, at most {self.peak / 1e9:.1f} GB of memory ({self.before / 1e9:.1f} GB before it began)"
