"""What the data viewer computes over many frames: activity of an area and averages."""

from __future__ import annotations

import mmap
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..data import FrameSeries

_BLOCK_BYTES = 32e6  # read at a time
# Activity of an area. On a server most of the time is waiting for answers, so several parts are asked for at once.
_READERS = 16
_READERS_LARGE = 4  # of a large area: enough to fill the line to the server, and images can still be looked at
_TOGETHER = 8  # frames that a thread reads before it takes the next ones
_PASS = 2000  # at most so many frames in one pass through the recording; enough for a line across the window
_LARGE = 128e3  # bytes of an area in one frame from which on a few lines of it are read first
_LINES = 8


class Stopped(Exception):
    """The user stopped it."""


class Progress:
    """How far a computation in a thread is. ``stop = True`` ends it with :class:`Stopped`."""

    def __init__(self) -> None:
        self.done, self.total, self.stop = 0, 1, False
        self.what = ""  # what is done at present, if there are several steps
        self.began: list[tuple[str, float]] = []  # each step, and when it began

    def report(self, what: str, done: int, total: int) -> None:
        """Step ``what`` is at ``done`` of ``total`` (0: not known)."""
        if what != self.what:
            self.began.append((what, time.monotonic()))
        self.what, self.done, self.total = what, done, total
        if self.stop:
            raise Stopped

    def times(self) -> str:
        """How long each step took, in words."""
        ends = [t for _, t in self.began[1:]] + [time.monotonic()]
        return ", ".join(f"{what} {end - start:.1f} s" for (what, start), end in zip(self.began, ends, strict=True))

    def step(self, n: int = 1) -> None:
        self.done += n
        if self.stop:
            raise Stopped

    @property
    def percent(self) -> int:
        return int(100 * self.done / max(self.total, 1))


def _blocks(series: FrameSeries, first: int, last: int):
    n = max(int(_BLOCK_BYTES / (series.data.shape[0] * series.data.shape[1] * 2)), 1)
    return ((a, min(a + n, last)) for a in range(first, last, n))


def average(series: FrameSeries, first: int = 0, last: int | None = None, *, registered: bool = False,
            progress: Progress | None = None) -> np.ndarray:
    """Mean of the frames from ``first`` up to, without, ``last`` (0-based; default all), float32."""
    last = series.n_frames if last is None else last
    if not 0 <= first < last <= series.n_frames:
        raise ValueError(f"{series.name}: no frames {first} to {last}")
    progress = progress or Progress()
    total = np.zeros(series.data.shape[:2])
    for a, b in _blocks(series, first, last):
        total += series.images(a, b, registered=registered).sum(axis=2, dtype=np.float64)
        progress.step(b - a)
    return (total / (last - first)).astype(np.float32)


def _own_map(data: np.ndarray) -> np.memmap | None:
    """The memory map of which ``data`` is a part, if it is one."""
    while isinstance(data, np.ndarray):
        if isinstance(data, np.memmap) and isinstance(data.base, mmap.mmap):
            return data
        data = data.base
    return None


class _Parts:
    """Reads a rectangle of single frames, from several threads at once.

    A memory map asks a server for one small piece after the other and waits for each; here the piece of the file in
    which the rectangle lies is asked for at once.
    """

    def __init__(self, data: np.ndarray):
        self.data, self.own = data, _own_map(data)
        self._open: list = []
        self._local = threading.local()
        if self.own is not None:
            self._offset = self.own.offset + data.ctypes.data - self.own.ctypes.data

    def span(self, rows: int, columns: int) -> int:
        """Bytes from the first to the last pixel of a rectangle in the file, 0 if it is not read from one."""
        if self.own is None:
            return 0
        return (rows - 1) * self.data.strides[0] + (columns - 1) * self.data.strides[1] + self.data.itemsize

    def read(self, frame: int, top: int, bottom: int, left: int, right: int) -> np.ndarray:
        if self.own is None:
            return np.asarray(self.data[top:bottom, left:right, frame])
        fh = getattr(self._local, "fh", None)
        if fh is None:
            fh = self._local.fh = open(self.own.filename, "rb", buffering=0)  # noqa: SIM115, until close()
            self._open.append(fh)
        by_row, by_column, by_frame = self.data.strides
        size = self.span(bottom - top, right - left)
        fh.seek(self._offset + top * by_row + left * by_column + frame * by_frame)
        piece = bytearray()
        while len(piece) < size:
            more = fh.read(size - len(piece))
            if not more:
                raise OSError(f"{Path(self.own.filename).name}: image {frame + 1} cannot be read")
            piece += more
        return np.ndarray((bottom - top, right - left), self.data.dtype, piece, strides=(by_row, by_column))

    def close(self) -> None:
        for fh in self._open:
            fh.close()


def _passes(n: int) -> list[np.ndarray]:
    """All frames in passes that each go through the whole recording, every next one between those before."""
    count = 1
    while n / count > _PASS:
        count *= 2
    offsets = [0]
    while len(offsets) < count:
        offsets = [2 * k for k in offsets] + [2 * k + 1 for k in offsets]
    return [np.arange(k, n, count) for k in offsets]


def area_activity(series: FrameSeries, rows: tuple[int, int], columns: tuple[int, int], *,
                  registered: bool = False, out: np.ndarray | None = None, rough: np.ndarray | None = None,
                  progress: Progress | None = None) -> np.ndarray:
    """Mean of the pixels of a rectangle in every frame (key ``a`` of ``view_stack.m``), float32 ``(frames,)``.

    ``rows`` and ``columns``: first and last + 1, 0-based. ``registered``: the area stays on the same place of the
    registered image; pixels that the registration takes from outside the frame do not count, and a frame without
    any is NaN.

    ``out`` and ``rough``, both float32 ``(frames,)`` with NaN, are filled while it is computed, so that it can be shown before the
    end (:func:`so_far`). Frames spread over the whole recording come first, then those between them. ``out`` gets the
    mean of all pixels. ``rough`` gets that of a few lines of a large area, in the frames that come first; nothing if the
    area is small.
    """
    (r0, r1), (c0, c1) = rows, columns
    height, width, n = series.data.shape
    if not (0 <= r0 < r1 <= height and 0 <= c0 < c1 <= width):
        raise ValueError(f"the area {rows} x {columns} is not within the image of {height} x {width}")
    out = np.full(n, np.nan, np.float32) if out is None else out
    progress = progress or Progress()
    moved = registered and series.shifts is not None
    line = series.line_shift if moved else 0
    by = np.zeros((n, 2), np.int64)
    if moved:
        s = np.nan_to_num(series.shifts)
        by = (np.sign(s) * np.floor(np.abs(s) + 0.5)).astype(np.int64)  # MATLAB's round
    parts = _Parts(series.data)

    def total(k: int, r0: int, r1: int, c0: int, c1: int) -> tuple[float, int]:
        """Sum and number of the pixels of a rectangle in frame ``k``, wherever it has moved to."""
        dr, dc = by[k]
        top, bottom = max(r0 + dr, 0), min(r1 + dr, height)
        left, right = max(c0 + dc - max(line, 0), 0), min(c1 + dc + max(-line, 0), width)
        if top >= bottom or left >= right:
            return 0.0, 0
        part = parts.read(k, top, bottom, left, right)
        if not line:
            return part.sum(dtype=np.float64), part.size
        value, count = 0.0, 0
        for odd in (0, 1):  # rows 0, 2, ... of the registered image are moved by the line shift too
            shift = 0 if odd else line
            first = r0 + ((r0 + odd) % 2) + dr - top
            first += 2 * max((1 - first) // 2, 0)  # the first one within the frame
            lo, hi = max(c0 - shift + dc - left, 0), min(c1 - shift + dc - left, right - left)
            if first < bottom - top and lo < hi:
                pixels = part[first::2, lo:hi]
                value, count = value + pixels.sum(dtype=np.float64), count + pixels.size
        return value, count

    def compute(frames: np.ndarray, rectangles: list[tuple[int, int, int, int]], into: np.ndarray) -> int:
        for k in frames:
            if progress.stop:
                break
            sums = [total(k, *place) for place in rectangles]
            if count := sum(c for _, c in sums):
                into[k] = sum(v for v, _ in sums) / count
        return len(frames)

    whole = [(r0, r1, c0, c1)]
    passes = _passes(n)
    large = parts.span(r1 - r0, c1 - c0) > _LARGE
    steps = [(whole, out, passes, _READERS_LARGE if large else _READERS)]
    if rough is not None and large:
        # lines that lie in one piece in the file, spread over the area
        if series.data.strides[1] > series.data.strides[0]:
            lines = [(r0, r1, c, c + 1) for c in np.unique(np.linspace(c0, c1 - 1, _LINES + 2).astype(int)[1:-1])]
        else:
            lines = [(r, r + 1, c0, c1) for r in np.unique(np.linspace(r0, r1 - 1, _LINES + 2).astype(int)[1:-1])]
        steps.insert(0, (lines, rough, passes[:1], _READERS))
    progress.total = sum(frames.size for _, _, step, _ in steps for frames in step)
    pool = ThreadPoolExecutor(_READERS if parts.own is not None else 1, "area")
    try:
        for rectangles, into, step, at_once in steps:
            waiting: deque[Future] = deque()
            for frames in step:
                for a in range(0, frames.size, _TOGETHER):
                    waiting.append(pool.submit(compute, frames[a : a + _TOGETHER], rectangles, into))
                    if len(waiting) >= at_once:
                        progress.step(waiting.popleft().result())
            while waiting:
                progress.step(waiting.popleft().result())
    finally:
        progress.stop = progress.stop or progress.done < progress.total  # also after an error
        pool.shutdown(cancel_futures=True)
        parts.close()
    return out


def so_far(out: np.ndarray, rough: np.ndarray) -> np.ndarray:
    """The best known values while :func:`area_activity` runs, NaN where there are none: ``out``, and elsewhere
    ``rough``, moved by the mean difference of the two so that they fit together."""
    values, exact = out.copy(), np.isfinite(out)
    both = exact & np.isfinite(rough)
    offset = np.mean(out[both] - rough[both], dtype=np.float64) if both.any() else 0.0
    values[~exact] = rough[~exact] + np.float32(offset)
    return values
