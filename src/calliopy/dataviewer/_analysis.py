"""What the data viewer computes over many frames: activity of an area and averages."""

from __future__ import annotations

import time

import numpy as np

from ..data import FrameSeries

_BLOCK_BYTES = 32e6  # read at a time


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


def area_activity(series: FrameSeries, rows: tuple[int, int], columns: tuple[int, int], *,
                  registered: bool = False, out: np.ndarray | None = None,
                  progress: Progress | None = None) -> np.ndarray:
    """Mean of the pixels of a rectangle in every frame (key ``a`` of ``view_stack.m``), float32 ``(frames,)``.

    ``rows`` and ``columns``: first and last + 1, 0-based. ``out``: filled while it is computed, so that it
    can be shown before the end. ``registered``: the area stays on the same place of the registered image;
    pixels that the registration takes from outside the frame do not count, and a frame without any is NaN.
    """
    (r0, r1), (c0, c1) = rows, columns
    height, width, n = series.data.shape
    if not (0 <= r0 < r1 <= height and 0 <= c0 < c1 <= width):
        raise ValueError(f"the area {rows} x {columns} is not within the image of {height} x {width}")
    out = np.full(n, np.nan, np.float32) if out is None else out
    progress = progress or Progress()
    progress.total = n
    moved = registered and series.shifts is not None
    line = series.line_shift if moved else 0
    by = np.zeros((n, 2), np.int64)
    if moved:
        s = np.nan_to_num(series.shifts)
        by = (np.sign(s) * np.floor(np.abs(s) + 0.5)).astype(np.int64)  # MATLAB's round
    for a, b in _blocks(series, 0, n):
        # the part of these frames in which the area lies, wherever it has moved to
        dr, dc = by[a:b, 0], by[a:b, 1]
        top, bottom = max(r0 + dr.min(), 0), min(r1 + dr.max(), height)
        left = max(c0 + dc.min() - max(line, 0), 0)
        right = min(c1 + dc.max() + max(-line, 0), width)
        if top < bottom and left < right:
            part = np.asarray(series.data[top:bottom, left:right, a:b])
            if not moved:
                out[a:b] = part.reshape(-1, b - a).mean(axis=0, dtype=np.float64)
            else:
                for k in range(b - a):
                    total = count = 0
                    for odd in (0, 1):  # rows 0, 2, ... of the registered image are moved by the line shift too
                        shift = 0 if odd else line
                        first = r0 + ((r0 + odd) % 2)
                        lines = np.arange(first, r1, 2) + dr[k] - top
                        lines = lines[(lines >= 0) & (lines < bottom - top)]
                        lo, hi = max(c0 - shift + dc[k] - left, 0), min(c1 - shift + dc[k] - left, right - left)
                        if lines.size and lo < hi:
                            pixels = part[lines, lo:hi, k]
                            total, count = total + pixels.sum(dtype=np.float64), count + pixels.size
                    if count:
                        out[a + k] = total / count
        progress.step(b - a)
    return out
