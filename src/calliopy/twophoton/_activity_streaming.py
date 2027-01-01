"""Activity of the ROIs and projections, a few frames at a time, so that a recording is never in memory as a whole.

:func:`stream_activity` gives what :func:`calliopy.twophoton.calc_act` gives for the registered
stacks. All values are integers, so everything is kept as exact sums. Three things are known only
at the end:

- the value of pixels that a shift moves in from outside the frame (a median over all frames): the
  number of such pixels is counted and their value put in at the end;
- the shift between scan lines (it needs the mean image). It is estimated from some frames, spread
  over the recording, and the ROIs are moved instead of the scan lines;
- the median image. The same frames give, for every pixel, a range of values in which the median
  lies; only the values in that range are counted one by one (:class:`_Median`).

Both estimates are checked at the end. What was not right is calculated again in a second pass over
the recording, so the result never depends on them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from typing import Any, NamedTuple

import numpy as np
import scipy.sparse

from .._matlab import matlab_cast, mround
from .._progress import part as part_of_all
from .._progress import report
from ..data import estimate_line_shift
from ..io import MatStruct
from ..widefield._frames import _ahead, _pad_value, n_threads

_BLOCK = 25  # frames per layer read at once
_SAMPLE = 200  # frames per layer for the estimates
_SAMPLE_RUN = 4  # ... read in runs of this many
_ROWS = 8  # rows of the image for which the values are counted at once
_NOT_RECORDED = 2**30  # larger than any value of a pixel
_MARGIN = 5  # standard errors of the estimated median that its range of values covers


class LayerActivity(NamedTuple):
    traces: np.ndarray | None
    """``[nFrames x nROIs]``, NaN for a ROI without pixels."""
    neuropil: np.ndarray | None
    """``[nFrames x 1]``, mean of the pixels outside all ROIs."""
    projections: MatStruct | None
    """``mean``, ``median``, ``max``, ``std``."""


class LayerTask(NamedTuple):
    """What to calculate for one layer."""

    shifts: np.ndarray | None
    """``[nFrames x 2]`` (rows, columns); None: the frames are used as recorded, scan lines too."""
    indices: Sequence[np.ndarray]
    """Pixels of each ROI, MATLAB linear, 1-based, column-major."""
    neuropil: bool
    projections: bool


def _overlap(shape: tuple[int, int], dr: int, dc: int):
    """The part of the shifted frame that the recorded frame covers, and the recorded pixels there."""
    (h, w) = shape
    r0, r1, c0, c1 = max(0, -dr), min(h, h - dr), max(0, -dc), min(w, w - dc)
    if r0 >= r1 or c0 >= c1:
        return None
    return (slice(r0, r1), slice(c0, c1)), (slice(r0 + dr, r1 + dr), slice(c0 + dc, c1 + dc))


class _RoiSums:
    """Sum over the pixels of every ROI, and over all pixels outside them, in every frame."""

    def __init__(self, shape: tuple[int, int], n: int, indices: Sequence[np.ndarray], line_shift: int):
        h, w = shape
        counts = np.array([len(ix) for ix in indices], np.int64)
        every = np.concatenate([np.asarray(ix, np.int64) for ix in indices]) - 1 if counts.sum() else np.zeros(0, np.int64)
        if every.size and (every.min() < 0 or every.max() >= h * w):
            raise IndexError(f"a ROI has an index outside 1..{h * w}")
        c, r = np.divmod(every, h)
        # correct_line_shift moves rows 0, 2, ... to the right: the ROI takes the pixels to the left
        c = np.where(r % 2 == 0, (c - line_shift) % w, c)
        self.pixels, at = np.unique(r * w + c, return_inverse=True)
        self.counts = counts
        self.n_outside_rois = h * w - self.pixels.size
        # an index that a ROI has twice counts twice, as in MATLAB
        self.matrix = scipy.sparse.csr_array(
            (np.ones(every.size), (np.repeat(np.arange(len(counts)), counts), at.ravel())),
            shape=(len(counts), self.pixels.size))
        self.shape = shape
        self.sums = np.zeros((n, len(counts)))  # float64 is exact here
        self.rest = np.zeros(n)
        self.code = np.zeros(n, np.int64)  # which shift each frame has
        self.missing: dict[tuple[int, int], tuple[int, np.ndarray, int]] = {}

    def add(self, t: int, frames: np.ndarray, totals: np.ndarray, shifts: Sequence[tuple[int, int]]) -> None:
        """``frames``: shifted, ``[k x height*width]``, 0 where the shift left nothing."""
        k = len(frames)
        inside = np.empty((k, self.pixels.size), frames.dtype)
        for i in range(k):
            np.take(frames[i], self.pixels, out=inside[i], mode="clip")
            self.code[t + i] = self._missing(shifts[i])
        self.sums[t : t + k] = (self.matrix @ inside.T.astype(np.float64)).T
        self.rest[t : t + k] = totals - inside.sum(axis=1, dtype=np.int64)

    def _missing(self, shift: tuple[int, int]) -> int:
        if shift not in self.missing:
            outside = np.ones(self.shape, bool)
            part = _overlap(self.shape, *shift)
            if part:
                outside[part[0]] = False
            here = outside.ravel()[self.pixels]
            self.missing[shift] = (len(self.missing), self.matrix @ here.astype(np.float64),
                                   int(np.count_nonzero(outside)) - int(np.count_nonzero(here)))
        return self.missing[shift][0]

    def finish(self, pad: int) -> tuple[np.ndarray, np.ndarray]:
        found = list(self.missing.values())  # in the order of their number
        sums = self.sums + np.array([m[1] for m in found])[self.code] * pad
        rest = self.rest + np.array([m[2] for m in found], np.float64)[self.code] * pad
        with np.errstate(invalid="ignore"):
            return sums / self.counts, (rest / self.n_outside_rois if self.n_outside_rois else rest * np.nan)[:, None]


class _Median:
    """Median over the frames, exact, from counts of the values within a range of each pixel.

    ``sample``: ``[frames x height x width]``, spread over the recording. The range runs between two
    quantiles of it, so that the median of all ``n`` frames is in it for nearly all pixels. Of the
    values below the range only the number is kept, so most values need no counter of their own.
    """

    def __init__(self, sample: np.ndarray, n: int):
        m, *shape = sample.shape
        part = min(0.5, _MARGIN * 0.5 / np.sqrt(m))
        a, b = int((0.5 - part) * (m - 1)), int(np.ceil((0.5 + part) * (m - 1)))
        self.n = n
        self.low = np.empty(shape, np.int32)
        self.width = np.empty(shape, np.uint32)  # the range is low ... low + width
        for r in range(shape[0]):
            q = np.partition(sample[:, r].T, (a, b), axis=1)
            self.low[r] = q[:, a].astype(np.int32) - 2
            self.width[r] = q[:, b].astype(np.int32) + 2 - self.low[r]
        self.below = np.zeros(shape, np.int32)
        ends = np.cumsum(self.width.ravel() + 1, dtype=np.int64)
        self.first = (ends - self.width.ravel() - 1).reshape(shape)  # counter of the value low
        self.counts = np.zeros(ends[-1], np.uint16 if n < 2**16 else np.uint32)

    def add(self, values: np.ndarray) -> None:
        """Frames ``[k x height x width]`` (int32), :data:`_NOT_RECORDED` where a shift left nothing."""
        for r in range(0, len(self.low), _ROWS):  # a few rows of all frames: their counters fit the processor's cache
            rows = slice(r, r + _ROWS)
            above_low = values[:, rows] - self.low[rows]
            self.below[rows] += np.count_nonzero(above_low < 0, axis=0)
            # a negative number is a large one as uint32
            inside = np.flatnonzero(above_low.view(np.uint32) <= self.width[rows])
            pixel = inside % self.low[rows].size
            np.add.at(self.counts, self.first[rows].ravel()[pixel] + above_low.ravel()[inside], self.counts.dtype.type(1))

    def finish(self, outside: np.ndarray, pad: int) -> tuple[np.ndarray, np.ndarray]:
        """The median (NaN where it is outside the range), and the pixels where it is.

        ``outside``: in how many frames each pixel had the value ``pad`` instead of a recorded one.
        """
        out = np.empty(self.low.shape)
        for r, low in enumerate(self.low):
            first, width = self.first[r], self.width[r].astype(np.int64)
            begin = first - first[0]
            counts = self.counts[first[0] : first[-1] + width[-1] + 1].astype(np.int64)
            below = self.below[r] + np.where(pad < low, outside[r], 0)
            pads = (pad >= low) & (pad <= low + width)
            counts[begin[pads] + pad - low[pads]] += outside[r, pads]
            total = np.cumsum(counts)
            before = total[begin] - counts[begin]
            within = total[begin + width] - before
            found = []
            for rank in ((self.n - 1) // 2, self.n // 2):
                k = np.searchsorted(total, before + rank - below, side="right") - begin
                found.append(np.where((rank >= below) & (rank - below < within), low + k, np.nan))
            out[r] = (found[0] + found[1]) / 2
        return out, np.flatnonzero(np.isnan(out))


class _Pixels:
    """All values of a few pixels, for the medians that :class:`_Median` did not find."""

    def __init__(self, pixels: np.ndarray, n: int, dtype: Any):
        self.pixels = pixels
        self.values = np.empty((n, pixels.size), dtype)

    def median(self, outside: Callable[[int], np.ndarray], pad: int) -> np.ndarray:
        for t in range(len(self.values)):
            self.values[t, outside(t)] = pad
        return np.median(self.values.astype(np.float64), axis=0)


class _Layer:
    """One layer in one pass over the recording."""

    def __init__(self, task: LayerTask, shape: tuple[int, int], n: int, sample: np.ndarray, sample_at: np.ndarray):
        self.task, self.shape, self.n = task, shape, n
        if task.shifts is None:
            self.shifts = np.zeros((n, 2), np.int64)
        else:
            if len(task.shifts) != n:
                raise ValueError(f"{len(task.shifts)} shifts for {n} frames")
            if not np.all(np.isfinite(task.shifts)):
                raise ValueError("the shifts must be finite")
            self.shifts = mround(np.asarray(task.shifts, np.float64)).astype(np.int64)
        h, w = shape
        self.corner = np.zeros(n, sample.dtype)
        self.values = np.zeros(shape, np.int64)
        self.outside = np.zeros(shape, np.int64)
        self.squares = np.zeros(shape, np.int64) if task.projections else None
        self.highest = np.full(shape, np.iinfo(np.int32).min, np.int32) if task.projections else None
        # the estimates, from the frames of the sample
        pad = int(_pad_value(sample[:, :1, 0].T[None]))
        shifted = np.full((len(sample), h, w), pad, sample.dtype)
        for k, t in enumerate(sample_at):
            part = _overlap(shape, *self.shifts[t].tolist())
            if part:
                shifted[k][part[0]] = sample[k][part[1]]
        self.line_shift = self._line_shift(shifted.mean(axis=0, dtype=np.float64))
        self.rois = self._new_rois()
        self.median = _Median(shifted, n) if task.projections else None

    def _line_shift(self, mean: np.ndarray) -> int:
        return 0 if self.task.shifts is None else estimate_line_shift(mean)

    def _new_rois(self) -> _RoiSums | None:
        wanted = len(self.task.indices) or self.task.neuropil
        return _RoiSums(self.shape, self.n, self.task.indices, self.line_shift) if wanted else None

    def _shifted(self, t: int, frames: np.ndarray):
        """The shifted frames and, per frame, its shift and the part of it that was recorded."""
        shifts = [tuple(s) for s in self.shifts[t : t + len(frames)].tolist()]
        parts = [_overlap(self.shape, *s) for s in shifts]
        out = np.zeros(frames.shape, frames.dtype)
        for i, part in enumerate(parts):
            if part:
                out[i][part[0]] = frames[i][part[1]]
        return out, shifts, parts

    def add(self, t: int, frames: np.ndarray) -> None:
        """The next frames, ``[k x height x width]``; ``t``: 0-based number of the first."""
        self.corner[t : t + len(frames)] = frames[:, 0, 0]
        shifted, shifts, parts = self._shifted(t, frames)
        self.values += shifted.sum(axis=0, dtype=np.int64)
        values = np.full(shifted.shape, _NOT_RECORDED, np.int32) if self.task.projections else None
        self.outside += len(frames)
        for i, part in enumerate(parts):
            if not part:
                continue
            self.outside[part[0]] -= 1
            if self.task.projections:
                x = values[i][part[0]]
                x[...] = shifted[i][part[0]]
                high = self.highest[part[0]]
                np.maximum(high, x, out=high)
                self.squares[part[0]] += np.square(x, dtype=np.int64)
        if self.task.projections:
            self.median.add(values)
        if self.rois:
            flat = shifted.reshape(len(frames), -1)
            self.rois.add(t, flat, flat.sum(axis=1, dtype=np.int64), shifts)

    def end_first_pass(self) -> bool:
        """Whether a second pass is needed, because an estimate was not right."""
        self.pad = int(_pad_value(self.corner[None, None, :]))
        mean = (self.values + self.outside * self.pad) / self.n
        self.mean = mean
        shift = self._line_shift(mean)
        self._again_rois = self.rois is not None and shift != self.line_shift
        self.line_shift = shift
        if self._again_rois:
            self.rois = self._new_rois()
        self._again_pixels = None
        if self.task.projections:
            self.med, left = self.median.finish(self.outside, self.pad)
            self.median = None
            if left.size:
                self._again_pixels = _Pixels(left, self.n, self.corner.dtype)
        return self._again_rois or self._again_pixels is not None

    def add_again(self, t: int, frames: np.ndarray) -> None:
        shifted, shifts, _ = self._shifted(t, frames)
        flat = shifted.reshape(len(frames), -1)
        if self._again_rois:
            self.rois.add(t, flat, flat.sum(axis=1, dtype=np.int64), shifts)
        if self._again_pixels is not None:
            self._again_pixels.values[t : t + len(frames)] = flat[:, self._again_pixels.pixels]

    def finish(self, with_traces: bool) -> LayerActivity:
        traces, neuropil = self.rois.finish(self.pad) if self.rois else (None, None)
        return LayerActivity(traces if with_traces else None, neuropil if self.task.neuropil else None,
                             self._projections() if self.task.projections else None)

    def _projections(self) -> MatStruct:
        n, pad, dtype = self.n, self.pad, self.corner.dtype
        if self._again_pixels is not None:
            pixels = self._again_pixels.pixels
            r, c = np.divmod(pixels, self.shape[1])

            def outside(t):
                rr, cc = r + self.shifts[t, 0], c + self.shifts[t, 1]
                return (rr < 0) | (rr >= self.shape[0]) | (cc < 0) | (cc >= self.shape[1])

            self.med.flat[pixels] = self._again_pixels.median(outside, pad)
        highest = np.where(self.outside > 0, np.maximum(self.highest, pad), self.highest)
        std = np.zeros(self.shape)
        if n > 1:
            # sum of (x - m)^2 with the whole number m next to the mean: exact, and small enough for int64
            total = self.values + self.outside * pad
            squares = self.squares + self.outside * pad**2
            m = total // n
            rest = total - n * m
            std = np.sqrt(np.maximum(squares - 2 * m * total + n * m * m - rest.astype(np.float64) ** 2 / n, 0) / (n - 1))
        out = MatStruct(mean=self.mean, median=matlab_cast(self.med, dtype),
                        max=highest.astype(dtype), std=std)
        if self.line_shift:
            for image in out.values():
                image[0::2] = np.roll(image[0::2], self.line_shift, axis=1)
        return out


def _sample_frames(source: Any) -> tuple[list[np.ndarray], np.ndarray]:
    """Short runs of frames spread over the recording, ``[k x height x width]`` per layer, and their numbers."""
    n = source.n_frames
    if n <= _SAMPLE:
        starts, run = [0], n
    else:
        run = _SAMPLE_RUN
        starts = np.linspace(0, n - run, _SAMPLE // run).astype(int).tolist()
    parts = [source.read(s, run) for s in starts]
    return ([np.concatenate([p[k].transpose(2, 0, 1) for p in parts]) for k in range(source.n_layers)],
            np.concatenate([np.arange(s, s + run) for s in starts]))


def stream_activity(source: Any, tasks: Sequence[LayerTask | None], *, traces: bool = True) -> list[LayerActivity | None]:
    """Traces, neuropil and projections of the registered layers of ``source`` (integer frames).

    ``source``: :class:`calliopy.twophoton._streaming.BinFrames` or ``ArrayFrames``. ``tasks``: one per
    layer, None for a layer that is not needed. ``traces=False``: only what is outside the ROIs.
    """
    n = source.n_frames
    if n < 1:
        raise ValueError("no frames")
    if len(tasks) > source.n_layers:
        raise ValueError(f"{len(tasks)} layers of ROIs, but the recording has {source.n_layers} layers")
    wanted = [k for k, task in enumerate(tasks) if task is not None]
    edges = [*range(0, n, _BLOCK), n]
    with ThreadPoolExecutor(n_threads()) as pool, ThreadPoolExecutor(1) as reader:
        sample, at = _sample_frames(source)
        jobs = [pool.submit(_Layer, tasks[k], source.frame_shape, n, sample[k], at) for k in wanted]
        layers = {k: job.result() for k, job in zip(wanted, jobs, strict=True)}
        del sample, jobs

        def go_through(add: Callable, which: Sequence[int]) -> None:
            stream = _ahead(source.parts(edges), reader)
            try:
                for (a, b), frames in zip(pairwise(edges), stream, strict=True):
                    list(pool.map(lambda k: add(layers[k], a, frames[k].transpose(2, 0, 1)), which))  # noqa: B023
                    report(b / n)
            finally:
                stream.close()

        go_through(_Layer.add, wanted)
        again = [k for k, more in zip(wanted, pool.map(lambda k: layers[k].end_first_pass(), wanted), strict=True) if more]
        if again:
            with part_of_all(0.5, 1):  # twice as much to do as it seemed
                go_through(_Layer.add_again, again)
        return [layers[k].finish(traces) if k in layers else None for k in range(len(tasks))]
