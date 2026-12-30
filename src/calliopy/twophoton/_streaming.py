"""Two-photon registration a few frames at a time, so that a recording is never in memory as a whole.

The shifts come from :class:`calliopy.widefield._frames.FrameRegistration`. The template (mean of
the registered frames) and the activity map (:func:`calliopy.twophoton.calc_act_map`) need only sums
over the registered frames, which are kept per layer while the frames pass by. Two things are known
only at the end and are put in then: the value of pixels that a shift moves in from outside the
frame (a median over all frames), for which the number of such pixels is counted, and the shift
between scan lines, which only moves pixels within the finished images.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from ..data import estimate_line_shift
from ..io import load_bin
from ..widefield._frames import FrameRegistration, _pad_value, n_threads

_STEP = 10  # frames per block of calc_act_map
_BLOCK = 50  # frames per layer read at once: the template of the registration is renewed as often
_FIRST = _BLOCK - 1  # ... the first time at the 50th frame, before that frame is registered


class ArrayFrames:
    """Stacks in memory (or memory-mapped), one ``[height x width x nFrames]`` array per layer."""

    def __init__(self, layers: Sequence[Any]):
        self.layers = [np.asarray(d) for d in layers]
        self.n_layers = len(self.layers)
        self.frame_shape = self.layers[0].shape[:2]
        self.n_frames = self.layers[0].shape[2]

    def parts(self, edges: Sequence[int]) -> Iterator[list[np.ndarray]]:
        for a, b in pairwise(edges):
            yield [d[:, :, a:b] for d in self.layers]

    def read(self, first: int, n: int) -> list[np.ndarray]:
        """Frames ``first`` to ``first + n - 1`` of every layer."""
        return [d[:, :, first : first + n] for d in self.layers]


class BinFrames:
    """``.bin`` files of one channel, read once from beginning to end.

    ``counts``: frames to read of each file, all layers together (whole cycles of ``n_layers``).
    ``order``: the layer of the file that becomes each layer of the result (default: as recorded).
    """

    def __init__(self, paths: Sequence[Any], frame_shape: tuple[int, int], counts: Sequence[int],
                 n_layers: int, order: Sequence[int] | None = None):
        self.paths = [Path(p) for p in paths]
        self.counts = [int(c) for c in counts]
        self.frame_shape = tuple(frame_shape)
        self.n_layers = int(n_layers)
        self.n_frames = sum(self.counts) // self.n_layers
        self.order = range(self.n_layers) if order is None else order

    def _frames(self) -> Iterator[np.ndarray]:
        """Buffers sent in are filled with the next frames."""
        buf = yield
        at = 0
        for path, count in zip(self.paths, self.counts, strict=True):
            with open(path, "rb", buffering=0) as fh:
                fh.seek(4)  # x_res, y_res
                while count:
                    k = min(count, buf.shape[0] - at)
                    view = memoryview(buf[at : at + k]).cast("B")
                    while len(view):
                        got = fh.readinto(view)
                        if not got:
                            raise EOFError(f"{path.name} ends before its last frame")
                        view = view[got:]
                    at += k
                    count -= k
                    if at == buf.shape[0]:
                        buf, at = (yield), 0

    def parts(self, edges: Sequence[int]) -> Iterator[list[np.ndarray]]:
        frames = self._frames()
        next(frames)
        try:
            for a, b in pairwise(edges):
                buf = np.empty(((b - a) * self.n_layers, *self.frame_shape), dtype="<i2")
                frames.send(buf)
                yield [buf[k :: self.n_layers].transpose(1, 2, 0) for k in self.order]
        finally:
            frames.close()

    def read(self, first: int, n: int) -> list[np.ndarray]:
        """Frames ``first`` to ``first + n - 1`` of every layer, from any place; no file stays open."""
        cycle = self.n_layers * self.frame_shape[0] * self.frame_shape[1]
        out, start = [], 0
        for path, count in zip(self.paths, self.counts, strict=True):
            length = count // self.n_layers
            a, b = max(first, start), min(first + n, start + length)
            if a < b:
                with open(path, "rb", buffering=0) as fh:
                    fh.seek(4 + 2 * (a - start) * cycle)
                    data = np.fromfile(fh, dtype="<i2", count=(b - a) * cycle)
                if data.size != (b - a) * cycle:
                    raise EOFError(f"{path.name} ends before its last frame")
                out.append(data.reshape(-1, *self.frame_shape))
            start += length
        data = np.concatenate(out) if len(out) > 1 else out[0]
        return [data[k :: self.n_layers].transpose(1, 2, 0) for k in self.order]


def open_bin_frames(paths: Any, n_layers: int, *, max_frames: int | None = None,
                    order: Sequence[int] | None = None, purpose: str | None = None) -> BinFrames:
    """:class:`BinFrames` of one or several files; only their headers are read here.

    ``max_frames``: read at most this many frames of each file (whole cycles of the layers).
    ``purpose``: what they are read for, for the log.
    """
    paths = [paths] if isinstance(paths, (str, os.PathLike)) else list(paths)
    counts, shapes = [], set()
    for path in paths:
        b = load_bin(path, n_layers, purpose=purpose)  # memory-mapped: no frame is read
        n = int(b.nbr_frames[0, 0])
        counts.append(n if max_frames is None else min(n, max_frames // n_layers * n_layers))
        shapes.add(b.data[0].shape[:2])
    if len(shapes) != 1:
        raise ValueError(f"frame size changes between files: {sorted(shapes)}")
    return BinFrames(paths, shapes.pop(), counts, n_layers, order)


def _ahead(parts: Iterator, pool: ThreadPoolExecutor) -> Iterator:
    """The same parts, the next one read while the present one is worked on."""
    end = object()
    waiting = pool.submit(next, parts, end)
    try:
        while (part := waiting.result()) is not end:
            waiting = pool.submit(next, parts, end)
            yield part
            del part
    finally:
        waiting.exception()  # let a read that has begun finish before the files are closed
        parts.close()


class LayerImages(NamedTuple):
    template: np.ndarray
    act_map: np.ndarray
    segments: list
    """Mean image of each range of frames asked for."""


class LayerSums:
    """Sums over the registered frames of one layer (8 or 16 bit integers), see the module text."""

    def __init__(self, frame_shape: tuple[int, int], n_frames: int, segments: Sequence[tuple[int, int]] = ()):
        if n_frames <= _STEP:
            raise ValueError(f"need more than step_size={_STEP} frames, got {n_frames}")
        self.n = n_frames
        self.n_blocks = len(range(0, n_frames - _STEP, _STEP))
        self.segments = [(0, n_frames), *segments]
        cuts = {e for s in self.segments for e in s} | {b * _STEP for b in range(self.n_blocks + 1)}
        self._cuts = cuts
        self._t = 0
        self._corner: list[np.ndarray] = []
        # values inside the frame, and how many frames had the pixel outside
        self._piece = np.zeros(frame_shape, np.int32), np.zeros(frame_shape, np.int32)
        self._block = np.zeros(frame_shape, np.int32), np.zeros(frame_shape, np.int32)
        self._blocks = np.zeros(frame_shape, np.int64), np.zeros(frame_shape, np.int64)
        self._sums = [(np.zeros(frame_shape, np.int64), np.zeros(frame_shape, np.int64)) for _ in self.segments]
        # largest and smallest block sum among the blocks with the same number of frames outside
        self._max: dict[int, np.ndarray] = {}
        self._min: dict[int, int] = {}

    def add(self, stack: np.ndarray, shifts: np.ndarray) -> None:
        """The next frames, unregistered, with their whole-pixel shifts ``[k x 2]``."""
        h, w, k = stack.shape
        self._corner.append(np.array(stack[0, 0, :]))
        values, outside = self._piece
        for i in range(k):
            dr, dc = int(shifts[i, 0]), int(shifts[i, 1])
            r0, r1 = max(0, -dr), min(h, h - dr)  # as in shift_data
            c0, c1 = max(0, -dc), min(w, w - dc)
            outside += 1
            if r0 < r1 and c0 < c1:
                values[r0:r1, c0:c1] += stack[r0 + dr : r1 + dr, c0 + dc : c1 + dc, i]
                outside[r0:r1, c0:c1] -= 1
            self._t += 1
            if self._t in self._cuts:
                self._cut()

    def _cut(self) -> None:
        t = self._t
        for (a, b), into in zip(self.segments, self._sums, strict=True):
            if a < t <= b:
                for x, y in zip(into, self._piece, strict=True):
                    x += y
        if t <= self.n_blocks * _STEP:
            for x, y in zip(self._block, self._piece, strict=True):
                x += y
            if t % _STEP == 0:
                self._end_block()
        for y in self._piece:
            y[:] = 0

    def _end_block(self) -> None:
        values, outside = self._block
        for x, y in zip(self._blocks, self._block, strict=True):
            x += y
        for c in np.flatnonzero(np.bincount(outside.ravel(), minlength=_STEP + 1)).tolist():
            here = outside == c
            if c not in self._max:
                self._max[c] = np.full(values.shape, np.iinfo(np.int32).min, np.int32)
            np.maximum(self._max[c], values, out=self._max[c], where=here)
            low = int(np.min(values, where=here, initial=np.iinfo(np.int32).max))
            self._min[c] = min(low, self._min.get(c, low))
        values[:] = 0
        outside[:] = 0

    def finish(self) -> LayerImages:
        """Template, activity map and segment means, with the shift between scan lines corrected."""
        if self._t != self.n:
            raise ValueError(f"{self.n} frames were announced, {self._t} were given")
        pad = int(_pad_value(np.concatenate(self._corner)[None, None, :]))
        means = [(v + o * pad) / (b - a) for (v, o), (a, b) in zip(self._sums, self.segments, strict=True)]
        # calc_act_map: MATLAB's preallocated blocks that stay empty count as blocks of zeros
        nb = max(int(np.floor(self.n / _STEP + 0.5)) - 1, self.n_blocks)
        highest = np.full(means[0].shape, np.iinfo(np.int64).min)
        for c, m in self._max.items():
            np.maximum(highest, m.astype(np.int64) + c * pad, out=highest, where=m > np.iinfo(np.int32).min)
        lowest = min(v + c * pad for c, v in self._min.items())
        if nb > self.n_blocks:
            highest, lowest = np.maximum(highest, 0), min(lowest, 0)
        low = lowest / _STEP
        mean = (self._blocks[0] + self._blocks[1] * pad) / _STEP / nb - low
        act_map = (highest / _STEP - low) / (mean + 200)
        shift = estimate_line_shift(means[0])
        if shift:
            for image in (*means, act_map):
                image[0::2] = np.roll(image[0::2], shift, axis=1)
        return LayerImages(means[0], act_map, means[1:])


class RegisterLayersResult(NamedTuple):
    dx: list
    dy: list
    images: list
    sec_images: list


def register_layers(source: Any, *, sec: Any = None, reg_on_ch: int = 1, template_frames: Any = None,
                    shifts: Sequence[np.ndarray] | None = None,
                    segments: Sequence[tuple[int, int]] = ()) -> RegisterLayersResult:
    """Register every layer of ``source`` (and of the second channel ``sec`` with the same shifts).

    ``template_frames``: 0-based frames of the channel ``reg_on_ch`` whose mean is the first
    template. ``shifts``: use these (one ``[nFrames x 2]`` array per layer) instead of
    calculating them. ``segments``: ranges of frames of which the second channel's mean is wanted.
    """
    n, n_layers = source.n_frames, source.n_layers
    if sec is not None and (sec.n_frames, sec.n_layers, sec.frame_shape) != (n, n_layers, source.frame_shape):
        raise ValueError("the two channels differ in size")
    sums = [LayerSums(source.frame_shape, n) for _ in range(n_layers)]
    sec_sums = [LayerSums(source.frame_shape, n, segments) for _ in range(n_layers)] if sec is not None else []
    first = _FIRST
    if shifts is None:
        while first <= int(np.max(template_frames)):
            first += _BLOCK
    edges = [0, *range(first, n, _BLOCK), n]
    done: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    with ThreadPoolExecutor(n_threads()) as pool, ThreadPoolExecutor(2) as readers:
        streams = [_ahead(s.parts(edges), readers) for s in (source, sec) if s is not None]
        try:
            registrations = None
            for (a, b), parts in zip(pairwise(edges), zip(*streams, strict=True), strict=True):
                on = parts[reg_on_ch - 1]
                if shifts is not None:
                    now = [s[a:b] for s in shifts]
                else:
                    if registrations is None:
                        registrations = [FrameRegistration(d[:, :, template_frames].astype(np.float64).mean(axis=2),
                                                           pool=pool) for d in on]
                    now = [r.add(d) for r, d in zip(registrations, on, strict=True)]
                for k in range(n_layers):
                    done[k].append(now[k])
                jobs = [(sums[k], parts[0][k], now[k]) for k in range(n_layers)]
                jobs += [(sec_sums[k], parts[1][k], now[k]) for k in range(len(sec_sums))]
                list(pool.map(lambda job: job[0].add(job[1], job[2]), jobs))
                del parts, on, jobs
        finally:
            for s in streams:
                s.close()
    xy = [np.concatenate(d) for d in done]
    return RegisterLayersResult([s[:, 0:1].copy() for s in xy], [s[:, 1:2].copy() for s in xy],
                                [s.finish() for s in sums], [s.finish() for s in sec_sums])
