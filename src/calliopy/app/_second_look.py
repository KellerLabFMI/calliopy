"""Compares the stored activity of ROIs with the raw files, with code of its own. New in Python.

MATLAB's adata check compares the mean over all ROIs with the raw data. It is meant as a second approximation with other code than
that which made the adata file: the same code run twice makes the same mistake twice. So this module uses nothing of calliopy (a test
looks at its imports). It reads the files, sorts the frames into layers, applies the saved shifts and averages the pixels itself, and
does so in another way than *Calculate activity*:

- the mean over all ROIs, in every frame: one weighted sum over the pixels of all ROIs. Finds what is wrong in a part of the recording.
- each ROI in :data:`SAMPLE` random frames. Finds one wrong ROI among many, which hardly changes the mean.

Values are compared as numbers (:func:`_same`). The shifts are those of the adata file, so a bad registration is not found here.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

__all__ = ["SAMPLE", "Compared", "File", "compare_two_photon", "compare_widefield", "rois_to_compare", "two_photon_file", "widefield_file"]

SAMPLE = 1000
"""Random frames in which each ROI is compared. An error in 1 of 100 frames of a ROI is missed with a probability of 0.99^1000 < 0.0001,
one in 1 of 1000 frames with 0.37."""
_READ_BYTES = 32 * 2**20
_FIRST = 200
"""Frames for a first estimate of the shift between scan lines. It is made again from all frames."""


class File(NamedTuple):
    """A raw file with frames of a fixed size, one after the other."""

    path: Path
    start: int
    """Bytes before the first frame."""
    skip: int
    """Values before the pixels of each frame."""
    height: int
    width: int
    dtype: str
    rows_first: bool
    """The pixels of a column follow each other (widefield), not those of a row."""
    frames: int
    """Frames that are complete."""


def two_photon_file(path: str | os.PathLike) -> File:
    """``.bin``: height and width as int16, then the pixels of all frames as int16, row by row."""
    height, width = np.fromfile(path, dtype="<i2", count=2).tolist()
    return File(Path(path), 4, 0, height, width, "<i2", False, (os.path.getsize(path) - 4) // (2 * height * width))


def widefield_file(path: str | os.PathLike) -> File:
    """``.wid``: for each frame height and width, then the pixels, column by column, all as uint16."""
    height, width = np.fromfile(path, dtype="<u2", count=2).tolist()
    return File(Path(path), 0, 2, height, width, "<u2", True, os.path.getsize(path) // (2 * (height * width + 2)))


def _read(file: File, n: int) -> Iterator[np.ndarray]:
    """The first ``n`` frames, one by one, each as a vector of pixels in the order of the file."""
    if n > file.frames:
        raise ValueError(f"{file.path.name} has {file.frames} frames, but the adata file has {n}")
    size = file.skip + file.height * file.width
    at_once = max(1, _READ_BYTES // (size * np.dtype(file.dtype).itemsize))
    with open(file.path, "rb") as f:
        f.seek(file.start)
        for a in range(0, n, at_once):
            count = min(at_once, n - a)
            part = np.fromfile(f, dtype=file.dtype, count=count * size)
            if part.size != count * size:
                raise EOFError(f"{file.path.name} ends before its last frame")
            yield from part.reshape(count, size)[:, file.skip :]


class Compared(NamedTuple):
    """The stored activity of one layer or channel against the raw files."""

    similarity: float
    """Correlation of the mean over the ROIs (MATLAB ``act_similarity``)."""
    wrong_frames: int
    """Frames in which the mean over the ROIs differs."""
    wrong_rois: tuple[int, ...]
    """0-based numbers of the ROIs that differ in at least one of the random frames."""
    worst: int
    """0-based number of the ROI that differs most, -1: there is none."""
    again: np.ndarray
    """``[frames x ROIs]``: the activity of each ROI in the random frames, from the raw files."""
    frames: np.ndarray
    """0-based numbers of these frames."""

    @property
    def good(self) -> bool:
        return self.similarity > 0.9999 and not self.wrong_frames and not self.wrong_rois


def _same(stored: np.ndarray, again: np.ndarray) -> np.ndarray:
    """Equal but for the rounding of single precision. NaN is never equal."""
    return np.abs(stored - again) <= 0.01 + 1e-5 * np.abs(again)


def rois_to_compare(items: Sequence, index_field: str = "indices", field: str = "activity") -> tuple[list[int], list[np.ndarray], np.ndarray]:
    """0-based numbers, pixels and ``[frames x ROIs]`` stored activity of the ROIs that have activity.

    Not those without pixels (none, or only pixel 1), and those that are not there in this experiment (``present`` = 0).
    """
    numbers, indices, traces = [], [], []
    for k, roi in enumerate(items):
        ix = np.asarray(roi.get(index_field, ()), dtype=np.float64).ravel()
        there = np.ravel(np.asarray(roi.get("present", 1.0), dtype=np.float64))
        if ix.size and np.any(ix != 1) and not (there.size and there[0] == 0):
            numbers.append(k)
            indices.append(ix)
            traces.append(np.asarray(roi.get(field, ()), dtype=np.float64).ravel())
    n = max((len(t) for t in traces), default=0)
    stored = np.full((n, len(traces)), np.nan)  # a trace that is too short differs in every frame
    for k, t in enumerate(traces):
        if len(t) == n:
            stored[:, k] = t
    return numbers, indices, stored


class _Rois:
    """The pixels of the ROIs of one layer, and sums over them, frame by frame."""

    def __init__(self, indices: Sequence[np.ndarray], stored: np.ndarray, height: int, width: int, frames: np.ndarray):
        self.h, self.w, self.frames = height, width, frames
        self.stored = stored
        at = [np.asarray(ix, dtype=np.float64).ravel().astype(np.int64) - 1 for ix in indices]  # MATLAB: from 1, column by column
        self.n_pixels = np.array([len(a) for a in at])
        if any(len(a) == 0 for a in at) or any(a.min() < 0 or a.max() >= height * width for a in at):
            raise ValueError("a ROI has no pixels, or pixels outside the image")
        pixels = np.concatenate(at) if at else np.zeros(0, np.int64)
        self.col, self.row = np.divmod(pixels, height)
        self.starts = np.cumsum([0, *self.n_pixels[:-1]]).astype(np.int64)
        self.weight = np.repeat(1.0 / (self.n_pixels * max(len(at), 1)), self.n_pixels)
        self.wanted = dict(zip(frames.tolist(), range(frames.size), strict=True))
        n = stored.shape[0]
        self.mean, self.mean_outside = np.zeros(n), np.zeros(n)
        self.sums, self.outside = np.zeros((frames.size, len(at))), np.zeros((frames.size, len(at)))

    def add(self, t: int, values: np.ndarray, inside: np.ndarray | None) -> None:
        """The values at all pixels in frame ``t``, and which of them are in the image (None: all)."""
        if inside is not None:
            values = np.where(inside, values, 0)
            self.mean_outside[t] = self.weight @ ~inside
        self.mean[t] = values @ self.weight
        k = self.wanted.get(t)
        if k is not None:
            self.sums[k] = np.add.reduceat(values.astype(np.float64), self.starts)
            if inside is not None:
                self.outside[k] = np.add.reduceat((~inside).astype(np.float64), self.starts)

    def result(self, fill: float = 0.0) -> Compared:
        again = (self.sums + self.outside * fill) / self.n_pixels
        mean = self.mean + self.mean_outside * fill
        stored_mean = self.stored.mean(axis=1)
        wrong = ~_same(self.stored[self.frames], again)
        off = np.nan_to_num(np.abs(self.stored[self.frames] - again), nan=np.inf).max(axis=0, initial=0.0)
        if np.ptp(mean) == 0 or np.isnan(stored_mean).any() or np.ptp(stored_mean) == 0:
            similarity = float(np.all(_same(stored_mean, mean)))
        else:
            similarity = float(np.corrcoef(stored_mean, mean)[0, 1])
        return Compared(similarity, int(np.sum(~_same(stored_mean, mean))), tuple(np.flatnonzero(wrong.any(axis=0)).tolist()),
                        int(np.argmax(off)), again, self.frames)


_NOTHING = Compared(1.0, 0, (), -1, np.zeros((0, 0)), np.zeros(0, np.int64))


def _pick(n: int, sample: int | None, rng: np.random.Generator | None) -> np.ndarray:
    if sample is None or sample >= n:
        return np.arange(n)
    return np.sort((rng or np.random.default_rng()).choice(n, sample, replace=False))


def compare_widefield(files: Sequence[File], indices: Sequence[np.ndarray], stored: np.ndarray, *, sample: int | None = SAMPLE,
                      rng: np.random.Generator | None = None) -> Compared:
    """One channel of a widefield recording. ``stored``: ``[frames x ROIs]``. ``sample=None``: each ROI in every frame."""
    if not len(indices):
        return _NOTHING
    n = sum(f.frames for f in files)
    if stored.shape[0] != n:
        return Compared(0.0, max(n, stored.shape[0]), tuple(range(len(indices))), 0, np.zeros((0, len(indices))), np.zeros(0, np.int64))
    rois = _Rois(indices, stored, files[0].height, files[0].width, _pick(n, sample, rng))
    at = rois.col * rois.h + rois.row
    t = 0
    for file in files:
        if (file.height, file.width) != (rois.h, rois.w):
            raise ValueError(f"{file.path.name} has another frame size than the first file")
        for frame in _read(file, file.frames):
            rois.add(t, frame[at], None)
            t += 1
    return rois.result()


# ---------------------------------------------------------------------------------- two-photon
def _whole(x: np.ndarray) -> np.ndarray:
    """Rounded as MATLAB does, halves away from zero."""
    return (np.sign(x) * np.floor(np.abs(x) + 0.5)).astype(np.int64)


class _Mean:
    """Mean image of the shifted frames of a layer, and the value for what comes from outside the image."""

    def __init__(self, height: int, width: int):
        self.sum = np.zeros((height, width))
        self.corners = np.zeros((height + 1, width + 1))  # where the area that a frame covers begins and ends
        self.first_pixel: list[int] = []

    def add(self, image: np.ndarray, down: int, right: int) -> None:
        h, w = image.shape
        self.first_pixel.append(int(image[0, 0]))
        top, bottom = max(0, -down), min(h, h - down)
        left, end = max(0, -right), min(w, w - right)
        if top < bottom and left < end:
            self.sum[top:bottom, left:end] += image[top + down : bottom + down, left + right : end + right]
            self.corners[top, left] += 1
            self.corners[bottom, end] += 1
            self.corners[top, end] -= 1
            self.corners[bottom, left] -= 1

    def fill(self) -> int:
        """The median of the first pixel of the image over all frames."""
        return int(_whole(np.median(self.first_pixel)))

    def line_shift(self) -> int:
        """Columns by which the scan lines 0, 2, 4, ... have to move to the right to fit the others.

        Where the correlation with their neighbours is highest, for shifts up to half the width.
        """
        n = len(self.first_pixel)
        covered = self.corners.cumsum(axis=0).cumsum(axis=1)[:-1, :-1]
        image = (self.sum + (n - covered) * self.fill()) / n
        h, w = image.shape
        image = image - image.mean(axis=1, keepdims=True)
        lines = np.fft.rfft(image, 2 * w, axis=1)
        even = np.arange(h - 1) // 2 * 2 + np.arange(h - 1) % 2 * 2  # of each pair of neighbours
        odd = np.arange(h - 1) // 2 * 2 + 1
        found = np.fft.irfft((lines[even] * lines[odd].conj()).sum(axis=0), 2 * w)
        lags = np.arange(-(w - 1 - w // 2), w - w // 2)
        return -int(lags[np.argmax(found[lags] / (w - np.abs(lags)))])


class _Layer:
    def __init__(self, rois: _Rois, shifts: np.ndarray, line_shift: int):
        self.rois, self.line_shift = rois, line_shift
        self.mean = _Mean(rois.h, rois.w)
        self.shifts = _whole(shifts)
        # where the pixels of the ROIs were before the scan lines were corrected
        self.row = rois.row
        self.col = np.where(rois.row % 2 == 0, (rois.col - line_shift) % rois.w, rois.col)
        self.at = self.row * rois.w + self.col
        self.edge = self.row.min(), self.row.max(), self.col.min(), self.col.max()

    def add(self, t: int, frame: np.ndarray) -> None:
        h, w = self.rois.h, self.rois.w
        down, right = self.shifts[t].tolist()
        self.mean.add(frame.reshape(h, w), down, right)
        top, bottom, left, end = self.edge
        if top + down >= 0 and bottom + down < h and left + right >= 0 and end + right < w:
            self.rois.add(t, frame[self.at + down * w + right], None)
            return
        row, col = self.row + down, self.col + right
        inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
        self.rois.add(t, frame[np.where(inside, row * w + col, 0)], inside)


def compare_two_photon(files: Sequence[File], counts: Sequence[int], shifts: Sequence[np.ndarray], indices: Sequence[Sequence[np.ndarray]],
                       stored: Sequence[np.ndarray], *, order: Sequence[int] | None = None, sample: int | None = SAMPLE,
                       rng: np.random.Generator | None = None) -> list[Compared]:
    """All layers of a two-photon recording.

    Parameters
    ----------
    files
        The ``.bin`` files of the channel, with their layers in turns.
    counts
        Frames of each file that are in the adata file, of one layer.
    shifts
        Per layer ``[frames x 2]``: ``dx`` (rows) and ``dy`` (columns) of the adata file, for the frames in ``counts``.
    indices, stored
        Per layer the pixels of each ROI, and ``[frames x ROIs]``.
    order
        For each layer of the adata file its place in the file (default: the same).
    sample
        None: each ROI in every frame.
    """
    n_layers, n = len(shifts), sum(counts)
    order = range(n_layers) if order is None else order
    height, width = files[0].height, files[0].width
    if any((f.height, f.width) != (height, width) for f in files):
        raise ValueError("the frame size changes between files")
    out: list[Compared | None] = [None] * n_layers
    todo = {}
    for k in range(n_layers):
        if not len(indices[k]):
            out[k] = _NOTHING
        elif len(shifts[k]) != n or stored[k].shape[0] != n:
            m = len(indices[k])
            out[k] = Compared(0.0, max(n, stored[k].shape[0]), tuple(range(m)), 0, np.zeros((0, m)), np.zeros(0, np.int64))
        else:
            todo[k] = _pick(n, sample, rng)

    def frames(most: int | None = None) -> Iterator[tuple[int, int, np.ndarray]]:
        """Frame number, place of the layer in the file, pixels."""
        first = 0
        for file, count in zip(files, counts, strict=True):
            m = count if most is None else min(count, most - first)
            for i, frame in enumerate(_read(file, m * n_layers)):
                yield first + i // n_layers, i % n_layers, frame
            first += m

    places = {order[k]: k for k in todo}
    beginning = {k: _Mean(height, width) for k in todo}
    for t, place, frame in frames(min(n, _FIRST)) if todo else ():
        if place in places:
            k = places[place]
            beginning[k].add(frame.reshape(height, width), *_whole(shifts[k][t]).tolist())
    line_shifts = {k: m.line_shift() for k, m in beginning.items()}
    while todo:
        layers = {k: _Layer(_Rois(indices[k], stored[k], height, width, wanted), shifts[k], line_shifts[k]) for k, wanted in todo.items()}
        places = {order[k]: layers[k] for k in todo}
        for t, place, frame in frames():
            if place in places:
                places[place].add(t, frame)
        for k, layer in layers.items():
            exact = layer.mean.line_shift()
            if exact == line_shifts[k]:
                out[k] = layer.rois.result(layer.mean.fill())
                del todo[k]
            line_shifts[k] = exact  # another one than at the beginning: once more, with this one
    return out
