"""Follow cells from one recording of a site to another one of another day. New in Python.

Between days the brain moves and is deformed a little, so each cell moves differently from its neighbours. RoiQuest compared a
window around each cell on its own, and a window with little in it could go anywhere. Here a smooth deformation is found first,
from many overlapping windows of which those that disagree with their neighbours are left out; then each cell is placed exactly,
close to where the deformation puts it.

All positions are 0-based ``(row, column)`` pixels, displacements ``(rows, columns)`` from the reference to the other image.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import scipy.ndimage as ndi
from scipy.fft import irfft2, next_fast_len, rfft2

from ._cells import _even, normalise

__all__ = ["DayMap", "Followed"]


class Followed(NamedTuple):
    """Result of :meth:`DayMap.follow`, one row per cell."""

    displacement: np.ndarray
    """``(n, 2)`` rows and columns from the reference to the image, with fractions."""
    similarity: np.ndarray
    """Correlation of the surround of the cell in the two images, -1 to 1."""
    surround: np.ndarray
    """``(n, 2)`` displacement of the tissue around the cell, from the smooth deformation alone."""
    contrast: np.ndarray
    """``(n, 2)`` how much brighter the cell is than the ring around it, in the reference and in the image."""


def _phase(image: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Displacement of the whole image from the reference."""
    window = np.outer(np.hanning(ref.shape[0]), np.hanning(ref.shape[1]))
    c = np.fft.rfft2(image * window) * np.conj(np.fft.rfft2(ref * window))
    c = ndi.gaussian_filter(np.fft.irfft2(c / np.sqrt(np.abs(c) + 1e-9), ref.shape), 1, mode="wrap")
    k = np.unravel_index(c.argmax(), c.shape)
    return np.array([(v + n // 2) % n - n // 2 for v, n in zip(k, ref.shape, strict=True)], float)


def _patches(image: np.ndarray, at: np.ndarray, half: int) -> np.ndarray:
    o = np.arange(-half, half + 1.0)
    where = np.broadcast_arrays(at[:, 0, None, None] + o[None, :, None], at[:, 1, None, None] + o[None, None, :])
    return ndi.map_coordinates(image, where, order=1, mode="constant", cval=0.0)


def _place(ref: np.ndarray, image: np.ndarray, at: np.ndarray, guess: np.ndarray, half: int, reach: int,
           stay: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Best displacement of the windows at ``at`` near ``guess``: displacement, correlation, lead over the second best."""
    if not len(at):
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0)
    template, search = _patches(ref, at, half), _patches(image, at + guess, half + reach)
    g = np.exp(-(np.arange(-half, half + 1) ** 2) / (2 * (0.6 * half) ** 2))
    weight = np.outer(g, g)
    weight /= weight.sum()
    template = template - (template * weight).sum((1, 2), keepdims=True)
    template /= np.sqrt((template**2 * weight).sum((1, 2), keepdims=True)) + 1e-9
    n = 2 * reach + 1
    size = (next_fast_len(search.shape[1], real=True),) * 2  # only places where the whole window lies inside are used

    def correlate(a, kernel):
        return irfft2(a * np.conj(rfft2(kernel.astype(np.float32), size)), size)[..., :n, :n]

    seen = rfft2(search, size)
    mean = correlate(seen, weight[None])
    var = correlate(rfft2(search * search, size), weight[None]) - mean * mean
    c = correlate(seen, template * weight) / np.sqrt(np.maximum(var, 1e-4))
    o = np.arange(-reach, reach + 1)
    score = c - stay * (o[:, None] ** 2 + o[None] ** 2)
    iy, ix = np.divmod(score.reshape(len(at), -1).argmax(1), n)
    each = np.arange(len(at))
    far = (np.abs(o[None, :, None] - o[iy][:, None, None]) > 2) | (np.abs(o[None, None, :] - o[ix][:, None, None]) > 2)
    lead = score[each, iy, ix] - np.where(far, score, -1).max((1, 2))

    def fraction(values, i):
        k = np.clip(i, 1, n - 2)
        a, b, d = (values(k + e) for e in (-1, 0, 1))
        return np.where((i > 0) & (i < n - 1), np.clip((a - d) / (2 * (a - 2 * b + d) - 1e-9), -0.5, 0.5), 0)

    fine = np.stack([o[iy] + fraction(lambda k: score[each, k, ix], iy), o[ix] + fraction(lambda k: score[each, iy, k], ix)], 1)
    return guess + fine, c[each, iy, ix], lead


def _smooth(at: np.ndarray, values: np.ndarray, weights: np.ndarray, width: float, to: np.ndarray) -> np.ndarray:
    d = ((to[:, None] - at[None]) ** 2).sum(-1)
    k = np.exp(-(d - d.min(1, keepdims=True)) / (2 * width**2)) * (weights[None] + 1e-9)
    return (k @ values) / k.sum(1, keepdims=True)


def _agreeing(at: np.ndarray, values: np.ndarray, weights: np.ndarray, width: float) -> np.ndarray:
    """The weights, 0 for windows that moved differently from those around them."""
    for _ in range(3):
        off = np.hypot(*(values - _smooth(at, values, weights, 0.8 * width, at)).T)
        typical = np.median(off[weights > 0]) if (weights > 0).any() else 1.0
        weights = weights * (off < 4 * max(typical, 0.4))
    return weights


class DayMap:
    """How a layer is deformed from the reference to the image of another day. Made once, used for any number of cells.

    Parameters
    ----------
    ref, image
        ``(H, W)`` mean images of the same layer in the two recordings.
    diameter, pixel
        Diameter of a typical cell and shape of a pixel, as in :func:`calliopy.rois.find_cells`.
    """

    def __init__(self, ref: np.ndarray, image: np.ndarray, *, diameter: float, pixel: float = 1.0):
        self.diameter, self.pixel = diameter, pixel
        self._ref, self._image = (normalise(ndi.gaussian_filter(_even(im, pixel), 0.07 * diameter), diameter).astype(np.float32)
                                  for im in (ref, image))
        start = _phase(self._image, self._ref)
        known: tuple | None = None
        for half, reach, step, width in ((3.2, 1.6, 1.8, 4.0), (1.9, 0.6, 1.2, 2.2)):
            grid = np.meshgrid(*(np.arange(step * diameter / 2, s, step * diameter) for s in self._ref.shape), indexing="ij")
            at = np.stack([g.ravel() for g in grid], 1)
            guess = np.tile(start, (len(at), 1)) if known is None else _smooth(*known, at)
            values, match, lead = _place(self._ref, self._image, at, guess, int(half * diameter), max(int(reach * diameter), 2))
            weights = np.clip(match - 0.15, 0, 1) ** 2 * np.clip(lead, 0, 0.3)
            known = (at, values, _agreeing(at, values, weights, width * diameter), width * diameter)
        self._known = known

    def surround(self, places: np.ndarray) -> np.ndarray:
        """Displacement ``(n, 2)`` of the tissue at 0-based ``(n, 2)`` places of the reference."""
        return _smooth(*self._known, np.asarray(places, float).reshape(-1, 2) * (1, self.pixel)) / (1, self.pixel)

    def follow(self, centers: np.ndarray) -> Followed:
        """Where the cells with these 0-based ``(n, 2)`` centers in the reference are in the image."""
        at = np.asarray(centers, float).reshape(-1, 2) * (1, self.pixel)
        around = _smooth(*self._known, at)
        reach = max(int(0.3 * self.diameter), 2)
        moved, match, _ = _place(self._ref, self._image, at, around, int(0.9 * self.diameter), reach, stay=0.25 / reach**2)
        contrast = np.column_stack([self._contrast(self._ref, at), self._contrast(self._image, at + moved)])
        return Followed(moved / (1, self.pixel), match, around / (1, self.pixel), contrast)

    def _contrast(self, image: np.ndarray, at: np.ndarray) -> np.ndarray:
        half = int(np.ceil(0.9 * self.diameter))
        y, x = np.mgrid[-half : half + 1, -half : half + 1]
        far = np.hypot(y, x) / self.diameter
        inside, ring = far <= 0.4, (far > 0.6) & (far <= 0.85)
        seen = _patches(image, at, half)
        return seen[:, inside].mean(1) - np.percentile(seen[:, ring], 40, axis=1)
