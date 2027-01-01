"""Find cells in the images of a two-photon layer: all of them, or the one at a place. New in Python.

Replaces Cellpose and the box with a threshold of RoiQuest. A small network (:mod:`calliopy.rois._cell_net`), trained with cells that
people have drawn, finds all cells. For the one at a place, the best closed outline around it is searched, on which the image
gets darker towards the outside, by dynamic programming over directions and radii, so cells with a dark nucleus are filled as well.

All positions are 0-based ``(row, column)`` pixels. ``pixel`` is the width of a pixel divided by its height: two-photon images
are scanned as squares, whatever their number of rows and columns, so it is ``rows / columns`` (:func:`pixel_shape`).
Distances (``diameter``) are in units of the height of a pixel.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import NamedTuple

import numpy as np
import scipy.ndimage as ndi
from scipy import fft

from ._cell_net import CELL, RAYS, network

__all__ = ["CellCandidates", "find_cells", "mixture", "outline_at", "pick_cells", "pixel_shape", "typical_diameter"]

_DIRECTIONS = 2 * RAYS
_ANGLES = np.arange(_DIRECTIONS) * 2 * np.pi / _DIRECTIONS
_SIN, _COS = np.sin(_ANGLES), np.cos(_ANGLES)
_ROWS = 400
"""Rows of the images that the network was trained with."""


class CellCandidates(NamedTuple):
    """Result of :func:`find_cells`, the most likely cell first. Cells do not overlap."""

    pixels: list[np.ndarray]
    """Per cell the 0-based ``(n, 2)`` rows and columns of its pixels."""
    likely: np.ndarray
    """Per cell how likely it is one that a person would select, 0 to 1."""


def pixel_shape(shape: tuple[int, ...]) -> float:
    """Width of a pixel by its height in a two-photon image, which is scanned as a square."""
    return shape[0] / shape[1]


def _even(image: np.ndarray, pixel: float) -> np.ndarray:
    """The image with pixels as wide as high, without values that are not finite."""
    im = np.asarray(image, dtype=np.float64)
    if not np.isfinite(im).all():
        good = im[np.isfinite(im)]
        im = np.where(np.isfinite(im), im, np.median(good) if good.size else 0.0)
    if abs(pixel - 1) < 0.02:
        return im
    if pixel < 1:  # several narrow pixels make one
        im = ndi.gaussian_filter1d(im, 0.4 * np.sqrt(max(1 / pixel**2 - 1, 0)), axis=1)
    columns = np.arange(max(round(im.shape[1] * pixel), 1)) / pixel
    return ndi.map_coordinates(im, np.meshgrid(np.arange(im.shape[0]), columns, indexing="ij"), order=1, mode="nearest")


@lru_cache(64)
def _damping(n: int, sigma: float) -> np.ndarray:
    """What a Gaussian filter, cut off at 4 sigma like scipy's, leaves of each cosine over ``n`` pixels."""
    k = np.arange(-int(4 * sigma + 0.5), int(4 * sigma + 0.5) + 1)
    weight = np.exp(-0.5 * (k / sigma) ** 2)
    return np.cos(np.pi * np.arange(n)[:, None] * k / n) @ (weight / weight.sum())


def _smooth(image: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """The same as ``scipy.ndimage.gaussian_filter``, by cosine transforms: several times quicker for a wide filter."""
    rows, columns = (_damping(n, float(s)) for n, s in zip(image.shape, sigma, strict=True))
    return fft.idctn(fft.dctn(image) * rows[:, None] * columns)


def normalise(image: np.ndarray, diameter: float, pixel: float = 1.0) -> np.ndarray:
    """The image without slow changes of brightness, and with the same contrast everywhere."""
    size = np.array([1, 1 / pixel]) * diameter
    x = image - _smooth(np.asarray(image, float), 1.2 * size)
    return x / np.sqrt(np.maximum(_smooth(x * x, 2.5 * size), 0) + 1e-9 * image.var() + 1e-12)


def mixture(images: Sequence[np.ndarray], diameter: float, pixel: float = 1.0) -> np.ndarray:
    """Mean of images of the same place, each with the same contrast everywhere: a cell that only one of them shows well can be seen."""
    even = [np.nan_to_num(np.asarray(im, float), nan=float(np.nanmedian(im)) if np.isfinite(im).any() else 0.0) for im in images]
    return np.mean([normalise(im, diameter, pixel) for im in even], axis=0)


def _prepared(image: np.ndarray, diameter: float, pixel: float) -> np.ndarray:
    return normalise(ndi.gaussian_filter(_even(image, pixel), 0.07 * diameter), diameter)


def _outlines(n: np.ndarray, y: np.ndarray, x: np.ndarray, diameter: float) -> np.ndarray:
    """Radius in each direction of the best closed outline around each place."""
    count = len(y)
    radii = np.arange(0.2, 0.85, 0.05) * diameter
    step = 0.09 * diameter

    def sample(r):
        at = np.broadcast_arrays(y[:, None, None] + _SIN[None, :, None] * r, x[:, None, None] + _COS[None, :, None] * r)
        return ndi.map_coordinates(n, at, order=1, mode="nearest")

    drop = sample(radii - step) - sample(radii + step)
    drop /= np.abs(drop).max((1, 2), keepdims=True) + 1e-9
    gain = drop - 0.25 * ((radii / diameter - 0.5) / 0.25) ** 2
    # three laps, of which the middle one is closed
    total = np.zeros((count, len(radii)))
    back = np.zeros((3 * _DIRECTIONS, count, len(radii)), np.int8)
    for t in range(len(back)):
        pad = np.pad(total, ((0, 0), (1, 1)), constant_values=-1e9)
        options = np.stack([pad[:, :-2] - 0.12, pad[:, 1:-1], pad[:, 2:] - 0.12])
        back[t] = options.argmax(0) - 1
        total = options.max(0) + gain[:, t % _DIRECTIONS]
    out = np.zeros((count, _DIRECTIONS))
    each, k = np.arange(count), total.argmax(1)
    for t in range(len(back) - 1, _DIRECTIONS - 1, -1):
        if t < 2 * _DIRECTIONS:
            out[:, t % _DIRECTIONS] = radii[k]
        k = k + back[t][each, k]
    return out


def _fill(y: float, x: float, outline: np.ndarray, shape: tuple[int, ...], pixel: float) -> np.ndarray:
    """0-based ``(n, 2)`` pixels of the image inside an outline around ``(y, x)`` in even pixels."""
    m = outline.max() + 1
    rows = np.arange(max(int(y - m), 0), min(int(y + m) + 2, shape[0]))
    columns = np.arange(max(int((x - m) / pixel), 0), min(int((x + m) / pixel) + 2, shape[1]))
    if not len(rows) or not len(columns):
        return np.zeros((0, 2), int)
    dy, dx = np.meshgrid(rows - y, columns * pixel - x, indexing="ij")
    turn = np.arctan2(dy, dx) % (2 * np.pi) * _DIRECTIONS / (2 * np.pi)
    i = np.floor(turn).astype(int)
    part = turn - i
    inside = np.hypot(dy, dx) <= outline[i % _DIRECTIONS] * (1 - part) + outline[(i + 1) % _DIRECTIONS] * part
    r, c = np.nonzero(inside)
    return np.column_stack([rows[r], columns[c]])


def pick_cells(pixels: list[np.ndarray], likely: np.ndarray, shape: tuple[int, ...], *, taken: np.ndarray | None = None,
               valid: np.ndarray | None = None, min_likely: float = 0.02, min_pixels: int = 20,
               max_overlap: float = 0.25) -> CellCandidates:
    """The most likely ones that do not overlap each other or what is ``taken``; see :func:`find_cells`."""
    used = np.zeros(shape[:2], bool) if taken is None else np.array(taken, bool)
    out, p = [], []
    for i in np.argsort(-likely, kind="stable"):
        if likely[i] < min_likely:
            break
        px = pixels[i]
        if len(px) < min_pixels or (valid is not None and not valid[px[:, 0], px[:, 1]].all()):
            continue
        free = ~used[px[:, 0], px[:, 1]]
        if free.mean() < 1 - max_overlap or free.sum() < min_pixels:
            continue
        out.append(px[free])
        p.append(likely[i])
        used[px[free, 0], px[free, 1]] = True
    return CellCandidates(out, np.array(p))


def _network_images(template: np.ndarray, act_map: np.ndarray | None, diameter: float | None,
                    pixel: float) -> tuple[np.ndarray, float]:
    """Both images as the network knows them, and how many times larger they are."""
    scale = CELL / diameter if diameter else _ROWS / np.shape(template)[0]
    out = []
    for image in (template, template if act_map is None else act_map):
        im = _even(image, pixel)
        if abs(scale - 1) > 0.02:
            if scale < 1:
                im = ndi.gaussian_filter(im, 0.4 * np.sqrt(1 / scale**2 - 1))
            im = ndi.zoom(im, scale, order=1, mode="nearest", grid_mode=True)
        out.append(np.clip(normalise(im, CELL), -4, 6))
    return np.array(out), scale


def find_cells(template: np.ndarray, act_map: np.ndarray | None = None, *, diameter: float | None = None, pixel: float = 1.0,
               taken: np.ndarray | None = None, valid: np.ndarray | None = None, min_likely: float = 0.05,
               min_pixels: int = 20) -> CellCandidates:
    """Suggest cells in a layer.

    Parameters
    ----------
    template, act_map
        ``(H, W)`` mean image and activity map of the layer.
    diameter
        Diameter of a typical cell, in heights of a pixel. Only needed for images with another magnification than usual:
        without it the network expects cells of about the size that they have in the lab's images, 3 to 4 % of its height.
    pixel
        Width of a pixel by its height (:func:`pixel_shape`).
    taken, valid
        Boolean ``(H, W)``: pixels of cells that exist already, and pixels on which a cell may lie.
    min_likely
        Leave out what is less likely than this. The caller can show fewer: the result is sorted.
    min_pixels
        Smallest size of a cell.
    """
    if np.ptp(_even(template, 1.0)) == 0:
        return CellCandidates([], np.zeros(0))
    images, scale = _network_images(template, act_map, diameter, pixel)
    likely, edge = network(images)
    likely = ndi.gaussian_filter(likely, 0.7)
    y, x = np.nonzero((likely == ndi.maximum_filter(likely, 3)) & (likely >= min_likely))
    edge = edge[:, y, x].repeat(2, 0) / scale  # to the 32 directions of _fill
    edge[1::2] = (edge[1::2] + np.roll(edge[::2], -1, 0)) / 2
    shape = np.shape(template)
    # pixel (0, 0) of the network is the middle of the first 2 x 2 pixels
    pixels = [_fill((2 * i + 1) / scale - 0.5, (2 * j + 1) / scale - 0.5, e, shape, pixel) for i, j, e in zip(y, x, edge.T, strict=True)]
    return pick_cells(pixels, likely[y, x], shape, taken=taken, valid=valid, min_likely=min_likely, min_pixels=min_pixels)


def outline_at(image: np.ndarray | Sequence[np.ndarray], row: float, column: float, *, diameter: float, pixel: float = 1.0,
               taken: np.ndarray | None = None, valid: np.ndarray | None = None) -> np.ndarray:
    """The cell at a place of an image, or of several images of the same place together, as 0-based ``(n, 2)`` pixels. Pixels that are ``taken`` or not ``valid`` are left out.

    The first image, the mean image, counts three times as much as each of the others: it shows the edge of most cells best, and the activity
    map still helps with cells that only stand out there.
    The outline is searched around the place and once more around the middle of what was found, so the place need not be exact.
    """
    m = int(6 * diameter)
    r0, c0 = max(int(row) - m, 0), max(int(column) - int(m / pixel), 0)
    images = [image] if isinstance(image, np.ndarray) else image
    parts = [np.asarray(im)[r0 : int(row) + m + 1, c0 : int(column) + int(m / pixel) + 1] for im in images]
    part = parts[0]
    n = np.average([_prepared(p, diameter, pixel) for p in parts], axis=0, weights=[3.0] + [1.0] * (len(parts) - 1))
    y, x = np.array([row - r0], float), np.array([(column - c0) * pixel], float)
    for _ in range(2):
        outline = _outlines(n, y, x, diameter)
        y, x = y + (outline * _SIN).mean(1), x + (outline * _COS).mean(1)
    outline = _outlines(n, y, x, diameter)
    px = _fill(y[0], x[0], outline[0], part.shape, pixel) + (r0, c0)
    good = np.ones(len(px), bool)
    if taken is not None:
        good &= ~np.asarray(taken, bool)[px[:, 0], px[:, 1]]
    if valid is not None:
        good &= np.asarray(valid, bool)[px[:, 0], px[:, 1]]
    return px[good]


def typical_diameter(pixels: list[np.ndarray], pixel: float = 1.0) -> float | None:
    """Median diameter of cells, of disks with the same area; None without cells."""
    sizes = [len(p) for p in pixels if len(p)]
    return float(2 * np.sqrt(np.median(sizes) * pixel / np.pi)) if sizes else None
