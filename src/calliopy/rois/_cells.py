"""Find cells in the images of a two-photon layer: all of them, or the one at a place. New in Python.

Replaces Cellpose and the box with a threshold of RoiQuest. A cell is a closed outline around a center, on which the image
gets darker towards the outside. The best outline is found by dynamic programming over directions and radii, so cells with a
dark nucleus are filled as well. To find all cells, places where a disk is brighter than its surround are the candidates;
a small logistic model, fitted as `_cell_model` says, says how likely each one is a cell.

All positions are 0-based ``(row, column)`` pixels. ``pixel`` is the width of a pixel divided by its height: two-photon images
are scanned as squares, whatever their number of rows and columns, so it is ``rows / columns`` (:func:`pixel_shape`).
Distances (``diameter``) are in units of the height of a pixel.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import scipy.ndimage as ndi

from ._cell_model import CENTER, SCALE, WEIGHTS

__all__ = ["CellCandidates", "find_cells", "outline_at", "pick_cells", "pixel_shape", "typical_diameter"]

_DIRECTIONS = 32
_ANGLES = np.arange(_DIRECTIONS) * 2 * np.pi / _DIRECTIONS
_SIN, _COS = np.sin(_ANGLES), np.cos(_ANGLES)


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


def normalise(image: np.ndarray, diameter: float) -> np.ndarray:
    """The image without slow changes of brightness, and with the same contrast everywhere."""
    x = image - ndi.gaussian_filter(image, 1.2 * diameter)
    return x / np.sqrt(ndi.gaussian_filter(x * x, 2.5 * diameter) + 1e-9 * image.var() + 1e-12)


def _prepared(image: np.ndarray, diameter: float, pixel: float) -> np.ndarray:
    return normalise(ndi.gaussian_filter(_even(image, pixel), 0.07 * diameter), diameter)


def _blobs(n: np.ndarray, diameter: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Places where a disk is brighter than the ring around it: rows, columns, radii, contrast."""
    radii = np.linspace(0.32, 0.68, 6) * diameter
    responses = []
    for r in radii:
        m = int(np.ceil(1.7 * r))
        y, x = np.mgrid[-m : m + 1, -m : m + 1]
        q = np.hypot(y, x)
        inside = np.clip(r - q + 0.5, 0, 1)
        around = np.clip(1.6 * r - q + 0.5, 0, 1) - np.clip(1.05 * r - q + 0.5, 0, 1)
        kernel = inside / inside.sum() - around / around.sum()
        responses.append(ndi.convolve(n, kernel, mode="nearest") * np.sqrt(inside.sum()) / diameter)
    stack = np.array(responses)
    best, which = stack.max(0), stack.argmax(0)
    y, x = np.nonzero((best == ndi.maximum_filter(best, size=int(0.45 * diameter) | 1)) & (best > 0))
    return y.astype(float), x.astype(float), radii[which[y, x]], best[y, x]


def _outlines(n: np.ndarray, y: np.ndarray, x: np.ndarray, diameter: float,
              radius: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Radius in each direction of the best closed outline around each place, and how much darker it is outside."""
    count = len(y)
    radii = np.arange(0.2, 0.85, 0.05) * diameter
    step = 0.09 * diameter

    def sample(r):
        at = np.broadcast_arrays(y[:, None, None] + _SIN[None, :, None] * r, x[:, None, None] + _COS[None, :, None] * r)
        return ndi.map_coordinates(n, at, order=1, mode="nearest")

    if count == 0:
        return np.zeros((0, _DIRECTIONS)), np.zeros((0, _DIRECTIONS))
    drop = sample(radii - step) - sample(radii + step)
    drop /= np.abs(drop).max((1, 2), keepdims=True) + 1e-9
    if radius is None:
        expected = np.broadcast_to(-0.25 * ((radii / diameter - 0.5) / 0.25) ** 2, (count, 1, len(radii)))
    else:
        expected = (-0.35 * ((radii[None] - radius[:, None]) / (0.3 * radius[:, None])) ** 2)[:, None]
    gain = drop + expected
    # three laps, of which the middle one is closed
    total = np.zeros((count, len(radii)))
    back = np.zeros((3 * _DIRECTIONS, count, len(radii)), np.int8)
    for t in range(len(back)):
        pad = np.pad(total, ((0, 0), (1, 1)), constant_values=-1e9)
        options = np.stack([pad[:, :-2] - 0.12, pad[:, 1:-1], pad[:, 2:] - 0.12])
        back[t] = options.argmax(0) - 1
        total = options.max(0) + gain[:, t % _DIRECTIONS]
    out, edge = np.zeros((count, _DIRECTIONS)), np.zeros((count, _DIRECTIONS))
    each, k = np.arange(count), total.argmax(1)
    for t in range(len(back) - 1, _DIRECTIONS - 1, -1):
        if t < 2 * _DIRECTIONS:
            out[:, t % _DIRECTIONS] = radii[k]
            edge[:, t % _DIRECTIONS] = drop[each, t % _DIRECTIONS, k]
        k = k + back[t][each, k]
    return out, edge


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


def _features(n: np.ndarray, active: np.ndarray, y: np.ndarray, x: np.ndarray, outline: np.ndarray, edge: np.ndarray,
              contrast: np.ndarray, diameter: float) -> np.ndarray:
    def ring(image, part):
        at = np.broadcast_arrays(y[:, None] + _SIN * outline * part, x[:, None] + _COS * outline * part)
        return ndi.map_coordinates(image, at, order=1, mode="nearest")

    inner, outer = ring(n, 0.75), ring(n, 1.3)
    act = [ring(active, part).mean(1) for part in (0.5, 0.9, 1.4)]
    return np.stack([
        contrast, edge.mean(1), np.percentile(edge, 20, 1), outline.mean(1) / diameter, outline.std(1) / outline.mean(1),
        *(ring(n, part).mean(1) for part in (0, 0.35, 0.7, 0.95, 1.25, 1.6)),
        inner.std(1), outer.std(1), (inner - outer).min(1), np.percentile(inner - outer, 20, 1), *act, act[0] - act[2]], 1)


def _candidates(template: np.ndarray, act_map: np.ndarray | None, diameter: float, pixel: float):
    n = _prepared(template, diameter, pixel)
    active = n if act_map is None else _prepared(act_map, diameter, pixel)
    parts = []
    for source, image in enumerate((n,) if act_map is None else (n, active)):
        y, x, radius, contrast = _blobs(image, diameter)
        outline, edge = _outlines(image, y, x, diameter, radius)
        features = np.column_stack([_features(n, active, y, x, outline, edge, contrast, diameter), np.full(len(y), float(source))])
        parts.append((y, x, outline, features))
    return tuple(np.concatenate(p) for p in zip(*parts, strict=True))


def _likely(features: np.ndarray) -> np.ndarray:
    z = np.clip((features - CENTER) / SCALE, -4, 4)
    return 1 / (1 + np.exp(-(WEIGHTS[0] + np.hstack([z, z**2]) @ WEIGHTS[1:])))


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


def find_cells(template: np.ndarray, act_map: np.ndarray | None = None, *, diameter: float, pixel: float = 1.0,
               taken: np.ndarray | None = None, valid: np.ndarray | None = None, min_likely: float = 0.02,
               min_pixels: int = 20) -> CellCandidates:
    """Suggest cells in a layer.

    Parameters
    ----------
    template, act_map
        ``(H, W)`` mean image and activity map of the layer. Cells are looked for in both.
    diameter
        Diameter of a typical cell, in heights of a pixel; see :func:`typical_diameter`.
    pixel
        Width of a pixel by its height (:func:`pixel_shape`).
    taken, valid
        Boolean ``(H, W)``: pixels of cells that exist already, and pixels on which a cell may lie.
    min_likely
        Leave out what is less likely than this. The caller can show fewer: the result is sorted.
    min_pixels
        Smallest size of a cell.
    """
    y, x, outline, features = _candidates(template, act_map, diameter, pixel)
    likely = _likely(features)
    keep = np.flatnonzero(likely >= min_likely)
    shape = np.shape(template)
    pixels = [_fill(y[i], x[i], outline[i], shape, pixel) for i in keep]
    return pick_cells(pixels, likely[keep], shape, taken=taken, valid=valid, min_likely=min_likely, min_pixels=min_pixels)


def outline_at(image: np.ndarray, row: float, column: float, *, diameter: float, pixel: float = 1.0,
               taken: np.ndarray | None = None, valid: np.ndarray | None = None) -> np.ndarray:
    """The cell at a place of an image, as 0-based ``(n, 2)`` pixels. Pixels that are ``taken`` or not ``valid`` are left out.

    The outline is searched around the place and once more around the middle of what was found, so the place need not be exact.
    """
    m = int(6 * diameter)
    r0, c0 = max(int(row) - m, 0), max(int(column) - int(m / pixel), 0)
    part = np.asarray(image)[r0 : int(row) + m + 1, c0 : int(column) + int(m / pixel) + 1]
    n = _prepared(part, diameter, pixel)
    y, x = np.array([row - r0], float), np.array([(column - c0) * pixel], float)
    for _ in range(2):
        outline, _edge = _outlines(n, y, x, diameter)
        y, x = y + (outline * _SIN).mean(1), x + (outline * _COS).mean(1)
    outline, _edge = _outlines(n, y, x, diameter)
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
