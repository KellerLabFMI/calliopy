"""The network that finds cells in a two-photon image, calculated with numpy only. New in Python.

For every second pixel it says how likely this is the middle of a cell, and how far the edge of the cell is in 16 directions (the idea of
StarDist, Schmidt et al. 2018). It is a small U-Net: four levels, each with half the resolution of the one before, two
convolutions at each level on the way down and up. ``tools/cell_training.py`` trains it and writes ``cell_net.npz``.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np

__all__ = ["CELL", "RAYS", "network"]

RAYS = 16
"""Directions in which the edge is said: 0 is along the columns, the next ones go towards higher rows."""
CELL = 14.0
"""Usual diameter of a cell in pixels of the images that the network was trained with."""
_LEVELS = 4
_LARGEST = 40


@cache
def _weights() -> dict[str, np.ndarray]:
    with np.load(Path(__file__).with_name("cell_net.npz")) as z:
        return unpacked(dict(z))


def packed(weights: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The weights as small whole numbers, with a factor for each channel: a smaller file, and the same cells are found."""
    out = {}
    for name, w in weights.items():
        if name[0] == "w":
            factor = np.abs(w).max((1, 2, 3)) / _LARGEST + 1e-12
            out[name] = np.round(w / factor[:, None, None, None]).astype(np.int8)
            out["f" + name[1:]] = factor.astype(np.float32)
        else:
            out[name] = w.astype(np.float32)
    return out


def unpacked(stored: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: v * stored["f" + k[1:]][:, None, None, None] if k[0] == "w" else v for k, v in stored.items() if k[0] != "f"}


def _convolve(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``x`` [channels x rows x columns] with 3 x 3 (or 1 x 1) weights [out x in x 3 x 3]; the image is 0 outside."""
    c, h, v = x.shape
    m = w.shape[2] // 2
    padded = np.zeros((c, h + 2 * m, v + 2 * m), np.float32)
    padded[:, m : m + h, m : m + v] = x
    out = np.zeros((len(w), h * v), np.float32)
    for i in range(w.shape[2]):
        for j in range(w.shape[3]):
            out += w[:, :, i, j] @ padded[:, i : i + h, j : j + v].reshape(c, -1)
    return out.reshape(-1, h, v) + b[:, None, None]


def network(images: np.ndarray, weights: dict[str, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Likelihood ``(rows / 2, columns / 2)`` and distance of the edge in pixels ``(RAYS, rows / 2, columns / 2)``.

    ``images``: ``(2, rows, columns)``, template and activity map after :func:`calliopy.rois._cells.normalise`.
    """
    w = _weights() if weights is None else weights
    step = 2**_LEVELS
    x = np.pad(images, ((0, 0), *((0, -n % step) for n in images.shape[1:])), mode="edge").astype(np.float32)
    c, h, v = x.shape
    x = x.reshape(c, h // 2, 2, v // 2, 2).transpose(0, 2, 4, 1, 3).reshape(4 * c, h // 2, v // 2)
    number = iter(range(2 * (2 * _LEVELS - 1)))

    def two(x):
        for _ in range(2):
            n = next(number)
            x = np.maximum(_convolve(x, w[f"w{n}"], w[f"b{n}"]), 0)
        return x

    levels = [two(x)]
    for _ in range(_LEVELS - 1):
        c, h, v = levels[-1].shape
        levels.append(two(levels[-1].reshape(c, h // 2, 2, v // 2, 2).max((2, 4))))
    x = levels.pop()
    while levels:
        x = two(np.concatenate([x.repeat(2, 1).repeat(2, 2), levels.pop()]))
    n = 2 * (2 * _LEVELS - 1)
    x = _convolve(x, w[f"w{n}"], w[f"b{n}"])[:, : -(-images.shape[1] // 2), : -(-images.shape[2] // 2)]
    return 1 / (1 + np.exp(-x[0])), np.exp(np.minimum(x[1:], 4))
