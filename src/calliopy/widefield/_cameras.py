"""Which images of the two cameras of a two-channel recording belong together. New in Python."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np

from ._activity import _timestamp

__all__ = ["CameraMatch", "match_cameras"]

_SAME_CLOCK = 1.5
"""The clocks of the cameras are taken to agree if their first images are at most this many images apart."""
_CLEAR = 0.3
"""The times decide between two neighbouring images if they are at most this far from one of them, in images."""


class CameraMatch(NamedTuple):
    """Result of :func:`match_cameras`, for one stack."""

    images: np.ndarray
    """For each image of the first camera the image of the second one, 0-based. Where there is none, the one before it."""
    filled: np.ndarray
    """Boolean, for each image of the first camera: the second one has none."""
    left_out: int
    """Number of images of the second camera that have none of the first."""
    sure: bool
    """False if the numbers of images differ and the times do not say which ones are extra; then the first images belong together."""


def _slots(seconds: np.ndarray) -> tuple[np.ndarray, float] | None:
    """The number of each image, with the lost ones counted, and the time from one to the next. None if the times make no sense."""
    steps = np.diff(seconds)
    period = float(np.median(steps)) if steps.size else 0.0
    if not period > 0:
        return None
    steps = np.rint(steps / period)
    if steps.min() < 1 or steps.sum() > 2 * seconds.size:  # a clock that was set in between, for example
        return None
    return np.concatenate([[0], np.cumsum(steps)]).astype(np.int64), period


def match_cameras(first: Sequence[Any], second: Sequence[Any]) -> CameraMatch:
    """Match the images of two cameras that take their images at the same rate, by the times of the images.

    Parameters
    ----------
    first, second
        The images of one stack: structs with ``timestamp`` (``meta_info``), or the times.

    Returns
    -------
    CameraMatch

    Notes
    -----
    Lost images are found by the gaps in the times of each camera. An image more or less at the beginning or the end can only be
    told by comparing the clocks of the two cameras. If these are too far apart, or just between two images, the first
    images are taken to belong together, and ``sure`` is False.
    """
    a, b = ([_timestamp(m) for m in np.asarray(list(x), dtype=object)] for x in (first, second))
    if not a or not b:
        raise ValueError("a camera has no images")
    start = a[0]
    a, b = (np.array([(t - start).total_seconds() for t in x]) for x in (a, b))
    found = _slots(a), _slots(b)
    if None in found:
        slots_a, slots_b, sure = np.arange(a.size), np.arange(b.size), a.size == b.size
    else:
        (slots_a, period), (slots_b, _) = found
        longer, sure = int(slots_b[-1] - slots_a[-1]), True
        if longer:
            apart = b[0] / period
            shift = round(apart)
            sure = abs(apart) <= _SAME_CLOCK and abs(apart - shift) <= _CLEAR and min(0, -longer) <= shift <= max(0, -longer)
            slots_b = slots_b + (shift if sure else 0)
    at = np.searchsorted(slots_b, slots_a, side="right") - 1  # the last one that is not later
    filled = (at < 0) | (slots_b[np.maximum(at, 0)] != slots_a)
    return CameraMatch(np.maximum(at, 0), filled, int(b.size - np.sum(~filled)), sure)
