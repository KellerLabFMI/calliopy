"""Licks from a video of the tongue (calliope ``99_Archive/Behavior``)."""

from __future__ import annotations

import numpy as np

from .._matlab import mround
from .._rates import needed
from ._eye import nearest_frames

__all__ = ["get_lick_times", "lick_times_video", "map_lick_to_frame_times"]


def lick_times_video(ldata) -> np.ndarray:
    """Brightness of the lowest 31 rows of each image, high while the tongue is out.

    Port of calliope ``99_Archive/Behavior/lick_times_video.m`` (GK, 2013). Assumes that the
    tongue reaches into the lower part of the image and is brighter than the background.

    Parameters
    ----------
    ldata : array_like, shape (height, width, n_frames)
        Tongue video (``ldata`` of :func:`calliopy.data.load_exp`), at least 31 rows.

    Returns
    -------
    numpy.ndarray
        float64 ``(n_frames,)``: a brightness, not a list of licks, despite the MATLAB name.
    """
    ld = np.asarray(ldata)
    if ld.ndim != 3 or ld.shape[0] < 31:
        raise ValueError("ldata must be (height, width, n_frames) with at least 31 rows")
    return np.array([ld[-31:, :, k].mean(dtype=np.float64) for k in range(ld.shape[2])])


def get_lick_times(lmeta, auxd, nbr_lframes=None, *, scan_rate: float | None = None) -> np.ndarray:
    """Times of the images of the tongue video, in aux samples.

    Port of calliope ``99_Archive/Behavior/get_lick_times.m``.

    Parameters
    ----------
    lmeta : array_like, shape (4, n_frames)
        Meta values of the images (``lmeta_data``); row 1 (0-based) is their time in ms.
    auxd : array_like, shape (n_channels, n_samples)
        Aux data; row 0 is the shutter.
    nbr_lframes : array_like, optional
        Images of each stack, one shutter opening each. Default: one stack.
    scan_rate : float
        Samples per second of the aux data. Needed.

    Returns
    -------
    numpy.ndarray
        float64 ``(n_frames,)``: time since the first image of the stack plus the shutter
        opening of the stack, rounded, in the unit of MATLAB's 1-based sample numbers.

    Raises
    ------
    ValueError
        The number of shutter openings differs from the number of stacks.

    Differences from MATLAB
    -----------------------
    MATLAB has a loop over the stacks, but gives it only the total number of images, so it uses
    the first shutter opening for all of them, and the times are wrong from the second stack on
    (bug, corrected). It also adds milliseconds to samples, which is right only at 1000 Hz.
    """
    scan_rate = needed(scan_rate, "get_lick_times", "scan_rate", "samples/s of the auxiliary recording", "aux_rate_hz")
    lm = np.asarray(lmeta, dtype=np.float64)
    opened = np.flatnonzero(np.diff(np.asarray(auxd, dtype=np.float64)[0]) > 2.5) + 1
    counts = [lm.shape[1]] if nbr_lframes is None else np.ravel(nbr_lframes).astype(int).tolist()
    if opened.size != len(counts):
        raise ValueError(f"{opened.size} shutter openings in the aux data for {len(counts)} stack(s) of images")
    stacks = np.split(lm[1], np.cumsum(counts)[:-1])
    times = [(t - t[0]) * (scan_rate / 1000) + o for t, o in zip(stacks, opened, strict=True)]
    return np.asarray(mround(np.concatenate(times)), dtype=np.float64)


def map_lick_to_frame_times(lick, frame_times, ltimes) -> np.ndarray:
    """The value of the tongue video at each imaging frame (nearest image in time).

    Port of calliope ``99_Archive/Behavior/map_lick_to_frame_times.m``.

    Parameters
    ----------
    lick : array_like, length n_images
        :func:`lick_times_video`.
    frame_times : array_like, length n_frames
        Times of the imaging frames.
    ltimes : array_like, length n_images
        Times of the images (:func:`get_lick_times`), in the same unit.

    Returns
    -------
    numpy.ndarray
        float64 ``(1, n_frames)``.
    """
    return np.asarray(lick, dtype=np.float64).ravel()[nearest_frames(frame_times, ltimes)].reshape(1, -1)
