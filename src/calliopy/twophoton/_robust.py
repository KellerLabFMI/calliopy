"""Registration of two-photon recordings in which :func:`calliopy.twophoton.register_bin` fails.

New in Python. It takes the place of the fixes of calliope (``register_exp_fixoutliers.m``, ``register_exp_downsample.m``,
``register_exp_avgplanes.m`` and ``correct_dxdy.m``), between which the user had to choose. There are two reasons why a
registration fails. A cell that becomes bright fits best on another cell that is bright in the template, far away. Or a single
image is so dim that it says nothing about where it belongs. Here

* every image is divided by its local contrast, so that a bright cell counts as much as a dim one;
* the template is made from pieces of the whole recording, not from its first frames;
* for each frame the fit at all shifts in a range is calculated, not only the best one, and the shifts of all frames
  together are chosen such that they fit well and do not jump (Viterbi algorithm);
* the fit may be added up over the layers and over neighbouring frames. How much of this is needed is measured: the two
  halves of the image (a chessboard) are registered separately, and should agree. The least that makes them agree is
  suggested, because adding up has a price: movement that is faster, or differs between layers, is not corrected.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, NamedTuple

import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter1d, uniform_filter

from .._matlab import mround
from ..widefield._frames import n_threads

__all__ = ["Averaging", "RobustPlan", "RobustShifts", "plan_robust_registration", "robust_shifts"]

SAME = 2.0
"""The halves of an image agree when their shifts differ by at most this many pixels."""
ENOUGH = 0.85
"""Fraction of frames in which the halves have to agree. A half says less than the whole image: that one is right more often."""
_BIN = 2  # pixels: a shift is found on images of half the size, to a full pixel
_PIECES, _PIECE = 40, 12  # pieces of the recording for the template, and their frames
_STRETCHES, _STRETCH = 8, 50  # pieces for the measurement of how much to average
_PEAKS = 8  # candidates per frame
_STEP_SCALE = 3.0  # pixels: movement from one frame to the next that is not unusual
_CHUNK = 100


class Averaging(NamedTuple):
    """What the fit of a frame is added up over."""

    layers: bool
    """All layers get the same shifts."""
    frames: int
    """Neighbouring frames, weighted by a Gaussian of about this width; 1: none."""


class RobustPlan(NamedTuple):
    """What :func:`plan_robust_registration` found, and what :func:`robust_shifts` needs."""

    averaging: Averaging
    """The least averaging with which the halves of the image agree, or the best one."""
    agreement: dict[Averaging, float]
    """Fraction of the frames in which the halves of the image agree, for each averaging that was tried."""
    templates: list[np.ndarray]
    radius: int
    """Largest shift that is looked for, in pixels."""
    places: np.ndarray
    """First frame of each stretch that was looked at."""

    @property
    def reliable(self) -> bool:
        return self.agreement[self.averaging] >= ENOUGH


class RobustShifts(NamedTuple):
    dx: list[np.ndarray]
    """Shift along the rows for each layer, ``[nFrames x 1]``, as :func:`calliopy.twophoton.register_bin` returns it."""
    dy: list[np.ndarray]


class Stopped(Exception):
    """``stop()`` was true."""


def _go_on() -> bool:
    return False


# ---------------------------------------------------------------------------------- the fit of an image
def _prepare(image: np.ndarray, taper: np.ndarray) -> np.ndarray:
    """An image of half the size without its local mean, divided by its local contrast, that ends softly at its borders."""
    h, w = (n // _BIN * _BIN for n in image.shape)
    small = image[:h, :w].astype(np.float32)
    small = (small[0::2, 0::2] + small[1::2, 0::2] + small[0::2, 1::2] + small[1::2, 1::2]) / 4
    size = max(5, min(small.shape) // 8)
    mean = uniform_filter(small, size, mode="nearest")
    small -= mean
    contrast = uniform_filter(small * small, size, mode="nearest")
    small /= np.sqrt(contrast + np.median(contrast) + 1e-6)
    return small * taper


def _taper(shape: tuple[int, int]) -> np.ndarray:
    def side(n):
        edge = max(2, n // 12)
        ramp = np.minimum(np.arange(n) + 0.5, np.arange(n)[::-1] + 0.5) / edge
        return np.sin(np.clip(ramp, 0, 1) * np.pi / 2) ** 2

    return np.outer(side(shape[0] // _BIN), side(shape[1] // _BIN)).astype(np.float32)


class _Fit:
    """Correlation of images with a template at all shifts of up to ``radius`` pixels along each axis."""

    def __init__(self, shape: tuple[int, int], radius: int):
        self.radius = radius
        self.taper = _taper(shape)
        self.size = m, n = self.taper.shape
        # frequencies above those that a template of cells has are noise; the lowest are uneven light
        rows, cols = fft.fftfreq(m), fft.rfftfreq(n)
        self.rows = np.flatnonzero(np.abs(rows) < 0.25)
        self.cols = np.flatnonzero(cols < 0.25)
        f = np.hypot(rows[self.rows, None], cols[None, self.cols])
        self.band = (np.exp(-((f / 0.16) ** 2)) * (f > 2 / min(m, n))).astype(np.float32)
        shifts = np.arange(-radius, radius + 1) / _BIN
        self.left = np.exp(2j * np.pi * np.outer(shifts, rows[self.rows])).astype(np.complex64)
        right = np.exp(2j * np.pi * np.outer(cols[self.cols], shifts))
        right[self.cols > 0] *= 2  # the other half of the spectrum
        self.right = right.astype(np.complex64)

    def spectrum(self, prepared: np.ndarray) -> np.ndarray:
        return fft.rfft2(prepared)[np.ix_(self.rows, self.cols)]

    def image(self, image: np.ndarray) -> np.ndarray:
        return self.spectrum(_prepare(image, self.taper))

    def template(self, spectrum: np.ndarray) -> np.ndarray:
        return np.conj(spectrum) * self.band

    def surface(self, image: np.ndarray, template: np.ndarray) -> np.ndarray:
        """``[2 radius + 1 x 2 radius + 1]``: rows are shifts along the rows of the image."""
        return ((self.left @ (image * template)) @ self.right).real


def _at(surface: np.ndarray, radius: int) -> tuple[int, int]:
    r, c = divmod(int(np.argmax(surface)), surface.shape[1])
    return r - radius, c - radius


# ---------------------------------------------------------------------------------- the path through all frames
def _peaks(surface: np.ndarray, n: int = _PEAKS) -> tuple[np.ndarray, np.ndarray]:
    """The ``n`` highest local maxima ``[n x 2]`` (index) and their heights in SD of the surface."""
    s = surface - np.median(surface)
    s = s / (1.4826 * np.median(np.abs(s)) + 1e-12)
    inner = np.full(tuple(k + 2 for k in s.shape), -np.inf, dtype=s.dtype)
    inner[1:-1, 1:-1] = s
    top = np.ones(s.shape, dtype=bool)
    for a, b in ((0, 1), (2, 1), (1, 0), (1, 2)):
        top &= s >= inner[a : a + s.shape[0], b : b + s.shape[1]]
    at = np.flatnonzero(top)
    at = at[np.argsort(-s.ravel()[at])[:n]]
    where, height = np.full((n, 2), 0), np.full(n, -np.inf)
    where[: at.size] = np.column_stack(np.divmod(at, s.shape[1]))
    height[: at.size] = s.ravel()[at]
    return where, height


def _path(where: np.ndarray, height: np.ndarray) -> np.ndarray:
    """The candidate of each frame, ``[frames]``, for which heights minus steps are largest in total (Viterbi).

    With noise of SD 1, the logarithm of the likelihood of a place is its height times the height that is expected.
    """
    best = height[:, 0][np.isfinite(height[:, 0])]
    expected = float(np.clip(np.median(best) if best.size else 1, 1, 10))
    value = np.where(np.isfinite(height), np.maximum(height, -10) * expected, -1e9)
    back = np.zeros(where.shape[:2], dtype=np.int64)
    total = value[0]
    for t in range(1, len(where)):
        step = np.hypot(*(where[t, :, None, i] - where[t - 1, None, :, i] for i in (0, 1))) / _STEP_SCALE
        reach = total[None, :] - step
        back[t] = np.argmax(reach, axis=1)
        total = reach[np.arange(reach.shape[0]), back[t]] + value[t]
    path = np.empty(len(where), dtype=np.int64)
    path[-1] = np.argmax(total)
    for t in range(len(where) - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def _over_frames(surfaces: np.ndarray, frames: int) -> np.ndarray:
    """``[frames x ...]`` added up over neighbours."""
    if frames <= 1:
        return surfaces
    return gaussian_filter1d(surfaces, frames / 2.355, axis=0, mode="nearest", truncate=2.5)


def _track(surfaces: np.ndarray, radius: int) -> np.ndarray:
    """Shifts ``[frames x 2]`` for the surfaces of consecutive frames."""
    where, height = (np.array(v) for v in zip(*(_peaks(s) for s in surfaces), strict=True))
    return where[np.arange(len(where)), _path(where, height)] - radius


# ---------------------------------------------------------------------------------- template
def _read_pieces(source: Any, fit: _Fit, pool: ThreadPoolExecutor, stop: Callable[[], bool],
                 progress: Callable[[float], None]) -> list[list[np.ndarray]]:
    """The spectra of short averages from the whole recording, ``[pieces][layers]``."""
    n = min(_PIECE, source.n_frames)
    starts = np.unique(np.linspace(0, source.n_frames - n, _PIECES).astype(int))
    pieces = []  # [pieces][layers]
    for i, a in enumerate(starts):
        if stop():
            raise Stopped
        progress(i / len(starts))
        # the frames of a piece are moved onto each other first: they are averages of all layers, and close in time
        data = source.read(int(a), n)
        single = list(pool.map(fit.image, [d[:, :, i] for d in data for i in range(n)]))
        single = [single[k * n : (k + 1) * n] for k in range(len(data))]
        mean = [np.mean(s, axis=0) for s in single]
        surfaces = np.array([sum(fit.surface(s[i], fit.template(m)) for s, m in zip(single, mean, strict=True)) for i in range(n)])
        moves = _track(_over_frames(surfaces, 3), fit.radius)
        moves = moves - mround(np.median(moves, axis=0))
        moves[np.abs(moves).max(axis=1) > 5] = 0  # not in so short a time: leave it as it is
        pieces.append([np.mean([_moved(fit, x, m) for x, m in zip(s, moves, strict=True)], axis=0) for s in single])
    return pieces


def _merge(pieces: list[list[np.ndarray]], fit: _Fit, pool: ThreadPoolExecutor, start: list[np.ndarray] | None = None) -> tuple[list[np.ndarray], float]:
    """Move the pieces onto each other: their mean for each layer, and how well each fits on the mean of the others.

    A piece never counts in the image that it is compared with, else noise would stick to itself.
    """
    layers, n = range(len(pieces[0])), len(pieces)
    if start is None:
        blurred = [np.mean([p[k] for p in pieces], axis=0) for k in layers]  # good if there is little movement ...
        tries = [_merge(pieces, fit, pool, blurred)]
        for i in {n // 4, n // 2, 3 * n // 4}:  # ... and one piece if there is much
            tries.append(_merge(pieces, fit, pool, pieces[i]))
        return max(tries, key=lambda t: t[1])
    moved, total, quality = [[np.zeros_like(x) for x in p] for p in pieces], start, 0.0
    for step in range(6):
        scale = max(n - 1, 1) / n if step else 1.0

        def one(i, total=total, scale=scale, moved=moved):
            s = sum(fit.surface(pieces[i][k], fit.template((total[k] - moved[i][k] / n) / scale)) for k in layers)
            spread = 1.4826 * np.median(np.abs(s - np.median(s))) + 1e-12
            return _at(s, fit.radius), float((s.max() - np.median(s)) / spread)

        found = list(pool.map(one, range(n)))
        quality = float(np.median([q for _, q in found]))
        moved = [[_moved(fit, x, at) for x in p] for p, (at, _) in zip(pieces, found, strict=True)]
        total = [np.mean([m[k] for m in moved], axis=0) for k in layers]
    return total, quality


def _moved(fit: _Fit, spectrum: np.ndarray, shift: Sequence[int]) -> np.ndarray:
    """The spectrum of an image after it was moved back by a shift."""
    r = fit.left[int(shift[0]) + fit.radius]
    c = np.exp(2j * np.pi * fit.cols / fit.size[1] * shift[1] / _BIN).astype(np.complex64)
    return spectrum * r[:, None] * c[None, :]


# ---------------------------------------------------------------------------------- what is called
def _choices(n_layers: int) -> list[Averaging]:
    single = [Averaging(False, 1)]
    if n_layers == 1:
        return [*single, *(Averaging(False, n) for n in (3, 5, 9, 15, 31))]
    return [*single, *(Averaging(True, n) for n in (1, 3, 5, 9, 15, 31))]


def plan_robust_registration(source: Any, *, radius: int | None = None, stop: Callable[[], bool] = _go_on,
                             progress: Callable[[float], None] = lambda _: None) -> RobustPlan:
    """Look at pieces of a recording and find how it can be registered.

    Parameters
    ----------
    source
        The frames, from :func:`calliopy.twophoton._streaming.open_bin_frames` or ``ArrayFrames``.
    radius
        Largest shift in pixels; default 15 % of the shorter side of the image.
    stop
        Asked now and then; :class:`Stopped` is raised when it is true.
    progress
        Called with the part that is done, from 0 to 1.
    """
    shape = source.frame_shape
    radius = max(4, int(0.15 * min(shape))) if radius is None else int(radius)
    fit = _Fit(shape, radius)
    with ThreadPoolExecutor(n_threads()) as pool:
        pieces = _read_pieces(source, fit, pool, stop, lambda f: progress(0.4 * f))
        progress(0.4)
        templates = [fit.template(s) for s in _merge(pieces, fit, pool)[0]]
        # the two halves of the image are compared with templates that have no frame in common
        first, second = (_merge(pieces[k::2] if len(pieces) > 1 else pieces, fit, pool)[0] for k in (0, 1))
        apart = _at(sum(fit.surface(b, fit.template(a)) for a, b in zip(first, second, strict=True)), radius)
        pair = [fit.template(s) for s in first], [fit.template(_moved(fit, s, apart)) for s in second]
        m, n = fit.size
        tile = max(4, min(m, n) // 10)
        chess = ((np.arange(m)[:, None] // tile + np.arange(n)[None, :] // tile) % 2).astype(np.float32)
        length = min(_STRETCH, source.n_frames)
        places = np.unique(np.linspace(0, source.n_frames - length, _STRETCHES).astype(int))
        both = []  # [stretches] of [halves x layers x frames x surface]
        for i, a in enumerate(places):
            if stop():
                raise Stopped
            progress(0.5 + 0.4 * i / len(places))
            data = source.read(int(a), length)

            def halves(job, data=data):
                k, i = job
                image = _prepare(data[k][:, :, i], fit.taper)
                return [fit.surface(fit.spectrum(image * part), t[k]) for part, t in zip((chess, 1 - chess), pair, strict=True)]

            found = np.array(list(pool.map(halves, [(k, i) for k in range(len(data)) for i in range(length)])))
            both.append(found.reshape(len(data), length, 2, *found.shape[2:]).transpose(2, 0, 1, 3, 4))

        def agree(choice):
            same = []
            for halves_ in both:
                used = halves_.sum(axis=1, keepdims=True) if choice.layers else halves_
                for k in range(used.shape[1]):
                    one, two = (np.array([_at(s, radius) for s in _over_frames(h[k], choice.frames)]) for h in used)
                    same.append(np.abs(one - two).max(axis=1) <= SAME)
            return float(np.mean(same))

        progress(0.9)
        agreement: dict[Averaging, float] = {}
        for choice in _choices(source.n_layers):
            if stop():
                raise Stopped
            agreement[choice] = agree(choice)
            if agreement[choice] >= ENOUGH:
                break
        best = next(c for c, v in agreement.items() if v >= min(ENOUGH, max(agreement.values()) - 0.03))
    return RobustPlan(best, agreement, templates, radius, places)


def robust_shifts(source: Any, plan: RobustPlan, *, averaging: Averaging | None = None, frames: tuple[int, int] | None = None,
                  like: tuple[Sequence[np.ndarray], Sequence[np.ndarray]] | None = None,
                  progress: Callable[[float], None] | None = None, stop: Callable[[], bool] = _go_on) -> RobustShifts:
    """The shifts of all frames.

    Parameters
    ----------
    source, stop
        As for :func:`plan_robust_registration`.
    averaging
        Instead of ``plan.averaging``.
    frames
        Only these, ``(first, last + 1)``.
    like
        ``(dx, dy)`` of an earlier registration, of all frames. The new images are placed as those were, by a whole number of pixels
        for each layer, so that ROIs stay on their cells.
    progress
        Called with the fraction that is done.
    """
    averaging = plan.averaging if averaging is None else averaging
    begin, end = (0, source.n_frames) if frames is None else frames
    fit = _Fit(source.frame_shape, plan.radius)
    margin = int(np.ceil(2.5 * averaging.frames / 2.355)) if averaging.frames > 1 else 0
    found: list[list] = [[] for _ in range(1 if averaging.layers else source.n_layers)]
    with ThreadPoolExecutor(n_threads()) as pool:
        for a in range(begin, end, _CHUNK):
            if stop():
                raise Stopped
            b = min(a + _CHUNK, end)
            low, high = max(a - margin, 0), min(b + margin, source.n_frames)
            data = source.read(low, high - low)

            def one(i, data=data):
                return [fit.surface(fit.image(d[:, :, i]), t) for d, t in zip(data, plan.templates, strict=True)]

            surfaces = np.array(list(pool.map(one, range(high - low)))).swapaxes(0, 1)
            if averaging.layers:
                surfaces = surfaces.sum(axis=0, keepdims=True)
            for k, s in enumerate(surfaces):
                found[k] += pool.map(_peaks, _over_frames(s, averaging.frames)[a - low : b - low])
            if progress is not None:
                progress((b - begin) / (end - begin))
    shifts = []
    for peaks in found:
        where, height = (np.array(v) for v in zip(*peaks, strict=True))
        shifts.append((where[np.arange(len(where)), _path(where, height)] - plan.radius).astype(np.float64))
    shifts = [shifts[0 if averaging.layers else k].copy() for k in range(source.n_layers)]
    if like is not None:
        for s, x, y in zip(shifts, *like, strict=True):
            old = np.column_stack([np.ravel(x), np.ravel(y)])[begin:end] - s
            place = mround(np.median(old, axis=0))
            if (np.abs(old - place).max(axis=1) <= SAME).mean() < 0.2:  # the earlier one says nothing: begin at 0, as it does
                place = -mround(np.median(s[:30], axis=0))
            s += place
    return RobustShifts([s[:, :1].copy() for s in shifts], [s[:, 1:].copy() for s in shifts])
