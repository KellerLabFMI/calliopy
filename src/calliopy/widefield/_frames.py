"""Rigid frame registration by FFT cross-correlation (port of calliope 05_LoadData).

Ports of ``register_frames.m``, ``fftreg.m`` and ``shift_data.m``, used by the widefield
registration and drift code. They are private to :mod:`calliopy.widefield`.

Naming and sign convention (taken from the MATLAB code, see the tests): in these three
functions ``shift_x`` is the shift along the first array dimension (rows) and ``shift_y``
along the second (columns), even though elsewhere x means column. ``register_frames``
returns, per frame, the integer displacement of the frame relative to the template: if
``frame[r, c] == template[r - dx, c - dy]`` (content moved ``dx`` rows down and ``dy``
columns right), it returns ``shift_x = dx``, ``shift_y = dy``; ``shift_data(frame, dx, dy)``
then gives ``out[r, c] = frame[r + dx, c + dy]``, which re-aligns the frame with the
template.

None of these functions has been compared with MATLAB output.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np

from calliopy._matlab import matlab_cast, mround, prctile

__all__ = ["FftregResult", "FrameRegistration", "RegisterFramesResult", "fftreg", "register_frames", "shift_data"]

logger = logging.getLogger(__name__)

_NBIM_TEMP = 10  # template refresh: mean over the last 10 aligned frames
_NBIM_REFRESH = 50  # ... every 50 frames
_HIGH_PASS = 3  # FFT bins removed around zero frequency
_LOW_PASS = 60  # FFT bins kept on each side of zero frequency
_MAX_THREADS = 4  # frames registered at the same time; more hardly helps
_TOL_SINGLE = 4e-6  # two peaks closer than this (relative to the norms) are not told apart in float32
_TOL_DOUBLE = 1e-12  # ... in float64


class FftregResult(NamedTuple):
    """Result of :func:`fftreg` (MATLAB ``[row_shift, col_shift]``)."""

    row_shift: float
    col_shift: float


class RegisterFramesResult(NamedTuple):
    """Result of :func:`register_frames` (MATLAB ``[shift_x, shift_y]``)."""

    shift_x: np.ndarray
    shift_y: np.ndarray


def _as_class(x, dtype):
    """Result of MATLAB arithmetic stored in ``dtype``'s class (identity for double)."""
    if dtype == np.float64:
        return np.asarray(x, dtype=np.float64)
    return matlab_cast(x, dtype)


def fftreg(buf1ft, buf2ft) -> FftregResult:
    """Integer shift between two images from their 2-D FFTs.

    Port of calliope ``05_LoadData/fftreg.m``. The cross-correlation
    ``CC = ifft2(buf1ft .* conj(buf2ft))`` is maximal at the displacement of image 1
    relative to image 2: if ``image1[r, c] == image2[r - dr, c - dc]`` (circularly), the
    result is ``(dr, dc)``.

    Parameters
    ----------
    buf1ft, buf2ft
        ``numpy.fft.fft2`` of two real images of the same shape ``(m, n)``.

    Returns
    -------
    FftregResult
        ``row_shift``, ``col_shift`` (floats holding integers, as MATLAB doubles). Peaks
        in the upper half are wrapped to negative shifts: ``row_shift`` lies in
        ``[fix(m/2) - m, fix(m/2) - 1]``, ``col_shift`` likewise with ``n``.

    Notes
    -----
    The peak is the first maximum in column-major order, as MATLAB's ``max(CC)`` then
    ``max(max1)`` pick it. ``CC`` is taken as real (``.real``): for the transforms of real
    images MATLAB's ``ifft2`` detects the conjugate symmetry and returns a real array; that
    MATLAB returns real here is unverified (if it did not, ``max`` would compare
    magnitudes).
    """
    b1 = np.asarray(buf1ft)
    b2 = np.asarray(buf2ft)
    if b1.ndim != 2 or b1.shape != b2.shape:
        raise ValueError(f"buf1ft and buf2ft must be 2-D of equal shape: {b1.shape}, {b2.shape}")
    m, n = b1.shape
    cc = np.fft.ifft2(b1 * np.conj(b2)).real
    k = int(np.argmax(cc.ravel(order="F")))
    rloc, cloc = k % m + 1, k // m + 1  # 1-based, as in MATLAB
    row_shift = rloc - m - 1 if rloc > m // 2 else rloc - 1
    col_shift = cloc - n - 1 if cloc > n // 2 else cloc - 1
    return FftregResult(float(row_shift), float(col_shift))


def shift_data(data, shift_x, shift_y) -> np.ndarray:
    """Shift every frame of a stack by an integer number of rows and columns.

    Port of calliope ``05_LoadData/shift_data.m``. Frame ``i`` of the output is
    ``out[r, c, i] = data[r + sx[i], c + sy[i], i]`` with ``sx = round(shift_x)``,
    ``sy = round(shift_y)`` (MATLAB ``round``); positions that fall outside the frame take
    the median of the top-left pixel over all frames, ``median(data[0, 0, :])``, converted to
    the class of ``data``.

    Parameters
    ----------
    data
        ``[height x width x nFrames]`` stack, or one ``[height x width]`` frame; any numeric
        dtype.
    shift_x
        Shift along rows (first dimension), in pixels: a scalar (same for all frames) or one
        value per frame. Positive values move the content up (towards row 0); the
        displacement returned by :func:`register_frames` re-aligns a frame.
    shift_y
        Shift along columns (second dimension), likewise; positive moves content left.

    Returns
    -------
    numpy.ndarray
        Same shape and dtype as ``data``.

    Raises
    ------
    ValueError
        The number of shifts is neither 1 nor nFrames, or a shift is not finite.

    Notes
    -----
    Differences from MATLAB: the stack is not padded as a whole (the output is the same,
    with less memory); the message MATLAB prints when ``padarray`` is missing is dropped.
    A shift vector whose length differs from nFrames raises; MATLAB used its first nFrames
    values when it was longer and failed when it was shorter. Non-finite shifts raise
    (MATLAB failed with an indexing error).
    """
    arr = np.asarray(data)
    squeeze = arr.ndim == 2
    if squeeze:
        arr = arr[:, :, np.newaxis]
    if arr.ndim != 3:
        raise ValueError(f"data must be [height x width x nFrames], got shape {arr.shape}")
    n = arr.shape[2]
    sx = _per_frame(shift_x, n, "shift_x")
    sy = _per_frame(shift_y, n, "shift_y")
    out = _shift_frames(arr, sx, sy, _pad_value(arr))
    return out[:, :, 0] if squeeze else out


def _pad_value(arr):
    """Value for positions outside the frame: the median over frames of the top-left pixel."""
    return matlab_cast(np.median(arr[0, 0, :].astype(np.float64)), arr.dtype)


def _shift_frames(arr, sx, sy, padval) -> np.ndarray:
    """The loop of :func:`shift_data`: integer shifts, one per frame, and a given pad value."""
    h, w, n = arr.shape
    out = np.empty_like(arr)
    for i in range(n):
        out[:, :, i] = padval
        dr, dc = int(sx[i]), int(sy[i])
        r0, r1 = max(0, -dr), min(h, h - dr)  # output rows whose source row is inside
        c0, c1 = max(0, -dc), min(w, w - dc)
        if r0 < r1 and c0 < c1:
            out[r0:r1, c0:c1, i] = arr[r0 + dr : r1 + dr, c0 + dc : c1 + dc, i]
    return out


def _per_frame(shift, n, name):
    s = np.asarray(shift, dtype=np.float64).ravel(order="F")
    if s.size == 1:
        s = np.repeat(s, n)
    if s.size != n:
        raise ValueError(f"{name} must have 1 or {n} elements, got {s.size}")
    if not np.all(np.isfinite(s)):
        raise ValueError(f"{name} must be finite")
    return mround(s).astype(np.int64)


def _clip_and_filter(template):
    """Clip at round(prctile(template(:), 95)) and band-pass the FFT, as register_frames.m."""
    upper_lim = mround(prctile(template, 95))
    template = template.copy()
    template[template > upper_lim] = upper_lim
    f = np.fft.fft2(template.astype(np.float64))
    for axis in (0, 1):
        m = f.shape[axis]
        idx = [slice(None), slice(None)]
        # MATLAB 1-based rows [1:3, m-1:m] and [62 : m-60]
        hp = np.r_[np.arange(min(_HIGH_PASS, m)), np.arange(max(m - _HIGH_PASS + 1, 0), m)]
        idx[axis] = hp
        f[tuple(idx)] = 0
        lo, hi = _LOW_PASS + 1, m - _LOW_PASS
        if hi > lo:
            idx[axis] = slice(lo, hi)
            f[tuple(idx)] = 0
    return template, f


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


def n_threads() -> int:
    """Threads for work on single frames: half the processors, at most 4 (computers are shared)."""
    return max(1, min(_MAX_THREADS, (os.cpu_count() or 1) // 2))


class _FrameShift:
    """:func:`fftreg` of frames against one filtered template: the same shifts in less time.

    The filtered template is zero outside a small band of frequencies, so only that band of the
    frame's transform is calculated and transformed back, with real-input transforms, first in
    float32. The position of the peak is accepted only if no other pixel comes within the rounding
    error of it; otherwise the frame is done again in float64, and if that does not separate the
    peaks either (equal peaks, an empty frame, NaN), with :func:`fftreg` itself.
    """

    def __init__(self, fft2_template):
        self.full = fft2_template
        self.shape = m, n = fft2_template.shape
        half = fft2_template[:, : n // 2 + 1]
        used = np.flatnonzero(half.any(axis=0))
        self.cols = slice(int(used[0]), int(used[-1]) + 1) if used.size else None
        if self.cols is not None:
            band = np.conj(half[:, self.cols])
            self.band = {np.float32: band.astype(np.complex64), np.float64: band}
        # norm of the filtered template as an image (Parseval)
        self.norm = float(np.linalg.norm(fft2_template)) / np.sqrt(m * n)

    def _buffers(self, dtype):
        m, n = self.shape
        cplx = np.complex64 if dtype is np.float32 else np.complex128
        return (np.empty((m, n), dtype), np.empty((m, n // 2 + 1), cplx),
                np.empty_like(self.band[dtype]), np.zeros((m, n // 2 + 1), cplx))

    def _peak(self, frame, dtype, tol, buffers):
        """Index of the largest correlation (row by row), None if it is not clearly the largest."""
        real, half, band, padded = buffers
        # a constant only changes the zero frequency, which the template does not have
        np.subtract(frame, dtype(frame.mean(dtype=np.float64)), out=real, dtype=dtype)
        limit = tol * float(np.sqrt(np.vdot(real, real))) * self.norm
        np.fft.rfft(real, axis=1, out=half)
        np.fft.fft(half[:, self.cols], axis=0, out=band)
        np.multiply(band, self.band[dtype], out=band)
        np.fft.ifft(band, axis=0, out=band)
        padded[:, self.cols] = band
        cc = np.fft.irfft(padded, n=self.shape[1], axis=1, out=real)
        k = int(np.argmax(cc))
        return k if np.count_nonzero(cc >= cc.flat[k] - limit) == 1 else None

    def many(self, stack, frames, out) -> None:
        """Shifts of ``stack[:, :, i]`` for the 0-based ``i`` in ``frames``, written to ``out[i]``."""
        # float32 holds 8 and 16 bit integers exactly; anything else is done in float64
        exact = stack.dtype.kind in "iu" and stack.dtype.itemsize <= 2
        single = self._buffers(np.float32) if exact and self.cols is not None else None
        double = None
        m, n = self.shape
        for i in frames:
            frame = np.asarray(stack[:, :, i])
            k = self._peak(frame, np.float32, _TOL_SINGLE, single) if single else None
            if k is None and self.cols is not None:
                double = double or self._buffers(np.float64)
                k = self._peak(frame, np.float64, _TOL_DOUBLE, double)
            if k is None:
                out[i] = fftreg(np.fft.fft2(frame.astype(np.float64)), self.full)
            else:
                r, c = divmod(k, n)
                out[i] = (r - m if r >= m // 2 else r, c - n if c >= n // 2 else c)


class FrameRegistration:
    """:func:`register_frames` for a stack that arrives in parts, in the order of its frames.

    ``template`` and ``perc_boundary`` as for :func:`register_frames`; :meth:`add` takes the next
    ``[height x width x k]`` frames and returns their shifts, ``[k x 2]`` (rows, columns). The
    shifts do not depend on how the stack is divided.
    """

    def __init__(self, template, perc_boundary: float = 0.1, pool: ThreadPoolExecutor | None = None):
        template = np.asarray(template)
        h, w = self.frame_shape = template.shape
        # class in which MATLAB stores the template arithmetic (logical -> double)
        self._class = template.dtype if template.dtype.kind in "iu" else np.dtype(np.float64)
        if template.dtype == np.float32:
            self._class = np.dtype(np.float32)
        tmean = np.mean(template, dtype=np.float64)
        template = _as_class(template.astype(np.float64) - tmean, self._class)
        boundary = int(mround(perc_boundary * max(h, w)))
        if boundary >= h:
            boundary = int(mround(perc_boundary * min(h, w)))
        self.boundary = boundary
        self._crop = (slice(boundary, h - boundary), slice(boundary, w - boundary))
        hc, wc = h - 2 * boundary, w - 2 * boundary
        if hc < 3 or wc < 3:
            raise ValueError(
                f"only {max(hc, 0)} x {max(wc, 0)} pixels remain after cutting a border of "
                f"{boundary}; at least 3 x 3 are needed"
            )
        self._original, fft2_template = _clip_and_filter(template[self._crop])
        self._find = _FrameShift(fft2_template)
        self._pool = pool
        self._done = 0
        self._last = None  # the last 10 frames and their shifts

    def _renew(self, frames, shifts) -> None:
        """Step 5 of :func:`register_frames`, from the 10 frames before the current one."""
        aligned = shift_data(np.asarray(frames, dtype=np.float64), shifts[:, 0], shifts[:, 1])
        summed = _as_class(np.mean(aligned, axis=2) + self._original.astype(np.float64), self._class)
        self._find = _FrameShift(_clip_and_filter(_as_class(summed.astype(np.float64) / 2, self._class))[1])

    def add(self, stack) -> np.ndarray:
        crop = stack[self._crop]
        n = crop.shape[2]
        shifts = np.zeros((n, 2))
        first = 0
        while first < n:
            number = self._done + first + 1  # 1-based frame number, as in MATLAB
            if number % _NBIM_REFRESH == 0:
                if first >= _NBIM_TEMP:
                    prev = slice(first - _NBIM_TEMP, first)
                    self._renew(crop[:, :, prev], shifts[prev])
                else:
                    self._renew(np.concatenate([self._last[0], crop[:, :, :first]], axis=2)[:, :, -_NBIM_TEMP:],
                                np.concatenate([self._last[1], shifts[:first]])[-_NBIM_TEMP:])
            # until the template is renewed again the frames do not depend on each other
            stop = min(n, first + _NBIM_REFRESH - number % _NBIM_REFRESH)
            workers = min(n_threads(), stop - first)
            if self._pool is None or workers < 2:
                self._find.many(crop, range(first, stop), shifts)
            else:
                parts = [range(first + k, stop, workers) for k in range(workers)]
                list(self._pool.map(lambda part: self._find.many(crop, part, shifts), parts))
            first = stop
        self._done += n
        if n >= _NBIM_TEMP:
            self._last = (np.array(crop[:, :, -_NBIM_TEMP:]), shifts[-_NBIM_TEMP:].copy())
        elif self._last is None:
            self._last = (np.array(crop), shifts.copy())
        else:
            self._last = (np.concatenate([self._last[0], crop], axis=2)[:, :, -_NBIM_TEMP:],
                          np.concatenate([self._last[1], shifts])[-_NBIM_TEMP:])
        return shifts


def register_frames(data, template=None, perc_boundary: float = 0.1) -> RegisterFramesResult:
    """Rigid (integer-pixel) displacement of every frame relative to a template.

    Port of calliope ``05_LoadData/register_frames.m`` (GK 2011). Steps, as in MATLAB:

    1. ``template`` minus its mean, stored in the template's class (an integer template
       saturates: negative values become 0 for unsigned types, see Notes);
    2. a border of ``boundary = round(perc_boundary * max(height, width))`` pixels is cut
       from template and frames (``round(perc_boundary * min(height, width))`` when the first
       value is not smaller than the height);
    3. the template is clipped at ``round(prctile(template(:), 95))``; in its 2-D FFT the bins
       0-2 and the last two of each axis (high-pass) and the bins from 61 to ``m - 61``
       (0-based, low-pass) are set to zero;
    4. each frame's displacement is found with :func:`fftreg` (frame FFT, template FFT);
    5. at every 50th frame (1-based frame numbers 50, 100, ...) the template is renewed:
       the previous 10 frames are aligned with :func:`shift_data` using their shifts, their
       mean is averaged with the clipped original template (``(mean + template_orig) / 2``, in
       the template's class), and step 3 is repeated on the result.

    Parameters
    ----------
    data
        ``[height x width x nFrames]`` stack (any numeric dtype; memory maps are read frame
        by frame).
    template
        ``[height x width]`` reference image. Default: the mean over frames,
        ``mean(data, 3)`` (float64; float32 for float32 data).
    perc_boundary
        Fraction of the image size cut from each border (MATLAB default 0.1).

    Returns
    -------
    RegisterFramesResult
        ``shift_x`` (rows) and ``shift_y`` (columns), float64 ``[nFrames x 1]`` arrays of
        integer displacements of each frame relative to the template, as returned by
        :func:`fftreg` (see the module docstring for the sign). Pass them to
        :func:`shift_data` to align the stack.

    Raises
    ------
    ValueError
        ``data`` is not 3-D, ``template`` has a different frame size, or fewer than 3 rows or
        columns remain after cutting the border.

    Notes
    -----
    The template keeps its numeric class through the computation, as in MATLAB: the
    calliope callers pass ``wid_data(:,:,1)`` (uint16), for which ``template - mean`` is
    rounded and saturated at 0, and the renewed template is rounded twice
    (``uint16(mean + t)``, then ``uint16(./2)``). This is reproduced deliberately. For an
    integer template, ``prctile`` is evaluated in float64 and rounded, which equals MATLAB's
    integer-class interpolation up to ties at exactly .5 for signed types (unverified).
    For a float32 template the arithmetic is done in float64 and rounded to float32
    (MATLAB computes in single; unverified, may differ in the last bit).

    Differences from MATLAB: a frame cropped to fewer than 3 rows or columns raises
    (MATLAB grew the FFT array when zeroing rows 1-3 and returned meaningless shifts, or
    failed); a template of the wrong size raises before the loop (MATLAB failed in
    :func:`fftreg`).

    Frames are registered in parallel (threads for half the processors, at most 4) and only the frequencies that the filter
    of step 3 leaves are transformed; the shifts are those of :func:`fftreg` on the full transforms.
    """
    arr = np.asarray(data)
    if arr.ndim != 3:
        raise ValueError(f"data must be [height x width x nFrames], got shape {arr.shape}")
    h, w, n = arr.shape
    if template is None:
        if arr.dtype == np.float32:
            template = np.mean(arr, axis=2, dtype=np.float64).astype(np.float32)
        else:
            template = np.mean(arr, axis=2, dtype=np.float64)
    template = np.asarray(template)
    if template.shape != (h, w):
        raise ValueError(f"template must be {(h, w)}, got {template.shape}")
    with ThreadPoolExecutor(n_threads()) as pool:
        reg = FrameRegistration(template, perc_boundary, pool)
        shifts = reg.add(arr)
    logger.debug("register_frames: %d frames, border %d px", n, reg.boundary)
    return RegisterFramesResult(shifts[:, 0:1].copy(), shifts[:, 1:2].copy())
