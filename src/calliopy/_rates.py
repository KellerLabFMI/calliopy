"""Sampling rates of raw files. A rate is always read, never assumed: it differs between recordings."""

from __future__ import annotations

import math
import os
import re
import struct
import warnings
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from .io import load_lvd, parse_ach, read_ini
from .preprocessing import get_frame_times

SAME_RATE = 1e-3
"""Two sampling rates count as the same if they differ by less than this part."""


def needed(rate: float | None, function: str, argument: str, what: str, field: str) -> float:
    """``rate``, or ValueError that says what to pass."""
    if rate is None or not np.isfinite(rate) or not rate > 0:
        raise ValueError(f"{function} needs the rate of the recording: pass {argument}, {what}. New metafiles have it as {field} of "
                         "each recording (rd), new adata files as a variable, for each stack.")
    return float(rate)


def aux_rates(file: Path) -> dict[str, float]:
    """Samples/s of an auxiliary recording by file: the header of the ``.lvd`` file ``file``, then the ``.ach`` file beside it.

    ValueError if neither says it.
    """
    name = file.stem
    with file.open("rb") as fh:
        first = fh.read(8)
    in_header = struct.unpack(">d", first)[0] if len(first) == 8 else math.nan
    try:
        in_ach = float(parse_ach(file.with_suffix(".ach"))["auxrec"]["scanrate"])
    except (OSError, KeyError, IndexError, TypeError, ValueError):
        in_ach = math.nan
    found = {k: v for k, v in ((f"{name}.lvd", in_header), (f"{name}.ach", in_ach)) if math.isfinite(v) and v > 0}
    if not found:
        raise ValueError(f"neither {name}.lvd nor {name}.ach says the sampling rate of the auxiliary recording")
    return found


def joined_aux_rate(folder: Path, stack_ids: Iterable[int]) -> float:
    """The rate of stacks that are joined to one trace. ValueError if one has none, or if two differ."""
    return same_aux_rate(folder / f"S1-T{int(stack)}.lvd" for stack in stack_ids)


def same_aux_rate(files: Iterable[str | os.PathLike]) -> float:
    """:func:`joined_aux_rate` for the ``.lvd`` files."""
    rates: dict[str, float] = {}
    for file in map(Path, files):
        rates |= aux_rates(file)
    if max(rates.values()) > min(rates.values()) * (1 + SAME_RATE):
        raise ValueError("different sampling rates of the auxiliary recording in one experiment: "
                         + ", ".join(f"{k}: {v:g} samples/s" for k, v in rates.items()))
    return next(iter(rates.values()))


def stated_layer_rate(ini_file: Path) -> float | None:
    """Frames/s of one layer that the ``.ini`` file of a two-photon recording states, if it does."""
    try:
        return float(np.ravel(read_ini(ini_file, conflicts="details")["pyris"]["framerate_per_layer_hz"])[0])
    except (OSError, KeyError, IndexError, TypeError, ValueError):
        return None


def read_frame_rate(filename: str | os.PathLike) -> float | None:
    """Camera frame rate of a ``.wii`` file (``readFrameRate`` in ``generate_proj_meta.m``).

    Tries a text line ``FrameRate = <value>``, then the platform format: a 4-byte
    little-endian length followed by a ``label=value;...`` string holding
    ``param.cameraFrameRate``.

    Returns
    -------
    float or None
        None when neither format gives a frame rate.
    """
    raw = Path(filename).read_bytes()
    for line in raw.decode("latin-1").split("\n"):
        m = re.match(r"^\s*FrameRate\s*=\s*(\S+)", line.rstrip("\r"))
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                return float("nan")
    if len(raw) < 4:
        return None
    n = struct.unpack("<I", raw[:4])[0]
    n = min(n, len(raw) - 4)
    cfg = raw[4 : 4 + n].decode("latin-1")
    m = re.search(r"(?:^|;)\s*param\.cameraFrameRate\s*=\s*([^;]+)", cfg)
    if m:
        try:
            return float(m.group(1).strip())
        except ValueError:
            return float("nan")
    return None


def wid_frame_rate(wid_files: Iterable[str | os.PathLike], function: str, argument: str) -> float:
    """Images/s that the ``.wii`` files beside the ``.wid`` files say. ValueError if one does not say it, or if they differ."""
    rates = {}
    for file in map(Path, wid_files):
        wii = file.with_suffix(".wii")
        rates[wii.name] = needed(read_frame_rate(wii) if wii.is_file() else None, function, argument,
                                 f"images/s of the recording ({wii.name} does not say it)", "frame_rate_hz")
    if max(rates.values()) > min(rates.values()) * (1 + SAME_RATE):
        raise ValueError("the recordings have different frame rates: " + ", ".join(f"{k}: {v:g}" for k, v in rates.items()))
    return next(iter(rates.values()))


def adata_rates(aux_files: Sequence[str | os.PathLike], *, images: Sequence[str | os.PathLike | None], n_layers: int | None = None
                ) -> dict[str, np.ndarray]:
    """The rates that a new adata file keeps, ``1 x nStacks`` in Hz: ``aux_rate_hz`` and ``frame_rate_hz`` (of one layer).

    ``images``: the image file of each stack, None where it is absent, for which nothing is read. ``n_layers`` for two-photon data: the frame rate comes
    from the ``.ini`` file, or, if it does not say it, from the frame signal in the auxiliary recording. Without it, from the
    ``.wii`` file. NaN with a warning for what cannot be read; the registration does not need it.
    """
    aux, frames = np.full((1, len(images)), np.nan), np.full((1, len(images)), np.nan)
    for i, image in enumerate(images):
        if image is None:
            continue
        file = Path(aux_files[i]) if i < len(aux_files) and aux_files[i] else None
        try:
            if file is None:
                raise ValueError("no auxiliary recording is listed")
            aux[0, i] = next(iter(aux_rates(file).values()))
        except (OSError, ValueError) as err:
            warnings.warn(f"stack {i + 1}: the sampling rate of the auxiliary recording was not saved: {_why(err)}", stacklevel=2)
        try:
            rate = read_frame_rate(Path(image).with_suffix(".wii")) if n_layers is None else (
                stated_layer_rate(Path(image).with_suffix(".ini")) or _measured(file, aux[0, i], n_layers))
            if not rate or not math.isfinite(rate):
                raise ValueError("no file says it")
            frames[0, i] = rate
        except (OSError, ValueError, IndexError) as err:
            warnings.warn(f"stack {i + 1}: the frame rate was not saved: {_why(err)}", stacklevel=2)
    return {"aux_rate_hz": aux, "frame_rate_hz": frames}


def _why(err: Exception) -> str:
    return f"{Path(err.filename).name}: {err.strerror}" if isinstance(err, OSError) and err.filename else str(err)


def _measured(file: Path | None, aux_rate: float, n_layers: int) -> float:
    """Images/s of one layer from the frame signal (channel 1)."""
    if file is None or not math.isfinite(aux_rate):
        return math.nan
    steps = np.diff(get_frame_times(np.array(load_lvd(file, mmap=True).data[1])))
    return aux_rate / (float(np.median(steps)) * n_layers) if steps.size else math.nan
