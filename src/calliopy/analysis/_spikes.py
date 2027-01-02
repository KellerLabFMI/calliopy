"""Spike rates from two-photon activity with the networks of CASCADE, calculated with numpy only.

CASCADE is described in Rupprecht et al. 2021, Nat. Neurosci. 24, 1324 (https://doi.org/10.1038/s41593-021-00895-5). The code here is
new; the details that the paper leaves open (limits of the noise levels, position of the window) follow the CASCADE program.
The trained networks are not part of calliopy, because their licence (GPL-3.0) is not that of calliopy:
:func:`get_spike_networks` downloads them once from the public calliope repository.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import tempfile
import urllib.request
from collections.abc import Mapping
from pathlib import Path

import h5py
import numpy as np

from .._progress import report

__all__ = ["SPIKE_RATE_HZ", "act2spks", "get_spike_networks"]

log = logging.getLogger(__name__)

SPIKE_RATE_HZ = 15.0
"""Frame rate that the networks were trained for."""
_WINDOW = 64
_LEVELS = range(2, 9)  # noise levels with networks of their own
_ENSEMBLE = 5
_MODEL = "Global_EXC_15Hz_smoothing100ms_causalkernel"
_SOURCE = f"https://svn.code.sf.net/p/iris-scanning/calliope/!svn/bc/2003/09_Plugins/cascade2p/Pretrained_models/{_MODEL}/"
_SHA256 = "c0d22fe3471d6214f787da6c9ca96587c61505a14565aba344a1fb5b62d64b1f"
"""Of all files together, in the order of the noise levels and networks."""
_KEYS = tuple(f"{k}{i}" for i in range(1, 6) for k in "wb")
_CHUNK = 4096  # frames that are calculated at once: fits into the cache of a processor


def _download(name: str) -> bytes:
    with urllib.request.urlopen(_SOURCE + name, timeout=30) as answer:
        return answer.read()


def _weights(content: bytes) -> dict[str, np.ndarray]:
    """Kernels ``w1`` to ``w5`` and offsets ``b1`` to ``b5`` of the layers of one network, first to last."""
    with h5py.File(io.BytesIO(content), "r") as f:
        top = f["model_weights"]
        names = [n.decode() if isinstance(n, bytes) else n for n in top.attrs["layer_names"]]
        layers = [top[n][n] for n in names if len(top[n])]
        return {f"{k}{i}": layer[name][()].astype(np.float32) for i, layer in enumerate(layers, 1) for k, name in (("w", "kernel:0"), ("b", "bias:0"))}


def get_spike_networks(folder: str | os.PathLike) -> dict[str, np.ndarray]:
    """The networks for :func:`act2spks`, kept in one file in ``folder``.

    If the file is not there, the networks (12 MB) are downloaded from the public calliope repository at r2003 and compared with a
    known checksum. An ``OSError`` says that this was not possible, a ``ValueError`` that the content is not the expected one.
    """
    path = Path(folder) / f"{_MODEL}.npz"
    if path.is_file():
        try:
            with np.load(path) as z:
                return dict(z)
        except Exception as err:  # noqa: BLE001 - a damaged file is replaced
            log.warning("The networks for spike estimation cannot be read and are downloaded again: %s", err)
    log.info("Downloading the networks for spike estimation (CASCADE), only once")
    checksum, networks = hashlib.sha256(), {}
    for level in _LEVELS:
        for member in range(_ENSEMBLE):
            content = _download(f"Model_NoiseLevel_{level}_Ensemble_{member}.h5")
            checksum.update(content)
            networks[f"{level}/{member}"] = content
            report(len(networks) / (len(_LEVELS) * _ENSEMBLE))
    if checksum.hexdigest() != _SHA256:
        raise ValueError("The downloaded networks for spike estimation are not the expected ones")
    networks = {f"{name}/{k}": w for name, content in networks.items() for k, w in _weights(content).items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, part = tempfile.mkstemp(suffix=".part", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as f:
            np.savez(f, **networks)
        os.replace(part, path)
    except OSError as err:  # another calliopy may have the file open: the networks are here anyway
        Path(part).unlink(missing_ok=True)
        log.warning("The networks for spike estimation could not be kept: %s", err)
    return networks


def _network(trace: np.ndarray, net: Mapping[str, np.ndarray]) -> np.ndarray:
    """Output of one network for each window of ``_WINDOW`` frames in ``trace`` (1-D); entry 0 is the window that starts at frame 0.

    The network halves the time axis twice (the larger of two neighbours). Neighbouring windows share nearly all of the work if every
    step is calculated for all frames, with the later steps taking every second, then every fourth one.
    """
    def convolve(x, i, step):  # x: frames x channels
        w = net[f"w{i}"]  # frames x channels in x channels out
        n, c, out = w.shape
        size = len(x) - (n - 1) * step
        frames = np.lib.stride_tricks.sliding_window_view(x, (n - 1) * step + 1, axis=0)[:, :, ::step]
        y = frames.transpose(0, 2, 1).reshape(size, n * c) @ w.reshape(n * c, out)
        return np.maximum(y + net[f"b{i}"], 0)

    x = convolve(convolve(trace[:, None], 1, 1), 2, 1)
    x = convolve(np.maximum(x[:-1], x[1:]), 3, 2)
    x = np.maximum(x[:-2], x[2:])
    x = np.maximum(x @ net["w4"] + net["b4"], 0)
    return (np.hstack((x[:-4], x[4:])) @ net["w5"] + net["b5"])[:, 0]


def act2spks(act, networks: Mapping[str, np.ndarray]) -> np.ndarray:
    """Spike rate of each cell, estimated from its activity (calliope ``21_Analysis/act2spks.m``).

    Parameters
    ----------
    act : array, shape (nCells, nFrames)
        ΔF/F as a fraction, 0 for the baseline (the ``act`` of a metafile minus 1), at 15 frames per second (:data:`SPIKE_RATE_HZ`).
    networks : mapping
        :func:`get_spike_networks`.

    Returns
    -------
    numpy.ndarray
        Expected number of spikes in each frame, (nCells, nFrames), float64, never negative. NaN in the first and the last 32 frames,
        and where the 64 frames around a frame contain a NaN.

    Differences from MATLAB
    -----------------------
    - MATLAB starts Python with TensorFlow and CASCADE. Here the same networks are calculated with numpy.
    - ``networks`` is an argument (MATLAB: a folder of the computer).
    - A cell with only NaN gets NaN. MATLAB gives it a spike rate of 0 (an error, corrected).
    - Fewer than 64 frames give NaN; MATLAB fails.
    - MATLAB prints a message if there are more cells than frames; nothing is checked here.
    """
    act = np.asarray(act, dtype=np.float64)
    if act.ndim != 2:
        raise ValueError(f"act has to be cells x frames, not of shape {act.shape}")
    spks = np.full(act.shape, np.nan)
    frames = act.shape[1]
    if frames < _WINDOW:
        return spks
    for cell, trace in enumerate(act):
        report(cell / len(act))
        steps = np.abs(np.diff(trace))
        steps = steps[~np.isnan(steps)]
        if not steps.size:
            continue
        noise = 100 * np.median(steps) / np.sqrt(SPIKE_RATE_HZ)  # percent per square root of Hz
        level = int(np.clip(np.floor(noise + 0.5), _LEVELS[0], _LEVELS[-1]))
        nets = [{k: networks[f"{level}/{member}/{k}"] for k in _KEYS} for member in range(_ENSEMBLE)]
        trace = trace.astype(np.float32)
        for start in range(0, frames - _WINDOW + 1, _CHUNK):
            part = trace[start : start + _CHUNK + _WINDOW - 1]
            rate = sum(_network(part, net).astype(np.float64) for net in nets) / _ENSEMBLE
            first = start + _WINDOW // 2 - 1  # a window stands for its frame 31
            spks[cell, first : first + len(rate)] = np.maximum(rate, 0)
    spks[:, : _WINDOW // 2] = np.nan
    spks[:, -_WINDOW // 2 :] = np.nan
    return spks
