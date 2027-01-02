"""Tests of the spike estimation (calliope 21_Analysis/act2spks.m), with made-up networks."""

from __future__ import annotations

import hashlib
import io
import logging

import h5py
import numpy as np
import pytest

from calliopy._progress import following
from calliopy.analysis import _spikes, act2spks, get_spike_networks

SHAPES = [(31, 1, 30), (19, 30, 40), (5, 40, 50), (50, 30), (60, 1)]


@pytest.fixture
def networks():
    rng = np.random.default_rng(3)
    out = {}
    for level in range(2, 9):
        for member in range(5):
            for i, shape in enumerate(SHAPES, 1):
                out[f"{level}/{member}/w{i}"] = (rng.normal(size=shape) / np.sqrt(np.prod(shape[:-1]))).astype(np.float32)
                out[f"{level}/{member}/b{i}"] = rng.normal(size=shape[-1]).astype(np.float32) * 0.1
    return out


def one_window(x, net):
    """The output for one window, layer by layer as the networks are defined."""
    def convolve(x, w, b):
        return np.array([np.maximum(np.einsum("tc,tco->o", x[t : t + len(w)], w) + b, 0) for t in range(len(x) - len(w) + 1)])

    def halve(x):
        return x[: len(x) // 2 * 2].reshape(-1, 2, x.shape[1]).max(1)

    w, b = ([net[f"{k}{i}"].astype(float) for i in range(1, 6)] for k in "wb")
    x = halve(convolve(convolve(x[:, None], w[0], b[0]), w[1], b[1]))
    x = halve(convolve(x, w[2], b[2]))
    return float((np.maximum(x @ w[3] + b[3], 0).ravel() @ w[4] + b[4])[0])


def test_same_as_window_by_window(networks, monkeypatch):
    monkeypatch.setattr(_spikes, "_CHUNK", 50)  # more than one part
    act = np.random.default_rng(0).normal(size=(3, 200)) 
    noise = 100 * np.median(np.abs(np.diff(act)), axis=1) / np.sqrt(15)
    act *= (np.array([1, 4, 30]) / noise)[:, None]  # below, within and above the levels that have networks
    got = act2spks(act, networks)
    assert np.isnan(got[:, :32]).all() and np.isnan(got[:, -32:]).all() and np.isfinite(got[:, 32:-32]).all()
    for cell, level in enumerate((2, 4, 8)):
        nets = [{k: networks[f"{level}/{m}/{k}"] for k in _spikes._KEYS} for m in range(5)]
        want = [max(np.mean([one_window(act[cell, t - 31 : t + 33], net) for net in nets]), 0) for t in range(32, 168)]
        np.testing.assert_allclose(got[cell, 32:168], want, atol=1e-5)
    assert (got[:, 32:-32] > 0).any()


def test_nan_short_and_wrong_shape(networks):
    act = np.random.default_rng(0).normal(size=(3, 300))
    act[1] = np.nan
    act[2, 150] = np.nan
    got = act2spks(act, networks)
    assert np.isfinite(got[0, 32:-32]).all() and np.isnan(got[1]).all()
    assert np.flatnonzero(np.isnan(got[2, 32:-32])).tolist() == list(range(150 - 32 - 32, 150 + 32 - 32))
    assert np.isnan(act2spks(act[:, :63], networks)).all() and act2spks(np.zeros((0, 100)), networks).shape == (0, 100)
    with pytest.raises(ValueError, match="cells x frames"):
        act2spks(act[0], networks)


def network_file(net) -> bytes:
    content = io.BytesIO()
    with h5py.File(content, "w") as f:
        top = f.create_group("model_weights")
        names = ["input", "conv_7", "conv_8", "pool", "conv_9", "dense_2", "dense_3"]
        top.attrs["layer_names"] = [n.encode() for n in names]
        for name in names:
            top.create_group(name)
        for i, name in enumerate([n for n in names if n not in ("input", "pool")], 1):
            top[f"{name}/{name}/kernel:0"], top[f"{name}/{name}/bias:0"] = net[f"w{i}"], net[f"b{i}"]
    return content.getvalue()


def test_networks_are_downloaded_once_and_checked(networks, tmp_path, monkeypatch, caplog):
    files = {f"Model_NoiseLevel_{n}_Ensemble_{m}.h5": network_file({k: networks[f"{n}/{m}/{k}"] for k in _spikes._KEYS})
             for n in range(2, 9) for m in range(5)}
    asked = []
    monkeypatch.setattr(_spikes, "_download", lambda name: asked.append(name) or files[name])
    folder = tmp_path / "new" / "folder"
    with pytest.raises(ValueError, match="not the expected ones"):
        get_spike_networks(folder)
    assert not folder.exists()
    monkeypatch.setattr(_spikes, "_SHA256", hashlib.sha256(b"".join(files.values())).hexdigest())
    asked.clear()
    for _ in range(2):
        got = get_spike_networks(folder)
        assert got.keys() == networks.keys() and all(np.array_equal(got[k], networks[k]) for k in got)
    assert len(asked) == 35
    (kept,) = folder.iterdir()
    kept.write_bytes(b"damaged")
    with caplog.at_level(logging.WARNING):
        assert get_spike_networks(folder).keys() == networks.keys()
    assert "downloaded again" in caplog.text and len(asked) == 70


def test_progress_with_each_cell(networks):
    shares = []
    with following(shares.append):
        act2spks(np.zeros((4, 100)), networks)
    assert shares == [0, 0.25, 0.5, 0.75]
