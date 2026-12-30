"""Calculating activity while reading gives what calc_act gives for the registered stacks in memory."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from calliopy.data import correct_line_shift
from calliopy.io import MatStruct
from calliopy.twophoton import _activity_streaming as streaming
from calliopy.twophoton import calc_act
from calliopy.twophoton._activity_streaming import LayerTask, stream_activity
from calliopy.twophoton._streaming import ArrayFrames
from calliopy.widefield._frames import shift_data

H, W = 30, 44


def _layer(rng, n, line_shift=3, dtype=np.int16):
    scene = ndimage.gaussian_filter(rng.normal(size=(H, W)), 2) * 900 + 300
    data = scene[:, :, None] + rng.normal(0, 60, (H, W, n))
    data[0::2] = np.roll(data[0::2], -line_shift, axis=1)
    info = np.iinfo(dtype)
    return np.clip(np.round(data), info.min, info.max).astype(dtype)


def _rois(rng, n=4):
    out = [rng.choice(H * W, 25, replace=False) + 1.0 for _ in range(n)]
    out[1] = np.concatenate([out[1], out[1][:3], out[0][:5]])  # an index twice, and shared with another ROI
    return [*out, np.zeros(0)]


def _registered(data, shifts):
    d = shift_data(data, shifts[:, 0], shifts[:, 1])
    return correct_line_shift(d, d.astype(np.float64).mean(axis=2)).data


def _compare(layers, shifts, rois):
    got = stream_activity(ArrayFrames(layers), [LayerTask(s, r, True, True) for s, r in zip(shifts, rois, strict=True)])
    want = calc_act([_registered(d, s) for d, s in zip(layers, shifts, strict=True)],
                    [[MatStruct(indices=ix) for ix in r] for r in rois])
    for k, g in enumerate(got):
        np.testing.assert_array_equal(g.traces, np.hstack([r["activity"] for r in want.ROIs[k]]))
        np.testing.assert_array_equal(g.neuropil, want.np[k][0]["activity"])
        for name in ("mean", "median", "max", "std"):
            a, b = g.projections[name], want.projections[name][k]
            assert a.dtype == b.dtype
            if name == "std":
                np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-9)
            else:
                np.testing.assert_array_equal(a, b)


@pytest.fixture
def again(monkeypatch):
    """How often layers were gone through a second time (parts of frames)."""
    seen = []
    add = streaming._Layer.add_again

    def counted(self, t, frames):
        seen.append((self._again_rois, self._again_pixels is not None))
        add(self, t, frames)

    monkeypatch.setattr(streaming._Layer, "add_again", counted)
    return seen


@pytest.mark.parametrize("n", [1, 2, 3, 24, 25, 26, 199, 200, 201, 430])
@pytest.mark.parametrize("dtype", [np.int16, np.uint16, np.uint8])
def test_equals_calc_act(n, dtype):
    """Odd and even numbers of frames; large shifts, one frame moved out of view."""
    rng = np.random.default_rng(n)
    layers = [_layer(rng, n, dtype=dtype) for _ in range(2)]
    shifts = [rng.integers(-6, 7, (n, 2)).astype(float) for _ in layers]
    if n > 3:
        shifts[0][n // 2] = 35, 0
    _compare(layers, shifts, [_rois(rng), _rois(rng)])


def test_usually_one_pass_is_enough(again):
    rng = np.random.default_rng(0)
    n = 900
    data = _layer(rng, n) + np.linspace(0, 400, n).astype(np.int16)  # the brightness drifts
    _compare([data], [rng.integers(-2, 3, (n, 2)).astype(float)], [_rois(rng)])
    assert not again


def test_wrong_estimate_of_the_median(monkeypatch, again):
    monkeypatch.setattr(streaming, "_SAMPLE", 8)
    monkeypatch.setattr(streaming, "_MARGIN", 0)
    rng = np.random.default_rng(1)
    for n in (300, 301):
        _compare([_layer(rng, n), _layer(rng, n)], [rng.integers(-6, 7, (n, 2)).astype(float) for _ in range(2)],
                 [_rois(rng), _rois(rng)])
    assert (False, True) in again


def test_wrong_estimate_of_the_line_shift(monkeypatch, again):
    guess = streaming._Layer._line_shift
    calls = []

    def first_wrong(self, mean):
        calls.append(1)
        return guess(self, mean) + (len(calls) == 1)

    monkeypatch.setattr(streaming._Layer, "_line_shift", first_wrong)
    rng = np.random.default_rng(2)
    _compare([_layer(rng, 120)], [rng.integers(-3, 4, (120, 2)).astype(float)], [_rois(rng)])
    assert set(again) == {(True, False)}


def test_extreme_values():
    rng = np.random.default_rng(3)
    data = rng.choice(np.array([-32768, -32767, 0, 32766, 32767], np.int16), (H, W, 301))
    _compare([data], [rng.integers(-2, 3, (301, 2)).astype(float)], [_rois(rng)])


def test_parts_that_are_not_wanted_and_unregistered_layers():
    rng = np.random.default_rng(4)
    layers = [_layer(rng, 60) for _ in range(3)]
    rois = _rois(rng)
    shifts = np.zeros((60, 2))
    got = stream_activity(ArrayFrames(layers), [None, LayerTask(None, rois, False, False), LayerTask(shifts, [], False, True)])
    assert got[0] is None and got[1].neuropil is None and got[1].projections is None and got[2].traces is None
    want = calc_act([layers[1]], [[MatStruct(indices=ix) for ix in rois]])  # neither shifted nor line-corrected
    np.testing.assert_array_equal(got[1].traces, np.hstack([r["activity"] for r in want.ROIs[0]]))
    all_pixels = stream_activity(ArrayFrames(layers[:1]), [LayerTask(shifts, [np.arange(1, H * W + 1)], True, False)])[0]
    assert np.isnan(all_pixels.neuropil).all()


def test_errors():
    data = _layer(np.random.default_rng(5), 40)
    source, shifts = ArrayFrames([data]), np.zeros((40, 2))
    with pytest.raises(IndexError, match="outside"):
        stream_activity(source, [LayerTask(shifts, [np.array([H * W + 1])], True, True)])
    with pytest.raises(ValueError, match="39 shifts"):
        stream_activity(source, [LayerTask(shifts[1:], [], True, True)])
    with pytest.raises(ValueError, match="finite"):
        stream_activity(source, [LayerTask(shifts * np.nan, [], True, True)])
    with pytest.raises(ValueError, match="2 layers"):
        stream_activity(source, [None, None])
