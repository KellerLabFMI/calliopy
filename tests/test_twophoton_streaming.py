"""Registering while reading gives what registering the loaded stacks gives."""

from __future__ import annotations

import logging
from itertools import pairwise

import numpy as np
import pytest
from scipy import ndimage

from calliopy.io import load_bin
from calliopy.twophoton import apply_registration, calc_act_map, register_bin, register_bin_files
from calliopy.twophoton._registration import register_bin_frames
from calliopy.twophoton._streaming import ArrayFrames, LayerSums, open_bin_frames
from calliopy.widefield._frames import register_frames, shift_data

H, W, LAYERS = 70, 82, 3


def _recording(seed, n, amplitude=6):
    """``[n * LAYERS x H x W]`` int16 frames as the file holds them."""
    rng = np.random.default_rng(seed)
    scenes = [ndimage.gaussian_filter(rng.normal(size=(H + 40, W + 40)), 2.0) * 900 - 40 for _ in range(LAYERS)]
    out = np.empty((n * LAYERS, H, W), np.int16)
    for i in range(len(out)):
        r, c = 20 - rng.integers(-amplitude, amplitude + 1, 2)
        out[i] = scenes[i % LAYERS][r : r + H, c : c + W] + rng.normal(0, 40, (H, W))
    out[:, 0::2] = np.roll(out[:, 0::2], 3, axis=2)  # a shift between scan lines
    return out


def _write(path, frames):
    with open(path, "wb") as fh:
        np.array(frames.shape[1:], "<i2").tofile(fh)
        frames.astype("<i2").tofile(fh)
    return path


def _loaded(data, sec=None, nbr_frames=None, reg_on_ch=1):
    """MATLAB's order of work: shifts on the whole stack, then the images of the registered stack."""
    dx, dy = [], []
    for d in data if reg_on_ch == 1 else sec:
        a, b = register_frames(d, d[:, :, 10:30].astype(np.float64).mean(axis=2))
        dx.append(a)
        dy.append(b)
    return dx, dy, apply_registration(data, dx, dy, sec_data=sec, nbr_frames=nbr_frames)


def _same_images(got, want, names):
    for name, key in names:
        for a, b in zip(got[key], getattr(want, name), strict=True):
            if name.startswith("template"):
                np.testing.assert_array_equal(a, b)
            else:
                np.testing.assert_allclose(a, b, rtol=1e-13)


@pytest.mark.parametrize("reg_on_ch", [1, 2])
@pytest.mark.parametrize("counts", [(131,), (64, 47, 12)])
def test_bin_files_equal_loaded_stacks(tmp_path, counts, reg_on_ch):
    total = sum(counts)
    main, sec = _recording(1, total), _recording(2, total)
    cuts = np.cumsum([0, *counts]) * LAYERS
    names = [[_write(tmp_path / f"{ch}{i}.bin", d[a:b]) for i, (a, b) in enumerate(pairwise(cuts))]
             for ch, d in (("a", main), ("b", sec))]
    data, sdata = ([np.array(x) for x in load_bin(n, LAYERS).data] for n in names)
    nbr = np.array([counts]) * LAYERS
    dx, dy, want = _loaded(data, sdata, nbr, reg_on_ch)
    ini = tmp_path / "a0.ini"
    ini.write_text(f"[main]\npiezo.nbrlayers = {LAYERS}\nFPGA.framesperzstep = 0\nFPGA.framesperlayer = 1\n")
    for got in (register_bin_files(names[0], ini_file=ini, sec_fnames=names[1], reg_on_ch=reg_on_ch),
                register_bin(data, nbr, sec_data=sdata, reg_on_ch=reg_on_ch)):
        for k in range(LAYERS):
            np.testing.assert_array_equal(got["dx"][k], dx[k])
            np.testing.assert_array_equal(got["dy"][k], dy[k])
        np.testing.assert_array_equal(got["nbr_frames"], nbr)
        _same_images(got, want, [(n, n) for n in ("template", "act_map", "template_sec", "act_map_sec")])


@pytest.mark.parametrize("n", [11, 14, 15, 20, 21, 100, 128])
@pytest.mark.parametrize("dtype", [np.int16, np.uint16, np.uint8])
def test_images_of_given_shifts(n, dtype):
    """Large shifts, whole frames moved out of view, one layer only: as shift_data and calc_act_map."""
    rng = np.random.default_rng(n)
    data = [rng.integers(0, 256, (30, 41, n)).astype(dtype) for _ in range(2)]
    dx = [rng.integers(-12, 13, n).astype(float) for _ in data]
    dy = [rng.integers(-12, 13, n).astype(float) for _ in data]
    dx[0][n // 2] = 35
    want = apply_registration(data, dx, dy)
    got = apply_registration(data, dx, dy, keep_data=False)
    assert got.data == [] and len(want.data) == 2
    for k in range(2):
        np.testing.assert_array_equal(got.template[k], want.template[k])
        np.testing.assert_allclose(got.act_map[k], want.act_map[k], rtol=1e-13)
        np.testing.assert_allclose(want.act_map[k], calc_act_map(want.data[k]), rtol=0)
        assert want.data[k].shape == shift_data(data[k], dx[k], dy[k]).shape


def test_part_of_a_file_order_of_layers_and_one_log_line(tmp_path, caplog):
    rec = _recording(3, 60)
    path = _write(tmp_path / "a.bin", rec)
    with caplog.at_level(logging.INFO):
        source = open_bin_frames(path, LAYERS, max_frames=40 * LAYERS + 1, order=[2, 0, 1])
        got = register_bin_frames(source, [source.counts])
    assert source.counts == [40 * LAYERS]
    assert sum("loading file" in r.getMessage() for r in caplog.records) == 1
    layers = [rec[k : 40 * LAYERS : LAYERS].transpose(1, 2, 0) for k in (2, 0, 1)]
    dx, dy, want = _loaded(layers)
    np.testing.assert_array_equal(np.hstack(got["dx"] + got["dy"]), np.hstack(dx + dy))
    _same_images(got, want, [("template", "template"), ("act_map", "act_map")])


def test_template_frames_later_in_the_recording():
    rec = _recording(4, 130)
    layers = [rec[k::LAYERS].transpose(1, 2, 0) for k in range(LAYERS)]
    got = register_bin_frames(ArrayFrames(layers), [130 * LAYERS], template_frames=range(90, 110))
    for k, d in enumerate(layers):
        dx, dy = register_frames(d, d[:, :, 90:110].astype(np.float64).mean(axis=2))
        np.testing.assert_array_equal(np.hstack([got["dx"][k], got["dy"][k]]), np.hstack([dx, dy]))


def test_errors(tmp_path):
    path = _write(tmp_path / "a.bin", _recording(5, 40))
    source = open_bin_frames(path, LAYERS)
    with pytest.raises(IndexError, match="template frame"):
        register_bin_frames(source, [source.counts], template_frames=range(30, 41))
    with open(path, "r+b") as fh:  # the file gets shorter after it was opened
        fh.truncate(path.stat().st_size - 10)
    with pytest.raises(EOFError, match="ends before"):
        register_bin_frames(source, [source.counts])
    with pytest.raises(ValueError, match="more than"):
        LayerSums((5, 5), 10)
