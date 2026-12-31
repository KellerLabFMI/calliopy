"""calliopy.app widefield shells (register_wid_exp, calc_widefield_act_exp,
wid_adata_check_exp): synthetic tests on tiny raw files, and tests against adata written by
MATLAB (``pipeline`` fixture, skipped without the pipeline test data).

The data-backed tests run on the first frames of a recording by default (the frames are
copied into ``tmp_path``); with ``CALLIOPY_PIPELINE_FULL=1`` they use the whole recording
that is present.
"""

from __future__ import annotations

import datetime as dt
import gc
import os
import shutil
import struct
import warnings
from pathlib import Path

import h5py
import numpy as np
import pytest
from adata_compare import compare, load_any_mat
from test_widefield_registration import blobs, stack, write_roi, write_wid, write_wii
from unprotected import raw_data_open

from calliopy.app import Site
from calliopy.app import _widefield as kw
from calliopy.explog import exp_log_to_sqlite
from calliopy.io import MatStruct, load_mat, load_wid_data, update_mat
from calliopy.widefield import (
    calc_widefield_act,
    registration_similarity,
    save_register_wid_results,
    save_wid_adata_check_results,
    wid_adata_check,
)
from calliopy.widefield._adata_save import _epoch_microseconds

H, W = 48, 56
STAMP0 = dt.datetime(2024, 5, 6, 7, 8, 9)  # first frame time written by write_wid


def _obj(values):
    out = np.empty(len(values), dtype=object)
    out[:] = values
    return out


def _exp_log(rows):
    n = len(rows)
    return {
        "stackid": np.array([r[1] for r in rows]),
        "expid": np.array([r[0] for r in rows]),
        "comment": _obj([""] * n),
        "stackdate": _obj(["01.02.2024"] * n),
        "datadeleted": np.zeros(n, dtype=int),
        "paradigm": _obj([""] * n),
        "siteid": np.array([r[2] for r in rows]),
        "expgroupcode": _obj([""] * n),
        "rawdatastatus": np.full(n, np.nan),
        "animalid": _obj(["AA_1"] * n),
        "project": _obj(["PRW"] * n),
        "location": _obj(["V1"] * n),
        "pi": _obj(["usera"] * n),
        "strain": _obj(["wt"] * n),
    }


# (expid, stackid, siteid)
_ROWS = [
    (100, 100, 100), (100, 101, 100),      # origin, two stacks
    (200, 200, 100), (200, 201, 100),      # registered to site 100; stack 201 absent
    (300, 300, 300),                       # two-colour origin
    (400, 400, 400),                       # trace imaging
    (500, 500, 100), (500, 501, 100),      # first stack absent
    (600, 600, 600),                       # no .lvd
    (700, 700, 700),                       # no raw files
]

SHIFT = np.array([[1.0, 0.0, 1.5], [0.0, 1.0, -1.0], [0.0, 0.0, 1.0]])


@pytest.fixture
def wsite(tmp_path):
    raw = tmp_path / "raw" / "usera" / "AA_1"
    raw.mkdir(parents=True)
    base = blobs(H, W, seed=21)
    frames = {}

    def wid(name, img, seed, first=1):
        frames[name] = write_wid(raw / name, stack(img, n=110, seed=seed), first_number=first)

    for sid, img in ((100, base), (101, base), (200, blobs(H, W, SHIFT, seed=21)),
                     (501, blobs(H, W, SHIFT, seed=21))):
        wid(f"S1-T{sid}.wid", img, seed=sid, first=sid)
        (raw / f"S1-T{sid}.wii").write_bytes(b"")
        (raw / f"S1-T{sid}.lvd").write_bytes(b"")
    (raw / "S1-T500.lvd").write_bytes(b"")   # stack 500 itself has no .wid
    (raw / "S1-T500.wii").write_bytes(b"")
    wid("S1-T300_ch525.wid", base, seed=3)
    wid("S1-T300_ch610.wid", np.fliplr(base), seed=4)
    (raw / "S1-T300_ch525.wii").write_bytes(b"")
    (raw / "S1-T300.lvd").write_bytes(b"")
    write_roi(raw / "S1-T400.roi", (np.arange(30).reshape(10, 3) + 100).astype(np.uint16))
    write_wii(raw / "S1-T400.wii", 3, np.round(base).astype(np.uint16))
    (raw / "S1-T400.lvd").write_bytes(b"")
    wid("S1-T600.wid", base, seed=6)
    (raw / "S1-T600.wii").write_bytes(b"")
    db = exp_log_to_sqlite(_exp_log(_ROWS), tmp_path / "explog.sqlite")
    site = Site(tmp_path / "raw", tmp_path / "adata", db)
    site.frames = frames
    yield site
    gc.collect()


def _as_cell(struct_array):
    """MATLAB cell {struct_array} (the layout of the adata variable ROIs)."""
    out = np.empty((1, 1), dtype=object)
    out[0, 0] = struct_array
    return out


def _rois(n=6, names=None):
    """Square ROIs (1-based column-major indices) as a (1, n) struct array."""
    out = np.empty((1, n), dtype=object)
    for k in range(n):
        r, c = np.meshgrid(np.arange(5) + 3 + 6 * k, np.arange(4) + 10, indexing="ij")
        idx = (np.ravel_multi_index((r.ravel(), c.ravel()), (H, W), order="F") + 1).astype(float)
        out[0, k] = MatStruct(indices=idx.reshape(-1, 1), name=(names or [f"r{k}"] * n)[k])
    return out


def _mean_act(frames, idx):
    flat = frames.reshape(H * W, -1, order="F").astype(np.float64)
    return (flat[np.asarray(idx, dtype=np.int64).ravel() - 1].sum(0) / np.asarray(idx).size
            ).astype(np.float32)


# ======================================================================================
# register_wid_exp
# ======================================================================================


def test_register_origin_writes_matlab_variables(wsite):
    path = kw.register_wid_exp(wsite, 100)
    assert path == wsite.adata_path(100) and path.is_file()
    ad = load_mat(path)
    assert set(ad) - {"history"} == {
        "meta_info", "first_frame", "tform", "registration_parameters", "aux_rate_hz", "frame_rate_hz"}
    np.testing.assert_array_equal(ad.first_frame, wsite.frames["S1-T100.wid"][:, :, 99])
    assert ad.tform.shape == (0, 0)
    rp = ad.registration_parameters
    assert rp.status == "ORIGIN" and rp.activity_calculated == 0
    meta = np.asarray(ad.meta_info)
    assert meta.shape == (1, 220)
    assert [meta[0, 0].file_id, meta[0, 219].file_id] == [1, 2]
    assert [meta[0, 0].framenumber, meta[0, 110].framenumber] == [100, 101]
    # timestamps are stored as microseconds since 1970 (see calliopy.widefield._adata_save)
    assert meta[0, 3].timestamp == _epoch_microseconds(STAMP0.replace(microsecond=3000))


def test_register_overwrite_flag(wsite):
    path = kw.register_wid_exp(wsite, 100)
    stamp = path.stat().st_mtime_ns
    assert kw.register_wid_exp(wsite, 100) == path          # flag 0: skip
    assert path.stat().st_mtime_ns == stamp
    assert kw.register_wid_exp(wsite, 100, overwrite_flag=2) == path  # ORIGIN: skip
    assert path.stat().st_mtime_ns == stamp
    rp = MatStruct(load_mat(path, variables="registration_parameters").registration_parameters)
    rp.status = "FAILED"
    update_mat(path, {"registration_parameters": rp})
    kw.register_wid_exp(wsite, 100, overwrite_flag=2)      # FAILED: redo
    assert load_mat(path).registration_parameters.status == "ORIGIN"
    kw.register_wid_exp(wsite, 100, overwrite_flag=1)
    with pytest.raises(ValueError):
        kw.register_wid_exp(wsite, 100, overwrite_flag=3)


def test_skip_overwrite_flag_2_two_colour_checks_both_channels(tmp_path):
    p = tmp_path / "a.mat"
    from calliopy.io import save_mat

    save_mat(p, {"registration_parameters_ch525": MatStruct(status="SUCCESS"),
                 "registration_parameters_ch610": MatStruct(status="FAILED")})
    assert kw._skip_overwrite_flag_2(p) is False  # MATLAB's misspelling never skipped
    save_mat(p, {"registration_parameters_ch525": MatStruct(status="SUCCESS"),
                 "registration_parameters_ch610": MatStruct(status="SUCCESS")})
    assert kw._skip_overwrite_flag_2(p) is True


def test_register_to_site_and_missing_stacks(wsite, tmp_path):
    with pytest.raises(FileNotFoundError, match="S1-T201.wid"):
        kw.register_wid_exp(wsite, 200)
    assert not wsite.adata_path(200).exists()
    with pytest.raises(FileNotFoundError, match="site 100"):
        kw.register_wid_exp(wsite, 200, missing="skip")   # site not registered yet
    kw.register_wid_exp(wsite, 100)
    path = kw.register_wid_exp(wsite, 200, missing="skip")
    ad = load_mat(path)
    np.testing.assert_array_equal(ad.first_frame, wsite.frames["S1-T200.wid"][:, :, 99])
    assert ad.registration_parameters.status == "SUCCESS"
    assert ad.tform.shape == (3, 3)
    # moving(p) = fixed(SHIFT p): the transform maps moving to fixed
    np.testing.assert_allclose(ad.tform[:2, 2], SHIFT[:2, 2], atol=0.25)
    assert np.asarray(ad.meta_info).shape == (1, 110)
    # the site's adata can be read from another root
    other = Site(wsite.raw_data_dir, tmp_path / "elsewhere", wsite.explog)
    p2 = kw.register_wid_exp(other, 200, missing="skip", site_adata_dir=wsite.adata_dir)
    np.testing.assert_array_equal(load_mat(p2).tform, ad.tform)


def test_register_first_stack_absent_warns_and_keeps_file_id(wsite):
    kw.register_wid_exp(wsite, 100)
    with pytest.raises(FileNotFoundError):
        kw.register_wid_exp(wsite, 500)
    with pytest.warns(UserWarning, match="first stack"):
        path = kw.register_wid_exp(wsite, 500, missing="skip")
    meta = np.asarray(load_mat(path).meta_info)
    assert {m.file_id for m in meta.ravel()} == {2}


def test_register_two_colour_origin(wsite):
    ad = load_mat(kw.register_wid_exp(wsite, 300))
    names = set(ad) - {"history"}
    assert names == {"meta_info", "first_frame_ch525", "tform_ch525",
                     "registration_parameters_ch525", "first_frame_ch610", "tform_ch610",
                     "registration_parameters_ch610", "tform_ch_map",
                     "registration_parameters_ch_map", "aux_rate_hz", "frame_rate_hz"}
    np.testing.assert_array_equal(ad.first_frame_ch610, wsite.frames["S1-T300_ch610.wid"][:, :, 99])
    assert ad.registration_parameters_ch_map.status == "SUCCESS"


def test_wid_channels_drops_main_channel_alias():
    info = {"wid_fnames_ch525": ["a"], "wid_fnames_ch610": ["b"], "wid_fnames": ["a"]}
    assert list(kw._wid_channels(info)) == ["_ch525", "_ch610"]
    assert list(kw._wid_channels({"wid_fnames": ["a"]})) == [""]


def test_rates_of_new_adata(wsite, tmp_path):
    raw = tmp_path / "raw" / "usera" / "AA_1"
    with raw_data_open():
        for stack, rate, frames in ((100, 10_000, 50), (101, 1000, 100)):
            (raw / f"S1-T{stack}.lvd").write_bytes(struct.pack(">4d", rate, 2, 0, 10))
            (raw / f"S1-T{stack}.wii").write_text(f"FrameRate = {frames}\n")
    ad = load_mat(kw.register_wid_exp(wsite, 100))
    np.testing.assert_array_equal(ad.aux_rate_hz, [[10_000, 1000]])
    np.testing.assert_array_equal(ad.frame_rate_hz, [[50, 100]])


def test_register_trace_imaging(wsite):
    ad = load_mat(kw.register_wid_exp(wsite, 400))
    np.testing.assert_array_equal(ad.first_frame, np.round(blobs(H, W, seed=21)).astype(np.uint16))
    assert np.asarray(ad.meta_info).shape == (1, 10)
    assert ad.registration_parameters.status == "ORIGIN"


def test_register_errors(wsite):
    with pytest.raises(FileNotFoundError, match=".lvd"):
        kw.register_wid_exp(wsite, 600)
    with pytest.raises(FileNotFoundError, match="not found"):
        kw.register_wid_exp(wsite, 700)
    with pytest.raises(ValueError):
        kw.register_wid_exp(wsite, 100, missing="ignore")
    with pytest.raises(LookupError):
        kw.register_wid_exp(wsite, 999)


# ======================================================================================
# calc_widefield_act_exp
# ======================================================================================


def test_calc_act_one_channel(wsite):
    path = kw.register_wid_exp(wsite, 100)
    with pytest.raises(LookupError):
        kw.calc_widefield_act_exp(wsite, 100)               # no ROIs yet
    rois = _rois()
    update_mat(path, {"ROIs": _as_cell(rois)})
    kw.calc_widefield_act_exp(wsite, 100)
    ad = load_mat(path)
    items = list(np.asarray(ad.ROIs).ravel()[0].ravel())
    assert len(items) == 10 and items[-1].name == "bottom right corner"
    both = np.concatenate([wsite.frames["S1-T100.wid"], wsite.frames["S1-T101.wid"]], axis=2)
    for k in range(4):
        act = np.asarray(items[k].activity)
        assert act.shape == (220, 1) and act.dtype == np.float32
        np.testing.assert_array_equal(act.ravel(), _mean_act(both, rois[0, k].indices))
    assert ad.registration_parameters.activity_calculated == 1
    assert ad.registration_parameters.status == "ORIGIN"
    stamp = path.stat().st_mtime_ns
    kw.calc_widefield_act_exp(wsite, 100)                   # already calculated: nothing
    assert path.stat().st_mtime_ns == stamp
    kw.calc_widefield_act_exp(wsite, 100, overwrite=True)   # corners not appended twice
    items2 = list(np.asarray(load_mat(path).ROIs).ravel()[0].ravel())
    assert len(items2) == 10
    np.testing.assert_array_equal(items2[0].activity, items[0].activity)


def test_calc_act_partial_and_errors(wsite):
    with pytest.raises(FileNotFoundError, match="Adata"):
        kw.calc_widefield_act_exp(wsite, 200)
    kw.register_wid_exp(wsite, 100)
    path = kw.register_wid_exp(wsite, 200, missing="skip")
    update_mat(path, {"ROIs": _as_cell(_rois())})
    with pytest.raises(FileNotFoundError):
        kw.calc_widefield_act_exp(wsite, 200)
    kw.calc_widefield_act_exp(wsite, 200, missing="skip")
    act = np.asarray(np.asarray(load_mat(path).ROIs).ravel()[0].ravel()[1].activity)
    np.testing.assert_array_equal(act.ravel(), _mean_act(wsite.frames["S1-T200.wid"],
                                                         _rois()[0, 1].indices))
    two = np.empty((1, 2), dtype=object)
    two[0, 0], two[0, 1] = _rois(), _rois()
    update_mat(path, {"ROIs": two})
    with pytest.raises(ValueError, match="several"):
        kw.calc_widefield_act_exp(wsite, 200, missing="skip", overwrite=True)


def test_calc_act_two_channels(wsite):
    path = kw.register_wid_exp(wsite, 300)
    r = _rois()
    for s in r.ravel():
        s["indices_ch525"] = s.pop("indices")
        s["indices_ch610"] = s["indices_ch525"]
    # calc_widefield_act takes the ROI size from ROI 387 in two-channel data
    many = np.empty((1, 390), dtype=object)
    for k in range(390):
        many[0, k] = MatStruct(r[0, k % 4])
    update_mat(path, {"ROIs": _as_cell(many)})
    kw.calc_widefield_act_exp(wsite, 300)
    ad = load_mat(path)
    items = list(np.asarray(ad.ROIs).ravel()[0].ravel())
    np.testing.assert_array_equal(np.asarray(items[1].activity_ch610).ravel(),
                                  _mean_act(wsite.frames["S1-T300_ch610.wid"], r[0, 1].indices_ch525))
    assert "registration_parameters" not in ad
    for ch in ("ch525", "ch610"):
        params = ad[f"registration_parameters_{ch}"]
        assert params.activity_calculated == 1 and params.status == "ORIGIN"


def test_calc_act_trace_imaging(wsite):
    path = kw.register_wid_exp(wsite, 400)
    update_mat(path, {"ROIs": _as_cell(_rois(5))})
    kw.calc_widefield_act_exp(wsite, 400)
    ad = load_mat(path)
    items = list(np.asarray(ad.ROIs).ravel()[0].ravel())
    traces = (np.arange(30).reshape(10, 3) + 100).astype(np.float32)
    for k in range(3):  # ROI k+2 (0-based) gets trace k
        np.testing.assert_array_equal(np.asarray(items[k + 2].activity).ravel(), traces[:, k])
    assert np.asarray(items[0].activity).size == 0
    meta = np.asarray(ad.meta_info)
    assert meta.shape == (1, 10) and isinstance(meta[0, 0].timestamp, float)


# ======================================================================================
# wid_adata_check_exp
# ======================================================================================


def test_adata_check_site_and_registered(wsite, monkeypatch):
    p100 = kw.register_wid_exp(wsite, 100)
    update_mat(p100, {"ROIs": _as_cell(_rois())})
    with pytest.raises(ValueError, match="ctivity"):
        kw.wid_adata_check_exp(wsite, 100)                   # activity not calculated
    kw.calc_widefield_act_exp(wsite, 100)
    kw.wid_adata_check_exp(wsite, 100)
    cr = load_mat(p100).check_raw
    assert cr.passed == 1 and cr.img_similarity == 1 and cr.act_similarity > 0.9999
    p200 = kw.register_wid_exp(wsite, 200, missing="skip")
    update_mat(p200, {"ROIs": _as_cell(_rois())})
    kw.calc_widefield_act_exp(wsite, 200, missing="skip")
    with pytest.raises(FileNotFoundError):
        kw.wid_adata_check_exp(wsite, 200)
    # image_similarity needs frames of at least 100 x 100 px: check what the shell passes
    # (stored first frame, 3x3 tform read back, the site's first frame) and give the value.
    seen = {}

    def spy(rois, wid, **kw_args):
        seen.update(kw_args)
        return wid_adata_check(rois, wid, **{**kw_args, "img_similarity": 0.9})

    monkeypatch.setattr(kw, "wid_adata_check", spy)
    kw.wid_adata_check_exp(wsite, 200, missing="skip")
    ad200, ad100 = load_mat(p200), load_mat(p100)
    np.testing.assert_array_equal(seen["first_frame"], ad200.first_frame)
    np.testing.assert_array_equal(seen["tform"], ad200.tform)
    np.testing.assert_array_equal(seen["site_first_frame"], ad100.first_frame)
    assert seen["is_site"] is False
    cr = load_mat(p200).check_raw
    assert cr.act_similarity > 0.9999 and cr.img_similarity == 0.9 and cr.passed == 1


def test_figures_of_a_widefield_check(wsite, monkeypatch):
    from calliopy.app import inspect_adata

    seen = []
    monkeypatch.setattr("calliopy.viewers.wid_alignment_figures", lambda path, origin, **kw_args: seen.append((path, origin, kw_args)))
    p100, p200 = kw.register_wid_exp(wsite, 100), kw.register_wid_exp(wsite, 200, missing="skip")
    inspect_adata(wsite, 100)
    inspect_adata(wsite, 200)
    assert [s[:2] for s in seen] == [(p100, None), (p200, p100)]
    assert [(s[2]["exp_id"], s[2]["site_id"]) for s in seen] == [(100, 100), (200, 100)]
    np.testing.assert_array_equal(seen[1][2]["tforms"]["tform"], load_mat(p200).tform)


def test_adata_check_partial_stacks_cut_stored_activity(wsite):
    p = kw.register_wid_exp(wsite, 100)
    update_mat(p, {"ROIs": _as_cell(_rois())})
    kw.calc_widefield_act_exp(wsite, 100)
    with raw_data_open():
        os.remove(wsite.raw_data_dir / "usera" / "AA_1" / "S1-T101.wid")
    kw.wid_adata_check_exp(wsite, 100, missing="skip")       # first 110 frames
    assert load_mat(p).check_raw.act_similarity > 0.9999
    assert kw._stack_frames(str(wsite.raw_data_dir / "usera" / "AA_1" / "S1-T100.wid")) == 110


def test_adata_check_rejects_non_leading_stacks(wsite):
    kw.register_wid_exp(wsite, 100)
    with pytest.warns(UserWarning):
        p = kw.register_wid_exp(wsite, 500, missing="skip")
    update_mat(p, {"ROIs": _as_cell(_rois())})
    kw.calc_widefield_act_exp(wsite, 500, missing="skip")
    with pytest.raises(FileNotFoundError, match="first stacks"):
        kw.wid_adata_check_exp(wsite, 500, missing="skip")


def test_adata_check_old_type_and_no_rois(wsite):
    p = kw.register_wid_exp(wsite, 100)
    with pytest.raises(LookupError, match="ROIs"):
        kw.wid_adata_check_exp(wsite, 100)
    update_mat(p, {"ROIs": _rois()})                         # struct array, not a cell
    with pytest.raises(LookupError, match="old data type"):
        kw.wid_adata_check_exp(wsite, 100)


# ======================================================================================
# helpers and regression tests of the widefield savers
# ======================================================================================


def test_read_adata_tform_numeric_and_empty(tmp_path):
    from calliopy.io import save_mat

    a = np.array([[1.0, -0.1, 2.0], [0.1, 1.0, -3.0], [0, 0, 1]])
    save_mat(tmp_path / "t.mat", {"tform": a, "tform_ch525": np.zeros((0, 0)), "x": np.ones(2)})
    np.testing.assert_array_equal(kw.read_adata_tform(tmp_path / "t.mat"), a)
    assert kw.read_adata_tform(tmp_path / "t.mat", "tform_ch525").shape == (0, 0)
    with pytest.raises(KeyError):
        kw.read_adata_tform(tmp_path / "t.mat", "tform_ch610")
    with pytest.raises(ValueError):
        kw.read_adata_tform(tmp_path / "t.mat", "x")


def test_transform_from_simtform2d_properties():
    a = kw._transform_from_properties(
        "simtform2d", {"any": {"Scale": 2.0, "RotationAngle": 90.0, "Translation": [3.0, 4.0]}})
    np.testing.assert_allclose(a, [[0, -2, 3], [2, 0, 4], [0, 0, 1]], atol=1e-15)
    t = np.array([[1.0, 0.2, 0], [-0.2, 1.0, 0], [5, 6, 1]])
    np.testing.assert_array_equal(kw._transform_from_properties("affine2d", {"T": t}), t.T)


def test_save_register_wid_results_writes_datetimes_as_microseconds(tmp_path):
    """Regression: save_mat cannot write datetime; meta_info timestamps used to crash."""
    meta = np.empty((1, 2), dtype=object)
    for k in range(2):
        meta[0, k] = MatStruct(framenumber=k + 1, timestamp=dt.datetime(2024, 1, 2, 3, 4, 5, k),
                               file_id=1)
    res = MatStruct(meta_info=meta, first_frame=np.ones((3, 4), np.uint16), tform=np.zeros((0, 0)))
    p = save_register_wid_results(tmp_path / "a" / "Adata-S1-T1.mat", res)
    got = np.asarray(load_mat(p).meta_info)
    stamp = dt.datetime(2024, 1, 2, 3, 4, 5, 1)
    assert got[0, 1].timestamp == _epoch_microseconds(stamp) == 1704164645000001.0
    assert got[0, 1].timestamp - got[0, 0].timestamp == 1.0  # one microsecond apart, kept exactly
    assert _epoch_microseconds(dt.datetime(1970, 1, 1)) == 0.0
    assert _epoch_microseconds(dt.datetime(2000, 1, 1, 12)) == 946728000e6
    # exact for every microsecond: the count stays below 2**53 and converts back unchanged
    for us in (0, 1, 499999, 999999):
        late = dt.datetime(2199, 12, 31, 23, 59, 59, us)
        x = _epoch_microseconds(late)
        assert x < 2**53 and dt.datetime(1970, 1, 1) + dt.timedelta(microseconds=int(x)) == late


def test_save_wid_adata_check_results_accepts_core_output(tmp_path):
    """Regression: wid_adata_check returns check_raw itself; the saver required a wrapper."""
    from calliopy.io import save_mat

    p = tmp_path / "a.mat"
    save_mat(p, {"x": np.ones(1)})
    check = MatStruct(passed=1.0, img_similarity=1.0, act_similarity=0.99999)
    save_wid_adata_check_results(p, check)
    assert load_mat(p).check_raw.act_similarity == 0.99999
    with pytest.raises(ValueError):
        save_wid_adata_check_results(p, MatStruct(passed=1.0))


def test_mcos_decoder_on_synthetic_subsystem(tmp_path):
    """A hand-made MCOS layout (as MATLAB writes simtform2d) is decoded."""
    names = ["any", "simtform2d"]
    blob = bytearray()
    blob += struct.pack("<II", 4, len(names))
    strings = b"".join(n.encode() + b"\0" for n in names)
    head = 40 + len(strings)
    head += (-head) % 8
    classes = struct.pack("<8I", 0, 0, 0, 0, 0, 2, 0, 0)
    type1 = struct.pack("<II", 0, 0) + struct.pack("<4I", 1, 1, 1, 0)  # 1 prop: any -> cell 3
    objs = struct.pack("<12I", 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1)
    o1 = head
    o2 = o1 + len(classes)
    o3 = o2 + len(type1)
    o4 = o3 + len(objs)
    o5 = o4 + 8
    blob += struct.pack("<8I", o1, o2, o3, o4, o5, o5, o5, o5)
    blob += strings + b"\0" * (head - 40 - len(strings))
    blob += classes + type1 + objs + b"\0" * 8
    p = tmp_path / "o.mat"
    with h5py.File(p, "w") as h5:
        refs = h5.create_group("#refs#")
        meta = refs.create_dataset("a", data=np.frombuffer(bytes(blob), np.uint8).reshape(1, -1))
        empty = refs.create_dataset("b", data=np.zeros(2, np.uint64))
        st = refs.create_group("c")
        st.create_dataset("Scale", data=np.array([[1.5]]))
        st.create_dataset("RotationAngle", data=np.array([[30.0]]))
        st.create_dataset("Translation", data=np.array([[2.0, -1.0]]))
        sub = h5.create_group("#subsystem#")
        mcos = sub.create_dataset("MCOS", (1, 3), dtype=h5py.ref_dtype)
        mcos[0, 0], mcos[0, 1], mcos[0, 2] = meta.ref, empty.ref, st.ref
        d = h5.create_dataset("tform", data=np.array([[0xDD000000, 2, 1, 1, 1, 1]], np.uint32))
        d.attrs["MATLAB_class"] = np.bytes_(b"simtform2d")
        d.attrs["MATLAB_object_decode"] = np.int32(3)
    with open(p, "r+b") as fh:  # mark as v7.3 for the reader's header check
        data = fh.read()
    a = kw.read_adata_tform(p) if b"MATLAB 7.3" in data[:128] else None
    if a is None:  # h5py writes no MATLAB header; decode through the class directly
        with h5py.File(p, "r") as h5:
            mc = kw._Mcos(h5)
            _, ids = mc.object_ids(h5["tform"][()])
            a = kw._transform_from_properties("simtform2d", mc.properties(ids[0]))
    c, s = 1.5 * np.cos(np.pi / 6), 1.5 * np.sin(np.pi / 6)
    np.testing.assert_allclose(a, [[c, -s, 2.0], [s, c, -1.0], [0, 0, 1]], rtol=1e-15)


# ======================================================================================
# against MATLAB adata (pipeline fixture)
# ======================================================================================

N_FIRST = 200  # frames copied for the default (fast) data-backed tests


def _ref_vars(pipeline, exp_id, names):
    path = pipeline.ref.adata_path(exp_id)
    with h5py.File(path, "r") as h5:
        names = [n for n in names if n in h5]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return path, load_mat(path, variables=names)


def _raw_folder(pipeline, exp_id) -> Path:
    return pipeline.raw_data_dir / pipeline.ref.adata_path(exp_id).parent.relative_to(
        pipeline.adata_ref_dir)


def _first_frames_copy(src: Path, dst: Path, n: int | None) -> Path:
    """The first ``n`` frames of a .wid file (whole file when ``n`` is None)."""
    if n is None:
        return src
    with open(src, "rb") as fh:
        h, w = struct.unpack("<HH", fh.read(4))
        fh.seek(0)
        dst.write_bytes(fh.read(n * (4 + 2 * h * w)))
    return dst


def _activity_rows(rois, field):
    items = kw._roi_items(rois)
    return [np.asarray(s.get(field, np.zeros((0, 0)))) for s in items]


def _assert_activity_identical(res_rois, ref_rois, field, rows):
    a, b = _activity_rows(res_rois, field), _activity_rows(ref_rois, field)
    assert len(a) == len(b)
    for x, y in zip(a, b):
        if x.size == 0 or y.size == 0:
            assert x.size == y.size == 0
            continue
        assert x.dtype == y.dtype
        np.testing.assert_array_equal(x.reshape(-1), y.reshape(-1)[rows])


def _control_file_ids(path) -> np.ndarray:
    with h5py.File(path, "r") as h5:
        refs = h5["meta_info"]["file_id"][()].ravel()
        return np.array([float(np.asarray(h5[r][()]).ravel()[0]) for r in refs])


def _control_meta(path, n):
    """framenumber, file_id and timestamp (ms since 1970) of the first n control frames."""
    out = {}
    with h5py.File(path, "r") as h5:
        mc = kw._Mcos(h5)
        g = h5["meta_info"]
        for fld in ("framenumber", "file_id"):
            out[fld] = np.array([float(np.asarray(h5[r][()]).ravel()[0])
                                 for r in g[fld][()].ravel()[:n]])
        ts = []
        for r in g["timestamp"][()].ravel()[:n]:
            _, ids = mc.object_ids(h5[r][()])
            d = np.asarray(mc.properties(ids[0])["data"]).ravel()[0]
            ts.append(float(np.real(d)) + float(np.imag(d)))
        out["timestamp"] = np.array(ts)
    return out


def _mem_ms(stamp: dt.datetime) -> float:
    return (stamp - dt.datetime(1970, 1, 1)) / dt.timedelta(microseconds=1) / 1e3


def test_data_tform_decoding_reproduces_matlab_similarity(pipeline):
    """MATLAB's simtform2d, decoded, gives MATLAB's stored similarity through the port.

    The agreement is 1.3e-8 relative, not 1e-12: the port's imwarp (warp_image) and
    MATLAB's differ in the last bits of interpolated uint16 values (cause not isolated).
    """
    pipeline.need(258616, ".wid")
    _, ad = _ref_vars(pipeline, 258616, ["first_frame", "registration_parameters"])
    _, site_ad = _ref_vars(pipeline, 258604, ["first_frame"])
    a = kw.read_adata_tform(pipeline.ref.adata_path(258616))
    assert a[0, 0] == a[1, 1] and a[0, 1] == -a[1, 0]
    sim = registration_similarity(ad["first_frame"], site_ad["first_frame"], a, 0.1)
    np.testing.assert_allclose(sim, float(ad["registration_parameters"]["similarity"]), rtol=2e-8)
    assert kw.read_adata_tform(pipeline.ref.adata_path(258604)).shape == (0, 0)


def test_data_258616_register(pipeline, tmp_path):
    """first_frame and meta_info identical; tform differs by design (imregtform port)."""
    pipeline.need(258616, ".wid")
    site = pipeline.site(tmp_path)
    path = kw.register_wid_exp(site, 258616, missing="skip", site_adata_dir=pipeline.adata_ref_dir)
    gc.collect()
    ad = load_any_mat(path)
    ref_path, ref = _ref_vars(pipeline, 258616, ["first_frame"])
    assert all(d.kind == "identical" for d in compare(ad["first_frame"], ref["first_frame"]))
    rp = ad["registration_parameters"]
    assert rp["status"] == "SUCCESS" and rp["similarity"] > 0.98
    # design decision: the similarity registration is a numpy/scipy re-implementation.
    # Measured: largest point displacement against MATLAB's tform 1.59 px over the frame.
    a_ml = kw.read_adata_tform(ref_path)
    h, w = ref["first_frame"].shape
    pts = np.array([[1, 1, 1], [w, 1, 1], [1, h, 1], [w, h, 1]], dtype=float).T
    disp = np.hypot(*((np.asarray(ad["tform"]) - a_ml) @ pts)[:2])
    assert disp.max() < 2.0
    n = 300 if not pipeline.full else None
    meta = np.asarray(ad["meta_info"]).ravel()[:n]
    cm = _control_meta(ref_path, len(meta))
    np.testing.assert_array_equal([m["framenumber"] for m in meta], cm["framenumber"])
    np.testing.assert_array_equal([m["file_id"] for m in meta], cm["file_id"])
    # saved as whole microseconds since 1970: exactly MATLAB's timestamps (control values in ms)
    us = np.array([m["timestamp"] for m in meta])
    np.testing.assert_array_equal(us, np.round(np.asarray(cm["timestamp"], dtype=np.float64) * 1000.0))
    # in memory (before saving) the timestamps are MATLAB's exactly
    raw = _raw_folder(pipeline, 258616) / "S1-T258616.wid"
    mem = load_wid_data(raw, "meta").wid_meta_info.ravel()[: len(meta)]
    np.testing.assert_array_equal([_mem_ms(m["timestamp"]) for m in mem], cm["timestamp"])


def test_data_258616_activity_from_control_rois(pipeline, tmp_path):
    pipeline.need(258616, ".wid")
    _, ref = _ref_vars(pipeline, 258616, ["ROIs", "first_frame", "registration_parameters"])
    n = None if pipeline.full else N_FIRST
    wid = _first_frames_copy(_raw_folder(pipeline, 258616) / "S1-T258616.wid",
                             tmp_path / "S1-T258616.wid", n)
    res = calc_widefield_act(kw._strip_activity(ref["ROIs"]), ref["first_frame"].shape,
                             wid_fnames=[wid], registration_parameters=ref["registration_parameters"])
    gc.collect()
    rows = slice(0, kw._stack_frames(str(wid)))
    _assert_activity_identical(res["ROIs"], ref["ROIs"], "activity", rows)


def test_data_258616_check_from_control(pipeline, tmp_path):
    """check_raw from MATLAB's ROIs/activity/tform: act_similarity as MATLAB; the image
    similarity differs by design (no one-pixel offset: 1.0 here, 0.98586 in MATLAB)."""
    pipeline.need(258616, ".wid")
    _, ref = _ref_vars(pipeline, 258616, ["ROIs", "first_frame", "check_raw"])
    _, site_ad = _ref_vars(pipeline, 258604, ["first_frame"])
    n = None if pipeline.full else N_FIRST
    wid = _first_frames_copy(_raw_folder(pipeline, 258616) / "S1-T258616.wid",
                             tmp_path / "S1-T258616.wid", n)
    rois = kw._truncate_activity(ref["ROIs"], kw._stack_frames(str(wid)), ["activity"])
    res = wid_adata_check(rois, [wid], first_frame=ref["first_frame"],
                          tform=kw.read_adata_tform(pipeline.ref.adata_path(258616)),
                          site_first_frame=site_ad["first_frame"])
    gc.collect()
    assert res["passed"] == ref["check_raw"]["passed"] == 1
    assert res["act_similarity"] > 0.9999999
    assert res["img_similarity"] > 0.85


def test_data_258616_chain(pipeline, tmp_path):
    """register -> ROIs (control) -> calc -> check by ExpID on a copy of the first frames."""
    pipeline.need(258616, ".wid")
    src = _raw_folder(pipeline, 258616)
    rel = src.relative_to(pipeline.raw_data_dir)
    raw = tmp_path / "raw" / rel
    raw.mkdir(parents=True)
    n = None if pipeline.full else N_FIRST
    if n is None:
        shutil.copyfile(src / "S1-T258616.wid", raw / "S1-T258616.wid")
    else:
        _first_frames_copy(src / "S1-T258616.wid", raw / "S1-T258616.wid", n)
    for ext in (".wii", ".lvd"):
        shutil.copyfile(src / f"S1-T258616{ext}", raw / f"S1-T258616{ext}")
    site = Site(tmp_path / "raw", tmp_path / "adata", pipeline.explog, _exp_log=pipeline.ref.exp_log())
    path = kw.register_wid_exp(site, 258616, missing="skip", site_adata_dir=pipeline.adata_ref_dir)
    _, ref = _ref_vars(pipeline, 258616, ["ROIs", "first_frame"])
    update_mat(path, {"ROIs": _as_cell(kw._strip_activity(ref["ROIs"]))})
    kw.calc_widefield_act_exp(site, 258616, missing="skip")
    got = load_mat(path, variables=["ROIs", "registration_parameters"])
    _assert_activity_identical(got["ROIs"], ref["ROIs"], "activity",
                               slice(0, kw._stack_frames(str(raw / "S1-T258616.wid"))))
    assert got["registration_parameters"]["activity_calculated"] == 1
    kw.wid_adata_check_exp(site, 258616, missing="skip", site_adata_dir=pipeline.adata_ref_dir)
    cr = load_mat(path, variables="check_raw").check_raw
    assert cr.passed == 1 and cr.act_similarity > 0.9999999
    gc.collect()


def test_data_248150_trace(pipeline, tmp_path):
    pipeline.need(248150, ".roi", ".wii")
    ref_path, ref = _ref_vars(pipeline, 248150, ["ROIs", "first_frame", "registration_parameters"])
    roi = _raw_folder(pipeline, 248150) / "S1-T248150.roi"
    info = pipeline.ref.exp_info(248150)
    res = calc_widefield_act(kw._strip_activity(ref["ROIs"]), ref["first_frame"].shape,
                             roi_fnames=[roi], wid_fnames=list(info["wid_fnames"]),
                             registration_parameters=ref["registration_parameters"])
    n_frames = np.asarray(res["meta_info"]).size
    _assert_activity_identical(res["ROIs"], ref["ROIs"], "activity", slice(0, n_frames))
    assert dict(res["registration_parameters"]) == dict(ref["registration_parameters"])
    n = None if pipeline.full else 500
    meta = np.asarray(res["meta_info"]).ravel()[:n]
    cm = _control_meta(ref_path, len(meta))
    np.testing.assert_array_equal([m["framenumber"] for m in meta], cm["framenumber"])
    np.testing.assert_array_equal([_mem_ms(m["timestamp"]) for m in meta], cm["timestamp"])


@pytest.mark.xfail(strict=True, reason="the control first_frame of this trace-imaging experiment "
                   "was not made by register_wid (MATLAB's trace branch fails on "
                   "meta_info(1).img_mean); it differs from every image in the .wii file")
def test_data_248150_first_frame(pipeline, tmp_path):
    pipeline.need(248150, ".roi", ".wii")
    path = kw.register_wid_exp(pipeline.site(tmp_path), 248150, missing="skip")
    _, ref = _ref_vars(pipeline, 248150, ["first_frame"])
    assert all(d.kind == "identical" for d in compare(load_any_mat(path)["first_frame"],
                                                      ref["first_frame"]))


def test_data_290505_origin(pipeline, tmp_path):
    pipeline.need(290505, ".wid")
    _, ref = _ref_vars(pipeline, 290505, ["ROIs", "first_frame", "tform", "registration_parameters"])
    raw = _raw_folder(pipeline, 290505) / "S1-T290505.wid"
    ff = np.array(load_wid_data(raw, "100th").wid_data[:, :, 0])
    np.testing.assert_array_equal(ff, ref["first_frame"])
    assert np.asarray(ref["tform"]).size == 0
    assert ref["registration_parameters"]["status"] == "ORIGIN"
    wid = _first_frames_copy(raw, tmp_path / "S1-T290505.wid", None if pipeline.full else N_FIRST)
    res = calc_widefield_act(kw._strip_activity(ref["ROIs"]), ref["first_frame"].shape,
                             wid_fnames=[wid], registration_parameters=ref["registration_parameters"])
    gc.collect()
    _assert_activity_identical(res["ROIs"], ref["ROIs"], "activity",
                               slice(0, kw._stack_frames(str(wid))))
    assert dict(res["registration_parameters"]) == dict(ref["registration_parameters"])


def test_data_290466_two_channels(pipeline, tmp_path):
    pipeline.need(290466, "_ch525.wid", "_ch610.wid")
    _, ref = _ref_vars(pipeline, 290466, ["ROIs", "first_frame_ch525", "first_frame_ch610",
                                          "registration_parameters"])
    folder = _raw_folder(pipeline, 290466)
    wids = {}
    for ch in ("ch525", "ch610"):
        raw = folder / f"S1-T290466_{ch}.wid"
        ff = np.array(load_wid_data(raw, "100th").wid_data[:, :, 0])
        np.testing.assert_array_equal(ff, ref[f"first_frame_{ch}"])
        wids[ch] = _first_frames_copy(raw, tmp_path / raw.name, None if pipeline.full else N_FIRST)
    res = calc_widefield_act(kw._strip_activity(ref["ROIs"]), ref["first_frame_ch525"].shape,
                             wid_fnames_ch525=[wids["ch525"]], wid_fnames_ch610=[wids["ch610"]],
                             frame_size_ch610=ref["first_frame_ch610"].shape)
    gc.collect()
    rows = slice(0, kw._stack_frames(str(wids["ch525"])))
    for field in ("activity_ch525", "activity_ch610"):
        _assert_activity_identical(res["ROIs"], ref["ROIs"], field, rows)
    assert dict(res["registration_parameters"]) == dict(ref["registration_parameters"])


def test_data_290600_renamed_last_stack(pipeline, tmp_path):
    """Only the 4th stack is present, renamed by the deletion marker: the ExpID shells find
    no raw data; the activity of its frames is compared by explicit path."""
    ref_path = pipeline.ref.adata_path(290600)
    raw = _raw_folder(pipeline, 290600) / "S1-T290603.wid-DELETE"
    if not ref_path.is_file() or not raw.is_file():
        pytest.skip("no 290600 data")
    with pytest.raises(FileNotFoundError):
        kw.register_wid_exp(pipeline.site(tmp_path), 290600, missing="skip")
    _, ref = _ref_vars(pipeline, 290600, ["ROIs", "first_frame", "registration_parameters"])
    rows = np.flatnonzero(_control_file_ids(ref_path) == 4)
    wid = _first_frames_copy(raw, tmp_path / "S1-T290603.wid", None if pipeline.full else N_FIRST)
    res = calc_widefield_act(kw._strip_activity(ref["ROIs"]), ref["first_frame"].shape,
                             wid_fnames=[wid], registration_parameters=ref["registration_parameters"])
    gc.collect()
    _assert_activity_identical(res["ROIs"], ref["ROIs"], "activity",
                               rows[: kw._stack_frames(str(wid))])
