"""calliopy.app.fix_registration: the fixes of MATLAB, from the raw files to the adata file."""

from pathlib import Path

import numpy as np
import pytest
from test_app_twophoton import NF, NL, H, W, _cells, _frames, _raw, _rois, _write_bin, site  # noqa: F401  (fixture)
from unprotected import raw_data_open

from calliopy.app import (
    ProjectDefaults,
    Site,
    calc_act,
    fix_registration,
    register_exp,
)
from calliopy.app._twophoton import find_shift_outliers_exp, has_roi_activity
from calliopy.io import history_line, load_bin, load_mat, read_history, update_mat
from calliopy.twophoton import (
    correct_dxdy,
    register_exp_avgplanes,
    register_exp_downsample,
    register_exp_fixoutliers,
)

FIELDS = ("dx", "dy", "act_map", "template")


def raw(site, *stacks):  # noqa: F811
    b = load_bin(_raw(site, *stacks), NL)
    return [np.array(d) for d in b.data], np.asarray(b.nbr_frames)


@pytest.fixture
def registered(site):  # noqa: F811
    """ExpID 10 registered, with ROIs and their activity; layer 2 has a jump of 30 pixels in frames 51 and 52."""
    register_exp(site, 10)
    path = site.adata_path(10)
    ad = load_mat(path)
    dx = [np.array(v) for v in _cells(ad["dx"])]
    dx[1][:, 0] = np.arange(NF) % 2
    dx[1][50:52] = 30
    update_mat(path, {"dx": _cell(dx), "ROIs": _rois()})
    calc_act(site, 10)
    return site


def _cell(values):
    out = np.empty((1, len(values)), dtype=object)
    for k, v in enumerate(values):
        out[0, k] = v
    return out


def same(path, expected, names=FIELDS):
    ad = load_mat(path)
    for name in names:
        for k, (got, want) in enumerate(zip(_cells(ad[name]), expected[name], strict=True)):
            np.testing.assert_array_equal(got, want, err_msg=f"{name}, layer {k + 1}")


def log_of(path):
    return [history_line(e) for e in read_history(path)]


def test_average_z_planes(registered):
    data, nbr = raw(registered, 10, 11)
    result, = fix_registration(registered, 10, "2p - Average z-planes")
    assert result.steps == ("2p - Average z-planes",) and result.error is None
    same(result.adata_path, register_exp_avgplanes(data, nbr_frames=nbr))
    assert "average layers (method: 2p - Average z-planes, frames_averaged: 1, template_frames: 11:30)" in log_of(result.adata_path)[-1]
    assert has_roi_activity(result.adata_path)  # the ROIs stay, as in MATLAB


def test_downsample_makes_a_missing_adata_file(site):  # noqa: F811
    data, nbr = raw(site, 20)
    result, = fix_registration(site, 20, "2p - Downsample in time", fta=5)
    same(result.adata_path, register_exp_downsample(data, fta=5, nbr_frames=nbr))
    ad = load_mat(result.adata_path)
    assert ad["mouse_id"] == "AA_1" and np.ravel(ad["nbr_frames"]).tolist() == np.ravel(nbr).tolist()
    assert not has_roi_activity(result.adata_path)


def test_fix_outliers(registered):
    path = registered.adata_path(10)
    found = find_shift_outliers_exp(registered, 10)
    assert found.layers == [1]
    kept, = fix_registration(registered, 10, "2p - Fix outliers", layers={10: [0]})
    assert kept.steps == () and kept.adata_path == path and kept.error is None  # layer 1 has none: nothing written
    data, _ = raw(registered, 10, 11)
    result, = fix_registration(registered, [10], "2p - Fix outliers")
    assert result.steps
    same(path, register_exp_fixoutliers(found.dx, found.dy, data=data))
    assert np.abs(_cells(load_mat(path)["dx"])[1]).max() < 10
    assert find_shift_outliers_exp(registered, 10).layers == []
    assert fix_registration(registered, 10, "2p - Fix outliers")[0].steps == ()


def test_replace_layers(registered):
    path = registered.adata_path(10)
    before, (data, nbr) = load_mat(path), raw(registered, 10, 11)
    fix_registration(registered, 10, "2p - Replace layers", z_plane=0, z_to_correct=[1])
    expected = correct_dxdy(_cells(before["dx"]), _cells(before["dy"]), z_plane=0, z_to_correct=[1], data=data, nbr_frames=nbr)
    after = load_mat(path)
    for name in FIELDS:
        np.testing.assert_array_equal(_cells(after[name])[1], expected[name][1])
        np.testing.assert_array_equal(_cells(after[name])[0], _cells(before[name])[0])
    assert "shifts of another layer (method: 2p - Replace layers, from_layer: 1, layers: [2])" in log_of(path)[-1]
    for wrong in ({"z_plane": 0, "z_to_correct": [0]}, {"z_plane": 2, "z_to_correct": [0]}, {"z_plane": 0, "z_to_correct": []}):
        with pytest.raises(ValueError, match="from 1 to 2"):
            fix_registration(registered, 10, "2p - Replace layers", **wrong)


def test_second_channel(site):  # noqa: F811
    """The template of the second channel has one plane per file, also if only some layers are replaced."""
    rng = np.random.default_rng(3)
    with raw_data_open():
        for name in _raw(site, 10, 11):
            _write_bin(name.replace("ch525", "ch610"), _frames(rng, NF, np.zeros((NF, 2), dtype=int)))
    two = Site(site.raw_data_dir, site.adata_dir, site.explog,
               project_defaults={"PRA": ProjectDefaults("ch525", ("ch610",))})
    register_exp(two, 10)
    path = two.adata_path(10)
    for method, options in (("2p - Average z-planes", {}), ("2p - Replace layers", {"z_plane": 0, "z_to_correct": [1]})):
        fix_registration(two, 10, method, **options)
        ad = load_mat(path)
        assert [t.shape for t in _cells(ad["template_sec"])] == [(H, W, 2)] * NL
        for t in _cells(ad["template_sec"]):
            assert np.isfinite(t).all()
    # both layers have the same shifts: replacing changes nothing
    planes = _cells(ad["template_sec"])[1]
    fix_registration(two, 10, "2p - Average z-planes")
    np.testing.assert_allclose(planes, _cells(load_mat(path)["template_sec"])[1])


def test_what_cannot_be_fixed(registered):
    with pytest.raises(ValueError, match="unknown Fix reg method"):
        fix_registration(registered, 10, "Wid - Manual")
    with pytest.raises(FileNotFoundError, match="register the data first"):
        fix_registration(registered, 20, "2p - Fix outliers")
    with pytest.raises(ValueError, match="whole number"):
        fix_registration(registered, 10, "2p - Downsample in time", fta=0)
    path = registered.adata_path(10)
    before = path.read_bytes()
    with raw_data_open():
        file = Path(_raw(registered, 11)[0])
        file.write_bytes(file.read_bytes()[: 4 + 2 * H * W * (NF - 10)])  # ten frames fewer than were registered
    with pytest.raises(ValueError, match="register the data again"):
        fix_registration(registered, 10, "2p - Fix outliers")
    result, = fix_registration(registered, 10, "2p - Replace layers", stop_on_error=False, z_plane=0, z_to_correct=[1])
    assert isinstance(result.error, ValueError) and result.steps == ()
    assert path.read_bytes() == before
    update_mat(path, {"mean_data": np.zeros((3, 3))})
    with pytest.raises(ValueError, match="z stack"):
        fix_registration(registered, 10, "2p - Average z-planes")


def test_boundary_uses_twenty_percent_and_only_failed_ones(site, monkeypatch):  # noqa: F811
    from calliopy.app import _widefield

    calls = []
    monkeypatch.setattr(_widefield, "register_wid_exp", lambda s, e, **k: calls.append((e, k)) or s.adata_path(e))
    result, = fix_registration(site, 10, "Wid - Boundary20")
    assert calls == [(10, {"frac_boundary": 0.2, "overwrite_flag": 2})] and result.steps == ()
