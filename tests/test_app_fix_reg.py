"""calliopy.app: "Fix registration" from the raw files to the adata file, and its questions in the window."""

from pathlib import Path

import numpy as np
import pytest
from qt_helpers import FakeDialogs, errors, info_text, process
from test_app_twophoton import NF, NL, H, W, _cells, _frames, _raw, _rois, _write_bin, site  # noqa: F401  (fixture)
from test_app_window import choose, state
from unprotected import raw_data_open

from calliopy.app import (
    CalliopySession,
    ProjectDefaults,
    Site,
    calc_act,
    fix_registration,
    register_exp,
    run,
)
from calliopy.app._twophoton import find_shift_outliers_exp, has_roi_activity
from calliopy.io import MatStruct, load_bin, load_mat, update_mat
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
    return [str(v) for v in _cells(load_mat(path)["registration_log"])]


def test_average_z_planes(registered):
    data, nbr = raw(registered, 10, 11)
    result, = fix_registration(registered, 10, "2p - Average z-planes")
    assert result.steps == ("2p - Average z-planes",) and result.error is None
    same(result.adata_path, register_exp_avgplanes(data, nbr_frames=nbr))
    assert "register_exp_avgplanes - template_frames: 11:30 fta: 1 EOL" in log_of(result.adata_path)[-1]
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
    same(path, register_exp_fixoutliers(found.dx, found.dy, data=data), ("dx", "dy", "act_map"))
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
    assert "correct_dxdy - z_plane, 1, 2, : EOL" in log_of(path)[-1]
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


# ---------------------------------------------------------------- window
@pytest.fixture
def window(registered):
    wins = []

    def make(method, q=None, s=None):
        win = run(registered, block=False, dialogs=FakeDialogs(q, s), threaded=False)
        wins.append(win)
        choose(win, exp=10)
        win.fix_method_box.set_text(method)
        assert state(win, "fix_reg") == "normal"
        return win

    yield make
    for w in wins:
        w.close()


def test_window_fixes_outliers_and_calculates_the_activity_again(window, registered):
    path = registered.adata_path(10)
    update_mat(path, {"projections": MatStruct(old=1.0)})
    old = np.array(_cells(_cells(load_mat(path)["ROIs"])[1])[0]["activity"])
    win = window("2p - Fix outliers", {"Fix outliers": "Cancel"})
    before = path.read_bytes()
    win.on_fix_reg()
    assert path.read_bytes() == before  # cancelled
    win.dialogs.q["Fix outliers"] = "Yes"
    win.on_fix_reg()
    process()
    assert errors(win) == [] and win.figures[-1].windowTitle() == "Fix reg - exp 10"
    new = np.array(_cells(_cells(load_mat(path)["ROIs"])[1])[0]["activity"])
    assert new.shape == old.shape and not np.array_equal(new[50:52], old[50:52])
    assert "old" not in load_mat(path)["projections"]  # new ones too
    win.on_fix_reg()  # once more: nothing is left
    assert "exp 10: no shifts to correct" in info_text(win)


def test_window_downsample_keeps_the_activity(window, registered):
    win = window("2p - Downsample in time", {"Calculate activity again": "Keep the old one"}, {"Downsample in time": "x"})
    win.on_fix_reg()
    assert "1 or more" in errors(win)[0]
    win.dialogs.s["Downsample in time"] = "4"
    win.on_fix_reg()
    assert "fta: 4" in log_of(registered.adata_path(10))[-1]
    assert "still that of the old registration: exp 10" in info_text(win)


def test_window_replace_layers(window, registered):
    win = window("2p - Replace layers", {"Calculate activity again": "Keep the old one"})
    win.dialogs.listdlg = lambda title, prompt, items: items.index("Layer 1")
    asked = []
    win.ask = lambda w, title, text, lists: asked.append(lists[0].items) or ([["Layer 2"]], False, "")
    win.on_fix_reg()
    assert asked == [["Layer 2"]] and errors(win) == []
    dx = _cells(load_mat(registered.adata_path(10))["dx"])
    np.testing.assert_array_equal(dx[0], dx[1])


def test_window_boundary_asks_first(window, monkeypatch):
    calls = []
    monkeypatch.setattr(CalliopySession, "fix_registration", lambda self, ids, method, **k: calls.append((ids, method, k)) or [])
    win = window("Wid - Boundary20")
    win.on_fix_reg()
    assert calls == []
    win.dialogs.q["Boundary 20 %"] = "Register again"
    win.on_fix_reg()
    assert calls == [([10], "Wid - Boundary20", {})]
