"""calliopy.app two-photon shells (register_bin_exp, calc_act_exp, tpi_adata_check_exp).

Synthetic tests build tiny raw files (``.bin``, ``.ini``, ``.lvd``) and an ExpLog under
``tmp_path`` and always run. The data-backed tests at the end compare with the adata files
MATLAB wrote (``pipeline`` fixture, see ``conftest.py``); by default they use the first
4000 raw frames (1000 per layer) of experiment 261899, with ``CALLIOPY_PIPELINE_FULL=1``
every frame that is present.
"""

import contextlib
import logging
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest
from unprotected import raw_data_open

from calliopy._rates import adata_rates, aux_rates
from calliopy.app import Site
from calliopy.app._metafiles import NewMetafile
from calliopy.app._twophoton import (
    _checked_frame_count,
    _rotate_layers,
    calc_act_exp,
    register_bin_exp,
    tpi_adata_check_exp,
)
from calliopy.data import correct_line_shift
from calliopy.explog import exp_log_to_sqlite
from calliopy.io import MatStruct, load_bin, load_mat, read_ini, update_mat
from calliopy.twophoton import (
    calc_act,
    register_bin,
    register_bin_files,
    tpi_act_similarity,
    tpi_mean_roi_traces,
)
from calliopy.twophoton._registration import _ini_layer_settings
from calliopy.widefield._frames import shift_data

H, W, NL, NF = 40, 56, 2, 80  # frame size, piezo layers, frames per file

INI = """[main]
FPGA.framesperlayer = "2.000000E+2"
FPGA.framesperzstep = "0.000000E+0"
piezo.amplitude = "9.000000E+0"
piezo.nbrlayers = "2.000000E+0"
pmt.1.ON = "1"
pmt.1.hv = "0"
pmt.1.hv.set = "80"
"""


def _nullctx():
    return contextlib.nullcontext()


def _obj(values):
    out = np.empty(len(values), dtype=object)
    out[:] = values
    return out


def _write_bin(path: Path, frames: np.ndarray) -> None:
    """``frames``: ``(n, x_res, y_res)``, written as load_bin.m reads it."""
    _, x, y = frames.shape
    with open(path, "wb") as fh:
        fh.write(np.array([x, y], dtype="<i2").tobytes())
        fh.write(frames.astype("<i2").tobytes())


def _write_lvd(path: Path, n_frames: int, period: int = 40) -> None:
    """Two-channel ``.lvd`` whose channel 2 is a galvo saw-tooth of ``n_frames`` frames."""
    saw = np.tile(np.linspace(-1.0, 1.0, period), n_frames)
    data = np.vstack([np.zeros_like(saw), saw])
    with open(path, "wb") as fh:
        fh.write(struct.pack(">4d", 1000.0, 2.0, 0.0, 10.0))
        fh.write(data.T.astype(">f8").tobytes())


def _frames(rng, n: int, shifts: np.ndarray) -> np.ndarray:
    base = rng.normal(0, 1, (H + 16, W + 16))
    from scipy.ndimage import gaussian_filter

    base = 400 + 300 * gaussian_filter(base, 2) / gaussian_filter(base, 2).std()
    out = np.empty((n, H, W))
    for k in range(n):
        dr, dc = shifts[k]
        out[k] = np.roll(base, (dr, dc), axis=(0, 1))[8 : 8 + H, 8 : 8 + W] + rng.normal(0, 5, (H, W))
    return np.clip(np.round(out), -32768, 32767)


class _Logs(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())

    @property
    def text(self):
        return "\n".join(self.messages)

    def clear(self):
        self.messages = []


@pytest.fixture
def logs():
    """Messages of the shell module's logger (the logging plugin may be disabled)."""
    logger = logging.getLogger("calliopy.app._twophoton")
    handler, level = _Logs(), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    yield handler
    logger.removeHandler(handler)
    logger.setLevel(level)


@pytest.fixture
def site(tmp_path):
    """ExpID 10: stacks 10 and 11 (two layers, 80 frames each) of usera/AA_1; ExpID 20 its own site."""
    rng = np.random.default_rng(1)
    folder = tmp_path / "raw" / "usera" / "AA_1"
    folder.mkdir(parents=True)
    for stack in (10, 11, 20):
        shifts = rng.integers(-2, 3, size=(NF, 2))
        shifts[:30] = 0
        _write_bin(folder / f"S1-T{stack}_ch525.bin", _frames(rng, NF, shifts))
        (folder / f"S1-T{stack}_ch525.ini").write_text(INI)
        _write_lvd(folder / f"S1-T{stack}.lvd", NF)
    el = {
        "stackid": np.array([10, 11, 20]),
        "expid": np.array([10, 10, 20]),
        "comment": _obj(["a", "b", "c"]),
        "stackdate": _obj(["01.02.2020"] * 3),
        "datadeleted": np.zeros(3, dtype=int),
        "paradigm": _obj([""] * 3),
        "siteid": np.array([10, 10, 10]),
        "expgroupcode": _obj([""] * 3),
        "rawdatastatus": np.array([np.nan, np.nan, 1.0]),
        "animalid": _obj(["AA_1"] * 3),
        "project": _obj(["PRA"] * 3),
        "location": _obj(["V1"] * 3),
        "pi": _obj(["usera"] * 3),
        "strain": _obj(["wt"] * 3),
    }
    db = exp_log_to_sqlite(el, tmp_path / "explog.sqlite")
    return Site(tmp_path / "raw", tmp_path / "adata", db)


def _raw(site, *stacks):
    return [str(site.raw_data_dir / "usera" / "AA_1" / f"S1-T{s}_ch525.bin") for s in stacks]


def _rois(n_layers=NL):
    """Three ROIs per layer as RoiQuest stores them (1-based linear indices)."""
    out = np.empty((1, n_layers), dtype=object)
    for layer in range(n_layers):
        items = []
        for k in range(3):
            r = np.arange(10 + 5 * k, 14 + 5 * k)
            c = np.arange(20 + 3 * layer, 24 + 3 * layer)
            rr, cc = np.meshgrid(r, c, indexing="ij")
            idx = (np.ravel_multi_index((rr.ravel(), cc.ravel()), (H, W), order="F") + 1).astype(float)
            items.append(MatStruct(indices=idx.reshape(-1, 1), shift=np.zeros((1, 2)), type=1.0))
        arr = np.empty((1, 3), dtype=object)
        arr[0, :] = items
        out[0, layer] = arr
    return out


def _cells(v):
    return list(np.asarray(v, dtype=object).ravel(order="F"))


def _items(v):
    return [v] if isinstance(v, dict) else list(np.asarray(v, dtype=object).ravel(order="F"))


def _registered(site, exp_id, stacks, rows=None):
    """What load_exp.m gives: raw frames shifted with the adata's dx/dy, line shift corrected."""
    ad = load_mat(site.adata_path(exp_id))
    b = load_bin(_raw(site, *stacks), NL)
    out = []
    for k in range(NL):
        dx = np.ravel(_cells(ad["dx"])[k])
        dy = np.ravel(_cells(ad["dy"])[k])
        if rows is not None:
            dx, dy = dx[rows], dy[rows]
        d = shift_data(np.array(b.data[k]), dx, dy)
        out.append(correct_line_shift(d, d.astype(np.float64).mean(axis=2)).data)
    return out


# ----------------------------------------------------------------------------- ini reading
def test_ini_with_conflicting_tags_gives_layer_count(tmp_path):
    """Regression: read_ini alone rejects pmt.1.hv + pmt.1.hv.set."""
    ini = tmp_path / "S1-T1_ch525.ini"
    ini.write_text(INI)
    with pytest.raises(ValueError):
        read_ini(ini)
    assert _ini_layer_settings(ini) == (2, 0.0, 200)
    rng = np.random.default_rng(0)
    _write_bin(tmp_path / "S1-T1_ch525.bin", _frames(rng, NF, np.zeros((NF, 2), dtype=int)))
    res = register_bin_files(str(tmp_path / "S1-T1_ch525.bin"), ini_file=ini)
    assert len(res["dx"]) == 2 and res["dx"][0].shape == (NF // 2, 1)


def test_ini_layer_settings_fallbacks(tmp_path):
    ini = tmp_path / "a.ini"
    ini.write_text('[main]\npiezo.amplitude = "1"\n')
    assert _ini_layer_settings(ini) == (1, 0.0, 1)
    ini.write_text('[main]\npiezo.nbrlayers = "4"\nFPGA.framesperzstep = "3"\nFPGA.framesperlayer = "7"\n')
    assert _ini_layer_settings(ini) == (1, 3.0, 7)
    assert _ini_layer_settings(tmp_path / "absent.ini") == (1, 0.0, 1)


# ----------------------------------------------------------------------------- helpers
def test_checked_frame_count_rules():
    regular = np.arange(0.0, 100.0, 10.0)  # 10 frames
    assert _checked_frame_count(regular, 10, 2) == 10
    assert _checked_frame_count(regular, 8, 2) == 8  # too many aux frames: cut
    assert _checked_frame_count(regular[:7], 10, 2) == 6  # crashed stack: whole layer cycles
    irregular = np.r_[regular, 500.0]
    assert _checked_frame_count(irregular, 9, 2) == 9  # HD full crash hack
    with pytest.raises(RuntimeError):
        _checked_frame_count(np.array([0.0, 10.0, 20.0, 500.0]), 10, 2)


@pytest.mark.parametrize(("extra", "warned"), [(1, False), (6, False), (7, True)])
def test_a_few_extra_scanner_frames_are_usual(caplog, extra, warned):
    with caplog.at_level("INFO"):
        assert _checked_frame_count(np.arange(20 + extra) * 10.0, 20, 2) == 20
    assert ("too many" in caplog.text) == warned


def test_rotate_layers_only_for_the_hard_coded_stack():
    assert _rotate_layers([1, 2, 3, 4], ["x/S1-T231419_ch525.bin"]) == [2, 3, 4, 1]
    assert _rotate_layers([1, 2, 3, 4], ["x/S1-T23141_ch525.bin"]) == [1, 2, 3, 4]


# ----------------------------------------------------------------------------- register_bin_exp
def test_register_bin_exp_equals_core(site):
    path = register_bin_exp(site, 10)
    assert path == site.adata_path(10) and path.is_file()
    ad = load_mat(path)
    b = load_bin(_raw(site, 10, 11), NL)
    core = register_bin(b.data, b.nbr_frames)
    for k in range(NL):
        for name in ("dx", "dy", "template", "act_map"):
            np.testing.assert_array_equal(_cells(ad[name])[k], core[name][k])
    np.testing.assert_array_equal(ad["nbr_frames"], [[NF, NF]])
    info = site.exp_info(10)
    assert list(np.ravel(ad["fnames"])) == list(info.fnames)
    assert list(np.ravel(ad["aux_files"])) == list(info.aux_files)
    assert ad["mouse_id"] == "AA_1" and ad["userID"] == "usera"
    assert all(len(r) == 0 for r in _cells(ad["ROIs"]))
    assert np.size(ad["template_sec"]) == 0 and np.size(ad["act_map_sec"]) == 0
    np.testing.assert_array_equal(ad["aux_rate_hz"], [[1000, 1000]])
    np.testing.assert_allclose(ad["frame_rate_hz"], [[12.5, 12.5]])  # an image every 40 samples, two layers


def test_rates_of_new_adata(site):
    """The .ini file says the frame rate; without a header of the .lvd file the .ach file says the other one."""
    bins = [Path(f) for f in _raw(site, 10, 11)]
    with raw_data_open():
        bins[0].with_suffix(".ini").write_text(INI + "pyris.framerate_per_layer_hz = 15.5\n")
        lvd = bins[1].with_name("S1-T11.lvd")
        lvd.write_bytes(b"")
    images = [*bins, None]
    with pytest.warns(UserWarning, match="stack 2.*not saved") as caught:
        rates = adata_rates([bins[0].with_name("S1-T10.lvd"), lvd], images=images, n_layers=2)
    assert len(caught) == 2  # nothing about the absent one
    np.testing.assert_array_equal(rates["aux_rate_hz"], [[1000, np.nan, np.nan]])
    np.testing.assert_array_equal(rates["frame_rate_hz"], [[15.5, np.nan, np.nan]])
    with raw_data_open():
        lvd.with_suffix(".ach").write_text('[main]\nauxrec.scanrate = "10000"\n')
    assert aux_rates(lvd) == {"S1-T11.ach": 10_000}


def test_register_bin_exp_existing_file_is_skipped(site, logs):
    path = register_bin_exp(site, 10)
    stamp = path.stat().st_mtime_ns
    with _nullctx():
        assert register_bin_exp(site, 10) == path
    assert path.stat().st_mtime_ns == stamp
    assert "already exists" in logs.text


def test_register_bin_exp_missing_stack(site):
    with raw_data_open():
        Path(_raw(site, 11)[0]).unlink()
    with pytest.raises(FileNotFoundError, match="S1-T11"):
        register_bin_exp(site, 10)
    assert not site.adata_path(10).exists()
    with pytest.raises(ValueError):
        register_bin_exp(site, 10, missing="maybe")
    ad = load_mat(register_bin_exp(site, 10, missing="skip"))
    np.testing.assert_array_equal(ad["nbr_frames"], [[NF, 0]])
    b = load_bin(_raw(site, 10), NL)
    core = register_bin(b.data, b.nbr_frames)
    for k in range(NL):
        np.testing.assert_array_equal(_cells(ad["dx"])[k], core["dx"][k])
        np.testing.assert_array_equal(_cells(ad["template"])[k], core["template"][k])
    assert len(np.ravel(ad["fnames"])) == 2  # every stack of the ExpLog, as MATLAB


def test_register_bin_exp_max_frames(site):
    ad = load_mat(register_bin_exp(site, 10, max_frames=65))
    np.testing.assert_array_equal(ad["nbr_frames"], [[64, 64]])
    assert _cells(ad["dx"])[0].shape == (64, 1)
    b = load_bin(_raw(site, 10), NL)
    first = register_bin([np.array(x[:, :, :32]) for x in b.data], np.array([[64]]))
    np.testing.assert_array_equal(_cells(ad["dx"])[0][:32], first["dx"][0])  # shifts need no later frames
    with pytest.raises(ValueError, match="frames per layer"):
        register_bin_exp(site, 20, max_frames=20)


# ----------------------------------------------------------------------------- calc_act_exp
def test_calc_act_exp_equals_core(site, logs):
    path = register_bin_exp(site, 10)
    with _nullctx():
        assert calc_act_exp(site, 10) == path
    assert "No ROIs selected" in logs.text
    update_mat(path, {"ROIs": _rois()})
    calc_act_exp(site, 10)
    ad = load_mat(path)
    data = _registered(site, 10, (10, 11))
    core = calc_act(data, _cells(_rois()), n_pixels=H * W)
    for k in range(NL):
        got = _items(_cells(ad["ROIs"])[k])
        for g, c in zip(got, core.ROIs[k]):
            np.testing.assert_array_equal(g["activity"], c["activity"])
            assert g["activity"].shape == (NF, 1)
        npl = _items(_cells(ad["np"])[k])[0]
        np.testing.assert_array_equal(npl["indices"], core.np[k][0]["indices"])
        np.testing.assert_array_equal(npl["activity"], core.np[k][0]["activity"])
        for p in ("mean", "median", "max", "std"):
            got, want = _cells(ad["projections"][p])[k], core.projections[p][k]
            np.testing.assert_allclose(got, want, rtol=1e-12 if p == "std" else 0)
    logs.clear()
    with _nullctx():
        calc_act_exp(site, 10)
    assert "already calculated" in logs.text


# As the recording programs write them, pyRIS the last three lines too (made up).
ACH = """[main]
auxrec.channel0 = "Running"
auxrec.channel0.values = "[-10:0.1:10]"
auxrec.channel0.key = ""
auxrec.channel0.description = "Speed encoded as a virtual position"
auxrec.channel0.physical_channel = "Dev9/ai0"
auxrec.channel1 = "FrameGalvo"
auxrec.channel1.values = "[-10:0.1:10]"
auxrec.channel1.physical_channel = "Dev9/ai1"
auxrec.scanrate = "1000"
VR_controller.file(usedialog) = "Data is not parsed"
VR_controller.PSrange[s] = "7.000000"
VR_controller.PSdurations[s] = " 1"
VR_controller.pyris_flow_gain_interval[s] = "7.000000"
pyris.problems = ""
pyris.started = "2026-12-30T10:00:00.000"
"""
PYRIS_INI = """name = "525"
time = "2026-12-30 10:00:00.000"
piezo.nbrlayers = "2"
pyris.framerate_per_layer_hz = "12.5"
pyris.layer_distance_um = "not measured"
pyris.scan.layer_piezo_v = "0.0 1.5"
pyris.scan.opto_pulses = "0"
"""


def test_from_the_raw_files_to_a_merged_dataset(tmp_path, site):
    """With .ach and .ini files that say something below a tag that has a value."""
    folder = site.raw_data_dir / "usera" / "AA_1"
    table = {k: np.array(v) for k, v in site.exp_log().items()}
    table["expgroupcode"][:] = "3"
    site = Site(site.raw_data_dir, site.adata_dir, exp_log_to_sqlite(table, tmp_path / "with_code.sqlite"))
    with raw_data_open():
        for stack in (10, 11, 20):
            (folder / f"S1-T{stack}.ach").write_text(ACH)
        (folder / "S1-T20_ch525.ini").write_text(PYRIS_INI)
    for exp in (10, 20):
        update_mat(register_bin_exp(site, exp), {"ROIs": _rois()})
        calc_act_exp(site, exp)
    handler, logger = _Logs(), logging.getLogger("calliopy.io._aux")
    logger.addHandler(handler)
    try:
        new = NewMetafile(site, "PRA")
        new.read([3])
        new.align(lambda name, known: None)
        assert not new.blocked and not new.incomplete
        (types, _), (channels, _) = new.type_choices(), new.channel_choices()
        made = new.generate(types, channels)
        new.name = "PRA_M0001.h5"
        new.save(made, "a test")
    finally:
        logger.removeHandler(handler)
    assert handler.messages == []
    saved = load_mat(site.adata_dir / "_metaData" / new.name)["proj_meta"]
    rd = _items(saved)[0].rd
    assert rd.shape == (NL, 2)
    for r, n in zip(rd.T.ravel(), (NF, NF, NF // 2, NF // 2), strict=True):
        assert r.act.shape == (3, n) and r.Running.dtype == np.float32 and r.Running.size == n and float(np.ravel(r.frame_rate_hz)[0]) == 12.5


def test_a_cell_that_is_not_there_has_no_activity(site):
    path = register_bin_exp(site, 10)
    rois = _rois()
    for layer in _cells(rois):
        for i, r in enumerate(_items(layer)):
            r["present"] = float(i != 0)
    update_mat(path, {"ROIs": rois})
    calc_act_exp(site, 10)
    ad = load_mat(path)
    data = _registered(site, 10, (10, 11))
    core, everywhere = calc_act(data, _cells(rois), n_pixels=H * W), calc_act(data, _cells(_rois()), n_pixels=H * W)
    for k in range(NL):
        for i, (g, c, e) in enumerate(zip(_items(_cells(ad["ROIs"])[k]), core.ROIs[k], everywhere.ROIs[k], strict=True)):
            assert g["activity"].shape == (NF, 1)
            np.testing.assert_array_equal(g["activity"], c["activity"])
            np.testing.assert_array_equal(g["activity"], e["activity"] if i else np.full((NF, 1), np.nan))
        np.testing.assert_array_equal(_items(_cells(ad["np"])[k])[0]["activity"], everywhere.np[k][0]["activity"])
    # the check of the adata file leaves the cell out as well
    similar = tpi_act_similarity(core.ROIs, tpi_mean_roi_traces(data, core.ROIs))
    some = [k for k in range(NL) if len(core.ROIs[k]) > 1]
    assert some
    np.testing.assert_allclose(similar[0, some], 1, atol=1e-6)


def test_calc_act_exp_override_drops_stale_fissa_and_np_only_path(site, logs):
    path = register_bin_exp(site, 10)
    rois = _rois()
    for layer in _cells(rois):
        for r in _items(layer):
            r["activity"] = np.zeros((NF, 1))
            r["activity_fissa_corrected"] = np.ones((NF, 1))
    update_mat(path, {"ROIs": rois})
    with _nullctx():
        calc_act_exp(site, 10)  # activity present, np/projections missing: only those are added
    assert "will add these now" in logs.text
    ad = load_mat(path)
    first = _items(_cells(ad["ROIs"])[0])[0]
    assert np.all(first["activity"] == 0) and "activity_fissa_corrected" in first
    assert "indices" in _items(_cells(ad["np"])[0])[0] and "projections" in ad
    calc_act_exp(site, 10, override=True)
    first = _items(_cells(load_mat(path)["ROIs"])[0])[0]
    assert np.any(first["activity"] != 0) and "activity_fissa_corrected" not in first


def test_calc_act_exp_on_the_second_channel(site):
    """ROI activity of the second channel; neuropil and projections of the main one."""
    path = register_bin_exp(site, 10)
    update_mat(path, {"ROIs": _rois()})
    names = [f.replace("_ch525", "_ch610") for f in _raw(site, 10, 11)]
    rng = np.random.default_rng(9)
    with raw_data_open():
        for name in names:
            _write_bin(Path(name), _frames(rng, NF, np.zeros((NF, 2), dtype=int)))
    info = site.exp_info(10)
    info["sec_fnames"] = names
    two = MatStruct(adata_path=site.adata_path, exp_info=lambda _: info, check_raw_files=site.check_raw_files)
    calc_act_exp(two, 10, calc_on_ch=2)
    ad = load_mat(path)
    sec = []
    b = load_bin(names, NL)
    for k in range(NL):
        d = shift_data(np.array(b.data[k]), np.ravel(_cells(ad["dx"])[k]), np.ravel(_cells(ad["dy"])[k]))
        sec.append(correct_line_shift(d, d.astype(np.float64).mean(axis=2)).data)
    core = calc_act(_registered(site, 10, (10, 11)), _cells(_rois()), sec_data=sec, calc_on_ch=2)
    for k in range(NL):
        for g, c in zip(_items(_cells(ad["ROIs"])[k]), core.ROIs[k], strict=True):
            np.testing.assert_array_equal(g["activity"], c["activity"])
        np.testing.assert_array_equal(_items(_cells(ad["np"])[k])[0]["activity"], core.np[k][0]["activity"])
        np.testing.assert_array_equal(_cells(ad["projections"]["median"])[k], core.projections["median"][k])


def test_calc_act_exp_missing_stack(site):
    path = register_bin_exp(site, 10)
    update_mat(path, {"ROIs": _rois()})
    with raw_data_open():
        Path(_raw(site, 11)[0]).unlink()
    with pytest.raises(FileNotFoundError, match="S1-T11"):
        calc_act_exp(site, 10)
    calc_act_exp(site, 10, missing="skip")
    ad = load_mat(path)
    data = _registered(site, 10, (10,), rows=np.arange(NF // NL))
    core = calc_act(data, _cells(_rois()), n_pixels=H * W)
    got = _items(_cells(ad["ROIs"])[1])
    for g, c in zip(got, core.ROIs[1]):
        np.testing.assert_array_equal(g["activity"], c["activity"])
        assert g["activity"].shape == (NF // NL, 1)


def test_calc_act_exp_errors(site):
    with pytest.raises(FileNotFoundError, match="no Adata"):
        calc_act_exp(site, 10)
    path = register_bin_exp(site, 10)
    update_mat(path, {"fnames": np.array([["x.wid"]], dtype=object)})
    with pytest.raises(ValueError, match="widefield"):
        calc_act_exp(site, 10)
    with pytest.raises(ValueError):
        calc_act_exp(site, 10, calc_on_ch=3)
    with pytest.raises(ValueError, match="second channel"):
        update_mat(path, {"fnames": np.array([["x.bin"]], dtype=object), "ROIs": _rois()})
        calc_act_exp(site, 10, calc_on_ch=2)


# ----------------------------------------------------------------------------- tpi_adata_check_exp
def test_tpi_adata_check_exp(site, logs):
    path = register_bin_exp(site, 10)
    with _nullctx():
        tpi_adata_check_exp(site, 10)
    assert "skipping" in logs.text and "check_raw" not in load_mat(path)
    update_mat(path, {"ROIs": _rois()})
    calc_act_exp(site, 10)
    tpi_adata_check_exp(site, 10)
    cr = load_mat(path)["check_raw"]
    assert cr["passed"] == 1.0 and cr["roi_similarity"] == 1.0
    assert np.shape(cr["act_similarity"]) == (1, NL) and np.all(cr["act_similarity"] > 0.9999)


def test_tpi_adata_check_exp_partial_and_status(site, logs):
    path = register_bin_exp(site, 10)
    update_mat(path, {"ROIs": _rois()})
    calc_act_exp(site, 10)  # activity over both stacks
    with raw_data_open():
        Path(_raw(site, 11)[0]).unlink()
    with pytest.raises(FileNotFoundError):
        tpi_adata_check_exp(site, 10)
    tpi_adata_check_exp(site, 10, missing="skip")  # stored activity compared on stack 10's frames
    cr = load_mat(path)["check_raw"]
    assert cr["passed"] == 1.0 and np.all(cr["act_similarity"] > 0.9999)
    # experiment 20: raw-data status already set in the ExpLog -> skipped unless recheck
    p20 = register_bin_exp(site, 20)
    update_mat(p20, {"ROIs": _rois()})
    calc_act_exp(site, 20)
    with _nullctx():
        tpi_adata_check_exp(site, 20)
    assert "already checked" in logs.text and "check_raw" not in load_mat(p20)
    tpi_adata_check_exp(site, 20, recheck=True)
    cr = load_mat(p20)["check_raw"]
    assert np.isfinite(cr["roi_similarity"]) and cr["roi_similarity"] <= 1.0  # site 10's ROIs


def test_check_result_and_figures_of_a_failed_check(site):
    from calliopy.app import adata_check, inspect_adata

    path = register_bin_exp(site, 10)
    assert adata_check(site, [10])[0].passed is None  # no ROIs yet: nothing was checked
    update_mat(path, {"ROIs": _rois()})
    calc_act_exp(site, 10)
    with pytest.raises(ValueError, match="not checked yet"):
        inspect_adata(site, 10)
    assert adata_check(site, [10])[0].passed is True
    assert inspect_adata(site, 10).figures == []  # nothing is wrong
    update_mat(path, {"check_raw": MatStruct(passed=0, act_similarity=np.array([[0.5, 1.0]]), roi_similarity=0.5)})
    decision = inspect_adata(site, 10)
    assert [title for title, _ in decision.figures] == ["site ROIs 1", "site ROIs 2", "activity similarity"]
    assert decision.decide(True) == 1 and load_mat(path)["check_raw"]["passed"] == 1
    with raw_data_open():
        Path(_raw(site, 11)[0]).unlink()
    assert len(inspect_adata(site, 10).figures) == 2  # without raw data


# ============================================================================= MATLAB adata
EXP = 261899
DEFAULT_FRAMES = 4000
"""Raw frames per file of the default data-backed run (1000 per layer for 4 layers): enough
for the pad value of the shift and the line-shift estimate to equal those of the whole
recording (13 and 0 in every layer), so the comparison is exact frame by frame."""
KNOWN_SHIFT_DIFF = {(2, 924): (-2.0, -3.0)}
"""(layer, 0-based frame) -> (calliopy dy, MATLAB dy). The correlation peaks of the two
shifts differ by 3e-6 (relative) with the refreshed template of register_frames; a circular
instead of padded shift of the 10 refresh frames (an older shift_data) reproduces MATLAB's
value. Kept: calliopy follows r2003's shift_data."""


def _ref_cells(v):
    return list(np.asarray(v, dtype=object).ravel(order="F"))


@pytest.fixture(scope="module")
def tp_run(pipeline, tmp_path_factory):
    pipeline.need(EXP, "_ch525.bin", "_ch525.ini", ".lvd")
    from adata_compare import load_any_mat

    n = None if pipeline.full else DEFAULT_FRAMES
    root = tmp_path_factory.mktemp("tp261899")
    site = pipeline.site(root / "e2e")
    path = register_bin_exp(site, EXP, missing="skip", max_frames=n)
    ref = load_any_mat(pipeline.ref.adata_path(EXP))
    return MatStruct(site=site, path=path, ref=ref, n=n, root=root, pipeline=pipeline,
                     reg=load_any_mat(path))


def _n_layer(run) -> int:
    return int(np.asarray(_ref_cells(run.reg["dx"])[0]).shape[0])


def test_matlab_register_bin_shifts(tp_run):
    n = _n_layer(tp_run)
    seen = {}
    for k in range(4):
        for name in ("dx", "dy"):
            mine = np.ravel(_ref_cells(tp_run.reg[name])[k])
            ref = np.ravel(_ref_cells(tp_run.ref[name])[k])[:n]
            for f in np.flatnonzero(mine != ref):
                seen[(k, int(f))] = (name, mine[f], ref[f])
    expected = {key: ("dy", *v) for key, v in KNOWN_SHIFT_DIFF.items() if key[1] < n}
    assert seen == expected


def test_matlab_register_bin_metadata(tp_run):
    reg, ref = tp_run.reg, tp_run.ref
    nf = np.ravel(reg["nbr_frames"])
    assert nf[1:].tolist() == [0.0, 0.0]  # stacks 261900/261901: no raw data in this copy
    assert nf[0] == (np.ravel(ref["nbr_frames"])[0] if tp_run.n is None else tp_run.n)
    for name in ("fnames", "aux_files"):  # same files; the root folder is the site's
        assert [Path(str(p).replace("\\", "/")).name for p in np.ravel(reg[name])] == \
               [Path(str(p).replace("\\", "/")).name for p in np.ravel(ref[name])]
    assert reg["mouse_id"] == ref["mouse_id"]
    assert np.size(reg["template_sec"]) == np.size(ref["template_sec"]) == 0
    assert np.size(reg["act_map_sec"]) == np.size(ref["act_map_sec"]) == 0
    # r2003 register_bin.m writes userID; the MATLAB reference files have none
    assert "userID" in reg and "userID" not in ref


def _activity_diffs(adata, ref, n):
    """{(layer, roi or 'np'): 0-based frames where activity differs} over the first n frames."""
    out = {}
    for k in range(4):
        got = _items(_ref_cells(adata["ROIs"])[k])
        want = _items(_ref_cells(ref["ROIs"])[k])
        assert len(got) == len(want)
        for j, (g, w) in enumerate(zip(got, want)):
            np.testing.assert_array_equal(g["indices"], w["indices"])
            bad = np.flatnonzero(np.ravel(g["activity"]) != np.ravel(w["activity"])[:n])
            if bad.size:
                out[(k, j)] = bad.tolist()
        gnp = _items(_ref_cells(adata["np"])[k])[0]
        wnp = _items(_ref_cells(ref["np"])[k])[0]
        np.testing.assert_array_equal(gnp["indices"], wnp["indices"])
        bad = np.flatnonzero(np.ravel(gnp["activity"]) != np.ravel(wnp["activity"])[:n])
        if bad.size:
            out[(k, "np")] = bad.tolist()
    return out


def test_matlab_calc_act_from_matlab_registration(tp_run):
    """Step (a): ROIs, dx and dy of the MATLAB file; activity must be identical."""
    from adata_compare import load_any_mat

    site = tp_run.pipeline.site(tp_run.root / "from_ref")
    path = site.adata_path(EXP)
    path.parent.mkdir(parents=True)
    shutil.copyfile(tp_run.pipeline.ref.adata_path(EXP), path)
    calc_act_exp(site, EXP, missing="skip", override=True, max_frames=tp_run.n)
    got = load_any_mat(path)
    n = int(np.ravel(_items(_ref_cells(got["np"])[0])[0]["activity"]).size)
    assert n == (4500 if tp_run.n is None else tp_run.n // 4)
    assert _activity_diffs(got, tp_run.ref, n) == {}


def test_matlab_calc_act_end_to_end_and_check(tp_run):
    """Step (b): calliopy's registration with the MATLAB ROIs (as RoiQuest stores them)."""
    from adata_compare import load_any_mat

    rois = np.empty((1, 4), dtype=object)
    for k, layer in enumerate(_ref_cells(tp_run.ref["ROIs"])):
        items = [MatStruct((f, r[f]) for f in ("indices", "shift", "type")) for r in _items(layer)]
        arr = np.empty((1, len(items)), dtype=object)
        arr[0, :] = items
        rois[0, k] = arr
    update_mat(tp_run.path, {"ROIs": rois})
    calc_act_exp(tp_run.site, EXP, missing="skip", max_frames=tp_run.n)
    got = load_any_mat(tp_run.path)
    n = _n_layer(tp_run)
    diffs = _activity_diffs(got, tp_run.ref, n)
    # only the frame whose shift differs (KNOWN_SHIFT_DIFF): every trace of layer 2 there
    expected = {key: [924] for key in diffs if key[0] == 2} if n > 924 else {}
    assert diffs == expected and (n <= 924 or len(expected) == 45)
    tpi_adata_check_exp(tp_run.site, EXP, missing="skip", recheck=True, max_frames=tp_run.n)
    cr = load_mat(tp_run.path)["check_raw"]
    assert cr["passed"] == 1.0 and cr["roi_similarity"] == 1.0
    assert np.all(np.asarray(cr["act_similarity"]) > 0.9999)
