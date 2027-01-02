"""End-to-end tests of calliopy.projmeta.generate_proj_meta on small synthetic experiments."""

from __future__ import annotations

import struct

import numpy as np
import pytest

import calliopy.analysis
from calliopy._progress import following
from calliopy.behavior import (
    find_saccades,
    get_lick_times,
    lick_times_video,
    map_eye_data_to_frame_times,
)
from calliopy.data import load_exp
from calliopy.io import MatStruct, load_mat, save_mat
from calliopy.projmeta import generate_proj_meta
from calliopy.projmeta._struct import struct_array
from calliopy.twophoton import get_iframe_times

PI, MOUSE = "hans", "AA_240101_009"


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setattr(calliopy.analysis, "psmooth", lambda t, win_size=None: np.asarray(t, float) + 10,
                        raising=False)
    monkeypatch.setattr(calliopy.analysis, "ftfil", lambda d, f, hi, lo: np.asarray(d, float), raising=False)
    monkeypatch.setattr(calliopy.analysis, "smooth2", lambda d, w, axis=None: np.asarray(d, float) * 2,
                        raising=False)

    def no_networks(folder):
        raise OSError("no network here")

    monkeypatch.setattr(calliopy.analysis, "get_spike_networks", no_networks)


def exp_log(stacks, exps, acode="1", comments=None):
    n = len(stacks)
    obj = lambda v: np.array(v, dtype=object)
    return MatStruct(stackid=np.array(stacks), expid=np.array(exps),
                     comment=obj(comments or ["fb day1"] * n), stackdate=obj(["05-Jan-2024"] * n),
                     datadeleted=np.zeros(n, int), paradigm=obj([""] * n), siteid=np.full(n, exps[0]),
                     expgroupcode=obj([acode] * n), animalid=obj([MOUSE] * n), project=obj(["PRJ"] * n),
                     location=obj(["L2/3"] * n), pi=obj([PI] * n), strain=obj(["C57"] * n))


def write_lvd(path, data, scan_rate=1000.0):
    with open(path, "wb") as fh:
        fh.write(struct.pack(">4d", scan_rate, data.shape[0], 0.0, 10.0))
        fh.write(data.T.astype(">f8").tobytes())


def write_ach(path, names, scan_rate=1000):
    lines = ["[main]", *([] if scan_rate is None else [f'auxrec.scanrate = "{scan_rate}"'])] + [f'auxrec.channel{i} = "{n}"' for i, n in enumerate(names)]
    path.write_text("\n".join(lines) + "\n")


def galvo(n_frames, period=150, flyback=40, lead=60):
    sig = np.zeros(lead)
    for _ in range(n_frames):
        sig = np.r_[sig, np.linspace(-1, 1, period - flyback), np.ones(flyback)]
    return np.r_[sig, np.full(50, -1.0)]


def test_behaviour_only(tmp_path, fakes):
    raw, adir = tmp_path / "raw", tmp_path / "adata"
    folder = raw / PI / MOUSE
    folder.mkdir(parents=True)
    adir.mkdir()
    n = 400
    running = np.linspace(0, 4, n)
    lick = np.zeros(n)
    lick[[100, 101, 250]] = 5
    write_lvd(folder / "S1-T700.lvd", np.vstack((running, lick)))
    write_ach(folder / "S1-T700.ach", ["Running", "Lick"])
    el = exp_log([700], [700], comments=["ori omission"])
    shares = []
    with following(shares.append):
        pm = generate_proj_meta("PRJ", 1, exp_log=el, adata_dir=adir, raw_data_dir=raw, file_types=[".lvd", ".ach"],
                                chans_to_include=["Running", "Lick"], uuid="u1")
    assert len(shares) >= 4 and shares == sorted(shares) and 0 < shares[0] < shares[-1] < 1
    assert pm.shape == (1, 1)
    site = pm[0, 0]
    assert (site.projID, site.uuid, site.Acode, site.animal, site.animalNbr, site.siteNbr) == \
        ("PRJ", "u1", "1", MOUSE, 1, 1)
    np.testing.assert_array_equal(site.ExpGroup, [[700]])
    assert site.lab_notes.tolist() == [["No lab notes found"]]
    rd = site.rd[0, 0]
    assert list(rd)[:6] == ["timepoint", "piezo_layer", "comments", "aux_rate_hz", "trace_rate_hz", "Running"]
    assert rd.timepoint == 1 and rd.piezo_layer == 1 and rd.session == ["ori", "omission"]
    np.testing.assert_allclose(rd.Running, np.diff(running))  # fake ftfil: identity
    np.testing.assert_allclose(rd.Running_smoothed, 2 * np.diff(running))
    np.testing.assert_array_equal(rd.Lick, lick)
    np.testing.assert_array_equal(rd.lickTimes, [[100, 250]])  # 1-based onsets

    ds = generate_proj_meta("PRJ", 1, exp_log=el, adata_dir=adir, raw_data_dir=raw, file_types=[".lvd", ".ach"],
                            chans_to_include=[1], downsample_behavior=True, filtered_exp_log=True)
    assert (rd.aux_rate_hz, rd.trace_rate_hz) == (1000, 1000) and "frame_rate_hz" not in rd
    rd = ds[0, 0].rd[0, 0]
    np.testing.assert_array_equal(rd.Lick, lick[::10])
    assert (rd.aux_rate_hz, rd.trace_rate_hz) == (1000, 100)
    assert "Running" not in rd and "ExpLog" in ds[0, 0]
    with pytest.raises(ValueError, match="chans_to_include"):
        generate_proj_meta("PRJ", 1, exp_log=el, adata_dir=adir, raw_data_dir=raw, file_types=[".lvd"])
    with pytest.raises(NotImplementedError, match="vid"):
        generate_proj_meta("PRJ", 1, exp_log=el, adata_dir=adir, raw_data_dir=raw, file_types=[".lvd", ".vid"],
                           chans_to_include=[0])


def _cell(*items):
    c = np.empty((1, len(items)), dtype=object)
    for i, x in enumerate(items):
        c[0, i] = x
    return c


def test_sampling_rate(tmp_path, fakes, caplog):
    """Every recording states its rate, and one that does not, or disagrees with itself, makes no file."""
    raw, adir, folder = tmp_path / "raw", tmp_path / "adata", tmp_path / "raw" / PI / MOUSE
    folder.mkdir(parents=True)
    adir.mkdir()

    def write(stack, header, ach):
        write_lvd(folder / f"S1-T{stack}.lvd", np.zeros((2, 100)), scan_rate=header)
        write_ach(folder / f"S1-T{stack}.ach", ["Running", "Lick"], scan_rate=ach)

    def make():
        return generate_proj_meta("PRJ", 1, exp_log=exp_log([700, 701, 702], [700, 700, 702]), adata_dir=adir, raw_data_dir=raw,
                                  file_types=[".lvd", ".ach"], chans_to_include=["Lick"])[0, 0].rd

    for stack, rate in ((700, 10_000), (701, 10_000), (702, 1000)):
        write(stack, rate, rate)
    assert [rd.aux_rate_hz for rd in make()[0]] == [10_000, 1000]
    write(701, 1000, 1000)  # two stacks of one experiment
    with pytest.raises(ValueError, match=r"different sampling rates.*S1-T700.lvd: 10000.*S1-T701.lvd: 1000"):
        make()
    write(701, 10_000, 1000)  # .lvd and .ach
    with pytest.raises(ValueError, match="different sampling rates"):
        make()
    write(701, 0, 10_000)  # one of the two is enough
    write(700, 10_000, None)
    assert make()[0, 0].aux_rate_hz == 10_000
    write(701, 0, None)
    with pytest.raises(ValueError, match="neither S1-T701.lvd nor S1-T701.ach"):
        make()


def test_two_photon(tmp_path, fakes):
    raw, adir = tmp_path / "raw", tmp_path / "adata"
    folder = raw / PI / MOUSE
    folder.mkdir(parents=True)
    (adir / PI / MOUSE).mkdir(parents=True)
    n_frames = 6
    stacks = {800: [800, 801], 802: [802]}
    for exp, sids in stacks.items():
        for sid in sids:
            g = galvo(n_frames)
            write_lvd(folder / f"S1-T{sid}.lvd", np.vstack((np.arange(g.size) * 0.01, g)))
            write_ach(folder / f"S1-T{sid}.ach", ["Running", "FrameGalvo"])
            with open(folder / f"S1-T{sid}_ch525.bin", "wb") as fh:
                fh.write(np.array([4, 3], "<i2").tobytes())
                fh.write(np.zeros(n_frames * 12, "<i2").tobytes())
        (folder / f"S1-T{exp}_ch525.ini").write_text("[main]\npiezo.nbrlayers = 1\n")
        total = n_frames * len(sids)
        rois = struct_array([MatStruct(indices=np.array([[1.0, 2.0]]), activity=np.arange(total, dtype=float)
                                       .reshape(-1, 1) + k) for k in (1, 5)])
        save_mat(adir / PI / MOUSE / f"Adata-S1-T{exp}.mat",
                 {"ROIs": _cell(rois), "template": _cell(np.ones((4, 3))), "act_map": _cell(np.zeros((4, 3))),
                  "dx": _cell(np.zeros((1, total))), "dy": _cell(np.zeros((1, total))),
                  "nbr_frames": np.full((1, len(sids)), float(n_frames)),
                  "fnames": _cell(*[f"data\\sub\\S1-T{s}_ch525.bin" for s in sids])})
    el = exp_log([800, 801, 802], [800, 800, 802])
    pm = generate_proj_meta("PRJ", 1, exp_log=el, adata_dir=adir, raw_data_dir=raw,
                            file_types=["525.ini", ".lvd", ".ach"], chans_to_include=[0], uuid="u")
    site = pm[0, 0]
    assert site.rd.shape == (1, 2) and site.nbr_piezo_layers == 1
    np.testing.assert_array_equal(site.ExpGroup, [[800, 802]])
    rd = site.rd[0, 0]
    assert rd.fnames.tolist() == [["S1-T800_ch525.bin", "S1-T801_ch525.bin"]]
    assert rd.act.shape == (2, 12) and "spks" not in rd
    cur = np.arange(12.0) + 1 + 10
    np.testing.assert_allclose(rd.act[0], cur / np.median(cur), rtol=6e-8)
    assert rd.act.dtype == np.float32
    assert rd.ROIinfo[0, 0].F0 == np.median(cur)
    np.testing.assert_array_equal(rd.nbr_frames, [[6, 6]])
    ft = rd.frame_times
    assert ft.shape == (1, 12) and ft.min() >= 1
    assert rd.aux_rate_hz == 1000 and rd.frame_rate_hz == rd.trace_rate_hz == 1000 / 150  # the period of the galvo in samples
    vel = np.diff(np.arange(galvo(n_frames).size) * 0.01)
    assert rd.Running.dtype == np.float32 and rd.Running.shape == (1, 12)
    np.testing.assert_allclose(rd.Running[0, :6], vel[ft[0, :6].astype(int) - 1], rtol=1e-6)
    (folder / "S1-T802_ch525.ini").write_text("[main]\npiezo.nbrlayers = 1\npyris.framerate_per_layer_hz = 60\n")
    with pytest.warns(UserWarning, match="ExpID 802: 6.667 frames/s from the frame times, but 60"):
        generate_proj_meta("PRJ", 1, exp_log=el, adata_dir=adir, raw_data_dir=raw,
                           file_types=["525.ini", ".lvd", ".ach"], chans_to_include=[0])
    assert rd.session == ["fb", "fb"] and site.rd[0, 1].timepoint == 2
    assert "channels" not in rd
    args = {"exp_log": el, "adata_dir": adir, "raw_data_dir": raw, "file_types": ["525.ini", ".lvd", ".ach"], "chans_to_include": [0]}
    with pytest.warns(UserWarning, match="ExpID 802"):
        rds = generate_proj_meta("PRJ", 1, channels={800: [("ch525", "activity"), ("ch610", "structural")], 802: [("ch525", "activity")]},
                                 **args)[0, 0].rd
    assert rds[0, 0].channels.tolist() == [["ch525", "ch610"]] and rds[0, 0].channel_types.tolist() == [["activity", "structural"]]
    assert rds[0, 1].channels.tolist() == [["ch525"]] and rds[0, 1].channel_types.tolist() == [["activity"]]
    for stack in (800, 801):
        (folder / f"S1-T{stack}_ch610.bin").write_bytes((folder / f"S1-T{stack}_ch525.bin").read_bytes())
    (folder / "S1-T800_ch610.ini").write_text("[main]\npiezo.nbrlayers = 1\n")
    with pytest.raises(ValueError, match="ExpID 800 was registered with ch525 as the primary channel, which is ch610 now"):
        generate_proj_meta("PRJ", 1, channels={800: [("ch610", "activity"), ("ch525", "structural")], 802: [("ch525", "activity")]}, **args)
    with pytest.raises(ValueError, match="raw_data_dir"):
        generate_proj_meta("PRJ", 1, exp_log=el, adata_dir=adir, file_types=[".lvd"])


def test_two_photon_activity_is_calculated_in_double_and_stored_in_single_precision(tmp_path, fakes, monkeypatch, caplog):
    seen = []
    monkeypatch.setattr(calliopy.analysis, "act2spks", lambda act, nets: seen.append((act.dtype, nets)) or act * 2)
    raw, adir = tmp_path / "raw", tmp_path / "adata"
    for folder in (raw, adir):
        (folder / PI / MOUSE).mkdir(parents=True)
    g = galvo(6)
    write_lvd(raw / PI / MOUSE / "S1-T800.lvd", np.vstack((np.arange(g.size) * 0.01, g)))
    write_ach(raw / PI / MOUSE / "S1-T800.ach", ["Running", "FrameGalvo"])
    with open(raw / PI / MOUSE / "S1-T800_ch525.bin", "wb") as fh:
        fh.write(np.array([4, 3], "<i2").tobytes() + np.zeros(6 * 12, "<i2").tobytes())
    (raw / PI / MOUSE / "S1-T800_ch525.ini").write_text("[main]\npiezo.nbrlayers = 1\n")
    trace = np.array([[100.1, 200.7, 300.3, 100.9, 150.5, 120.3]]).T
    rois = struct_array([MatStruct(indices=np.array([[1.0]]), activity=trace, activity_fissa_corrected=trace) for _ in range(2)])
    save_mat(adir / PI / MOUSE / "Adata-S1-T800.mat",
             {"ROIs": _cell(rois), "template": _cell(np.ones((4, 3))), "act_map": _cell(np.zeros((4, 3))),
              "dx": _cell(np.zeros((1, 6))), "dy": _cell(np.zeros((1, 6))), "nbr_frames": np.full((1, 1), 6.0),
              "fnames": _cell("S1-T800_ch525.bin")})
    pm = generate_proj_meta("PRJ", 1, exp_log=exp_log([800], [800]), adata_dir=adir, raw_data_dir=raw, raw_act=True,
                            file_types=["525.ini", ".lvd", ".ach"], chans_to_include=[0], spike_networks_dir="spikes")
    rd = pm[0, 0].rd[0, 0]
    assert "spks" not in rd and "has no spikes (spks): no network here" in caplog.text
    monkeypatch.setattr(calliopy.analysis, "get_spike_networks", lambda folder: f"networks of {folder}")
    pm = generate_proj_meta("PRJ", 1, exp_log=exp_log([800], [800]), adata_dir=adir, raw_data_dir=raw, raw_act=True,
                            file_types=["525.ini", ".lvd", ".ach"], chans_to_include=[0], spike_networks_dir="spikes")
    rd = pm[0, 0].rd[0, 0]
    assert [rd[k].dtype for k in ("act", "act_raw", "act_fissa", "spks")] == [np.float32] * 4
    assert seen == [(np.float64, "networks of spikes")]
    assert "spikes are estimated as if it were 15" in caplog.text  # the made-up recording is slower or faster
    np.testing.assert_allclose(rd.act_raw[0], trace[:, 0], rtol=6e-8)
    np.testing.assert_allclose(rd.spks, (rd.act.astype(float) - 1) * 2, atol=1e-6)

    for end in ("bin", "ini"):  # the .ini file of any primary channel gives the frame times
        (raw / PI / MOUSE / f"S1-T800_ch525.{end}").rename(raw / PI / MOUSE / f"S1-T800_ch488.{end}")
    rois_file = adir / PI / MOUSE / "Adata-S1-T800.mat"
    save_mat(rois_file, {**{k: v for k, v in load_mat(rois_file).items() if not k.startswith("__")}, "fnames": _cell("S1-T800_ch488.bin")})
    pm = generate_proj_meta("PRJ", 1, exp_log=exp_log([800], [800]), adata_dir=adir, raw_data_dir=raw, main_channel="ch488",
                            file_types=["488.ini", ".lvd", ".ach"], chans_to_include=[0])
    assert rd.frame_times.size == 6
    np.testing.assert_array_equal(pm[0, 0].rd[0, 0].frame_times, rd.frame_times)


def test_owl_and_one_roi(tmp_path, fakes):
    """Nothing is taken over from the experiment before, and a single ROI with activity counts."""
    raw, adir = tmp_path / "raw", tmp_path / "adata"
    folder = raw / PI / MOUSE
    folder.mkdir(parents=True)
    (adir / PI / MOUSE).mkdir(parents=True)
    for exp in (800, 802):
        g = galvo(6)
        write_lvd(folder / f"S1-T{exp}.lvd", np.vstack((np.arange(g.size) * 0.01, g)))
        write_ach(folder / f"S1-T{exp}.ach", ["Running", "FrameGalvo"])
        (folder / f"S1-T{exp}_ch525.ini").write_text("[main]\npiezo.nbrlayers = 1\n")
        (folder / f"S1-T{exp}_ch525.bin").write_bytes(b"")
        activity = np.arange(6.0).reshape(-1, 1) if exp == 800 else np.zeros((0, 0))
        saved = {"ROIs": _cell(struct_array([MatStruct(indices=np.array([[1.0, 2.0]]), activity=activity)])),
                 "template": _cell(np.ones((4, 3))), "act_map": _cell(np.zeros((4, 3))),
                 "dx": _cell(np.zeros((1, 6))), "dy": _cell(np.zeros((1, 6))),
                 "nbr_frames": np.full((1, 1), 6.0), "fnames": _cell(f"S1-T{exp}_ch525.bin")}
        if exp == 800:
            saved["owl"] = MatStruct(x=1.0)
        save_mat(adir / PI / MOUSE / f"Adata-S1-T{exp}.mat", saved)
    pm = generate_proj_meta("PRJ", 1, exp_log=exp_log([800, 802], [800, 802]), adata_dir=adir, raw_data_dir=raw,
                            file_types=["525.ini", ".lvd", ".ach", "owl.avi"], chans_to_include=[0])
    first, second = pm[0, 0].rd[0]
    assert first.owl.x == 1 and np.size(second.owl) == 0  # MATLAB: the values of the first one
    cur = np.arange(6.0) + 10
    np.testing.assert_allclose(first.act, [cur / np.median(cur)], rtol=6e-8)  # MATLAB: "No ROIs selected"
    assert np.size(second.act) == 0


def eye_video(path, images, start_ms, step_ms=50):
    """``images`` as in ``idata`` (x, y, n). The meta values 3 and 4 are the whisker position."""
    x, y, n = images.shape
    with open(path, "wb") as fh:
        for k in range(n):
            fh.write(np.array([0, start_ms + k * step_ms, 10 + k, 20 + k, x, y, 0, 0, 0], "<f8").tobytes())
            fh.write(images[:, :, k].astype("u1").tobytes(order="F"))


def tongue_video(path, images, start_ms, step_ms=50):
    """``images`` as in ``ldata`` (x, y, n), 16 bit."""
    x, y, n = images.shape
    with open(path, "wb") as fh:
        for k in range(n):
            fh.write(np.array([0, start_ms + k * step_ms, y, x], "<f8").tobytes())
            fh.write(images[:, :, k].astype("<i2").tobytes())


def pupil(centres, shape=(60, 70), radius=8):
    r, c = np.ogrid[: shape[0], : shape[1]]
    return np.stack([np.where((r - a) ** 2 + (c - b) ** 2 < radius**2, 20, 200) for a, b in centres], axis=2)


@pytest.fixture
def cameras(tmp_path, fakes):
    """Experiment 800 (stacks 800, 801) with two layers and all videos, 802 without any."""
    raw, adir = tmp_path / "raw", tmp_path / "adata"
    folder = raw / PI / MOUSE
    folder.mkdir(parents=True)
    (adir / PI / MOUSE).mkdir(parents=True)
    rng = np.random.default_rng(1)
    videos = {}
    for exp, sids in {800: [800, 801], 802: [802]}.items():
        for sid in sids:
            g = galvo(6)
            shutter = np.zeros(g.size)
            shutter[30:-20] = 5
            write_lvd(folder / f"S1-T{sid}.lvd", np.vstack((shutter, g)))
            write_ach(folder / f"S1-T{sid}.ach", ["Shutter", "FrameGalvo"])
            (folder / f"S1-T{sid}_ch525.bin").write_bytes(np.zeros(2 + 6 * 12, "<i2").tobytes())
        (folder / f"S1-T{exp}_ch525.ini").write_text("[main]\npiezo.nbrlayers = 2\n")
        n = 6 * len(sids)
        rois = struct_array([MatStruct(indices=np.array([[1.0]]), activity=np.arange(n / 2).reshape(-1, 1) + k)
                             for k in (1, 5)])
        half = np.zeros((1, n // 2))
        save_mat(adir / PI / MOUSE / f"Adata-S1-T{exp}.mat",
                 {"ROIs": _cell(rois, rois), "template": _cell(*[np.ones((4, 3))] * 2),
                  "act_map": _cell(*[np.zeros((4, 3))] * 2), "dx": _cell(half, half), "dy": _cell(half, half),
                  "nbr_frames": np.full((1, len(sids)), 6.0),
                  "fnames": _cell(*[f"S1-T{s}_ch525.bin" for s in sids])})
    for sid, first in ((800, 5000), (801, 90000)):
        eye = pupil(np.c_[28 + rng.integers(0, 3, 20), 33 + rng.integers(0, 3, 20)])
        right = pupil(np.c_[30 + rng.integers(0, 3, 20), 36 + rng.integers(0, 3, 20)])
        tongue = np.full((40, 12, 20), 10)
        tongue[-10:, :, ::3] = 300  # above 255: MATLAB's uint8 array saturates
        videos[sid] = eye, right, tongue
        eye_video(folder / f"S1-T{sid}.eye", eye, first)
        eye_video(folder / f"S1-T{sid}.eyeR", right, first)
        tongue_video(folder / f"S1-T{sid}.ton", tongue, first)
    return folder, raw, adir, exp_log([800, 801, 802], [800, 800, 802]), videos


def test_load_exp_camera_files(cameras):
    folder, raw, adir, el, videos = cameras
    ws = load_exp(800, [".eye", ".eyeR", ".ton"], el, raw_data_dir=raw, adata_dir=adir)
    for name, i in (("idata", 0), ("idataR", 1)):
        np.testing.assert_array_equal(ws[name], np.concatenate([videos[800][i], videos[801][i]], axis=2))
        assert ws[name].dtype == np.uint8
    tongue = np.concatenate([videos[800][2], videos[801][2]], axis=2)
    assert ws.ldata.dtype == np.uint8 and ws.ldata.max() == 255
    np.testing.assert_array_equal(ws.ldata, np.minimum(tongue, 255))
    np.testing.assert_array_equal(ws.nbr_iframes, [[20, 20]])
    n_aux = ws.aux_data.shape[1] // 2
    # the first image at the shutter opening of its own stack, then every 50 ms (MATLAB: opening + 1)
    np.testing.assert_array_equal(ws.iframe_times, np.r_[32 + 50 * np.arange(20), n_aux + 32 + 50 * np.arange(20)][None])
    np.testing.assert_array_equal(ws.lframe_times, ws.iframe_times)
    assert ws.imeta_data.shape == (9, 40) and ws.lmeta_data.shape == (4, 40)

    tongue_video(folder / "S1-T800.vid", tongue[:, :, :20], 0)  # one stack has none
    with pytest.warns(UserWarning, match="S1-T801.vid not found"):
        ws = load_exp(800, [".vid"], el, raw_data_dir=raw, adata_dir=adir)
    assert "vdata" not in ws and "aux_data" in ws
    tongue_video(folder / "S1-T801.vid", tongue[:35, :10, :20], 0)  # another size
    ws = load_exp(800, [".vid"], el, raw_data_dir=raw, adata_dir=adir)
    assert ws.vdata.shape == (40, 12, 40) and ws.vdata.dtype == np.int16 and ws.vdata.max() == 300
    np.testing.assert_array_equal(ws.vdata[:35, :10, 20:], tongue[:35, :10, :20])
    assert not ws.vdata[35:, :, 20:].any() and not ws.vdata[:, 10:, 20:].any()

    (folder / "S1-T801.eye").write_bytes(b"broken")
    with pytest.warns(UserWarning, match="S1-T801.eye cannot be read"):
        assert "idata" not in load_exp(800, [".eye"], el, raw_data_dir=raw, adata_dir=adir)


def test_load_exp_camera_times(cameras):
    folder, raw, adir, el, _ = cameras
    aux = np.zeros((2, 500))
    aux[0, 30:480] = 5
    write_lvd(folder / "S1-T800.lvd", aux, scan_rate=2000.0)
    (folder / "S1-T800.ach").write_text(
        '[main]\nauxrec.scanrate = "2000"\nauxrec.channel0 = "Shutter"\nauxrec.channel1 = "FrameGalvo"\n')
    aux = aux[:, :200]  # the second stack has the same rate
    aux[0, 100:] = 0
    write_lvd(folder / "S1-T801.lvd", aux, scan_rate=2000.0)
    ws = load_exp(800, [".eye"], el, raw_data_dir=raw, adata_dir=adir)  # every 50 ms: every 100 samples
    np.testing.assert_array_equal(ws.iframe_times, np.r_[32 + 100 * np.arange(20), 532 + 100 * np.arange(20)][None])
    write_lvd(folder / "S1-T800.lvd", np.zeros((2, 500)))  # no opening for two stacks
    write_ach(folder / "S1-T800.ach", ["Shutter", "FrameGalvo"])
    with pytest.warns(UserWarning, match="shutter openings"):
        ws = load_exp(800, [".eye"], el, raw_data_dir=raw, adata_dir=adir)
    assert ws.idata.shape[2] == 40 and ws.iframe_times.size == 0


def test_metafile_with_camera_files(cameras, caplog):
    _, raw, adir, el, _ = cameras
    types = ["525.ini", ".lvd", ".ach", ".eye", ".eyeR", ".ton"]
    shares = []
    caplog.set_level("INFO")
    with pytest.warns(UserWarning, match="S1-T802.eye not found"), following(shares.append):
        pm = generate_proj_meta("PRJ", 1, exp_log=el, adata_dir=adir, raw_data_dir=raw, file_types=types,
                                chans_to_include=["Shutter"], uuid="u")
    assert shares == sorted(shares) and len(shares) > 20 and max(np.diff(shares)) < 0.25
    assert "ExpID 800 is done: files 0 s, " in caplog.text and "eye video 0 s" in caplog.text
    rd = pm[0, 0].rd
    assert rd.shape == (2, 2)
    ws = load_exp(800, types, el, raw_data_dir=raw, adata_dir=adir)
    times = get_iframe_times(ws.imeta_data, ws.aux_data[0], [20, 20], scan_rate=1000).iframe_times
    for side in ("", "R"):
        found = find_saccades(np.array(ws["idata" + side]))
        want = map_eye_data_to_frame_times(found.pupil_diam, found.pupil_pos, found.blink, found.facial_mov,
                                           ws["imeta_data" + side][2:4], ws.frame_times, times)
        for zl in (0, 1):
            for name in ("pupil_diam", "pupil_pos", "blink", "facial_mov", "whisker_pos"):
                np.testing.assert_array_equal(rd[zl, 0][name + side], getattr(want, name)[:, zl::2])
                assert rd[zl, 1][name + side].shape == (0, 0)  # not the video of the experiment before
    assert rd[0, 0].pupil_diam.shape == (1, 6) and rd[0, 0].pupil_pos.shape == (2, 6)
    # by hand: which image was the closest one to each frame of the first layer
    image = [int(np.argmin(np.abs(np.r_[32 + 50 * np.arange(20), ws.aux_data.shape[1] // 2 + 32 + 50 * np.arange(20)] - t)))
             for t in ws.frame_times[::2]]
    np.testing.assert_array_equal(rd[0, 0].whisker_pos, [[10 + k % 20 for k in image], [20 + k % 20 for k in image]])
    # lick: brightness of the lowest 31 rows at the frames of the layer, in both stacks
    bright, dark = (10 * 255 + 21 * 10) / 31, 10
    opened = [30, ws.aux_data.shape[1] // 2 + 30]
    ltimes = np.concatenate([o + 50 * np.arange(20) for o in opened])
    for zl in (0, 1):
        near = [int(np.argmin(np.abs(ltimes - t))) % 20 for t in ws.frame_times[zl::2]]
        np.testing.assert_allclose(rd[zl, 0].lick, [[dark if k % 3 else bright for k in near]])
    assert rd[0, 1].lick.shape == (0, 0)


def test_metafile_with_a_too_small_eye_video(cameras):
    folder, raw, adir, el, _ = cameras
    for sid in (800, 801):
        eye_video(folder / f"S1-T{sid}.eye", np.zeros((20, 30, 5)), 0)
    with pytest.raises(ValueError, match="ExpID 800, .eye: idata must be at least 50 x 50"):
        generate_proj_meta("PRJ", 1, exp_log=el, adata_dir=adir, raw_data_dir=raw,
                           file_types=["525.ini", ".lvd", ".eye"], chans_to_include=[0])


def test_lick_functions():
    aux = np.zeros((1, 100))
    aux[0, 10:50] = aux[0, 60:90] = 5
    lmeta = np.array([[0.0] * 3, [1000, 1010.6, 1020.2], [0] * 3, [0] * 3])
    # MATLAB: sample 10 is the last closed one
    np.testing.assert_array_equal(get_lick_times(lmeta, aux[:, :55], scan_rate=1000), [10, 21, 30])
    np.testing.assert_array_equal(get_lick_times(lmeta, aux[:, :55], scan_rate=2000), [10, 31, 50])
    np.testing.assert_array_equal(get_lick_times(lmeta, aux, [2, 1], scan_rate=1000), [10, 21, 60])
    with pytest.raises(ValueError, match="2 shutter openings in the aux data for 1 stack"):
        get_lick_times(lmeta, aux, scan_rate=1000)
    with pytest.raises(ValueError, match="shutter"):
        get_lick_times(lmeta, np.zeros((1, 100)), scan_rate=1000)
    with pytest.raises(ValueError, match="31 rows"):
        lick_times_video(np.zeros((30, 5, 2)))


def test_spines(tmp_path):
    adir = tmp_path / "adata"
    (adir / PI / MOUSE).mkdir(parents=True)
    for exp in (900, 901):
        save_mat(adir / PI / MOUSE / f"Adata-S1-T{exp}.mat",
                 {"spiny_regions": _cell(np.array([[1.0, 2.0]]), np.array([[3.0, 4.0]])),
                  "spines": _cell(np.array([[5.0]]), np.zeros((0, 0))),
                  "dendrite": _cell(np.array([[6.0]]), np.array([[7.0]])),
                  "spine_tracking": _cell(np.array([[1.0, 0.0]]), np.zeros((0, 0))),
                  "dendrite_length": _cell(np.array([[12.5]]), np.array([[3.0]]))})
    el = exp_log([900, 901], [900, 901])
    meta_info = [["ExpID", "timepoint"], [900, "-48h"], [901, "+24h"]]
    pm = generate_proj_meta("PRJ", 1, exp_log=el, adata_dir=adir, meta_info=meta_info,
                            meta_info_columns=["timepoint", "missing"], uuid="u")
    site = pm[0, 0]
    assert site.exp_type == 6 and site.nbr_spiny_regions == 2 and site.rd.shape == (2, 2)
    r = site.rd[0, 0]
    assert r.timepoint == "-48h"  # the MetaInfo column overwrites the timepoint number, as in MATLAB
    np.testing.assert_array_equal(r.spines, [[5.0]])
    np.testing.assert_array_equal(r.spine_tracking, [[1.0, 0.0]])
    assert site.rd[1, 0].spines.shape == (0, 0)
    assert site.rd[0, 1].spine_tracking.shape == (0, 0) and site.rd[0, 1].timepoint == "+24h"


def test_short_pulses_are_kept(tmp_path, fakes):
    raw, adir = tmp_path / "raw", tmp_path / "adata"
    folder = raw / PI / MOUSE
    folder.mkdir(parents=True)
    (adir / PI / MOUSE).mkdir(parents=True)
    n_frames, sids = 8, [800, 801]
    for sid in sids:
        g = galvo(n_frames)
        opto = np.zeros(g.size)
        opto[[2, g.size - 2]] = 5  # before the first and after the last frame
        opto[500:510] = 5
        write_lvd(folder / f"S1-T{sid}.lvd", np.vstack((opto, g, opto)))  # the third channel is not one of pulses
        write_ach(folder / f"S1-T{sid}.ach", ["Opto", "FrameGalvo", "GratID"])
        with open(folder / f"S1-T{sid}_ch525.bin", "wb") as fh:
            fh.write(np.array([4, 3], "<i2").tobytes())
            fh.write(np.zeros(n_frames * 12, "<i2").tobytes())
    (folder / "S1-T800_ch525.ini").write_text("[main]\npiezo.nbrlayers = 2\n")
    layers = [struct_array([MatStruct(indices=np.array([[1.0, 2.0]]), activity=np.arange(n_frames, dtype=float).reshape(-1, 1) + 1)])
              for _ in range(2)]
    save_mat(adir / PI / MOUSE / "Adata-S1-T800.mat",
             {"ROIs": _cell(*layers), "template": _cell(*[np.ones((4, 3))] * 2), "act_map": _cell(*[np.zeros((4, 3))] * 2),
              "dx": _cell(*[np.zeros((1, n_frames))] * 2), "dy": _cell(*[np.zeros((1, n_frames))] * 2),
              "nbr_frames": np.full((1, 2), float(n_frames)), "fnames": _cell(*[f"data\\S1-T{s}_ch525.bin" for s in sids])})
    pm = generate_proj_meta("PRJ", 1, exp_log=exp_log(sids, [800, 800]), adata_dir=adir, raw_data_dir=raw,
                            file_types=["525.ini", ".lvd", ".ach"], chans_to_include=["Opto", "GratID"])
    start = galvo(n_frames).size
    assert pm[0, 0].rd.shape == (2, 1)
    for rd in pm[0, 0].rd[:, 0]:
        assert rd.Opto.dtype == np.float32 and rd.Opto.shape == rd.GratID.shape == rd.frame_times.shape == (1, n_frames)
        first = [int(np.flatnonzero(rd.frame_times[0] > at + 500)[0]) for at in (0, start)]  # one pulse per stack, in both layers
        assert np.flatnonzero(rd.Opto[0]).tolist() == first and set(rd.Opto[0, first]) == {5}
        at = rd.frame_times[0].astype(int) - 1
        np.testing.assert_array_equal(rd.GratID[0], np.isin(at % start, range(500, 510)) * 5)


def test_fields_of_the_experiments(tmp_path):
    adir = tmp_path / "adata"
    (adir / PI / MOUSE).mkdir(parents=True)
    for exp in (900, 901):
        save_mat(adir / PI / MOUSE / f"Adata-S1-T{exp}.mat",
                 {"spiny_regions": _cell(np.array([[1.0, 2.0]])), "spines": _cell(np.array([[5.0]])), "dendrite": _cell(np.array([[6.0]])),
                  "spine_tracking": _cell(np.array([[1.0, 0.0]])), "dendrite_length": _cell(np.array([[12.5]]))})
    el = exp_log([900, 901], [900, 901])

    def rd(fields):
        return generate_proj_meta("PRJ", 1, exp_log=el, adata_dir=adir, exp_fields=fields)[0, 0].rd[0]

    first, second = rd({900: {"drug": "CNO", "dose": 1.5}})
    assert (first.drug, first.dose, first.timepoint) == ("CNO", 1.5, 1)
    assert second.drug == "" and np.isnan(second.dose) and second.timepoint == 2
    first, second = rd({900: {}, 901: {"timepoint": 7.0}})  # filled in for one: no mixture with the count
    assert np.isnan(first.timepoint) and second.timepoint == 7
    first, second = rd({900: {"timepoint": np.nan}, 901: {"timepoint": float("nan")}})
    assert (first.timepoint, second.timepoint) == (1, 2)
    with pytest.raises(ValueError, match="of its own that are called spines"):
        rd({900: {"spines": 1.0}})


def test_a_field_with_the_name_of_an_aux_channel():
    from calliopy.projmeta._generate import _ExpFields

    fields = _ExpFields({10: {"Running": 1.0}}, [10])
    r = MatStruct(timepoint=1)
    r.update(fields[10])
    fields.check(10, r)
    r["Running"] = np.zeros(3)
    with pytest.raises(ValueError, match="both called Running"):
        fields.check(10, r)
