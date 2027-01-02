"""A widefield recording with two cameras and two stacks, from the raw files to the merged dataset, with everything stored as the
recording program and calliopy store it: what one step writes, the next one reads from the file."""

from datetime import datetime, timedelta

import h5py
import numpy as np
import pytest
from qt_helpers import errors
from test_app_metafile_tab import Client, Saves, answer_all, open_tab  # noqa: F401  (fixture)
from test_app_session import _exp_log
from test_projmeta_generate import write_ach, write_lvd
from test_widefield_registration import blobs, pco_header, stack

from calliopy.app import Site
from calliopy.app import _widefield as kw
from calliopy.app._widefield import read_adata_tform
from calliopy.io import load_metafile, update_mat
from calliopy.roiquest._templates_window import templates_dir
from calliopy.roiquest._wf_window import WidefieldSite

H, W, RATE, PERIOD = 110, 120, 1000, 20  # aux samples per second, and per image
LEAD = 100  # samples before the first image
IMAGES = {34: 150, 35: 130}  # of each stack
START = datetime(2026, 12, 31, 23, 59, 58, 250_000)  # goes on after midnight, in another year
NAMES = ["Shutter", "CamExp", "VisualFlow", "Running", "AirPuff", "470_LED", "565_LED", "Sync_LED"]


def brightness(sid, n):
    """Of each image, the same for both cameras."""
    return np.random.default_rng(sid).uniform(0.5, 2, n)


def write_stack(folder, sid, n, first, lost=()):
    aux = np.zeros((len(NAMES), LEAD + n * PERIOD + 100))
    aux[0, LEAD - 10 : LEAD + n * PERIOD + 5] = 1
    for k in range(n):
        aux[1, LEAD + k * PERIOD : LEAD + k * PERIOD + 18] = 5
    aux[2:4] = np.linspace(-9, 9, aux.shape[1])
    aux[5, LEAD - 20 :], aux[6, LEAD - 20 :] = 5, 2.7
    aux[7, LEAD + 30 * PERIOD + 4 : LEAD + 30 * PERIOD + 9] = 5  # shorter than an image, after number 30
    write_lvd(folder / f"S1-T{sid}.lvd", aux, RATE)
    write_ach(folder / f"S1-T{sid}.ach", NAMES, RATE)
    for c, name in enumerate(("ch525", "ch610")):
        images = stack(blobs(H, W, seed=3 + c), n=n, seed=sid)
        images = np.round(images * brightness(sid, n)).astype(np.uint16)
        taken = range(n) if c == 0 else [k for k in range(-1 if -1 in lost else 0, n) if k not in lost or k < 0]
        with open(folder / f"S1-T{sid}_{name}.wid", "wb") as f:
            for i, k in enumerate(taken):
                flat = images[:, :, max(k, 0)].ravel(order="F")
                flat[:14] = pco_header(i + 1, first + timedelta(milliseconds=PERIOD * k, microseconds=c * 7 + k % 3))
                f.write(np.array([H, W], "<u2").tobytes() + flat.astype("<u2").tobytes())
        (folder / f"S1-T{sid}_{name}.wii").write_bytes(
            f"[widefield config]\r\nFrameRate = {1000 / PERIOD:g}\r\nExpTime (90% duty cycle) = 18\r\nFrame_lines = {W}\r\n".encode("ascii"))


@pytest.fixture(params=[(), (0,), (40, 41), (149,), (-1,)], ids=["same", "first", "two in the middle", "last", "one more at the beginning"])
def recorded(tmp_path, request):
    """``lost``: the images that the second camera does not have in the first stack. -1: it has one before the first."""
    lost = request.param
    folder = tmp_path / "raw" / "usera" / "AA_1"
    folder.mkdir(parents=True)
    (tmp_path / "adata").mkdir()
    table = _exp_log()
    row = int(np.flatnonzero(table["expid"] == 10)[0])
    table = {k: v[[row, row]] for k, v in table.items()}
    table["stackid"], table["expid"], table["siteid"] = np.array(list(IMAGES)), np.array([34, 34]), np.array([34, 34])
    table["expgroupcode"][:], table["rawdatastatus"][:] = "3", np.nan
    for i, (sid, n) in enumerate(IMAGES.items()):
        write_stack(folder, sid, n, START + timedelta(seconds=i * 60), lost if i == 0 else ())
    client = Client(table)
    site = Site(tmp_path / "raw", tmp_path / "adata", connection=client, saves=Saves(client))
    site.lost = lost
    return site


@pytest.mark.filterwarnings("ignore:ROI at position", "ignore:ExpID 34. ROIs numbers")  # the grid is larger than the image
@pytest.mark.parametrize("stored", [True, False], ids=["times in adata", "times in raw files"])
def test_from_the_raw_files_to_the_merged_dataset(recorded, open_tab, stored, caplog):  # noqa: F811
    path = kw.register_wid_exp(recorded, 34)
    template = templates_dir() / "Grid_whole_cortex_based_on_lambda-bregma.mat"
    site = WidefieldSite(path, recorded.exp_log_of_project("PRA"), recorded.adata_dir, read_adata_tform)
    site.new, site.changed = site.calculate(template, [(30.0, 60.0), (80.0, 60.0)]), True
    assert site.save(update_mat) == [34]
    kw.calc_widefield_act_exp(recorded, 34)

    if not stored:  # as in files from before calliopy saved these times
        with h5py.File(path, "r+") as f:
            del f["meta_info_ch610"]
    tab = open_tab(recorded)
    asked = answer_all(tab, "a test")
    tab.on_new()
    assert not errors(tab.win), tab.win.dialogs.calls
    types, channels = asked[2][1]
    assert types.chosen == [".ach", ".lvd", "525.wii", "610.wii"] and "CamExp" in channels.chosen
    rd = load_metafile(recorded.adata_dir / "_metaData" / "PRA_M0001.h5")[0, 0].rd[0, 0]
    second = LEAD + IMAGES[34] * PERIOD + 100  # samples of the first stack
    times = np.concatenate([LEAD + start + PERIOD * np.arange(n) for start, n in zip((0, second), IMAGES.values())])
    np.testing.assert_array_equal(np.ravel(rd.frame_times), times)
    np.testing.assert_array_equal(np.ravel(rd.nbr_frames), list(IMAGES.values()))
    assert np.ravel(rd.frame_rate_hz) == 1000 / PERIOD
    assert rd.act_ch525.shape == (rd.ROIinfo.size, 280) and rd.Running.shape == (1, 280)
    assert rd.act_ch610.shape == rd.act_ch525.shape
    assert np.allclose(rd.Z565_LED, 2.7) and np.flatnonzero(np.ravel(rd.Sync_LED) > 2).tolist() == [31, IMAGES[34] + 31]
    truth = np.concatenate([brightness(sid, n) for sid, n in IMAGES.items()])
    assert np.corrcoef(rd.act_ch525[400], truth)[0, 1] > 0.99
    lost = [k for k in recorded.lost if k >= 0]
    for k in lost:
        truth[k] = truth[k - 1] if k else truth[1]
    assert np.corrcoef(rd.act_ch610[400], truth)[0, 1] > 0.99
    if recorded.lost or stored:
        assert np.ravel(rd.filled_frames_ch610).tolist() == [k + 1 for k in lost]
    assert "Activity has not been calculated" not in caplog.text
    assert ("ch525 has 150 images and ch610" in caplog.text) == bool(recorded.lost)
