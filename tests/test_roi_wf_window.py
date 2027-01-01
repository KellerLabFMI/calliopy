"""The window in which the ROIs of a widefield site are placed, on made-up images."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from qt_helpers import FakeDialogs, qt  # isort: skip
from PySide6.QtWidgets import QLabel
from test_roiquest_data import WF_REF, adata_path, explog, make_roi_template, make_wf1

from calliopy.app._widefield import read_adata_tform
from calliopy.io import MatStruct, load_mat, update_mat
from calliopy.roiquest._session import EEG_RING_TEMPLATE_FILE
from calliopy.roiquest._wf_window import WidefieldSite, WidefieldWindow

SHIFT = np.array([[1.0, 0.0, 4.0], [0.0, 1.0, 3.0], [0.0, 0.0, 1.0]])  # 4 columns, 3 rows
OK, FAILED = (MatStruct(status=s, activity_calculated=np.float64(1)) for s in ("OK", "FAILED"))


@pytest.fixture
def folder(tmp_path):
    make_wf1(adata_path(tmp_path, 5), rois=False)
    make_wf1(adata_path(tmp_path, 6), rois=False, extra={"tform": SHIFT, "registration_parameters": OK})
    make_wf1(adata_path(tmp_path, 7), rois=False, extra={"tform": np.zeros((0, 0)), "registration_parameters": FAILED})
    make_roi_template(tmp_path / "grid.mat")
    return tmp_path


@pytest.fixture
def open_site(folder):
    log = explog([(5, 5), (6, 5), (7, 5), (8, 5)])  # 8 has no adata file
    windows = []
    qt.settings("roiquest").clear()

    def fn(**kwargs):
        dialogs = kwargs.pop("dialogs", None) or FakeDialogs()
        dialogs.askopenfilename = lambda *a, **k: str(folder / "grid.mat")
        windows.append(WidefieldWindow(lambda: WidefieldSite(adata_path(folder, 5), log, folder, read_adata_tform), dialogs=dialogs,
                                       **{"threaded": False, **kwargs}))
        return windows[-1]

    yield fn
    for w in windows:
        if w.exists():
            w.dialogs.q["RoiQuest"] = "Do not save"
            w.close()


def word(win) -> str:
    return win.state.findChild(QLabel).text()


def stored(folder, e):
    m = load_mat(adata_path(folder, e))
    return [r["indices"] for r in m["ROIs"].ravel()[0].ravel()] if "ROIs" in m else None


def test_two_clicks_place_the_rois_on_all_days(open_site, folder):
    win = open_site()
    assert win.site.exp_ids == [5, 6, 7] and "first point" in win.prompt.text() and not win.save_button.isEnabled()
    win.choose_template()
    assert "bregma" in win.prompt.text()
    win.click(*WF_REF[0])
    assert "lambda" in win.prompt.text()
    win.click(*WF_REF[1])
    a, = win.site.outlines(5)
    b, = win.site.outlines(6)
    assert np.allclose(b.mean(0) - a.mean(0), (-3, -4), atol=0.6)  # tform maps the day onto the first one
    assert not win.site.outlines(7) and "Not registered" in win.days[7][1].text()
    win.grab()
    # a third click corrects the nearer point
    win.click(WF_REF[1][0] + 4, WF_REF[1][1])
    assert win.site.points[0] == WF_REF[0] and win.site.points[1] == (WF_REF[1][0] + 4, WF_REF[1][1])
    assert word(win) == "Not saved"
    win.save()
    assert not win.exists()  # it closes when everything is saved
    assert word(win) == "Saved" and stored(folder, 7) is None and len(stored(folder, 5)) == len(stored(folder, 6)) == 3
    assert not list(folder.rglob("*backup*"))
    # opened again: what is in the files; the template is remembered, but changes nothing by itself
    again = open_site()
    assert word(again) == "Saved" and again.site.template is None
    assert np.array_equal(again.site.outlines(6)[0], win.site.outlines(6)[0])


def test_a_new_day_gets_the_rois_and_the_others_stay(open_site, folder):
    win = open_site()
    win.choose_template()
    for p in WF_REF:
        win.click(*p)
    win.save()
    make_wf1(adata_path(folder, 8), rois=False, extra={"tform": SHIFT, "registration_parameters": OK})
    win = open_site()
    assert win.site.to_save() == [8] and win.save_button.isEnabled() and win.site.outlines(8)
    win.save()
    assert len(stored(folder, 8)) == 3


def test_lost_activity_is_asked_about(open_site, folder):
    win = open_site()
    win.choose_template()
    for p in WF_REF:
        win.click(*p)
    win.save()
    rois = load_mat(adata_path(folder, 6))["ROIs"]
    for r in rois.ravel()[0].ravel():
        r["activity"] = np.ones((4, 1))
    update_mat(adata_path(folder, 6), {"ROIs": rois})
    win = open_site(dialogs=FakeDialogs(q={"Save ROIs": "Cancel", "RoiQuest": "Cancel"}))
    win.choose_template()
    assert win.site.to_save() == []  # the same place
    win.again()
    for p in WF_REF:
        win.click(p[0] + 5, p[1])
    win.save()
    assert win.dialogs.calls[-1][1] == "Save ROIs" and "6" in win.dialogs.calls[-1][1] + str(win.site.to_save())
    assert not win.close()
    win.dialogs.q["Save ROIs"] = "Save"
    win.save()
    m = load_mat(adata_path(folder, 6))
    assert "activity" not in m["ROIs"].ravel()[0].ravel()[0] and float(np.ravel(m["registration_parameters"]["activity_calculated"])[0]) == 0


def test_the_eeg_template_is_left_to_roiquest(open_site, folder):
    make_roi_template(folder / EEG_RING_TEMPLATE_FILE)
    win = open_site()
    win.dialogs.askopenfilename = lambda *a, **k: str(folder / EEG_RING_TEMPLATE_FILE)
    win.choose_template()
    assert win.site.template is None and "cannot be used here" in win.problems.findChild(QLabel).text()


def test_an_error_stays_on_the_window(open_site, folder):
    adata_path(folder, 5).unlink()
    win = open_site()
    assert "Opening the site" in win.problems.findChild(QLabel).text()
    win.save()


def _wait(win, until) -> None:
    end = time.monotonic() + 20
    while not until():
        assert time.monotonic() < end
        qt.application().processEvents()


def test_reading_placing_and_saving_do_not_hold_the_window(folder):
    qt.settings("roiquest").clear()
    go = threading.Event()
    log = explog([(5, 5), (6, 5)])
    win = WidefieldWindow(lambda: go.wait(20) and WidefieldSite(adata_path(folder, 5), log, folder, read_adata_tform), dialogs=FakeDialogs())
    assert win.site is None and "being read" in win.prompt.text() and word(win) == "Opening the site"  # it is there before the site is read
    win.choose_template()
    win.click(1, 1)
    win.save()
    go.set()
    _wait(win, lambda: win.site is not None)
    site = win.site
    place, held = site.calculate, threading.Event()
    site.calculate = lambda *a: held.wait(20) and place(*a)
    win.use_template(folder / "grid.mat")
    _wait(win, lambda: not win._waiting)
    for p in WF_REF:
        win.click(*p)
    assert word(win) == "Placing the ROIs" and not win.save_button.isEnabled() and len(site.points) == 2
    win.click(WF_REF[1][0] + 4, WF_REF[1][1])  # while the first place is calculated: the last click counts
    held.set()
    _wait(win, lambda: not win._waiting)
    assert site.to_save() == [5, 6] and word(win) == "Not saved"
    row = WF_REF[1][0] + 4
    assert float(np.ravel(site.rois(5)[1]["indices"])[0]) == row + 1 + WF_REF[1][1] * site.images[5].shape[0]
    win.save()
    assert not win.isEnabled() and not win.close()
    _wait(win, lambda: not win.exists())
    assert len(stored(folder, 5)) == len(stored(folder, 6)) == 3


def test_a_point_that_leaves_the_image_of_a_day_gives_no_rois(open_site, folder):
    win = open_site()
    win.choose_template()
    win.click(1, 1)
    win.click(30, 30)
    assert "out of the border" in win.problems.findChild(QLabel).text() and win.site.to_save() == []
    win.again()
    for p in WF_REF:
        win.click(*p)
    assert win.site.to_save() == [5, 6]
