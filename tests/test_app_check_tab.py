"""The page To check of the calliopy window."""

import numpy as np
import pytest
from qt_helpers import FakeDialogs, errors, process
from test_app_chain import good  # noqa: F401 - a fixture
from test_app_twophoton import _rois, site  # noqa: F401 - a fixture

from calliopy.app import SaveReport, _chain, _regcheck, run
from calliopy.io import MatStruct, load_mat, write_adata


@pytest.fixture
def window(site):  # noqa: F811
    wins = []
    site.exp_log()["rawdatastatus"][:] = np.nan

    def make(q=None, user="usera"):
        win = run(site, block=False, dialogs=FakeDialogs(q), threaded=False)
        wins.append(win)
        if user:
            win.user_box.set_text(user)
            win.on_user()
            win.wait()
        process()
        win._poll()
        return win

    yield make
    for w in wins:
        w.close()


def test_there_is_no_page_without_automatic_steps(window):
    assert window().check_tab is None


def test_a_doubtful_registration_and_then_the_rois(site, good, window, monkeypatch):  # noqa: F811
    site.exp_log()["rawdatastatus"][:] = np.nan
    good.update(kind="dim", text="The images are too dim")
    _chain.run_chain(site, [10], quiet=0)
    win = window()
    tab = win.check_tab
    assert "to check" in win._notices  # a line says that something waits
    win.tabs.setCurrentWidget(tab)
    win._poll()
    assert "to check" not in win._notices and len(tab.entries) == 1
    assert "Exp 10" in tab.list.texts()[0] and tab.text.text() == "The images are too dim"
    assert tab.open_button.text() == "Check registration" and tab.good_button.isVisibleTo(tab)
    tab.open_button.click()
    assert win.registration.current == 10
    win.registration.close()
    tab.good_button.click()
    assert [e.step for e in tab.entries] == ["cells"] and not tab.good_button.isVisibleTo(tab)
    opened = []
    monkeypatch.setattr(win, "on_roi_data", lambda: opened.append(win.session.selected_exp_ids.tolist()))
    tab.open_button.click()
    process()
    assert opened == [[10]] and win.tabs.currentIndex() == 0 and errors(win) == []
    write_adata(site.adata_path(10), {"ROIs": _rois()}, "Save ROIs")
    tab.reload()
    assert tab.entries == [] and "No experiment of usera waits" in tab.count.text()


def test_the_registration_that_was_calculated_is_shown(site, good, window, monkeypatch):  # noqa: F811
    site.exp_log()["rawdatastatus"][:] = np.nan
    good.update(kind="fix", text="Layer 1: 3 frames jump")

    def better(site_, check, plan, **_):
        images = MatStruct(dx=check.dx, dy=check.dy, template=check.template, act_map=check.act_map)
        return _regcheck.NewRegistration([d + 1 for d in check.dx], check.dy, images, _regcheck.Averaging(False, 1), np.ones((2, 2)),
                                         ({}, {5: [1.0, 1.0]}))

    monkeypatch.setattr(_regcheck, "register_robust", better)
    _chain.run_chain(site, [10], quiet=0)
    win = window()
    old = np.ravel(np.ravel(load_mat(site.adata_path(10))["dx"])[0])
    win.check_tab.reload()
    win.check_tab.on_open()
    reg = win.registration
    assert reg.two_photon.save_button.isVisibleTo(reg.two_photon)
    reg.save_new(10)
    np.testing.assert_array_equal(np.ravel(np.ravel(load_mat(site.adata_path(10))["dx"])[0]), old + 1)
    assert reg.new == {}
    win.check_tab.reload()
    assert [e.step for e in win.check_tab.entries] == ["cells"]
    # one that is kept in a file is not lost with the window: no question
    reg.close()
    assert win.dialogs.kinds("questdlg") == []


def test_problems_and_results(site, good, window, monkeypatch):  # noqa: F811
    site.exp_log()["rawdatastatus"][:] = np.nan
    saved = []

    class Saves:
        def set_raw_data_status(self, form, *, dry_run):
            if not dry_run:
                saved.append(form["status"])
            return SaveReport(changes=("something",), saved=not dry_run)

    site.saves = Saves()
    _chain.run_chain(site, [10], quiet=0)
    write_adata(site.adata_path(10), {"ROIs": _rois()}, "Save ROIs")
    _chain.run_chain(site, [10], quiet=0)
    monkeypatch.setitem(_chain._RUN, "register", lambda *_: 1 / 0)
    for _ in range(2):
        _chain.run_chain(site, [20], quiet=0)
    win = window({"Save checks": "Save"})
    tab = win.check_tab
    assert [e.exp_id for e in tab.entries] == [20] and "division" in tab.text.text()
    assert "1 passed" in tab.checks_text.text()
    tab.save_button.click()
    assert saved == [{10: 1}] and tab.checks_text.text() == "All are saved." and errors(win) == []
    tab.again_button.click()
    assert tab.entries == []
