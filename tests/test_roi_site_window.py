"""The window in which the cells of a site are selected on all of its days, on made-up images."""

from __future__ import annotations

import numpy as np
import pytest

from qt_helpers import FakeDialogs, qt  # isort: skip
from PySide6.QtWidgets import QLabel  # isort: skip
from test_roi_site import (  # noqa: F401
    GONE_AFTER,
    RADIUS,
    H,
    W,
    centers,
    files,
    first_roi,
    made,
    moved,
    with_activity,
)

from calliopy.io import read_history
from calliopy.roiquest import _site
from calliopy.roiquest._site_window import ALL, PARTIAL, SiteWindow

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def word(win) -> str:
    return win.state.findChild(QLabel).text()


@pytest.fixture
def open_site(files, monkeypatch):  # noqa: F811
    monkeypatch.setattr(_site, "USUAL_DIAMETER", 2 * RADIUS / H)
    windows = []

    def fn(shown=None, **kwargs):
        dialogs = kwargs.pop("dialogs", None) or FakeDialogs()
        windows.append(SiteWindow(files, shown, dialogs=dialogs, threaded=False, **kwargs))
        return windows[-1]

    yield fn
    for w in windows:
        if w.exists():
            w.dialogs.q["ROIs"] = "Do not save"
            w.close()
    qt.application().processEvents()


def test_take_the_suggestions_check_and_save(open_site, files):  # noqa: F811
    win = open_site()
    assert win.pages.currentIndex() == 0 and word(win) == "Saved"
    offered = win._offered()
    assert len(offered) > 0.8 * len(centers()) and win.take_button.isEnabled()
    win.amount._box.setValue(10)
    assert len(win._offered()) <= len(offered)
    win.amount._box.setValue(50)
    win.take_suggested()
    cells = win.site.cells[0]
    assert len(cells) == len(offered) and word(win) == "Not saved"
    win.show_page(1)
    k = win.site.cell_at(0, 0, *moved(0)[GONE_AFTER])
    assert k in win.rows and win.tiles[win.rows.index(k)][1]._here is False
    win.grab()  # draws the small images
    while win.rows:
        win.row_right()
    assert not any(any(c.doubts()) for c in win.site.cells[0]) and "Nothing" in win.row_text.text()
    win.which.setCurrentIndex(win.which.findText(PARTIAL))
    win.list_rows()
    assert k in win.rows
    win.save()
    assert word(win) == "Saved" and first_roi(files[1][1], k)["present"] == 0
    assert read_history(files[1][1])[-1].step == "Select ROIs" and len(win.backups) == 3
    again = open_site()
    assert again.site.counts() == win.site.counts() and again.pages.currentIndex() == 0


def test_click_choose_change_delete_undo(open_site):
    win = open_site()
    win.amount._box.setValue(0)  # nothing suggested: the click finds the outline
    r, c = centers()[5]
    win.click(r, c)
    assert len(win.site.cells[0]) == 1 and win.chosen == {0} and "Cell 1" in win.cell_text.text()
    n = len(win.site.cells[0][0].pixels[0])
    win.resize_cell(1)
    assert len(win.site.cells[0][0].pixels[0]) > n
    win.toggle_here()
    assert win.site.cells[0][0].here == (False, True, True)
    win.tag_box.setCurrentIndex(3)
    win.tag()
    assert win.site.cells[0][0].tag == 3
    win.click(*centers()[6])
    win.click(r, c, True)
    assert win.chosen == {0, 1}
    win.delete()
    assert not win.site.cells[0]
    win.undo()
    assert len(win.site.cells[0]) == 2
    win.redo()
    assert not win.site.cells[0]
    win.click(1, 1)  # nothing there
    assert not win.site.cells[0]


def test_put_a_cell_to_its_place_on_one_day(open_site):
    win = open_site()
    win.click(*centers()[5])
    win.show_page(1)
    win.which.setCurrentIndex(win.which.findText(ALL))
    win.list_rows()
    r, c = moved(2)[5] + 4
    win.put(0, 2, r, c)
    assert np.abs(win.site.cells[0][0].center(2) - (r, c)).max() <= 1
    win.toggle_day(0, 2)
    assert win.site.cells[0][0].here == (True, True, False)


def test_a_layer_and_day_are_shown(open_site, files):  # noqa: F811
    win = open_site()
    win.take_suggested()
    win.save()
    win = open_site(files[2][0])
    assert win.day == 2 and "Day 3" in win.picture.layout().itemAt(0).widget().text()


def test_saving_says_what_is_lost_and_can_be_refused(open_site, files):  # noqa: F811
    win = open_site()
    win.click(*centers()[5])
    win.save()
    for _, p in files:
        with_activity(p)
    win = open_site(dialogs=FakeDialogs(q={"Save ROIs": "Cancel"}))
    win.click(*centers()[6])
    win.save()
    assert win.dialogs.calls[-1][:2] == ("questdlg", "Save ROIs") and word(win) == "Not saved"
    asked = []
    win.may_save = lambda ids: asked.append(ids) or False
    win.save()
    assert asked == [[50, 51, 52]] and "activity" in first_roi(files[0][1])
    win.dialogs.q["ROIs"] = "Cancel"
    assert not win.close() and win.exists()


def test_an_error_stays_on_the_window(open_site):
    def broken(*_):
        raise OSError("disk full")

    win = open_site(write=broken)
    win.click(*centers()[5])
    win.dialogs.q["Save ROIs"] = "Save"
    win.save()
    assert word(win) == "Not saved" and win.site.unsaved
    assert "disk full" in win.problems.findChild(QLabel).text() and not win.problems.isHidden()
