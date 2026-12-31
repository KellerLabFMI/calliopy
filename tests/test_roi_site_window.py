
"""The window in which the cells of a site are selected on all of its days, on made-up images."""

from __future__ import annotations

import shutil
import time

import numpy as np
import pytest

from qt_helpers import FakeDialogs, qt  # isort: skip
from PySide6.QtCore import QPoint, Qt  # isort: skip
from PySide6.QtTest import QTest  # isort: skip
from PySide6.QtWidgets import QLabel  # isort: skip
from test_roi_site import (  # noqa: F401
    GONE_AFTER,
    NEW_FROM,
    RADIUS,
    H,
    W,
    cell,
    centers,
    files,
    first_roi,
    image,
    made,
    moved,
    with_activity,
)

from calliopy.io import read_history, update_mat
from calliopy.roiquest import _persist, _site
from calliopy.roiquest._site_window import ALL, MIXED, PARTIAL, SiteWindow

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
            w.dialogs.q["RoiQuest"] = "Do not save"
            w.close()
    qt.application().processEvents()


def test_the_kinds_of_outlines_differ_in_colour(open_site):
    layers = open_site().picture.layers
    assert len({item.pen().color().name() for item in layers.values()}) == len(layers)
    assert {item.pen().style() for item in layers.values()} == {Qt.PenStyle.SolidLine}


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
    tile = win.tiles[win.rows.index(k)][1]
    assert k in win.rows and tile._here and tile._doubtful and tile._faint  # perhaps gone, but only a person says so
    win.grab()  # draws the small images
    win.say_here(k, 1, False)
    while win.rows:
        win.row_right()
    assert not any(any(c.doubts()) for c in win.site.cells[0]) and "Nothing" in win.row_text.text()
    win.which.setCurrentIndex(win.which.findText(PARTIAL))
    win.list_rows()
    assert k in win.rows
    win.save()
    assert word(win) == "Saved" and first_roi(files[1][1], k)["present"] == 0
    assert read_history(files[1][1])[-1].step == "Select ROIs" and not list(files[0][1].parent.glob("*backup*"))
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
    win.click(0, 0)  # no data there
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
    win.say_here(0, 2, False)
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
    win.dialogs.q["RoiQuest"] = "Cancel"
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


def test_the_file_from_before_is_kept_if_saving_fails(open_site, files, monkeypatch):  # noqa: F811
    folder, old = files[0][1].parent, files[1][1].read_bytes()
    win = open_site()
    win.click(*centers()[5])
    write = _persist.write_adata

    def broken(path, *args):
        write(path, *args)
        if path == files[1][1]:
            update_mat(path, {"ROIs": np.zeros((1, 1))})  # not what was to be saved

    monkeypatch.setattr(_persist, "write_adata", broken)
    win.save()
    kept, = folder.glob("*backup*")
    assert win.exists() and kept.read_bytes() == old and kept.name.startswith(files[1][1].name)
    assert kept.name in win.problems.findChild(QLabel).text()
    monkeypatch.setattr(_persist, "write_adata", write)
    shutil.copy2(kept, files[1][1])  # as a person would do it; then saving goes on
    win.save()
    assert not win.exists() and list(folder.glob("*backup*")) == [kept]  # only a person deletes it


def test_a_click_always_adds_a_cell_or_says_why_not(open_site):
    win = open_site()
    win.amount._box.setValue(0)
    r, c = centers()[5]
    far = next((r, c) for r in range(30, H - 30, 7) for c in range(30, W - 30, 7)
               if (np.hypot(*((centers() - (r, c)) * (1, H / W)).T) > 3 * RADIUS).all())
    win.click(*far)  # nothing like a cell
    assert len(win.site.cells[0]) == 1 and np.abs(win.site.cells[0][0].center(0) - far).max() < 2 * RADIUS * W / H
    assert "added" in win.reply.text()
    win.click(-5, 10)
    assert len(win.site.cells[0]) == 1 and "No cell added" in win.reply.text()
    win.click(r, c)
    assert len(win.site.cells[0]) == 2


def test_a_long_click_that_moves_a_little_is_a_click(open_site):
    win = open_site()
    for picture in (win.picture, win.second):
        view = picture._area.viewport()
        at = view.rect().center()
        got = []
        picture.clicked.connect(lambda *a, got=got: got.append(a))
        QTest.mousePress(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, at)
        QTest.qWait(600)
        QTest.mouseMove(view, at + QPoint(1, 0))
        QTest.mouseRelease(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, at + QPoint(1, 0))
        assert len(got) == 1


def test_a_cell_that_only_the_activity_map_shows_is_found_and_both_images_are_shown(open_site, files):  # noqa: F811
    r, c = centers()[NEW_FROM]  # not there on the first day
    y, x = np.mgrid[:H, :W]
    size = 1.2 * RADIUS
    for _, p in files:
        act = np.random.default_rng(0).normal(0, 0.02, (H, W)) + (((y - r) ** 2 + ((x - c) * H / W) ** 2) < size**2)
        update_mat(p, {"act_map": cell([act])})
    win = open_site()
    assert win.second.isVisibleTo(win) and np.array_equal(win.second.values, win.site.experiments[0].act_map[0])
    px = win.site.outline(0, 0, r, c)
    there = np.argwhere(((y - r) ** 2 + ((x - c) * H / W) ** 2) < size**2)
    both = len({*map(tuple, px)} & {*map(tuple, there)})
    assert both / (len(px) + len(there) - both) > 0.6
    win.kind.setCurrentIndex(win.kind.findText(MIXED))
    win.draw()
    assert np.isfinite(win.picture.values).all()
    qt.application().processEvents()
    for picture in (win.picture, win.second):  # both show the whole image, and later the same part
        shown = picture.view.viewRect()
        assert min(shown.width() / W, shown.height() / H) == pytest.approx(1, abs=0.02)
    win.second.view.scaleBy((0.5, 0.5))
    win.second.view.sigRangeChangedManually.emit([True, True])
    qt.application().processEvents()
    assert win.picture.view.viewRect().center().x() == pytest.approx(win.second.view.viewRect().center().x(), abs=1)
    assert win.picture.view.viewRect().height() == pytest.approx(win.second.view.viewRect().height(), rel=0.02)
    win.beside_box.setChecked(False)
    assert not win.second.isVisibleTo(win)


def test_draw_move_and_choose_all(open_site):
    win = open_site()
    win.pen_button.click()
    assert win.picture.view.pen and win.second.view.pen
    line = np.array([(20, 30), (20, 60), (40, 60), (40, 30)], float)
    win.picture.view.line.emit(line, True)
    px = win.site.cells[0][0].pixels[0]
    assert px.min(0).tolist() == [21, 31] or px.min(0).tolist() == [20, 30]
    assert not win.pen_button.isChecked() and not win.picture.view.pen
    before = win.site.cells[0][0]
    win.arrow(1, -2)
    after = win.site.cells[0][0]
    assert (after.pixels[0] - before.pixels[0] == (1, -2)).all() and np.array_equal(after.pixels[1], before.pixels[1])
    win.click(*centers()[5])
    win.choose_all()
    assert win.chosen == {0, 1}


def test_the_activity_of_chosen_cells(open_site, files):  # noqa: F811
    win = open_site()
    win.click(*centers()[5])
    assert not win.activity_button.isEnabled()
    win.save()
    for _, p in files:
        with_activity(p)
    win = open_site()
    win.show_page(0)
    win.choose({0})
    assert win.activity_button.isEnabled()
    win.show_activity()
    assert win.actiquest.session.roi_labels == ["1"]
    win.close()
    assert not win.actiquest.exists()


class Memory:
    def __init__(self):
        self.names = []

    def known(self, name):
        return name in self.names

    def mark(self, name):
        self.names.append(name)


def test_the_walkthrough_starts_once_and_again_by_its_button(open_site):
    seen = Memory()
    win = open_site(seen=seen)
    walk = win.walkthrough
    assert seen.names == ["roiquest"] and walk is not None
    for k in range(len(walk.steps)):
        assert walk.at == k and win.rect().contains(walk.geometry())
        win.grab()
        walk.next_button.click()
    assert win.walkthrough is None
    win = open_site(seen=seen)
    assert win.walkthrough is None
    win.walk_button.click()
    win.walkthrough.end_button.click()
    assert win.walkthrough is None and seen.names == ["roiquest"]


def test_the_window_says_what_comes_next(open_site):
    win = open_site()
    assert "Step 1" in win.guide.text()
    win.take_suggested()
    assert "Step 2" in win.guide.text() and "check the days" in win.next_button.text()
    win.next_button.click()
    assert win.pages.currentIndex() == 1 and "Step 3" in win.guide.text()
    win.rest_right()
    assert "Step 4" in win.guide.text()


def test_a_corrected_row_stays_until_the_person_says_it_is_right(open_site):
    win = open_site()
    win.take_suggested()
    win.show_page(1)
    k = next(k for k in win.rows if sum(win.site.cells[0][k].doubts()) == 1) if any(
        sum(win.site.cells[0][k].doubts()) == 1 for k in win.rows) else win.rows[0]
    at, day = win.rows.index(k), 1
    win.site._edit(0, [k], lambda c: c.changed(2, match=np.inf))  # one day is left to check
    win.refresh()
    tile = win.tiles[at][day]
    middle, before = tile._to_screen, win.site.cells[0][k].center(day)
    QTest.mouseClick(tile, Qt.MouseButton.LeftButton, pos=QPoint(tile.size_ // 4, tile.size_ // 2))
    assert win.site.cells[0][k].center(day)[1] < before[1] - 1 and tile._to_screen == middle  # the outline moves, not the image
    assert not any(win.site.cells[0][k].doubts()) and win.rows[win.row] == k and "moved on day 2" in win.did.text()
    n = len(win.site._undo)
    QTest.mouseClick(tile, Qt.MouseButton.RightButton, pos=QPoint(20, 20))
    assert len(win.site._undo) == n
    QTest.mouseClick(tile, Qt.MouseButton.LeftButton, pos=QPoint(tile.width() - 10, tile.height() - 5))
    assert win.site.cells[0][k].here[day] is False and "not there on day 2" in win.did.text() and k in win.rows
    QTest.mouseClick(tile, Qt.MouseButton.LeftButton, pos=QPoint(10, tile.height() - 5))
    assert win.site.cells[0][k].here[day] is True
    assert win.rows_widget.row == at % 8 + 1
    win.right_buttons[at % 8].click()
    assert k not in win.rows and "accepted" in win.did.text()


def test_the_window_closes_when_everything_is_saved(files, monkeypatch):  # noqa: F811
    monkeypatch.setattr(_site, "USUAL_DIAMETER", 2 * RADIUS / H)
    said = []
    win = SiteWindow(files, dialogs=FakeDialogs(), saved=said.append)
    app = qt.application()

    def wait(until):
        end = time.monotonic() + 30
        while not until() and time.monotonic() < end:
            app.processEvents()
            time.sleep(0.01)
        assert until()

    wait(lambda: win.site is not None and not win._waiting)
    win.click(*centers()[5])
    wait(lambda: not win._waiting)
    write, win.write = win.write, lambda *_: 1 / 0
    win.save()
    wait(lambda: not win._waiting)
    assert win.exists() and win.isEnabled() and not said  # not saved: it stays
    win.write = write
    win.save()
    wait(lambda: not win.exists())
    app.processEvents()
    assert len(said) == 1 and said[0].startswith("1 cell saved for exp 50, 51, 52.")


def test_delete_cell_in_a_row_deletes_it_on_all_days_and_undo_brings_it_back(open_site):
    win = open_site()
    win.take_suggested()
    win.show_page(1)
    cells = win.site.cells[0]
    win.site._edit(0, [3, 9], lambda c: c.changed(1, match=0.5))  # two more to check
    win.refresh()
    cells = win.site.cells[0]
    listed, count = [cells[k].key for k in win.rows], len(cells)
    assert len(listed) > 1
    win.drop_buttons[0].click()
    cells = win.site.cells[0]
    assert len(cells) == count - 1 and "deleted on all days" in win.did.text()
    assert [cells[k].key for k in win.rows] == listed[1:] and win.row == 0  # the others keep their order
    win.undo()
    cells = win.site.cells[0]
    assert len(cells) == count and [cells[k].key for k in win.rows] == listed and win.row == 0


def test_a_cell_that_moved_unlike_the_others_stands_out(open_site):
    win = open_site()
    win.take_suggested()
    site = win.site
    k = next(k for k, c in enumerate(site.cells[0]) if c.everywhere and not any(c.doubts()))
    usual = site.shifts(0, 1)
    assert np.abs(np.median(usual.by, axis=0)).max() < 1e-9 and not usual.odd[usual.which.index(k)]
    assert not np.any(site.shifts(0, 0).by)
    site.shift(0, [k], 1, (round(site.diameter), 0))
    moved_ = site.shifts(0, 1)
    assert moved_.odd[moved_.which.index(k)] and moved_.odd.sum() <= usual.odd.sum() + 1
    win.show_page(1)
    day = win.maps[1]
    assert not day._odd.isEmpty()
    place = moved_.place[moved_.which.index(k)]
    QTest.mouseClick(day, Qt.MouseButton.LeftButton, pos=QPoint(round(place[1] * day._scale * day._pixel), round(place[0] * day._scale)))
    assert win.rows[win.row] == k
    win.show_page(0)
    assert win.picture.arrows[0].path().isEmpty()  # the first day
    win.day_list.choose([1])
    win._day_chosen()
    assert not win.picture.arrows[1].path().isEmpty()
    win.shift_box.setChecked(False)
    assert win.picture.arrows[1].path().isEmpty()


def test_the_progress_says_what_is_missing_and_when_all_is_done(open_site):
    win = open_site()
    assert win.layer_list.words()[0] == "No cells yet" and "no cells yet in layer 1" in win.overall.text() and win.progress.value() == 0
    win.none_box.click()
    assert win.layer_list.words()[0] == "Done" and not win._open_layers()
    win.none_box.click()
    win.take_suggested()
    n = len(win.site.cells[0])
    assert f"{n} cells" in win.layer_list.texts()[0] and "to check" in win.layer_list.words()[0] and "cells to check" in win.overall.text()
    assert not win.none_box.isEnabled()
    win.show_page(1)
    win.rest_right()
    assert win.layer_list.words()[0] == "Done" and win.overall.text() == "Ready to save."
    win.save()
    assert "done and saved" in win.overall.text() and win.progress.value() == win.progress.maximum()


@pytest.fixture
def two_channels(files):  # noqa: F811
    """The second channel has every second cell more, and each recording has two files, one of them without this channel."""
    for day, (_, path) in enumerate(files):
        bright = image(day, 2)
        bright[:, : W // 2] = 200 + 10 * np.random.default_rng(day).standard_normal((H, W // 2))  # its cells are on the right only
        update_mat(path, {"template_sec": cell([np.stack([bright, np.full((H, W), np.nan)], axis=2)]), "act_map_sec": cell([image(day, 3)])})
    return files


def test_two_channels_have_the_same_cells(two_channels, open_site):
    win = open_site()
    assert win.site.n_channels == 2 and win.site.channel == 0 and win.channel_bar.isVisibleTo(win)
    first = win.picture.values.copy()
    win.click(*centers()[0])
    win.other_channel()
    assert win.look_at.text() == "Channel 2" and win.site.channel == 0 and "channel 2" in win.picture.layout().itemAt(0).widget().text()
    assert not np.array_equal(win.picture.values, first) and len(win.site.cells[0]) == 1
    win.select_on.setCurrentIndex(1)
    win.use_channel(1)
    offered = win._offered()
    assert len(offered) > 5 and np.mean([px[:, 1].mean() > W // 2 - 10 for px in offered]) > 0.8  # found on the second channel
    win.take_suggested()
    assert [c.channel for c in win.site.cells[0]] == [0] + [1] * len(offered)
    win.show_page(1)
    win.grab()
    win.rest_right()
    win.save()
    assert first_roi(two_channels[1][1], 0)["channel"] == 1 and first_roi(two_channels[1][1], 1)["channel"] == 2
    again = open_site()
    assert again.site.channel == 1 and [c.channel for c in again.site.cells[0]] == [c.channel for c in win.site.cells[0]]


def test_one_recording_without_the_second_channel(two_channels, made, open_site):  # noqa: F811
    from calliopy.io import delete_mat_variables

    delete_mat_variables(two_channels[2][1], ["template_sec", "act_map_sec"])
    win = open_site()
    assert win.site.n_channels == 1 and not win.channel_bar.isVisibleTo(win) and "second channel" in win.site.messages[0]


def test_cells_are_followed_to_a_new_day_by_the_channel_they_were_selected_on(two_channels):
    site = _site.read_site(two_channels[:2], 2 * RADIUS)
    site.channel = 1
    site.add(0, site.placed(0, 0, [p for p in site.suggest(0, 0).pixels[:5]]))
    site.save(lambda path, variables, step: update_mat(path, variables))
    new = _site.read_site(two_channels, 2 * RADIUS)
    assert (0, 0, 2, 1) in new._maps and (0, 0, 2, 0) not in new._maps and new.channel == 1
