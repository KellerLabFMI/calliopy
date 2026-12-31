"""calliopy.app: the page "Import images". The images and what imports them are made up."""

import datetime
import os

import numpy as np
import pytest
import tifffile
from explog_client import FakeClient
from qt_helpers import FakeDialogs, errors
from test_app_session import _exp_log
from test_microscopy import write_czi

from calliopy.app import SaveReport, Site, run
from calliopy.app._images_tab import as_one, parse_clock
from calliopy.microscopy import FoundImages, find_images


class Saves:
    def __init__(self, folder):
        self.folder, self.imported, self.forms, self.error = folder, {}, [], ""

    def found_images(self, user):
        if self.error:
            raise OSError(self.error)
        images, others = find_images(self.folder / user)
        return FoundImages(images, dict(self.imported), others, {"mouse": ["AA_1", "AA_2"], "project": ["PRA", "PRB"], "region": ["V1"]})

    def import_images(self, form, *, dry_run=True):
        if not dry_run:
            self.forms.append(form)
            self.imported |= {i.name: (350000 + k, True) for k, (i, _) in enumerate(form["images"])}
        return SaveReport([i.name for i, _ in form["images"]], saved=not dry_run)


@pytest.fixture
def saves(tmp_path):
    folder = tmp_path / "microscopes" / "usera"
    (folder / "AA_2").mkdir(parents=True)
    write_czi(folder / "scan1.czi")
    tifffile.imwrite(folder / "AA_2" / "x.tif", np.zeros((20, 30), np.uint8), metadata=None)
    (folder / "scan2.nd2").write_bytes(b"x")
    (folder / "notes.txt").write_bytes(b"x")
    for f in folder.rglob("*.*"):
        os.utime(f, (1.7e9, 1.7e9))
    return Saves(folder.parent)


@pytest.fixture
def tab(tmp_path, saves):
    (tmp_path / "raw").mkdir()
    (tmp_path / "adata").mkdir()
    dialogs = FakeDialogs(q={"Import images": "Import"})
    win = run(Site(tmp_path / "raw", tmp_path / "adata", connection=FakeClient(_exp_log()), saves=saves), block=False, dialogs=dialogs, threaded=False)
    win.user_box.set_text("usera")
    win.on_user()
    win.tabs.setCurrentWidget(win.images_tab)
    yield win.images_tab
    win.close()


def choose(tab, *names):
    tab.list.choose([i for i, image in enumerate(tab.shown) if image.name in names])
    tab.on_select()


def test_one_image(tab, saves):
    assert {i.name for i in tab.shown} == {"scan1.czi", "scan2.nd2", "AA_2/x.tif"}
    assert "03.11.2026 14:05" in next(t for t in tab.list.texts() if t.startswith("scan1.czi"))
    assert "1 other file, not" in tab.others.text() and ".txt" in tab.others.text()
    choose(tab, "scan1.czi")
    assert (tab.day.text(), tab.clock.text()) == ("03.11.2026", "14:05") and tab.picture._whole is not None
    tab.on_import()
    assert "mouse is missing" in tab.win.dialogs.kinds("msgbox")[0][2]
    tab.mouse.set_text("AA_1")
    tab.project.set_text("PRA")
    tab.region.set_text("V1")
    tab.on_import()
    (form,) = saves.forms
    assert [(i.name, when) for i, when in form["images"]] == [("scan1.czi", datetime.datetime(2026, 11, 3, 14, 5, 6))]
    assert (form["user"], form["mouse"], form["project"], form["region"], form["comment"]) == ("usera", "AA_1", "PRA", "V1", "")
    assert "scan1.czi" not in {i.name for i in tab.shown} and errors(tab.win) == []
    tab.all_box.click()
    assert tab.list.words()[-1] == "imported, 350000"
    choose(tab, "scan1.czi")
    assert not tab.import_button.isEnabled()


def test_an_image_without_a_time(tab, saves):
    choose(tab, "AA_2/x.tif")
    assert tab.mouse.text() == "AA_2"  # from the folder
    assert tab.day.text() == "" and "please enter it" in tab.time_note.text()
    tab.project.set_text("PRB")
    tab.region.set_text("somewhere")
    tab.on_import()
    assert "Day of imaging" in tab.win.dialogs.kinds("msgbox")[0][2] and saves.forms == []
    tab.day.set_text("01.02.2020")
    tab.clock.set_text("9:30")
    tab.on_import()
    assert saves.forms[0]["images"][0][1] == datetime.datetime(2020, 2, 1, 9, 30)


def test_several_images(tab, saves):
    choose(tab, "scan1.czi", "scan2.nd2")
    assert tab.day.isEnabled() and "scan2.nd2" in tab.time_note.text() and "scan1.czi" not in tab.time_note.text()
    for box, text in ((tab.mouse, "AA_1"), (tab.project, "PRA"), (tab.region, "V1"), (tab.day, "01.02.2020"), (tab.clock, "10:00")):
        box.set_text(text)
    assert {i.name: t.year for i, t in tab.form()["images"]} == {"scan1.czi": 2026, "scan2.nd2": 2020}
    tab.one_box.click()
    assert tab.day.text() == "03.11.2026"
    ((image, _),) = tab.form()["images"]
    assert len(image.files) == 2 and not image.linked


def test_unfinished_and_unreadable(tab, saves):
    saves.imported["scan1.czi"] = (350007, False)
    tab.reload()
    choose(tab, "scan1.czi")
    assert "not finished, 350007" in tab.list.words() and "goes on with the same stack ID, 350007" in tab.about.text()
    assert tab.import_button.isEnabled()
    saves.error = "server is off"
    tab.reload()
    assert "server is off" in errors(tab.win)[0] and tab.shown == [] and not tab.import_button.isEnabled()


def test_as_one(tmp_path):
    for name in ("a/x.tif", "b/x.tif", "b/y.tif"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(b"x")
    a, b, c = find_images(tmp_path)[0]
    assert as_one([a]) is a and as_one([a, b]).linked and as_one([a, b]).root == tmp_path and not as_one([b, c]).linked


def test_parse_clock():
    assert parse_clock("9:05") == datetime.time(9, 5)
    for text in ("", "25:00", "nine"):
        with pytest.raises(ValueError, match="hh:mm"):
            parse_clock(text)
