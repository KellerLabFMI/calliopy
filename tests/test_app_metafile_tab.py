"""calliopy.app: the Metafile tab. The ExpLog and what saves in it are made up; metafiles are real files."""

import numpy as np
import pytest
from explog_client import FakeClient
from PySide6.QtCore import QTimer
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import QApplication, QCheckBox, QPushButton
from qt_helpers import FakeDialogs, errors, process, qt
from test_app_session import _exp_log
from test_projmeta_generate import fakes, write_ach, write_lvd  # noqa: F401  (fixture)

from calliopy.app import SaveReport, Site
from calliopy.app import _window as window_module
from calliopy.app._metafile_tab import Choice, ask_choices
from calliopy.app._metafiles import NewMetafile
from calliopy.io import MatStruct, load_metafile, save_mat
from calliopy.projmeta import pm_info

ROW = {"metadataname": "PRA_1_meta.mat", "projectid": "PRA", "description": "Known\nexperiment", "recordinglocation": "V1",
       "stimulationlocation": None, "paradigm": "loops", "marker": "PV"}


class Client(FakeClient):
    def __init__(self, exp_log=None):
        super().__init__(exp_log or _exp_log())
        self.meta = [dict(ROW), {**ROW, "metadataname": "PRA_9_meta.mat", "marker": "SST"},
                     {**ROW, "metadataname": "PRC_1_meta.mat", "projectid": "PRC", "recordinglocation": "ACC"}]

    def metadata_files(self):
        return self.meta


class Saves:
    def __init__(self, client):
        self.client, self.forms, self.error = client, [], ""

    def describe_metafile(self, form, *, dry_run=True):
        self.forms.append((form, dry_run))
        if self.error:
            return SaveReport(errors=[self.error])
        if not dry_run:
            self.client.meta = [r for r in self.client.meta if r["metadataname"] != form["metadataname"]] + [dict(form)]
        return SaveReport([form["metadataname"]], saved=not dry_run)


def small_proj_meta():
    rd = MatStruct(act=np.random.default_rng(0).random((3, 50)), velM_smoothed=np.linspace(0, 1, 50)[None, :])
    site = MatStruct(animal="AA_1", ExpGroup=np.array([[10]]), Acode="1", rd=np.array([[rd]], dtype=object))
    return np.array([[site]], dtype=object)


@pytest.fixture
def site(tmp_path):
    client = Client()
    (tmp_path / "raw").mkdir()
    folder = tmp_path / "adata" / "_metaData"
    folder.mkdir(parents=True)
    for name in ("PRA_1_meta.mat", "PRB_1_meta.mat", "PRC_7_meta.mat", "XX_meta.mat"):
        save_mat(folder / name, {"proj_meta": small_proj_meta()})
    return Site(tmp_path / "raw", tmp_path / "adata", connection=client, saves=Saves(client))


@pytest.fixture
def open_tab():
    wins = []

    def make(site, q=None, project="PRA"):
        win = window_module.run(site, block=False, dialogs=FakeDialogs(q), threaded=False)
        wins.append(win)
        win.user_box.set_text("usera")
        win.on_user()
        win.project_box.set_text(project)
        win.on_project()
        win.tabs.setCurrentWidget(win.tab_frames["Metafile"])
        process()
        return win.metafile_tab

    yield make
    for w in wins:
        w.close()


def pick(tab, name):
    i = [f.name for f in tab.found.files].index(name)
    tab.list.choose([i])
    tab.on_select()


def test_the_list_shows_what_is_not_described_and_what_is_gone(open_tab, site):
    tab = open_tab(site)
    assert [(f.name, f.state) for f in tab.found.files] == [
        ("PRA_1_meta.mat", "described"), ("PRA_9_meta.mat", "no file"), ("PRB_1_meta.mat", "not described")]
    assert tab.list.words() == ["", "no file", "not described"]
    assert tab.selected.name == "PRB_1_meta.mat" and tab.boxes["projectid"].text() == "PRB"  # the first to describe
    assert tab.boxes["recordinglocation"].items() == ["ACC", "V1"]
    pick(tab, "PRA_1_meta.mat")
    assert {k: v.text() for k, v in tab.boxes.items()} == {
        "projectid": "PRA", "recordinglocation": "V1", "stimulationlocation": "", "paradigm": "loops", "marker": "PV"}
    assert tab.description.toPlainText() == "Known\nexperiment"
    assert tab.load_button.isEnabled()
    pick(tab, "PRA_9_meta.mat")
    assert not tab.load_button.isEnabled() and tab.save_button.isEnabled()


def test_describe(open_tab, site):
    tab = open_tab(site, q={"Describe metafile": "Save"})
    dialogs = tab.win.dialogs
    tab.on_save()  # nothing was typed yet
    assert "describe the experiment" in dialogs.kinds("msgbox")[-1][2] and site.saves.forms == []
    tab.on_load()
    summary = pm_info(small_proj_meta()).text
    text = tab.description.toPlainText()
    assert text.startswith("Description of experiment: \n\n---") and "3 cells" in text
    assert (site.adata_dir / "_metaData" / "pm_info" / "PRB_1_meta.txt").read_text().split() == summary.split()
    tab.description.moveCursor(QTextCursor.MoveOperation.EndOfLine)
    tab.description.insertPlainText("running mice")
    tab.boxes["marker"].set_text("a new marker")
    site.saves.error = "refused"
    tab.on_save()
    assert "refused" in errors(tab.win)[-1] and "running mice" in tab.description.toPlainText()
    site.saves.error = ""
    tab.on_save()
    form, dry_run = site.saves.forms[-1]
    assert not dry_run and form["metadataname"] == "PRB_1_meta.mat" and form["projectid"] == "PRB"
    assert form["marker"] == "a new marker" and form["description"].startswith("Description of experiment: running mice\n\n---")
    assert tab.selected.name == "PRB_1_meta.mat" and tab.selected.state == "described"
    assert "a new marker" in tab.boxes["marker"].items()


def test_loading_keeps_what_was_typed(open_tab, site):
    tab = open_tab(site)
    tab.description.appendPlainText("typed")
    tab.on_load()
    assert "typed" in tab.description.toPlainText()


def test_cell_browser_loads_only_once(open_tab, site, monkeypatch):
    shown = []

    class Window:
        pass

    monkeypatch.setattr("calliopy.viewers.run_cell_browser", lambda pm, **kw: (shown.append(pm), Window())[1])
    tab = open_tab(site)
    tab.on_browse()
    tab.on_browse()
    assert len(shown) == 2 and shown[0] is shown[1] and shown[0].shape == (1, 1)


def test_a_testing_version_changes_no_metafile(tmp_path, open_tab):
    folder = tmp_path / "adata" / "_metaData" / "pm_info"
    folder.mkdir(parents=True)
    (tmp_path / "raw").mkdir()
    save_mat(folder.parent / "PRA_1_meta.mat", {"proj_meta": small_proj_meta()})
    old = folder / "PRA_1_meta.txt"
    old.write_text("old summary")
    client = Client()
    tab = open_tab(Site(tmp_path / "raw", tmp_path / "adata", connection=client, saves=Saves(client), testing=True))
    pick(tab, "PRA_1_meta.mat")
    tab.on_load()
    assert tab.loaded[0] == "PRA_1_meta.mat" and old.read_text() == "old summary"
    assert not errors(tab.win) and any("was not saved" in line for line in tab.win.session.info_lines)


# ---------------------------------------------------------------- a new metafile
@pytest.fixture
def raw_site(tmp_path, fakes):  # noqa: F811
    folder = tmp_path / "raw" / "usera" / "AA_1"
    folder.mkdir(parents=True)
    (tmp_path / "adata").mkdir()
    table = _exp_log()
    keep = [int(np.flatnonzero(table["expid"] == e)[0]) for e in (10, 30)]
    table = {k: v[keep] for k, v in table.items()}
    table["analysiscode"][:] = "3"
    for stack, names in zip(table["stackid"], (["Running", "Shutter", "Lick"], ["Running", "Shutter", "Licks"])):
        write_lvd(folder / f"S1-T{stack}.lvd", np.vstack([np.linspace(0, 4, 400)] * 3))
        write_ach(folder / f"S1-T{stack}.ach", names)
    for name in ("S1-T30.eye", "S1-T30.vid", "S1-T30.bin", "S1-T30.wid-DELETE"):  # files are looked for by ExpID
        (folder / name).write_bytes(b"")
    client = Client(table)
    return Site(tmp_path / "raw", tmp_path / "adata", connection=client, saves=Saves(client))


def test_new_metafile(open_tab, raw_site):
    tab = open_tab(raw_site)
    asked = []

    def ask(win, title, text, lists, check="", entry=""):
        asked.append((text, lists, check, entry))
        return [c.chosen or c.items for c in lists], False, "first"

    tab.ask = ask
    tab.win.dialogs.listdlg = lambda title, prompt, items: items.index("Lick")
    assert tab.new_button.text() == "New metafile of PRA"
    tab.on_new()
    assert not errors(tab.win), tab.win.dialogs.calls
    assert asked[0][1][0].items == ["3   (2 experiments)"]
    text, (types, channels), _, entry = asked[1]
    assert ".vid" in text and ".vid" not in types.items and types.items == [".ach", ".bin", ".eye", ".lvd"]
    assert types.chosen == [".ach", ".eye", ".lvd"]
    assert channels.items == ["Running", "Shutter", "Lick"] and channels.chosen == ["Running", "Lick"]
    assert "PRA_3_meta.mat" in entry
    name = "PRA_3_first_meta.mat"
    folder = raw_site.adata_dir / "_metaData"
    made = load_metafile(folder / name)
    assert [str(s.projID) for s in made.ravel()] and "Lick" in made[0, 0].rd[0, 0] and "Shutter" not in made[0, 0].rd[0, 0]
    assert (folder / "pm_info" / "PRA_3_first_meta.txt").is_file()
    assert tab.selected.name == name and tab.selected.state == "not described" and "animals" in tab._text()

    (_, _, text, kind), = [c for c in tab.win.dialogs.calls if c[0] == "msgbox"]  # the .eye file is empty
    assert kind == "warn" and ".eye: ExpID 10, 30" in text and ".ton" not in text

    before = (folder / name).stat().st_mtime_ns  # the same again: asked, and not replaced
    tab.on_new()
    assert tab.win.dialogs.kinds("questdlg")[-1][2] == ("Replace", "Cancel")
    assert (folder / name).stat().st_mtime_ns == before


def test_a_metafile_that_cannot_be_saved_is_not_lost(open_tab, raw_site, monkeypatch):
    tab = open_tab(raw_site, q={"New metafile": "Try again"})
    tab.ask = lambda win, title, text, lists, check="", entry="": ([c.chosen or c.items for c in lists], False, "")
    tab.win.dialogs.listdlg = lambda title, prompt, items: 0
    real, tries = NewMetafile.save, []

    def save(self, name, proj_meta):
        tries.append(proj_meta)
        if len(tries) == 1:
            raise OSError("the server is away")
        real(self, name, proj_meta)

    monkeypatch.setattr(NewMetafile, "save", save)
    tab.on_new()
    assert len(tries) == 2 and tries[0] is tries[1] and (raw_site.adata_dir / "_metaData" / "PRA_3_meta.mat").is_file()


def test_name_of_a_new_metafile(raw_site):
    new = NewMetafile(raw_site, "PRA")
    new.read([3])
    assert (new.filename(), new.filename(" _drug ")) == ("PRA_3_meta.mat", "PRA_3_drug_meta.mat")
    with pytest.raises(ValueError, match="letters"):
        new.filename("a/b")


def test_ask_choices(open_tab, site):
    win = open_tab(site).win
    seen = []

    def press():
        top = QApplication.activeModalWidget()
        first, second = top.findChildren(qt.TextList)
        ok = next(b for b in top.findChildren(QPushButton) if b.text() == "Continue")
        seen.append((first.chosen(), second.chosen(), ok.isEnabled()))
        first.topLevelItem(1).setSelected(True)
        top.findChild(QCheckBox).click()
        top.findChild(qt.Line).set_text("abc")
        ok.click()

    QTimer.singleShot(50, press)
    answer = ask_choices(win, "Q", "Which?", [Choice("a", ["x", "y"]), Choice("b", ["z"], ["z"], needed=False)], "check", "entry")
    assert seen == [([], [0], False)] and answer == ([["y"], ["z"]], True, "abc")
