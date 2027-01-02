"""calliopy.app: the Metafile tab. The ExpLog and what saves in it are made up; metafiles are real files."""

import hashlib
import json
import threading
import time

import numpy as np
import pytest
from explog_client import FakeClient
from PySide6.QtCore import QTimer
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import QApplication, QCheckBox, QPushButton, QRadioButton
from qt_helpers import FakeDialogs, errors, info_text, process, qt
from test_app_session import _exp_log
from test_projmeta_generate import fakes, write_ach, write_lvd  # noqa: F401  (fixture)
from unprotected import raw_data_open

from calliopy._progress import report
from calliopy.app import SaveReport, Site
from calliopy.app import _window as window_module
from calliopy.app._metafile_tab import Choice, ask_choices, ask_reason
from calliopy.app._metafiles import (
    NewMetafile,
    contents,
    file_state,
    next_dataset_name,
    save_summary,
)
from calliopy.io import MatStruct, load_mat, load_metafile, save_mat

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
        self.client, self.forms, self.error, self.names = client, [], "", {}

    def describe_metafile(self, form, *, dry_run=True):
        self.forms.append((form, dry_run))
        if self.error:
            return SaveReport(errors=[self.error])
        if not dry_run:
            self.client.meta = [r for r in self.client.meta if r["metadataname"] != form["metadataname"]] + [dict(form)]
        return SaveReport([form["metadataname"]], saved=not dry_run)

    def create_merged_dataset(self, form, *, dry_run=True):
        self.forms.append((form, dry_run))
        if self.error:
            return SaveReport(errors=[self.error])
        name = self.names.get(form["uuid"]) or next_dataset_name(form["projectid"], [r["metadataname"] for r in self.client.meta])
        if dry_run:
            return SaveReport(["a new merged dataset"])  # no name yet
        if form["uuid"] not in self.names:
            self.names[form["uuid"]] = name
            self.client.meta.append({**dict.fromkeys(ROW), "metadataname": name, "projectid": form["projectid"], "description": form["description"]})
        return SaveReport([name], saved=not dry_run, name=name)


class DeletingClient(Client):
    """An ExpLog that records who made and who deleted a metafile."""

    def metadata_files(self):
        record = dict.fromkeys(("madeby", "madeat", "deletedby", "deletedat", "deletereason", "deletedsha256", "supersededby"))
        return [{**record, "madeby": "usera", "madeat": "2027-01-04T10:00:00Z", **r} for r in self.meta]


class DeletingSaves(Saves):
    def delete_metafile(self, form, *, dry_run=True):
        self.forms.append((form, dry_run))
        if self.error:
            return SaveReport(errors=[self.error])
        if not dry_run:
            row = next(r for r in self.client.meta if r["metadataname"] == form["metadataname"])
            row.update(deletedby="usera", deletedat="2027-01-05T10:00:00Z", deletereason=form["reason"], deletedsha256=form["sha256"],
                       supersededby=form["supersededby"] or None)
        return SaveReport([form["metadataname"]], saved=not dry_run)

    def locked_metafiles(self):
        return {"prb_2_meta.mat"}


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


def choose_project(tab, name):
    tab.project_box.set_text(name)
    tab.on_project()


def pick(tab, name):
    file = next(f for f in tab.found.files if f.name == name)
    if file.values["projectid"] != tab.project:
        choose_project(tab, file.values["projectid"])
    i = tab.shown.index(file)
    tab.list.choose([i])
    tab.on_select()


def test_the_list_shows_what_is_not_described_and_what_is_gone(open_tab, site, caplog):
    caplog.set_level("INFO", logger="calliopy")
    tab = open_tab(site)
    assert [(f.name, f.state) for f in tab.found.files] == [
        ("PRA_1_meta.mat", "described"), ("PRA_9_meta.mat", "no file"), ("PRB_1_meta.mat", "not described")]
    assert tab.project_box.items() == ["PRA", "PRB"] and tab.project == "PRA"  # the one of the Data tab
    assert tab.list.texts()[0] == ("PRA_1_meta.mat", "", "", "", "Known") and tab.list.words() == ["", "no file"] and tab.selected.name == "PRA_1_meta.mat"
    assert any("not described: 1 (PRB: 1)" in line for line in caplog.messages)
    choose_project(tab, "PRB")
    assert tab.list.words() == ["not described"]
    assert tab.selected.name == "PRB_1_meta.mat" and tab.boxes["projectid"].text() == "PRB"  # the first to describe
    assert tab.boxes["recordinglocation"].items() == ["ACC", "V1"]
    pick(tab, "PRA_1_meta.mat")
    assert {k: v.text() for k, v in tab.boxes.items()} == {
        "projectid": "PRA", "recordinglocation": "V1", "stimulationlocation": "", "paradigm": "loops", "marker": "PV"}
    assert tab.description.toPlainText() == "Known\nexperiment"
    pick(tab, "PRA_9_meta.mat")
    assert tab.save_button.isEnabled()


def test_the_project_of_the_page(open_tab, site):
    """It follows the Data tab when another project is chosen there, and the Data tab never follows it."""
    tab = open_tab(site)
    win = tab.win

    def data_tab(project=None):
        win.tabs.setCurrentIndex(0)
        if project:
            win.project_box.set_text(project)
            win.on_project()
        win.tabs.setCurrentWidget(win.tab_frames["Metafile"])
        process()

    choose_project(tab, "PRB")
    data_tab()
    assert tab.project == "PRB" and win.session.project == "PRA" and len(tab.shown) == 1
    tab.reload()
    assert tab.project == "PRB"
    tab.reload("PRA_9_meta.mat")
    assert tab.project == "PRA" and tab.selected.name == "PRA_9_meta.mat"
    data_tab("PRB")
    assert tab.project == "PRB" and [f.name for f in tab.shown] == ["PRB_1_meta.mat"]
    site.connection.meta = []
    (site.adata_dir / "_metaData" / "PRB_1_meta.mat").unlink()
    tab.reload()
    assert tab.project == "PRB" and tab.selected is None and tab.new_button.isEnabled()


def test_describe(open_tab, site):
    save_summary(site, "PRB_1_meta.mat", small_proj_meta())
    tab = open_tab(site, q={"Describe metafile": "Save"})
    choose_project(tab, "PRB")
    dialogs = tab.win.dialogs
    tab.on_save()  # nothing was typed yet
    assert "describe the experiment" in dialogs.kinds("msgbox")[-1][2] and site.saves.forms == []
    text = tab.description.toPlainText()
    assert text.startswith("Description of experiment: \n\n---") and "3 cells" in text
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


def test_a_testing_version_changes_no_summary(tmp_path):
    folder = tmp_path / "adata" / "_metaData" / "pm_info"
    folder.mkdir(parents=True)
    (tmp_path / "raw").mkdir()
    old = folder / "PRA_1_meta.txt"
    old.write_text("old summary")
    site = Site(tmp_path / "raw", tmp_path / "adata", testing=True)
    assert not save_summary(site, "PRA_1_meta.mat", small_proj_meta()) and old.read_text() == "old summary"


# ---------------------------------------------------------------- a new metafile
@pytest.fixture
def raw_site(tmp_path, fakes):  # noqa: F811
    folder = tmp_path / "raw" / "usera" / "AA_1"
    folder.mkdir(parents=True)
    (tmp_path / "adata").mkdir()
    table = _exp_log()
    keep = [int(np.flatnonzero(table["expid"] == e)[0]) for e in (10, 30)]
    table = {k: v[keep] for k, v in table.items()}
    table["expgroupcode"][:] = "3"
    for stack, names in zip(table["stackid"], (["Running", "Shutter", "Lick"], ["Running", "Shutter", "Licks"])):
        write_lvd(folder / f"S1-T{stack}.lvd", np.vstack([np.linspace(0, 4, 400)] * 3))
        write_ach(folder / f"S1-T{stack}.ach", names)
    for name in ("S1-T30.eye", "S1-T30.vid"):  # files are looked for by ExpID
        (folder / name).write_bytes(b"")
    client = Client(table)
    return Site(tmp_path / "raw", tmp_path / "adata", connection=client, saves=Saves(client))


def answer_all(tab, purpose="a test", experiments=None):
    """Answers the questions for a new file, and keeps what was asked."""
    asked = []

    def ask(win, title, text, lists, check="", entry=""):
        asked.append((text, lists, check, entry))
        return [c.chosen or c.items for c in lists], False, purpose

    def ask_experiments(win, title, text, rows, chosen=None):
        asked.append(rows)
        return [r.exp_id for r in rows] if experiments is None else experiments

    tab.ask, tab.ask_experiments = ask, ask_experiments
    tab.win.dialogs.listdlg = lambda title, prompt, items: items.index("Lick")
    return asked


def test_new_merged_dataset(open_tab, raw_site):
    tab = open_tab(raw_site)
    asked = answer_all(tab, "Do they run?")
    tab.on_new()
    assert not errors(tab.win), tab.win.dialogs.calls
    assert asked[0][1][0].items == ["PRA-003   (2 experiments)"]
    assert [(r.exp_id, r.mouse, r.code, r.comment) for r in asked[1]] == [(10, "AA_1", "PRA-003", "c10"), (30, "AA_1", "PRA-003", "c30")]
    text, (types, channels), check, entry = asked[2]
    assert "behavior only" in text and "every 10th sample" in check and entry == "Purpose of this merged data file:"
    assert types.items == [".ach", ".eye", ".lvd", ".vid"] and types.chosen == [".ach", ".lvd"]
    assert types.fixed == {".ach": "always needed", ".lvd": "always needed", ".eye": "only with imaging data", ".vid": "not used"}
    assert channels.items == ["Running", "Shutter", "Lick"] and channels.chosen == ["Running", "Lick"]
    assert channels.fixed == {"Shutter": "nothing to analyze"}
    folder = raw_site.adata_dir / "_metaData"
    made = load_metafile(folder / "PRA_M0001.h5")
    assert raw_site.saves.names == {str(made[0, 0].uuid): "PRA_M0001.h5"}
    assert "Lick" in made[0, 0].rd[0, 0] and "Shutter" not in made[0, 0].rd[0, 0] and "ExpLog" not in made[0, 0]
    assert (folder / "pm_info" / "PRA_M0001.txt").is_file()
    assert (tab.selected.name, tab.selected.state) == ("PRA_M0001.h5", "described")
    assert tab.selected.text == "PRA_M0001.h5 - code PRA-003, 1 mouse, 2 experiments - Do they run?"
    assert ("PRA_M0001.h5", "PRA-003", "1", "2", "Do they run?") in tab.list.texts()
    text = tab.description.toPlainText()
    assert tab.purpose.text() == "Do they run?" and tab.description.isReadOnly() and not tab.by_hand.isVisibleTo(tab)
    assert text.startswith("Behavior recordings of 1 mouse\nProject PRA, 1 site, 2 experiments\n\nExp group codes: PRA-003\n")
    assert text.endswith("\nMice: 1 (AA_1)\nExperiments: 2 (10, 30)") and "Data: Running, Running_smoothed, Lick" in text
    assert tab._text() == f"Do they run?\n\n{text}"
    form = raw_site.saves.forms[-1][0]
    assert (form["expgroupcodes"], form["expids"], form["leftout"]) == (["3"], [10, 30], [])
    inside = load_mat(folder / "PRA_M0001.h5")
    facts = json.loads(inside["facts"])
    assert inside["description"] == f"Do they run?\n\n{text}"
    assert facts["purpose"]["value"] == "Do they run?" and facts["recordings.30"]["value"]["mouse"] == "AA_1"
    assert all(f["source"] and f["confirmed_by"] is None for f in facts.values())
    assert [dry_run for _, dry_run in raw_site.saves.forms] == [True, False]  # checked before the long calculation

    assert not tab.win.dialogs.kinds("msgbox")

    before = (folder / "PRA_M0001.h5").stat().st_mtime_ns  # the same again is another file
    tab.on_new()
    assert (folder / "PRA_M0002.h5").is_file() and (folder / "PRA_M0001.h5").stat().st_mtime_ns == before


def test_a_camera_file_without_values_is_named(open_tab, raw_site, monkeypatch):
    tab = open_tab(raw_site)
    answer_all(tab)
    monkeypatch.setattr(NewMetafile, "type_choices", lambda self: ([".ach", ".eye", ".lvd"], {}))
    tab.on_new()
    (_, _, text, kind), = tab.win.dialogs.kinds("msgbox")
    assert kind == "warn" and ".eye: ExpID 10, 30" in text and ".ton" not in text


def stages(monkeypatch, **of):
    """Stages of the experiments, ``e10="..."``; the others have their activity."""
    monkeypatch.setattr("calliopy.app._metafiles.Stages.read",
                        lambda self, root, folders, leave=(): [(e, of.get(f"e{e}", "activity calculated")) for e in folders])


def raw_files(site, *names):
    with raw_data_open():
        for name in names:
            (site.raw_data_folder(10) / name).write_bytes(b"")


def test_what_can_be_chosen(raw_site, monkeypatch):
    stages(monkeypatch)
    raw_files(raw_site, *(f"S1-T{e}{end}" for e in (10, 30) for end in ("_ch525.ini", "_ch525.bin", ".eye")),
              "S1-T10.vrd", "S1-T30_times.csv", "S1-T10.ton", "S1-T10.wid-DELETE")
    new = NewMetafile(raw_site, "PRA")
    new.read([3])
    chosen, fixed = new.type_choices()
    assert new.has_images and not new.blocked and not new.incomplete
    assert chosen == [".ach", ".eye", ".lvd", ".ton", "525.ini"]
    assert fixed == {".ach": "always needed", ".lvd": "always needed", "525.ini": "always needed", "525.bin": "images are not included",
                     ".vrd": "missing for ExpID 30", ".vid": "not used", "times.csv": "not used"}
    new.channels = ["Running", "FrameGalvo", "Frame galvo", "Shutter", "TonotopyID", "Something new", "Stim"]
    assert new.channel_choices() == (["Running"], {
        "FrameGalvo": "nothing to analyze", "Frame galvo": "nothing to analyze", "Shutter": "nothing to analyze",
        "TonotopyID": "no processing step yet", "Something new": "no processing step yet", "Stim": "no processing step yet"})
    new.project = "APC"  # a project with its own rules for stimulation
    assert "Stim" in new.channel_choices()[0]


@pytest.mark.parametrize("files, of, blocked, incomplete", [
    (["S1-T10_ch525.ini"], {}, {30: "no imaging data, unlike others"}, {}),
    (["S1-T10_ch525.bin"], {}, {10: "there are images, but no .ini or .wii file", 30: "no imaging data, unlike others"}, {}),
    (["S1-T10_ch525.ini", "S1-T30.wii"], {}, {30: "widefield, while most others are two-photon"}, {}),
    (["S1-T10_ch525.ini", "S1-T30_ch525.ini"], {"e10": "not registered", "e30": "ROIs selected"},
     {10: "not registered"}, {30: "activity has to be calculated"}),
    (["S1-T10.wii", "S1-T30.wii"], {"e10": "registered", "e30": "ROIs selected"},
     {10: "no ROIs", 30: "activity has to be calculated"}, {}),
])
def test_experiments_that_miss_a_step(raw_site, monkeypatch, files, of, blocked, incomplete):
    stages(monkeypatch, **of)
    raw_files(raw_site, *files)
    new = NewMetafile(raw_site, "PRA")
    new.read([3])
    assert (new.blocked, new.incomplete) == (blocked, incomplete)


def test_a_missing_aux_file(raw_site):
    with raw_data_open():
        (raw_site.raw_data_folder(10) / "S1-T34.lvd").unlink()
    new = NewMetafile(raw_site, "PRA")
    new.read([3])
    assert new.blocked_text() == ["ExpID 10: S1-T34.lvd missing"]


def test_go_on_without_what_is_not_ready(open_tab, raw_site, monkeypatch):
    stages(monkeypatch, e10="not registered", e30="registered")
    raw_files(raw_site, "S1-T10_ch525.ini", "S1-T30_ch525.ini")
    tab = open_tab(raw_site)
    asked, given = [], []
    answer_all(tab)
    tab.ask_experiments = lambda *args: (given.append(args[4]), [10, 30] if len(given) == 1 else args[4])[1]
    first = tab.ask
    tab.ask = lambda *args: first(*args) if len(args) == 4 else asked.append(args)
    tab.on_new()
    assert "ExpID 10: not registered" in tab.win.dialogs.kinds("msgbox")[0][2] and given == [None, [30]]
    (_, _, text, _, check, _), = asked  # closed there
    assert "ExpID 30: no ROIs" in text and check == "" and raw_site.saves.forms == []


def test_only_the_chosen_experiments(open_tab, tmp_path, fakes):  # noqa: F811
    """One mouse with three experiments and one code, two of them chosen; later another one gets the code."""
    folder = tmp_path / "raw" / "usera" / "AA_1"
    folder.mkdir(parents=True)
    (tmp_path / "adata").mkdir()
    table = _exp_log()
    keep = [int(np.flatnonzero(table["expid"] == e)[0]) for e in (10, 30, 32, 20)]
    table = {k: v[keep] for k, v in table.items()}
    table["expgroupcode"][:] = ["3", "3", "3", ""]
    for stack, exp in zip(table["stackid"], table["expid"]):
        write_lvd(folder / f"S1-T{stack}.lvd", np.vstack([np.linspace(0, 4, 400)] * 2))
        write_ach(folder / f"S1-T{stack}.ach", ["Running", "Lick" if exp != 30 else "Only30"])
    client = Client(table)
    site = Site(tmp_path / "raw", tmp_path / "adata", connection=client, saves=Saves(client))
    tab = open_tab(site)
    asked = answer_all(tab, experiments=[10, 32])
    tab.on_new()
    assert not errors(tab.win), tab.win.dialogs.calls
    assert len(asked[1]) == 3 and asked[2][1][1].items == ["Running", "Lick"]  # nothing of the one that was left out
    made = load_metafile(site.adata_dir / "_metaData" / "PRA_M0001.h5")
    assert sorted(int(e) for s in made.ravel() for e in np.ravel(s.ExpGroup)) == [10, 32]
    assert sorted(set(np.ravel(made[0, 0].ExpLog.expid).tolist())) == [10, 32]
    assert "Experiments: 2 (10, 32)\nLeft out: 1 (30)" in tab._text()
    row = [f.name for f in tab.found.files].index("PRA_M0001.h5")
    assert tab.list.words()[row] == ""  # what was left out on purpose is not new

    next(r for r in client.rows if r["expid"] == 20)["expgroupcode"] = "3"
    again = open_tab(site)
    again.win.session.site.forget()
    again.reload("PRA_M0001.h5")
    assert again.list.words()[row] == "1 new experiment" and again.selected.new == 1


def test_a_code_without_a_chosen_experiment(open_tab, raw_site):
    raw_site.connection.rows[0]["expgroupcode"] = "4"
    tab = open_tab(raw_site)
    asked = answer_all(tab)
    choices = [[30], None]
    tab.ask_experiments = lambda *args: (asked.append(args), choices.pop(0))[1]
    tab.on_new()
    codes = {r.exp_id: r.code for r in asked[1][3]}
    assert set(codes) == {10, 30} and f"has the code {codes[10]}" in tab.win.dialogs.kinds("msgbox")[-1][2]
    assert asked[2][4] == [30] and not (raw_site.adata_dir / "_metaData").exists()  # asked again with the same choice
    new = NewMetafile(raw_site, "PRA")
    with pytest.raises(ValueError, match="none of the chosen"):
        new.read([3, 4], [30])


def test_what_it_is_for_can_be_said_later(open_tab, raw_site):
    tab = open_tab(raw_site, q={"Describe metafile": "Save"})
    answer_all(tab, "  ")
    tab.on_new()
    assert tab.selected.text == "PRA_M0001.h5 - code PRA-003, 1 mouse, 2 experiments"
    written = tab._text()
    assert tab.purpose.text() == "" and written.startswith("Behavior recordings of 1 mouse\n")
    tab.purpose.set_text(" Do they  run? ")
    tab.on_save()
    assert raw_site.saves.forms[-1][0]["description"] == f"Do they run?\n\n{written}"
    assert tab.purpose.text() == "Do they run?" and tab.selected.text.endswith(" - Do they run?")
    tab.purpose.set_text("")
    tab.on_save()
    assert tab._text() == written


def test_the_sentence_has_a_limit(open_tab, raw_site, monkeypatch):
    monkeypatch.setattr(NewMetafile, "generate", lambda *args: pytest.fail("calculated"))
    tab = open_tab(raw_site)
    answer_all(tab, "x" * 501)
    tab.on_new()
    assert "can have 500 characters" in errors(tab.win)[-1] and raw_site.saves.forms == []


def test_a_refusal_comes_before_the_calculation(open_tab, raw_site, monkeypatch):
    raw_site.saves.error = "no such project"
    monkeypatch.setattr(NewMetafile, "generate", lambda *args: pytest.fail("calculated"))
    tab = open_tab(raw_site)
    answer_all(tab)
    tab.on_new()
    assert "no such project" in errors(tab.win)[-1]


def test_the_lab_notes_of_the_mice(open_tab, raw_site):
    asked = []
    raw_site.lab_notes = lambda mice: (asked.append(mice), {"AA_1": ["# Surgery\nwent well – 5 µl", "a second page"]})[1]
    tab = open_tab(raw_site)
    answer_all(tab)
    tab.on_new()
    folder = raw_site.adata_dir / "_metaData"
    assert asked == [["AA_1"]]
    assert np.ravel(load_metafile(folder / "PRA_M0001.h5")[0, 0].lab_notes).tolist() == ["# Surgery\nwent well – 5 µl", "a second page"]

    raw_site.lab_notes = lambda mice: {}
    tab.on_new()
    assert np.ravel(load_metafile(folder / "PRA_M0002.h5")[0, 0].lab_notes).tolist() == ["No lab notes found"]
    assert not any("lab notes" in c[2] for c in tab.win.dialogs.kinds("msgbox"))

    def away(mice):
        raise OSError("the lab book is away")

    raw_site.lab_notes = away
    tab.on_new()  # it is made all the same, and says so
    assert "could not be read" in np.ravel(load_metafile(folder / "PRA_M0003.h5")[0, 0].lab_notes)[0]
    assert any("PRA_M0003.h5 has no lab notes" in c[2] and "the lab book is away" in c[2] for c in tab.win.dialogs.kinds("msgbox"))


def test_a_merged_dataset_that_cannot_be_saved_is_not_lost(open_tab, raw_site, monkeypatch):
    tab = open_tab(raw_site, q={"New merged dataset": "Try again"})
    answer_all(tab)
    real, tries = NewMetafile.save, []

    def save(self, proj_meta, purpose):
        tries.append((self.name, proj_meta))
        if len(tries) == 1:
            raise OSError("the server is away")
        real(self, proj_meta, purpose)

    monkeypatch.setattr(NewMetafile, "save", save)
    tab.on_new()
    assert len(tries) == 2 and tries[0][1] is tries[1][1] and [t[0] for t in tries] == ["PRA_M0001.h5"] * 2  # the same number
    assert (raw_site.adata_dir / "_metaData" / "PRA_M0001.h5").is_file()
    assert sum(r["metadataname"].startswith("PRA_M") for r in raw_site.connection.meta) == 1


def test_the_imaging_channels_of_the_experiments(raw_site, monkeypatch):
    """Exp 10 (stack 34) has two channels, exp 30 has images without a channel in their name."""
    folder = raw_site.raw_data_folder(10)
    with raw_data_open():
        for name in ("S1-T34_ch525.wid", "S1-T34_ch610.wid", "S1-T10.wii", "S1-T30.wid", "S1-T30.wii"):
            (folder / name).write_bytes(b"")
    stages(monkeypatch)
    said = {"code": "3", "projectid": "PRA", "description": "x", "defined": 1, "experiments": 2, "channels": None}
    raw_site.connection.exp_group_codes = lambda project: [said]
    new = NewMetafile(raw_site, "PRA")
    with pytest.raises(ValueError, match=r"PRA-003 \(ch525 and ch610\). Select one experiment"):
        new.read([3])
    said["channels"] = [{"channel": "ch610", "type": "activity"}, {"channel": "ch525", "type": "structural"}]
    new.read([3])  # read again: somebody has said it meanwhile
    assert new.imaging == {10: (("ch610", "activity"), ("ch525", "structural")), 30: ()}
    new.align(lambda name, known: known.index("Lick"))
    rd = new.generate([".lvd", ".ach"], ["Running"])[0, 0].rd
    assert rd[0, 0].channels.tolist() == [["ch610", "ch525"]] and rd[0, 0].channel_types.tolist() == [["activity", "structural"]]
    assert rd[0, 1].channels.shape == rd[0, 1].channel_types.shape == (1, 0)


def test_never_replaces_a_file(raw_site):
    new = NewMetafile(raw_site, "PRA")
    folder = raw_site.adata_dir / "_metaData"
    folder.mkdir()
    (folder / "PRA_M0007.h5").write_bytes(b"old")
    new.name = "PRA_M0007.h5"
    with pytest.raises(FileExistsError):
        new.save(small_proj_meta())
    assert (folder / "PRA_M0007.h5").read_bytes() == b"old"
    raw_site.saves = None  # an installation without the function: the number comes from the folder
    new.read([3])
    assert new.register("x", small_proj_meta()).name == new.name == "PRA_M0008.h5"


def test_names_and_contents():
    assert next_dataset_name("PR", ["PR_M0009.h5", "pr_m0011.mat", "PRA_M0050.h5", "PR_1_meta.h5", "PR_M12.h5"]) == "PR_M0012.h5"
    assert next_dataset_name("PR", []) == "PR_M0001.h5"
    c = contents("why\n\nExp group codes: 1, 12\r\nMice: 2 (A_1, A_2)\nExperiments: 4 (3, 7-9)\nLeft out: 1 (4)\n\n--")
    assert (c.codes, c.mice, c.experiments, c.known) == (("1", "12"), 2, 4, {3, 4, 7, 8, 9})
    assert contents("why\n\nExp group codes: PRA-001, PRA-12\nMice: 2\nExperiments: 1 (3)").codes == ("1", "12")
    assert contents("why\n\nExp group codes: 1\nMice: 1\nExperiments: 900").known == set()  # too many to list
    assert contents("why\n\nExp group codes: 1\nMice: 1\nExperiments: 3 (1, 2)").known == set()  # changed by hand
    assert contents("Description of experiment: \n\n3 mice") is None


def test_a_long_description_is_cut_where_it_can_be(raw_site):
    new = NewMetafile(raw_site, "PRA")
    new.read([3])
    whole = new.description("why\nso")
    assert whole.startswith("why so\n\nRecordings of 1 mouse\n") and whole.endswith("Experiments: 2 (10, 30)")
    short = new.description("why", most=640)
    assert short.endswith("\nMice: 1\nExperiments: 2") and contents(short).experiments == 2


def test_ask_choices(open_tab, site):
    win = open_tab(site).win
    seen = []

    def press():
        top = QApplication.activeModalWidget()
        first, second = top.findChildren(qt.TickList)
        ok = next(b for b in top.findChildren(QPushButton) if b.text() == "Continue")
        seen.append((first.chosen(), second.chosen(), ok.isEnabled()))
        boxes = {b.text(): b for b in top.findChildren(QCheckBox)}
        assert not boxes["x   (why)"].isEnabled()
        first.everything.click()  # all but what is fixed
        boxes["check"].click()
        top.findChild(qt.Line).set_text("abc")
        ok.click()

    QTimer.singleShot(50, press)
    answer = ask_choices(win, "Q", "Which?", [Choice("a", ["x", "y"], fixed={"x": "why"}), Choice("b", ["z"], ["z"], needed=False)], "check", "entry")
    assert seen == [([], [0], False)] and answer == ([["y"], ["z"]], True, "abc")


# ---------------------------------------------------------------------- deleting
@pytest.fixture
def deleting(site):
    client = DeletingClient()
    client.meta[1].update(metadataname="PRB_2_meta.mat", projectid="PRB")
    client.meta.append({**ROW, "metadataname": "PRA_3_meta.mat"})
    folder = site.adata_dir / "_metaData"
    for name in ("PRB_2_meta.mat", "PRA_3_meta.mat"):
        save_mat(folder / name, {"proj_meta": small_proj_meta()})
    return Site(site.raw_data_dir, site.adata_dir, connection=client, saves=DeletingSaves(client))


def test_delete_with_a_reason(open_tab, deleting):
    site, tab = deleting, open_tab(deleting)
    path = site.adata_dir / "_metaData" / "PRA_1_meta.mat"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    asked = []

    def ask(win, file, others):
        asked.append((file.name, others))
        return answer

    tab.ask_reason, answer = ask, None
    pick(tab, "PRA_1_meta.mat")
    assert tab.delete_button.isEnabled() and tab.history.text() == "Made by usera on 04.01.2027."
    tab.on_delete()  # closed without an answer
    assert asked == [("PRA_1_meta.mat", ["PRA_3_meta.mat"])] and path.exists()
    assert site.saves.forms == [({"metadataname": "PRA_1_meta.mat", "sha256": sha}, True)]  # before anybody was asked
    answer = {"reason": "superseded by PRA_3_meta.mat", "supersededby": "PRA_3_meta.mat"}
    tab.on_delete()
    assert not path.exists() and not errors(tab.win)
    assert site.saves.forms[-1] == ({"metadataname": "PRA_1_meta.mat", "sha256": sha, **answer}, False)
    assert "PRA_1_meta.mat" not in [f.name for f in tab.shown]
    tab.show_deleted.setChecked(True)
    row = [f.name for f in tab.shown].index("PRA_1_meta.mat")
    assert tab.list.words()[row] == "deleted"
    tab.list.choose([row])
    tab.on_select()
    assert "Deleted by usera on 05.01.2027: superseded by PRA_3_meta.mat." in tab.history.text()
    assert not any(b.isEnabled() for b in (tab.delete_button, tab.save_button))


def test_what_cannot_be_deleted(open_tab, deleting):
    site, tab = deleting, open_tab(deleting)
    tab.ask_reason = lambda *_: pytest.fail("asked for a reason")
    pick(tab, "PRB_1_meta.mat")  # not described
    assert not tab.delete_button.isEnabled()
    pick(tab, "PRB_2_meta.mat")
    assert not tab.delete_button.isEnabled() and "cannot be changed or deleted" in tab.history.text()
    assert tab.list.words()[tab.list.chosen()[0]] == "locked"
    tab.selected.new = 2
    tab._fill()
    assert "locked, 2 new experiments" in tab.list.words()
    pick(tab, "PRA_1_meta.mat")
    site.saves.error = "only userb, who made it, can delete it"
    tab.on_delete()
    assert "only userb" in errors(tab.win)[-1]
    site.saves.error = ""
    path = site.adata_dir / "_metaData" / "PRA_1_meta.mat"
    path.chmod(0o444)
    tab.on_delete()
    assert "read-only" in errors(tab.win)[-1] and path.exists()
    with pytest.raises(PermissionError, match="new merged dataset"):
        save_mat(path, {"proj_meta": 1})
    path.chmod(0o644)
    for name in ("../../raw/x.mat", "..\\x.mat", "C:x.h5", "pm_info", "notes.txt", "PRA_1_meta.mat/x.mat"):
        with pytest.raises(ValueError, match="not the name"):
            file_state(site, name)
    assert not any(not dry for _, dry in site.saves.forms)


def test_a_file_that_could_not_be_deleted_is_deleted_later(open_tab, deleting, monkeypatch):
    site, tab = deleting, open_tab(deleting)
    path = site.adata_dir / "_metaData" / "PRA_1_meta.mat"
    tab.ask_reason = lambda *_: {"reason": "a test", "supersededby": ""}
    pick(tab, "PRA_1_meta.mat")

    def unlink(self, **_):
        raise PermissionError("in use")

    with monkeypatch.context() as m:
        m.setattr(type(path), "unlink", unlink)
        tab.on_delete()
    assert "still there: in use" in errors(tab.win)[-1] and path.exists()
    assert tab.selected.name == path.name and tab.selected.state == "deleted, file still there"
    content, saved = path.read_bytes(), len(site.saves.forms)
    path.write_bytes(b"another file")
    tab.on_delete()
    assert "content is different" in errors(tab.win)[-1] and path.exists()
    path.write_bytes(content)
    tab.ask_reason = lambda *_: pytest.fail("asked again")
    tab.on_delete()
    assert not path.exists() and len(site.saves.forms) == saved  # marked only once


def test_a_file_that_changed_while_the_reason_was_typed_stays(open_tab, deleting):
    site, tab = deleting, open_tab(deleting)
    path = site.adata_dir / "_metaData" / "PRA_1_meta.mat"

    def ask(*_):
        path.write_bytes(b"new")
        return {"reason": "a test", "supersededby": ""}

    tab.ask_reason = ask
    pick(tab, "PRA_1_meta.mat")
    tab.on_delete()
    assert "changed meanwhile" in errors(tab.win)[-1] and path.read_bytes() == b"new"
    assert all(dry for _, dry in site.saves.forms)


def test_the_question_for_the_reason(open_tab, deleting):
    tab = open_tab(deleting)
    pick(tab, "PRA_1_meta.mat")

    def answer(do):
        def act():
            top = QApplication.activeModalWidget()
            radio = {b.text(): b for b in top.findChildren(QRadioButton)}
            go = next(b for b in top.findChildren(QPushButton) if b.text() == "Delete")
            assert not go.isEnabled()  # no reason yet
            do(top, radio)
            go.click() if go.isEnabled() else top.reject()
        QTimer.singleShot(0, act)
        return ask_reason(tab.win, tab.selected, ["PRA_3_meta.mat"])

    assert answer(lambda top, radio: radio["No longer needed"].click()) == {"reason": "no longer needed", "supersededby": ""}
    assert answer(lambda top, radio: radio["Superseded by"].click()) is None  # by which one?

    def successor(top, radio):
        radio["Superseded by"].click()
        top.findChildren(qt.Choice)[0].set_text("PRA_3_meta.mat")

    assert answer(successor) == {"reason": "superseded by PRA_3_meta.mat", "supersededby": "PRA_3_meta.mat"}

    def words(top, radio):
        radio["Another reason"].click()
        next(w for w in top.findChildren(qt.Line)).setText(" wrong dose ")

    assert answer(words) == {"reason": "wrong dose", "supersededby": ""}


def test_an_explog_without_deletion(open_tab, site):
    tab = open_tab(site)
    pick(tab, "PRA_1_meta.mat")
    assert not tab.delete_button.isEnabled() and not tab.history.text()


def test_cell_responses_of_the_selected_file(open_tab, site, monkeypatch):
    opened = []

    class Program:
        stdin = property(lambda self: self)

        def poll(self):
            return None

        def close(self):
            opened.append("closed")

    monkeypatch.setattr("calliopy.app._metafile_tab.launch_responses", lambda path: (opened.append(path), Program())[1])
    tab = open_tab(site)
    pick(tab, "PRA_1_meta.mat")
    tab.responses_button.click()
    assert opened == [site.adata_dir / "_metaData" / "PRA_1_meta.mat"]
    pick(tab, "PRA_9_meta.mat")
    assert not tab.responses_button.isEnabled()  # there is no file
    tab.win.close()
    assert opened[1:] == ["closed"]


# ---------------------------------------------------------------- made in the list of jobs
@pytest.fixture
def while_made(open_tab, raw_site, monkeypatch):
    """A page on which a merged dataset is being made: its calculation waits for ``go``."""
    began, go, real = threading.Event(), threading.Event(), NewMetafile.generate

    def generate(self, *args, **more):
        began.set()
        assert go.wait(20)
        report(0.5)
        return real(self, *args)

    def wait(what):
        end = time.monotonic() + 20
        while not what():
            assert time.monotonic() < end
            tab.win.drain()
            process()
            time.sleep(0.005)

    monkeypatch.setattr(NewMetafile, "generate", generate)
    tab = open_tab(raw_site)
    answer_all(tab)
    tab.win.threaded = tab.win.jobs.threaded = True
    tab.on_new()
    wait(lambda: began.is_set() and not tab.win.busy)
    yield tab, go, wait
    go.set()
    wait(lambda: not tab.win.jobs.works and tab.win._queue.empty() and not tab.win._ended)


def test_the_window_can_be_used_while_it_is_made(while_made, raw_site):
    tab, go, wait = while_made
    win, (job,) = tab.win, tab.win.jobs.active()
    assert not win.busy and tab.new_button.isEnabled()
    assert win._job_line(job)[0] == "Merged dataset: PRA, 2 experiments"
    assert tab.making.text() == "New merged dataset of PRA: is being made. See the jobs in the Data tab." and tab.making.isVisibleTo(tab)
    assert win.in_jobs("ROI data", [10])  # its adata is being read
    tab.on_new()  # another one with the same experiments
    wait(lambda: len(win.jobs.active()) == 2 and not win.busy)
    assert "1 more waits" in tab.making.text()
    pick(tab, "PRA_1_meta.mat")
    tab.description.setPlainText("typed meanwhile")
    go.set()
    wait(lambda: not win.jobs.works and win._queue.empty() and not win._ended)
    assert tab.selected.name == "PRA_1_meta.mat" and tab.description.toPlainText() == "typed meanwhile"
    assert {"PRA_M0001.h5", "PRA_M0002.h5"} <= {f.name for f in tab.shown} and not tab.making.isVisibleTo(tab)
    assert not errors(win) and [win._job_line(j)[1][0][:4] for j in win.jobs.jobs] == ["done", "done"]


def test_stopping_it_saves_nothing(while_made, raw_site):
    tab, go, wait = while_made
    win, (job,) = tab.win, tab.win.jobs.active()
    win.job_list.choose([0])
    win._show_jobs()
    assert win.remove_button.text() == "Stop"
    win.on_remove_job()
    assert win._job_line(job)[1][0].startswith("stopped ") and not go.is_set()  # at once, in the middle of a step
    win.drain()
    assert not win.jobs.active() and not tab.making.isVisibleTo(tab)
    assert any("stopped, nothing was saved" in line for line in win.session.info_lines)
    assert win.jobs.works and win.in_jobs("ROI data", [10])  # its step still reads the files
    go.set()
    wait(lambda: not win.jobs.works and win._queue.empty() and not win._ended)
    assert job.state == "stopped" and not errors(win) and not win.dialogs.kinds("questdlg")
    assert raw_site.saves.names == {} and not list((raw_site.adata_dir / "_metaData").glob("PRA_M*"))
    assert any("stopped, nothing was saved" in line for line in win.session.info_lines)


def test_closing_waits_for_the_merged_dataset(while_made, raw_site):
    tab, go, wait = while_made
    win = tab.win
    win.dialogs.q["calliopy"] = "Close after this job"
    assert not win.close() and win.closing
    go.set()
    wait(lambda: not win.exists())
    assert (raw_site.adata_dir / "_metaData" / "PRA_M0001.h5").is_file()


def test_a_calculation_that_fails(open_tab, raw_site, monkeypatch):
    def generate(*_, **more):
        raise ValueError("no frame rate")

    monkeypatch.setattr(NewMetafile, "generate", generate)
    tab = open_tab(raw_site)
    answer_all(tab)
    tab.on_new()
    assert errors(tab.win) == ["Merged dataset: failed: ValueError: no frame rate"]
    process()
    assert info_text(tab.win).count("no frame rate") == 1
    assert not tab.win.dialogs.kinds("questdlg") and raw_site.saves.names == {}
