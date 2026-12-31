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
from unprotected import raw_data_open

from calliopy.app import SaveReport, Site
from calliopy.app import _window as window_module
from calliopy.app._metafile_tab import Choice, ask_choices
from calliopy.app._metafiles import NewMetafile, contents, next_dataset_name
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
    table["expgroupcode"][:] = "3"
    for stack, names in zip(table["stackid"], (["Running", "Shutter", "Lick"], ["Running", "Shutter", "Licks"])):
        write_lvd(folder / f"S1-T{stack}.lvd", np.vstack([np.linspace(0, 4, 400)] * 3))
        write_ach(folder / f"S1-T{stack}.ach", names)
    for name in ("S1-T30.eye", "S1-T30.vid", "S1-T30.bin", "S1-T30.wid-DELETE"):  # files are looked for by ExpID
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
    assert tab.new_button.text() == "New merged dataset of PRA"
    tab.on_new()
    assert not errors(tab.win), tab.win.dialogs.calls
    assert asked[0][1][0].items == ["PRA-003   (2 experiments)"]
    assert [(r.exp_id, r.mouse, r.code, r.comment) for r in asked[1]] == [(10, "AA_1", "PRA-003", "c10"), (30, "AA_1", "PRA-003", "c30")]
    text, (types, channels), _, entry = asked[2]
    assert ".vid" in text and ".vid" not in types.items and types.items == [".ach", ".bin", ".eye", ".lvd"]
    assert types.chosen == [".ach", ".eye", ".lvd"] and entry == "What is this file for?"
    assert channels.items == ["Running", "Shutter", "Lick"] and channels.chosen == ["Running", "Lick"]
    folder = raw_site.adata_dir / "_metaData"
    made = load_metafile(folder / "PRA_M0001.h5")
    assert raw_site.saves.names == {str(made[0, 0].uuid): "PRA_M0001.h5"}
    assert "Lick" in made[0, 0].rd[0, 0] and "Shutter" not in made[0, 0].rd[0, 0] and "ExpLog" not in made[0, 0]
    assert (folder / "pm_info" / "PRA_M0001.txt").is_file()
    assert (tab.selected.name, tab.selected.state) == ("PRA_M0001.h5", "described")
    assert tab.selected.text == "PRA_M0001.h5 - code PRA-003, 1 mouse, 2 experiments - Do they run?" and tab.selected.text in tab.list.texts()
    assert tab._text().startswith("Do they run?\n\nExp group codes: PRA-003\nMice: 1 (AA_1)\nExperiments: 2 (10, 30)\n\n---")
    assert [dry_run for _, dry_run in raw_site.saves.forms] == [True, False]  # checked before the long calculation

    (_, _, text, kind), = [c for c in tab.win.dialogs.calls if c[0] == "msgbox"]  # the .eye file is empty
    assert kind == "warn" and ".eye: ExpID 10, 30" in text and ".ton" not in text

    before = (folder / "PRA_M0001.h5").stat().st_mtime_ns  # the same again is another file
    tab.on_new()
    assert (folder / "PRA_M0002.h5").is_file() and (folder / "PRA_M0001.h5").stat().st_mtime_ns == before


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


def test_no_file_without_saying_what_for(open_tab, raw_site):
    tab = open_tab(raw_site)
    answer_all(tab, "  ")
    tab.on_new()
    assert raw_site.saves.forms == [] and not (raw_site.adata_dir / "_metaData").exists()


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

    def save(self, proj_meta):
        tries.append((self.name, proj_meta))
        if len(tries) == 1:
            raise OSError("the server is away")
        real(self, proj_meta)

    monkeypatch.setattr(NewMetafile, "save", save)
    tab.on_new()
    assert len(tries) == 2 and tries[0][1] is tries[1][1] and [t[0] for t in tries] == ["PRA_M0001.h5"] * 2  # the same number
    assert (raw_site.adata_dir / "_metaData" / "PRA_M0001.h5").is_file()
    assert sum(r["metadataname"].startswith("PRA_M") for r in raw_site.connection.meta) == 1


def test_the_imaging_channels_of_the_experiments(raw_site):
    """Exp 10 (stack 34) has two channels, exp 30 has images without a channel in their name."""
    folder = raw_site.raw_data_folder(10)
    with raw_data_open():
        for channel in ("ch525", "ch610"):
            (folder / f"S1-T34_{channel}.wid").write_bytes(b"")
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
    assert new.description("why\nso", "-" * 6000).endswith("Experiments: 2 (10, 30)")
    assert new.description("why\nso", "summary").startswith("why so\n\n")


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
