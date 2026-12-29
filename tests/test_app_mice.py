"""calliopy.app Mice tab: list, observations, new mouse, date of death.

Made-up mice in a temporary folder. The functions that save are recorders, as calliopy has none.
The window tests are skipped without a display.
"""

from __future__ import annotations

import datetime
import math
import subprocess
import sys

import pytest

openpyxl = pytest.importorskip("openpyxl")

from test_scoresheet_xlsx import OBS, daily_obs, make_sheet

from calliopy.app import (
    Mouse,
    SaveReport,
    Site,
    list_mice,
    record_observations,
    suggest_mouse_name,
)
from calliopy.app import _mice as mice_module
from calliopy.app._mice import NO_OBSERVATION
from calliopy.twophoton import (
    UnsupportedFormulaError,
    body_weight_score,
    observation_score,
    score_sheet_path,
    write_score_sheet_cells,
)

TODAY = datetime.date.today()


def name(days_ago, number):
    return f"SA_{TODAY - datetime.timedelta(days=days_ago):%y%m%d}_{number:03d}"


GOOD, LATE, BROKEN, NO_SHEET = name(3, 1), name(9, 2), name(5, 3), name(1, 4)


class Client:
    """The part of an ExpLogClient that the tab needs."""

    def __init__(self, animals):
        self.rows, self.asked = animals, []

    def get_exp_log(self, **filters):
        return {}

    def pis(self):
        return [{"pi": p, "active": 1} for p in ("annasmit", "otheruse")]

    def projects(self):
        return []

    def animals(self, pi=None):
        self.asked.append(pi)
        return [{"animalid": a, "pi": p, "gender": "F", "strain": strain, "dob": "2026-01-02T00:00:00", "dod": dod,
                 "vivariumid": None, "pyratid": "X-1", "source": "CR"}
                for a, p, strain, dod in self.rows if pi in (None, p)]


@pytest.fixture
def site(tmp_path):
    folder = tmp_path / "adata" / "mice" / "annasmit"
    for mouse, start, last in ((GOOD, 3, 0), (LATE, 9, 4)):
        path = score_sheet_path(folder, mouse)
        path.parent.mkdir(parents=True)
        begin = TODAY - datetime.timedelta(days=start)
        make_sheet(path, start=f"{begin:%d.%m.%Y}", obs=daily_obs(start - last, start=begin), mouse=mouse)
    broken = score_sheet_path(folder, BROKEN)
    broken.parent.mkdir()
    broken.write_text("not a workbook")
    (folder / NO_SHEET).mkdir()
    client = Client([(GOOD, "annasmit", "wt", None), (LATE, "annasmit", "wt", None), (BROKEN, "annasmit", "wt", None),
                     (NO_SHEET, "annasmit", "wt", None), (name(20, 5), "annasmit", "wt", "2026-02-02T00:00:00"),
                     ("SA_261201_h0001", "annasmit", "human", None), (name(2, 6), "otheruse", "wt", None)])
    return Site(tmp_path / "raw", tmp_path / "adata", connection=client, mouse_dir=tmp_path / "adata" / "mice")


def mice_of(site):
    from calliopy.explog import get_mice_exp_log

    return {m.name: m for m in list_mice(get_mice_exp_log(site.connection, uname="annasmit"),
                                         site.mouse_dir / "annasmit")}


def cells(mouse, column):
    ws = openpyxl.load_workbook(mouse.sheet).worksheets[0]
    return {r: ws[f"{column}{r}"].value for r in (1, 2, 5, 15, 20)}


# ---------------------------------------------------------------- logic
@pytest.mark.parametrize("changes, weight, total, measures", [
    ({}, 20, 0, "No measures necessary"),
    ({"Lackofgrooming": 1}, 20, 0.5, "Give painkillers"),
    ({"Hunchedposture": 3, "Minorbleeding": 1}, 18.5, 3, "Give painkillers and Give wet food and Care for wound"),
    ({"Selfmutliation": 1}, 20, 3, "Termination criteria reached - euthanize mouse"),
    ({}, 18.01, 1, "Give wet food"),
    ({}, 18, 2, "Give wet food"),  # exactly 10 % lost
    ({}, 16.01, 2, "Give wet food"),
    ({}, 16, 3, "Termination criteria reached - euthanize mouse"),  # exactly 20 % lost
    ({}, 15.9, 3, "Termination criteria reached - euthanize mouse"),
    ({"Lackofgrooming": 1, "Hunchedposture": 3, "Orbitaltightening": 3, "Swelling": 1, "Minorbleeding": 1}, 17.5, 6,
     "Termination criteria reached - euthanize mouse"),
    ({"Swelling": 1}, 0, 0.5, "Enter the weight to see the score and the measures"),
    ({"Swelling": 1}, math.nan, 0.5, "Enter the weight to see the score and the measures"),
])
def test_observation_score(changes, weight, total, measures):
    assert observation_score({**NO_OBSERVATION, **changes, "BodyWeight": weight}, 20.0, math.nan) == (total, measures)


def test_list_mice(site):
    mice = mice_of(site)
    assert list(mice) == [GOOD, LATE, BROKEN, NO_SHEET]  # no dead mouse, no human subject, nobody else's
    assert mice[GOOD].problem == "" and mice[GOOD].text == f"{GOOD}   | 3 - 0"
    assert mice[GOOD].initial_weight == 20 and mice[GOOD].last_weight == 19.5
    assert mice[LATE].text == f"{LATE}   | 9 - 4" and mice[BROKEN].text == f"{BROKEN}   | ? - ?"
    assert mice[LATE].problem == "the last observation is too long ago"
    assert "cannot be read" in mice[BROKEN].problem
    assert mice[NO_SHEET].problem == "" and mice[NO_SHEET].text.endswith("no score sheet")


def test_suggested_name():
    assert suggest_mouse_name("annasmit", datetime.date(2026, 12, 29)) == "SA_261229_"
    assert suggest_mouse_name("ann", datetime.date(2026, 12, 29)) == "_261229_"


def test_record_each_mouse_with_its_own_weight(site):
    mice = mice_of(site)
    result = record_observations([mice[GOOD], mice[LATE]], NO_OBSERVATION, {GOOD: 19.6, LATE: 19.9}, TODAY)
    assert result.recorded == [GOOD] and result.failed == {} and "too late" in result.late[LATE]
    assert cells(mice[GOOD], "G") == {1: f"{TODAY:%d.%m.%Y}", 2: 3, 5: 0, 15: 0, 20: 19.6}
    assert cells(mice[LATE], "I")[20] is None
    result = record_observations([mice[LATE]], NO_OBSERVATION, {LATE: 19.9}, TODAY, allow_late=True)
    assert result.recorded == [LATE] and cells(mice[LATE], "I")[20] == 19.9
    assert mice_of(site)[LATE].problem == ""


def test_record_refuses(site):
    mice = mice_of(site)
    before = mice[GOOD].sheet.read_bytes()
    both, weights = [mice[GOOD], mice[LATE]], {GOOD: 19.6, LATE: 18.0}  # 18 g: 10 % lost, score 2
    with pytest.raises(ValueError, match=f"{LATE} is above 0"):
        record_observations(both, NO_OBSERVATION, weights, TODAY)
    with pytest.raises(ValueError, match="weight .* missing"):
        record_observations(both, NO_OBSERVATION, {GOOD: 19.6}, TODAY)
    with pytest.raises(ValueError, match="future"):
        record_observations([mice[GOOD]], NO_OBSERVATION, weights, TODAY + datetime.timedelta(days=1))
    with pytest.raises(ValueError, match="no score sheet"):
        record_observations([mice[NO_SHEET]], NO_OBSERVATION, {NO_SHEET: 20}, TODAY)
    assert mice[GOOD].sheet.read_bytes() == before
    result = record_observations([mice[GOOD]], NO_OBSERVATION, weights, TODAY - datetime.timedelta(days=2))
    assert "precedes" in result.failed[GOOD] and mice[GOOD].sheet.read_bytes() == before


def test_no_initial_weight(tmp_path):
    with pytest.raises(ValueError, match="initial weight"):
        Mouse("AB").score(NO_OBSERVATION, 20)


def test_write_score_sheet_cells(tmp_path):
    p = make_sheet(tmp_path / "s.xlsx")
    write_score_sheet_cells(p, {"A2": "AB_270104_001", "B18": 21.5})
    ws = openpyxl.load_workbook(p).worksheets[0]
    assert ws["A2"].value == "AB_270104_001" and ws["B18"].value == 21.5 and ws["A16"].value == "TOTAL SCORE"
    wb = openpyxl.load_workbook(p)
    wb.worksheets[0]["F30"] = "=NOSUCHFUNCTION(1)"
    wb.save(p)
    before = p.read_bytes()
    with pytest.raises(UnsupportedFormulaError):
        write_score_sheet_cells(p, {"A2": "x"})
    assert p.read_bytes() == before


def test_save_report():
    assert SaveReport(changes=["a"]).changes == ("a",) and not SaveReport().saved


# ---------------------------------------------------------------- window
class Saves:
    """Records the calls; ``answers`` replaces the answer to a dry run (True) or saving (False)."""

    def __init__(self):
        self.calls, self.answers = [], {}

    def _save(self, what, form, dry_run):
        self.calls.append((what, dict(form), dry_run))
        return self.answers.get(dry_run, SaveReport(changes=[f"{what} it"], saved=not dry_run))

    def create_mouse(self, form, *, dry_run=True):
        return self._save("mouse", form, dry_run)

    def create_human_subject(self, form, *, dry_run=True):
        return self._save("human", form, dry_run)

    def set_date_of_death(self, form, *, dry_run=True):
        return self._save("death", form, dry_run)

    def suggest_human_subject(self, user):
        return "SA_261229_h0002"


@pytest.fixture(scope="module")
def root():
    tk = pytest.importorskip("tkinter")
    try:
        r = tk.Tk()
    except tk.TclError as err:
        pytest.skip(f"Tk cannot start here: {err}")
    r.withdraw()
    yield r
    r.destroy()


@pytest.fixture
def tab(root, site):
    from test_app_window import FakeDialogs

    from calliopy.app._window import run

    wins = []

    def make(saves=None, answers=None, threaded=False):
        site.saves = saves
        site.menus = {"genotype": ("wt", "Cre"), "origin": ("here", "there"), "licence": ("L1", "L2")}
        win = run(site, block=False, master=root, dialogs=FakeDialogs(answers), threaded=threaded)
        wins.append(win)
        win.tabs.select(1)
        win.top.update()
        win.user_var.set("annasmit")
        win.on_user()
        win.wait()
        return win.mice_tab

    yield make
    for w in wins:
        w.close()


def pick(tab, *names):
    tab.list.selection_clear(0, "end")
    for i, m in enumerate(tab.mice):
        if m.name in names:
            tab.list.selection_set(i)
    tab.on_select()


def on(widget):
    return str(widget.cget("state")) != "disabled"


def form_states(tab):
    return [str(tab.forms.tab(t, "state")) for t in tab.forms.tabs()]


def test_list_is_read_when_the_tab_is_opened(tab, site):
    t = tab(threaded=True)
    assert [t.list.get(i) for i in range(4)] == [m.text for m in t.mice] and len(t.mice) == 4
    colours = [str(t.list.itemcget(i, "foreground")) for i in range(4)]
    assert colours[0] == colours[3] != colours[1] == colours[2]
    assert "Please check on your mice!" in t.win.info.get("1.0", "end")
    asked = len(site.connection.asked)
    t.win.tabs.select(0)
    t.win.tabs.select(1)
    t.win.top.update()
    assert len(site.connection.asked) == asked  # not read again
    t.win.set_theme("dark")
    assert str(t.list.itemcget(1, "foreground")) != colours[1]


def test_without_functions_only_observations(tab):
    t = tab()
    assert form_states(t) == ["normal", "disabled", "disabled"]
    pick(t, GOOD)
    assert on(t.record_button) and on(t.open_button) and not on(t.death_button) and not on(t.create_button)
    pick(t, NO_SHEET)
    assert not on(t.record_button) and not on(t.open_button)


def test_score_follows_the_form(tab):
    t = tab()
    pick(t, GOOD)
    assert "Enter the weight" in t.measures.cget("text")
    t.weight_vars[GOOD].set("18,5")
    assert t._score_labels[GOOD].cget("text") == "1" and t.measures.cget("text") == "Give wet food"
    t.obs_vars["Hunchedposture"].set("1 (persistent)")
    t.obs_vars["Selfmutliation"].set(True)
    t.update_score()
    assert t._score_labels[GOOD].cget("text") == "5" and "Termination" in t.measures.cget("text")
    assert set(t.observations()) == set(OBS) - {"BodyWeight"} and t.observations()["Hunchedposture"] == 3
    pick(t, GOOD, LATE)  # the next observation begins empty
    assert t.observations() == NO_OBSERVATION and list(t.weight_vars) == [GOOD, LATE]


def test_record_and_late_question(tab):
    t = tab(answers={"Late observation": "Yes"})
    pick(t, GOOD, LATE)
    t.on_record()  # without weights
    assert "missing" in t.win.dialogs.calls[-1][2] and not t.win.dialogs.kinds("questdlg")
    t.weight_vars[GOOD].set("19.6")
    t.weight_vars[LATE].set("17")
    t.on_record()
    assert "one mouse at a time" in t.win.dialogs.calls[-1][2]
    t.weight_vars[LATE].set("19.9")
    t.on_record()
    assert len(t.win.dialogs.kinds("questdlg")) == 1 and not t.win.dialogs.kinds("errordlg")
    assert {m.name for m in t.mice if m.problem} == {BROKEN}
    assert cells(t.mice[0], "G")[20] == 19.6 and cells(t.mice[1], "I")[20] == 19.9


def test_late_observation_not_confirmed(tab):
    t = tab()
    pick(t, LATE)
    t.weight_vars[LATE].set("19.9")
    t.on_record()
    assert cells(t.mice[1], "I")[20] is None and t.mice[1].problem


def test_sheet_that_is_open_in_excel(tab, monkeypatch):
    def locked(*args, **kwargs):
        raise PermissionError("in use")

    monkeypatch.setattr("calliopy.twophoton._scoresheet_xlsx._write_cells", locked)
    t = tab()
    pick(t, GOOD)
    t.weight_vars[GOOD].set("19.9")
    t.on_record()
    assert "might be open" in t.win.dialogs.kinds("errordlg")[0][2]


def fill(t):
    t.new_name.set(name(0, 7))
    t.new_vars["date_of_birth"].set("02.10.2026")
    t.new_vars["pyrat_id"].set("X-7")
    t.new_vars["weight"].set("21,4")


def test_new_mouse_is_checked_confirmed_and_saved(tab):
    saves = Saves()
    t = tab(saves, {"New mouse": "Save"})
    assert form_states(t) == ["normal"] * 3
    assert t.new_name.get() == f"SA_{TODAY:%y%m%d}_" and t.new_vars["start_of_experiment"].get() == f"{TODAY:%d.%m.%Y}"
    t.on_create()  # no date of birth
    assert saves.calls == [] and "Date of birth" in t.win.dialogs.calls[-1][2]
    fill(t)
    t.on_create()
    assert [c[2] for c in saves.calls] == [True, False] and saves.calls[0][1] == saves.calls[1][1]
    assert saves.calls[0][1] == {
        "user": "annasmit", "name": name(0, 7), "gender": "F", "genotype": "wt",
        "date_of_birth": datetime.date(2026, 10, 2), "origin": "here", "pyrat_id": "X-7", "licence": "L1",
        "weight": 21.4, "start_of_experiment": TODAY, "registration_code": ""}
    assert t.new_vars["pyrat_id"].get() == "" and "mouse it" in t.win.info.get("1.0", "end")


@pytest.mark.parametrize("answers, asked, saved", [
    ({}, 1, False),  # Cancel is the default
    ({True: SaveReport(errors=["the folder exists"])}, 0, False),
    ({False: SaveReport(changes=["mouse it"], errors=["ExpLog refused; the folder exists now"])}, 1, True),
])
def test_new_mouse_that_is_not_saved(tab, answers, asked, saved):
    saves = Saves()
    saves.answers = answers
    t = tab(saves, {"New mouse": "Save"} if saved else {})
    fill(t)
    t.on_create()
    d = t.win.dialogs
    assert len(d.kinds("questdlg")) == asked and [c[2] for c in saves.calls] == ([True, False] if saved else [True])
    assert [c[2].splitlines()[-1] for c in d.kinds("errordlg")] == [f"- {e}" for r in answers.values() for e in r.errors]
    assert t.new_vars["pyrat_id"].get() == "X-7"  # what was entered stays
    assert "mouse it" not in t.win.info.get("1.0", "end")


def test_human_subject(tab):
    saves = Saves()
    t = tab(saves, {"New human subject": "Save"})
    t.human_var.set(True)
    t.on_human()
    assert t.new_name.get() == "SA_261229_h0002"
    assert all(not w.winfo_manager() for w in t._inputs["mouse"]) and all(w.winfo_manager() for w in t._inputs["human"])
    t.comment.set("left-handed")
    t.on_create()
    assert saves.calls[-1] == ("human", {"user": "annasmit", "name": "SA_261229_h0002", "comment": "left-handed"}, False)
    assert not t.human_var.get() and t.new_name.get() == f"SA_{TODAY:%y%m%d}_"


def test_date_of_death_of_several_mice(tab):
    saves = Saves()
    t = tab(saves, {"Date of death": "Save"})
    assert not on(t.death_button)
    pick(t, GOOD, LATE)
    assert GOOD in t.death_mice.cget("text") and LATE in t.death_mice.cget("text")
    t.on_death()
    assert saves.calls[-1] == ("death", {"user": "annasmit", "mice": [GOOD, LATE], "date": TODAY}, False)
    assert len(t.win.dialogs.kinds("questdlg")) == 1


def test_open_score_sheet(tab, monkeypatch):
    opened = []
    t = tab()
    monkeypatch.setattr("calliopy.app._mice_tab.open_file", opened.append)
    pick(t, GOOD)
    t.open_button.invoke()
    assert opened == [t.mice[0].sheet]
    with pytest.raises(FileNotFoundError):
        mice_module.open_file("no such file.xlsx")


def test_explog_that_fails_is_not_asked_again_by_itself(tab, site, monkeypatch):
    def broken(pi=None):
        site.connection.asked.append(pi)
        raise RuntimeError("HTTP 500")

    monkeypatch.setattr(site.connection, "animals", broken)
    t = tab()
    assert len(t.win.dialogs.kinds("errordlg")) == 1 and t.mice == [] and on(t.reload_button)
    t.win.refresh()
    assert len(t.win.dialogs.kinds("errordlg")) == 1


def test_losses_of_exactly_10_and_20_percent_for_every_weight():
    for tenths in range(100, 401):  # 10.0 to 40.0 g
        initial = tenths / 10
        assert body_weight_score(round(0.8 * initial, 2), initial, math.nan) == 3
        assert body_weight_score(round(0.8 * initial, 2) + 0.01, initial, math.nan) == 2
        assert body_weight_score(round(0.9 * initial, 2), initial, math.nan) == 2
        assert body_weight_score(round(0.9 * initial, 2) + 0.01, initial, math.nan) == 1


def test_testing_version_keeps_existing_score_sheets(tab, site, monkeypatch):
    from calliopy.protect import protect_existing

    protect_existing(site.adata_dir)
    t = tab()
    pick(t, GOOD)
    before = t.mice[0].sheet.read_bytes()
    t.weight_vars[GOOD].set("19.6")
    t.on_record()
    assert "testing version" in t.win.dialogs.kinds("errordlg")[0][2] and t.mice[0].sheet.read_bytes() == before
    opened = []  # the other program gets a copy: it could save its changes
    monkeypatch.setattr(mice_module.subprocess, "Popen", lambda args, **_: opened.append(args[-1]))
    monkeypatch.setattr(mice_module.os, "startfile", opened.append, raising=False)
    mice_module.open_file(t.mice[0].sheet)
    assert opened and mice_module.Path(opened[0]).read_bytes() == before and str(opened[0]) != str(t.mice[0].sheet)

    new = score_sheet_path(site.mouse_dir / "annasmit", name(3, 7))  # a mouse that was made with calliopy
    new.parent.mkdir()
    make_sheet(new, start=f"{TODAY - datetime.timedelta(days=3):%d.%m.%Y}", obs=[], mouse=name(3, 7))
    write_score_sheet_cells(new, {"B1": "x"})
    mice_module.open_file(new)
    assert str(opened[-1]) == str(new)  # not a copy, and calliopy can write to it after the other program did
    monkeypatch.undo()
    code = "import os, sys; open(sys.argv[1] + 'x', 'wb').write(open(sys.argv[1], 'rb').read() + b' '); os.replace(sys.argv[1] + 'x', sys.argv[1])"
    subprocess.run([sys.executable, "-I", "-c", code, str(new)], check=True)
    write_score_sheet_cells(new, {"B1": "y"})
