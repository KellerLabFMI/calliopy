"""calliopy.app Mice tab: list, observations, new mouse, date of death.

Made-up mice in a temporary folder. The functions that save are recorders, as calliopy has none.
The window tests are skipped without PySide6.
"""

from __future__ import annotations

import datetime
import math
import subprocess
import sys

import pytest

openpyxl = pytest.importorskip("openpyxl")

from qt_helpers import FakeDialogs, errors, info_text, process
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


@pytest.fixture
def tab(site):
    pytest.importorskip("PySide6")
    from calliopy.app._window import run

    wins = []

    def make(saves=None, answers=None, threaded=False):
        site.saves = saves
        site.menus = {"genotype": ("wt", "Cre"), "origin": ("here", "there"), "licence": ("L1", "L2")}
        win = run(site, block=False, dialogs=FakeDialogs(answers), threaded=threaded)
        wins.append(win)
        win.tabs.setCurrentIndex(1)
        process()
        win.user_box.set_text("annasmit")
        win.on_user()
        win.wait()
        return win.mice_tab

    yield make
    for w in wins:
        w.close()


def pick(tab, *names):
    tab.list.choose([i for i, m in enumerate(tab.mice) if m.name in names])
    tab.on_select()


def on(widget):
    return widget.isEnabled()


def form_states(tab):
    return [tab.forms.isTabEnabled(i) for i in range(3)]


def test_list_is_read_when_the_tab_is_opened(tab, site):
    t = tab(threaded=True)
    assert t.list.texts() == [m.text for m in t.mice] and len(t.mice) == 4
    assert t.list.words() == ["", "problem", "problem", ""]
    assert "Please check on your mice!" in info_text(t.win)
    asked = len(site.connection.asked)
    t.win.tabs.setCurrentIndex(0)
    t.win.tabs.setCurrentIndex(1)
    process()
    assert len(site.connection.asked) == asked  # not read again


def test_without_functions_only_observations(tab):
    t = tab()
    assert form_states(t) == [True, False, False]
    pick(t, GOOD)
    assert on(t.record_button) and on(t.open_button) and not on(t.death_button) and not on(t.create_button)
    pick(t, NO_SHEET)
    assert not on(t.record_button) and not on(t.open_button)


def test_score_follows_the_form(tab):
    t = tab()
    pick(t, GOOD)
    assert "Enter the weight" in t.measures.text()
    t.weights[GOOD].set_text("18,5")
    assert t.scores[GOOD].text() == "1" and t.measures.text() == "Give wet food"
    t.obs["Hunchedposture"].set_text("1 (persistent)")
    t.obs["Selfmutliation"].setChecked(True)
    assert t.scores[GOOD].text() == "5" and "Termination" in t.measures.text()
    assert set(t.observations()) == set(OBS) - {"BodyWeight"} and t.observations()["Hunchedposture"] == 3
    pick(t, GOOD, LATE)  # the next observation begins empty
    assert t.observations() == NO_OBSERVATION and list(t.weights) == [GOOD, LATE]


def test_record_and_late_question(tab):
    t = tab(answers={"Late observation": "Yes"})
    pick(t, GOOD, LATE)
    t.on_record()  # without weights
    assert "missing" in t.win.dialogs.calls[-1][2] and not t.win.dialogs.kinds("questdlg")
    t.weights[GOOD].set_text("19.6")
    t.weights[LATE].set_text("17")
    t.on_record()
    assert "one mouse at a time" in t.win.dialogs.calls[-1][2]
    t.weights[LATE].set_text("19.9")
    t.on_record()
    assert len(t.win.dialogs.kinds("questdlg")) == 1 and not errors(t.win)
    assert {m.name for m in t.mice if m.problem} == {BROKEN}
    assert cells(t.mice[0], "G")[20] == 19.6 and cells(t.mice[1], "I")[20] == 19.9


def test_late_observation_not_confirmed(tab):
    t = tab()
    pick(t, LATE)
    t.weights[LATE].set_text("19.9")
    t.on_record()
    assert cells(t.mice[1], "I")[20] is None and t.mice[1].problem


def test_sheet_that_is_open_in_excel(tab, monkeypatch):
    def locked(*args, **kwargs):
        raise PermissionError("in use")

    monkeypatch.setattr("calliopy.twophoton._scoresheet_xlsx._write_cells", locked)
    t = tab()
    pick(t, GOOD)
    t.weights[GOOD].set_text("19.9")
    t.on_record()
    assert "might be open" in errors(t.win)[0]


def fill(t):
    t.new_name.set_text(name(0, 7))
    t.new["date_of_birth"].set_text("02.10.2026")
    t.new["pyrat_id"].set_text("X-7")
    t.new["weight"].set_text("21,4")


def test_new_mouse_is_checked_confirmed_and_saved(tab):
    saves = Saves()
    t = tab(saves, {"New mouse": "Create mouse"})
    assert form_states(t) == [True] * 3
    assert t.new_name.text() == f"SA_{TODAY:%y%m%d}_" and t.new["start_of_experiment"].text() == f"{TODAY:%d.%m.%Y}"
    t.on_create()  # no date of birth
    assert saves.calls == [] and "Date of birth" in t.win.dialogs.calls[-1][2]
    fill(t)
    t.on_create()
    assert [c[2] for c in saves.calls] == [True, False] and saves.calls[0][1] == saves.calls[1][1]
    assert saves.calls[0][1] == {
        "user": "annasmit", "name": name(0, 7), "gender": "F", "genotype": "wt",
        "date_of_birth": datetime.date(2026, 10, 2), "origin": "here", "pyrat_id": "X-7", "licence": "L1",
        "weight": 21.4, "start_of_experiment": TODAY, "registration_code": ""}
    assert t.new["pyrat_id"].text() == "" and "mouse it" in info_text(t.win)
    (_, title, ((head, rows), (_, changes)), yes, _), = t.win.dialogs.kinds("confirm")
    assert (title, head, yes) == ("New mouse", "New mouse", "Create mouse") and list(changes) == ["mouse it"]
    assert dict(rows) == {
        "Name": name(0, 7), "Gender": "F", "Genotype": "wt", "Date of birth": "02.10.2026", "Origin": "here", "PyRAT ID": "X-7",
        "Licence": "L1", "Weight (g)": "21.4", "Start of experiment": f"{TODAY:%d.%m.%Y}", "Registration code": "-"}


def test_registration_code_is_picked_from_the_list_or_typed(tab):
    saves = Saves()
    saves.registration_codes = lambda user: {"R260102A": f"first of {user}", "R260101B": ""}
    t = tab(saves)
    box = t.new["registration_code"]
    assert box.items() == ["R260102A  first of annasmit", "R260101B"] and box.text() == ""
    box.setCurrentIndex(0)
    box.textActivated.emit(box.currentText())  # as a click in the list
    assert box.text() == "R260102A"
    t.reload()
    t.win.wait()
    assert box.text() == "R260102A"
    t.new["date_of_birth"].set_text("01.10.2026")
    for typed, code in (("R260102A  first of annasmit", "R260102A"), (" R260909C ", "R260909C"), ("", "")):
        box.set_text(typed)
        assert t.new_mouse_form()["registration_code"] == code


def test_without_the_list_of_codes_the_mice_are_still_shown(tab, caplog):
    def fail(user):
        raise OSError("no answer")

    saves = Saves()
    saves.registration_codes = fail
    t = tab(saves)
    assert t.mice and not t.new["registration_code"].items() and "no answer" in caplog.text


def test_days_are_picked_from_a_calendar(tab):
    from PySide6.QtCore import QDate, Qt
    from PySide6.QtTest import QTest

    t = tab(Saves())
    for line in (t.new["date_of_birth"], t.new["start_of_experiment"], t.obs_date, t.death_date):
        line.set_text("02.10.2026")
        QTest.mouseClick(line, Qt.MouseButton.LeftButton)
        calendar = line._calendar
        assert calendar.isVisible() and calendar.selectedDate() == QDate(2026, 10, 2)
        calendar.clicked.emit(QDate(2026, 9, 7))
        assert line.text() == "07.09.2026" and not calendar.isVisible()
    line.set_text("")
    assert line.open_calendar().selectedDate() == QDate.currentDate()
    calendar.close()
    assert line.text() == ""  # closed without a choice


@pytest.mark.parametrize("answers, asked, saved", [
    ({}, 1, False),  # Cancel is the default
    ({True: SaveReport(errors=["the folder exists"])}, 0, False),
    ({False: SaveReport(changes=["mouse it"], errors=["ExpLog refused; the folder exists now"])}, 1, True),
])
def test_new_mouse_that_is_not_saved(tab, answers, asked, saved):
    saves = Saves()
    saves.answers = answers
    t = tab(saves, {"New mouse": "Create mouse"} if saved else {})
    fill(t)
    t.on_create()
    d = t.win.dialogs
    assert len(d.kinds("confirm")) == asked and [c[2] for c in saves.calls] == ([True, False] if saved else [True])
    assert [e.splitlines()[-1] for e in errors(t.win)] == [f"- {e}" for r in answers.values() for e in r.errors]
    assert t.new["pyrat_id"].text() == "X-7"  # what was entered stays
    assert "mouse it" not in info_text(t.win)


def test_human_subject(tab):
    saves = Saves()
    t = tab(saves, {"New human subject": "Create subject"})
    t.human_box.click()
    assert t.new_name.text() == "SA_261229_h0002"
    assert all(w.isHidden() for w in t._inputs["mouse"]) and not any(w.isHidden() for w in t._inputs["human"])
    t.comment.set_text("left-handed")
    t.on_create()
    assert saves.calls[-1] == ("human", {"user": "annasmit", "name": "SA_261229_h0002", "comment": "left-handed"}, False)
    assert not t.human_box.isChecked() and t.new_name.text() == f"SA_{TODAY:%y%m%d}_"


def test_date_of_death_of_several_mice(tab):
    saves = Saves()
    t = tab(saves, {"Date of death": "Save"})
    assert not on(t.death_button)
    pick(t, GOOD, LATE)
    assert GOOD in t.death_mice.text() and LATE in t.death_mice.text()
    t.on_death()
    assert saves.calls[-1] == ("death", {"user": "annasmit", "mice": [GOOD, LATE], "date": TODAY}, False)
    assert len(t.win.dialogs.kinds("confirm")) == 1


def test_open_score_sheet(tab, monkeypatch):
    opened = []
    t = tab()
    monkeypatch.setattr("calliopy.app._mice_tab.open_file", opened.append)
    pick(t, GOOD)
    t.open_button.click()
    assert opened == [t.mice[0].sheet]
    with pytest.raises(FileNotFoundError):
        mice_module.open_file("no such file.xlsx")


def test_explog_that_fails_is_not_asked_again_by_itself(tab, site, monkeypatch):
    def broken(pi=None):
        site.connection.asked.append(pi)
        raise RuntimeError("HTTP 500")

    monkeypatch.setattr(site.connection, "animals", broken)
    t = tab()
    assert len(errors(t.win)) == 1 and t.mice == [] and on(t.reload_button)
    t.win.refresh()
    assert len(errors(t.win)) == 1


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
    t.weights[GOOD].set_text("19.6")
    t.on_record()
    assert "testing version" in errors(t.win)[0] and t.mice[0].sheet.read_bytes() == before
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
