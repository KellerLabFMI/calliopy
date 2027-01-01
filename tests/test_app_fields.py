"""calliopy.app: fields of the experiments of a project, from their definition to the merged dataset.

The ExpLog that keeps them is made up, as calliopy has none. The window tests are skipped without PySide6.
"""

import datetime

import numpy as np
import pytest
from qt_helpers import FakeDialogs, qt
from test_app_explog_buttons import Client, Saves, answers, in_dialog, press, project_tab
from test_app_metafile_tab import answer_all, open_tab, raw_site  # noqa: F401  (fixtures)
from test_projmeta_generate import fakes  # noqa: F401  (fixture)

from calliopy.app import Site
from calliopy.app import _window as window_module
from calliopy.app._fields import (
    SUGGESTIONS,
    ExperimentField,
    ProjectExperiment,
    ProjectFields,
    best_suggestion,
    for_dataset,
    missing_values,
    name_problem,
    parse_value,
    read_project_fields,
    show_value,
    suggest,
)
from calliopy.io import load_metafile

DAY, SITE = SUGGESTIONS
TP = ExperimentField("timepoint", "day of the training", "number")
DRUG = ExperimentField("drug", "what was given", "list", ("saline", "CNO"))
NOTE = ExperimentField("note", "anything", "text")


def run_dialog(do):
    """:func:`in_dialog`, which closes the dialog also when a check in ``do`` fails."""
    def closing(top):
        try:
            do(top)
        except BaseException:
            top.reject()
            raise
    in_dialog(closing)


class WithFields:
    """The part of the ExpLog that keeps the fields."""

    def __init__(self, fields=(TP, DRUG), values=None):
        self.defined = [{"projectid": "PRA", "name": f.name, "meaning": f.meaning, "type": f.kind, "choices": list(f.choices) or None}
                        for f in fields]
        self.values = {30: {"timepoint": 1, "drug": "CNO"}} if values is None else values
        self.fail = ""

    def experiment_fields(self, project):
        if self.fail:
            raise OSError(self.fail)
        return [{**f, "experiments": sum(f["name"] in v for v in self.values.values())} for f in self.defined if f["projectid"] == project]

    def experiment_values(self, project):
        return [{"expid": e, "values": dict(v)} for e, v in self.values.items()]


class FieldClient(WithFields, Client):
    def __init__(self):
        Client.__init__(self)
        WithFields.__init__(self)


class FieldSaves(Saves):
    def create_experiment_field(self, form, *, dry_run=True):
        return self._save("field", form, dry_run, lambda: self.client.defined.append(dict(form)))

    def update_experiment_field(self, form, *, dry_run=True):
        row = next(f for f in self.client.defined if f["name"] == form["name"])
        return self._save("change", form, dry_run, lambda: row.update(form))

    def set_experiment_values(self, form, *, dry_run=True):
        def change():
            for e, new in form["values"].items():
                self.client.values[e] = {k: v for k, v in {**self.client.values.get(e, {}), **new}.items() if v is not None}
        return self._save("values", form, dry_run, change)


@pytest.fixture
def site(tmp_path):
    client = FieldClient()
    (tmp_path / "raw").mkdir()
    (tmp_path / "adata").mkdir()
    return Site(tmp_path / "raw", tmp_path / "adata", connection=client, saves=FieldSaves(client))


@pytest.fixture
def open_window(site):
    wins = []

    def make(q=None):
        wins.append(window_module.run(site, block=False, dialogs=FakeDialogs(q), threaded=False))
        return wins[-1]

    yield make
    for w in wins:
        w.close()


# ---------------------------------------------------------------- without a window
def test_values_that_fit():
    assert [parse_value(TP, t) for t in (" 3 ", "2.5", "-1e3", "")] == [3, 2.5, -1000, None]
    assert isinstance(parse_value(TP, "3"), int) and show_value(3.0) == "3" and show_value(0.1) == "0.1" and show_value(None) == ""
    for text in ("three", "nan", "inf", "1,5"):
        with pytest.raises(ValueError, match="timepoint has to be a number"):
            parse_value(TP, text)
    assert parse_value(DRUG, "CNO") == "CNO" and parse_value(NOTE, " a \n b ") == "a b"
    with pytest.raises(ValueError, match="one of its list"):
        parse_value(DRUG, "cno")


def test_names():
    assert name_problem("drug", ["timepoint"]) == "" == name_problem("timepoint", [])
    assert "already" in name_problem("Drug", ["drug"])
    assert "something else" in name_problem("frame_times", [])
    for bad in ("", "1st", "z-corr", "my drug", "ä", "a" * 64):
        assert "letters" in name_problem(bad, [])


def _experiments():
    def exp(e, mouse, site_id, day):
        return ProjectExperiment(e, mouse, site_id, "", "", "", day and datetime.date(2026, 3, day))
    return [exp(10, "A", 10, 5), exp(11, "A", 11, 5), exp(12, "A", 10, 7), exp(13, "B", 13, 7), exp(14, "B", 13, None), exp(15, "A", 10, 7)]


def test_suggested_time_points():
    rows = _experiments()
    assert suggest(DAY, rows) == {10: 1, 11: 1, 12: 2, 13: 1, 15: 2}  # 14 has no date
    assert suggest(SITE, rows) == {10: 1, 11: 1, 12: 2, 15: 3, 13: 1, 14: 2}

    def found(values):
        return ProjectFields([TP], rows, values)
    assert best_suggestion("timepoint", found({})) == DAY
    assert best_suggestion("timepoint", found({15: {"timepoint": 3}})) == SITE
    assert best_suggestion("timepoint", found({15: {"timepoint": 2.0}})) == DAY


def test_missing_values_and_what_a_dataset_gets():
    values = {10: {"timepoint": 2, "drug": "CNO"}, 11: {"drug": "saline"}}
    assert missing_values([TP, DRUG], values, [12, 11, 10]) == [("timepoint", [11, 12]), ("drug", [12])]
    assert missing_values([DRUG], values, [10, 11]) == []
    rows = for_dataset([TP, DRUG], values, [10, 12])
    assert rows[10] == {"timepoint": 2.0, "drug": "CNO"} and isinstance(rows[10]["timepoint"], float)
    assert np.isnan(rows[12]["timepoint"]) and rows[12]["drug"] == ""


def test_read_project_fields(site):
    found = read_project_fields(site, "PRA")
    assert found.fields == [TP._replace(experiments=1), DRUG._replace(experiments=1)]
    assert [e.exp_id for e in found.experiments] == [10, 20, 30, 32, 40, 50]  # also those without a code, each once
    assert found.experiments[2][:5] == (30, "AA_1", 10, "01.02.2020", "PRA-001")
    assert found.values == {30: {"timepoint": 1, "drug": "CNO"}}
    site.connection.defined.clear()
    assert read_project_fields(site, "PRA").values == {}


# ---------------------------------------------------------------- the Project tab
def test_define_and_change_a_field(open_window, site):
    win = open_window(q={"New field": "Save", "Change field": "Save"})
    tab = project_tab(win)
    rows = [tab.fields.topLevelItem(i) for i in range(2)]
    assert [[r.text(c) for c in range(4)] for r in rows] == [["timepoint", "day of the training", "Number", "1"],
                                                             ["drug", "what was given", "One of a list", "1"]]
    assert tab.new_field_button.isEnabled() and not tab.edit_field_button.isEnabled()
    form = {"projectid": "PRA", "name": "note", "meaning": "anything", "type": "text", "choices": []}
    tab.ask_field = answers(form, None)
    tab.new_field_button.click()
    assert [c[2] for c in site.saves.calls] == [True, False] and site.saves.calls[0][:2] == ("field", form)
    assert tab.fields.chosen == NOTE and tab.edit_field_button.isEnabled()
    tab.edit_field_button.click()  # given up
    assert tab.ask_field.calls[1][3] == NOTE and len(site.saves.calls) == 2


def test_fill_in_keeps_what_was_not_saved(open_window, site):
    win = open_window(q={"Fill in fields": "Save"})
    tab = project_tab(win)
    new = {32: {"timepoint": 2}, 30: {"drug": None}}
    tab.fill_fields = answers((new, False), (new, True), (new, True), ({}, False))
    tab.fill_button.click()
    assert tab.fill_button.text() == "Fill in (2 not saved)" and not site.saves.calls
    site.saves.refuse = {False: "no"}
    tab.fill_button.click()
    assert tab.fill_fields.calls[1][3] == new and tab.unsaved["PRA"] == new  # refused: nothing is lost
    site.saves.refuse = {}
    tab.fill_button.click()
    assert site.saves.calls[-1] == ("values", {"projectid": "PRA", "values": new}, False)
    assert site.connection.values == {30: {"timepoint": 1}, 32: {"timepoint": 2}}
    assert tab.fill_button.text() == "Fill in" and tab.fields.fields[0].experiments == 2
    tab.fill_button.click()
    assert tab.fill_fields.calls[3][3] is None


def test_codes_without_the_fields(open_window, site):
    site.connection.fail = "HTTP 500"
    tab = project_tab(open_window())
    assert tab.codes.topLevelItemCount() == 3 and "HTTP 500" in tab.field_note.text()
    assert not tab.new_field_button.isEnabled() and not tab.fill_button.isEnabled()


def test_the_question_for_a_field(open_window):
    from PySide6.QtWidgets import QPlainTextEdit

    from calliopy.app._field_dialogs import ask_field

    win, seen = open_window(), []

    def define(top):
        name, kind = top.findChild(qt.Line), top.findChild(qt.Choice)
        meaning, choices = top.findChildren(QPlainTextEdit)
        meaning.setPlainText("which one")
        for text in ("", "drug", "dx", "a b"):
            name.set_text(text)
            seen.append(press(top, "Continue"))
        kind.set_text("One of a list")
        name.set_text("virus")
        seen.append((choices.isVisible(), press(top, "Continue")))
        choices.setPlainText("AAV 1\n\n AAV  2 \nAAV 1")
        press(top, "Continue")

    run_dialog(define)
    assert ask_field(win, "PRA", [DRUG]) == {"projectid": "PRA", "name": "virus", "meaning": "which one", "type": "list",
                                             "choices": ["AAV 1", "AAV 2"]}
    assert seen == [False] * 4 + [(True, False)]

    def change(top):
        seen[:] = [top.findChild(qt.Line).isEnabled(), top.findChild(qt.Choice).isEnabled(), press(top, "Continue")]
        top.findChildren(QPlainTextEdit)[1].appendPlainText("ketamine")
        press(top, "Continue")

    run_dialog(change)
    form = ask_field(win, "PRA", [DRUG], DRUG)
    assert form["choices"] == ["saline", "CNO", "ketamine"] and form["name"] == "drug" and seen == [False] * 3


def test_the_window_to_fill_in(open_window, site):
    from PySide6.QtWidgets import QLabel, QStackedWidget, QTreeWidget

    from calliopy.app._field_dialogs import fill_fields

    win, found, seen = open_window(), read_project_fields(site, "PRA"), {}

    def parts(top):
        table = top.findChild(QTreeWidget)
        rows = {int(table.topLevelItem(i).text(0)): table.topLevelItem(i) for i in range(table.topLevelItemCount())}
        mice, codes, pick = [c for c in top.findChildren(qt.Choice) if c.items()[:1] in (["All mice"], ["All codes"], ["timepoint"])]
        return table, rows, mice, codes, pick, top.findChild(QStackedWidget)

    def work(top):
        table, rows, mice, _, pick, entry = parts(top)
        seen["start"] = [rows[30].text(c) for c in (6, 7)], press(top, "Save"), press(top, "Set for selected")
        mice.set_text("AA_1")
        press(top, "Select all shown")
        press(top, "Count for selected")  # only what is empty
        seen["counted"] = {e: r.text(6) for e, r in rows.items()}
        pick.set_text("drug")
        entry.currentWidget().set_text("saline")
        table.clearSelection()
        rows[10].setSelected(True)
        press(top, "Set for selected")
        rows[30].setSelected(True)
        rows[10].setSelected(False)
        press(top, "Clear for selected")
        seen["drug"] = rows[10].text(7), rows[30].text(7)
        pick.set_text("timepoint")
        entry.currentWidget().set_text("x")
        press(top, "Set for selected")
        seen["problem"] = any("has to be a number" in w.text() for w in top.findChildren(QLabel))
        press(top, "Close")

    run_dialog(work)
    changes, save = fill_fields(win, "PRA", found)
    assert seen["start"] == (["1", "CNO"], False, False) and seen["problem"]
    assert seen["counted"] == {10: "1 *", 20: "1 *", 30: "1", 32: "1 *", 40: "", 50: ""}
    assert seen["drug"] == ("saline *", "empty *")
    assert not save and changes == {10: {"timepoint": 1, "drug": "saline"}, 20: {"timepoint": 1}, 32: {"timepoint": 1}, 30: {"drug": None}}

    def back(top):
        _, rows, _, _, _, entry = parts(top)
        seen["again"] = rows[10].text(7)
        press(top, "Undo all changes")
        seen["undone"] = rows[10].text(7), rows[30].text(7), press(top, "Save")
        rows[30].setSelected(True)
        entry.currentWidget().set_text("1")
        press(top, "Set for selected")  # as it was: no change
        seen["same"] = press(top, "Save")
        entry.currentWidget().set_text("4.5")
        press(top, "Set for selected")
        press(top, "Save")

    run_dialog(back)
    assert fill_fields(win, "PRA", found, changes) == ({30: {"timepoint": 4.5}}, True)
    assert seen["again"] == "saline *" and seen["undone"] == ("", "CNO", False) and seen["same"] is False


# ---------------------------------------------------------------- the merged dataset
def test_a_merged_dataset_has_the_fields(open_tab, raw_site, monkeypatch):  # noqa: F811
    kept = WithFields(values={30: {"timepoint": 5, "drug": "CNO"}, 10: {"drug": "saline"}})
    for name in ("experiment_fields", "experiment_values"):
        monkeypatch.setattr(raw_site.connection, name, getattr(kept, name), raising=False)
    tab = open_tab(raw_site)
    asked = answer_all(tab)
    tab.on_new()
    assert "timepoint: ExpID 10" in asked[2][0] and "drug" not in asked[2][0]
    rd = load_metafile(raw_site.adata_dir / "_metaData" / "PRA_M0001.h5")[0, 0].rd
    assert np.isnan(float(np.ravel(rd[0, 0].timepoint)[0])) and float(np.ravel(rd[0, 1].timepoint)[0]) == 5
    assert (rd[0, 0].drug, rd[0, 1].drug) == ("saline", "CNO")

    kept.values = {}
    tab.on_new()
    assert "timepoint: all of them\ndrug: all of them" in asked[5][0]
    kept.fail = "HTTP 500"  # not a file without them, and nobody told
    tab.on_new()
    assert not (raw_site.adata_dir / "_metaData" / "PRA_M0003.h5").exists()
