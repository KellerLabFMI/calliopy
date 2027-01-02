"""calliopy.app: the Project tab and the buttons of the Data tab that save in the ExpLog.

The functions that save are a recorder over the made-up ExpLog, as calliopy has none. The window tests are
skipped without PySide6.
"""

import datetime
import threading

import numpy as np
import pytest
from explog_client import FakeClient
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QPlainTextEdit, QTreeWidget
from qt_helpers import FakeDialogs, errors, info_text, process, qt
from test_app_session import _exp_log
from test_app_window import choose, state
from unprotected import raw_data_open

from calliopy.app import CalliopySession, ExpResult, SaveReport, Site
from calliopy.app import _window as window_module
from calliopy.app._channels import Channel
from calliopy.app._code_dialogs import CODE_TITLE
from calliopy.io import MatStruct, load_mat, save_mat
from calliopy.viewers import AlignmentDecision


class Client(FakeClient):
    def __init__(self):
        super().__init__(_exp_log())
        self.codes = {c: {"projectid": "PRA", "code": c, "description": d, "defined": int(d != "TBD"), "experiments": n, "channels": None}
                      for c, d, n in (("10", "dark", 0), ("1", "TBD", 1), ("2", "treated and their controls", 1))}
        self.table = {p["projectid"]: {**p, "name": f"name of {p['projectid']}", "description": "Hypothesis: x ---  --- Paradigm: y"}
                      for p in super().projects()}

    def exp_group_codes(self, project=None):
        return [c for c in self.codes.values() if c["projectid"] == project]

    def projects(self):
        return list(self.table.values())


class Saves:
    """Changes the client's rows. ``refuse``: errors by dry_run."""

    def __init__(self, client):
        self.client, self.refuse, self.calls = client, {}, []

    def _save(self, what, form, dry_run, change):
        self.calls.append((what, form, dry_run))
        if dry_run in self.refuse:
            return SaveReport(["it"], [self.refuse[dry_run]])
        if not dry_run:
            change()
        return SaveReport([f"{what} it"], saved=not dry_run)

    def create_project(self, form, *, dry_run=True):
        row = {**form, "startdate": form["startdate"].isoformat()}
        return self._save("create", form, dry_run, lambda: self.client.table.__setitem__(form["projectid"], row))

    def update_project(self, form, *, dry_run=True):
        row = {**form, "startdate": form["startdate"] and form["startdate"].isoformat()}
        return self._save("update", form, dry_run, lambda: self.client.table[form["projectid"]].update(row))

    def _set(self, field, values):
        for row in self.client.rows:
            if row["expid"] in values:
                row[field] = values[row["expid"]]

    def set_exp_group_code(self, form, *, dry_run=True):
        return self._save("acode", form, dry_run, lambda: self._set("expgroupcode", dict.fromkeys(form["exp_ids"], form["code"])))

    def define_exp_group_code(self, form, *, dry_run=True):
        row = {"projectid": form["projectid"], "code": form["code"], "description": form["description"], "defined": 1, "experiments": 1,
               "channels": form.get("channels")}
        return self._save("define", form, dry_run, lambda: self.client.codes.update({form["code"]: row}))

    def reword_exp_group_code(self, form, *, dry_run=True):
        return self._save("reword", form, dry_run, lambda: self.client.codes[form["code"]].update(
            {k: form[k] for k in ("description", "channels") if k in form}))

    def mark_for_deletion(self, form, *, dry_run=True):
        return self._save("mark", form, dry_run, lambda: self._set("rawdatastatus", dict.fromkeys(form["exp_ids"], 2)))

    def set_raw_data_status(self, form, *, dry_run=True):
        return self._save("status", form, dry_run, lambda: self._set("rawdatastatus", form["status"]))


@pytest.fixture
def site(tmp_path):
    client = Client()
    (tmp_path / "raw").mkdir()
    (tmp_path / "adata").mkdir()
    return Site(tmp_path / "raw", tmp_path / "adata", connection=client, saves=Saves(client))


@pytest.fixture
def open_window(site):
    wins = []

    def make(q=None):
        wins.append(window_module.run(site, block=False, dialogs=FakeDialogs(q), threaded=False))
        return wins[-1]

    yield make
    for w in wins:
        w.close()


def project_tab(win, user="usera"):
    win.user_box.set_text(user)
    win.on_user()
    win.tabs.setCurrentWidget(win.tab_frames["Project"])
    process()
    return win.project_tab


# ---------------------------------------------------------------- projects
def test_projects_are_listed_and_changed(open_window, site):
    win = open_window(q={"Change project": "Save"})
    tab = project_tab(win)
    assert tab.list.texts() == ["PRA", "PRB"]
    assert {k: v.text() for k, v in tab.entries.items()} == {
        "projectid": "PRA", "name": "name of PRA", "pis": "usera", "status": "", "startdate": "01.01.2020"}
    assert tab.description.toPlainText() == "Hypothesis: x\n\nParadigm: y"
    assert not tab.entries["projectid"].isEnabled()
    tab.entries["name"].set_text("Better name")
    tab.description.appendPlainText("More")
    tab.on_save()
    what, form, _ = site.saves.calls[-1]
    assert [c[2] for c in site.saves.calls] == [True, False] and what == "update"
    assert form == {"projectid": "PRA", "name": "Better name", "pis": "usera", "status": "", "startdate": datetime.date(2020, 1, 1),
                    "description": "Hypothesis: x ---  --- Paradigm: y --- More"}
    assert tab.entries["name"].text() == "Better name" and tab.list.chosen() == [0]


def test_new_project(open_window, site):
    win = open_window(q={"New project": "Save"})
    tab = project_tab(win)
    tab.on_new()
    assert tab.entries["pis"].text() == "usera" and tab.entries["projectid"].isEnabled()
    tab.on_save()
    assert "Project ID is missing" in win.dialogs.calls[-1][2] and site.saves.calls == []
    tab.entries["projectid"].set_text("NEW")
    tab.entries["name"].set_text("A name")
    site.saves.refuse = {True: "NEW exists"}
    tab.on_save()
    assert "NEW exists" in errors(win)[-1] and tab.entries["name"].text() == "A name"
    site.saves.refuse = {}
    tab.on_save()
    assert tab.list.texts() == ["PRA", "PRB", "NEW"] and tab.list.chosen() == [2]
    assert "NEW" in win.project_box.items() and not tab.new
    assert tab.description.toPlainText().startswith("Description:\n\nHypothesis:")


def test_project_of_another_user_and_without_functions(open_window, site):
    win = open_window()
    tab = project_tab(win)
    win.user_box.set_text("userc")
    win.on_user()
    assert tab.list.texts() == ["PRAX"]
    site.saves = None
    win._update_buttons()
    assert win.tabs.problem(win.tabs.indexOf(win.tab_frames["Project"]))


# ---------------------------------------------------------------- codes and status
def answers(*values):
    """A question of the window: gives the values one after the other, and keeps what it was asked."""
    left = list(values)

    def ask(*args):
        ask.calls.append(args)
        return left.pop(0)

    ask.calls = []
    return ask


def test_set_code(open_window, site):
    win = open_window(q={"Set exp group code": "Save"})
    choose(win, exp=30)
    win.ask_code = answers(("2", False))
    win.on_set_code()
    _, project, count, codes, _ = win.ask_code.calls[0]
    assert (project, count) == ("PRA", 1) and [(c.code, c.description, c.defined) for c in codes] == [
        ("1", "", False), ("2", "treated and their controls", True), ("10", "dark", True)]
    form = {"projectid": "PRA", "exp_ids": [30], "code": "2"}
    assert [c[1:] for c in site.saves.calls] == [(form, True), (form, False)]
    assert ("30", "10", "PRA-002", "c30") in win.exp_list.texts()
    choose(win, exp=30)
    win.ask_code = answers(("", False))  # no code any more
    win.on_set_code()
    assert ("30", "10", "", "c30") in win.exp_list.texts()


@pytest.mark.parametrize("picked", [("1", False), ("", True)])
def test_a_code_is_defined_before_it_is_set(open_window, site, picked):
    win = open_window(q={"Set exp group code": "Save", "Define exp group code": "Save"})
    choose(win, exp=20)
    code = picked[0] or "11"
    form = {"projectid": "PRA", "code": code, "description": "in my words"}
    win.ask_code, win.ask_definition = answers(picked, (code, False)), answers(form)
    win.on_set_code()
    assert win.ask_definition.calls[0][1] == "PRA" and win.ask_definition.calls[0][3] == picked[0]
    assert [c[0] for c in site.saves.calls] == ["define", "define", "acode", "acode"]
    assert win.ask_code.calls[1][4] == code  # it is selected when the list comes again
    assert ("20", "20", f"PRA-{code:0>3}", "c20") in win.exp_list.texts()


def test_the_description_of_a_code_is_changed(open_window, site):
    win = open_window(q={"Change exp group code": "Save"})
    choose(win, exp=30)
    form = {"projectid": "PRA", "code": "2", "description": "better words"}
    win.ask_code, win.ask_definition = answers(("2", True), None), answers(form)
    win.on_set_code()
    assert site.saves.calls == [("reword", form, True), ("reword", form, False)]
    assert win.ask_code.calls[1][3][1].description == "better words"


def test_codes_of_a_project(open_window, site):
    win = open_window(q={"Define exp group code": "Save", "Change exp group code": "Save"})
    tab = project_tab(win)

    def shown():
        rows = map(tab.codes.topLevelItem, range(tab.codes.topLevelItemCount()))
        return [tuple(row.text(i) for i in range(3)) for row in rows]

    assert shown() == [("PRA-001", "TBD", "1"), ("PRA-002", "treated and their controls", "1"), ("PRA-010", "dark", "0")]
    assert tab.new_code_button.isEnabled() and not tab.edit_code_button.isEnabled()
    tab.codes.choose("1")
    assert tab.edit_code_button.text() == "Define" and tab.edit_code_button.isEnabled()
    win.ask_definition = answers({"projectid": "PRA", "code": "1", "description": "first"},
                                 {"projectid": "PRA", "code": "1", "description": "the first"},
                                 {"projectid": "PRA", "code": "11", "description": "last"}, None)
    tab.edit_code_button.click()
    assert shown()[0] == ("PRA-001", "first", "1") and tab.codes.chosen.code == "1"
    assert tab.edit_code_button.text() == "Change description"
    tab.edit_code_button.click()
    tab.new_code_button.click()
    assert [c[0] for c in site.saves.calls] == ["define", "define", "reword", "reword", "define", "define"]
    assert shown()[0][1] == "the first" and shown()[-1] == ("PRA-011", "last", "1") and tab.codes.chosen.code == "11"
    tab.new_code_button.click()  # given up
    assert len(site.saves.calls) == 6
    tab.list.choose([1])
    tab.on_select()
    assert shown() == [] and tab.new_code_button.isEnabled()
    tab.on_new()
    assert not tab.new_code_button.isEnabled()


def test_no_code_without_a_definition(open_window, site):
    win = open_window()
    choose(win, exp=20)
    win.ask_code, win.ask_definition = answers(("1", False), None), answers(None)
    win.on_set_code()
    assert site.saves.calls == [] and len(win.ask_code.calls) == 2


def test_two_channels_are_asked_for_before_the_registration(open_window, site, monkeypatch):
    """Exp 20 has the code 2, which has a description but no channels; exp 32 has no code."""
    import calliopy.app as kpkg

    both = [{"channel": "ch525", "type": "activity"}, {"channel": "ch610", "type": "structural"}]
    folder = site.raw_data_folder(20)
    with raw_data_open():
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("S1-T20_ch525.bin", "S1-T20_ch610.bin", "S1-T32_ch525.bin", "S1-T32_ch610.bin"):
            (folder / name).write_bytes(b"")
    done = []
    monkeypatch.setattr(kpkg, "register_exp", lambda s, ids, **k: done.append((ids, k["reg_on_ch"])) or [])
    win = open_window(q={"Change exp group code": "Save", "Define exp group code": "Save", CODE_TITLE: "Save"})
    answers_of = {"Register data": ["Only selected (1)", "Say it now"]}
    monkeypatch.setattr(win.dialogs, "questdlg", lambda title, message, buttons, default=None: answers_of[title].pop(0))
    choose(win, exp=20)
    form = {"projectid": "PRA", "code": "2", "description": "treated and their controls", "channels": both}
    win.ask_definition = answers(form)
    win.on_register()
    assert win.ask_definition.calls[0][4] == ["ch525", "ch610"]
    assert [c[0] for c in site.saves.calls] == ["reword", "reword"] and done == [([20], 1)]
    # no code yet: the code that says it already is enough
    answers_of["Register data"] = ["Only selected (1)", CODE_TITLE]
    choose(win, exp=32)
    win.ask_code = answers(("2", False))
    win.on_register()
    assert [c[0] for c in site.saves.calls[2:]] == ["acode", "acode"] and done[1:] == [([32], 1)]
    # given up: nothing is registered
    site.connection.codes["2"]["channels"] = None
    answers_of["Register data"] = ["Only selected (1)", "Cancel"]
    win.on_register()
    assert len(done) == 2


def test_channels_in_the_definition(open_window):
    from calliopy.app._code_dialogs import CHOOSE, ask_definition
    from calliopy.app._session import ExpGroupCode

    win, seen = open_window(), []
    codes = [ExpGroupCode("2", "dark", True, 3, ())]

    def channels(top):
        return next((c for c in top.findChildren(qt.Choice) if c.isVisibleTo(top)), None)

    def pick(top):
        choice = channels(top)
        seen[:] = [choice.items(), press(top, "Continue")]
        choice.set_text("ch525 activity (primary), ch610 structural")
        press(top, "Continue")

    in_dialog(pick)
    form = ask_definition(win, "PRA", codes, "2", ["ch525", "ch610"])
    both = [{"channel": "ch525", "type": "activity"}, {"channel": "ch610", "type": "structural"}]
    assert form == {"projectid": "PRA", "code": "2", "description": "dark", "channels": both}
    assert seen == [[CHOOSE, "ch525 activity (primary), ch610 structural", "ch610 activity (primary), ch525 structural",
                     "ch525 activity (primary), ch610 activity", "ch610 activity (primary), ch525 activity",
                     "ch525 structural (primary), ch610 structural", "ch610 structural (primary), ch525 structural"], False]
    codes = [ExpGroupCode("2", "dark", True, 3, tuple(Channel(c["channel"], c["type"]) for c in reversed(both)))]

    def change(top):  # what it says is shown, and can be corrected without another description
        choice = channels(top)
        seen[:] = [choice.text(), press(top, "Continue")]
        choice.set_text("ch610 activity (primary), ch525 structural")
        press(top, "Continue")

    in_dialog(change)
    assert ask_definition(win, "PRA", codes, "2")["channels"][0] == {"channel": "ch610", "type": "activity"}
    assert seen == ["ch610 structural (primary), ch525 activity", False]
    in_dialog(lambda top: seen.append(channels(top)) or press(top, "Cancel"))
    ask_definition(win, "PRA", codes)  # a new code of a project: nothing is asked
    assert seen[-1] is None


def test_changing_a_code_keeps_what_else_is_known_about_its_channels(open_window, site):
    """The ExpLog replaces the channels of a code as a whole, so what calliopy does not ask for has to be sent back."""
    from calliopy.app._code_dialogs import ask_definition
    from calliopy.app._session import exp_group_codes

    win = open_window()
    more = {"ch525": {"indicator": "GCaMP8m", "celltype": "Cux2", "labeledby": "Cux2-Cre", "later": 1}, "ch610": {"indicator": "tdTomato"}}
    site.connection.codes["2"]["channels"] = [{"channel": "ch525", "type": "activity", **more["ch525"]},
                                              {"channel": "ch610", "type": "structural", **more["ch610"]}]
    codes = exp_group_codes(site, "PRA")

    def reword(top):
        top.findChild(QPlainTextEdit).setPlainText("other words")
        press(top, "Continue")

    def swap(top):
        next(c for c in top.findChildren(qt.Choice) if c.isVisibleTo(top)).set_text("ch610 activity (primary), ch525 structural")
        press(top, "Continue")

    in_dialog(reword)
    assert ask_definition(win, "PRA", codes, "2")["channels"] == site.connection.codes["2"]["channels"]
    in_dialog(swap)
    assert ask_definition(win, "PRA", codes, "2")["channels"] == [{"channel": "ch610", "type": "activity", **more["ch610"]},
                                                                  {"channel": "ch525", "type": "structural", **more["ch525"]}]


def test_nothing_is_saved_without_a_yes(open_window, site):
    win = open_window()
    choose(win, exp=30)
    win.ask_code = answers(("2", False))
    win.on_set_code()
    assert [c[2] for c in site.saves.calls] == [True] and ("30", "10", "PRA-001", "c30") in win.exp_list.texts()


def test_set_and_reset_status(open_window, site):
    win = open_window(q={"Set check": "Save", "Reset check": "Save"})
    choose(win, exp=30)
    win.status_box.set_text("1")
    win.on_set_status()
    assert win.session.raw_data_status([30]) == {30: 1}
    win.on_reset_status()
    assert win.session.raw_data_status([30]) == {30: None}


def test_buttons_without_their_function_are_gray(open_window, site):
    site.saves = None
    win = open_window()
    choose(win, exp=30)
    assert {state(win, n) for n in ("set_code", "set_status", "reset_status", "inspect_failed", "mark_deletion")} == {"disabled"}
    assert state(win, "check_adata") == "normal"


def test_mark_for_deletion(open_window, site):
    win = open_window(q={"Mark for deletion": "Save"})
    choose(win, exp=30)
    win.on_mark_deletion()
    assert site.saves.calls == [] and "Only experiments that have passed" in win.dialogs.calls[-1][2]
    choose(win, exp=20)
    win.on_mark_deletion()
    assert [c[1:] for c in site.saves.calls] == [({"exp_ids": [20]}, True), ({"exp_ids": [20]}, False)]
    assert win.session.raw_data_status([20]) == {20: 2}


def test_nothing_is_marked_in_the_testing_version(open_window, site):
    site.testing = True
    win = open_window()
    choose(win, exp=20)
    assert state(win, "mark_deletion") == "disabled" and state(win, "set_code") == "normal"


def test_saving_that_stops_is_not_called_saved(open_window, site):
    win = open_window(q={"Set exp group code": "Save"})
    choose(win, exp=30)
    site.saves.refuse = {False: "the network is away"}
    win.ask_code = answers(("2", False))
    win.on_set_code()
    assert "Not everything was saved" in errors(win)[-1] and "network" in errors(win)[-1]


# ---------------------------------------------------------------- the checks
def test_check_saves_the_status(site, monkeypatch):
    passed = {30: True, 32: False, 50: None}
    checked = []

    def check(_site, ids, *, stop_on_error):
        checked.extend(ids)
        return [ExpResult(e, ("x",), None, None, passed[e]) for e in ids]

    monkeypatch.setattr("calliopy.app.adata_check", check)
    s = CalliopySession(site)
    s.startup()
    s.user_changed("usera")
    s.project_changed("PRA")
    s.check_adata([10, 20, 30, 32, 50])
    assert checked == [30, 32, 50]  # 10 and 20 have a status
    assert s.raw_data_status([10, 30, 32, 50]) == {10: 2, 30: 1, 32: 0, 50: None}
    assert [c[1:] for c in site.saves.calls] == [({"status": {30: 1}}, False), ({"status": {32: 0}}, False)]
    site.saves.refuse = {False: "refused"}
    s.site.saves.client.rows[0]["rawdatastatus"] = None
    s.stop_on_error = False
    s.site.forget()
    passed[50] = True
    result = s.check_adata([50])[0]
    assert "not saved" in str(result.error)


def test_failed_experiments(site):
    s = CalliopySession(site)
    s.startup()
    s.user_changed("usera")
    s.project_changed("PRA")
    s.mice_changed("AA_1")
    assert s.failed_exp_ids("Only this animal") == [40]  # "AA_1" also finds AA_10, as in MATLAB and in the list
    ids = s.exp_ids.tolist()
    s.exp_ids_changed([ids.index(e) for e in (10, 20, 30)])
    assert s.failed_exp_ids("Only selected") == [20, 30]  # 10 is marked for deletion


@pytest.mark.parametrize("yes", [True, False])
def test_inspect_failed(open_window, site, monkeypatch, yes):
    path = site.adata_path(40)
    path.parent.mkdir(parents=True)
    save_mat(path, {"check_raw": MatStruct(passed=0)})
    monkeypatch.setattr(window_module, "inspect_adata", lambda _site, e: AlignmentDecision(site.adata_path(e), [], ["text"], e))
    win = open_window(q={"Inspect failed": "Only this animal (1)"})
    choose(win, mouse="AA_10", exp=40)
    monkeypatch.setattr("calliopy.viewers._qt_alignment.AlignmentDecisionWindow.wait", lambda w: w.answer(yes))
    win.on_inspect_failed()
    assert win.session.raw_data_status([40]) == {40: 1 if yes else 0} and not win.busy
    assert int(np.ravel(load_mat(path).check_raw.passed)[0]) == int(yes)
    assert ("raw data status 1" in info_text(win)) == yes


# ---------------------------------------------------------------- recordings that are added while the window is open
def add_mouse(client, mouse="AA_9", project="PRA"):
    """As from another program."""
    row = next(r for r in client.rows if r["project"] == project)
    client.rows.append({**row, "animalid": mouse, "stackid": 990001, "expid": 990000})


@pytest.mark.parametrize("threaded", [False, True])
def test_explog_is_read_again_with_the_button(open_window, site, threaded):
    win = open_window()
    win.threaded = threaded
    assert not win.read_again_button.isEnabled()
    choose(win, "usera", "PRA", "AA_1")
    before = win.session.mice
    add_mouse(site.connection)
    win.refresh()
    assert win.session.mice == before  # not by itself
    win.read_again_button.click()
    win.wait()
    assert win.mouse_box.items() == sorted([*before, "AA_9"]) and not errors(win)
    assert win.session.mouse == win.mouse_box.text() == "AA_1"  # the choice stays
    assert "PRA: new: AA_9" in info_text(win)
    win.read_again_button.click()
    win.wait()
    assert "PRA: no new mice" in info_text(win)


@pytest.mark.parametrize("what", ["project", "user"])
def test_choosing_the_same_project_or_user_reads_explog_again(open_window, site, what):
    win = open_window()
    choose(win, "usera", "PRA", "AA_1")
    add_mouse(site.connection)
    win.on_project() if what == "project" else win.on_user()
    assert "AA_9" in win.mouse_box.items()


class Slow:
    """The client's ``get_exp_log`` waits until ``go`` is set."""

    def __init__(self, client, monkeypatch):
        self.go, self.asked, real = threading.Event(), set(), client.get_exp_log

        def get_exp_log(*args, **kwargs):
            self.asked.add(threading.current_thread())
            assert threading.current_thread() is not threading.main_thread(), "ExpLog was read in the thread of the window"
            assert self.go.wait(20)
            return real(*args, **kwargs)

        monkeypatch.setattr(client, "get_exp_log", get_exp_log)


def test_window_does_not_wait_for_explog(open_window, site, monkeypatch):
    win = open_window()
    choose(win, "usera", "PRA", "AA_1")
    win.threaded = True
    slow = Slow(site.connection, monkeypatch)
    add_mouse(site.connection)

    win.project_box.set_text("PRA")  # read before: shown at once, and usable
    win.on_project()
    assert win.mouse_box.items() and "AA_9" not in win.mouse_box.items() and not win.busy and win.mouse_box.isEnabled()
    win.mouse_box.set_text("AA_1")
    win.on_mouse()
    win.on_project()  # not a second time while it is being read
    win.mouse_box.set_text("AA_1")
    win.on_mouse()
    slow.go.set()
    win.wait()
    assert len(slow.asked) == 1 and "AA_9" in win.mouse_box.items() and win.session.mouse == "AA_1" and "new: AA_9" in info_text(win)

    slow.go.clear()
    win.user_box.set_text("userb")  # not read before: "Working" until it is there
    win.on_user()
    assert win.busy and win.session.user == "usera"
    slow.go.set()
    win.wait()
    assert win.session.user == "userb" and win.session.mice and not errors(win)


def test_what_was_saved_meanwhile_is_not_replaced_by_older_rows(open_window, site, monkeypatch):
    win = open_window()
    choose(win, "usera", "PRA", "AA_1")
    win.threaded = True
    slow = Slow(site.connection, monkeypatch)
    win.on_project()
    monkeypatch.undo()
    site.forget()  # as after saving
    win.session.after_batch()
    new = site.kept_project("PRA", win.session.match == "contains")
    slow.go.set()
    win.wait()
    assert site.kept_project("PRA", win.session.match == "contains") is new


def test_explog_that_cannot_be_read_again(open_window, site, monkeypatch, caplog):
    def fail(*args, **kwargs):
        raise RuntimeError("HTTP 500")

    win = open_window()
    choose(win, "usera", "PRA", "AA_1")
    shown = win.session.exp_items
    monkeypatch.setattr(site.connection, "get_exp_log", fail)
    win.on_project()
    assert not errors(win) and "shown as it was read before" in caplog.text and win.session.exp_items
    win.read_again_button.click()
    assert "HTTP 500" in errors(win)[0] and win.read_again_button.isEnabled()
    win.mouse_box.set_text("AA_1")
    win.on_mouse()
    assert win.session.exp_items == shown


# ---------------------------------------------------------------- the questions themselves
def in_dialog(do):
    """Run ``do(dialog)`` when the next dialog is open."""
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    QTimer.singleShot(50, lambda: do(QApplication.activeModalWidget()))


def press(top, text):
    from PySide6.QtWidgets import QPushButton

    button = next(b for b in top.findChildren(QPushButton) if b.text() == text)
    enabled = button.isEnabled()
    button.click()
    return enabled


def test_ask_code_and_definition(open_window):
    from calliopy.app._code_dialogs import CodeTable, ask_code, ask_definition
    from calliopy.app._session import ExpGroupCode

    win = open_window()
    codes = [ExpGroupCode("1", "", False, 1), ExpGroupCode("2", "dark", True, 3)]
    seen = []

    def pick(top):
        table = top.findChild(CodeTable)
        rows = [table.topLevelItem(i) for i in range(table.topLevelItemCount())]
        seen.extend([[tuple(r.text(i) for i in range(3)) for r in rows], press(top, "Continue"), press(top, "Change description")])
        rows[1].setSelected(True)
        press(top, "Continue")

    in_dialog(pick)
    assert ask_code(win, "PRA", 2, codes) == ("2", False)
    assert seen == [[("PRA-001", "TBD", "1"), ("PRA-002", "dark", "3")], False, False]
    for chosen, text, answer in (("", "New code", ("", True)), ("", "No code", ("", False)), ("1", "Define", ("1", True)),
                                 ("2", "Change description", ("2", True)), ("2", "Cancel", None)):
        in_dialog(lambda top, text=text: press(top, text))
        assert ask_code(win, "PRA", 2, codes, chosen) == answer

    def define(top):
        number, words = top.findChild(qt.Line), top.findChild(QPlainTextEdit)
        first = (number.text(), press(top, "Continue"))
        words.setPlainText("  mine ")
        refused = []
        for text in ("2", "PRA-2", "PRA-002", "a", "PRB-012"):
            number.set_text(text)
            refused.append(press(top, "Continue"))
        seen[:] = [first, refused]
        number.set_text("PRA-12")
        press(top, "Continue")

    in_dialog(define)
    assert ask_definition(win, "PRA", codes) == {"projectid": "PRA", "code": "12", "description": "mine"}
    assert seen == [("PRA-003", False), [False] * 5]

    def reword(top):
        words = top.findChild(QPlainTextEdit)
        seen[:] = [top.findChild(qt.Line).isEnabled(), words.toPlainText(), press(top, "Continue")]
        words.setPlainText("darkness")
        press(top, "Continue")

    in_dialog(reword)
    assert ask_definition(win, "PRA", codes, "2") == {"projectid": "PRA", "code": "2", "description": "darkness"}
    assert seen == [False, "dark", False]


def test_ask_experiments(open_window):
    from calliopy.app._code_dialogs import ask_experiments
    from calliopy.app._metafiles import Experiment

    win = open_window()
    rows = [Experiment(9, "A_1", 5, "03.02.2026", "1", "b"), Experiment(10, "A_1", 5, "01.03.2025", "1", "a"), Experiment(11, "B_1", 6, "", "2", "")]
    seen = []

    def shown(table):
        items = [table.topLevelItem(i) for i in range(table.topLevelItemCount())]
        return [int(i.text(0)) for i in items if not i.isHidden()]

    def choose_some(top):
        table, mice = top.findChild(QTreeWidget), top.findChild(qt.Choice)
        seen.append(shown(table))
        table.sortByColumn(3, Qt.SortOrder.AscendingOrder)
        seen.append(shown(table))
        mice.setCurrentIndex(mice.findText("B_1"))
        seen.append(shown(table))
        press(top, "Take out all shown")
        press(top, "Continue")

    in_dialog(choose_some)
    assert ask_experiments(win, "t", "which", rows) == [9, 10]  # the mouse that is not shown keeps its ticks
    assert seen == [[9, 10, 11], [10, 9, 11], [11]]

    def none_left(top):
        press(top, "Take out all shown")
        seen.append(press(top, "Continue"))
        press(top, "Cancel")

    in_dialog(none_left)
    assert ask_experiments(win, "t", "which", rows, [9]) is None and seen[-1] is False
