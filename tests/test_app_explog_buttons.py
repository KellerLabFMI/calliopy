"""calliopy.app: the Project tab and the buttons of the Data tab that save in the ExpLog.

The functions that save are a recorder over the made-up ExpLog, as calliopy has none. The window tests are
skipped without a display.
"""

import datetime

import numpy as np
import pytest
from explog_client import FakeClient
from test_app_session import _exp_log
from test_app_window import FakeDialogs, choose, info_text, root, state  # noqa: F401  (fixture)

from calliopy.app import CalliopySession, ExpResult, SaveReport, Site
from calliopy.app import _window as window_module
from calliopy.io import MatStruct, load_mat, save_mat
from calliopy.viewers import AlignmentDecision


class Client(FakeClient):
    def __init__(self):
        super().__init__(_exp_log())
        self.table = {p["projectid"]: {**p, "name": f"name of {p['projectid']}", "description": "Hypothesis: x ---  --- Paradigm: y"}
                      for p in super().projects()}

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

    def set_analysis_code(self, form, *, dry_run=True):
        return self._save("acode", form, dry_run, lambda: self._set("analysiscode", dict.fromkeys(form["exp_ids"], form["code"])))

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
def open_window(root, site):  # noqa: F811
    wins = []

    def make(q=None):
        wins.append(window_module.run(site, block=False, master=root, dialogs=FakeDialogs(q), threaded=False))
        return wins[-1]

    yield make
    for w in wins:
        w.close()


def project_tab(win, user="usera"):
    win.user_var.set(user)
    win.on_user()
    win.tabs.select(win.tab_frames["Project"])
    win.top.update()
    return win.project_tab


# ---------------------------------------------------------------- projects
def test_projects_are_listed_and_changed(open_window, site):
    win = open_window(q={"Change project": "Save"})
    tab = project_tab(win)
    assert list(tab.list.get(0, "end")) == ["PRA", "PRB"]
    assert {k: v.get() for k, v in tab.vars.items()} == {
        "projectid": "PRA", "name": "name of PRA", "pis": "usera", "status": "", "startdate": "01.01.2020"}
    assert tab.description.get("1.0", "end-1c") == "Hypothesis: x\n\nParadigm: y"
    assert str(tab.entries["projectid"].cget("state")) == "disabled"
    tab.vars["name"].set("Better name")
    tab.description.insert("end", "z\nMore")
    tab.on_save()
    what, form, _ = site.saves.calls[-1]
    assert [c[2] for c in site.saves.calls] == [True, False] and what == "update"
    assert form == {"projectid": "PRA", "name": "Better name", "pis": "usera", "status": "", "startdate": datetime.date(2020, 1, 1),
                    "description": "Hypothesis: x ---  --- Paradigm: yz --- More"}
    assert tab.vars["name"].get() == "Better name" and tab.list.curselection() == (0,)


def test_new_project(open_window, site):
    win = open_window(q={"New project": "Save"})
    tab = project_tab(win)
    tab.on_new()
    assert tab.vars["pis"].get() == "usera" and str(tab.entries["projectid"].cget("state")) == "normal"
    tab.on_save()
    assert "Project ID is missing" in win.dialogs.calls[-1][2] and site.saves.calls == []
    tab.vars["projectid"].set("NEW")
    tab.vars["name"].set("A name")
    site.saves.refuse = {True: "NEW exists"}
    tab.on_save()
    assert "NEW exists" in win.dialogs.kinds("errordlg")[-1][2] and tab.vars["name"].get() == "A name"
    site.saves.refuse = {}
    tab.on_save()
    assert list(tab.list.get(0, "end")) == ["PRA", "PRB", "NEW"] and tab.list.curselection() == (2,)
    assert "NEW" in win.project_box.cget("values") and not tab.new
    assert tab.description.get("1.0", "end").startswith("Description:\n\nHypothesis:")


def test_project_of_another_user_and_without_functions(open_window, site):
    win = open_window()
    tab = project_tab(win)
    win.user_var.set("userc")
    win.on_user()
    assert list(tab.list.get(0, "end")) == ["PRAX"]
    site.saves = None
    win._update_buttons()
    assert str(win.tabs.tab(win.tab_frames["Project"], "state")) == "disabled"


# ---------------------------------------------------------------- codes and status
def test_set_acode(open_window, site):
    win = open_window(q={"Set acode": "Save"})
    choose(win, exp=30)
    win.acode_var.set("7")
    win.on_set_acode()
    assert [c[1:] for c in site.saves.calls] == [({"exp_ids": [30], "code": "7"}, True), ({"exp_ids": [30], "code": "7"}, False)]
    assert "30 - 10 - 7 - c30" in win.exp_list.get(0, "end")


def test_nothing_is_saved_without_a_yes(open_window, site):
    win = open_window()
    choose(win, exp=30)
    win.on_set_acode()
    assert [c[2] for c in site.saves.calls] == [True] and "30 - 10 - 1 - c30" in win.exp_list.get(0, "end")


def test_set_and_reset_status(open_window, site):
    win = open_window(q={"Set check": "Save", "Reset check": "Save"})
    choose(win, exp=30)
    win.status_choice.set("1")
    win.on_set_status()
    assert win.session.raw_data_status([30]) == {30: 1}
    win.on_reset_status()
    assert win.session.raw_data_status([30]) == {30: None}


def test_buttons_without_their_function_are_gray(open_window, site):
    site.saves = None
    win = open_window()
    choose(win, exp=30)
    assert {state(win, n) for n in ("set_acode", "set_status", "reset_status", "inspect_failed", "mark_deletion")} == {"disabled"}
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
    assert state(win, "mark_deletion") == "disabled" and state(win, "set_acode") == "normal"


def test_saving_that_stops_is_not_called_saved(open_window, site):
    win = open_window(q={"Set acode": "Save"})
    choose(win, exp=30)
    site.saves.refuse = {False: "the network is away"}
    win.on_set_acode()
    assert "Not everything was saved" in win.dialogs.kinds("errordlg")[-1][2] and "network" in win.dialogs.kinds("errordlg")[-1][2]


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
    assert s.failed_exp_ids("All in this animal") == [40]  # "AA_1" also finds AA_10, as in MATLAB and in the list
    ids = s.exp_ids.tolist()
    s.exp_ids_changed([ids.index(e) for e in (10, 20, 30)])
    assert s.failed_exp_ids("Just selected") == [20, 30]  # 10 is marked for deletion


@pytest.mark.parametrize("yes", [True, False])
def test_inspect_failed(open_window, site, monkeypatch, yes):
    path = site.adata_path(40)
    path.parent.mkdir(parents=True)
    save_mat(path, {"check_raw": MatStruct(passed=0)})
    monkeypatch.setattr(window_module, "inspect_adata", lambda _site, e: AlignmentDecision(site.adata_path(e), [], ["text"], e))
    win = open_window(q={"Inspect failed": "All in this animal"})
    choose(win, mouse="AA_10", exp=40)
    monkeypatch.setattr("calliopy.viewers._tk_alignment.AlignmentDecisionWindow.wait", lambda w: w.answer(yes))
    win.on_inspect_failed()
    assert win.session.raw_data_status([40]) == {40: 1 if yes else 0} and not win.busy
    assert int(np.ravel(load_mat(path).check_raw.passed)[0]) == int(yes)
    assert ("raw data status 1" in info_text(win)) == yes
