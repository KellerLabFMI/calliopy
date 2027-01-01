"""calliopy.app window (kalliope.mlapp Data tab).

Skipped when PySide6 is not installed. Windows are never shown on a screen and are closed at
teardown; dialogs are replaced by a fake and the ExpID-level processing functions by recorders.
"""

from __future__ import annotations

import io
import logging
import queue
import subprocess
import sys
import threading
import time

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QPushButton
from qt_helpers import FakeDialogs, errors, info_text, process, texts
from test_app_session import site  # noqa: F401  (fixture)
from unprotected import raw_data_open

import calliopy.app as kpkg
from calliopy.app._dispatch import ExpResult
from calliopy.app._jobs import ViewerOpening
from calliopy.app._window import run


class Recorder:
    def __init__(self, result=None, error=None, gate=None, log_line=None):
        self.calls, self.result, self.error, self.gate, self.log_line = [], result, error, gate, log_line

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.log_line:
            logging.getLogger("calliopy.app._dispatch").info(self.log_line)
        if self.gate is not None:
            assert self.gate.wait(30)
        if self.error is not None:
            raise self.error
        return self.result


@pytest.fixture
def open_window(site):  # noqa: F811
    wins = []

    def make(q=None, s=None, threaded=False):
        d = FakeDialogs(q, s)
        w = run(site, block=False, dialogs=d, threaded=threaded)
        wins.append(w)
        return w

    yield make
    for w in wins:
        w.close()


def choose(win, user="usera", project="PRA", mouse="AA_1", exp=None):
    win.user_box.set_text(user)
    win.on_user()
    win.wait()
    win.project_box.set_text(project)
    win.on_project()
    win.wait()
    win.mouse_box.set_text(mouse)
    win.on_mouse()
    if exp is not None:
        k = win.session.exp_ids.tolist().index(exp)
        win.exp_list.choose([k])
        win.on_exp_ids()
    win.wait()


def lamp(win):
    return win.lamp.findChildren(QLabel)[0].text()


def state(win, name):
    return "normal" if win.buttons[name].isEnabled() else "disabled"


# ---------------------------------------------------------------- lists
def test_selection_chain_fills_widgets(open_window):
    win = open_window()
    assert win.user_box.items() == ["--select--", "usera", "userb", "userc"]
    assert state(win, "load") == "disabled" and state(win, "reload_adata") == "normal"
    choose(win)
    assert sorted(win.project_box.items()) == ["PRA", "PRB"]
    assert win.mouse_box.items() == ["AA_1", "AA_10"]
    items = win.exp_list.texts()
    assert items[:2] == [("20", "20", "PRA-002", "c20"), ("30", "10", "PRA-001", "c30")] and len(items) == 6
    assert win.exp_list.words() == ["check passed", "registered", "not registered", "to be deleted", "check failed", "has adata"]
    assert win.windowTitle() == "AA_1 - calliopy" and "AA_1" in info_text(win)
    win.exp_list.choose([1])
    win.on_exp_ids()
    assert win.stack_list.texts() == ["30 - c30", "31 - c31"]
    assert win.files_list.texts() == [".lvd", "525.bin"]
    assert state(win, "load") == "normal" and lamp(win) == "Ready"


def test_stage_of_the_experiments_is_read_beside_the_window(open_window, site, monkeypatch):  # noqa: F811
    from calliopy.app import _stage
    from calliopy.io import write_adata

    gate, real = threading.Event(), _stage.stage_of
    monkeypatch.setattr(_stage, "stage_of", lambda path: gate.wait(30) and real(path))
    win = open_window(threaded=True)
    win.user_box.set_text("usera")
    win.on_user()
    for _ in range(500):
        process()
        win.drain()
        if not win.busy:
            break
        time.sleep(0.01)
    assert not win.busy and "..." in win.exp_list.words()  # the list is there and can be used
    gate.set()
    win.wait()
    assert "..." not in win.exp_list.words()
    choose(win, exp=30)
    assert win.exp_list.words()[1] == "registered"

    win.exp_list.verticalScrollBar().setValue(1)
    item = win.exp_list.topLevelItem(1)
    write_adata(site.adata_path(30), {"mean_data": 1.0}, "x")
    win.read_stages()
    win.wait()
    assert win.exp_list.words()[1] == "z stack" and win.exp_list.topLevelItem(1) is item  # the list was not made again
    assert win.exp_list.chosen() == [1]


def test_checks_before_deletion_are_apart_from_the_processing(open_window):
    win = open_window()
    panel = lambda name: win.buttons[name].parentWidget()
    delete = ("check_adata", "list_failed", "inspect_failed", "set_status", "reset_status", "mark_deletion")
    assert len({panel(n) for n in delete}) == 1
    assert "Raw data delete pipeline" in [label.text() for label in panel("mark_deletion").findChildren(QLabel)]
    assert panel("set_code") not in (panel("mark_deletion"), panel("calc_act"))


def test_the_list_of_users_opens_with_everybody(open_window):
    win = open_window()
    win.user_box.set_items([f"user{i}" for i in range(18)])
    win.show()
    win.user_box.showPopup()
    process()
    view = win.user_box.view()
    assert view.verticalScrollBar().maximum() == 0 and view.viewport().height() >= 18 * view.sizeHintForRow(0)
    win.user_box.hidePopup()


# ---------------------------------------------------------------- long steps
def test_register_runs_beside_the_window(open_window, monkeypatch):
    gate = threading.Event()
    rec = Recorder([ExpResult(30, ("register_bin",), None, None)], gate=gate, log_line="Now processing an exp")
    monkeypatch.setattr(kpkg, "register_exp", rec, raising=False)
    win = open_window(q={"Register data": "Only this animal (6)"}, threaded=True)
    choose(win, exp=30)
    win.on_register()
    for _ in range(250):
        process()
        win.drain()
        if "Now processing an exp" in info_text(win):
            break
        time.sleep(0.02)
    assert "Now processing an exp" in info_text(win) and not win.busy
    assert state(win, "load") == state(win, "register") == "normal"
    assert win.job_list.texts() == ["Register data: 1 of 5, AA_1"]
    gate.set()
    win.wait()
    assert state(win, "register") == "normal" and win.job_list.words()[0].startswith("done ")
    assert [args[1] for args, _ in rec.calls] == [[20], [30], [32], [40], [50]]  # exp 10 is locked
    assert rec.calls[0][1] == {"reg_on_ch": 1, "missing": "error", "stop_on_error": True}
    assert "done: 5 ExpIDs, 0 failed" in info_text(win)


def test_only_selected(open_window, monkeypatch):
    rec = Recorder([])
    monkeypatch.setattr(kpkg, "register_exp", rec, raising=False)
    win = open_window(q={"Register data": "Only selected (3)"})
    choose(win, exp=30)
    win.exp_list.choose([win.session.exp_ids.tolist().index(e) for e in (50, 10, 30)])
    win.on_exp_ids()
    win.on_register()
    assert [args[1] for args, _ in rec.calls] == [[30], [50]]  # exp 10 is locked
    assert "1 of 3 experiments are left out, because their adata is locked" in info_text(win)


def test_a_job_goes_on_after_errors_and_says_which_failed(open_window, monkeypatch):
    def register(_site, ids, **_kw):
        if ids[0] in (20, 40):
            raise FileNotFoundError(f"raw files are missing: S1-T{ids[0]}.lvd")
        return [ExpResult(ids[0], ("register_bin",), None, None)]

    monkeypatch.setattr(kpkg, "register_exp", register, raising=False)
    win = open_window(q={"Register data": "Only this animal (6)"})
    choose(win, exp=30)
    win.on_register()
    assert errors(win)[-1].splitlines() == [
        "Register data: 2 of 5 experiments failed",
        "exp 20 failed: FileNotFoundError: raw files are missing: S1-T20.lvd", "exp 40 failed: FileNotFoundError: raw files are missing: S1-T40.lvd"]
    assert win.job_list.words()[0].startswith("2 failed") and "done: 5 ExpIDs, 2 failed" in info_text(win)
    assert "exp 40 failed: FileNotFoundError: raw files are missing: S1-T40.lvd" in info_text(win)


def test_cancelled_question_runs_nothing(open_window, monkeypatch):
    rec = Recorder([])
    monkeypatch.setattr(kpkg, "calc_act", rec, raising=False)
    win = open_window(q={"Calculate activity": None})
    choose(win, exp=30)
    win.on_calc_act()
    assert rec.calls == [] and not win.busy


def test_error_is_shown(open_window, monkeypatch):
    rec = Recorder(error=RuntimeError("raw files of stack 31 are absent"))
    monkeypatch.setattr(kpkg, "calc_act", rec, raising=False)
    win = open_window(q={"Calculate activity": "Only selected (1)"}, threaded=True)
    choose(win, exp=30)
    win.on_calc_act()
    win.wait()
    assert errors(win) == ["Calculate activity: exp 30 failed: RuntimeError: raw files of stack 31 are absent"]
    assert "exp 30 failed: RuntimeError: raw files of stack 31 are absent" in info_text(win)
    assert lamp(win) == "Ready" and state(win, "calc_act") == "normal"


def test_two_channels_need_a_code_first(open_window, monkeypatch, site):  # noqa: F811
    with raw_data_open():
        (site.raw_data_dir / "usera" / "AA_1" / "S1-T30_ch610.bin").write_bytes(b"")
    rec = Recorder([])
    monkeypatch.setattr(kpkg, "calc_act", rec, raising=False)
    win = open_window(q={"Calculate activity": "Only selected (1)"})
    choose(win, exp=30)
    asked = []
    monkeypatch.setattr(win.session, "without_channels", lambda ids, new: {} if asked else {("PRA", "2"): [30]})
    monkeypatch.setattr(win, "set_code", lambda ids, then, code: asked.append((ids, code)) or then())
    win.on_calc_act()
    assert not asked and not rec.calls  # not the button that sets it
    monkeypatch.setattr(win.dialogs, "questdlg", lambda title, message, buttons, default=None: default)
    win.on_calc_act()
    assert asked == [([30], "2")] and len(rec.calls) == 1 and rec.calls[0][1]["calc_on_ch"] == 1


def test_what_a_step_runs_on(open_window, monkeypatch):
    rec = Recorder([])
    monkeypatch.setattr(kpkg, "adata_check", rec, raising=False)
    win = open_window()
    choose(win, exp=30)
    win.on_check_adata()
    assert [args[1] for args, _ in rec.calls] == [[30]]  # Enter takes the smallest
    assert win.dialogs.kinds("questdlg")[-1][2] == ("Only selected (1)", "Only this animal (6)", "All project experiments (7)", "Cancel")
    win.dialogs.q["Check adata"] = "All project experiments (7)"
    win.on_check_adata()
    assert [args[1] for args, _ in rec.calls[1:]] == [[e] for e in (20, 30, 32, 40, 50, 80)]  # exp 10 is locked
    win.dialogs.q["Check adata"] = "Cancel"
    win.on_check_adata()
    assert len(rec.calls) == 7


def test_load_list_failed_reload(open_window, monkeypatch):
    opened = []

    class Viewer:
        def __init__(self, code):
            self.code, self.stdin, self.stdout = code, io.BytesIO(), ['["Aux file", 40]\n'] + ['[null, 100]\n'] * (not code)

        def poll(self):
            return self.code

        def wait(self):
            return self.code or 0

    code = [None]
    monkeypatch.setattr("calliopy.app._window.launch_viewer",
                        lambda files, **options: opened.append([f.name for f in files]) or Viewer(code[0]))
    win = open_window()
    choose(win, exp=30)
    win.files_list.choose([0, 1])
    win.on_files()
    win.on_load()
    assert sorted(opened[0]) == ["S1-T30.lvd", "S1-T30_ch525.bin", "S1-T31_ch525.bin"]
    assert "Exp 30 opens in the viewer" in win.status.text()
    code[0] = 1
    win.on_load()
    assert "did not open" in errors(win)[-1]
    win.on_list_failed()
    assert win.exp_list.words()[1] == "registration failed"
    win.on_reload_adata()
    assert win.exp_list.texts()[1] == ("30", "10", "PRA-001", "c30")
    viewer = win.viewers[0]
    assert not viewer.stdin.closed
    win.close()
    assert viewer.stdin.closed  # which closes the viewer


# ---------------------------------------------------------------- files, roi data
def until(win, condition, seconds=20):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end
        process()
        win.drain()
        time.sleep(0.01)


def test_a_viewer_that_opens_is_in_the_list_of_jobs(open_window, monkeypatch):
    lines = queue.Queue()

    class Viewer:
        stdin, stdout = io.BytesIO(), iter(lines.get, None)
        poll = wait = staticmethod(lambda: 0)

    monkeypatch.setattr("calliopy.app._window.launch_viewer", lambda *_, **__: Viewer())
    win = open_window(threaded=True)
    choose(win, exp=30)
    win.on_load()
    until(win, lambda: win.job_list.texts() == ["Data viewer: 30"])
    assert win.job_list.words() == ["opening"]
    lines.put('["Times of the images, ch470", 62]')
    until(win, lambda: win.job_list.words() == ["62 %"])
    assert not win.jobs.active()  # it does not wait for the jobs, and they not for it
    win.job_list.choose([0])
    win._show_jobs()
    assert win.remove_button.text() == "Close the viewer"
    lines.put("[null, 100]")
    until(win, lambda: win.job_list.texts() == [])
    win.openings.append(ViewerOpening(30))
    win.openings[0].viewer = Viewer()
    win._show_jobs()
    win.job_list.choose([0])
    win.on_remove_job()
    assert Viewer.stdin.closed
    win.openings.clear()
    lines.put(None)


def test_files_are_ticked(open_window):
    win = open_window()
    choose(win, exp=30)
    files = win.files_list
    assert files.texts() == [".lvd", "525.bin"]
    files.choose([1])
    assert files.chosen() == [1] and not files.everything.isChecked()
    files.everything.click()
    assert files.chosen() == win.session.file_selection == [0, 1]
    files._boxes[0].click()
    assert win.session.file_selection == [1] and not files.everything.isChecked()
    files._boxes[0].click()
    assert files.everything.isChecked()
    files.everything.click()
    assert files.chosen() == win.session.file_selection == []


def test_roi_data_opens_then_reloads(open_window, monkeypatch, site):  # noqa: F811
    import calliopy.roiquest as rq

    class FakeRoiQuest:
        def __init__(self):
            self.loaded = []

        def exists(self):
            return True

        def load(self, path, orig=None):
            self.loaded.append(path)

        def raise_window(self):
            pass

    fake = FakeRoiQuest()
    rec = Recorder(fake)
    monkeypatch.setattr(rq, "run", rec)
    win = open_window()
    monkeypatch.setattr(win.session, "roi_widefield_file", lambda: None)  # such as EEG
    choose(win, exp=30)
    win.on_roi_data()
    (args, kwargs), = rec.calls
    assert args[0] == site.adata_path(30) and kwargs["block"] is False
    win.on_roi_data()
    assert len(rec.calls) == 1 and fake.loaded == [site.adata_path(30)]
    choose(win, exp=20)  # no adata file: error dialog, no crash
    win.on_roi_data()
    assert errors(win)


def test_roi_data_shows_all_days_of_a_two_photon_site(open_window, monkeypatch, site):  # noqa: F811
    from calliopy.roiquest import _site_window

    class FakeSiteWindow:
        def __init__(self, files, shown, **kwargs):
            self.files, self.shown, self.kwargs, self.open, self.raised, self.may_close = files, shown, kwargs, True, 0, True
            made.append(self)

        def exists(self):
            return self.open

        def raise_window(self):
            self.raised += 1

        def close(self):
            self.open = not self.may_close
            return self.may_close

    made = []
    monkeypatch.setattr(_site_window, "SiteWindow", FakeSiteWindow)
    files = [(10, site.adata_path(10)), (30, site.adata_path(30))]
    win = open_window()
    monkeypatch.setattr(win.session, "roi_site_files", lambda: files)
    choose(win, exp=30)
    win.on_roi_data()
    assert made[0].files == files and made[0].shown == 30 and made[0].kwargs["may_save"]([10])
    win.on_roi_data()
    assert len(made) == 1 and made[0].raised == 1
    made[0].kwargs["saved"]("7 cells saved")
    assert "RoiQuest: 7 cells saved" in win.info.toPlainText()
    files = files[1:]
    made[0].may_close = False  # it has changes that the person wants to keep
    win.on_roi_data()
    assert len(made) == 1
    assert not win.close() and win.exists()
    made[0].may_close = True
    win.on_roi_data()
    assert len(made) == 2 and not made[0].open


def test_close_removes_log_handler(site):  # noqa: F811
    win = run(site, block=False, dialogs=FakeDialogs(), threaded=False)
    handler = win._handler
    assert handler in logging.getLogger("calliopy").handlers
    win.close()
    assert handler not in logging.getLogger("calliopy").handlers and not win.exists()


def test_run_from_environment(site, monkeypatch):  # noqa: F811
    if site.explog is None:
        pytest.skip("the environment names an ExpLog file, never a client")
    monkeypatch.setenv("CALLIOPY_RAW_DATA_DIR", str(site.raw_data_dir))
    monkeypatch.setenv("CALLIOPY_ADATA_DIR", str(site.adata_dir))
    monkeypatch.setenv("CALLIOPY_EXPLOG", str(site.explog))
    win = run(block=False, dialogs=FakeDialogs(), missing="skip")
    try:
        assert win.session.missing == "error"  # the window never processes a part of an experiment
    finally:
        win.close()


def test_module_help():
    r = subprocess.run([sys.executable, "-m", "calliopy", "--help"], capture_output=True,
                       text=True, stdin=subprocess.DEVNULL, timeout=120, check=False)
    assert r.returncode == 0 and "--explog" in r.stdout and "CALLIOPY_EXPLOG" in r.stdout


# ---------------------------------------------------------------- signing in, tabs, messages
class FakeAccount:
    """Signs in the persons of ``who`` one after the other; an exception stands for a failure."""

    def __init__(self, *who):
        self.who, self.left = list(who), 0

    def sign_in(self):
        if isinstance(self.who[0], Exception):
            raise self.who.pop(0)
        return self.who[0]

    def sign_out(self):
        self.left += 1
        self.who.pop(0)


def signed(site, *who, **kw):  # noqa: F811
    fake = FakeAccount(*who)
    site.account = kpkg.Account(fake.sign_in, kw.get("sign_out", fake.sign_out), kw.get("user"))
    return fake


def notices(win):
    process()
    win.drain()
    return [t for line in win._notices.values() for t in texts(line)]


def test_without_account_nothing_about_signing_in(open_window):
    win = open_window()
    assert win.sign_in_button.isHidden() and win.explog_problem == "" and notices(win) == []


def test_window_opens_before_somebody_is_signed_in(open_window, site):  # noqa: F811
    gate = threading.Event()

    def sign_in():
        assert gate.wait(30)
        return "ann@lab"

    site.account = kpkg.Account(sign_in)
    win = open_window(threaded=True)
    assert win.busy and win.who_text.text() == "Signing in ..."
    assert not win.user_box.isEnabled() and state(win, "reload_adata") == "disabled"
    reading = threading.Event()  # the lists take a while: the window says so
    startup = win.session.startup
    win.session.startup = lambda: (reading.wait(30), startup())
    gate.set()
    for _ in range(300):
        process()
        if win.status.text() == "Reading ExpLog ...":
            break
        time.sleep(0.02)
    assert win.busy and win.who_text.text() == "Signed in: ann@lab"
    reading.set()
    win.wait()
    assert win.who_text.text() == "Signed in: ann@lab" and win.status.text() != "Reading ExpLog ..."
    assert not win.sign_in_button.isEnabled()  # no sign_out
    choose(win, exp=30)
    assert state(win, "load") == "normal"


def test_sign_in_that_fails_can_be_repeated(open_window, site):  # noqa: F811
    signed(site, RuntimeError("no network"), "ann@lab")
    win = open_window()
    assert win.dialogs.calls == [] and win.who_text.text() == "Not signed in"
    assert notices(win) == ["ExpLog cannot be used: no network", "Try again"]
    assert all(state(win, n) == "disabled" for n in win.buttons)
    assert "ExpLog cannot be used: no network" in info_text(win)
    win.sign_in_button.click()
    assert win.signed_in_as == "ann@lab" and notices(win) == []
    assert win.user_box.isEnabled() and state(win, "reload_adata") == "normal"


def test_sign_in_as_someone_else(open_window, site):  # noqa: F811
    fake = signed(site, "ann@lab", "bob@lab", RuntimeError("closed"))
    win = open_window()
    choose(win, exp=30)
    win.sign_in_button.click()
    assert fake.left == 1 and win.signed_in_as == "bob@lab"
    assert win.session.mouse == "AA_1" and state(win, "load") == "normal"
    win.sign_in_button.click()  # nobody signs in: the name of the last person does not stay
    assert win.signed_in_as == "" and state(win, "load") == "disabled"


def test_own_user_is_selected_after_signing_in(open_window, site):  # noqa: F811
    signed(site, "usera@lab", "userb@lab", "gone@lab", user=lambda who: who.partition("@")[0])
    win = open_window()
    assert win.session.user == win.user_box.text() == "usera" and win.session.project and win.session.mice
    choose(win, user="userb")  # the data of others can still be shown
    assert win.session.user == win.user_box.text() == "userb"
    win.sign_in()  # the same person again, for example after an error: nothing is changed
    assert win.session.user == "userb"
    win.user_box.set_text("usera")
    win.on_user()
    win.sign_in_button.click()  # someone else
    assert win.signed_in_as == "userb@lab" and win.session.user == win.user_box.text() == "userb"
    win.sign_in_button.click()  # not in the list: the selection stays, no error
    assert win.signed_in_as == "gone@lab" and win.session.user == "userb" and errors(win) == []


def test_own_user_who_is_not_in_the_list(open_window, site):  # noqa: F811
    signed(site, "gone@lab", user=lambda who: who.partition("@")[0])
    win = open_window()
    assert win.session.user == win.user_box.text() == win.session.users[0] and errors(win) == []
    assert "no user gone in the list" in info_text(win)


def test_explog_that_cannot_be_read_after_signing_in(open_window, site, monkeypatch):  # noqa: F811
    signed(site, "ann@lab")
    monkeypatch.setattr("calliopy.app._session.CalliopySession.startup",
                        Recorder(error=RuntimeError("HTTP 500")))
    win = open_window()
    assert win.explog_problem == "ExpLog cannot be used: HTTP 500" and win.signed_in_as == ""


def test_tabs_without_functions_are_gray(open_window, site):  # noqa: F811
    win = open_window()
    assert [win.tabs.name(i) for i in range(5)] == ["Data", "Mice", "Project", "Merged datasets", "Import images"]
    assert [not win.tabs.problem(i) for i in range(5)] == [True, True, False, False, False]
    assert "create_project" in win._tab_problem("Project") and win._tab_problem("Data") == ""

    class Saves:
        def update_project(self, form):
            raise AssertionError("not called")

    site.saves = Saves()
    win = open_window()
    assert [not win.tabs.problem(i) for i in range(5)] == [True, True, True, False, False]
    win.tabs.setCurrentIndex(2)
    win.explog_problem = "gone"
    win._update_buttons()
    assert win.tabs.currentIndex() == 0 and win._tab_problem("Project") == win._tab_problem("Mice") == "gone"


def test_bar_with_the_pages(open_window):
    win = open_window()
    bar = win.tabs.list
    assert [bar.item(i).text() for i in range(5)] == ["Data", "Mice", "Project", "Merged datasets", "Import images"]
    assert "Project: " in bar.item(2).toolTip() and not bar.item(2).flags() & Qt.ItemFlag.ItemIsEnabled
    bar.setCurrentRow(1)
    assert win.tabs.currentWidget() is win.mice_tab
    win.tabs.setCurrentIndex(0)
    assert bar.currentRow() == 0
    wide = bar.width()
    win.tabs.names_button.click()
    assert bar.item(1).text() == "" and bar.item(1).toolTip() == "Mice" and bar.width() < wide
    assert not open_window().tabs.names_shown  # remembered
    win.tabs.names_button.click()
    assert bar.item(1).text() == "Mice" and bar.width() == wide and open_window().tabs.names_shown


def test_notify_from_another_thread(open_window):
    win = open_window()
    pressed = Recorder()
    t = threading.Thread(target=win.notify, args=("new", "There is something new", "Take it", pressed))
    t.start()
    t.join()
    win.drain()
    assert notices(win) == ["There is something new", "Take it"]
    win._notices["new"].findChild(QPushButton).click()
    assert len(pressed.calls) == 1
    win.notify("new", "")
    win.drain()
    assert notices(win) == []


def test_testing_version(open_window, site):  # noqa: F811
    site.testing = True
    site.__post_init__()
    path = site.adata_path(30)
    before = path.read_bytes()
    win = open_window(q={})
    win.drain()
    assert "Testing version" in texts(win._notices["testing"])[0]
    choose(win, exp=30)
    win.on_register()
    win.on_calc_act()
    assert len(errors(win)) == 2 and all("does not change those" in e for e in errors(win))
    assert path.read_bytes() == before


def test_start_does_not_look_at_all_adata_folders(open_window, site, monkeypatch):  # noqa: F811
    monkeypatch.setattr("calliopy.app._site.list_all_adata_files", lambda *a: pytest.fail("this takes minutes on a file server"))
    win = open_window()
    choose(win, exp=30)
    assert "blue" in win.session.exp_colours
    win.on_reload_adata()


def test_a_walkthrough_that_was_seen_is_kept(open_window):
    win = open_window()
    assert win.files is None or not win.known("roiquest")
    win.mark("roiquest")
    win.mark("another")
    assert win.known("roiquest") and win.known("another") and not win.known("a third")
