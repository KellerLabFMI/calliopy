"""calliopy.app window (kalliope.mlapp Data tab) in tkinter.

Skipped when tkinter or a Tcl/Tk display is not available. Windows are created under a hidden
root, never with a running main loop, and closed at teardown; dialogs are replaced by a fake
and the ExpID-level processing functions by recorders.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
import time

import pytest

tk = pytest.importorskip("tkinter")

from test_app_session import site  # noqa: F401  (fixture)
from unprotected import raw_data_open

import calliopy.app as kpkg
from calliopy.app._dispatch import ExpResult
from calliopy.app._session import COLOURS
from calliopy.app._window import _LAMP, run


@pytest.fixture(scope="module")
def root():
    try:
        r = tk.Tk()
    except tk.TclError as err:
        pytest.skip(f"Tk cannot start here: {err}")
    r.withdraw()
    yield r
    r.destroy()


class FakeDialogs:
    """Records every dialog; ``q`` answers questdlg, ``s`` askstring (keyed by title)."""

    def __init__(self, q=None, s=None):
        self.q, self.s, self.calls = dict(q or {}), dict(s or {}), []

    def questdlg(self, title, message, buttons, default=None):
        self.calls.append(("questdlg", title, tuple(buttons), default))
        return self.q.get(title, default)

    def askstring(self, title, prompt, initial=""):
        self.calls.append(("askstring", title))
        return self.s.get(title)

    def errordlg(self, title, message):
        self.calls.append(("errordlg", title, message))

    def msgbox(self, title, message, icon="info"):
        self.calls.append(("msgbox", title, message, icon))

    def kinds(self, kind):
        return [c for c in self.calls if c[0] == kind]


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
def open_window(root, site):  # noqa: F811
    wins = []

    def make(q=None, s=None, threaded=False):
        d = FakeDialogs(q, s)
        w = run(site, block=False, master=root, dialogs=d, threaded=threaded)
        wins.append(w)
        return w

    yield make
    for w in wins:
        w.close()


def choose(win, user="usera", project="PRA", mouse="AA_1", exp=None):
    win.user_var.set(user)
    win.on_user()
    win.project_var.set(project)
    win.on_project()
    win.mouse_var.set(mouse)
    win.on_mouse()
    if exp is not None:
        k = win.session.exp_ids.tolist().index(exp)
        win.exp_list.selection_clear(0, "end")
        win.exp_list.selection_set(k)
        win.on_exp_ids()


def lamp(win):
    return win.lamp.itemcget(win.lamp_item, "fill")


def info_text(win):
    return win.info.get("1.0", "end")


def state(win, name):
    return str(win.buttons[name].cget("state"))


# ---------------------------------------------------------------- lists
def test_selection_chain_fills_widgets(open_window):
    win = open_window()
    assert list(win.user_box.cget("values")) == ["--select--", "usera", "userb", "userc"]
    assert state(win, "load") == "disabled" and state(win, "reload_adata") == "normal"
    choose(win)
    assert sorted(win.project_box.cget("values")) == ["PRA", "PRB"]
    assert list(win.mouse_box.cget("values")) == ["AA_1", "AA_10"]
    items = list(win.exp_list.get(0, "end"))
    assert items[:2] == ["20 - 20 - 2 - c20", "30 - 10 - 1 - c30"] and len(items) == 6
    colours = [win.exp_list.itemcget(i, "foreground") for i in range(len(items))]
    assert colours == [COLOURS[c] for c in ("magenta", "blue", "black", "green", "red", "blue")]
    assert win.top.title() == "AA_1" and "AA_1" in info_text(win)
    win.exp_list.selection_clear(0, "end")
    win.exp_list.selection_set(1)
    win.on_exp_ids()
    assert list(win.stack_list.get(0, "end")) == ["30 - c30", "31 - c31"]
    assert list(win.files_list.get(0, "end")) == [".lvd", "525.bin"]
    assert state(win, "load") == "normal" and lamp(win) == _LAMP["ready"]


def test_fix_reg_button_follows_method(open_window):
    win = open_window()
    choose(win, exp=30)
    assert state(win, "fix_reg") == "disabled"
    assert "Not available in calliopy" in win.fix_tip.text
    assert "not available" in win.status_var.get()
    win.fix_method_var.set("Wid - Manual")
    win._update_fix_button()
    assert state(win, "fix_reg") == "normal" and win.fix_tip.text == ""


# ---------------------------------------------------------------- long steps
def test_register_runs_in_worker_thread(open_window, monkeypatch):
    gate = threading.Event()
    rec = Recorder([ExpResult(30, ("register_bin",), None, None)], gate=gate, log_line="Now processing exp 30")
    monkeypatch.setattr(kpkg, "register_exp", rec, raising=False)
    win = open_window(q={"Batch registration": "Only this animal"}, threaded=True)
    choose(win, exp=30)
    win.on_register()
    assert win.busy and lamp(win) == _LAMP["busy"]
    assert all(state(win, n) == "disabled" for n in win.buttons)
    for _ in range(250):  # the window keeps processing events while the worker runs
        win.top.update()
        win.drain()
        if "Now processing exp 30" in info_text(win):
            break
        time.sleep(0.02)
    assert "Now processing exp 30" in info_text(win) and win.busy
    with pytest.raises(RuntimeError, match="busy"):
        win.run_job("other", lambda: None)
    gate.set()
    win.wait()
    assert not win.busy and lamp(win) == _LAMP["ready"] and state(win, "register") == "normal"
    (args, kwargs), = rec.calls
    assert args[1] == [10, 20, 30, 32, 40, 50]
    assert kwargs == {"reg_on_ch": 1, "missing": "error", "stop_on_error": True}
    assert "done: 1 ExpIDs, 0 failed" in info_text(win)


def test_manual_select_and_present_only(open_window, monkeypatch):
    rec = Recorder([])
    monkeypatch.setattr(kpkg, "register_exp", rec, raising=False)
    win = open_window(q={"Batch registration": "Manually select"}, s={"Batch registration": "[25:35] 80"})
    choose(win, exp=30)
    win.present_var.set(True)
    win.on_present_only()
    win.continue_var.set(True)
    win.on_continue()
    win.on_register()
    (args, kwargs), = rec.calls
    assert args[1] == [30, 32, 80]
    assert kwargs["missing"] == "skip" and kwargs["stop_on_error"] is False


def test_cancelled_question_runs_nothing(open_window, monkeypatch):
    rec = Recorder([])
    monkeypatch.setattr(kpkg, "calc_act", rec, raising=False)
    win = open_window(q={"Batch registration": None})
    choose(win, exp=30)
    win.on_calc_act()
    assert rec.calls == [] and not win.busy


def test_error_is_shown(open_window, monkeypatch):
    rec = Recorder(error=RuntimeError("raw files of stack 31 are absent"))
    monkeypatch.setattr(kpkg, "calc_act", rec, raising=False)
    win = open_window(q={"Batch registration": "Only this animal"}, threaded=True)
    choose(win, exp=30)
    win.on_calc_act()
    win.wait()
    (_, _title, msg), = win.dialogs.kinds("errordlg")
    assert "Calc act failed: RuntimeError: raw files of stack 31 are absent" == msg
    assert msg in info_text(win)
    assert lamp(win) == _LAMP["ready"] and state(win, "calc_act") == "normal"


def test_channel_question(open_window, monkeypatch, site):  # noqa: F811
    site.project_defaults = {"PRA": {"secondary_channels": ["ch610"]}}
    with raw_data_open():
        (site.raw_data_dir / "usera" / "AA_1" / "S1-T30_ch610.bin").write_bytes(b"")
    rec = Recorder([])
    monkeypatch.setattr(kpkg, "calc_act", rec, raising=False)
    win = open_window(q={"Batch registration": "Manually select", "Channel": "2"},
                      s={"Batch registration": "30"})
    choose(win, exp=30)
    win.on_calc_act()
    assert rec.calls[0][1]["calc_on_ch"] == 2
    assert win.dialogs.kinds("questdlg")[-1][1] == "Channel"


def test_check_adata_default_answer(open_window, monkeypatch):
    rec = Recorder([])
    monkeypatch.setattr(kpkg, "adata_check", rec, raising=False)
    win = open_window()
    choose(win, exp=30)
    win.on_check_adata()
    assert rec.calls[0][0][1] == [10, 20, 30, 32, 40, 50, 80]  # default: All project experiments


def test_load_list_failed_reload(open_window, monkeypatch):
    opened = []

    class Viewer:
        def __init__(self, code):
            self.code = code

        def wait(self, timeout):
            if self.code is None:
                raise subprocess.TimeoutExpired("viewer", timeout)
            return self.code

    code = [None]
    monkeypatch.setattr("calliopy.app._window.launch_viewer",
                        lambda files: opened.append([f.name for f in files]) or Viewer(code[0]))
    win = open_window()
    choose(win, exp=30)
    win.files_list.selection_set(0, 1)
    win.on_files()
    win.on_load()
    assert sorted(opened[0]) == ["S1-T30.lvd", "S1-T30_ch525.bin", "S1-T31_ch525.bin"]
    assert "Exp 30 opens in the viewer" in win.status_var.get()
    code[0] = 1
    win.on_load()
    assert "did not open" in win.dialogs.calls[-1][2]
    win.on_list_failed()
    assert win.exp_list.get(1) == "30 - 10 - FAILED"
    win.on_reload_adata()
    assert win.exp_list.get(1) == "30 - 10 - 1 - c30"


# ---------------------------------------------------------------- check reg, fix reg, roi data
def test_check_reg_2p_opens_figure(open_window):
    win = open_window()
    choose(win, exp=30)
    win.on_check_reg()
    tops = [f for f in win.figures if isinstance(f, tuple)]
    assert len(tops) == 1 and tops[0][0].title() == "Check reg - 30"


def test_check_reg_widefield(open_window, monkeypatch):
    import calliopy.viewstack as vs

    rec = Recorder("viewer")
    monkeypatch.setattr(vs, "view_stack", rec)
    win = open_window(q={"Check wid registration": "Entire SiteID"})
    choose(win, "userb", "PRB", "BB_2", exp=60)
    win.on_check_reg()
    assert len(rec.calls) == 2  # one viewer per channel
    assert rec.calls[0][1]["check_reg_exp_ids"] == ["60", "61"]
    assert rec.calls[0][0][0].shape == (5, 6, 2)
    assert any(isinstance(f, tuple) and f[0].title() == "Check reg - channel map" for f in win.figures)


def test_fix_reg_manual(open_window, monkeypatch, site):  # noqa: F811
    import calliopy.viewers as vw

    rec = Recorder("manual window")
    monkeypatch.setattr(vw, "run_register_widefield_exp_manual", rec)
    win = open_window()
    choose(win, exp=30)
    win.fix_method_var.set("2p - Fix outliers")
    win.on_fix_reg()
    assert rec.calls == [] and win.dialogs.kinds("msgbox")
    win.fix_method_var.set("Wid - Manual")
    win.on_fix_reg()
    (args, kwargs), = rec.calls
    assert args == (site.adata_path(30), site.adata_path(10)) and kwargs["block"] is False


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
    choose(win, exp=30)
    win.on_roi_data()
    (args, kwargs), = rec.calls
    assert args[0] == site.adata_path(30) and kwargs["block"] is False
    win.on_roi_data()
    assert len(rec.calls) == 1 and fake.loaded == [site.adata_path(30)]
    choose(win, exp=20)  # no adata file: error dialog, no crash
    win.on_roi_data()
    assert win.dialogs.kinds("errordlg")


def test_close_removes_log_handler(root, site):  # noqa: F811
    win = run(site, block=False, master=root, dialogs=FakeDialogs(), threaded=False)
    handler = win._handler
    assert handler in logging.getLogger("calliopy").handlers
    win.close()
    assert handler not in logging.getLogger("calliopy").handlers and not win.exists()


def test_run_from_environment(root, site, monkeypatch):  # noqa: F811
    if site.explog is None:
        pytest.skip("the environment names an ExpLog file, never a client")
    monkeypatch.setenv("CALLIOPY_RAW_DATA_DIR", str(site.raw_data_dir))
    monkeypatch.setenv("CALLIOPY_ADATA_DIR", str(site.adata_dir))
    monkeypatch.setenv("CALLIOPY_EXPLOG", str(site.explog))
    win = run(block=False, master=root, dialogs=FakeDialogs(), missing="skip")
    try:
        assert win.session.missing == "skip" and win.present_var.get()
    finally:
        win.close()


def test_module_help():
    r = subprocess.run([sys.executable, "-m", "calliopy", "--help"], capture_output=True,
                       text=True, stdin=subprocess.DEVNULL, timeout=120, check=False)
    assert r.returncode == 0 and "--explog" in r.stdout and "CALLIOPY_EXPLOG" in r.stdout


# ---------------------------------------------------------------- themes
def test_theme_switch_recolours_lists(open_window):
    from calliopy.app import _theme

    win = open_window()
    choose(win)
    assert win.theme_name == "normal" and win.theme_var.get() == "Normal"
    for name, pal in _theme.THEMES.items():
        win.theme_var.set(pal.label)
        win.on_theme()
        assert win.theme_name == name
        colours = [win.exp_list.itemcget(i, "foreground") for i in range(win.exp_list.size())]
        assert colours == [_theme.status_colour(pal, c) for c in win.session.exp_colours]
        assert win.info.cget("background") == pal.log_bg
    win.set_theme("dark")
    assert win.exp_list.itemcget(1, "foreground") == _theme.THEMES["dark"].status["blue"] != COLOURS["blue"]
    win.set_theme("oldschool")  # white lists, MATLAB's colours
    assert win.exp_list.cget("background") == "#ffffff"
    assert win.exp_list.itemcget(1, "foreground") == COLOURS["blue"]
    with pytest.raises(ValueError, match="unknown theme"):
        win.set_theme("neon")


def test_scrollbars_only_when_needed(root):
    from calliopy.app._theme import AutoScrollbar

    frame = tk.Frame(root)
    sb = AutoScrollbar(frame, orient="vertical")
    sb.grid(row=0, column=0)
    sb.set(0.0, 1.0)
    assert not sb.winfo_manager()
    sb.set(0.2, 0.6)
    assert sb.winfo_manager() == "grid"
    frame.destroy()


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
    site.account = kpkg.Account(fake.sign_in, kw.get("sign_out", fake.sign_out))
    return fake


def notices(win):
    win.top.update()
    return [w.cget("text") for line in win._notices.values() for w in line.winfo_children()]


def test_without_account_nothing_about_signing_in(open_window):
    win = open_window()
    assert not hasattr(win, "sign_in_button") and win.explog_problem == "" and notices(win) == []


def test_window_opens_before_somebody_is_signed_in(open_window, site):  # noqa: F811
    gate = threading.Event()

    def sign_in():
        assert gate.wait(30)
        return "ann@lab"

    site.account = kpkg.Account(sign_in)
    win = open_window(threaded=True)
    assert win.busy and win.who_text.cget("text") == "Signing in ..."
    assert str(win.user_box.cget("state")) == "disabled" and state(win, "reload_adata") == "disabled"
    reading = threading.Event()  # the lists take a while: the window says so
    startup = win.session.startup
    win.session.startup = lambda: (reading.wait(30), startup())
    gate.set()
    for _ in range(300):
        win.top.update()
        if win.status_var.get() == "Reading ExpLog ...":
            break
        time.sleep(0.02)
    assert win.busy and win.who_text.cget("text") == "Signed in: ann@lab"
    reading.set()
    win.wait()
    assert win.who_text.cget("text") == "Signed in: ann@lab" and win.status_var.get() != "Reading ExpLog ..."
    assert str(win.sign_in_button.cget("state")) == "disabled"  # no sign_out
    choose(win, exp=30)
    assert state(win, "load") == "normal"


def test_sign_in_that_fails_can_be_repeated(open_window, site):  # noqa: F811
    signed(site, RuntimeError("no network"), "ann@lab")
    win = open_window()
    assert win.dialogs.calls == [] and win.who_text.cget("text") == "Not signed in"
    assert notices(win) == ["ExpLog cannot be used: no network", "Try again"]
    assert all(state(win, n) == "disabled" for n in win.buttons)
    assert "ExpLog cannot be used: no network" in info_text(win)
    win.sign_in_button.invoke()
    assert win.signed_in_as == "ann@lab" and notices(win) == []
    assert str(win.user_box.cget("state")) == "readonly" and state(win, "reload_adata") == "normal"


def test_sign_in_as_someone_else(open_window, site):  # noqa: F811
    fake = signed(site, "ann@lab", "bob@lab", RuntimeError("closed"))
    win = open_window()
    choose(win, exp=30)
    win.sign_in_button.invoke()
    assert fake.left == 1 and win.signed_in_as == "bob@lab"
    assert win.session.mouse == "AA_1" and state(win, "load") == "normal"
    win.sign_in_button.invoke()  # nobody signs in: the name of the last person does not stay
    assert win.signed_in_as == "" and state(win, "load") == "disabled"


def test_explog_that_cannot_be_read_after_signing_in(open_window, site, monkeypatch):  # noqa: F811
    signed(site, "ann@lab")
    monkeypatch.setattr("calliopy.app._session.CalliopySession.startup",
                        Recorder(error=RuntimeError("HTTP 500")))
    win = open_window()
    assert win.explog_problem == "ExpLog cannot be used: HTTP 500" and win.signed_in_as == ""


def test_tabs_without_functions_are_gray(open_window, site):  # noqa: F811
    win = open_window()
    assert [win.tabs.tab(i, "text") for i in win.tabs.tabs()] == ["Data", "Mice", "Project", "Metafile"]
    assert [str(win.tabs.tab(i, "state")) for i in win.tabs.tabs()] == ["normal", "normal", "disabled", "disabled"]
    assert "create_project" in win._tab_problem("Project") and win._tab_problem("Data") == ""

    class Saves:
        def update_project(self, form):
            raise AssertionError("not called")

    site.saves = Saves()
    win = open_window()
    assert [str(win.tabs.tab(i, "state")) for i in win.tabs.tabs()] == ["normal", "normal", "normal", "disabled"]
    win.tabs.select(2)
    win.explog_problem = "gone"
    win._update_buttons()
    assert win.tabs.tab("current", "text") == "Data" and win._tab_problem("Project") == win._tab_problem("Mice") == "gone"


def test_notify_from_another_thread(open_window):
    win = open_window()
    pressed = Recorder()
    t = threading.Thread(target=win.notify, args=("new", "There is something new", "Take it", pressed))
    t.start()
    t.join()
    win.drain()
    assert notices(win) == ["There is something new", "Take it"]
    win._notices["new"].winfo_children()[1].invoke()
    assert len(pressed.calls) == 1
    win.notify("new", "")
    win.drain()
    assert notices(win) == []


def test_testing_version(open_window, site):  # noqa: F811
    site.testing = True
    site.__post_init__()
    path = site.adata_path(30)
    before = path.read_bytes()
    win = open_window(q={"Batch registration": "Manually select"}, s={"Batch registration": "30"})
    win.drain()
    assert "Testing version" in win._notices["testing"].winfo_children()[0].cget("text")
    choose(win, exp=30)
    win.on_register()
    win.on_calc_act()
    errors = win.dialogs.kinds("errordlg")
    assert len(errors) == 2 and all("does not change those" in e[2] for e in errors)
    assert path.read_bytes() == before


def test_start_does_not_look_at_all_adata_folders(open_window, site, monkeypatch):  # noqa: F811
    monkeypatch.setattr("calliopy.app._site.list_all_adata_files", lambda *a: pytest.fail("this takes minutes on a file server"))
    win = open_window()
    choose(win, exp=30)
    assert "blue" in win.session.exp_colours
    win.on_reload_adata()
