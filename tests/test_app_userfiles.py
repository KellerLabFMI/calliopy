"""Log and settings of each person: on this computer, on the file server, and in the window."""

import datetime
import json
import os
import socket
import time

import pytest
from qt_helpers import info_text, process
from test_app_session import site  # noqa: F401  (fixture)
from test_app_window import choose, open_window  # noqa: F401  (fixture)

import calliopy.app as kpkg
from calliopy import __version__
from calliopy.app import _userfiles
from calliopy.app._dispatch import ExpResult
from calliopy.app._userfiles import ACTION, LINE, UserFiles, folder_name, line_of

HERE = socket.gethostname().partition(".")[0].lower()


@pytest.fixture
def open_files(tmp_path):
    opened = []

    def make(user="usera", server="server", local="pc1", **kw):
        files = UserFiles(user, tmp_path / server, tmp_path / local, **kw)
        opened.append(files)
        return files

    yield make
    for f in opened:
        f.close()


def entries(root, user="usera"):
    return [json.loads(line) for f in sorted((root / user / "logs").glob("*.jsonl"))
            for line in f.read_text(encoding="utf-8").splitlines()]


def by_other(root, *lines, user="usera", computer="pc9", day="2026-12-01"):
    file = root / user / "logs" / f"{day}_{computer}_7.jsonl"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("".join(json.dumps(
        {"time": f"{day}T10:{i:02d}:00", "kind": LINE, "text": t, "user": user, "computer": computer}) + "\n"
        for i, t in enumerate(lines)), encoding="utf-8")


# ---------------------------------------------------------------- files
def test_an_entry_says_who_where_when_and_with_which_version(open_files, tmp_path):
    files = open_files(person="a@lab")
    files.note(ACTION, "Register data", exp_ids=[30], state="done", seconds=720.0, memory_gb=3.2, error="")
    files.close()
    (entry,) = entries(tmp_path / "server")
    assert entries(tmp_path / "pc1") == [entry]
    now = datetime.datetime.now()
    assert abs(now - datetime.datetime.fromisoformat(entry.pop("time"))) < datetime.timedelta(minutes=1)
    assert entry == {"kind": "action", "text": "Register data", "exp_ids": [30], "state": "done", "seconds": 720.0,
                     "memory_gb": 3.2, "user": "usera", "person": "a@lab", "computer": HERE, "version": __version__}


def test_the_log_only_grows_and_nothing_is_copied_twice(open_files, tmp_path):
    files = open_files()
    for i in range(20):
        files.note(LINE, f"line {i}")
        time.sleep(0.01)
    files.close()
    again = open_files()  # the same process: the same file
    again.note(LINE, "line 20")
    again.close()
    assert [e["text"] for e in entries(tmp_path / "server")] == [f"line {i}" for i in range(21)]
    assert len(list((tmp_path / "server/usera/logs").iterdir())) == 1


def test_without_the_server_nothing_is_lost(open_files, tmp_path, caplog):
    (tmp_path / "server").write_text("no folder")
    files = open_files()
    files.note(LINE, "while it was away")
    files.remember(project="PRA")
    files.close()
    assert files.error and not files._thread.is_alive()
    assert sum("until the file server can be reached" in r.message for r in caplog.records) == 1
    (tmp_path / "server").unlink()
    (left,) = (tmp_path / "pc1/usera/logs").iterdir()
    left.rename(left.with_name(f"2026-12-01_{HERE}_1.jsonl"))  # of an earlier process
    os.utime(tmp_path / f"pc1/usera/logs/2026-12-01_{HERE}_1.jsonl", (time.time() - 3600,) * 2)
    files = open_files("userb")  # whoever comes next in this account
    files.close()
    assert [e["text"] for e in entries(tmp_path / "server")] == ["while it was away"]


def test_the_server_comes_back_while_calliopy_is_open(open_files, tmp_path, monkeypatch):
    monkeypatch.setattr(_userfiles, "AGAIN_S", 0.05)
    (tmp_path / "server").write_text("no folder")
    files = open_files()
    files.note(LINE, "one")
    time.sleep(0.3)
    assert files.error
    (tmp_path / "server").unlink()
    time.sleep(0.5)
    assert not files.error and [e["text"] for e in entries(tmp_path / "server")] == ["one"]


def test_old_files_on_this_computer_go_when_the_server_has_them(open_files, tmp_path):
    for root in ("pc1", "server"):
        by_other(tmp_path / root, "copied")
    by_other(tmp_path / "pc1", "not copied", day="2026-12-02")
    for f in (tmp_path / "pc1/usera/logs").iterdir():
        os.utime(f, (time.time() - 40 * 86400,) * 2)
    open_files().close()
    assert [e["text"] for e in entries(tmp_path / "server")] == ["copied", "not copied"]
    assert [e["text"] for e in entries(tmp_path / "pc1")] == ["not copied"]


def test_history_is_that_of_the_person_from_all_computers(open_files, tmp_path):
    by_other(tmp_path / "server", "first", "second")
    by_other(tmp_path / "server", "third", computer=HERE, day="2026-12-02")
    by_other(tmp_path / "pc1", "only here", computer=HERE, day="2026-12-03")
    by_other(tmp_path / "server", "of someone else", user="userb")
    with open(tmp_path / "server/usera/logs/2026-12-01_pc9_7.jsonl", "a") as f:
        f.write('{"time": "2026-12-01T10:0')  # being written
    got = []
    files = open_files(ready=got.append)
    files.close()
    assert got == [["10:00 03.12.26 - only here", "10:00 02.12.26 - third", "10:01 01.12.26 - second  [pc9]",
                    "10:00 01.12.26 - first  [pc9]"]]
    assert files.history(1) == ["10:00 03.12.26 - only here"]


def test_line_of_an_action():
    entry = {"time": "2026-12-30T09:05:00", "kind": ACTION, "text": "Register data", "exp_ids": list(range(1, 8)),
             "state": "failed", "error": "OSError: no\nfile", "seconds": 725.0, "computer": "pc1"}
    assert line_of(entry, "pc1") == "09:05 30.12.26 - Register data, exp 1, 2, 3, 4, 5 and 2 more: failed (OSError: no file), 12 min"


def test_settings_follow_the_person(open_files, tmp_path):
    first = open_files()
    first.remember(project="PRA", present_only=True)
    first.close()
    second = open_files(local="pc2")
    assert second.wait_settings(5)["project"] == "PRA"
    second.remember(project="PRB")
    second.close()
    third = open_files()  # the copy on this computer is older than that on the server
    kept = third.wait_settings(5)
    assert (kept["project"], kept["present_only"]) == ("PRB", True)
    third.close()
    (tmp_path / "server/usera/settings.json").write_text("{damaged")
    assert open_files().wait_settings(5)["project"] == "PRB"


def test_folder_names():
    assert folder_name("ann.li") == "ann.li" and folder_name("a/b:c") == "a_b_c"
    with pytest.raises(ValueError):
        folder_name(" .. ")


# ---------------------------------------------------------------- window
class Saves:
    def set_exp_group_code(self, form, *, dry_run):
        return kpkg.SaveReport(changes=[f"ExpID {e}: {form['code']}" for e in form["exp_ids"]], saved=not dry_run)


def test_what_was_saved_is_in_the_log(open_window, person, site, tmp_path):  # noqa: F811
    site.saves = Saves()
    win = open_window(q={"Set exp group code": "Save"})
    choose(win, exp=30)
    win.ask_code = lambda *args: ("1", False)
    win.on_set_code()
    win.close()
    (entry,) = (e for e in entries(tmp_path / "server") if e["text"].startswith("Set exp group code"))
    assert (entry["exp_ids"], entry["state"], entry["details"]) == ([30], "saved", ["ExpID 30: 1"])


@pytest.fixture
def person(site, tmp_path, monkeypatch):  # noqa: F811
    """Signs in as ``who[0]``; the settings on this computer are in the folder of the test."""
    from PySide6.QtCore import QSettings

    monkeypatch.setattr("calliopy._qt.settings",
                        lambda name: QSettings(str(tmp_path / "here" / f"{name}.ini"), QSettings.Format.IniFormat))
    who = ["usera@lab"]
    site.user_dir = tmp_path / "server"
    site.account = kpkg.Account(lambda: who[0], lambda: None, lambda name: name.partition("@")[0])
    return who


def until(win, true):
    for _ in range(250):
        process()
        win.drain()
        if true():
            return
        time.sleep(0.02)
    raise AssertionError(info_text(win))


def test_what_a_person_does_is_in_their_log_and_shown_again(open_window, person, tmp_path, monkeypatch):  # noqa: F811
    by_other(tmp_path / "server", "on another computer")
    ran = [[ExpResult(30, ("register_bin",), None, None)], [ExpResult(30, (), None, OSError("no file"))]]
    monkeypatch.setattr(kpkg, "register_exp", lambda *a, **k: ran.pop(0), raising=False)
    win = open_window(q={"Register data": "Only selected (1)"})
    until(win, lambda: "on another computer  [pc9]" in info_text(win))
    choose(win, exp=30)
    win.on_register()
    win.on_register()
    win.close()
    did = [(e["text"], e.get("state"), e.get("exp_ids")) for e in entries(tmp_path / "server") if e["kind"] == ACTION]
    assert did == [("Signed in", None, None), ("Register data", "added to the jobs", [30]), ("Register data", "done", [30]),
                   ("Register data", "added to the jobs", [30]), ("Register data", "failed", [30]), ("Closed calliopy", None, None)]
    done, failed = (e for e in entries(tmp_path / "server") if e.get("state") in ("done", "failed"))
    assert done["user"] == "usera" and done["person"] == "usera@lab" and done["seconds"] >= 0 and done["memory_gb"] > 0
    assert failed["error"] == "OSError: no file"

    win = open_window()
    until(win, lambda: "Register data, exp 30: done" in info_text(win))
    lines = info_text(win)
    assert "Register data, exp 30: failed (OSError: no file)" in lines and "Closed calliopy" in lines
    assert lines.index("Earlier:") < lines.index("Closed calliopy") < lines.index("on another computer")


def test_someone_else_sees_their_own_log_and_choices(open_window, person, tmp_path):  # noqa: F811
    by_other(tmp_path / "server", "of a")
    by_other(tmp_path / "server", "of b", user="userb")
    win = open_window()
    until(win, lambda: "of a" in info_text(win))
    win.continue_box.setChecked(True)
    win.session.update_info("said to a")
    person[0] = "userb@lab"
    win.on_sign_in()
    until(win, lambda: "of b" in info_text(win))
    assert "of a" not in info_text(win) and "said to a" not in info_text(win)
    assert not win.continue_box.isChecked() and win.session.stop_on_error
    person[0] = "usera@lab"
    win.on_sign_in()
    until(win, lambda: "said to a" in info_text(win))
    assert win.continue_box.isChecked() and not win.session.stop_on_error
    win.close()
    assert "said to a" in [e["text"] for e in entries(tmp_path / "server")]
    assert "said to a" not in [e["text"] for e in entries(tmp_path / "server", "userb")]


def test_opens_where_the_person_was(open_window, person, tmp_path):  # noqa: F811
    win = open_window()
    win.wait()
    assert (win.session.user, win.session.project, win.session.mouse) == ("usera", "PRA", "AA_10")
    choose(win, mouse="AA_1", exp=30)
    choose(win, user="userb", project=win.session.projects[0], mouse="")  # looks at those of someone else
    win.close()
    win = open_window()
    win.wait()
    assert (win.session.user, win.project_box.text(), win.mouse_box.text()) == ("usera", "PRA", "AA_1")
    assert 30 in win.session.exp_ids
    win.project_box.set_text("PRB")
    win.on_project()
    win.close()
    win = open_window()
    win.wait()
    assert win.session.project == win.project_box.text() == "PRB"
    win.close()
    file = tmp_path / "server/usera/settings.json"
    file.write_text(json.dumps({**json.loads(file.read_text()), "project": "PRA", "mouse": "gone", "saved": "2099"}))
    win = open_window()
    win.wait()
    assert (win.session.project, win.session.mouse) == ("PRA", "AA_10")


def test_bar_and_panels_are_as_the_person_left_them(open_window, person, tmp_path):  # noqa: F811
    open_window().close()  # from now on the window fits the screen
    win = open_window()
    win.show()
    process()
    usual = win.panels["log"].sizes()
    if not win.tabs.names_shown:
        win.tabs.names_button.click()
    win.tabs.names_button.click()
    win.panels["log"].moveSplitter(usual[0] - 100, 1)
    left = win.panels["log"].sizes()
    assert left[1] > usual[1]
    win.close()
    person[0] = "userb@lab"
    win = open_window()
    win.show()
    process()
    assert win.panels["log"].sizes() == pytest.approx(usual, abs=1)  # fitted to the window, rounded
    win.tabs.names_button.click()  # shows the names
    person[0] = "usera@lab"
    win.on_sign_in()
    win.wait()
    process()
    assert win.panels["log"].sizes() == left and not win.tabs.names_shown
    win.close()
    file = tmp_path / "server/usera/settings.json"
    file.write_text(json.dumps({"panels": {"log": [0, "x"]}, "page_names": 3, "saved": "2099"}))
    win = open_window()
    win.show()
    process()
    assert win.panels["log"].sizes() == pytest.approx(usual, abs=1)  # fitted to the window, rounded


def test_window_opens_where_the_person_left_it(open_window, person, tmp_path):  # noqa: F811
    def opened():
        win = open_window()
        process()
        return win

    opened().close()  # from now on the window fits the screen, as far as it can
    win = opened()
    usual = win.geometry()
    win.resize(win.width(), win.minimumSizeHint().height())
    win.move(win.x(), win.y() + 20)
    process()
    at, panels = win.geometry(), win.panels["log"].sizes()
    assert at != usual
    win.close()
    kept = json.loads((tmp_path / "server/usera/settings.json").read_text())
    assert isinstance(kept[f"window_{HERE}"], str) and kept["panels"]["log"] == panels

    win = opened()
    at = win.geometry()  # Qt may have moved it to fit the screen of the tests
    assert at.size() != usual.size() and win.panels["log"].sizes() == panels
    person[0] = "userb@lab"  # has no place yet: the window stays where it is
    win.on_sign_in()
    process()
    assert win.geometry() == at
    win.showMaximized()
    process()
    win.close()

    win = opened()
    assert win.isMaximized()
    person[0] = "usera@lab"
    win.on_sign_in()
    process()
    assert not win.isMaximized() and win.geometry() == at
    win.close()


def test_a_place_that_cannot_be_used_is_ignored(open_window, person, tmp_path):  # noqa: F811
    file = tmp_path / "server/usera/settings.json"
    file.parent.mkdir(parents=True)
    file.write_text(json.dumps({f"window_{HERE}": "no place", "window_pc9": "of another computer", "saved": "2099"}))
    win = open_window()
    process()
    assert win.isVisible() and win.width() > 400
    win.close()
    file.write_text(json.dumps({f"window_{HERE}": 3, "saved": "2099"}))
    open_window().close()


def test_calliopy_works_when_the_folder_cannot_be_reached(open_window, person, tmp_path):  # noqa: F811
    (tmp_path / "server").write_text("no folder")
    win = open_window()
    choose(win, exp=30)
    win.session.update_info("kept here")
    win.close()
    assert "kept here" in [e["text"] for e in entries(tmp_path / "here/users")]


def test_nothing_is_kept_without_a_folder(open_window, person, site, tmp_path):  # noqa: F811
    site.user_dir = None
    win = open_window()
    choose(win, exp=30)
    win.close()
    assert win.files is None and not (tmp_path / "here/users").exists()
