"""Freezes and sudden closes: what is kept of them, and what the next start says."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path

import pytest
from qt_helpers import info_text, process, texts
from test_app_session import site  # noqa: F401  (fixture)
from test_app_userfiles import HERE, entries, person, until  # noqa: F401  (fixture)
from test_app_window import choose, open_window  # noqa: F401  (fixture)

from calliopy.app import _crash, _report_window
from calliopy.app import _report as report
from calliopy.app._crash import CLOSED, FROZE, RESTARTED, Watch, left_over

OTHER = """
import faulthandler, sys, threading, time
from calliopy.app import _crash
_crash.STILL_S = float(sys.argv[2])
watch = _crash.Watch(sys.argv[1], "1.2")
watch.begin()
watch.user("usera")
watch.step("Load")
watch.beat(["Register data"])
def stands_still():
    print("there", flush=True)
    time.sleep(60)
"""


def other(folder, code, kill_after=None) -> subprocess.Popen:
    """Another calliopy, which ends with ``code``, or is killed: at once (0), or when it has stood still."""
    still = "60" if kill_after == 0 else "0.3"  # a busy computer can take its time to kill it
    p = subprocess.Popen([sys.executable, "-c", OTHER + code, str(folder), still], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if kill_after is not None:
        p.stdout.readline()
        time.sleep(kill_after)
        p.kill()
        p.wait(30)
        released(folder)
    return p


def released(folder) -> None:
    """Return when the files of a killed calliopy are free. On Windows they can be held for a moment longer: the system takes its
    time to unlock them, and the Python of an environment is a launcher whose own process can end after it."""
    (held,) = folder.glob("*.open")
    for _ in range(300):
        with open(held, "ab") as file:
            if _crash._lock(file):
                return
        time.sleep(0.1)
    raise AssertionError("still held")


def test_a_window_that_stood_still_and_was_closed(tmp_path):
    other(tmp_path, "stands_still()", kill_after=1)
    (crash,) = left_over(tmp_path)
    assert (crash.what, crash.user, crash.version, crash.doing) == (FROZE, "usera", "1.2", ("Register data",))
    assert crash.steps[0].endswith("  Load") and "in stands_still" in crash.stacks
    assert crash.threads()[0][0]
    assert list(tmp_path.iterdir()) == [] and left_over(tmp_path) == []


def test_closed_by_itself(tmp_path):
    other(tmp_path, "stands_still()", kill_after=0)
    (crash,) = left_over(tmp_path)
    assert crash.what == CLOSED and not crash.stacks and str(crash) == "calliopy closed by itself"


def test_an_error_in_compiled_code(tmp_path):
    assert other(tmp_path, "def draws():\n    faulthandler._sigsegv()\ndraws()").wait(60) != 0
    (crash,) = left_over(tmp_path)
    assert crash.what == CLOSED and crash.error() in str(crash) and crash.error() and "in draws" in crash.stacks


def test_closed_as_usual_or_still_open(tmp_path):
    assert other(tmp_path, "watch.end()").wait(60) == 0
    assert list(tmp_path.iterdir()) == []
    p = other(tmp_path, "stands_still()")
    try:
        p.stdout.readline()
        assert left_over(tmp_path) == [] and len(list(tmp_path.glob("*.open"))) == 1
    finally:
        p.kill()
        p.wait(30)
    released(tmp_path)
    assert len(left_over(tmp_path)) == 1


def test_closing_a_window_that_stands_still_keeps_what_is_known(tmp_path):
    assert other(tmp_path, "time.sleep(1)\nwatch.end()").wait(60) == 0  # as Windows does when the black window is closed
    assert [c.what for c in left_over(tmp_path)] == [FROZE]


def test_a_restart_of_the_computer_is_no_error_of_calliopy(tmp_path, monkeypatch):
    other(tmp_path, "stands_still()", kill_after=0)
    monkeypatch.setattr(_crash, "_started", lambda: time.time() + 120)  # also if this computer was started a moment ago
    assert [c.what for c in left_over(tmp_path)] == [RESTARTED]


def test_damaged_files_do_no_harm(tmp_path):
    (tmp_path / "pc_1.open").touch()
    (tmp_path / "pc_2.open").touch()
    (tmp_path / "pc_2.json").write_text("{damaged")
    assert left_over(tmp_path) == [] and list(tmp_path.iterdir()) == []


@pytest.fixture
def watch(tmp_path, monkeypatch):
    monkeypatch.setattr(_crash, "STILL_S", 0.2)
    monkeypatch.setattr(_crash, "FROZEN_S", 2)
    w = Watch(tmp_path / "crashes")
    w.begin()
    yield w
    monkeypatch.setattr(_crash, "STILL_S", 60)
    w.beat()
    w.end()
    assert list((tmp_path / "crashes").iterdir()) == []


def test_a_freeze_that_ends(watch):
    time.sleep(2.2)
    froze = watch.beat()
    assert froze.what == FROZE and froze.seconds >= 2 and "test_a_freeze_that_ends" in froze.stacks
    assert watch.beat() is None


def test_a_short_wait_and_a_long_calculation_beside_the_window_are_none(watch):
    time.sleep(0.5)
    assert watch.beat() is None  # written down, but not long enough
    worker = threading.Thread(target=time.sleep, args=(2.5,))
    worker.start()
    while worker.is_alive():
        assert watch.beat() is None
        time.sleep(0.02)


def test_sleep_of_the_computer_is_none(watch, monkeypatch):
    now = _crash._awake()
    monkeypatch.setattr(_crash, "_awake", lambda: now)  # stands still
    time.sleep(0.6)
    assert watch.beat() is None


# ------------------------------------------------------------------ the report
SRC = str(Path(report.__file__).parents[2]).replace("\\", "/")
STACKS = f"""Timeout (0:00:05)!
Thread 0x0000000000000abc (most recent call first):
  File "{threading.__file__}", line 359 in wait
  File "{SRC}/calliopy/app/_userfiles.py", line 230 in _run

Thread 0x0000000000000def (most recent call first):
  File "{SRC}/calliopy/io/_bin.py", line 12 in read
  File "{SRC}/calliopy/app/_jobs.py", line 240 in _work

Thread 0x0000000000000123 (most recent call first):
  File "/x/site-packages/numpy/a.py", line 5 in mean
  File "{SRC}/calliopy/app/_regcheck.py", line 77 in frames
  File "/home/doe/secret/start.py", line 3 in main
"""


def crash(**more):
    return _crash.Crash(**{"what": FROZE, "time": _crash.datetime.datetime(2026, 12, 1, 9, 5), "doing": ("Register data",),
                           "steps": ("09:04:00  Load",), "stacks": STACKS, "window_thread": 0x123,
                           "versions": "- calliopy 0.0.0+old.d20261201\n- Python 3.13.1, Windows 2022Server", **more})


def test_report_of_a_crash():
    title, text = report.report(crash(), ["of today"], {"doe"})
    assert title == "calliopy stopped responding (calliopy/app/_regcheck.py, in frames)"
    assert "a part of the lab\ncalliopy/app/_regcheck.py, line 77, in frames\nnumpy/a.py, line 5, in mean\n\nat the same time:\ncalliopy/app/_jobs.py" in text
    assert "Running: Register data" in text and "09:04:00  Load" in text and "of today" not in text
    assert "0.0.0+old.d20261201" in text and "2022Server" in text
    for private in ("doe", "secret", "_userfiles", SRC):
        assert private not in title + text
    assert report.cleaned(text, {"doe"}) == text
    assert not crash().of_the_lab


def test_long_stacks_fit_into_a_link():
    frames = "".join(f'  File "{SRC}/calliopy/app/_registration_window.py", line {i} in a_function_with_a_long_name\n' for i in range(90))
    heads = (f"Thread 0x{i:x} (most recent call first):\n" for i in (1, 2, 3, 4, 5))
    c = crash(stacks="".join(h + frames for h in heads), window_thread=4, steps=("09:04:00  Calculate activity: added to the jobs",) * 15)
    assert not report.too_long(*report.report(c))


# ------------------------------------------------------------------ the window
@pytest.fixture
def here(person, tmp_path):  # noqa: F811
    return tmp_path / "here" / "crashes"


def notice(win):
    win.drain()
    return [t for line in win._notices.values() for t in texts(line)]


def test_the_next_start_offers_the_report(open_window, here, tmp_path, monkeypatch):  # noqa: F811
    pages = []
    monkeypatch.setattr(_report_window.webbrowser, "open", lambda url: pages.append(url) or True)
    log = tmp_path / "here/users/usera/logs"
    log.mkdir(parents=True)
    other(here, "stands_still()", kill_after=1)
    win = open_window()
    shown = notice(win)
    assert shown[0].startswith("calliopy stopped responding and was closed on ") and shown[1:] == ["Report a problem", "Not now"]
    until(win, lambda: "calliopy stopped responding" in info_text(win))  # in the log of the person, who has signed in
    (entry,) = (e for e in entries(tmp_path / "server") if e["kind"] == "crash")
    assert (entry["user"], entry["computer"], entry["version"], entry["doing"]) == ("usera", HERE, "1.2", ["Register data"])
    assert "stands_still" in entry["stacks"]
    win._notices["crash"].findChildren(_report_window.qt.QPushButton)[0].click()
    assert notice(win) == [] and pages == []
    title, text = win.report_window.content()
    assert title.startswith("calliopy stopped responding") and "  Load" in text
    win.report_window.on_open()
    assert urllib.parse.parse_qs(urllib.parse.urlsplit(pages[0]).query)["title"] == [title]
    win.close()
    assert notice(open_window()) == []  # only once


def test_not_now(open_window, here):  # noqa: F811
    other(here, "stands_still()", kill_after=0)
    win = open_window()
    assert notice(win)[0].startswith("calliopy closed by itself on ")
    win._notices["crash"].findChildren(_report_window.qt.QPushButton)[1].click()
    assert notice(win) == [] and win.report_window is None


def test_the_window_notices_its_own_freeze(open_window, here, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(_crash, "STILL_S", 0.1)
    monkeypatch.setattr(_crash, "FROZEN_S", 0.5)
    win = open_window()
    win.watch()
    choose(win, exp=30)
    state = json.loads(next(here.glob("*.json")).read_text())
    assert state["user"] == "usera" and any("Signed in" in s for s in state["steps"])
    time.sleep(0.7)
    win._respond()
    assert notice(win)[0].startswith("calliopy did not respond for ")
    monkeypatch.setattr(_crash, "STILL_S", 60)
    process()
    win.close()
    assert list(here.iterdir()) == []
    assert any(e["kind"] == "crash" for e in entries(tmp_path / "server"))
