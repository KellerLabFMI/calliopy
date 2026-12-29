"""The report of a problem in kalliope: nothing private in it, and the window that shows it."""

from __future__ import annotations

import urllib.parse

import pytest

from calliopy.kalliope import _report as report

NAMES = {"doe", "Alpha", "123456", "zk-99-1"}


@pytest.mark.parametrize(("text", "safe"), [
    (r"cannot open C:\Data\Jane Doe\x.mat", "cannot open <path>"),
    (r"'\\server\share\doe\AB_250101_001\x.mat' is missing", "'<path>' is missing"),
    ("'\\\\\\\\server\\\\share\\\\x.mat'", "'<path>'"),
    ("no such file: '/mnt/lab/doe'", "no such file: '<path>'"),
    ("//server/share/x y.xlsx", "<path>"),
    ("mouse AB_250101_001 of doe", "mouse <mouse> of <name>"),
    ("XY_250101_h0012 and CD_250101", "<mouse> and <mouse>"),
    ("ExpID 290700: StackID 350012", "ExpID <number>: StackID <number>"),
    ("https://explog.example.org/v1/animals?x=1 said HTTP 403", "<link> said HTTP 403"),
    ("jane.doe@example.org at 10.1.2.3", "<address> at <address>"),
    ("project ALPHA, licence ZK-99-1", "project <name>, licence <name>"),
    # what a reader needs stays
    ("shapes (512,750) (4,) at 0.05, Alphabet", "shapes (512,750) (4,) at 0.05, Alphabet"),
    ("see https://github.com/KellerLabFMI/calliopy/issues/1", "see https://github.com/KellerLabFMI/calliopy/issues/1"),
    ("KeyError: 'BodyWeight' and/or 3/4", "KeyError: 'BodyWeight' and/or 3/4"),
])
def test_clean(text, safe):
    assert report.clean(text, NAMES) == safe
    assert report.clean(safe, NAMES) == safe


def error(code: str, filename: str) -> Exception:
    try:
        exec(compile(code, filename, "exec"), {})  # noqa: S102
    except Exception as err:  # noqa: BLE001
        return err
    raise AssertionError


def test_report_of_an_error():
    err = error("raise ValueError('no AB_250101_001 in C:\\\\\\\\Data\\\\\\\\doe')", r"C:\lab\private\secret.py")
    title, text = report.report(report.Problem("Load", err), ["12:00:01  Load"], NAMES)
    assert title == "Load failed: ValueError: no <mouse> in <path>"
    assert "12:00:01  Load" in text and report.versions() in text and report.ASKED in text
    assert "a part of the lab" in text and "secret" not in text and "private" not in text
    assert report.of_the_lab(err)
    assert report.cleaned(text, NAMES) == text


def test_places_have_no_folders():
    assert report._place(r"C:\x\.venv\Lib\site-packages\calliopy\io\_mat.py") == "calliopy/io/_mat.py"
    assert report._place("/home/me/calliopy/src/calliopy/io/_mat.py") == "calliopy/io/_mat.py"
    assert report._place("/x/site-packages/numpy/a.py") == "numpy/a.py"
    assert report._place("/x/site-packages/lab_things/a.py") == ""
    assert not report.of_the_lab(error("1/0", "/x/src/calliopy/a.py"))
    assert not report.of_the_lab(None)


def test_long_errors_fit_into_a_link():
    title, text = report.report(report.Problem("Load", ValueError("word " * 5000)), [], NAMES)
    assert len(title) <= 100 and not report.too_long(title, text)
    assert report.too_long("x", "ä" * 5000) > 0


# ------------------------------------------------------------------ the window
tk = pytest.importorskip("tkinter")
from test_kalliope_session import site  # noqa: F401  (fixture)
from test_kalliope_window import FakeDialogs, root  # noqa: F401  (fixture)

from calliopy.kalliope import _report_window
from calliopy.kalliope._dispatch import ExpResult
from calliopy.kalliope._window import run


@pytest.fixture
def opened(monkeypatch):
    pages = []
    monkeypatch.setattr(_report_window.webbrowser, "open", lambda url: pages.append(url) or True)
    return pages


@pytest.fixture
def win(root, site):  # noqa: F811
    window = run(site, master=root, block=False, dialogs=FakeDialogs(), threaded=False)
    yield window
    window.close()


def body(url):
    return urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)


def test_the_last_error_is_filled_in(win, opened):
    mouse = "AB_250101_001"

    def fails():
        raise FileNotFoundError(f"{win.session.site.adata_dir}/{mouse}/x.mat of {win.session.users[1]}")

    win.run_job("Load", fails)
    win.report_button.invoke()
    w = win.report_window
    title, text = w.content()
    assert title.startswith("Load failed: FileNotFoundError") and "  Load" in text
    for private in (mouse, str(win.session.site.adata_dir), win.session.users[1]):
        assert private not in title + text
    w.on_open()
    assert opened[0].startswith(report.ISSUES + "/new?") and body(opened[0])["title"] == [title]
    assert "Create" in w.status.get()
    win.report_button.invoke()
    assert win.report_window is w  # not a second one


def test_a_failed_experiment_of_a_batch_is_reported(win):
    failed = ExpResult(290700, (), None, ValueError("no frames in exp 290700"))
    win.run_job("Calc act", lambda: [failed], win._batch_done)
    win.on_report()
    assert win.report_window.title.get() == "Calc act failed: ValueError: no frames in exp <number>"


def test_what_the_person_writes_is_looked_through(win, opened):
    win.on_report()
    w = win.report_window
    w.on_open()
    assert opened == [] and "title" in w.status.get()  # there was no error, so no title
    w.title.set("Wrong list")
    w.text.insert("1.0", "It was AB_250101_001. ")
    w.on_open()
    assert opened == [] and "taken out" in w.status.get() and "<mouse>" in w.content()[1]
    w.on_open()
    assert len(opened) == 1


def test_request_and_copy(win, opened):
    win.on_report()
    w = win.report_window
    w.kind_box.current(1)
    w.on_kind()
    assert report.WISHED in w.content()[1]
    w.title.set("Sort the mice by age")
    w.on_copy()
    assert w.top.clipboard_get().startswith("Sort the mice by age\n\n**What is missing**") and opened == []


def test_the_lab_has_a_list_of_its_own(win, opened):
    win.on_report()
    assert not hasattr(win.report_window, "lab_box")
    win.report_window.close()
    win.session.site.issues = "https://github.com/lab/own/issues"
    win.last_problem = report.Problem("Save", error("1/0", "/lab/saves.py"))
    win.on_report()
    w = win.report_window
    assert w.for_lab.get() and "only the lab" in w.hint.cget("text")
    w.on_open()
    assert opened[0].startswith("https://github.com/lab/own/issues/new?")
    w.lab_box.invoke()
    w.on_open()
    assert opened[1].startswith(report.ISSUES)
