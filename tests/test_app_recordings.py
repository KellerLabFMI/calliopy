"""Primary backup in the Data tab: made-up files of a setup with two computers, one for the images and one for the aux files."""

from __future__ import annotations

import datetime
import os
import shutil
import threading

import numpy as np
import pytest
from qt_helpers import FakeDialogs, errors, info_text
from test_app_session import _exp_log, site  # noqa: F401  (fixture)
from test_app_window import choose, state
from unprotected import raw_data_open

from calliopy.app import _chain, _recordings
from calliopy.app._session import TODAY, CalliopySession
from calliopy.app._site import Site
from calliopy.app._window import run
from calliopy.protect import ProtectedError, check_write

YES = {"Primary backup: confirm": "Nobody is recording"}


@pytest.fixture
def rec(site, tmp_path):  # noqa: F811
    """Exp 30 (stacks 30 and 31) was recorded today and is not in the raw data."""
    with raw_data_open():
        shutil.rmtree(site.raw_data_dir / "usera" / "AA_1")
    images, aux = tmp_path / "pc1" / "images", tmp_path / "pc2" / "aux"
    for folder, ending, content in ((images, "_ch525.bin", b"image" * 999), (images, "_ch525.ini", b"[size]"), (aux, ".lvd", b"aux" * 50)):
        folder.mkdir(parents=True, exist_ok=True)
        for stack in (30, 31):
            (folder / f"S1-T{stack}{ending}").write_bytes(content)
    (images / "S1-T999_ch525.bin").write_bytes(b"of somebody else")
    other = tmp_path / "pc3"
    other.mkdir()
    table = _exp_log()
    table["stackdate"] = np.array([f"{datetime.datetime.now():%d.%m.%Y}" if e in (30, 32) else "01.02.2020" for e in table["expid"]], dtype=object)
    if site.connection is not None:
        connection, source = type(site.connection)(table), None
        connection.stacks = lambda ids: [{k: r[k] for k in ("stackid", "expid", "animalid")} for r in connection.rows if r["stackid"] in ids]
    else:
        from calliopy.explog import exp_log_to_sqlite

        connection, source = None, exp_log_to_sqlite(table, tmp_path / "new.sqlite")
    site.adata_path(30).unlink()
    return Site(site.raw_data_dir, site.adata_dir, source, connection=connection,
                recordings={"PC one": [images], "PC two": [aux], "PC three": [other]})


@pytest.fixture
def window(rec):
    wins = []

    def make(q=None, threaded=False):
        win = run(rec, block=False, dialogs=FakeDialogs({**YES, **(q or {})}), threaded=threaded)
        wins.append(win)
        choose(win, exp=30)
        return win

    yield make
    for win in wins:
        win.close()


def word(win, exp_id):
    return win.exp_list.words()[win.session.exp_ids.tolist().index(exp_id)]


def test_from_the_recording_computers_to_registration(window, rec):
    win = window()
    assert (word(win, 30), word(win, 32), word(win, 20)) == ("not backed up", "not backed up", "check passed")
    assert state(win, "register") == state(win, "load") == state(win, "calc_act") == "disabled" and state(win, "backup") == "normal"
    assert win.buttons["register"].toolTip()
    win.on_backup()
    asked = win.dialogs.kinds("questdlg")
    assert asked[-2][2] == ("Only selected (1)", "Recorded today (2)", "Only this animal (6)", "All project experiments (7)", "Cancel")
    assert asked[-1][1:] == ("Primary backup: confirm", ("Nobody is recording", "Cancel"), "Cancel")
    assert not errors(win) and win.job_list.words()[0].startswith("done")
    folder = rec.raw_data_dir / "usera" / "AA_1"
    assert sorted(p.name for p in folder.iterdir()) == [
        f"S1-T{s}{e}" for s in (30, 31) for e in (".lvd", "_ch525.bin", "_ch525.ini")]
    assert word(win, 30) == "not registered" and state(win, "register") == "normal" and not win.buttons["register"].toolTip()
    assert ".lvd" in win.files_list.texts()
    assert _chain._copied(rec, 30, _chain._raw_files(rec, 30))  # nobody has to wait for more files

    win.on_backup()
    assert "In the raw data already: 1" in win.dialogs.kinds("msgbox")[-1][2] and len(win.job_list.texts()) == 1


def test_nothing_without_a_yes(window, rec):
    win = window({"Primary backup: confirm": None})
    win.on_backup()
    assert not win.job_list.texts() and not (rec.raw_data_dir / "usera" / "AA_1").exists()


def test_recorded_today_and_no_files_anywhere(window, monkeypatch):
    win = window({"Primary backup": f"{TODAY} (2)"})
    texts, real = [], win.dialogs.questdlg
    monkeypatch.setattr(win.dialogs, "questdlg", lambda title, text, *more: texts.append(text) or real(title, text, *more))
    win.on_backup()
    assert word(win, 30) == "not registered" and word(win, 32) == "not backed up"
    assert "PC one\nPC two" in texts[-1] and "PC three" not in texts[-1]  # only where something is read
    assert "also not in the raw data: 32." in texts[-1]


def test_a_computer_that_is_away_holds_up_nothing(window, rec):
    rec.recordings["PC three"][0] = rec.adata_dir / "away"
    win = window()
    win.on_backup()
    assert not errors(win) and "Not reachable: PC three." in info_text(win)
    assert word(win, 30) == "not registered" and state(win, "register") == "normal"
    assert _chain.copied_from(rec, 30) == ["PC one", "PC two"]


def test_files_on_a_computer_that_is_away(window, rec):
    win, aux = window(), rec.recordings["PC two"][0]
    rec.recordings["PC two"][0] = rec.adata_dir / "away"
    win.on_backup()
    assert "Stack 30 has no .lvd file. Not reachable: PC two." in errors(win)[-1]
    assert len(list((rec.raw_data_dir / "usera" / "AA_1").iterdir())) == 4  # the images
    rec.recordings["PC two"][0] = aux
    win.on_backup()
    assert word(win, 30) == "not registered" and len(errors(win)) == 1


def test_names_a_computer_that_is_away_only_if_the_mouse_had_files_there(rec):
    with raw_data_open():
        (folder := rec.raw_data_dir / "usera" / "AA_1").mkdir()
        (folder / "S1-T12.lvd").write_bytes(b"x")
    rec.recordings["PC three"][0] = rec.adata_dir / "away"
    assert _recordings.find(rec, [30]).expected == {}
    _chain.note_copied(rec, 12, {"S1-T12.lvd": 1}, ["PC one", "PC three"])
    got = _recordings.find(rec, [30])
    assert got.expected == {30: ["PC three"]} and list(got.away) == ["PC three"]
    for stack in (30, 31):
        _chain.note_copied(rec, stack, {}, ["PC three"])  # its files there were copied before
    assert _recordings.find(rec, [30]).expected == {}


def test_check_goes_through_all_recordings(window, rec):
    """Whatever is selected, and although a computer is away."""
    rec.recordings["PC three"][0] = rec.adata_dir / "away"
    win = window({"Check backup": "Copy what is missing"})
    choose(win, exp=20)
    win.on_check_backup()
    title, parts, yes, notes = win.dialogs.kinds("confirm")[-1][1:]
    parts = dict(parts)
    assert title == "Check backup" and yes == "Copy what is missing" and notes == ("Not checked, because they cannot be reached: PC three.",)
    assert parts["Not in the raw data: 1 experiments, 0.0 GB"] == [
        ("Exp 30, usera, AA_1", "all 6 files on PC one, PC two")]
    assert list(parts.values())[1] == [("1 recordings on PC one", "999")]  # not in the ExpLog
    assert not errors(win) and word(win, 30) == "not registered"  # copied after the second yes

    with raw_data_open():
        (rec.recordings["PC one"][0] / "S1-T999_ch525.bin").unlink()
    win.on_check_backup()
    text = win.dialogs.kinds("msgbox")[-1][2]
    assert text == [("Everything on the recording computers is in the raw data. 2 recordings (6 files) on PC one, PC two were compared with the "
                    "raw data."), "Not checked, because they cannot be reached: PC three."]


def test_check_compares_the_files(rec):
    aux, folder = rec.recordings["PC two"][0], rec.raw_data_dir / "usera" / "AA_1"
    _recordings.copy(rec, 30, _recordings.find(rec, [30]).files[30])
    assert not _recordings.check(rec).lacks
    later = (folder / "S1-T30.lvd").stat().st_mtime + 3600
    with raw_data_open():
        (aux / "S1-T31.lvd").write_bytes(b"longer" * 50)
        os.utime(folder / "S1-T30.lvd", (later, later))
        (folder / "S1-T31_ch525.bin").rename(folder / "S1-T31_ch525.bin-DELETE")
    (lack,) = _recordings.check(rec).lacks  # another time alone, or the mark for deletion, makes no difference
    assert (lack.exp_id, lack.missing, lack.differ, lack.computers) == (30, [], ["S1-T31.lvd"], ["PC two"])
    with raw_data_open():
        (folder / "S1-T30.lvd").write_bytes(b"AUX" * 50)
        os.utime(folder / "S1-T30.lvd", (later, later))
        (folder / "S1-T30_ch525.ini").unlink()
    (lack,) = _recordings.check(rec).lacks
    assert (lack.missing, lack.differ, lack.size) == (["S1-T30_ch525.ini"], ["S1-T30.lvd", "S1-T31.lvd"], 6)


@pytest.mark.parametrize(("column", "value", "missing"), [
    ("datadeleted", "1", None), ("rawdatastatus", 2, ["S1-T30.lvd", "S1-T30_ch525.ini", "S1-T31.lvd", "S1-T31_ch525.ini"])])
def test_deleted_data_is_not_missing(rec, monkeypatch, column, value, missing):
    real = _recordings._in_exp_log
    field = {"datadeleted": "deleted", "rawdatastatus": "images_deleted"}[column]
    monkeypatch.setattr(_recordings, "_in_exp_log", lambda *a: {s: r._replace(**{field: True}) for s, r in real(*a).items()})
    lacks = _recordings.check(rec).lacks
    assert [x.missing for x in lacks] == ([missing] if missing else [])


def test_old_recordings_can_be_in_an_archive(window, rec, monkeypatch):
    real = _recordings._in_exp_log
    monkeypatch.setattr(_recordings, "_in_exp_log",
                        lambda *a: {s: r._replace(day=datetime.date(2020, 2, 1)) for s, r in real(*a).items()})
    win = window()
    win.on_check_backup()
    parts, yes = win.dialogs.kinds("confirm")[-1][2:4]
    assert parts[0][0].startswith("Older than 90 days") and yes is None and not win.job_list.texts()


def test_check_with_all_computers_away(window, rec):
    for folders in rec.recordings.values():
        folders[0] = rec.adata_dir / "away"
    win = window()
    win.on_check_backup()
    assert "nothing was checked" in win.dialogs.kinds("msgbox")[-1][2][0] and not errors(win)


def test_a_computer_that_does_not_answer_holds_up_nothing(rec, monkeypatch):
    monkeypatch.setattr(_recordings, "ANSWER_S", 0.5)
    real, free = _recordings.backup.files_of_stacks, threading.Event()
    monkeypatch.setattr(_recordings.backup, "files_of_stacks",
                        lambda folders, stacks: real(folders, stacks) if "pc3" not in str(folders[0]) else free.wait(30) and {})
    got = _recordings.find(rec, [30, 32])
    free.set()
    assert list(got.files) == [30] and got.computers == {30: ["PC one", "PC two"]} and got.nowhere == [32]
    assert got.away == {"PC three": "no answer in 0.5 s"}


def test_says_when_the_aux_file_is_nowhere(window, rec):
    with raw_data_open():
        (rec.recordings["PC two"][0] / "S1-T31.lvd").unlink()
    win = window()
    win.on_backup()
    assert "the recording is not complete. Stack 31 has no .lvd file" in errors(win)[-1]
    assert not _chain._copied(rec, 30, _chain._raw_files(rec, 30))


def test_an_unfinished_copy_does_not_count(rec):
    with raw_data_open():
        folder = rec.raw_data_dir / "usera" / "AA_1"
        folder.mkdir()
        for stack in (30, 31):
            (folder / f"S1-T{stack}.lvd.pc.part").write_bytes(b"x")
    assert rec.not_backed_up(30)
    assert not rec.not_backed_up(20)  # recorded long ago: it can be in an archive


def test_warns_of_a_file_that_the_mouse_usually_has(window, rec, monkeypatch):
    with raw_data_open():
        folder = rec.raw_data_dir / "usera" / "AA_1"
        folder.mkdir()
        for stack in (11, 12, 13):
            for end in ("_ch525.bin", "_ch525.ini", ".lvd", ".eye", *([".txt"] if stack == 12 else [])):
                (folder / f"S1-T{stack}{end}").write_bytes(b"x")
    win = window()
    win.on_backup()
    assert "had files that are missing now: exp 30: .eye." in info_text(win)
    assert not errors(win) and word(win, 30) == "not registered"  # only a warning
    assert _recordings._lacking([30], ["S1-T12.eye", "S1-T30.lvd"]) == []  # too few to know


def test_two_windows_on_one_computer_copy_one_after_the_other(rec, monkeypatch):
    monkeypatch.setattr(_recordings, "WAIT_S", 0.01)
    inside = threading.Event()

    def other():
        with _recordings.one_at_a_time(rec):
            inside.set()

    with _recordings.one_at_a_time(rec):
        t = threading.Thread(target=other)
        t.start()
        assert not inside.wait(0.2)
    t.join(10)
    assert inside.is_set()


def test_recordings_are_only_read(rec):
    with pytest.raises(ProtectedError):
        check_write(rec.recordings["PC one"][0] / "S1-T30_ch525.bin")


def test_not_shown_without_recording_computers(site):  # noqa: F811
    win = run(site, block=False, dialogs=FakeDialogs(), threaded=False)
    assert win.buttons["backup"].parentWidget().isHidden() and not win.buttons["register"].parentWidget().isHidden()
    win.close()
    assert CalliopySession(site).site.recordings == {}
