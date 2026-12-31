"""Copying recordings into the backup: made-up files only."""

import json
import os
import socket
from pathlib import Path

import pytest
from explog_client import FakeClient
from test_app_session import _exp_log

from calliopy import backup, protect
from calliopy.backup import check_backup, files_of_stacks, primary_backup
from calliopy.explog import connect_exp_log_sqlite, exp_log_to_sqlite
from calliopy.protect import ProtectedError, protect_raw_data

FILES = {"S1-T30_ch525.bin": b"image" * 5000, "S1-T30.lvd": b"aux", "S1-T31_ch525.bin": b"other" * 300, "S1-T20.wid": b"w" * 999,
         "S1-T300.lvd": b"another stack", "S1-T30.lvd.part": b"unfinished", "notes_30.txt": b"no recording"}


class Client(FakeClient):
    def stacks(self, ids):
        return [{"stackid": r["stackid"], "expid": r["expid"]} for r in self.rows if r["stackid"] in ids]


@pytest.fixture
def rec(tmp_path):
    folder = tmp_path / "tempData"
    folder.mkdir()
    for name, content in FILES.items():
        (folder / name).write_bytes(content)
    return folder


@pytest.fixture
def raw(tmp_path):
    """The raw data on the server, protected as in calliopy, with a file that is there already."""
    folder = tmp_path / "RawData"
    (folder / "usera" / "AA_1").mkdir(parents=True)
    (folder / "usera" / "AA_1" / "S1-T1.lvd").write_bytes(b"old")
    protect_raw_data(folder)
    return folder


@pytest.fixture
def lines():
    return []


def tree(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def errors(lines):
    return [text for level, text in lines if level == "ERROR"]


@pytest.fixture(params=["client", "sqlite"])
def exp_log(request, tmp_path):
    return Client(_exp_log()) if request.param == "client" else connect_exp_log_sqlite(exp_log_to_sqlite(_exp_log(), tmp_path / "e.sqlite"))


def test_copies_to_user_and_mouse_of_the_explog(rec, raw, tmp_path, exp_log, lines):
    second, parts, before = tmp_path / "second", [], tree(rec)
    second.mkdir()
    done = primary_backup([rec], [30, 31, 20], [raw, second], exp_log=exp_log, log=lambda *a: lines.append(a), progress=parts.append)
    assert done == {20: True, 30: True, 31: True} and not errors(lines)
    new = {f"usera/AA_1/{n}": FILES[n] for n in ("S1-T30_ch525.bin", "S1-T30.lvd", "S1-T31_ch525.bin", "S1-T20.wid")}
    assert tree(second) == new and tree(raw) == {**new, "usera/AA_1/S1-T1.lvd": b"old"} and tree(rec) == before
    assert parts == sorted(parts) and parts[-1] == 1
    a, b = rec / "S1-T30.lvd", raw / "usera/AA_1/S1-T30.lvd"
    assert abs(a.stat().st_mtime - b.stat().st_mtime) < 0.01
    lines.clear()
    assert all(primary_backup([rec], [30, 31, 20], [raw, second], exp_log=exp_log, log=lambda *a: lines.append(a)).values())
    assert any("0 copied, 4 there already" in text for _, text in lines)
    assert all(check_backup([rec], [30, 31, 20], [raw, second], exp_log=exp_log).values())


def test_stack_that_is_not_in_the_explog_or_is_deleted(rec, raw, lines):
    table = _exp_log()
    table["datadeleted"][list(table["stackid"]).index(20)] = 1
    done = primary_backup([rec], [20, 31, 300, 999], [raw], exp_log=Client(table), log=lambda *a: lines.append(a))
    assert done == {20: False, 31: True, 300: False, 999: False}
    assert len(errors(lines)) == 1 and "Stack 300: not in the ExpLog" in errors(lines)[0]
    assert any("Stack 20: its data are deleted" in t for _, t in lines) and any("Stack 999: no files" in t for _, t in lines)
    assert [n for n in tree(raw) if "T1." not in n] == ["usera/AA_1/S1-T31_ch525.bin"]


@pytest.mark.parametrize("content", [b"an older version", FILES["S1-T30.lvd"][::-1]])
def test_file_with_other_content_is_not_replaced(rec, raw, lines, content):
    with protect_open():
        there = raw / "usera/AA_1/S1-T30.lvd"
        there.write_bytes(content)
        os.utime(there, (1, 1))
    done = primary_backup([rec], [30, 31], [raw], who={30: ("usera", "AA_1"), 31: ("usera", "AA_1")}, log=lambda *a: lines.append(a))
    assert done == {30: False, 31: True} and there.read_bytes() == content
    assert "It was not replaced" in errors(lines)[0]
    lines.clear()
    assert check_backup([rec], [30], [raw], who={30: ("usera", "AA_1")}, log=lambda *a: lines.append(a)) == {30: False}
    assert len(errors(lines)) == 1


def protect_open():
    from unprotected import raw_data_open

    return raw_data_open()


WHO = {30: ("usera", "AA_1")}


def test_bad_copy_is_deleted(rec, raw, lines, monkeypatch):
    before, real = tree(raw), backup._hash
    monkeypatch.setattr(backup, "_hash", lambda path, step: "x" if str(path).endswith(".part") else real(path, step))
    assert primary_backup([rec], [30], [raw], who=WHO, log=lambda *a: lines.append(a)) == {30: False}
    assert "not the same as the original" in errors(lines)[0] and tree(raw) == before


def test_file_that_is_still_written(rec, raw, lines, monkeypatch):
    before, real_fsync = tree(raw), os.fsync

    def fsync(n):
        real_fsync(n)
        with (rec / "S1-T30.lvd").open("ab") as f:
            f.write(b"more")

    monkeypatch.setattr(backup.os, "fsync", fsync)
    files = {30: [rec / "S1-T30.lvd"]}
    assert primary_backup([], [30], [raw], files=files, who=WHO, log=lambda *a: lines.append(a)) == {30: False}
    assert "written to meanwhile" in errors(lines)[0] and tree(raw) == before


def test_interrupted_backup_goes_on(rec, raw):
    with protect_open():
        (raw / f"usera/AA_1/S1-T30.lvd.{socket.gethostname()}.part").write_bytes(b"half")
    assert primary_backup([rec], [30], [raw], who=WHO) == {30: True}
    assert not [n for n in tree(raw) if n.endswith(".part")]


def test_nothing_is_copied_without_space_or_folder(rec, raw, tmp_path, monkeypatch):
    before = tree(raw)
    with pytest.raises(FileNotFoundError, match="cannot be reached"):
        primary_backup([rec], [30], [raw, tmp_path / "away"], who=WHO)
    with pytest.raises(ValueError, match="no backup folder"):
        primary_backup([rec], [30], [], who=WHO)
    with pytest.raises(ValueError, match="neither the ExpLog"):
        primary_backup([rec], [30], [raw])
    monkeypatch.setattr(backup.shutil, "disk_usage", lambda d: type("U", (), {"free": 10}))
    with pytest.raises(OSError, match="not enough space"):
        primary_backup([rec], [30], [raw], who=WHO)
    assert tree(raw) == before and not (tmp_path / "away").exists()


def test_marked_for_deletion_is_there(rec, raw):
    assert primary_backup([rec], [30], [raw], who=WHO) == {30: True}
    protect.mark_for_deletion(raw / "usera/AA_1/S1-T30_ch525.bin")
    before = tree(raw)
    assert primary_backup([rec], [30], [raw], who=WHO) == {30: True} and tree(raw) == before


@pytest.mark.parametrize("who", [("..", "AA_1"), ("usera", "a/b"), ("", "AA_1")])
def test_names_that_are_no_folder(rec, raw, who):
    with pytest.raises(ValueError, match="folder"):
        primary_backup([rec], [30], [raw], who={30: who})


def test_missing_in_the_backup(rec, raw, lines):
    primary_backup([rec], [30], [raw], who=WHO)
    (rec / "S1-T30.ach").write_text("later")
    assert check_backup([rec], [30], [raw], who=WHO, whole=False, log=lambda *a: lines.append(a)) == {30: False}
    assert "S1-T30.ach: it is missing" in errors(lines)[0]


def test_folders_from_the_list_of_the_acquisition_program(rec, raw, tmp_path):
    programs = [{"here": True, "folders": [{"path": str(rec), "holds": "recordings"}]}, {"here": False, "folders": [{"path": "elsewhere"}]}]
    file = tmp_path / "recorded.json"
    file.write_text(json.dumps({"programs": programs}))
    assert primary_backup(file, [30], [raw], who=WHO) == {30: True}
    assert [p.name for p in files_of_stacks([rec], [30])[30]] == ["S1-T30.lvd", "S1-T30_ch525.bin"]


# ---------------------------------------------------------------- the exception in the protection of raw data
def test_only_a_new_file_can_be_added(raw):
    before, target = tree(raw), raw / "usera" / "BB_1" / "new.lvd"
    old = raw / "usera/AA_1/S1-T1.lvd"
    with pytest.raises(FileExistsError), protect.new_raw_file(old):
        pass
    with protect.new_raw_file(target) as part:
        for change in (lambda: old.write_text("x"), old.unlink, lambda: target.write_text("x"), lambda: os.rename(part, old),
                       lambda: os.rename(old, target), lambda: (raw / "folder").mkdir()):
            with pytest.raises(ProtectedError):
                change()
        Path(part).write_text("x")
    assert tree(raw) == {**before, "usera/BB_1/new.lvd": b"x"}
    with pytest.raises(ProtectedError):
        target.write_text("y")
    with pytest.raises(ProtectedError):
        (raw / "x.part").write_text("y")


def test_file_that_somebody_else_made_meanwhile_stays(raw):
    target = raw / "usera" / "AA_1" / "new.lvd"
    with pytest.raises(FileExistsError, match="meanwhile"), protect.new_raw_file(target) as part:
        Path(part).write_text("ours")
        with protect_open():
            target.write_text("theirs")
    assert target.read_text() == "theirs" and not Path(part).exists()
