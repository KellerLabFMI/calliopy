"""calliopy.protect: raw data is never written, and in the testing version neither are existing adata files."""

import ntpath
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import matplotlib.figure
import numpy as np
import openpyxl
import pytest
import scipy.io
import tifffile

from calliopy import protect
from calliopy.app import Site
from calliopy.io import load_mat, save_mat, update_mat
from calliopy.protect import ProtectedError, check_write, protect_existing, protect_raw_data


def _book(p):
    wb = openpyxl.Workbook()
    wb.save(p)


def _os_open(p):
    os.close(os.open(p, os.O_WRONLY | os.O_CREAT))


CHANGES = {  # everything that changes or replaces the file p
    "write": lambda p: p.write_bytes(b"x"), "append": lambda p: open(p, "a").close(), "r+": lambda p: open(p, "r+b").close(),
    "os.open": _os_open, "unlink": lambda p: p.unlink(), "rename": lambda p: p.rename(p.with_name("other")),
    "move": lambda p: shutil.move(p, p.parent.parent.parent / "other"), "truncate": lambda p: os.truncate(p, 0),
    "chmod": lambda p: p.chmod(0o600), "utime": lambda p: os.utime(p, (1, 1)),
    "link": lambda p: os.link(p, p.parent.parent.parent / "link"),
    "h5py": lambda p: h5py.File(p, "w").close(), "h5py a": lambda p: h5py.File(p, mode="a").close(),
    "savemat": lambda p: scipy.io.savemat(str(p), {"a": 1}, appendmat=False), "tofile": lambda p: np.zeros(3).tofile(p),
    "memmap": lambda p: np.memmap(p, "u1", "r+"), "tiff": lambda p: tifffile.imwrite(p, np.zeros((2, 2), "u1")),
    "figure": lambda p: matplotlib.figure.Figure().savefig(p, format="png"), "xlsx": _book,
    "save_mat": lambda p: save_mat(p, {"a": 1}), "rmtree": lambda p: shutil.rmtree(p.parent),
}


def _other_file(p):
    fd, name = tempfile.mkstemp(dir=p.parent.parent.parent)
    os.close(fd)
    return Path(name)


CHANGES["replace"] = lambda p: os.replace(_other_file(p), p)
CHANGES["copy"] = lambda p: shutil.copy2(_other_file(p), p)


@pytest.fixture
def file(tmp_path):
    p = tmp_path / "data" / "mouse" / "Adata-S1-T1.mat"
    p.parent.mkdir(parents=True)
    save_mat(p, {"a": np.zeros(3)})
    return p


@pytest.mark.parametrize("rule", [protect_raw_data, protect_existing])
@pytest.mark.parametrize("change", CHANGES)
def test_no_way_to_change_a_file(file, rule, change):
    before = file.read_bytes(), file.stat().st_mtime_ns
    rule(file.parent.parent)
    with pytest.raises(ProtectedError):
        CHANGES[change](file)
    assert (file.read_bytes(), file.stat().st_mtime_ns) == before
    assert [p.name for p in file.parent.iterdir()] == [file.name]  # also no temporary file


def test_nothing_new_in_raw_data(file, tmp_path):
    raw = file.parent.parent
    protect_raw_data(raw)
    (tmp_path / "elsewhere").write_text("x")
    for change in (lambda: (raw / "new").write_text("x"), lambda: (raw / "new").mkdir(), lambda: tempfile.mkstemp(dir=raw),
                   lambda: h5py.File(raw / "new", "w"), lambda: shutil.copy(tmp_path / "elsewhere", raw / "new"),
                   lambda: (tmp_path / "elsewhere").rename(raw / "new"), lambda: raw.rename(tmp_path / "new"),
                   lambda: shutil.rmtree(tmp_path), lambda: (raw / "mouse" / ".." / "new").write_text("x"),
                   lambda: check_write(raw / "new")):
        with pytest.raises(ProtectedError, match="raw data|protected"):
            change()
    assert [p.name for p in raw.iterdir()] == ["mouse"] and (tmp_path / "elsewhere").exists()
    file.parent.mkdir(exist_ok=True)  # changes nothing
    assert load_mat(file).a.size == 3


def test_only_the_mark_for_deletion_can_be_added(file):
    protect_raw_data(file.parent)
    before = file.read_bytes()
    marked = Path(protect.mark_for_deletion(file))
    assert marked.name == file.name + "-DELETE" and marked.read_bytes() == before and not file.exists()
    for change in (marked.unlink, lambda: marked.rename(file), lambda: marked.write_bytes(b"")):
        with pytest.raises(ProtectedError):
            change()
    for wrong in (marked, file, file.parent):
        with pytest.raises(ValueError, match="not a file"):
            protect.mark_for_deletion(wrong)


def test_no_mark_over_another_file_or_in_the_testing_version(file):
    other = file.with_name(file.name + "-DELETE")
    other.write_text("x")
    protect_raw_data(file.parent)
    with pytest.raises(FileExistsError):
        protect.mark_for_deletion(file)
    protect_existing(file.parent.parent.parent / "adata")
    with pytest.raises(ProtectedError, match="testing version"):
        protect.mark_for_deletion(file)
    assert file.is_file() and other.read_text() == "x"


@pytest.mark.skipif(sys.platform == "win32", reason="links need rights on Windows")
def test_through_a_link(file, tmp_path):
    (tmp_path / "link").symlink_to(file.parent)
    protect_raw_data(file.parent)
    with pytest.raises(ProtectedError):
        (tmp_path / "link" / file.name).write_bytes(b"")


def test_other_names_of_a_server(monkeypatch):
    monkeypatch.setattr(protect.os, "path", ntpath)
    monkeypatch.setattr(protect.os, "sep", "\\")
    root = protect._key(r"\\Server.lab.org\Raw")
    for path in (r"\\server\raw\u\m\S1.bin", r"\\SERVER.lab.org\raw\x", r"\\?\UNC\server.lab.org\raw\x"):
        assert protect._below(protect._key(path), root)
    for path in (r"\\server2\raw\x", r"\\server\rawdata\x", r"C:\raw\x"):
        assert protect._below(protect._key(path), root) is None
    assert protect._key(r"\\10.1.2.3\raw") != protect._key(r"\\10.1.2.4\raw")


@pytest.mark.skipif(sys.platform != "win32", reason="names of Windows servers")
def test_a_server_that_is_away():
    protect_raw_data(r"\\server.invalid\Raw")
    for path in (r"\\SERVER\raw\u\S1.bin", r"\\server.invalid\raw\u\S1.bin", "//server/Raw/x"):
        with pytest.raises(ProtectedError, match="raw data"):
            Path(path).write_bytes(b"")


# ---------------------------------------------------------------- files that calliopy has made
def test_new_files_can_be_changed_again(file):
    adata = file.parent.parent
    protect_existing(adata)
    new = adata / "new" / "Adata-S1-T2.mat"
    new.parent.mkdir()
    save_mat(new, {"a": 1})
    update_mat(new, {"b": 2})
    protect.save_records()
    protect._existing.clear()  # calliopy is started again
    protect_existing(adata)
    update_mat(new, {"b": 3})
    assert load_mat(new).b == 3
    protect.save_records()
    with pytest.raises(ProtectedError, match="exists already"):
        update_mat(file, {"b": 2})


def test_a_file_that_another_program_has_changed_is_protected(file):
    protect_existing(file.parent)
    new = file.with_name("new.mat")
    save_mat(new, {"a": 1})
    protect.save_records()
    code = f"open({str(new)!r}, 'ab').write(b'x')"
    subprocess.run([sys.executable, "-I", "-c", code], check=True)
    with pytest.raises(ProtectedError):
        update_mat(new, {"b": 3})


def test_a_file_that_was_opened_in_another_program_can_still_be_changed(file):
    protect_existing(file.parent)
    new = file.with_name("new.mat")
    save_mat(new, {"a": 1})
    protect.keep_changeable(new)
    subprocess.run([sys.executable, "-I", "-c", f"open({str(new)!r}, 'ab').write(b'x')"], check=True)
    protect._existing.clear()  # calliopy is started again
    protect_existing(file.parent)
    check_write(new)
    with pytest.raises(ProtectedError):
        protect.keep_changeable(file)


def test_files_of_another_calliopy(file):
    protect_existing(file.parent)
    code = ("import sys; from pathlib import Path; from calliopy.protect import protect_existing; from calliopy.io import save_mat\n"
            "protect_existing(sys.argv[1]); save_mat(Path(sys.argv[1]) / 'new.mat', {'a': 1})")
    subprocess.run([sys.executable, "-c", code, str(file.parent)], check=True)
    update_mat(file.with_name("new.mat"), {"b": 3})


# ---------------------------------------------------------------- where it is switched on
def test_site(tmp_path, file):
    raw = tmp_path / "raw"
    raw.mkdir()
    site = Site(raw, file.parent.parent, tmp_path / "x.sqlite")
    with pytest.raises(ProtectedError):
        (raw / "x").write_text("x")
    update_mat(file, {"b": 1})
    Site(raw, site.adata_dir, site.explog, testing=True)
    with pytest.raises(ProtectedError):
        update_mat(file, {"b": 2})


def test_raw_data_dir_of_the_environment_without_a_site(tmp_path):
    code = "import calliopy, sys; open(sys.argv[1] + '/x', 'w')"
    r = subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=False, capture_output=True, text=True,
                       env={**os.environ, "CALLIOPY_RAW_DATA_DIR": str(tmp_path)})
    assert r.returncode and "ProtectedError" in r.stderr and not list(tmp_path.iterdir())


def test_only_a_part_of_the_folder(tmp_path):
    adata = tmp_path / "adata"
    (adata / "mice").mkdir(parents=True)
    (adata / "a.txt").write_text("old")
    (adata / "mice" / "a.txt").write_text("old")
    protect_existing(adata, only=adata / "mice")
    (adata / "a.txt").write_text("new")
    with pytest.raises(ProtectedError, match="exists already"):
        (adata / "mice" / "a.txt").write_text("new")
    (adata / "mice" / "b.txt").write_text("1")
    (adata / "mice" / "b.txt").write_text("2")
    protect.save_records()
    assert "b.txt" in next((adata / protect.RECORDS).iterdir()).read_text()  # beside the records of the whole folder
    protect_existing(adata)  # then the rest as well
    with pytest.raises(ProtectedError):
        (adata / "a.txt").write_text("old")
