"""A data file is changed as a whole or not at all."""

import os
import subprocess
import sys

import h5py
import numpy as np
import pytest

import calliopy.io._whole as module
from calliopy.io import delete_mat_variables, load_mat, save_h5, save_mat, update_mat
from calliopy.io._history import write_adata
from calliopy.io._whole import whole

SAVE = {".mat": save_mat, ".h5": save_h5}


@pytest.fixture(params=SAVE)
def file(request, tmp_path):
    path = tmp_path / f"a{request.param}"
    SAVE[request.param](path, {"a": np.arange(2000.0), "b": 1.0})
    return path


def alone(path):
    """No copy is left beside the file."""
    return os.listdir(path.parent) == [path.name]


CUT_OFF = """
import os, sys
import h5py, numpy as np
from calliopy.io import delete_mat_variables, update_mat
path, change = sys.argv[1:]
move, delete = h5py.Group.move, h5py.Group.__delitem__
def cut(self, *a):
    (delete if change == "delete" else move)(self, *a)
    self.file.flush()
    os._exit(7)  # as if the power went, in the middle of the change
if change == "delete":
    h5py.Group.__delitem__ = cut
    delete_mat_variables(path, ["a"])
else:
    h5py.Group.move = cut
    update_mat(path, {"a": np.zeros(9), "c": 5.0})
"""


@pytest.mark.parametrize("change", ["update", "delete"])
def test_a_program_that_ends_in_the_middle(file, tmp_path_factory, change):
    program = tmp_path_factory.mktemp("program") / "cut_off.py"
    program.write_text(CUT_OFF, encoding="utf-8")
    before = file.read_bytes()
    done = subprocess.run([sys.executable, program, file, change], capture_output=True, text=True, check=False)
    assert done.returncode == 7, done.stderr
    assert file.read_bytes() == before
    update_mat(file, {"a": 3.0})  # what was left behind does not matter
    assert load_mat(file) == {"a": 3.0, "b": 1.0}


def test_an_error_leaves_the_file_as_it_was(file, monkeypatch):
    before = file.read_bytes()

    def fail(*_args):
        raise OSError("no space left")

    monkeypatch.setattr(h5py.Group, "move", fail)
    with pytest.raises(OSError, match="no space"):
        update_mat(file, {"a": 2.0})
    assert file.read_bytes() == before and alone(file)


def test_all_changes_of_a_step_or_none(file, monkeypatch):
    before = file.read_bytes()

    def fail(*_args):
        raise OSError("gone")

    monkeypatch.setattr("calliopy.io._history.delete_mat_variables", fail)
    with pytest.raises(OSError, match="gone"):
        write_adata(file, {"a": 2.0}, "Step", remove=["b"])
    assert file.read_bytes() == before and alone(file)
    monkeypatch.undo()
    write_adata(file, {"a": 2.0}, "Step", remove=["b"])
    assert load_mat(file)["a"] == 2.0 and "b" not in load_mat(file) and alone(file)


def test_the_same_copy_within(file):
    with whole(file) as first:
        with whole(file) as second:
            assert first == second != file
        update_mat(file, {"b": 2.0})
        assert load_mat(file)["b"] == 1.0
    assert load_mat(file)["b"] == 2.0 and alone(file)


def test_changes_of_another_program_are_not_lost(file):
    with pytest.raises(RuntimeError, match="another program"), whole(file):
        file.write_bytes(file.read_bytes() + b"more")
    assert file.read_bytes().endswith(b"more") and alone(file)


def test_a_file_that_is_held_for_a_moment(file, monkeypatch):
    replace, tries = os.replace, []

    def held(a, b):
        tries.append(1)
        if len(tries) < 3 or held.always:
            raise PermissionError("in use")
        replace(a, b)

    held.always = False
    monkeypatch.setattr(module.os, "replace", held)
    monkeypatch.setattr(module.time, "sleep", lambda _s: None)
    update_mat(file, {"b": 2.0})
    assert load_mat(file)["b"] == 2.0
    held.always = True
    with pytest.raises(PermissionError, match="open in another program"):
        update_mat(file, {"b": 3.0})
    assert load_mat(file)["b"] == 2.0 and alone(file)


def test_deleting_what_is_not_there(file):
    assert delete_mat_variables(file, ["x"]) == [] and alone(file)
