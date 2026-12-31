"""How far an experiment is, read from its adata file (calliopy.app._stage)."""

from __future__ import annotations

import os

import h5py
import numpy as np
import pytest

from calliopy.app import _stage
from calliopy.app._stage import (
    ACTIVITY,
    CHECKED,
    FAILED,
    NOTHING,
    OTHER,
    REGISTERED,
    ROIS,
    Z_STACK,
    Stages,
    stage_of,
)
from calliopy.io import MatStruct, save_mat, write_adata
from calliopy.io._h5 import save_h5

EMPTY = np.zeros((0, 0))
SHIFTS = {"dx": np.zeros((5, 1)), "dy": np.zeros((5, 1))}


def cell(*items):
    out = np.empty((1, len(items)), dtype=object)
    out[0, :] = items
    return out


def layer(n, **fields):
    """``n`` ROIs; a field that is a list has the value of each."""
    out = np.empty((1, n), dtype=object)
    out[0, :] = [MatStruct((k, v[i] if isinstance(v, list) else v) for k, v in fields.items()) for i in range(n)]
    return out


PIXELS, TRACE = np.array([[3.0, 4.0]]), np.ones((5, 1))
SELECTED = cell(layer(3, indices=[PIXELS, np.array([[7.0]]), PIXELS], activity=EMPTY), layer(2, indices=PIXELS, activity=EMPTY))
CALCULATED = cell(layer(3, indices=PIXELS, activity=TRACE), layer(2, indices=PIXELS, activity=TRACE))
CORNERS = cell(layer(5, indices=PIXELS, activity=[EMPTY, TRACE, TRACE, TRACE, EMPTY]))


@pytest.mark.parametrize("save", [save_mat, save_h5], ids=["mat", "h5"])
@pytest.mark.parametrize("variables, stage", [
    ({"x": 1.0}, OTHER),
    ({"mean_data": np.zeros((4, 4))}, Z_STACK),
    (SHIFTS, REGISTERED),
    ({"tform_ch525": np.eye(3)}, REGISTERED),
    ({**SHIFTS, "ROIs": EMPTY}, REGISTERED),
    ({**SHIFTS, "ROIs": cell(EMPTY, EMPTY)}, REGISTERED),
    ({**SHIFTS, "ROIs": cell(MatStruct(indices=EMPTY, activity=EMPTY))}, REGISTERED),
    ({**SHIFTS, "ROIs": cell(*[MatStruct(indices=EMPTY, activity=EMPTY)] * 4)}, REGISTERED),
    ({**SHIFTS, "ROIs": cell(EMPTY, MatStruct(indices=PIXELS))}, ROIS),
    ({**SHIFTS, "ROIs": SELECTED}, ROIS),
    ({**SHIFTS, "ROIs": CALCULATED}, ACTIVITY),
    ({**SHIFTS, "ROIs": layer(3, indices=PIXELS, activity=TRACE)}, ACTIVITY),
    ({"first_frame": np.ones((4, 4)), "ROIs": CORNERS}, ACTIVITY),
    ({"first_frame_ch525": np.ones((4, 4)), "ROIs": cell(layer(2, indices_ch525=PIXELS, activity_ch525=TRACE))}, ACTIVITY),
    ({**SHIFTS, "ROIs": CALCULATED, "check_raw": MatStruct(passed=1.0)}, CHECKED),
    ({**SHIFTS, "ROIs": CALCULATED, "check_raw": MatStruct(passed=0.0)}, FAILED),
])
def test_stage_of_a_file_without_history(tmp_path, save, variables, stage):
    path = tmp_path / ("a.mat" if save is save_mat else "a.h5")
    save(path, variables)
    assert stage_of(path) == stage


@pytest.mark.parametrize("ending", ["mat", "h5"])
@pytest.mark.parametrize("known", [True, False], ids=["calliopy", "MATLAB"])
def test_a_change_makes_the_steps_after_it_due_again(tmp_path, ending, known):
    path = tmp_path / f"a.{ending}"
    if known:
        write_adata(path, SHIFTS, "Register data")
        assert stage_of(path) == REGISTERED
        write_adata(path, {"ROIs": SELECTED}, "Select ROIs")
        assert stage_of(path) == ROIS
        write_adata(path, {"ROIs": CALCULATED}, "Calculate activity")
        assert stage_of(path) == ACTIVITY
        write_adata(path, {"check_raw": MatStruct(passed=0.0)}, "Check adata")
        assert stage_of(path) == FAILED
        write_adata(path, {"check_raw": MatStruct(passed=1.0)}, "Mark check as passed")
    else:
        (save_mat if ending == "mat" else save_h5)(path, {**SHIFTS, "ROIs": CALCULATED, "check_raw": MatStruct(passed=1.0)})
    assert stage_of(path) == CHECKED
    write_adata(path, {"x": 1.0}, "Something else")
    assert stage_of(path) == CHECKED
    write_adata(path, SHIFTS, "Fix registration")
    assert stage_of(path) == ROIS
    write_adata(path, {"ROIs": CALCULATED}, "Calculate activity")
    assert stage_of(path) == ACTIVITY  # the old check does not count
    write_adata(path, {"ROIs": CALCULATED}, "Select ROIs")
    assert stage_of(path) == ROIS
    write_adata(path, SHIFTS, "Copy registration", remove=["ROIs"])
    assert stage_of(path) == REGISTERED


def test_a_file_can_be_written_while_its_stage_is_read(tmp_path, monkeypatch):
    path = tmp_path / "a.h5"
    save_h5(path, SHIFTS)
    real = _stage._stage

    def meanwhile(f):
        with h5py.File(path, "r+") as other:
            other.attrs["note"] = 1
        return real(f)

    monkeypatch.setattr(_stage, "_stage", meanwhile)
    assert stage_of(path) == REGISTERED


def test_only_changed_files_are_read_again(tmp_path, monkeypatch):
    folder = tmp_path / "usera" / "AA_1"
    folder.mkdir(parents=True)
    save_h5(folder / "Adata-S1-T10.h5", SHIFTS)
    save_mat(folder / "Adata-S1-T10.mat", {"x": 1.0})  # the .h5 file counts
    save_mat(folder / "Adata-S1-T11.mat", SHIFTS)
    (folder / "Adata-S1-T12.h5").write_bytes(b"damaged")
    opened = []
    monkeypatch.setattr(_stage, "stage_of", lambda p: opened.append(p.name) or stage_of(p))
    stages, mine = Stages(), dict.fromkeys((10, 11, 12, 13), ("usera", "AA_1"))
    want = {10: REGISTERED, 11: REGISTERED, 12: OTHER, 13: NOTHING}
    assert dict(stages.read(tmp_path, mine)) == want
    assert sorted(opened) == ["Adata-S1-T10.h5", "Adata-S1-T11.mat", "Adata-S1-T12.h5"]
    opened.clear()
    assert dict(stages.read(tmp_path, mine)) == want and opened == ["Adata-S1-T12.h5"]

    path = folder / "Adata-S1-T11.mat"
    write_adata(path, {"ROIs": SELECTED}, "Select ROIs")
    os.utime(path, ns=(1, 1))
    assert dict(stages.read(tmp_path, mine, leave=[11]))[11] == REGISTERED  # not opened while a job changes it
    assert dict(stages.read(tmp_path, mine))[11] == ROIS
    assert dict(stages.read(tmp_path, {20: ("usera", "none")})) == {20: NOTHING}
    assert dict(stages.read(tmp_path / "not there", mine)) == {}  # the file server cannot be reached
