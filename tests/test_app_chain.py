"""The steps that start by themselves (calliopy.app._chain) on synthetic recordings."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import test_app_widefield as tw
from test_app_twophoton import _raw, _rois, site  # noqa: F401 - site is a fixture
from test_app_widefield import wsite  # noqa: F401 - a fixture
from unprotected import raw_data_open

from calliopy.app import _chain, _regcheck, adata_check, calc_act, register_exp
from calliopy.app._twophoton import register_bin_exp
from calliopy.io import Adata, MatStruct, load_mat, read_history, write_adata
from calliopy.io._update import delete_mat_variables


@pytest.fixture
def good(monkeypatch):
    """The registration counts as good: the recordings here are too short to be judged."""
    plan = SimpleNamespace(reliable=False, averaging=0, agreement=[0.6])
    answer = {"kind": "good", "text": "good", "plan": plan}
    monkeypatch.setattr(_regcheck, "suggest", lambda *_, **k: _regcheck.Suggestion(**answer))
    return answer


def _steps(site, exp):  # noqa: F811
    return [(e["step"], e["settings"].get("automatic", False)) for e in read_history(site.adata_path(exp))]


def _save_rois(site, exp):  # noqa: F811
    write_adata(site.adata_path(exp), {"ROIs": _rois()}, "Save ROIs")


def test_the_whole_chain(site, good):  # noqa: F811
    site.exp_log()["rawdatastatus"][:] = np.nan
    assert _chain.run_chain(site, [10], quiet=60)[10].step == "wait"  # the files may still change
    assert not site.adata_path(10).exists()
    found = _chain.run_chain(site, [10], quiet=0)[10]
    assert found.step == "cells" and found.person
    assert _steps(site, 10) == [("Register two-photon data", True), ("Judge registration", True)]
    waiting = _chain.to_check(site)
    assert [(w.exp_id, w.user, w.mouse, w.step) for w in waiting] == [(10, "usera", "AA_1", "cells")]
    assert _chain.to_check(site, "nobody") == []

    _save_rois(site, 10)
    assert _chain.run_chain(site, [10], quiet=0)[10].step == "done"
    assert _steps(site, 10)[2:] == [("Save ROIs", False), ("Calculate activity", True), ("Check adata", True)]
    assert load_mat(site.adata_path(10))["check_raw"]["passed"] == 1 and _chain.to_check(site) == []
    assert not list((site.adata_dir / _chain.FOLDER).rglob("*.lock"))

    # nothing more is done, until the file changes: then activity and check are due again
    before = site.adata_path(10).stat().st_mtime_ns
    _chain.run_chain(site, [10], quiet=0)
    assert site.adata_path(10).stat().st_mtime_ns == before
    _save_rois(site, 10)
    assert _chain.next_step(site, 10).step == "activity"
    write_adata(site.adata_path(10), {"dx": load_mat(site.adata_path(10))["dx"]}, "Fix registration, outliers")
    assert _chain.next_step(site, 10).step == "activity"  # a person has decided about the registration
    assert _chain.run_chain(site, [10], quiet=0)[10].step == "done"


def _better(site, check, plan, **k):  # noqa: F811
    from calliopy.app._twophoton import with_shifts

    dx = [d + 1 for d in check.dx]
    return _regcheck.NewRegistration(dx, check.dy, with_shifts(site, check.exp_id, dx, check.dy, range(check.n_layers)),
                                     _regcheck.Averaging(True, 5), np.array([[0.5, 0.6], [0.7, 0.8]]),
                                     ({3: [0.5, 0.6]}, {3: [0.6, 0.8], 7: [0.8, 0.8]}))


def test_bad_registration_waits_for_a_person(site, good, monkeypatch):  # noqa: F811
    site.exp_log()["rawdatastatus"][:] = np.nan
    good.update(kind="fix", text="Layer 1: 3 frames jump")

    monkeypatch.setattr(_regcheck, "register_robust", _better)
    found = _chain.run_chain(site, [10], quiet=0)[10]
    assert found == ("registration", "Layer 1: 3 frames jump\nThe new one is in doubt too: only 60% of the test images give a clear answer.")
    stored = load_mat(site.adata_path(10))
    new = _chain.suggested(site, 10)
    np.testing.assert_array_equal(new.dx[1].ravel(), np.ravel(np.ravel(stored["dx"])[1]) + 1)
    assert new.averaging == (True, 5) and new.match.shape == (2, 2)
    assert new.matches == ({3: [0.5, 0.6]}, {3: [0.6, 0.8], 7: [0.8, 0.8]})
    _save_rois(site, 10)  # ROIs do not make it good
    assert _chain.run_chain(site, [10], quiet=0)[10].step == "registration"
    # saved by a person: it goes on, and the suggestion is used up
    _regcheck.save_registration(site.adata_path(10), new)
    assert _chain.next_step(site, 10).step == "activity"


def test_a_bad_registration_is_replaced(site, good, monkeypatch):  # noqa: F811
    site.exp_log()["rawdatastatus"][:] = np.nan
    good.update(kind="fix", text="Layer 1: 3 frames jump")
    monkeypatch.setattr(_regcheck, "doubts", lambda new, plan: "")
    monkeypatch.setattr(_regcheck, "register_robust", _better)
    register_exp(site, 20)  # by a person: it stays
    before = load_mat(site.adata_path(20))["dx"]
    assert _chain._made_by_itself(site.adata_path(20)) is False
    found = _chain.run_chain(site, [10], quiet=0)[10]
    assert found.step == "cells", found.text
    assert _chain.suggested(site, 10) is None
    assert _steps(site, 10) == [("Register two-photon data", True), ("Fix registration, smooth path", True), ("Judge registration", True)]
    assert "was replaced" in load_mat(site.adata_path(10))[_chain.VERDICT]["text"]
    np.testing.assert_array_equal(np.ravel(before)[0], np.ravel(load_mat(site.adata_path(20))["dx"])[0])


def test_a_person_confirms_a_registration(site, good):  # noqa: F811
    site.exp_log()["rawdatastatus"][:] = np.nan
    good["kind"] = "dim"
    assert _chain.run_chain(site, [10], quiet=0)[10].step == "registration"
    _chain.confirm_registration(site, 10)
    _chain.look_again(site, 10)
    assert [w.step for w in _chain.to_check(site)] == ["cells"]


def test_raw_files(site):  # noqa: F811
    assert _chain.raw_problem(site, 10) == ""
    folder = site.raw_data_folder(10)
    with raw_data_open():
        aux = folder / "S1-T11.lvd"
        kept = aux.read_bytes()
        aux.unlink()
        assert _chain.raw_problem(site, 10) == "Stack 11 has no .lvd file."
        aux.write_bytes(kept)
        image = Path(_raw(site, 11)[0])
        kept = image.read_bytes()
        image.write_bytes(kept[: len(kept) // 2] + bytes(len(kept) - len(kept) // 2))  # a copy that has not finished
        assert _chain.raw_problem(site, 10) == f"{image.name} is not complete."
        image.unlink()
        assert "Stack 11 has no file _ch525.bin" in _chain.raw_problem(site, 10)


def test_it_starts_at_once_after_a_copy(site, good):  # noqa: F811
    site.exp_log()["rawdatastatus"][:] = np.nan
    files = _chain._raw_files(site, 10)
    for stack in (10, 11):
        assert _chain.run_chain(site, [10])[10].step == "wait"
        _chain.note_copied(site, stack, {n: s for n, s in files.items() if n.startswith(f"S1-T{stack}")})
    assert _chain.run_chain(site, [10])[10].step == "cells"


def test_missing_files_are_reported_after_a_day(site, good):  # noqa: F811
    site.exp_log()["rawdatastatus"][:] = np.nan
    with raw_data_open():
        (site.raw_data_folder(10) / "S1-T11.lvd").unlink()
    assert _chain.run_chain(site, [10], quiet=0)[10].step == "wait"
    file = _chain._state_file(site, 10)
    state = json.loads(file.read_text())
    file.write_text(json.dumps(state | {"files_since": state["files_since"] - 2 * _chain.PATIENCE_S}))
    assert _chain.run_chain(site, [10], quiet=0)[10] == ("problem", "Stack 11 has no .lvd file.")


def test_errors_are_tried_twice(site, monkeypatch):  # noqa: F811
    site.exp_log()["rawdatastatus"][:] = np.nan
    calls = []

    def broken(*_):
        calls.append(1)
        raise ValueError("no template")

    monkeypatch.setitem(_chain._RUN, "register", broken)
    for _ in range(4):
        found = _chain.run_chain(site, [10, 20], quiet=0)
    assert len(calls) == 4 and found[10] == ("problem", "register: no template")  # twice for each of the two
    assert len(_chain.to_check(site)) == 2
    _chain.try_again(site, 10)
    assert len(_chain.to_check(site)) == 1
    _chain.run_chain(site, [10], quiet=0)
    assert len(calls) == 5
    # a step that says nothing and does nothing must not run for ever
    _chain.try_again(site, 10)
    monkeypatch.setitem(_chain._RUN, "register", lambda *_: calls.append(1))
    assert _chain.run_chain(site, [10], quiet=0)[10].step == "problem" and len(calls) == 6


def test_what_is_left_alone(site, good):  # noqa: F811
    site.exp_log()["rawdatastatus"][:] = [np.nan, np.nan, 2.0]
    assert _chain.next_step(site, 20).step == "done"  # checked in ExpLog
    path = register_bin_exp(site, 10)
    delete_mat_variables(path, ["history"])  # as in a file that MATLAB has made
    before = path.read_bytes()
    assert _chain.run_chain(site, [10], quiet=0)[10].step == "other"
    assert path.read_bytes() == before


def test_an_added_stack_is_reported(site, good):  # noqa: F811
    site.exp_log()["rawdatastatus"][:] = np.nan
    register_exp(site, 10)
    site.exp_log()["expid"][2] = 10
    assert _chain.next_step(site, 10).step == "problem"


def test_two_channels_need_a_code_that_says_what_they_are(site, good):  # noqa: F811
    folder = site.raw_data_folder(10)
    with raw_data_open():
        for f in list(folder.glob("*ch525*")):
            (folder / f.name.replace("ch525", "ch610")).write_bytes(f.read_bytes())
    site.exp_log()["rawdatastatus"][:] = np.nan
    site.exp_log()["expgroupcode"] = np.full(len(site.exp_log()["expid"]), "1", dtype=object)
    said = {"code": "1", "channels": []}
    site.connection = SimpleNamespace(exp_group_codes=lambda project: [said])
    found = _chain.run_chain(site, [10], quiet=0)[10]
    assert found.step == "problem" and "ch525 and ch610" in found.text and not site.adata_path(10).exists()
    assert [(t.exp_id, t.step) for t in _chain.to_check(site)] == [(10, "problem")]
    said["channels"] = [{"channel": "ch610", "type": "activity"}, {"channel": "ch525", "type": "structural"}]
    site.forget_codes()
    assert _chain.run_chain(site, [10], quiet=0)[10].step == "cells"  # it goes on by itself
    assert str(np.ravel(load_mat(site.adata_path(10))["fnames"])[0]).endswith("ch610.bin")
    write_adata(site.adata_path(10), {"ROIs": _rois()}, "Save ROIs")
    said["channels"].reverse()
    site.forget_codes()
    found = _chain.next_step(site, 10)
    assert found.step == "problem" and "registered with ch610" in found.text


def test_two_computers(site, good):  # noqa: F811
    site.exp_log()["rawdatastatus"][:] = np.nan
    file = _chain._state_file(site, 10)
    with _chain._lock(file):
        assert _chain.run_chain(site, [10], quiet=0) == {}
    lock = file.with_suffix(".lock")
    lock.write_text("a computer that was switched off")
    old = time.time() - 2 * _chain._DEAD_S
    os.utime(lock, (old, old))
    assert _chain.run_chain(site, [10], quiet=0)[10].step == "cells"


# ------------------------------------------------------------------ the check compares every ROI
def test_the_check_finds_one_wrong_roi(site):  # noqa: F811
    from calliopy.app import inspect_adata

    path = register_bin_exp(site, 10)
    write_adata(path, {"ROIs": _rois()}, "Save ROIs")
    calc_act(site, 10)
    assert adata_check(site, 10)[0].passed is True
    rois = load_mat(path)["ROIs"]
    layer = np.ravel(rois)[1]
    wrong = np.ravel(layer)[2]
    trace = np.array(wrong["activity"], dtype=float)
    trace[7] += 0.5 * np.ptp(trace)
    wrong["activity"] = trace
    write_adata(path, {"ROIs": rois}, "Save ROIs")
    assert adata_check(site, 10)[0].passed is False  # and it replaces the earlier result
    check = load_mat(path)["check_raw"]
    assert check["passed"] == 0 and np.ravel(check["rois_wrong"]).tolist() == [0, 1] and np.ravel(check["worst_roi"])[1] == 3
    assert np.ravel(check["frames_wrong"]).tolist() == [0, 1]
    assert "The activity of 1 ROI is not" in _chain._text_of_check(Adata(path))
    assert [t for t, _ in inspect_adata(site, 10).figures] == ["activity similarity"]


def test_the_check_takes_the_channel_of_the_activity(site):  # noqa: F811
    folder = site.raw_data_folder(10)
    with raw_data_open():
        for f in list(folder.glob("*ch525*")):
            data = f.read_bytes()
            if f.suffix == ".bin":
                frames = np.frombuffer(data, "<i2", offset=4)
                data = data[:4] + np.random.default_rng(3).permutation(frames).astype("<i2").tobytes()
            (folder / f.name.replace("ch525", "ch610")).write_bytes(data)
    path = register_bin_exp(site, 10)
    write_adata(path, {"ROIs": _rois()}, "Save ROIs")
    calc_act(site, 10, calc_on_ch=2)
    assert adata_check(site, 10)[0].passed is True
    calc_act(site, 10, calc_on_ch=1, override=True)
    assert adata_check(site, 10)[0].passed is True
    assert [e["settings"].get("channel") for e in read_history(path) if e["step"] == "Check adata"] == [2, 1]


# ------------------------------------------------------------------ widefield
def test_widefield_site(wsite, monkeypatch):  # noqa: F811
    monkeypatch.setattr("calliopy.widefield._quality.image_similarity", lambda *a, **k: 1.0)  # the images here are too small
    with raw_data_open():
        for f in wsite.raw_data_folder(100).glob("*.lvd"):
            f.write_bytes(b"x" * 100)
        for f in list(wsite.raw_data_folder(100).glob("S1-T200*")):
            f.with_name(f.name.replace("T200", "T201")).write_bytes(f.read_bytes())
    ids = [200, 100]
    found = _chain.run_chain(wsite, ids, quiet=0)
    assert [found[e].step for e in (100, 200)] == ["cells", "cells"]  # the first one of the site first, then the other
    write_adata(wsite.adata_path(200), {"ROIs": tw._as_cell(tw._rois())}, "Save ROIs")
    found = _chain.run_chain(wsite, ids, quiet=0)
    assert found[200].step == "wait" and "no ROIs" in found[200].text
    write_adata(wsite.adata_path(100), {"ROIs": tw._as_cell(tw._rois())}, "Save ROIs")
    found = _chain.run_chain(wsite, ids, quiet=0)
    assert found[100].step == "done" and found[200].step == "done"
    rois = load_mat(wsite.adata_path(100))["ROIs"]  # one wrong ROI among many
    items = np.ravel(np.ravel(rois)[0])
    trace = np.array(items[1]["activity"], dtype=np.float64)
    trace[7] += 0.5 * np.ptp(trace)
    items[1]["activity"] = trace
    write_adata(wsite.adata_path(100), {"ROIs": rois}, "Save ROIs")
    assert adata_check(wsite, 100)[0].passed is False
    params = load_mat(wsite.adata_path(200))["registration_parameters"]
    write_adata(wsite.adata_path(200), {"tform": np.eye(3), "registration_parameters": MatStruct(params, status="FAILED", similarity=0.2)},
                "Register widefield data")
    found = _chain.run_chain(wsite, ids, quiet=0)
    assert found[200].step == "registration" and "0.20" in found[200].text
    assert _chain.suggested(wsite, 200) is None


def test_widefield_two_channels(wsite):  # noqa: F811
    with raw_data_open():
        (wsite.raw_data_folder(300) / "S1-T300.lvd").write_bytes(b"x" * 100)
        (wsite.raw_data_folder(300) / "S1-T300_ch610.wii").write_bytes(b"")
    assert _chain.run_chain(wsite, [300], quiet=0)[300].step == "cells"
    rois = np.empty((1, 390), dtype=object)  # the size of a ROI is taken from number 387
    for k in range(390):
        indices = tw._rois()[0, k % 4]["indices"]
        rois[0, k] = MatStruct(indices_ch525=indices, indices_ch610=indices, name=f"r{k}")
    write_adata(wsite.adata_path(300), {"ROIs": tw._as_cell(rois)}, "Save ROIs")
    assert _chain.run_chain(wsite, [300], quiet=0)[300].step == "done"


def test_the_testing_version_can_change_the_notes_of_another_program(site, good, monkeypatch):  # noqa: F811
    """Files of the adata folder that this process has not made are protected, but not the notes of the steps."""
    from calliopy import protect

    _chain.run_chain(site, [10], quiet=0)
    lock = _chain._state_file(site, 10).with_suffix(".lock")
    lock.touch()
    os.utime(lock, (1, 1))
    other = site.adata_dir / "other.txt"
    other.touch()
    monkeypatch.setattr(protect, "_existing", [])
    protect.protect_existing(site.adata_dir)
    _chain.try_again(site, 10)
    assert _chain._read(_chain._state_file(site, 10))["step"] == "wait" and not lock.exists()
    with pytest.raises(protect.ProtectedError):
        other.write_text("x")


def test_a_computer_that_has_stopped_is_not_hidden_by_the_others(site, monkeypatch):  # noqa: F811
    assert _chain.last_rounds(site) == {}
    for name in ("one", "two"):
        monkeypatch.setattr(_chain.socket, "gethostname", lambda name=name: name)
        _chain.run_chain(site, [])
    stopped = site.adata_dir / _chain.FOLDER / "last_round_one.json"
    stopped.write_text(stopped.read_text().replace("20", "19", 1))
    found = _chain.last_rounds(site)
    assert list(found) == ["two", "one"] and found["one"] < found["two"]


def test_an_experiment_that_cannot_be_read_does_not_stop_the_others(site, good):  # noqa: F811
    found = _chain.run_chain(site, [987654, 10], quiet=0)
    assert found[987654].step == "problem" and found[10].step == "cells"
