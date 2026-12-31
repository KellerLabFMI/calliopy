"""The history in an adata file: every change is recorded, and nothing that was recorded is lost."""

import datetime
import getpass
import json
import re
import socket
from pathlib import Path

import numpy as np
import pytest
from qt_helpers import process
from test_app_fix_reg import registered  # noqa: F401  (fixture)
from test_app_session import site as people  # noqa: F401  (fixture)
from test_app_twophoton import site  # noqa: F401  (fixture)
from test_app_window import choose

import calliopy
from calliopy.app import calc_act, fix_registration, run
from calliopy.io import (
    HISTORY_VARIABLE,
    MatStruct,
    WritableAdata,
    history_line,
    history_text,
    load_mat,
    read_history,
    recording,
    save_mat,
    set_person,
    update_mat,
    write_adata,
)

HERE = socket.gethostname().partition(".")[0].lower()


@pytest.fixture(autouse=True)
def nobody():
    yield
    set_person("")


@pytest.mark.parametrize("ending", ["mat", "h5"])
def test_an_entry_says_who_when_where_and_how(tmp_path, ending):
    path = tmp_path / f"Adata-S1-T1.{ending}"
    set_person("usera")
    with recording(channel=2, stacks=np.array([1, 3])):
        write_adata(path, {"dx": np.ones((3, 1))}, "Register", settings={"frames": range(3)})
    write_adata(path, {"dy": 1.0, "dx": 2.0}, "Fix", remove=["ROIs"])
    set_person("")
    write_adata(path, {}, "Tidy up", remove=["dy", "not there"])
    first, second, third = read_history(path)
    when = datetime.datetime.fromisoformat(first.pop("time"))
    assert abs(datetime.datetime.now() - when) < datetime.timedelta(minutes=1)
    assert first.pop("settings") == {"channel": 2, "stacks": [1, 3], "frames": [0, 1, 2]}
    assert first == {"person": "usera", "computer": HERE, "version": calliopy.__version__, "step": "Register",
                     "variables": ["dx"], "removed": []}
    assert (second.variables, second.settings, second.removed) == (["dy", "dx"], {}, [])
    assert (third.person, third.variables, third.removed) == (getpass.getuser(), [], ["dy"])
    lines = load_mat(path)[HISTORY_VARIABLE].splitlines()  # what others read
    assert json.loads(lines[1])["variables"] == ["dy", "dx"] and "settings" not in json.loads(lines[1])
    assert set(load_mat(path)) == {"dx", HISTORY_VARIABLE} and load_mat(path)["dx"] == 2.0
    line = history_line(read_history(path)[0])
    assert f"usera on {HERE}  |  Register (channel: 2, stacks: [1, 3], frames: [0, 1, 2])  |  saved dx" in line
    lines = history_text(read_history(path)[0]).splitlines()
    assert lines[0] == "Register" and lines[1].endswith(f", usera on {HERE}")
    assert lines[2:] == ["  channel: 2", "  stacks: [1, 3]", "  frames: [0, 1, 2]", "  Saved: dx", f"  Version: {calliopy.__version__}"]


@pytest.mark.parametrize("ending", ["mat", "h5"])
def test_nothing_is_recorded_when_nothing_changes(tmp_path, ending):
    path = tmp_path / f"Adata-S1-T1.{ending}"
    write_adata(path, {"dx": 1.0}, "Register")
    write_adata(path, {}, "Tidy up", remove=["not there"])
    assert len(read_history(path)) == 1


def test_a_file_that_is_replaced_keeps_its_history(tmp_path):
    path = tmp_path / "Adata-S1-T1.mat"
    save_mat(path, {"tform": 1.0, "registration_log": [
        "05-Mar-2024 10:20:30 - SVN revision nbr: 1987 : register_exp_downsample - fta: 3 EOL"]})
    ad = WritableAdata.create(path, overwrite=True)
    ad.add_variable(tform=2.0)
    ad.save_changes(caller="Register widefield data")
    write_adata(path, {"tform": 3.0}, "Again", replace=True)
    assert set(load_mat(path)) == {"tform", HISTORY_VARIABLE}
    old, *new = read_history(path)
    assert (old.time, old.version, old.step) == ("2024-03-05T10:20:30", "kalliope r1987", "register_exp_downsample - fta: 3")
    assert [e.step for e in new] == ["Register widefield data", "Again"]


def test_older_records_stay_and_are_shown(tmp_path):
    path = tmp_path / "Adata-S1-T1.mat"
    rows = np.empty((1, 1), dtype=object)
    names = np.empty((2, 1), dtype=object)
    names[:, 0] = ["ROIs", "np"]
    rows[0, 0] = MatStruct(datetime="01-Dec-2026 09:00:00", unix_time=1.0, machine_name="PC1",
                           caller="run->save_calc_act_results->WritableAdata.save_changes",
                           class_version="calliopy 0.1 (Adata 1.4.2)", modified_variables=names, mod_types=names)
    logs = {"calliopy_modification_log": rows, "registration_log": [
        "02-Dec-2026 09:00:00 - SVN revision nbr: calliopy-0.2 : register_exp_fixoutliers - EOL", "by hand"]}
    save_mat(path, {"dx": 1.0, **logs})
    write_adata(path, {"dx": 2.0}, "Fix")
    hand, act, fix, new = read_history(path)
    assert (act.computer, act.version, act.step, act.variables) == ("pc1", "0.1", "save_calc_act_results", ["ROIs", "np"])
    assert (fix.version, fix.step) == ("0.2", "register_exp_fixoutliers") and new.step == "Fix"
    assert history_line(hand) == "no date  |  by hand"
    kept = load_mat(path)
    assert kept["registration_log"].size == 2 and kept["calliopy_modification_log"].size == 1


def test_no_history(tmp_path):
    save_mat(tmp_path / "Adata-S1-T1.mat", {"dx": 1.0})
    assert read_history(tmp_path / "Adata-S1-T1.mat") == []


def test_every_step_of_an_experiment_is_recorded(registered):  # noqa: F811
    path = registered.adata_path(10)
    calc_act(registered, 10, override=True)
    fix_registration(registered, 10, "2p - Replace layers", z_plane=0, z_to_correct=[1])
    steps = [(e.step, e.settings) for e in read_history(path)]
    assert steps == [
        ("Register two-photon data", {"channel": 1}),
        ("Calculate activity", {"channel": 1, "recalculate": False}),
        ("Calculate activity", {"channel": 1, "recalculate": True}),
        ("Fix registration, shifts of another layer", {"method": "2p - Replace layers", "from_layer": 1, "layers": [2]}),
    ]


def test_history_in_the_window(people, tmp_path):  # noqa: F811
    from calliopy.app import Account

    shown = []

    class Dialogs:
        def show_text(self, title, text):
            shown.append(text)

    people.account = Account(lambda: "usera@lab", lambda: None, lambda name: name.partition("@")[0])
    choose(win := run(people, block=False, dialogs=Dialogs(), threaded=False), exp=30)
    try:
        process()
        path = people.adata_path(30)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        win.on_history()
        write_adata(path, {"dx": 1.0}, "Register")
        write_adata(path, {"dx": 2.0}, "Fix")
        win.on_history()
    finally:
        win.close()
    assert shown[0] == "Experiment 30\n\nnot registered yet"
    title, last, first = shown[1].split("\n\n")
    assert title == "Experiment 30" and "usera on" in last and last.startswith("Fix\n") and first.startswith("Register\n")


def test_all_adata_files_are_written_with_a_history():
    """Whoever adds a function that writes into adata files uses write_adata or WritableAdata."""
    root = Path(calliopy.__file__).parent
    writes = re.compile(r"(?<![\w.])(update_mat|delete_mat_variables|save_mat|save_h5)\(")
    found = {str(f.relative_to(root).as_posix()) for f in root.rglob("*.py")
             if f.parent != root / "io" and writes.search(re.sub(r"``.*?``|:func:`.*?`", "", f.read_text(encoding="utf-8")))}
    # metafiles, parameters in a file of their own, and a suggested registration beside the adata file
    assert found == {"app/_metafiles.py", "app/_chain.py", "viewers/_cell_browser.py"}
    assert update_mat.__module__.startswith("calliopy.io")
