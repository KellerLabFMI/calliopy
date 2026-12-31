"""SQLite copy of the ExpLog database (calliopy.explog._sqlite): synthetic tests."""

import datetime as dt
import sqlite3

import numpy as np
import pytest
from scipy.io import savemat

from calliopy.explog import (
    as_exp_log,
    clear_exp_log_cache,
    connect_exp_log_sqlite,
    exp_log_to_sqlite,
    expid2adata_path,
    expid2raw_data_status,
    get_exp_log,
    get_exp_log_metadata_files,
    get_exp_log_pis,
    get_exp_log_projects,
    get_mice_exp_log,
    load_exp_log_file,
    qexp,
)
from calliopy.explog._sqlite import _main
from calliopy.io import MatStruct, save_mat


def _obj(values):
    out = np.empty(len(values), dtype=object)
    out[:] = values
    return out


def _exp_log(extended=False):
    """Six stacks, four experiments, three sites, two animals, two PIs, two projects."""
    el = {
        "stackid": np.array([10, 11, 12, 20, 21, 30]),
        "expid": np.array([10, 10, 12, 20, 20, 30]),
        "comment": _obj(["first <b>stack</b>", "", "it's a comment", "a", "b", "c"]),
        "stackdate": _obj(["01.02.2020", "01.02.2020", "02.02.2020 13:14:15", "03.03.2021", "03.03.2021", "31.12.2021"]),
        "datadeleted": np.array([0, 0, 1, 0, 0, 0]),
        "paradigm": _obj(["fb", "fb", "", "dark", "dark", ""]),
        "siteid": np.array([10, 10, 10, 20, 20, 30]),
        "expgroupcode": _obj(["1", "1", "", "2", "2", ""]),
        "rawdatastatus": np.array([2.0, 2.0, np.nan, 0.0, 0.0, np.nan]),
        "animalid": _obj(["AA_1", "AA_1", "AA_1", "AA_1", "AA_1", "BB_2"]),
        "project": _obj(["PRA", "PRA", "PRA", "PRB", "PRB", "PRA"]),
        "location": _obj(["V1", "V1", "V1", "ACC", "ACC", "V1"]),
        "pi": _obj(["usera", "usera", "usera", "usera", "usera", "userb"]),
        "strain": _obj(["wt", "wt", "wt", "wt", "wt", "tg"]),
    }
    if extended:
        el["stacktime"] = _obj(["10:00:00", "10:10:00", "", "09:00:00", "09:30:00", "12:00:00"])
        el["depth"] = np.array([150.0, 150.0, 150.0, 300.0, 300.0, 120.5])
        el["gender"] = _obj(["f", "f", "f", "f", "f", "m"])
        el["dob"] = _obj(["01.01.2019"] * 5 + ["05.05.2019"])
        el["dod"] = _obj([""] * 5 + ["01.01.2022"])
        el["vivariumid"] = np.array([7, 7, 7, 7, 7, 8])
        order = ["stackid", "expid", "comment", "stackdate", "datadeleted", "stacktime", "paradigm", "siteid", "expgroupcode", "rawdatastatus", "animalid", "project", "location", "depth", "pi", "gender", "dob", "dod", "strain", "vivariumid"]
        el = {k: el[k] for k in order}  # column order of the extended query
    return el


def _same(a, b):
    assert list(a.keys()) == list(b.keys())
    for k in a:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        assert x.dtype == y.dtype, k
        if x.dtype == object:
            assert list(x) == list(y), k
        else:
            np.testing.assert_array_equal(x, y, err_msg=k)


@pytest.fixture(autouse=True)
def _no_cache():
    clear_exp_log_cache()
    yield
    clear_exp_log_cache()


@pytest.mark.parametrize("extended", [False, True])
def test_round_trip(tmp_path, extended):
    el = _exp_log(extended)
    db = exp_log_to_sqlite(el, tmp_path / "explog.sqlite", source="synthetic")
    con = connect_exp_log_sqlite(db)
    try:
        _same(as_exp_log(el), get_exp_log(connection=con, extended=extended))
    finally:
        con.close()


def test_tables_keys_and_counts(tmp_path):
    db = exp_log_to_sqlite(_exp_log(), tmp_path / "explog.sqlite")
    con = sqlite3.connect(db)
    try:
        tables = ("Stacks", "Experiments", "Sites", "Animals", "PIs", "Projects", "MetaDataFiles")
        count = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}
        assert count == {"Stacks": 6, "Experiments": 4, "Sites": 3, "Animals": 2, "PIs": 2, "Projects": 2,
                         "MetaDataFiles": 0}
        for table, key in (("Stacks", "stackid"), ("Experiments", "expid"), ("Sites", "siteid"),
                           ("Animals", "animalid")):
            pk = [r[1] for r in con.execute(f"PRAGMA table_info({table})") if r[5]]
            assert [p.lower() for p in pk] == [key]
        assert con.execute("PRAGMA foreign_key_check").fetchall() == []
        fks = {(t, r[2]) for t in tables[:3] for r in con.execute(f"PRAGMA foreign_key_list({t})")}
        assert fks == {("Stacks", "Experiments"), ("Experiments", "Sites"), ("Sites", "Animals")}
        # dates are ISO text; NULL stands for empty text and NaN
        assert con.execute("SELECT stackdate FROM Stacks ORDER BY stackid").fetchall()[2] == ("2020-02-02 13:14:15",)
        assert con.execute("SELECT comment, Paradigm FROM Stacks WHERE stackid = 11").fetchone() == (None, "fb")
        assert con.execute("SELECT RawDataStatus FROM Experiments WHERE expid = 12").fetchone() == (None,)
        info = dict(con.execute("SELECT item, value FROM calliopy_info"))
        assert info["source"] == "" and info["rows_Stacks"] == "6" and "Stacks.StackTime" in info["absent_columns"]
    finally:
        con.close()


def test_other_queries_run_on_the_file(tmp_path):
    db = exp_log_to_sqlite(_exp_log(extended=True), tmp_path / "explog.sqlite")
    con = connect_exp_log_sqlite(db)
    try:
        assert sorted(get_exp_log_pis(con)) == ["usera", "userb"]
        projects = get_exp_log_projects(con).exp_log_projects
        assert list(projects["projectid"]) == ["PRA", "PRB"]
        assert list(projects["pis"]) == ["usera, userb", "usera"]
        assert list(get_exp_log_projects(con, uname="userb").exp_log_projects) == ["PRA"]
        mice = get_mice_exp_log(con)
        assert list(mice["animalid"]) == ["AA_1", "BB_2"]
        assert list(mice["dob"]) == ["01.01.2019", "05.05.2019"]
        assert list(get_mice_exp_log(con, uname="usera")["animalid"]) == ["AA_1"]
        assert len(get_exp_log_metadata_files(con)) == 7
        res = expid2adata_path(20, tmp_path, connection=con)
        assert (res.user_id, res.mouse_id, res.full_path.name) == ("usera", "AA_1", "Adata-S1-T20.h5")
        assert expid2raw_data_status(10, connection=con) == 2
    finally:
        con.close()


def test_datetime_values_and_python_dates(tmp_path):
    el = _exp_log()
    el["stackdate"] = _obj([dt.datetime(2020, 2, 1), dt.date(2020, 2, 1), dt.datetime(2020, 2, 2, 13, 14, 15),
                            "2021-03-03", "2021-03-03 00:00:00", "31.12.2021"])
    db = exp_log_to_sqlite(el, tmp_path / "explog.sqlite")
    con = connect_exp_log_sqlite(db)
    try:
        assert list(get_exp_log(connection=con)["stackdate"]) == list(_exp_log()["stackdate"])
    finally:
        con.close()
    con = connect_exp_log_sqlite(db, matlab_dates=False)
    try:
        rows = con.execute("SELECT stackdate FROM Stacks ORDER BY stackid").fetchall()
        assert rows[2] == (dt.datetime(2020, 2, 2, 13, 14, 15),)
    finally:
        con.close()


def test_read_only_and_writable(tmp_path):
    db = exp_log_to_sqlite(_exp_log(), tmp_path / "explog.sqlite")
    con = connect_exp_log_sqlite(db)
    with pytest.raises(sqlite3.OperationalError):
        con.execute("UPDATE Experiments SET expgroupcode = '9' WHERE expid = 10")
    con.close()
    con = connect_exp_log_sqlite(db, read_only=False)
    con.execute("UPDATE Experiments SET expgroupcode = '9' WHERE expid = 10")
    con.commit()
    assert list(get_exp_log(connection=con)["expgroupcode"][:3]) == ["9", "9", ""]
    con.close()
    with pytest.raises(FileNotFoundError):
        connect_exp_log_sqlite(tmp_path / "missing.sqlite")


def test_not_a_join_raises(tmp_path):
    el = _exp_log()
    el["project"] = _obj(["PRA", "PRB", "PRA", "PRB", "PRB", "PRA"])  # site 10 in two projects
    with pytest.raises(ValueError, match="project"):
        exp_log_to_sqlite(el, tmp_path / "explog.sqlite")
    el = _exp_log()
    del el["siteid"]
    with pytest.raises(ValueError, match="key"):
        exp_log_to_sqlite(el, tmp_path / "explog2.sqlite")


def test_overwrite(tmp_path):
    db = exp_log_to_sqlite(_exp_log(), tmp_path / "explog.sqlite")
    with pytest.raises(FileExistsError):
        exp_log_to_sqlite(_exp_log(), db)
    exp_log_to_sqlite(_exp_log(), db, overwrite=True)


def test_given_tables(tmp_path):
    tables = {
        "pis": {"pi": ["usera", "userb", "userc"], "active": [1, 0, 1]},
        "Projects": {"ProjectID": ["PRA", "PRB"], "Name": ["project a", "project b"], "PIs": ["usera", "usera"],
                     "Description": ["", "text"], "StartDate": ["01.01.2020", "01.06.2020"], "Status": ["", "done"]},
        "MetaDataFiles": {"MetaDataName": ["PRA1_meta"], "ProjectID": ["PRA"], "Description": ["d"],
                          "RecordingLocation": ["V1"], "StimulationLocation": [""], "Paradigm": ["fb"], "Marker": ["x"]},
        "Animals": {"AnimalID": ["AA_1", "BB_2", "CC_3"], "Gender": ["f", "m", "f"], "PI": ["usera", "userb", "usera"],
                    "DoD": ["", "01.01.2022", ""]},
    }
    db = exp_log_to_sqlite(_exp_log(), tmp_path / "explog.sqlite", tables=tables)
    con = connect_exp_log_sqlite(db)
    try:
        assert sorted(get_exp_log_pis(con)) == ["usera", "userc"]
        assert list(get_exp_log_projects(con).exp_log_projects["startdate"]) == ["01.01.2020", "01.06.2020"]
        assert list(get_exp_log_metadata_files(con)["metadataname"]) == ["PRA1_meta"]
        mice = get_mice_exp_log(con)
        assert list(mice["animalid"]) == ["AA_1", "BB_2", "CC_3"] and list(mice["strain"]) == ["wt", "tg", ""]
        assert list(get_mice_exp_log(con, uname="usera")["animalid"]) == ["AA_1", "CC_3"]
        _same(as_exp_log(_exp_log()), get_exp_log(connection=con))
    finally:
        con.close()
    bad = {"Animals": {"AnimalID": ["AA_1", "BB_2"], "PI": ["userb", "userb"]}}
    with pytest.raises(ValueError, match="disagrees"):
        exp_log_to_sqlite(_exp_log(), tmp_path / "e2.sqlite", tables=bad)
    with pytest.raises(ValueError, match="missing"):
        exp_log_to_sqlite(_exp_log(), tmp_path / "e3.sqlite", tables={"Animals": {"AnimalID": ["AA_1"]}})
    with pytest.raises(ValueError, match="unknown table"):
        exp_log_to_sqlite(_exp_log(), tmp_path / "e4.sqlite", tables={"Nope": {"a": [1]}})
    with pytest.raises(ValueError, match="unknown column"):
        exp_log_to_sqlite(_exp_log(), tmp_path / "e5.sqlite", tables={"PIs": {"PI": ["u"], "nope": [1]}})


def _matlab_cells(el):
    """The struct as MATLAB saves it: every column an (n, 1) cell array."""
    out = {}
    for k, v in el.items():
        cell = np.empty((len(v), 1), dtype=object)
        for i, x in enumerate(v):
            cell[i, 0] = np.zeros((0, 0)) if isinstance(x, str) and x == "" else x
        out[k] = cell
    return out


@pytest.mark.parametrize("name", ["ExpLog", "EL"])
def test_load_exp_log_file_v7(tmp_path, name):
    path = tmp_path / "explog_v7.mat"
    savemat(path, {name: _matlab_cells(_exp_log())})
    _same(as_exp_log(_exp_log()), load_exp_log_file(path))
    _same(as_exp_log(_exp_log()), get_exp_log(explog_file=path))
    with pytest.raises(LookupError):
        load_exp_log_file(path, variable="nope")


def test_load_exp_log_file_v73(tmp_path):
    path = tmp_path / "explog_v73.mat"
    save_mat(path, {"ExpLog": _exp_log()})
    _same(as_exp_log(_exp_log()), load_exp_log_file(path))


def test_command_line(tmp_path):
    path = tmp_path / "explog_v7.mat"
    savemat(path, {"EL": _matlab_cells(_exp_log())})
    db = tmp_path / "out.sqlite"
    assert _main([str(path), str(db)]) == 0
    con = connect_exp_log_sqlite(db)
    try:
        assert len(get_exp_log(connection=con)["stackid"]) == 6
        assert con.execute("SELECT value FROM calliopy_info WHERE item = 'source'").fetchone() == ("explog_v7.mat",)
    finally:
        con.close()
    with pytest.raises(FileExistsError):
        _main([str(path), str(db)])
    assert _main([str(path), str(db), "--overwrite"]) == 0


def test_databases_and_files_with_the_old_name_of_the_code(tmp_path):
    """``analysiscode`` is what the column was called before; it is read as ``expgroupcode``, in the same place."""
    db = exp_log_to_sqlite(_exp_log(), tmp_path / "explog.sqlite")
    con = connect_exp_log_sqlite(db, read_only=False)
    new = get_exp_log(connection=con)
    con.execute("ALTER TABLE Experiments RENAME COLUMN expgroupcode TO analysiscode")
    con.commit()
    _same(get_exp_log(connection=con), new)
    con.execute("ALTER TABLE Experiments RENAME COLUMN analysiscode TO something")
    with pytest.raises(sqlite3.OperationalError, match="expgroupcode"):
        get_exp_log(connection=con)
    con.close()
    old = {("analysiscode" if k == "expgroupcode" else k): v for k, v in _exp_log().items()}
    _same(as_exp_log(old), as_exp_log(_exp_log()))
    both = as_exp_log({**_exp_log(), "analysiscode": old["analysiscode"]})
    assert "analysiscode" not in both and list(both["expgroupcode"]) == ["1", "1", "", "2", "2", ""]
    save_mat(tmp_path / "ExpLog.mat", {"ExpLog": MatStruct(old)})
    assert list(load_exp_log_file(tmp_path / "ExpLog.mat")["expgroupcode"]) == ["1", "1", "", "2", "2", ""]
    for name in ("analysiscode", "acode", "expgroupcode"):
        assert qexp(name, "2", "stackid", exp_log=old).exp_log_matched.tolist() == [20, 21]
