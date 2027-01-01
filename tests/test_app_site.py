"""calliopy.app.Site and the batch dispatchers: synthetic tests."""

import numpy as np
import pytest
from unprotected import raw_data_open

import calliopy.app._dispatch as dispatch
from calliopy.app import ENV_ADATA_DIR, ENV_EXPLOG, ENV_RAW_DATA_DIR, Site
from calliopy.explog import exp_log_to_sqlite
from calliopy.io import save_mat


def _obj(values):
    out = np.empty(len(values), dtype=object)
    out[:] = values
    return out


def _exp_log():
    return {
        "stackid": np.array([10, 11, 20, 30, 40]),
        "expid": np.array([10, 10, 20, 30, 40]),
        "comment": _obj(["a", "b", "c", "d", "e"]),
        "stackdate": _obj(["01.02.2020"] * 5),
        "datadeleted": np.zeros(5, dtype=int),
        "paradigm": _obj([""] * 5),
        "siteid": np.array([10, 10, 20, 30, 40]),
        "expgroupcode": _obj(["1", "1", "", "", ""]),
        "rawdatastatus": np.array([1.0, 1.0, np.nan, np.nan, np.nan]),
        "animalid": _obj(["AA_1", "AA_1", "AA_1", "BB_2", "BB_2"]),
        "project": _obj(["PRA", "PRA", "PRB", "PRA", "PRA"]),
        "location": _obj(["V1"] * 5),
        "pi": _obj(["usera", "usera", "usera", "userb", "userb"]),
        "strain": _obj(["wt"] * 5),
    }


@pytest.fixture
def site(tmp_path):
    raw = tmp_path / "raw"
    for user, mouse, names in (
        ("usera", "AA_1", ["S1-T10_ch525.bin", "S1-T11_ch525.bin", "S1-T10.lvd", "S1-T11.lvd",
                           "S1-T20.wid", "S1-T20.wii", "S1-T20.lvd"]),
        ("userb", "BB_2", ["S1-T30_owl.avi", "S1-T40_ch610.bin"]),
    ):
        (raw / user / mouse).mkdir(parents=True)
        for n in names:
            (raw / user / mouse / n).write_bytes(b"")
    db = exp_log_to_sqlite(_exp_log(), tmp_path / "explog.sqlite")
    return Site(raw, tmp_path / "adata", db)


def test_site_lookups(site, tmp_path):
    assert site.stack_ids(10).tolist() == [10, 11] and site.stack_ids(10).dtype == np.int64
    assert site.project(20) == "PRB"
    assert site.file_types(10) == [".lvd", "525.bin"]
    assert site.file_types(20) == [".lvd", ".wid", ".wii"]
    assert site.file_types(30) == ["owl.avi"]
    info = site.exp_info(10)
    assert (info.userID, info.mouse_id, info.site_id) == ("usera", "AA_1", 10)
    assert [n[-16:] for n in info.fnames] == ["S1-T10_ch525.bin", "S1-T11_ch525.bin"]
    assert "wid_fnames" in site.exp_info(20) and "fnames" not in site.exp_info(20)
    assert site.adata_path(10) == tmp_path / "adata" / "usera" / "AA_1" / "Adata-S1-T10.h5"
    with pytest.raises(LookupError):
        site.stack_ids(99)
    with pytest.raises(LookupError):
        site.file_types(99)


def test_site_exp_log_is_read_once(site):
    first = site.exp_log()
    assert site.exp_log() is first
    assert site.exp_log(refresh=True) is not first
    con = site.connect()
    assert con.execute("SELECT COUNT(*) FROM Stacks").fetchone() == (5,)
    con.close()


def test_site_adata_exp_ids(site):
    assert site.adata_exp_ids().size == 0
    path = site.adata_path(20)
    path.parent.mkdir(parents=True)
    save_mat(path, {"x": np.zeros(1)})
    assert site.adata_exp_ids().tolist() == [20]
    here = (path.parent.parent.name, path.parent.name)
    assert site.adata_exp_ids([here, ("nobody", "nothing")]).tolist() == [20] and site.adata_exp_ids([]).size == 0


class Codes:
    """An ExpLogClient that also has the exp group codes. ``said``: their channels; None: it does not keep channels."""

    def __init__(self, said):
        self.said, self.reads = said, 0

    def exp_group_codes(self, project):
        self.reads += 1
        keep = {} if self.said is None else {"channels": self.said}
        return [{"code": "1", "description": "x", "defined": 1, "experiments": 1, **keep}]


BOTH = [{"channel": "ch610", "type": "activity"}, {"channel": "ch525", "type": "structural"}]


def test_channels_come_from_the_file_names(site):
    assert site.recorded_channels(10) == ["ch525"] and site.recorded_channels(20) == site.recorded_channels(30) == []
    assert site.channels(40) == (("ch610", "activity"),) and site.channels(20) == ()
    assert site.exp_info(40).fnames[0].endswith("S1-T40_ch610.bin")
    site.connection = Codes(BOTH)
    assert not site.unknown_channels(10) and site.connection.reads == 0  # one channel: nothing to ask, nothing to read


def test_recorded_channels():
    from calliopy.app._channels import recorded

    assert recorded(["_ch610.bin", "_ch525.bin", "_ch405.wid", ".lvd", "_ch700-aligned.bin", "_ch800.bin-DELETE"]) == ["ch525", "ch405", "ch610"]
    assert recorded(["_ch525.ini", "_ch610.ini", "_ch610.bin"]) == ["ch610"]
    assert recorded(["_ch525.ini", "_ch610.ini", ".wii"]) == ["ch525", "ch610"]  # the images are deleted
    assert recorded(["_min.avi"]) == ["min"] and recorded([".wid", "_owl.avi"]) == []


def test_two_channels_need_a_code_that_says_what_they_are(site):
    with raw_data_open():
        for stack in (10, 11):
            (site.raw_data_folder(10) / f"S1-T{stack}_ch610.bin").write_bytes(b"")
    plain = [("ch525", ""), ("ch610", "")]
    assert list(site.channels(10)) == plain and not site.unknown_channels(10)  # an ExpLog without codes cannot say it
    site.exp_log()
    site.connection = Codes(None)
    site.forget_codes()
    assert list(site.channels(10)) == plain and not site.unknown_channels(10)
    for said in ([], None, BOTH[:1]):
        site.connection.said = said or []
        site.forget_codes()
        assert site.unknown_channels(10) == ["ch525", "ch610"]
        with pytest.raises(LookupError, match="ch525 and ch610 were recorded in exp 10"):
            dispatch.register_exp(site, 10)
    site.connection.said = BOTH
    site.forget_codes()
    assert site.channels(10) == (("ch610", "activity"), ("ch525", "structural")) and not site.unknown_channels(10)
    info = site.exp_info(10)
    assert info.fnames[0].endswith("S1-T10_ch610.bin") and info.sec_fnames[1].endswith("S1-T11_ch525.bin")
    assert site.connection.reads == 5
    site.check_channels(10)
    path = site.adata_path(10)
    path.parent.mkdir(parents=True)
    save_mat(path, {"fnames": _obj(["data\\S1-T10_ch525.bin", "data\\S1-T11_ch525.bin"]).reshape(1, -1)})
    with pytest.raises(ValueError, match="registered with ch525 as the primary channel, but its exp group code says ch610"):
        dispatch.calc_act(site, 10)


def test_site_mat_explog_and_connection(tmp_path, site):
    from scipy.io import savemat

    el = _exp_log()
    cells = {}
    for k, v in el.items():
        c = np.empty((len(v), 1), dtype=object)
        for i, x in enumerate(v):
            c[i, 0] = np.zeros((0, 0)) if isinstance(x, str) and x == "" else x
        cells[k] = c
    savemat(tmp_path / "ExpLog.mat", {"ExpLog": cells})
    mat_site = Site(site.raw_data_dir, site.adata_dir, tmp_path / "ExpLog.mat")
    assert mat_site.stack_ids(10).tolist() == [10, 11]
    with pytest.raises(LookupError):
        mat_site.connect()
    con = site.connect()
    try:
        con_site = Site(site.raw_data_dir, site.adata_dir, connection=con)
        assert con_site.file_types(30) == ["owl.avi"]
    finally:
        con.close()
    with pytest.raises(LookupError):
        Site(site.raw_data_dir, site.adata_dir).exp_log()


def test_site_from_env(tmp_path):
    env = {ENV_RAW_DATA_DIR: str(tmp_path / "r"), ENV_ADATA_DIR: str(tmp_path / "a"), ENV_EXPLOG: str(tmp_path / "e.sqlite")}
    s = Site.from_env(env)
    assert (s.raw_data_dir, s.adata_dir, s.explog) == (tmp_path / "r", tmp_path / "a", tmp_path / "e.sqlite")
    assert Site.from_env(env, adata_dir=tmp_path / "other").adata_dir == tmp_path / "other"
    with pytest.raises(LookupError, match=ENV_EXPLOG):
        Site.from_env({ENV_RAW_DATA_DIR: "r", ENV_ADATA_DIR: "a"})
    assert Site.from_env({}, raw_data_dir="r", adata_dir="a", explog="e.mat").explog.name == "e.mat"


@pytest.fixture
def calls(monkeypatch, site):
    """Replace the ExpID-level functions with recorders."""
    import sys
    import types

    seen = []

    def recorder(name):
        def run(s, exp_id, **kwargs):
            seen.append((name, exp_id, kwargs))
            if exp_id == 20 and name == "register_wid":
                raise RuntimeError("boom")
            return s.adata_path(exp_id)

        return run

    for module, names in (
        ("_twophoton", ["register_bin", "calc_act"]),
        ("_widefield", ["register_wid", "calc_widefield_act"]),
        ("_behavior", ["preprocess_owl"]),
    ):
        fake = types.ModuleType(f"calliopy.app.{module}")
        for n in names:
            setattr(fake, f"{n}_exp", recorder(n))
        fake._tpi_check = fake._wid_check = lambda s, exp_id, **_: (s.adata_path(exp_id), exp_id == 10)
        monkeypatch.setitem(sys.modules, f"calliopy.app.{module}", fake)
    return seen


def test_register_exp_dispatch(site, calls):
    res = dispatch.register_exp(site, [10, 30, 40], reg_on_ch=2, missing="skip")
    assert [(r.exp_id, r.steps) for r in res] == [(10, ("register_bin",)), (30, ("preprocess_owl",)),
                                                  (40, ("register_bin",))]
    assert calls[0] == ("register_bin", 10, {"reg_on_ch": 2, "missing": "skip"})
    assert res[0].adata_path == site.adata_path(10) and res[0].error is None
    with pytest.raises(RuntimeError):
        dispatch.register_exp(site, 20)
    res = dispatch.register_exp(site, [20, 10], stop_on_error=False)
    assert isinstance(res[0].error, RuntimeError) and res[0].steps == () and res[1].steps == ("register_bin",)


def test_calc_act_and_adata_check_dispatch(site, calls):
    res = dispatch.calc_act(site, [10, 20])
    assert [r.steps for r in res] == [("calc_act",), ("calc_widefield_act",)]
    assert calls[0] == ("calc_act", 10, {"calc_on_ch": 1, "missing": "error", "override": False})
    res = dispatch.adata_check(site, [10, 20, 30])
    assert [r.steps for r in res] == [("tpi_adata_check",), ("wid_adata_check",), ()]
    assert [r.passed for r in res] == [True, False, None]


@pytest.fixture
def raw_folder(site):
    with raw_data_open():
        yield site.raw_data_folder(10)


def test_missing_raw_files_are_named(site, raw_folder):
    folder = raw_folder
    assert site.missing_files(10) == site.missing_files(20) == site.missing_files(30) == site.missing_files(40) == []
    (folder / "S1-T10_ch610.bin").write_bytes(b"")
    assert site.missing_files(10) == ["S1-T11_ch610.bin"]
    (folder / "S1-T10_ch525.bin").unlink()  # of the first stack
    (folder / "S1-T11.lvd").rename(folder / "S1-T11.lvd-DELETE")
    assert site.missing_files(10) == ["S1-T10_ch525.bin", "S1-T11.lvd", "S1-T11_ch610.bin"]
    for f in folder.glob("S1-T11*"):
        f.unlink()
    assert site.missing_files(10) == ["S1-T11.lvd", "S1-T11_ch610.bin"]
    for f in folder.glob("S1-T10*"):
        f.unlink()
    assert site.missing_files(10) == ["S1-T10 (all files)", "S1-T11 (all files)"]
    with pytest.raises(FileNotFoundError, match="S1-T10 .all files., S1-T11"):
        site.check_raw_files(10)


def test_a_first_stack_without_images_is_an_error(site, raw_folder):
    (raw_folder / "S1-T10_ch525.bin").unlink()
    with pytest.raises(FileNotFoundError, match="S1-T10_ch525.bin"):
        dispatch.register_exp(site, 10)
    assert dispatch.register_exp(site, 10, missing="skip")[0].steps == ()
    path = site.adata_path(10)
    path.parent.mkdir(parents=True)
    save_mat(path, {"x": np.zeros(1)})
    with pytest.raises(FileNotFoundError, match="S1-T10_ch525.bin"):
        dispatch.adata_check(site, 10)
    assert dispatch.register_exp(site, 10)[0].error is None  # registered already: the raw files are not needed


def test_what_is_widefield_without_images_of_the_first_stack(site, calls, raw_folder):
    for name in ("S1-T20.wid", "S1-T20.wii"):
        (raw_folder / name).unlink()
    path = site.adata_path(20)
    path.parent.mkdir(parents=True)
    save_mat(path, {"first_frame": np.zeros(1)})
    assert dispatch.calc_act(site, 20)[0].steps == ("calc_widefield_act",)
