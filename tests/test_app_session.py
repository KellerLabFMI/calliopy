"""calliopy.app CalliopySession (kalliope.mlapp Data tab): synthetic tests.

The ExpID-level processing functions are replaced by recorders. A read-only check of the
selection chain on the recorded test site runs through the ``pipeline`` fixture.
"""

import datetime
from types import SimpleNamespace

import numpy as np
import pytest
from explog_client import FakeClient
from unprotected import raw_data_open

import calliopy.app as kpkg
import calliopy.data as cdata
from calliopy.app import Site
from calliopy.app._session import (
    BATCH_CHOICES,
    CHECK_REG_CHOICES,
    CalliopySession,
    _tform_matrix,
)
from calliopy.explog import exp_log_to_sqlite
from calliopy.io import MatStruct, save_mat, update_mat
from calliopy.protect import ProtectedError, check_write
from calliopy.widefield import warp_image

NAN = np.nan
# stackid, expid, siteid, acode, rawdatastatus, animal, project, pi, comment
ROWS = [
    (30, 30, 10, "1", NAN, "AA_1", "PRA", "usera", "c30"),
    (31, 30, 10, "1", NAN, "AA_1", "PRA", "usera", "c31"),
    (34, 10, 10, "", 2.0, "AA_1", "PRA", "usera", "c10"),  # ExpLog is sorted by stackid
    (20, 20, 20, "2", 1.0, "AA_1", "PRA", "usera", "c20"),
    (32, 32, 10, "", NAN, "AA_1", "PRA", "usera", "c32"),
    (40, 40, 40, "", 0.0, "AA_10", "PRA", "usera", "c40"),
    (50, 50, 50, "", NAN, "AA_10", "PRA", "usera", "c50"),
    (60, 60, 60, "", NAN, "BB_2", "PRB", "userb", "c60"),
    (61, 61, 60, "", NAN, "BB_2", "PRB", "userb", "c61"),
    (70, 70, 70, "3", NAN, "AA_1", "PRB", "usera", "c70"),
    (80, 80, 80, "", NAN, "CC_3", "PRAX", "userc", "c80"),
]


def _obj(values):
    out = np.empty(len(values), dtype=object)
    out[:] = values
    return out


def _exp_log():
    cols = list(zip(*ROWS))
    n = len(ROWS)
    return {
        "stackid": np.array(cols[0]), "expid": np.array(cols[1]), "siteid": np.array(cols[2]),
        "expgroupcode": _obj(cols[3]), "rawdatastatus": np.array(cols[4], dtype=float),
        "animalid": _obj(cols[5]), "project": _obj(cols[6]), "pi": _obj(cols[7]),
        "comment": _obj(cols[8]), "stackdate": _obj(["01.02.2020"] * n),
        "datadeleted": np.zeros(n, dtype=int), "paradigm": _obj([""] * n),
        "location": _obj(["V1"] * n), "strain": _obj(["wt"] * n),
    }


FF10 = np.arange(48, dtype=np.uint16).reshape(6, 8)
FF30 = (np.arange(48, dtype=np.uint16).reshape(6, 8) * 3)
A30 = np.array([[1.0, 0, 0], [0, 1, 0], [1, 2, 1]]).T  # translation x+1, y+2 (MATLAB tform.A)


@pytest.fixture(params=["sqlite", "client"])
def site(request, tmp_path):
    raw = tmp_path / "raw"
    for user, mouse, names in (
        ("usera", "AA_1", ["S1-T30_ch525.bin", "S1-T31_ch525.bin", "S1-T30.lvd", "S1-T20.wid",
                           "S1-T20.wii"]),
        ("usera", "AA_10", ["S1-T40_ch525.bin"]),
        ("userb", "BB_2", ["S1-T60.wid", "S1-T60.wii", "S1-T60.lvd"]),
    ):
        (raw / user / mouse).mkdir(parents=True, exist_ok=True)
        for n in names:
            (raw / user / mouse / n).write_bytes(b"")
    db = exp_log_to_sqlite(_exp_log(), tmp_path / "explog.sqlite")
    if request.param == "sqlite":
        s = Site(raw, tmp_path / "adata", db)
    else:  # refuses to hand out the whole table
        s = Site(raw, tmp_path / "adata", connection=FakeClient(_exp_log()))

    def adata(exp_id, **values):
        p = s.adata_path(exp_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        save_mat(p, values)

    adata(30, registration_parameters=MatStruct(status="FAILED"), first_frame=FF30, tform=A30,
          dx=np.arange(5.0)[:, None], dy=-np.arange(5.0)[:, None], template=np.random.default_rng(0).random((6, 8)))
    adata(10, registration_parameters=MatStruct(status="OK"), first_frame=FF10, tform=np.zeros((0, 0)))
    adata(50, x=np.zeros(1))
    a = np.arange(30, dtype=np.uint16).reshape(5, 6)
    adata(60, first_frame_ch525=a, first_frame_ch610=a + 100, tform_ch_map=np.eye(3))
    adata(61, first_frame_ch525=a + 1, first_frame_ch610=a + 2, tform_ch525=np.eye(3), tform_ch610=np.zeros((0, 0)))
    return s


def select(session, *exp_ids):
    ids = session.exp_ids.tolist()
    session.exp_ids_changed([ids.index(e) for e in exp_ids])


@pytest.fixture
def session(site):
    clock = lambda: datetime.datetime(2026, 12, 14, 9, 5)
    s = CalliopySession(site, clock=clock)
    s.startup()
    return s


# ---------------------------------------------------------------- selection chain
def test_startup_users(session):
    assert session.users == ["--select--", "usera", "userb", "userc"]
    assert session.exp_items == [] and session.user == "--select--"


def test_user_project_mice_chain(session):
    session.user_changed("usera")
    assert set(session.projects) == {"PRA", "PRB"}
    session.project_changed("PRA")
    assert session.mice == ["AA_1", "AA_10"] and session.mouse == "AA_10"  # unique (sorted), last selected
    assert session.exp_ids.tolist() == [40, 50]
    assert session.exp_items == [("40", "40", "", "c40"), ("50", "50", "", "c50")]
    assert session.exp_colours == ["red", "blue"]  # status 0 -> red; NaN + adata -> blue


def test_exp_ids_contains_like_matlab(session):
    session.user_changed("usera")
    session.project_changed("PRA")
    assert session.exp_selection == [0]  # exp 40 of mouse AA_10
    session.mice_changed("AA_1")
    # contains(): project PRA also matches PRAX (no AA_1 there), mouse AA_1 also matches AA_10
    assert session.exp_ids.tolist() == [20, 30, 32, 10, 40, 50]  # unique 'stable', ExpLog order
    assert session.site_ids_of_mouse.tolist() == [20, 10, 10, 10, 40, 50]
    assert session.exp_items[:4] == [("20", "20", "PRA-002", "c20"), ("30", "10", "PRA-001", "c30"), ("32", "10", "", "c32"),
                                     ("10", "10", "", "c10")]
    assert session.exp_colours == ["magenta", "blue", "black", "green", "red", "blue"]
    assert session.info_lines == ["09:05 14.12.26 - AA_1"]
    # the selected item text ('40 - 40 - * - c40') is still in the list: kept, as a MATLAB list box
    assert session.exp_selection == [4]
    select(session, 30)
    assert session.stack_items == ["30 - c30", "31 - c31"]
    assert session.site_id == 10 and session.exp_group.tolist() == [30, 32, 10]
    # '525.bin' was selected for exp 40 and is kept (a MATLAB list box keeps a value still present)
    assert session.file_types == [".lvd", "525.bin"] and session.file_selection == [1]


def test_first_item_selected_when_old_selection_is_gone(session):
    session.user_changed("usera")
    session.project_changed("PRB")
    assert session.mice == ["AA_1", "BB_2"] and session.mouse == "BB_2"
    session.mice_changed("AA_1")
    assert session.exp_ids.tolist() == [70] and session.exp_selection == [0]


def test_exact_match_option(site):
    s = CalliopySession(site, match="exact")
    s.startup()
    s.user_changed("usera")
    s.project_changed("PRA")
    s.mice_changed("AA_1")
    assert s.exp_ids.tolist() == [20, 30, 32, 10]
    assert s.batch_exp_ids(BATCH_CHOICES[2]).tolist() == [10, 20, 30, 32, 40, 50]


def test_exp_selection_and_files(session):
    session.user_changed("usera")
    session.project_changed("PRA")
    session.mice_changed("AA_1")
    session.exp_ids_changed([3, 0])
    assert session.exp_selection == [0, 3] and session.selected_exp_ids.tolist() == [20, 10]
    assert session.stack_items == ["20 - c20"] and session.file_types == [".wid", ".wii"]
    select(session, 10)
    assert session.stack_items == ["34 - c10"] and session.file_types == ["no data"]
    assert session.selected_file_types == []
    with pytest.raises(ValueError):
        session.exp_ids_changed([])
    session.reload_adata()  # the list is rebuilt; the selection is kept
    assert session.exp_selection == [3]


def test_selected_file_types_kept(session):
    session.user_changed("usera")
    session.project_changed("PRA")
    session.mice_changed("AA_1")
    select(session, 30)
    session.files_changed([1, 0, 7])
    assert session.selected_file_types == [".lvd", "525.bin"]
    session.files_changed([1])
    session.reload_adata()
    assert session.file_selection == [1]
    select(session, 10)
    assert session.file_selection == [0]


def test_images_stay_selected_from_widefield_to_two_photon(session, monkeypatch):
    session.user_changed("usera")
    session.project_changed("PRA")
    session.mice_changed("AA_1")
    kinds = {30: [".eye", ".lvd", "405.wid", "470.wid"], 10: [".eye", ".lvd", "525.bin", "610.bin"]}
    monkeypatch.setattr(type(session.site), "file_types", lambda self, exp: kinds[exp])
    select(session, 30)
    session.files_changed([1, 3])
    select(session, 10)
    chosen = session.selected_file_types
    assert ".lvd" in chosen and any(t.endswith(".bin") for t in chosen) and ".eye" not in chosen
    session.files_changed([1])  # only the aux file, on purpose
    select(session, 30)
    assert session.selected_file_types == [".lvd"]


def test_project_without_mice_clears_lists(session):
    session.user_changed("usera")
    session.project_changed("PRA")
    session.project_changed("NOPE")
    assert session.mice == [] and session.exp_items == [] and session.stack_items == []
    assert session.file_types == [] and session.exp_selection == []


def test_user_without_projects(session):
    session.user_changed("nobody")
    assert session.projects == ["none"] and session.mice == [] and session.exp_items == []


def test_project_kept_when_in_new_list(session):
    session.user_changed("usera")
    session.project_changed("PRB")
    session.user_changed("userb")
    assert session.project == "PRB"
    session.user_changed("userc")
    assert session.project == "PRAX"


def test_mat_explog_fallback(tmp_path, site):
    from scipy.io import savemat

    cells = {}
    for k, v in _exp_log().items():
        c = np.empty((len(v), 1), dtype=object)
        for i, x in enumerate(v):
            c[i, 0] = np.zeros((0, 0)) if isinstance(x, str) and x == "" else x
        cells[k] = c
    savemat(tmp_path / "ExpLog.mat", {"ExpLog": cells})
    s = CalliopySession(Site(site.raw_data_dir, site.adata_dir, tmp_path / "ExpLog.mat"))
    s.startup()
    assert s.users == ["--select--", "usera", "userb", "userc"]
    assert s.user_projects("usera") == ["PRA", "PRB"]
    s.user_changed("usera")
    s.project_changed("PRA")
    s.mice_changed("AA_1")
    assert s.exp_ids.tolist() == [30, 10, 20, 32, 40, 50]
    assert s.exp_items[1] == ("10", "10", "", "c10")


def test_alumni_lists_all(session):
    session.set_alumni(True)
    assert session.users[1:] == ["usera", "userb", "userc"]


def test_update_info_newest_first(session):
    session.update_info("one")
    session.update_info("two")
    assert session.info_lines == ["09:05 14.12.26 - two", "09:05 14.12.26 - one"]


def test_bad_options(site):
    with pytest.raises(ValueError):
        CalliopySession(site, missing="maybe")
    with pytest.raises(ValueError):
        CalliopySession(site, match="fuzzy")


# ---------------------------------------------------------------- batch ExpIDs
def test_batch_exp_ids(session):
    session.user_changed("usera")
    session.project_changed("PRA")
    session.mice_changed("AA_1")
    session.exp_ids_changed([session.exp_ids.tolist().index(e) for e in (50, 20)])
    assert session.batch_exp_ids("Only selected").tolist() == [20, 50]
    assert session.batch_exp_ids("Only this animal").tolist() == [10, 20, 30, 32, 40, 50]
    assert session.batch_exp_ids("All project experiments").tolist() == [10, 20, 30, 32, 40, 50, 80]
    with pytest.raises(ValueError):
        session.batch_exp_ids("Everything")


# ---------------------------------------------------------------- buttons (recorders)
class Recorder:
    def __init__(self, result=None, error=None):
        self.calls = []
        self.result = result
        self.error = error

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.error is not None:
            raise self.error
        return self.result if self.result is not None else []


def test_register_calc_check_dispatch(session, monkeypatch, site):
    reg, calc, chk = Recorder(["r"]), Recorder(["c"]), Recorder(["k"])
    monkeypatch.setattr(kpkg, "register_exp", reg, raising=False)
    monkeypatch.setattr(kpkg, "calc_act", calc, raising=False)
    monkeypatch.setattr(kpkg, "adata_check", chk, raising=False)
    session.missing = "skip"
    assert session.register_data(np.array([10, 20]), reg_on_ch=2) == ["r"]
    assert reg.calls == [((site, [10, 20]), {"reg_on_ch": 2, "missing": "skip", "stop_on_error": True})]
    session.stop_on_error = False
    assert session.calc_act([30]) == ["c"]
    assert calc.calls == [((site, [30]), {"calc_on_ch": 1, "missing": "skip", "stop_on_error": False})]
    assert session.check_adata([40]) == ["k"]
    assert chk.calls == [((site, [40]), {"stop_on_error": False})]


def test_adata_file_is_seen_after_an_error(session, monkeypatch, site):
    def failing(*a, **k):
        p = site.adata_path(20)
        save_mat(p, {"x": np.zeros(1)})
        raise RuntimeError("raw files of stack 21 are absent")

    monkeypatch.setattr(kpkg, "register_exp", failing, raising=False)
    with pytest.raises(RuntimeError, match="absent"):
        session.register_data([20])
    assert 20 in site.adata_exp_ids().tolist()
    session.after_batch()


def test_experiments_without_channels(session, site):
    assert session.without_channels([30]) == {}
    with raw_data_open():
        (site.raw_data_dir / "usera" / "AA_1" / "S1-T30_ch610.bin").write_bytes(b"")
        (site.raw_data_dir / "usera" / "AA_10" / "S1-T40_ch610.bin").write_bytes(b"")
    if site.connection is None:
        site.exp_log()
        site.connection = SimpleNamespace()
    site.connection.exp_group_codes = lambda project: []
    assert session.without_channels([20, 30, 40]) == {("PRA", "1"): [30], ("PRA", ""): [40]}
    assert session.without_channels([20, 30, 40], new=True) == {("PRA", ""): [40]}  # exp 30 is registered already


def test_files_to_view(session, site):
    session.user_changed("usera")
    session.project_changed("PRA")
    session.mice_changed("AA_1")
    select(session, 30)
    session.files_changed([0, 1])
    assert [p.name for p in session.files_to_view()] == ["S1-T30.lvd", "S1-T30_ch525.bin", "S1-T31_ch525.bin"]
    session.files_changed([1])
    with raw_data_open():
        (site.raw_data_dir / "usera" / "AA_1" / "S1-T300_ch525.bin").write_bytes(b"")  # another StackID
    assert [p.name for p in session.files_to_view()] == ["S1-T30_ch525.bin", "S1-T31_ch525.bin"]
    session.file_types = ["610.bin"]
    session.files_changed([0])
    with pytest.raises(ValueError, match="no files"):
        session.files_to_view()
    session.files_changed([])
    with pytest.raises(ValueError, match="select the file types"):
        session.files_to_view()


def test_data_load(session, monkeypatch, site):
    rec = Recorder(MatStruct(data=np.zeros(2)))
    monkeypatch.setattr(cdata, "load_exp", rec)
    session.user_changed("usera")
    session.project_changed("PRA")
    session.mice_changed("AA_1")
    select(session, 30)
    session.files_changed([0, 1])
    out = session.data_load()
    assert out is rec.result and session.loaded is out and session.loaded_exp_id == 30
    (args, kwargs), = rec.calls
    assert args[0] == 30 and args[1] == [".lvd", "525.bin"]
    assert kwargs["raw_data_dir"] == site.raw_data_dir and kwargs["adata_dir"] == site.adata_dir
    assert kwargs["main_channel"] == "ch525"
    assert session.info_lines[0].endswith("Loaded experiment 30")
    select(session, 10)  # 'no data'
    with pytest.raises(ValueError):
        session.data_load()


def test_list_failed_maps_by_exp_id(session):
    session.user_changed("usera")
    session.project_changed("PRA")
    session.mice_changed("AA_1")
    failed = session.list_failed()
    assert failed == {10: False, 20: False, 30: True, 32: False, 40: False, 50: False}
    # MATLAB writes the sorted results by position: it would mark line 3 (exp 32), not exp 30
    assert session.failed == {30} and session.exp_items[1] == ("30", "10", "PRA-001", "c30")
    session.mice_changed("AA_1")
    assert session.failed == set()


def test_reload_adata_recolours(session, site):
    session.user_changed("usera")
    session.project_changed("PRA")
    session.mice_changed("AA_1")
    assert session.exp_colours[2] == "black"
    save_mat(site.adata_path(32), {"x": np.zeros(1)})
    session.reload_adata()
    assert session.exp_colours[2] == "blue"


# ---------------------------------------------------------------- check reg / fix reg / roi
def test_check_registration_2p(session):
    figs = session.check_registration_2p([30, 20])  # 20 has no adata: skipped
    assert [e for e, _ in figs] == [30]
    fig = figs[0][1]
    assert type(fig).__name__ == "Figure" and len(fig.axes) >= 2
    assert fig._suptitle is None or "30" in fig._suptitle.get_text()


def test_is_widefield_and_check_reg_ids(session):
    session.user_changed("usera")
    session.project_changed("PRA")
    session.mice_changed("AA_1")
    assert not session.is_widefield(30)
    assert session.is_widefield(20)
    select(session, 30)
    assert session.check_reg_exp_ids(CHECK_REG_CHOICES[1]).tolist() == [10, 30]
    assert sorted(session.check_reg_exp_ids(CHECK_REG_CHOICES[0]).tolist()) == [10, 30, 32]
    with pytest.raises(ValueError):
        session.check_reg_exp_ids("Whole mouse")


def test_check_registration_widefield_single_channel(session):
    out = session.check_registration_widefield([30, 10, 32])
    assert out.exp_ids == (10, 30, 32) and out.channels == ("",) and out.ch_map is None
    stack = out.stacks[0]
    assert stack.shape == (6, 8, 3) and stack.dtype == np.uint16
    np.testing.assert_array_equal(stack[:, :, 0], FF10)
    np.testing.assert_array_equal(stack[:, :, 1], warp_image(FF30, A30, FF30.shape))
    assert not np.array_equal(stack[:, :, 1], FF30)
    np.testing.assert_array_equal(stack[:, :, 2], 0)  # no adata: black frame


def test_check_registration_widefield_errors(session, site):
    with pytest.raises(ValueError, match="same SiteID"):
        session.check_registration_widefield([10, 20])
    obj = np.empty((1, 1), dtype=object)
    obj[0, 0] = "opaque"
    save_mat(site.adata_path(32), {"first_frame": FF10, "tform": obj})
    with pytest.raises(ValueError, match="cannot decode"):
        session.check_registration_widefield([10, 32])


def test_check_registration_widefield_two_channels(session):
    out = session.check_registration_widefield([61])
    assert out.exp_ids == (60, 61) and out.channels == ("ch525", "ch610")
    a = np.arange(30, dtype=np.uint16).reshape(5, 6)
    np.testing.assert_array_equal(out.stacks[0][:, :, 1], a + 1)
    np.testing.assert_array_equal(out.stacks[1][:, :, 1], a + 2)  # empty tform: frame kept
    np.testing.assert_array_equal(out.ch_map[0], a)
    np.testing.assert_array_equal(out.ch_map[1], np.fliplr(a + 100))  # identity channel map


def test_tform_matrix():
    assert _tform_matrix(np.zeros((0, 0))) is None and _tform_matrix(None) is None
    np.testing.assert_array_equal(_tform_matrix({"T": A30.T}), A30)
    np.testing.assert_array_equal(_tform_matrix(MatStruct(A=A30)), A30)
    with pytest.raises(ValueError):
        _tform_matrix(np.zeros((2, 2)))


def test_fix_reg_manual_paths(session, site):
    session.user_changed("usera")
    session.project_changed("PRA")
    session.mice_changed("AA_1")
    select(session, 30, 10)
    assert session.fix_reg_manual_paths() == (30, site.adata_path(30), site.adata_path(10))
    session.user_changed("userb")
    session.project_changed("PRB")
    session.mice_changed("BB_2")
    select(session, 60)
    assert session.fix_reg_manual_paths() == (60, site.adata_path(60), None)  # 2ch origin


def test_roi_site_files(session, site):
    session.user_changed("usera")
    session.project_changed("PRA")
    session.mice_changed("AA_1")
    select(session, 30)
    assert session.roi_site_files() == []  # widefield
    images = np.random.default_rng(0).random((6, 8))
    for e in (10, 30):
        site.adata_path(e).unlink()  # that of exp 10 is locked
        save_mat(site.adata_path(e), {"template": images, "dx": np.zeros((3, 1)), "dy": np.zeros((3, 1))})
    files = session.roi_site_files()
    assert (30, site.adata_path(30)) in files and [e for e, _ in files] == sorted(e for e, _ in files)
    assert all(p.is_file() for _, p in files)
    select(session, 20)  # no adata
    with pytest.raises(FileNotFoundError):
        session.roi_site_files()


def test_roi_data_target(session, site):
    session.user_changed("usera")
    session.project_changed("PRA")
    session.mice_changed("AA_1")
    select(session, 30)
    e, path, orig = session.roi_data_target()
    assert e == 30 and path == site.adata_path(30)
    assert orig in (None, site.adata_path(10))
    select(session, 20)  # no adata
    with pytest.raises(FileNotFoundError):
        session.roi_data_target()


# ---------------------------------------------------------------- command line
def test_main_reports_missing_location(monkeypatch, capsys):
    from calliopy.__main__ import main

    for n in ("CALLIOPY_RAW_DATA_DIR", "CALLIOPY_ADATA_DIR", "CALLIOPY_EXPLOG"):
        monkeypatch.delenv(n, raising=False)
    with pytest.raises(SystemExit) as exc:
        main(["--raw-data-dir", "x"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "CALLIOPY_ADATA_DIR" in err and "CALLIOPY_EXPLOG" in err


def test_main_reports_absent_folder(monkeypatch, capsys, tmp_path):
    from calliopy.__main__ import main

    monkeypatch.setenv("CALLIOPY_ADATA_DIR", str(tmp_path))
    monkeypatch.setenv("CALLIOPY_EXPLOG", str(tmp_path / "e.sqlite"))
    with pytest.raises(SystemExit):
        main(["--raw-data-dir", str(tmp_path / "absent")])
    assert "raw data folder does not exist" in capsys.readouterr().err


# ---------------------------------------------------------------- recorded test site
def test_selection_chain_on_test_site(pipeline):
    """Read-only: the chain on the recorded site agrees with a direct reading of the ExpLog."""
    site = pipeline.ref
    s = CalliopySession(site)
    s.startup()
    assert len(s.users) > 1 and site.adata_exp_ids().size > 0
    el = site.exp_log()
    expid = np.asarray(el["expid"])
    e = int(site.adata_exp_ids()[0])
    row = int(np.flatnonzero(expid == e)[0])
    user, project, mouse = (str(np.asarray(el[k], dtype=object)[row]) for k in ("pi", "project", "animalid"))
    s.user_changed(user)
    assert project in s.projects
    s.project_changed(project)
    proj_rows = np.array([str(p) == project for p in np.asarray(el["project"], dtype=object)])
    assert len(s.mice) == len(set(np.asarray(el["animalid"], dtype=object)[proj_rows]))
    s.mice_changed(mouse)
    sel = np.array([project in str(p) for p in np.asarray(el["project"], dtype=object)]) & \
        np.array([mouse in str(a) for a in np.asarray(el["animalid"], dtype=object)])
    _, first = np.unique(expid[sel], return_index=True)
    assert s.exp_ids.tolist() == expid[sel][np.sort(first)].tolist()
    assert len(s.exp_items) == len(s.exp_colours) == s.exp_ids.size
    k = s.exp_ids.tolist().index(e)
    assert s.exp_colours[k] in ("blue", "green", "magenta", "red")
    s.exp_ids_changed([k])
    assert len(s.stack_items) == int(np.sum(expid == e)) and s.file_types
    failed = s.list_failed()
    assert set(failed) == set(np.unique(expid[sel]).tolist())


# ---------------------------------------------------------------- adata whose raw data is deleted
def test_adata_is_locked_from_status_2_on(site):
    old = site.adata_path(10)
    before = old.read_bytes()
    assert "raw data status 2 in ExpLog" in site.locked(10) and not any(map(site.locked, (20, 30, 40, 999)))
    for change in (lambda: update_mat(old, {"x": 1}), lambda: save_mat(old, {"x": 1}), lambda: check_write(old)):
        with pytest.raises(ProtectedError, match="the adata of exp 10 is locked"):
            change()
    assert old.read_bytes() == before and [p.name for p in old.parent.iterdir() if "T10" in p.name] == [old.name]
    update_mat(site.adata_path(30), {"x": 1})
    save_mat(old.with_name("Adata-S1-T20.mat"), {"x": 1})  # status 1
    old.unlink()
    save_mat(old, {"x": 1})  # a new file overwrites nothing


@pytest.mark.parametrize("status, locked", [(NAN, False), (0, False), (1, False), (2, True), (3, True)])
def test_which_status_locks(site, monkeypatch, status, locked):
    table = MatStruct(expid=np.array([5]), rawdatastatus=np.array([status]))
    monkeypatch.setattr(site, "exp_log_of", lambda exp_id: table)
    assert bool(site.locked(5)) == locked
