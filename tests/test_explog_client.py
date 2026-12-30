"""The ExpLog read through an ExpLogClient gives what a database connection gives."""

import numpy as np
import pytest
from explog_client import FakeClient
from test_app_session import _exp_log

from calliopy.app import Site
from calliopy.explog import (
    clear_exp_log_cache,
    connect_exp_log_sqlite,
    exp_log_to_sqlite,
    expid2adata_path,
    expid2raw_data_status,
    get_exp_log,
    get_exp_log_metadata_files,
    get_exp_log_part,
    get_exp_log_pis,
    get_exp_log_projects,
    get_mice_exp_log,
    qexp,
    read_info_from_exp_log,
    undocumented_metafiles,
)
from calliopy.explog._client import client_table
from calliopy.roiquest import RoiQuestSession


@pytest.fixture(autouse=True)
def _fresh_cache():
    clear_exp_log_cache()
    yield
    clear_exp_log_cache()


@pytest.fixture
def con(tmp_path):
    con = connect_exp_log_sqlite(exp_log_to_sqlite(_exp_log(), tmp_path / "e.sqlite"))
    yield con
    con.close()


@pytest.fixture
def client():
    return FakeClient(_exp_log())


def same(a, b):
    assert list(a) == list(b)
    for k in a:
        assert a[k].dtype == b[k].dtype, k
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


def test_whole_table_equals_the_database(con):
    client = FakeClient(_exp_log(), allow_all=True)
    db = get_exp_log(connection=con)
    api = get_exp_log(connection=client)
    same(db, api)
    assert api.stackdate[0] == "01.02.2020"  # as MATLAB receives it, not ISO
    assert get_exp_log(suppress_warning=True) is api  # cached like a database read


SELECTIONS = [{"exp_id": 30}, {"site_id": 10}, {"site_of": 32}, {"animal": "AA_1"}, {"project": "PRA"},
              {"pi": "usera"}, {"project": "PRB", "pi": "usera"}, {"exp_id": 999}, {"site_of": 999}]


@pytest.mark.parametrize("sel", SELECTIONS, ids=str)
def test_parts_equal_the_database(con, client, sel):
    same(get_exp_log_part(con, **sel), get_exp_log_part(client, **sel))


def test_part_is_the_selection_and_is_not_cached(client):
    assert get_exp_log_part(client, exp_id=30).stackid.tolist() == [30, 31]
    assert np.unique(get_exp_log_part(client, site_of=32).expid).tolist() == [10, 30, 32]
    with pytest.raises(LookupError):
        get_exp_log()


def test_part_without_any_status_stays_numeric(client):
    status = get_exp_log_part(client, exp_id=30).rawdatastatus
    assert status.dtype == np.float64 and np.isnan(status).all()
    empty = get_exp_log_part(client, exp_id=999)
    assert empty.expid.dtype == np.int64 and empty.expid.size == 0 and "strain" in empty


def test_part_extended_has_the_registration_code(client):
    el = get_exp_log_part(client, exp_id=30, extended=True)
    assert el.registrationid.tolist() == ["R200101A"] * 2
    assert el.dob.tolist() == ["01.01.2020"] * 2 and el.dod.tolist() == ["", ""]


def test_part_needs_a_selection(client):
    with pytest.raises(ValueError):
        get_exp_log_part(client)
    with pytest.raises(ValueError):
        get_exp_log_part(client, project="")
    with pytest.raises(ValueError):
        get_exp_log_part(client, site_of=32, site_id=20)


def test_part_text_is_quoted(con):
    assert get_exp_log_part(con, project="x' OR '1'='1").stackid.size == 0


def test_lookups(con, client, tmp_path):
    assert expid2adata_path(20, tmp_path, connection=client) == expid2adata_path(20, tmp_path, connection=con)
    assert expid2raw_data_status(20, connection=client) == 1
    assert expid2raw_data_status(999, connection=client) is None
    with pytest.raises(LookupError):
        expid2adata_path(999, tmp_path, connection=client)
    info = read_info_from_exp_log(32, exp_log=get_exp_log_part(client, site_of=32)).exp_id_info
    assert info.expIDs_in_siteID.tolist() == [10, 30, 32]
    assert qexp("pi", "usera", "expid", exp_log=get_exp_log_part(client, project="PRB")).exp_log_matched.tolist() == [70]


def test_other_tables(client):
    assert get_exp_log_pis(client).tolist() == ["usera", "userb", "userc"]
    assert get_exp_log_projects(client, uname="usera").exp_log_projects.tolist() == ["PRA", "PRB"]
    assert get_exp_log_projects(client).exp_log_projects.startdate[0] == "01.01.2020"
    assert get_mice_exp_log(client, uname="usera").animalid.tolist() == ["AA_1", "AA_10"]
    assert get_exp_log_metadata_files(client).metadataname.size == 0
    row = {"metadataname": "PRA_1_meta.mat", "projectid": "PRA", "description": "d", "recordinglocation": "V1",
           "stimulationlocation": None, "paradigm": "", "marker": None}
    client.metadata_files = lambda: [row, {**row, "metadataname": "PRC_1_meta.mat", "projectid": "PRC"}]
    assert get_exp_log_metadata_files(client, uname="usera").metadataname.tolist() == ["PRA_1_meta.mat"]


def test_undocumented_metafiles():
    stored = ["A1_1_meta.mat", "A1V1_1_meta.mat", "A1V1_2_meta.mat", "other.mat", "pm_info"]
    assert undocumented_metafiles(stored, ["A1V1_2_meta.mat", "gone.mat"], ["A1", "A1V1", "", "B"]) == {
        "A1V1_1_meta.mat": "A1V1", "A1_1_meta.mat": "A1"}


def test_a_missing_column_is_an_error():
    with pytest.raises(LookupError, match="siteid"):
        client_table([{"stackid": 1}], ("stackid", "siteid"))


def test_site_asks_once_per_site(client, tmp_path):
    site = Site(tmp_path, tmp_path, connection=client)
    assert site.stack_ids(30).tolist() == [30, 31]
    assert site.project(10) == "PRA" and site.adata_path(32).name == "Adata-S1-T32.mat"
    assert client.calls == [{"exp": 30}, {"site": 10}]
    assert np.unique(site.exp_log_of_project("PRA", contains=True).project).tolist() == ["PRA", "PRAX"]
    n = len(client.calls)
    assert site.project(80) == "PRAX" and len(client.calls) == n  # found in the project's rows
    assert site.exp_log_of_project("").stackid.size == 0
    with pytest.raises(LookupError):
        site.stack_ids(999)

def test_exp_log_given_as_a_function(tmp_path):
    """RoiQuest looks ExpIDs up through ``Site.exp_log_of``, one site at a time."""
    client = FakeClient(_exp_log())
    site = Site(tmp_path, tmp_path, connection=client)
    s = RoiQuestSession(exp_log=site.exp_log_of, adata_dir=tmp_path)
    s.curr_exp_id = 32
    assert s.prefs_default_name() == "usera_PRA.json"
    assert client.calls == [{"exp": 32}, {"site": 10}]
