"""Shared test fixtures.

Tests against real lab files and MATLAB outputs need a test-data folder, set with
the environment variable CALLIOPY_TESTDATA (kept outside this public repository):

    CALLIOPY_TESTDATA/
        samples/     one small file per format (.ini, .lvd, .bin, ...)
        reference/   outputs of tests/matlab/make_reference.m at calliope r2003

Without it, those tests are skipped; tests on synthetic files always run.

Tests of the processing pipeline on recorded experiments (raw data in, adata out, compared
with the adata files MATLAB wrote) need three more variables, see the ``pipeline`` fixture:

    CALLIOPY_RAW_DATA_DIR    raw data root, <user>/<animal>/S1-T<stack>...
    CALLIOPY_EXPLOG          ExpLog SQLite file (calliopy.explog.exp_log_to_sqlite) or MAT-file
    CALLIOPY_ADATA_REF_DIR   adata root written by MATLAB (calliope r2003), <user>/<animal>/Adata-...

Set CALLIOPY_PIPELINE_FULL=1 to run them on whole recordings instead of the first frames.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("MPLBACKEND", "Agg")  # pyplot would start Qt, which needs a screen

@pytest.fixture(autouse=True)
def _protection_of_one_test():
    """What a test protects (each Site does) ends with it. There is no such way in calliopy itself."""
    from calliopy import protect

    raw, existing, locks = protect._raw[:], protect._existing[:], protect._locks.copy()
    yield
    protect._raw[:], protect._existing[:] = raw, existing
    protect._locks.clear()
    protect._locks.update(locks)


@pytest.fixture(scope="session")
def testdata() -> Path:
    root = os.environ.get("CALLIOPY_TESTDATA")
    if not root or not Path(root).is_dir():
        pytest.skip("CALLIOPY_TESTDATA is not set")
    return Path(root)


@pytest.fixture(scope="session")
def sample_file(testdata):
    """sample_file(".lvd") -> first sample file with that extension, or skip."""

    def find(ext: str) -> Path:
        hits = sorted((testdata / "samples").glob(f"*{ext}"))
        if not hits:
            pytest.skip(f"no {ext} sample in {testdata / 'samples'}")
        return hits[0]

    return find


@pytest.fixture(scope="session")
def matlab_ref(testdata):
    """matlab_ref("load_lvd") -> the MATLAB r2003 output saved by make_reference.m, or skip."""
    from calliopy.io import load_mat

    def get(name: str):
        path = testdata / "reference" / f"ref_{name}.mat"
        if not path.is_file():
            pytest.skip(f"no MATLAB reference {path.name}")
        return load_mat(path)

    return get


class PipelineData:
    """Locations of the pipeline test data; ``site(adata_dir)`` gives a Site writing there."""

    def __init__(self, raw_data_dir: Path, explog: Path, adata_ref_dir: Path, full: bool):
        from calliopy.app import Site

        self.raw_data_dir = raw_data_dir
        self.explog = explog
        self.adata_ref_dir = adata_ref_dir
        self.full = full
        self.ref = Site(raw_data_dir, adata_ref_dir, explog)
        """Site whose adata folder is the MATLAB reference (read only)."""

    def site(self, adata_dir):
        """A Site with the same raw data and ExpLog that writes adata under ``adata_dir``."""
        from calliopy.app import Site

        return Site(self.raw_data_dir, adata_dir, self.explog, _exp_log=self.ref.exp_log())

    def need(self, exp_id: int, *suffixes: str, stack: int | None = None) -> None:
        """Skip the test unless the reference adata and the raw files ``S1-T<stack><suffix>`` exist."""
        if not self.ref.adata_path(exp_id).is_file():
            pytest.skip(f"no reference adata for experiment {exp_id}")
        stack_id = int(self.ref.stack_ids(exp_id)[0]) if stack is None else int(stack)
        folder = self.ref.adata_path(exp_id).parent.relative_to(self.adata_ref_dir)
        for suffix in suffixes:
            if not (self.raw_data_dir / folder / f"S1-T{stack_id}{suffix}").is_file():
                pytest.skip(f"no raw file S1-T{stack_id}{suffix}")


@pytest.fixture(scope="session")
def pipeline() -> PipelineData:
    """Raw data, ExpLog and MATLAB reference adata of the pipeline tests, or skip."""
    names = ("CALLIOPY_RAW_DATA_DIR", "CALLIOPY_EXPLOG", "CALLIOPY_ADATA_REF_DIR")
    values = [os.environ.get(n) for n in names]
    if not all(values):
        pytest.skip(f"{', '.join(names)} are not all set")
    raw, explog, ref = (Path(v) for v in values)
    if not (raw.is_dir() and explog.is_file() and ref.is_dir()):
        pytest.skip("the pipeline test data locations do not exist")
    return PipelineData(raw, explog, ref, os.environ.get("CALLIOPY_PIPELINE_FULL", "") == "1")
