"""Time and memory of a registration in the log."""

import logging
import re
import time

import numpy as np

from calliopy import __version__
from calliopy.app import _dispatch
from calliopy.app._usage import Usage, memory_in_use


def test_memory_that_was_given_back_is_still_reported():
    before = memory_in_use()
    assert before and 1e6 < before < 1e11
    with Usage() as used:
        block = np.ones(40_000_000)  # 320 MB
        time.sleep(0.6)
        del block
    assert used.peak - used.before > 250e6
    assert re.fullmatch(r"\d+ s, at most \d+\.\d GB of memory \(\d+\.\d GB before it began\)", str(used))


def test_mapped_files_do_not_count(tmp_path):
    path = tmp_path / "raw.bin"
    np.ones(20_000_000).tofile(path)  # 160 MB
    before = memory_in_use()
    mapped = np.memmap(path, dtype=np.float64, mode="r")
    assert mapped.sum() == mapped.size
    assert memory_in_use() - before < 80e6


def test_memory_unknown(monkeypatch):
    monkeypatch.setattr("calliopy.app._usage.memory_in_use", lambda: None)
    with Usage() as used:
        pass
    assert str(used) == "0 s"


def test_registration_writes_version_time_and_memory(tmp_path, monkeypatch, caplog):
    class Site:
        def adata_path(self, exp_id):
            return tmp_path / "Adata-S1-T40.mat"

        def file_types(self, exp_id):
            return ["525.bin"]

        def check_channels(self, exp_id):
            pass

    monkeypatch.setattr("calliopy.app._twophoton.register_bin_exp", lambda site, exp_id, **kw: site.adata_path(exp_id))
    with caplog.at_level(logging.INFO, logger="calliopy"):
        _dispatch.register_exp(Site(), 40)
    line = next(r.getMessage() for r in caplog.records if "took" in r.getMessage())
    assert line.startswith("exp 40: register_bin took 0 s, at most ") and line.endswith(f"; calliopy {__version__}")
