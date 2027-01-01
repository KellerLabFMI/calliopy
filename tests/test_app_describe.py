"""calliopy.app: the description that calliopy writes for a merged dataset. Everything here is made up."""

import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from calliopy.app._describe import dataset_facts, dataset_text, split_description
from calliopy.app._fields import ExperimentField
from calliopy.app._metafiles import contents
from calliopy.io import MatStruct

DAYS = {1: "saline", 2: "DOI", 3: "saline"}


def made_up(n_mice=3, days=DAYS, fields=True):
    """``n_mice`` mice with one experiment a day; the last mouse has one more, without a time point, and another code."""
    rows, values, sites = [], {}, []
    for m in range(n_mice):
        ids = [100 * (m + 1) + d for d in days]
        for d, e in zip(days, ids):
            values[e] = {"timepoint": d, "drug": days[d], **({"dose": "2.5 mg/kg"} if days[d] == "DOI" else {})}
        if m == n_mice - 1:
            ids.append(100 * (m + 1) + 99)
            values[ids[-1]] = {"drug": "nothing"}
        rows += [(e, f"AA_{m + 1}", 1000 + m, f"{1 + i:02}.03.2026", "V1", "Tlx3-Cre" if m else "") for i, e in enumerate(ids)]
        rd = [MatStruct(timepoint=values[e].get("timepoint", np.nan) if fields else i + 1.0, act=np.ones((5 + m, 20)), frame_rate_hz=50.0,
                        Running=np.arange(20.0)[None, :], Reward=np.full((1, 20), np.nan if m else 1.0)) for i, e in enumerate(ids)]
        sites.append(MatStruct(ExpGroup=np.array([ids]), rd=np.array([rd], dtype=object)))
    names = ("expid", "animalid", "siteid", "stackdate", "location", "strain")
    log = {n: np.array(c, dtype=object) for n, c in zip(names, zip(*rows))}
    last = rows[-1][0]
    new = SimpleNamespace(
        project="PRA", acodes=[3, 4], codes={3: np.array([r[0] for r in rows if r[0] != last]), 4: np.array([last])},
        code_name=lambda a: f"PRA-{a:03}", descriptions={"3": "DOI\nagainst saline"}, labels={"3": {"ch525": "GCaMP8m, in L5"}},
        exp_ids=[r[0] for r in rows], chosen_log=log, chosen_types=[".wii", ".lvd"], left_out=[7], values=values if fields else {},
        imaging={r[0]: (SimpleNamespace(name="ch525", type="activity"),) for r in rows},
        fields=[ExperimentField("timepoint", "day", "number"), ExperimentField("drug", "what was given", "text"),
                ExperimentField("dose", "how much", "text")] if fields else [])
    sites = np.array([sites], dtype=object)
    return new, sites


def test_the_whole_text():
    new, proj_meta = made_up()
    facts = dataset_facts(new, proj_meta, {"saline": "saline@1", "act": "act@1"})
    assert dataset_text(facts, defined=True) == """\
Widefield recordings of 3 mice: saline, DOI
Project PRA, 3 sites, 10 experiments

Exp group codes: PRA-003, PRA-004
 PRA-003: DOI against saline (3 mice, 9 experiments)
  ch525: GCaMP8m, in L5
 PRA-004: no description (1 mouse, 1 experiment)
Mouse lines: Tlx3-Cre (2 mice), not stated (1 mouse)
Recorded in: V1 (3 sites)
Imaging channels: ch525 activity
Recorded on: 01.03.2026 to 04.03.2026

Design
 time point  drug     dose       mice  exp.
 1           saline              3     3
 2           DOI      2.5 mg/kg  3     3
 3           saline              3     3
 not stated  nothing             1     1
 All 3 mice have time points 1-3.

Data: act (act@1, 18 ROIs, 5 to 7 in a site), Running, Reward (3 of 10 experiments)
Rates in Hz: images 50
Definitions: saline = saline@1
Not defined: DOI, nothing
Not stated: time point of 1 experiment, strain of 1 mouse
Mice: 3 (AA_1, AA_2, AA_3)
Experiments: 10 (101-103, 201-203, 301-303, 399)
Left out: 1 (7)"""
    assert contents(dataset_text(facts)).known == {101, 102, 103, 201, 202, 203, 301, 302, 303, 399, 7}


def test_the_facts_have_sources_and_nobody_has_confirmed_them():
    new, proj_meta = made_up()
    facts = json.loads(json.dumps(dataset_facts(new, proj_meta, {"doi": "doi@2"})))
    assert all(f["source"] and f["confirmed_by"] is None and "value" in f for f in facts.values())
    assert facts["conditions.DOI"]["definition"] == "doi@2" and "definition" not in facts["conditions.saline"]
    assert facts["recordings.102"]["value"] == {
        "mouse": "AA_1", "site": 1000, "code": "PRA-003", "date": "02.03.2026", "location": "V1", "channels": "ch525 activity",
        "fields": {"timepoint": 2.0, "drug": "DOI", "dose": "2.5 mg/kg"}}


def test_without_fields_the_time_points_are_those_of_the_file():
    new, proj_meta = made_up(2, dict.fromkeys(range(1, 31), "x"), fields=False)
    text = dataset_text(dataset_facts(new, proj_meta))
    assert " time point  mice  exp.\n 1-30        2     60\n 31          1     1\n" in text  # alike, so in one row
    assert text.startswith("Widefield recordings of 2 mice\n") and "Not defined" not in text and "drug" not in text


@pytest.mark.parametrize("sentence", ["", "Why: because"])
def test_the_sentence_and_the_rest(sentence):
    new, proj_meta = made_up()
    for short in (False, True):
        text = dataset_text(dataset_facts(new, proj_meta), short=short)
        assert split_description(f"{sentence}\n\n{text}".strip().replace("\n", "\r\n")) == (sentence, text)
    assert split_description("Known\nexperiment") == ("Known\nexperiment", "")


def test_widefield_with_two_channels():
    new, proj_meta = made_up(1)
    for r in proj_meta[0, 0].rd.ravel():
        r["act_ch525"] = r["act_ch610"] = r.pop("act")
        r["median_act_ch525"] = np.ones((5, 1))
    text = dataset_text(dataset_facts(new, proj_meta, {"act": "act@1"}))
    assert "Data: act_ch525 (act@1, 5 ROIs in every site), act_ch610 (act@1, 5 ROIs in every site), Running, Reward\n" in text


def test_a_long_table_is_cut():
    new, proj_meta = made_up(1, {d: f"drug {d % 11}" for d in range(1, 60)})
    text = dataset_text(dataset_facts(new, proj_meta), most_rows=10)
    assert " ... and 50 more rows\n" in text and re.search(r"^ 10 +drug 10 ", text, re.MULTILINE) and not re.search(r"^ 11 +drug", text, re.MULTILINE)
