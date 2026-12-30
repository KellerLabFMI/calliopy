"""An ExpLogClient over a table in memory, answering as a web API would: ISO dates, None for NULL."""

import datetime

import numpy as np

FILTERS = {"exp": "expid", "site": "siteid", "animal": "animalid", "project": "project", "pi": "pi"}
EXTENDED = {"stacktime": "10:00", "depth": None, "gender": "F", "dob": "2020-01-01T00:00:00", "dod": None,
            "vivariumid": None, "registrationid": "R200101A"}


def _json(name, v):
    if isinstance(v, np.generic):
        v = v.item()
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if name == "stackdate" and isinstance(v, str):
        return datetime.datetime.strptime(v, "%d.%m.%Y").isoformat()
    if name == "rawdatastatus":
        return int(v)
    return None if v == "" and name == "paradigm" else v


class FakeClient:
    """``calls`` records the filters of every request; the whole table is refused unless allowed."""

    def __init__(self, exp_log, *, allow_all=False):
        n = len(exp_log["stackid"])
        self.rows = [{k: _json(k, v[i]) for k, v in exp_log.items()} for i in range(n)]
        self.rows.sort(key=lambda r: r["stackid"])
        self.allow_all = allow_all
        self.calls = []

    def get_exp_log(self, extended=False, as_dataframe=True, **filters):
        assert not as_dataframe
        assert filters or self.allow_all, "the whole ExpLog was requested"
        self.calls.append(filters)
        rows = [r for r in self.rows
                if all(str(r[FILTERS[k]]).lower() == str(v).lower() for k, v in filters.items())]
        if extended:
            rows = [{**r, **EXTENDED} for r in rows]
        return {k: [r[k] for r in rows] for k in (rows[0] if rows else ())}

    def pis(self):
        return [{"pi": p, "active": 1} for p in sorted({r["pi"] for r in self.rows})]

    def projects(self):
        ids = sorted({r["project"] for r in self.rows})
        return [{"projectid": p, "name": None, "pis": ", ".join(sorted({r["pi"] for r in self.rows if r["project"] == p})),
                 "description": None, "startdate": "2020-01-01T00:00:00", "status": None} for p in ids]

    def animals(self, pi=None):
        first = {r["animalid"]: r for r in self.rows if pi is None or r["pi"] == pi}
        return [{"animalid": a, "pi": r["pi"], "gender": None, "strain": r["strain"], "dob": "2020-01-01T00:00:00",
                 "dod": None, "vivariumid": None, "pyratid": None, "registrationid": None} for a, r in first.items()]

    def metadata_files(self):
        return []
