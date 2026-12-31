"""ExpLog rows from a client object instead of a database connection.

Every function of :mod:`calliopy.explog` that takes ``connection=`` also accepts an
:class:`ExpLogClient`: an object that fetches rows from a web API. calliopy ships no such
client and knows no address or credentials; the caller builds the object and passes it in.
The columns are brought into the layout a database connection gives, so that the functions
working on the ExpLog table see no difference.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import numpy as np

from ..io import MatStruct

__all__ = ["ExpLogClient"]

EXPLOG_FIELDS = ("stackid", "expid", "comment", "stackdate", "datadeleted", "paradigm", "siteid",
                 "expgroupcode", "rawdatastatus", "animalid", "project", "location", "pi", "strain")
"""Columns of the plain ExpLog table, which a client must return."""

NUMERIC_FIELDS = frozenset({"stackid", "expid", "siteid", "datadeleted", "rawdatastatus", "depth", "vivariumid", "active"})
_DATES = frozenset({"stackdate", "dob", "dod", "startdate"})


_OLD_NAMES = {"analysiscode": "expgroupcode"}


def new_names(columns: Mapping[str, Any]) -> dict[str, Any]:
    """Columns with their present names. ``analysiscode`` is the old name of ``expgroupcode``, in older files and databases."""
    out = {k: v for k, v in columns.items() if k not in _OLD_NAMES}
    for old, new in _OLD_NAMES.items():
        if old in columns and new not in out:  # in its place, so that the order of the columns stays
            out = {_OLD_NAMES.get(k, k): v for k, v in columns.items()}
    return out


class ExpLogClient(Protocol):
    """What calliopy needs from an ExpLog client. Field names are lower-case.

    A table is a mapping of columns or a sequence of row dicts; NULL is ``None``; dates are
    ISO 8601 text or ``datetime``. A client must return all matching rows (it does the
    paging) or raise.
    """

    def get_exp_log(self, extended: bool = False, as_dataframe: bool = True, **filters) -> Any:
        """The ExpLog table, one row per stack, ordered by stack ID, deleted stacks included.

        calliopy passes ``as_dataframe=False`` and any of the filters ``exp``, ``site``,
        ``animal``, ``project`` and ``pi`` (equality).
        """

    def pis(self) -> Any:
        """Columns ``pi`` and ``active``."""

    def projects(self) -> Any:
        """Columns ``projectid``, ``name``, ``pis``, ``description``, ``startdate``, ``status``."""

    # Optional. ``exp_group_codes(project)``: rows with ``projectid``, ``code``, ``description`` and ``defined`` (false
    # for a code that is in use but has no definition yet). Without it, the codes in use are offered.

    def animals(self, pi: str | None = None) -> Any:
        """Columns of the Animals table (see :func:`calliopy.explog.get_mice_exp_log`)."""


def is_client(connection) -> bool:
    """True for an :class:`ExpLogClient`, False for a DB-API connection."""
    return not hasattr(connection, "cursor") and hasattr(connection, "get_exp_log")


def matlab_date(v: Any) -> Any:
    """A ``datetime`` as the text MATLAB receives from the database; other values unchanged."""
    if isinstance(v, _dt.datetime):
        midnight = (v.hour, v.minute, v.second) == (0, 0, 0)
        return v.strftime("%d.%m.%Y" if midnight else "%d.%m.%Y %H:%M:%S")
    return v


def _date(v: Any) -> Any:
    if isinstance(v, str) and v:
        try:
            v = _dt.datetime.fromisoformat(v)
        except ValueError:
            return v
    return matlab_date(v)


def client_table(data: Mapping | Sequence[Mapping], fields: Sequence[str]) -> MatStruct:
    """Client output as a table in the ExpLog layout.

    Column types follow the column name, not the values: a small part of the ExpLog often
    has a column without any value, which could not be told apart otherwise.

    Parameters
    ----------
    data
        Mapping of columns, or a sequence of row dicts.
    fields
        Columns the table must have. They come first; further columns are kept.

    Raises
    ------
    LookupError
        The client left out a column. (An empty result has all of ``fields``, empty.)
    """
    from ._explog import _column, _ExpLogTable

    if isinstance(data, Mapping):
        columns = {str(k).lower(): list(v) for k, v in data.items()}
    else:
        rows = list(data)
        columns = {str(k).lower(): [r[k] for r in rows] for k in (rows[0] if rows else ())}
    columns = new_names(columns)
    if not any(columns.values()):
        columns = {**{f: [] for f in fields}, **columns}
    missing = [f for f in fields if f not in columns]
    if missing:
        raise LookupError(f"the ExpLog client returned no column {', '.join(missing)}")
    out = _ExpLogTable()
    for name in [*fields, *(c for c in columns if c not in fields)]:
        values = columns[name]
        if name in NUMERIC_FIELDS:
            if any(v is None for v in values):
                out[name] = np.array([np.nan if v is None else v for v in values], dtype=np.float64)
            else:
                out[name] = np.array(values, dtype=np.float64 if any(isinstance(v, float) for v in values) else np.int64)
        else:
            out[name] = _column([_date(v) for v in values] if name in _DATES else values)
    return out
