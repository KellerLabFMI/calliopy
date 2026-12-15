"""A local SQLite copy of the ExpLog database, rebuilt from an ExpLog table.

``getExpLog.m`` returns the ExpLog as one flat table: the stacks, joined with their experiment,
site and animal. :func:`exp_log_to_sqlite` reverses that join. It reads the layout of the
database (which column belongs to which table, and the keys the tables are joined on) from
the queries calliopy runs (:data:`calliopy.explog.EXPLOG_SQL_EXTENDED` and the read-only table
queries), splits the flat table into those tables and writes them into one SQLite file.
:func:`connect_exp_log_sqlite` opens such a file as a DB-API 2.0 connection, so that every
calliopy function taking ``connection=`` runs on it unchanged.

The file stands in for the database where the database is not reachable (tests, a copy of
the data on one machine). SQLite is part of the Python standard library.
"""

from __future__ import annotations

import datetime as _dt
import logging
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from ..io import MatStruct, load_mat
from ._explog import EXPLOG_SQL, EXPLOG_SQL_EXTENDED, as_exp_log
from ._query import SQL_METADATA_FILES, SQL_MICE, SQL_PIS, SQL_PROJECTS

__all__ = ["connect_exp_log_sqlite", "exp_log_to_sqlite", "load_exp_log_file"]

log = logging.getLogger(__name__)

_DATETIME = "DATETIME"
_INFO_TABLE = "calliopy_info"
_MATLAB_DATE = re.compile(r"^(\d{2})\.(\d{2})\.(\d{4})(?: (\d{2}):(\d{2}):(\d{2}))?$")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?)?$")


# --------------------------------------------------------------------------------------
# layout of the database, read from the queries
# --------------------------------------------------------------------------------------
def _select_columns(sql: str) -> list[tuple[str, str]]:
    """(table, column) of every ``Table.column`` item of a SELECT list, in order."""
    head = re.search(r"(?is)^\s*SELECT\s+(.*?)\s+FROM\s", sql).group(1)
    return [(m.group(1), m.group(2)) for m in re.finditer(r"(\w+)\.(\w+)", head)]


def _joins(sql: str) -> tuple[str, list[tuple[str, str, str, str]]]:
    """The FROM table and, per INNER JOIN, (child table, child column, parent table, key)."""
    root = re.search(r"(?is)\sFROM\s+(\w+)", sql).group(1)
    out = []
    for m in re.finditer(r"(?is)INNER\s+JOIN\s+(\w+)\s+ON\s+(\w+)\.(\w+)\s*=\s*(\w+)\.(\w+)", sql):
        joined, (ta, ca), (tb, cb) = m.group(1), (m.group(2), m.group(3)), (m.group(4), m.group(5))
        child, parent = ((ta, ca), (tb, cb)) if tb.lower() == joined.lower() else ((tb, cb), (ta, ca))
        out.append((child[0], child[1], parent[0], parent[1]))
    return root, out


def _layout() -> dict[str, dict[str, Any]]:
    """Tables of the database: ``{table: {"columns": [...], "key": ..., "parent": (col, table, key)}}``.

    Column names are compared without case, as SQL does; the first spelling met is kept.
    """
    tables: dict[str, dict[str, Any]] = {}

    def add(table: str, column: str) -> None:
        t = tables.setdefault(table, {"columns": [], "key": None, "parent": None})
        if column.lower() not in [c.lower() for c in t["columns"]]:
            t["columns"].append(column)

    root, joins = _joins(EXPLOG_SQL_EXTENDED)
    order = re.search(r"(?is)ORDER\s+BY\s+(\w+)\.(\w+)", EXPLOG_SQL_EXTENDED)
    for table, column in _select_columns(EXPLOG_SQL_EXTENDED):
        add(table, column)
    tables[root]["key"] = order.group(2)
    for child, ccol, parent, pcol in joins:
        add(child, ccol)
        add(parent, pcol)
        tables[parent]["key"] = pcol
        tables[child]["parent"] = (ccol, parent, pcol)
    for sql in (SQL_MICE, SQL_PROJECTS, SQL_PIS, SQL_METADATA_FILES):
        cols = _select_columns(sql)
        for table, column in cols:
            add(table, column)
        if tables[cols[0][0]]["key"] is None:
            tables[cols[0][0]]["key"] = cols[0][1]  # first column of the query identifies the row
    for t in tables.values():  # key column first
        key = next(c for c in t["columns"] if c.lower() == t["key"].lower())
        t["columns"].remove(key)
        t["columns"].insert(0, key)
        t["key"] = key
    return tables


def _chain(tables: dict[str, dict[str, Any]]) -> list[str]:
    """Tables of the ExpLog join from the stacks up to the animals."""
    root, _ = _joins(EXPLOG_SQL_EXTENDED)
    out = [root]
    while tables[out[-1]]["parent"] is not None:
        out.append(tables[out[-1]]["parent"][1])
    return out


# --------------------------------------------------------------------------------------
# values
# --------------------------------------------------------------------------------------
def _is_null(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and np.isnan(v):
        return True
    return isinstance(v, str) and v == ""


def _to_iso(v: Any) -> str | None:
    """A date as MATLAB shows it (``dd.MM.yyyy`` or ``dd.MM.yyyy HH:mm:ss``) or a datetime, as ISO text."""
    if isinstance(v, _dt.datetime):
        return v.replace(tzinfo=None).isoformat(sep=" ", timespec="seconds")
    if isinstance(v, _dt.date):
        return _dt.datetime(v.year, v.month, v.day).isoformat(sep=" ", timespec="seconds")
    if isinstance(v, str):
        m = _MATLAB_DATE.match(v)
        if m:
            d, mo, y, h, mi, s = m.groups()
            return f"{y}-{mo}-{d} {h or '00'}:{mi or '00'}:{s or '00'}"
        if _ISO_DATE.match(v):
            return _dt.datetime.fromisoformat(v).isoformat(sep=" ", timespec="seconds")
    return None


def _python_values(column) -> list:
    """One ExpLog column as a list of Python scalars, None for NULL (NaN or empty text)."""
    out = []
    for v in np.asarray(column, dtype=object).ravel(order="F") if not isinstance(column, list) else column:
        if isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, bytes):
            v = v.decode()
        if isinstance(v, float) and not np.isnan(v) and v == int(v):
            v = int(v)
        out.append(None if _is_null(v) else v)
    return out


def _sql_type(values: list) -> str:
    """Declared column type for a list of values (None ignored); '' when nothing is known."""
    present = [v for v in values if v is not None]
    if not present:
        return ""
    if all(isinstance(v, (bool, int)) for v in present):
        return "INTEGER"
    if all(isinstance(v, (bool, int, float)) for v in present):
        return "REAL"
    if all(_to_iso(v) is not None for v in present):
        return _DATETIME
    return "TEXT"


def _convert_datetime(raw: bytes) -> _dt.datetime:
    return _dt.datetime.fromisoformat(raw.decode())


# --------------------------------------------------------------------------------------
# reading an ExpLog file
# --------------------------------------------------------------------------------------
def load_exp_log_file(explog_file: str | os.PathLike, variable: str | None = None) -> MatStruct:
    """Read the ExpLog table MATLAB saved in a MAT-file.

    Parameters
    ----------
    explog_file : path
        MAT-file holding the struct ``getExpLog`` returns. Version 7.3 files are read with
        :func:`calliopy.io.load_mat`, older versions (MATLAB's default ``save``) with
        ``scipy.io.loadmat``.
    variable : str, optional
        Name of the variable. Default: ``ExpLog`` when present, else the only struct in the
        file.

    Returns
    -------
    MatStruct
        The ExpLog in the calliopy layout (:func:`calliopy.explog.as_exp_log`).

    Raises
    ------
    LookupError
        ``variable`` is not in the file, or no single struct variable can be picked.
    """
    path = Path(explog_file)
    with open(path, "rb") as fh:
        is_hdf5 = b"MATLAB 7.3" in fh.read(128)
    if is_hdf5:
        data = dict(load_mat(path))
    else:
        from scipy.io import loadmat

        raw = loadmat(str(path), squeeze_me=False, struct_as_record=False)
        data = {}
        for name, value in raw.items():
            if name.startswith("__"):
                continue
            obj = value.ravel()[0] if isinstance(value, np.ndarray) and value.dtype == object and value.size == 1 else value
            if hasattr(obj, "_fieldnames"):
                data[name] = {f: getattr(obj, f) for f in obj._fieldnames}
    structs = {k: v for k, v in data.items() if hasattr(v, "keys")}
    if variable is not None:
        if variable not in structs:
            raise LookupError(f"{path.name} has no struct variable {variable!r}")
        name = variable
    elif "ExpLog" in structs:
        name = "ExpLog"
    elif len(structs) == 1:
        name = next(iter(structs))
    else:
        raise LookupError(f"{path.name}: pass variable= (struct variables: {sorted(structs)})")
    return as_exp_log(structs[name])


# --------------------------------------------------------------------------------------
# writing the database
# --------------------------------------------------------------------------------------
def _split(exp_log: MatStruct, tables: dict[str, dict[str, Any]]) -> dict[str, dict[str, list]]:
    """Split the flat ExpLog into the tables of the join; one row per key value."""
    cols = {name: _python_values(col) for name, col in exp_log.items()}
    chain = _chain(tables)
    missing = [tables[t]["key"] for t in chain if tables[t]["key"].lower() not in cols]
    if missing:
        raise ValueError(f"the ExpLog lacks the key column(s) {missing}")
    out: dict[str, dict[str, list]] = {}
    n = len(next(iter(cols.values())))
    for table in chain:
        t = tables[table]
        key = cols[t["key"].lower()]
        have = [c for c in t["columns"] if c.lower() in cols]
        first: dict[Any, int] = {}
        for i in range(n):
            k = key[i]
            if k is None:
                raise ValueError(f"row {i}: empty {t['key']}")
            j = first.setdefault(k, i)
            if j != i:
                for c in have:
                    if cols[c.lower()][i] != cols[c.lower()][j]:
                        raise ValueError(
                            f"{table}.{c} differs between rows {j} and {i} of {t['key']} {k!r}: "
                            "the table is not a join of the database tables"
                        )
        rows = list(first.values())
        out[table] = {c: [cols[c.lower()][i] for i in rows] for c in have}
    return out


def _derived(split: dict[str, dict[str, list]], tables: dict[str, dict[str, Any]]) -> dict[str, dict[str, list]]:
    """Rows of the PI and project tables that follow from the ExpLog itself."""
    out: dict[str, dict[str, list]] = {}
    lower = {t: {c.lower(): v for c, v in cols.items()} for t, cols in split.items()}
    animals = next((v for v in lower.values() if "pi" in v), None)
    sites = next((v for v in lower.values() if "project" in v), None)
    pi_table, pi_cols = _select_columns(SQL_PIS)[0][0], [c for _, c in _select_columns(SQL_PIS)]
    if animals is not None:
        names = sorted({p for p in animals["pi"] if p is not None})
        out[pi_table] = {pi_cols[0]: names, pi_cols[1]: [1] * len(names)}
    proj_table = _select_columns(SQL_PROJECTS)[0][0]
    if sites is not None:
        key = tables[proj_table]["key"]
        pis_col = next((c for c in tables[proj_table]["columns"] if c.lower() == "pis"), None)
        ids = sorted({p for p in sites["project"] if p is not None})
        out[proj_table] = {key: ids}
        if animals is not None and pis_col is not None and "animalid" in sites:
            pi_of = dict(zip(animals["animalid"], animals["pi"], strict=True))
            members: dict[str, set] = {p: set() for p in ids}
            for proj, animal in zip(sites["project"], sites["animalid"], strict=True):
                if proj is not None and pi_of.get(animal) is not None:
                    members[proj].add(pi_of[animal])
            out[proj_table][pis_col] = [", ".join(sorted(members[p])) for p in ids]
    return out


def exp_log_to_sqlite(
    exp_log,
    db_file: str | os.PathLike,
    *,
    tables: dict | None = None,
    overwrite: bool = False,
    source: str = "",
) -> Path:
    """Write an ExpLog table into a SQLite database with the tables of the ExpLog database.

    The reverse of the join in calliope ``02_ExpLog/getExpLog.m``: the flat table (one row
    per stack) is split into the stack, experiment, site and animal tables, each with its
    key, so that the queries of :func:`calliopy.explog.get_exp_log` and of the other
    ``calliopy.explog`` functions return on this file what they return on the database.

    Parameters
    ----------
    exp_log : ExpLog or path
        The table (:func:`calliopy.explog.get_exp_log` layout, or the struct of MATLAB's
        ``ExpLog.mat``), or the path of a MAT-file holding it (:func:`load_exp_log_file`).
        Plain and extended tables are accepted.
    db_file : path
        SQLite file to create.
    tables : dict, optional
        Further tables of the database, ``{table name: {column name: values}}``, as the
        other query functions return them (animals, projects, PIs, metadata files). Their
        rows replace what would be derived from the ExpLog. Names are matched without case.
    overwrite : bool, default False
        Replace an existing ``db_file``.
    source : str, optional
        Free text stored in the file's information table (for example the name of the
        file the ExpLog came from).

    Returns
    -------
    Path
        ``db_file``.

    Raises
    ------
    FileExistsError
        ``db_file`` exists and ``overwrite`` is False.
    ValueError
        A key column is missing, or rows that share a key disagree in a column of that
        key's table (the table is then not a join of the database tables).

    Notes
    -----
    - Table and column names, the keys and the links between tables are read from the
      queries calliopy runs; a column gets the type of its values (INTEGER, REAL, TEXT, or
      DATETIME for dates). Columns the given table does not hold (for a plain ExpLog: the
      extended fields) exist and are NULL.
    - Dates (text ``dd.MM.yyyy`` with an optional `` HH:mm:ss``, as MATLAB receives them,
      or datetime values) are stored as ISO 8601 text.
    - NULL stands for NaN and for empty text (``getExpLog.m`` turns NULL comments and
      analysis codes into empty text).
    - Without ``tables``, the PI table lists every PI of the ExpLog as active, and the
      project table lists every project with the PIs that have a site in it. All other
      columns of these tables, and the metadata-file table, are empty. The information
      table ``calliopy_info`` records this.
    """
    if isinstance(exp_log, (str, os.PathLike)):
        source = source or Path(exp_log).name
        exp_log = load_exp_log_file(exp_log)
    exp_log = as_exp_log(exp_log)
    db_path = Path(db_file)
    if db_path.exists():
        if not overwrite:
            raise FileExistsError(f"{db_path.name} exists (pass overwrite=True to replace it)")
        db_path.unlink()

    layout = _layout()
    data = _split(exp_log, layout)
    derived = _derived(data, layout)
    given: dict[str, dict[str, list]] = {}
    by_lower = {t.lower(): t for t in layout}
    for name, cols in (tables or {}).items():
        if name.lower() not in by_lower:
            raise ValueError(f"unknown table {name!r} (tables: {sorted(layout)})")
        table = by_lower[name.lower()]
        known = {c.lower(): c for c in layout[table]["columns"]}
        unknown = [c for c in dict(cols) if str(c).lower() not in known]
        if unknown:
            raise ValueError(f"table {table}: unknown column(s) {unknown}")
        given[table] = {known[str(c).lower()]: _python_values(v) for c, v in dict(cols).items()}
    notes = []
    chain = _chain(layout)
    for table, cols in derived.items():
        if table not in given:
            data[table] = cols
            notes.append(f"{table}: derived from the ExpLog table ({', '.join(cols)})")
    for table, cols in given.items():
        key = layout[table]["key"]
        if key not in cols:
            raise ValueError(f"table {table}: the key column {key} is missing")
        if table in chain:  # the ExpLog's own columns must agree with the given table
            old = data[table]
            pos = {k: i for i, k in enumerate(cols[key])}
            absent = [k for k in old[key] if k not in pos]
            if absent:
                raise ValueError(f"table {table}: {len(absent)} key(s) of the ExpLog are missing, e.g. {absent[0]!r}")
            for c, v in old.items():
                if c in cols and [cols[c][pos[k]] for k in old[key]] != v:
                    raise ValueError(f"table {table}: column {c} disagrees with the ExpLog table")
            cols = {**{c: [old[c][old[key].index(k)] if k in set(old[key]) else None for k in cols[key]]
                       for c in old if c not in cols}, **cols} if set(old) - set(cols) else cols
        data[table] = cols
        notes.append(f"{table}: given")

    con = sqlite3.connect(db_path)
    try:
        with con:
            order = [*reversed(chain), *(t for t in layout if t not in chain)]
            for table in order:
                t = layout[table]
                cols = data.get(table, {})
                defs = []
                for c in t["columns"]:
                    typ = _sql_type(cols.get(c, []))
                    d = f'"{c}" {typ}'.rstrip()
                    if c == t["key"]:
                        d += " PRIMARY KEY NOT NULL"
                    defs.append(d)
                if t["parent"] is not None:
                    ccol, ptable, pcol = t["parent"]
                    ccol = next(c for c in t["columns"] if c.lower() == ccol.lower())
                    defs.append(f'FOREIGN KEY ("{ccol}") REFERENCES "{ptable}" ("{layout[ptable]["key"]}")')
                con.execute(f'CREATE TABLE "{table}" ({", ".join(defs)})')
                if cols:
                    names = list(cols)
                    values = []
                    for c in names:
                        v = cols[c]
                        if _sql_type(v) == _DATETIME:
                            v = [None if x is None else _to_iso(x) for x in v]
                        values.append(v)
                    con.executemany(
                        f'INSERT INTO "{table}" ({", ".join(chr(34) + c + chr(34) for c in names)}) '
                        f'VALUES ({", ".join("?" * len(names))})',
                        zip(*values, strict=True),
                    )
                if t["parent"] is not None:
                    ccol = next(c for c in t["columns"] if c.lower() == t["parent"][0].lower())
                    con.execute(f'CREATE INDEX "idx_{table}_{ccol}" ON "{table}" ("{ccol}")')
            con.execute(f'CREATE TABLE "{_INFO_TABLE}" ("item" TEXT PRIMARY KEY NOT NULL, "value" TEXT)')
            info = {
                "created": _dt.datetime.now().isoformat(sep=" ", timespec="seconds"),
                "source": source,
                "extended": str(int("dob" in exp_log)),
                "absent_columns": ", ".join(
                    f"{tb}.{c}" for tb in order for c in layout[tb]["columns"] if c not in data.get(tb, {})
                ),
                "notes": "; ".join(notes),
            }
            for table in order:
                info[f"rows_{table}"] = str(len(next(iter(data[table].values()))) if data.get(table) else 0)
            con.executemany(f'INSERT INTO "{_INFO_TABLE}" VALUES (?, ?)', info.items())
        bad = con.execute("PRAGMA foreign_key_check").fetchall()
        if bad:
            raise ValueError(f"{len(bad)} row(s) point to a missing parent row")
    finally:
        con.close()
    log.info("wrote %s", db_path.name)
    return db_path


class _MatlabDates(sqlite3.Cursor):
    """Cursor returning dates as MATLAB receives them from the database (text)."""

    @staticmethod
    def _text(v):
        if isinstance(v, _dt.datetime):
            return v.strftime("%d.%m.%Y") if (v.hour, v.minute, v.second) == (0, 0, 0) else v.strftime("%d.%m.%Y %H:%M:%S")
        return v

    def fetchall(self):
        return [tuple(self._text(v) for v in row) for row in super().fetchall()]

    def fetchone(self):
        row = super().fetchone()
        return None if row is None else tuple(self._text(v) for v in row)

    def fetchmany(self, size=None):
        rows = super().fetchmany(self.arraysize if size is None else size)
        return [tuple(self._text(v) for v in row) for row in rows]


class _MatlabDatesConnection(sqlite3.Connection):
    def cursor(self, factory=_MatlabDates):
        return super().cursor(factory)


def connect_exp_log_sqlite(
    db_file: str | os.PathLike, *, read_only: bool = True, matlab_dates: bool = True
) -> sqlite3.Connection:
    """Open a SQLite copy of the ExpLog database (:func:`exp_log_to_sqlite`).

    The connection is a DB-API 2.0 connection for the ``connection=`` argument of the
    ``calliopy.explog`` functions (in place of MATLAB's ``connectToExpLog``).

    Parameters
    ----------
    db_file : path
        The SQLite file.
    read_only : bool, default True
        Open the file read-only.
    matlab_dates : bool, default True
        Return dates as the text MATLAB receives from the database: ``dd.MM.yyyy``, with
        `` HH:mm:ss`` when the time is not midnight. With False they are
        ``datetime.datetime`` values.

    Returns
    -------
    sqlite3.Connection
        Close it when done.

    Raises
    ------
    FileNotFoundError
        ``db_file`` does not exist.
    """
    path = Path(db_file)
    if not path.is_file():
        raise FileNotFoundError(f"no ExpLog database file {path.name}")
    sqlite3.register_converter(_DATETIME, _convert_datetime)
    uri = path.resolve().as_uri() + ("?mode=ro" if read_only else "")
    con = sqlite3.connect(
        uri,
        uri=True,
        detect_types=sqlite3.PARSE_DECLTYPES,
        factory=_MatlabDatesConnection if matlab_dates else sqlite3.Connection,
    )
    con.execute("PRAGMA foreign_keys = ON")
    return con


def _main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m calliopy.explog", description="Write an ExpLog MAT-file into a SQLite database."
    )
    parser.add_argument("explog_file", help="MAT-file holding the ExpLog struct")
    parser.add_argument("db_file", help="SQLite file to create")
    parser.add_argument("--variable", default=None, help="name of the struct variable")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing database file")
    args = parser.parse_args(argv)
    exp_log = load_exp_log_file(args.explog_file, args.variable)
    exp_log_to_sqlite(exp_log, args.db_file, overwrite=args.overwrite, source=Path(args.explog_file).name)
    return 0
