"""The history of an adata file: who changed it, when, and with which settings. New in Python.

Everything in calliopy that changes an adata file writes through :func:`write_adata` or
:class:`calliopy.io.WritableAdata`. Both add one entry to the variable ``history``, in the same step as the
change. It is a text with one line for each change, oldest first, and each line is a JSON object with these
fields; what is empty is left out:

=============  ==================================================================================
``time``       when, ``YYYY-MM-DDTHH:MM:SS`` (time of the computer)
``person``     user name of who has signed in to calliopy, or of the account of the computer
``computer``   name of the computer
``version``    version of calliopy
``step``       what was done, for example ``Calculate activity``
``settings``   object with the settings of the step; layers and channels are counted from 1
``variables``  list of the variables that were written
``removed``    list of the variables that were deleted
=============  ==================================================================================

It is one text and not a struct array because a MAT-file stores each value of a struct array as an object of
its own: to replace one, :func:`calliopy.io.update_mat` has to look through the whole file.

Files from before have other records: ``registration_log`` (MATLAB and calliopy) and
``calliopy_modification_log``. They stay as they are, and :func:`read_history` shows them too. The table
``modification_log`` of MATLAB's ``Adata`` class stays as well, but calliopy cannot read it.
"""

from __future__ import annotations

import contextlib
import contextvars
import datetime
import getpass
import json
import logging
import re
import socket
from collections.abc import Iterable, Iterator, Mapping
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from ._h5 import _save_file
from ._mat import MatFile, MatStruct, load_mat
from ._update import delete_mat_variables, update_mat
from ._whole import whole

__all__ = ["HISTORY_VARIABLE", "history_line", "history_text", "read_history", "recording", "set_person", "write_adata"]

log = logging.getLogger(__name__)

HISTORY_VARIABLE = "history"
"""Name of the variable in the adata file."""
_OLD_SAVES, _OLD_REGISTRATIONS = "calliopy_modification_log", "registration_log"
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

_person = ""
_settings: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar("calliopy_history_settings", default=None)


def set_person(name: str) -> None:
    """Who works with calliopy from now on. Empty: the user of this account of the computer."""
    global _person
    _person = name


@contextlib.contextmanager
def recording(**settings: Any) -> Iterator[None]:
    """Settings that are added to every entry written inside, for a caller that knows more than the function that saves."""
    token = _settings.set({**(_settings.get() or {}), **settings})
    try:
        yield
    finally:
        _settings.reset(token)


def _who() -> str:
    if _person:
        return _person
    try:
        return getpass.getuser()
    except (OSError, KeyError, ImportError):  # an account without a name
        return ""


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic | np.ndarray):
        return value.tolist()
    if isinstance(value, range | set | frozenset):
        return list(value)
    return str(value)


def new_entry(step: str, settings: Mapping[str, Any] | None, variables: Iterable[str], removed: Iterable[str] = ()) -> MatStruct:
    """An entry for a change that is made now."""
    from .. import __version__

    known = {**(_settings.get() or {}), **(settings or {})}
    return _entry(time=datetime.datetime.now().isoformat(timespec="seconds"), person=_who(),
                  computer=socket.gethostname().partition(".")[0].lower(), version=__version__, step=step,
                  settings=json.loads(json.dumps(known, default=_plain)), variables=list(variables), removed=list(removed))


def _entry(**known: Any) -> MatStruct:
    return MatStruct(**({"time": "", "person": "", "computer": "", "version": "", "step": "", "settings": {}, "variables": [],
                         "removed": []} | known))


def as_text(entries: Iterable[Mapping[str, Any]]) -> str:
    """Entries as they are stored."""
    return "\n".join(json.dumps({k: v for k, v in e.items() if v}) for e in entries)


def _stored(text: Any) -> list[MatStruct]:
    out = []
    for line in text.split("\n") if isinstance(text, str) else ():
        try:
            out.append(_entry(**json.loads(line)))
        except (ValueError, TypeError):  # edited by hand
            out.append(_entry(step=line))
    return out


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""  # an empty text can come back as an empty array


def _elements(value: Any) -> list:
    if isinstance(value, np.ndarray) and value.dtype == object:
        return list(value.ravel(order="F"))
    return [value]


def _time_of(text: str) -> str:
    """MATLAB's ``dd-mmm-yyyy HH:MM:SS`` as ``YYYY-MM-DDTHH:MM:SS``; empty for anything else."""
    m = re.match(r"(\d\d)-(\w{3})-(\d{4}) (\d\d:\d\d:\d\d)", text)
    return f"{m[3]}-{_MONTHS.index(m[2]) + 1:02d}-{m[1]}T{m[4]}" if m and m[2] in _MONTHS else ""


def _old_registration(line: str) -> MatStruct:
    """An entry of ``registration_log``: ``<date> - SVN revision nbr: <n> : <what> EOL``."""
    m = re.match(r"(.{20}) - SVN revision nbr: (\S*) : (.*?)(?: ?EOL)?$", line, re.DOTALL)
    if m is None:
        return _entry(step=line)
    version = m[2].removeprefix("calliopy-") if m[2].startswith("calliopy-") else f"kalliope r{m[2]}"
    return _entry(time=_time_of(m[1]), version=version, step=m[3].strip(" ,:-"))


def _old_save(row: Mapping[str, Any]) -> MatStruct:
    """An element of ``calliopy_modification_log``."""
    names = [v for v in _elements(row.get("modified_variables")) if isinstance(v, str)]
    version = _text(row.get("class_version")).removeprefix("calliopy ").partition(" ")[0]
    return _entry(time=_time_of(_text(row.get("datetime"))), computer=_text(row.get("machine_name")).lower(), version=version,
                  step=_text(row.get("caller")).removesuffix("->WritableAdata.save_changes").rpartition("->")[2],
                  variables=names)


def read_history(adata_path: str | PathLike) -> list[MatStruct]:
    """What was done to an adata file, oldest first, with the fields described in :mod:`calliopy.io._history`.

    Entries of the older records ``registration_log`` and ``calliopy_modification_log`` have the same fields; what those
    do not tell is empty.
    """
    path = Path(adata_path)
    with MatFile(path) as f:
        names = [n for n in (_OLD_REGISTRATIONS, _OLD_SAVES, HISTORY_VARIABLE) if n in f.keys()]  # noqa: SIM118
    if not names:
        return []
    got = load_mat(path, names)
    out = [_old_registration(v) for v in _elements(got.get(_OLD_REGISTRATIONS)) if isinstance(v, str) and v]
    out += [_old_save(v) for v in _elements(got.get(_OLD_SAVES)) if isinstance(v, Mapping)]
    out.sort(key=lambda e: e.time)
    return out + _stored(got.get(HISTORY_VARIABLE))


def with_entry(path: Path, entry: MatStruct) -> str:
    """The variable ``history`` of a file with one more entry."""
    with MatFile(path) as f:
        there = HISTORY_VARIABLE in f.keys()  # noqa: SIM118
    old = load_mat(path, [HISTORY_VARIABLE])[HISTORY_VARIABLE] if there else ""
    return "\n".join(x for x in (_text(old), as_text([entry])) if x)


def _when(entry: Mapping[str, Any]) -> str:
    try:
        return f"{datetime.datetime.fromisoformat(entry['time']):%d.%m.%Y %H:%M}"
    except ValueError:
        return "no date"


def _person_of(entry: Mapping[str, Any]) -> str:
    return " on ".join(x for x in (entry["person"], entry["computer"]) if x)


def history_text(entry: Mapping[str, Any]) -> str:
    """An entry as a few short lines: what, when and who, each setting, the variables, the version."""
    parts = [entry["step"], ", ".join(x for x in (_when(entry), _person_of(entry)) if x), *(f"  {k}: {v}" for k, v in entry["settings"].items()),
             entry["variables"] and f"  Saved: {', '.join(entry['variables'])}",
             entry["removed"] and f"  Deleted: {', '.join(entry['removed'])}",
             entry["version"] and f"  Version: {entry['version']}"]
    return "\n".join(p for p in parts if p)


def history_line(entry: Mapping[str, Any]) -> str:
    """An entry as one line of text."""
    when, where = _when(entry), _person_of(entry)
    settings = ", ".join(f"{k}: {v}" for k, v in entry["settings"].items())
    parts = (when, where, entry["step"] + (f" ({settings})" if settings else ""),
             entry["variables"] and f"saved {', '.join(entry['variables'])}",
             entry["removed"] and f"deleted {', '.join(entry['removed'])}",
             entry["version"])
    return "  |  ".join(p for p in parts if p)


def write_adata(adata_path: str | PathLike, variables: Mapping[str, Any], step: str, *,
                settings: Mapping[str, Any] | None = None, remove: Iterable[str] = (), replace: bool = False) -> Path:
    """Write variables into an adata file, with an entry in its history. All other variables stay.

    Parameters
    ----------
    adata_path
        The file. A new one is made if there is none; its folder has to exist.
    variables
        Name -> value, as for :func:`calliopy.io.update_mat`.
    step
        What is done, for the history.
    settings
        The settings of the step, for the history. Those of :func:`recording` are added.
    remove
        Variables to delete. Names that the file does not have are ignored.
    replace
        Make a new file with only these variables; the history stays.

    Returns
    -------
    pathlib.Path
        The file. Nothing is written if there is nothing to write or to delete.
    """
    path = Path(adata_path)
    if replace or not path.is_file():
        old = read_history(path) if path.is_file() else []
        _save_file(path, {**variables, HISTORY_VARIABLE: as_text([*old, new_entry(step, settings, variables)])})
        return path
    with MatFile(path) as f:
        stored = set(f.keys())
    gone = [n for n in remove if n in stored and n not in variables]
    if not variables and not gone:
        return path
    with whole(path):  # both changes, or none
        update_mat(path, {**variables, HISTORY_VARIABLE: with_entry(path, new_entry(step, settings, variables, gone))})
        if gone:
            delete_mat_variables(path, gone)
    return path
