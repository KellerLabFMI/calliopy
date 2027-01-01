"""Fields of the experiments of a project, such as the time point or the drug, without a window.

They replace the MetaInfo Excel tables of MATLAB. A project defines its fields, each experiment has its own values, and
new merged datasets get all of them. Both are read from the ExpLogClient of the site (``experiment_fields``,
``experiment_values``) and saved by ``Site.saves`` (:data:`calliopy.app.TAB_FUNCTIONS`).
"""

from __future__ import annotations

import datetime
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

from ..projmeta import DATASET_FIELDS
from ._session import code_name, text_of

if TYPE_CHECKING:
    from ._site import Site

__all__ = ["KINDS", "SUGGESTIONS", "ExperimentField", "ProjectExperiment", "ProjectFields", "best_suggestion", "for_dataset",
           "missing_values", "name_problem", "parse_value", "read_fields", "read_project_fields", "read_values", "show_value",
           "suggest"]

KINDS = {"number": "Number", "text": "Text", "list": "One of a list"}
"""Types of a field, and what people see."""

SUGGESTIONS = ("Recording day of the mouse", "Experiment of the site")
"""How a time point can be counted from the ExpLog, from 1."""

Values = dict[int, dict[str, Any]]


class ExperimentField(NamedTuple):
    """A field of the experiments of a project. ``kind`` is a key of :data:`KINDS`; ``choices`` only for a list."""

    name: str
    meaning: str
    kind: str
    choices: tuple[str, ...] = ()
    experiments: int = 0


class ProjectExperiment(NamedTuple):
    """An experiment as the list shows it. ``day`` is that of its first stack."""

    exp_id: int
    mouse: str
    site_id: int
    date: str
    code: str
    comment: str
    day: datetime.date | None


class ProjectFields(NamedTuple):
    """The fields of a project, its experiments, and ``{ExpID: {name: value}}``, a number or a text."""

    fields: list[ExperimentField]
    experiments: list[ProjectExperiment]
    values: Values


def read_fields(site: Site, project: str) -> list[ExperimentField]:
    """The fields of ``project``, in the order in which they were defined. None if the ExpLog of the site has no fields."""
    read = getattr(site.connection, "experiment_fields", None)
    return [] if read is None else [
        ExperimentField(str(r["name"]), str(r["meaning"]), str(r["type"]), tuple(map(str, r.get("choices") or ())),
                        int(r.get("experiments") or 0)) for r in read(project)]


def read_values(site: Site, project: str, fields: Sequence[ExperimentField]) -> Values:
    """``{ExpID: {name: value}}`` of the experiments that have any."""
    names = {f.name for f in fields}
    rows = site.connection.experiment_values(project) if fields else ()
    return {int(r["expid"]): {k: v for k, v in r["values"].items() if v is not None and k in names} for r in rows}


def read_project_fields(site: Site, project: str) -> ProjectFields:
    """The fields of ``project``, all its experiments and their values."""
    fields = read_fields(site, project)
    return ProjectFields(fields, _experiments(site.exp_log_of_project(project), project), read_values(site, project, fields))


def _experiments(table: Mapping[str, Any], project: str) -> list[ProjectExperiment]:
    """The experiments of the project that are not deleted, by ExpID."""
    rows: dict[int, int] = {}
    for i, (p, exp, deleted) in enumerate(zip(table["project"], table["expid"], table["datadeleted"])):
        if p == project and not deleted > 0:
            rows.setdefault(int(exp), i)
    return [ProjectExperiment(e, text_of(table["animalid"][i]), int(table["siteid"][i]), text_of(table["stackdate"][i]),
                              code_name(project, text_of(table["expgroupcode"][i])), text_of(table["comment"][i]),
                              _day(text_of(table["stackdate"][i]))) for e, i in sorted(rows.items())]


def _day(text: str) -> datetime.date | None:
    try:
        return datetime.datetime.strptime(text[:10], "%d.%m.%Y").date()
    except ValueError:
        return None


# ---------------------------------------------------------------------- values
def parse_value(field: ExperimentField, text: str) -> float | int | str | None:
    """What was typed, as a value of ``field``; None if it is empty. ValueError if it does not fit."""
    text = " ".join(text.split())
    if not text:
        return None
    if field.kind == "number":
        try:
            number = float(text)
        except ValueError:
            number = math.nan
        if not math.isfinite(number):
            raise ValueError(f"{field.name} has to be a number, not {text!r}")
        return int(number) if number.is_integer() and abs(number) < 2**53 else number
    if field.kind == "list" and text not in field.choices:
        raise ValueError(f"{field.name} has to be one of its list, not {text!r}")
    return text


def show_value(value: Any) -> str:
    """The text of a value, ``3`` for 3.0."""
    return "" if value is None else f"{value:.15g}" if isinstance(value, float) else str(value)


def name_problem(name: str, known: Iterable[str]) -> str:
    """Why a new field cannot have this name, or ``''``. It becomes a field of the merged dataset."""
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,62}", name):
        return "The name has to begin with a letter and can have letters, digits and _, without spaces."
    if name.lower() in {k.lower() for k in known}:
        return f"There is already a field {name}."
    if name.lower() in {k.lower() for k in DATASET_FIELDS}:
        return f"Merged datasets have something else that is called {name}."
    return ""


def missing_values(fields: Iterable[ExperimentField], values: Values, exp_ids: Iterable[int]) -> list[tuple[str, list[int]]]:
    """For each field, those of the experiments that have no value, if there are any."""
    ids = sorted(exp_ids)
    empty = [(f.name, [e for e in ids if f.name not in values.get(e, {})]) for f in fields]
    return [(name, without) for name, without in empty if without]


# ---------------------------------------------------------------------- suggested time points
def suggest(how: str, experiments: Sequence[ProjectExperiment]) -> dict[int, int]:
    """``{ExpID: time point}``, counted as ``how`` (:data:`SUGGESTIONS`) says.

    The recording day of the mouse counts the days on which it was recorded in this project, so that all experiments of a
    day get the same number. The experiment of the site counts the experiments of each site. An experiment without a date
    gets no recording day.
    """
    if how == SUGGESTIONS[1]:
        sites: dict[int, list[int]] = {}
        for e in experiments:
            sites.setdefault(e.site_id, []).append(e.exp_id)
        return {e: n for ids in sites.values() for n, e in enumerate(sorted(ids), 1)}
    days: dict[str, set[datetime.date]] = {}
    for e in experiments:
        if e.day:
            days.setdefault(e.mouse, set()).add(e.day)
    order = {mouse: {day: n for n, day in enumerate(sorted(of), 1)} for mouse, of in days.items()}
    return {e.exp_id: order[e.mouse][e.day] for e in experiments if e.day}


def best_suggestion(name: str, found: ProjectFields) -> str:
    """The way of counting that gives most of the values that the field has already; without any, the first one."""
    known = {e: v[name] for e, v in found.values.items() if name in v}

    def same(how: str) -> int:
        counted = suggest(how, found.experiments)
        return sum(counted.get(e) == v for e, v in known.items())

    return max(SUGGESTIONS, key=same)


# ---------------------------------------------------------------------- merged datasets
def for_dataset(fields: Sequence[ExperimentField], values: Values, exp_ids: Iterable[int]) -> dict[int, dict[str, Any]]:
    """What :func:`calliopy.projmeta.generate_proj_meta` takes as ``exp_fields``: every field for each of the experiments.

    Without a value, a number is NaN and a text is empty.
    """
    def value(f: ExperimentField, v: Any) -> float | str:
        return (math.nan if v is None else float(v)) if f.kind == "number" else "" if v is None else str(v)

    return {e: {f.name: value(f, values.get(e, {}).get(f.name)) for f in fields} for e in exp_ids}
