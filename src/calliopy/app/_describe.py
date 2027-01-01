"""The description of a new merged dataset, written from what is known about it, without a window.

:func:`dataset_facts` collects what is in the file, each fact with its source. :func:`dataset_text` writes the text for
people from it: what was recorded from how many mice, what the exp group codes stand for, and which experiments had
which treatment at which time point. Nothing is guessed: what nobody has filled in is listed as not stated. MATLAB has
neither; people typed the description.
"""

from __future__ import annotations

import datetime
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from ..projmeta import DATASET_FIELDS, proj_meta_exp_type
from ._channels import channels_text
from ._fields import show_value
from ._session import text_of

if TYPE_CHECKING:
    from ._metafiles import NewMetafile

__all__ = ["EXPERIMENTS", "EXP_GROUP_CODES", "LEFT_OUT", "MICE", "dataset_facts", "dataset_text", "id_text", "split_description"]

EXP_GROUP_CODES, MICE, EXPERIMENTS, LEFT_OUT = "Exp group codes", "Mice", "Experiments", "Left out"
"""Lines that are read back (:func:`calliopy.app._metafiles.contents`)."""

TREATMENTS = ("drug", "treatment", "condition")
"""Names of a field that says what was done to the mouse; the first one that a project has counts."""
NO_TREATMENT = ("", "nothing", "none")

_KINDS = {0: "Two-photon", 1: "Behavior", 3: "Miniscope", 4: "Widefield", 5: "EEG"}
_TRACES = frozenset(("pupil_diam", "pupil_diamR", "pupil_pos", "pupil_posR", "blink", "blinkR", "facial_mov", "facial_movR", "whisker_pos",
                     "whisker_posR", "lick", "lickTimes", "velM", "velM_smoothed", "VRypos", "rTMS_stim", "spks", "act_fissa", "act_raw"))
"""Those of ``DATASET_FIELDS`` that are data of a recording, besides ``act``."""
_ACT = re.compile(r"act(_(ch\d+|min))?")
"""The activity: widefield recordings with two channels have one for each, ``act_ch525`` and ``act_ch610``."""
_TIME = "timepoint"
_ROWS, _WORDS = 40, 12  # rows of the table; different texts in a field that still make a column
_LONG = 300  # characters of the description of a code


def id_text(ids: Iterable[int]) -> str:
    """``10, 20-23``."""
    parts: list[list[int]] = []
    for i in sorted(ids):
        if parts and i == parts[-1][1] + 1:
            parts[-1][1] = i
        else:
            parts.append([i, i])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in parts)


def _count(n: int, one: str, many: str = "") -> str:
    return f"{n:,} {one if n == 1 else many or one + 's'}"


def _mice(n: int) -> str:
    return _count(n, "mouse", "mice")


# ---------------------------------------------------------------------- the facts
def _fact(value: Any, source: str, term: str = "", terms: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Nobody has confirmed it yet. ``definition``: the one that ``term`` has in the installation."""
    known = (terms or {}).get(term.casefold(), "")
    return {"value": value, **({"definition": known} if known else {}), "source": source, "confirmed_by": None}


def _empty(value: Any) -> bool:
    return value is None or isinstance(value, float) and math.isnan(value) or isinstance(value, str) and not value.strip()


def _records(proj_meta: np.ndarray) -> Iterable[tuple[int, list[Mapping[str, Any]]]]:
    """Each experiment with its records, one per layer."""
    for site in np.ravel(proj_meta):
        rd = np.asarray(site["rd"], dtype=object)
        rd = rd if rd.ndim == 2 else rd.reshape(1, -1)
        for i, exp_id in enumerate(np.ravel(site["ExpGroup"])[:rd.shape[1]]):
            yield int(exp_id), [r for r in rd[:, i] if r is not None]


def _rows_of(act: Any) -> int:
    return np.shape(act)[0] if np.ndim(act) == 2 and np.shape(act)[1] > 1 else 0


def _has_data(value: Any) -> bool:
    a = np.asarray(value)
    return a.dtype.kind in "fiub" and a.size > 1 and not (a.dtype.kind == "f" and np.isnan(a).all())


def _single(record: Mapping[str, Any], name: str) -> float | None:
    value = np.ravel(record[name]) if name in record else ()
    return float(value[0]) if len(value) == 1 and np.asarray(value).dtype.kind in "fiu" and np.isfinite(value[0]) else None


def dataset_facts(new: NewMetafile, proj_meta: np.ndarray | None = None, terms: Mapping[str, str] | None = None) -> dict[str, dict[str, Any]]:
    """What is known about a merged dataset: ``{path: {value, source, confirmed_by}}``, and ``definition`` for a term that has one.

    After ``new.read``; what only the finished ``proj_meta`` says (time points, data, rates) is missing without it.
    ``terms``: names of definitions, in lower case, and what they are called, such as ``{'saline': 'saline@1'}``.
    """
    log_, file, ids = "ExpLog", "merged dataset", new.exp_ids
    table, rows = new.chosen_log, {}
    for i, e in enumerate(np.asarray(table["expid"]).astype(np.int64).tolist()):
        rows.setdefault(e, i)
    code_of = {int(e): new.code_name(a) for a in new.acodes for e in new.codes[a]}
    facts = {"project": _fact(new.project, log_)}
    if new.chosen_types:
        facts["kind"] = _fact(_KINDS[proj_meta_exp_type(new.chosen_types).exp_type], "types of the files in the merged dataset")
    for a in new.acodes:
        if about := " ".join(new.descriptions.get(f"{a:g}", "").split()):
            facts[f"groups.{new.code_name(a)}"] = _fact(about, f"{log_}, description of the exp group code")
    for f in new.fields:
        facts[f"fields.{f.name}"] = _fact(f.meaning, f"{log_}, field of the project")

    recordings: dict[int, dict[str, Any]] = {}
    for e in ids:
        i = rows[e]
        recordings[e] = {"mouse": text_of(table["animalid"][i]), "site": int(table["siteid"][i]), "code": code_of[e],
                         "date": text_of(table["stackdate"][i])[:10], "location": text_of(table["location"][i]),
                         "channels": channels_text(new.imaging.get(e, ())),
                         "fields": {f.name: v for f in new.fields if not _empty(v := new.values.get(e, {}).get(f.name))}}
        strain = text_of(table["strain"][i])
        if strain:
            facts.setdefault(f"mice.{recordings[e]['mouse']}.strain", _fact(strain, log_))
    for a in new.acodes:
        for channel, label in new.labels.get(f"{a:g}", {}).items():
            facts[f"groups.{new.code_name(a)}.{channel}"] = _fact(label, f"{log_}, channels of the exp group code")

    if proj_meta is not None:
        data: Counter[str] = Counter()
        units: dict[int, int] = {}
        rates: dict[str, set[float]] = {"frame_rate_hz": set(), "trace_rate_hz": set()}
        own = {f.name for f in new.fields}
        for e, layers in _records(proj_meta):
            about = recordings.get(e)
            if about is None or not layers:
                continue
            first = layers[0]
            if (time := _single(first, _TIME)) is not None:
                about["fields"][_TIME] = time
            for name in first:
                other = (name in _TRACES or name not in DATASET_FIELDS) and name not in own and name != _TIME and not name.startswith("median_act")
                if _rows_of(first[name]) if _ACT.fullmatch(name) else other and _has_data(first[name]):
                    data[name] += 1
            if n := sum(max((_rows_of(r[k]) for k in r if _ACT.fullmatch(k)), default=0) for r in layers):
                units[about["site"]] = max(n, units.get(about["site"], 0))
            for name, found in rates.items():
                if (rate := _single(first, name)) is not None:
                    found.add(float(f"{rate:.4g}"))
        for name, n in data.items():
            facts[f"variables.{name}"] = _fact(f"in {n} of {_count(len(ids), 'experiment')}", file, "act" if _ACT.fullmatch(name) else name, terms)
        if units:
            facts["units"] = _fact({str(s): n for s, n in units.items()}, f"{file}, rows of act in each site")
        for name, found in rates.items():
            if found:
                facts[name] = _fact(sorted(found), file)
    for e, about in recordings.items():
        facts[f"recordings.{e}"] = _fact(about, f"{log_} and {file}")
    if treatment := _treatment([f.name for f in new.fields]):
        for name in sorted({str(a["fields"][treatment]) for a in recordings.values() if treatment in a["fields"]}):
            facts[f"conditions.{name}"] = _fact(name, f"{log_}, field {treatment}", name, terms)
    if new.left_out:
        facts["left_out"] = _fact(list(new.left_out), "chosen when the file was made")
    return facts


def _treatment(names: Sequence[str]) -> str:
    return next((n for t in TREATMENTS for n in names if n.casefold() == t), "")


# ---------------------------------------------------------------------- the text
def _below(facts: Mapping[str, Any], path: str) -> dict[str, dict[str, Any]]:
    return {k[len(path) + 1:]: f for k, f in facts.items() if k.startswith(path + ".")}


def _counted(values: Iterable[str], of: Callable[[int], str]) -> str:
    """``Tlx3-Cre (9 mice), PV-Cre (1 mouse)``, the most frequent first."""
    return ", ".join(f"{v or 'not stated'} ({of(n)})" for v, n in Counter(values).most_common())


def _time_text(value: Any) -> str:
    return "not stated" if _empty(value) else show_value(value)


def _design(recordings: Mapping[str, Mapping[str, Any]], names: Sequence[str]) -> list[tuple[list[str], int, int]]:
    """Rows of the table: time point and the other fields, mice, experiments. Time points that follow each other and are the
    same in everything else, with the same mice, share a row."""
    groups: dict[tuple, list[str]] = {}
    for about in recordings.values():
        f = about["fields"]
        key = (f.get(_TIME), *("" if _empty(f.get(n)) else show_value(f[n]) for n in names))
        groups.setdefault(key, []).append(about["mouse"])
    order = sorted(groups, key=lambda k: (k[0] is None, k[0] if k[0] is not None else 0, [not t for t in k[1:]], k[1:]))
    rows: list[list[Any]] = []  # first and last time point, fields, mice, number of experiments
    for key in order:
        mice, n = set(groups[key]), len(groups[key])
        before = next((r for r in reversed(rows) if r[2] == key[1:]), None)
        if before and key[0] is not None and before[1] is not None and key[0] == before[1] + 1 and before[3] == mice:
            before[1], before[4] = key[0], before[4] + n
        else:
            rows.append([key[0], key[0], key[1:], mice, n])
    return [([_time_text(a) if a == b else f"{_time_text(a)}-{_time_text(b)}", *rest], len(mice), n) for a, b, rest, mice, n in rows]


def _table(recordings: Mapping[str, Mapping[str, Any]], names: Sequence[str], most: int) -> list[str]:
    timed = any(_TIME in a["fields"] for a in recordings.values())
    if not timed and not names:
        return []
    rows = _design(recordings, names)
    if len(rows) > most:
        rows, more = rows[:most], len(rows) - most
    else:
        more = 0
    if not rows:
        return []
    cells = [["time point", *names, "mice", "exp."], *([*r, str(m), str(n)] for r, m, n in rows)]
    if not timed:
        cells = [c[1:] for c in cells]
    widths = [max(map(len, column)) for column in zip(*cells)]
    lines = ["Design"] + [" " + "  ".join(c.ljust(w) for c, w in zip(line, widths)).rstrip() for line in cells]
    return lines + ([f" ... and {_count(more, 'more row')}"] if more else [])


def _not_stated(recordings: Mapping[str, Mapping[str, Any]], names: Sequence[str], treatment: str, strains: int, mice: int) -> list[str]:
    def without(name: str) -> int:
        return sum(name not in a["fields"] for a in recordings.values())

    out = []
    for name in (_TIME, *names):
        n = without(name)
        if n == len(recordings):
            out.append(f"{'time point' if name == _TIME else name} of all experiments")
        elif n and name in (_TIME, treatment):  # other fields can belong to some experiments only, such as a dose
            out.append(f"{'time point' if name == _TIME else name} of {_count(n, 'experiment')}")
    return out + ([f"strain of {_mice(mice - strains)}"] if strains < mice else [])


def _days(recordings: Iterable[Mapping[str, Any]]) -> str:
    days = []
    for about in recordings:
        try:
            days.append(datetime.datetime.strptime(about["date"], "%d.%m.%Y").date())
        except ValueError:
            continue
    first, last = (f"{d:%d.%m.%Y}" for d in (min(days), max(days))) if days else ("", "")
    return first if first == last else f"{first} to {last}"


def _data_line(facts: Mapping[str, Any], n: int) -> str:
    units = facts["units"]["value"].values() if "units" in facts else ()
    parts = []
    for name, fact in sorted(_below(facts, "variables").items(), key=lambda item: not _ACT.fullmatch(item[0])):
        notes = [fact["definition"]] if "definition" in fact else []
        if _ACT.fullmatch(name) and units:
            notes.append(f"{min(units):,} ROIs in every site" if min(units) == max(units) else
                         f"{sum(units):,} ROIs, {min(units):,} to {max(units):,} in a site")
        have = int(fact["value"].split()[1])
        if have < n:
            notes.append(f"{have} of {n} experiments")
        parts.append(name + (f" ({', '.join(notes)})" if notes else ""))
    return ", ".join(parts)


def dataset_text(facts: Mapping[str, Mapping[str, Any]], most_rows: int = _ROWS, lists: bool = True, short: bool = False,
                 defined: bool = False) -> str:
    """The description for people. It begins with two lines that say what it is.

    ``most_rows`` of the table; ``lists``: name the mice and experiments, not only their number; ``short``: only how many of what;
    ``defined``: the installation has definitions, so say which treatments have none.
    """
    project, recordings = facts["project"]["value"], {k: f["value"] for k, f in _below(facts, "recordings").items()}
    abouts, mice = list(recordings.values()), sorted({a["mouse"] for a in recordings.values()})
    fields = list(_below(facts, "fields"))
    treatment = _treatment(fields)
    treatments = Counter(str(a["fields"][treatment]) for a in abouts if treatment in a["fields"])
    main = [t for t, _ in treatments.most_common() if t.casefold() not in NO_TREATMENT]
    kind = facts["kind"]["value"] if "kind" in facts else ""
    head = f"{kind} recordings of {_mice(len(mice))}".strip()
    if main and not short:
        head += ": " + ", ".join(main[:4]) + (f" and {len(main) - 4} more" if len(main) > 4 else "")
    names = sorted({a["code"] for a in abouts})
    lines = [head[:1].upper() + head[1:], f"Project {project}, {_count(len({a['site'] for a in abouts}), 'site')}, {_count(len(abouts), 'experiment')}", ""]

    groups = _below(facts, "groups")
    lines.append(f"{EXP_GROUP_CODES}: {', '.join(names)}")
    if not short:
        for name in names:
            mine = [a for a in abouts if a["code"] == name]
            about = groups[name]["value"] if name in groups else "no description"
            about = about if len(about) <= _LONG else about[:_LONG].rstrip() + "..."
            lines.append(f" {name}: {about} ({_mice(len({a['mouse'] for a in mine}))}, {_count(len(mine), 'experiment')})")
            lines += [f"  {path.partition('.')[2]}: {f['value']}" for path, f in groups.items() if path.startswith(name + ".")]
        strains = {k.removesuffix(".strain"): f["value"] for k, f in _below(facts, "mice").items()}
        if strains:
            lines.append("Mouse lines: " + _counted((strains.get(m, "") for m in mice), _mice))
        if any(a["location"] for a in abouts):
            sites = {a["site"]: a["location"] for a in abouts}
            lines.append("Recorded in: " + _counted(sites.values(), lambda n: _count(n, "site")))
        if any(a["channels"] for a in abouts):
            lines.append("Imaging channels: " + "; ".join(sorted({a["channels"] for a in abouts if a["channels"]})))
        if days := _days(abouts):
            lines.append(f"Recorded on: {days}")
        said = [n for n in fields if n != _TIME]
        texts = {n: {show_value(a["fields"][n]) for a in abouts if n in a["fields"]} for n in said}
        columns = [n for n in said if texts[n] and (n == treatment or len(texts[n]) <= _WORDS)]
        if table := _table(recordings, columns, most_rows):
            lines += ["", *table]
            times = [{a["fields"].get(_TIME) for a in abouts if a["mouse"] == m} - {None} for m in mice]
            shared = set.intersection(*times)
            if len(mice) > 1 and shared and all(float(t).is_integer() for t in shared):
                lines.append(f" All {len(mice)} mice have time point{'s' * (len(shared) > 1)} {id_text(map(int, shared))}.")
        lines.append("")
        many = [f"{n} ({len(texts[n])} different values)" for n in said if texts[n] and n not in columns]
        if many:
            lines.append(f"More fields: {', '.join(many)}")
        if data := _data_line(facts, len(abouts)):
            lines.append(f"Data: {data}")
        rates = [f"{'images' if name.startswith('frame') else 'other traces'} {' or '.join(f'{r:g}' for r in facts[name]['value'])}"
                 for name in ("frame_rate_hz", "trace_rate_hz") if name in facts]
        if rates:
            lines.append(f"Rates in Hz: {', '.join(rates)}")
        conditions = _below(facts, "conditions")
        if links := [f"{n} = {f['definition']}" for n, f in conditions.items() if "definition" in f]:
            lines.append(f"Definitions: {', '.join(links)}")
        if defined and (unknown := [n for n, f in conditions.items() if "definition" not in f]):
            lines.append(f"Not defined: {', '.join(unknown)}")
        if missing := _not_stated(recordings, said, treatment, len(strains), len(mice)):
            lines.append(f"Not stated: {', '.join(missing)}")
    left = facts["left_out"]["value"] if "left_out" in facts else []
    ids = list(map(int, recordings))
    lines.append(f"{MICE}: {len(mice)}" + (f" ({', '.join(mice)})" if lists else ""))
    lines.append(f"{EXPERIMENTS}: {len(ids)}" + (f" ({id_text(ids)})" if lists else ""))
    if left:
        lines.append(f"{LEFT_OUT}: {len(left)}" + (f" ({id_text(left)})" if lists else ""))
    return "\n".join(lines)


def split_description(description: str) -> tuple[str, str]:
    """The sentence that somebody wrote, and the part that :func:`dataset_text` wrote; the second is empty if there is none."""
    text = description.replace("\r\n", "\n").strip()
    lines = text.split("\n")
    for i in (0, 2):
        if len(lines) > i + 1 and re.match(r"Project \S+, [\d,]+ sites?, [\d,]+ experiments?$", lines[i + 1]):
            return (lines[0] if i else ""), "\n".join(lines[i:])
    return text, ""
