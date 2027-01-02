"""Metafiles of a site without a window: which are described in the ExpLog, their summary, and new ones.

The list is calliope ``04_Calliope/checkMetaFileLog.m``. :class:`NewMetafile` asks for nothing: it returns
what ``24_ProjMeta/generate_proj_meta.m`` prints before each question and takes the answers.

People see a metafile that calliopy makes as a "merged dataset". Its name is ``<project>_M<number>.h5``; what is in it
is written in its description in the ExpLog.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import stat
import uuid
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from .. import explog as _explog
from ..data import list_file_types
from ..io import load_ach_chans, save_h5
from ..io._guard import changing
from ..projmeta import (
    align_aux_channels,
    assign_aux_method,
    generate_proj_meta,
    pm_info,
    proj_meta_exp_type,
    proj_meta_selection,
    project_acodes,
)
from ..protect import DELETE, check_write
from ._describe import (
    EXP_GROUP_CODES,
    EXPERIMENTS,
    LEFT_OUT,
    MICE,
    dataset_facts,
    dataset_text,
    id_text,
    split_description,
)
from ._fields import ExperimentField, Values, for_dataset, missing_values, read_fields, read_values
from ._session import code_name, code_number, exp_group_codes, text_of
from ._site import SaveReport
from ._stage import NOTHING, REGISTERED, ROIS, Z_STACK, Stages

if TYPE_CHECKING:
    from ._channels import Channel
    from ._session import CalliopySession
    from ._site import Site

__all__ = ["DELETED", "DELETED_BUT_THERE", "DESCRIBED", "NOT_DESCRIBED", "NO_FILE", "PLACES", "FileState", "Metafile", "MetafileList",
           "NewMetafile", "check_deletion", "contents", "count_new", "delete_metafile", "file_state", "first_description", "list_metafiles", "metafile_dir", "next_dataset_name", "projects_to_read", "save_summary", "without_video"]

log = logging.getLogger(__name__)

DESCRIBED, NOT_DESCRIBED, NO_FILE = "described", "not described", "no file"
"""State of a metafile: MATLAB's ``status`` 0, 1 and -1."""
DELETED, DELETED_BUT_THERE = "deleted", "deleted, file still there"
"""The ExpLog says that it was deleted. In the second state deleting the file failed, or somebody has copied it back."""

RECORD = ("madeby", "madeat", "deletedby", "deletedat", "deletereason", "deletedsha256", "supersededby")
"""What the ExpLog records about a merged dataset. Not every ExpLog has these columns."""

PLACES = ("recordinglocation", "stimulationlocation", "paradigm", "marker")
"""Fields that offer the values in use."""

NO_SUMMARY = "No summary was saved with this file"
_OPTIONAL = (".vrd", ".eye", ".eyeR", ".ton", "owl.avi")
"""File types that can be left out. Apart from these and the needed ones, nothing goes into a merged dataset
(:func:`calliopy.projmeta.generate_proj_meta`)."""
_CAMERAS = (".eye", ".eyeR", ".ton")
"""Without imaging data there are no frame times, and nothing from these files goes into a merged dataset."""
_IMAGES = re.compile(r"\d*\.(?:bin|wid|roi)")

NOTES_NOT_READ = "The lab notes could not be read when this file was made"
"""In ``lab_notes``, so that nobody takes it for a mouse without notes."""

_CAMERA_FIELDS = {"pupil_diam": ".eye", "pupil_diamR": ".eyeR", "lick": ".ton"}


def without_video(proj_meta: np.ndarray) -> list[str]:
    """The experiments whose fields from a chosen camera file are empty, one text per type of file."""
    missing: dict[str, list[str]] = {}
    for site in np.ravel(proj_meta):
        for exp_id, rd in zip(np.ravel(site.get("ExpGroup", ())), np.atleast_2d(site["rd"])[0], strict=False):
            for name, ending in _CAMERA_FIELDS.items():
                if name in rd and not np.size(rd[name]):
                    missing.setdefault(ending, []).append(str(int(exp_id)))
    return [f"{ending}: ExpID {', '.join(ids)}" for ending, ids in missing.items()]


# ---------------------------------------------------------------------- name and description of a merged dataset
def next_dataset_name(project: str, names: Iterable[str]) -> str:
    """``<project>_M<number>.h5`` with the number after the highest one in ``names``, at least 1."""
    numbers = [int(m[1]) for n in names if (m := re.fullmatch(rf"{re.escape(project)}_M(\d{{4,}})\.(?:h5|mat)", n, re.IGNORECASE))]
    return f"{project}_M{max(numbers, default=0) + 1:04d}.h5"


MAX_DESCRIPTION = 5000
"""Characters that the description of a merged dataset can have."""
MAX_PURPOSE = 500
"""Characters of the sentence that says what it is for."""

def _ids(text: str) -> set[int]:
    return {i for a, b in re.findall(r"(\d+)(?:-(\d+))?", text) for i in range(int(a), int(b or a) + 1)}


@dataclass(frozen=True)
class Contents:
    """What the description of a merged dataset says is in it. ``codes`` without the project. ``known``: its experiments and those that were left out."""

    codes: tuple[str, ...]
    mice: int
    experiments: int
    known: frozenset[int]


def contents(description: str) -> Contents | None:
    """Read back the lines that :func:`calliopy.app._describe.dataset_text` wrote; None for a file described in another way."""
    lines = dict(m.groups() for m in re.finditer(r"^([A-Z][a-z ]+): (.*?)\s*$", description, re.MULTILINE))
    counts = [re.match(r"(\d+)(?: \((.*)\))?$", lines.get(key, "")) for key in (MICE, EXPERIMENTS)]
    if not all(counts) or EXP_GROUP_CODES not in lines:
        return None
    left_out = re.match(r"\d+ \((.*)\)$", lines.get(LEFT_OUT, ""))
    ids = _ids(counts[1][2]) if counts[1][2] else set()
    if len(ids) != int(counts[1][1]):  # without the list, or changed by hand: nothing can be said about new ones
        ids = set()
    return Contents(tuple(map(code_number, lines[EXP_GROUP_CODES].split(","))), int(counts[0][1]), int(counts[1][1]),
                    frozenset(ids | (_ids(left_out[1]) if left_out and ids else set())))


@dataclass
class Metafile:
    """One entry of the list. ``values``: ``projectid``, ``description`` and :data:`PLACES`. ``new``: experiments that
    have one of its exp group codes now and did not when it was made (:func:`count_new`). ``record``: who made and who
    deleted it, :data:`RECORD`. ``locked``: nobody can change or delete the file, because a posting or a paper uses it."""

    name: str
    state: str
    values: dict[str, str]
    new: int = 0
    record: dict[str, str] = field(default_factory=dict)
    locked: bool = False

    @property
    def history(self) -> str:
        """Who made it, who deleted it and why, and whether it is locked."""
        r, lines = {**dict.fromkeys(RECORD, ""), **self.record}, []
        if r["madeby"]:
            lines.append(f"Made by {r['madeby']}{_on(r['madeat'])}.")
        if r["deletedat"]:
            lines.append(f"Deleted by {r['deletedby']}{_on(r['deletedat'])}: {r['deletereason'].rstrip('.')}."
                         + (f" Superseded by {r['supersededby']}." if r["supersededby"] else ""))
        elif self.locked:
            lines.append("A posting or a paper uses this file, so it cannot be changed or deleted. To change the data, make a new merged dataset.")
        return " ".join(lines)

    @property
    def contents(self) -> Contents | None:
        return contents(self.values["description"])

    @property
    def text(self) -> str:
        """The name, and for a merged dataset what is in it and what it is for."""
        c = self.contents
        if c is None:
            return self.name
        codes = ", ".join(code_name(self.values["projectid"], code) for code in c.codes)
        what = [f"{'codes' if len(c.codes) > 1 else 'code'} {codes}", f"{c.mice} {'mice' if c.mice != 1 else 'mouse'}",
                f"{c.experiments} experiment{'s' * (c.experiments != 1)}"]
        return " - ".join(filter(None, [self.name, ", ".join(what), self.purpose]))

    @property
    def purpose(self) -> str:
        """What it is for in one line, else its treatments; for a file that people described, the first line of that."""
        purpose, rest = split_description(self.values["description"])
        return purpose.strip().split("\n", 1)[0].strip() or rest.split("\n", 1)[0].partition(": ")[2]

    @property
    def cells(self) -> tuple[str, str, str, str, str]:
        """Its line in the table: name, codes, number of mice and of experiments, and what it is for."""
        c = self.contents
        if c is None:
            return self.name, "", "", "", self.purpose if self.state != NOT_DESCRIBED else ""
        return self.name, ", ".join(code_name(self.values["projectid"], code) for code in c.codes), str(c.mice), str(c.experiments), self.purpose


def _on(day: str) -> str:
    """`` on 31.12.2026`` for an ISO date."""
    m = re.match(r"(\d{4})-(\d\d)-(\d\d)", day)
    return f" on {m[3]}.{m[2]}.{m[1]}" if m else ""


def projects_to_read(site: Site, files: Iterable[Metafile]) -> list[str]:
    """Projects of merged datasets whose experiments have not been read yet; :meth:`Site.fetch_project` reads them."""
    names = {f.values["projectid"] for f in files if f.state == DESCRIBED and (c := f.contents) and c.known}
    return sorted(p for p in names if site.reads_parts and _kept(site, p) is None)


def _kept(site: Site, project: str):
    tables = (site.kept_project(project, contains) for contains in (True, False))
    return next((t for t in tables if t is not None), None)


def count_new(site: Site, files: Iterable[Metafile]) -> None:
    """Fill ``new`` of the merged datasets, from the projects that have been read."""
    codes: dict[str, dict[float, np.ndarray]] = {}
    for f in files:
        project, c = f.values["projectid"], f.contents
        f.new = 0
        if f.state != DESCRIBED or c is None or not c.known:
            continue
        if project not in codes:
            table = _kept(site, project) if site.reads_parts else site.exp_log()
            codes[project] = {} if table is None else project_acodes(table, project)
        now = {int(e) for code, ids in codes[project].items() if f"{code:g}" in c.codes for e in ids}
        f.new = len(now - c.known)


@dataclass
class MetafileList:
    """The metafiles of a user, the user's projects, and the values in use for :data:`PLACES`."""

    files: list[Metafile] = field(default_factory=list)
    projects: list[str] = field(default_factory=list)
    menus: dict[str, list[str]] = field(default_factory=dict)


def metafile_dir(site: Site) -> Path:
    """Folder of the metafiles in the adata."""
    return site.adata_dir / "_metaData"


def list_metafiles(session: CalliopySession, user: str) -> MetafileList:
    """Metafiles of the user's projects, in the folder or described in the ExpLog, by name."""
    from ..explog import get_exp_log_metadata_files, get_exp_log_projects, undocumented_metafiles

    folder = metafile_dir(session.site)
    stored = set(os.listdir(folder)) if folder.is_dir() else set()
    if not folder.is_dir():
        log.warning("there is no folder %s", folder)
    table = session._query(get_exp_log_metadata_files)
    projects = session._query(get_exp_log_projects).exp_log_projects
    ids = [text_of(p) for p in projects["projectid"]]
    mine = [p for p, pis in zip(ids, map(text_of, projects["pis"])) if user in pis]
    columns = ("metadataname", "projectid", "description", *PLACES)
    rows = [dict(zip(columns, map(text_of, values))) for values in zip(*(table[c] for c in columns))]
    kept = [c for c in RECORD if c in table]
    records = [dict(zip(kept, map(text_of, values))) for values in zip(*(table[c] for c in kept))] or [{}] * len(rows)
    files = [Metafile(name, NOT_DESCRIBED, {**dict.fromkeys(columns[1:], ""), "projectid": project})
             for name, project in undocumented_metafiles(stored, [r["metadataname"] for r in rows], ids).items()
             if project in mine]
    for row, record in zip(rows, records, strict=True):
        if row["projectid"] in mine:
            name = row.pop("metadataname")
            states = (DELETED_BUT_THERE, DELETED) if record.get("deletedat") else (DESCRIBED, NO_FILE)
            files.append(Metafile(name, states[name not in stored], row, record=record))
    files.sort(key=lambda f: f.name)
    menus = {c: sorted({v for v in map(text_of, table[c]) if v}, key=str.lower) for c in PLACES}
    return MetafileList(files, sorted(mine), menus)


# ---------------------------------------------------------------------- one metafile
def _summary_path(site: Site, name: str) -> Path:
    return metafile_dir(site) / "pm_info" / f"{name.removesuffix('.mat').removesuffix('.h5')}.txt"


def first_description(site: Site, name: str) -> str:
    """What the description of a new entry begins with (MATLAB ``MetaDocButtonPushed``): with the summary, if there is one."""
    try:
        summary = _summary_path(site, name).read_text(encoding="utf-8", errors="replace").rstrip()
    except OSError:
        summary = NO_SUMMARY
    return f"Description of experiment: \n\n{summary}"


def save_summary(site: Site, name: str, proj_meta: np.ndarray) -> bool:
    """Write the text of :func:`calliopy.projmeta.pm_info` beside the metafiles, as MATLAB does; False if that failed.

    The metafile can be used without it, so a failure is only logged.
    """
    path = _summary_path(site, name)
    try:
        text = pm_info(proj_meta).text
        if path.is_file() and path.read_text(encoding="utf-8", errors="replace").split() == text.split():
            return True
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except Exception as err:  # noqa: BLE001 - whatever is unusual in the metafile
        log.warning("the summary of %s was not saved: %s", name, err)
        return False
    return True


# ---------------------------------------------------------------------- deleting one
class FileState(NamedTuple):
    """The content of a file (``sha256``), and size and time that it had then."""

    sha256: str
    size: int
    time_ns: int


def _the_file(site: Site, name: str) -> Path:
    """The path of the metafile ``name``. Nothing else can be deleted: no other folder, no link, no other kind of file."""
    path = metafile_dir(site) / name
    if re.search(r"[\\/:]", name) or not name.lower().endswith((".h5", ".mat")):
        raise ValueError(f"{name} is not the name of a metafile")
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"{name} is not a file")
    return path


def file_state(site: Site, name: str) -> FileState:
    """Read the metafile ``name`` as a whole for its SHA-256."""
    path = _the_file(site, name)
    before = path.stat()
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    now = path.stat()
    if (before.st_size, before.st_mtime_ns) != (now.st_size, now.st_mtime_ns):
        raise RuntimeError(f"{name} is being changed by another program. Try again later")
    return FileState(sha, now.st_size, now.st_mtime_ns)


def check_deletion(site: Site, file: Metafile) -> tuple[FileState, SaveReport]:
    """Whether the metafile may be deleted, before anybody is asked for a reason.

    ``delete_metafile`` of ``Site.saves`` says so, with the form ``metadataname`` and ``sha256``, as a check.
    """
    check_write(_the_file(site, file.name))
    now = file_state(site, file.name)
    if file.state == DELETED_BUT_THERE:
        same = now.sha256 == file.record.get("deletedsha256", "").lower()
        return now, SaveReport([file.name]) if same else SaveReport(errors=[
            f"{file.name} is not the file that was deleted: its content is different. It was left as it is"])
    if file.state != DESCRIBED:
        return now, SaveReport(errors=[f"{file.name} has no entry in the ExpLog. Describe it first, so that its entry stays"])
    return now, site.save_function("delete_metafile")({"metadataname": file.name, "sha256": now.sha256}, dry_run=True)


def delete_metafile(site: Site, file: Metafile, checked: FileState, why: Mapping[str, str]) -> SaveReport:
    """Mark the metafile as deleted in the ExpLog, then delete the file. Its entry and its summary stay.

    ``checked`` is from :func:`check_deletion`; a file that has changed since then stays. ``why``: ``reason``, and
    ``supersededby`` (a name, or empty). They go to ``delete_metafile`` of ``Site.saves`` with ``metadataname`` and
    ``sha256``. If the file cannot be deleted after that, its state is :data:`DELETED_BUT_THERE`, and calling this
    again deletes only the file.
    """
    def path_of_same() -> Path:
        path = _the_file(site, file.name)
        now = path.stat()
        if (now.st_size, now.st_mtime_ns) != checked[1:]:
            raise RuntimeError(f"{file.name} was changed meanwhile. The file was not deleted")
        check_write(path)
        return path

    with changing():
        path_of_same()
        if file.state != DELETED_BUT_THERE:
            report = site.save_function("delete_metafile")(
                {"metadataname": file.name, "sha256": checked.sha256, "reason": why["reason"], "supersededby": why.get("supersededby", "")},
                dry_run=False)
            if report.errors or not report.saved:
                return report
        try:
            path_of_same().unlink()
        except (OSError, RuntimeError) as err:
            return SaveReport([file.name], errors=[
                f"The ExpLog says now that {file.name} is deleted, but the file is still there: {err}. Select it and delete it again"])
    return SaveReport([f"deleted {file.name}"], saved=True)


# ---------------------------------------------------------------------- a new one
class Experiment(NamedTuple):
    """What helps to choose an experiment for a merged dataset."""

    exp_id: int
    mouse: str
    site_id: int
    date: str
    code: str
    comment: str


class NewMetafile:
    """A new merged dataset (metafile) of ``project``, step by step: :meth:`read`, :meth:`align`, :meth:`generate`,
    :meth:`register`, :meth:`save`.

    ``codes`` are the exp group codes of the project with their ExpIDs, ``descriptions`` what they stand for, ``labels`` what is
    known about their channels. After
    :meth:`read`, ``file_types`` are the types of their files, ``has_images`` says whether they have imaging data, ``blocked`` why some
    of them cannot be in the file, and ``incomplete`` why some have no activity; after :meth:`align`, ``channels`` are the aux
    channels of all experiments. ``name`` is the name of the file, after :meth:`register`. ``no_notes`` says why it has no
    lab notes if they could not be read, after :meth:`generate`. ``fields`` are the fields and
    ``imaging`` the imaging channels of the experiments, after :meth:`read`, and ``values`` what the fields say.
    ``chosen_types`` are the file types of :meth:`generate`.
    """

    def __init__(self, site: Site, project: str):
        self.site, self.project = site, project
        self.exp_log = _explog.as_exp_log(site.exp_log_of_project(project))
        self.codes: dict[float, np.ndarray] = project_acodes(self.exp_log, project)
        codes = exp_group_codes(site, project)
        self.descriptions = {c.code: c.description for c in codes}
        self.labels = {c.code: c.labels or {} for c in codes}
        self.chosen_types: list[str] = []
        self.acodes: list[float] = []
        self.left_out: list[int] = []
        self.file_types: list[str] = []
        self.has_images = False
        self.blocked: dict[int, str] = {}
        self.incomplete: dict[int, str] = {}
        self._types: dict[int, list[str]] = {}
        self.channels: list[str] = []
        self.name, self.uuid = "", str(uuid.uuid4())
        self.no_notes = ""
        self.fields: list[ExperimentField] = []
        self.imaging: dict[int, tuple[Channel, ...]] = {}
        self.values: Values = {}
        self._terms: dict[str, str] | None = None
        self._chosen = self.exp_log
        self._answers: dict[str, Any] = {}
        self._labels: list[list[str]] = []

    @property
    def exp_ids(self) -> list[int]:
        """The chosen experiments, after :meth:`read`."""
        return [int(e) for e in self._selection.exp_ids[:, 1]]

    def code_name(self, acode: float) -> str:
        return code_name(self.project, f"{acode:g}")

    def experiments(self, acodes: Sequence[float]) -> list[Experiment]:
        """The experiments with these codes, by ExpID."""
        code_of = {int(e): self.code_name(a) for a in acodes for e in self.codes[a]}
        el, rows = self.exp_log, {}
        for i, e in enumerate(np.asarray(el["expid"]).astype(np.int64).tolist()):
            if e in code_of:
                rows.setdefault(e, i)
        return [Experiment(e, text_of(el["animalid"][i]), int(el["siteid"][i]), text_of(el["stackdate"][i]), code_of[e],
                           text_of(el["comment"][i])) for e, i in sorted(rows.items())]

    def codes_without(self, acodes: Sequence[float], exp_ids: Iterable[int]) -> list[str]:
        """Those of the codes that none of the experiments has."""
        chosen = set(exp_ids)
        return [self.code_name(a) for a in acodes if chosen.isdisjoint(self.codes[a].tolist())]

    def read(self, acodes: Sequence[float], exp_ids: Iterable[int] | None = None) -> None:
        """Look at the raw files of the experiments with these codes, or only of ``exp_ids`` of them.

        Raises
        ------
        ValueError
            A code has no experiment that was chosen, or experiments have several imaging channels and their code does not say
            what these are.
        """
        self.acodes = [int(a) if float(a).is_integer() else a for a in acodes]
        every = {int(e) for a in acodes for e in self.codes[a]}
        chosen = every if exp_ids is None else every & {int(e) for e in exp_ids}
        if without := self.codes_without(acodes, chosen):
            raise ValueError(f"none of the chosen experiments has the code {' or '.join(without)}")
        self.left_out, self._chosen = sorted(every - chosen), self.exp_log
        if self.left_out:  # everything below follows from the chosen experiments alone
            keep = np.isin(np.asarray(self.exp_log["expid"]).astype(np.int64), sorted(chosen))
            self._chosen = _explog.as_exp_log({k: v[keep] for k, v in self.exp_log.items()})
        el = self._chosen
        self._selection = sel = proj_meta_selection(el, self.project, self.acodes)
        self._types = {e: list_file_types(e, self.site.raw_data_dir, el) for e in self.exp_ids}
        found = {t for types in self._types.values() for t in types if not t.endswith(DELETE)}
        self.file_types = sorted(found)
        self._check()
        if self.blocked:
            return
        self._read_channels()
        self.fields = read_fields(self.site, self.project)
        self.values = read_values(self.site, self.project, self.fields)
        self._labels = []
        if any(".lvd" in t for t in found):
            stacks = np.asarray(el["stackid"]).astype(np.int64)
            for stack in sel.stack_ids[:, 2]:
                row = int(np.flatnonzero(stacks == stack)[0])
                folder = self.site.raw_data_dir / str(el["pi"][row]) / str(el["animalid"][row])
                self._labels.append(load_ach_chans(folder / f"S1-T{int(stack)}.ach"))

    def _folder(self, exp_id: int) -> tuple[str, str]:
        el = self._chosen
        row = int(np.flatnonzero(np.asarray(el["expid"]).astype(np.int64) == exp_id)[0])
        return str(el["pi"][row]), str(el["animalid"][row])

    def _check(self) -> None:
        """Find what would stop :meth:`generate` after a long calculation, or leave the activity out."""
        kinds, self.blocked, self.incomplete = {}, {}, {}
        for e, types in self._types.items():
            kind = proj_meta_exp_type(types).exp_type
            recorded = any(_IMAGES.fullmatch(t.removesuffix(DELETE)) for t in types)
            kinds[e] = "two-photon" if kind == 0 else "widefield" if kind == 4 else "unknown" if recorded else ""
        imaged = [k for k in kinds.values() if k]
        self.has_images = bool(imaged)
        main = max(("two-photon", "widefield"), key=imaged.count)
        folders = {e: self._folder(e) for e in kinds}
        stages = dict(Stages().read(self.site.adata_dir, folders)) if self.site.adata_dir.is_dir() else dict.fromkeys(kinds, NOTHING)
        for e, kind in kinds.items():
            if imaged and not kind:
                self.blocked[e] = "no imaging data, unlike others"
            elif kind == "unknown":
                self.blocked[e] = "there are images, but no .ini or .wii file"
            elif kind and kind != main:
                self.blocked[e] = f"{kind}, while most others are {main}"
            elif kind and (stage := stages.get(e)) in (NOTHING, Z_STACK):
                self.blocked[e] = stage
            elif kind and stage in (REGISTERED, ROIS):
                why = "no ROIs" if stage == REGISTERED else "activity has to be calculated"
                (self.blocked if kind == "widefield" else self.incomplete)[e] = why
        if any(".lvd" in t for t in self.file_types):
            for e, stack in self._selection.stack_ids[:, 1:3].astype(np.int64).tolist():
                folder = self.site.raw_data_dir.joinpath(*folders[e])
                if e not in self.blocked and (gone := [x for x in (".lvd", ".ach") if not (folder / f"S1-T{stack}{x}").is_file()]):
                    self.blocked[e] = " and ".join(f"S1-T{stack}{x}" for x in gone) + " missing"

    @staticmethod
    def _by_reason(found: Mapping[int, str]) -> list[str]:
        reasons = dict.fromkeys(found.values())
        return [f"ExpID {id_text(e for e, why in found.items() if why == reason)}: {reason}" for reason in reasons]

    def blocked_text(self) -> list[str]:
        """``blocked``, one line for each reason."""
        return self._by_reason(self.blocked)

    def incomplete_text(self) -> list[str]:
        """``incomplete``, one line for each reason."""
        return self._by_reason(self.incomplete)

    def _read_channels(self) -> None:
        site, listed, unknown = self.site, {}, {}
        site.forget_codes()
        site.code_channels(self.project)
        for e in self.exp_ids:
            if names := site.unknown_channels(e, listed):
                unknown.setdefault(code_name(self.project, site.code_of(e)), set()).update(names)
        if unknown:
            codes = ", ".join(f"{code} ({' and '.join(sorted(names))})" for code, names in sorted(unknown.items()))
            raise ValueError(f"these exp group codes do not say yet which of their channels is the primary one, and which shows activity: "
                             f"{codes}. Select one experiment of each in the Data tab and press Set exp group code, which asks for it")
        self.imaging = {e: site.channels(e, listed) for e in self.exp_ids}

    def not_filled_in(self) -> list[str]:
        """The fields that some of the chosen experiments have no value for, and which ones."""
        return [f"{name}: ExpID {id_text(ids)}" if len(ids) < len(self.exp_ids) else f"{name}: all of them"
                for name, ids in missing_values(self.fields, self.values, self.exp_ids)]

    def align(self, ask: Callable[[str, list[str]], int | None]) -> None:
        """Find the channels. ``ask(name, known)`` says which of the ``known`` channels ``name`` is, None for a new one."""
        self._answers, self.channels = {}, []
        if self._labels:
            sel = self._selection
            self.channels = align_aux_channels(self._labels, sel.exp_index, sel.unique_stacks, self._answer(ask)).total_chan_list

    def _answer(self, ask):
        def answer(name, known):
            if name not in self._answers:
                self._answers[name] = ask(name, known)
            return self._answers[name]
        return answer

    def type_choices(self) -> tuple[list[str], dict[str, str]]:
        """The file types to begin with, and the reason for each one that cannot be changed (chosen or not).

        What :func:`calliopy.projmeta.generate_proj_meta` needs is always chosen, and what it does not use never is.
        """
        chosen, fixed = [], {}
        for t in self.file_types:
            if t in (".lvd", ".ach") or re.search(r"\.(?:ini|wii)$", t):
                chosen.append(t)
                fixed[t] = "always needed"
            elif _IMAGES.fullmatch(t):
                fixed[t] = "images are not included"
            elif t not in _OPTIONAL:
                fixed[t] = "not used"
            elif t in _CAMERAS and not self.has_images:
                fixed[t] = "only with imaging data"
            elif t == ".vrd" and (without := [e for e, types in self._types.items() if t not in types]):
                fixed[t] = f"missing for ExpID {id_text(without)}"
            else:
                chosen.append(t)
        return chosen, fixed

    def channel_choices(self) -> tuple[list[str], dict[str, str]]:
        """The same for the aux channels: one without a processing step would be left out without a word."""
        chosen, fixed = [], {}
        for c in self.channels:
            if re.search(r"shutter|frame[ _]?galvo", c, re.IGNORECASE):
                fixed[c] = "nothing to analyze"
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # the window says it
                methods = assign_aux_method(c, self.project)
            if not methods or "decodeFrequency" in methods:
                fixed[c] = "no processing step yet"
            else:
                chosen.append(c)
        return chosen, fixed

    @property
    def chosen_log(self) -> Mapping[str, Any]:
        """The ExpLog of the chosen experiments."""
        return self._chosen

    def facts(self, proj_meta: np.ndarray | None = None) -> dict[str, dict[str, Any]]:
        """What is known about it, with the sources (:func:`calliopy.app._describe.dataset_facts`)."""
        if self._terms is None:
            self._terms = {}
            if self.site.definitions is not None:
                try:
                    self._terms = {str(term).casefold(): str(name) for term, name in self.site.definitions().items()}
                except Exception as err:  # noqa: BLE001 - the description is complete without them
                    log.warning("The definitions could not be read: %s", err)
        try:
            return dataset_facts(self, proj_meta, self._terms)
        except Exception as err:
            if proj_meta is None:
                raise
            log.warning("The description says nothing about the data in the file: %s: %s", type(err).__name__, err)  # making it took long
            return dataset_facts(self, None, self._terms)

    def description(self, purpose: str = "", proj_meta: np.ndarray | None = None, most: int = MAX_DESCRIPTION) -> str:
        """``purpose`` (what the file is for, can be empty) and what is in it, in at most ``most`` characters.

        A text that is too long has a shorter table, and then no list of the mice and experiments. There is always room for a
        sentence that somebody adds later.
        """
        facts, head = self.facts(proj_meta), " ".join(purpose.split())
        ways = ({"most_rows": 1000}, {}, {"most_rows": 10}, {"most_rows": 10, "lists": False}, {"short": True, "lists": False})
        texts = (dataset_text(facts, defined=bool(self._terms), **way) for way in ways)
        room = most - MAX_PURPOSE - 2
        text = next((t for t in texts if len(t) <= room), None) or dataset_text(facts, short=True, lists=False)
        return f"{head}\n\n{text}" if head else text

    def register(self, purpose: str, proj_meta: np.ndarray | None = None) -> SaveReport:
        """Get the name: ``create_merged_dataset`` of ``Site.saves`` gives the next number and saves the description with it.

        Its form: ``projectid``, ``description``, ``uuid``, the one inside the file, ``expgroupcodes``, ``expids`` and ``leftout``;
        the same ``uuid`` always gets the same name. Without ``proj_meta`` it is only checked whether that would work. A site
        without that function gets the next number in the folder.
        """
        if len(" ".join(purpose.split())) > MAX_PURPOSE:
            return SaveReport(errors=[f"What the file is for can have {MAX_PURPOSE} characters"])
        save = self.site.save_function("create_merged_dataset")
        if save is None:
            folder = metafile_dir(self.site)
            name = next_dataset_name(self.project, os.listdir(folder) if folder.is_dir() else [])
            report = SaveReport([name], warnings=[f"{name} has no description in the ExpLog"], saved=proj_meta is not None, name=name)
        else:
            form = {"projectid": self.project, "description": self.description(purpose, proj_meta), "uuid": self.uuid,
                    "expgroupcodes": [f"{a:g}" for a in self.acodes], "expids": self.exp_ids, "leftout": list(self.left_out)}
            report = save(form, dry_run=proj_meta is None)
        if proj_meta is not None and report.saved:
            self.name = report.name
        return report

    def _lab_notes(self) -> dict[str, list[str]] | None:
        """The pages about the mice. A lab book that cannot be read does not stop the merged dataset, which then says so."""
        self.no_notes = ""
        if self.site.lab_notes is None:
            return None
        mice = sorted({str(a) for a in self._selection.animal_ids})
        try:
            return {mouse: list(texts) for mouse, texts in self.site.lab_notes(mice).items()}
        except Exception as err:  # noqa: BLE001 - whatever is wrong with the lab book
            self.no_notes = str(err) or type(err).__name__
            log.warning("The lab notes could not be read: %s", self.no_notes)
            return {mouse: [NOTES_NOT_READ] for mouse in mice}

    def generate(self, file_types: Sequence[str], channels: Sequence[str], downsample: bool = False,
                 spike_networks_dir: str | os.PathLike | None = None) -> np.ndarray:
        """The ``proj_meta`` (:func:`calliopy.projmeta.generate_proj_meta`)."""
        self.chosen_types = list(file_types)
        return generate_proj_meta(
            self.project, self.acodes, exp_log=self._chosen, adata_dir=self.site.adata_dir, raw_data_dir=self.site.raw_data_dir,
            file_types=list(file_types), chans_to_include=[self.channels.index(c) for c in channels],
            channel_resolution=self._answers, downsample_behavior=downsample, uuid=self.uuid, channels=self.imaging,
            lab_notes=self._lab_notes(),
            exp_fields=for_dataset(self.fields, self.values, self.exp_ids), spike_networks_dir=spike_networks_dir,
            filtered_exp_log=bool(self.left_out))

    def save(self, proj_meta: np.ndarray, purpose: str = "") -> None:
        """Save it as :attr:`name` with its whole description and the facts behind it, and its summary. Never replaces a file."""
        folder = metafile_dir(self.site)
        folder.mkdir(exist_ok=True)
        if (folder / self.name).exists():
            raise FileExistsError(f"{self.name} exists already")
        facts = self.facts(proj_meta)
        if purpose := " ".join(purpose.split()):
            facts["purpose"] = {"value": purpose, "source": "written by the person who made the file", "confirmed_by": None}
        save_h5(folder / self.name, {"proj_meta": proj_meta, "description": self.description(purpose, proj_meta, 10**9),
                                     "facts": json.dumps(facts, ensure_ascii=False, indent=1)})
        save_summary(self.site, self.name, proj_meta)
