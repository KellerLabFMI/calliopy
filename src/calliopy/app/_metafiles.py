"""Metafiles of a site without a window: which are described in the ExpLog, their summary, and new ones.

The list is calliope ``04_Calliope/checkMetaFileLog.m``. :class:`NewMetafile` asks for nothing: it returns
what ``24_ProjMeta/generate_proj_meta.m`` prints before each question and takes the answers.

People see a metafile that calliopy makes as a "merged dataset". Its name is ``<project>_M<number>.h5``; what is in it
is written in its description in the ExpLog.
"""

from __future__ import annotations

import logging
import os
import re
import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from .. import explog as _explog
from ..data import LOAD_EXP_DEFERRED_FTYPES, list_file_types
from ..io import load_ach_chans, load_metafile, save_h5
from ..projmeta import (
    align_aux_channels,
    generate_proj_meta,
    pm_info,
    proj_meta_selection,
    project_acodes,
)
from ..protect import DELETE
from ._fields import ExperimentField, Values, for_dataset, missing_values, read_fields, read_values
from ._session import code_name, code_number, exp_group_codes, text_of
from ._site import SaveReport

if TYPE_CHECKING:
    from ._channels import Channel
    from ._session import CalliopySession
    from ._site import Site

__all__ = ["DESCRIBED", "NOT_DESCRIBED", "NO_FILE", "PLACES", "Metafile", "MetafileList", "NewMetafile", "contents", "count_new",
           "first_description", "list_metafiles", "metafile_dir", "next_dataset_name", "projects_to_read", "read_metafile",
           "save_summary", "without_video"]

log = logging.getLogger(__name__)

DESCRIBED, NOT_DESCRIBED, NO_FILE = "described", "not described", "no file"
"""State of a metafile: MATLAB's ``status`` 0, 1 and -1."""

PLACES = ("recordinglocation", "stimulationlocation", "paradigm", "marker")
"""Fields that offer the values in use."""

NO_SUMMARY = "Load the file first to get a summary of it here"
NOT_READ = (*LOAD_EXP_DEFERRED_FTYPES, "sec.eye", ".run", ".vid", ".vid2", ".vid3")
"""File types from which :func:`calliopy.projmeta.generate_proj_meta` takes nothing."""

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

_CODES, _MICE, _EXPERIMENTS, _LEFT_OUT = "Exp group codes", "Mice", "Experiments", "Left out"


def _id_text(ids: Iterable[int]) -> str:
    """``10, 20-23``."""
    parts: list[list[int]] = []
    for i in sorted(ids):
        if parts and i == parts[-1][1] + 1:
            parts[-1][1] = i
        else:
            parts.append([i, i])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in parts)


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
    """Read back the lines that :meth:`NewMetafile.description` wrote; None for a file described in another way."""
    lines = dict(m.groups() for m in re.finditer(r"^([A-Z][a-z ]+): (.*?)\s*$", description, re.MULTILINE))
    counts = [re.match(r"(\d+)(?: \((.*)\))?$", lines.get(key, "")) for key in (_MICE, _EXPERIMENTS)]
    if not all(counts) or _CODES not in lines:
        return None
    left_out = re.match(r"\d+ \((.*)\)$", lines.get(_LEFT_OUT, ""))
    ids = _ids(counts[1][2]) if counts[1][2] else set()
    if len(ids) != int(counts[1][1]):  # without the list, or changed by hand: nothing can be said about new ones
        ids = set()
    return Contents(tuple(map(code_number, lines[_CODES].split(","))), int(counts[0][1]), int(counts[1][1]),
                    frozenset(ids | (_ids(left_out[1]) if left_out and ids else set())))


@dataclass
class Metafile:
    """One entry of the list. ``values``: ``projectid``, ``description`` and :data:`PLACES`. ``new``: experiments that
    have one of its exp group codes now and did not when it was made (:func:`count_new`)."""

    name: str
    state: str
    values: dict[str, str]
    new: int = 0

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
        return " - ".join([self.name, ", ".join(what), self.values["description"].split("\n", 1)[0].strip()])


def projects_to_read(site: Site, files: Iterable[Metafile]) -> list[str]:
    """Projects of merged datasets whose experiments have not been read yet; :meth:`Site.fetch_project` reads them."""
    names = {f.values["projectid"] for f in files if f.state != NO_FILE and (c := f.contents) and c.known}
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
        if f.state == NO_FILE or c is None or not c.known:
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
    files = [Metafile(name, NOT_DESCRIBED, {**dict.fromkeys(columns[1:], ""), "projectid": project})
             for name, project in undocumented_metafiles(stored, [r["metadataname"] for r in rows], ids).items()
             if project in mine]
    for row in rows:
        if row["projectid"] in mine:
            name = row.pop("metadataname")
            files.append(Metafile(name, DESCRIBED if name in stored else NO_FILE, row))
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


def read_metafile(site: Site, name: str) -> np.ndarray:
    """The ``proj_meta`` of a metafile (MATLAB ``LoadMetaButtonPushed``); its summary is logged and saved."""
    proj_meta = load_metafile(metafile_dir(site) / name)
    save_summary(site, name, proj_meta)
    return proj_meta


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

    ``codes`` are the exp group codes of the project with their ExpIDs, ``descriptions`` what they stand for. After
    :meth:`read`, ``file_types`` can be chosen and ``not_read`` cannot; after :meth:`align`, ``channels`` are the aux
    channels of all experiments. ``name`` is the name of the file, after :meth:`register`. ``no_notes`` says why it has no
    lab notes if they could not be read, after :meth:`generate`. ``fields`` are the fields and
    ``imaging`` the imaging channels of the experiments, after :meth:`read`.
    """

    def __init__(self, site: Site, project: str):
        self.site, self.project = site, project
        self.exp_log = _explog.as_exp_log(site.exp_log_of_project(project))
        self.codes: dict[float, np.ndarray] = project_acodes(self.exp_log, project)
        self.descriptions = {c.code: c.description for c in exp_group_codes(site, project)}
        self.acodes: list[float] = []
        self.left_out: list[int] = []
        self.file_types: list[str] = []
        self.not_read: list[str] = []
        self.channels: list[str] = []
        self.name, self.uuid = "", str(uuid.uuid4())
        self.no_notes = ""
        self.fields: list[ExperimentField] = []
        self.imaging: dict[int, tuple[Channel, ...]] = {}
        self._values: Values = {}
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
        found = {t for e in sel.exp_ids[:, 1] for t in list_file_types(int(e), self.site.raw_data_dir, el)
                 if not t.endswith(DELETE)}
        self.file_types = sorted(t for t in found if t not in NOT_READ)
        self.not_read = sorted(t for t in found if t in NOT_READ)
        self._read_channels()
        self.fields = read_fields(self.site, self.project)
        self._values = read_values(self.site, self.project, self.fields)
        self._labels = []
        if any(".lvd" in t for t in found):
            stacks = np.asarray(el["stackid"]).astype(np.int64)
            for stack in sel.stack_ids[:, 2]:
                row = int(np.flatnonzero(stacks == stack)[0])
                folder = self.site.raw_data_dir / str(el["pi"][row]) / str(el["animalid"][row])
                self._labels.append(load_ach_chans(folder / f"S1-T{int(stack)}.ach"))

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
        return [f"{name}: ExpID {_id_text(ids)}" if len(ids) < len(self.exp_ids) else f"{name}: all of them"
                for name, ids in missing_values(self.fields, self._values, self.exp_ids)]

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

    def suggested(self) -> tuple[list[str], list[str]]:
        """File types and channels that MATLAB advises: all but the images themselves, no shutter and frame signals."""
        return ([t for t in self.file_types if not t.endswith((".bin", ".wid"))],
                [c for c in self.channels if not re.search("shutter|framegalvo", c, re.IGNORECASE)])

    def description(self, purpose: str, summary: str = "") -> str:
        """The text for the ExpLog: what the file is for, what is in it (:func:`contents` reads that), and ``summary``."""
        mice = sorted({str(a) for a in self._selection.animal_ids})
        codes = ", ".join(map(self.code_name, self.acodes))
        many = f"{_EXPERIMENTS}: {len(self.exp_ids)}"
        lines = [f"{_CODES}: {codes}", f"{_MICE}: {len(mice)} ({', '.join(mice)})", f"{many} ({_id_text(self.exp_ids)})"]
        if self.left_out:
            lines.append(f"{_LEFT_OUT}: {len(self.left_out)} ({_id_text(self.left_out)})")
        head = " ".join(purpose.split())
        short = [f"{_CODES}: {codes}", f"{_MICE}: {len(mice)}", many]
        texts = ["\n".join([head, "", *lines, "", summary.strip()]), "\n".join([head, "", *lines]), "\n".join([head, "", *short])]
        return next((t.strip() for t in texts if len(t) <= MAX_DESCRIPTION), texts[-1])

    def register(self, purpose: str, proj_meta: np.ndarray | None = None) -> SaveReport:
        """Get the name: ``create_merged_dataset`` of ``Site.saves`` gives the next number and saves the description with it.

        Its form: ``projectid``, ``description`` and ``uuid``, the one inside the file; the same one always gets the same
        name. Without ``proj_meta`` it is only checked whether that would work. A site without that function gets the next
        number in the folder.
        """
        save = self.site.save_function("create_merged_dataset")
        if save is None:
            folder = metafile_dir(self.site)
            name = next_dataset_name(self.project, os.listdir(folder) if folder.is_dir() else [])
            report = SaveReport([name], warnings=[f"{name} has no description in the ExpLog"], saved=proj_meta is not None, name=name)
        else:
            summary = "" if proj_meta is None else pm_info(proj_meta).text
            form = {"projectid": self.project, "description": self.description(purpose, summary), "uuid": self.uuid}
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

    def generate(self, file_types: Sequence[str], channels: Sequence[str], downsample: bool = False) -> np.ndarray:
        """The ``proj_meta`` (:func:`calliopy.projmeta.generate_proj_meta`)."""
        return generate_proj_meta(
            self.project, self.acodes, exp_log=self._chosen, adata_dir=self.site.adata_dir, raw_data_dir=self.site.raw_data_dir,
            file_types=list(file_types), chans_to_include=[self.channels.index(c) for c in channels],
            channel_resolution=self._answers, downsample_behavior=downsample, uuid=self.uuid, channels=self.imaging,
            lab_notes=self._lab_notes(),
            exp_fields=for_dataset(self.fields, self._values, self.exp_ids),
            filtered_exp_log=bool(self.left_out))

    def save(self, proj_meta: np.ndarray) -> None:
        """Save it as :attr:`name`, and its summary. Never replaces a file."""
        folder = metafile_dir(self.site)
        folder.mkdir(exist_ok=True)
        if (folder / self.name).exists():
            raise FileExistsError(f"{self.name} exists already")
        save_h5(folder / self.name, {"proj_meta": proj_meta})
        save_summary(self.site, self.name, proj_meta)
