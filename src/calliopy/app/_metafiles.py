"""Metafiles of a site without a window: which are described in the ExpLog, their summary, and new ones.

The list is calliope ``04_Calliope/checkMetaFileLog.m``. :class:`NewMetafile` asks for nothing: it returns
what ``24_ProjMeta/generate_proj_meta.m`` prints before each question and takes the answers.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..data import LOAD_EXP_DEFERRED_FTYPES, list_file_types
from ..io import load_ach_chans, load_metafile, save_h5
from ..projmeta import (
    align_aux_channels,
    generate_proj_meta,
    pm_info,
    proj_meta_filename,
    proj_meta_selection,
    project_acodes,
)
from ..protect import DELETE
from ._session import text_of

if TYPE_CHECKING:
    from ._session import CalliopySession
    from ._site import Site

__all__ = ["DESCRIBED", "NOT_DESCRIBED", "NO_FILE", "PLACES", "Metafile", "MetafileList", "NewMetafile", "first_description",
           "list_metafiles", "metafile_dir", "read_metafile", "save_summary", "without_video"]

log = logging.getLogger(__name__)

DESCRIBED, NOT_DESCRIBED, NO_FILE = "described", "not described", "no file"
"""State of a metafile: MATLAB's ``status`` 0, 1 and -1."""

PLACES = ("recordinglocation", "stimulationlocation", "paradigm", "marker")
"""Fields that offer the values in use."""

NO_SUMMARY = "Load the file first to get a summary of it here"
NOT_READ = (*LOAD_EXP_DEFERRED_FTYPES, "sec.eye", ".run", ".vid", ".vid2", ".vid3")
"""File types from which :func:`calliopy.projmeta.generate_proj_meta` takes nothing."""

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


@dataclass
class Metafile:
    """One entry of the list. ``values``: ``projectid``, ``description`` and :data:`PLACES`."""

    name: str
    state: str
    values: dict[str, str]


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
class NewMetafile:
    """A new metafile of ``project``, step by step: :meth:`read`, :meth:`align`, :meth:`generate`, :meth:`save`.

    ``codes`` are the analysis codes of the project with their ExpIDs. After :meth:`read`, ``file_types`` can be
    chosen and ``not_read`` cannot; after :meth:`align`, ``channels`` are the aux channels of all experiments.
    """

    def __init__(self, site: Site, project: str):
        self.site, self.project = site, project
        self.exp_log = site.exp_log_of_project(project)
        self.codes: dict[float, np.ndarray] = project_acodes(self.exp_log, project)
        self.acodes: list[float] = []
        self.file_types: list[str] = []
        self.not_read: list[str] = []
        self.channels: list[str] = []
        self._answers: dict[str, Any] = {}
        self._labels: list[list[str]] = []

    @property
    def exp_ids(self) -> list[int]:
        """The experiments of the chosen codes, after :meth:`read`."""
        return [int(e) for e in self._selection.exp_ids[:, 1]]

    def read(self, acodes: Sequence[float]) -> None:
        """Look at the raw files of the experiments with these codes."""
        self.acodes = [int(a) if float(a).is_integer() else a for a in acodes]
        self._selection = sel = proj_meta_selection(self.exp_log, self.project, self.acodes)
        found = {t for e in sel.exp_ids[:, 1] for t in list_file_types(int(e), self.site.raw_data_dir, self.exp_log)
                 if not t.endswith(DELETE)}
        self.file_types = sorted(t for t in found if t not in NOT_READ)
        self.not_read = sorted(t for t in found if t in NOT_READ)
        self._labels = []
        if any(".lvd" in t for t in found):
            stacks = np.asarray(self.exp_log["stackid"]).astype(np.int64)
            for stack in sel.stack_ids[:, 2]:
                row = int(np.flatnonzero(stacks == stack)[0])
                folder = self.site.raw_data_dir / str(self.exp_log["pi"][row]) / str(self.exp_log["animalid"][row])
                self._labels.append(load_ach_chans(folder / f"S1-T{int(stack)}.ach"))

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

    def filename(self, addition: str = "") -> str:
        """``<project>_<codes>[_<addition>]_meta.h5``."""
        addition = addition.strip().strip("_")
        if not re.fullmatch(r"[\w-]*", addition):
            raise ValueError("the addition to the name can only have letters, digits, - and _")
        return proj_meta_filename(self.project, self.acodes, filename=f"_{addition}" if addition else None) + ".h5"

    def generate(self, file_types: Sequence[str], channels: Sequence[str], downsample: bool = False) -> np.ndarray:
        """The ``proj_meta`` (:func:`calliopy.projmeta.generate_proj_meta`)."""
        defaults = self.site.defaults(self.project)
        return generate_proj_meta(
            self.project, self.acodes, exp_log=self.exp_log, adata_dir=self.site.adata_dir, raw_data_dir=self.site.raw_data_dir,
            file_types=list(file_types), chans_to_include=[self.channels.index(c) for c in channels],
            channel_resolution=self._answers, downsample_behavior=downsample, main_channel=defaults.main_channel,
            secondary_channels=defaults.secondary_channels)

    def save(self, name: str, proj_meta: np.ndarray) -> None:
        """Save it and its summary."""
        folder = metafile_dir(self.site)
        folder.mkdir(exist_ok=True)
        save_h5(folder / name, {"proj_meta": proj_meta})
        save_summary(self.site, name, proj_meta)
