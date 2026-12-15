"""Where an installation keeps its data: the stand-in for calliope's site configuration.

MATLAB finds the raw data, the adata folder, the ExpLog database and the project defaults
through functions that are configured per machine (``set_lab_paths``, ``get_data_path``,
``connectToExpLog``, ``getProjDef``). In calliopy these are the fields of one :class:`Site`
object that the caller builds, or that :meth:`Site.from_env` builds from environment
variables. No location is stored in the package.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..data import list_all_adata_files, list_file_types
from ..explog import (
    as_exp_log,
    connect_exp_log_sqlite,
    exp_log_rows,
    get_exp_log,
    load_exp_log_file,
    read_info_from_exp_log,
)
from ..io import MatStruct, adata_file_path

__all__ = ["ENV_ADATA_DIR", "ENV_EXPLOG", "ENV_RAW_DATA_DIR", "ProjectDefaults", "Site"]

ENV_RAW_DATA_DIR = "CALLIOPY_RAW_DATA_DIR"
"""Environment variable naming the raw data root (``<root>/<user>/<animal>/S1-T<stack>...``)."""
ENV_ADATA_DIR = "CALLIOPY_ADATA_DIR"
"""Environment variable naming the adata root (``<root>/<user>/<animal>/Adata-S1-T<exp>.mat``)."""
ENV_EXPLOG = "CALLIOPY_EXPLOG"
"""Environment variable naming the ExpLog source: a SQLite file or an ExpLog MAT-file."""


@dataclass(frozen=True)
class ProjectDefaults:
    """The project settings the processing functions read (MATLAB ``getProjDef``).

    ``main_channel`` and ``secondary_channels`` name the imaging channels (file name parts
    such as ``'ch525'``); ``wid_name_shutter`` and ``wid_name_trig`` name the aux channels
    of the widefield shutter and camera exposure.
    """

    main_channel: str = "ch525"
    secondary_channels: tuple[str, ...] = ()
    wid_name_shutter: str = "Shutter"
    wid_name_trig: str = "CamExp"


@dataclass
class Site:
    """Data locations and ExpLog of one installation.

    Parameters
    ----------
    raw_data_dir : path
        Raw data root, holding ``<user>/<animal>/S1-T<stackid>...`` (MATLAB
        ``get_data_path``).
    adata_dir : path
        Adata root, holding ``<user>/<animal>/Adata-S1-T<expid>.mat`` (MATLAB
        ``set_lab_paths``).
    explog : path, optional
        ExpLog source: a SQLite file (:func:`calliopy.explog.exp_log_to_sqlite`) or an
        ExpLog MAT-file (name ending in ``.mat``).
    connection : DB-API 2.0 connection, optional
        Open connection to the ExpLog database, used instead of ``explog``.
    project_defaults : mapping, optional
        ``{project: ProjectDefaults}`` (or a mapping with those field names) for projects
        that differ from the defaults.

    Notes
    -----
    The ExpLog table is read once, on first use, and kept (MATLAB keeps it in the base
    workspace); :meth:`exp_log` with ``refresh=True`` reads it again.
    """

    raw_data_dir: Path
    adata_dir: Path
    explog: Path | None = None
    connection: Any = None
    project_defaults: Mapping[str, Any] = field(default_factory=dict)
    _exp_log: MatStruct | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.raw_data_dir = Path(self.raw_data_dir)
        self.adata_dir = Path(self.adata_dir)
        if self.explog is not None:
            self.explog = Path(self.explog)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None, **overrides) -> Site:
        """Site described by the environment variables.

        ``CALLIOPY_RAW_DATA_DIR``, ``CALLIOPY_ADATA_DIR`` and ``CALLIOPY_EXPLOG`` give
        ``raw_data_dir``, ``adata_dir`` and ``explog``; keyword arguments replace them.

        Raises
        ------
        LookupError
            A location is neither in the environment nor given.
        """
        env = os.environ if environ is None else environ
        values = {
            "raw_data_dir": env.get(ENV_RAW_DATA_DIR),
            "adata_dir": env.get(ENV_ADATA_DIR),
            "explog": env.get(ENV_EXPLOG),
        }
        values.update({k: v for k, v in overrides.items() if v is not None})
        names = {"raw_data_dir": ENV_RAW_DATA_DIR, "adata_dir": ENV_ADATA_DIR, "explog": ENV_EXPLOG}
        missing = [names[k] for k in names if not values.get(k) and not (k == "explog" and values.get("connection"))]
        if missing:
            raise LookupError(f"set {', '.join(missing)} (or pass the location)")
        return cls(**values)

    # ------------------------------------------------------------------ ExpLog
    def connect(self, *, read_only: bool = True):
        """New connection to the SQLite ExpLog file (the caller closes it).

        Raises
        ------
        LookupError
            The site's ExpLog source is not a SQLite file.
        """
        if self.explog is None or self.explog.suffix.lower() == ".mat":
            raise LookupError("this site has no SQLite ExpLog file")
        return connect_exp_log_sqlite(self.explog, read_only=read_only)

    def exp_log(self, *, refresh: bool = False) -> MatStruct:
        """The ExpLog table (:func:`calliopy.explog.get_exp_log` layout)."""
        if self._exp_log is None or refresh:
            if self.connection is not None:
                table = get_exp_log(connection=self.connection, suppress_warning=True)
            elif self.explog is None:
                raise LookupError("this site has no ExpLog source")
            elif self.explog.suffix.lower() == ".mat":
                table = load_exp_log_file(self.explog)
            else:
                con = self.connect()
                try:
                    table = get_exp_log(connection=con, suppress_warning=True)
                finally:
                    con.close()
            self._exp_log = as_exp_log(table)
        return self._exp_log

    def _rows(self, exp_id: int) -> np.ndarray:
        rows = exp_log_rows(self.exp_log(), exp_id)
        if rows.size == 0:
            raise LookupError(f"no experiment {int(exp_id)} in the ExpLog")
        return rows

    def stack_ids(self, exp_id: int) -> np.ndarray:
        """Stack IDs of an experiment, in ExpLog order (int64)."""
        return np.asarray(self.exp_log()["stackid"])[self._rows(exp_id)].astype(np.int64)

    def project(self, exp_id: int) -> str:
        """Project of an experiment."""
        return str(np.asarray(self.exp_log()["project"])[self._rows(exp_id)][0])

    def defaults(self, project: str) -> ProjectDefaults:
        """Settings of a project (MATLAB ``getProjDef``): the given ones, else the defaults."""
        given = self.project_defaults.get(project)
        if given is None:
            return ProjectDefaults()
        if isinstance(given, ProjectDefaults):
            return given
        values = dict(given)
        if "secondary_channels" in values:
            values["secondary_channels"] = tuple(values["secondary_channels"])
        return ProjectDefaults(**values)

    def exp_info(self, exp_id: int, *, suppress_warning: bool = True, just_behavior: bool = False) -> MatStruct:
        """Project, user, mouse, site and raw file names of an experiment.

        :func:`calliopy.explog.read_info_from_exp_log` with this site's ExpLog, raw data
        root and project channels.

        Raises
        ------
        LookupError
            The experiment is not in the ExpLog.
        """
        pdef = self.defaults(self.project(exp_id))
        return read_info_from_exp_log(
            exp_id,
            suppress_warning,
            self.exp_log(),
            just_behavior,
            data_dir=self.raw_data_dir,
            main_channel=pdef.main_channel,
            secondary_channels=pdef.secondary_channels,
        ).exp_id_info

    def file_types(self, exp_id: int) -> list[str]:
        """File types recorded for an experiment (:func:`calliopy.data.list_file_types`)."""
        self._rows(exp_id)
        return list_file_types(exp_id, self.raw_data_dir, self.exp_log())

    # ------------------------------------------------------------------ adata
    def adata_path(self, exp_id: int) -> Path:
        """``<adata_dir>/<user>/<animal>/Adata-S1-T<exp_id>.mat`` (the file need not exist)."""
        rows = self._rows(exp_id)
        el = self.exp_log()
        user = str(np.asarray(el["pi"])[rows][0])
        mouse = str(np.asarray(el["animalid"])[rows][0])
        return adata_file_path(self.adata_dir, user, mouse, int(exp_id))

    def adata_exp_ids(self) -> np.ndarray:
        """ExpIDs that have an adata file under ``adata_dir`` (int64, sorted)."""
        if not self.adata_dir.is_dir():
            return np.empty(0, dtype=np.int64)
        ids = [int(s) for s in list_all_adata_files(self.adata_dir) if str(s).isdigit()]
        return np.unique(np.asarray(ids, dtype=np.int64))
