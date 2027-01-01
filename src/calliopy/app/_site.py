"""Where an installation keeps its data: the stand-in for calliope's site configuration.

MATLAB finds the raw data, the adata folder, the ExpLog database and the project defaults
through functions that are configured per machine (``set_lab_paths``, ``get_data_path``,
``connectToExpLog``, ``getProjDef``). In calliopy these are the fields of one :class:`Site`
object that the caller builds, or that :meth:`Site.from_env` builds from environment
variables. No location is stored in the package.
"""

from __future__ import annotations

import contextlib
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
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
    get_exp_log_part,
    get_exp_log_projects,
    load_exp_log_file,
    read_info_from_exp_log,
)
from ..explog._client import EXPLOG_FIELDS, client_table, is_client
from ..io import MatStruct, adata_file_path
from ..protect import lock_files, protect_existing, protect_raw_data

__all__ = ["ENV_ADATA_DIR", "ENV_EXPLOG", "ENV_RAW_DATA_DIR", "Account", "ProjectDefaults", "SaveReport", "Site"]

ENV_RAW_DATA_DIR = "CALLIOPY_RAW_DATA_DIR"
"""Environment variable naming the raw data root (``<root>/<user>/<animal>/S1-T<stack>...``)."""
ENV_ADATA_DIR = "CALLIOPY_ADATA_DIR"
"""Environment variable naming the adata root (``<root>/<user>/<animal>/Adata-S1-T<exp>.h5``)."""
ENV_EXPLOG = "CALLIOPY_EXPLOG"
"""Environment variable naming the ExpLog source: a SQLite file or an ExpLog MAT-file."""


@dataclass(frozen=True)
class ProjectDefaults:
    """The project settings the processing functions read (MATLAB ``getProjDef``).

    ``main_channel`` and ``secondary_channels`` name the imaging channels (file name parts
    such as ``'ch525'``); ``wid_name_shutter`` and ``wid_name_trig`` name the aux channels
    of the widefield shutter and camera exposure. ``automatic_channel`` (1 or 2) is the channel of
    two-photon data with two channels that :func:`calliopy.app.run_chain` registers on and calculates
    the activity of; without it these experiments wait for a person.
    """

    main_channel: str = "ch525"
    secondary_channels: tuple[str, ...] = ()
    wid_name_shutter: str = "Shutter"
    wid_name_trig: str = "CamExp"
    automatic_channel: int | None = None


@dataclass(frozen=True)
class Account:
    """How a person signs in to the ExpLog, for an ExpLog that asks who is there.

    ``sign_in`` returns the name of the person who is signed in. If nobody is, it lets the
    person sign in first (this may take minutes), and raises an exception when that fails.
    ``sign_out`` forgets the person, so that the next ``sign_in`` asks again; without it the
    calliopy window has no button for signing in as someone else. The window calls both in a
    worker thread.
    ``user`` turns the name from ``sign_in`` into the person's user name in the ExpLog; the window
    then starts with that user selected. Without it, or if the ExpLog does not list the user,
    nobody is selected.
    """

    sign_in: Callable[[], str]
    sign_out: Callable[[], None] | None = None
    user: Callable[[str], str] | None = None


@dataclass(frozen=True)
class SaveReport:
    """Answer of a function that saves (``Site.saves``), as a check or after saving.

    Such a function takes a form (a mapping) and the keyword ``dry_run``. With
    ``dry_run=True`` it saves nothing and returns what it would change and what is wrong; the
    window shows that and asks, then calls it again with ``dry_run=False``.

    ``changes``: one line for each thing that is (or would be) saved. ``errors``: why nothing
    can be saved, or what went wrong while saving. ``warnings``: what the person should know,
    for example what is left out. ``saved``: everything in ``changes`` has been saved.
    ``name``: the name that was given to what was saved, where the function chooses it.
    """

    changes: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    saved: bool = False
    name: str = ""

    def __post_init__(self) -> None:
        for name in ("changes", "errors", "warnings"):
            object.__setattr__(self, name, tuple(getattr(self, name)))


FILE_TIME_S = 2.0
"""File servers round the time of a change, and show it a little later."""


def file_state(path: Path) -> tuple[int, float] | None:
    """Size and time of a file, None when there is none; for :func:`check_unchanged`."""
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return st.st_size, st.st_mtime


def check_unchanged(path: Path, before: tuple[int, float] | None) -> None:
    """Refuse to save results of a long calculation into an adata file that is not as it was at the start.

    Raises
    ------
    RuntimeError
        Another window, program or person has made or changed the file since :func:`file_state` gave ``before``.
    """
    now = file_state(path)
    same = now == before if None in (now, before) else now[0] == before[0] and abs(now[1] - before[1]) <= FILE_TIME_S
    if not same:
        raise RuntimeError(f"{path.name} was {'made' if before is None else 'changed'} by someone else during the calculation; "
                           "nothing was saved into it")


def _stack_tables(parts: list[MatStruct]) -> MatStruct:
    """ExpLog parts without common rows as one table, ordered by stack ID."""
    if len(parts) == 1:
        return parts[0]
    if not parts:
        return client_table([], EXPLOG_FIELDS)
    order = np.argsort(np.concatenate([p["stackid"] for p in parts]), kind="stable")
    out = type(parts[0])()
    for name in parts[0]:
        out[name] = np.concatenate([p[name] for p in parts])[order]
    return out


@dataclass
class Site:
    """Data locations and ExpLog of one installation.

    Parameters
    ----------
    raw_data_dir : path
        Raw data root, holding ``<user>/<animal>/S1-T<stackid>...`` (MATLAB
        ``get_data_path``).
    adata_dir : path
        Adata root, holding ``<user>/<animal>/Adata-S1-T<expid>.h5`` (MATLAB
        ``set_lab_paths``).
    explog : path, optional
        ExpLog source: a SQLite file (:func:`calliopy.explog.exp_log_to_sqlite`) or an
        ExpLog MAT-file (name ending in ``.mat``).
    connection : DB-API 2.0 connection or ExpLogClient, optional
        Open connection to the ExpLog database, or a client object that fetches the rows
        (:class:`calliopy.explog.ExpLogClient`), used instead of ``explog``.
    project_defaults : mapping, optional
        ``{project: ProjectDefaults}`` (or a mapping with those field names) for projects
        that differ from the defaults.
    account : Account, optional
        Sign-in of the ExpLog. The calliopy window then opens first, signs in and reads the
        ExpLog afterwards, and stays usable for a new attempt when that fails.
    saves : object, optional
        The functions that save, as attributes (:data:`calliopy.app.TAB_FUNCTIONS`
        names them). calliopy has none: how and where something is saved is known only to
        the installation. What needs a function that is missing is grayed out. Optional:
        ``registration_codes(user)`` returns ``{code: title}`` for the list of a new mouse;
        it saves nothing.
    menus : mapping, optional
        ``{name: values}`` offered by the drop-down lists of the forms: ``genotype``,
        ``origin`` and ``licence`` for a new mouse.
    issues : str, optional
        Address of the list of issues of the installation's own part, for "Report a problem"
        (``https://github.com/<owner>/<repository>/issues``). Without it all reports go to calliopy.
    testing : bool, optional
        For trying calliopy out on real data: files in ``adata_dir`` that calliopy has not made
        itself cannot be changed or deleted (:func:`calliopy.protect.protect_existing`), whatever
        is started from this Python process.
    mouse_dir : path, optional
        Root of the folders with the score sheets, holding ``<user>/<animal>/ScoreSheet_<animal>.xlsx``
        (default: ``adata_dir``).
    lab_notes : callable, optional
        ``lab_notes(mice)`` returns ``{mouse: [text, ...]}``, the pages about each of these mice in the lab book of the
        installation. New merged datasets keep them. Without it they say that no lab notes were found.
    user_dir : path, optional
        Folder with the settings and the log of each person who uses the calliopy window, for all
        computers of the installation (``calliopy.app._userfiles``). Without it nothing is kept.

    Notes
    -----
    Nothing in ``raw_data_dir`` can be written from the moment a Site exists
    (:func:`calliopy.protect.protect_raw_data`).

    The ExpLog table is read once, on first use, and kept (MATLAB keeps it in the base
    workspace); :meth:`exp_log` with ``refresh=True`` reads it again. With an ExpLogClient,
    only the rows of the sites and projects that are looked at are fetched (and kept).
    """

    raw_data_dir: Path
    adata_dir: Path
    explog: Path | None = None
    connection: Any = None
    project_defaults: Mapping[str, Any] = field(default_factory=dict)
    account: Account | None = None
    saves: Any = None
    menus: Mapping[str, Sequence[str]] = field(default_factory=dict)
    issues: str = ""
    testing: bool = False
    mouse_dir: Path | None = None
    user_dir: Path | None = None
    lab_notes: Callable[[Sequence[str]], Mapping[str, Sequence[str]]] | None = None
    _exp_log: MatStruct | None = field(default=None, repr=False, compare=False)
    _parts: dict[Any, MatStruct] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.raw_data_dir = Path(self.raw_data_dir)
        self.adata_dir = Path(self.adata_dir)
        self.mouse_dir = self.adata_dir if self.mouse_dir is None else Path(self.mouse_dir)
        if self.user_dir is not None:
            self.user_dir = Path(self.user_dir)
        if self.explog is not None:
            self.explog = Path(self.explog)
        protect_raw_data(self.raw_data_dir)
        if self.testing:
            protect_existing(self.adata_dir)
            if not self.mouse_dir.is_relative_to(self.adata_dir):
                protect_existing(self.mouse_dir)
        lock_files(self.adata_dir, self._why_locked)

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

    # ------------------------------------------------------------------ saving
    def save_function(self, name: str) -> Callable | None:
        """The installation's function ``name`` that saves, or None when it supplies none."""
        fn = getattr(self.saves, name, None)
        return fn if callable(fn) else None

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

    @property
    def reads_parts(self) -> bool:
        """True when the ExpLog is fetched in parts (an ExpLogClient, whole table not read)."""
        return self._exp_log is None and is_client(self.connection)

    def exp_log(self, *, refresh: bool = False) -> MatStruct:
        """The whole ExpLog table (:func:`calliopy.explog.get_exp_log` layout).

        With an ExpLogClient this downloads every row; :meth:`exp_log_of` and
        :meth:`exp_log_of_project` fetch what one experiment or project needs.
        """
        if self._exp_log is None or refresh:
            self._parts.clear()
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
            self._exp_log = table = as_exp_log(table)
            return table
        return self._exp_log

    def forget(self) -> None:
        """Forget what was read from the ExpLog: the next use reads it again, after something was saved."""
        self._exp_log = None
        self._parts = {}  # a job may be looking through the old one

    def exp_log_of(self, exp_id: int) -> MatStruct:
        """An ExpLog table that holds at least every row of the experiment's site.

        The whole table, or with an ExpLogClient the rows of the site (no rows for an
        unknown experiment).
        """
        if not self.reads_parts:
            return self.exp_log()
        for part in list(self._parts.values()):  # another thread may add one
            if exp_log_rows(part, exp_id).size:
                return part
        part = get_exp_log_part(self.connection, site_of=int(exp_id))
        if part["siteid"].size:
            self._parts["site", int(part["siteid"][0])] = part
        return part

    def exp_log_of_project(self, project: str, *, contains: bool = False) -> MatStruct:
        """An ExpLog table that holds at least every row of a project.

        The whole table, or with an ExpLogClient the rows of the project; with ``contains``
        those of every project whose ID contains the text. No project (``''``) gives no rows.
        """
        if not self.reads_parts:
            return self.exp_log()
        if (table := self.kept_project(project, contains)) is None:
            table = self.fetch_project(project, contains)
            self.keep_project(project, contains, table)
        return table

    def fetch_project(self, project: str, contains: bool) -> MatStruct:
        """The rows of :meth:`exp_log_of_project` from the ExpLogClient, without keeping them. Can run in any thread."""
        names = [project] if project else []
        if contains and project:
            ids = get_exp_log_projects(self.connection).exp_log_projects["projectid"]
            names = [p for p in ids if project.lower() in p.lower()]
        return _stack_tables([get_exp_log_part(self.connection, project=p) for p in names])

    def kept_project(self, project: str, contains: bool) -> MatStruct | None:
        """What :meth:`exp_log_of_project` has fetched and kept, None before that."""
        return self._parts.get(("project", project, contains))

    def keep_project(self, project: str, contains: bool, table: MatStruct) -> None:
        """Use ``table`` (:meth:`fetch_project`) for this project from now on, in place of what was kept."""
        self._exp_log = None
        self._parts = {k: t for k, t in self._parts.items() if k[0] == "project"}  # sites may have the old rows
        self._parts["project", project, contains] = table

    def _rows(self, exp_id: int) -> np.ndarray:
        rows = exp_log_rows(self.exp_log_of(exp_id), exp_id)
        if rows.size == 0:
            raise LookupError(f"no experiment {int(exp_id)} in the ExpLog")
        return rows

    def stack_ids(self, exp_id: int) -> np.ndarray:
        """Stack IDs of an experiment, in ExpLog order (int64)."""
        return np.asarray(self.exp_log_of(exp_id)["stackid"])[self._rows(exp_id)].astype(np.int64)

    def project(self, exp_id: int) -> str:
        """Project of an experiment."""
        return str(np.asarray(self.exp_log_of(exp_id)["project"])[self._rows(exp_id)][0])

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
            self.exp_log_of(exp_id),
            just_behavior,
            data_dir=self.raw_data_dir,
            main_channel=pdef.main_channel,
            secondary_channels=pdef.secondary_channels,
        ).exp_id_info

    def raw_data_folder(self, exp_id: int) -> Path:
        """``<raw_data_dir>/<user>/<animal>`` of an experiment."""
        rows = self._rows(exp_id)
        el = self.exp_log_of(exp_id)
        return self.raw_data_dir / str(np.asarray(el["pi"])[rows][0]) / str(np.asarray(el["animalid"])[rows][0])

    def file_types(self, exp_id: int) -> list[str]:
        """File types recorded for an experiment (:func:`calliopy.data.list_file_types`)."""
        self._rows(exp_id)
        return list_file_types(exp_id, self.raw_data_dir, self.exp_log_of(exp_id))

    def _raw_ends(self, exp_id: int) -> dict[int, set[str]]:
        """What follows ``S1-T<stack>`` in the names of the raw files, for every stack that the ExpLog has for an experiment."""
        ends: dict[int, set[str]] = {s: set() for s in self.stack_ids(exp_id).tolist()}
        with contextlib.suppress(FileNotFoundError):
            for name in os.listdir(self.raw_data_folder(exp_id)):
                if (m := re.match(r"S1-T(\d+)(.*)$", name)) and int(m[1]) in ends:
                    ends[int(m[1])].add(m[2])
        return ends

    def has_widefield(self, exp_id: int) -> bool:
        """Whether some stack of an experiment has a ``.wid`` or ``.roi`` file."""
        return any(e.endswith((".wid", ".roi")) for have in self._raw_ends(exp_id).values() for e in have)

    def missing_files(self, exp_id: int) -> list[str]:
        """Names of the raw files that are missing for some stacks of an experiment.

        The ExpLog says which stacks belong to the experiment. Each needs the images (``.bin`` in the channels of
        the project, ``.wid``, or ``.roi`` if there is no ``.wid``) and the ``.lvd`` file that any other stack of the
        experiment has. A kind of file that no stack has is not known to be missing.
        """
        ends = self._raw_ends(exp_id)
        found = set().union(*ends.values())
        if not found:
            return [f"S1-T{s} (all files)" for s in ends]
        project = self.defaults(self.project(exp_id))
        planes = {f"_{c}.bin" for c in (project.main_channel, *project.secondary_channels[:1])}
        wide = {".wid", f"_{project.main_channel}.wid", "_ch525.wid", "_ch610.wid"} & found or {".roi"}
        needed = sorted((planes | wide | {".lvd"}) & found)
        return [f"S1-T{s}{e}" for s, have in ends.items() for e in needed if e not in have]

    def check_raw_files(self, exp_id: int) -> None:
        """Raise ``FileNotFoundError`` with the names if :meth:`missing_files` finds any."""
        missing = self.missing_files(exp_id)
        if missing:
            raise FileNotFoundError(f"raw files are missing: {', '.join(missing)}")

    def raw_bytes(self, exp_ids: Iterable[int]) -> dict[int, int]:
        """Bytes of the images (``.bin``, ``.wid``, ``.roi``) of experiments; each folder is listed once."""
        listed: dict[Path, dict[int, int]] = {}
        out = {}
        for e in map(int, exp_ids):
            folder = self.raw_data_folder(e)
            if folder not in listed:
                sizes = listed[folder] = {}
                with contextlib.suppress(OSError), os.scandir(folder) as files:
                    for f in files:
                        if f.name.endswith((".bin", ".wid", ".roi")) and (m := re.match(r"S1-T(\d+)", f.name)):
                            sizes[int(m[1])] = sizes.get(int(m[1]), 0) + f.stat().st_size
            out[e] = sum(listed[folder].get(s, 0) for s in self.stack_ids(e).tolist())
        return out

    # ------------------------------------------------------------------ adata
    def adata_path(self, exp_id: int) -> Path:
        """``<adata_dir>/<user>/<animal>/Adata-S1-T<exp_id>.h5`` (:func:`calliopy.io.adata_file_in`; the file need not exist)."""
        rows = self._rows(exp_id)
        el = self.exp_log_of(exp_id)
        user = str(np.asarray(el["pi"])[rows][0])
        mouse = str(np.asarray(el["animalid"])[rows][0])
        return adata_file_path(self.adata_dir, user, mouse, int(exp_id))

    def locked(self, exp_id: int) -> str:
        """Why the adata of an experiment must not be changed any more, empty if it can be (MATLAB ``Adata.is_raw_data_available``).

        It is locked from raw-data status 2 on, when its raw files are marked for deletion or deleted, and with a status
        that is not known. An experiment that is not in the ExpLog is not locked.
        """
        if self._exp_log is None and self.explog is None and self.connection is None:
            return ""
        table = self.exp_log_of(exp_id)
        rows = exp_log_rows(table, exp_id)
        if not rows.size or "rawdatastatus" not in table:
            return ""
        # a column without any value can come back as empty texts
        status = np.array([np.nan if v is None or v == "" else v for v in np.asarray(table["rawdatastatus"])[rows]], dtype=np.float64)
        known = np.isnan(status) | np.isin(status, (0, 1))
        if known.all():
            return ""
        why = ("its raw data is deleted or marked for deletion" if (status == 2).any() else "calliopy does not know what this status means")
        return (f"the adata of exp {int(exp_id)} is locked: {why} (raw data status {status[~known][0]:g} in ExpLog). What is overwritten "
                "could not be calculated again")

    def _why_locked(self, path: str) -> str:
        found = re.fullmatch(r"adata-.*?-?T(\d+)\.(?:mat|h5)", os.path.basename(path), re.IGNORECASE)
        return self.locked(int(found[1])) if found else ""

    def adata_exp_ids(self, folders: Iterable[tuple[str, str]] | None = None) -> np.ndarray:
        """ExpIDs that have an adata file under ``adata_dir`` (int64, sorted).

        ``folders``: only in the folders of these ``(user, animal)``. All of them take long on a
        file server.
        """
        if not self.adata_dir.is_dir():
            return np.empty(0, dtype=np.int64)
        if folders is None:
            found = list_all_adata_files(self.adata_dir)
        else:
            found = []
            for user, animal in set(folders):
                with contextlib.suppress(OSError):  # an animal without a folder
                    found += [m[1] for name in os.listdir(self.adata_dir / user / animal)
                              if "adata" in name.lower() and (m := re.search(r"(\d+)\.(?:mat|h5)$", name))]
        ids = [int(s) for s in found if str(s).isdigit()]
        return np.unique(np.asarray(ids, dtype=np.int64))
