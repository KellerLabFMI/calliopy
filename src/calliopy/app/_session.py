"""State and logic of calliopy's Data tab, without a window toolkit.

Port of the Data-tab parts of calliope ``kalliope.mlapp`` (r2003): ``startupFcn``,
``UserDropDownValueChanged``, ``updateProjectList``, ``updateMice``, ``updateExpIDs``,
``updateStackIDs``, ``updateInfo`` and the callbacks of the Data tab's buttons. A
:class:`CalliopySession` holds what the MATLAB app holds in its properties and list boxes,
with one method per MATLAB callback. The questions MATLAB asks (``questdlg``, ``input``)
are arguments here; :mod:`calliopy.app._window` asks them.

The Mice tab is in :mod:`calliopy.app._mice`, the Metafile tab in :mod:`calliopy.app._metafiles`, the
Project tab in ``_project_tab.py``. These tabs (:data:`TAB_FUNCTIONS`) and the buttons of the Data tab that save in
the ExpLog (:data:`DATA_FUNCTIONS`) call the functions of ``Site.saves``. The management and Spines
tabs are not ported.
"""

from __future__ import annotations

import datetime
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from ..explog import exp_log_rows
from ._channels import DEFAULT, Channel, channel_details, channel_labels, channels_of_row
from ._site import Site, recorded_on

__all__ = [
    "BATCH_CHOICES",
    "CHECK_REG_CHOICES",
    "DATA_FUNCTIONS",
    "FIX_REG_METHODS",
    "TAB_FUNCTIONS",
    "CalliopySession",
    "WidCheckFrames",
    "code_name",
]

log = logging.getLogger("calliopy.app")

SELECT_USER = "--select--"
"""First item of the user list (MATLAB ``startupFcn``)."""

SAVE, CANCEL = "Save", "Cancel"
"""Buttons of the question before something is saved."""

BATCH_CHOICES = ("Only selected", "Only this animal", "All project experiments")
"""What Register data, Calc act, check adata and Inspect failed can run on."""

TODAY = "Recorded today"
"""One more for Primary backup and Check backup: all of today's experiments of the project."""

CHECK_REG_CHOICES = ("Entire SiteID", "Just seletected ExpIDs")
"""Answers of Check reg for widefield data (MATLAB's spelling kept)."""

FIX_REG_METHODS = (
    "2p - Average z-planes",
    "2p - Downsample in time",
    "2p - Fix outliers",
    "2p - Replace layers",
    "Wid - Boundary20",
    "Wid - Manual",
)
"""Items of MATLAB's ``FixRegMethodDropDown``."""

TAB_FUNCTIONS = {
    "Mice": ("create_mouse", "set_date_of_death", "create_human_subject", "suggest_human_subject"),
    "Project": ("create_project", "update_project", "define_exp_group_code", "reword_exp_group_code",
                "create_experiment_field", "update_experiment_field", "set_experiment_values"),
    "Metafile": ("describe_metafile", "create_merged_dataset", "delete_metafile", "locked_metafiles"),
    "Images": ("import_images",),
}
"""Tabs beside Data, with the functions of ``Site.saves`` that they call.

``create_experiment_field``: form ``projectid``, ``name``, ``meaning``, ``type`` (``number``, ``text`` or ``list``) and
``choices`` (texts, for a list); ``update_experiment_field`` changes meaning and choices, with the same form.
``set_experiment_values``: form ``projectid`` and ``values``, ``{exp_id: {name: number, text, or None to clear it}}``.
``import_images``: form ``user``, ``mouse``, ``project``, ``region``, ``comment`` and ``images``, a list of ``(ImageSet, time)``
(:mod:`calliopy.microscopy`), one recording each. It copies them into the raw data and enters them in the ExpLog. It comes with
``found_images(user)``, which saves nothing and answers with :class:`calliopy.microscopy.FoundImages`.
``delete_metafile`` marks a metafile as deleted and leaves the file to calliopy: form ``metadataname``, ``sha256``, ``reason`` and
``supersededby``; without ``reason`` it is only checked whether this person may delete this file. ``locked_metafiles()`` saves
nothing: it returns the names of the metafiles that nobody can delete or change, because a posting or a paper uses them.
"""

DATA_FUNCTIONS = {
    "set_code": ("set_exp_group_code",),
    "set_status": ("set_raw_data_status",),
    "reset_status": ("set_raw_data_status",),
    "inspect_failed": ("set_raw_data_status",),
    "mark_deletion": ("mark_for_deletion",),
}
"""Buttons of the Data tab that save, with the functions of ``Site.saves`` that they call.

``set_exp_group_code``: form ``projectid``, ``exp_ids`` and ``code`` (text, empty for none). A code has to be defined
first, with ``define_exp_group_code``: form ``projectid``, ``code`` and ``description``; ``reword_exp_group_code`` changes
the description of a defined one, with the same form. For experiments with more than one imaging channel both forms also have
``channels``, a list of ``{"channel": "ch525", "type": "activity" | "structural"}``, the primary one first. They replace
those of the code as a whole, so each also has everything else that the ExpLog keeps about it. ``set_raw_data_status``: form
``status``, ``{exp_id: 0 | 1 | None}`` (not passed, passed, not checked). ``mark_for_deletion``: form
``exp_ids``; it adds ``-DELETE`` to the names of the raw files (:func:`calliopy.protect.mark_for_deletion`)
of experiments with status 1 and sets status 2 where every file has it. "Check adata" saves its result with
``set_raw_data_status`` too, when there is one.
"""

WID_FIELDS = ("wid_fnames", "roi_fnames", "wid_fnames_ch525", "wid_fnames_ch610")
"""Fields of the ExpID info that mark widefield data (MATLAB ``CheckregButtonPushed``)."""


class Fetched(NamedTuple):
    """What :meth:`CalliopySession.fetch` read; ``projects`` and ``users`` only when it read the lists."""

    project: str
    contains: bool
    table: Any
    projects: list[str] | None
    users: list[str] | None


class ExpGroupCode(NamedTuple):
    """An exp group code of a project (MATLAB: analysis code). Experiments with the same code are analyzed together,
    including their controls. ``defined``: somebody has said what it stands for, so that it can be given to experiments.
    ``channels``: what its imaging channels are, the primary one first; empty if nobody has said it, None if the ExpLog does not
    keep it. ``labels``: what else is known about its channels, such as the indicator and the labeled cells, by channel, for
    people; ``details`` is the same as the ExpLog has it, to be sent back when the channels are saved."""

    code: str
    description: str
    defined: bool
    experiments: int
    channels: tuple[Channel, ...] | None = None
    labels: Mapping[str, str] | None = None
    details: Mapping[str, Mapping[str, Any]] | None = None


def code_name(project: str, code: str) -> str:
    """How people read a code: ``PRA-003``, with the project because each has its own codes, and three digits so that they sort.

    Empty without a code. The ExpLog keeps project and number (``3``) apart.
    """
    return f"{project}-{code.zfill(3) if code.isdecimal() else code}" if code else ""


def code_number(name: str) -> str:
    """The code as the ExpLog has it, ``3``, from ``PRA-003``, ``PRA-3`` or ``3``."""
    code = name.rpartition("-")[2].strip()
    return str(int(code)) if code.isascii() and code.isdecimal() else code


def exp_group_codes(site: Site, project: str) -> list[ExpGroupCode]:
    """The codes of a project, by number.

    From the ExpLogClient if it has ``exp_group_codes``; otherwise the codes in use, without a description, all as defined.
    """
    read = getattr(site.connection, "exp_group_codes", None)
    if read is not None:
        rows = list(read(project))
        site.keep_codes(project, rows)
        codes = [ExpGroupCode(str(r["code"]), str(r["description"]) if r["defined"] else "", bool(r["defined"]), int(r["experiments"]),
                              channels_of_row(r), channel_labels(r), channel_details(r)) for r in rows]
    else:
        table = site.exp_log_of_project(project)
        used: dict[str, set[int]] = {}
        for p, code, exp in zip(table["project"], table["expgroupcode"], table["expid"]):
            if p == project and (code := text_of(code)):
                used.setdefault(code, set()).add(int(exp))
        codes = [ExpGroupCode(code, "", True, len(ids)) for code, ids in used.items()]
    return sorted(codes, key=lambda c: (not c.code.isdecimal(), int(c.code) if c.code.isdecimal() else 0, c.code))


class WidCheckFrames(NamedTuple):
    """Frames of MATLAB ``check_registration_widefield``.

    ``exp_ids``: ExpIDs of the frames, the site's origin first; ``stacks``: one
    ``(height, width, n)`` array per channel (``channels`` names them, ``('',)`` for single
    channel data); ``ch_map``: for two-channel data the pair (``first_frame_ch525`` of the
    origin, ``fliplr(first_frame_ch610)`` warped with ``tform_ch_map``) MATLAB shows with
    ``compare_wid_frames``, else None.
    """

    exp_ids: tuple[int, ...]
    stacks: tuple[np.ndarray, ...]
    channels: tuple[str, ...]
    ch_map: tuple[np.ndarray, np.ndarray] | None


# ---------------------------------------------------------------------------------- helpers
def _text(value: Any) -> str:
    """A cell of a text column as str (``None``/NaN -> ``''``)."""
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    if isinstance(value, np.ndarray):
        return "" if value.size == 0 else str(value.ravel()[0])
    return str(value)


def _num2str(value: Any) -> str:
    """MATLAB ``num2str`` of an integer-valued ExpLog number."""
    v = float(value)
    return str(int(v)) if v.is_integer() else f"{v:.4g}"


def _unique_stable(values: Sequence[Any]) -> tuple[list[Any], list[int]]:
    """MATLAB ``[u, i] = unique(x, 'stable')``: first occurrences, in order (0-based ``i``)."""
    seen: dict[Any, int] = {}
    for i, v in enumerate(values):
        if v not in seen:
            seen[v] = i
    return list(seen), list(seen.values())


def _tform_matrix(value: Any) -> np.ndarray | None:
    """3x3 ``tform.A`` from an adata ``tform`` variable; None for an empty one.

    Raises
    ------
    ValueError
        The variable is a MATLAB object calliopy cannot decode.
    """
    if value is None:
        return None
    if isinstance(value, np.ndarray) and value.dtype != object:
        if value.size == 0:
            return None
        if value.shape == (3, 3):
            return value.astype(np.float64)
    getter = value.get if hasattr(value, "get") else None
    if getter is not None:
        a = getter("A")
        if a is not None and np.shape(a) == (3, 3):
            return np.asarray(a, dtype=np.float64)
        t = getter("T")
        if t is not None and np.shape(t) == (3, 3):
            return np.asarray(t, dtype=np.float64).T
    raise ValueError("the adata file holds this transform as a MATLAB object that calliopy cannot decode")


def text_of(value: Any) -> str:
    """A cell of an ExpLog table as text: empty for NULL, which is None, NaN or an empty array."""
    if isinstance(value, np.ndarray):
        value = value.item() if value.size == 1 else ""
    return "" if value is None or isinstance(value, float) and np.isnan(value) else str(value).strip()


def _load_vars(path: Path, names: Sequence[str]) -> dict[str, Any]:
    """The named variables of an adata file that exist in it (lazy reader)."""
    from ..io import load_adata

    ad = load_adata(path)
    have = set(ad.variables)
    return {n: ad[n] for n in names if n in have}


# ---------------------------------------------------------------------------------- session
class CalliopySession:
    """What calliopy's Data tab shows and does, for one :class:`~calliopy.app.Site`.

    Port of the Data tab of calliope ``kalliope.mlapp``. Every MATLAB callback is a method;
    lists are kept as Python lists of display texts with a parallel list of colours.
    Indices that select list items are 0-based.

    Parameters
    ----------
    site : Site
        Data locations and ExpLog.
    missing : {'error', 'skip'}, default 'error'
        Passed to the batch functions: fail when raw files of some stacks are absent (as
        MATLAB), or process the stacks that are present.
    match : {'contains', 'exact'}, default 'contains'
        How project and mouse select ExpLog rows for the ExpIDs list and the batch buttons.
        ``'contains'`` is MATLAB (``contains``: a mouse ``AB_1`` also selects ``AB_10``);
        ``'exact'`` compares whole names.
    clock : callable, optional
        Returns the current ``datetime`` (for the info lines; tests replace it).

    Attributes
    ----------
    users, user, alumni
        User list (``'--select--'`` first, as MATLAB), selected user, Alumni check box.
    projects, project
        Project list of the user and the selected project.
    mice, mouse
        Mice of the project (sorted, as MATLAB ``unique``) and the selected mouse.
    exp_ids, site_ids_of_mouse, exp_items, exp_colours, exp_selection
        ExpIDs of the mouse (ExpLog order), their site IDs, the texts of their lines (ExpID, SiteID, exp group code, comment), font colours
        (MATLAB's font colours by name; the window shows a word for each) and the 0-based selected items.
    failed
        ExpIDs whose registration failed, after :meth:`list_failed` and until the list is made again.
    site_id, exp_group
        Site of the first selected ExpID and the ExpIDs of the mouse at that site.
    stack_items, file_types, file_selection
        StackIDs list texts, Files list and the 0-based selected file types.
    info_lines
        Lines of the info area, newest first (MATLAB ``updateInfo``).
    loaded, loaded_exp_id
        Result of the last Load (:func:`calliopy.data.load_exp`) and its ExpID.
    stop_on_error
        Stop a batch at the first failing experiment (MATLAB) or continue. For scripts: the window always continues.
    """

    def __init__(self, site: Site, *, missing: str = "error", match: str = "contains",
                 clock: Callable[[], datetime.datetime] | None = None):
        if missing not in ("error", "skip"):
            raise ValueError("missing must be 'error' or 'skip'")
        if match not in ("contains", "exact"):
            raise ValueError("match must be 'contains' or 'exact'")
        self.site = site
        self.missing = missing
        self.match = match
        self.stop_on_error = True
        self.clock = clock or datetime.datetime.now
        self.users: list[str] = [SELECT_USER]
        self.user: str = SELECT_USER
        self.alumni = False
        self.user_was_selected = False
        self.projects: list[str] = []
        self.project: str = ""
        self.mice: list[str] = []
        self.mouse: str = ""
        self.exp_ids = np.empty(0, dtype=np.int64)
        self.site_ids_of_mouse = np.empty(0, dtype=np.int64)
        self.exp_items: list[tuple[str, str, str, str]] = []
        self.failed: set[int] = set()
        self.exp_colours: list[str] = []
        self.exp_folders: dict[int, tuple[str, str]] = {}  # (user, animal) of each ExpID, for its adata file
        self.exp_selection: list[int] = []
        self.site_id: int | None = None
        self.exp_group = np.empty(0, dtype=np.int64)
        self.stack_items: list[str] = []
        self.file_types: list[str] = []
        self.file_selection: list[int] = []
        self.info_lines: list[str] = []
        self.on_info: Callable[[str], Any] | None = None  # is told each message of the info area
        self.loaded: Any = None
        self.loaded_exp_id: int | None = None
        self.last_results: list = []
        self._cache_of: Any = None
        self._text_cache: dict[str, list[str]] = {}

    # ------------------------------------------------------------------ ExpLog columns
    def _table(self) -> Any:
        """The ExpLog, or the part of it that holds the selected project (:class:`Site`)."""
        return self.site.exp_log_of_project(self.project, contains=self.match == "contains")

    def _col(self, name: str) -> np.ndarray:
        return np.asarray(self._table()[name])

    def _text_col(self, name: str) -> list[str]:
        table = self._table()
        if self._cache_of is not table:
            self._cache_of, self._text_cache = table, {}
        if name not in self._text_cache:
            self._text_cache[name] = [_text(v) for v in np.asarray(table[name], dtype=object)]
        return self._text_cache[name]

    def _sel(self, column: str, value: str) -> np.ndarray:
        """Boolean rows: MATLAB ``contains(ExpLog.<column>, value)`` (or ``strcmp``)."""
        texts = self._text_col(column)
        if self.match == "exact":
            return np.array([t == value for t in texts], dtype=bool)
        return np.array([value in t for t in texts], dtype=bool)

    def _has_sqlite(self) -> bool:
        ex = self.site.explog
        return self.site.connection is not None or (ex is not None and Path(ex).suffix.lower() != ".mat")

    def _query(self, fn: Callable, *args, **kwargs):
        if self.site.connection is not None:
            return fn(self.site.connection, *args, **kwargs)
        con = self.site.connect()
        try:
            return fn(con, *args, **kwargs)
        finally:
            con.close()

    # ------------------------------------------------------------------ info area
    def update_info(self, message: str) -> str:
        """Add a line on top of the info area (MATLAB ``updateInfo``).

        The line is ``'HH:MM dd.mm.yy - <message>'`` (MATLAB ``datestr(now,'HH:MM dd.mm.yy')``).
        """
        line = f"{self.clock().strftime('%H:%M %d.%m.%y')} - {message}"
        self.info_lines.insert(0, line)
        if self.on_info is not None:
            self.on_info(message)
        return line

    # ------------------------------------------------------------------ startup and user
    def pis(self) -> list[str]:
        """PI user names (MATLAB ``getExpLogPIs``, or ``getExpLogPIs('all')`` with Alumni).

        From the SQLite ExpLog's PI table; for an ExpLog MAT-file (no PI table) the sorted
        PIs of the ExpLog table.
        """
        if self._has_sqlite():
            from ..explog import get_exp_log_pis

            return [_text(p) for p in self._query(get_exp_log_pis, "all" if self.alumni else None)]
        return sorted({t for t in self._text_col("pi") if t})

    def startup(self) -> None:
        """MATLAB ``startupFcn``: user list and ExpLog.

        Differences from MATLAB
        -----------------------
        Which experiments have an adata file is looked up in the folder of the mouse when its list
        is made; MATLAB loads a cached ``adata_list.mat`` with those of all mice, and the user error log.
        """
        self.users = [SELECT_USER, *self.pis()]
        if not self.site.reads_parts:
            self.site.exp_log()
        self.user_was_selected = False
        log.info("calliopy ready: %d users", len(self.users) - 1)

    def tab_available(self, name: str) -> tuple[bool, str]:
        """Whether tab ``name`` (a key of :data:`TAB_FUNCTIONS`) can be used, and if not, why.

        A tab needs at least one of its functions; the buttons of the others are grayed out.
        The Mice tab also works without them, for the score sheets, but it needs the table of
        the animals.
        """
        if name == "Mice":
            return (True, "") if self._has_sqlite() else (False, "this ExpLog source has no table of the animals")
        names = TAB_FUNCTIONS[name]
        if any(self.site.save_function(f) for f in names):
            return True, ""
        return False, f"this installation supplies no function {' or '.join(names)}"

    def set_alumni(self, alumni: bool) -> None:
        """MATLAB ``AlumniCheckBoxValueChanged``: all PIs or the active ones."""
        self.alumni = bool(alumni)
        self.users = [SELECT_USER, *self.pis()]

    def user_projects(self, uname: str) -> list[str]:
        """Projects of a user (MATLAB ``getExpLogProjects('uname', uname)``).

        Project IDs whose PI list contains ``uname``. For an ExpLog MAT-file (no project
        table): the sorted projects of the ExpLog rows whose PI contains ``uname``.
        """
        if self._has_sqlite():
            from ..explog import get_exp_log_projects

            return [_text(p) for p in self._query(get_exp_log_projects, uname=uname).exp_log_projects]
        rows = [p for p, u in zip(self._text_col("project"), self._text_col("pi")) if uname in u]
        return sorted(set(rows))

    # Reading an ExpLogClient takes a moment. The window calls fetch in a worker thread and then one of the methods
    # that show it; without ``fetched`` these read by themselves.
    def fetch(self, project: str, uname: str = "") -> Fetched:
        """Read a project from the ExpLogClient, with ``uname`` also the lists of projects and users. Changes nothing.

        Of a user who does not have ``project``, the first project is read.
        """
        users = projects = None
        if uname:
            users, projects = [SELECT_USER, *self.pis()], self.user_projects(uname) or ["none"]
            project = project if project in projects else projects[0]
        contains = self.match == "contains"
        return Fetched(project, contains, self.site.fetch_project(project, contains), projects, users)

    def show_again(self, fetched: Fetched, *, tell: bool = True) -> None:
        """Show what was read again of the selected project; what is selected stays. New mice are named in the info
        area; with ``tell`` it also says when there are none."""
        before = set(self.mice)
        self.site.keep_project(fetched.project, fetched.contains, fetched.table)
        same = fetched.project == self.project
        self.project, self.projects, self.users = fetched.project, fetched.projects or self.projects, fetched.users or self.users
        self.update_mice(keep=True)
        new = [m for m in self.mice if m not in before] if same else []
        if new or tell:
            self.update_info(f"ExpLog read again, {self.project}: " + (f"new: {', '.join(new)}" if new else "no new mice"))

    def user_changed(self, uname: str, fetched: Fetched | None = None) -> None:
        """MATLAB ``UserDropDownValueChanged`` (Data-tab part).

        Clears the info area, fills the project list (``updateProjectList``) and the mice
        (``updateMice``). The mouse list, project panel, new-mouse defaults and meta-file
        list of the other tabs and the user error-log message are not ported.
        """
        self.user_was_selected = True
        self.user = uname
        self.info_lines = []
        if fetched is not None:
            self.site.keep_project(fetched.project, fetched.contains, fetched.table)
            self.project, self.projects, self.users = fetched.project, fetched.projects, fetched.users
            self.update_mice()
            return
        self.update_project_list(uname)
        self.update_mice()
        self.users = [SELECT_USER, *self.pis()]

    def update_project_list(self, uname: str) -> None:
        """MATLAB ``updateProjectList``: projects of the user, ``{'none'}`` when there are none.

        The selected project is kept when it is in the new list, else the first item is
        selected (a MATLAB drop-down's rule when its items change).
        """
        projects = self.user_projects(uname)
        self.projects = projects if projects else ["none"]
        if self.project not in self.projects:
            self.project = self.projects[0]

    # ------------------------------------------------------------------ selection chain
    def project_changed(self, project: str, fetched: Fetched | None = None) -> None:
        """MATLAB ``DataProjectDropDownValueChanged``."""
        if fetched is not None:
            self.site.keep_project(fetched.project, fetched.contains, fetched.table)
        self.project = project
        self.update_mice()

    def update_mice(self, *, keep: bool = False) -> None:
        """MATLAB ``updateMice``: mice of the project, last one selected (with ``keep``, the present one if it is there).

        Mice are ``unique(ExpLog.animalid(strcmp(ExpLog.project, project)))`` (sorted, exact
        project name); the last is selected and the ExpIDs list is refilled.

        Differences from MATLAB
        -----------------------
        When the project has no mice, the ExpIDs, StackIDs and Files lists are emptied;
        MATLAB leaves the previous mouse's lists on screen.
        """
        proj = np.array([t == self.project for t in self._text_col("project")], dtype=bool)
        animals = np.asarray(self._text_col("animalid"), dtype=object)[proj]
        self.mice = sorted(set(animals.tolist()))
        if self.mice:
            if not keep or self.mouse not in self.mice:
                self.mouse = self.mice[-1]
            self.update_exp_ids()
        else:
            self.mouse = ""
            self._clear_exp_lists()

    def mice_changed(self, mouse: str) -> None:
        """MATLAB ``DataMiceDropDownValueChanged``: ExpIDs of the mouse, info line with its name."""
        self.mouse = mouse
        self.update_exp_ids()
        self.update_info(mouse)

    def _clear_exp_lists(self) -> None:
        self.exp_ids = np.empty(0, dtype=np.int64)
        self.site_ids_of_mouse = np.empty(0, dtype=np.int64)
        self.exp_items, self.exp_colours, self.exp_selection = [], [], []
        self.site_id, self.exp_group = None, np.empty(0, dtype=np.int64)
        self.stack_items, self.file_types, self.file_selection = [], [], []

    def update_exp_ids(self) -> None:
        """MATLAB ``updateExpIDs``: the ExpIDs list of the selected project and mouse.

        Rows are ``contains(project) & contains(animalid)`` (see ``match``); ExpIDs are
        ``unique(..., 'stable')``; site ID, comment and exp group code come from each ExpID's
        first row. Each line has four texts: ExpID, SiteID, exp group code (``<project>-<acode>``, empty without one) and
        comment. Colour from the raw-data status of the ExpID's first ExpLog row
        (status + 1: 3 green, 2 magenta, 1 red), otherwise blue when an adata file exists,
        otherwise black.

        The selected items are kept when their texts are still in the list, otherwise the
        first item is selected. Then :meth:`update_stack_ids`.

        Differences from MATLAB
        -----------------------
        MATLAB joins the four texts to one, with ``'*'`` for an empty code. The code is shown with its project, and with three digits. An empty list empties the StackIDs and Files lists (MATLAB fails in
        ``updateStackIDs``).
        """
        old = [self.exp_items[i] for i in self.exp_selection if i < len(self.exp_items)]
        rows = np.flatnonzero(self._sel("project", self.project) & self._sel("animalid", self.mouse))
        expid = self._col("expid")
        ids, first = _unique_stable(expid[rows].tolist())
        first_rows = rows[first] if rows.size else rows
        self.exp_ids = np.asarray(ids, dtype=np.int64)
        self.site_ids_of_mouse = self._col("siteid")[first_rows].astype(np.int64)
        comments = np.asarray(self._text_col("comment"), dtype=object)[first_rows]
        acodes = np.asarray(self._text_col("expgroupcode"), dtype=object)[first_rows]
        projects = np.asarray(self._text_col("project"), dtype=object)[first_rows]
        self.exp_items = [
            (_num2str(e), _num2str(s), code_name(p, a), " ".join(str(c).split()))
            for e, s, p, a, c in zip(self.exp_ids, self.site_ids_of_mouse, projects, acodes, comments)
        ]
        self.failed = set()
        self.exp_colours = self._exp_colours(self.exp_ids)
        keep = [i for i, t in enumerate(self.exp_items) if t in old]
        self.exp_selection = keep if keep else ([0] if self.exp_items else [])
        if not self.exp_items:
            self._clear_exp_lists()
            return
        self.update_stack_ids()

    def _exp_colours(self, exp_ids: np.ndarray) -> list[str]:
        expid = self._col("expid")
        status = np.asarray(self._col("rawdatastatus"), dtype=np.float64)
        first_row: dict[int, int] = {}
        for i, e in enumerate(expid.tolist()):
            first_row.setdefault(int(e), i)
        pi, animal = self._text_col("pi"), self._text_col("animalid")
        rows = [first_row[e] for e in exp_ids.tolist()]
        self.exp_folders = {int(e): (pi[i], animal[i]) for e, i in zip(exp_ids, rows)}
        has_adata = np.isin(exp_ids, self.site.adata_exp_ids(self.exp_folders.values()))
        out = []
        for k, e in enumerate(exp_ids.tolist()):
            flag = status[first_row[int(e)]] + 1
            if flag == 3:
                out.append("green")
            elif flag == 2:
                out.append("magenta")
            elif flag == 1:
                out.append("red")
            elif has_adata[k]:
                out.append("blue")
            else:
                out.append("black")
        return out

    def exp_ids_changed(self, selection: Sequence[int]) -> None:
        """MATLAB ``ExpIDsListBoxValueChanged``; ``selection``: 0-based selected items."""
        sel = sorted({int(i) for i in selection if 0 <= int(i) < len(self.exp_items)})
        if not sel:
            raise ValueError("select at least one ExpID")
        self.exp_selection = sel
        self.update_stack_ids()

    def files_changed(self, selection: Sequence[int]) -> None:
        """Selection of the Files list (MATLAB ``FilesListBox.Value``); 0-based items."""
        self.file_selection = sorted({int(i) for i in selection if 0 <= int(i) < len(self.file_types)})

    def update_stack_ids(self) -> None:
        """MATLAB ``updateStackIDs``: StackIDs and file types of the first selected ExpID.

        StackIDs are all ExpLog rows of that ExpID, in ExpLog order, shown as
        ``'<stackid> - <comment>'``. ``site_id`` is its site and ``exp_group`` the ExpIDs of
        the mouse at that site. The Files list is :meth:`Site.file_types` or
        ``{'no data'}``; the selected file types are kept when present. If no images are among them any more, or
        nothing was selected before, the images of the primary channel are selected, with the aux file.

        Differences from MATLAB
        -----------------------
        MATLAB selects the first item. When the raw data folder of the experiment cannot be listed, the Files list is
        ``{'no data'}`` and a warning is logged (MATLAB fails).
        """
        k = self.exp_selection[0]
        exp_id = int(self.exp_ids[k])
        rows = np.flatnonzero(self._col("expid") == exp_id)
        self.site_id = int(self.site_ids_of_mouse[k])
        self.exp_group = self.exp_ids[self.site_ids_of_mouse == self.site_id]
        stack = self._col("stackid")[rows]
        comments = np.asarray(self._text_col("comment"), dtype=object)[rows]
        self.stack_items = [f"{_num2str(s)} - {c}" for s, c in zip(stack, comments)]
        old = [self.file_types[i] for i in self.file_selection if i < len(self.file_types)]
        try:
            ftypes = list(self.site.file_types(exp_id))
        except OSError as err:
            log.warning("cannot list the raw files of exp %d: %s", exp_id, err)
            ftypes = []
        self.file_types = ftypes if ftypes else ["no data"]
        keep = [i for i, t in enumerate(self.file_types) if t in old]
        images = (".bin", ".wid")
        if not keep or (any(t.endswith(images) for t in old) and not any(self.file_types[i].endswith(images) for i in keep)):
            main = next((c.name.removeprefix("ch") for c in self.site.channels(exp_id)), "")
            shown = [t for t in self.file_types if t in (f"{main}.bin", f"{main}.wid")]
            shown = shown or [t for t in self.file_types if t.endswith(images)]
            keep = [i for i, t in enumerate(self.file_types) if i in keep or t in shown or (not keep and t == ".lvd")]
        self.file_selection = keep if keep else [0]

    # ------------------------------------------------------------------ selected things
    @property
    def selected_exp_ids(self) -> np.ndarray:
        """ExpIDs of the selected items (MATLAB ``app.expIDs(app.ExpIDsListBox.ValueIndex)``)."""
        return self.exp_ids[self.exp_selection]

    def _first_selected(self) -> int:
        if not self.exp_selection:
            raise LookupError("no ExpID selected")
        return int(self.exp_ids[self.exp_selection[0]])

    @property
    def selected_file_types(self) -> list[str]:
        """Selected file types, without the ``'no data'`` placeholder."""
        return [self.file_types[i] for i in self.file_selection if self.file_types[i] != "no data"]

    def batch_exp_ids(self, answer: str) -> np.ndarray:
        """ExpIDs of one of :data:`BATCH_CHOICES`, or those of the project that were recorded :data:`TODAY`.

        ``'Only selected'``: those selected in the list; ``'Only this animal'``: ExpIDs whose
        project and mouse contain the selected ones; ``'All project experiments'``: the same
        for the project alone.

        Returns
        -------
        numpy.ndarray
            int64, sorted, each once (MATLAB ``unique``).

        Differences from MATLAB
        -----------------------
        MATLAB asks for ExpIDs in the Command Window ("Manually select") and has no answer for
        the ones selected in the list.
        """
        if answer == BATCH_CHOICES[0]:
            return np.unique(self.selected_exp_ids).astype(np.int64)
        if answer == TODAY:
            rows = np.flatnonzero(self._sel("project", self.project))
            today = self.clock().date()
            dates = np.asarray(self._col("stackdate"), dtype=object)[rows]
            new = [recorded_on(v) == today for v in dates]
            return np.unique(self._col("expid")[rows[new]]).astype(np.int64)
        if answer not in BATCH_CHOICES:
            raise ValueError(f"unknown answer {answer!r}")
        rows = self._sel("project", self.project)
        if answer == BATCH_CHOICES[1]:
            rows = rows & self._sel("animalid", self.mouse)
        return np.unique(self._col("expid")[rows]).astype(np.int64)

    def without_channels(self, exp_ids: Sequence[int], *, new: bool = False) -> dict[tuple[str, str], list[int]]:
        """The experiments that need an exp group code first that says what their channels are (:meth:`Site.unknown_channels`).

        By project and the code that they have now (empty for none). ``new``: without those that have an adata file, which are
        not registered again. What the codes say is read from the ExpLog again if any experiment has more than one channel.
        """
        site, out, listed = self.site, {}, {}
        site.forget_codes()
        for e in map(int, exp_ids):
            if not (new and site.adata_path(e).is_file()) and site.unknown_channels(e, listed):
                out.setdefault((site.project(e), site.code_of(e)), []).append(e)
        return out

    # ------------------------------------------------------------------ buttons
    def data_load(self) -> Any:
        """MATLAB ``DataLoadButtonPushed``: load the selected file types of the first ExpID.

        :func:`calliopy.data.load_exp` with the site's locations and the recorded channels; the
        result is kept in :attr:`loaded` (MATLAB assigns the variables and ``loaded_exp``
        into the base workspace).

        Raises
        ------
        ValueError
            No file type is selected.
        """
        from .. import data as _data

        exp_id = self._first_selected()
        ftypes = self.selected_file_types
        if not ftypes:
            raise ValueError("select the file types to load")
        self.update_info(f"Loaded experiment {exp_id}")
        log.info("Loading Exp --- %d --- %s", exp_id, self.clock().strftime("%d-%b-%Y %H:%M:%S"))
        main, *others = [c.name for c in self.site.channels(exp_id)] or [DEFAULT]
        self.loaded = _data.load_exp(
            exp_id, ftypes, self.site.exp_log_of(exp_id),
            raw_data_dir=self.site.raw_data_dir, adata_dir=self.site.adata_dir,
            main_channel=main, secondary_channels=others)
        self.loaded_exp_id = exp_id
        return self.loaded

    def files_to_view(self) -> list[Path]:
        """The files of the selected types of the first ExpID, for all its StackIDs (new in Python).

        Raises
        ------
        ValueError
            No file type is selected, or there is no file of the selected types.
        """
        exp_id = self._first_selected()
        ftypes = set(self.selected_file_types)
        if not ftypes:
            raise ValueError("select the file types to load")
        folder = self.site.raw_data_folder(exp_id)
        names = sorted(p.name for p in folder.iterdir())
        files = []
        for stack in dict.fromkeys(self.site.stack_ids(exp_id).tolist()):
            start = re.compile(rf"S1-T{stack}(?!\d)_?(?:ch)?")
            files += [folder / n for n in names if (m := start.match(n)) and n[m.end():] in ftypes]
        if not files:
            raise ValueError(f"no files of the selected types for experiment {exp_id}")
        return files

    def register_data(self, exp_ids: Sequence[int], *, reg_on_ch: int = 1, missing: str | None = None) -> list:
        """MATLAB ``RegisterdataButtonPushed`` after the question: register.

        :func:`calliopy.app.register_exp` with this session's ``stop_on_error`` and, if not given,
        ``missing``.
        """
        from .. import app as _k

        ids = [int(e) for e in exp_ids]
        self.last_results = _k.register_exp(self.site, ids, reg_on_ch=reg_on_ch,
                                            missing=missing or self.missing, stop_on_error=self.stop_on_error)
        return self.last_results

    def calc_act(self, exp_ids: Sequence[int], *, calc_on_ch: int = 1, missing: str | None = None) -> list:
        """MATLAB ``CalcactButtonPushed`` after the questions (:func:`calliopy.app.calc_act`)."""
        from .. import app as _k

        ids = [int(e) for e in exp_ids]
        self.last_results = _k.calc_act(self.site, ids, calc_on_ch=calc_on_ch,
                                        missing=missing or self.missing, stop_on_error=self.stop_on_error)
        return self.last_results

    def recalc_act(self, exp_ids: Sequence[int], *, calc_on_ch: int = 1) -> list:
        """Calculate activity and projections of two-photon data that were registered again (new in Python).

        MATLAB's ``calc_act(ExpID, ch, 1)`` keeps the projections of the old registration.
        """
        from .. import app as _k
        from ..io import write_adata

        ids = [int(e) for e in exp_ids]
        for e in ids:
            self.site.check_raw_files(e)  # before anything is deleted
        for e in ids:
            write_adata(self.site.adata_path(e), {}, "Delete the projections of the old registration", remove=["projections"])
        self.last_results = _k.calc_act(self.site, ids, calc_on_ch=calc_on_ch, override=True, stop_on_error=self.stop_on_error)
        return self.last_results

    def check_adata(self, exp_ids: Sequence[int], *, forget: bool = True) -> list:
        """MATLAB ``checkadataButtonPushed`` after the question (:func:`calliopy.app.adata_check`).

        If the installation can save the raw-data status (``set_raw_data_status``), each
        result is saved as such, and experiments that have a status are left out (MATLAB:
        "already checked"); reset the status to check them again. Without it the result is
        only in the adata file.

        ``forget=False``: what was read from the ExpLog is kept although a status was saved, for a
        caller that reads it again by itself. The experiments can be of any project.

        Differences from MATLAB
        -----------------------
        A status that could not be saved is an error of that experiment.
        """
        from .. import app as _k

        ids = [int(e) for e in exp_ids]
        save = self.site.save_function("set_raw_data_status")
        saved = False
        try:
            if save is None:
                self.last_results = _k.adata_check(self.site, ids, stop_on_error=self.stop_on_error)
                return self.last_results
            status, self.last_results = {e: self._saved_status(e) for e in ids}, []
            for e in ids:
                if status[e] is not None:
                    log.info("ExpID %d is already checked - skipping", e)
                    continue
                result = _k.adata_check(self.site, [e], stop_on_error=self.stop_on_error)[0]
                if result.passed is not None:
                    try:
                        report = save({"status": {e: int(result.passed)}}, dry_run=False)
                        if report.errors or not report.saved:
                            raise RuntimeError("; ".join(report.errors) or "no reason given")
                        saved = True
                    except Exception as err:
                        problem = RuntimeError(f"exp {e} was checked, but its raw data status was not saved: {err}")
                        if self.stop_on_error:
                            raise problem from err
                        result = result._replace(error=problem)
                self.last_results.append(result)
        finally:
            if saved and forget:
                self.site.forget()
        return self.last_results

    # raw data status ----------------------------------------------------------------
    def raw_data_status(self, exp_ids: Sequence[int]) -> dict[int, int | None]:
        """Raw-data status of experiments of the selected project: 0, 1, 2 or None (not checked)."""
        expid, status = self._col("expid"), np.asarray(self._col("rawdatastatus"), dtype=np.float64)
        out: dict[int, int | None] = {}
        for e in map(int, exp_ids):
            rows = np.flatnonzero(expid == e)
            if rows.size == 0:
                raise LookupError(f"experiment {e} is not in project {self.project}")
            out[e] = None if np.isnan(status[rows[0]]) else int(status[rows[0]])
        return out

    def _saved_status(self, exp_id: int) -> int | None:
        """Raw-data status of an experiment of any project."""
        table = self.site.exp_log_of(exp_id)
        rows = exp_log_rows(table, exp_id)
        if rows.size == 0:
            raise LookupError(f"no experiment {exp_id} in the ExpLog")
        value = np.asarray(table["rawdatastatus"], dtype=np.float64)[rows[0]]
        return None if np.isnan(value) else int(value)

    def failed_exp_ids(self, answer: str) -> list[int]:
        """ExpIDs for "Inspect failed" (MATLAB ``inspectfailedButtonPushed``).

        ``answer`` is one of :data:`BATCH_CHOICES`. Of the animal or the project: those with
        status 0. Of the selected ones: all, without those whose raw data are marked for deletion
        (MATLAB would set these back to 1).
        """
        status = self.raw_data_status(self.batch_exp_ids(answer).tolist())
        if answer == BATCH_CHOICES[0]:
            return [e for e, s in status.items() if s != 2]
        return [e for e, s in status.items() if s == 0]

    def after_batch(self) -> None:
        """Refresh the ExpIDs list after a batch (MATLAB ``updateExpIDs`` after check adata)."""
        if self.mouse:
            self.update_exp_ids()

    def history(self, exp_ids: Sequence[int]) -> str:
        """What was done to the adata files of experiments (:func:`calliopy.io.read_history`), the last change first."""
        from ..io import history_text, read_history

        parts = []
        for e in exp_ids:
            path = self.site.adata_path(int(e))
            lines = [history_text(x) for x in reversed(read_history(path))] if path.is_file() else ["not registered yet"]
            parts.append("\n\n".join([f"Experiment {int(e)}", *(lines or ["nothing recorded"])]))
        return "\n\n\n".join(parts)

    def reload_adata(self) -> None:
        """MATLAB ``ReloadadataButtonPushed``: list the adata files again and recolour."""
        if self.mouse:
            self.update_exp_ids()

    def list_failed(self) -> dict[int, bool]:
        """MATLAB ``ListfailedButtonPushed`` (``kalliope_callback_list_failed_registration``).

        For every ExpID of the project and mouse, whether a ``registration_parameters*``
        variable of its adata file has ``status == 'FAILED'``
        (:func:`calliopy.twophoton.registration_failed`); an ExpID without a readable adata
        file counts as not failed ("ExpID %i is not registered. Skipping it"). The failed ones are in ``failed``, and the list
        says so in place of their stage.

        Returns
        -------
        dict
            ``{exp_id: failed}``.

        Differences from MATLAB
        -----------------------
        Results are matched to the list by ExpID. MATLAB computes them for the sorted
        ExpIDs and writes them by position into the list, which is in ExpLog order, so it
        marks the wrong lines when the two orders differ. MATLAB puts ``' - FAILED'`` into the texts and takes code and comment
        out of all of them.
        """
        from ..twophoton import registration_failed

        proj = self._sel("project", self.project) & self._sel("animalid", self.mouse)
        ids = np.unique(self._col("expid")[proj]).astype(np.int64)
        failed: dict[int, bool] = {}
        for e in ids.tolist():
            try:
                path = self.site.adata_path(e)
                with_rp = _load_vars(path, [n for n in _adata_variables(path)
                                            if n.startswith("registration_parameters")])
                failed[e] = bool(registration_failed(with_rp))
            except Exception:  # noqa: BLE001 - MATLAB: catch ME -> not registered
                failed[e] = False
                log.info("ExpID %i is not registered. Skipping it", e)
        self.failed = {e for e, is_failed in failed.items() if is_failed}
        return failed

    # check reg ---------------------------------------------------------------------
    def is_widefield(self, exp_id: int) -> bool:
        """True when the ExpID info has widefield file lists (MATLAB ``CheckregButtonPushed``)."""
        info = self.site.exp_info(int(exp_id), suppress_warning=False)
        return any(k in info for k in WID_FIELDS)

    def check_reg_exp_ids(self, answer: str) -> np.ndarray:
        """ExpIDs of Check reg for widefield data.

        ``'Entire SiteID'``: ``expIDs_in_siteID`` of the first selected ExpID;
        ``'Just seletected ExpIDs'``: ``unique([site_id; selected])`` (sorted).
        """
        sel = self.selected_exp_ids
        info = self.site.exp_info(int(sel[0]))
        if answer == CHECK_REG_CHOICES[0]:
            return np.asarray(info["expIDs_in_siteID"], dtype=np.int64).ravel()
        if answer == CHECK_REG_CHOICES[1]:
            return np.unique(np.concatenate([[int(info["site_id"])], sel])).astype(np.int64)
        raise ValueError(f"unknown answer {answer!r}")

    def check_registration_2p(self, exp_ids: Sequence[int]) -> list:
        """Figures of MATLAB ``check_registration(ExpID)`` for each ExpID.

        Loads ``dx``, ``dy``, ``template`` (and ``template_sec`` when present and not
        empty) from the adata file and draws
        :func:`calliopy.twophoton.plot_check_registration`. An ExpID whose adata cannot be
        read is skipped with "couldn't load Adata for ExpID [..]" (MATLAB).

        Returns
        -------
        list of (exp_id, Figure)

        Differences from MATLAB
        -----------------------
        The figure title is ``'<mouse>  <ExpID>  <comment>'`` for all layouts (MATLAB names
        only multi-layer figures); the shift-click registration log is not shown.
        """
        from ..twophoton import plot_check_registration

        out = []
        for e in [int(x) for x in exp_ids]:
            try:
                v = _load_vars(self.site.adata_path(e), ("dx", "dy", "template", "template_sec"))
                dx, dy, template = v["dx"], v["dy"], v["template"]
            except Exception as err:  # noqa: BLE001 - MATLAB: try load ... catch -> skip
                log.warning("couldn't load Adata for ExpID [%i] (%s)", e, err)
                continue
            el = self.site.exp_log_of(e)
            rows = np.flatnonzero(np.asarray(el["stackid"]) == e)
            comment = _text(el["comment"][rows[0]]) if rows.size else ""
            mouse = _text(el["animalid"][rows[0]]) if rows.size else ""
            title = f"{mouse}  {e}  {comment}".strip()
            out.append((e, plot_check_registration(dx, dy, template, title=title)))
            sec = v.get("template_sec")
            if sec is not None and np.size(sec) > 0:
                out.append((e, plot_check_registration(dx, dy, sec, title=title + " (template_sec)")))
        return out

    def check_registration_widefield(self, exp_ids: Sequence[int]) -> WidCheckFrames:
        """Frames of MATLAB ``check_registration_widefield(ExpIDs)``.

        The site's origin ``first_frame`` followed by every other ExpID's ``first_frame``
        warped with its ``tform`` (:func:`calliopy.widefield.warp_image`, output size of
        the frame); an empty ``tform`` keeps the frame; an ExpID without a readable adata
        file gives a black frame (MATLAB warns "Can't find Adata file"). Two-channel data
        give one stack per channel (``tform_ch525``/``tform_ch610``) and the channel-map
        pair of the origin.

        Raises
        ------
        ValueError
            The ExpIDs are not all of one site (MATLAB's error), or a transform is stored as
            a MATLAB object calliopy cannot decode.

        Differences from MATLAB
        -----------------------
        In the two-channel branch a missing adata file raises (as MATLAB, which has no
        try there). Returned for display with :func:`calliopy.viewstack.view_stack`;
        MATLAB opens the viewers itself.
        """
        from ..widefield import warp_image

        ids = [int(e) for e in exp_ids]
        tables = [self.site.exp_log_of(e) for e in ids]
        sites = {int(el["siteid"][r[0]]) for e, el in zip(ids, tables) if (r := exp_log_rows(el, e)).size}
        if len(sites) != 1:
            raise ValueError("All provided ExpIDs should belong to the same SiteID")
        orig = sites.pop()
        orig_path = self.site.adata_path(orig)
        ov = _load_vars(orig_path, ("first_frame", "first_frame_ch525", "first_frame_ch610", "tform_ch_map"))
        order = [orig] + [e for e in ids if e != orig]
        if "first_frame" in ov:
            base = np.asarray(ov["first_frame"])
            frames = [base]
            for e in order[1:]:
                try:
                    v = _load_vars(self.site.adata_path(e), ("first_frame", "tform"))
                    ff = np.asarray(v["first_frame"])
                except Exception:  # noqa: BLE001 - MATLAB: try load ... catch -> black frame
                    log.warning("Can't find Adata file for ExpID %i. Will assign black frame", e)
                    frames.append(np.zeros(base.shape[:2], dtype=base.dtype))
                    continue
                a = _tform_matrix(v.get("tform"))
                frames.append(ff if a is None else warp_image(ff, a, ff.shape[:2]))
            return WidCheckFrames(tuple(order), (np.stack(frames, axis=2),), ("",), None)
        stacks = []
        for ch in ("ch525", "ch610"):
            frames = [np.asarray(ov[f"first_frame_{ch}"])]
            for e in order[1:]:
                v = _load_vars(self.site.adata_path(e), (f"first_frame_{ch}", f"tform_{ch}"))
                ff = np.asarray(v[f"first_frame_{ch}"])
                a = _tform_matrix(v.get(f"tform_{ch}"))
                frames.append(ff if a is None else warp_image(ff, a, ff.shape[:2]))
            stacks.append(np.stack(frames, axis=2))
        b = np.fliplr(stacks[1][:, :, 0])
        cm = _tform_matrix(ov.get("tform_ch_map"))
        b = b if cm is None else warp_image(b, cm, b.shape[:2])
        return WidCheckFrames(tuple(order), tuple(stacks), ("ch525", "ch610"), (stacks[0][:, :, 0], b))

    # fix reg -----------------------------------------------------------------------
    def fix_registration(self, exp_ids: Sequence[int], method: str, **options) -> list:
        """MATLAB ``FixregButtonPushed`` after its questions (:func:`calliopy.app.fix_registration`)."""
        from .. import app as _k

        self.last_results = _k.fix_registration(self.site, [int(e) for e in exp_ids], method,
                                                stop_on_error=self.stop_on_error, **options)
        return self.last_results

    def fix_reg_manual_paths(self) -> tuple[int, Path, Path | None]:
        """Adata files for "Wid - Manual" (MATLAB ``register_widefield_exp_manual``).

        Uses the first selected ExpID ("This only works for 1 ExpID - using first"). The
        origin is the adata file of the ExpID's site; None for a two-channel origin
        (``tform_ch_map`` present: the channel map is fixed).

        Returns
        -------
        (exp_id, adata_path, origin_adata_path)
        """
        if len(self.exp_selection) > 1:
            log.info("This only works for 1 ExpID - using first")
        e = self._first_selected()
        path = self.site.adata_path(e)
        if "tform_ch_map" in _adata_variables(path):
            log.info("This is a 2ch origin - assuming you want to fix the channel alignment")
            return e, path, None
        site_id = int(self.site.exp_info(e)["site_id"])
        return e, path, self.site.adata_path(site_id)

    # roi data ----------------------------------------------------------------------
    def roi_site_files(self) -> list[tuple[int, Path]]:
        """ExpIDs and adata files of the two-photon site of the first selected ExpID, in the order of time; none for other data.

        Experiments without an adata file are left out.

        Raises
        ------
        FileNotFoundError
            The selected ExpID has no adata file.
        """
        from ..roiquest._load import var_names
        from ._regcheck import site_entries

        e = self._first_selected()
        path = Path(self.site.adata_path(e))
        if not path.is_file():
            raise FileNotFoundError(f"Exp {e} has no adata file. Register it first.")
        names = var_names(path)
        if not {"template", "dx", "dy"} <= names or names & {"first_frame", "first_frame_ch525"}:
            return []
        entries = sorted(entry.exp_id for entry in site_entries(self.site, [e]))
        files = [(k, Path(self.site.adata_path(k))) for k in entries]
        return [(k, p) for k, p in files if p.is_file()]

    def roi_widefield_file(self) -> tuple[list[int], Path] | None:
        """ExpIDs of the widefield site of the first selected ExpID and the adata file of the first; None for other data."""
        from ..roiquest._load import var_names
        from ._regcheck import site_entries

        e = self._first_selected()
        names = var_names(self.site.adata_path(e))
        if not names & {"first_frame", "first_frame_ch525"} or "is_eeg" in names:
            return None
        ids = sorted(entry.exp_id for entry in site_entries(self.site, [e]))
        return ids, Path(self.site.adata_path(ids[0]))

    def roi_data_target(self) -> tuple[int, Path, Path | None]:
        """Adata file RoiQuest opens for the first selected ExpID, and its chronic original.

        As MATLAB ``RoiQuest(expID, 'explog', ExpLog)`` (``utils.expid2adataPath``).

        Raises
        ------
        FileNotFoundError
            The ExpID has no adata file.
        """
        from ..roiquest._load import expid2adata_path

        e = self._first_selected()
        path, orig = expid2adata_path(e, self.site.adata_dir, self.site.exp_log_of(e))
        return e, Path(path), None if orig is None else Path(orig)


def _adata_variables(path: Path) -> tuple[str, ...]:
    from ..io import load_adata

    return tuple(load_adata(path).variables)
