"""The calliopy window (PySide6): the Data tab, and the frame around the other tabs.

Port of the window of calliope ``kalliope.mlapp`` (the other tabs are in files of their own), for its
Data tab: user drop-down with the Alumni check box and the Ready lamp, project and mouse drop-downs,
ExpIDs, StackIDs and Files lists, the data buttons and the info area. All state and logic live in
:class:`~calliopy.app._session.CalliopySession`; this module turns widget events into session calls,
asks MATLAB's questions with dialogs and redraws the lists. The look comes from :mod:`calliopy.labstyle`.

Register data, Calculate activity, Check adata and new registrations go into a list of jobs
(:mod:`calliopy.app._jobs`), which run one after the other while the window is used. Other steps that
take a moment (Load, Reload adata, List failed) run in a worker thread: the window says "Working" while it runs, the action
buttons are disabled, log lines appear in the info area, and an error is shown in the red strip
until it is acknowledged, and in the info area.

When the site has an :class:`~calliopy.app.Account`, the window opens first and signs in
and reads the ExpLog in a worker thread. If that fails, everything that needs the ExpLog is
grayed out and a line under the header says why, with a button to try again.

When the site has a ``user_dir``, what a person does goes into their log there (:mod:`calliopy.app._userfiles`),
the Log panel shows what they did before, and some choices of the window are kept for the next time.

What calliopy was doing when it stopped responding or closed by itself is kept too (:mod:`calliopy.app._crash`), and can be
reported at the next start.
"""

from __future__ import annotations

import contextlib
import datetime
import getpass
import logging
import queue
import re
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from PySide6.QtCore import QByteArray, QEvent, Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .. import __version__, symbol
from .. import _qt as qt
from ..dataviewer import launch_viewer
from ..explog._client import is_client
from ..io import set_person
from ..io._guard import is_writing, stop_writing
from ..labstyle import SIZE, Panel, ProblemStrip, StatusDot, set_kind
from ..protect import ProtectedError, check_write, save_records
from . import _chain, _recordings, _stage
from . import _report as report
from ._channels import says
from ._check_tab import CheckTab
from ._code_dialogs import CODE_TIP, CODE_TITLE, ask_code, ask_definition
from ._crash import FROZE, RESTARTED, Crash, Watch, left_over, on_console_closed
from ._dispatch import ExpResult, inspect_adata
from ._images_tab import ImagesTab
from ._jobs import (
    COPY,
    MERGED,
    RUNNING,
    Job,
    JobList,
    JobStoppedError,
    ViewerOpening,
    duration_text,
)
from ._metafile_tab import MetafileTab, ask_choices
from ._mice_tab import MiceTab
from ._pages import Pages
from ._project_tab import ProjectTab
from ._report_window import ReportWindow
from ._session import (
    BATCH_CHOICES,
    CANCEL,
    DATA_FUNCTIONS,
    SAVE,
    TAB_FUNCTIONS,
    TODAY,
    CalliopySession,
    ExpGroupCode,
    code_name,
    exp_group_codes,
)
from ._site import RECENT_DAYS, SaveReport, Site
from ._twophoton import has_roi_activity
from ._usage import Usage
from ._userfiles import ACTION, LINE, UserFiles, add_left

__all__ = ["CalliopyWindow", "run"]

log = logging.getLogger("calliopy.app")

TITLE = "calliopy"
TAB_ICONS = {"Data": "stack", "To check": "list-checks", "Mice": "mouse-animal", "Project": "folders", "Metafile": "table",
             "Images": "microscope"}
TAB_NAMES = {"Metafile": "Merged datasets", "Images": "Import images"}
"""What the bar calls a page of ``TAB_FUNCTIONS``, where that is not its key."""
STATES = {"red": (_stage.FAILED, "error"), "magenta": (_stage.CHECKED, "ok"), "green": ("to be deleted", "idle"),
          "blue": ("...", "text_secondary"), "black": ("", "")}
"""Word and role for MATLAB's colours of the experiments: raw data status 0, 1 and 2. Those without a status show the stage
that their adata file has reached, as soon as it was read."""
STAGE_ROLES = {_stage.FAILED: "error", _stage.CHECKED: "ok", _stage.NOTHING: "idle", _stage.NOT_BACKED_UP: "warning"}
NEEDS_RAW = ("load", "register", "check_reg", "roi_data", "calc_act", "check_adata")
"""Buttons that are gray while none of the selected experiments is in the raw data yet."""

_MSG_REGISTER = "Which experiments do you want to register? How long it takes is shown in the list of jobs."
_MSG_CALC = "For which experiments do you want to calculate activity?"
_MSG_CHECK = "For which experiments do you want to check the adata?"
BACKUP_TITLE, CHECK_TITLE = "Primary backup", "Check backup"
_MSG_COPY = ("Which experiments do you want to copy into the raw data? Those that are there already are left out.\n\n"
             "A recording that you miss here is not in the ExpLog yet: export your lab notes, then press Read ExpLog again.")
_MSG_INSPECT = "Which experiments do you want to look at? Of the animal and the project: those that have not passed the check."

def _some(items: Sequence, most: int) -> str:
    """The first of a list in one line, and how many more there are."""
    more = len(items) - most
    return ", ".join(map(str, items[:most])) + (f" and {more} more" if more > 0 else "")


class _QueueHandler(logging.Handler):
    """Puts formatted log records into a queue (any thread); the window shows them."""

    def __init__(self, q: queue.Queue):
        super().__init__(logging.INFO)
        self.q = q

    def emit(self, record):
        try:
            self.q.put(("log", self.format(record)))
        except Exception:  # noqa: BLE001  # pragma: no cover - logging must not raise
            self.handleError(record)

class CalliopyWindow(qt.Window):
    """The window of calliopy around a :class:`CalliopySession`.

    Parameters
    ----------
    session : CalliopySession
        Started session (:meth:`CalliopySession.startup` already called), or one that
        :meth:`sign_in` starts when its site has an account.
    dialogs : object, optional
        Dialogs (``questdlg``, ``askstring``, ``msgbox``, ``listdlg``) as
        ``calliopy._qt.Dialogs``; tests pass a fake.
    threaded : bool, default True
        Run long steps in a worker thread. ``False`` runs them in the calling thread
        (tests).

    Attributes
    ----------
    busy : bool
        A long step is running.
    signed_in_as : str
        Person who is signed in (empty without :class:`~calliopy.app.Account`).
    explog_problem : str
        Why the ExpLog cannot be used (empty: it can).
    last_problem : Problem, Crash or None
        The last error that was shown, or the crash that is being reported, for "Report a problem".
    figures : list
        Figures and viewers opened by Check reg (kept so they are not garbage collected).
    """

    ACTION_BUTTONS = ("load", "register", "check_reg", "calc_act", "roi_data",
                      "check_adata", "reload_adata", "history", "list_failed", *DATA_FUNCTIONS)

    def __init__(self, session: CalliopySession, *, dialogs=None, threaded: bool = True):
        super().__init__(TITLE)
        self.session = session
        self.dialogs = dialogs if dialogs is not None else qt.Dialogs(self)
        self.threaded = threaded
        self.reading: set[str] = set()  # projects that are read again while the window is used
        self.stages: dict[int, str] = {}  # of the experiments whose adata files were looked at
        self._stage_files = _stage.Stages()
        self._stages_wanted = self._stages_run = False  # to be read again; the thread that reads them runs
        self.busy = False
        self._queue: queue.Queue = queue.Queue()
        self._speeds = qt.settings("speeds")  # how fast this computer was, for the estimated time ("jobs": before registration got faster)
        speeds = {k: float(self._speeds.value(k)) for k in self._speeds.childKeys()}
        self.jobs = JobList(lambda job: self._queue.put(("job", job)), speeds, threaded=threaded)
        self._ended: list[Job] = []  # jobs that have ended while something else was going on
        self._shown_jobs: list[Job | ViewerOpening] = []
        self.openings: list[ViewerOpening] = []  # data viewers that are not open yet
        self.closing = False  # calliopy closes when no job is left
        self.metafile_tab: MetafileTab | None = None  # the list of jobs is made before it
        self.stopped = False  # calliopy closes as soon as no file is being saved
        self._worker: threading.Thread | None = None  # of the last step
        self.viewers: list[subprocess.Popen] = []  # data viewers that were opened
        self.animation = False  # the wings fold at the end
        self.signed_in_as = ""
        self._shown_for = ""  # person whose own user was selected after signing in
        self.explog_problem = "nobody is signed in" if session.site.account else ""
        self.files: UserFiles | None = None  # settings and log of the person who is there
        self.history: list[str] = []  # what that person did before calliopy was opened, newest first
        self._last_user = ""  # whose log and choices are used
        self._before: deque[dict] = deque(maxlen=200)  # for the log, while nobody is signed in yet
        self._notices: dict[str, QFrame] = {}
        self.last_problem: report.Problem | Crash | None = None
        self.steps: deque[str] = deque(maxlen=15)
        self._go_to: tuple[int, Callable[[], None] | None] | None = None
        self.report_window: ReportWindow | None = None
        self.figures: list = []
        self.registration = None  # the window of Check registration
        self.ask: Callable[..., Any] = ask_choices
        self.roiquest = None
        self.rois = None
        self._rois_of: list[int] = []
        self._handler = _QueueHandler(self._queue)
        self._handler.setFormatter(logging.Formatter("%(message)s"))
        self._logger = logging.getLogger("calliopy")
        self._old_level = self._logger.level
        if self._logger.getEffectiveLevel() > logging.INFO:
            self._logger.setLevel(logging.INFO)
        self._logger.addHandler(self._handler)
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._poll)

        self.panels: dict[str, QSplitter] = {}  # what the person can make larger or smaller
        self._moved = QTimer(self)  # the sizes are kept when the mouse has come to rest
        self._moved.setSingleShot(True)
        self._moved.setInterval(500)
        self._moved.timeout.connect(self._keep_sizes)
        session.on_info = lambda message: self._note(LINE, message)
        self._build()
        self.resize(1500, 860)
        self._here = qt.settings("window")  # shown there until it is known who the person is, so that the window does not jump
        self._place = ""  # where it was put last
        self._show_place(self._here.value("place"))
        crashes = Path(qt.settings("crashes").fileName()).with_name("crashes")
        self._show_crashes(left_over(crashes))  # before the log is opened, which takes them to the server
        self.crash = Watch(crashes, __version__)
        self._beat = QTimer(self)  # of its own: while a dialog is open that _poll has opened, Qt does not call _poll again
        self._beat.setInterval(1000)
        self._beat.timeout.connect(self._respond)
        if session.site.user_dir is not None and session.site.account is None:
            self._open_files(getpass.getuser())
            self._begin_log(1)
        if session.site.testing:
            self.notify("testing", "Testing version: raw data cannot be changed, and existing files in the adata folder "
                        "neither. Only files that calliopy has made itself can be changed.")
        self.refresh()
        self._poll()
        self._timer.start()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        gap, session = SIZE["gap"], self.session
        # top bar: who and what on the left, what the program is doing on the right
        self.user_box = qt.Choice()
        self.user_box.setMinimumWidth(180)
        self.user_box.picked.connect(lambda _: self.on_user())
        self.alumni_box = QCheckBox("Alumni")
        self.alumni_box.setChecked(session.alumni)
        self.alumni_box.clicked.connect(lambda: self.on_alumni())
        bar = QFrame()
        set_kind(bar, "bar")
        line = QHBoxLayout(bar)
        line.setSpacing(gap)
        for part in (qt.label("User"), self.user_box, self.alumni_box):
            line.addWidget(part)
        line.addStretch(1)
        self.who_text = qt.label("Not signed in")
        self.sign_in_button = qt.button("Sign in", self.on_sign_in)
        if session.site.account is not None:
            line.addWidget(self.who_text)
            line.addWidget(self.sign_in_button)
        self.lamp = StatusDot("ok", "Ready")
        self.lamp.setMinimumWidth(90)
        line.addWidget(self.lamp)
        self.report_button = qt.button("Report a problem", self.on_report)
        line.addWidget(self.report_button)

        self.problems = ProblemStrip()  # errors, until they are acknowledged
        self.problems.findChild(QLabel).setTextFormat(Qt.TextFormat.PlainText)
        self.notices = QVBoxLayout()  # lines that stay until they are dealt with (see notify)
        self.notices.setSpacing(gap)

        self.tabs = Pages()
        self.tabs.add(self._build_data(), "Data", TAB_ICONS["Data"])
        self.mice_tab = MiceTab(self)
        self.project_tab = ProjectTab(self)
        self.ask_code, self.ask_definition = ask_code, ask_definition
        self.metafile_tab = MetafileTab(self)
        self.images_tab = ImagesTab(self)
        self.tab_frames: dict[str, QWidget] = {}
        for name in TAB_FUNCTIONS:
            self.tab_frames[name] = {"Mice": self.mice_tab, "Project": self.project_tab, "Metafile": self.metafile_tab,
                                     "Images": self.images_tab}[name]
            self.tabs.add(self.tab_frames[name], TAB_NAMES.get(name, name), TAB_ICONS[name])
        self.check_tab = None  # there is one where steps start by themselves
        if _chain.is_used(session.site):
            self.check_tab = CheckTab(self)
            self.tabs.add(self.check_tab, "To check", TAB_ICONS["To check"])
        self.tabs.currentChanged.connect(lambda _: self._show_tabs())
        self.tabs.names_changed.connect(lambda shown: self._remember(page_names=shown))

        log_panel = Panel("Log")
        self.info = QPlainTextEdit()
        self.info.setReadOnly(True)
        self.info.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        set_kind(self.info, "log")
        log_panel.body.addWidget(self.info)
        split = QSplitter(Qt.Orientation.Vertical)
        split.setChildrenCollapsible(False)
        split.setHandleWidth(gap)
        split.addWidget(self.tabs)
        split.addWidget(log_panel)
        split.setStretchFactor(0, 4)
        split.setStretchFactor(1, 1)
        split.setSizes([680, 150])
        self.panels["log"] = split
        self._usual_sizes = {name: s.sizes() for name, s in self.panels.items()}
        for s in self.panels.values():
            s.splitterMoved.connect(lambda *_: self._moved.start())

        self.status = qt.label()
        content = QVBoxLayout()
        content.setContentsMargins(gap, gap, gap, gap)
        content.setSpacing(gap)
        content.addWidget(self.problems)
        content.addLayout(self.notices)
        middle = QHBoxLayout()
        middle.setSpacing(gap)
        middle.addWidget(self.tabs.bar)
        middle.addWidget(split, 1)
        content.addLayout(middle, 1)
        content.addWidget(self.status)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(bar)
        layout.addLayout(content, 1)

    def on_stay_open(self) -> None:
        """Do not close after the jobs."""
        self.closing = False
        self.notify("closing", "")

    def _build_data(self) -> QWidget:
        gap, session = SIZE["gap"], self.session
        self.project_box, self.mouse_box = qt.Choice(), qt.Choice()
        self.project_box.picked.connect(lambda _: self.on_project())
        self.mouse_box.picked.connect(lambda _: self.on_mouse())
        filters = QHBoxLayout()
        filters.setSpacing(gap)
        filters.addLayout(qt.field("Project", self.project_box), 2)
        filters.addLayout(qt.field("Mouse", self.mouse_box), 3)
        self.read_again_button = qt.button("Read ExpLog again", self.on_read_again)
        self.read_again_button.setToolTip("Show mice and experiments that were added since the project was chosen")
        if not is_client(session.site.connection):
            self.read_again_button.hide()  # the whole ExpLog was read at the start
        filters.addWidget(self.read_again_button, 0, Qt.AlignmentFlag.AlignBottom)

        self.exp_list = qt.TextList(several=True, columns=("ExpID", "SiteID", "Code", "Comment", "Stage"))
        self.exp_list.changed.connect(self.on_exp_ids)
        exp_panel = Panel("Experiments")
        exp_panel.body.addWidget(self.exp_list, 1)
        self.stack_list = qt.TextList()
        stack_panel = Panel("Stacks")
        stack_panel.body.addWidget(self.stack_list)
        self.files_list = qt.TickList()
        self.files_list.changed.connect(self.on_files)
        files_panel = Panel("Files")
        files_panel.body.addWidget(self.files_list)
        lists = QSplitter(Qt.Orientation.Vertical)
        lists.setChildrenCollapsible(False)
        lists.setHandleWidth(gap)
        lists.addWidget(exp_panel)
        lists.addWidget(stack_panel)
        lists.setStretchFactor(0, 3)
        lists.setStretchFactor(1, 1)
        lists.setSizes([360, 170])
        columns = QSplitter()
        columns.setChildrenCollapsible(False)
        columns.setHandleWidth(gap)
        columns.addWidget(lists)
        columns.addWidget(files_panel)
        columns.setStretchFactor(0, 1)
        columns.setSizes([560, 150])
        self.panels |= {"lists": lists, "files": columns}

        self.buttons: dict[str, QPushButton] = {}

        def button(panel, name, text, command, kind=""):
            self.buttons[name] = qt.button(text, command, kind)
            panel.body.addWidget(self.buttons[name])

        raw = Panel("Primary backup")
        button(raw, "backup", "Primary backup", self.on_backup)
        self.buttons["backup"].setToolTip("Copy new recordings from the recording computers into the raw data and compare each copy")
        button(raw, "check_backup", "Check backup", self.on_check_backup)
        self.buttons["check_backup"].setToolTip("Is everything that is on the recording computers in the raw data? Of all users, whatever is selected")
        raw.setVisible(bool(session.site.recordings))

        reg = Panel("Registration")
        button(reg, "load", "Load", self.on_load, "primary")
        button(reg, "register", "Register data", self.on_register)
        button(reg, "check_reg", "Check registration", self.on_check_reg)

        act = Panel("Activity")
        button(act, "roi_data", "ROI data", self.on_roi_data)
        button(act, "calc_act", "Calculate activity", self.on_calc_act)

        adata = Panel("Adata")
        button(adata, "reload_adata", "Reload adata", self.on_reload_adata)
        button(adata, "history", "History", self.on_history)
        self.buttons["history"].setToolTip("What was done to the adata files of the selected experiments")

        code = Panel("Exp group code")
        delete = Panel("Raw data delete pipeline")  # not a step of the processing: the last check before raw data are deleted

        def choice(panel, box, name, text, command):
            box.setFixedWidth(72)
            self.buttons[name] = qt.button(text, command)
            line = qt.row(box, stretch=False)
            line.addWidget(self.buttons[name], 1)
            panel.body.addLayout(line)

        button(code, "set_code", "Set exp group code", self.on_set_code)
        self.buttons["set_code"].setToolTip(CODE_TIP)
        self.status_box = qt.Choice(("0", "1"))
        button(delete, "check_adata", "Check adata", self.on_check_adata)
        button(delete, "list_failed", "List failed", self.on_list_failed)
        button(delete, "inspect_failed", "Inspect failed", self.on_inspect_failed)
        choice(delete, self.status_box, "set_status", "Set check", self.on_set_status)
        button(delete, "reset_status", "Reset check", self.on_reset_status)
        button(delete, "mark_deletion", "Mark for deletion", self.on_mark_deletion, "danger")
        if session.site.testing:
            self.buttons["mark_deletion"].setToolTip("Off in the testing version")
        for name, functions in DATA_FUNCTIONS.items():
            if not any(map(session.site.save_function, functions)):
                self.buttons[name].setToolTip(f"This installation supplies no function {' or '.join(functions)}")

        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(gap)
        left = QVBoxLayout()
        left.setSpacing(gap)
        left.addLayout(filters)
        left.addWidget(columns, 1)
        layout.addLayout(left, 1)
        for panels in ((raw, reg, act, code), (adata, delete)):
            column = QVBoxLayout()
            column.setSpacing(gap)
            for panel in panels:
                panel.setFixedWidth(232)
                column.addWidget(panel)
            column.addStretch(1)
            layout.addLayout(column)
        layout.addWidget(self._build_jobs())
        return page

    def _build_jobs(self) -> QWidget:
        panel = Panel("Jobs")
        panel.setFixedWidth(330)
        self.job_list = qt.TextList()
        self.job_list.changed.connect(self._show_jobs)
        panel.body.addWidget(self.job_list, 1)
        self.jobs_text = qt.label("", wrap=True)
        panel.body.addWidget(self.jobs_text)
        self.remove_button = qt.button("Remove", self.on_remove_job)
        panel.body.addWidget(self.remove_button)
        self._show_jobs()
        return panel

    # ------------------------------------------------------------------ redraw
    def refresh(self) -> None:
        """Copy the session's lists into the widgets."""
        s = self.session
        if self._go_to is not None and self._go_to[0] in s.exp_ids:
            (exp_id, then), self._go_to = self._go_to, None
            self._guard(lambda: s.exp_ids_changed([s.exp_ids.tolist().index(exp_id)]), "ExpIDs")
            if then is not None:
                QTimer.singleShot(0, then)
        self.user_box.set_items(s.users)
        self.user_box.set_text(s.user)
        self.project_box.set_items(s.projects)
        self.project_box.set_text(s.project)
        self.mouse_box.set_items(s.mice)
        self.mouse_box.set_text(s.mouse)
        self.exp_list.fill(s.exp_items, self._states())
        self.exp_list.choose(s.exp_selection)
        self.read_stages()
        self.stack_list.fill(s.stack_items)
        self.files_list.fill(s.file_types)
        self.files_list.choose(s.file_selection)
        self.setWindowTitle(f"{s.mouse} - {TITLE}" if s.mouse else TITLE)
        self._show_info()
        self._update_buttons()
        self._show_tabs()

    def _states(self) -> list[tuple[str, str]]:
        """Word and role of each experiment: how far it is."""
        out = []
        for exp_id, colour in zip(self.session.exp_ids.tolist(), self.session.exp_colours):
            if exp_id in self.session.failed:
                out.append(("registration failed", "error"))
                continue
            stage = self.stages.get(exp_id) if colour in ("blue", "black") else None
            out.append(STATES[colour] if stage is None else (stage, STAGE_ROLES.get(stage, "text_secondary")))
        return out

    def read_stages(self) -> None:
        """Look at the adata files of the shown experiments beside the window; the words change as they are read."""
        self._stages_wanted = True
        if self._stages_run or not self.session.exp_ids.size:
            return
        self._stages_wanted, self._stages_run = False, True
        root, folders = self.session.site.adata_dir, dict(self.session.exp_folders)
        running = [job.left[0] for job in self.jobs.active() if job.state == RUNNING and job.left and not job.whole]

        site = self.session.site

        def work():
            found, shown, listed = {}, time.monotonic(), {}
            try:
                raw = bool(site.recordings) and site.raw_data_dir.is_dir()  # else nobody knows what is there
                for exp_id, stage in self._stage_files.read(root, folders, running):
                    if raw and stage == _stage.NOTHING and site.not_backed_up(exp_id, listed):
                        stage = _stage.NOT_BACKED_UP
                    found[exp_id] = stage
                    if time.monotonic() - shown > 0.5:  # a long list on a slow file server
                        self._queue.put(("stages", dict(found)))
                        shown = time.monotonic()
            except Exception as err:  # noqa: BLE001 - the list can be used without
                log.warning("the stage of the experiments cannot be read: %s", err)
            self._queue.put(("stages", found))
            self._queue.put(("stages read", None))

        if self.threaded:
            threading.Thread(target=work, name="calliopy-stages", daemon=True).start()
        else:
            work()

    def _show_tabs(self) -> None:
        for tab in (self.mice_tab, self.project_tab, self.metafile_tab, self.images_tab, self.check_tab):
            if tab is not None:
                tab.show_user()

    def _show_info(self) -> None:
        earlier = [*([""] if self.session.info_lines else []), "Earlier:", *self.history] if self.history else []
        text = "\n".join([*self.session.info_lines, *earlier])
        if text != self.info.toPlainText():
            self.info.setPlainText(text)

    def _has_exp(self) -> bool:
        return bool(self.session.exp_selection)

    def _tab_problem(self, name: str) -> str:
        """Why a tab is grayed out (empty: it is not)."""
        if name not in TAB_FUNCTIONS:
            return ""
        ok, why = self.session.tab_available(name)
        return why if not ok else self.explog_problem

    def _update_tabs(self) -> None:
        for name, frame in self.tab_frames.items():
            self.tabs.set_problem(self.tabs.indexOf(frame), self._tab_problem(name))
        if self._tab_problem(self.tabs.name(self.tabs.currentIndex())):
            self.tabs.setCurrentIndex(0)

    def _update_buttons(self) -> None:
        self._update_tabs()
        self.mice_tab.update_state()
        self.project_tab.update_state()
        self.metafile_tab.update_state()
        self.images_tab.update_state()
        usable = not self.busy and not self.explog_problem
        for box in (self.user_box, self.project_box, self.mouse_box, self.alumni_box):
            box.setEnabled(usable)
        self.read_again_button.setEnabled(usable and bool(self.session.project) and self.session.project != "none")
        if self.session.site.account is not None:
            self._update_sign_in()
        if not usable:
            for b in self.buttons.values():
                b.setEnabled(False)
            return
        has_exp = self._has_exp()
        has_project = bool(self.session.project) and self.session.project != "none"
        chosen = self.session.selected_exp_ids.tolist() if has_exp else []
        no_raw = bool(chosen) and all(self.stages.get(e) == _stage.NOT_BACKED_UP for e in chosen)
        need_exp = {"load", "history", "check_reg", "roi_data", "set_code", "set_status", "reset_status", "mark_deletion"}
        for name, b in self.buttons.items():
            ok = has_exp if name in need_exp else has_project
            if name == "reload_adata":
                ok = True
            if name in DATA_FUNCTIONS:
                ok = ok and any(map(self.session.site.save_function, DATA_FUNCTIONS[name]))
            if name == "mark_deletion":
                ok = ok and not self.session.site.testing
            if name in NEEDS_RAW:
                ok = ok and not no_raw
                b.setToolTip("The primary backup of this recording comes first" if no_raw else "")
            b.setEnabled(ok)

    # ------------------------------------------------------------------ jobs
    def add_job(self, title: str, kind: str, exp_ids: Sequence[int], run: Callable[[int], Any],
                done: Callable[[list], None] | None = None) -> None:
        """Put a long step into the list of jobs. It runs beside the window, after the jobs before it.

        Experiments that a waiting or running job of the same ``kind`` still has are left out, and those whose adata is locked (:meth:`Site.locked`). ``done(results)``
        replaces what the window does when a job has ended.
        """
        site, session = self.session.site, self.session
        locked = {int(e): why for e in exp_ids if (why := site.locked(int(e)))}
        if locked:
            text = f"{len(locked)} of {len(exp_ids)} experiments are left out, because their adata is locked. For example, {next(iter(locked.values()))}."
            session.update_info(f"{title}: {text}")
            exp_ids = [e for e in exp_ids if int(e) not in locked]
            if not exp_ids:
                self.dialogs.msgbox(title, text, "warn")
                return
        held = self.jobs.held(exp_ids, kind)
        ids = [int(e) for e in exp_ids if int(e) not in held]
        if not ids:
            self.dialogs.msgbox(title, "These experiments are in the list of jobs already.", "warn")
            return
        if held:
            session.update_info(f"{title}: {len(held)} experiments are in the list of jobs already and were left out")

        def sizes(exp_ids):
            found = site.raw_bytes(exp_ids)
            if kind == "register":  # those with an adata file are not registered again
                folders = {(p.parent.parent.name, p.parent.name) for p in map(site.adata_path, exp_ids)}
                found.update(dict.fromkeys(set(site.adata_exp_ids(folders).tolist()) & set(found), 0))
            return found

        whose = str(ids[0]) if len(ids) == 1 else session.mouse if set(ids) <= set(session.exp_ids.tolist()) else session.project
        self._start_job(Job(title, kind, ids, run, whose, sizes, site.adata_path, done))

    def add_merging(self, title: str, project: str, exp_ids: Sequence[int], make: Callable[[], Any],
                    done: Callable[[Exception | None], None], *, measured: bool = True) -> None:
        """Put the making of a merged dataset into the list of jobs, as one piece of work on all its experiments.

        Their adata is only read: it may be locked, and the same experiments can be in several of these jobs.
        ``done(error)`` is called when it has ended, not when it was stopped. ``measured=False``: it does not count for the speed.
        """
        ids = [int(e) for e in exp_ids]

        def sizes(exp_ids):
            total = 0
            for e in exp_ids:
                with contextlib.suppress(OSError):
                    total += self.session.site.adata_path(e).stat().st_size
            return {exp_ids[0]: total} if total else {}

        def run(exp_id):
            make()
            return [ExpResult(exp_id, (title,), None, None)]

        def ended(results):
            if results:
                done(results[0].error)

        self._start_job(Job(title, MERGED, ids, run, project, sizes if measured else None, done=ended, whole=True))

    def _start_job(self, job: Job) -> None:
        """Put a job into the list; what it does goes into the log of the person."""
        run, title = job.run, job.title
        self.steps.append(f"{datetime.datetime.now():%H:%M:%S}  {title}")
        self.note_action(title, job.exp_ids, state="added to the jobs")

        def run_and_note(exp_id):
            used, results, error, stopped = Usage(), [], None, False
            try:
                with used:
                    results = list(run(exp_id) or [])
            except JobStoppedError:
                stopped = True
                raise
            except Exception as err:
                error = err
                raise
            finally:
                error = error or next((r.error for r in results if r.error is not None), None)
                self.note_action(title, job.exp_ids if job.whole else [exp_id],
                                 state="stopped" if stopped else "failed" if error else "done", error=error, used=used)
                self._queue.put(("exp done", exp_id))
            return results

        job.run = run_and_note
        self.jobs.add(job)
        self._show_jobs()
        self._update_buttons()
        if not self.threaded:
            self.drain()

    def _job_line(self, job: Job | ViewerOpening) -> tuple[str, tuple[str, str]]:
        """Text of a job, and the word at its right end with its role."""
        if isinstance(job, ViewerOpening):
            return f"{job.title}: {job.exp_ids[0]}", ("opening" if job.percent is None else f"{job.percent} %", "active")
        n, failed = len(job.exp_ids), sum(r.error is not None for r in job.results)
        whole = f"{job.title}: {job.whose}, {n} experiment{'s' * (n != 1)}" if job.whole else ""
        if job.state == RUNNING:
            text = whole or f"{job.title}: " + (f"{min(job.n_done + 1, n)} of {n}, {job.whose}" if n > 1 else job.whose)
            share = job.share
            if self.jobs.saves_whole(job):
                return text, ("saving", "active")
            if self.jobs.late(job):
                return text, ("takes longer" if share is None else "no progress", "warning")
            at = "" if share is None else f"{int(100 * share)} %, "
            stops = "stops" if job.whole else "stops after this one"
            return text, (at + (stops if job.stopping else duration_text(self.jobs.time_left(job))), "active")
        text = whole or f"{job.title}: {n}, {job.whose}" if whole or n > 1 else f"{job.title}: {job.whose}"
        if job.active:
            return text, (duration_text(self.jobs.time_left(job)), "text_secondary")
        when = f"{job.ended:%H:%M}"
        if failed:
            return text, (f"failed {when}" if job.whole else f"{failed} failed {when}", "error")
        return text, (f"{job.state} {when}", "ok" if job.n_done == n else "idle")

    def _show_jobs(self) -> None:
        if self.registration is not None and self.registration.exists():
            self.registration.jobs_changed()
        if self.metafile_tab is not None:
            self.metafile_tab.jobs_changed()
        chosen = [self._shown_jobs[i] for i in self.job_list.chosen() if i < len(self._shown_jobs)]
        self._shown_jobs = jobs = [*self.openings, *self.jobs.jobs]
        lines = [self._job_line(j) for j in jobs]
        self.job_list.fill([text for text, _ in lines], [state for _, state in lines])
        self.job_list.choose([i for i, j in enumerate(jobs) if j in chosen])
        for i, job in enumerate(jobs):
            ids = [str(e) for e in job.exp_ids]
            more = f" and {len(ids) - 20} more" if len(ids) > 20 else ""
            step = f": {job.what}" if isinstance(job, ViewerOpening) else ""
            self.job_list.topLevelItem(i).setToolTip(0, f"ExpID {', '.join(ids[:20])}{more}{step}")
        active = self.jobs.active()
        if not active:
            text = "Long steps run here, one after the other. The window can be used meanwhile."
        else:
            left = self.jobs.time_left(active[-1])
            end = None if left is None else datetime.datetime.now() + datetime.timedelta(seconds=left)
            late = next(filter(None, map(self.jobs.late, active)), "")
            text = (f"{active[0].title}: {late}. When it is done is not known." if late else
                    "How long it takes is not known yet." if end is None and any(j.whole for j in active) else
                    "The time is known when the first experiment is done." if end is None else
                    f"All done in about {duration_text(left)}, {end:%H:%M}" + (f" on {end:%d %b}" if end.date() != datetime.date.today() else ""))
        self.jobs_text.setText(text)
        job = chosen[0] if chosen and chosen[0] in jobs else None
        self.remove_button.setText("Close the viewer" if isinstance(job, ViewerOpening) else
                                   "Remove" if job is None or job.state != RUNNING else
                                   "Stop" if job.whole else "Stop after this experiment")
        self.remove_button.setEnabled(job is not None and not job.stopping)

    def on_remove_job(self) -> None:
        """Take the selected job off the list; one that runs stops after the present experiment."""
        for job in [self._shown_jobs[i] for i in self.job_list.chosen()]:
            if isinstance(job, ViewerOpening):
                job.stop()
                continue
            self.note_action(job.title, job.left, state="taken off the jobs")
            self.jobs.remove(job)
        self._show_jobs()
        self._update_buttons()

    def in_jobs(self, title: str, exp_ids: Sequence[int], besides: str | None = None) -> bool:
        """Say that a running or waiting job (not of the kind ``besides``) still has one of these experiments, if so: its adata
        may change, or is being read."""
        held = self.jobs.held(exp_ids, besides=besides)
        if held:
            what = "\n".join(f"{e}: {job}" for e, job in list(held.items())[:20])
            self.dialogs.msgbox(title, f"Not possible now, because these experiments are in the list of jobs:\n\n{what}\n\n"
                                       "Wait until they are done, or remove the job.", "warn")
        return bool(held)

    def _end_jobs(self) -> None:
        """What follows on a job that has ended, when nothing else is going on in the window."""
        while self._ended and not self.busy and qt.application().activeModalWidget() is None:
            job = self._ended.pop(0)
            for kind, speed in self.jobs.speeds.copy().items():
                self._speeds.setValue(kind, speed)
            self.jobs.forget_ended(10)
            errors = [r for r in job.results if r.error is not None]
            if errors:
                self._show_failed(job, errors)
            left = len(job.exp_ids) - job.n_done
            if left:
                self.session.update_info(f"{job.title}: stopped, " + ("nothing was saved" if job.whole else f"{left} experiments were not processed"))
            self._guard(lambda job=job: (job.done or self._batch_done)(job.results), job.title)
            job.run = job.done = None  # they can hold a whole merged dataset, and the job stays in the list
            self._show_jobs()
            self._update_buttons()
            self._show_info()
        all_done = self.closing and not self.jobs.works and self._queue.empty() and not self._ended and not self.busy
        if all_done or (self.stopped and not self._saving()):
            self.close()

    def set_ready(self, ready: bool) -> None:
        """MATLAB ``app.Ready.Color``: "Ready" or "Working"."""
        self.lamp.set_status(*(("ok", "Ready") if ready else ("active", "Working")))
        self.lamp.repaint()  # a short step in this thread would not show it otherwise

    # ------------------------------------------------------------------ messages that stay
    def notify(self, key: str, text: str, button: str = "", command: Callable[[], Any] | None = None, away: str = "") -> None:
        """Show a line under the header that stays, with a button if ``command`` is given, and a button ``away`` that takes it away.

        The line replaces an earlier one with the same ``key``; an empty ``text`` only takes
        that one away. Can be called from any thread.
        """
        self._queue.put(("notice", (key, text, button, command, away)))

    def _show_notice(self, key: str, text: str, button: str, command, away: str) -> None:
        old = self._notices.pop(key, None)
        if old is not None:
            self.notices.removeWidget(old)
            old.hide()
            old.deleteLater()
        if text:
            frame = QFrame()
            set_kind(frame, "panel")
            line = QHBoxLayout(frame)
            line.setContentsMargins(SIZE["padding"], SIZE["gap"], SIZE["padding"], SIZE["gap"])
            line.addWidget(qt.label(text, "", wrap=True), 1)
            if command is not None:
                line.addWidget(qt.button(button, command))
            if away:
                line.addWidget(qt.button(away, lambda: self.notify(key, ""), "quiet"))
            self.notices.addWidget(frame)
            self._notices[key] = frame

    # ------------------------------------------------------------------ log and settings of the person
    def _note(self, kind: str, text: str, **more) -> None:
        """Add an entry to the log of the person. Never waits, and can be called in any thread."""
        if self.session.site.user_dir is None:
            return
        entry = {"time": f"{datetime.datetime.now():%Y-%m-%dT%H:%M:%S}", "kind": kind, "text": text,
                 **{k: v for k, v in more.items() if v not in (None, "", [], ())}}
        if self.files is not None and (self.signed_in_as or self.session.site.account is None):
            self.files.add(entry)
        else:
            self._before.append(entry)

    def note_action(self, title: str, exp_ids: Sequence[int] = (), *, state: str = "", error: BaseException | None = None,
                    details: Sequence[str] = (), used: Usage | None = None) -> None:
        """Write into the log that the person did something, with the time and memory it took (``used``)."""
        self.crash.step(f"{title}: {state}" if state else title)
        more: dict[str, Any] = {}
        if used is not None:
            more = {"seconds": round(used.seconds, 1), "memory_gb": used.peak and round(used.peak / 1e9, 2)}
        self._note(ACTION, title, exp_ids=[int(e) for e in exp_ids], state=state,
                   error=f"{type(error).__name__}: {error}" if error is not None else "", details=list(details), **more)

    def _open_files(self, user: str, person: str = "") -> None:
        """Begin with the log and the settings of a person; those of the last one are finished first. Can run in any thread."""
        if self.files is not None:
            if self.files.user == user:
                return
            self.files.close()
        self.files = None
        self.history = []
        local = Path(qt.settings("users").fileName()).with_name("users")
        try:
            self.files = UserFiles(user, self.session.site.user_dir, local, person=person,
                                   ready=lambda lines: self._queue.put(("history", (user, lines))))
        except (OSError, ValueError) as err:  # calliopy can be used without
            log.warning("no log is kept: %s", err)

    def _begin_log(self, seconds: float = 0) -> None:
        """The person is known: what happened until now goes into their log, and their choices are taken over.

        ``seconds``: how long to wait for the settings on the file server.
        """
        if self.files is None:
            return
        if self._last_user != self.files.user:
            if self._last_user:
                self.session.info_lines = []  # those of someone else
            self._last_user = self.files.user
            self.crash.user(self.files.user)
            kept = self.files.wait_settings(seconds)
            if isinstance(kept.get("page_names"), bool):
                self.tabs.show_names(kept["page_names"])
            self._show_place(kept.get(self._place_key()))
            self._show_sizes(kept.get("panels"))
        while self._before:
            self.files.add(self._before.popleft())

    def _remember(self, **choices) -> None:
        if self.files is not None:
            self.files.remember(**choices)

    def _place_key(self) -> str:
        """The place of the window is kept for each computer: their screens differ."""
        return f"window_{self.files.computer}"

    def _show_place(self, kept: Any) -> None:
        """The window where the person has left it. Qt moves it onto a screen that is there."""
        if isinstance(kept, str) and kept != self._place:  # the same place: the window may have been moved since it opened
            self._place = kept
            self.restoreGeometry(QByteArray.fromBase64(kept.encode()))  # changes nothing if the text is damaged

    def _keep_place(self) -> None:
        """Position, size and whether it fills the screen, and the panels in it."""
        self._place = place = bytes(self.saveGeometry().toBase64()).decode()
        self._here.setValue("place", place)
        if self.files is not None and self.files.user == self._last_user:
            self._remember(**{self._place_key(): place})
            self._keep_sizes()

    def _keep_sizes(self) -> None:
        self._moved.stop()
        self._remember(panels={name: split.sizes() for name, split in self.panels.items()})

    def _show_sizes(self, kept: Any) -> None:
        """Panels as the person has left them; Qt fits the sizes to a window of another size."""
        kept = kept if isinstance(kept, dict) else {}
        for name, split in self.panels.items():
            sizes = kept.get(name)
            good = isinstance(sizes, list) and len(sizes) == split.count() and all(isinstance(n, int) and n > 0 for n in sizes)
            split.setSizes(sizes if good else self._usual_sizes[name])

    def _remember_place(self) -> None:
        """Where the person works, to open it the next time. What they look at of other users is not kept."""
        session = self.session
        if self.files is not None and session.user == self.files.user:
            self._remember(project=session.project, mouse=session.mouse)

    # ------------------------------------------------------------------ who is there
    def _update_sign_in(self) -> None:
        account = self.session.site.account
        if self.signed_in_as:
            self.who_text.setText(f"Signed in: {self.signed_in_as}")
            self.sign_in_button.setText("Switch person")
        else:
            self.who_text.setText("Signing in ..." if self.busy else "Not signed in")
            self.sign_in_button.setText("Sign in")
        can = not self.busy and not self.jobs.active() and (not self.signed_in_as or account.sign_out is not None)
        self.sign_in_button.setEnabled(can)

    def sign_in(self, *, as_someone_else: bool = False) -> None:
        """Sign in with the site's :class:`~calliopy.app.Account` and read the ExpLog lists."""
        account = self.session.site.account

        def work():
            if as_someone_else:
                account.sign_out()
            began = time.monotonic()
            who = account.sign_in()
            signed_in = time.monotonic()
            self._queue.put(("step", (f"Signed in: {who}", "Reading ExpLog ...")))
            self.session.startup()
            log.info("signing in took %.1f s, reading ExpLog %.1f s", signed_in - began, time.monotonic() - signed_in)
            if self.session.site.user_dir is not None:
                self._open_files((account.user(who) if account.user else "") or who.partition("@")[0], who)
                if self.files is not None:
                    self.files.wait_settings(3)
            return who

        def done(who):
            self.signed_in_as, self.explog_problem = str(who), ""
            self.status.setText("")
            self.notify("explog", "")
            set_person((account.user(who) if account.user else "") or str(who).partition("@")[0])
            self._begin_log()
            self.note_action("Signed in")
            self.refresh()
            self._select_own_user()

        def failed(err):
            self.explog_problem = f"ExpLog cannot be used: {err}"
            self.last_problem = report.Problem("Signing in", err)
            self.status.setText("")
            log.error(self.explog_problem)
            self.notify("explog", self.explog_problem, "Try again", self.sign_in)
            self.refresh()

        self.signed_in_as = ""
        self.run_job("Signing in", work, done, failed, note=False)

    def _select_own_user(self) -> None:
        """Select the user of the person who has signed in. Signing in again as the same person changes nothing."""
        own, person = self.session.site.account.user, self.signed_in_as
        if own is None or person == self._shown_for:
            return
        self._shown_for = person
        name = own(person)
        if name not in self.session.users[1:]:
            log.info("no user %s in the list, please select one", name)
            return
        self.user_box.set_text(name)
        kept = self.files.settings if self.files is not None else {}
        self.on_user(str(kept.get("project") or ""), str(kept.get("mouse") or ""))

    def on_sign_in(self) -> None:
        """Button beside the name: sign in, or sign in as someone else."""
        if self.signed_in_as:
            self._keep_place()
        self.sign_in(as_someone_else=bool(self.signed_in_as))

    # ------------------------------------------------------------------ report a problem
    def private_names(self) -> set[str]:
        """People, projects, mice and servers that a public report must not contain."""
        s = self.session
        found = {self.signed_in_as, self.signed_in_as.partition("@")[0], *report.names_here()}
        found.update((*s.users, *s.projects, *s.mice, *(str(e) for e in s.exp_ids), *s.site.menus.get("licence", ())))
        for folder in (s.site.raw_data_dir, s.site.adata_dir):
            found.update(re.split(r"[\\/]+", folder.drive))  # server and share; paths go as a whole
        return {n for n in found if n}

    def _respond(self) -> None:
        """The window responds. Once a second; it opens no dialog, see ``_beat``."""
        doing = [*([self._step()] if self.busy else []), *(job.title for job in self.jobs.active() if job.state == RUNNING)]
        if froze := self.crash.beat(doing):
            self._note(**froze.entry())
            self._offer(froze, f"calliopy did not respond for {froze.seconds:.0f} s.")

    def _show_crashes(self, crashes: Sequence[Crash]) -> None:
        """What happened to calliopy before this start: into the log of the person who used it, and the last one can be reported."""
        local = Path(qt.settings("users").fileName()).with_name("users")
        for crash in crashes:
            try:
                if not crash.user:
                    self._note(**crash.entry())
                elif self.session.site.user_dir is not None:
                    add_left(local, crash.user, crash.process, crash.entry(), version=crash.version)
            except OSError as err:
                log.warning("a crash cannot be written into the log: %s", err)
        mine = [crash for crash in crashes if crash.what != RESTARTED]  # that is not an error of calliopy
        if mine:
            what = "stopped responding and was closed" if mine[-1].what == FROZE else "closed by itself"
            self._offer(mine[-1], f"calliopy {what} on {mine[-1].time:%d.%m.%y at %H:%M}.")

    def _offer(self, crash: Crash, text: str) -> None:
        def show():
            self.last_problem = crash
            if self.report_window is not None:
                self.report_window.close()
            self.notify("crash", "")
            self.on_report()

        self.notify("crash", f"{text} What it was doing was written down. Please report it, so that it can be corrected: you see the "
                             "text first, and nothing is sent without you.", "Report a problem", show, "Not now")

    def on_report(self) -> None:
        """Button "Report a problem"; the text is about the last error, if there was one."""
        if self.report_window is None:
            self.report_window = ReportWindow(self)
        self.report_window.raise_window()

    # ------------------------------------------------------------------ jobs
    def _poll(self) -> None:
        changed = False
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                if kind == "log":
                    for line in reversed(str(payload).splitlines()):  # each goes on top
                        if line.strip():
                            self.session.update_info(line)
                            changed = True
                elif kind == "done":
                    on_done, result = payload
                    self._finish()
                    if on_done is not None:
                        self._guard(lambda f=on_done, r=result: f(r))
                    changed = True
                elif kind == "error":
                    label, err, on_error = payload
                    self._finish()
                    if on_error is None:
                        self._error(label, err)
                    else:
                        on_error(err)
                    changed = True
                elif kind == "stages":
                    self.stages.update(payload)
                    self.exp_list.say(self._states())
                    self._update_buttons()
                elif kind == "stages read":
                    self._stages_run = False
                    if self._stages_wanted:
                        self.read_stages()
                elif kind == "exp done":
                    self.session.failed.discard(payload)  # from before this step
                    self.read_stages()
                elif kind == "job":
                    self._ended.append(payload)
                elif kind == "again":
                    self._guard(lambda p=payload: self._show_again(*p), "ExpLog")
                    changed = True
                elif kind == "history":
                    user, lines = payload
                    if self.files is not None and self.files.user == user:
                        self.history, changed = lines, True
                elif kind == "notice":
                    self._show_notice(*payload)
                elif kind == "step":
                    who, step = payload
                    self.who_text.setText(who)
                    self.status.setText(step)
        except queue.Empty:
            pass
        if changed:
            self._show_info()
        self._end_jobs()
        for opening in [o for o in self.openings if o.ended]:
            self.openings.remove(opening)
            self._show_jobs()
            if opening.error is not None:
                self._error("Load", opening.error)
        if self.jobs.active() or self.openings:
            self._show_jobs()

    def _finish(self) -> None:
        self.busy = False
        save_records()
        self.set_ready(True)
        self._update_buttons()

    def _error(self, label: str, err: BaseException) -> None:
        self.last_problem = report.Problem(label, err)
        msg = str(self.last_problem)
        log.error(msg)  # this brings it into the info area too
        self.problems.add(msg)

    def _show_failed(self, job: Job, errors: Sequence[ExpResult]) -> None:
        """Say which experiments of a job failed and why, until it is acknowledged; all of them are in the info area."""
        lines = [("" if job.whole else f"exp {r.exp_id} ") + f"failed: {type(r.error).__name__}: {r.error}" for r in errors]
        for line in lines:
            log.error("%s: %s", job.title, line)  # this brings it into the info area too
        self.last_problem = report.Problem(job.title, errors[-1].error)
        more = [f"... and {len(lines) - 10} more, see the info area"] if len(lines) > 10 else []
        head = f"{job.title}: {len(lines)} of {job.n_done} experiments failed"
        self.problems.add("\n".join([head, *lines[:10], *more]) if len(job.exp_ids) > 1 and not job.whole else f"{job.title}: {lines[0]}")

    def _guard(self, fn: Callable[[], Any], label: str = "calliopy") -> Any:
        """Run a quick step in the GUI thread, showing an error instead of raising."""
        try:
            return fn()
        except Exception as err:  # noqa: BLE001 - shown to the user, not swallowed
            self._error(label, err)
            return None

    def run_job(self, label: str, fn: Callable[[], Any], on_done: Callable[[Any], None] | None = None,
                on_error: Callable[[Exception], None] | None = None, *, note: bool = True,
                exp_ids: Sequence[int] = (), details: Sequence[str] = ()) -> None:
        """Run ``fn`` in a worker thread ("Working", buttons disabled); ``on_done(result)`` in the GUI thread.

        ``on_error(error)`` replaces the red strip that shows an error. The step goes into the log of the person,
        with ``exp_ids`` and ``details``; ``note=False`` for what only prepares a step.

        Raises
        ------
        RuntimeError
            Another step is still running.
        """
        if self.busy:
            raise RuntimeError("calliopy is busy")
        self.busy = True
        self.steps.append(f"{datetime.datetime.now():%H:%M:%S}  {label}")
        self.crash.step(label)
        self.set_ready(False)
        self._update_buttons()
        self.status.setText(f"{label} ...")

        def work():
            used = Usage()
            try:
                with used:
                    result = fn()
            except Exception as err:  # noqa: BLE001 - reported in the GUI thread
                if note:
                    self.note_action(label, exp_ids, state="failed", error=err, details=details, used=used)
                self._queue.put(("error", (label, err, on_error)))
            else:
                if note:
                    state, more = "done", ()
                    if isinstance(result, SaveReport):
                        state = "saved" if result.saved and not result.errors else "NOT FINISHED"
                        more = (*result.changes, *result.errors)
                    self.note_action(label, exp_ids, state=state, details=[*details, *more], used=used)
                self._queue.put(("done", (on_done, result)))

        if self.threaded:
            self._worker = threading.Thread(target=work, name=f"calliopy-{label}", daemon=True)
            self._worker.start()
        else:
            work()
            self.drain()

    def drain(self) -> None:
        """Process queued log lines and finished jobs now (tests; the poll loop does it)."""
        self._poll()

    def wait(self, timeout: float = 60.0) -> None:
        """Wait until running steps, jobs and quiet reading have finished and were processed (tests)."""
        end = time.monotonic() + timeout
        while (self.busy or self.reading or self._stages_run or self._ended or self.jobs.works or not self._queue.empty()) and time.monotonic() < end:
            qt.application().processEvents()
            time.sleep(0.02)
            self.drain()

    # ------------------------------------------------------------------ selection events
    def on_user(self, project: str = "", mouse: str = "") -> None:
        """MATLAB ``UserDropDownValueChanged``. ``project`` is selected if the user has it, and ``mouse`` if it is in there."""
        uname = self.user_box.text()
        if not uname or uname == self.session.users[0]:
            return
        session = self.session

        def show(got=None):
            session.user_changed(uname, got)
            if session.project == project and mouse in session.mice and mouse != session.mouse:
                session.mouse = mouse
                session.update_exp_ids()

        if is_client(session.site.connection):
            self._read(lambda: session.fetch(project or session.project, uname), show)
            return
        self.set_ready(False)
        session.project = project or session.project
        self._guard(show, "User")
        self.set_ready(True)
        self.refresh()

    def _read(self, fetch: Callable[[], Any], show: Callable[[Any], None]) -> None:
        """Read from an ExpLogClient in a worker thread, then ``show`` it. On an error the lists stay as they were."""
        def done(got):
            self.status.setText("")
            self._guard(lambda: show(got), "ExpLog")
            self.refresh()

        def failed(err):
            self.status.setText("")
            self._error("ExpLog", err)
            self.refresh()

        self.run_job("Reading ExpLog", fetch, done, failed, note=False)

    def _read_quietly(self) -> None:
        """Read the shown project again while the window is used; what others have added appears when it is there."""
        session, site = self.session, self.session.site
        project, contains = session.project, session.match == "contains"
        before = site.kept_project(project, contains)
        if project in self.reading:
            return
        self.reading.add(project)

        def work():
            try:
                got = session.fetch(project)
            except Exception as err:  # noqa: BLE001 - what is shown was read before
                log.warning("ExpLog could not be read again, %s is shown as it was read before: %s", project, err)
                got = None
            self._queue.put(("again", (project, got, before)))

        if self.threaded:
            threading.Thread(target=work, name="calliopy-explog", daemon=True).start()
        else:
            work()
            self.drain()

    def _show_again(self, project: str, got, before) -> None:
        self.reading.discard(project)
        session = self.session
        if got is None or self.busy or session.project != project:
            return  # it is read again the next time it is chosen
        if session.site.kept_project(project, got.contains) is not before:
            return  # read or saved meanwhile, that is newer
        session.show_again(got, tell=False)
        self.refresh()

    def on_alumni(self) -> None:
        """MATLAB ``AlumniCheckBoxValueChanged``."""
        self._guard(lambda: self.session.set_alumni(self.alumni_box.isChecked()), "Alumni")
        self.user_box.set_items(self.session.users)
        self.user_box.set_text(self.session.user)

    def go_to(self, user: str, project: str, mouse: str, exp_id: int, then: Callable[[], None] | None = None) -> None:
        """Select an experiment in the Data tab, whatever is selected there now, and call ``then`` when it is shown."""
        self._go_to = (exp_id, then)
        self.tabs.setCurrentIndex(0)
        if (self.session.user, self.session.project, self.session.mouse) == (user, project, mouse):
            self.refresh()
        else:
            self.user_box.set_text(user)
            self.on_user(project, mouse)

    def on_project(self) -> None:
        """MATLAB ``DataProjectDropDownValueChanged``.

        With an ExpLogClient the window never waits: a project that was read before is shown at once and
        read again beside it, another one is read in a worker thread.
        """
        session, project = self.session, self.project_box.text()

        def show(got=None):
            session.project_changed(project, got)
            self._remember_place()

        client = is_client(session.site.connection)
        if client and session.site.kept_project(project, session.match == "contains") is None:
            self._read(lambda: session.fetch(project), show)
            return
        self.set_ready(False)
        self._guard(show, "Project")
        self.set_ready(True)
        self.refresh()
        if client:
            self._read_quietly()

    def on_read_again(self) -> None:
        """Read the project from the ExpLog again, for mice and experiments that were added meanwhile."""
        session = self.session
        self._read(lambda: session.fetch(session.project, session.user if session.user_was_selected else ""), session.show_again)

    def on_mouse(self) -> None:
        """MATLAB ``DataMiceDropDownValueChanged``."""
        self.set_ready(False)
        self._guard(lambda: self.session.mice_changed(self.mouse_box.text()), "Mice")
        self._remember_place()
        self.set_ready(True)
        self.refresh()

    def on_exp_ids(self) -> None:
        """MATLAB ``ExpIDsListBoxValueChanged``."""
        sel = self.exp_list.chosen()
        if not sel or sel == self.session.exp_selection:
            return
        self.set_ready(False)
        self._guard(lambda: self.session.exp_ids_changed(sel), "ExpIDs")
        self._remember_place()
        self.set_ready(True)
        self.refresh()

    def on_files(self) -> None:
        self.session.files_changed(self.files_list.chosen())

    # ------------------------------------------------------------------ buttons
    def _ask_batch(self, title: str, message: str, ids_of: Callable[[str], Sequence[int]] | None = None,
                   choices: Sequence[str] = BATCH_CHOICES) -> list[int] | None:
        """Ask what a step runs on; each button says how many experiments that are. None: nothing."""
        s = self.session
        found = self._guard(lambda: {c: [int(e) for e in (ids_of or s.batch_exp_ids)(c)] for c in choices}, title)
        if found is None:
            return None
        buttons = {f"{c} ({len(ids)})": ids for c, ids in found.items() if ids}
        if not buttons:
            self.dialogs.msgbox(title, "There is no experiment for this.", "warn")
            return None
        text = f"{message}\n\nAnimal: {s.mouse}\nProject: {s.project}\nIn brackets: number of experiments"
        return buttons.get(self.dialogs.questdlg(title, text, [*buttons, CANCEL], next(iter(buttons))))

    def with_channels(self, title: str, exp_ids: Sequence[int], go: Callable[[], None], *, new: bool = False) -> None:
        """Run ``go()`` once it is known for all these experiments which of their channels is the primary one.

        With one channel that is always known. With more, their exp group code says it, so that it is asked for here, before
        anything is calculated. ``new``: only for the experiments without an adata file.
        """
        ids = [int(e) for e in exp_ids]

        def checked(missing: dict[tuple[str, str], list[int]]):
            self.status.setText("")
            if not missing:
                go()
                return
            again = lambda: self.with_channels(title, ids, go, new=new)
            (project, code), found = next(iter(missing.items()))
            many = f"{len(found)} experiments" if len(found) > 1 else f"exp {found[0]}"
            if code:
                text, yes = (f"More than one channel was recorded in {many} with the exp group code {code_name(project, code)}. The code "
                             "has to say first which channel is the primary one, and whether each shows activity or structure."), "Say it now"
            else:
                shown = ", ".join(map(str, found[:20])) + (" ..." if len(found) > 20 else "")
                text = (f"More than one channel was recorded in {many} of {project} without an exp group code"
                        f"{f': {shown}' if len(found) > 1 else ''}. The code says which channel is the primary one, so it has to be set "
                        "first.")
                if len(found) > 1:
                    text += ("\n\nIf they do not all get the same code, press Cancel, select those that belong together and press "
                             f"{CODE_TITLE}.")
                yes = CODE_TITLE
            if self.dialogs.questdlg(title, text, [yes, CANCEL], yes) == yes:
                self.set_code(found, again, code)

        self.run_job("Look at the channels", lambda: self.session.without_channels(ids, new=new), checked, note=False)

    def _batch_done(self, results) -> None:
        self.session.after_batch()
        failed = [r for r in results or [] if getattr(r, "error", None) is not None]
        self.session.update_info(f"done: {len(results or [])} ExpIDs, {len(failed)} failed")
        self.refresh()
        self.status.setText("")

    def on_load(self) -> None:
        """Open the data viewer with the selected file types (MATLAB ``DataLoadButtonPushed`` loads
        them into the workspace, here :meth:`CalliopySession.data_load`). It is a program of its own,
        so it does not hold up this window and several can be open. They close with calliopy."""
        exp = [int(e) for e in self.session.selected_exp_ids[:1]]

        def view() -> int:
            files = self.session.files_to_view()
            site = self.session.site
            opening = ViewerOpening(exp[0])
            viewer = opening.viewer = launch_viewer(files, adata_file=site.adata_path(exp[0]), stack_ids=site.stack_ids(exp[0]),
                                                    attached=True)
            self.viewers = [v for v in self.viewers if v.poll() is None] + [viewer]
            self.openings.append(opening)
            if self.threaded:
                threading.Thread(target=opening.follow, name="calliopy-viewer", daemon=True).start()
            else:
                opening.follow()
            return len(files)

        self.run_job("Load", view, lambda n: self.status.setText(f"Exp {exp[0]} opens in the viewer: {n} files"), exp_ids=exp)

    def on_backup(self) -> None:
        """Copy recordings from the recording computers into the raw data (``primary_backup.m``)."""
        ids = self._ask_batch(BACKUP_TITLE, _MSG_COPY, choices=(BATCH_CHOICES[0], TODAY, *BATCH_CHOICES[1:]))
        if ids is not None:
            self._look_for(ids)

    def on_check_backup(self) -> None:
        """Is everything that is on the recording computers in the raw data (``check_backup.m``)? Whatever is selected."""
        site = self.session.site
        self.run_job(CHECK_TITLE, lambda: _recordings.check(site), self._checked_backup)

    def _checked_backup(self, got: _recordings.Checked) -> None:
        """Say what is not in the raw data, and offer to copy it."""
        self.status.setText("")
        if got.away:
            self.session.update_info(f"{CHECK_TITLE}: not checked, because they cannot be reached: {', '.join(got.away)}")
        away = [f"Not checked, because they cannot be reached: {', '.join(got.away)}."] if got.away else []
        if not got.computers:
            self._show_info()
            self.dialogs.msgbox(CHECK_TITLE, ["None of the recording computers can be reached, so nothing was checked.", *away], "warn")
            return
        looked = f"{got.stacks} recordings ({got.files} files) on {', '.join(got.computers)} were compared with the raw data."

        def rows(lacks, names):
            lacks = sorted(lacks, key=lambda x: x.user != self.session.user)  # the person's own first
            out = [(f"Exp {x.exp_id}, {x.user}, {x.mouse}", f"{names(x)} on {', '.join(x.computers)}") for x in lacks[:200]]
            return [*out, *([f"... and {len(lacks) - 200} more experiments"] if len(lacks) > 200 else [])]

        lost = lambda x: f"all {len(x.missing)} files" if x.whole else _some(x.missing, 6)
        new = [x for x in got.lacks if x.missing and not x.old]
        old = [x for x in got.lacks if x.missing and x.old]
        other = [x for x in got.lacks if x.differ]
        parts = [(f"Not in the raw data: {len(new)} experiments, {sum(x.size for x in new) / 1e9:,.1f} GB", rows(new, lost)),
                 ("In the raw data, but not the same. Nothing is replaced, so please look at these files", rows(other, lambda x: _some(x.differ, 6))),
                 (f"Older than {RECENT_DAYS} days and not in the raw data. They can be in an archive", rows(old, lost)),
                 ("Not in the ExpLog, so nobody knows where they belong. Export the lab notes, then check again",
                  [(f"{sum(c in on for on in got.unknown.values())} recordings on {c}", _some([s for s, on in got.unknown.items() if c in on], 20))
                   for c in got.computers if any(c in on for on in got.unknown.values())])]
        parts = [p for p in parts if p[1]]
        self.session.update_info(f"{CHECK_TITLE}: {looked} " + (
            f"Experiments that are not completely there: {_some([x.exp_id for x in got.lacks], 20)}" if got.lacks else "All of them are there."))
        self._show_info()
        if not parts:
            self.dialogs.msgbox(CHECK_TITLE, [f"Everything on the recording computers is in the raw data. {looked}", *away])
            return
        yes = "Copy what is missing" if new else None
        said = self.dialogs.confirm(CHECK_TITLE, [*parts, ("Checked", [looked])], yes, notes=away)
        if new and said:
            self._look_for([x.exp_id for x in new])

    def _look_for(self, ids: Sequence[int]) -> None:
        """Look for the files of experiments on all recording computers, and then ask before anything is read there: copying reads as
        much as the disks can give, which a recording that runs there would not bear."""
        site = self.session.site
        held = self.jobs.held(ids, COPY)
        ids = [e for e in ids if e not in held]
        if not ids:
            self.dialogs.msgbox(BACKUP_TITLE, "These experiments are in the list of jobs already.", "warn")
            return
        self.run_job("Look for the recordings", lambda: _recordings.find(site, ids), self._found, note=False)

    def _found(self, got: _recordings.Found) -> None:
        """Say what was found on the recording computers, and copy it after a yes."""
        self.status.setText("")
        site, files, title = self.session.site, got.files, BACKUP_TITLE
        notes = []
        if got.expected:
            notes.append("The last recordings of the mouse had files on a computer that cannot be reached now: " +
                         "; ".join(f"exp {e}: {', '.join(c)}" for e, c in list(got.expected.items())[:10]) + ".")
        if got.nowhere:
            notes.append(f"No files were found for some stacks of these experiments, also not in the raw data: {_some(got.nowhere, 20)}.")
        if got.unusual:
            notes.append("The last recordings of the mouse had files that are missing now: " +
                         "; ".join(f"exp {e}: {', '.join(kinds)}" for e, kinds in list(got.unusual.items())[:10]) + ".")
        warn = bool(notes)
        if got.there:
            notes.append(f"In the raw data already: {len(got.there)} experiments.")
        if got.away:
            notes.append(f"Not reachable: {', '.join(got.away)}.")
        for line in notes:
            self.session.update_info(f"{title}: {line}")
        self._show_info()
        if not files:
            self.dialogs.msgbox(title, "\n\n".join([f"{title}: there is nothing to copy.", *notes]), "warn" if warn else "info")
            return
        computers = "\n".join(c for c in site.recordings if any(c in got.computers[e] for e in files))
        yes = "Nobody is recording"
        text = (f"{len(files)} experiments, {sum(got.sizes[e] for e in files) / 1e9:,.1f} GB.\n\nPlease confirm that nobody is currently "
                f"acquiring data on\n\n{computers}\n\nA recording that is not finished would be disturbed, and could be copied before it "
                "is complete.")
        if self.dialogs.questdlg(f"{title}: confirm", "\n\n".join([text, *notes]), [yes, CANCEL], CANCEL) != yes:
            return
        whose = self.session.mouse if set(files) <= set(self.session.exp_ids.tolist()) else self.session.project
        self._start_job(Job(title, COPY, list(files), lambda e: _recordings.copy(site, e, files[e], got.computers[e], tuple(got.away)), whose,
                            lambda _: got.sizes, done=self._backed_up))

    def _backed_up(self, results) -> None:
        failed = sum(r.error is not None for r in results)
        self.session.update_info(f"{len(results) - failed} of {len(results)} experiments are completely in the raw data")
        self._batch_done(results)

    def on_register(self) -> None:
        """MATLAB ``RegisterdataButtonPushed``."""
        ids = self._ask_batch("Register data", _MSG_REGISTER)
        if ids is None:
            return
        self.with_channels("Register data", ids, lambda: self.add_job(
            "Register data", "register", ids, lambda e: self.session.register_data([e], missing="error")), new=True)

    def on_calc_act(self) -> None:
        """MATLAB ``CalcactButtonPushed``."""
        ids = self._ask_batch("Calculate activity", _MSG_CALC)
        if ids is None:
            return
        self.with_channels("Calculate activity", ids, lambda: self.add_job(
            "Calculate activity", "activity", ids, lambda e: self.session.calc_act([e], missing="error")))

    def on_check_adata(self) -> None:
        """MATLAB ``checkadataButtonPushed``."""
        ids = self._ask_batch("Check adata", _MSG_CHECK)
        if ids is None:
            return
        self.with_channels("Check adata", ids, lambda: self.add_job(
            "Check adata", "check", ids, lambda e: self.session.check_adata([e], forget=False), self._checked))

    def _checked(self, results) -> None:
        """Show the saved status: read the ExpLog again, beside the window if that takes long."""
        if is_client(self.session.site.connection):
            self._batch_done(results)
            self._read_quietly()
        else:
            self.session.site.forget()
            self._batch_done(results)

    # ------------------------------------------------------------------ what saves
    def check_and_save(self, title: str, name: str, form: Mapping[str, Any], done: Callable[[], None],
                       failed: Callable[[], None] | None = None, *, entered: Sequence[tuple[str, str]] = (),
                       yes: str = SAVE) -> None:
        """Call the function ``name`` of ``Site.saves`` as a check, ask, and save on ``yes``.

        The question shows ``entered`` (what, value), then the changes and warnings of the check.

        ``done()`` runs after everything was saved, ``failed()`` (default: ``done``) when saving
        stopped with an error, because a part may have been saved. Errors are shown; nothing is
        called saved unless the function says so.
        """
        save = self.session.site.save_function(name)

        def bullets(lines, most=20):
            more = [f"... and {len(lines) - most} more, see the log"] if len(lines) > most else []
            return "\n".join(f"- {line}" for line in [*lines[:most], *more])

        def in_columns(lines):
            """Lines as "what: value" in two columns, when all are."""
            pairs = [tuple(line.split(": ", 1)) for line in lines]
            return pairs if all(len(p) == 2 and len(p[0]) <= 40 for p in pairs) else lines

        def refused(head, lines):
            if len(lines) > 20:
                for line in lines:
                    log.warning(line)
            self.last_problem = report.Problem(title, RuntimeError("; ".join(lines)))
            self.problems.add(f"{title}: {head}\n{bullets(lines)}")

        def checked(answer: SaveReport):
            self.status.setText("")
            if answer.errors or not answer.changes:
                refused("Nothing was saved.", [*answer.errors, *answer.warnings] or ["There is nothing to change."])
                return
            parts = [(title, entered), ("This will be saved", in_columns(answer.changes))]
            if self.dialogs.confirm(title, [p for p in parts if p[1]], yes, notes=answer.warnings):
                status = form.get("status")  # of experiments {ExpID: status}, or of a project
                exp_ids = form.get("exp_ids") or (list(status) if isinstance(status, Mapping) else ())
                self.run_job(title, lambda: save(form, dry_run=False), saved, lost, exp_ids=exp_ids)

        def saved(answer: SaveReport):
            self.status.setText("")
            for line in (*answer.warnings, *(answer.changes if answer.saved else ())):
                log.info(line)
            if answer.errors or not answer.saved:
                refused("Not everything was saved.", [*answer.errors] or ["No reason was given."])
                (failed or done)()
                return
            done()

        def lost(err: Exception):  # a part may have been saved: show what is there now
            self.status.setText("")
            self._error(title, err)
            (failed or done)()

        self.run_job(f"{title}: check", lambda: save(form, dry_run=True), checked, note=False)

    def reload_experiments(self) -> None:
        """Read the experiments again after something was saved, and show them."""
        self.session.site.forget()
        self._guard(self.session.after_batch, "ExpLog")
        self.refresh()

    def on_set_code(self) -> None:
        """MATLAB ``SetacodeButtonPushed``: choose one of the codes that are defined for the project, or define one."""
        self.set_code(self.session.selected_exp_ids.tolist())

    def set_code(self, ids: Sequence[int], then: Callable[[], None] | None = None, code: str = "") -> None:
        """Ask which exp group code these experiments get, and save it. ``then()`` runs after it was saved.

        A code that does not say what it stands for, or what the channels of these experiments are if they have more than one, is
        asked about first. ``code``: they have it already, and only that is missing.
        """
        site = self.session.site
        projects = sorted({site.project(e) for e in ids})
        if len(projects) != 1:
            self.dialogs.msgbox(CODE_TITLE, f"The selected experiments belong to several projects: {', '.join(projects)}", "warn")
            return
        project = projects[0]

        def look(chosen: str):
            codes, listed = exp_group_codes(site, project), {}
            several = [names for e in ids if len(names := site.recorded_channels(e, listed)) > 1]
            return codes, sorted(set().union(*several)) if site.code_channels(project) is not None else [], chosen

        def read(chosen: str = ""):
            self.run_job("Read the exp group codes", lambda: look(chosen), lambda found: choose(*found), note=False)

        def complete(codes, recorded, code):
            return (c := next(c for c in codes if c.code == code)).defined and says(c.channels, recorded)

        def choose(codes, recorded, chosen):
            self.status.setText("")
            if code and any(c.code == code for c in codes):
                if not complete(codes, recorded, code):
                    self.define_code(project, codes, code, lambda _: None, recorded, then)
                elif then is not None:
                    then()
                return
            answer = self.ask_code(self, project, len(ids), codes, chosen)
            if answer is None:
                return
            new, change = answer
            if change or new and not complete(codes, recorded, new):
                self.define_code(project, codes, new, read, recorded)
                return

            def saved():
                self.reload_experiments()
                if then is not None:
                    then()

            form = {"projectid": project, "exp_ids": list(ids), "code": new}
            self.check_and_save(CODE_TITLE, "set_exp_group_code", form, saved, self.reload_experiments,
                                entered=[("Exp group code", code_name(project, new) or "none")])

        read()

    def define_code(self, project: str, codes: Sequence[ExpGroupCode], code: str, then: Callable[[str], None],
                    recorded: Sequence[str] = (), saved: Callable[[], None] | None = None) -> None:
        """Ask what a new code (``code`` empty) or one without a definition stands for, or for another description, and save it.

        ``then(code)`` runs at the end, also when it was given up, and ``saved()`` in its place after it was saved. ``recorded``: the
        channels of the experiments that get it, if there is more than one.
        """
        form = self.ask_definition(self, project, codes, code, recorded)
        if form is None:
            then(code)
            return
        again = lambda: then(form["code"])
        known = any(c.code == code and c.defined for c in codes)
        title, function = ("Change exp group code", "reword_exp_group_code") if known else ("Define exp group code", "define_exp_group_code")
        self.check_and_save(title, function, form, saved or again, again)

    def _set_status(self, title: str, status: int | None) -> None:
        form = {"status": {e: status for e in self.session.selected_exp_ids.tolist()}}
        self.check_and_save(title, "set_raw_data_status", form, self.reload_experiments)

    def on_set_status(self) -> None:
        """MATLAB ``setwidadatacheckButtonPushed``."""
        self._set_status("Set check", int(self.status_box.text()))

    def on_reset_status(self) -> None:
        """MATLAB ``resetwidcheckButtonPushed``."""
        self._set_status("Reset check", None)

    def on_mark_deletion(self) -> None:
        """MATLAB ``markfordeletionButtonPushed``, for the selected experiments.

        MATLAB asks whether to take all experiments of the project. Here only what is selected is
        marked, and the question lists the files.
        """
        title = "Mark for deletion"
        ids = self.session.selected_exp_ids.tolist()
        if self.in_jobs(title, ids):
            return
        status = self._guard(lambda: self.session.raw_data_status(ids), title)
        if status is None:
            return
        others = [str(e) for e, s in status.items() if s != 1]
        if others:
            self.dialogs.msgbox(title, "Nothing was marked. Only experiments that have passed the check (1) can be marked, and these "
                                f"have not: {', '.join(others)}", "warn")
            return
        self.check_and_save(title, "mark_for_deletion", {"exp_ids": ids}, self.reload_experiments)

    def on_inspect_failed(self) -> None:
        """MATLAB ``inspectfailedButtonPushed``: one experiment after the other."""
        title = "Inspect failed"
        ids = self._ask_batch(title, _MSG_INSPECT, self.session.failed_exp_ids)
        if ids is not None and not self.in_jobs(title, ids):
            self._inspect(ids)

    def inspect(self, exp_id: int) -> None:
        """Show the figures of one failed check and ask, as "Inspect failed"."""
        if not self.busy and not self.in_jobs("Inspect failed", [exp_id]):
            self._inspect([exp_id])

    def _inspect(self, exp_ids: list[int]) -> None:
        """Ask about the first of ``exp_ids``, save "passed" on yes, and go on with the others."""
        if not exp_ids:
            self.status.setText("")
            self.reload_experiments()
            return
        exp_id, *others = exp_ids
        save = self.session.site.save_function("set_raw_data_status")

        def show(decision):
            if self.ask_inspected(decision, len(others)):
                self.run_job(f"Status of exp {exp_id}", lambda: save({"status": {exp_id: 1}}, dry_run=False), saved, failed, exp_ids=[exp_id])
            else:
                self._inspect(others)

        def saved(answer: SaveReport):
            if answer.errors or not answer.saved:
                failed(RuntimeError("; ".join(answer.errors) or "no reason given"))
                return
            log.info("ExpID %d: raw data status 1", exp_id)
            self._inspect(others)

        def failed(err):
            self._error(f"Exp {exp_id}", err)
            self._inspect(others)

        self.run_job(f"Figures of exp {exp_id}", lambda: inspect_adata(self.session.site, exp_id), show, failed, note=False)

    def ask_inspected(self, decision, n_others: int) -> bool:
        """Show the figures of an experiment and ask; True after "yes" (written into the adata file)."""
        from ..viewers._qt_alignment import AlignmentDecisionWindow

        self.busy = True  # nothing else may start while the question is open
        self._update_buttons()
        self.status.setText(f"Inspect exp {decision.exp_id}" + (f", {n_others} more" if n_others else ""))
        try:
            win = AlignmentDecisionWindow(decision, self, dialogs=self.dialogs)
            win.wait()
        finally:
            self._finish()
        return bool(win.result)

    def on_reload_adata(self) -> None:
        """MATLAB ``ReloadadataButtonPushed``."""
        self.run_job("Reload adata", self.session.reload_adata, lambda r: self.refresh())

    def on_history(self) -> None:
        """What was done to the adata files of the selected experiments, the last change first. New in Python."""
        ids = [int(e) for e in self.session.selected_exp_ids]
        self.run_job("Read history", lambda: self.session.history(ids), lambda text: self.dialogs.show_text("History", text), note=False)

    def on_list_failed(self) -> None:
        """MATLAB ``ListfailedButtonPushed``."""
        self.run_job("List failed", self.session.list_failed, lambda r: self.refresh())

    def on_check_reg(self) -> None:
        """MATLAB ``CheckregButtonPushed`` and ``FixregButtonPushed``: the window where a registration is checked and fixed."""
        self.open_registration([int(e) for e in self.session.selected_exp_ids])

    def open_registration(self, ids: list[int]) -> None:
        """Show the registration of these experiments."""
        from ._registration_window import RegistrationWindow

        self.note_action("Check registration", ids, state="opened")
        if self.registration is None or not self.registration.exists():
            self.registration = RegistrationWindow(self, ids)
        else:
            self.registration.open(ids)
        self.registration.raise_window()

    def show_figure(self, fig, title: str):
        """Show a matplotlib Figure in a new window."""
        window = qt.figure_window(fig, title)
        self.figures.append(window)
        return window

    def offer_activity(self, exp_ids: Sequence[int], dialogs=None) -> None:
        """After another registration was saved: offer to calculate the activity that belongs to the old one again."""
        old = [e for e in exp_ids if has_roi_activity(self.session.site.adata_path(e))]
        if not old:
            return
        answer = (dialogs or self.dialogs).questdlg(
            "Calculate activity again", f"The activity of the ROIs in exp {', '.join(map(str, old))} was calculated with the "
                                        "old registration. Calculate it again now?", ["Calculate", "Keep the old one"], "Calculate")
        if answer != "Calculate":
            self.session.update_info("ROI activity is still that of the old registration: exp " + ", ".join(map(str, old)))
            self._show_info()
            return
        self.with_channels("Calculate activity", old, lambda: self.add_job(
            "Calculate activity", "activity", old, lambda e: self.session.recalc_act([e])))

    def on_roi_data(self) -> None:
        """MATLAB ``ROIdataButtonPushed``: the ROIs of a two-photon or widefield site on all of its days; RoiQuest for other data."""
        files = self._guard(self.session.roi_site_files, "ROI data")
        if files is None:
            return
        wide = None if files else self._guard(self.session.roi_widefield_file, "ROI data")
        ids = [e for e, _ in files] or (wide[0] if wide else [])
        if not ids:
            self.open_roiquest()
            return
        if self.in_jobs("ROI data", ids):
            return
        self.note_action("ROI data", ids, state="opened")
        if self.rois is not None and self.rois.exists():
            if self._rois_of == ids:
                self.rois.raise_window()
                return
            if not self.rois.close():  # it has changes that the person wants to keep
                return
        common = {"dialogs": self.dialogs if self._fake_dialogs() else None, "seen": self,
                  "may_save": lambda exp_ids: not self.in_jobs("Save ROIs", exp_ids), "saved": self._rois_saved}
        if files:
            from ..roiquest._site_window import SiteWindow

            self.rois = SiteWindow(files, int(self.session.selected_exp_ids[0]), threaded=self.threaded, **common)
        else:
            from ..roiquest._wf_window import WidefieldSite, WidefieldWindow
            from ._widefield import read_adata_tform

            site = self.session.site
            self.rois = WidefieldWindow(lambda: WidefieldSite(wide[1], site.exp_log_of, site.adata_dir, read_adata_tform),
                                        eeg=self.open_roiquest, threaded=self.threaded, **common)
        self._rois_of = ids

    def _rois_saved(self, text: str) -> None:
        self.session.update_info(f"RoiQuest: {text}")
        self._show_info()

    def known(self, name: str) -> bool:
        """Whether the person has seen a walkthrough (:mod:`calliopy._walkthrough`)."""
        return name in self._walkthroughs()

    def mark(self, name: str) -> None:
        """Keep that the person has seen a walkthrough, in their settings, so that it counts on all computers."""
        names = sorted({*self._walkthroughs(), name})
        if self.files is not None:
            self.files.remember(walkthroughs=names)
        else:
            qt.settings("walkthroughs").setValue("seen", ",".join(names))

    def _walkthroughs(self) -> list[str]:
        if self.files is not None:
            names = self.files.settings.get("walkthroughs")
            return [str(n) for n in names] if isinstance(names, list) else []
        return [n for n in str(qt.settings("walkthroughs").value("seen", "") or "").split(",") if n]

    def open_roiquest(self) -> None:
        """Open the former RoiQuest, now for EEG data only, or load the ExpID into the open one."""
        res = self._guard(self.session.roi_data_target, "ROI data")
        if res is None or self.in_jobs("ROI data", [res[0]]):
            return
        exp_id, path, orig = res
        self.note_action("ROI data", [exp_id], state="opened")
        try:
            check_write(path)
        except ProtectedError as err:
            self.dialogs.msgbox("ROI data", f"You can look at the ROIs, but not save them: {err}", "warn")
        self.set_ready(False)
        try:
            if self.roiquest is not None and self.roiquest.exists():
                self._guard(lambda: self.roiquest.load(path, orig), "ROI data")
                self.roiquest.raise_window()
            else:
                from ..roiquest import run as run_roiquest
                from ..roiquest._templates_window import templates_dir

                self.roiquest = self._guard(lambda: run_roiquest(
                    path, original_adata_path=orig, exp_log=self.session.site.exp_log_of,
                    adata_dir=self.session.site.adata_dir, block=False, parent=None,
                    roi_template_dir=templates_dir(),
                    dialogs=self.dialogs if self._fake_dialogs() else None), "ROI data")
        finally:
            self.set_ready(True)

    def _fake_dialogs(self) -> bool:
        return not isinstance(self.dialogs, qt.Dialogs)

    # ------------------------------------------------------------------ teardown
    def mainloop(self) -> None:
        """Run calliopy until its windows are closed."""
        import matplotlib

        matplotlib.use("QtAgg")  # the windows that pyplot opens (view_stack)
        self.watch()
        super().mainloop()
        self.crash.end()
        if self.animation:
            symbol.play(closing=True)

    def watch(self) -> None:
        """From now on freezes and sudden closes are kept (:mod:`calliopy.app._crash`)."""
        self.crash.begin()
        self._beat.start()
        qt.application().commitDataRequest.connect(lambda _: self.crash.end())  # the person signs out of the computer
        if sys.platform == "win32":
            self._console = on_console_closed(self.crash.end)  # kept as long as the window: Windows calls it

    def _step(self) -> str:
        """Name of the step that is running."""
        return self.steps[-1].partition("  ")[2] if self.steps else "a step"

    def _saving(self) -> bool:
        """A job or the step that is running is changing a file now."""
        return self.jobs.saving() or (self._worker is not None and is_writing(self._worker))

    def _stop_now(self) -> None:
        """Close calliopy as soon as no file is being saved; nothing new is saved from now on."""
        if self._worker is not None:
            stop_writing(self._worker)
        self.stopped = True  # the poll loop closes the window
        if self._saving():
            self.notify("closing", "A file is being saved. calliopy closes as soon as that is done.")

    def changeEvent(self, event) -> None:
        """Back from another window, such as ROI data, or another program: something may have been saved meanwhile."""
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow():
            self.read_stages()

    def closeEvent(self, event) -> None:
        """Close the figure windows and data viewers too. While jobs run, the person chooses: after them, after the present
        experiment, or now.
        A file that is being saved is always finished, also by another step that is running."""
        if self.jobs.active() and not self.stopped:
            event.ignore()
            first = self.jobs.active()[:1]
            whole = bool(first) and first[0].whole
            when_done, now = "Close when all are done", "Stop jobs and close now"
            soon = "Close after this job" if whole else "Close after this experiment"
            lost = "the merged dataset that is being made has to be made again" if whole else "the experiment that is running has to be run again"
            also = f"This is running too and is stopped as well: {self._step()}.\n\n" if self.busy else ""
            answer = self.dialogs.questdlg(
                TITLE, f"{self.jobs_text.text()}\n\nJobs are running. When should calliopy close?\n\n"
                       f"If you stop them now, {lost}.\n\n{also}".rstrip(),
                [when_done, soon, now, CANCEL], CANCEL)
            if answer == now:
                for job in self.jobs.active():
                    self.note_action(job.title, job.left, state="stopped, calliopy was closed")
                self.jobs.stop()
                self._stop_now()
                return
            if answer == soon:
                for job in reversed(self.jobs.active()):
                    if not (job.whole and job.state == RUNNING):
                        self.jobs.remove(job)
            if answer in (when_done, soon):
                self.closing = True
                self.notify("closing", "calliopy closes when the jobs are done.", "Stay open", self.on_stay_open)
            return
        if self.busy and self.threaded and not self.stopped:
            event.ignore()
            if self.dialogs.questdlg(TITLE, f"This is still running: {self._step()}. Close calliopy and stop it?",
                                     ["Close calliopy", CANCEL], CANCEL) == "Close calliopy":
                self._stop_now()
            return
        if self._saving():
            event.ignore()
            return
        if self.registration is not None and self.registration.exists():
            self.registration.ask_first = not self.stopped
            if not self.registration.close():  # a new registration is not saved, and the person wants to keep it
                event.ignore()
                return
        if self.rois is not None and self.rois.exists() and not self.rois.close():
            event.ignore()
            return
        self.note_action("Closed calliopy")
        self._keep_place()
        if self.files is not None:
            self.files.close()
        self._logger.removeHandler(self._handler)
        self._logger.setLevel(self._old_level)
        self._timer.stop()
        self._beat.stop()
        self.crash.beat()  # closing may have taken a while
        self.crash.end()
        for window in (self.report_window, self.roiquest, *self.figures):
            if window is not None and hasattr(window, "close"):
                window.close()
        self.figures.clear()
        for viewer in self.viewers:
            viewer.stdin.close()
        super().closeEvent(event)


def run(site: Site | None = None, *, raw_data_dir=None, adata_dir=None, explog=None,
        missing: str = "error", block: bool = True, dialogs=None, threaded: bool = True,
        animation: bool = False) -> CalliopyWindow:
    """Open the calliopy window, MATLAB ``kalliope``.

    Parameters
    ----------
    site : Site, optional
        Data locations and ExpLog. Default: :meth:`Site.from_env` with ``raw_data_dir``,
        ``adata_dir`` and ``explog`` replacing the environment variables
        ``CALLIOPY_RAW_DATA_DIR``, ``CALLIOPY_ADATA_DIR`` and ``CALLIOPY_EXPLOG``.
    missing : {'error', 'skip'}
        Has no effect any more: the window never processes an experiment with missing raw files.
        :func:`calliopy.app.register_exp` and :func:`calliopy.app.calc_act` can.
    block : bool, default True
        Run until the window is closed; ``False`` returns at once
        (:meth:`CalliopyWindow.mainloop` runs it then).
    dialogs : optional
        Replacement dialog object (tests).
    threaded : bool, default True
        Run long steps in a worker thread.
    animation : bool, default False
        Show the wings that fold after the last window was closed.

    Returns
    -------
    CalliopyWindow

    Raises
    ------
    LookupError
        A location is neither given nor in the environment.

    Notes
    -----
    When ``site.account`` is set, the window opens before the ExpLog is read, and problems
    with the ExpLog are shown in the window instead of being raised.
    """
    if site is None:
        site = Site.from_env(raw_data_dir=raw_data_dir, adata_dir=adata_dir, explog=explog)
    session = CalliopySession(site)
    if site.account is None:
        session.startup()
    qt.application()
    win = CalliopyWindow(session, dialogs=dialogs, threaded=threaded)
    win.animation = animation
    win.show()
    if site.account is not None:
        win.sign_in()
    if block:
        win.mainloop()
    return win
