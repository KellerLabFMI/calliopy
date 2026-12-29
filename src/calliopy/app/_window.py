"""The calliopy window in tkinter: the Data and Mice tabs, and the empty tabs of the next steps.

Port of the window of calliope ``kalliope.mlapp`` (the Mice and Project tabs are in files of their own), for its Data tab: user drop-down with the
Alumni check box and the Ready lamp, project and mouse drop-downs, ExpIDs, StackIDs and
Files lists, the data buttons and the info area. All state and logic live in
:class:`~calliopy.app._session.CalliopySession`; this module turns widget events into
session calls, asks MATLAB's questions with dialogs and redraws the lists.

Long steps (Load, Register data, Calc act, check adata, Reload adata, List failed, the data
part of Check reg) run in a worker thread: the Ready lamp is red while it runs, the action
buttons are disabled, log lines appear in the info area, and an error is shown in a dialog
and in the info area.

When the site has an :class:`~calliopy.app.Account`, the window opens first and signs in
and reads the ExpLog in a worker thread. If that fails, everything that needs the ExpLog is
grayed out and a line under the header says why, with a button to try again.
"""

from __future__ import annotations

import datetime
import logging
import queue
import re
import subprocess
import threading
import time
import tkinter as tk
from collections import deque
from collections.abc import Callable, Mapping
from tkinter import ttk
from typing import Any

from ..dataviewer import launch_viewer
from ..protect import ProtectedError, check_write, save_records
from . import _report as report
from . import _theme as theme
from ._dispatch import inspect_adata
from ._mice_tab import MiceTab
from ._project_tab import ProjectTab
from ._report_window import ReportWindow
from ._session import (
    ACODES,
    BATCH_CHOICES,
    CANCEL,
    CHECK_REG_CHOICES,
    DATA_FUNCTIONS,
    FIX_REG_METHODS,
    INSPECT_CHOICES,
    SAVE,
    TAB_FUNCTIONS,
    CalliopySession,
)
from ._site import SaveReport, Site

__all__ = ["CalliopyWindow", "run"]

log = logging.getLogger("calliopy.app")

TITLE = "calliopy"
_LAMP = {"ready": "#22c55e", "busy": "#ef4444"}

_MSG_REGISTER = "Do you want to register all data? This takes roughly 10 min per exp"
_MSG_CALC = "Do you want to calculate activity for all data?"
_MSG_CHECK = "What do you want to check wid adata for?"
_MSG_INSPECT = "What do you want to visualize?"
_MSG_CHANNEL = "This project contains 2 channels - which one do you want to register on? [1/2]"
_MSG_CHECK_REG = "This looks like wid data - do you want to check the entire site or just selected expIDs?"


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


class _Tooltip:
    """Text shown under a widget while the mouse is over it (``text`` may change)."""

    def __init__(self, widget: tk.Widget, text: str = "", palette=None):
        self.widget, self.text, self.top = widget, text, None
        self.palette = palette or (lambda: theme.palette(theme.DEFAULT))
        widget.bind("<Enter>", self.show, add="+")
        widget.bind("<Leave>", self.hide, add="+")

    def show(self, _event=None):
        if not self.text or self.top is not None:
            return
        x = self.widget.winfo_rootx() + 10
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self.top = tk.Toplevel(self.widget)
        self.top.wm_overrideredirect(True)
        self.top.wm_geometry(f"+{x}+{y}")
        tk.Label(self.top, text=self.text, background=self.palette().text, foreground=self.palette().surface,
                 relief="flat", borderwidth=0, padx=8, pady=5, wraplength=320, justify="left").pack()

    def hide(self, _event=None):
        if self.top is not None:
            self.top.destroy()
            self.top = None


class _TabTooltip(_Tooltip):
    """Tooltip of the tabs of a notebook: ``text_of(name)`` for the tab under the mouse."""

    def __init__(self, tabs: ttk.Notebook, text_of: Callable[[str], str], palette=None):
        super().__init__(tabs, palette=palette)
        self.text_of = text_of
        tabs.bind("<Motion>", self.move, add="+")

    def move(self, event) -> None:
        try:
            name = self.widget.tab(f"@{event.x},{event.y}", "text")
        except tk.TclError:  # not on a tab
            name = ""
        text = self.text_of(name) if name else ""
        if text != self.text:
            self.hide()
            self.text = text
        self.show()

    def show(self, _event=None):
        if not self.text or self.top is not None:
            return
        super().show()
        self.top.wm_geometry(f"+{self.widget.winfo_pointerx() + 12}+{self.widget.winfo_pointery() + 16}")


class CalliopyWindow:
    """The Data tab of calliopy around a :class:`CalliopySession`.

    Parameters
    ----------
    session : CalliopySession
        Started session (:meth:`CalliopySession.startup` already called), or one that
        :meth:`sign_in` starts when its site has an account.
    master : tk.Misc
        Parent widget; the window is a ``Toplevel`` of it.
    dialogs : object, optional
        Dialogs (``questdlg``, ``askstring``, ``errordlg``, ``msgbox``) as
        :class:`calliopy.roiquest._tk_dialogs.TkDialogs`; tests pass a fake.
    threaded : bool, default True
        Run long steps in a worker thread. ``False`` runs them in the calling thread
        (tests).
    theme_name : str, default 'normal'
        Look of the window: 'normal', 'dark', 'oldschool' (MATLAB kalliope.mlapp) or
        'matrix' (black and green); it can be changed in the window.

    Attributes
    ----------
    busy : bool
        A long step is running.
    signed_in_as : str
        Person who is signed in (empty without :class:`~calliopy.app.Account`).
    explog_problem : str
        Why the ExpLog cannot be used (empty: it can).
    last_problem : Problem or None
        The last error that was shown, for "Report a problem".
    figures : list
        Figures and viewers opened by Check reg (kept so they are not garbage collected).
    """

    ACTION_BUTTONS = ("load", "register", "check_reg", "fix_reg", "calc_act", "roi_data",
                      "check_adata", "reload_adata", "list_failed", *DATA_FUNCTIONS)

    def __init__(self, session: CalliopySession, *, master: tk.Misc, dialogs=None,
                 threaded: bool = True, theme_name: str = theme.DEFAULT):
        if dialogs is None:
            from ..roiquest._tk_dialogs import TkDialogs

            dialogs = TkDialogs(master)
        self.session = session
        self.dialogs = dialogs
        self.threaded = threaded
        self.busy = False
        self.signed_in_as = ""
        self.explog_problem = "nobody is signed in" if session.site.account else ""
        self._notices: dict[str, ttk.Frame] = {}
        self.last_problem: report.Problem | None = None
        self.steps: deque[str] = deque(maxlen=15)
        self.report_window: ReportWindow | None = None
        self.figures: list = []
        self.roiquest = None
        self._own_root = False
        self._queue: queue.Queue = queue.Queue()
        self._handler = _QueueHandler(self._queue)
        self._handler.setFormatter(logging.Formatter("%(message)s"))
        self._logger = logging.getLogger("calliopy")
        self._old_level = self._logger.level
        if self._logger.getEffectiveLevel() > logging.INFO:
            self._logger.setLevel(logging.INFO)
        self._logger.addHandler(self._handler)
        self._after_id = None

        self.top = tk.Toplevel(master)
        self.top.title(TITLE)
        self.theme_name, self.palette = theme_name, theme.palette(theme_name)
        self._listboxes: list[tk.Listbox] = []
        self._combos: list[ttk.Combobox] = []
        self._legend_dots: list = []
        self.top.configure(bg=self.palette.bg)
        self.fonts = theme.apply(self.top, self.palette)
        self.top.minsize(760, 520)
        self.top.geometry(f"1080x{min(860, max(720, self.top.winfo_screenheight() - 120))}")
        self.top.protocol("WM_DELETE_WINDOW", self.close)
        self._build()
        if session.site.testing:
            self.notify("testing", "Testing version: raw data cannot be changed, and existing files in the adata folder "
                        "neither. Only files that calliopy has made itself can be changed.")
        self.refresh()
        self._poll()

    # ------------------------------------------------------------------ layout
    def _card(self, parent, title: str, *, legend=None) -> ttk.Frame:
        """White panel with a small caps title; returns the inner frame (grid column 0 grows)."""
        card = ttk.Frame(parent, style="K.Card.TFrame", padding=(theme.PAD, 8, theme.PAD, theme.PAD))
        card.columnconfigure(0, weight=1)
        head = ttk.Frame(card, style="K.CardInner.TFrame", padding=0)
        head.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        ttk.Label(head, text=title.upper(), style="K.Section.TLabel").pack(side="left")
        if legend:
            for text, colour in reversed(legend):
                ttk.Label(head, text=text, style="K.Section.TLabel").pack(side="right", padx=(0, 8))
                dot = ttk.Label(head, text="●", style="K.Section.TLabel",
                                foreground=theme.status_colour(self.palette, colour))
                dot.pack(side="right", padx=(0, 2))
                self._legend_dots.append((dot, colour))
        return card

    def _scrolled(self, card: ttk.Frame, widget, row: int) -> None:
        """Put ``widget`` in ``card`` at ``row`` (the row grows) with scroll bars shown only when needed."""
        ys = theme.AutoScrollbar(card, orient="vertical", command=widget.yview, style="K.Vertical.TScrollbar")
        xs = theme.AutoScrollbar(card, orient="horizontal", command=widget.xview,
                                 style="K.Horizontal.TScrollbar")
        widget.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        widget.grid(row=row, column=0, sticky="nsew")
        ys.grid(row=row, column=1, sticky="ns", padx=(4, 0))
        xs.grid(row=row + 1, column=0, sticky="ew", pady=(4, 0))
        ys.grid_remove()
        xs.grid_remove()
        card.rowconfigure(row, weight=1)

    def _list(self, card: ttk.Frame, row: int, **kw) -> tk.Listbox:
        """Listbox in ``card`` at ``row``, see :meth:`_scrolled`."""
        lb = tk.Listbox(card, exportselection=False, **kw)
        theme.style_listbox(lb, self.fonts, self.palette)
        self._scrolled(card, lb, row)
        self._listboxes.append(lb)
        return lb

    def _combo(self, parent, var: tk.StringVar, width: int, **kw) -> ttk.Combobox:
        cb = ttk.Combobox(parent, textvariable=var, state="readonly", width=width, **kw)
        self._combos.append(cb)
        return cb

    # ------------------------------------------------------------------ themes
    def set_theme(self, name: str) -> None:
        """Switch to theme ``name`` (a key of :data:`calliopy.app._theme.THEMES`).

        Raises
        ------
        ValueError
            Unknown theme.
        """
        pal = theme.palette(name)
        self.theme_name, self.palette = name, pal
        self.fonts = theme.apply(self.top, pal)
        self.top.configure(bg=pal.bg)
        self.theme_var.set(pal.label)
        for lb in self._listboxes:
            theme.style_listbox(lb, self.fonts, pal)
        theme.style_text(self.info, self.fonts, pal)
        for cb in self._combos:
            theme.restyle_combobox(cb, self.fonts, pal)
        self.lamp.configure(bg=pal.header_bg)
        for dot, colour in self._legend_dots:
            dot.configure(foreground=theme.status_colour(pal, colour))
        self._colour_exp_list()
        self.mice_tab.colour_list()
        self.project_tab.style()

    def on_theme(self) -> None:
        """Theme drop-down changed."""
        label = self.theme_var.get()
        name = next((k for k, p in theme.THEMES.items() if p.label == label), theme.DEFAULT)
        self.set_theme(name)

    def _colour_exp_list(self) -> None:
        s = self.session
        for i, colour in enumerate((s.exp_colours + ["black"] * len(s.exp_items))[:len(s.exp_items)]):
            self.exp_list.itemconfig(i, foreground=theme.status_colour(self.palette, colour))

    def _build(self) -> None:
        top = self.top
        top.columnconfigure(0, weight=1)
        top.rowconfigure(2, weight=1)

        # header: user and alumni on the left; ready lamp, theme and title on the right
        bar = ttk.Frame(top, style="K.Header.TFrame", padding=(theme.PAD, 8))
        bar.grid(row=0, column=0, sticky="ew")
        bar.columnconfigure(2, weight=1)
        self.user_var = tk.StringVar(value=self.session.user)
        self.user_box = self._combo(bar, self.user_var, 22)
        self.user_box.grid(row=0, column=0, sticky="w")
        self.user_box.bind("<<ComboboxSelected>>", lambda e: self.on_user())
        self.alumni_var = tk.BooleanVar(value=self.session.alumni)
        self.alumni_box = ttk.Checkbutton(bar, text="Alumni", variable=self.alumni_var, command=self.on_alumni,
                                          style="K.Header.TCheckbutton")
        self.alumni_box.grid(row=0, column=1, padx=(10, 0))
        if self.session.site.account is not None:
            who = ttk.Frame(bar, style="K.Header.TFrame")
            who.grid(row=0, column=2, sticky="e", padx=(0, 14))
            self.who_text = ttk.Label(who, text="Not signed in", style="K.HeaderMuted.TLabel")
            self.who_text.pack(side="left")
            self.sign_in_button = ttk.Button(who, text="Sign in", command=self.on_sign_in, style="K.TButton")
            self.sign_in_button.pack(side="left", padx=(8, 0))
        self.lamp = tk.Canvas(bar, width=10, height=10, bg=self.palette.header_bg, highlightthickness=0)
        self.lamp_item = self.lamp.create_oval(1, 1, 9, 9, fill=_LAMP["ready"], outline="")
        self.lamp.grid(row=0, column=3, padx=(0, 6))
        self.lamp_text = ttk.Label(bar, text="Ready", style="K.HeaderMuted.TLabel", width=8)
        self.lamp_text.grid(row=0, column=4, sticky="w")
        self.theme_var = tk.StringVar(value=self.palette.label)
        self.theme_box = self._combo(bar, self.theme_var, 18, values=[p.label for p in theme.THEMES.values()])
        self.theme_box.grid(row=0, column=5, padx=(8, 12))
        self.theme_box.bind("<<ComboboxSelected>>", lambda e: self.on_theme())
        self.report_button = ttk.Button(bar, text="Report a problem", command=self.on_report, style="K.TButton")
        self.report_button.grid(row=0, column=6, padx=(0, 12))
        ttk.Label(bar, text="calliopy", style="K.Header.TLabel").grid(row=0, column=7, sticky="e")

        # messages that stay until they are dealt with (see notify)
        self.notices = ttk.Frame(top, style="K.TFrame")
        self.notices.grid(row=1, column=0, sticky="ew", padx=theme.PAD)
        self.notices.columnconfigure(0, weight=1)

        # body: tabs above, log below; Data is [left | actions]; both splitters can be dragged
        vsplit = ttk.Panedwindow(top, orient="vertical", style="K.TPanedwindow")
        vsplit.grid(row=2, column=0, sticky="nsew", padx=theme.PAD, pady=(theme.PAD, 0))
        self.tabs = ttk.Notebook(vsplit, style="K.TNotebook")
        vsplit.add(self.tabs, weight=4)
        hsplit = ttk.Panedwindow(self.tabs, orient="horizontal", style="K.TPanedwindow")
        self.tabs.add(hsplit, text="Data")
        self.tab_frames = {name: ttk.Frame(self.tabs, style="K.TFrame") for name in TAB_FUNCTIONS}
        for name, frame in self.tab_frames.items():
            self.tabs.add(frame, text=name)
        self.tab_tip = _TabTooltip(self.tabs, self._tab_problem, palette=lambda: self.palette)
        self.mice_tab = MiceTab(self, self.tab_frames["Mice"])
        self.project_tab = ProjectTab(self, self.tab_frames["Project"])
        self.tabs.bind("<<NotebookTabChanged>>", lambda e: self._show_tabs())

        left = ttk.Frame(hsplit, style="K.TFrame")
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)
        hsplit.add(left, weight=1)

        filters = ttk.Frame(left, style="K.TFrame")
        filters.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        filters.columnconfigure(0, weight=2, uniform="filter")
        filters.columnconfigure(1, weight=3, uniform="filter")
        ttk.Label(filters, text="PROJECT", style="K.Field.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(filters, text="MOUSE", style="K.Field.TLabel").grid(row=0, column=1, sticky="w", padx=(8, 0))
        self.project_var = tk.StringVar()
        self.project_box = self._combo(filters, self.project_var, 12)
        self.project_box.grid(row=1, column=0, sticky="ew")
        self.project_box.bind("<<ComboboxSelected>>", lambda e: self.on_project())
        self.mouse_var = tk.StringVar()
        self.mouse_box = self._combo(filters, self.mouse_var, 18)
        self.mouse_box.grid(row=1, column=1, sticky="ew", padx=(8, 0))
        self.mouse_box.bind("<<ComboboxSelected>>", lambda e: self.on_mouse())

        lists = ttk.Panedwindow(left, orient="vertical", style="K.TPanedwindow")
        lists.grid(row=1, column=0, sticky="nsew")
        legend = (("has adata file", "blue"), ("0", "red"), ("1", "magenta"), ("2", "green"))
        exp_card = self._card(lists, "Experiments  ·  ExpID - SiteID - ACode - Comment", legend=legend)
        self.exp_list = self._list(exp_card, 1, selectmode="extended", height=12, width=40)
        self.exp_list.bind("<<ListboxSelect>>", lambda e: self.on_exp_ids())
        lists.add(exp_card, weight=3)
        lower = ttk.Frame(lists, style="K.TFrame")
        lower.columnconfigure(0, weight=1)
        lower.rowconfigure(0, weight=1)
        lists.add(lower, weight=1)
        stack_card = self._card(lower, "Stacks  ·  StackID comments")
        stack_card.grid(row=0, column=0, sticky="nsew")
        self.stack_list = self._list(stack_card, 1, height=5, width=30)
        files_card = self._card(lower, "Files")
        files_card.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        self.files_list = self._list(files_card, 1, selectmode="extended", height=5, width=18)
        self.files_list.bind("<<ListboxSelect>>", lambda e: self.on_files())

        right = ttk.Frame(hsplit, style="K.TFrame")
        first, second = (ttk.Frame(right, style="K.TFrame") for _ in range(2))  # two columns of cards
        for column, frame in enumerate((first, second)):
            frame.columnconfigure(0, weight=1)
            frame.grid(row=0, column=column, sticky="new", padx=(8, 0))
        hsplit.add(right, weight=0)

        self.buttons: dict[str, ttk.Button] = {}

        def button(card, name, text, cmd, primary=False):
            b = ttk.Button(card, text=text, command=cmd, cursor="hand2",
                           style="K.Primary.TButton" if primary else "K.TButton")
            b.grid(row=len(card.grid_slaves()), column=0, columnspan=2, sticky="ew", pady=2)
            self.buttons[name] = b
            return b

        reg = self._card(first, "Registration")
        reg.grid(row=0, column=0, sticky="ew")
        button(reg, "load", "Load", self.on_load, primary=True)
        button(reg, "register", "Register data", self.on_register)
        button(reg, "check_reg", "Check reg", self.on_check_reg)
        self.fix_method_var = tk.StringVar(value=FIX_REG_METHODS[0])
        self.fix_method_box = self._combo(reg, self.fix_method_var, 18, values=FIX_REG_METHODS)
        self.fix_method_box.grid(row=len(reg.grid_slaves()), column=0, columnspan=2, sticky="ew", pady=(6, 2))
        self.fix_method_box.bind("<<ComboboxSelected>>", lambda e: self._update_fix_button())
        button(reg, "fix_reg", "Fix reg", self.on_fix_reg)
        self.fix_tip = _Tooltip(self.buttons["fix_reg"], palette=lambda: self.palette)

        act = self._card(first, "Activity")
        act.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        button(act, "roi_data", "ROI data", self.on_roi_data)
        button(act, "calc_act", "Calc act", self.on_calc_act)

        adata = self._card(second, "Adata")
        adata.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        button(adata, "check_adata", "Check adata", self.on_check_adata)
        button(adata, "reload_adata", "Reload adata", self.on_reload_adata)
        button(adata, "list_failed", "List failed", self.on_list_failed)

        codes = self._card(second, "ExpLog")
        codes.grid(row=0, column=0, sticky="ew")

        def choice(var, values, name, text, cmd):
            line = ttk.Frame(codes, style="K.CardInner.TFrame")
            line.grid(row=len(codes.grid_slaves()), column=0, columnspan=2, sticky="ew", pady=2)
            line.columnconfigure(1, weight=1)
            box = self._combo(line, var, 4, values=values)
            box.grid(row=0, column=0, padx=(0, 4))
            self.buttons[name] = ttk.Button(line, text=text, command=cmd, cursor="hand2", style="K.TButton")
            self.buttons[name].grid(row=0, column=1, sticky="ew")
            return box

        self.acode_var, self.status_choice = tk.StringVar(value=ACODES[0]), tk.StringVar(value="0")
        choice(self.acode_var, ACODES, "set_acode", "Set acode", self.on_set_acode).configure(state="normal")
        choice(self.status_choice, ("0", "1"), "set_status", "Set check", self.on_set_status)
        button(codes, "reset_status", "Reset check", self.on_reset_status)
        button(codes, "inspect_failed", "Inspect failed", self.on_inspect_failed)
        button(codes, "mark_deletion", "Mark for deletion", self.on_mark_deletion)
        if self.session.site.testing:
            _Tooltip(self.buttons["mark_deletion"], "Off in the testing version", palette=lambda: self.palette)
        for name, functions in DATA_FUNCTIONS.items():
            if not any(map(self.session.site.save_function, functions)):
                _Tooltip(self.buttons[name], f"This installation supplies no function {' or '.join(functions)}",
                         palette=lambda: self.palette)

        opts = self._card(first, "Options")
        opts.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        self.present_var = tk.BooleanVar(value=self.session.missing == "skip")
        ttk.Checkbutton(opts, text="Process present stacks only", variable=self.present_var,
                        command=self.on_present_only, style="K.Card.TCheckbutton").grid(row=1, column=0, sticky="w")
        self.continue_var = tk.BooleanVar(value=not self.session.stop_on_error)
        ttk.Checkbutton(opts, text="Continue after errors", variable=self.continue_var,
                        command=self.on_continue, style="K.Card.TCheckbutton").grid(row=2, column=0, sticky="w")

        log_card = self._card(vsplit, "Log")
        self.info = tk.Text(log_card, height=6, state="disabled", wrap="none")
        theme.style_text(self.info, self.fonts, self.palette)
        self._scrolled(log_card, self.info, 1)
        vsplit.add(log_card, weight=1)

        # status bar: last message and a busy indicator
        status = ttk.Frame(top, style="K.Status.TFrame", padding=(14, 6))
        status.grid(row=3, column=0, sticky="ew", pady=(theme.PAD, 0))
        status.columnconfigure(0, weight=1)
        self.status_var = tk.StringVar(value="")
        ttk.Label(status, textvariable=self.status_var, style="K.Status.TLabel", anchor="w").grid(
            row=0, column=0, sticky="ew")
        self.progress = ttk.Progressbar(status, mode="indeterminate", length=140,
                                        style="K.Horizontal.TProgressbar")
        self.progress.grid(row=0, column=1, sticky="e")
        self.progress.grid_remove()

    # ------------------------------------------------------------------ redraw
    def refresh(self) -> None:
        """Copy the session's lists into the widgets."""
        s = self.session
        self.user_box.configure(values=s.users)
        self.user_var.set(s.user)
        self.project_box.configure(values=s.projects)
        self.project_var.set(s.project)
        self.mouse_box.configure(values=s.mice)
        self.mouse_var.set(s.mouse)
        self.exp_list.delete(0, "end")
        for text in s.exp_items:
            self.exp_list.insert("end", text)
        self._colour_exp_list()
        for i in s.exp_selection:
            self.exp_list.selection_set(i)
        if s.exp_selection:
            self.exp_list.see(s.exp_selection[0])
        self.stack_list.delete(0, "end")
        for text in s.stack_items:
            self.stack_list.insert("end", text)
        self.files_list.delete(0, "end")
        for text in s.file_types:
            self.files_list.insert("end", text)
        for i in s.file_selection:
            self.files_list.selection_set(i)
        self.top.title(f"{s.mouse}" if s.mouse else TITLE)
        self._show_info()
        self._update_buttons()
        self._show_tabs()

    def _show_tabs(self) -> None:
        self.mice_tab.show()
        self.project_tab.show()

    def _show_info(self) -> None:
        self.info.configure(state="normal")
        self.info.delete("1.0", "end")
        self.info.insert("1.0", "\n".join(self.session.info_lines))
        self.info.configure(state="disabled")

    def _update_fix_button(self) -> None:
        ok, why = self.session.fix_reg_available(self.fix_method_var.get())
        self.fix_tip.text = "" if ok else f"Not available in calliopy: {why}"
        if not self.busy:
            self.buttons["fix_reg"].configure(state="normal" if ok and self._has_exp() else "disabled")
        if not ok:
            self.status_var.set(f"Fix reg '{self.fix_method_var.get()}' is not available: {why}")
        else:
            self.status_var.set("")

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
            self.tabs.tab(frame, state="disabled" if self._tab_problem(name) else "normal")
        if self._tab_problem(self.tabs.tab("current", "text")):
            self.tabs.select(0)

    def _update_buttons(self) -> None:
        self._update_tabs()
        self.mice_tab.update_state()
        self.project_tab.update_state()
        usable = not self.busy and not self.explog_problem
        for box in (self.user_box, self.project_box, self.mouse_box):
            box.configure(state="readonly" if usable else "disabled")
        self.alumni_box.configure(state="normal" if usable else "disabled")
        if self.session.site.account is not None:
            self._update_sign_in()
        if not usable:
            for b in self.buttons.values():
                b.configure(state="disabled")
            return
        has_exp = self._has_exp()
        has_project = bool(self.session.project) and self.session.project != "none"
        need_exp = {"load", "check_reg", "roi_data", "set_acode", "set_status", "reset_status", "mark_deletion"}
        for name, b in self.buttons.items():
            if name == "fix_reg":
                continue
            ok = has_exp if name in need_exp else has_project
            if name == "reload_adata":
                ok = True
            if name in DATA_FUNCTIONS:
                ok = ok and any(map(self.session.site.save_function, DATA_FUNCTIONS[name]))
            if name == "mark_deletion":
                ok = ok and not self.session.site.testing
            b.configure(state="normal" if ok else "disabled")
        self._update_fix_button()

    def set_ready(self, ready: bool) -> None:
        """Ready lamp green (True) or red (False), MATLAB ``app.Ready.Color``."""
        self.lamp.itemconfig(self.lamp_item, fill=_LAMP["ready" if ready else "busy"])
        self.lamp_text.configure(text="Ready" if ready else "Working")
        if ready:
            self.progress.stop()
            self.progress.grid_remove()
        else:
            self.progress.grid()
            self.progress.start(12)

    # ------------------------------------------------------------------ messages that stay
    def notify(self, key: str, text: str, button: str = "", command: Callable[[], Any] | None = None) -> None:
        """Show a line under the header that stays, with a button if ``command`` is given.

        The line replaces an earlier one with the same ``key``; an empty ``text`` only takes
        that one away. Can be called from any thread.
        """
        self._queue.put(("notice", (key, text, button, command)))

    def _show_notice(self, key: str, text: str, button: str, command) -> None:
        old = self._notices.pop(key, None)
        if old is not None:
            old.destroy()
        if text:
            line = ttk.Frame(self.notices, style="K.Card.TFrame", padding=(theme.PAD, 6))
            line.columnconfigure(0, weight=1)
            label = ttk.Label(line, text=text, style="K.Notice.TLabel", wraplength=800, justify="left")
            label.grid(row=0, column=0, sticky="w")
            if command is not None:
                ttk.Button(line, text=button, command=command, style="K.TButton").grid(row=0, column=1, padx=(10, 0))
            self._notices[key] = line
        for row, line in enumerate(self._notices.values()):
            line.grid(row=row, column=0, sticky="ew", pady=(theme.PAD, 0))
        if not self._notices:  # an empty frame keeps its last height otherwise
            self.notices.configure(height=1)

    # ------------------------------------------------------------------ who is there
    def _update_sign_in(self) -> None:
        account = self.session.site.account
        if self.signed_in_as:
            self.who_text.configure(text=f"Signed in: {self.signed_in_as}")
            self.sign_in_button.configure(text="Switch person")
        else:
            self.who_text.configure(text="Signing in ..." if self.busy else "Not signed in")
            self.sign_in_button.configure(text="Sign in")
        can = not self.busy and (not self.signed_in_as or account.sign_out is not None)
        self.sign_in_button.configure(state="normal" if can else "disabled")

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
            return who

        def done(who):
            self.signed_in_as, self.explog_problem = str(who), ""
            self.status_var.set("")
            self.notify("explog", "")
            self.refresh()

        def failed(err):
            self.explog_problem = f"ExpLog cannot be used: {err}"
            self.last_problem = report.Problem("Signing in", err)
            self.status_var.set("")
            log.error(self.explog_problem)
            self.notify("explog", self.explog_problem, "Try again", self.sign_in)
            self.refresh()

        self.signed_in_as = ""
        self.run_job("Signing in", work, done, failed)

    def on_sign_in(self) -> None:
        """Button beside the name: sign in, or sign in as someone else."""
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

    def on_report(self) -> None:
        """Button "Report a problem"; the text is about the last error, if there was one."""
        if self.report_window is None:
            self.report_window = ReportWindow(self)
        self.report_window.top.lift()

    # ------------------------------------------------------------------ jobs
    def _poll(self) -> None:
        changed = False
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                if kind == "log":
                    for line in str(payload).splitlines():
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
                elif kind == "notice":
                    self._show_notice(*payload)
                elif kind == "step":
                    who, step = payload
                    self.who_text.configure(text=who)
                    self.status_var.set(step)
        except queue.Empty:
            pass
        if changed:
            self._show_info()
        self._cancel_poll()  # a job that a finished job started may have polled as well
        try:
            self._after_id = self.top.after(100, self._poll)
        except tk.TclError:  # window destroyed
            self._after_id = None

    def _finish(self) -> None:
        self.busy = False
        save_records()
        self.set_ready(True)
        self._update_buttons()

    def _error(self, label: str, err: BaseException) -> None:
        self.last_problem = report.Problem(label, err)
        msg = str(self.last_problem)
        log.error(msg)
        self.session.update_info(msg)
        self._show_info()
        self.dialogs.errordlg("calliopy", msg)

    def _guard(self, fn: Callable[[], Any], label: str = "calliopy") -> Any:
        """Run a quick step in the Tk thread, showing an error instead of raising."""
        try:
            return fn()
        except Exception as err:  # noqa: BLE001 - shown to the user, not swallowed
            self._error(label, err)
            return None

    def run_job(self, label: str, fn: Callable[[], Any], on_done: Callable[[Any], None] | None = None,
                on_error: Callable[[Exception], None] | None = None) -> None:
        """Run ``fn`` in a worker thread (lamp red, buttons disabled); ``on_done(result)`` in Tk.

        ``on_error(error)`` replaces the dialog that shows an error.

        Raises
        ------
        RuntimeError
            Another step is still running.
        """
        if self.busy:
            raise RuntimeError("calliopy is busy")
        self.busy = True
        self.steps.append(f"{datetime.datetime.now():%H:%M:%S}  {label}")
        self.set_ready(False)
        self._update_buttons()
        self.status_var.set(f"{label} ...")

        def work():
            try:
                result = fn()
            except Exception as err:  # noqa: BLE001 - reported in the Tk thread
                self._queue.put(("error", (label, err, on_error)))
            else:
                self._queue.put(("done", (on_done, result)))

        if self.threaded:
            threading.Thread(target=work, name=f"calliopy-{label}", daemon=True).start()
        else:
            work()
            self.drain()

    def drain(self) -> None:
        """Process queued log lines and finished jobs now (tests; the poll loop does it)."""
        self._cancel_poll()
        self._poll()

    def _cancel_poll(self) -> None:
        if self._after_id is not None:
            try:
                self.top.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None

    def wait(self, timeout: float = 60.0) -> None:
        """Wait until the running job has finished and was processed (tests)."""
        end = time.monotonic() + timeout
        while self.busy and time.monotonic() < end:
            self.top.update()
            time.sleep(0.02)
            self.drain()

    # ------------------------------------------------------------------ selection events
    def on_user(self) -> None:
        """MATLAB ``UserDropDownValueChanged``."""
        uname = self.user_var.get()
        if not uname or uname == self.session.users[0]:
            return
        self.set_ready(False)
        self._guard(lambda: self.session.user_changed(uname), "User")
        self.set_ready(True)
        self.refresh()

    def on_alumni(self) -> None:
        """MATLAB ``AlumniCheckBoxValueChanged``."""
        self._guard(lambda: self.session.set_alumni(self.alumni_var.get()), "Alumni")
        self.user_box.configure(values=self.session.users)

    def on_project(self) -> None:
        """MATLAB ``DataProjectDropDownValueChanged``."""
        self.set_ready(False)
        self._guard(lambda: self.session.project_changed(self.project_var.get()), "Project")
        self.set_ready(True)
        self.refresh()

    def on_mouse(self) -> None:
        """MATLAB ``DataMiceDropDownValueChanged``."""
        self.set_ready(False)
        self._guard(lambda: self.session.mice_changed(self.mouse_var.get()), "Mice")
        self.set_ready(True)
        self.refresh()

    def on_exp_ids(self) -> None:
        """MATLAB ``ExpIDsListBoxValueChanged``."""
        sel = list(self.exp_list.curselection())
        if not sel or sel == self.session.exp_selection:
            return
        self.set_ready(False)
        self._guard(lambda: self.session.exp_ids_changed(sel), "ExpIDs")
        self.set_ready(True)
        self.refresh()

    def on_files(self) -> None:
        self.session.files_changed(list(self.files_list.curselection()))

    def on_present_only(self) -> None:
        self.session.missing = "skip" if self.present_var.get() else "error"

    def on_continue(self) -> None:
        self.session.stop_on_error = not self.continue_var.get()

    # ------------------------------------------------------------------ buttons
    def _ask_batch(self, title: str, message: str, default: str) -> Any:
        answer = self.dialogs.questdlg(title, message, list(BATCH_CHOICES), default)
        if answer is None:
            return None
        manual = None
        if answer == BATCH_CHOICES[2]:
            manual = self.dialogs.askstring(title, "Which ExpIDs? (e.g. [10001:10004]): ")
            if not manual:
                return None
        ids = self._guard(lambda: self.session.batch_exp_ids(answer, manual), title)
        if ids is None:
            return None
        if ids.size == 0:
            self.dialogs.msgbox(title, "No ExpID of this project matches.", "warn")
            return None
        return ids

    def _ask_channel(self, ids) -> int | None:
        needs = self._guard(lambda: self.session.needs_channel_choice(ids[:1]), "Channel")
        if needs is None:
            return None
        if not needs:
            return 1
        answer = self.dialogs.questdlg("Channel", _MSG_CHANNEL, ["1", "2"], "1")
        return None if answer is None else int(answer)

    def _batch_done(self, results) -> None:
        self.session.after_batch()
        failed = [r for r in results or [] if getattr(r, "error", None) is not None]
        for r in failed:
            self.session.update_info(f"exp {r.exp_id} failed: {r.error}")
            self.last_problem = report.Problem(self.steps[-1].partition("  ")[2] if self.steps else "Batch", r.error)
        self.session.update_info(f"done: {len(results or [])} ExpIDs, {len(failed)} failed")
        self.refresh()
        self.status_var.set("")

    def on_load(self) -> None:
        """Open the data viewer with the selected file types (MATLAB ``DataLoadButtonPushed`` loads
        them into the workspace, here :meth:`CalliopySession.data_load`). It is a program of its own,
        so it does not hold up this window and several can be open."""
        exp = [int(e) for e in self.session.selected_exp_ids[:1]]

        def view() -> int:
            files = self.session.files_to_view()
            viewer = launch_viewer(files)
            try:
                code = viewer.wait(2)
            except subprocess.TimeoutExpired:
                code = 0  # it is open
            if code:
                raise RuntimeError(f"the data viewer did not open (exit code {code}); the reason is in the console")
            return len(files)

        self.run_job("Load", view, lambda n: self.status_var.set(f"Exp {exp[0]} opens in the viewer: {n} files"))

    def on_register(self) -> None:
        """MATLAB ``RegisterdataButtonPushed``."""
        ids = self._ask_batch("Batch registration", _MSG_REGISTER, BATCH_CHOICES[2])
        if ids is None:
            return
        ch = self._ask_channel(ids)
        if ch is None:
            return
        self.run_job("Register data", lambda: self.session.register_data(ids, reg_on_ch=ch), self._batch_done)

    def on_calc_act(self) -> None:
        """MATLAB ``CalcactButtonPushed``."""
        ids = self._ask_batch("Batch registration", _MSG_CALC, BATCH_CHOICES[2])
        if ids is None:
            return
        ch = self._ask_channel(ids)
        if ch is None:
            return
        self.run_job("Calc act", lambda: self.session.calc_act(ids, calc_on_ch=ch), self._batch_done)

    def on_check_adata(self) -> None:
        """MATLAB ``checkadataButtonPushed``."""
        ids = self._ask_batch("Check wid adata", _MSG_CHECK, BATCH_CHOICES[0])
        if ids is None:
            return
        self.run_job("check adata", lambda: self.session.check_adata(ids), self._batch_done)

    # ------------------------------------------------------------------ what saves
    def check_and_save(self, title: str, name: str, form: Mapping[str, Any], done: Callable[[], None],
                       failed: Callable[[], None] | None = None) -> None:
        """Call the function ``name`` of ``Site.saves`` as a check, ask, and save on "Save".

        ``done()`` runs after everything was saved, ``failed()`` (default: ``done``) when saving
        stopped with an error, because a part may have been saved. Errors are shown; nothing is
        called saved unless the function says so.
        """
        save = self.session.site.save_function(name)

        def bullets(lines, most=20):
            more = [f"... and {len(lines) - most} more, see the log"] if len(lines) > most else []
            return "\n".join(f"- {line}" for line in [*lines[:most], *more])

        def refused(head, lines):
            if len(lines) > 20:
                for line in lines:
                    log.warning(line)
            self.last_problem = report.Problem(title, RuntimeError("; ".join(lines)))
            self.dialogs.errordlg(title, f"{head}\n{bullets(lines)}")

        def checked(answer: SaveReport):
            self.status_var.set("")
            if answer.errors or not answer.changes:
                refused("Nothing was saved.", [*answer.errors, *answer.warnings] or ["There is nothing to change."])
                return
            text = "This will be saved:\n" + bullets(answer.changes, len(answer.changes))
            if answer.warnings:
                text += "\n\nPlease note:\n" + bullets(answer.warnings, len(answer.warnings))
            if self.dialogs.questdlg(title, text, [SAVE, CANCEL], CANCEL) == SAVE:
                self.run_job(title, lambda: save(form, dry_run=False), saved, lost)

        def saved(answer: SaveReport):
            self.status_var.set("")
            for line in (*answer.warnings, *(answer.changes if answer.saved else ())):
                log.info(line)
            if answer.errors or not answer.saved:
                refused("Not everything was saved.", [*answer.errors] or ["No reason was given."])
                (failed or done)()
                return
            done()

        def lost(err: Exception):  # a part may have been saved: show what is there now
            self.status_var.set("")
            self._error(title, err)
            (failed or done)()

        self.run_job(f"{title}: check", lambda: save(form, dry_run=True), checked)

    def reload_experiments(self) -> None:
        """Read the experiments again after something was saved, and show them."""
        self.session.site.forget()
        self._guard(self.session.after_batch, "ExpLog")
        self.refresh()

    def on_set_acode(self) -> None:
        """MATLAB ``SetacodeButtonPushed``."""
        form = {"exp_ids": self.session.selected_exp_ids.tolist(), "code": self.acode_var.get().strip()}
        self.check_and_save("Set acode", "set_analysis_code", form, self.reload_experiments)

    def _set_status(self, title: str, status: int | None) -> None:
        form = {"status": {e: status for e in self.session.selected_exp_ids.tolist()}}
        self.check_and_save(title, "set_raw_data_status", form, self.reload_experiments)

    def on_set_status(self) -> None:
        """MATLAB ``setwidadatacheckButtonPushed``."""
        self._set_status("Set check", int(self.status_choice.get()))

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
        answer = self.dialogs.questdlg(title, _MSG_INSPECT, list(INSPECT_CHOICES), INSPECT_CHOICES[0])
        if answer is None:
            return
        ids = self._guard(lambda: self.session.failed_exp_ids(answer), title)
        if ids is None:
            return
        if not ids:
            self.dialogs.msgbox(title, "There is no experiment to inspect.", "warn")
            return
        self._inspect(ids)

    def _inspect(self, exp_ids: list[int]) -> None:
        """Ask about the first of ``exp_ids``, save "passed" on yes, and go on with the others."""
        if not exp_ids:
            self.status_var.set("")
            self.reload_experiments()
            return
        exp_id, *others = exp_ids
        save = self.session.site.save_function("set_raw_data_status")

        def show(decision):
            if self.ask_inspected(decision, len(others)):
                self.run_job(f"Status of exp {exp_id}", lambda: save({"status": {exp_id: 1}}, dry_run=False), saved, failed)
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

        self.run_job(f"Figures of exp {exp_id}", lambda: inspect_adata(self.session.site, exp_id), show, failed)

    def ask_inspected(self, decision, n_others: int) -> bool:
        """Show the figures of an experiment and ask; True after "yes" (written into the adata file)."""
        from ..viewers._tk_alignment import AlignmentDecisionWindow

        self.busy = True  # nothing else may start while the question is open
        self._update_buttons()
        self.status_var.set(f"Inspect exp {decision.exp_id}" + (f", {n_others} more" if n_others else ""))
        try:
            win = AlignmentDecisionWindow(decision, self.top, dialogs=self.dialogs)
            win.wait()
        finally:
            self._finish()
        return bool(win.result)

    def on_reload_adata(self) -> None:
        """MATLAB ``ReloadadataButtonPushed``."""
        self.run_job("Reload adata", self.session.reload_adata, lambda r: self.refresh())

    def on_list_failed(self) -> None:
        """MATLAB ``ListfailedButtonPushed``."""
        self.run_job("List failed", self.session.list_failed, lambda r: self.refresh())

    def on_check_reg(self) -> None:
        """MATLAB ``CheckregButtonPushed``."""
        s = self.session
        sel = s.selected_exp_ids
        wid = self._guard(lambda: s.is_widefield(int(sel[0])), "Check reg")
        if wid is None:
            return
        if wid:
            answer = self.dialogs.questdlg("Check wid registration", _MSG_CHECK_REG,
                                           list(CHECK_REG_CHOICES), CHECK_REG_CHOICES[0])
            if answer is None:
                return
            ids = self._guard(lambda: s.check_reg_exp_ids(answer), "Check reg")
            if ids is None:
                return
            log.info("Now loading data to check registration - this could take a moment")
            self.run_job("Check reg", lambda: s.check_registration_widefield(ids), self._show_wid_check)
        else:
            self.run_job("Check reg", lambda: s.check_registration_2p(sel), self._show_2p_check)

    def _show_2p_check(self, figures) -> None:
        if not figures:
            self.dialogs.msgbox("Check reg", "No adata file could be read.", "warn")
        for exp_id, fig in figures:
            self.show_figure(fig, f"Check reg - {exp_id}")

    def _show_wid_check(self, frames) -> None:
        from ..viewstack import view_stack

        labels = [str(e) for e in frames.exp_ids]
        for stack in frames.stacks:
            self.figures.append(view_stack(stack, small_figure_window=1, check_reg_exp_ids=labels))
        if frames.ch_map is not None:
            from ..widefield import compare_wid_frames

            self.show_figure(compare_wid_frames(*frames.ch_map), "Check reg - channel map")

    def show_figure(self, fig, title: str):
        """Show a matplotlib Figure in a new window of this application."""
        from matplotlib.backends.backend_tkagg import (
            FigureCanvasTkAgg,
            NavigationToolbar2Tk,
        )

        top = tk.Toplevel(self.top)
        top.title(title)
        canvas = FigureCanvasTkAgg(fig, master=top)
        NavigationToolbar2Tk(canvas, top).update()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()
        self.figures.append((top, fig))
        return top

    def on_fix_reg(self) -> None:
        """MATLAB ``FixregButtonPushed`` ("Wid - Manual" only, see :data:`FIX_REG_UNAVAILABLE`)."""
        method = self.fix_method_var.get()
        ok, why = self.session.fix_reg_available(method)
        if not ok:
            self.dialogs.msgbox("Fix reg", f"'{method}' is not available in calliopy: {why}", "warn")
            return
        res = self._guard(self.session.fix_reg_manual_paths, "Fix reg")
        if res is None:
            return
        _exp_id, path, origin = res
        if self._guard(lambda: check_write(path) or True, "Fix reg") is None:
            return
        log.info("Now re-registering failed expIDs manually")
        from ..viewers import run_register_widefield_exp_manual

        win = self._guard(lambda: run_register_widefield_exp_manual(
            path, origin, block=False, master=self.top,
            dialogs=self.dialogs if self._fake_dialogs() else None), "Fix reg")
        if win is not None:
            self.figures.append(win)
        self._show_info()

    def on_roi_data(self) -> None:
        """MATLAB ``ROIdataButtonPushed``: open RoiQuest, or load the ExpID into the open one."""
        res = self._guard(self.session.roi_data_target, "ROI data")
        if res is None:
            return
        _exp_id, path, orig = res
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

                self.roiquest = self._guard(lambda: run_roiquest(
                    path, original_adata_path=orig, exp_log=self.session.site.exp_log_of,
                    adata_dir=self.session.site.adata_dir, block=False, master=self.top,
                    dialogs=self.dialogs if self._fake_dialogs() else None), "ROI data")
        finally:
            self.set_ready(True)

    def _fake_dialogs(self) -> bool:
        return type(self.dialogs).__name__ != "TkDialogs"

    # ------------------------------------------------------------------ teardown
    def exists(self) -> bool:
        try:
            return bool(self.top.winfo_exists())
        except tk.TclError:
            return False

    def close(self) -> None:
        """Close the window (and its figure windows); the Tk root too if :func:`run` made it."""
        self._logger.removeHandler(self._handler)
        self._logger.setLevel(self._old_level)
        self._cancel_poll()
        for item in self.figures:
            top = item[0] if isinstance(item, tuple) else None
            if top is not None:
                try:
                    top.destroy()
                except tk.TclError:
                    pass
        self.figures.clear()
        master = self.top.master
        try:
            self.top.destroy()
        except tk.TclError:
            pass
        if self._own_root:
            try:
                master.destroy()
            except tk.TclError:
                pass


def run(site: Site | None = None, *, raw_data_dir=None, adata_dir=None, explog=None,
        missing: str = "error", block: bool = True, master: tk.Misc | None = None,
        dialogs=None, threaded: bool = True, theme_name: str = "normal") -> CalliopyWindow:
    """Open the calliopy window (Data tab), MATLAB ``kalliope``.

    Parameters
    ----------
    site : Site, optional
        Data locations and ExpLog. Default: :meth:`Site.from_env` with ``raw_data_dir``,
        ``adata_dir`` and ``explog`` replacing the environment variables
        ``CALLIOPY_RAW_DATA_DIR``, ``CALLIOPY_ADATA_DIR`` and ``CALLIOPY_EXPLOG``.
    missing : {'error', 'skip'}
        Initial state of "process present stacks only" (``'skip'`` = checked).
    block : bool, default True
        Run the Tk main loop until the window is closed; ``False`` returns at once (inside
        an existing Tk application, or in tests).
    master : tk.Misc, optional
        Parent widget (default: a new hidden root).
    dialogs : optional
        Replacement dialog object (tests).
    threaded : bool, default True
        Run long steps in a worker thread.
    theme_name : {'normal', 'dark', 'oldschool', 'matrix'}
        Initial look of the window (it can be changed in the window).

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
    session = CalliopySession(site, missing=missing)
    if site.account is None:
        session.startup()
    own_root = master is None
    if own_root:
        theme.enable_high_dpi()
    root = tk.Tk() if own_root else master
    if own_root:
        root.withdraw()
    win = CalliopyWindow(session, master=root, dialogs=dialogs, threaded=threaded, theme_name=theme_name)
    win._own_root = own_root
    if site.account is not None:
        win.sign_in()
    if block:
        root.mainloop()
    return win
