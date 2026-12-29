"""The Project tab of the calliopy window in tkinter: the user's projects, new ones and changes of them.

Port of the Project tab of calliope ``kalliope.mlapp`` (``updateProjectList``, ``updateProjectPanel``,
``NewProjectButtonPushed``, ``SaveProjectButtonPushed``). What saves are the functions ``create_project``
and ``update_project`` of ``Site.saves``, with the form ``projectid``, ``name``, ``pis``, ``description``,
``startdate`` (``datetime.date`` or None), ``status``.

Differences from MATLAB
-----------------------
- An existing project keeps its ID; MATLAB takes an ID that is typed over it as another project.
- The status is saved too (MATLAB shows the field and does not save it).
- The settings of a new project are up to the installation; MATLAB copies a template file.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _theme as theme
from ._mice_tab import DATE_FORMAT, parse_date
from ._session import SELECT_USER

if TYPE_CHECKING:
    from ._window import CalliopyWindow

__all__ = ["LINE", "TEMPLATE", "ProjectTab"]

LINE = " --- "
"""Between the lines of a description in the ExpLog, as MATLAB writes it."""

TEMPLATE = "Description: \n\nHypothesis: \n\nRecording: \n\nStimulation: \n\nParadigm: "
_FIELDS = (("projectid", "Project ID", 14), ("name", "Name", 44), ("pis", "Experimenters", 44),
           ("status", "Status", 24), ("startdate", "Start date", 14))


def _text(value: Any) -> str:
    """A cell of the table as text: empty for NULL, which is None, NaN or an empty array."""
    if isinstance(value, np.ndarray):
        value = value.item() if value.size == 1 else ""
    return "" if value is None or isinstance(value, float) and np.isnan(value) else str(value).strip()


class ProjectTab:
    """List of the user's projects and the form beside it, in ``frame`` of ``win``."""

    def __init__(self, win: CalliopyWindow, frame: ttk.Frame):
        self.win, self.frame, self.site = win, frame, win.session.site
        self.projects: list[dict[str, str]] = []
        self.user = ""  # user whose projects are in the list
        self.new = False  # the form is for a new project
        self._build()

    def _build(self) -> None:
        win = self.win
        self.frame.columnconfigure(0, weight=1, uniform="project")
        self.frame.columnconfigure(1, weight=3, uniform="project")
        self.frame.rowconfigure(0, weight=1)
        left = win._card(self.frame, "Projects")
        left.grid(row=0, column=0, sticky="nsew")
        self.list = win._list(left, 1, selectmode="browse", height=12, width=20)
        self.list.bind("<<ListboxSelect>>", lambda e: self.on_select())
        self.new_button = ttk.Button(left, text="New project", command=self.on_new, style="K.TButton")
        self.new_button.grid(row=2, column=0, sticky="w", pady=(6, 0))

        form = win._card(self.frame, "Project")
        form.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        form.columnconfigure(0, weight=0)
        form.columnconfigure(1, weight=1)
        self.vars: dict[str, tk.StringVar] = {}
        self.entries: dict[str, ttk.Entry] = {}
        for row, (key, text, width) in enumerate(_FIELDS, start=1):
            ttk.Label(form, text=text, style="K.Notice.TLabel").grid(row=row, column=0, sticky="w", padx=(0, 12), pady=2)
            self.vars[key] = tk.StringVar()
            self.entries[key] = ttk.Entry(form, textvariable=self.vars[key], width=width, style="K.TEntry")
            self.entries[key].grid(row=row, column=1, sticky="w", pady=2)
        row = len(_FIELDS) + 1
        ttk.Label(form, text="Description", style="K.Notice.TLabel").grid(row=row, column=0, sticky="nw", pady=2)
        self.description = tk.Text(form, height=12, width=50, wrap="word", undo=True)
        self.description.grid(row=row, column=1, sticky="nsew", pady=2)
        form.rowconfigure(row, weight=1)
        self.save_button = ttk.Button(form, text="Save", command=self.on_save, style="K.Primary.TButton")
        self.save_button.grid(row=row + 1, column=1, sticky="w", pady=(8, 0))
        self.style()

    def style(self) -> None:
        pal = self.win.palette
        theme.style_text(self.description, self.win.fonts, pal)
        self.description.configure(font=self.win.fonts["body"], highlightthickness=1, highlightbackground=pal.border,
                                   highlightcolor=pal.border)

    # ------------------------------------------------------------------ list
    def show(self) -> None:
        """Read the projects when the tab is in front and shows those of another user."""
        s = self.win.session
        if self.win.busy or self.win.tabs.select() != str(self.frame) or s.user in (self.user, SELECT_USER):
            return
        self.reload()

    def reload(self, select: str = "") -> None:
        """Read the user's projects and show ``select``, or the one of the Data tab."""
        from ..explog import get_exp_log_projects

        session, user = self.win.session, self.win.session.user
        if user == SELECT_USER:
            return
        self.user = user  # also after an error: not again by itself
        table = self.win._guard(lambda: session._query(get_exp_log_projects).exp_log_projects, "Projects")
        columns = [key for key, *_ in _FIELDS] + ["description"]
        rows = [] if table is None else [dict(zip(columns, map(_text, values))) for values in zip(*(table[c] for c in columns))]
        self.projects = [r for r in rows if user in r["pis"]]
        self.list.delete(0, "end")
        ids = [r["projectid"] for r in self.projects]
        for name in ids:
            self.list.insert("end", name)
        wanted = next((n for n in (select, session.project) if n in ids), ids[0] if ids else "")
        if wanted:
            self.list.selection_set(ids.index(wanted))
            self.list.see(ids.index(wanted))
        self.on_select()

    def fill(self, project: dict[str, str]) -> None:
        for key, var in self.vars.items():
            var.set(project.get(key, ""))
        self.description.configure(state="normal")
        self.description.delete("1.0", "end")
        self.description.insert("1.0", project.get("description", "").replace(LINE, "\n"))
        self.description.edit_reset()
        self.update_state()

    def on_select(self) -> None:
        """MATLAB ``ProjectsListBoxValueChanged``."""
        self.new = False
        chosen = self.list.curselection()
        self.fill(self.projects[chosen[0]] if chosen else {})

    def on_new(self) -> None:
        """MATLAB ``NewProjectButtonPushed``."""
        self.new = True
        self.list.selection_clear(0, "end")
        self.fill({"pis": self.user, "status": "In progress", "description": TEMPLATE,
                   "startdate": self.win.session.clock().strftime(DATE_FORMAT)})
        self.entries["projectid"].focus_set()

    # ------------------------------------------------------------------ save
    def update_state(self) -> None:
        """Enable what can be used now."""
        win = self.win
        usable = not win.busy and not win.explog_problem and win.session.user != SELECT_USER
        create, update = (bool(self.site.save_function(f)) for f in ("create_project", "update_project"))
        ok = usable and (create if self.new else update and bool(self.list.curselection()))
        for key, entry in self.entries.items():
            entry.configure(state="normal" if ok and (self.new or key != "projectid") else "disabled")
        self.description.configure(state="normal" if ok else "disabled")
        self.save_button.configure(state="normal" if ok else "disabled")
        self.new_button.configure(state="normal" if usable and create else "disabled")

    def form(self) -> dict[str, Any]:
        """What was entered. ValueError if something that is needed is missing."""
        form: dict[str, Any] = {key: var.get().strip() for key, var in self.vars.items()}
        lines = [line.rstrip() for line in self.description.get("1.0", "end").strip().split("\n")]
        form["description"] = LINE.join(lines)
        for key, what in (("projectid", "Project ID"), ("name", "Name"), ("pis", "Experimenters"), ("description", "Description")):
            if not form[key]:
                raise ValueError(f"{what} is missing")
        form["startdate"] = parse_date(form["startdate"], "Start date") if form["startdate"] else None
        return form

    def on_save(self) -> None:
        """MATLAB ``SaveProjectButtonPushed``."""
        title = "New project" if self.new else "Change project"
        try:
            form = self.form()
        except ValueError as err:
            self.win.dialogs.msgbox(title, str(err), "warn")
            return

        def done():
            session = self.win.session
            session.update_project_list(session.user)
            self.reload(form["projectid"])
            self.win.refresh()

        # after an error the form keeps what was typed
        self.win.check_and_save(title, "create_project" if self.new else "update_project", form, done, self.update_state)
