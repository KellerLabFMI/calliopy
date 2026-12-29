"""The Mice tab of the kalliope window in tkinter: observations, new mouse, date of death.

The logic is in :mod:`calliopy.kalliope._mice`. What saves in the ExpLog are the functions of
``Site.saves``: each is called as a check first, its answer is shown in a question, and only
"Save" calls it again to save. A form whose function is missing is grayed out.
"""

from __future__ import annotations

import datetime
import logging
import math
import tkinter as tk
from collections.abc import Callable, Mapping
from tkinter import ttk
from typing import TYPE_CHECKING, Any

from ..explog._client import is_client
from . import _theme as theme
from ._mice import (
    Mouse,
    RecordResult,
    list_mice,
    open_file,
    record_observations,
    suggest_mouse_name,
)
from ._session import SELECT_USER
from ._site import SaveReport

if TYPE_CHECKING:
    from ._window import KalliopeWindow

log = logging.getLogger("calliopy.kalliope")

DATE_FORMAT = "%d.%m.%Y"
SAVE, CANCEL = "Save", "Cancel"
MAX_WEIGHTS = 12
"""Mice that can be observed at once (one line for the weight of each)."""

_CHECKS = (  # field, text, section
    ("Selfmutliation", "Self-mutilation (3)", "Appearance"),
    ("Lackofgrooming", "Lack of grooming (0.5)", ""),
    ("Hunchedposture", "Hunched posture", ""),
    ("Orbitaltightening", "Orbital tightening", ""),
    ("Notresponsivetotouch", "Not responsive to touch (3)", "Behavior"),
    ("Swelling", "Swelling (0.5)", "Wound"),
    ("Minorbleeding", "Minor bleeding (1)", ""),
    ("Infectionofmajorbleeding", "Infection or major bleeding (3)", ""),
)
_DEGREES = {"Hunchedposture": ("0", "0.5 (transient)", "1 (persistent)"),
            "Orbitaltightening": ("0", "0.5 (partial)", "1 (strong)")}


def parse_date(text: str, what: str) -> datetime.date:
    """A day typed as ``dd.mm.yyyy``."""
    try:
        return datetime.datetime.strptime(text.strip(), DATE_FORMAT).date()
    except ValueError:
        raise ValueError(f"{what}: please enter the day as dd.mm.yyyy") from None


def parse_weight(text: str, what: str) -> float:
    """A weight in grams (decimal point or comma), NaN when the field is empty."""
    text = text.strip().replace(",", ".")
    if not text:
        return math.nan
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0 < value < math.inf:
        raise ValueError(f"{what}: please enter the weight in grams")
    return value


class MiceTab:
    """List of the user's living mice and the forms beside it, in ``frame`` of ``win``."""

    def __init__(self, win: KalliopeWindow, frame: ttk.Frame):
        self.win, self.frame = win, frame
        self.site = win.session.site
        self.mice: list[Mouse] = []
        self.user = ""  # user whose mice are in the list
        self.weight_vars: dict[str, tk.StringVar] = {}
        self._weight_rows: list[ttk.Widget] = []
        self._weight_entries: list[ttk.Entry] = []
        self._score_labels: dict[str, ttk.Label] = {}
        self._inputs: dict[str, list[ttk.Widget]] = {"mouse": [], "human": []}
        self._build()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        win = self.win
        self.frame.columnconfigure(0, weight=2, uniform="mice")
        self.frame.columnconfigure(1, weight=3, uniform="mice")
        self.frame.rowconfigure(0, weight=1)
        left = win._card(self.frame, "Mice  ·  days in exp. - days since obs.",
                         legend=(("problem", "red"),))
        left.grid(row=0, column=0, sticky="nsew")
        self.list = win._list(left, 1, selectmode="extended", height=12, width=34)
        self.list.bind("<<ListboxSelect>>", lambda e: self.on_select())
        self.list.bind("<Double-Button-1>", lambda e: self.on_open_sheet())
        self.about = ttk.Label(left, style="K.Notice.TLabel", justify="left", wraplength=360)
        self.about.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        row = ttk.Frame(left, style="K.CardInner.TFrame")
        row.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        self.open_button = ttk.Button(row, text="Open score sheet", command=self.on_open_sheet, style="K.TButton")
        self.open_button.pack(side="left")
        self.reload_button = ttk.Button(row, text="Check again", command=self.reload, style="K.TButton")
        self.reload_button.pack(side="left", padx=(8, 0))

        self.forms = ttk.Notebook(self.frame, style="K.TNotebook")
        self.forms.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        self._build_observation(self._form("Observation"))
        self._build_new_mouse(self._form("New mouse"))
        self._build_death(self._form("Date of death"))

    def _form(self, title: str) -> ttk.Frame:
        form = ttk.Frame(self.forms, style="K.Card.TFrame", padding=theme.PAD)
        form.columnconfigure(1, weight=1)
        self.forms.add(form, text=title)
        return form

    def _label(self, parent, row: int, text: str) -> ttk.Label:
        label = ttk.Label(parent, text=text, style="K.Notice.TLabel")
        label.grid(row=row, column=0, sticky="w", padx=(0, 12), pady=2)
        return label

    def _entry(self, parent, row: int, text: str, width: int = 24) -> tuple[tk.StringVar, list[ttk.Widget]]:
        label, var = self._label(parent, row, text), tk.StringVar()
        entry = ttk.Entry(parent, textvariable=var, width=width, style="K.TEntry")
        entry.grid(row=row, column=1, sticky="w", pady=2)
        return var, [label, entry]

    def _choice(self, parent, row: int, text: str, values, *, free: bool) -> tuple[tk.StringVar, list[ttk.Widget]]:
        label, values = self._label(parent, row, text), [str(v) for v in values]
        var = tk.StringVar(value=values[0] if values else "")
        box = self.win._combo(parent, var, 22, values=values)
        if free or not values:
            box.configure(state="normal")
        box.grid(row=row, column=1, sticky="w", pady=2)
        return var, [label, box]

    def _build_observation(self, form: ttk.Frame) -> None:
        self.obs_vars: dict[str, tk.Variable] = {}
        for row, (name, text, section) in enumerate(_CHECKS):
            if section:
                ttk.Label(form, text=section.upper(), style="K.Section.TLabel").grid(row=row, column=0, sticky="w")
            if name in _DEGREES:
                line = ttk.Frame(form, style="K.CardInner.TFrame")
                var: tk.Variable = tk.StringVar(value=_DEGREES[name][0])
                box = self.win._combo(line, var, 14, values=_DEGREES[name])
                box.pack(side="left")
                box.bind("<<ComboboxSelected>>", lambda e: self.update_score())
                ttk.Label(line, text=text, style="K.Notice.TLabel").pack(side="left", padx=(8, 0))
            else:
                var = tk.BooleanVar(value=False)
                line = ttk.Checkbutton(form, text=text, variable=var, command=self.update_score,
                                       style="K.Card.TCheckbutton")
            line.grid(row=row, column=1, sticky="w", pady=1)
            self.obs_vars[name] = var
        row = len(_CHECKS)
        ttk.Label(form, text="WEIGHT (G)", style="K.Section.TLabel").grid(row=row, column=0, sticky="nw", pady=(8, 0))
        self.weights = ttk.Frame(form, style="K.CardInner.TFrame")
        self.weights.grid(row=row, column=1, sticky="w", pady=(8, 0))
        ttk.Label(form, text="MEASURES", style="K.Section.TLabel").grid(row=row + 1, column=0, sticky="nw", pady=(8, 0))
        self.measures = ttk.Label(form, style="K.Notice.TLabel", justify="left", wraplength=380)
        self.measures.grid(row=row + 1, column=1, sticky="w", pady=(8, 0))
        self.obs_date, _ = self._entry(form, row + 2, "Day of the observation", 12)
        self.record_button = ttk.Button(form, text="Record observation", command=self.on_record,
                                        style="K.Primary.TButton")
        self.record_button.grid(row=row + 3, column=1, sticky="w", pady=(8, 0))

    def _build_new_mouse(self, form: ttk.Frame) -> None:
        menus = self.site.menus
        self.human_var = tk.BooleanVar(value=False)
        self.human_box = ttk.Checkbutton(form, text="Human subject", variable=self.human_var, command=self.on_human,
                                         style="K.Card.TCheckbutton")
        self.human_box.grid(row=0, column=1, sticky="w")
        self.new_name, _ = self._entry(form, 1, "Name")
        self.new_vars: dict[str, tk.StringVar] = {}
        for row, (key, text, values, free) in enumerate((
                ("gender", "Gender", ("F", "M"), False),
                ("genotype", "Genotype", menus.get("genotype", ()), True),
                ("date_of_birth", "Date of birth", None, True),
                ("origin", "Origin", menus.get("origin", ()), True),
                ("pyrat_id", "PyRAT ID", None, True),
                ("licence", "Licence", menus.get("licence", ()), False),
                ("weight", "Weight (g)", None, True),
                ("start_of_experiment", "Start of experiment", None, True),
                ("registration_code", "Registration code", None, True)), start=2):
            self.new_vars[key], widgets = (self._entry(form, row, text) if values is None
                                           else self._choice(form, row, text, values, free=free))
            self._inputs["mouse"] += widgets
        self.comment, widgets = self._entry(form, 2, "Comment", 40)
        self._inputs["human"] += widgets
        self.create_button = ttk.Button(form, text="Create", command=self.on_create, style="K.Primary.TButton")
        self.create_button.grid(row=20, column=1, sticky="w", pady=(8, 0))
        self._show_new_form()

    def _build_death(self, form: ttk.Frame) -> None:
        self.death_mice = ttk.Label(form, style="K.Notice.TLabel", justify="left", wraplength=420)
        self.death_mice.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
        self.death_date, _ = self._entry(form, 1, "Date of death", 12)
        self.death_button = ttk.Button(form, text="Set date of death", command=self.on_death, style="K.Primary.TButton")
        self.death_button.grid(row=2, column=1, sticky="w", pady=(8, 0))

    # ------------------------------------------------------------------ list
    def show(self) -> None:
        """Read the mice when the tab is in front and shows those of another user."""
        s = self.win.session
        if self.win.busy or self.win.tabs.select() != str(self.frame) or s.user in (self.user, SELECT_USER):
            return
        self.reload()

    def reload(self) -> None:
        """Read the user's living mice and check their score sheets (in a worker thread)."""
        session, user = self.win.session, self.win.session.user
        if user == SELECT_USER:
            return
        new_user = user != self.user

        def read_table():
            from ..explog import get_mice_exp_log

            return session._query(get_mice_exp_log, uname=user)

        # an open database connection belongs to the thread that made it; a client does not
        connection = self.site.connection
        if connection is not None and not is_client(connection):
            table = self.win._guard(read_table, "Mice")
            if table is None:
                return
            get_table = lambda: table
        else:
            get_table = read_table

        def done(mice):
            self.win.status_var.set("")
            self.mice, self.user = mice, user
            if new_user:
                self.set_defaults()
            self.fill_list()
            late = [m for m in mice if m.problem]
            for mouse in late:
                log.warning("%s: %s", mouse.name, mouse.problem)
            if late:
                log.warning("Please check on your mice!")

        def failed(err):
            self.mice, self.user = [], user  # not again by itself; "Check again" does
            self.fill_list()
            self.win._error("Mice", err)

        self.win.run_job("Checking the score sheets", lambda: list_mice(get_table(), self.site.adata_dir / user),
                         done, failed)

    def fill_list(self) -> None:
        self.list.delete(0, "end")
        for mouse in self.mice:
            self.list.insert("end", mouse.text)
        self.colour_list()
        self.on_select()

    def colour_list(self) -> None:
        for i, mouse in enumerate(self.mice):
            self.list.itemconfig(i, foreground=theme.status_colour(self.win.palette, "red" if mouse.problem else "black"))

    @property
    def selected(self) -> list[Mouse]:
        return [self.mice[i] for i in self.list.curselection() if i < len(self.mice)]

    def set_defaults(self) -> None:
        """Names and days that the forms begin with (MATLAB ``updateNewMouseDefaults``)."""
        today = self.win.session.clock().strftime(DATE_FORMAT)
        for var in (self.obs_date, self.death_date, self.new_vars["start_of_experiment"]):
            var.set(today)
        for key in ("date_of_birth", "pyrat_id", "weight", "registration_code"):
            self.new_vars[key].set("")
        self.comment.set("")
        self.human_var.set(False)
        self._show_new_form()
        self.new_name.set(suggest_mouse_name(self.user, self.win.session.clock().date()))

    def on_select(self) -> None:
        """Other mice were selected: an empty observation form with one weight line for each."""
        mice = self.selected
        for name, var in self.obs_vars.items():
            var.set(_DEGREES[name][0] if name in _DEGREES else False)
        for w in self._weight_rows:
            w.destroy()
        self._weight_rows, self._weight_entries = [], []
        self.weight_vars, self._score_labels = {}, {}
        if not mice:
            self._cells(0, "Select one or more mice in the list")
        elif len(mice) > MAX_WEIGHTS:
            self._cells(0, f"Select at most {MAX_WEIGHTS} mice at a time")
        else:
            self._cells(0, "", "Initial", "Last", "New", "Total score")
            for row, mouse in enumerate(mice, start=1):
                last = mouse.initial_weight if math.isnan(mouse.last_weight) else mouse.last_weight
                self._cells(row, mouse.name, *("-" if math.isnan(v) else f"{v:g}" for v in (mouse.initial_weight, last)))
                var = tk.StringVar()
                var.trace_add("write", lambda *a: self.update_score())
                entry = ttk.Entry(self.weights, textvariable=var, width=7, style="K.TEntry")
                entry.grid(row=row, column=3, padx=(0, 10), pady=1)
                score = ttk.Label(self.weights, style="K.Notice.TLabel")
                score.grid(row=row, column=4, sticky="w")
                self.weight_vars[mouse.name], self._score_labels[mouse.name] = var, score
                self._weight_rows += [entry, score]
                self._weight_entries.append(entry)
        about = ""
        if len(mice) == 1:
            m = mice[0]
            facts = (m.gender, m.genotype, m.date_of_birth and f"born {m.date_of_birth}", m.origin,
                     m.pyrat_id and f"PyRAT {m.pyrat_id}")
            about = ", ".join(f for f in facts if f) + (f"\n{m.problem}" if m.problem else "")
        elif mice:
            about = f"{len(mice)} mice selected"
        self.about.configure(text=about)
        self.death_mice.configure(text="Mice: " + ", ".join(m.name for m in mice) if mice
                                  else "Select one or more mice in the list")
        self.update_score()
        self.update_state()

    def _cells(self, row: int, *texts: str) -> None:
        for column, text in enumerate(texts):
            label = ttk.Label(self.weights, text=text, style="K.Notice.TLabel")
            label.grid(row=row, column=column, sticky="w", padx=(0, 10))
            self._weight_rows.append(label)

    # ------------------------------------------------------------------ state
    def update_state(self) -> None:
        """Enable what can be used now."""
        win = self.win
        usable = not win.busy and not win.explog_problem and win.session.user != SELECT_USER
        mice = self.selected

        def on(widget, ok):
            widget.configure(state="normal" if usable and ok else "disabled")

        on(self.open_button, len(mice) == 1 and mice[0].sheet is not None)
        on(self.reload_button, True)
        on(self.record_button, 0 < len(mice) <= MAX_WEIGHTS and all(m.sheet is not None for m in mice))
        on(self.death_button, bool(mice) and self.site.save_function("set_date_of_death"))
        human = self.human_var.get()
        on(self.human_box, self.site.save_function("create_human_subject"))
        on(self.create_button, self.site.save_function("create_human_subject" if human else "create_mouse"))
        for title, names in (("New mouse", ("create_mouse", "create_human_subject")),
                             ("Date of death", ("set_date_of_death",))):
            tab = next(t for t in self.forms.tabs() if self.forms.tab(t, "text") == title)
            self.forms.tab(tab, state="normal" if any(map(self.site.save_function, names)) else "disabled")

    # ------------------------------------------------------------------ observation
    def observations(self) -> dict[str, Any]:
        """The form with MATLAB's field names (the drop-down lists count from 1)."""
        return {name: _DEGREES[name].index(var.get()) + 1 if name in _DEGREES else int(var.get())
                for name, var in self.obs_vars.items()}

    def update_score(self) -> None:
        """Total score of each selected mouse and the measures (MATLAB ``updateScore``)."""
        lines = []
        for mouse in self.selected:
            label = self._score_labels.get(mouse.name)
            if label is None:
                continue
            try:
                weight = parse_weight(self.weight_vars[mouse.name].get(), mouse.name)
                score = mouse.score(self.observations(), weight)
            except ValueError as err:
                label.configure(text="")
                lines.append(str(err))
                continue
            label.configure(text=f"{score.total:g}")
            lines.append(f"{mouse.name}: {score.measures}" if len(self._score_labels) > 1 else score.measures)
        self.measures.configure(text="\n".join(lines))

    def on_record(self) -> None:
        """MATLAB ``RecordobservationButtonPushed``."""
        mice = self.selected
        try:
            date = parse_date(self.obs_date.get(), "Day of the observation")
            weights = {m.name: parse_weight(self.weight_vars[m.name].get(), m.name) for m in mice}
            if date > self.win.session.clock().date():
                raise ValueError("the day of the observation is in the future")
            for m in mice:
                if math.isnan(weights[m.name]):
                    raise ValueError(f"the weight of {m.name} is missing")
                if m.score(self.observations(), weights[m.name]).total > 0 and len(mice) > 1:
                    raise ValueError(f"The score of {m.name} is above 0. Record one mouse at a time.")
        except ValueError as err:
            self.win.dialogs.msgbox("Observation", str(err), "warn")
            return
        self._record(mice, self.observations(), weights, date)

    def _record(self, mice, observations: Mapping[str, Any], weights, date, *, allow_late: bool = False,
                before: RecordResult | None = None) -> None:
        def done(result: RecordResult):
            if before is not None:
                result.failed = {**before.failed, **result.failed}
            for name in result.recorded:
                log.info("Observation of %s recorded", name)
            if result.late:
                text = "\n\n".join(f"{name}: {question}" for name, question in result.late.items())
                if self.win.dialogs.questdlg("Late observation", text, ["Yes", CANCEL], CANCEL) == "Yes":
                    late = [m for m in mice if m.name in result.late]
                    self._record(late, observations, weights, date, allow_late=True, before=result)
                    return
                log.info("Not recorded: %s", ", ".join(result.late))
            if result.failed:
                self.win.dialogs.errordlg("Observation", "Not recorded:\n" + "\n".join(
                    f"{name}: {why}" for name, why in result.failed.items()))
            self.reload()

        self.win.run_job("Recording", lambda: record_observations(
            mice, observations, weights, date, allow_late=allow_late, today=self.win.session.clock().date()), done)

    def on_open_sheet(self) -> None:
        """MATLAB ``OpenScoreSheetButtonPushed``."""
        mice = self.selected
        if len(mice) == 1 and mice[0].sheet is not None:
            self.win._guard(lambda: open_file(mice[0].sheet), "Open score sheet")

    # ------------------------------------------------------------------ what saves in the ExpLog
    def check_and_save(self, title: str, name: str, form: Mapping[str, Any], done: Callable[[], None]) -> None:
        """Call the save function ``name`` as a check, ask, and save on "Save".

        ``done()`` runs after everything was saved. Errors are shown; nothing is called saved
        unless the function says so.
        """
        save, dialogs = self.site.save_function(name), self.win.dialogs

        def bullets(lines):
            return "\n".join(f"- {line}" for line in lines)

        def checked(report: SaveReport):
            self.win.status_var.set("")
            if report.errors or not report.changes:
                dialogs.errordlg(title, "Nothing was saved.\n" + bullets(
                    [*report.errors, *report.warnings] or ["There is nothing to change."]))
                return
            text = "This will be saved:\n" + bullets(report.changes)
            if report.warnings:
                text += "\n\nPlease note:\n" + bullets(report.warnings)
            if dialogs.questdlg(title, text, [SAVE, CANCEL], CANCEL) == SAVE:
                self.win.run_job(title, lambda: save(form, dry_run=False), saved)

        def saved(report: SaveReport):
            self.win.status_var.set("")
            for line in (*report.warnings, *(report.changes if report.saved else ())):
                log.info(line)
            if report.errors or not report.saved:
                dialogs.errordlg(title, "Not everything was saved.\n" + bullets(report.errors))
                self.reload()
                return
            done()

        self.win.run_job(f"{title}: check", lambda: save(form, dry_run=True), checked)

    def _show_new_form(self) -> None:
        human = self.human_var.get()
        for kind, widgets in self._inputs.items():
            for w in widgets:
                if (kind == "human") == human:
                    w.grid()
                else:
                    w.grid_remove()

    def on_human(self) -> None:
        """Mouse or human subject: other fields, and the next free name of a subject."""
        self._show_new_form()
        self.update_state()
        user, suggest = self.win.session.user, self.site.save_function("suggest_human_subject")
        if not self.human_var.get():
            self.new_name.set(suggest_mouse_name(user, self.win.session.clock().date()))
            return
        self.new_name.set("")
        if suggest is not None:
            def done(name):
                self.win.status_var.set("")
                self.new_name.set(name)

            self.win.run_job("Looking for the next number", lambda: suggest(user), done)

    def new_mouse_form(self) -> dict[str, Any]:
        """What was entered: text, days as ``datetime.date``, the weight in grams or None."""
        user, name = self.win.session.user, self.new_name.get().strip()
        if self.human_var.get():
            return {"user": user, "name": name, "comment": self.comment.get().strip()}
        form: dict[str, Any] = {k: v.get().strip() for k, v in self.new_vars.items()}
        form["date_of_birth"] = parse_date(form["date_of_birth"], "Date of birth")
        form["start_of_experiment"] = parse_date(form["start_of_experiment"], "Start of experiment")
        weight = parse_weight(form["weight"], "Weight")
        form["weight"] = None if math.isnan(weight) else weight
        return {"user": user, "name": name, **form}

    def on_create(self) -> None:
        """MATLAB ``CreatemouseButtonPushed``."""
        try:
            form = self.new_mouse_form()
        except ValueError as err:
            self.win.dialogs.msgbox("New mouse", str(err), "warn")
            return

        def done():
            self.set_defaults()
            self.reload()

        human = self.human_var.get()
        self.check_and_save("New human subject" if human else "New mouse",
                            "create_human_subject" if human else "create_mouse", form, done)

    def on_death(self) -> None:
        """MATLAB ``EuthanizemouseButtonPushed``."""
        try:
            date = parse_date(self.death_date.get(), "Date of death")
        except ValueError as err:
            self.win.dialogs.msgbox("Date of death", str(err), "warn")
            return
        form = {"user": self.win.session.user, "mice": [m.name for m in self.selected], "date": date}
        self.check_and_save("Date of death", "set_date_of_death", form, self.reload)
