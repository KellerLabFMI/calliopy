"""The Project tab of the calliopy window: the user's projects, new ones and changes of them.

Port of the Project tab of calliope ``kalliope.mlapp`` (``updateProjectList``, ``updateProjectPanel``,
``NewProjectButtonPushed``, ``SaveProjectButtonPushed``). What saves are the functions ``create_project``
and ``update_project`` of ``Site.saves``, with the form ``projectid``, ``name``, ``pis``, ``description``,
``startdate`` (``datetime.date`` or None), ``status``. The panel "Exp group codes" lists the codes of the project;
``define_exp_group_code`` and ``reword_exp_group_code`` save them (:data:`calliopy.app.DATA_FUNCTIONS`).

Differences from MATLAB
-----------------------
- An existing project keeps its ID; MATLAB takes an ID that is typed over it as another project.
- The status is saved too (MATLAB shows the field and does not save it).
- The exp group codes of a project are listed and defined here (MATLAB has only the number).
- The settings of a new project are up to the installation; MATLAB copies a template file.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QWidget

from .. import _qt as qt
from ..labstyle import SIZE, Panel
from ._code_dialogs import CODE_TIP, CodeTable, edit_text
from ._mice_tab import DATE_FORMAT, parse_date
from ._session import SELECT_USER, ExpGroupCode, exp_group_codes, text_of

if TYPE_CHECKING:
    from ._window import CalliopyWindow

__all__ = ["LINE", "TEMPLATE", "ProjectTab"]

LINE = " --- "
"""Between the lines of a description in the ExpLog, as MATLAB writes it."""

TEMPLATE = "Description: \n\nHypothesis: \n\nRecording: \n\nStimulation: \n\nParadigm: "
_FIELDS = (("projectid", "Project ID"), ("name", "Name"), ("pis", "Experimenters"),
           ("status", "Status"), ("startdate", "Start date"))


class ProjectTab(QWidget):
    """List of the user's projects and the form beside it, in the window ``win``."""

    def __init__(self, win: CalliopyWindow):
        super().__init__()
        self.win, self.site = win, win.session.site
        self.projects: list[dict[str, str]] = []
        self.user = ""  # user whose projects are in the list
        self.new = False  # the form is for a new project
        gap = SIZE["gap"]
        left = Panel("Projects")
        self.list = qt.TextList()
        self.list.changed.connect(self.on_select)
        left.body.addWidget(self.list, 1)
        self.new_button = qt.button("New project", self.on_new)
        left.body.addLayout(qt.row(self.new_button))

        form = Panel("Project")
        self.entries = {key: qt.Line() for key, _ in _FIELDS}
        grid = QGridLayout()
        grid.setSpacing(gap)
        for key, text in _FIELDS:
            place = {"projectid": (0, 0, 1, 1), "name": (0, 1, 1, 2), "pis": (1, 0, 1, 3), "status": (2, 0, 1, 1),
                     "startdate": (2, 1, 1, 1)}[key]
            grid.addLayout(qt.field(text, self.entries[key]), *place)
        for column in range(3):
            grid.setColumnStretch(column, 1)
        form.body.addLayout(grid)
        self.description = qt.text_area()
        form.body.addWidget(qt.label("Description"))
        form.body.addWidget(self.description, 1)
        self.save_button = qt.button("Save", self.on_save, "primary")
        form.body.addLayout(qt.row(self.save_button))

        codes = Panel("Exp group codes")
        codes.body.addWidget(qt.label(CODE_TIP, wrap=True))
        self.codes = CodeTable()
        self.codes.itemSelectionChanged.connect(self.update_state)
        codes.body.addWidget(self.codes, 1)
        self.new_code_button = qt.button("New code", lambda: self.on_code(""))
        self.edit_code_button = qt.button("", lambda: self.on_code(self.codes.chosen.code))
        codes.body.addLayout(qt.row(self.new_code_button, self.edit_code_button))
        self.codes_of = ""  # project whose codes were read
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(gap)
        layout.addWidget(left, 1)
        layout.addWidget(form, 2)
        layout.addWidget(codes, 2)

    # ------------------------------------------------------------------ list
    def show_user(self) -> None:
        """Read the projects when the tab is in front and shows those of another user."""
        s = self.win.session
        if self.win.busy or self.win.tabs.currentWidget() is not self or s.user == SELECT_USER:
            return
        if s.user != self.user:
            self.reload()
        else:
            self.show_codes()

    def reload(self, select: str = "") -> None:
        """Read the user's projects and show ``select``, or the one of the Data tab."""
        from ..explog import get_exp_log_projects

        session, user = self.win.session, self.win.session.user
        if user == SELECT_USER:
            return
        self.user = user  # also after an error: not again by itself
        table = self.win._guard(lambda: session._query(get_exp_log_projects).exp_log_projects, "Projects")
        columns = [key for key, _ in _FIELDS] + ["description"]
        rows = [] if table is None else [dict(zip(columns, map(text_of, values))) for values in zip(*(table[c] for c in columns))]
        self.projects = [r for r in rows if user in r["pis"]]
        ids = [r["projectid"] for r in self.projects]
        self.list.fill(ids)
        wanted = next((n for n in (select, session.project) if n in ids), ids[0] if ids else "")
        self.list.choose([ids.index(wanted)] if wanted else [])
        self.on_select()

    def fill(self, project: dict[str, str]) -> None:
        for key, entry in self.entries.items():
            entry.set_text(project.get(key, ""))
        self.description.setPlainText(project.get("description", "").replace(LINE, "\n"))
        self.update_state()

    def on_select(self) -> None:
        """MATLAB ``ProjectsListBoxValueChanged``."""
        self.new = False
        chosen = self.list.chosen()
        self.fill(self.projects[chosen[0]] if chosen else {})
        self.show_codes()

    def on_new(self) -> None:
        """MATLAB ``NewProjectButtonPushed``."""
        self.new = True
        self.list.choose([])
        self.fill({"pis": self.user, "status": "In progress", "description": TEMPLATE,
                   "startdate": self.win.session.clock().strftime(DATE_FORMAT)})
        self.show_codes()
        self.entries["projectid"].setFocus()

    # ------------------------------------------------------------------ exp group codes
    @property
    def project(self) -> str:
        """The chosen project."""
        chosen = self.list.chosen()
        return self.projects[chosen[0]]["projectid"] if chosen else ""

    def show_codes(self, code: str | None = None) -> None:
        """Read the codes of the chosen project if another one is shown, or again to select ``code``."""
        project = self.project
        if self.win.busy or (project == self.codes_of and code is None):
            return
        self.codes_of = project  # also after an error: not again by itself
        self.codes.fill(project, [])
        if not project:
            self.update_state()
            return

        def done(codes: list[ExpGroupCode]):
            self.win.status.setText("")
            if project == self.project:
                self.codes.fill(project, codes)
                self.codes.choose(code or "")
                self.update_state()
            else:  # another one was chosen meanwhile
                self.show_codes()

        self.win.run_job("Read the exp group codes", lambda: exp_group_codes(self.site, project), done, note=False)

    def on_code(self, code: str) -> None:
        """Define a new code (``code`` empty) or one that is in use, or change what it stands for."""
        self.win.define_code(self.project, self.codes.codes, code, self.show_codes)

    # ------------------------------------------------------------------ save
    def update_state(self) -> None:
        """Enable what can be used now."""
        win = self.win
        usable = not win.busy and not win.explog_problem and win.session.user != SELECT_USER
        create, update = (bool(self.site.save_function(f)) for f in ("create_project", "update_project"))
        ok = usable and (create if self.new else update and bool(self.list.chosen()))
        for key, entry in self.entries.items():
            entry.setEnabled(ok and (self.new or key != "projectid"))
        self.description.setEnabled(ok)
        self.save_button.setEnabled(ok)
        self.new_button.setEnabled(usable and create)
        code = self.codes.chosen
        define, reword = (bool(self.site.save_function(f)) for f in ("define_exp_group_code", "reword_exp_group_code"))
        self.new_code_button.setEnabled(usable and define and bool(self.project) and self.project == self.codes_of)
        self.edit_code_button.setText(edit_text(code))
        self.edit_code_button.setEnabled(usable and code is not None and (reword if code.defined else define))

    def form(self) -> dict[str, Any]:
        """What was entered. ValueError if something that is needed is missing."""
        form: dict[str, Any] = {key: entry.text().strip() for key, entry in self.entries.items()}
        lines = [line.rstrip() for line in self.description.toPlainText().strip().split("\n")]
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
