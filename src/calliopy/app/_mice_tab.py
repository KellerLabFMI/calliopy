"""The Mice tab of the calliopy window: observations, new mouse, date of death.

The logic is in :mod:`calliopy.app._mice`. What saves in the ExpLog are the functions of
``Site.saves``: each is called as a check first, its answer is shown in a question, and only
"Save" calls it again to save. A form whose function is missing is grayed out.
"""

from __future__ import annotations

import datetime
import logging
import math
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from PySide6.QtWidgets import (
    QCheckBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .. import _qt as qt
from ..explog._client import is_client
from ..labstyle import SIZE, Panel
from ._mice import (
    Mouse,
    RecordResult,
    list_mice,
    open_file,
    record_observations,
    suggest_mouse_name,
)
from ._session import CANCEL, SELECT_USER

if TYPE_CHECKING:
    from ._window import CalliopyWindow

log = logging.getLogger("calliopy.app")

DATE_FORMAT = "%d.%m.%Y"
DAY = "day"  # a field for a day, in the list of the fields of a new mouse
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


class MiceTab(QWidget):
    """List of the user's living mice and the forms beside it, in the window ``win``."""

    def __init__(self, win: CalliopyWindow):
        super().__init__()
        self.win = win
        self.site = win.session.site
        self.mice: list[Mouse] = []
        self.user = ""  # user whose mice are in the list
        self.weights: dict[str, qt.Line] = {}  # field for the new weight of each selected mouse
        self.scores: dict[str, QLabel] = {}  # and its total score
        self.codes: dict[str, str] = {}  # registration code of each entry of its list
        self._inputs: dict[str, list[QWidget]] = {"mouse": [], "human": []}
        gap = SIZE["gap"]
        left = Panel("Mice")
        left.body.addWidget(qt.label("Mouse - days in experiment - days since observation"))
        self.list = qt.TextList(several=True)
        self.list.changed.connect(self.on_select)
        self.list.itemDoubleClicked.connect(lambda *_: self.on_open_sheet())
        self.about = qt.label(wrap=True)
        self.open_button = qt.button("Open score sheet", self.on_open_sheet)
        self.reload_button = qt.button("Check again", self.reload)
        left.body.addWidget(self.list, 1)
        left.body.addWidget(self.about)
        left.body.addLayout(qt.row(self.open_button, self.reload_button))

        self.forms = QTabWidget()
        self._build_observation(self._form("Observation"))
        self._build_new_mouse(self._form("New mouse"))
        self._build_death(self._form("Date of death"))
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, gap, 0, 0)
        layout.setSpacing(gap)
        layout.addWidget(left, 2)
        layout.addWidget(self.forms, 3)

    # ------------------------------------------------------------------ layout
    def _form(self, title: str) -> QVBoxLayout:
        page = QWidget()
        body = QVBoxLayout(page)
        body.setContentsMargins(*[SIZE["padding"]] * 4)
        body.setSpacing(SIZE["gap"])
        self.forms.addTab(page, title)
        return body

    def _build_observation(self, form: QVBoxLayout) -> None:
        self.obs: dict[str, QCheckBox | qt.Choice] = {}
        grid = QGridLayout()
        grid.setHorizontalSpacing(3 * SIZE["gap"])
        column = QVBoxLayout()
        for name, text, section in _CHECKS:
            if section:
                column = QVBoxLayout()
                column.setSpacing(SIZE["gap"])
                column.addWidget(qt.label(section))
                grid.addLayout(column, 0, grid.columnCount() if grid.count() else 0)
            if name in _DEGREES:
                box = self.obs[name] = qt.Choice(_DEGREES[name])
                box.picked.connect(lambda _: self.update_score())
                column.addLayout(qt.field(text, box))
            else:
                box = self.obs[name] = QCheckBox(text)
                box.toggled.connect(lambda _: self.update_score())
                column.addWidget(box)
        for i in range(grid.columnCount()):
            grid.itemAtPosition(0, i).layout().addStretch(1)
        grid.setColumnStretch(grid.columnCount(), 1)
        form.addLayout(grid)
        self.weight_grid = QGridLayout()
        self.weight_grid.setHorizontalSpacing(2 * SIZE["gap"])
        self.weight_grid.setVerticalSpacing(2)
        form.addWidget(qt.label("Weight (g)"))
        form.addLayout(qt.row(self.weight_grid))
        form.addWidget(qt.label("Measures"))
        self.measures = qt.label("", "", wrap=True)
        form.addWidget(self.measures)
        self.obs_date = qt.DateLine()
        self.obs_date.setFixedWidth(120)
        form.addLayout(qt.row(qt.field("Day of the observation", self.obs_date)))
        self.record_button = qt.button("Record observation", self.on_record, "primary")
        form.addLayout(qt.row(self.record_button))
        form.addStretch(1)

    def _build_new_mouse(self, form: QVBoxLayout) -> None:
        menus = self.site.menus
        self.human_box = QCheckBox("Human subject")
        self.human_box.clicked.connect(lambda: self.on_human())
        form.addWidget(self.human_box)
        grid = QGridLayout()
        grid.setSpacing(SIZE["gap"])
        for column in range(2):
            grid.setColumnStretch(column, 1)
        form.addLayout(grid)

        def add(place: int, text: str, widget: QWidget, kind: str = "") -> QWidget:
            part = QWidget()
            part.setLayout(qt.field(text, widget))
            part.layout().setContentsMargins(0, 0, 0, 0)
            grid.addWidget(part, *divmod(place, 2))
            if kind:
                self._inputs[kind].append(part)
            return widget

        self.new_name = add(0, "Name", qt.Line())
        self.new: dict[str, qt.Line | qt.Choice] = {}
        self.names: dict[str, str] = {}  # of these fields, as the form shows them
        for i, (key, text, values, free) in enumerate((
                ("genotype", "Genotype", menus.get("genotype", ()), True),
                ("gender", "Gender", ("F", "M"), False),
                ("date_of_birth", "Date of birth", DAY, True),
                ("origin", "Origin", menus.get("origin", ()), True),
                ("pyrat_id", "PyRAT ID", None, True),
                ("licence", "Licence", menus.get("licence", ()), False),
                ("weight", "Weight (g)", None, True),
                ("start_of_experiment", "Start of experiment", DAY, True),
                ("registration_code", "Registration code", (), True)), start=1):
            box = qt.DateLine() if values is DAY else qt.Line() if values is None else qt.Choice(values, free=free or not values)
            self.new[key], self.names[key] = add(i, text, box, "mouse"), text
        code = self.new["registration_code"]
        code.setSizeAdjustPolicy(qt.Choice.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)  # long titles
        code.picked.connect(lambda text: code.set_text(self._only_code(text)))
        self.comment = add(1, "Comment", qt.Line(), "human")
        self.create_button = qt.button("Create", self.on_create, "primary")
        form.addLayout(qt.row(self.create_button))
        form.addStretch(1)
        self._show_new_form()

    def _build_death(self, form: QVBoxLayout) -> None:
        self.death_mice = qt.label("", "", wrap=True)
        self.death_date = qt.DateLine()
        self.death_date.setFixedWidth(120)
        self.death_button = qt.button("Set date of death", self.on_death, "primary")
        form.addWidget(self.death_mice)
        form.addLayout(qt.row(qt.field("Date of death", self.death_date)))
        form.addLayout(qt.row(self.death_button))
        form.addStretch(1)

    # ------------------------------------------------------------------ list
    def show_user(self) -> None:
        """Read the mice when the tab is in front and shows those of another user."""
        s = self.win.session
        if self.win.busy or self.win.tabs.currentWidget() is not self or s.user in (self.user, SELECT_USER):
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

        def done(result):
            mice, codes = result
            self.win.status.setText("")
            self.codes = {f"{code}  {title}".strip(): code for code, title in codes.items()}
            self.new["registration_code"].set_items(self.codes)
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

        self.win.run_job("Checking the score sheets",
                         lambda: (list_mice(get_table(), self.site.mouse_dir / user), self._read_codes(user)), done, failed, note=False)

    def _read_codes(self, user: str) -> dict[str, str]:
        """Registration codes to choose from, with their titles. A code can be typed as well, so a failure is only logged."""
        read = self.site.save_function("registration_codes")
        try:
            return dict(read(user)) if read else {}
        except Exception as err:  # noqa: BLE001 - whatever the installation raises
            log.warning("No list of registration codes: %s", err)
            return {}

    def _only_code(self, text: str) -> str:
        """The code without the title that the list shows behind it."""
        return self.codes.get(text.strip(), text.strip())

    def fill_list(self) -> None:
        self.list.fill([m.text for m in self.mice], [("problem", "error") if m.problem else ("", "") for m in self.mice])
        self.list.choose([])
        self.on_select()

    @property
    def selected(self) -> list[Mouse]:
        return [self.mice[i] for i in self.list.chosen() if i < len(self.mice)]

    def set_defaults(self) -> None:
        """Names and days that the forms begin with (MATLAB ``updateNewMouseDefaults``)."""
        today = self.win.session.clock().strftime(DATE_FORMAT)
        for line in (self.obs_date, self.death_date, self.new["start_of_experiment"]):
            line.set_text(today)
        for key in ("date_of_birth", "pyrat_id", "weight", "registration_code"):
            self.new[key].set_text("")
        self.comment.set_text("")
        self.human_box.setChecked(False)
        self._show_new_form()
        self.new_name.set_text(suggest_mouse_name(self.user, self.win.session.clock().date()))

    def on_select(self) -> None:
        """Other mice were selected: an empty observation form with one weight line for each."""
        mice = self.selected
        for name, box in self.obs.items():
            if name in _DEGREES:
                box.set_text(_DEGREES[name][0])
            else:
                box.setChecked(False)
        while (item := self.weight_grid.takeAt(0)) is not None:
            item.widget().hide()
            item.widget().deleteLater()
        self.weights, self.scores = {}, {}
        if not mice:
            self._cells(0, "Select one or more mice in the list")
        elif len(mice) > MAX_WEIGHTS:
            self._cells(0, f"Select at most {MAX_WEIGHTS} mice at a time")
        else:
            self._cells(0, "Mouse", "Initial", "Last", "New", "Total score")
            for row, mouse in enumerate(mice, start=1):
                last = mouse.initial_weight if math.isnan(mouse.last_weight) else mouse.last_weight
                self._cells(row, mouse.name, *("-" if math.isnan(v) else f"{v:g}" for v in (mouse.initial_weight, last)))
                entry, score = qt.Line(), qt.label("", "numbers")
                entry.setFixedWidth(80)
                entry.textChanged.connect(lambda _: self.update_score())
                self.weight_grid.addWidget(entry, row, 3)
                self.weight_grid.addWidget(score, row, 4)
                self.weights[mouse.name], self.scores[mouse.name] = entry, score
        about = ""
        if len(mice) == 1:
            m = mice[0]
            facts = (m.gender, m.genotype, m.date_of_birth and f"born {m.date_of_birth}", m.origin,
                     m.pyrat_id and f"PyRAT {m.pyrat_id}")
            about = ", ".join(f for f in facts if f) + (f"\n{m.problem}" if m.problem else "")
        elif mice:
            about = f"{len(mice)} mice selected"
        self.about.setText(about)
        self.death_mice.setText("Mice: " + ", ".join(m.name for m in mice) if mice
                                  else "Select one or more mice in the list")
        self.update_score()
        self.update_state()

    def _cells(self, row: int, *texts: str) -> None:
        for column, text in enumerate(texts):
            self.weight_grid.addWidget(qt.label(text, "numbers" if row and column else "secondary" if not row else ""), row, column)

    # ------------------------------------------------------------------ state
    def update_state(self) -> None:
        """Enable what can be used now."""
        win = self.win
        usable = not win.busy and not win.explog_problem and win.session.user != SELECT_USER
        mice = self.selected

        def on(widget, ok):
            widget.setEnabled(bool(usable and ok))

        on(self.open_button, len(mice) == 1 and mice[0].sheet is not None)
        on(self.reload_button, True)
        on(self.record_button, 0 < len(mice) <= MAX_WEIGHTS and all(m.sheet is not None for m in mice))
        on(self.death_button, bool(mice) and self.site.save_function("set_date_of_death"))
        human = self.human_box.isChecked()
        on(self.human_box, self.site.save_function("create_human_subject"))
        on(self.create_button, self.site.save_function("create_human_subject" if human else "create_mouse"))
        for title, names in (("New mouse", ("create_mouse", "create_human_subject")),
                             ("Date of death", ("set_date_of_death",))):
            i = next(i for i in range(self.forms.count()) if self.forms.tabText(i) == title)
            missing = not any(map(self.site.save_function, names))
            self.forms.setTabEnabled(i, not missing)
            self.forms.setTabToolTip(i, f"This installation supplies no function {' or '.join(names)}" if missing else "")

    # ------------------------------------------------------------------ observation
    def observations(self) -> dict[str, Any]:
        """The form with MATLAB's field names (the drop-down lists count from 1)."""
        return {name: box.currentIndex() + 1 if name in _DEGREES else int(box.isChecked())
                for name, box in self.obs.items()}

    def update_score(self) -> None:
        """Total score of each selected mouse and the measures (MATLAB ``updateScore``)."""
        lines = []
        for mouse in self.selected:
            label = self.scores.get(mouse.name)
            if label is None:
                continue
            try:
                weight = parse_weight(self.weights[mouse.name].text(), mouse.name)
                score = mouse.score(self.observations(), weight)
            except ValueError as err:
                label.setText("")
                lines.append(str(err))
                continue
            label.setText(f"{score.total:g}")
            lines.append(f"{mouse.name}: {score.measures}" if len(self.scores) > 1 else score.measures)
        self.measures.setText("\n".join(lines))

    def on_record(self) -> None:
        """MATLAB ``RecordobservationButtonPushed``."""
        mice = self.selected
        try:
            date = parse_date(self.obs_date.text(), "Day of the observation")
            weights = {m.name: parse_weight(self.weights[m.name].text(), m.name) for m in mice}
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
                self.win.problems.add("Observation not recorded:\n" + "\n".join(
                    f"{name}: {why}" for name, why in result.failed.items()))
            self.reload()

        self.win.run_job("Recording", lambda: record_observations(
            mice, observations, weights, date, allow_late=allow_late, today=self.win.session.clock().date()), done,
                         details=[f"{m.name}: {weights[m.name]:g} g" for m in mice])

    def on_open_sheet(self) -> None:
        """MATLAB ``OpenScoreSheetButtonPushed``."""
        mice = self.selected
        if len(mice) == 1 and mice[0].sheet is not None:
            self.win._guard(lambda: open_file(mice[0].sheet), "Open score sheet")

    # ------------------------------------------------------------------ what saves in the ExpLog
    def check_and_save(self, title: str, name: str, form: Mapping[str, Any], done: Callable[[], None], **question) -> None:
        self.win.check_and_save(title, name, form, done, self.reload, **question)

    def _show_new_form(self) -> None:
        human = self.human_box.isChecked()
        for kind, widgets in self._inputs.items():
            for w in widgets:
                w.setVisible((kind == "human") == human)

    def on_human(self) -> None:
        """Mouse or human subject: other fields, and the next free name of a subject."""
        self._show_new_form()
        self.update_state()
        user, suggest = self.win.session.user, self.site.save_function("suggest_human_subject")
        if not self.human_box.isChecked():
            self.new_name.set_text(suggest_mouse_name(user, self.win.session.clock().date()))
            return
        self.new_name.set_text("")
        if suggest is not None:
            def done(name):
                self.win.status.setText("")
                self.new_name.set_text(name)

            self.win.run_job("Looking for the next number", lambda: suggest(user), done, note=False)

    def new_mouse_form(self) -> dict[str, Any]:
        """What was entered: text, days as ``datetime.date``, the weight in grams or None."""
        user, name = self.win.session.user, self.new_name.text().strip()
        if self.human_box.isChecked():
            return {"user": user, "name": name, "comment": self.comment.text().strip()}
        form: dict[str, Any] = {k: box.text().strip() for k, box in self.new.items()}
        form["registration_code"] = self._only_code(form["registration_code"])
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

        def shown(value):
            if isinstance(value, datetime.date):
                return value.strftime(DATE_FORMAT)
            return "-" if value in (None, "") else str(value)

        human = self.human_box.isChecked()
        fields = {"name": "Name", "comment": "Comment"} if human else {"name": "Name", **self.names}
        self.check_and_save("New human subject" if human else "New mouse",
                            "create_human_subject" if human else "create_mouse", form, done,
                            entered=[(text, shown(form[key])) for key, text in fields.items()],
                            yes="Create subject" if human else "Create mouse")

    def on_death(self) -> None:
        """MATLAB ``EuthanizemouseButtonPushed``."""
        try:
            date = parse_date(self.death_date.text(), "Date of death")
        except ValueError as err:
            self.win.dialogs.msgbox("Date of death", str(err), "warn")
            return
        form = {"user": self.win.session.user, "mice": [m.name for m in self.selected], "date": date}
        self.check_and_save("Date of death", "set_date_of_death", form, self.reload)
