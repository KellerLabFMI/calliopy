"""The list of the fields of a project, the question for a new one, and the window in which their values are filled in."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHeaderView,
    QStackedWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QWidget,
)

from .. import _qt as qt
from ..labstyle import SIZE
from ._code_dialogs import EVERY_MOUSE, _buttons, _day, _dialog, _Item
from ._fields import (
    KINDS,
    SUGGESTIONS,
    ExperimentField,
    ProjectFields,
    best_suggestion,
    name_problem,
    parse_value,
    show_value,
    suggest,
)
from ._session import code_number

if TYPE_CHECKING:
    from ._fields import Values

__all__ = ["FIELD_TIP", "FieldTable", "ask_field", "fill_fields"]

FIELD_TIP = "What else should be known about each experiment, such as the time point or the drug. New merged datasets get all fields."
EVERY_CODE, NO_CODE = "All codes", "No code"
_ROLE = Qt.ItemDataRole.UserRole


class FieldTable(QTreeWidget):
    """The fields of a project: what each means, its type, and how many experiments have a value."""

    def __init__(self):
        super().__init__()
        self.setRootIsDecorated(False)
        qt.quiet_selection(self)
        self.setHeaderLabels(["Name", "Meaning", "Type", "Filled in"])
        header = self.header()
        header.setStretchLastSection(False)
        for column in range(4):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch if column == 1 else QHeaderView.ResizeMode.ResizeToContents)
        self.fields: list[ExperimentField] = []

    def fill(self, fields: Sequence[ExperimentField]) -> None:
        self.clear()
        self.fields = list(fields)
        for f in fields:
            item = QTreeWidgetItem([f.name, " ".join(f.meaning.split()), KINDS.get(f.kind, f.kind), str(f.experiments)])
            item.setToolTip(1, f.meaning)
            item.setToolTip(2, ", ".join(f.choices))
            item.setTextAlignment(3, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.addTopLevelItem(item)

    @property
    def chosen(self) -> ExperimentField | None:
        rows = [self.indexOfTopLevelItem(item) for item in self.selectedItems()]
        return self.fields[rows[0]] if rows else None

    def choose(self, name: str) -> None:
        """Select the field ``name``, or nothing if there is none."""
        self.clearSelection()
        for i, f in enumerate(self.fields):
            if f.name == name:
                self.setCurrentItem(self.topLevelItem(i))


def ask_field(parent: QWidget, project: str, fields: Sequence[ExperimentField], old: ExperimentField | None = None) -> dict[str, Any] | None:
    """The form ``projectid``, ``name``, ``meaning``, ``type``, ``choices`` of a new field, or of ``old``, which keeps its name
    and type. None if it was closed."""
    top, layout = _dialog(parent, "Change field" if old else "New field",
                          f"The field {old.name} of {project}. Its name and type stay, because merged datasets have them already." if old
                          else f"A new field for the experiments of {project}. Its name is what analysis code will read.")
    name, kind, meaning = qt.Line(), qt.Choice(list(KINDS.values())), qt.text_area()
    choices, problem = qt.text_area(), qt.label("", wrap=True)
    name.setPlaceholderText("for example timepoint or drug")
    meaning.setPlaceholderText("In your own words: what does it say about an experiment, and in which unit?")
    choices.setPlaceholderText("One in each line")
    if old:
        name.set_text(old.name)
        kind.set_text(KINDS.get(old.kind, old.kind))
        meaning.setPlainText(old.meaning)
        choices.setPlainText("\n".join(old.choices))
    name.setEnabled(old is None)
    kind.setEnabled(old is None)
    layout.addLayout(qt.row(qt.field("Name", name), qt.field("Type", kind), stretch=False))
    layout.addLayout(qt.field("Meaning", meaning))
    box = QWidget()
    inside = qt.field("What can be chosen", choices)
    inside.setContentsMargins(0, 0, 0, 0)
    box.setLayout(inside)
    layout.addWidget(box)
    layout.addWidget(problem)
    ok = qt.button("Continue", top.accept, "primary")
    _buttons(layout, qt.button("Cancel", top.reject, "quiet"), ok)

    def form() -> dict[str, Any]:
        of = old.kind if old else next(k for k, text in KINDS.items() if text == kind.text())
        lines = [" ".join(line.split()) for line in choices.toPlainText().splitlines()] if of == "list" else []
        return {"projectid": project, "name": name.text().strip(), "meaning": meaning.toPlainText().strip(), "type": of,
                "choices": list(dict.fromkeys(filter(None, lines)))}

    def update():
        now = form()
        box.setVisible(now["type"] == "list")
        problem.setText("" if old or not now["name"] else name_problem(now["name"], (f.name for f in fields)))
        whole = now["name"] and now["meaning"] and (now["type"] != "list" or now["choices"])
        same = old and (now["meaning"], tuple(now["choices"])) == (old.meaning.strip(), old.choices)
        ok.setEnabled(bool(whole) and not problem.text() and not same)

    for signal in (name.textChanged, kind.currentTextChanged, meaning.textChanged, choices.textChanged):
        signal.connect(lambda *_: update())
    update()
    top.resize(560, 420)
    return form() if top.exec() == QDialog.DialogCode.Accepted else None


def _key(value: Any) -> tuple:
    """Numbers before texts, and at the end what is empty."""
    return (2, 0, "") if value is None else (0, value, "") if isinstance(value, (int, float)) else (1, 0, value.lower())


def fill_fields(parent: QWidget, project: str, found: ProjectFields, unsaved: Mapping[int, Mapping[str, Any]] | None = None) -> tuple[Values, bool]:
    """Fill in the values: ``({ExpID: {name: value, or None to clear it}}, save)`` with only what differs from ``found``.

    ``unsaved`` are such changes from before. They come back also when the window was closed without saving, so that
    nothing that was entered is lost.
    """
    top, layout = _dialog(parent, f"Fields of the experiments of {project}",
                          "Select experiments, with Ctrl or Shift for several, then set the value of a field for all of them.")
    fixed = ["ExpID", "Mouse", "SiteID", "Date", "Code", "Comment"]
    names = [f.name for f in found.fields]
    kinds = {f.name: f for f in found.fields}
    changes: Values = {e: dict(v) for e, v in (unsaved or {}).items()}

    mice = qt.Choice([EVERY_MOUSE, *sorted({e.mouse for e in found.experiments})])
    code_names = sorted({e.code for e in found.experiments})
    codes = qt.Choice([EVERY_CODE, *(c or NO_CODE for c in code_names)])
    table = QTreeWidget()
    table.setRootIsDecorated(False)
    table.setUniformRowHeights(True)
    table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    qt.quiet_selection(table)
    table.setHeaderLabels([*fixed, *names])
    for column, name in enumerate(names, len(fixed)):
        table.headerItem().setToolTip(column, kinds[name].meaning)

    def value_of(exp_id: int, name: str) -> Any:
        saved = found.values.get(exp_id, {}).get(name)
        return changes.get(exp_id, {}).get(name, saved)

    def show(exp_id: int, name: str) -> None:
        column, value = len(fixed) + names.index(name), value_of(exp_id, name)
        star = " *" if name in changes.get(exp_id, {}) else ""
        items[exp_id].setText(column, (show_value(value) or ("empty" if star else "")) + star)
        items[exp_id].setToolTip(column, show_value(value))
        items[exp_id].setData(column, _ROLE, _key(value))

    items: dict[int, _Item] = {}
    for e in found.experiments:
        item = items[e.exp_id] = _Item([str(v) for v in e[:6]])
        n = code_number(e.code)
        code = (0, int(n), "") if n.isdecimal() else (1, 0, n)
        for column, key in enumerate((e.exp_id, e.mouse, e.site_id, _day(e.date), code, e.comment.lower())):
            item.setData(column, _ROLE, key)
        item.setToolTip(5, e.comment)
        for name in names:
            show(e.exp_id, name)
    table.addTopLevelItems(list(items.values()))
    table.setSortingEnabled(True)
    table.sortByColumn(0, Qt.SortOrder.AscendingOrder)
    table.header().setStretchLastSection(False)
    for column in range(table.columnCount()):
        table.resizeColumnToContents(column)
        table.setColumnWidth(column, min(table.columnWidth(column), 240))

    pick, typed, one_of, how = qt.Choice(names), qt.Line(), qt.Choice(), qt.Choice(SUGGESTIONS)
    entry = QStackedWidget()
    entry.addWidget(typed)
    entry.addWidget(one_of)
    entry.setFixedHeight(max(typed.sizeHint().height(), one_of.sizeHint().height()))
    count, problem = qt.label(""), qt.label("", wrap=True)

    def chosen() -> list[int]:
        return [e for e, item in items.items() if item.isSelected() and not item.isHidden()]

    def change(new: Mapping[int, Any]) -> None:
        """Take over values of the chosen field."""
        name = pick.text()
        table.setSortingEnabled(False)
        for exp_id, value in new.items():
            of = changes.setdefault(exp_id, {})
            of.pop(name, None)
            if value != found.values.get(exp_id, {}).get(name):
                of[name] = value
            if not of:
                del changes[exp_id]
            show(exp_id, name)
        table.setSortingEnabled(True)
        update()

    def on_set() -> None:
        problem.setText("")
        try:
            value = parse_value(kinds[pick.text()], one_of.text() if kinds[pick.text()].kind == "list" else typed.text())
        except ValueError as err:
            problem.setText(f"{err}.")
            return
        if value is None:
            problem.setText("Enter a value first. Clear takes values away.")
        else:
            change(dict.fromkeys(chosen(), value))

    def on_suggest() -> None:
        """Only where nothing is filled in yet."""
        counted = suggest(how.text(), found.experiments)
        empty = [e for e in chosen() if value_of(e, pick.text()) is None]
        new = {e: counted[e] for e in empty if e in counted}
        change(new)
        without = len(empty) - len(new)
        problem.setText(f"{len(new)} filled in." + (f" {without} without a date." if without else ""))

    def on_undo() -> None:
        old = {e: list(v) for e, v in changes.items()}
        changes.clear()
        table.setSortingEnabled(False)
        for exp_id, of in old.items():
            for name in of:
                if exp_id in items and name in names:
                    show(exp_id, name)
        table.setSortingEnabled(True)
        update()

    set_button, clear = qt.button("Set for selected", on_set), qt.button("Clear for selected", lambda: change(dict.fromkeys(chosen())))
    count_button = qt.button("Count for selected", on_suggest)
    count_button.setToolTip("Fills in only those that are empty")
    undo, later = qt.button("Undo all changes", on_undo), qt.button("Close", top.reject, "quiet")
    ok = qt.button("Save", top.accept, "primary")

    def update() -> None:
        n, many = len(chosen()), sum(map(len, changes.values()))
        number = kinds[pick.text()].kind == "number"
        count.setText(f"{n} selected, {many} change{'s' * (many != 1)} not saved yet" + " (*)" * (many > 0))
        for part in (set_button, clear):
            part.setEnabled(n > 0)
        count_button.setEnabled(n > 0 and number)
        how.setEnabled(number)
        undo.setEnabled(many > 0)
        ok.setEnabled(many > 0)

    def on_field() -> None:
        f = kinds[pick.text()]
        problem.setText("")
        entry.setCurrentWidget(one_of if f.kind == "list" else typed)
        if f.kind == "list":
            one_of.set_items(f.choices)
        elif f.kind == "number":
            how.set_text(best_suggestion(f.name, found))
        update()

    def show_rows() -> None:
        for e in found.experiments:
            items[e.exp_id].setHidden(mice.text() not in (EVERY_MOUSE, e.mouse) or codes.text() not in (EVERY_CODE, e.code or NO_CODE))
        update()

    pick.currentTextChanged.connect(lambda _: on_field())
    mice.currentTextChanged.connect(lambda _: show_rows())
    codes.currentTextChanged.connect(lambda _: show_rows())
    table.itemSelectionChanged.connect(update)
    typed.returnPressed.connect(on_set)

    below = Qt.AlignmentFlag.AlignBottom
    line = qt.row(qt.field("Mouse", mice), qt.field("Code", codes))
    line.addWidget(qt.button("Select all shown", table.selectAll), 0, below)
    layout.addLayout(line)
    layout.addWidget(table, 1)
    line = qt.row(qt.field("Field", pick), qt.field("Value", entry), stretch=False)
    line.setStretch(1, 1)
    for part in (set_button, clear):
        line.addWidget(part, 0, below)
    line.addSpacing(SIZE["gap"])
    line.addLayout(qt.field("Count from 1", how))
    line.addWidget(count_button, 0, below)
    layout.addLayout(line)
    layout.addWidget(problem)
    _buttons(layout, count, undo, later, ok)
    for b in top.findChildren(type(ok)):
        b.setAutoDefault(False)  # Enter in the value sets it, and does not save
    on_field()
    top.resize(1100, 680)
    save = top.exec() == QDialog.DialogCode.Accepted
    return changes, save
