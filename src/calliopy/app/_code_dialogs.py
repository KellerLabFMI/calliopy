"""Questions about exp group codes, and the choice of experiments for a merged dataset."""

from __future__ import annotations

import datetime
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import _qt as qt
from ..labstyle import COLOR, SIZE
from ._channels import channel_choices, channels_text
from ._session import code_name, code_number

if TYPE_CHECKING:
    from ._metafiles import Experiment
    from ._session import ExpGroupCode

__all__ = ["CODE_TIP", "CODE_TITLE", "CodeTable", "ask_code", "ask_definition", "ask_experiments", "edit_text"]

CODE_TITLE = "Set exp group code"
CODE_TIP = "Experiments with the same code are analyzed together, including their controls."
TBD = "TBD"
TBD_TIP = "In use, but nobody has said yet what it stands for"
DEFINE, REWORD = "Define", "Change description"
EVERY_MOUSE = "All mice"
CHOOSE = "Choose what they show"


def _dialog(parent: QWidget, title: str, text: str) -> tuple[QDialog, QVBoxLayout]:
    top = QDialog(parent)
    top.setWindowTitle(title)
    layout = QVBoxLayout(top)
    layout.setSpacing(SIZE["gap"])
    layout.addWidget(qt.label(text, "", wrap=True))
    return top, layout


def _buttons(layout: QVBoxLayout, *parts: QWidget) -> None:
    line = QHBoxLayout()
    line.addStretch(1)
    for part in parts:
        line.addWidget(part)
    layout.addLayout(line)


class CodeTable(QTreeWidget):
    """The exp group codes of a project: what each stands for and how many experiments have it."""

    def __init__(self):
        super().__init__()
        self.setRootIsDecorated(False)
        qt.quiet_selection(self)
        self.setHeaderLabels(["Code", "Stands for", "Experiments"])
        header = self.header()
        header.setStretchLastSection(False)
        for column, mode in enumerate((QHeaderView.ResizeMode.ResizeToContents, QHeaderView.ResizeMode.Stretch,
                                       QHeaderView.ResizeMode.ResizeToContents)):
            header.setSectionResizeMode(column, mode)
        self.codes: list[ExpGroupCode] = []

    def fill(self, project: str, codes: Sequence[ExpGroupCode]) -> None:
        self.clear()
        self.codes = list(codes)
        for c in codes:
            words = " ".join(c.description.split())
            channels = channels_text(c.channels or ())
            item = QTreeWidgetItem([code_name(project, c.code), words if c.defined else TBD, str(c.experiments)])
            item.setToolTip(1, "\n\n".join(filter(None, [c.description if c.defined else TBD_TIP, channels])))
            item.setTextAlignment(2, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if not c.defined:
                item.setForeground(1, QColor(COLOR["warning"]))
            self.addTopLevelItem(item)

    @property
    def chosen(self) -> ExpGroupCode | None:
        rows = [self.indexOfTopLevelItem(item) for item in self.selectedItems()]
        return self.codes[rows[0]] if rows else None

    def choose(self, code: str) -> None:
        """Select ``code``, or nothing if it is not in the list."""
        self.clearSelection()
        for c, item in zip(self.codes, map(self.topLevelItem, range(len(self.codes)))):
            if c.code == code:
                self.setCurrentItem(item)


def ask_code(parent: QWidget, project: str, count: int, codes: Sequence[ExpGroupCode], chosen: str = "") -> tuple[str, bool] | None:
    """Which code the experiments get: ``(code, False)``, with ``''`` for none. ``(code, True)`` to change what ``code``
    stands for first, or with ``''`` to define a new one.

    None if it was closed. A code without a definition can be picked; the caller asks for the definition then.
    """
    top, layout = _dialog(parent, CODE_TITLE, f"Which code do the {count} selected experiments of {project} get? {CODE_TIP}"
                          if count != 1 else f"Which code does the selected experiment of {project} get? {CODE_TIP}")
    table = CodeTable()
    table.fill(project, codes)
    table.choose(chosen)
    layout.addWidget(table, 1)
    answer = []

    def close(code, change=False):
        answer.append((code, change))
        top.accept()

    ok = qt.button("Continue", lambda: close(table.chosen.code), "primary")
    edit = qt.button(DEFINE, lambda: close(table.chosen.code, True))
    line = QHBoxLayout()
    for part in (qt.button("New code", lambda: close("", True)), edit, qt.button("No code", lambda: close(""))):
        line.addWidget(part)
    line.addStretch(1)
    for part in (qt.button("Cancel", top.reject, "quiet"), ok):
        line.addWidget(part)
    layout.addLayout(line)

    def update():
        ok.setEnabled(table.chosen is not None)
        edit.setEnabled(table.chosen is not None)
        edit.setText(edit_text(table.chosen))

    table.itemSelectionChanged.connect(update)
    update()
    top.resize(760, 460)
    return answer[0] if top.exec() == QDialog.DialogCode.Accepted else None


def edit_text(code: ExpGroupCode | None) -> str:
    """What the button says that defines ``code`` or changes its description."""
    return DEFINE if code is not None and not code.defined else REWORD


def ask_definition(parent: QWidget, project: str, codes: Sequence[ExpGroupCode], code: str = "",
                   recorded: Sequence[str] = ()) -> dict[str, Any] | None:
    """The form ``projectid``, ``code``, ``description`` of a new code, or of ``code``: what it stands for, or a better description.

    ``recorded``: the channels of its experiments if there is more than one. The form then has ``channels`` too, as also for a code
    that already has several. Otherwise nothing is asked about them.
    """
    old = next((c for c in codes if c.code == code), None) if code else None
    known = old is not None and old.defined
    name = code_name(project, code)
    text = (f"What {name} stands for." if known else f"{name} is in use, but nobody has said yet what it stands for." if code
            else f"A new code of {project}. The number after the last one is suggested.")
    top, layout = _dialog(parent, "Change exp group code" if known else "Define exp group code", f"{text} {CODE_TIP}")
    names = {c.code for c in codes}
    number, words, problem = qt.Line(), qt.text_area(), qt.label("", wrap=True)
    number.set_text(name or code_name(project, str(max((int(n) for n in names if n.isdecimal()), default=0) + 1)))
    number.setEnabled(not code)
    words.setPlainText(old.description if known else "")
    words.setPlaceholderText("In your own words: which experiments belong together here?")
    layout.addLayout(qt.field("Code", number))
    layout.addLayout(qt.field("Description", words))
    said = old.channels or () if old else ()
    names_of = list(recorded) or ([c.name for c in said] if len(said) > 1 else [])
    offered = {channels_text(c): c for c in channel_choices(sorted(names_of))}
    if said:
        offered.setdefault(channels_text(said), said)
    picked = qt.Choice([*([] if said else [CHOOSE]), *offered])
    if said:
        picked.set_text(channels_text(said))
    if names_of:
        layout.addLayout(qt.field("Imaging channels", picked))
    layout.addWidget(problem)
    ok = qt.button("Continue", top.accept, "primary")
    _buttons(layout, qt.button("Cancel", top.reject, "quiet"), ok)

    def channels() -> tuple:
        """What was chosen, if it is asked for."""
        return offered.get(picked.text(), ()) if names_of else ()

    def typed() -> str:
        text = number.text().strip().removeprefix(f"{project}-")
        return code or (text if "-" in text else code_number(text))  # not the code of another project

    def update():
        n, why = typed(), ""
        if not code and not (n.isascii() and n.isdecimal()):
            why = f"The code has to be a whole number, as in {project}-001."  # generate_proj_meta selects by number
        elif not code and n in names:
            why = f"{code_name(project, n)} exists already."
        problem.setText(why)
        new = words.toPlainText().strip()
        chosen = channels()
        complete = bool(new) and {c.name for c in chosen}.issuperset(recorded)
        ok.setEnabled(not why and complete and not (known and new == old.description.strip() and chosen in ((), tuple(said))))

    number.textChanged.connect(update)
    words.textChanged.connect(update)
    picked.currentTextChanged.connect(lambda _: update())
    update()
    top.resize(520, 380 if names_of else 320)
    if top.exec() != QDialog.DialogCode.Accepted:
        return None
    form = {"projectid": project, "code": typed(), "description": words.toPlainText().strip()}
    if channels():
        details = (old.details if old else None) or {}  # the ExpLog replaces the channels as a whole
        form["channels"] = [{"channel": c.name, "type": c.type, **details.get(c.name, {})} for c in channels()]
    return form


class _Item(QTreeWidgetItem):
    """Sorts numbers as numbers and days as days."""

    def __lt__(self, other):
        column = self.treeWidget().sortColumn()
        return self.data(column, Qt.ItemDataRole.UserRole) < other.data(column, Qt.ItemDataRole.UserRole)


def _day(text: str) -> tuple:
    try:
        return 0, datetime.datetime.strptime(text[:10], "%d.%m.%Y").isoformat()
    except ValueError:
        return 1, text


def ask_experiments(parent: QWidget, title: str, text: str, experiments: Sequence[Experiment],
                    chosen: Sequence[int] | None = None) -> list[int] | None:
    """Tick the experiments (ExpIDs) for a merged dataset, all of them at the start. None if it was closed.

    A click on a heading sorts. The list can show one mouse; what is ticked counts for all mice, also those not shown.
    """
    top, layout = _dialog(parent, title, text)
    mice = qt.Choice([EVERY_MOUSE, *sorted({e.mouse for e in experiments})])
    table = QTreeWidget()
    table.setRootIsDecorated(False)
    table.setUniformRowHeights(True)
    table.setHeaderLabels(["ExpID", "Mouse", "SiteID", "Date", "Code", "Comment"])
    start = {e.exp_id for e in experiments} if chosen is None else set(chosen)
    items = []
    for e in experiments:
        item = _Item([str(v) for v in e])
        n = code_number(e.code)
        code = (0, int(n), "") if n.isdecimal() else (1, 0, n)
        for column, key in enumerate((e.exp_id, e.mouse, e.site_id, _day(e.date), code, e.comment.lower())):
            item.setData(column, Qt.ItemDataRole.UserRole, key)
        item.setToolTip(5, e.comment)
        item.setCheckState(0, Qt.CheckState.Checked if e.exp_id in start else Qt.CheckState.Unchecked)
        items.append(item)
    table.addTopLevelItems(items)
    table.setSortingEnabled(True)
    table.sortByColumn(0, Qt.SortOrder.AscendingOrder)
    header = table.header()
    header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    header.setStretchLastSection(True)
    count = qt.label("")
    ok = qt.button("Continue", top.accept, "primary")

    def ticked() -> list[int]:
        return sorted(e.exp_id for e, item in zip(experiments, items) if item.checkState(0) == Qt.CheckState.Checked)

    def update():
        n = len(ticked())
        count.setText(f"{n} of {len(experiments)} experiments")
        ok.setEnabled(n > 0)

    def show_mouse():
        for e, item in zip(experiments, items):
            item.setHidden(mice.text() not in (EVERY_MOUSE, e.mouse))

    def tick(on: bool):
        table.blockSignals(True)
        for item in items:
            if not item.isHidden():
                item.setCheckState(0, Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
        table.blockSignals(False)
        table.viewport().update()
        update()

    mice.currentTextChanged.connect(lambda _: show_mouse())
    table.itemChanged.connect(lambda *_: update())
    line = QHBoxLayout()
    line.setSpacing(SIZE["gap"])
    line.addLayout(qt.field("Show", mice))
    line.addStretch(1)
    for words, on in (("Select all shown", True), ("Take out all shown", False)):
        line.addWidget(qt.button(words, lambda on=on: tick(on)), 0, Qt.AlignmentFlag.AlignBottom)
    layout.addLayout(line)
    layout.addWidget(table, 1)
    layout.addWidget(count)
    _buttons(layout, qt.button("Cancel", top.reject, "quiet"), ok)
    update()
    top.resize(860, 560)
    return ticked() if top.exec() == QDialog.DialogCode.Accepted else None
