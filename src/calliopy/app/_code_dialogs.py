"""Questions about exp group codes, and the choice of experiments for a merged dataset."""

from __future__ import annotations

import datetime
from collections.abc import Sequence
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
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
from ..labstyle import SIZE

if TYPE_CHECKING:
    from ._metafiles import Experiment
    from ._session import ExpGroupCode

__all__ = ["CODE_TIP", "CODE_TITLE", "ask_code", "ask_definition", "ask_experiments"]

CODE_TITLE = "Set exp group code"
CODE_TIP = "Experiments with the same code are analyzed together, including their controls."
NO_CODE = "No code"
EVERY_MOUSE = "All mice"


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


def ask_code(parent: QWidget, project: str, count: int, codes: Sequence[ExpGroupCode], chosen: str = "") -> tuple[str, bool] | None:
    """Which code the experiments get: ``(code, False)``, with ``''`` for none, or ``('', True)`` to define a new one.

    None if it was closed. A code without a definition can be picked; the caller asks for the definition then.
    """
    top, layout = _dialog(parent, CODE_TITLE, f"Which code do the {count} selected experiments of {project} get? {CODE_TIP}"
                          if count != 1 else f"Which code does the selected experiment of {project} get? {CODE_TIP}")
    box = qt.TextList()
    box.fill([f"{c.code}   {' '.join(c.description.split()) or '(no description)'}   ({c.experiments} experiment{'s' * (c.experiments != 1)})"
              for c in codes] + [NO_CODE], [("", "") if c.defined else ("not defined yet", "warning") for c in codes])
    names = [c.code for c in codes]
    box.choose([names.index(chosen)] if chosen in names else [])
    layout.addWidget(box, 1)
    new = []

    def define():
        new.append(True)
        top.accept()

    ok = qt.button("Continue", top.accept, "primary")
    _buttons(layout, qt.button("Define a new code", define), qt.button("Cancel", top.reject, "quiet"), ok)
    ok.setEnabled(bool(box.chosen()))
    box.itemSelectionChanged.connect(lambda: ok.setEnabled(bool(box.chosen())))
    top.resize(620, 420)
    if top.exec() != QDialog.DialogCode.Accepted:
        return None
    return ("", True) if new else ([*names, ""][box.chosen()[0]], False)


def ask_definition(parent: QWidget, project: str, codes: Sequence[ExpGroupCode], code: str = "") -> dict[str, str] | None:
    """The form ``projectid``, ``code``, ``description`` of a new code, or of ``code``, which is in use without a definition."""
    text = (f"Code {code} of {project} is in use, but nobody has said yet what it stands for." if code
            else f"A new code of {project}. The number after the last one is suggested.")
    top, layout = _dialog(parent, "Define exp group code", f"{text} {CODE_TIP}")
    names = {c.code for c in codes}
    number, words, problem = qt.Line(), qt.text_area(), qt.label("", wrap=True)
    number.set_text(code or str(max((int(n) for n in names if n.isdecimal()), default=0) + 1))
    number.setEnabled(not code)
    words.setPlaceholderText("In your own words: which experiments belong together here?")
    layout.addLayout(qt.field("Code", number))
    layout.addLayout(qt.field("Description", words))
    layout.addWidget(problem)
    ok = qt.button("Continue", top.accept, "primary")
    _buttons(layout, qt.button("Cancel", top.reject, "quiet"), ok)

    def update():
        typed = number.text().strip()
        why = ""
        if not code and not (typed.isascii() and typed.isdecimal() and str(int(typed)) == typed):
            why = "The code has to be a whole number."  # generate_proj_meta selects by number
        elif not code and typed in names:
            why = f"Code {typed} exists already."
        problem.setText(why)
        ok.setEnabled(not why and bool(words.toPlainText().strip()))

    number.textChanged.connect(update)
    words.textChanged.connect(update)
    update()
    top.resize(520, 320)
    if top.exec() != QDialog.DialogCode.Accepted:
        return None
    return {"projectid": project, "code": number.text().strip(), "description": words.toPlainText().strip()}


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
        code = (0, int(e.code), "") if e.code.isdecimal() else (1, 0, e.code)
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
