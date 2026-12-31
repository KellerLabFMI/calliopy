"""A walkthrough of a window: one part after the other gets a frame, and a small panel beside it says what it is for.

The window can be used meanwhile, so that people do each step while they read about it. New in Python.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple, Protocol

from PySide6.QtCore import QEvent, QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

from . import _qt as qt
from .labstyle import COLOR, SIZE, Panel

__all__ = ["Seen", "Step", "Walkthrough", "start_once"]

WIDTH = 340


class Step(NamedTuple):
    """One step: the part of the window, a title, and what to do there."""

    part: QWidget
    title: str
    text: str
    before: Callable[[], object] | None = None
    """Called first, for example to open the page with the part."""


class Seen(Protocol):
    """Where it is kept which walkthroughs a person has seen."""

    def known(self, name: str) -> bool: ...

    def mark(self, name: str) -> None: ...


class _Frame(QWidget):
    """A frame over the window that lets every click through."""

    def __init__(self, window: QWidget):
        super().__init__(window)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.places: list[QRect] = []

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(COLOR["accent"]), 3))
        for place in self.places:
            p.drawRoundedRect(place.adjusted(2, 2, -2, -2), SIZE["radius"], SIZE["radius"])


class Walkthrough(Panel):
    """Lead through ``steps`` in ``window``. ``finished`` is sent when the person is through or closes it."""

    finished = Signal()

    def __init__(self, window: QWidget, steps: Sequence[Step]):
        super().__init__("")
        self.steps, self.at = list(steps), 0
        self._title = self.layout().itemAt(0).widget()
        self._text = qt.label("", "", wrap=True)
        self._count = qt.label("")
        self.back_button = qt.button("Back", lambda: self.go(self.at - 1))
        self.next_button = qt.button("Next", lambda: self.go(self.at + 1), "primary")
        self.end_button = qt.button("Close", self.end, "quiet")
        self.body.addWidget(self._text)
        self.body.addLayout(qt.row(self._count, self.end_button, self.back_button, self.next_button))
        self.setFixedWidth(WIDTH)
        self._frame = _Frame(window)
        self.setParent(window)
        window.installEventFilter(self)
        self.show()
        self.go(0)

    def go(self, k: int) -> None:
        """Show step ``k``; after the last one it is over."""
        if k >= len(self.steps):
            self.end()
            return
        self.at = max(k, 0)
        step = self.steps[self.at]
        if step.before is not None:
            step.before()
        self._title.setText(step.title)
        self._text.setText(step.text)
        self._count.setText(f"{self.at + 1} of {len(self.steps)}")
        self.back_button.setEnabled(self.at > 0)
        self.next_button.setText("Done" if self.at == len(self.steps) - 1 else "Next")
        self.place()
        QTimer.singleShot(0, self, self.place)  # once more when a page that was just opened has its size

    def place(self) -> None:
        """Beside the part, where there is most room; over it if there is none."""
        window, part = self.parentWidget(), self.steps[self.at].part
        around = window.rect()
        target = QRect(part.mapTo(window, QPoint(0, 0)), part.size()).intersected(around)
        width, gap = self.width(), SIZE["gap"]
        height = max(self.layout().heightForWidth(width), self.layout().minimumSize().height())
        self.resize(width, height)
        room = {"right": around.right() - target.right() - width, "left": target.left() - width,
                "below": around.bottom() - target.bottom() - height, "above": target.top() - height}
        side = next((s for s in ("right", "left", "below", "above") if room[s] > 2 * gap), None)
        x = {"right": target.right() + gap, "left": target.left() - width - gap}.get(
            side, target.center().x() - width // 2 if side else target.right() - width - 2 * gap)
        y = {"below": target.bottom() + gap, "above": target.top() - height - gap}.get(
            side, target.top() if side else target.bottom() - height - 2 * gap)
        self.move(min(max(x, gap), max(around.right() - width - gap, gap)), min(max(y, gap), max(around.bottom() - height - gap, gap)))
        self._frame.setGeometry(around)
        self._frame.places = [target, self.geometry()]
        self._frame.show()
        self._frame.raise_()
        self.raise_()
        self._frame.places[1] = self.geometry().adjusted(-3, -3, 3, 3)
        self._frame.update()

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.Resize and watched is self.parentWidget():
            QTimer.singleShot(0, self, self.place)
        return False

    def end(self) -> None:
        self.parentWidget().removeEventFilter(self)
        self.hide()
        self._frame.hide()
        self._frame.deleteLater()
        self.deleteLater()
        self.finished.emit()


def start_once(name: str, seen: Seen | None, start: Callable[[], object]) -> bool:
    """Start the walkthrough ``name`` if this person has not seen it, and keep that; whether it was started."""
    if seen is None or seen.known(name):
        return False
    seen.mark(name)
    start()
    return True
