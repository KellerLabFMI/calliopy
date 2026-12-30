"""The pages of the calliopy window, and the bar at the left side that switches between them."""

from __future__ import annotations

from importlib import resources

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from .. import _qt as qt
from ..labstyle import COLOR, SIZE, set_kind

__all__: list[str] = []

ICON = 20
FAINT = 0.5


def page_icon(name: str) -> QIcon:
    """An icon of the folder ``icons`` (Phosphor, as in ``labstyle``; ``mouse-animal`` is our own) in the colour of the text."""
    svg = (resources.files(__package__) / "icons" / f"{name}.svg").read_text(encoding="utf-8")
    pixmap = QPixmap()
    pixmap.loadFromData(svg.replace("currentColor", COLOR["text"]).encode(), "SVG")
    return QIcon(pixmap)


class _Row(QStyledItemDelegate):
    """A page that cannot be opened is faint; the style sheet has no colour for it."""

    def paint(self, painter, option, index):
        painter.save()
        if not option.state & QStyle.StateFlag.State_Enabled:
            painter.setOpacity(FAINT)
        super().paint(painter, option, index)
        painter.restore()


class Pages(QStackedWidget):
    """Pages, one of which is shown. ``bar`` is the list of them, to be placed at the left side of the window.

    The bar shows icons with names, or only the icons with the name at the mouse. The button on top (Ctrl+B)
    switches between the two, and calliopy remembers it on this computer. ``names_changed`` says it to the window,
    which keeps it for the person on all computers.
    """

    names_changed = Signal(bool)

    def __init__(self):
        super().__init__()
        self._settings = qt.settings("window")
        self._problems: list[str] = []
        self.list = QListWidget()
        self.list.setAccessibleName("Pages")
        set_kind(self.list, "sidelist")
        self.list.setItemDelegate(_Row(self.list))
        self.list.setIconSize(QSize(ICON, ICON))
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.currentRowChanged.connect(lambda row: row >= 0 and self.setCurrentIndex(row))
        self.currentChanged.connect(self.list.setCurrentRow)
        self.names_button = QPushButton()
        set_kind(self.names_button, "quiet")
        self.names_button.setIcon(page_icon("sidebar-simple"))
        self.names_button.setIconSize(QSize(ICON, ICON))
        self.names_button.setShortcut("Ctrl+B")
        self.names_button.clicked.connect(self._on_names)
        self.bar = QFrame()
        set_kind(self.bar, "panel")
        layout = QVBoxLayout(self.bar)
        layout.setContentsMargins(0, SIZE["gap"], 0, 0)
        layout.setSpacing(0)
        top = QHBoxLayout()
        top.setContentsMargins(SIZE["gap"], 0, 0, 0)  # above the icons
        top.addWidget(self.names_button)
        top.addStretch(1)
        layout.addLayout(top)
        layout.addWidget(self.list, 1)
        self._names: list[str] = []
        self.names_shown = self._settings.value("page_names", "true") == "true"

    def add(self, page: QWidget, name: str, icon: str) -> None:
        """Add a page at the end."""
        self._names.append(name)
        self._problems.append("")
        item = QListWidgetItem(page_icon(icon), name)
        item.setData(Qt.ItemDataRole.AccessibleTextRole, name)
        self.list.addItem(item)
        self.addWidget(page)
        self._describe()

    def _on_names(self) -> None:
        self.show_names(not self.names_shown)
        self.names_changed.emit(self.names_shown)

    def show_names(self, shown: bool) -> None:
        """Icons with names, or only icons."""
        self.names_shown = bool(shown)
        self._settings.setValue("page_names", "true" if shown else "false")
        self._describe()

    def _describe(self) -> None:
        for i, (name, problem) in enumerate(zip(self._names, self._problems)):
            item = self.list.item(i)
            item.setText(name if self.names_shown else "")
            item.setToolTip(f"{name}: {problem}" if problem else "" if self.names_shown else name)
        self.names_button.setToolTip(f"{'Hide' if self.names_shown else 'Show'} the names (Ctrl+B)")
        frame = 2 * SIZE["gap"]
        self.list.setFixedWidth(self.list.sizeHintForColumn(0) + frame)

    def name(self, index: int) -> str:
        """Name of a page."""
        return self._names[index]

    def problem(self, index: int) -> str:
        """Why a page cannot be opened (empty: it can)."""
        return self._problems[index]

    def set_problem(self, index: int, why: str) -> None:
        """Gray a page out, or not any more if ``why`` is empty."""
        if why == self._problems[index]:
            return
        self._problems[index] = why
        item = self.list.item(index)
        on = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        item.setFlags(item.flags() & ~on if why else item.flags() | on)
        self._describe()
