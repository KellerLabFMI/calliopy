"""What the windows of calliopy have in common (PySide6). Imported only when a window opens.

The look comes from :mod:`calliopy.labstyle`, a copy of the lab's style that is never changed here. This
file has the application, the dialogs and the few widgets that all windows use.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import shiboken6
from PySide6.QtCore import QDate, QEventLoop, QPoint, QSettings, Qt, Signal, qInstallMessageHandler
from PySide6.QtGui import QBrush, QColor, QIcon, QPalette, QTextCharFormat
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCalendarWidget,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLayout,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QStyledItemDelegate,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .labstyle import COLOR, SIZE, Panel, apply_style, icon, set_kind

__all__: list[str] = []


def _qt_message(_kind, _context, text: str) -> None:
    """What Qt writes to the console, without one message that means nothing: every drop-down list starts one short
    timer in Qt, and Windows before version 1803 does not have the precise timer that Qt tries first."""
    if "Failed to create a precise timer" not in text and sys.stderr is not None:
        print(text, file=sys.stderr, flush=True)


def application() -> QApplication:
    """The application of this process with the lab style; it is made when there is none."""
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    if not app.property("calliopy_style"):
        apply_style(app)
        app.setProperty("calliopy_style", True)
        app.setWindowIcon(QIcon(str(Path(__file__).with_name("wings.ico"))))
        if sys.platform == "win32":  # without a name of its own calliopy has the icon of Python in the taskbar
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("KellerLabFMI.calliopy")
        qInstallMessageHandler(_qt_message)
    return app


def settings(name: str) -> QSettings:
    """What calliopy remembers for this person on this computer, in a file of its own."""
    return QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope, "calliopy", name)


# ---------------------------------------------------------------------------------- widgets
class Window(QWidget):
    """A window of its own that says when it is closed."""

    closed = Signal()

    def __init__(self, title: str = "", parent: QWidget | None = None):
        application()  # there has to be one before the first widget
        super().__init__(parent, Qt.WindowType.Window)
        self._open = True
        self.setWindowTitle(title)

    def closeEvent(self, event) -> None:
        super().closeEvent(event)
        if event.isAccepted() and self._open:
            self._open = False
            for window in self.findChildren(Window):  # those that stay in front of this one
                window.close()
            self.closed.emit()

    def exists(self) -> bool:
        """The window was not closed."""
        return shiboken6.isValid(self) and self._open

    def raise_window(self) -> None:
        """Show the window in front of the others."""
        if self.isMinimized():
            self.showNormal()
        self.show()
        self.raise_()
        self.activateWindow()

    def fit(self, width: int, height: int) -> None:
        """Give the window this size, as far as the screen has room for it."""
        screen = self.screen().availableGeometry()
        self.resize(min(width, screen.width() - 40), min(height, screen.height() - 80))

    def wait(self) -> None:
        """Return when the window is closed; other windows can be used meanwhile."""
        loop = QEventLoop()
        self.closed.connect(loop.quit)
        if self.exists():
            loop.exec()

    def mainloop(self) -> None:
        """Run until the last window is closed."""
        application().exec()


class _RowPainter(QStyledItemDelegate):
    """The state of a row keeps its colour also when the row is chosen."""

    def initStyleOption(self, option, index) -> None:
        super().initStyleOption(option, index)
        color = index.data(Qt.ItemDataRole.ForegroundRole)
        if color is not None:
            option.palette.setBrush(QPalette.ColorRole.HighlightedText, color)


def quiet_selection(box: QTreeWidget) -> None:
    """The chosen rows stand out without the accent, which is for the main action."""
    colors = box.palette()
    colors.setColor(QPalette.ColorRole.Highlight, QColor(COLOR["border"]))
    colors.setColor(QPalette.ColorRole.HighlightedText, QColor(COLOR["text"]))
    box.setPalette(colors)
    box.setItemDelegate(_RowPainter(box))


class TextList(QTreeWidget):
    """A list of lines, each with a state at its right end: a word in the colour of its role.

    With ``columns`` it is a table with these headings, the last one that of the state. Each line is then a tuple with a text
    for each of the others; the last of them gets the space that is left.

    ``changed`` is sent when the user selects something else, not after :meth:`choose` and :meth:`fill`.
    Rows are counted from 0.
    """

    changed = Signal()

    def __init__(self, *, several: bool = False, columns: Sequence[str] = ()):
        super().__init__()
        self.setHeaderHidden(not columns)
        self.setRootIsDecorated(False)
        self.setUniformRowHeights(True)
        self.setHeaderLabels(list(columns) or ["", ""])
        self._last = self.columnCount() - 1  # the column of the state
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection if several
                              else QAbstractItemView.SelectionMode.SingleSelection)
        quiet_selection(self)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        header = self.header()
        header.setStretchLastSection(False)
        header.setSectionsMovable(False)
        for column in range(self._last + 1):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch if column == self._last - 1
                                        else QHeaderView.ResizeMode.ResizeToContents)
        self._shown: list[tuple[str | tuple[str, ...], str, str]] = []
        self._quiet = False
        self._known: list[int] = []  # what the program selected, or what was sent
        # the list may be filled again as an answer: not while Qt is still selecting
        self.itemSelectionChanged.connect(self._selected, Qt.ConnectionType.QueuedConnection)

    def _selected(self) -> None:
        if not self._quiet and self.chosen() != self._known:
            self._known = self.chosen()
            self.changed.emit()

    def fill(self, texts: Sequence[str | tuple[str, ...]], states: Sequence[tuple[str, str]] = ()) -> None:
        """Show ``texts``, which are tuples in a table. ``states``: ``(word, role)`` of each line, roles as in ``labstyle.COLOR``."""
        rows = [(text, *(states[i] if i < len(states) else ("", ""))) for i, text in enumerate(texts)]
        if rows == self._shown:
            return
        self._quiet = True
        self.clear()
        for text, word, role in rows:
            cells = [text] if isinstance(text, str) else list(text)
            item = QTreeWidgetItem([*cells, word])
            item.setToolTip(self._last - 1, cells[-1])
            if role:
                item.setForeground(self._last, QColor(COLOR[role]))
            self.addTopLevelItem(item)
        self._shown, self._known, self._quiet = rows, [], False

    def say(self, states: Sequence[tuple[str, str]]) -> None:
        """Other states for the lines that are shown. The list stays where it is."""
        for i, ((text, *old), (word, role)) in enumerate(zip(self._shown, states)):
            if old != [word, role]:
                item = self.topLevelItem(i)
                item.setText(self._last, word)
                item.setForeground(self._last, QColor(COLOR[role]) if role else QBrush())
                self._shown[i] = text, word, role

    def texts(self) -> list[str | tuple[str, ...]]:
        return [text for text, *_ in self._shown]

    def words(self) -> list[str]:
        return [word for _, word, _ in self._shown]

    def chosen(self) -> list[int]:
        return sorted(self.indexOfTopLevelItem(item) for item in self.selectedItems())

    def choose(self, rows: Sequence[int]) -> None:
        """Select exactly these rows."""
        rows = [r for r in rows if 0 <= r < self.topLevelItemCount()]
        self._known = sorted(rows)
        if self.chosen() == self._known:
            return
        self._quiet = True
        self.clearSelection()
        for row in rows:
            self.topLevelItem(row).setSelected(True)
        if rows:
            self.scrollToItem(self.topLevelItem(rows[0]))
        self._quiet = False


class TickList(QWidget):
    """A list of lines to tick, with "Select all" above them. For the rest as :class:`TextList`.

    A line can be fixed: it is gray, keeps its tick or stays without one, and says why.
    """

    changed = Signal()

    def __init__(self):
        super().__init__()
        self.everything = QCheckBox("Select all")
        self.everything.clicked.connect(self._all)
        self._boxes: list[QCheckBox] = []
        lines = QWidget()
        self._lines = QVBoxLayout(lines)
        self._lines.setContentsMargins(0, 0, 0, 0)
        self._lines.addStretch(1)
        area = QScrollArea()
        area.setWidget(lines)
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(SIZE["gap"])
        layout.addWidget(self.everything)
        layout.addWidget(area, 1)
        self.fill([])

    def fill(self, texts: Sequence[str], fixed: Mapping[int, str] | None = None) -> None:
        """Show ``texts``, none of them ticked; nothing happens when they are shown already.

        ``fixed``: the reason for each row that people cannot change. :meth:`choose` ticks these rows too.
        """
        fixed = fixed or {}
        if list(texts) == self.texts() and texts and not fixed and all(box.isEnabledTo(self) for box in self._boxes):
            return
        for box in self._boxes:
            box.hide()
            box.deleteLater()
        self._boxes = []
        for row, text in enumerate(texts):
            shown = f"{text}   ({fixed[row]})" if row in fixed else text
            box = QCheckBox(shown.replace("&", "&&"))
            box.setEnabled(row not in fixed)
            box.setProperty("line", text)
            box.clicked.connect(self._clicked)
            self._lines.insertWidget(row, box)
            self._boxes.append(box)
        self.everything.setChecked(False)
        self.everything.setEnabled(len(texts) > len(fixed))

    def _all_ticked(self) -> bool:
        free = [box for box in self._boxes if box.isEnabledTo(self)]
        return bool(free) and all(box.isChecked() for box in free)

    def _clicked(self) -> None:
        self.everything.setChecked(self._all_ticked())
        self.changed.emit()

    def _all(self, on: bool) -> None:
        for box in self._boxes:
            if box.isEnabledTo(self):
                box.setChecked(on)
        self.changed.emit()

    def texts(self) -> list[str]:
        return [box.property("line") for box in self._boxes]

    def chosen(self) -> list[int]:
        return [row for row, box in enumerate(self._boxes) if box.isChecked()]

    def choose(self, rows: Sequence[int]) -> None:
        """Tick exactly these rows."""
        for row, box in enumerate(self._boxes):
            box.setChecked(row in rows)
        self.everything.setChecked(self._all_ticked())


class Choice(QComboBox):
    """A drop-down list that opens with all its items. ``picked``: the user chose or typed something."""

    picked = Signal(str)

    def __init__(self, items: Sequence[str] = (), *, free: bool = False):
        super().__init__()
        self.setEditable(free)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.set_items(items)
        if self.count():
            self.set_text(self.itemText(0))
        self.textActivated.connect(self.picked)

    def set_items(self, items: Sequence[str]) -> None:
        """Other items; the text that is shown stays."""
        items = [str(i) for i in items]
        if items == self.items():
            return
        text = self.currentText()
        self.clear()
        self.addItems(items)
        self.setMaxVisibleItems(max(len(items), 1))  # everything at once, as far as the screen goes
        if self.isEditable():
            self.setEditText(text)
        elif text in items:
            self.setCurrentIndex(items.index(text))

    def items(self) -> list[str]:
        return [self.itemText(i) for i in range(self.count())]

    def text(self) -> str:
        return self.currentText()

    def set_text(self, text: str) -> None:
        """Show ``text``; what is not in the list is added to it, so that it is not lost."""
        if self.isEditable():
            self.setEditText(text)
            return
        if text and self.findText(text) < 0:
            self.addItem(text)
        self.setCurrentIndex(self.findText(text))

    def wheelEvent(self, event) -> None:
        event.ignore()  # turning the wheel over the window must not choose another user


class Line(QLineEdit):
    """One line of text, with ``set_text`` as :class:`Choice` has it."""

    def set_text(self, text: str) -> None:
        self.setText(text)


class DateLine(Line):
    """A day as ``dd.mm.yyyy``. A click opens a calendar to pick it from; it can also be typed."""

    FORMAT = "dd.MM.yyyy"

    def __init__(self):
        super().__init__()
        self.setPlaceholderText("dd.mm.yyyy")
        self._calendar: QCalendarWidget | None = None

    def mouseReleaseEvent(self, event) -> None:
        super().mouseReleaseEvent(event)
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled() and not self.hasSelectedText():
            self.open_calendar()

    def open_calendar(self) -> QCalendarWidget:
        """Show the calendar below the field, or above it at the lower end of the screen, at the day that is entered."""
        if self._calendar is None:
            self._calendar = cal = QCalendarWidget(self)
            cal.setWindowFlag(Qt.WindowType.Popup)
            cal.setFirstDayOfWeek(Qt.DayOfWeek.Monday)
            cal.setVerticalHeaderFormat(QCalendarWidget.VerticalHeaderFormat.NoVerticalHeader)
            cal.setGridVisible(False)
            for day in (Qt.DayOfWeek.Saturday, Qt.DayOfWeek.Sunday):  # Qt shows them in red
                cal.setWeekdayTextFormat(day, QTextCharFormat())
            names = QTextCharFormat()
            names.setForeground(QColor(COLOR["text_secondary"]))
            names.setBackground(QColor(COLOR["panel"]))
            cal.setHeaderTextFormat(names)
            top = cal.findChild(QWidget, "qt_calendar_navigationbar")
            if top is not None:  # Qt fills it with the colour of a selection, on which its text is hard to read
                palette = top.palette()
                palette.setColor(QPalette.ColorRole.Highlight, QColor(COLOR["control"]))
                top.setPalette(palette)
            cal.setMinimumSize(cal.sizeHint().width() + 7 * SIZE["gap"], cal.sizeHint().height() + 2 * SIZE["gap"])
            cal.clicked.connect(self._pick)
            cal.activated.connect(self._pick)  # Enter
        cal = self._calendar
        day = QDate.fromString(self.text().strip(), self.FORMAT)
        cal.setSelectedDate(day if day.isValid() else QDate.currentDate())
        cal.showSelectedDate()
        size, screen = cal.sizeHint().expandedTo(cal.minimumSize()), self.screen().availableGeometry()
        place = self.mapToGlobal(QPoint(0, self.height()))
        if place.y() + size.height() > screen.bottom():
            place = self.mapToGlobal(QPoint(0, -size.height()))
        place.setX(max(screen.left(), min(place.x(), screen.right() - size.width())))
        cal.move(place)
        cal.show()
        cal.setFocus()
        return cal

    def _pick(self, day: QDate) -> None:
        self.set_text(day.toString(self.FORMAT))
        self._calendar.close()


def button(text: str, command: Callable[[], object], kind: str = "") -> QPushButton:
    """A button; ``command`` is called without arguments."""
    b = QPushButton(text)
    if kind:
        set_kind(b, kind)
    b.clicked.connect(lambda: command())
    return b


def text_area(text: str = "", *, wrap: bool = True) -> QPlainTextEdit:
    """A field for several lines."""
    area = QPlainTextEdit(text)
    area.setTabChangesFocus(True)
    area.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth if wrap else QPlainTextEdit.LineWrapMode.NoWrap)
    return area


def label(text: str = "", kind: str = "secondary", *, wrap: bool = False) -> QLabel:
    lab = QLabel(text)
    lab.setTextFormat(Qt.TextFormat.PlainText)
    if kind:
        set_kind(lab, kind)
    lab.setWordWrap(wrap)
    return lab


def field(title: str, widget: QWidget | QLayout) -> QVBoxLayout:
    """``widget`` with its label above it."""
    box = QVBoxLayout()
    box.setSpacing(2)
    box.addWidget(label(title))
    if isinstance(widget, QLayout):
        box.addLayout(widget)
    else:
        box.addWidget(widget)
    return box


def row(*parts, stretch: bool = True) -> QHBoxLayout:
    """Widgets and layouts beside each other, at the left when ``stretch``."""
    line = QHBoxLayout()
    line.setSpacing(SIZE["gap"])
    for part in parts:
        if isinstance(part, QLayout):
            line.addLayout(part)
        else:
            line.addWidget(part)
    if stretch:
        line.addStretch(1)
    return line


# ---------------------------------------------------------------------------------- dialogs
def _filter(filetypes) -> str:
    return ";;".join(f"{name} ({pattern.replace('*.*', '*')})" for name, pattern in filetypes)


def _text(message: str | Sequence[str]) -> str:
    return message if isinstance(message, str) else "\n".join(message)


class Dialogs:
    """The questions and messages of the windows; tests pass an object with the same methods.

    Every method waits for the answer and returns it (``None`` when the dialog is closed, as MATLAB's
    empty answers).
    """

    def __init__(self, parent: QWidget | None = None):
        self.parent = parent

    def _box(self, icon, title: str, message) -> QMessageBox:
        box = QMessageBox(icon, title, _text(message), QMessageBox.StandardButton.NoButton, self.parent)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        return box

    def questdlg(self, title: str, message: str | Sequence[str], buttons: Sequence[str],
                 default: str | None = None) -> str | None:
        """MATLAB ``questdlg``: the label of the button that was pressed."""
        box = self._box(QMessageBox.Icon.NoIcon, title, message)
        made = {}
        for text in buttons:
            quiet = text in ("Cancel", "No")
            made[text] = box.addButton(text, QMessageBox.ButtonRole.RejectRole if quiet else QMessageBox.ButtonRole.AcceptRole)
            if quiet:
                set_kind(made[text], "quiet")
            if text == default:
                box.setDefaultButton(made[text])
        away = box.addButton(QMessageBox.StandardButton.Abort)  # what Esc and the cross press
        away.hide()
        box.setEscapeButton(away)
        box.exec()
        return next((text for text, b in made.items() if b is box.clickedButton()), None)

    def confirm(self, title: str, parts: Sequence[tuple[str, Sequence[str | tuple[str, str]]]], yes: str | None = "Save",
                notes: Sequence[str] = ()) -> bool:
        """Show what is about to be done and ask; True after ``yes``. Enter and Esc cancel. ``yes=None``: only show it.

        ``notes``: what the person should know, at the top. ``parts``: panels with their titles. A row is a pair (what, value), shown in two columns, or one text.
        """
        top = QDialog(self.parent)
        top.setWindowTitle(title)
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(SIZE["gap"])
        if notes:
            panel = Panel("Please note")
            for note in notes:
                mark, text = QLabel(), label(note, "", wrap=True)
                mark.setPixmap(icon("warning", "warning").pixmap(SIZE["icon"]))
                line = row(mark, text, stretch=False)
                line.setAlignment(mark, Qt.AlignmentFlag.AlignTop)
                line.setStretch(1, 1)
                panel.body.addLayout(line)
            column.addWidget(panel)
        for heading, rows in parts:
            panel, grid = Panel(heading), QGridLayout()
            grid.setHorizontalSpacing(2 * SIZE["padding"])
            grid.setVerticalSpacing(SIZE["gap"] // 2)
            grid.setColumnStretch(1, 1)
            for i, item in enumerate(rows):
                what, value = ("", item) if isinstance(item, str) else item
                text = label(value, "", wrap=True)
                text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                if what:
                    grid.addWidget(label(what), i, 0, Qt.AlignmentFlag.AlignTop)
                    grid.addWidget(text, i, 1)
                else:
                    grid.addWidget(text, i, 0, 1, 2)
            panel.body.addLayout(grid)
            column.addWidget(panel)
        column.addStretch(1)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QScrollArea.Shape.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setWidget(page)
        cancel, go = button("Cancel" if yes else "Close", top.reject, "quiet"), button(yes or "", top.accept, "primary")
        line = QHBoxLayout()
        line.addStretch(1)
        line.addWidget(cancel)
        line.addWidget(go)
        go.setVisible(yes is not None)
        layout = QVBoxLayout(top)
        layout.setContentsMargins(*[SIZE["padding"]] * 4)
        layout.setSpacing(SIZE["padding"])
        layout.addWidget(area, 1)
        layout.addLayout(line)
        go.setAutoDefault(False)
        cancel.setDefault(True)
        cancel.setFocus()
        width = 680
        page.ensurePolished()
        tall = page.layout().totalHeightForWidth(width - 2 * SIZE["padding"])
        room = top.screen().availableGeometry().height() * 9 // 10
        top.resize(width, min(tall + cancel.sizeHint().height() + 4 * SIZE["padding"], room))  # longer lists scroll
        return top.exec() == QDialog.DialogCode.Accepted

    def msgbox(self, title: str, message: str | Sequence[str], icon: str = "info") -> None:
        """MATLAB ``msgbox`` (icon ``'info'``/``'help'``, ``'warn'``, ``'error'``)."""
        kinds = {"error": QMessageBox.Icon.Critical, "warn": QMessageBox.Icon.Warning}
        box = self._box(kinds.get(icon, QMessageBox.Icon.Information), title, message)
        box.addButton("Close", QMessageBox.ButtonRole.AcceptRole)
        box.exec()

    def errordlg(self, title: str, message: str | Sequence[str]) -> None:
        """MATLAB ``errordlg``."""
        self.msgbox(title, message, "error")

    def askstring(self, title: str, prompt: str, initial: str = "") -> str | None:
        """MATLAB ``inputdlg`` with one field."""
        text, ok = QInputDialog.getText(self.parent, title, prompt, QLineEdit.EchoMode.Normal, initial)
        return text if ok else None

    def askcolor(self, initial, title: str):
        """MATLAB ``uisetcolor``: RGB in ``[0, 1]`` or ``None``."""
        chosen = QColorDialog.getColor(QColor.fromRgbF(*(min(max(float(v), 0), 1) for v in initial)), self.parent, title)
        return (chosen.redF(), chosen.greenF(), chosen.blueF()) if chosen.isValid() else None

    def listdlg(self, title: str, prompt: str, items: Sequence[str]) -> int | None:
        """MATLAB ``listdlg`` (single selection): the 0-based index."""
        top = QDialog(self.parent)
        top.setWindowTitle(title)
        box = TextList()
        box.fill(items)
        box.choose([0])
        box.itemDoubleClicked.connect(lambda *_: top.accept())
        layout = QVBoxLayout(top)
        layout.addWidget(label(prompt, "", wrap=True))
        layout.addWidget(box, 1)
        line = QHBoxLayout()
        line.addStretch(1)
        line.addWidget(button("Cancel", top.reject, "quiet"))
        line.addWidget(button("Continue", top.accept, "primary"))
        layout.addLayout(line)
        top.resize(560, 380)
        done = top.exec() == QDialog.DialogCode.Accepted
        return box.chosen()[0] if done and box.chosen() else None

    def askopenfilename(self, title: str, initialdir=None, filetypes=(("Data files", "*.h5 *.mat"), ("All files", "*.*"))):
        """MATLAB ``uigetfile``; ``None`` when cancelled."""
        name, _ = QFileDialog.getOpenFileName(self.parent, title, str(initialdir or ""), _filter(filetypes))
        return name or None

    def asksaveasfilename(self, title: str, initialdir=None, initialfile=None, filetypes=(("JSON", "*.json"),),
                          defaultextension=".json"):
        """MATLAB ``uiputfile``; ``None`` when cancelled."""
        start = "/".join(str(p) for p in (initialdir, initialfile) if p)
        dialog = QFileDialog(self.parent, title, start, _filter(filetypes))
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setDefaultSuffix(defaultextension.lstrip("."))
        if initialfile:
            dialog.selectFile(str(initialfile))
        return dialog.selectedFiles()[0] if dialog.exec() == QDialog.DialogCode.Accepted else None

    def show_text(self, title: str, text: str) -> None:
        """Read-only text window (replaces printing to MATLAB's Command Window)."""
        top = Window(title, self.parent)
        top.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box = QPlainTextEdit(text)
        box.setReadOnly(True)
        set_kind(box, "log")
        QVBoxLayout(top).addWidget(box)
        top.resize(820, 640)
        top.show()


def canvas_of(fig):
    """A widget that shows a matplotlib Figure. It gets the keys while the mouse is over it."""
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

    class Canvas(FigureCanvasQTAgg):
        def enterEvent(self, event) -> None:
            super().enterEvent(event)
            if self.window().isActiveWindow():
                self.setFocus()

    application()
    canvas = Canvas(fig)
    canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    return canvas


def figure_window(fig, title: str, parent: QWidget | None = None, *, toolbar: bool = True) -> Window:
    """Show a matplotlib Figure in a window (attribute ``canvas``)."""
    from matplotlib.backends.backend_qtagg import NavigationToolbar2QT

    top = Window(title, parent)
    top.canvas = canvas_of(fig)
    layout = QVBoxLayout(top)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(top.canvas, 1)
    if toolbar:
        layout.addWidget(NavigationToolbar2QT(top.canvas, top))
    width, height = (int(v * fig.dpi) for v in fig.get_size_inches())
    top.fit(width, height)
    top.show()
    top.canvas.setFocus()
    return top
