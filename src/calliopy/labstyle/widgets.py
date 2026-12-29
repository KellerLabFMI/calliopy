"""The few lab widgets that Qt does not provide. Use them instead of writing new ones."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QDoubleSpinBox, QFrame, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget,
)

from .apply import refresh
from .tokens import COLOR, SIZE


class Panel(QFrame):
    """A group of controls: filled body with the title in its own strip.

    Add content with panel.body.addWidget(...) or panel.body.addLayout(...).
    """

    def __init__(self, title: str):
        super().__init__()
        self.setProperty("kind", "panel")
        title_label = QLabel(title)
        title_label.setProperty("kind", "panel-title")
        self.body = QVBoxLayout()
        self.body.setContentsMargins(SIZE["padding"], SIZE["padding"], SIZE["padding"], SIZE["padding"])
        self.body.setSpacing(SIZE["gap"])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(title_label)
        layout.addLayout(self.body)


class StatusDot(QWidget):
    """A coloured dot plus a word. The only way to show a status.

    status is one of "ok", "warning", "error", "idle", "active".
    "active" means that an activity is running, for example a recording.
    The word is always shown, so the status never depends on colour alone.
    """

    def __init__(self, status: str = "idle", text: str = ""):
        super().__init__()
        self._dot = _Dot()
        self._label = QLabel()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self._dot)
        layout.addWidget(self._label)
        self.set_status(status, text)

    def set_status(self, status: str, text: str) -> None:
        self._dot.color = QColor(COLOR[status])
        self._dot.update()
        self._label.setText(text)


class _Dot(QWidget):
    def __init__(self):
        super().__init__()
        self.color = QColor(COLOR["idle"])
        self.setFixedSize(10, 10)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self.color)
        painter.drawEllipse(0, 0, 10, 10)


class SliderWithBox(QWidget):
    """A slider with a number box. The user can drag or type an exact value.

    value_changed is sent once for every change, from the slider or the box.
    """

    value_changed = Signal(float)

    def __init__(self, minimum: float, maximum: float, value: float, step: float = 1.0, unit: str = ""):
        super().__init__()
        self._step = step
        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(round(minimum / step), round(maximum / step))
        self._box = QDoubleSpinBox()
        self._box.setRange(minimum, maximum)
        self._box.setSingleStep(step)
        self._box.setDecimals(0 if step >= 1 else 2)
        self._box.setSuffix(f" {unit}" if unit else "")
        self._box.setFixedWidth(96)
        self._box.setAlignment(Qt.AlignmentFlag.AlignRight)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(SIZE["gap"])
        layout.addWidget(self._slider)
        layout.addWidget(self._box)
        self._box.setValue(value)
        self._slider.setValue(round(value / step))
        self._slider.valueChanged.connect(self._slider_moved)
        self._box.valueChanged.connect(self._box_changed)

    def value(self) -> float:
        return self._box.value()

    def _slider_moved(self, position: int) -> None:
        self._box.setValue(position * self._step)  # triggers _box_changed

    def _box_changed(self, value: float) -> None:
        self._slider.blockSignals(True)
        self._slider.setValue(round(value / self._step))
        self._slider.blockSignals(False)
        self.value_changed.emit(value)


class ProblemStrip(QFrame):
    """A red strip for problems. It stays visible until the user acknowledges it.

    Use it for every error and every data inconsistency. Never use a message
    that disappears by itself for these.
    """

    def __init__(self):
        super().__init__()
        self.setProperty("kind", "problem")
        self._messages = []
        self._label = QLabel()
        self._label.setWordWrap(True)
        button = QPushButton("Acknowledge")
        button.clicked.connect(self.clear)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(SIZE["padding"], SIZE["gap"], SIZE["padding"], SIZE["gap"])
        layout.addWidget(self._label, 1)
        layout.addWidget(button)
        self.hide()

    def add(self, message: str) -> None:
        self._messages.append(message)
        self._label.setText("\n".join(self._messages))
        self.show()
        refresh(self)

    def clear(self) -> None:
        self._messages = []
        self.hide()
