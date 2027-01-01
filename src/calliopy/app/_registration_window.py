"""The window behind Check registration: is the registration good, and if not, fix it there.

All experiments of a site are listed at the left. Two-photon data show the shifts of all layers with their jumps, the
template, and the registered images at any place of the recording; widefield data show the image of each experiment on that of
the first one of the site. The fixes are at the right. What a fix would do is shown before anything is saved. The calculations
are in :mod:`calliopy.app._regcheck`; what takes long runs as a job of the calliopy window.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pyqtgraph
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QRadioButton,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .. import _qt as qt
from ..dataviewer._panels import ImageView, color_tables
from ..labstyle import COLOR, SIZE, Panel, ProblemStrip, StatusDot, plot_pen, set_kind
from ..protect import check_write
from ..twophoton import Averaging, read_registration, restore_registration
from ..twophoton._robust import Stopped
from . import _regcheck as rc
from ._chain import suggested
from ._dispatch import ExpResult
from ._session import CANCEL

if TYPE_CHECKING:
    from ._window import CalliopyWindow

__all__ = ["RegistrationWindow"]

log = logging.getLogger("calliopy.app")

NEW, SAVE = "New registration", "Save registration"
FIX_WIDTH = 280
LIST_WIDTH = 220
IMAGES_PART = 0.55  # of the height: the most that the images take, unless the user moves the border
BUSY_AFTER = 0.3  # s; what is faster shows no bar
HISTOGRAM_WIDTH = 90
BLINK_MS = 500
TEMPLATE, ACTIVITY, SECOND, FRAMES, OVER = (
    "Template", "Activity map", "Template, second channel", "Frames at the cursor", "Frames over the template")
AVERAGES = (1, 3, 5, 9, 15, 31)
JUMPS_NEW, JUMPS_SAVED = "Jumps of the new one", "Jumps of the saved one"
BOTH, SAVED_ONLY, NEW_ONLY = "Saved and new", "Saved, larger", "New, larger"
OVERLAY, SIDE = "One over the other", "Side by side"


def _spin(low: int, high: int, value: int, suffix: str, prefix: str = "") -> QSpinBox:
    box = QSpinBox()
    box.setRange(low, high)
    box.setValue(value)
    box.setSuffix(suffix)
    box.setPrefix(prefix)
    box.setKeyboardTracking(False)
    return box


def _line(role: str, width: float = 1, style=Qt.PenStyle.SolidLine):
    return pyqtgraph.mkPen(COLOR[role], width=width, style=style)


@dataclass
class Look:
    """What is known about a two-photon experiment. It is kept while the window is open, so that going back to it is quick."""

    stamp: tuple[int, int] | None
    """Time and size of the adata file that was read."""
    check: rc.TwoPhotonCheck
    raw: rc.RawImages | None = None
    matches: dict[int, list[float]] = field(default_factory=dict)
    frame: int = 0
    progress: float | None = None
    """How far the search for a suggestion is; None: it does not run."""
    started: bool = False
    error: str = ""
    """Why the raw files cannot be read."""
    mode: str = TEMPLATE
    """Which images are shown."""
    images: tuple[tuple[int, int], list[np.ndarray]] | None = None
    """The last ones that were read, with the frame and the number of frames averaged."""
    stopped: bool = False
    calculated: rc.NewRegistration | None = None
    """A better registration that was calculated without the window (:func:`calliopy.app.run_chain`)."""


class Tiles(QWidget):
    """Images side by side without gaps, as large as fits, in rows that are filled one after the other."""

    def __init__(self):
        super().__init__()
        self.rows: list[list[Picture]] = []
        self.gap = SIZE["gap"] // 2

    def set_rows(self, rows: list[list[Picture]]) -> None:
        self.rows = rows
        self.arrange()

    def _extra(self) -> tuple[int, int]:
        """Width and height of a tile that are not image: histogram and title."""
        first = self.rows[0][0]
        return first.histogram_width(), first.layout().itemAt(0).widget().sizeHint().height()

    def height_for(self, width: int) -> int:
        """The height at which the images fill this width."""
        if not self.rows:
            return 0
        more, title = self._extra()
        n = len(self.rows[0])
        side = (width - (n - 1) * self.gap) // n - more
        return len(self.rows) * (side + title) + (len(self.rows) - 1) * self.gap

    def arrange(self) -> None:
        if not self.rows:
            return
        more, title = self._extra()
        n, m = len(self.rows[0]), len(self.rows)
        side = max(20, min((self.width() - (n - 1) * self.gap) // n - more, (self.height() - (m - 1) * self.gap) // m - title))
        left = max(0, self.width() - n * (side + more) - (n - 1) * self.gap) // 2
        for r, row in enumerate(self.rows):
            for k, p in enumerate(row):
                p.setGeometry(left + k * (side + more + self.gap), r * (side + title + self.gap), side + more, side + title)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.arrange()


class Picture(ImageView):
    """An image in grey, or two in false color. Each kind of image keeps its contrast."""

    clicked = Signal(float, float)

    def __init__(self, title: str, square: bool = False):
        super().__init__(title, square)
        self.body.setContentsMargins(0, 0, 0, 0)
        self._area.ci.setContentsMargins(0, 0, 0, 0)
        self._kind: Any = None
        self._levels: dict[Any, tuple[float, float]] = {}
        self._grey = color_tables()["Grey"]
        self._area.scene().sigMouseClicked.connect(self._on_click)
        self._zoomed = False
        self.partners: list[Picture] = []
        """Images that show the same place: zooming and moving one of them counts for all. pyqtgraph's own links of the axes
        shift the range while the images get their size, and an image whose pixels are not square is then tiny."""
        self.view.sigRangeChangedManually.connect(lambda _: self._zoom())
        self.view.sigResized.connect(lambda _: self.fit())

    def histogram_width(self) -> int:
        return HISTOGRAM_WIDTH if self.histogram.scene() is not None else 0

    def show_histogram(self, on: bool) -> None:
        super().show_histogram(on)
        self.histogram.setFixedWidth(HISTOGRAM_WIDTH)

    def fit(self, always: bool = False) -> None:
        """The whole image, unless the user has zoomed; that ends with a double click."""
        if always:
            self._zoomed = False
        if not self._zoomed and self.values is not None:
            self.view.autoRange(padding=0)

    def _zoom(self) -> None:
        self._zoomed = True
        for p in self.partners:
            p._zoomed = True
            p.view.setRange(self.view.viewRect(), padding=0)

    def _on_click(self, event) -> None:
        if event.double():
            for p in (self, *self.partners):
                p.fit(always=True)
        elif event.button() == Qt.MouseButton.LeftButton and self.view.sceneBoundingRect().contains(event.scenePos()):
            at = self.view.mapSceneToView(event.scenePos())
            self.clicked.emit(at.x(), at.y())

    def set_title(self, title: str) -> None:
        self.layout().itemAt(0).widget().setText(title)

    def new_data(self) -> None:
        """Images of another experiment follow: the contrast is set again."""
        self._levels.clear()
        self._zoomed = False
        self._kind = None

    def show_grey(self, values: np.ndarray, kind: Any) -> None:
        if self._kind is not None and self._kind != "color":
            self._levels[self._kind] = self.levels
        if self._kind != kind:
            self.set_colors(self._grey)
        self.set_values(values)
        if self._kind != kind:
            self.set_levels(*self._levels.get(kind, rc.limits(values)))
        self._kind = kind

    def show_colors(self, values: np.ndarray) -> None:
        if self._kind not in (None, "color"):
            self._levels[self._kind] = self.levels
        self._kind = "color"
        self.image.setLookupTable(None)
        self.set_values(values)
        self.image.setLevels((0, 255))


# ---------------------------------------------------------------------------------- two-photon
class TwoPhotonPage(QWidget):
    """Shifts and images of a two-photon experiment, the suggested fix, and the old and the new registration."""

    def __init__(self, window: RegistrationWindow):
        super().__init__()
        self.window_ = window
        self.check: rc.TwoPhotonCheck | None = None
        self.look: Look | None = None
        self.marks = np.zeros((0, 0), bool)
        self.frame = 0
        self._drawn: Look | None = None
        self.match_curves: list = []
        self._own_border = False  # between images and shifts: moved by the user
        self.pictures: list[list[Picture]] = [[], []]  # saved registration, new one
        self.plots: list[pyqtgraph.PlotItem] = []
        self.cursors: list[pyqtgraph.InfiniteLine] = []
        self.now: list[list[np.ndarray] | None] = [None, None]  # images at the cursor

        # images
        self.show_box = qt.Choice()
        self.show_box.picked.connect(lambda _: self.show_mode())
        self.average = _spin(1, 500, 25, " frames")
        self.average.valueChanged.connect(lambda _: self.read_images())
        self.contrast = QCheckBox("Contrast")
        self.contrast.toggled.connect(self._show_contrast)
        self.images_state = StatusDot("idle", "")
        self.which = qt.Choice((BOTH, SAVED_ONLY, NEW_ONLY))
        self.which.setToolTip("Which registration is shown, once there is a new one")
        self.which.picked.connect(lambda _: self.place())
        images = Panel("Images")
        images.body.addLayout(qt.row(self.show_box, self.which, qt.label("Average"), self.average, self.contrast, self.images_state))
        self.tiles = Tiles()
        images.body.addWidget(self.tiles, 1)

        # shifts
        self.frame_box = _spin(1, 1, 1, "", "Frame ")
        self.frame_box.valueChanged.connect(lambda n: self.go_to(n - 1))
        self.limit = _spin(1, 1000, 10, " px")
        self.limit.valueChanged.connect(lambda _: self.mark())
        self.previous_button = qt.button("Previous jump", lambda: self.next_jump(-1))
        self.next_button = qt.button("Next jump", lambda: self.next_jump(1))
        self.whose = qt.Choice((JUMPS_NEW, JUMPS_SAVED))
        self.whose.setToolTip("Which jumps are marked, and where Previous and Next jump go. The scale is that of this registration.")
        self.whose.picked.connect(lambda _: self.mark())
        self.jumps_text = qt.label("", "numbers")
        self.normal_range = QCheckBox("Leave jumps out of the scale")
        self.normal_range.toggled.connect(lambda _: self.scale())
        shifts = Panel("Shifts (pixels) by frame: click to see the images there")
        shifts.body.addLayout(qt.row(self.frame_box, qt.label("A jump is more than"), self.limit, qt.label("from the median"),
                                     self.whose, self.jumps_text, self.previous_button, self.next_button, self.normal_range))
        self.area = pyqtgraph.GraphicsLayoutWidget()
        self.area.scene().sigMouseClicked.connect(self._clicked)
        shifts.body.addWidget(self.area, 1)
        middle = QSplitter(Qt.Orientation.Vertical)
        middle.setChildrenCollapsible(False)
        middle.setHandleWidth(SIZE["gap"])
        middle.addWidget(images)
        middle.addWidget(shifts)
        middle.setSizes([400, 500])
        middle.splitterMoved.connect(lambda *_: setattr(self, "_own_border", True))
        self.middle, self.images_panel = middle, images
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(SIZE["gap"])
        layout.addWidget(middle, 1)
        layout.addWidget(self._fixes())

    def _fixes(self) -> QWidget:
        panel = Panel("Fix")
        panel.setFixedWidth(FIX_WIDTH)
        self.verdict = StatusDot("idle", "")
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.hide()
        self.text = qt.label("", "", wrap=True)
        self.averaging = qt.Choice()
        self.averaging.setToolTip("Dim images say more together. The price: movement that is fast, or that differs between layers, is not corrected.")
        self.averaging_field = QWidget()
        inside = QVBoxLayout(self.averaging_field)
        inside.setContentsMargins(0, 0, 0, 0)
        inside.addLayout(qt.field("Find the place of an image from", self.averaging))
        self.look_button = qt.button("Look for a fix", lambda: self.window_.look_for_suggestion(self.look), "primary")
        self.calculate_button = qt.button("", self.calculate, "primary")
        self.save_button = qt.button("Save the new registration", lambda: self.window_.save_new(self.check.exp_id), "primary")
        self.discard_button = qt.button("Discard it", self.discard)
        self.undo_button = qt.button("Undo the last save", lambda: self.window_.undo(self.check.exp_id))
        self.why_not = qt.label("", wrap=True)
        for part in (self.verdict, self.bar, self.text, self.averaging_field, self.look_button, self.calculate_button, self.save_button, self.discard_button,
                     self.undo_button, self.why_not):
            panel.body.addWidget(part)
        panel.body.addWidget(qt.label("What was done to this registration"))
        self.history = QPlainTextEdit()
        self.history.setReadOnly(True)
        self.history.setMinimumHeight(130)
        set_kind(self.history, "log")
        panel.body.addWidget(self.history, 1)
        return panel

    # ------------------------------------------------------------------ another experiment
    @property
    def new(self) -> rc.NewRegistration | None:
        return self.window_.new.get(self.check.exp_id) if self.check is not None else None

    @property
    def suggestion(self) -> rc.Suggestion | None:
        return self.window_.suggestions.get(self.check.exp_id) if self.check is not None else None

    @property
    def raw(self) -> rc.RawImages | None:
        return self.look.raw if self.look is not None else None

    def _show_contrast(self, on: bool) -> None:
        for p in self._all_pictures():
            p.show_histogram(on)
        self.divide()

    def divide(self) -> None:
        """Give the images the height that they fill, and the shifts all the rest, unless the user has moved the border."""
        height = self.middle.height() - self.middle.handleWidth()
        if not self._own_border and self.tiles.rows and self.isVisible():
            other = self.images_panel.sizeHint().height() - self.tiles.sizeHint().height()
            want = self.tiles.height_for(self.tiles.width()) + max(other, self.images_panel.height() - self.tiles.height())
            want = min(want, int(IMAGES_PART * height))
            if abs(want - self.images_panel.height()) > 1:
                self.middle.setSizes([want, height - want])
        self.tiles.arrange()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        QTimer.singleShot(0, self.divide)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self.divide)

    def _all_pictures(self) -> list[Picture]:
        return [p for row in self.pictures for p in row]

    def clear(self) -> None:
        self.check = self.look = None
        self.now = [None, None]

    def show_look(self, look: Look) -> None:
        """Show an experiment, or the same one again after a fix; then the place in it stays."""
        check = look.check
        same = self.check is not None and self.check.exp_id == check.exp_id and self.check.n_frames == check.n_frames
        self.clear()
        self.check, self.look = check, look
        if len(self.pictures[0]) != check.n_layers:
            self._make_pictures(check.n_layers)
        if same:
            look.frame = self.frame
        else:
            self.frame = look.frame
            for p in self._all_pictures():
                p.new_data()
        self.history.setPlainText("\n\n".join(reversed(check.history)) or "Nothing since it was registered.")
        self.frame_box.blockSignals(True)
        self.frame_box.setRange(1, check.n_frames)
        self.frame_box.setSuffix(f" of {check.n_frames}")
        self.frame_box.setValue(self.frame + 1)
        self.frame_box.blockSignals(False)
        self.limit.blockSignals(True)
        self.limit.setValue(int(rc.jump_limit(check.dx, check.dy)))
        self.limit.blockSignals(False)
        self.averaging.set_items([])
        cached = look.images is not None and look.images[0] == (look.frame, self.average.value())
        if look.mode in (FRAMES, OVER) and not cached:  # no raw file is read only because an experiment is chosen
            look.mode = TEMPLATE
        self.show_new()

    def _make_pictures(self, n: int) -> None:
        for p in self._all_pictures():
            p.setParent(None)
            p.deleteLater()
        self.pictures = [[Picture("", square=True) for _ in range(n)] for _ in range(2)]
        for row in self.pictures:
            for p in row:
                p.setParent(self.tiles)
                p.show_histogram(self.contrast.isChecked())
                p.partners = [other for other in self._all_pictures() if other is not p]

    def show_new(self) -> None:
        """Show the saved registration, and beside it the new one if there is one."""
        new = self.new
        for row, what in zip(self.pictures, ("saved", "new"), strict=True):
            for k, p in enumerate(row):
                p.set_title(f"Layer {k + 1}" + (f", {what}" if new is not None else ""))
        self.place()
        self.now[1] = None
        if new is None:
            self.whose.set_text(JUMPS_NEW)  # for the next one
        self._draw_shifts()
        self.mark()
        self._modes()
        self.show_images()
        self.show_fix()
        self.read_images()

    def place(self) -> None:
        """Lay out the images: the saved registration above the new one, or only one of them, which is larger."""
        saved, other = self.pictures
        which = SAVED_ONLY if self.new is None else self.which.text()
        self.which.setVisible(self.new is not None)
        rows = {SAVED_ONLY: [saved], NEW_ONLY: [other]}.get(which) or (
            [saved, other] if len(saved) > 2 else [[p for pair in zip(saved, other, strict=True) for p in pair]])
        for p in self._all_pictures():
            p.setVisible(any(p in row for row in rows))
        self.tiles.set_rows(rows)
        self.divide()

    def _modes(self) -> None:
        c = self.check
        items = [TEMPLATE, *([ACTIVITY] if len(c.act_map) == c.n_layers else []),
                 *([SECOND] if len(c.template_sec) == c.n_layers else [])]
        if not self.look.error:
            items += [FRAMES, OVER]
        if self.look.mode not in items:
            self.look.mode = TEMPLATE
        self.show_box.set_items(items)
        self.show_box.set_text(self.look.mode)
        self.average.setEnabled(self.look.mode in (FRAMES, OVER))
        self.images_state.setVisible(self.look.mode in (FRAMES, OVER))

    def show_mode(self) -> None:
        """Show the kind of image that is chosen in the list."""
        if self.look is not None:
            self.look.mode = self.show_box.text()
            self._modes()
            self.show_images()
            self.read_images()

    def no_raw(self, error: Exception) -> None:
        """The raw files cannot be opened: what is in the adata file is shown all the same."""
        self.look.error = str(error)
        log.info("exp %d: the recording cannot be shown: %s", self.check.exp_id, error)
        self._modes()
        self.show_images()
        self.show_fix()

    def read_match(self, look: Look) -> None:
        """Compare images from the whole recording with the template. It goes on when another experiment is shown."""
        def work():
            for frame, values in look.raw.match(stop=lambda: look.stopped, known=set(look.matches)):
                look.matches[frame] = values

        self.window_.work(("match", id(look)), work, lambda _: self.draw_match(), lambda err: self.window_.problem("Match", err), pool="match")

    # ------------------------------------------------------------------ shifts
    def _draw_shifts(self) -> None:
        c, new, x = self.check, self.new, np.arange(1, self.check.n_frames + 1)
        shown = self.plots[0].vb.viewRange()[0] if self.plots and self._drawn is self.look else (1, max(c.n_frames, 2))
        self._drawn = self.look
        self.area.clear()
        self.plots, self.cursors, self.mark_points, self.match_curves = [], [], [], []
        legend = pyqtgraph.LegendItem(colCount=6)
        self.area.addItem(legend, row=0, col=0)
        legend.setFixedHeight(SIZE["control_height"] // 2 + 4)
        rows = c.n_layers + bool(self.look.matches or new is not None)
        for k in range(rows):
            plot = self.area.addPlot(row=k + 1, col=0)
            plot.hideButtons()
            plot.setMenuEnabled(False)
            plot.setMouseEnabled(x=True, y=False)
            plot.setLimits(xMin=1, xMax=max(c.n_frames, 2))
            plot.getAxis("left").setWidth(76)
            plot.setLabel("left", f"Layer {k + 1}" if k < c.n_layers else "Match")
            if k:
                plot.setXLink(self.plots[0])
            if k < c.n_layers:
                plot.getAxis("bottom").setStyle(showValues=k == rows - 1)
                old = ("Saved: up and down", "left and right") if new is not None else ("Up and down", "Left and right")
                for j, (d, name) in enumerate(zip((c.dx, c.dy), old, strict=True)):
                    pen = plot_pen(j)
                    if new is not None:
                        faint = pen.color()
                        faint.setAlphaF(0.4)
                        pen.setColor(faint)
                    curve = self._curve(plot, x, d[k], pen)
                    if k == 0:
                        legend.addItem(curve, name)
                if new is not None:
                    for j, (d, name) in enumerate(zip((new.dx, new.dy), ("New: up and down", "left and right"), strict=True)):
                        curve = self._curve(plot, x, d[k], plot_pen(j))
                        if k == 0:
                            legend.addItem(curve, name)
                points = pyqtgraph.ScatterPlotItem(symbol="t", size=9, pen=None, brush=QColor(COLOR["warning"]))
                plot.addItem(points, ignoreBounds=True)
                if k == 0:
                    legend.addItem(points, "Jump")
                self.mark_points.append(points)
            else:
                for faint in (True, False) if new is not None else (False,):  # saved, new
                    for j in range(c.n_layers):
                        pen = plot_pen(j)
                        color = pen.color()
                        color.setAlphaF(0.4 if faint else 1)
                        pen.setColor(color)
                        self.match_curves.append(plot.plot(pen=pen, symbol="o", symbolSize=4, symbolPen=None, symbolBrush=color))
                if c.n_layers > 1:
                    legend = plot.addLegend(offset=(10, -2), colCount=c.n_layers)
                    for j, curve in enumerate(self.match_curves[-c.n_layers :]):
                        legend.addItem(curve, f"Layer {j + 1}")
            for i, start in enumerate(c.starts[1:]):
                line = pyqtgraph.InfiniteLine(start + 0.5, pen=_line("border", 1, Qt.PenStyle.DashLine),
                                              label=f"file {i + 2}" if k == 0 else None, labelOpts={"position": 0.8, "color": COLOR["text_secondary"]})
                plot.addItem(line, ignoreBounds=True)
            cursor = pyqtgraph.InfiniteLine(self.frame + 1, movable=True, pen=_line("accent", 2))
            cursor.setZValue(10)
            cursor.sigDragged.connect(lambda line: self.go_to(round(line.value()) - 1))
            plot.addItem(cursor, ignoreBounds=True)
            self.cursors.append(cursor)
            self.plots.append(plot)
        self.plots[0].setXRange(*shown, padding=0)
        self.draw_match()

    @staticmethod
    def _curve(plot, x, y, pen):
        curve = plot.plot(x, np.ravel(y), pen=pen)
        curve.setDownsampling(auto=True, method="peak")
        curve.setClipToView(True)
        return curve

    def _marked(self) -> rc.TwoPhotonCheck | rc.NewRegistration:
        """The registration whose jumps are marked."""
        return self.new if self.new is not None and self.whose.text() == JUMPS_NEW else self.check

    def mark(self) -> None:
        """Find the jumps with the limit that is set: of the new registration if there is one, or of the saved one if that is chosen."""
        c = self.check
        if c is None:
            return
        self.whose.setVisible(self.new is not None)
        shown = self._marked()
        self.marks = rc.find_jumps(shown.dx, shown.dy, self.limit.value())
        n = int(self.marks.any(axis=0).sum())
        self.jumps_text.setText("no jumps" if not n else "1 frame" if n == 1 else f"{n} frames")
        for b in (self.previous_button, self.next_button):
            b.setEnabled(bool(self.marks.any()))
        self.scale()
        self.show_fix()

    def scale(self) -> None:
        c = self.check
        if c is None:
            return
        shown = self._marked()
        for k, plot in enumerate(self.plots[: c.n_layers]):
            keep = ~self.marks[k] if self.normal_range.isChecked() and not self.marks[k].all() else slice(None)
            values = np.concatenate([shown.dx[k][keep, 0], shown.dy[k][keep, 0]])
            low, high = min(values.min(), -1), max(values.max(), 1)
            plot.setYRange(low, high, padding=0.1)
            found = rc.runs(self.marks[k])
            self.mark_points[k].setData(found.mean(axis=1) + 0.5, np.full(len(found), low))
        for plot in self.plots[c.n_layers :]:
            plot.setYRange(0, 1, padding=0.08)

    def draw_match(self) -> None:
        """Show how well the images fit their template: of the saved registration, and of the new one if there is one."""
        if self.look is None:
            return
        new = self.new
        known = [self.look.matches.copy() or (new.matches[0] if new is not None else {}), *([new.matches[1]] if new is not None else [])]
        if not known[0]:
            return
        if not self.match_curves:  # the first values: now there is a plot for them
            self._draw_shifts()
            self.scale()
            return
        n = self.check.n_layers
        for i, matches in enumerate(known):
            found = sorted(matches.items())
            frames = np.array([f for f, _ in found]) + 1
            for k, curve in enumerate(self.match_curves[i * n : (i + 1) * n]):
                curve.setData(frames, np.array([v[k] for _, v in found]))

    # ------------------------------------------------------------------ the place in the recording
    def _show_frames(self) -> None:
        if not self.look.error and self.look.mode not in (FRAMES, OVER):
            self.look.mode = FRAMES
            self._modes()

    def _clicked(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        for plot in self.plots:
            if plot.vb.sceneBoundingRect().contains(event.scenePos()):
                self._show_frames()
                self.go_to(round(plot.vb.mapSceneToView(event.scenePos()).x()) - 1)
                return

    def go_to(self, frame: int) -> None:
        if self.check is None:
            return
        self.frame = self.look.frame = min(max(frame, 0), self.check.n_frames - 1)
        for cursor in self.cursors:
            cursor.setValue(self.frame + 1)
        self.frame_box.blockSignals(True)
        self.frame_box.setValue(self.frame + 1)
        self.frame_box.blockSignals(False)
        self.read_images()

    def next_jump(self, way: int) -> None:
        """To the middle of the next (1) or previous (-1) run of frames that jump, in any layer; round at the end."""
        middle = [int((a + b - 1) // 2) for a, b in rc.runs(self.marks.any(axis=0))] if self.check is not None else []
        if not middle:
            return
        after = [m for m in middle if (m - self.frame) * way > 0]
        self._show_frames()
        self.go_to((min(after) if way > 0 else max(after)) if after else middle[0 if way > 0 else -1])

    def read_images(self) -> None:
        """Read the images at the cursor from the raw files, if that is what is shown."""
        if self.look is None or self.look.mode not in (FRAMES, OVER):
            self.window_.drop("images")
            return
        site, new, frame, n = self.window_.site, self.new, self.frame, self.average.value()
        self.images_state.set_status("active", "Reading")

        def done(images):
            self.now = images
            self.images_state.set_status("ok", f"Frame {frame + 1}")
            self.show_images()

        def failed(err):
            if look.raw is None:
                self.no_raw(err)
                return
            self.images_state.set_status("error", "Not read")
            self.window_.problem("Images", err)

        look = self.look
        if new is None and look.images is not None and look.images[0] == (frame, n):
            self.window_.drop("images")
            done([look.images[1], None])
            return

        def read():
            if look.raw is None:
                look.raw = rc.RawImages(site, look.check)
            if look.images is None or look.images[0] != (frame, n):
                look.images = (frame, n), look.raw.images(frame, n)
            return [look.images[1], None if new is None else look.raw.images(frame, n, new.dx, new.dy)]

        self.window_.work("images", read, done, failed)

    def show_images(self) -> None:
        c, new, mode = self.check, self.new, self.look.mode if self.look is not None else TEMPLATE
        if c is None:
            return
        for row, now, of in zip(self.pictures, self.now, (c, new), strict=True):
            if of is None:
                continue

            def stored(name, of=of):
                return getattr(of, name) if of is c else of.images[name]

            for k, picture in enumerate(row):
                if mode == OVER and now is not None:
                    picture.show_colors(rc.false_color(stored("template")[k], now[k]))
                elif mode == FRAMES and now is not None:
                    picture.show_grey(now[k], TEMPLATE)
                elif mode == ACTIVITY:
                    picture.show_grey(stored("act_map")[k], ACTIVITY)
                elif mode == SECOND:
                    image = np.asarray(stored("template_sec")[k])
                    picture.show_grey(image if image.ndim == 2 else np.nanmean(image, axis=2), SECOND)
                else:
                    picture.show_grey(stored("template")[k], TEMPLATE)

    # ------------------------------------------------------------------ the fix
    def show_fix(self) -> None:
        """What is suggested, how far the calculation is, or how the new registration compares."""
        c = self.check
        if c is None:
            return
        new, s, w = self.new, self.suggestion, self.window_
        busy = w.progress.get(c.exp_id)
        part, asked = None, False  # how far it is; whether to look for a fix is up to the user
        others = [e for e in w.chosen() if e != c.exp_id]
        kinds = {"good": ("ok", "No fix needed"), "fix": ("warning", "Fix suggested"), "dim": ("warning", "Too dim to register")}
        if new is not None:
            self.verdict.set_status("warning", "New registration, not saved")
            was, now = (rc.find_jumps(x.dx, x.dy, self.limit.value()).sum(axis=1) for x in (c, new))
            lines = [f"Layer {k + 1}: match {a:.2f}, was {b:.2f}" + (f"\n   {n} frames jump, was {m}" if n or m else "")
                     for k, (b, a, n, m) in enumerate(zip(new.match[0], new.match[1], now, was, strict=True))]
            worse = [k + 1 for k, (b, a) in enumerate(zip(*new.match, strict=True)) if a < b - 0.01]
            lines += ["", "Compare the images, saved and new, at a few places. Those where the saved one jumped are under "
                      f"\u201c{JUMPS_SAVED}\u201d." if not worse else
                      f"It fits worse in layer {', '.join(map(str, worse))}: compare the images before you save it."]
            if c.has_activity:
                lines += ["", "ROIs stay where they are. Their activity has to be calculated again after saving."]
            text = "\n".join(lines)
        elif busy is not None:
            self.verdict.set_status("active", f"Calculating, {busy:.0%}" if busy else "In the list of jobs")
            part = busy
            text = "You can go on working. Nothing is saved before you have seen it."
        elif s is not None:
            self.verdict.set_status(*kinds[s.kind])
            text = s.text
        elif self.look.error:
            self.verdict.set_status("idle", "No fix possible")
            text = f"A fix needs the raw files. {self.look.error}"
        elif self.look.progress is None:
            jumps = rc.find_jumps(c.dx, c.dy, rc.jump_limit(c.dx, c.dy)).sum(axis=1)
            asked = True
            self.verdict.set_status(*(("warning", "It jumps") if jumps.any() else ("ok", "No jumps")))
            if others:
                text = "In each of the chosen experiments a fix is looked for in the raw files, and calculated where one is needed."
            elif jumps.any():
                text = "\n".join([*rc.jump_words(jumps), "", "To suggest a fix, parts of the raw files are read."])
            else:
                text = "Images that are a little off, or too dim, are only seen in the raw files. The check reads parts of them."
            set_kind(self.look_button, "primary" if jumps.any() else "")
            self.look_button.setText("Look for a fix" if jumps.any() else "Check with the raw files")
        else:
            self.verdict.set_status("active", "Looking at the recording")
            text = "Registers pieces of the whole recording a second time and compares, to find out whether a fix is needed."
            part = self.look.progress
        self.bar.setVisible(part is not None)
        self.bar.setRange(0, 100 if part else 0)  # before the first piece is done the bar only moves
        self.bar.setValue(round(100 * (part or 0)))
        self.text.setText(text)
        idle = new is None and busy is None and s is not None
        self.look_button.setVisible(asked and not others)
        if s is not None and not self.averaging.count():
            choices = [*([Averaging(False, 1)]), *(Averaging(c.n_layers > 1, n) for n in AVERAGES if n > 1 or c.n_layers > 1)]
            self._averagings = {rc.averaging_text(a) + (" (suggested)" if a == s.plan.averaging else ""): a for a in choices}
            self.averaging.set_items(list(self._averagings))
            self.averaging.set_text(next(t for t, a in self._averagings.items() if a == s.plan.averaging))
        self.averaging_field.setVisible(idle)
        why = w.why_not(c.exp_id)
        self.calculate_button.setVisible(idle or asked and bool(others))
        self.calculate_button.setText(f"Calculate for {len(others) + 1} experiments" if others else
                                      "Calculate the new registration" if idle and s.kind == "fix" else "Calculate a new one anyway")
        set_kind(self.calculate_button, "primary" if others or idle and s.kind == "fix" else "")
        self.save_button.setVisible(new is not None)
        self.save_button.setEnabled(not why)
        self.discard_button.setVisible(new is not None)
        self.undo_button.setVisible(c.exp_id in w.before and new is None)
        self.undo_button.setEnabled(not why)
        self.why_not.setText(why if new is not None or c.exp_id in w.before else "")

    def calculate(self) -> None:
        text = self.averaging.text()
        self.window_.calculate(self.window_.chosen(), None if not text or text.endswith("(suggested)") else self._averagings[text])

    def discard(self) -> None:
        self.window_.new.pop(self.check.exp_id, None)
        self.show_new()
        self.window_.show_words()


# ---------------------------------------------------------------------------------- widefield
class WidefieldPage(QWidget):
    """The image of an experiment on that of the first one of its site, and a new registration, automatic or by hand."""

    def __init__(self, window: RegistrationWindow):
        super().__init__()
        self.window_ = window
        self.check: rc.WidefieldCheck | None = None
        self.points: list[list[tuple[float, float] | None]] = []  # pairs (fixed, moving), 1-based x, y
        self.targets: list[pyqtgraph.TargetItem] = []
        self._phase = False
        self._images: dict[Any, tuple[np.ndarray, np.ndarray]] = {}  # of the shown pair, calculated in a thread
        self._fit_images = False  # when they are there

        self.show_box = qt.Choice((OVERLAY, "Blink", SIDE))
        self.show_box.picked.connect(lambda _: self.draw())
        self.which = qt.Choice(("New", "Saved", "Not registered"))
        self.which.picked.connect(lambda _: self.draw())
        self.channel = qt.Choice()
        self.channel.picked.connect(lambda _: self.show_pair())
        self.vessels = QCheckBox("Even out the light")
        self.vessels.setChecked(True)
        self.vessels.toggled.connect(lambda _: self.draw())
        self.contrast = QCheckBox("Contrast")
        self.left, self.right = Picture(""), Picture("")
        self.contrast.toggled.connect(lambda on: [p.show_histogram(on) for p in (self.left, self.right)])
        self.channel_label = qt.label("Channel")
        self.match_text = qt.label("", "numbers")
        images = Panel("Images")
        images.body.addLayout(qt.row(self.show_box, qt.label("Registration"), self.which, self.channel_label, self.channel,
                                     self.vessels, self.contrast, self.match_text))
        line = QHBoxLayout()
        line.setSpacing(SIZE["gap"])
        line.addWidget(self.left)
        line.addWidget(self.right)
        images.body.addLayout(line, 1)
        self.left.clicked.connect(lambda x, y: self._clicked(0, x, y))
        self.right.clicked.connect(lambda x, y: self._clicked(1, x, y))
        self.lines = []
        for p in (self.left, self.right):  # the same place in both images
            pair = [pyqtgraph.InfiniteLine(angle=a, pen=_line("accent")) for a in (90, 0)]
            for item in pair:
                item.hide()
                p.view.addItem(item, ignoreBounds=True)
            self.lines.append(pair)
            p._area.scene().sigMouseMoved.connect(lambda at, p=p: self._mouse(p, at))

        self.automatic, self.by_hand = QRadioButton("Automatic"), QRadioButton("By hand")
        self.automatic.setChecked(True)
        self.by_hand.toggled.connect(self._set_by_hand)
        self.try_button = qt.button("Calculate the new registration", self.try_again)
        auto = QWidget()
        column = QVBoxLayout(auto)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(qt.label("Registers the two images again in several ways, with more or less of the border left out and for "
                                  "small and large shifts, and shows the best result.", wrap=True))
        column.addWidget(self.try_button)
        column.addStretch(1)
        hand = QWidget()
        column = QVBoxLayout(hand)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(qt.label("Click a place in the left image, then the same place in the right one, such as a branch of a vessel. "
                                  "Two places are enough, more are better. Points can be dragged.", wrap=True))
        self.points_text = qt.label("", "")
        self.remove_button = qt.button("Remove the last point", self.remove_point)
        column.addWidget(self.points_text)
        column.addWidget(self.remove_button)
        column.addStretch(1)
        self.settings = QStackedWidget()
        self.settings.addWidget(auto)
        self.settings.addWidget(hand)
        self.settings.setFixedHeight(230)
        self.panel = panel = Panel("Fix")
        panel.setFixedWidth(FIX_WIDTH)
        for part in (self.automatic, self.by_hand, self.settings):
            panel.body.addWidget(part)
        self.result_text = qt.label("", "", wrap=True)
        self.save_button = qt.button("Save the new registration", self.save, "primary")
        self.discard_button = qt.button("Discard it", self.discard)
        for part in (self.result_text, self.save_button, self.discard_button):
            panel.body.addWidget(part)
        panel.body.addStretch(1)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(SIZE["gap"])
        layout.addWidget(images, 1)
        layout.addWidget(panel)
        self._blink = QTimer(self)
        self._blink.setInterval(BLINK_MS)
        self._blink.timeout.connect(self._turn)

    # ------------------------------------------------------------------ what is shown
    @property
    def pair(self) -> rc.WidPair | None:
        k = self.channel.currentIndex()
        return self.check.pairs[k] if self.check is not None and 0 <= k < len(self.check.pairs) else None

    @property
    def new(self) -> rc.Candidate | None:
        return self.window_.candidates.get((self.check.exp_id, self.pair.suffix)) if self.pair is not None else None

    def clear(self) -> None:
        self._blink.stop()
        self.window_.drop("align")
        self._images = {}
        self.check = None

    def show_check(self, check: rc.WidefieldCheck) -> None:
        self.check = check
        names = [p.name for p in check.pairs]
        self.channel.set_items(names)
        if names and self.channel.text() not in names:
            self.channel.set_text(names[0])
        several = len(names) > 1
        self.channel.setVisible(several)
        self.channel_label.setVisible(several)
        self.show_pair()

    def show_pair(self) -> None:
        self.points = []
        self.window_.drop("align")
        self._images = {}
        for p in (self.left, self.right):
            p.new_data()
            p.image.clear()  # not the images of another experiment until these are there
            p.set_title("")
        self._fit_images = True
        self.which.set_text("New" if self.new is not None else "Saved")
        self.draw()

    def _aligned(self, tform: np.ndarray | None) -> tuple[np.ndarray, np.ndarray] | None:
        """The two images after ``tform``; None if they are not there yet: then a thread calculates them, and they are drawn after that."""
        pair, vessels = self.pair, self.vessels.isChecked()
        key = vessels, None if tform is None else tform.tobytes()
        if key in self._images:
            return self._images[key]

        def done(images):
            while len(self._images) >= 6:  # each place marked by hand gives another one
                del self._images[next(iter(self._images))]
            self._images[key] = images
            self.draw()

        self.window_.work("align", lambda: rc.aligned(pair, tform, vessels=vessels), done,
                          lambda err: self.window_.problem("Images", err), pool="look")
        return None

    def _fit_once(self) -> None:
        if self._fit_images:
            self._fit_images = False
            for p in (self.left, self.right):
                p.fit(always=True)

    def _set_by_hand(self, on: bool) -> None:
        self.settings.setCurrentIndex(int(on))
        self.points = []
        if on:
            self.show_box.set_text(SIDE)
        self.draw()

    def _turn(self) -> None:
        self._phase = not self._phase
        self.draw()

    def draw(self) -> None:
        check, pair = self.check, self.pair
        if check is None:
            return
        mode = self.show_box.text()
        self.panel.setEnabled(pair is not None)
        if pair is None:
            self._blink.stop()
            self.right.hide()
            self.left.set_title(f"Exp {check.exp_id}, the first of its site: the others are registered to it")
            self.left.show_grey(check.image, "image")
            self.match_text.setText("")
            self.result_text.setText("There is nothing to register here.")
            self._draw_points()
            self._fit_once()
            return
        marking = self.by_hand.isChecked() and mode == SIDE
        which = "Not registered" if marking else self.which.text()
        if which == "New" and self.new is None:
            which = "Saved"
        tform = {"New": self.new.tform if self.new else None, "Saved": pair.tform, "Not registered": None}[which]
        self._state()
        images = self._aligned(tform)
        if images is None:  # they are drawn when they are there
            return
        fixed, moving = images
        name = f"Exp {check.exp_id}" + (f", {pair.name}" if pair.suffix else "")
        kind = self.vessels.isChecked()
        self._blink.stop() if mode != "Blink" else self._blink.start() if not self._blink.isActive() else None
        self.right.setVisible(mode == SIDE)
        if mode == OVERLAY:
            self.left.set_title(f"{pair.fixed_name} in magenta, {name} in green")
            self.left.show_colors(rc.false_color(fixed, moving))
        elif mode == SIDE or not self._phase:
            self.left.set_title(pair.fixed_name)
            self.left.show_grey(fixed, ("fixed", kind))
        else:
            self.left.set_title(name)
            self.left.show_grey(moving, ("moving", kind))
        if mode == SIDE:
            self.right.set_title(name + (", not registered" if tform is None else ", registered"))
            self.right.show_grey(moving, ("moving", kind))
        self.left.partners, self.right.partners = ([], []) if marking else ([self.right], [self.left])  # if they show the same place
        value = {"New": self.new.similarity if self.new else np.nan, "Saved": pair.similarity}.get(which, np.nan)
        self.match_text.setText("" if np.isnan(value) else f"Match {value:.2f}")
        self._draw_points()
        self._fit_once()

    def _state(self) -> None:
        pair, new, why = self.pair, self.new, self.window_.why_not(self.check.exp_id)
        saved = "no value" if np.isnan(pair.similarity) else f"{pair.similarity:.2f}"
        lines = [f"Saved: match {saved}" + (" (failed)" if pair.status == "FAILED" else "")]
        lines.append(f"New: match {new.similarity:.2f}, not saved" if new else "New: none yet")
        if new is not None and new.similarity < 0.5:
            lines.append("Below 0.5: look closely before you save it.")
        self.result_text.setText(why or "\n".join(lines))
        self.save_button.setEnabled(new is not None and not why)
        self.discard_button.setEnabled(new is not None)
        ids = self.window_.chosen()
        self.try_button.setEnabled(not self.window_.waits("try"))
        self.try_button.setText(f"Calculate for {len(ids)} experiments" if len(ids) > 1 else "Calculate the new registration")
        done = sum(None not in p for p in self.points)
        self.points_text.setText(f"{done} place{'' if done == 1 else 's'} in both images")
        self.remove_button.setEnabled(bool(self.points))

    def _mouse(self, picture: Picture, at) -> None:
        inside = self.right.isVisible() and picture.view.sceneBoundingRect().contains(at)
        if inside:
            place = picture.view.mapSceneToView(at)
        for pair in self.lines:
            for item, value in zip(pair, (place.x(), place.y()) if inside else (0, 0)):
                item.setVisible(inside and not self.by_hand.isChecked())
                item.setValue(value)

    # ------------------------------------------------------------------ by hand
    def _clicked(self, side: int, x: float, y: float) -> None:
        if self.pair is None or not self.by_hand.isChecked() or self.show_box.text() != SIDE:
            return
        h, w = (self.pair.fixed, self.pair.moving)[side].shape
        if not (0 <= x <= w and 0 <= y <= h):
            return
        waiting = next((p for p in self.points if p[side] is None), None)
        if waiting is None:
            waiting = [None, None]
            self.points.append(waiting)
        waiting[side] = (x + 0.5, y + 0.5)  # pixel 1 of MATLAB is from 0 to 1 here
        self._fit()

    def remove_point(self) -> None:
        if self.points:
            self.points.pop()
            self._fit()

    def _fit(self) -> None:
        both = [p for p in self.points if None not in p]
        key = self.check.exp_id, self.pair.suffix
        if len(both) >= 2:
            try:
                self.window_.candidates[key] = rc.from_points(self.pair, *zip(*both))
                self.which.set_text("New")
            except (ValueError, np.linalg.LinAlgError) as err:  # two points at the same place
                self.window_.candidates.pop(key, None)
                self.window_.problem("By hand", err)
        elif self.new is not None and self.new.kind == "manual":
            self.window_.candidates.pop(key, None)
        self.draw()
        self.window_.show_words()

    def _draw_points(self) -> None:
        for target in self.targets:
            target.getViewBox().removeItem(target)
        self.targets = []
        if not self.by_hand.isChecked() or self.show_box.text() != SIDE:
            return
        for k, places in enumerate(self.points):
            for side, place in enumerate(places):
                if place is None:
                    continue
                target = pyqtgraph.TargetItem((place[0] - 0.5, place[1] - 0.5), size=16, symbol="crosshair", pen=plot_pen(k),
                                              label=str(k + 1), labelOpts={"color": plot_pen(k).color(), "offset": (12, 0)})
                target.sigPositionChangeFinished.connect(lambda t, k=k, side=side: self._dragged(k, side, t))
                (self.left, self.right)[side].view.addItem(target, ignoreBounds=True)
                self.targets.append(target)

    def _dragged(self, k: int, side: int, target) -> None:
        at = target.pos()
        self.points[k][side] = (at.x() + 0.5, at.y() + 0.5)
        QTimer.singleShot(0, self._fit)  # the point that was dragged is drawn again: not while it tells

    # ------------------------------------------------------------------ automatic, save
    def try_again(self) -> None:
        """Register the chosen experiments again, without saving."""
        site, ids = self.window_.site, self.window_.chosen()

        def stop():
            return not self.window_._open

        def work():
            found, errors = {}, []
            for e in ids:
                try:
                    check = rc.load_check(site, e)
                    for pair in getattr(check, "pairs", []):
                        found[e, pair.suffix] = rc.register_again(pair, stop=stop)
                except Stopped:
                    break
                except Exception as err:  # noqa: BLE001 - the others can still be registered
                    errors.append((e, err))
            return found, errors

        def done(result):
            found, errors = result
            for e, err in errors:
                self.window_.problem(f"Exp {e}", err)
            self.window_.candidates.update(found)
            self.which.set_text("New")
            if self.show_box.text() == SIDE:
                self.show_box.set_text(OVERLAY)
            self.window_.set_state("ok", "Ready")
            self.draw()
            self.window_.show_words()

        self.window_.set_state("active", "Registering")
        self.window_.work("try", work, done, lambda err: self.window_.problem("Try", err), pool="look")
        self.draw()

    def discard(self) -> None:
        self.window_.candidates.pop((self.check.exp_id, self.pair.suffix), None)
        self.points = []
        self.draw()
        self.window_.show_words()

    def save(self) -> None:
        self.window_.save_candidates(self.check.exp_id)


# ---------------------------------------------------------------------------------- window
class RegistrationWindow(qt.Window):
    """Check the registration of experiments and fix it; see the text of the module.

    ``owner``: the calliopy window, whose list of jobs runs the fixes. ``exp_ids``: the selected experiments; all
    of their sites are listed. ``suggestions`` holds what was found out about two-photon registrations, ``new`` the new ones and
    ``candidates`` the widefield transforms that are not saved, and ``before`` what saving has replaced, for Undo.
    """

    def __init__(self, owner: CalliopyWindow, exp_ids: list[int]):
        super().__init__("Check registration")
        self.owner, self.site = owner, owner.session.site
        self.dialogs = owner.dialogs if owner._fake_dialogs() else qt.Dialogs(self)
        self.entries: list[rc.Entry] = []
        self.words: dict[int, tuple[str, str]] = {}
        self.suggestions: dict[int, rc.Suggestion] = {}
        self.new: dict[int, rc.NewRegistration] = {}
        self.kept: dict[int, rc.NewRegistration] = {}  # of these, those that are in a file and are not lost with the window
        self.progress: dict[int, float] = {}  # calculations in the list of jobs
        self.before: dict[int, dict] = {}
        self.candidates: dict[tuple[int, str], rc.Candidate] = {}
        self.current: int | None = None
        self.ask_first = True  # before new registrations are thrown away
        self._held: set[int] = set()  # experiments in the list of jobs
        self._shown_progress: tuple = ()
        self.looks: dict[int, Look] = {}
        self._busy_since: float | None = None
        self._pools = {name: ThreadPoolExecutor(n, f"check-registration-{name}") for name, n in (("read", 1), ("look", 8), ("match", 1))}
        self._waiting: dict[Any, tuple[Future, Callable, Callable]] = {}

        self.title_text = qt.label("", "")
        self.state = StatusDot("ok", "Ready")
        bar = QFrame()
        set_kind(bar, "bar")
        line = QHBoxLayout(bar)
        line.addWidget(self.title_text)
        line.addStretch(1)
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)  # it moves as long as it is there
        self.busy.setTextVisible(False)
        self.busy.setFixedWidth(120)
        kept = self.busy.sizePolicy()
        kept.setRetainSizeWhenHidden(True)
        self.busy.setSizePolicy(kept)
        self.busy.hide()
        line.addWidget(self.busy)
        line.addWidget(self.state)
        self.problems = ProblemStrip()
        self.problems.findChild(QLabel).setTextFormat(Qt.TextFormat.PlainText)
        self.list = qt.TextList(several=True)
        self.list.changed.connect(self._selected)
        side = Panel("Experiments of the site")
        side.body.addWidget(self.list, 1)
        side.body.addWidget(qt.label("Choose several to fix them together. The first one is shown.", wrap=True))
        self.two_photon, self.widefield = TwoPhotonPage(self), WidefieldPage(self)
        self.nothing = qt.label("", "", wrap=True)
        self.nothing.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pages = QStackedWidget()
        for page in (self.nothing, self.two_photon, self.widefield):
            self.pages.addWidget(page)
        split = QSplitter()
        split.setChildrenCollapsible(False)
        split.setHandleWidth(SIZE["gap"])
        split.addWidget(side)
        split.addWidget(self.pages)
        split.setStretchFactor(1, 1)
        split.setSizes([LIST_WIDTH, 1900 - LIST_WIDTH])
        content = QVBoxLayout()
        content.setContentsMargins(*[SIZE["gap"]] * 4)
        content.setSpacing(SIZE["gap"])
        content.addWidget(self.problems)
        content.addWidget(split, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(bar)
        layout.addLayout(content, 1)
        for key, act in (("N", lambda: self.two_photon.next_jump(1)), ("P", lambda: self.two_photon.next_jump(-1)),
                         ("Left", lambda: self._step(-1)), ("Right", lambda: self._step(1)),
                         ("Shift+Left", lambda: self._step(-100)), ("Shift+Right", lambda: self._step(100))):
            QShortcut(QKeySequence(key), self, act)
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self.poll)
        self._timer.start()
        self.fit(1900, 1080)
        self.open(exp_ids)

    # ------------------------------------------------------------------ work beside the window
    def work(self, key: Any, fn: Callable[[], Any], done: Callable[[Any], None], failed: Callable[[Exception], None], *,
             pool: str = "read") -> None:
        """Run ``fn`` in a thread, then ``done(result)`` or ``failed(error)`` here. A newer one with the same ``key`` replaces it."""
        self.drop(key)
        if not self.owner.threaded:
            try:
                result = fn()
            except Exception as err:  # noqa: BLE001 - shown
                failed(err)
            else:
                done(result)
            return
        self._waiting[key] = self._pools[pool].submit(fn), done, failed

    def waits(self, key: Any) -> bool:
        """This work has not finished."""
        return key in self._waiting

    def drop(self, key: Any) -> None:
        """The result of this work is not wanted any more."""
        old = self._waiting.pop(key, None)
        if old is not None:
            old[0].cancel()

    def poll(self) -> None:
        """Take over what the threads have finished."""
        for key, (future, done, failed) in list(self._waiting.items()):
            if not future.done() or self._waiting.get(key, (None,))[0] is not future:
                continue
            del self._waiting[key]
            if future.cancelled():
                continue
            err = future.exception()
            if err is None:
                done(future.result())
            else:
                failed(err)
        look = self.two_photon.look
        if look is not None and ("match", id(look)) in self._waiting:
            self.two_photon.draw_match()
        reading = any(key in self._waiting for key in ("open", "show", "images", "save", "align", "try"))
        self._busy_since = (self._busy_since or time.monotonic()) if reading else None
        self.busy.setVisible(reading and time.monotonic() - self._busy_since > BUSY_AFTER)
        progress = {e: round(f, 2) for e, f in self.progress.items()}, {e: round(x.progress, 2) for e, x in self.looks.items() if x.progress is not None}
        if progress != self._shown_progress:
            self._shown_progress = progress
            self.two_photon.show_fix()
            self.show_words()

    def problem(self, what: str, err: Exception) -> None:
        """An error that stays until it is acknowledged."""
        log.error("Check registration, %s: %s", what, err, exc_info=err)
        self.problems.add(f"{what}: {err}")
        self.set_state("error", "Problem")

    def set_state(self, status: str, text: str) -> None:
        self.state.set_status(status, text)

    # ------------------------------------------------------------------ list
    def open(self, exp_ids: list[int]) -> None:
        """List the sites of these experiments and show the first of them."""
        self.set_state("active", "Reading")
        site, ids = self.site, [int(e) for e in exp_ids]

        def done(entries):
            self.entries = entries
            self.words = {}
            self.show_words()
            rows = [k for k, e in enumerate(entries) if e.exp_id in ids]
            self.list.choose(rows)
            self.current = None
            self.show_exp(ids[0])
            self._read_words([e.exp_id for e in entries])

        self.work("open", lambda: rc.site_entries(site, ids), done, lambda err: self.problem("ExpLog", err))

    def _read_words(self, ids: list[int]) -> None:
        """How good each registration is, for the list. What is read from the adata files is kept, so that each experiment is shown at once when it is chosen."""
        words = self.words

        def one(e):
            try:
                return self._load(e)
            except Exception as err:  # noqa: BLE001 - said when the experiment is chosen
                log.warning("exp %d: %s", e, err)
                return None

        def next_one(left):
            left = [e for e in left if e not in words]
            if not left:
                return
            e = left[0]

            def done(found):
                look = found if isinstance(found, Look) else None
                if look is not None:
                    self.looks.setdefault(e, look)
                words.setdefault(e, ("cannot be read", "error") if found is None else rc.summary(found if look is None else look.check))
                self.show_words()
                next_one(left[1:])

            self.work("words", lambda: one(e), done, lambda err: self.problem(f"Exp {e}", err))

        next_one(ids)

    def _load(self, exp_id: int) -> Any:
        """The registration in an adata file: a :class:`Look` if it is two-photon, the one that is known if the file is still the same."""
        path, known = self.site.adata_path(exp_id), self.looks.get(exp_id)
        stat = path.stat() if path.is_file() else None
        stamp = None if stat is None else (stat.st_mtime_ns, stat.st_size)
        if known is not None and stamp == known.stamp:
            return known
        check = rc.load_check(self.site, exp_id)
        return Look(stamp, check, calculated=suggested(self.site, exp_id)) if isinstance(check, rc.TwoPhotonCheck) else check

    def show_words(self) -> None:
        """The list, with the state of each experiment."""
        held = self.owner.jobs.held([e.exp_id for e in self.entries])
        new = {e for e, _ in self.candidates} | set(self.new)
        looking = {e: f"looking, {x.progress:.0%}" for e, x in self.looks.items() if x.progress is not None}
        states = [("in the jobs", "active") if e.exp_id in held else ("new, not saved", "warning") if e.exp_id in new else
                  (looking[e.exp_id], "active") if e.exp_id in looking else self._word(e.exp_id) if e.exp_id in self.suggestions else
                  self.words.get(e.exp_id, ("", "")) for e in self.entries]
        rows = self.list.chosen()
        self.list.fill([f"{e.exp_id}  {e.comment}" for e in self.entries], states)
        self.list.choose(rows)

    def _word(self, exp_id: int) -> tuple[str, str]:
        """The state of an experiment that was looked at."""
        jumps, kind = self.words.get(exp_id, ("", "")), self.suggestions[exp_id].kind
        return ("too dim", "warning") if kind == "dim" else ("fix suggested", "warning") if kind == "fix" and jumps[1] == "ok" else jumps

    def chosen(self) -> list[int]:
        """The chosen experiments, the shown one first."""
        ids = [self.entries[k].exp_id for k in self.list.chosen() if k < len(self.entries)]
        return [*([self.current] if self.current is not None else []), *(e for e in ids if e != self.current)]

    def _selected(self) -> None:
        ids = [self.entries[k].exp_id for k in self.list.chosen()]
        if ids and self.current not in ids:
            self.show_exp(ids[0])
        elif self.pages.currentWidget() is self.two_photon:
            self.two_photon.show_fix()
        elif self.pages.currentWidget() is self.widefield:
            self.widefield.draw()

    def _step(self, n: int) -> None:
        if self.pages.currentWidget() is self.two_photon:
            self.two_photon.go_to(self.two_photon.frame + n)

    # ------------------------------------------------------------------ the shown experiment
    def why_not(self, exp_id: int) -> str:
        """Why the adata file of an experiment cannot be changed now; empty if it can."""
        held = self.owner.jobs.held([exp_id])
        if held:
            return f"In the list of jobs: {held[exp_id]}. Wait until it is done."
        try:
            check_write(self.site.adata_path(exp_id))
        except PermissionError as err:
            return f"This registration cannot be changed: {err}"
        return ""

    def show_exp(self, exp_id: int) -> None:
        self.current = exp_id
        entry = next((e for e in self.entries if e.exp_id == exp_id), None)
        self.title_text.setText(f"Exp {exp_id}" + (f"  {entry.comment}" if entry and entry.comment else ""))
        self.setWindowTitle(f"Exp {exp_id} - Check registration")
        self.set_state("active", "Reading")

        def done(found):
            look = found if isinstance(found, Look) else None
            known = self.looks.get(exp_id)
            if known is not None and known is not look:
                if look is not None and look.stamp == known.stamp:  # it was read twice at the same time
                    look = known
                else:  # the file was changed
                    self.forget(exp_id)
            check = found if look is None else look.check
            if look is not None:
                self.looks[exp_id] = look
                if look.calculated is not None:
                    self.new.setdefault(exp_id, look.calculated)
                    self.kept[exp_id], look.calculated = self.new[exp_id], None
            self.set_state(*(("active", "Registering") if self.waits("try") else ("ok", "Ready")))
            self.words[exp_id] = rc.summary(check)
            page = {rc.TwoPhotonCheck: self.two_photon, rc.WidefieldCheck: self.widefield}.get(type(check))
            for other in (self.two_photon, self.widefield):
                if other is not page:
                    other.clear()
            if page is None:
                self.nothing.setText(check.reason)
                self.pages.setCurrentWidget(self.nothing)
            else:
                self.pages.setCurrentWidget(page)
                page.show_check(check) if look is None else page.show_look(look)
            self.show_words()

        def failed(err):
            for page in (self.two_photon, self.widefield):
                page.clear()
            self.nothing.setText("The registration of this experiment cannot be shown.")
            self.pages.setCurrentWidget(self.nothing)
            self.problem(f"Exp {exp_id}", err)

        self.work("show", lambda: self._load(exp_id), done, failed)

    def forget(self, exp_id: int) -> None:
        """What was found out about a registration that is another one now."""
        self.suggestions.pop(exp_id, None)
        look = self.looks.pop(exp_id, None)
        if look is not None:
            look.stopped = True

    def look_for_suggestion(self, look: Look) -> None:
        """Find out in a thread whether a two-photon experiment needs a fix. It goes on when another experiment is shown, but pauses
        while something is read or calculated for that one, or a new registration is calculated."""
        if look.progress is not None:
            return
        e, site, look.progress = look.check.exp_id, self.site, 0.0
        self.two_photon.show_fix()
        log.info("exp %d: looking for a fix in parts of the recording", e)

        def stop():
            while not look.stopped:
                shown = self.looks.get(self.current)
                if shown is look:
                    break
                looking = shown is not None and shown.progress is not None and shown.started
                if not (looking or self.progress or any(key in self._waiting for key in ("show", "images", "save"))):
                    break
                time.sleep(0.05)
            return look.stopped

        def work():
            look.started = True
            stop()
            if look.raw is None:
                look.raw = rc.RawImages(site, look.check, purpose="to look for a fix")
            return rc.suggest(site, look.check, source=look.raw.source, stop=stop, progress=lambda f: setattr(look, "progress", f))

        def end():
            look.progress, look.started = None, False
            shown = self.looks.get(e) is look and self.current == e and self.two_photon.look is look
            self.show_words()
            if shown:
                self.two_photon.show_fix()

        def done(result):
            if self.looks.get(e) is look:
                self.suggestions[e] = result
                self.two_photon.read_match(look)
            end()

        def failed(err):
            if not isinstance(err, Stopped):
                if look.raw is None:
                    look.error = str(err)
                    if self.two_photon.look is look:
                        self.two_photon.no_raw(err)
                else:
                    self.problem(f"Exp {e}, suggestion", err)
            end()

        self.work(("suggestion", id(look)), work, done, failed, pool="look")

    def changed(self, exp_ids: list[int]) -> None:
        """Adata files were changed: read them again."""
        for e in exp_ids:
            self.words.pop(e, None)
            self.forget(e)
        self.show_words()
        if self.current in exp_ids:
            self.show_exp(self.current)
        self._read_words([e for e in exp_ids if any(e == entry.exp_id for entry in self.entries)])

    def jobs_changed(self) -> None:
        """The list of jobs is another one: what has left it may have a new registration."""
        held = set(self.owner.jobs.held([e.exp_id for e in self.entries]))
        done, new, self._held = (self._held | set(self.progress)) - held, held - self._held, held
        if done & set(self.new) or done & set(self.progress):  # a new registration was calculated: nothing was written
            for e in done:
                self.progress.pop(e, None)
            self.show_words()
            if self.current in done and self.pages.currentWidget() is self.two_photon:
                self.two_photon.show_new()
        elif done:
            self.changed(sorted(done))
        elif new:
            self.show_words()
            self._selected()

    # ------------------------------------------------------------------ fixes
    def calculate(self, exp_ids: list[int], averaging: Averaging | None = None) -> None:
        """Put the calculation of new two-photon registrations into the jobs. They are kept here, not saved.

        ``averaging``: for all of them; None: what is suggested for each. Those of several that are good are left as they are.
        """
        if self.owner.in_jobs(NEW, exp_ids):
            return
        site, several = self.site, len(exp_ids) > 1
        self.progress.update(dict.fromkeys(exp_ids, 0.0))

        def stop():
            return not self._open

        def run(e):
            check = rc.load_check(site, e)
            if not isinstance(check, rc.TwoPhotonCheck):
                log.info("exp %d: %s", e, getattr(check, "reason", "no two-photon data"))
                return []
            site.check_channels(e)
            try:
                found = self.suggestions.get(e) or rc.suggest(site, check, stop=stop)
                self.suggestions[e] = found
                if several and found.kind != "fix" and averaging is None:
                    log.info("exp %d: no new registration. %s", e, found.text)
                    return []
                self.new[e] = rc.register_robust(site, check, found.plan, averaging, stop=stop,
                                                 progress=lambda f: self.progress.__setitem__(e, f))
            except Stopped:
                log.info("exp %d: the window was closed, the new registration was not calculated", e)
                return []
            return [ExpResult(e, (), None, None)]

        self.owner.add_job(NEW, "new registration", exp_ids, run)

    def save_new(self, exp_id: int) -> None:
        """Write the new two-photon registration of an experiment into its adata file."""
        new, path = self.new.get(exp_id), self.site.adata_path(exp_id)
        if new is None or self.owner.in_jobs(SAVE, [exp_id]):
            return

        def save():
            check_write(path)
            old = read_registration(path)
            rc.save_registration(path, new)
            return old

        def saved(old):
            self.before[exp_id] = old
            self.new.pop(exp_id, None)
            self._after_saving(SAVE, exp_id)

        self.set_state("active", "Saving")
        self.work("save", save, saved, lambda err: self._not_saved(SAVE, [exp_id], err))

    def undo(self, exp_id: int) -> None:
        """Put back the registration that was replaced by the last one that was saved."""
        old, path, title = self.before.get(exp_id), self.site.adata_path(exp_id), "Undo registration"
        if old is None or self.owner.in_jobs(title, [exp_id]):
            return

        def back():
            check_write(path)
            restore_registration(path, old)

        def done(_):
            self.before.pop(exp_id, None)
            self._after_saving(title, exp_id)

        self.set_state("active", "Saving")
        self.work("save", back, done, lambda err: self._not_saved(title, [exp_id], err))

    def _after_saving(self, title: str, exp_id: int) -> None:
        self.set_state("ok", "Saved")
        self._tell_saved(title, [exp_id], "saved")
        self.changed([exp_id])
        self.owner.offer_activity([exp_id], self.dialogs)

    def _not_saved(self, title: str, ids: list[int], err: Exception) -> None:
        self._tell_saved(title, ids, "NOT FINISHED", err)
        self.problem(title, err)
        self.changed(ids)

    def save_candidates(self, exp_id: int) -> None:
        """Write the new widefield registration of an experiment, all its channels, into the adata file."""
        new, title = {k: v for k, v in self.candidates.items() if k[0] == exp_id}, SAVE
        ids = sorted({e for e, _ in new})
        if not ids or self.owner.in_jobs(title, ids):
            return
        site = self.site

        def look():
            out = []
            for e in ids:
                check_write(site.adata_path(e))
                if getattr(rc.load_check(site, e), "has_rois", False):
                    out.append(e)
            return out

        def ask(with_rois):
            self.set_state("ok", "Ready")
            if with_rois and self.dialogs.questdlg(
                    title, f"The ROIs in exp {', '.join(map(str, with_rois))} belong to the old registration. They are deleted, "
                           "with their activity, when the new one is saved.", ["Save and delete ROIs", CANCEL], CANCEL) != "Save and delete ROIs":
                return
            self.set_state("active", "Saving")
            self.work("save", save, saved, lambda err: self._not_saved(title, ids, err))

        def save():
            for (e, suffix), candidate in new.items():
                rc.save_candidate(site.adata_path(e), suffix, candidate)

        def saved(_):
            self.set_state("ok", "Saved")
            self._tell_saved(title, ids, "saved")
            for key in new:
                self.candidates.pop(key, None)
            self.changed(ids)

        self.set_state("active", "Looking for ROIs")
        self.work("save", look, ask, lambda err: self.problem(title, err))

    def _tell_saved(self, title: str, ids: list[int], state: str, err: Exception | None = None) -> None:
        self.owner.note_action(title, ids, state=state, error=err)

    # ------------------------------------------------------------------ end
    def closeEvent(self, event) -> None:
        unsaved = sorted({e for e, new in self.new.items() if new is not self.kept.get(e)} | {e for e, _ in self.candidates})
        if unsaved and self._open and self.ask_first and self.dialogs.questdlg(
                "Check registration", f"The new registration of exp {', '.join(map(str, unsaved))} is not saved. Close the window without "
                                      "saving it?", ["Close without saving", CANCEL], CANCEL) != "Close without saving":
            event.ignore()
            return
        self.two_photon.clear()
        self.widefield.clear()
        self._timer.stop()
        saving = self._waiting.get("save")
        if saving is not None and not saving[0].done():
            saving[0].exception()  # an adata file is being written
        for look in self.looks.values():
            look.stopped = True
        for pool in self._pools.values():
            pool.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)
