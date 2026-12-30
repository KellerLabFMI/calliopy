"""The window behind Check registration: is the registration good, and if not, fix it there.

All experiments of a site are listed at the left. Two-photon data show the shifts of all layers with their jumps, the
template, and the registered images at any place of the recording; widefield data show the image of each experiment on that of
the first one of the site. The fixes are at the right. What a fix would do is shown before anything is saved. The calculations
are in :mod:`calliopy.app._regcheck`; what takes long runs as a job of the calliopy window.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np
import pyqtgraph
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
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
from ..twophoton import read_registration
from . import _regcheck as rc
from ._session import CANCEL

if TYPE_CHECKING:
    from ._window import CalliopyWindow

__all__ = ["RegistrationWindow"]

log = logging.getLogger("calliopy.app")

FIX = "Fix registration"
FIX_WIDTH = 320
BLINK_MS = 500
JUMPS, COPY, OVER_TIME, ALL_LAYERS = range(4)
TEMPLATE, ACTIVITY, SECOND, FRAMES, OVER, BLINK, BEFORE = (
    "Template", "Activity map", "Template, second channel", "Frames at the cursor", "Frames over the template",
    "Blink: frames and template", "Template before the fix")
OVERLAY, SIDE = "One over the other", "Side by side"


def _spin(low: int, high: int, value: int, suffix: str, prefix: str = "") -> QSpinBox:
    box = QSpinBox()
    box.setRange(low, high)
    box.setValue(value)
    box.setSuffix(suffix)
    box.setPrefix(prefix)
    box.setKeyboardTracking(False)
    return box


def _bold_line(role: str, width: float = 1, style=Qt.PenStyle.SolidLine):
    return pyqtgraph.mkPen(COLOR[role], width=width, style=style)


class Picture(ImageView):
    """An image in grey, or two in false color. Each kind of image keeps its contrast."""

    clicked = Signal(float, float)

    def __init__(self, title: str, square: bool = False):
        super().__init__(title, square)
        self._kind: Any = None
        self._levels: dict[Any, tuple[float, float]] = {}
        self._grey = color_tables()["Grey"]
        self._area.scene().sigMouseClicked.connect(self._on_click)

    def _on_click(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.view.sceneBoundingRect().contains(event.scenePos()):
            at = self.view.mapSceneToView(event.scenePos())
            self.clicked.emit(at.x(), at.y())

    def set_title(self, title: str) -> None:
        self.layout().itemAt(0).widget().setText(title)

    def new_data(self) -> None:
        """Images of another experiment follow: the contrast is set again."""
        self._levels.clear()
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
    """Shifts and images of a two-photon experiment, and its fixes."""

    def __init__(self, window: RegistrationWindow):
        super().__init__()
        self.window_ = window
        self.check: rc.TwoPhotonCheck | None = None
        self.raw: rc.RawImages | None = None
        self.marks = np.zeros((0, 0), bool)
        self.new: tuple[list, list, list[int]] | None = None  # shifts after the chosen fix, and the changed layers
        self.frame = 0
        self.pictures: list[Picture] = []
        self.plots: list[pyqtgraph.PlotItem] = []
        self.cursors: list[pyqtgraph.InfiniteLine] = []
        self.now: list[np.ndarray] | None = None  # images at the cursor
        self._stop_match: list[bool] = [True]
        self._matches: dict[int, list[float]] = {}
        self._phase = False

        # images
        self.show_box = qt.Choice()
        self.show_box.picked.connect(lambda _: self.show_images())
        self.average = _spin(1, 500, 25, " frames")
        self.average.valueChanged.connect(lambda _: self.read_images())
        self.use_new = QCheckBox("With the new shifts")
        self.use_new.setToolTip("Show the frames as they would be after the fix that is chosen at the right")
        self.use_new.toggled.connect(lambda _: self.read_images())
        self.contrast = QCheckBox("Contrast")
        self.contrast.toggled.connect(lambda on: [p.show_histogram(on) for p in self.pictures])
        self.images_state = StatusDot("idle", "")
        images = Panel("Images")
        images.body.addLayout(qt.row(self.show_box, qt.label("Average"), self.average, self.use_new, self.contrast, self.images_state))
        self.grid = QGridLayout()
        self.grid.setSpacing(SIZE["gap"])
        images.body.addLayout(self.grid, 1)

        # shifts
        self.frame_box = _spin(1, 1, 1, "", "Frame ")
        self.frame_box.valueChanged.connect(lambda n: self.go_to(n - 1))
        self.limit = _spin(1, 1000, 10, " px")
        self.limit.valueChanged.connect(lambda _: self.mark())
        self.previous_button = qt.button("Previous jump", lambda: self.next_jump(-1))
        self.next_button = qt.button("Next jump", lambda: self.next_jump(1))
        self.normal_range = QCheckBox("Leave jumps out of the scale")
        self.normal_range.toggled.connect(lambda _: self.scale())
        shifts = Panel("Shifts (pixels) in every frame: click to see the images there")
        shifts.body.addLayout(qt.row(self.frame_box, qt.label("A jump is more than"), self.limit, qt.label("from the median"),
                                     self.previous_button, self.next_button, self.normal_range))
        self.area = pyqtgraph.GraphicsLayoutWidget()
        self.area.scene().sigMouseClicked.connect(self._clicked)
        shifts.body.addWidget(self.area, 1)
        middle = QSplitter(Qt.Orientation.Vertical)
        middle.setChildrenCollapsible(False)
        middle.setHandleWidth(SIZE["gap"])
        middle.addWidget(images)
        middle.addWidget(shifts)
        middle.setSizes([430, 470])
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(SIZE["gap"])
        layout.addWidget(middle, 1)
        layout.addWidget(self._fixes())
        self._blink = QTimer(self)  # to compare two images by eye, only while the user has chosen it
        self._blink.setInterval(BLINK_MS)
        self._blink.timeout.connect(self._turn)

    def _fixes(self) -> QWidget:
        self.methods = QButtonGroup(self)
        self.settings = QStackedWidget()
        self.source = qt.Choice()
        self.copy_source = qt.Choice()
        self.fta = _spin(2, 100, 3, " frames")
        texts = (
            ("Replace jumps", "Only the marked frames get other shifts, the rest stays.", qt.field("New shifts from", self.source)),
            ("Copy another layer", "All frames of a layer get the shifts of a layer that is good.", qt.field("Copy from", self.copy_source)),
            ("Register again, averaged in time", "For dim images: registers averages of a few frames. Start with 3 or 5.",
             qt.field("Average", self.fta)),
            ("Register again, all layers as one", "For dim images: registers the mean of all layers, and all get the same shifts.", None),
        )
        panel = Panel("Fix")
        panel.setFixedWidth(FIX_WIDTH)
        for k, (title, text, more) in enumerate(texts):
            button = QRadioButton(title)
            button.setChecked(k == JUMPS)
            self.methods.addButton(button, k)
            panel.body.addWidget(button)
            page = QWidget()
            column = QVBoxLayout(page)
            column.setContentsMargins(0, 0, 0, 0)
            column.addWidget(qt.label(text, wrap=True))
            if more is not None:
                column.addLayout(more)
            column.addStretch(1)
            self.settings.addWidget(page)
        self.settings.setFixedHeight(120)
        panel.body.addWidget(self.settings)
        self.layers_title = qt.label("Layers")
        panel.body.addWidget(self.layers_title)
        self.layer_boxes: list[QCheckBox] = []
        self.layer_lines = QVBoxLayout()
        panel.body.addLayout(self.layer_lines)
        self.preview_text = qt.label("", "", wrap=True)
        self.preview_text.setMinimumHeight(3 * SIZE["control_height"] // 2)
        self.preview_text.setAlignment(Qt.AlignmentFlag.AlignTop)
        panel.body.addWidget(self.preview_text)
        self.apply_button = qt.button("Fix", self.apply, "primary")
        self.undo_button = qt.button("Undo the last fix", self.undo)
        panel.body.addWidget(self.apply_button)
        panel.body.addWidget(self.undo_button)
        panel.body.addStretch(1)
        panel.body.addWidget(qt.label("What was done to this registration"))
        self.history = QPlainTextEdit()
        self.history.setReadOnly(True)
        self.history.setMaximumHeight(130)
        set_kind(self.history, "log")
        panel.body.addWidget(self.history)
        self.methods.idToggled.connect(lambda k, on: self._method(k) if on else None)
        for box in (self.source, self.copy_source):
            box.picked.connect(lambda _: self.preview())
        return panel

    # ------------------------------------------------------------------ another experiment
    def clear(self) -> None:
        self._stop_match[0] = True
        self._blink.stop()
        self.check = self.raw = self.new = self.now = None

    def show_check(self, check: rc.TwoPhotonCheck) -> None:
        """Show an experiment, or the same one again after a fix; then the place in it stays."""
        same = self.check is not None and self.check.exp_id == check.exp_id and self.check.n_frames == check.n_frames
        self.clear()
        self.check = check
        self.before = self.window_.before.get(check.exp_id)
        if len(self.pictures) != check.n_layers:
            for p in self.pictures:
                p.setParent(None)
                p.deleteLater()
            self.pictures = [Picture(f"Layer {k + 1}", square=True) for k in range(check.n_layers)]
            columns = check.n_layers if check.n_layers <= 4 else (check.n_layers + 1) // 2
            for k, p in enumerate(self.pictures):
                self.grid.addWidget(p, k // columns, k % columns)
                p.show_histogram(self.contrast.isChecked())
                if k:
                    p.view.setXLink(self.pictures[0].view)
                    p.view.setYLink(self.pictures[0].view)
            for box in self.layer_boxes:
                box.setParent(None)
                box.deleteLater()
            self.layer_boxes = []
            for _ in range(check.n_layers):
                box = QCheckBox()
                box.clicked.connect(lambda: self.preview())
                self.layer_lines.addWidget(box)
                self.layer_boxes.append(box)
        if not same:
            self.frame = 0
            for p in self.pictures:
                p.new_data()
        names = [f"Layer {k + 1}" for k in range(check.n_layers)]
        self.source.set_items(["Frames before and after", *names])
        self.copy_source.set_items(names)
        if self.copy_source.text() not in names:
            self.copy_source.set_text(names[0])
        for k in (COPY, ALL_LAYERS):
            self.methods.button(k).setEnabled(check.n_layers > 1)
        if check.n_layers == 1 and self.methods.checkedId() in (COPY, ALL_LAYERS):
            self.methods.button(JUMPS).setChecked(True)
        if check.n_layers == 1:
            self.source.set_text(self.source.itemText(0))
        self.history.setPlainText("\n".join(reversed(check.history)) or "Nothing since it was registered.")
        self.frame_box.blockSignals(True)
        self.frame_box.setRange(1, check.n_frames)
        self.frame_box.setSuffix(f" of {check.n_frames}")
        self.frame_box.setValue(self.frame + 1)
        self.frame_box.blockSignals(False)
        self._draw_shifts()
        self.limit.blockSignals(True)
        self.limit.setValue(int(rc.jump_limit(check.dx, check.dy)))
        self.limit.blockSignals(False)
        self.mark(choose=True)
        self._modes()
        self.show_images()
        self.images_state.set_status("active", "Looking for the raw files")
        site = self.window_.site
        self.window_.work("raw", lambda: rc.RawImages(site, check), self._opened, self._no_raw)

    def _modes(self) -> None:
        c = self.check
        items = [TEMPLATE, *([ACTIVITY] if len(c.act_map) == c.n_layers else []),
                 *([SECOND] if len(c.template_sec) == c.n_layers else [])]
        if self.raw is not None:
            items += [FRAMES, OVER, BLINK]
        if self.before is not None:
            items.append(BEFORE)
        shown = self.show_box.text()
        self.show_box.set_items(items)
        self.show_box.set_text(shown if shown in items else TEMPLATE)
        for part in (self.average, self.use_new):
            part.setEnabled(self.raw is not None)

    def _no_raw(self, error: Exception) -> None:
        self.images_state.set_status("idle", "No images of the recording")
        self.images_state.setToolTip(str(error))
        log.info("exp %d: the recording cannot be shown: %s", self.check.exp_id, error)
        self.preview()

    def _opened(self, raw: rc.RawImages) -> None:
        self.raw = raw
        self.images_state.setToolTip("")
        self._modes()
        self.read_images()
        self.preview()
        self._matches, self._stop_match = {}, [False]
        stop, found = self._stop_match, self._matches

        def match():
            for frame, values in raw.match(stop=lambda: stop[0]):
                found[frame] = values

        self.window_.work("match", match, lambda _: self.draw_match(), lambda err: self.window_.problem("Match", err), slow=True)

    # ------------------------------------------------------------------ shifts
    def _draw_shifts(self) -> None:
        c, x = self.check, np.arange(1, self.check.n_frames + 1)
        self.area.clear()
        self.plots, self.cursors, self.new_curves, self.mark_points = [], [], [], []
        old = [rc_layers(self.before[n]) for n in ("dx", "dy")] if self.before is not None else None
        for k in range(c.n_layers + 1):
            plot = self.area.addPlot(row=k, col=0)
            plot.hideButtons()
            plot.setMenuEnabled(False)
            plot.setMouseEnabled(x=True, y=False)
            plot.setLimits(xMin=1, xMax=max(c.n_frames, 2))
            plot.getAxis("left").setWidth(76)
            plot.setLabel("left", f"Layer {k + 1}" if k < c.n_layers else "Match")
            if k:
                plot.setXLink(self.plots[0])
            if k < c.n_layers:
                plot.getAxis("bottom").setStyle(showValues=False)
                if k == 0:
                    plot.addLegend(offset=(-10, 2), colCount=5)
                if old is not None and len(old[0]) == c.n_layers and old[0][k].size == c.n_frames:
                    for d, name in zip(old, ("Before the fix", None)):
                        self._curve(plot, x, d[k], _bold_line("text_disabled"), name)
                self._curve(plot, x, c.dx[k], plot_pen(0), "Up and down")
                self._curve(plot, x, c.dy[k], plot_pen(1), "Left and right")
                self.new_curves.append([self._curve(plot, [], [], _bold_line("text", 1, Qt.PenStyle.DashLine), name)
                                        for name in ("After the fix", None)])
                points = pyqtgraph.ScatterPlotItem(symbol="t", size=9, pen=None, brush=QColor(COLOR["warning"]), name="Jump")
                plot.addItem(points, ignoreBounds=True)
                self.mark_points.append(points)
            else:
                plot.setLabel("bottom", "Frame")
                plot.addLegend(offset=(-10, -2), colCount=6)
                self.match_curves = [plot.plot(pen=plot_pen(j), symbol="o", symbolSize=4, symbolPen=None,
                                               symbolBrush=plot_pen(j).color(), name=f"Layer {j + 1}") for j in range(c.n_layers)]
                self.area.ci.layout.setRowStretchFactor(k, 1)
            for i, start in enumerate(c.starts[1:]):
                line = pyqtgraph.InfiniteLine(start + 0.5, pen=_bold_line("border", 1, Qt.PenStyle.DashLine),
                                              label=f"file {i + 2}" if k == 0 else None, labelOpts={"position": 0.9, "color": COLOR["text_secondary"]})
                plot.addItem(line, ignoreBounds=True)
            cursor = pyqtgraph.InfiniteLine(self.frame + 1, movable=True, pen=_bold_line("accent", 2))
            cursor.setZValue(10)
            cursor.sigDragged.connect(lambda line: self.go_to(round(line.value()) - 1))
            plot.addItem(cursor, ignoreBounds=True)
            self.cursors.append(cursor)
            self.plots.append(plot)
        self.plots[0].setXRange(1, max(c.n_frames, 2), padding=0)

    @staticmethod
    def _curve(plot, x, y, pen, name):
        curve = plot.plot(x, np.ravel(y), pen=pen, name=name)
        curve.setDownsampling(auto=True, method="peak")
        curve.setClipToView(True)
        return curve

    def mark(self, *, choose: bool = False) -> None:
        """Find the jumps with the limit that is set. ``choose``: tick the layers that have some."""
        c = self.check
        if c is None:
            return
        self.marks = rc.find_jumps(c.dx, c.dy, self.limit.value())
        for k, (points, box) in enumerate(zip(self.mark_points, self.layer_boxes, strict=True)):
            found = rc.runs(self.marks[k])
            points.setData(found.mean(axis=1) + 0.5, np.zeros(len(found)))
            n = int(self.marks[k].sum())
            box.setText(f"Layer {k + 1}: " + ("no jumps" if not n else f"{n} frame{'s' if n > 1 else ''}, {n / c.n_frames:.1%}"))
            if choose:
                box.setChecked(n > 0)
        some = bool(self.marks.any())
        for b in (self.previous_button, self.next_button):
            b.setEnabled(some)
        self.scale()
        self.preview()

    def scale(self) -> None:
        c = self.check
        if c is None:
            return
        for k, plot in enumerate(self.plots[:-1]):
            keep = ~self.marks[k] if self.normal_range.isChecked() and not self.marks[k].all() else slice(None)
            values = np.concatenate([c.dx[k][keep, 0], c.dy[k][keep, 0]])
            low, high = min(values.min(), -1), max(values.max(), 1)
            plot.setYRange(low, high, padding=0.1)
            if self.mark_points[k].data.size:  # at the lower end
                x, _ = self.mark_points[k].getData()
                self.mark_points[k].setData(x, np.full(x.size, low))
        self.plots[-1].setYRange(0, 1, padding=0.08)

    def draw_match(self) -> None:
        if self.check is None or not self._matches:
            return
        found = sorted(self._matches.copy().items())
        frames = np.array([f for f, _ in found]) + 1
        for k, curve in enumerate(self.match_curves):
            curve.setData(frames, np.array([v[k] for _, v in found]))

    # ------------------------------------------------------------------ the place in the recording
    def _clicked(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        for plot in self.plots:
            if plot.vb.sceneBoundingRect().contains(event.scenePos()):
                if self.raw is not None and self.show_box.text() in (TEMPLATE, ACTIVITY, SECOND, BEFORE):
                    self.show_box.set_text(FRAMES)
                self.go_to(round(plot.vb.mapSceneToView(event.scenePos()).x()) - 1)
                return

    def go_to(self, frame: int) -> None:
        if self.check is None:
            return
        self.frame = min(max(frame, 0), self.check.n_frames - 1)
        for cursor in self.cursors:
            cursor.setValue(self.frame + 1)
        self.frame_box.blockSignals(True)
        self.frame_box.setValue(self.frame + 1)
        self.frame_box.blockSignals(False)
        self.read_images()

    def next_jump(self, way: int) -> None:
        """To the middle of the next (1) or previous (-1) run of frames that jump, in any layer; round at the end."""
        middle = [int((a + b - 1) // 2) for a, b in rc.runs(self.marks.any(axis=0))]
        if not middle:
            return
        after = [m for m in middle if (m - self.frame) * way > 0]
        if self.raw is not None and self.show_box.text() in (TEMPLATE, ACTIVITY, SECOND, BEFORE):
            self.show_box.set_text(FRAMES)
        self.go_to((min(after) if way > 0 else max(after)) if after else middle[0 if way > 0 else -1])

    def read_images(self) -> None:
        if self.raw is None:
            return
        raw, frame, n = self.raw, self.frame, self.average.value()
        shifts = self.new[:2] if self.use_new.isChecked() and self.new is not None else (None, None)
        self.images_state.set_status("active", "Reading")

        def done(images):
            self.now = images
            self.images_state.set_status("ok", f"Frame {frame + 1}, " + ("new shifts" if shifts[0] is not None else "saved shifts"))
            self.show_images()

        def failed(err):
            self.images_state.set_status("error", "Not read")
            self.window_.problem("Images", err)

        self.window_.work("images", lambda: raw.images(frame, n, *shifts), done, failed)

    def _turn(self) -> None:
        self._phase = not self._phase
        self.show_images()

    def show_images(self) -> None:
        c, mode = self.check, self.show_box.text()
        if c is None:
            return
        self._blink.stop() if mode != BLINK else self._blink.start() if not self._blink.isActive() else None
        for k, picture in enumerate(self.pictures):
            template = c.template[k]
            if mode in (FRAMES, OVER, BLINK) and self.now is not None:
                if mode == OVER:
                    picture.show_colors(rc.false_color(template, self.now[k]))
                elif mode == BLINK and self._phase:
                    picture.show_grey(template, TEMPLATE)
                else:
                    picture.show_grey(self.now[k], TEMPLATE)
            elif mode == ACTIVITY:
                picture.show_grey(c.act_map[k], ACTIVITY)
            elif mode == SECOND:
                picture.show_grey(c.template_sec[k], SECOND)
            elif mode == BEFORE and self.before is not None:
                picture.show_grey(rc_layers(self.before["template"])[k], TEMPLATE)
            else:
                picture.show_grey(template, TEMPLATE)

    # ------------------------------------------------------------------ fixes
    def _method(self, k: int) -> None:
        self.settings.setCurrentIndex(k)
        if k == JUMPS and self.check is not None:
            for box, marks in zip(self.layer_boxes, self.marks, strict=True):
                box.setChecked(bool(marks.any()))
        self.preview()

    def chosen_layers(self) -> list[int]:
        return [k for k, box in enumerate(self.layer_boxes) if box.isChecked()]

    def preview(self) -> None:
        """Calculate and draw what the chosen fix would do, as far as that is known before."""
        c = self.check
        if c is None:
            return
        method, had = self.methods.checkedId(), self.new is not None
        self.new, layers = None, self.chosen_layers()
        by_layer = method in (JUMPS, COPY)
        self.layers_title.setVisible(by_layer)
        for box in self.layer_boxes:
            box.setVisible(by_layer)
        source = self.copy_source.currentIndex()
        for k, box in enumerate(self.layer_boxes):
            box.setEnabled(not (method == COPY and k == source) and (method != JUMPS or bool(self.marks[k].any())))
        text, ok = "", True
        try:
            if method == JUMPS:
                self.new = rc.replace_jumps(c.dx, c.dy, self.marks, source=self._jump_source(), layers=layers)
            elif method == COPY:
                self.new = rc.copy_layer(c.dx, c.dy, source, layers)
        except ValueError as err:
            text, ok = f"Not possible: {err}.", False
        if self.new is not None:
            dx, dy, changed = self.new
            moved = [np.maximum(np.abs(dx[k] - c.dx[k]), np.abs(dy[k] - c.dy[k])) for k in changed]
            n = sum(int((m > 0).sum()) for m in moved)
            ok = n > 0
            text = (f"Changes {n} shifts by up to {max(m.max() for m in moved):.0f} px (dashed lines)." if n else
                    "There is nothing to fix with this." if method == COPY or not self.marks.any() else "Choose a layer to fix.")
            if not ok:
                self.new = None
        elif ok:
            text = "The result is shown when it is done. It can be undone."
        x = np.arange(1, c.n_frames + 1)
        for k, curves in enumerate(self.new_curves):
            on = self.new is not None and k in self.new[2]
            for curve, d in zip(curves, self.new[:2] if on else (None, None), strict=True):
                curve.setData(x if on else [], d[k][:, 0] if on else [])
        others = [e for e in self.window_.chosen() if e != c.exp_id]
        if others and ok and by_layer:
            text += " The other chosen experiments are fixed in the same way" + (
                ", each in all layers that jump." if method == JUMPS else ".")
        why = self.window_.why_not(c.exp_id)
        if self.raw is None and not why:
            why = "The raw files are needed for a fix." if self.images_state.toolTip() else "Looking for the raw files."
        self.preview_text.setText(why or text)
        self.apply_button.setText(f"Fix {len(others) + 1} experiments" if others else f"Fix exp {c.exp_id}")
        self.apply_button.setEnabled(ok and not why)
        self.undo_button.setEnabled(self.before is not None and not self.window_.why_not(c.exp_id))
        if self.use_new.isChecked() and (had or self.new is not None):
            self.read_images()

    def _jump_source(self) -> int | None:
        k = self.source.currentIndex()
        return k - 1 if k > 0 else None

    def apply(self) -> None:
        method, ids = self.methods.checkedId(), self.window_.chosen()
        if method == JUMPS:
            shown, more = self.check.exp_id, {"source": self._jump_source()}
            # the other experiments have limits of their own, and all of their layers that jump are fixed
            one = {**more, "limit": float(self.limit.value()), "layers": {shown: self.chosen_layers()}}
            self.window_.fix("2p - Replace jumps", ids, lambda e: dict(one if e == shown else more))
        elif method == COPY:
            source = self.copy_source.currentIndex()
            more = {"z_plane": source, "z_to_correct": [k for k in self.chosen_layers() if k != source]}
            self.window_.fix("2p - Replace layers", ids, lambda e: dict(more))
        elif method == OVER_TIME:
            fta = self.fta.value()
            self.window_.fix("2p - Downsample in time", ids, lambda e: {"fta": fta})
        else:
            self.window_.fix("2p - Average z-planes", ids, lambda e: {})

    def undo(self) -> None:
        self.window_.undo(self.check.exp_id)


def rc_layers(value) -> list[np.ndarray]:
    """A variable with one item per layer, as it was read from an adata file, as a list."""
    from ..projmeta._struct import as_cell_list

    return [np.asarray(v, dtype=np.float64) for v in as_cell_list(value)]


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
            pair = [pyqtgraph.InfiniteLine(angle=a, pen=_bold_line("accent")) for a in (90, 0)]
            for item in pair:
                item.hide()
                p.view.addItem(item, ignoreBounds=True)
            self.lines.append(pair)
            p._area.scene().sigMouseMoved.connect(lambda at, p=p: self._mouse(p, at))

        self.automatic, self.by_hand = QRadioButton("Automatic"), QRadioButton("By hand")
        self.automatic.setChecked(True)
        self.by_hand.toggled.connect(self._set_by_hand)
        self.border = _spin(0, 40, 10, " %")
        self.large = QCheckBox("Allow shifts of more than 5 pixels")
        self.large.setChecked(True)
        self.try_button = qt.button("Try", self.try_again)
        auto = QWidget()
        column = QVBoxLayout(auto)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(qt.label("Calculates the registration again from the two images. Leave out more of the border if it is "
                                  "dark, or if the head bar is in the image.", wrap=True))
        column.addLayout(qt.field("Leave out at each side", self.border))
        column.addWidget(self.large)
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
        self.save_button = qt.button("Save", self.save, "primary")
        self.discard_button = qt.button("Discard", self.discard)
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
        for p in (self.left, self.right):
            p.new_data()
        self.which.set_text("New" if self.new is not None else "Saved")
        self.draw()
        for p in (self.left, self.right):
            p.view.autoRange(padding=0)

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
            return
        marking = self.by_hand.isChecked() and mode == SIDE
        which = "Not registered" if marking else self.which.text()
        if which == "New" and self.new is None:
            which = "Saved"
        tform = {"New": self.new.tform if self.new else None, "Saved": pair.tform, "Not registered": None}[which]
        fixed, moving = rc.aligned(pair, tform, vessels=self.vessels.isChecked())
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
        for p in (self.right,):  # both images zoom together if they show the same place
            p.view.setXLink(None if marking else self.left.view)
            p.view.setYLink(None if marking else self.left.view)
        value = {"New": self.new.similarity if self.new else np.nan, "Saved": pair.similarity}.get(which, np.nan)
        self.match_text.setText("" if np.isnan(value) else f"Match {value:.2f}")
        self._draw_points()
        self._state()

    def _state(self) -> None:
        pair, new, why = self.pair, self.new, self.window_.why_not(self.check.exp_id)
        saved = "no value" if np.isnan(pair.similarity) else f"{pair.similarity:.2f}"
        lines = [f"Saved: match {saved}" + (" (failed)" if pair.status == "FAILED" else "")]
        lines.append(f"New: match {new.similarity:.2f}, not saved" if new else "New: none yet")
        if new is not None and new.similarity < 0.5:
            lines.append("Below 0.5: look closely before you save it.")
        self.result_text.setText(why or "\n".join(lines))
        n = len(self.window_.candidates)
        self.save_button.setText(f"Save {n} registrations" if n > 1 else "Save registration")
        self.save_button.setEnabled(bool(n) and not why)
        self.discard_button.setEnabled(new is not None)
        ids = self.window_.chosen()
        self.try_button.setText(f"Try with {len(ids)} experiments" if len(ids) > 1 else "Try")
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
                self.window_.candidates[key] = rc.from_points(self.pair, *zip(*both), frac_boundary=self.border.value() / 100)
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
        frac, large = self.border.value() / 100, self.large.isChecked()

        def work():
            found, errors = {}, []
            for e in ids:
                try:
                    check = rc.load_check(site, e)
                    for pair in getattr(check, "pairs", []):
                        found[e, pair.suffix] = rc.register_again(pair, frac_boundary=frac, large_shift=large)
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
        self.window_.work("try", work, done, lambda err: self.window_.problem("Try", err))

    def discard(self) -> None:
        self.window_.candidates.pop((self.check.exp_id, self.pair.suffix), None)
        self.points = []
        self.draw()
        self.window_.show_words()

    def save(self) -> None:
        self.window_.save_candidates()


# ---------------------------------------------------------------------------------- window
class RegistrationWindow(qt.Window):
    """Check the registration of experiments and fix it; see the text of the module.

    ``owner``: the calliopy window, whose list of jobs runs the fixes. ``exp_ids``: the selected experiments; all
    of their sites are listed. ``before`` holds what each fix of a two-photon registration has replaced, for Undo,
    as long as the window is open; ``candidates`` the widefield transforms that are not saved.
    """

    def __init__(self, owner: CalliopyWindow, exp_ids: list[int]):
        super().__init__("Check registration")
        self.owner, self.site = owner, owner.session.site
        self.dialogs = owner.dialogs if owner._fake_dialogs() else qt.Dialogs(self)
        self.entries: list[rc.Entry] = []
        self.words: dict[int, tuple[str, str]] = {}
        self.before: dict[int, dict] = {}
        self.candidates: dict[tuple[int, str], rc.Candidate] = {}
        self.current: int | None = None
        self._held: set[int] = set()  # experiments in the list of jobs
        self._pools = ThreadPoolExecutor(1, "check-registration"), ThreadPoolExecutor(1, "check-registration-slow")
        self._waiting: dict[str, tuple[Future, Callable, Callable]] = {}

        self.title_text = qt.label("", "")
        self.state = StatusDot("ok", "Ready")
        bar = QFrame()
        set_kind(bar, "bar")
        line = QHBoxLayout(bar)
        line.addWidget(self.title_text)
        line.addStretch(1)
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
        split.setSizes([270, 1230])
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
        self.fit(1600, 980)
        self.open(exp_ids)

    # ------------------------------------------------------------------ work beside the window
    def work(self, key: str, fn: Callable[[], Any], done: Callable[[Any], None], failed: Callable[[Exception], None], *,
             slow: bool = False) -> None:
        """Run ``fn`` in a thread, then ``done(result)`` or ``failed(error)`` here. A newer one with the same ``key`` replaces it."""
        old = self._waiting.pop(key, None)
        if old is not None:
            old[0].cancel()
        if not self.owner.threaded:
            try:
                result = fn()
            except Exception as err:  # noqa: BLE001 - shown
                failed(err)
            else:
                done(result)
            return
        self._waiting[key] = self._pools[slow].submit(fn), done, failed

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
        if "match" in self._waiting:
            self.two_photon.draw_match()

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
        """How good each registration is, for the list."""
        site, words = self.site, self.words

        def one(e):
            try:
                return rc.summary(rc.load_check(site, e))
            except Exception as err:  # noqa: BLE001 - said when the experiment is chosen
                log.warning("exp %d: %s", e, err)
                return "cannot be read", "error"

        def next_one(left):
            left = [e for e in left if e not in words]
            if left:
                e = left[0]
                self.work("words", lambda: one(e), lambda w: (words.setdefault(e, w), self.show_words(), next_one(left[1:])),
                          lambda err: self.problem(f"Exp {e}", err), slow=False)

        next_one(ids)

    def show_words(self) -> None:
        """The list, with the state of each experiment."""
        held = self.owner.jobs.held([e.exp_id for e in self.entries])
        new = {e for e, _ in self.candidates}
        states = [("in the jobs", "active") if e.exp_id in held else ("new, not saved", "warning") if e.exp_id in new else
                  self.words.get(e.exp_id, ("", "")) for e in self.entries]
        rows = self.list.chosen()
        self.list.fill([f"{e.exp_id}  {e.comment}" for e in self.entries], states)
        self.list.choose(rows)

    def chosen(self) -> list[int]:
        """The chosen experiments, the shown one first."""
        ids = [self.entries[k].exp_id for k in self.list.chosen() if k < len(self.entries)]
        return [*([self.current] if self.current is not None else []), *(e for e in ids if e != self.current)]

    def _selected(self) -> None:
        ids = [self.entries[k].exp_id for k in self.list.chosen()]
        if ids and self.current not in ids:
            self.show_exp(ids[0])
        elif self.pages.currentWidget() is self.two_photon:
            self.two_photon.preview()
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
            return f"In the list of jobs: {held[exp_id]}. What is shown is replaced when it is done."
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
        site = self.site

        def done(check):
            self.set_state("ok", "Ready")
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
                page.show_check(check)
            self.show_words()

        def failed(err):
            for page in (self.two_photon, self.widefield):
                page.clear()
            self.nothing.setText("The registration of this experiment cannot be shown.")
            self.pages.setCurrentWidget(self.nothing)
            self.problem(f"Exp {exp_id}", err)

        self.work("show", lambda: rc.load_check(site, exp_id), done, failed)

    def changed(self, exp_ids: list[int]) -> None:
        """Adata files were changed: read them again."""
        for e in exp_ids:
            self.words.pop(e, None)
        self.show_words()
        if self.current in exp_ids:
            self.show_exp(self.current)
        self._read_words([e for e in exp_ids if any(e == entry.exp_id for entry in self.entries)])

    def jobs_changed(self) -> None:
        """The list of jobs is another one: what has left it may have a new registration."""
        held = set(self.owner.jobs.held([e.exp_id for e in self.entries]))
        done, new, self._held = self._held - held, held - self._held, held
        if done:
            self.changed(sorted(done))
        elif new:
            self.show_words()
            self._selected()

    # ------------------------------------------------------------------ fixes
    def fix(self, method: str, exp_ids: list[int], options: Callable[[int], dict]) -> None:
        """Put a fix of a two-photon registration into the jobs. What it replaces is kept for Undo."""
        if self.owner.in_jobs(FIX, exp_ids):
            return
        kept = {e: options(e) for e in exp_ids}
        paths = {e: self.site.adata_path(e) for e in exp_ids}
        for path in paths.values():
            try:
                check_write(path)
            except PermissionError as err:
                self.problem(FIX, err)
                return
        before, session = self.before, self.owner.session

        def run(e):
            old = read_registration(paths[e])
            results = session.fix_registration([e], method, **kept[e])
            if any(r.steps for r in results):
                before[e] = old
            return results

        self.owner.add_job(FIX, f"fix {method}", exp_ids, run, self.owner._fix_reg_done)

    def undo(self, exp_id: int) -> None:
        old = self.before.get(exp_id)
        if old is None or self.owner.in_jobs(FIX, [exp_id]):
            return

        def run(e):
            results = self.owner.session.fix_registration([e], "2p - Undo", before=old)
            if any(r.steps for r in results):
                self.before.pop(e, None)
            return results

        self.owner.add_job("Undo fix of registration", "undo fix", [exp_id], run, self.owner._fix_reg_done)

    def save_candidates(self) -> None:
        """Write the new widefield registrations into the adata files."""
        new, title = dict(self.candidates), "Save registration"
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
            self.work("save", save, saved, lambda err: failed(err))

        def save():
            for (e, suffix), candidate in new.items():
                rc.save_candidate(site.adata_path(e), suffix, candidate)

        def saved(_):
            self.set_state("ok", "Saved")
            self._tell_saved(title, ids, "saved")
            for key in new:
                self.candidates.pop(key, None)
            self.changed(ids)

        def failed(err):
            self._tell_saved(title, ids, "NOT FINISHED", err)
            self.problem(title, err)
            self.changed(ids)

        self.set_state("active", "Looking for ROIs")
        self.work("save", look, ask, lambda err: self.problem(title, err))

    def _tell_saved(self, title: str, ids: list[int], state: str, err: Exception | None = None) -> None:
        self.owner.note_action(title, ids, state=state, error=err)

    # ------------------------------------------------------------------ end
    def closeEvent(self, event) -> None:
        self.two_photon.clear()
        self.widefield.clear()
        self._timer.stop()
        saving = self._waiting.get("save")
        if saving is not None and not saving[0].done():
            saving[0].exception()  # an adata file is being written
        for pool in self._pools:
            pool.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)
