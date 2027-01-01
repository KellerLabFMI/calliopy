"""The window of :mod:`calliopy.responses`. All reading is done in threads."""

from __future__ import annotations

import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyqtgraph
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QMenu,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from .. import _qt as qt
from ..labstyle import COLOR, SIZE, Panel, ProblemStrip, StatusDot, apply_plot_style, set_kind
from ..labstyle.tokens import PLOT_LINES
from ._engine import (
    ALL,
    GRID,
    RUNNING,
    SITTING,
    Cell,
    CellData,
    Dataset,
    Recording,
    Response,
    Summary,
    event_counts,
    responses,
    shown_traces,
)

__all__ = ["ResponsesWindow"]

log = logging.getLogger(__name__)

_SHOWN_AT_FIRST = 6  # events
_FEW = 5  # an event that is rarer is not shown at first
_AXIS = 64
_EDGE = 7  # pixels above and below a plot, so that the numbers at its ends are whole
_TICK_MS = 50
_MARK_PIXELS = 4  # from the middle of the chosen row to the lines around it, at least
_KEYS = (  # the keys, what they do, and the cells they go on by; 0 is the help
    (("Down", "Right"), "Next cell, in the order of the heat maps", 1),
    (("Up", "Left"), "Previous cell", -1),
    (("PgDown",), "10 cells on", 10),
    (("PgUp",), "10 cells back", -10),
    (("F1",), "This help", 0),
)
_KEY_NAMES = {"Down or Right": "↓ or →", "Up or Left": "↑ or ←", "PgDown": "Page down", "PgUp": "Page up"}
_MOUSE = (
    ("Click the name of an event", "Sort the cells by their response to it"),
    ("Click a row of a heat map", "Show this cell"),
    ("Click a row under \"Events\"", "Go to this event in the recording"),
    ("Click a cell in \"Where it is\"", "Show this cell"),
    ("Turn the wheel over the recording", "Show a shorter or longer part of it"),
    ("Drag the recording", "Move through the time"),
    ("Turn the wheel, or drag, in \"Where it is\"", "Zoom and move the image"),
)
_ROI_PIXELS = 20  # of a widefield ROI in "Where it is"
_AS_IN_FILE, _BY_AREA = "As in the file", "By area"
_SIGNALS = {"act": "Activity", "act_fissa": "Activity without neuropil", "spks": "Spikes"}


def _diverging() -> pyqtgraph.ColorMap:
    """Less activity, none, more. The middle is the color behind the images."""
    return pyqtgraph.ColorMap([0, 0.5, 1], [pyqtgraph.mkColor(c) for c in (PLOT_LINES[2], COLOR["image_background"], PLOT_LINES[1])])


def _pen(role: str, width: float = 1.0, style: Qt.PenStyle = Qt.PenStyle.SolidLine):
    return pyqtgraph.mkPen(COLOR[role], width=width, style=style)


class _Plot(pyqtgraph.PlotWidget):
    """A plot that is not moved with the mouse; ``clicked`` gives the place in its own units."""

    clicked = Signal(float, float)

    def __init__(self, axis: bool = True, height: int = 0):
        super().__init__()
        self.hideButtons()
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=False, y=False)
        left = self.getAxis("left")
        left.setWidth(_AXIS if axis else 1)
        left.setStyle(showValues=axis)
        left.enableAutoSIPrefix(False)
        self.getPlotItem().setContentsMargins(0, _EDGE, 0, _EDGE)
        self.setMinimumWidth(90)
        if height:
            self.setFixedHeight(height)
        self.scene().sigMouseClicked.connect(self._on_click)

    def _on_click(self, event) -> None:
        view = self.getViewBox()
        if event.button() == Qt.MouseButton.LeftButton and view.sceneBoundingRect().contains(event.scenePos()):
            at = view.mapSceneToView(event.scenePos())
            self.clicked.emit(at.x(), at.y())

    def over_time(self, numbers: bool) -> None:
        self.setXRange(GRID[0], GRID[-1], padding=0)
        self.addItem(pyqtgraph.InfiniteLine(0, 90, pen=_pen("text_secondary", style=Qt.PenStyle.DashLine)))
        self.getAxis("bottom").setStyle(showValues=numbers)


class _Column:
    """One event: the mean of all cells, the heat map, and below it the average and the single events of the chosen cell."""

    def __init__(self, event: str, first: bool, colors: pyqtgraph.ColorMap):
        self.event = event
        self.button = QPushButton()
        self.button.setToolTip("Click to sort the cells by their response to it. The number counts the events that were recorded from 2 s before to 5 s after.")
        self.share = qt.label(" ")
        self.share.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.share.setToolTip("Cells with more (↑) and with less (↓) activity in the 2 s after the event: t-test on the single events, p < 0.01. "
                              "By chance it would be 0.5 % each.")
        self.mean, self.heat, self.cell, self.single = _Plot(first, 92), _Plot(first), _Plot(first, 112), _Plot(first, 122)
        for plot in (self.mean, self.heat, self.cell):
            plot.over_time(False)
        self.single.over_time(True)
        self.single.setLabel("bottom", "Time (s)")
        self.mean_curve = self.mean.plot(pen=_pen("text", 2))
        self.days: list[pyqtgraph.PlotDataItem] = []  # the same cell at other time points
        edge = [pyqtgraph.PlotCurveItem(), pyqtgraph.PlotCurveItem()]
        fill = pyqtgraph.mkColor(COLOR["accent"])
        fill.setAlpha(80)
        self.band = pyqtgraph.FillBetweenItem(*edge, brush=pyqtgraph.mkBrush(fill))
        self.edge = edge
        self.cell.addItem(self.band)
        self.cell_curve = self.cell.plot(pen=_pen("accent", 2))
        self.cell_curve.setZValue(5)
        self.maps = []
        for plot in (self.heat, self.single):
            image = pyqtgraph.ImageItem(axisOrder="row-major", autoDownsample=True)
            image.setColorMap(colors)
            image.setZValue(-5)
            plot.addItem(image)
            plot.invertY(True)
            self.maps.append(image)
        self.marks = [pyqtgraph.InfiniteLine(0, 0, pen=_pen("text", 2)) for _ in range(2)]
        ends = {"brush": pyqtgraph.mkBrush(COLOR["text"]), "pen": _pen("image_background")}
        self.arrows = pyqtgraph.ScatterPlotItem(size=16, symbol=["t2", "t3"], x=[GRID[0] + 0.2, GRID[-1] - 0.2], y=[0, 0], **ends)
        for item in (*self.marks, self.arrows):
            item.setZValue(5)
            self.heat.addItem(item)
        self.marked: int | None = None
        self.n_rows = 1
        self.heat.getViewBox().sigResized.connect(lambda *_: self.mark(self.marked))
        if first:
            self.mean.setLabel("left", "Mean")
            self.cell.setLabel("left", "Average")
            self.single.setLabel("left", "Events")
            self.single.getAxis("left").setTicks([[]])  # each event has its own number of them
        self.none = pyqtgraph.TextItem("no events", color=COLOR["text_secondary"], anchor=(0.5, 0.5))
        self.single.addItem(self.none)
        self.none.setPos(GRID[[0, -1]].mean(), 0.5)
        self.none.hide()

    def widgets(self) -> list[QWidget]:
        return [self.button, self.share, self.mean, self.heat, self.cell, self.single]

    def mark(self, row: int | None) -> None:
        """Lines around a row of the heat map, with a few pixels between them where the rows are thin, and an arrow at each end."""
        self.marked = row
        for item in (*self.marks, self.arrows):
            item.setVisible(row is not None)
        if row is None:
            return
        away = max(0.5, _MARK_PIXELS * self.n_rows / max(self.heat.getViewBox().height(), 1))
        self.marks[0].setValue(max(row + 0.5 - away, 0))
        self.marks[1].setValue(min(row + 0.5 + away, self.n_rows))
        self.arrows.setData(x=[GRID[0] + 0.2, GRID[-1] - 0.2], y=[row + 0.5] * 2, symbol=["t2", "t3"])

    def show_map(self, which: int, values: np.ndarray, level: float) -> None:
        """Rows of responses in the heat map (0) or that of the single events (1)."""
        plot, image = (self.heat, self.single)[which], self.maps[which]
        image.setVisible(bool(len(values)))
        if len(values):
            image.setImage(np.nan_to_num(values.astype(np.float32)), levels=(-level, level))
            step = GRID[1] - GRID[0]
            image.setRect(QRectF(GRID[0] - step / 2, 0, step * GRID.size, len(values)))
        plot.setYRange(0, max(len(values), 1), padding=0)
        if which == 0:
            self.n_rows = max(len(values), 1)

    def show_cell(self, mean: np.ndarray | None, sem: np.ndarray | None, days: list[np.ndarray]) -> None:
        for curve in self.days:
            self.cell.removeItem(curve)
        self.days = [self.cell.plot(GRID, d, pen=_pen("text_disabled", 1.3)) for d in days]
        nothing = mean is None
        self.cell_curve.setData([] if nothing else GRID, [] if nothing else mean)
        for curve, sign in zip(self.edge, (-1, 1), strict=True):
            curve.setData(GRID, GRID * 0 if nothing else mean + sign * sem)
        self.band.setVisible(not nothing)


class _Place(Panel):
    """The layer of the chosen cell, with the response of each of its cells to one event."""

    clicked = Signal(int)

    def __init__(self, colors: pyqtgraph.ColorMap):
        super().__init__("Where it is")
        self.what = qt.label(" ")
        self.plot = pyqtgraph.PlotWidget()
        self.plot.hideButtons()
        self.plot.setMenuEnabled(False)
        for side in ("left", "bottom"):
            self.plot.hideAxis(side)
        self.plot.invertY(True)
        self.view = self.plot.getViewBox()
        self.image, self.cells = (pyqtgraph.ImageItem(axisOrder="row-major") for _ in range(2))
        for item in (self.image, self.cells):
            self.plot.addItem(item)
        self.ring = pyqtgraph.ScatterPlotItem(size=34, symbol="o", pen=_pen("text", 3), brush=None)  # in pixels of the screen: seen however small the cell is
        self.plot.addItem(self.ring)
        self.colors = colors
        self.labels: np.ndarray | None = None
        self._shown = None
        self.body.addWidget(self.what)
        self.body.addWidget(self.plot, 1)
        self.plot.scene().sigMouseClicked.connect(self._on_click)

    def _on_click(self, event) -> None:
        if self.labels is None or event.button() != Qt.MouseButton.LeftButton:
            return
        at = self.cells.mapFromScene(event.scenePos())
        row, column = int(np.floor(at.y())), int(np.floor(at.x()))
        if 0 <= row < self.labels.shape[0] and 0 <= column < self.labels.shape[1] and self.labels[row, column] >= 0:
            self.clicked.emit(int(self.labels[row, column]))

    def show_place(self, place: dict | None, sizes: np.ndarray, level: float, chosen: int) -> None:
        """``sizes``: the response of each cell of the recording; ``chosen``: the index of the cell in it."""
        labels = None if place is None else place["labels"]
        if labels is not None and place["image"] is None:
            labels = labels.repeat(_ROI_PIXELS, 0).repeat(_ROI_PIXELS, 1)  # room for an outline
        self.labels = labels
        self.cells.setVisible(labels is not None)
        self.ring.setVisible(labels is not None)
        image = None if place is None else place["image"]
        self.image.setVisible(image is not None)
        if labels is None:
            return
        on = labels >= 0
        value = np.where(on, np.nan_to_num(sizes)[labels], 0) / level
        rgba = self.colors.map(np.clip(value, -1, 1) / 2 + 0.5, mode="byte")
        mine = labels == chosen
        opaque = np.where(on, 255, 0)
        if image is not None:  # a cell is the more covered the more it responds, and all have an outline
            opaque = np.where(_outline(labels), 255, np.where(on, 200 * np.clip(np.abs(value), 0, 1), 0))
            rgba[_outline(labels), :3] = np.maximum(rgba[_outline(labels), :3], 90)
            if self._shown is not image:
                self.image.setImage(image, levels=np.nanpercentile(image, [1, 99.7]))
        else:
            rgba[..., :3] = np.maximum(rgba[..., :3], 32)  # no response is not the same as no cortex
        rgba[..., 3] = opaque
        rgba[_outline(np.where(mine, 1, -1), 3 if image is None else 2)] = (*pyqtgraph.mkColor(COLOR["text"]).getRgb()[:3], 255)
        self.cells.setImage(rgba, levels=(0, 255))
        at = np.argwhere(mine)
        self.ring.setData([] if not len(at) else [at[:, 1].mean() + 0.5], [] if not len(at) else [at[:, 0].mean() + 0.5])
        what = place["labels"] if image is None else image
        if self._shown is not what:
            self._shown = what
            rows, columns = labels.shape
            self.view.setAspectLocked(True, 1.0 if image is None else rows / columns)  # two-photon images are square
            self.view.setRange(QRectF(0, 0, columns, rows), padding=0.01)


def _outline(labels: np.ndarray, width: int = 1) -> np.ndarray:
    """Pixels of a cell that have a neighbor within ``width`` pixels that is not of it."""
    labels = np.pad(labels, width, constant_values=-1)  # the edge of the image is an edge of the cells there
    out = np.zeros(labels.shape, bool)
    for axis in (0, 1):
        for k in range(1, width + 1):
            n = labels.shape[axis] - k
            a, b = np.take(labels, range(n), axis), np.take(labels, range(k, n + k), axis)
            ahead, behind = [slice(None)] * 2, [slice(None)] * 2
            ahead[axis], behind[axis] = slice(0, n), slice(k, None)
            out[tuple(ahead)] |= a != b
            out[tuple(behind)] |= a != b
    return (out & (labels >= 0))[width:-width, width:-width]


class _Help(qt.Window):
    """What the keys and the mouse do."""

    def __init__(self, parent: QWidget):
        super().__init__("Help: Cell responses", parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(*[SIZE["gap"]] * 4)
        layout.setSpacing(SIZE["gap"])
        for title, lines in (("Keys", [(" or ".join(keys), what) for keys, what, _ in _KEYS]), ("Mouse", _MOUSE)):
            panel, grid = Panel(title), QGridLayout()
            grid.setHorizontalSpacing(3 * SIZE["gap"])
            grid.setColumnStretch(1, 1)
            for i, (how, what) in enumerate(lines):
                grid.addWidget(qt.label(_KEY_NAMES.get(how, how), ""), i, 0)
                grid.addWidget(qt.label(what), i, 1)
            panel.body.addLayout(grid)
            layout.addWidget(panel)
        layout.addWidget(qt.button("Close", self.close), 0, Qt.AlignmentFlag.AlignRight)
        QShortcut(QKeySequence("Esc"), self, self.close)


class ResponsesWindow(qt.Window):
    """See :mod:`calliopy.responses`."""

    def __init__(self, path):
        super().__init__(f"Cell responses: {Path(path).name}")
        apply_plot_style()
        self.fit(1500, 1120)
        self.path = Path(path)
        self.data: Dataset | None = None
        self.signal = "act"
        self.read: dict[Recording, Summary] = {}
        self.columns: list[_Column] = []
        self.rows: list[tuple[Summary, int]] = []  # every cell that is there, in the order of the heat maps
        self.shown: dict[str, Response] = {}
        self.cell: Cell | None = None
        self.one: CellData | None = None
        self.level = 1.0
        self._events_chosen = False  # by the user
        self._colors = _diverging()
        self._pool, self._cell_pool = ThreadPoolExecutor(1, "recordings"), ThreadPoolExecutor(1, "cell")
        self._opening: Future | None = self._pool.submit(Dataset, self.path)
        self._waiting: list[Recording] = []
        self._reading: tuple[Recording, str, Future] | None = None
        self._cell_wanted: Cell | None = None
        self._cell_reading: tuple[Cell, str, Future] | None = None
        self._drawn = 0.0
        self.help: _Help | None = None
        self._stale = False
        self._build()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(_TICK_MS)
        for keys, _, step in _KEYS:
            for key in keys:
                QShortcut(QKeySequence(key), self, lambda s=step: self.step(s) if s else self.show_help())

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        gap = SIZE["gap"]
        self.site, self.day, self.session, self.mouse, self.signal_box, self.order = (qt.Choice() for _ in range(6))
        self.mouse.set_items([ALL, RUNNING, SITTING])
        self.events_button = QPushButton("Events")
        self.events_button.setMinimumWidth(130)
        self.event_list = qt.TickList()
        self.event_list.setMinimumSize(260, 320)
        self.event_list.changed.connect(self._choose_events)
        menu, action = QMenu(self.events_button), QWidgetAction(self.events_button)
        holder = QWidget()
        inside = QVBoxLayout(holder)
        inside.setContentsMargins(gap, gap, gap, gap)
        inside.addWidget(self.event_list)
        action.setDefaultWidget(holder)
        menu.addAction(action)
        self.events_button.setMenu(menu)
        self.fields: dict[str, QWidget] = {}
        bar = QFrame()
        set_kind(bar, "bar")
        line = QHBoxLayout(bar)
        line.setSpacing(gap)
        for title, box in (("Site", self.site), ("Time point", self.day), ("Session", self.session), ("Mouse", self.mouse), ("Signal", self.signal_box),
                           ("Events", self.events_button), ("Order of the cells", self.order)):
            part = QWidget()
            layout = qt.field(title, box)
            layout.setContentsMargins(0, 0, 0, 0)
            part.setLayout(layout)
            self.fields[title] = part
            line.addWidget(part)
            if isinstance(box, qt.Choice):
                box.setFocusPolicy(Qt.FocusPolicy.ClickFocus)  # the arrow keys are for the cells
                box.picked.connect(lambda _, b=box: self._picked(b))
        line.addStretch(1)
        self.help_button = qt.button("Help", self.show_help, "quiet")
        self.help_button.setToolTip("What the keys and the mouse do (F1)")
        self.help_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        line.addWidget(self.help_button)
        self.status = StatusDot("active", "Opening")
        line.addWidget(self.status)
        self.scale = _Plot(False)
        self.scale.setFixedSize(150, 44)
        self.scale.hideAxis("left")
        self.scale_image = pyqtgraph.ImageItem(np.linspace(-1, 1, 101)[None], axisOrder="row-major")
        self.scale_image.setColorMap(self._colors)
        self.scale.addItem(self.scale_image)
        self.scale_title = qt.label("Change in ΔF/F (%)")
        scale = QVBoxLayout()
        scale.setSpacing(2)
        scale.addWidget(self.scale_title)
        scale.addWidget(self.scale)
        line.addLayout(scale)

        self.problems = ProblemStrip()
        top = Panel("Average responses")
        self.grid = QGridLayout()
        self.grid.setSpacing(4)
        self.name = qt.label(" ", "")
        self.grid.setRowStretch(3, 1)
        top.body.addLayout(self.grid)
        self.nothing = qt.label(" ")
        top.body.addWidget(self.nothing)

        raw = Panel("As it was recorded")
        self.raw = pyqtgraph.PlotWidget()
        self.raw.hideButtons()
        self.raw.setMenuEnabled(False)
        self.raw.setMouseEnabled(x=True, y=False)
        self.raw.setLabel("bottom", "Time (s)")
        self.raw.getAxis("left").setWidth(150)
        self.raw.setDownsampling(auto=True, mode="peak")
        self.raw.setClipToView(True)
        self.raw_title = qt.label(" ")
        raw.body.addWidget(self.raw_title)
        raw.body.addWidget(self.raw)
        self.place = _Place(self._colors)
        self.place.clicked.connect(self._clicked_place)
        below = QSplitter()
        below.addWidget(raw)
        below.addWidget(self.place)
        below.setSizes([1120, 340])
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(top)
        split.addWidget(below)
        split.setSizes([720, 340])
        content = QVBoxLayout()
        content.setContentsMargins(gap, gap, gap, gap)
        content.setSpacing(gap)
        content.addWidget(self.problems)
        content.addWidget(split, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(bar)
        layout.addLayout(content, 1)

    def _problem(self, what: str, err: BaseException) -> None:
        log.error("%s: %s", what, err, exc_info=err)
        self.problems.add(f"{what}: {err}")

    # ------------------------------------------------------------------ reading
    def tick(self) -> None:
        """Take what the threads have read, and give them the next thing to read."""
        if self._opening is not None:
            if not self._opening.done():
                return
            opening, self._opening = self._opening, None
            try:
                self._opened(opening.result())
            except Exception as err:  # noqa: BLE001 - whatever is wrong with the file is shown
                self._problem("This file cannot be shown", err)
                self.status.set_status("error", "Not opened")
                return
        if self._reading is not None and self._reading[2].done():
            (rec, signal, future), self._reading = self._reading, None
            try:
                summary = future.result()
            except Exception as err:  # noqa: BLE001
                self._problem(f"{self._site_name(rec)} could not be read", err)
            else:
                if signal == self.signal:
                    self.read[rec] = summary
                    self._stale = True
        if self._reading is None and self._waiting:
            rec = self._waiting.pop(0)
            self._reading = rec, self.signal, self._pool.submit(self.data.read, rec, self.signal)
            done, total = len(self.data.recordings) - len(self._waiting), len(self.data.recordings)
            self.status.set_status("active", f"Reading {done} of {total}")
        if self._stale and (self._reading is None or time.monotonic() - self._drawn > 1.5):
            self.refresh()
        if self._reading is None and self.data is not None and not self._waiting:
            self._say_ready()
        self._read_cell()

    def _say_ready(self) -> None:
        rates = {s.rate_assumed for s in self.read.values()} - {None}
        if rates:  # files made by MATLAB do not say it
            self.status.set_status("idle", f"Time axis for {max(rates):g} aux samples/s (not in the file)")
        else:
            self.status.set_status("ok", "All read")

    def _opened(self, data: Dataset) -> None:
        self.data = data
        names = {r.site: self._site_name(r) for r in data.recordings}
        self.site.set_items(["All sites", *names.values()])
        self.day.set_items([str(d + 1) for d in range(data.days)])
        self.signal_box.set_items([_SIGNALS.get(s, f"Activity {s.removeprefix('act_')}") for s in data.signals])
        for box in (self.site, self.day, self.signal_box, self.mouse):
            box.setCurrentIndex(0)
        self.signal = data.signals[0]
        self.fields["Time point"].setVisible(data.days > 1)
        self.fields["Site"].setVisible(len(names) > 1)
        self.fields["Signal"].setVisible(len(data.signals) > 1)
        self.fields["Session"].hide()
        self._read_all()

    def _read_all(self) -> None:
        day = self.day.currentIndex()
        self.read.clear()
        self._waiting = sorted(self.data.recordings, key=lambda r: (r.day != day, r.day, r.site))

    def _read_cell(self) -> None:
        if self._cell_reading is not None and self._cell_reading[2].done():
            (cell, signal, future), self._cell_reading = self._cell_reading, None
            if cell == self.cell and signal == self.signal:
                try:
                    self.one = future.result()
                except Exception as err:  # noqa: BLE001
                    self._problem(f"{self._cell_name(cell)} could not be read", err)
                else:
                    self._draw_cell()
                    self._draw_raw()
                    self.raw_title.setText(self._cell_name(cell))
        if self._cell_reading is None and self._cell_wanted is not None:
            cell, self._cell_wanted = self._cell_wanted, None
            self._cell_reading = cell, self.signal, self._cell_pool.submit(self.data.read_cell, cell, self.signal)

    # ------------------------------------------------------------------ help
    def show_help(self) -> None:
        """A window of its own, which can stay open beside this one."""
        if self.help is None or not self.help.exists():
            self.help = _Help(self)
        self.help.raise_window()

    # ------------------------------------------------------------------ choices
    def _site_name(self, rec: Recording) -> str:
        return f"Site {rec.site + 1}" + (f", {rec.animal}" if rec.animal else "")

    def _cell_name(self, cell: Cell) -> str:
        rec = cell.recording
        summary = self.read.get(rec)
        area = next((a for c, a in zip(summary.cells, summary.areas, strict=True) if c == cell), "") if summary else ""
        parts = [f"ROI {cell.row + 1} ({area})" if area else f"Cell {cell.row + 1}"]
        if len(rec.layers) > 1:
            parts.append(f"layer {cell.layer + 1}")
        return ", ".join([*parts, self._site_name(rec).lower().replace(rec.animal.lower(), rec.animal) if rec.animal else self._site_name(rec).lower()])

    def _picked(self, box: qt.Choice) -> None:
        if self.data is None:
            return
        if box is self.signal_box:
            self.signal = self.data.signals[box.currentIndex()]
            self.scale_title.setText("Change in spikes" if self.signal == "spks" else "Change in ΔF/F (%)")
            self._read_all()
            self.choose(self.cell, again=True)
            return
        if box is self.day and self.cell is not None:  # the same cell at the other time point
            rec = next((r for r in self.data.recordings if r.site == self.cell.recording.site and r.day == box.currentIndex()), None)
            self.cell = None if rec is None else Cell(rec, self.cell.layer, self.cell.row)
            self.one = None
        self.refresh()

    def _choose_events(self) -> None:
        self._events_chosen = True
        self.refresh()

    def chosen_events(self) -> list[str]:
        texts = self.event_list.texts()
        return [texts[i].rsplit("   ", 1)[0] for i in self.event_list.chosen()]

    def summaries(self) -> list[Summary]:
        """What was read of the recordings that are chosen."""
        site, day = self.site.currentIndex() - 1, self.day.currentIndex()
        sites = list(dict.fromkeys(r.site for r in self.data.recordings))
        return [self.read[r] for r in self.data.recordings if r in self.read and r.day == day and (site < 0 or r.site == sites[site])]

    def _fill_choices(self, chosen: list[Summary]) -> None:
        sessions = [ALL, *sorted({s for x in chosen for _, s, _ in x.counts if s})]
        if self.session.text() not in sessions:
            self.session.set_items([ALL])
        self.session.set_items(sessions)
        self.fields["Session"].setVisible(len(sessions) > 2)
        self.fields["Mouse"].setVisible(any(ran is not None for x in chosen for *_, ran in x.counts))
        counts = event_counts(chosen)
        texts = [f"{e}   ({n})" for e, n in counts.items()]
        if texts != self.event_list.texts():
            before = self.chosen_events()
            if not self._events_chosen:
                whole = {e.rsplit(" ", 1)[0] for e in counts if e.rsplit(" ", 1)[0] in counts and " " in e}
                single = [e for e in counts if not (" " in e and e.rsplit(" ", 1)[0] in whole)]
                before = [e for e in single if counts[e] >= _FEW][:_SHOWN_AT_FIRST]
            self.event_list.fill(texts)
            self.event_list.choose([i for i, e in enumerate(counts) if e in before])
        events = self.chosen_events()
        self.events_button.setText(f"{len(events)} of {len(counts)}")
        areas = any(a for s in chosen for a in s.areas)
        orders = [_BY_AREA] * areas + [_AS_IN_FILE, *events]
        if self.order.text() not in orders:
            self.order.set_items([])
            self.order.set_items(orders)
            self.order.set_text(_BY_AREA if areas else events[0] if events else _AS_IN_FILE)
        self.order.set_items(orders)

    # ------------------------------------------------------------------ overview
    def refresh(self) -> None:
        """Average and draw everything again."""
        self._stale, self._drawn = False, time.monotonic()
        chosen = self.summaries()
        self._fill_choices(chosen)
        events = self.chosen_events()
        if [c.event for c in self.columns] != events:
            self._make_columns(events)
        self.nothing.setText("" if events or not chosen else "No stimulus, pulse, or onset of running was found here. The cells can be looked at below." if not
                             self.event_list.texts() else "No event is chosen.")
        self.nothing.setVisible(bool(self.nothing.text()))
        self.shown = {e: responses(chosen, e, self.session.text(), self.mouse.text()) for e in events}
        cells = [(s, i) for s in chosen for i in range(len(s.cells))]
        rows = np.array([k for k, (s, i) in enumerate(cells) if s.present[i]], dtype=np.int64)
        if self.order.text() == _BY_AREA:
            areas = np.array([s.areas[i] for s, i in cells], dtype=object)
            rows = rows[np.argsort(areas[rows].astype(str), kind="stable")]
        elif self.order.text() in self.shown:
            rows = rows[np.argsort(-np.nan_to_num(self.shown[self.order.text()].order_by()[rows], nan=-np.inf), kind="stable")]
        self.rows, self._index = [cells[k] for k in rows], rows
        if self.shown and rows.size:
            sizes = np.concatenate([np.abs(r.second[rows]).ravel() for r in self.shown.values()])
            sizes = sizes[np.isfinite(sizes)]
            self.level = max(float(np.percentile(sizes, 97)), 1e-6) if sizes.size else 1.0
        self._draw_overview()
        if self.cell is None and self.rows:
            s, i = self.rows[0]
            self.choose(s.cells[i])
        elif self.cell is not None:
            self.choose(self.cell, again=self.one is None)

    def _make_columns(self, events: list[str]) -> None:
        for column in self.columns:
            for widget in column.widgets():
                self.grid.removeWidget(widget)
                widget.hide()
                widget.deleteLater()
        self.grid.removeWidget(self.name)
        self.columns = []
        for j, event in enumerate(events):
            column = _Column(event, j == 0, self._colors)
            column.button.clicked.connect(lambda _=False, e=event: self.sort_by(e))
            column.heat.clicked.connect(lambda _x, y: self._clicked_row(y))
            column.single.clicked.connect(lambda _x, y, c=column: self._clicked_event(c.event, y))
            for row, widget in zip((0, 1, 2, 3, 5, 6), column.widgets(), strict=True):
                self.grid.addWidget(widget, row, j)
            self.columns.append(column)
        self.grid.addWidget(self.name, 4, 0, 1, max(len(events), 1))
        for j in range(max(self.grid.columnCount(), len(events))):
            self.grid.setColumnStretch(j, 0 if j >= len(events) else 1)
        for j in range(len(events)):
            self.grid.setColumnMinimumWidth(j, 90 + (_AXIS if j == 0 else 0))
        for j in range(len(events), self.grid.columnCount()):
            self.grid.setColumnMinimumWidth(j, 0)

    def _draw_overview(self) -> None:
        rows = self._index
        means = {}
        for column in self.columns:
            r = self.shown[column.event]
            set_kind(column.button, "" if column.event == self.order.text() else "quiet")
            column.button.setText(f"{column.event}  {r.n_events}")
            n = max(rows.size, 1)
            column.share.setText(f"{100 * r.up[rows].sum() / n:.0f} % ↑   {100 * r.down[rows].sum() / n:.0f} % ↓" if r.n_events else "no events")
            values = r.mean[rows]
            ok = np.isfinite(values).all(axis=1)
            means[column.event] = values[ok].mean(axis=0) if ok.any() else None
            column.show_map(0, r.second[rows], self.level)
            column.mean_curve.setData([] if means[column.event] is None else GRID, [] if means[column.event] is None else means[column.event])
        _same_range([c.mean for c in self.columns], [m for m in means.values() if m is not None])
        if self.columns:
            axis = self.columns[0].heat.getAxis("left")
            if self.order.text() == _BY_AREA:
                axis.setLabel(None)
                axis.setTicks([self._area_ticks()])
            else:
                axis.setLabel("ROIs" if any(s.areas[i] for s, i in self.rows[:1]) else "Cells")
                axis.setTicks(None)
        top = round(self.level, 1 if self.level < 10 else 0)
        self.scale_image.setRect(QRectF(-self.level, 0, 2 * self.level, 1))
        self.scale.setXRange(-self.level, self.level, padding=0.12)
        self.scale.setYRange(0, 1, padding=0)
        self.scale.getAxis("bottom").setTicks([[(-top, f"-{top:g}"), (0, "0"), (top, f"{top:g}")]])

    def _area_ticks(self) -> list[tuple[float, str]]:
        """The name of each area at its middle, where there is room for it."""
        names = [s.areas[i] for s, i in self.rows]
        room = len(names) / max(self.columns[0].heat.height() / 14, 1)
        out, last, start = [], -np.inf, 0
        for k in range(1, len(names) + 1):
            if k == len(names) or names[k] != names[start]:
                middle = (start + k) / 2
                if k - start >= room / 2 and middle - last >= room:
                    out.append((middle, names[start] or "no area"))
                    last = middle
                start = k
        return out

    def sort_by(self, event: str) -> None:
        self.order.set_text(event)
        self.refresh()

    # ------------------------------------------------------------------ one cell
    def _row_of(self, cell: Cell | None) -> int | None:
        return next((k for k, (s, i) in enumerate(self.rows) if s.cells[i] == cell), None)

    def _clicked_row(self, y: float) -> None:
        if 0 <= y < len(self.rows):
            s, i = self.rows[int(y)]
            self.choose(s.cells[i])

    def _clicked_place(self, index: int) -> None:
        summary = self.read.get(self.cell.recording) if self.cell else None
        if summary is not None:
            self.choose(summary.cells[index])

    def _clicked_event(self, event: str, y: float) -> None:
        """Show this event in the recording."""
        if self.one is None:
            return
        at = np.flatnonzero(self.one.chosen(event, self.session.text(), self.mouse.text()))
        if 0 <= y < at.size:
            t = self.one.events[event][at[int(y)]]
            self.raw.setXRange(t - 15, t + 25, padding=0)

    def step(self, by: int) -> None:
        """The next cell in the order of the heat maps."""
        if self.rows:
            row = self._row_of(self.cell)
            s, i = self.rows[0 if row is None else min(max(row + by, 0), len(self.rows) - 1)]
            self.choose(s.cells[i])

    def choose(self, cell: Cell | None, again: bool = False) -> None:
        """Show this cell. Its trace follows as soon as it is read."""
        if cell is None:
            return
        if again or cell != self.cell or self.one is None:
            self.cell, self.one = cell, None
            self._cell_wanted = cell
        row = self._row_of(cell)
        for column in self.columns:
            column.mark(row)
        name = self._cell_name(cell)
        self.name.setText(f"{name}: average ± SEM" + (", other time points in gray" if self.data.days > 1 else "") + ", and below it each event")
        self._draw_cell()
        if self.one is None:
            self.raw.clear()
        self.raw_title.setText(f"Reading {name}" if self.one is None else name)
        self._draw_place()

    def _draw_cell(self) -> None:
        """The average and the single events of the cell."""
        choice = self.session.text(), self.mouse.text()
        curves = []
        singles = {}
        if self.one is not None:
            singles = {c.event: self.one.single[c.event][self.one.chosen(c.event, *choice)] for c in self.columns if c.event in self.one.single}
        size = [np.abs(v).ravel() for v in singles.values() if v.size]
        level = max(float(np.percentile(np.concatenate(size), 98)), 1e-6) if size else 1.0
        for column in self.columns:
            single = singles.get(column.event, np.zeros((0, GRID.size)))
            mean = single.mean(axis=0) if len(single) else None
            sem = single.std(axis=0, ddof=1) / np.sqrt(len(single)) if len(single) > 1 else GRID * 0
            days = self._other_days(column.event, choice)
            column.show_cell(mean, sem, days)
            column.show_map(1, single, level)
            column.single.setLabel("bottom", "Time (s)" + ("" if not len(single) else ", 1 event" if len(single) == 1 else f", {len(single)} events"))
            column.none.setVisible(self.one is not None and not len(single))
            curves += days + ([] if mean is None else [mean - sem, mean + sem])
        _same_range([c.cell for c in self.columns], curves)

    def _other_days(self, event: str, choice: tuple[str, str]) -> list[np.ndarray]:
        """The average of the same cell at the other time points, if all have the same cells."""
        here = self.read.get(self.cell.recording) if self.cell else None
        if here is None:
            return []
        at = here.cells.index(self.cell)
        others = [s for r, s in self.read.items() if r.site == self.cell.recording.site and r.day != self.cell.recording.day
                  and [(c.layer, c.row) for c in s.cells] == [(c.layer, c.row) for c in here.cells] and s.present[at]]
        means = [responses([s], event, *choice).mean[at] for s in others]
        return [m for m in means if np.isfinite(m).all()]

    def _draw_place(self) -> None:
        summary = self.read.get(self.cell.recording)
        if summary is None:
            return
        at = summary.cells.index(self.cell)
        layer = summary.recording.layers.index(self.cell.layer)
        event = self.order.text() if self.order.text() in self.shown else next(iter(self.shown), None)
        sizes = responses([summary], event, self.session.text(), self.mouse.text()).size() if event else np.zeros(len(summary.cells))
        known = np.abs(sizes[np.isfinite(sizes) & summary.present])
        # Smaller than in the heat maps, because these are means over 2 s, but not so small that noise looks like a response.
        level = max(float(np.percentile(known, 95)) if known.size else 0, self.level / 4)
        unit = "" if self.signal == "spks" else " %"
        self.place.what.setText(f"Mean response to {event}, full color from ±{level:.2g}{unit}" if event else " ")
        self.place.show_place(summary.places[layer] if layer < len(summary.places) else None, sizes, level, at)

    def _draw_raw(self) -> None:
        """The whole trace of the cell, with the other traces and the events below it."""
        one, plot = self.one, self.raw
        rec = getattr(self, "_raw_of", None)
        plot.clear()
        t, y, ticks = one.times, 0.0, []
        for name, x, pen, height in [(_SIGNALS.get(self.signal, "Activity"), one.activity, _pen("accent", 1.2), 2.6),
                                     *((n, v, _pen("text_secondary"), 0.9) for n, v in shown_traces(one.traces).items())]:
            y -= height
            x = np.asarray(x, np.float64)
            low, high = np.nanpercentile(x, [0.1, 99.95]) if np.isfinite(x).any() else (0, 1)
            plot.plot(t, np.clip((x - low) / max(high - low, 1e-9), -0.1, 1.1) * height * 0.85 + y + 0.05, pen=pen, connect="finite")
            ticks.append((y + height * 0.4, name))
        for name, at in one.events.items():
            if " " in name and name.rsplit(" ", 1)[0] in one.events or name in shown_traces(one.traces):
                continue
            y -= 0.65
            plot.plot(np.repeat(at, 2), np.tile([y + 0.12, y + 0.53], at.size), connect="pairs", pen=_pen("text", 1.5))
            ticks.append((y + 0.32, name))
        plot.getAxis("left").setTicks([ticks])
        plot.setYRange(y, 0, padding=0.02)
        if t.size:
            plot.setLimits(xMin=t[0], xMax=max(t[-1], t[0] + 1))
            if rec != one.cell.recording:  # else the part of the recording that is looked at stays
                at = one.events.get(self.order.text(), one.events.get(self.columns[0].event, t[:1]) if self.columns else t[:1])
                start = t[0] if at[0] < t[0] + 250 else at[0] - 20  # so that the event that the cells are sorted by is in view
                plot.setXRange(start, min(t[-1], start + 300), padding=0)
        self._raw_of = one.cell.recording

    # ------------------------------------------------------------------ end
    def closeEvent(self, event) -> None:
        self.timer.stop()
        self._waiting = []
        for pool in (self._pool, self._cell_pool):
            pool.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)


def _same_range(plots: list[_Plot], curves: list[np.ndarray]) -> None:
    """One scale for all plots of a row."""
    low, high = (min(c.min() for c in curves), max(c.max() for c in curves)) if curves else (0.0, 1.0)
    for plot in plots:
        plot.setYRange(min(low, 0), max(high, 1e-6), padding=0.06)
