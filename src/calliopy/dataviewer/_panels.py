"""The parts of the data viewer's window: images with their histogram, and the traces below them."""

from __future__ import annotations

import time
from concurrent.futures import Future
from dataclasses import dataclass

import numpy as np
import pyqtgraph
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
)

from ..data import FrameSeries, Recording
from ..labstyle import COLOR, Panel, StatusDot, icon, plot_pen, set_kind
from ._analysis import Progress
from ._engine import Trace
from ._export import Strip

_SHOWN_AT_FIRST = 6  # aux channels
_LEFT_AXIS = 130


def color_tables() -> dict[str, np.ndarray]:
    """The choices for the colors of the images, uint8 ``(256, 3)`` each."""
    line = np.linspace(0, 1, 256)
    grey = {"Grey": line, "Grey, sigmoid": 1 / (1 + np.exp(-10 * (line - 0.5)))}  # keys g and i of view_stack.m
    tables = {name: np.repeat(np.round(255 * y).astype(np.uint8)[:, None], 3, axis=1) for name, y in grey.items()}
    tables["Magma"] = pyqtgraph.colormap.get("magma").getLookupTable(nPts=256, alpha=False).astype(np.uint8)
    return {**tables, **{f"{name}, inverted": lut[::-1] for name, lut in tables.items()}}


class ImageView(Panel):
    """An image with its histogram, on which the contrast is set."""

    def __init__(self, title: str):
        super().__init__(title)
        self.title = title
        self.image = pyqtgraph.ImageItem(axisOrder="row-major")
        self.histogram = pyqtgraph.HistogramLUTItem(self.image)
        self.histogram.gradient.hide()  # and it must not put its own colors into the image when it is laid out
        self.histogram.gradient.sigGradientChanged.disconnect(self.histogram.gradientChanged)
        self.set_colors(color_tables()["Grey"])
        area = pyqtgraph.GraphicsLayoutWidget()
        self.view = area.addViewBox(lockAspect=True, invertY=True, enableMenu=False)
        self.view.addItem(self.image)
        area.addItem(self.histogram)
        self.body.addWidget(area, 1)

    @property
    def values(self) -> np.ndarray | None:
        """The image on the screen, None before the first."""
        return self.image.image

    @property
    def levels(self) -> tuple[float, float]:
        return tuple(float(v) for v in self.histogram.getLevels())

    def set_values(self, image: np.ndarray) -> None:
        first = self.values is None
        self.image.setImage(image, autoLevels=False)
        if first:
            self.adjust_contrast()
            self.view.autoRange(padding=0)

    def set_colors(self, lut: np.ndarray) -> None:
        self.lut = lut
        self.image.setLookupTable(lut)

    def adjust_contrast(self) -> None:
        """Black and white at the 0.5th and 99.7th percentile of the image on the screen."""
        if self.values is not None:
            low, high = np.nanpercentile(self.values, (0.5, 99.7))
            self.histogram.setLevels(low, max(high, low + 1))
            self.histogram.autoHistogramRange()


class ImagePanel(ImageView):
    """The images of one series and the number of the frame."""

    def __init__(self, series: FrameSeries):
        super().__init__(series.name)
        self.series = series
        self.shown: tuple | None = None  # frame, average and registered or not, on the screen
        self.pending: tuple[tuple, Future] | None = None
        self.frame_box = QSpinBox()
        self.frame_box.setRange(1, max(series.n_frames, 1))
        self.frame_box.setKeyboardTracking(False)
        self.frame_box.setPrefix("Frame ")
        self.frame_box.setSuffix(f" of {series.n_frames}")
        self.area_button = QPushButton("Add area")
        self.area_button.setToolTip("Show the mean of an area in every frame as a trace. This reads the whole file once.")
        self.state = StatusDot()
        row = QHBoxLayout()
        row.addWidget(self.frame_box)
        row.addWidget(self.area_button)
        row.addStretch()
        row.addWidget(self.state)
        self.body.addLayout(row)

    def show_position(self, frame: int | None, registered: bool) -> None:
        """Say which frame belongs to the present time, and whether it is registered."""
        shifts = self.series.shifts
        if frame is None:
            self.state.set_status("idle", "No image at this time")
            self.image.hide()
            return
        if shifts is None:
            how = ""
        elif not registered:
            how = ", unregistered"
        else:
            how = ", registered" if np.isfinite(shifts[frame]).all() else ", this frame has no registration"
        if self.series.linked:
            self.state.set_status("ok", "Linked" + how)
        else:
            self.state.set_status("warning", "Not linked in time" + how)
        self.image.show()
        if not self.frame_box.hasFocus() or self.frame_box.value() != frame + 1:
            self.frame_box.blockSignals(True)
            self.frame_box.setValue(frame + 1)
            self.frame_box.blockSignals(False)

    def set_image(self, image: np.ndarray, what: tuple) -> None:
        self.shown = what
        self.set_values(image)


@dataclass
class Area:
    """An area drawn on an image, with its activity as far as it is computed."""

    name: str
    number: int
    panel: ImagePanel
    roi: pyqtgraph.RectROI
    curve: pyqtgraph.PlotDataItem
    x: np.ndarray
    values: np.ndarray
    progress: Progress | None = None
    future: Future | None = None
    drawn: int = -1  # frames that are in the curve
    reported: bool = False  # an error is among the problems

    def pixels(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """Rows and columns, first and last + 1 (0-based), at least one pixel within the image."""
        height, width = self.panel.series.data.shape[:2]
        at, size = self.roi.pos(), self.roi.size()
        sides = []
        for begin, length, most in ((at.y(), size.y(), height), (at.x(), size.x(), width)):
            first = int(np.clip(round(begin), 0, most - 1))
            sides.append((first, int(np.clip(round(begin + length), first + 1, most))))
        return sides[0], sides[1]


class TracePanel(Panel):
    """The activity of areas, and below it the aux channels, each on its own scale, with one time cursor.

    Without anything that has a time (``by_time`` False) there are only areas, over the number of the frame."""

    moved = Signal(float)  # the cursor, by the user
    area_changed = Signal(object)
    area_removed = Signal(object)

    def __init__(self, rec: Recording, by_time: bool):
        super().__init__("Traces")
        self.rec = rec
        self.pending: tuple[list[int], Future] | None = None
        self.loaded: dict[int, Trace] = {}
        self.curves: list[tuple] = []  # curve, trace, height of its zero line
        self.areas: list[Area] = []
        self._numbers = 0
        self._looked = 0.0
        last = max([rec.duration] + [float(np.nanmax(s.times)) for s in rec.series.values() if s.linked]
                   ) if by_time else max([s.n_frames for s in rec.series.values()], default=1)
        self.first = 0.0 if by_time else 1.0
        self.last = max(last, self.first + 1e-3)
        self.area_plot, self.area_cursor = self._plot("Time (s)" if by_time else "Frame")
        self.plot, self.cursor = self._plot("Time (s)")
        self.area_plot.setXLink(self.plot)
        self.area_plot.enableAutoRange(axis="y")
        self.area_plot.setLabel("left", "Mean")
        self.plots = QSplitter(Qt.Orientation.Vertical)
        self.tables = QSplitter(Qt.Orientation.Vertical)
        for part in (self.area_plot, self.plot):
            self.plots.addWidget(part)

        self.area_table = self._table(["Area", "Mean", ""], 0)
        self.area_table.setColumnWidth(2, 36)
        self.table = self._table(["Channel", "Value (V)"], len(rec.aux_names))
        for k, name in enumerate(rec.aux_names):
            item = QTableWidgetItem(name)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if k < _SHOWN_AT_FIRST else Qt.CheckState.Unchecked)
            self.table.setItem(k, 0, item)
            self.table.setItem(k, 1, self._number())
        for part in (self.area_table, self.table):
            self.tables.addWidget(part)
        self.plots.splitterMoved.connect(lambda *_: self.tables.setSizes(self.plots.sizes()))
        self.tables.splitterMoved.connect(lambda *_: self.plots.setSizes(self.tables.sizes()))
        split = QSplitter()
        split.addWidget(self.plots)
        split.addWidget(self.tables)
        split.setStretchFactor(0, 1)
        split.setSizes([900, 260])
        self.body.addWidget(split)
        self.plot.setVisible(bool(rec.aux.size))
        self.table.setVisible(bool(rec.aux.size))
        self._show_areas()
        self.plot.getViewBox().sigXRangeChanged.connect(lambda *_: self.draw_range())
        self.table.itemChanged.connect(lambda item: self.draw() if item.column() == 0 else None)

    def _plot(self, label: str) -> tuple[pyqtgraph.PlotWidget, pyqtgraph.InfiniteLine]:
        plot = pyqtgraph.PlotWidget()
        plot.setLabel("bottom", label)
        plot.hideButtons()
        plot.setMenuEnabled(False)
        plot.setMouseEnabled(x=True, y=False)
        plot.setLimits(xMin=self.first, xMax=self.last)
        plot.setXRange(self.first, self.last, padding=0)
        plot.getAxis("left").setWidth(_LEFT_AXIS)
        cursor = pyqtgraph.InfiniteLine(0, movable=True, pen=pyqtgraph.mkPen(COLOR["accent"], width=2))
        cursor.setZValue(10)
        plot.addItem(cursor, ignoreBounds=True)
        cursor.sigDragged.connect(lambda line: self.moved.emit(line.value()))
        plot.scene().sigMouseClicked.connect(lambda event: self._clicked(plot, event))
        return plot, cursor

    def _clicked(self, plot: pyqtgraph.PlotWidget, event) -> None:
        view = plot.getViewBox()
        if event.button() == Qt.MouseButton.LeftButton and view.sceneBoundingRect().contains(event.scenePos()):
            self.moved.emit(view.mapSceneToView(event.scenePos()).x())

    @staticmethod
    def _table(titles: list[str], rows: int) -> QTableWidget:
        table = QTableWidget(rows, len(titles))
        table.setHorizontalHeaderLabels(titles)
        table.verticalHeader().hide()
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        return table

    @staticmethod
    def _number() -> QTableWidgetItem:
        item = QTableWidgetItem()
        item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return item

    # ------------------------------------------------------------------ areas
    def add_area(self, panel: ImagePanel) -> Area:
        """A rectangle in the middle of what is seen of an image, for the user to move."""
        height, width = panel.series.data.shape[:2]
        seen = panel.view.viewRect().intersected(QRectF(0, 0, width, height))
        if seen.isEmpty():
            seen = QRectF(0, 0, width, height)
        size = max(min(seen.width(), seen.height()) / 10, 2)
        pen = plot_pen(self._numbers)
        self._numbers += 1
        roi = pyqtgraph.RectROI([seen.center().x() - size / 2, seen.center().y() - size / 2], [size, size], pen=pen,
                                maxBounds=QRectF(0, 0, width, height))
        panel.view.addItem(roi)
        curve = self.area_plot.plot(pen=pen, connect="finite")
        curve.setDownsampling(auto=True, method="peak")
        series = panel.series
        x = series.times if series.linked else np.arange(1.0, series.n_frames + 1)
        area = Area(f"Area {self._numbers}", self._numbers, panel, roi, curve, x,
                    np.full(series.n_frames, np.nan, np.float32))
        self.areas.append(area)
        roi.sigRegionChangeFinished.connect(lambda *_: self.area_changed.emit(area))
        self._show_areas()
        return area

    def remove_area(self, area: Area) -> None:
        if area.progress is not None:
            area.progress.stop = True
        area.panel.view.removeItem(area.roi)
        self.area_plot.removeItem(area.curve)
        self.areas.remove(area)
        self._show_areas()
        self.area_removed.emit(area)

    def _show_areas(self) -> None:
        self.area_table.setRowCount(len(self.areas))
        for row, area in enumerate(self.areas):
            name = QTableWidgetItem(area.name)
            name.setForeground(area.curve.opts["pen"].color())
            button = QPushButton()
            button.setIcon(icon("x"))
            button.setToolTip(f"Remove {area.name.lower()}")
            set_kind(button, "quiet")
            button.clicked.connect(lambda _=False, area=area: self.remove_area(area))
            self.area_table.setItem(row, 0, name)
            self.area_table.setItem(row, 1, self._number())
            self.area_table.setCellWidget(row, 2, button)
        some, aux = bool(self.areas), bool(self.rec.aux.size)
        both_new = some and self.area_plot.isHidden()
        self.area_plot.setVisible(some)
        self.area_table.setVisible(some)
        self.setVisible(some or aux)
        self.area_plot.showAxis("bottom", not aux)  # else that of the channels below is enough
        if both_new and aux:
            for part in (self.plots, self.tables):
                part.setSizes([500, 500])

    def draw_areas(self) -> None:
        """Draw what the thread has computed since; twice a second while it computes."""
        now = time.monotonic()
        soon = now - self._looked < 0.5
        for area in self.areas:
            done = area.progress.done if area.progress is not None else 0
            finished = area.future is not None and area.future.done()
            if done == area.drawn or (soon and not finished):
                continue
            self._looked = now
            area.drawn = done
            if np.isfinite(area.values).any():
                area.curve.setData(area.x, area.values)
            else:
                area.curve.clear()

    def show_frames(self, frames: dict[str, int | None]) -> None:
        """The value of each area in the frame on the screen."""
        for row, area in enumerate(self.areas):
            frame = frames.get(area.panel.series.name)
            value = np.nan if frame is None else area.values[frame]
            computing = area.future is not None and not area.future.done()
            text = f"{area.progress.percent} %" if computing and np.isnan(value) else (
                "" if np.isnan(value) else f"{value:.1f}")
            if self.area_table.item(row, 1).text() != text:
                self.area_table.item(row, 1).setText(text)

    # ------------------------------------------------------------------ aux channels
    def chosen(self) -> list[int]:
        return [k for k in range(self.table.rowCount())
                if self.table.item(k, 0).checkState() == Qt.CheckState.Checked]

    def draw(self) -> None:
        """Draw the chosen channels that have been read; the first one is at the top."""
        for curve, *_ in self.curves:
            self.plot.removeItem(curve)
        self.curves = []
        chosen = self.chosen()
        ticks = []
        for row, k in enumerate(chosen):
            base = len(chosen) - 1 - row
            ticks.append((base + 0.45, self.rec.aux_names[k]))
            if k in self.loaded:
                self.curves.append((self.plot.plot(pen=plot_pen(k)), self.loaded[k], base))
        self.plot.getAxis("left").setTicks([ticks])
        self.plot.setYRange(-0.05, max(len(chosen), 1), padding=0)
        self.draw_range()

    def draw_range(self) -> None:
        """Only the part in view, with as many points as the screen can show."""
        start, stop = self.plot.getViewBox().viewRange()[0]
        for curve, trace, base in self.curves:
            x, y = trace.points(start, stop)
            curve.setData(x, base + 0.9 * (y - trace.low) / ((trace.high - trace.low) or 1.0))

    def show_time(self, at: float) -> None:
        for cursor in (self.cursor, self.area_cursor):
            cursor.setValue(at)
        if not self.rec.aux.size:
            return
        sample = self.rec.sample_at(at)
        self.table.blockSignals(True)
        for k in range(self.table.rowCount()):
            text = f"{self.loaded[k].values[sample]:.3f}" if k in self.loaded else ""
            if self.table.item(k, 1).text() != text:
                self.table.item(k, 1).setText(text)
        self.table.blockSignals(False)

    def strip(self) -> Strip | None:
        """The traces as they are on the screen, for a video; None if there are none."""
        plots = [(p, c) for p, c in ((self.area_plot, self.area_cursor), (self.plot, self.cursor)) if p.isVisible()]
        if not plots:
            return None
        pictures = []
        for plot, cursor in plots:
            cursor.hide()
            image = plot.grab().toImage().convertToFormat(QImage.Format.Format_RGB888)
            cursor.show()
            rows = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())
            pictures.append(rows[:, : 3 * image.width()].reshape(image.height(), image.width(), 3).copy())
        plot = plots[-1][0]
        inside = plot.mapFromScene(plot.getViewBox().sceneBoundingRect()).boundingRect()
        scale = pictures[-1].shape[1] / plot.width()
        start, stop = plot.getViewBox().viewRange()[0]
        width = min(p.shape[1] for p in pictures)
        return Strip(np.concatenate([p[:, :width] for p in pictures]), inside.left() * scale, inside.right() * scale,
                     start, stop, QColor(COLOR["accent"]).getRgb()[:3])
