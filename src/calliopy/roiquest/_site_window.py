"""The window in which the cells of a two-photon site are selected, on all of its days at once.

Two pages. "Select cells": the mean image and the activity map with the cells and the suggested ones; a click takes a suggestion, or
finds the cell at that place. "Check days": each doubtful cell as a row of small images, one per day; a click puts the cell to another place, and
the two answers below each image say whether it is there. The row stays until the person accepts the cell. What is
done with the cells is in :class:`calliopy.roiquest._site.SiteCells`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyqtgraph
from matplotlib.path import Path as Polygon
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QShortcut,
    QTransform,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from calliopy.protect import check_write
from calliopy.rois import default_filter_size, filter_template
from calliopy.rois._cells import CellCandidates, mixture

from .. import _qt as qt
from .._walkthrough import Seen, Step, Walkthrough, start_once
from ..dataviewer._panels import ImageView, _ImageBox
from ..labstyle import (
    COLOR,
    SIZE,
    Panel,
    ProblemStrip,
    SliderWithBox,
    StatusDot,
    plot_pen,
    set_kind,
)
from . import _persist, _site
from ._site import LIKELY, SiteCells

__all__ = ["SiteWindow"]

log = logging.getLogger("calliopy.roiquest")

SIDE_WIDTH = 300
GREEN = 0  # of the plot colours, for the arrows of the shifts
LONGER = 5  # times as long as the shifts are the arrows
MAP_HEIGHT = 170  # pixels on the screen
LEFT, EDGE = 110, 5  # width of what is left of the images, and space around the rows
PINK = 3  # of the plot colours, for suggested cells: no other outline and no status has it
TEMPLATE, EVEN, MIXED, ACTIVITY = "Mean image", "Mean image, even brightness", "Mean image and activity map mixed", "Activity map"
CHANNELS = ("Channel 1", "Channel 2")
DOUBTFUL, ALL, PARTIAL = "To check", "All cells", "Not on all days"
TILE, WIDEST, STRIP, TILES = 132, 170, 24, 8  # pixels of the small images, at least and at most, and of the answers below; rows
"""Size of a small image on the screen, and rows on a page."""


def edges(pixels: np.ndarray) -> np.ndarray:
    """Outline of pixels, as ``(n, 2, 2)`` line pieces between ``(row, column)`` corners; a pixel reaches 0.5 to each side."""
    if not len(pixels):
        return np.zeros((0, 2, 2))
    low = pixels.min(0) - 1
    mask = np.zeros(pixels.max(0) - low + 2, bool)
    mask[tuple((pixels - low).T)] = True
    r, c = np.nonzero(mask[1:] != mask[:-1])
    flat = np.stack([np.column_stack([r + 0.5, c - 0.5]), np.column_stack([r + 0.5, c + 0.5])], 1)
    r, c = np.nonzero(mask[:, 1:] != mask[:, :-1])
    upright = np.stack([np.column_stack([r - 0.5, c + 0.5]), np.column_stack([r + 0.5, c + 0.5])], 1)
    return np.concatenate([flat, upright]) + low


def outline_path(outlines: Sequence[np.ndarray]) -> QPainterPath:
    """The outlines of several cells as one path in image coordinates (x = column + 0.5)."""
    lines = np.concatenate([edges(p) for p in outlines]) if outlines else np.zeros((0, 2, 2))
    if not len(lines):
        return QPainterPath()
    points = lines.reshape(-1, 2) + 0.5
    return pyqtgraph.arrayToQPath(points[:, 1], points[:, 0], connect="pairs")


def arrows(places: np.ndarray, by: np.ndarray, head: float, pixel: float) -> QPainterPath:
    """Arrows from ``places`` in image coordinates; ``head``: length of their two short lines, in rows."""
    path = QPainterPath()
    for (r, c), (down, right) in zip(places + 0.5, by, strict=True):
        length = np.hypot(down, right * pixel)
        if length < 0.5:
            continue
        end = np.array([r + down, c + right])
        path.moveTo(c, r)
        path.lineTo(end[1], end[0])
        back = -np.array([down, right * pixel]) / length * min(head, length / 2)
        for turn in (0.5, -0.5):
            y, x = back[0] * np.cos(turn) - back[1] * np.sin(turn), back[0] * np.sin(turn) + back[1] * np.cos(turn)
            path.moveTo(end[1], end[0])
            path.lineTo(end[1] + x / pixel, end[0] + y)
    return path


def limits(image: np.ndarray) -> tuple[float, float]:
    good = image[np.isfinite(image)]
    low, high = np.percentile(good, (0.5, 99.7)) if good.size else (0.0, 1.0)
    return float(low), float(max(high, low + 1e-9))


def inside(points: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """The pixels inside a closed line of ``(row, column)`` points."""
    low = np.maximum(np.floor(points.min(0)).astype(int), 0)
    high = np.minimum(np.ceil(points.max(0)).astype(int) + 1, shape)
    if (high <= low).any() or len(points) < 3:
        return np.zeros((0, 2), int)
    grid = np.argwhere(np.ones(high - low, bool)) + low
    return grid[Polygon(points).contains_points(grid)]


class _DrawBox(_ImageBox):
    """While ``pen`` is on, dragging draws a line instead of moving the image."""

    line = Signal(object, bool)  # (n, 2) places so far, finished

    def __init__(self) -> None:
        super().__init__()
        self.pen = False
        self._places: list[tuple[float, float]] = []

    def mouseDragEvent(self, event, axis=None) -> None:
        if not self.pen or event.button() != Qt.MouseButton.LeftButton:
            super().mouseDragEvent(event, axis)
            return
        event.accept()
        if event.isStart():
            at = self.mapToView(event.buttonDownPos())
            self._places = [(at.y() - 0.5, at.x() - 0.5)]
        at = self.mapToView(event.pos())
        self._places.append((at.y() - 0.5, at.x() - 0.5))
        self.line.emit(np.array(self._places), event.isFinish())


class CellImage(ImageView):
    """An image with outlines. A click says where it was, ``outlined`` what was drawn while ``pen`` was on."""

    box = _DrawBox
    clicked = Signal(float, float, bool)  # row, column, with Shift
    outlined = Signal(object)  # (n, 2) rows and columns of the line

    def __init__(self, title: str):
        super().__init__(title, square=True)
        self.layers: dict[str, pyqtgraph.QtWidgets.QGraphicsPathItem] = {}
        # Told apart by colour only: dots and dashes can't be seen on outlines of a few pixels. The texts of the window name the colours.
        for name, pen in (("suggested", plot_pen(PINK)), ("cells", pyqtgraph.mkPen(COLOR["accent"], width=1.5)),
                          ("away", pyqtgraph.mkPen(COLOR["text_secondary"], width=1.5)), ("doubtful", pyqtgraph.mkPen(COLOR["warning"], width=2)),
                          ("chosen", pyqtgraph.mkPen(COLOR["text"], width=2.5))):
            item = pyqtgraph.QtWidgets.QGraphicsPathItem()
            item.setPen(pen)
            self.view.addItem(item)
            self.layers[name] = item
        self.arrows = []
        for pen in (plot_pen(GREEN), pyqtgraph.mkPen(COLOR["warning"], width=2.5)):
            item = pyqtgraph.QtWidgets.QGraphicsPathItem()
            item.setPen(pen)
            self.view.addItem(item)
            self.arrows.append(item)
        self.zoomed = False
        self.view.sigRangeChangedManually.connect(self._zoom)
        self.view.sigResized.connect(self.fill_place)
        self._drawn = pyqtgraph.PlotCurveItem(pen=pyqtgraph.mkPen(COLOR["text"], width=2))
        self.view.addItem(self._drawn)
        self.view.line.connect(self._on_line)
        scene = self._area.scene()
        scene.minDragTime = float("inf")  # else a click of more than half a second moves the image, and nothing is clicked
        scene.sigMouseClicked.connect(self._on_click)
        self.view.setCursor(Qt.CursorShape.CrossCursor)

    def _zoom(self, *_: Any) -> None:
        self.zoomed = True

    def fill_place(self, *_: Any) -> None:
        """Show the whole image as large as there is room, unless the person has zoomed."""
        if not self.zoomed and self.values is not None:
            self.view.setRange(self.image.boundingRect(), padding=0)

    def _on_click(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or not self.view.sceneBoundingRect().contains(event.scenePos()):
            return
        if event.double():
            return
        at = self.view.mapSceneToView(event.scenePos())
        self.clicked.emit(at.y() - 0.5, at.x() - 0.5, bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier))

    def _on_line(self, places: np.ndarray, finished: bool) -> None:
        self._drawn.setData(*(np.zeros((2, 0)) if finished else places.T[::-1] + 0.5))
        if finished:
            self.outlined.emit(places)

    def show_cells(self, name: str, outlines: Sequence[np.ndarray]) -> None:
        self.layers[name].setPath(outline_path(outlines))


class ShiftMap(QWidget):
    """A whole layer on one day, small, with an arrow for the movement of each cell since the first day. A click chooses the nearest cell."""

    picked = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._image: QImage | None = None
        self._of: Any = None
        self._places = np.zeros((0, 2))
        self._usual = self._odd = QPainterPath()
        self._ring: tuple[float, float, float] | None = None
        self._pixel = 1.0

    def show_day(self, of: Any, image: np.ndarray, levels: tuple[float, float], pixel: float, shifts: _site.Shifts, chosen: np.ndarray | None,
                 diameter: float, width: int) -> None:
        """``of``: names the image, so that it is made once; ``chosen``: the place of the cell with the box."""
        rows, columns = image.shape
        if of != self._of:
            shown = np.clip((np.nan_to_num(image) - levels[0]) / (levels[1] - levels[0]) * 255, 0, 255).astype(np.uint8)
            self._data = np.ascontiguousarray(shown).tobytes()
            self._image = QImage(self._data, columns, rows, columns, QImage.Format.Format_Grayscale8)
            self._of = of
        self._scale, self._pixel = min(width / (columns * pixel), MAP_HEIGHT / rows), pixel
        self.setFixedSize(round(columns * pixel * self._scale), round(rows * self._scale))
        self._which, self._places = shifts.which, shifts.place
        head = 5 / self._scale
        self._usual, self._odd = (arrows(shifts.place[m], shifts.by[m] * LONGER, head, pixel) for m in (~shifts.odd, shifts.odd))
        self._ring = None if chosen is None else (*chosen, max(diameter, 12 / self._scale))
        self.update()

    def paintEvent(self, _event) -> None:
        if self._image is None:
            return
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.SmoothPixmapTransform | QPainter.RenderHint.Antialiasing)
        p.drawImage(QRectF(self.rect()), self._image)
        p.scale(self._scale * self._pixel, self._scale)
        for path, color, width in ((self._usual, plot_pen(GREEN).color(), 1.2), (self._odd, QColor(COLOR["warning"]), 2)):
            pen = QPen(color, width)
            pen.setCosmetic(True)
            p.setPen(pen)
            p.drawPath(path)
        if self._ring is not None:
            r, c, size = self._ring
            pen = QPen(QColor(COLOR["text"]), 2)
            pen.setCosmetic(True)
            p.setPen(pen)
            p.drawEllipse(QPointF(c + 0.5, r + 0.5), size / self._pixel, size)

    def mouseReleaseEvent(self, event) -> None:
        if len(self._places) and event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            at = np.array([event.position().y() / self._scale, event.position().x() / self._scale / self._pixel])
            self.picked.emit(self._which[int(np.hypot(*((self._places - at) * (1, self._pixel)).T).argmin())])


class _Boxed(QWidget):
    """Holds the rows of small images, and draws a box around the chosen one."""

    def __init__(self) -> None:
        super().__init__()
        self.grid = QGridLayout()
        self.grid.setSpacing(SIZE["gap"])
        self.row: int | None = None

    def paintEvent(self, _event) -> None:
        if self.row is None:
            return
        p = QPainter(self)
        p.setPen(QPen(QColor(COLOR["accent"]), 2))
        box = self.grid.cellRect(self.row, 0).united(self.grid.cellRect(self.row, max(self.grid.columnCount() - 2, 0)))
        p.drawRect(box.adjusted(-3, -3, 3, 3))


class Tile(QWidget):
    """The surround of one cell on one day, and below it the answers "Here" and "Not here". A click in the image puts the cell there."""

    placed = Signal(int, int, float, float)
    said = Signal(int, int, bool)

    def __init__(self) -> None:
        super().__init__()
        self.size_ = TILE
        self.setFixedSize(TILE, TILE + STRIP)
        self.setMouseTracking(True)
        self.cell = self.day = -1
        self._image: QImage | None = None
        self._path = QPainterPath()
        self._to_screen = QTransform()
        self._here, self._doubtful, self._faint = True, False, False

    def show_cell(self, cell: int, day: int, image: np.ndarray, levels: tuple[float, float], center: np.ndarray, half: float, pixel: float,
                  outline: np.ndarray, others: Sequence[np.ndarray], here: bool, doubtful: bool, faint: bool = False,
                  size: int = TILE) -> None:
        """``center``: what is in the middle; ``half``: how many rows are shown to each side of it; ``size``: of the image on the screen."""
        self.cell, self.day, self._here, self._doubtful, self._faint, self.size_ = cell, day, here, doubtful, faint, size
        self.setFixedSize(size, size + STRIP)
        rows = np.round(center[0] + np.linspace(-half, half, size)).astype(int)
        columns = np.round(center[1] + np.linspace(-half, half, size) / pixel).astype(int)
        inside = np.ix_((rows >= 0) & (rows < image.shape[0]), (columns >= 0) & (columns < image.shape[1]))
        shown = np.zeros((size, size), np.uint8)
        part = image[np.ix_(np.clip(rows, 0, image.shape[0] - 1), np.clip(columns, 0, image.shape[1] - 1))]
        shown[inside] = np.clip((part[inside] - levels[0]) / (levels[1] - levels[0]) * 255, 0, 255)
        self._data = shown.tobytes()
        self._image = QImage(self._data, size, size, size, QImage.Format.Format_Grayscale8)
        scale = size / (2 * half)
        self._to_screen = QTransform().translate(size / 2, size / 2).scale(scale * pixel, scale).translate(-center[1] - 0.5, -center[0] - 0.5)
        self._path = self._to_screen.map(outline_path([outline]))
        self._others = self._to_screen.map(outline_path(others))
        self.setToolTip("Click the cell in the image if the outline is at the wrong place.")
        self.update()

    def _answer(self, here: bool) -> QRectF:
        half = self.size_ / 2
        return QRectF(0 if here else half, self.size_, half, STRIP)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        if self._image is None:
            return
        color = QColor(COLOR["warning" if self._doubtful else "accent" if self._here else "text_secondary"])
        p.drawImage(0, 0, self._image)
        p.setClipRect(0, 0, self.size_, self.size_)
        if not self._here:
            p.setOpacity(0.6)
            p.fillRect(QRectF(0, 0, self.size_, self.size_), QColor(COLOR["image_background"]))
            p.setOpacity(1)
        p.setPen(QPen(QColor(COLOR["idle"]), 1))
        p.drawPath(self._others)
        p.setPen(QPen(color, 1.5))
        p.drawPath(self._path)
        if self._doubtful:  # what the program thinks is above, what is concluded below
            place = QRectF(0, 0, self.size_, STRIP)
            p.fillRect(place, QColor(COLOR["panel"]))
            p.drawText(place, Qt.AlignmentFlag.AlignCenter, "Perhaps gone" if self._faint else "Same cell?")
        p.setClipping(False)
        for here, text in ((True, "Here"), (False, "Not here")):
            place, holds = self._answer(here), here == self._here
            p.fillRect(place, QColor(COLOR["accent"]) if holds else QColor(COLOR["control"]))
            p.setPen(QColor(COLOR["on_accent" if holds else "text"]))
            p.drawText(place, Qt.AlignmentFlag.AlignCenter, f"✓ {text}" if holds else text)
        if self._doubtful:
            p.setPen(QPen(QColor(COLOR["warning"]), 3))
            p.drawRect(self.rect().adjusted(1, 1, -2, -2))

    def clear(self) -> None:
        self._image, self.cell = None, -1
        self.setToolTip("")
        self.update()

    def mouseMoveEvent(self, event) -> None:
        self.setCursor(Qt.CursorShape.CrossCursor if event.position().y() < self.size_ else Qt.CursorShape.PointingHandCursor)

    def mouseReleaseEvent(self, event) -> None:
        at = QPointF(event.position())
        if self._image is None or not self.rect().contains(at.toPoint()):
            return
        if event.button() == Qt.MouseButton.LeftButton:
            if at.y() >= self.size_:
                self.said.emit(self.cell, self.day, self._answer(True).contains(at))
                return
            at = self._to_screen.inverted()[0].map(at)
            self.placed.emit(self.cell, self.day, at.y() - 0.5, at.x() - 0.5)


class _Rows(QScrollArea):
    """Says when there is another width for the images."""

    resized = Signal()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self.resized.emit()


class SiteWindow(qt.Window):
    """Select the cells of a site and follow them over its days; see the text of the module.

    ``files``: ``(ExpID, path)`` of the site's adata files in the order of time. ``shown``: the ExpID to start with.
    ``may_save(ExpIDs)``: whether the files can be written now; it tells the person why not. ``seen``: where it is kept that the person
    knows the walkthrough. ``saved(text)`` is told what was saved; then the window closes. ``threaded`` = False calculates before it returns (tests).
    """

    def __init__(self, files: Sequence[tuple[int, Path]], shown: int | None = None, *, dialogs: Any = None, threaded: bool = True,
                 write: Callable[[Path, Any, str], Any] | None = None,
                 may_save: Callable[[list[int]], bool] = lambda _: True, seen: Seen | None = None,
                 saved: Callable[[str], None] = lambda _: None):
        super().__init__("RoiQuest")
        self.dialogs = dialogs if dialogs is not None else qt.Dialogs(self)
        self.threaded = threaded
        self.backups: dict[Path, Path] = {}  # a copy of a file while it is written
        self.write = write if write is not None else self._write
        self.may_save, self.seen, self.saved = may_save, seen, saved
        self.walkthrough: Walkthrough | None = None
        self.actiquest = None
        self.pending: list[tuple[int, int, np.ndarray]] = []  # layer, day and pixels of cells that are being followed
        self.site: SiteCells | None = None
        self.day = self.layer = 0
        self.shown_channel = 0  # what is looked at; site.channel is the one that cells are selected on
        self.chosen: set[int] = set()
        self.without_cells: set[int] = set()  # layers in which there are none, as the person said
        self.suggested: dict[int, CellCandidates] = {}
        self.row = 0
        self.rows: list[int] = []
        self._now: int | None = None  # key of the cell in the row with the box
        self._corrected: set[int] = set()  # keys of cells that stay in the list until the person accepts the cell
        self._middles: dict[tuple[int, int], np.ndarray] = {}  # key and day: what the small image shows stays, only the outline moves
        self._images: dict[tuple[int, int, int, str], np.ndarray] = {}
        self._levels: dict[tuple[int, int, int, str], tuple[float, float]] = {}
        self._pool = ThreadPoolExecutor(1, "roi-site")
        self._waiting: list[tuple[Future, Callable[[Any], None], str, Callable[[], None]]] = []
        self._build()
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self.poll)
        self._timer.start()
        self.fit(1600, 980)
        self.show()
        self.open(files, shown)

    # ------------------------------------------------------------------ parts of the window
    def _build(self) -> None:
        self.title_text = qt.label("", "")
        self.state = StatusDot("idle", "")
        self.save_button = qt.button("Save", self.save, "primary")
        self.undo_button = qt.button("Undo", self.undo)
        self.walk_button = qt.button("Walk me through this", self.walk)
        bar = QFrame()
        set_kind(bar, "bar")
        line = QHBoxLayout(bar)
        line.addWidget(self.title_text)
        self.select_on, self.look_at = qt.Choice(CHANNELS), qt.Choice(CHANNELS)
        self.select_on.picked.connect(lambda _: self.use_channel(self.select_on.currentIndex()))
        self.look_at.picked.connect(lambda _: self.show_channel(self.look_at.currentIndex()))
        self.channel_bar = QWidget()
        choices = qt.row(qt.label("Select cells on"), self.select_on, qt.label("Show (C)"), self.look_at)
        choices.setContentsMargins(SIZE["gap"], 0, 0, 0)
        self.channel_bar.setLayout(choices)
        self.channel_bar.setToolTip("Both channels have the same ROIs. New cells are suggested, outlined and followed by the images of the first choice.")
        self.channel_bar.hide()
        line.addWidget(self.channel_bar)
        line.addStretch(1)
        for part in (self.state, self.walk_button, self.undo_button, self.save_button):
            line.addWidget(part)
        self.problems = ProblemStrip()
        self.problems.findChild(QLabel).setTextFormat(Qt.TextFormat.PlainText)
        self.guide = qt.label("", "")
        self.next_button = qt.button("", self.go_on)
        size = self.next_button.sizePolicy()
        size.setRetainSizeWhenHidden(True)  # what is below stays where it is
        self.next_button.setSizePolicy(size)

        days = Panel("Days")
        self.day_list = qt.TextList(several=False)
        self.day_list.changed.connect(self._day_chosen)
        days.body.addWidget(self.day_list, 1)
        layers = self.layer_panel = Panel("Layers")
        self.layer_list = qt.TextList(several=False)
        self.layer_list.changed.connect(self._layer_chosen)
        self.none_box = QCheckBox("This layer has no cells")
        self.none_box.clicked.connect(self._none_here)
        self.count_text = qt.label("", "", wrap=True)
        layers.body.addWidget(self.layer_list, 1)
        layers.body.addWidget(self.none_box)
        layers.body.addWidget(self.count_text)
        progress = self.progress_panel = Panel("Progress")
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.steps = [StatusDot("idle", "") for _ in range(3)]
        self.overall = qt.label("", "", wrap=True)
        for part in (self.overall, self.progress, *self.steps):
            progress.body.addWidget(part)
        left = QWidget()
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(SIZE["gap"])
        column.addWidget(days, 1)
        column.addWidget(layers, 1)
        column.addWidget(progress)
        self.pages = QTabWidget()
        self.pages.addTab(self._select_page(), "Select cells")
        self.pages.addTab(self._check_page(), "Check days")
        self.pages.currentChanged.connect(lambda _: self.refresh())
        split = QSplitter()
        split.setChildrenCollapsible(False)
        split.setHandleWidth(SIZE["gap"])
        split.addWidget(left)
        split.addWidget(self.pages)
        split.setStretchFactor(1, 1)
        split.setSizes([230, 1370])
        content = QVBoxLayout()
        content.setContentsMargins(*[SIZE["gap"]] * 4)
        content.setSpacing(SIZE["gap"])
        content.addWidget(self.problems)
        content.addLayout(qt.row(self.guide, self.next_button))
        content.addWidget(split, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(bar)
        layout.addLayout(content, 1)
        for keys, act in (("Ctrl+S", self.save), ("Ctrl+Z", self.undo), ("Ctrl+Y", self.redo), ("Delete", self.delete), ("+", lambda: self.resize_cell(1)),
                          ("-", lambda: self.resize_cell(-1)), ("Escape", lambda: self.choose(set())), ("Return", self.row_right), ("Enter", self.row_right),
                          ("Up", lambda: self.arrow(-1, 0)), ("Down", lambda: self.arrow(1, 0)), ("Left", lambda: self.arrow(0, -1)),
                          ("Right", lambda: self.arrow(0, 1)), ("Ctrl+A", self.choose_all), ("O", self.pen_button.click),
                          ("Space", self.blink), ("N", self.toggle_here), ("C", self.other_channel)):
            QShortcut(QKeySequence(keys), self, lambda act=act: act() if self.isEnabled() else None)

    def _select_page(self) -> QWidget:
        self.picture, self.second = CellImage(""), CellImage("Activity map")
        for picture in (self.picture, self.second):
            picture.clicked.connect(self.click)
            picture.outlined.connect(self.draw_by_hand)
        self._following = False
        self.picture.view.sigRangeChanged.connect(lambda *_: self._same_part(self.picture, self.second))
        self.second.view.sigRangeChanged.connect(lambda *_: self._same_part(self.second, self.picture))
        self.kind = qt.Choice((TEMPLATE, EVEN, MIXED, ACTIVITY))
        self.kind.picked.connect(lambda _: self.draw())
        self.outlines_box = QCheckBox("Outlines (Space)")
        self.outlines_box.setChecked(True)
        self.outlines_box.toggled.connect(lambda _: self.draw_cells())
        self.beside_box = QCheckBox("Activity map beside it")
        self.beside_box.setChecked(True)
        self.beside_box.toggled.connect(lambda _: self.draw())
        self.shift_box = QCheckBox("Shifts since day 1")
        self.shift_box.setChecked(True)
        self.shift_box.setToolTip(f"Less the shift of all cells, {LONGER} times as long. Yellow: a cell that did not move as its neighbours.")
        self.shift_box.toggled.connect(lambda _: self.draw_cells())
        contrast = QCheckBox("Contrast")
        for picture in (self.picture, self.second):
            contrast.toggled.connect(picture.show_histogram)
        self.reply = qt.label("", "")
        find = self.find_panel = Panel("Suggested cells")
        self.amount = SliderWithBox(0, 100, round(100 * (1 - LIKELY)), 1)
        self.amount.value_changed.connect(lambda _: self.draw_cells())
        self.take_button = qt.button("Take the suggested cells", self.take_suggested, "primary")
        self.suggest_state = StatusDot("idle", "")
        find.body.addLayout(qt.field("Fewer, or more", self.amount))
        find.body.addWidget(self.take_button)
        find.body.addWidget(self.suggest_state)
        find.body.addWidget(qt.label("Pink outlines are suggestions. Click one to take only this one.", wrap=True))
        add = Panel("Add a cell")
        self.pen_button = qt.button("Draw an outline by hand (O)", self._pen)
        self.pen_button.setCheckable(True)
        add.body.addWidget(qt.label("Click a cell that has no outline, in either image. Its outline is found from both images.", wrap=True))
        add.body.addLayout(qt.row(self.pen_button))
        cell = Panel("Chosen cell")
        self.cell_text = qt.label("", "", wrap=True)
        self.here_button = qt.button("Not here on this day (N)", self.toggle_here)
        self.activity_button = qt.button("Show activity", self.show_activity)
        self.delete_button = qt.button("Delete on all days (Del)", self.delete, "danger")
        self.smaller, self.larger = qt.button("Smaller (-)", lambda: self.resize_cell(-1)), qt.button("Larger (+)", lambda: self.resize_cell(1))
        self.tag_box = qt.Choice(["No tag", *(f"Tag {k}" for k in range(1, 10))])
        self.tag_box.picked.connect(lambda _: self.tag())
        cell.body.addWidget(self.cell_text)
        for part in (qt.row(self.smaller, self.larger), qt.row(self.here_button), qt.row(self.activity_button), qt.row(self.delete_button), qt.field("Tag", self.tag_box)):
            cell.body.addLayout(part)
        cell.body.addWidget(qt.label("Blue: a cell. White: chosen. Yellow: to check. Grey: not here on this day.", wrap=True))
        cell.body.addWidget(qt.label("Click a cell to choose it, with Shift to choose several. The arrow keys move it on this day.", wrap=True))
        side = QWidget()
        side.setFixedWidth(SIDE_WIDTH)
        column = QVBoxLayout(side)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(SIZE["gap"])
        column.addWidget(find)
        column.addWidget(add)
        column.addWidget(cell)
        column.addStretch(1)
        page = QWidget()
        line = QHBoxLayout(page)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(SIZE["gap"])
        images = QHBoxLayout()
        images.setSpacing(SIZE["gap"])
        images.addWidget(self.picture, 1)
        images.addWidget(self.second, 1)
        middle = QVBoxLayout()
        middle.setSpacing(SIZE["gap"])
        middle.addLayout(images, 1)
        middle.addLayout(qt.row(qt.label("Image"), self.kind, self.outlines_box, self.beside_box, self.shift_box, contrast, self.reply))
        line.addLayout(middle, 1)
        line.addWidget(side)
        return page

    def _same_part(self, source: CellImage, other: CellImage) -> None:
        """Show the same part in both images."""
        if self._following or not other.isVisibleTo(self):
            return
        self._following = True  # pyqtgraph's own links of both axes never settle when the shape of the pixels is fixed
        try:
            other.zoomed = source.zoomed
            other.view.setRange(source.view.viewRect(), padding=0)
        finally:
            self._following = False

    def _check_page(self) -> QWidget:
        panel = Panel("The same cell on every day")
        self.which = qt.Choice((DOUBTFUL, ALL, PARTIAL))
        self.which.picked.connect(lambda _: self.list_rows())
        self.right_button = qt.button("Accept cell, next (Enter)", self.row_right, "primary")
        self.drop_button = qt.button("Delete cell (Del)", self.delete, "danger")
        self.wide_box = QCheckBox("Show more around")
        self.wide_box.toggled.connect(lambda _: self.draw_rows())
        self.rest_button = qt.button("Accept all others", self.rest_right)
        self.row_text = qt.label("", "")
        panel.body.addLayout(qt.row(qt.label("Show"), self.which, self.right_button, self.rest_button, self.drop_button, self.wide_box, self.row_text))
        panel.body.addWidget(qt.label("Is the outline at the wrong place? Click the cell in that image, and the outline moves there. Is the cell not "
                                      "there on that day? Press Not here. \"Accept cell\" means that it is there on all days on which you did not press Not here."))
        self.did = qt.label("", "")
        panel.body.addWidget(self.did)
        self.map_grid = QGridLayout()
        self.map_grid.setSpacing(SIZE["gap"])
        self.map_grid.setContentsMargins(EDGE, 0, EDGE, 0)
        panel.body.addLayout(self.map_grid)
        self.rows_widget = inside = _Boxed()
        self.grid = inside.grid
        holder = QVBoxLayout(inside)
        holder.setContentsMargins(EDGE, EDGE, EDGE, EDGE)
        holder.addLayout(self.grid)
        holder.addStretch(1)
        self.scroll = _Rows()
        self.scroll.resized.connect(self.draw_rows)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)  # else the size of the images changes with it
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.scroll.setWidget(inside)
        self.tiles: list[list[Tile]] = []
        self.maps: list[ShiftMap] = []
        self.heads: list[QLabel] = []
        self.names: list[QLabel] = []
        self.right_buttons: list[QPushButton] = []
        self.drop_buttons: list[QPushButton] = []
        self._order: list[int] = []  # keys of the cells to check as they were listed, so that rows keep their place
        panel.body.addWidget(self.scroll, 1)
        return panel

    # ------------------------------------------------------------------ work beside the window
    def work(self, fn: Callable[[], Any], done: Callable[[Any], None], what: str, over: Callable[[], None] = lambda: None) -> None:
        """Run ``fn`` in a thread, then ``over()``, and ``done(result)`` if there was no error, here."""
        if not self.threaded:
            try:
                result = fn()
            except Exception as err:  # noqa: BLE001 - shown
                over()
                self.problem(what, err)
            else:
                over()
                done(result)
            return
        self._waiting.append((self._pool.submit(fn), done, what, over))
        self.state.set_status("active", what)

    def poll(self) -> None:
        for job in [j for j in self._waiting if j[0].done()]:
            self._waiting.remove(job)
            future, done, what, over = job
            over()
            if (err := future.exception()) is not None:
                self.problem(what, err)
            else:
                done(future.result())
        self.show_state()

    def problem(self, what: str, err: Exception | str) -> None:
        """An error that stays until it is acknowledged."""
        log.error("ROIs, %s: %s", what, err, exc_info=err if isinstance(err, Exception) else None)
        self.problems.add(f"{what}: {err}")

    def show_state(self) -> None:
        if self._waiting:
            self.state.set_status("active", self._waiting[0][2])
        elif self.site is None:
            self.state.set_status("idle", "")
        elif self.site.to_save():
            self.state.set_status("warning", "Not saved")
        else:
            self.state.set_status("ok", "Saved")
        self.save_button.setEnabled(self.site is not None and not self._waiting)

    # ------------------------------------------------------------------ opening
    def open(self, files: Sequence[tuple[int, Path]], shown: int | None = None) -> None:
        def done(site: SiteCells) -> None:
            self.site = site
            ids = [e.exp_id for e in site.experiments]
            self.day = ids.index(shown) if shown in ids and any(site.cells) else site.first
            self.channel_bar.setVisible(site.n_channels > 1)
            self.shown_channel = site.channel
            for box in (self.select_on, self.look_at):
                box.setCurrentIndex(site.channel)
            for text in site.messages:
                self.problem("Files", text)
            self._make_tiles()
            try:
                for e in site.experiments:
                    check_write(e.path)
            except PermissionError as err:
                self.problem("Saving", f"You can look at the ROIs, but not save them: {err}")
            self.show_layer(0)
            doubts = sum(any(c.doubts()) for layer in site.cells for c in layer)
            self.show_page(1 if doubts else 0)
            start_once("roiquest", self.seen, self.walk)

        self.work(lambda: _site.read_site(files), done, "Reading the days and following the cells")

    def closeEvent(self, event) -> None:
        if not self.isEnabled():  # it is saving
            event.ignore()
            return
        if self.site is not None and self.site.unsaved:
            answer = self.dialogs.questdlg("RoiQuest", "The changes are not saved.", ("Save", "Do not save", "Cancel"), "Save")
            if answer == "Save":
                self.save(wait=True)
            if answer not in ("Save", "Do not save") or (answer == "Save" and self.site.unsaved):
                event.ignore()
                return
        self._timer.stop()
        self._pool.shutdown(wait=False, cancel_futures=True)
        if self.actiquest is not None and self.actiquest.exists():
            self.actiquest.close()
        super().closeEvent(event)

    # ------------------------------------------------------------------ guidance
    def walk(self) -> None:
        """Lead through the steps in the window."""
        if self.site is None or self.walkthrough is not None:
            return

        def over() -> None:
            self.walkthrough = None

        def page(k: int) -> Callable[[], None]:
            return lambda: self.show_page(k)

        steps = [
            Step(self.day_list, "The days of this site", "Each line is a recording. You choose the cells on one day, and they are placed on all "
                 "others.", page(0)),
            Step(self.layer_panel, "Go through all layers", "Each layer has its own cells. Here you see how many each one has, and which are not done yet. "
                 "The panel below says when everything is done.", page(0)),
            Step(self.find_panel, "Take the suggested cells", "The pink outlines are suggestions. Move the slider until they fit "
                 "most of the cells, then press the button. You can do that now.", page(0)),
            Step(self.picture, "Click the cells that are missing", "Click a cell that has no outline, here or in the activity map. Click an outline to "
                 "choose the cell; the Delete key deletes it on all days. The wheel zooms, dragging moves the image.", page(0)),
            Step(self.scroll, "Check the days", "Each row is one cell on all days. Only those that need a look are listed. "
                 "If all outlines are on the same cell, press Accept cell. If one is not, click the cell in that image, and the outline moves there. "
                 "If the cell is not there on that day, press Not here below the image. Delete cell removes it on all days.", page(1)),
            Step(self.save_button, "Save", "This writes the cells into the files of all days. Then calculate the activity in calliopy. "
                 "You can see this again with \"Walk me through this\"."),
        ]
        self.walkthrough = Walkthrough(self, steps)
        self.walkthrough.finished.connect(over)

    def _open_layers(self) -> list[int]:
        """The layers without cells, if the person did not say that there are none."""
        return [z for z, cells in enumerate(self.site.cells) if not cells and z not in self.without_cells]

    def _layer_chosen(self) -> None:
        if (rows := self.layer_list.chosen()) and rows[0] != self.layer:
            self.show_layer(rows[0])

    def _none_here(self, none: bool) -> None:
        (self.without_cells.add if none else self.without_cells.discard)(self.layer)
        self.refresh()

    def show_progress(self) -> None:
        """How far each layer is, and whether everything is done."""
        site = self.site
        doubts = [sum(any(c.doubts()) for c in layer) for layer in site.cells]
        empty, n, left = self._open_layers(), site.n_layers, sum(doubts)
        states = [("No cells yet", "warning") if z in empty else (f"{k} to check", "warning") if k else ("Done", "ok") for z, k in enumerate(doubts)]
        self.layer_list.fill([f"Layer {z + 1}   {len(layer)} cells" for z, layer in enumerate(site.cells)], states)
        self.layer_list.choose([self.layer])
        self.none_box.setEnabled(not site.cells[self.layer])
        self.none_box.setChecked(self.layer in self.without_cells and not site.cells[self.layer])
        selected, checked = n - len(empty), sum(not k and z not in empty for z, k in enumerate(doubts))
        ready, saved = not empty and not left, not site.to_save()
        self.progress.setRange(0, 2 * n + 1)
        self.progress.setValue(selected + checked + (ready and saved))
        for dot, good, text in zip(self.steps, (not empty, ready, ready and saved), (
                f"Cells selected: {selected} of {n} layers", f"Days checked: {checked} of {n} layers", "Saved" if saved and any(site.cells) else "Not saved"), strict=True):
            dot.set_status("ok" if good else "idle", text)
        self.overall.setText("Everything is done and saved." if ready and saved else "Ready to save." if ready else
                             f"Still to do: no cells yet in layer {', '.join(str(z + 1) for z in empty)}." if empty else f"Still to do: cells to check: {left}.")

    def show_guide(self) -> None:
        """What to do next, by how far the cells are."""
        site = self.site
        doubts, empty = any(any(c.doubts()) for layer in site.cells for c in layer), self._open_layers()
        text, then = "", ""
        if self.pages.currentIndex() == 1:
            if self.rows and self.which.text() == DOUBTFUL:
                text = "Step 3 of 4: Is it the same cell on all days? If not, click where it is, or press Not here. Then accept the cell (Enter)."
            elif doubts:
                text = "Step 3 of 4: Other layers have cells to check." if self.which.text() == DOUBTFUL else ""
            elif empty:
                text = "Step 3 of 4: Everything in the other layers is checked."
                then = f"Next: layer {empty[0] + 1}"
            elif site.to_save():
                text = "Step 4 of 4: Everything is checked. Save the cells."
        elif not site.cells[self.layer]:
            text = "Step 1 of 4: Move the slider until the pink outlines fit the cells, then take them."
        else:
            text = "Step 2 of 4: Click the cells that are missing. Click an outline to choose or delete a cell."
            then = f"Next: layer {empty[0] + 1}" if empty else "Next: check the days" if doubts else ""
        self.guide.setText(text)
        self.next_button.setText(then)
        self.next_button.setVisible(bool(then))

    def go_on(self) -> None:
        """To the next step."""
        if empty := self._open_layers():
            self.pages.setCurrentIndex(0)
            self._to_layer(empty[0])
        else:
            self.show_page(1)
            if not self.rows:
                self._next_layer()

    def _to_layer(self, z: int) -> None:
        self.show_layer(z)

    # ------------------------------------------------------------------ what is shown
    def show_page(self, k: int) -> None:
        self.pages.setCurrentIndex(k)
        self._forget_rows()
        self.refresh()

    def _forget_rows(self) -> None:
        self._corrected.clear()
        self._middles.clear()
        self.did.setText("")

    def show_layer(self, z: int) -> None:
        self.layer = max(z, 0)
        self.rows = []
        self._forget_rows()
        self.chosen = set()
        self.refresh()
        self.suggest()

    def _day_chosen(self) -> None:
        rows = self.day_list.chosen()
        if rows and rows[0] != self.day:
            self.day = rows[0]
            self.suggested.clear()
            self.refresh()
            self.suggest()

    def refresh(self) -> None:
        """Show everything again after a change."""
        site = self.site
        if site is None:
            return
        layer = site.cells[self.layer]
        self.chosen &= set(range(len(layer)))
        rows, states = [], []
        for e, exp in enumerate(site.experiments):
            here = sum(c.here[e] for c in layer)
            doubts = sum(c.doubts()[e] for c in layer)
            rows.append(f"Day {e + 1}   {exp.exp_id}")
            states.append((f"{doubts} to check", "warning") if doubts else (f"{here} of {len(layer)}", ""))
        self.day_list.fill(rows, states)
        self.day_list.choose([self.day])
        every, some = site.counts()
        self.count_text.setText(f"All layers: {every + some} cells, {some} of them not on all days"
                                + "".join(f"\nLeft out: exp {e}, {why}" for e, why in site.left_out))
        self.title_text.setText(f"Site {site.experiments[0].exp_id}, {len(site.experiments)} days")
        doubts = sum(any(c.doubts()) for each in site.cells for c in each)
        self.pages.setTabText(1, f"Check days ({doubts})" if doubts else "Check days")
        self.show_state()
        self.show_progress()
        if self.pages.currentIndex() == 0:
            self.draw()
        else:
            self.list_rows()
        self.show_guide()

    def use_channel(self, channel: int) -> None:
        """Select cells by the images of this channel, and show it."""
        if self.site is None or channel == self.site.channel:
            return
        self.site.channel = channel
        self.suggested.clear()
        self.show_channel(channel)
        self.suggest()

    def show_channel(self, channel: int) -> None:
        """Look at a channel. The cells are the same on both."""
        self.shown_channel = channel
        self.look_at.setCurrentIndex(channel)
        self.refresh()

    def other_channel(self) -> None:
        if self.site is not None and self.site.n_channels > 1:
            self.show_channel(1 - self.shown_channel)

    def levels_of(self, e: int, z: int, kind: str) -> tuple[float, float]:
        self.image_of(e, z, kind)
        return self._levels[e, z, self.shown_channel, kind]

    def image_of(self, e: int, z: int, kind: str) -> np.ndarray:
        """An image of the channel that is shown; kept, because the even brightness takes a moment."""
        key = (e, z, self.shown_channel, kind)
        if key not in self._images:
            images = self.site.images(e, z, self.shown_channel)
            if kind == ACTIVITY and len(images) > 1:
                im = images[1]
            elif kind == MIXED:
                im = mixture(images, self.site.diameter, self.site.pixel)
            elif kind == EVEN:
                im = filter_template(images[0], default_filter_size(self.site.shape))
            else:
                im = images[0]
            self._images[key], self._levels[key] = im, limits(im)
        return self._images[key]

    # ------------------------------------------------------------------ page: select
    def draw(self) -> None:
        site, key = self.site, (self.day, self.layer, self.kind.text())
        im = self.image_of(*key)
        self.picture.set_values(im)
        self.picture.set_levels(*self.levels_of(*key))
        where = f"Day {self.day + 1}, exp {site.experiments[self.day].exp_id}, layer {self.layer + 1}"
        channel = f", channel {self.shown_channel + 1}" if site.n_channels > 1 else ""
        self.picture.layout().itemAt(0).widget().setText(where + channel)
        self.second.layout().itemAt(0).widget().setText(f"Activity map{channel}")
        has_map = len(site.images(self.day, self.layer, self.shown_channel)) > 1
        self.beside_box.setEnabled(has_map)
        self.second.setVisible(has_map and self.beside_box.isChecked())
        self.picture.fill_place()
        if self.second.isVisibleTo(self):
            self.second.set_values(self.image_of(self.day, self.layer, ACTIVITY))
            self.second.set_levels(*self.levels_of(self.day, self.layer, ACTIVITY))
            self._same_part(self.picture, self.second)
        self.draw_cells()

    def _pending(self) -> list[np.ndarray]:
        """Cells of this image that are just being followed to the other days."""
        return [px for z, e, px in self.pending if (z, e) == (self.layer, self.day)]

    def _offered(self, least: float | None = None) -> list[np.ndarray]:
        """The suggested cells that are shown, by the slider; or those that are at least this likely."""
        found = self.suggested.get(self.layer)
        if found is None:
            return []
        least = 1 - self.amount.value() / 100 if least is None else least
        taken = self.site.taken(self.day, self.layer)
        for px in self._pending():
            taken[px[:, 0], px[:, 1]] = True
        return [p for p, likely in zip(found.pixels, found.likely, strict=True) if likely >= least and taken[p[:, 0], p[:, 1]].mean() < 0.25]

    def draw_cells(self) -> None:
        site, on = self.site, self.outlines_box.isChecked()
        if site is None:
            return
        groups: dict[str, list[np.ndarray]] = {k: [] for k in self.picture.layers}
        offered = self._offered()
        if on:
            groups["suggested"] = offered
            for k, c in enumerate(site.cells[self.layer]):
                name = "chosen" if k in self.chosen else "away" if not c.here[self.day] else "doubtful" if c.doubts()[self.day] else "cells"
                groups[name].append(c.pixels[self.day])
            groups["cells"] += self._pending()
        for name, outlines in groups.items():
            for picture in (self.picture, self.second):
                picture.show_cells(name, outlines)
        self.shift_box.setEnabled(self.day > 0)
        moved = site.shifts(self.layer, self.day)
        for k, m in enumerate((~moved.odd, moved.odd)):
            path = arrows(moved.place[m], moved.by[m] * LONGER, site.diameter / 2, site.pixel) if on and self.day > 0 and self.shift_box.isChecked() else QPainterPath()
            for picture in (self.picture, self.second):
                picture.arrows[k].setPath(path)
        found = self.suggested.get(self.layer)
        if found is not None:
            more = len(self._offered(0)) - len(offered)
            self.suggest_state.set_status("ok", f"{len(offered)} suggested" + (f", {more} less likely ones further right" if more else ""))
        self.take_button.setText(f"Take the {len(offered)} suggested cells" if offered else "Take the suggested cells")
        self.take_button.setEnabled(bool(offered))
        self._show_chosen()

    def _show_chosen(self) -> None:
        cells = [self.site.cells[self.layer][k] for k in sorted(self.chosen)]
        for part in (self.here_button, self.delete_button, self.tag_box):
            part.setEnabled(bool(cells))
        self.activity_button.setEnabled(bool(cells) and self.site.experiments[self.day].has_activity)
        for part in (self.smaller, self.larger):
            part.setEnabled(len(cells) == 1)
        if not cells:
            self.cell_text.setText("None")
            return
        n = len(self.site.experiments)
        self.cell_text.setText(f"{len(cells)} cells" if len(cells) > 1 else f"Cell {min(self.chosen) + 1}, on {sum(cells[0].here)} of {n} days")
        self.here_button.setText("Not here on this day (N)" if any(c.here[self.day] for c in cells) else "Here on this day (N)")
        self.tag_box.setCurrentIndex(int(cells[0].tag) if 0 <= cells[0].tag <= 9 else 0)

    def suggest(self) -> None:
        """Look for cells in this layer, beside the window."""
        z, e, site = self.layer, self.day, self.site
        channel = site.channel
        if z in self.suggested:
            return
        self.suggest_state.set_status("active", "Looking for cells")

        def done(found: CellCandidates) -> None:
            if e != self.day or channel != site.channel:
                return
            self.suggested[z] = found
            if z == self.layer:
                self.draw_cells()

        self.work(lambda: site.suggest(z, e), done, "Looking for cells")

    def click(self, row: float, column: float, several: bool = False) -> None:
        """Choose the cell there, or take the suggestion there, or find a cell there."""
        site, z = self.site, self.layer
        if site is None:
            return
        k = site.cell_at(self.day, z, row, column)
        if k is not None:
            self.reply.setText("")
            self.choose(self.chosen ^ {k} if several else {k})
            return
        at = np.floor([row + 0.5, column + 0.5]).astype(int)
        px = next((p for p in self._offered() if (p == at).all(1).any()), None)
        if px is None:
            px = site.outline(self.day, z, row, column, self._pending())
        if px is None:
            self.reply.setText("No cell added: there is no room beside the other cells, or no data at this place.")
            return
        self.add([px])

    def _pen(self) -> None:
        for picture in (self.picture, self.second):
            picture.view.pen = self.pen_button.isChecked()
        self.reply.setText("Draw around the cell with the left mouse button held down." if self.pen_button.isChecked() else "")

    def draw_by_hand(self, line: np.ndarray) -> None:
        """Add a cell with an outline that was drawn."""
        self.pen_button.setChecked(False)
        self._pen()
        site = self.site
        px = inside(line, site.shape)
        px = site.visible(px, self.day, self.layer)
        taken = site.taken(self.day, self.layer)
        px = px[~taken[px[:, 0], px[:, 1]]]
        if len(px) < _site.MIN_PIXELS:
            self.reply.setText(f"No cell added: fewer than {_site.MIN_PIXELS} pixels that are free.")
            return
        self.add([px])

    def add(self, outlines: list[np.ndarray]) -> None:
        """Add cells on this day and follow them to the others."""
        site, z, day = self.site, self.layer, self.day
        waiting = [(z, day, px) for px in outlines]
        self.pending += waiting  # they are shown at once

        def over() -> None:
            self.pending = [p for p in self.pending if not any(p is w for w in waiting)]

        def done(cells) -> None:
            new = site.add(z, cells)
            self.chosen = set(new) if len(new) == 1 and z == self.layer else self.chosen if z != self.layer else set()
            self.reply.setText(f"Cell {new[0] + 1} added." if len(new) == 1 else f"{len(new)} cells added.")
            self.refresh()

        self.draw_cells()
        self.work(lambda: site.placed(z, day, outlines), done, "Following the cells to the other days", over)

    def take_suggested(self) -> None:
        self.add(self._offered())

    def choose(self, which: set[int]) -> None:
        self.chosen = which
        self.draw_cells()

    def choose_all(self) -> None:
        if self.site is not None and self.pages.currentIndex() == 0:
            self.choose(set(range(len(self.site.cells[self.layer]))))

    def arrow(self, down: int, right: int) -> None:
        """Move the chosen cells on this day by a pixel; between the rows on the other page."""
        if self.pages.currentIndex() == 1:
            self.go_to_row(self.row + down)
        elif self.site is not None and self.chosen:
            self.site.shift(self.layer, self.chosen, self.day, (down, right))
            self.refresh()

    def show_activity(self) -> None:
        """The activity of the chosen cells on this day, in a window of its own."""
        site, e, z, which = self.site, self.day, self.layer, sorted(self.chosen)

        def done(traces: dict[int, np.ndarray]) -> None:
            if not traces:
                self.reply.setText("These cells have no activity in the file yet.")
                return
            from ._qt_actiquest import ActiQuestWindow

            cells = [SimpleNamespace(activity=v, rand_color_idx=k % 10 + 2) for k, v in traces.items()]
            if self.actiquest is not None and self.actiquest.exists():
                self.actiquest.load_new_rois(cells, list(traces))
            else:
                self.actiquest = ActiQuestWindow(cells, list(traces), size=(max(self.width() * 2 // 3, 400), max(self.height() * 2 // 3, 300)))

        if which:
            self.work(lambda: site.traces(e, z, which), done, "Reading the activity")

    def blink(self) -> None:
        self.outlines_box.toggle()

    def _target(self) -> tuple[set[int], int]:
        """The cells and the day that the keys and buttons change."""
        if self.pages.currentIndex() == 1:
            return ({self.rows[self.row]} if self.row < len(self.rows) else set()), self.day
        return self.chosen, self.day

    def toggle_here(self) -> None:
        if self.pages.currentIndex() == 0 and self.chosen:
            here = any(self.site.cells[self.layer][k].here[self.day] for k in self.chosen)
            self.site.set_here(self.layer, self.chosen, self.day, not here)
            self.refresh()

    def delete(self) -> None:
        which, _ = self._target()
        if self.site is not None and which:
            self.site.delete(self.layer, which)
            text = f"Cell {min(which) + 1} deleted" if len(which) == 1 else f"{len(which)} cells deleted"
            (self.did if self.pages.currentIndex() == 1 else self.reply).setText(f"{text} on all days. Undo brings it back.")
            self.chosen = set()
            self.refresh()

    def resize_cell(self, by: int) -> None:
        if self.pages.currentIndex() == 0 and len(self.chosen) == 1:
            self.site.resize(self.layer, min(self.chosen), by)
            self.refresh()

    def tag(self) -> None:
        self.site.set_tag(self.layer, self.chosen, self.tag_box.currentIndex())
        self.refresh()

    def undo(self) -> None:
        before = {c.key for c in self.site.cells[self.layer]} if self.site is not None else set()
        if self.site is not None and self.site.undo():
            for part in (self.did, self.reply):
                part.setText("The last change was taken back.")
            self.refresh()
            cells = self.site.cells[self.layer]
            back = [i for i, k in enumerate(self.rows) if cells[k].key not in before]
            if back:
                self.go_to_row(back[0])

    def redo(self) -> None:
        if self.site is not None and self.site.redo():
            self.refresh()

    # ------------------------------------------------------------------ page: check the days
    def _make_tiles(self) -> None:
        n = len(self.site.experiments)
        for e, exp in enumerate(self.site.experiments):
            head = qt.label(f"Day {e + 1}  {exp.exp_id}")
            self.heads.append(head)
            self.map_grid.addWidget(head, 0, e + 1)
            day = ShiftMap()
            day.picked.connect(self.pick)
            self.maps.append(day)
            self.map_grid.addWidget(day, 1, e + 1, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        about = qt.label(f"Arrows: how each cell moved since day 1, less the shift of all cells, {LONGER} times as long. Yellow: not as its neighbours. "
                         "Click a cell to see its row.", wrap=True)
        about.setFixedWidth(LEFT)
        self.map_grid.addWidget(about, 0, 0, 2, 1, Qt.AlignmentFlag.AlignTop)
        self.map_grid.setColumnStretch(n + 1, 1)
        for r in range(TILES):
            name = qt.label("", "")
            name.setFixedWidth(LEFT)
            right = qt.button("Accept cell", lambda r=r: self.row_right(r))
            drop = qt.button("Delete cell", lambda r=r: self.drop_row(r), "danger")
            self.names.append(name)
            self.right_buttons.append(right)
            self.drop_buttons.append(drop)
            left = QVBoxLayout()
            left.addStretch(1)
            left.addWidget(name)
            left.addWidget(right)
            left.addWidget(drop)
            left.addStretch(1)
            self.grid.addLayout(left, r + 1, 0)
            row = []
            for e in range(n):
                tile = Tile()
                tile.placed.connect(self.put)
                tile.said.connect(self.say_here)
                self.grid.addWidget(tile, r + 1, e + 1)
                row.append(tile)
            self.tiles.append(row)
        self.grid.setColumnStretch(n + 1, 1)

    def list_rows(self) -> None:
        """The cells that the choice names, the most doubtful first."""
        cells, what = self.site.cells[self.layer], self.which.text()
        at = {c.key: k for k, c in enumerate(cells)}
        keep = at.get(self._now)
        if what == DOUBTFUL:
            worst = {k: min(c.match) for k, c in enumerate(cells) if any(c.doubts())}
            worst |= {k: min(c.match) for k, c in enumerate(cells) if c.key in self._corrected}
            stay = [at[key] for key in self._order if at.get(key) in worst]  # what was listed keeps its place, also after Undo
            new = sorted(set(worst) - set(stay), key=worst.get)
            self._order += [cells[k].key for k in new]
            self.rows = stay + new
        else:
            self.rows = [k for k, c in enumerate(cells) if what == ALL or not c.everywhere]
        self.row = self.rows.index(keep) if keep in self.rows else min(self.row, max(len(self.rows) - 1, 0))
        self.draw_rows()

    def draw_rows(self) -> None:
        site, z = self.site, self.layer
        if site is None or self.pages.currentIndex() != 1:
            return
        cells = site.cells[z]
        start = self.row // TILES * TILES
        half = (4 if self.wide_box.isChecked() else 1.6) * site.diameter
        gap = self.grid.spacing()
        size = int(np.clip((self.scroll.viewport().width() - LEFT - 2 * EDGE) // len(site.experiments) - gap, TILE, WIDEST))
        now = cells[self.rows[self.row]] if self.row < len(self.rows) else None
        self._now = None if now is None else now.key
        for e, day in enumerate(self.maps):
            self.map_grid.setColumnMinimumWidth(e + 1, size)
            im = self.image_of(e, z, EVEN)
            day.show_day((e, z, self.shown_channel), im, self.levels_of(e, z, EVEN), site.pixel, site.shifts(z, e), None if now is None else now.center(e), site.diameter, size)
        self.rows_widget.row = None if now is None else self.row - start + 1
        self.rows_widget.update()
        for r in range(TILES):
            k = self.rows[start + r] if start + r < len(self.rows) else None
            self.names[r].setText("" if k is None else f"Cell {k + 1}")
            self.right_buttons[r].setVisible(k is not None)
            self.drop_buttons[r].setVisible(k is not None)
            for e, tile in enumerate(self.tiles[r]):
                if k is None:
                    tile.clear()
                    continue
                c = cells[k]
                im = self.image_of(e, z, EVEN)
                middle = self._middles.setdefault((c.key, e), c.center(e))
                near = [o.pixels[e] for i, o in enumerate(cells) if i != k and np.abs((o.center(e) - middle) * (1, site.pixel)).max() < 2 * half]
                tile.show_cell(k, e, im, self.levels_of(e, z, EVEN), middle, half, site.pixel, c.pixels[e], near, c.here[e], c.doubts()[e], c.faint[e], size)
        self.right_button.setEnabled(bool(self.rows))
        self.drop_button.setEnabled(bool(self.rows))
        self.rest_button.setEnabled(self.which.text() == DOUBTFUL and bool(self.rows))
        self.row_text.setText(f"{self.row + 1} of {len(self.rows)}" if self.rows else "Nothing to check in this layer")

    def go_to_row(self, k: int) -> None:
        if self.pages.currentIndex() == 1 and 0 <= k < len(self.rows):
            self.row = k
            self.draw_rows()
            self.scroll.ensureWidgetVisible(self.tiles[k % TILES][0])

    def row_right(self, r: int | None = None) -> None:
        """Accept the cell as it is shown on all days; go on with the next. ``r``: the row on the screen, else the one with the arrow."""
        if r is not None:
            self.row = self.row // TILES * TILES + r
        if self.pages.currentIndex() != 1 or self.row >= len(self.rows):
            return
        self._done_with([self.rows[self.row]])
        if self.which.text() == DOUBTFUL:
            self.refresh()
            if not self.rows:
                self._next_layer()
        else:
            self.go_to_row(self.row + 1)

    def drop_row(self, r: int) -> None:
        """Delete the cell of this row on the screen on all days."""
        self.row = self.row // TILES * TILES + r
        if self.row < len(self.rows):
            self.delete()

    def _done_with(self, which: list[int]) -> None:
        gone = {self.site.cells[self.layer][k].key for k in which}
        self._corrected -= gone
        self._middles = {k: v for k, v in self._middles.items() if k[0] not in gone}
        self.site.set_checked(self.layer, which)
        self.did.setText(f"Cell {which[0] + 1} accepted." if len(which) == 1 else f"{len(which)} cells accepted.")

    def rest_right(self) -> None:
        self._done_with(self.rows)
        self.refresh()
        self._next_layer()

    def _next_layer(self) -> None:
        """The next layer with something to check, if there is one."""
        for z, cells in enumerate(self.site.cells):
            if any(any(c.doubts()) for c in cells):
                self._to_layer(z)
                return

    def pick(self, cell: int) -> None:
        """Show the row of a cell that was clicked in one of the small maps."""
        self._corrected.add(self.site.cells[self.layer][cell].key)
        self.list_rows()
        if cell not in self.rows:
            self.which.setCurrentIndex(self.which.findText(ALL))
            self.list_rows()
        self.go_to_row(self.rows.index(cell))

    def _correct(self, cell: int) -> None:
        """This row is being corrected: it has the arrow, and stays where it is until the person accepts it."""
        if cell in self.rows:
            self.row = self.rows.index(cell)
        self._corrected.add(self.site.cells[self.layer][cell].key)

    def put(self, cell: int, day: int, row: float, column: float) -> None:
        """The cell is at this place on this day."""
        self._correct(cell)
        self.site.move(self.layer, cell, day, row, column)
        self.did.setText(f"Cell {cell + 1} moved on day {day + 1}. Look at the row, then press Accept cell.")
        self.refresh()

    def say_here(self, cell: int, day: int, here: bool) -> None:
        """The cell is there on this day, where the outline is; or it is not."""
        self._correct(cell)
        self.site.set_here(self.layer, [cell], day, here)
        self.did.setText(f"Cell {cell + 1} is there on day {day + 1}." if here else
                         f"Cell {cell + 1} is not there on day {day + 1}: it stays on the other days, and has no activity on this one.")
        self.refresh()

    # ------------------------------------------------------------------ saving
    def _write(self, path: Path, variables: Any, step: str) -> None:
        with _persist.backups_until_saved(self):
            _persist.write(self, path, variables, step=step)

    def save(self, *, wait: bool = False) -> None:
        """Ask what has to be asked, and write the files beside the window, which closes when all are written. ``wait``: return when they are."""
        site = self.site
        if site is None or self._waiting:
            return
        if not self.may_save([site.experiments[e].exp_id for e in site.to_save()]):
            return
        try:
            site.look_again()  # the activity may have been calculated since
        except Exception as err:  # noqa: BLE001 - shown
            self.problem("The ROIs are not saved", err)
            return
        doubts = sum(any(c.doubts()) for layer in site.cells for c in layer)
        lost = [site.experiments[e].exp_id for e in site.to_save() if site.loses_activity(e)]
        notes = []
        if doubts:
            notes.append(f"{doubts} cells were not checked on all days.")
        if lost:
            notes.append(f"The activity of exp {', '.join(map(str, lost))} is deleted, because cells are new or at another place. "
                         "Calculate it again afterwards. This needs the raw data.")
        if notes and self.dialogs.questdlg("Save ROIs", notes, ("Save", "Cancel"), "Save") != "Save":
            return

        def write() -> Exception | None:
            try:
                log.info("ROIs saved in %d adata files", len(site.save(self.write)))
            except Exception as err:  # noqa: BLE001 - shown
                return err
            return None

        ids = [site.experiments[e].exp_id for e in site.to_save()]
        n = sum(map(len, site.cells))

        def done(err: Exception | None) -> None:
            self.setEnabled(True)
            if err is not None:
                self.problem("The ROIs are not saved", err)
            self.refresh()
            if err is None and not site.unsaved and not site.to_save():
                left = "" if self.overall.text().startswith("Everything") else f" {self.overall.text()}"
                self.saved(f"{n} cell{"" if n == 1 else "s"} saved for exp {', '.join(map(str, ids))}.{left}" if ids else "The ROIs were saved already.")
                if not wait:  # else it is closing
                    self.close()

        self.setEnabled(False)  # the cells must not change meanwhile
        if wait:
            done(write())
        else:
            self.work(write, done, "Saving")
