"""The window in which the cells of a two-photon site are selected, on all of its days at once.

Two pages. "Select cells": the mean image and the activity map with the cells and the suggested ones; a click takes a suggestion, or
finds the cell at that place. "Check days": each doubtful cell as a row of small images, one per day; a click puts the cell to another place. What is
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
PINK = 3  # of the plot colours, for suggested cells: no other outline and no status has it
TEMPLATE, EVEN, MIXED, ACTIVITY = "Mean image", "Mean image, even brightness", "Mean image and activity map mixed", "Activity map"
DOUBTFUL, ALL, PARTIAL = "To check", "All cells", "Not on all days"
TILE, TILES = 132, 8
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


class Tile(QWidget):
    """The surround of one cell on one day. A click puts the cell there."""

    placed = Signal(int, int, float, float)
    toggled = Signal(int, int)

    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(TILE, TILE)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.cell = self.day = -1
        self._image: QImage | None = None
        self._path = QPainterPath()
        self._to_screen = QTransform()
        self._here, self._doubtful = True, False

    def show_cell(self, cell: int, day: int, image: np.ndarray, levels: tuple[float, float], center: np.ndarray, half: float, pixel: float,
                  outline: np.ndarray, others: Sequence[np.ndarray], here: bool, doubtful: bool) -> None:
        """``center``: what is in the middle; ``half``: how many rows are shown to each side of it."""
        self.cell, self.day, self._here, self._doubtful = cell, day, here, doubtful
        rows = np.round(center[0] + np.linspace(-half, half, TILE)).astype(int)
        columns = np.round(center[1] + np.linspace(-half, half, TILE) / pixel).astype(int)
        inside = np.ix_((rows >= 0) & (rows < image.shape[0]), (columns >= 0) & (columns < image.shape[1]))
        shown = np.zeros((TILE, TILE), np.uint8)
        part = image[np.ix_(np.clip(rows, 0, image.shape[0] - 1), np.clip(columns, 0, image.shape[1] - 1))]
        shown[inside] = np.clip((part[inside] - levels[0]) / (levels[1] - levels[0]) * 255, 0, 255)
        self._data = shown.tobytes()
        self._image = QImage(self._data, TILE, TILE, TILE, QImage.Format.Format_Grayscale8)
        scale = TILE / (2 * half)
        self._to_screen = QTransform().translate(TILE / 2, TILE / 2).scale(scale * pixel, scale).translate(-center[1] - 0.5, -center[0] - 0.5)
        self._path = self._to_screen.map(outline_path([outline]))
        self._others = self._to_screen.map(outline_path(others))
        self.setToolTip("Click the cell if it is somewhere else here. Right click: it is not here on this day.")
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        if self._image is None:
            p.fillRect(self.rect(), QColor(COLOR["window"]))
            return
        p.drawImage(0, 0, self._image)
        p.setPen(QPen(QColor(COLOR["idle"]), 1))
        p.drawPath(self._others)
        p.setPen(QPen(QColor(COLOR["warning" if self._doubtful else "accent" if self._here else "idle"]), 1.5,
                      Qt.PenStyle.SolidLine if self._here else Qt.PenStyle.DashLine))
        p.drawPath(self._path)
        if not self._here:
            p.fillRect(QRectF(0, TILE - 20, TILE, 20), QColor(COLOR["panel"]))
            p.setPen(QColor(COLOR["text"]))
            p.drawText(QRectF(0, TILE - 20, TILE, 20), Qt.AlignmentFlag.AlignCenter, "Not here?" if self._doubtful else "Not here")
        if self._doubtful:
            p.setPen(QPen(QColor(COLOR["warning"]), 3))
            p.drawRect(self.rect().adjusted(1, 1, -2, -2))

    def clear(self) -> None:
        self._image, self.cell = None, -1
        self.setToolTip("")
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._image is None or not self.rect().contains(event.position().toPoint()):
            return
        if event.button() == Qt.MouseButton.RightButton:
            self.toggled.emit(self.cell, self.day)
        elif event.button() == Qt.MouseButton.LeftButton:
            at = self._to_screen.inverted()[0].map(QPointF(event.position()))
            self.placed.emit(self.cell, self.day, at.y() - 0.5, at.x() - 0.5)


class SiteWindow(qt.Window):
    """Select the cells of a site and follow them over its days; see the text of the module.

    ``files``: ``(ExpID, path)`` of the site's adata files in the order of time. ``shown``: the ExpID to start with.
    ``may_save(ExpIDs)``: whether the files can be written now; it tells the person why not. ``seen``: where it is kept that the person
    knows the walkthrough. ``threaded`` = False calculates before it returns (tests).
    """

    def __init__(self, files: Sequence[tuple[int, Path]], shown: int | None = None, *, dialogs: Any = None, threaded: bool = True,
                 write: Callable[[Path, Any, str], Any] | None = None,
                 may_save: Callable[[list[int]], bool] = lambda _: True, seen: Seen | None = None):
        super().__init__("RoiQuest")
        self.dialogs = dialogs if dialogs is not None else qt.Dialogs(self)
        self.threaded = threaded
        self.backups: dict[Path, Path] = {}  # RoiQuest's: a copy of each file before it is written first
        self.write = write if write is not None else lambda path, variables, step: _persist.write(self, path, variables, step=step)
        self.may_save, self.seen = may_save, seen
        self.walkthrough: Walkthrough | None = None
        self.actiquest = None
        self.pending: list[tuple[int, int, np.ndarray]] = []  # layer, day and pixels of cells that are being followed
        self.site: SiteCells | None = None
        self.day = self.layer = 0
        self.chosen: set[int] = set()
        self.suggested: dict[int, CellCandidates] = {}
        self.row = 0
        self.rows: list[int] = []
        self._images: dict[tuple[int, int, str], np.ndarray] = {}
        self._levels: dict[tuple[int, int, str], tuple[float, float]] = {}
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
        self.layer_box = qt.Choice()
        self.layer_box.picked.connect(lambda _: self.show_layer(self.layer_box.currentIndex()))
        self.count_text = qt.label("", "", wrap=True)
        days.body.addWidget(self.day_list, 1)
        days.body.addLayout(qt.field("Layer", self.layer_box))
        days.body.addWidget(self.count_text)
        self.pages = QTabWidget()
        self.pages.addTab(self._select_page(), "Select cells")
        self.pages.addTab(self._check_page(), "Check days")
        self.pages.currentChanged.connect(lambda _: self.refresh())
        split = QSplitter()
        split.setChildrenCollapsible(False)
        split.setHandleWidth(SIZE["gap"])
        split.addWidget(days)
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
                          ("Space", self.blink), ("N", self.toggle_here)):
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
        middle.addLayout(qt.row(qt.label("Image"), self.kind, self.outlines_box, self.beside_box, contrast, self.reply))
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
        self.right_button = qt.button("Row is right, next (Enter)", self.row_right, "primary")
        self.rest_button = qt.button("All others are right", self.rest_right)
        self.row_text = qt.label("", "")
        panel.body.addLayout(qt.row(qt.label("Show"), self.which, self.right_button, self.rest_button, self.row_text))
        panel.body.addWidget(qt.label("Click the cell where it really is on a day. Right click a day to change between here and not here."))
        self.grid = QGridLayout()
        self.grid.setSpacing(SIZE["gap"] // 2)
        inside = QWidget()
        holder = QVBoxLayout(inside)
        holder.addLayout(self.grid)
        holder.addStretch(1)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.scroll.setWidget(inside)
        self.tiles: list[list[Tile]] = []
        self.heads: list[QLabel] = []
        self.names: list[QLabel] = []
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
            self.layer_box.set_items([str(z + 1) for z in range(site.n_layers)])
            self.layer_box.setCurrentIndex(0)
            ids = [e.exp_id for e in site.experiments]
            self.day = ids.index(shown) if shown in ids and any(site.cells) else site.first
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
                 "others. Each layer has its own cells: go through all of them.", page(0)),
            Step(self.find_panel, "Take the suggested cells", "The pink outlines are suggestions. Move the slider until they fit "
                 "most of the cells, then press the button. You can do that now.", page(0)),
            Step(self.picture, "Click the cells that are missing", "Click a cell that has no outline, here or in the activity map. Click an outline to "
                 "choose the cell; the Delete key deletes it on all days. The wheel zooms, dragging moves the image.", page(0)),
            Step(self.scroll, "Check the days", "Each row is one cell on all days. Only those that need a look are listed. "
                 "If the outlines are on the same cell, press Enter. If not, click where it really is. Right click a day on which it is not there.", page(1)),
            Step(self.save_button, "Save", "This writes the cells into the files of all days. Then calculate the activity in calliopy. "
                 "You can see this again with \"Walk me through this\"."),
        ]
        self.walkthrough = Walkthrough(self, steps)
        self.walkthrough.finished.connect(over)

    def _open_layers(self) -> list[int]:
        """The layers without cells."""
        return [z for z, cells in enumerate(self.site.cells) if not cells]

    def show_guide(self) -> None:
        """What to do next, by how far the cells are."""
        site = self.site
        doubts, empty = any(any(c.doubts()) for layer in site.cells for c in layer), self._open_layers()
        text, then = "", ""
        if self.pages.currentIndex() == 1:
            if self.rows and self.which.text() == DOUBTFUL:
                text = "Step 3 of 4: Is it the same cell on all days? Enter if it is. Else click where it is, or right click a day on which it is not there."
            elif doubts:
                text = "Step 3 of 4: Other layers have cells to check." if self.which.text() == DOUBTFUL else ""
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
            self._to_layer(empty[0])
        else:
            self.show_page(1)
            if not self.rows:
                self._next_layer()

    def _to_layer(self, z: int) -> None:
        self.layer_box.setCurrentIndex(z)
        self.show_layer(z)

    # ------------------------------------------------------------------ what is shown
    def show_page(self, k: int) -> None:
        self.pages.setCurrentIndex(k)
        self.refresh()

    def show_layer(self, z: int) -> None:
        self.layer = max(z, 0)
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
        self.count_text.setText(f"All layers: {every + some} cells.\n{every} on all days\n{some} not on all days"
                                + "".join(f"\nLeft out: exp {e}, {why}" for e, why in site.left_out))
        self.title_text.setText(f"Site {site.experiments[0].exp_id}, {len(site.experiments)} days")
        doubts = sum(any(c.doubts()) for each in site.cells for c in each)
        self.pages.setTabText(1, f"Check days ({doubts})" if doubts else "Check days")
        self.show_state()
        if self.pages.currentIndex() == 0:
            self.draw()
        else:
            self.list_rows()
        self.show_guide()

    def image_of(self, e: int, z: int, kind: str) -> np.ndarray:
        """An image as it is shown; kept, because the even brightness takes a moment."""
        key = (e, z, kind)
        if key not in self._images:
            exp, images = self.site.experiments[e], self.site.images(e, z)
            if kind == ACTIVITY and len(images) > 1:
                im = images[1]
            elif kind == MIXED:
                im = mixture(images, self.site.diameter, self.site.pixel)
            elif kind == EVEN:
                im = filter_template(exp.template[z], default_filter_size(self.site.shape))
            else:
                im = exp.template[z]
            self._images[key], self._levels[key] = im, limits(im)
        return self._images[key]

    # ------------------------------------------------------------------ page: select
    def draw(self) -> None:
        site, key = self.site, (self.day, self.layer, self.kind.text())
        im = self.image_of(*key)
        self.picture.set_values(im)
        self.picture.set_levels(*self._levels[key])
        where = f"Day {self.day + 1}, exp {site.experiments[self.day].exp_id}, layer {self.layer + 1}"
        self.picture.layout().itemAt(0).widget().setText(where)
        has_map = len(site.images(self.day, self.layer)) > 1
        self.beside_box.setEnabled(has_map)
        self.second.setVisible(has_map and self.beside_box.isChecked())
        self.picture.fill_place()
        if self.second.isVisibleTo(self):
            self.second.set_values(self.image_of(self.day, self.layer, ACTIVITY))
            self.second.set_levels(*self._levels[self.day, self.layer, ACTIVITY])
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
        if z in self.suggested:
            return
        self.suggest_state.set_status("active", "Looking for cells")

        def done(found: CellCandidates) -> None:
            if e != self.day:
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
        if self.site is not None and self.site.undo():
            self.refresh()

    def redo(self) -> None:
        if self.site is not None and self.site.redo():
            self.refresh()

    # ------------------------------------------------------------------ page: check the days
    def _make_tiles(self) -> None:
        n = len(self.site.experiments)
        for e, exp in enumerate(self.site.experiments):
            head = qt.label(f"Day {e + 1}  {exp.exp_id}")
            self.heads.append(head)
            self.grid.addWidget(head, 0, e + 1)
        for r in range(TILES):
            name = qt.label("", "")
            name.setFixedWidth(90)
            self.names.append(name)
            self.grid.addWidget(name, r + 1, 0)
            row = []
            for e in range(n):
                tile = Tile()
                tile.placed.connect(self.put)
                tile.toggled.connect(self.toggle_day)
                self.grid.addWidget(tile, r + 1, e + 1)
                row.append(tile)
            self.tiles.append(row)
        self.grid.setColumnStretch(n + 1, 1)

    def list_rows(self) -> None:
        """The cells that the choice names, the most doubtful first."""
        cells, what = self.site.cells[self.layer], self.which.text()
        keep = self.rows[self.row] if self.row < len(self.rows) else None
        if what == DOUBTFUL:
            worst = {k: min(c.match) for k, c in enumerate(cells) if any(c.doubts())}
            stay = [k for k in self.rows if k in worst]  # what is on the screen keeps its place
            self.rows = stay + sorted(set(worst) - set(stay), key=worst.get)
        else:
            self.rows = [k for k, c in enumerate(cells) if what == ALL or not c.everywhere]
        self.row = self.rows.index(keep) if keep in self.rows else min(self.row, max(len(self.rows) - 1, 0))
        self.draw_rows()

    def draw_rows(self) -> None:
        site, z = self.site, self.layer
        cells = site.cells[z]
        start = self.row // TILES * TILES
        half = 1.6 * site.diameter
        for r in range(TILES):
            k = self.rows[start + r] if start + r < len(self.rows) else None
            self.names[r].setText("" if k is None else f"{'▶ ' if start + r == self.row else ''}Cell {k + 1}")
            for e, tile in enumerate(self.tiles[r]):
                if k is None:
                    tile.clear()
                    continue
                c = cells[k]
                im = self.image_of(e, z, EVEN)
                middle = c.center(e)
                near = [o.pixels[e] for i, o in enumerate(cells) if i != k and np.abs((o.center(e) - middle) * (1, site.pixel)).max() < 2 * half]
                tile.show_cell(k, e, im, self._levels[e, z, EVEN], middle, half, site.pixel, c.pixels[e], near, c.here[e], c.doubts()[e])
        self.right_button.setEnabled(bool(self.rows))
        self.rest_button.setEnabled(self.which.text() == DOUBTFUL and bool(self.rows))
        self.row_text.setText(f"{self.row + 1} of {len(self.rows)}" if self.rows else "Nothing to check in this layer")

    def go_to_row(self, k: int) -> None:
        if self.pages.currentIndex() == 1 and 0 <= k < len(self.rows):
            self.row = k
            self.draw_rows()
            self.scroll.ensureWidgetVisible(self.names[k % TILES])

    def row_right(self) -> None:
        """The cell is right on all days; go on with the next."""
        if self.pages.currentIndex() != 1 or self.row >= len(self.rows):
            return
        self.site.set_checked(self.layer, [self.rows[self.row]])
        if self.which.text() == DOUBTFUL:
            self.refresh()
            if not self.rows:
                self._next_layer()
        else:
            self.go_to_row(self.row + 1)

    def rest_right(self) -> None:
        self.site.set_checked(self.layer, self.rows)
        self.refresh()
        self._next_layer()

    def _next_layer(self) -> None:
        """The next layer with something to check, if there is one."""
        for z, cells in enumerate(self.site.cells):
            if any(any(c.doubts()) for c in cells):
                self._to_layer(z)
                return

    def _to_row(self, cell: int) -> None:
        if cell in self.rows:
            self.row = self.rows.index(cell)

    def put(self, cell: int, day: int, row: float, column: float) -> None:
        """The cell is at this place on this day."""
        self._to_row(cell)
        self.site.move(self.layer, cell, day, row, column)
        self.refresh()

    def toggle_day(self, cell: int, day: int) -> None:
        self._to_row(cell)
        self.site.set_here(self.layer, [cell], day, not self.site.cells[self.layer][cell].here[day])
        self.refresh()

    # ------------------------------------------------------------------ saving
    def save(self, *, wait: bool = False) -> None:
        """Ask what has to be asked, and write the files beside the window. ``wait``: return when they are written."""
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

        def done(err: Exception | None) -> None:
            self.setEnabled(True)
            if err is not None:
                self.problem("The ROIs are not saved", err)
            self.refresh()

        self.setEnabled(False)  # the cells must not change meanwhile
        if wait:
            done(write())
        else:
            self.work(write, done, "Saving")
