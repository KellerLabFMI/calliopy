"""The window of the data viewer. It shows what the engine finds; all reading is done in threads."""

from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyqtgraph
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..data import FrameSeries, Recording, open_recording
from ..labstyle import COLOR, SIZE, Panel, ProblemStrip, StatusDot, icon, plot_pen, set_kind
from ._engine import Position, Trace, group_files, load_traces, mean_image

_SPEEDS = (0.1, 0.25, 0.5, 1, 2, 4, 8, 16)
_COLORMAPS = {"Grey": "CET-L1", "Magma": "magma"}
_TICK_MS = 33
_SHOWN_AT_FIRST = 6  # aux channels
_TEXT_LIMIT = 2_000_000  # characters of a text file


class ImagePanel(Panel):
    """The images of one series, with their histogram and the number of the frame."""

    def __init__(self, series: FrameSeries):
        super().__init__(series.name)
        self.series = series
        self.shown: tuple[int, int] | None = None  # frame and average on the screen
        self.pending: tuple[tuple[int, int], Future] | None = None
        self.image = pyqtgraph.ImageItem(axisOrder="row-major")
        self.histogram = pyqtgraph.HistogramLUTItem(self.image)
        self.histogram.gradient.hide()
        area = pyqtgraph.GraphicsLayoutWidget()
        self.view = area.addViewBox(lockAspect=True, invertY=True, enableMenu=False)
        self.view.addItem(self.image)
        area.addItem(self.histogram)
        self.frame_box = QSpinBox()
        self.frame_box.setRange(1, max(series.n_frames, 1))
        self.frame_box.setKeyboardTracking(False)
        self.frame_box.setPrefix("Frame ")
        self.frame_box.setSuffix(f" of {series.n_frames}")
        self.state = StatusDot()
        row = QHBoxLayout()
        row.addWidget(self.frame_box)
        row.addStretch()
        row.addWidget(self.state)
        self.body.addWidget(area, 1)
        self.body.addLayout(row)

    def show_position(self, frame: int | None) -> None:
        """Say which frame belongs to the present time."""
        if not self.series.linked:
            self.state.set_status("warning", "Not linked in time")
        elif frame is None:
            self.state.set_status("idle", "No image at this time")
        else:
            self.state.set_status("ok", "Linked")
        if frame is None:
            self.image.hide()
            return
        self.image.show()
        if not self.frame_box.hasFocus() or self.frame_box.value() != frame + 1:
            self.frame_box.blockSignals(True)
            self.frame_box.setValue(frame + 1)
            self.frame_box.blockSignals(False)

    def set_image(self, image: np.ndarray, what: tuple[int, int]) -> None:
        first = self.shown is None
        self.shown = what
        self.image.setImage(image, autoLevels=False)
        if first:
            self.adjust_contrast()
            self.view.autoRange(padding=0)

    def adjust_contrast(self) -> None:
        """Black and white at the 0.5th and 99.7th percentile of the image on the screen."""
        if self.image.image is not None:
            low, high = np.percentile(self.image.image, (0.5, 99.7))
            self.histogram.setLevels(low, max(high, low + 1))
            self.histogram.autoHistogramRange()


class TracePanel(Panel):
    """The aux channels above each other, each on its own scale, with the time cursor."""

    def __init__(self, rec: Recording):
        super().__init__("Aux traces")
        self.rec = rec
        self.pending: tuple[list[int], Future] | None = None
        self.loaded: dict[int, Trace] = {}
        self.curves: list[tuple] = []  # curve, trace, height of its zero line
        self.plot = pyqtgraph.PlotWidget()
        self.plot.setLabel("bottom", "Time (s)")
        self.plot.hideButtons()
        self.plot.setMouseEnabled(x=True, y=False)
        self.plot.setLimits(xMin=0, xMax=max(rec.duration, 1e-3))
        self.plot.setXRange(0, max(rec.duration, 1e-3), padding=0)
        self.plot.getAxis("left").setWidth(130)
        self.cursor = pyqtgraph.InfiniteLine(0, movable=True, pen=pyqtgraph.mkPen(COLOR["accent"], width=2))
        self.cursor.setZValue(10)
        self.plot.addItem(self.cursor)
        self.table = QTableWidget(len(rec.aux_names), 2)
        self.table.setHorizontalHeaderLabels(["Channel", "Value (V)"])
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        for k, name in enumerate(rec.aux_names):
            item = QTableWidgetItem(name)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if k < _SHOWN_AT_FIRST else Qt.CheckState.Unchecked)
            value = QTableWidgetItem()
            value.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.table.setItem(k, 0, item)
            self.table.setItem(k, 1, value)
        split = QSplitter()
        split.addWidget(self.plot)
        split.addWidget(self.table)
        split.setStretchFactor(0, 1)
        split.setSizes([900, 260])
        self.body.addWidget(split)
        self.plot.getViewBox().sigXRangeChanged.connect(lambda *_: self.draw_range())
        self.table.itemChanged.connect(lambda item: self.draw() if item.column() == 0 else None)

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
        self.cursor.blockSignals(True)
        self.cursor.setValue(at)
        self.cursor.blockSignals(False)
        if not self.rec.aux.size:
            return
        sample = self.rec.sample_at(at)
        self.table.blockSignals(True)
        for k in range(self.table.rowCount()):
            text = f"{self.loaded[k].values[sample]:.3f}" if k in self.loaded else ""
            if self.table.item(k, 1).text() != text:
                self.table.item(k, 1).setText(text)
        self.table.blockSignals(False)


class ViewerWindow(QMainWindow):
    """Images and aux traces of a recording, moved together; see :func:`calliopy.dataviewer.open_viewer`."""

    def __init__(self, paths, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("calliopy data viewer")
        self.resize(1280, 820)
        self.groups = group_files(paths)
        self.position: Position | None = None
        self.images: list[ImagePanel] = []
        self.traces: TracePanel | None = None
        self._opening: Future | None = None
        self._drawn = None
        self._images_pool = ThreadPoolExecutor(1, "images")
        self._traces_pool = ThreadPoolExecutor(1, "traces")

        self.status = StatusDot("idle", "No recording")
        self.recordings = QComboBox()
        self.recordings.addItems([g.name for g in self.groups])
        bar = QFrame()
        set_kind(bar, "bar")
        row = QHBoxLayout(bar)
        row.addWidget(self._label("Recording"))
        row.addWidget(self.recordings)
        row.addWidget(self.status)
        row.addStretch()
        self.time_label = QLabel()
        set_kind(self.time_label, "numbers")
        row.addWidget(self.time_label)

        self.problems = ProblemStrip()
        self.tabs = QTabWidget()
        self.tabs.addTab(self._playback_tab(), "Recording")
        self.tabs.addTab(self._text_tab(), "Text files")

        content = QVBoxLayout()
        gap = SIZE["gap"]
        content.setContentsMargins(gap, gap, gap, gap)
        content.setSpacing(gap)
        content.addWidget(self.problems)
        content.addWidget(self.tabs, 1)
        middle = QWidget()
        layout = QVBoxLayout(middle)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(bar)
        layout.addLayout(content, 1)
        self.setCentralWidget(middle)

        for key, act in ((Qt.Key.Key_Space, self.toggle_play), (Qt.Key.Key_Left, lambda: self.step(-1)),
                         (Qt.Key.Key_Right, lambda: self.step(1)),
                         ("Shift+Left", lambda: self.step(-10)), ("Shift+Right", lambda: self.step(10))):
            QShortcut(QKeySequence(key), self, act)
        self.recordings.currentIndexChanged.connect(self.open_group)
        self._last_tick = time.monotonic()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(_TICK_MS)
        if self.groups:
            self.open_group(0)
            if not any(g.images for g in self.groups) and any(g.texts for g in self.groups):
                self.tabs.setCurrentIndex(1)

    # ------------------------------------------------------------------ layout
    @staticmethod
    def _label(text: str) -> QLabel:
        label = QLabel(text)
        set_kind(label, "secondary")
        return label

    def _playback_tab(self) -> QWidget:
        self.play_button = QPushButton("Play")
        self.play_button.setIcon(icon("play", "on_accent"))
        self.play_button.setCheckable(True)
        self.play_button.setMinimumWidth(100)
        set_kind(self.play_button, "primary")
        self.speed = QComboBox()
        self.speed.addItems([f"{s:g} x" for s in _SPEEDS])
        self.speed.setCurrentIndex(_SPEEDS.index(1))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # the arrow keys step by a frame
        self.average = QSpinBox()
        self.average.setRange(1, 200)
        self.average.setSuffix(" frames")
        self.colormap = QComboBox()
        self.colormap.addItems(list(_COLORMAPS))
        contrast = QPushButton("Adjust contrast")
        row = QHBoxLayout()
        row.setSpacing(SIZE["gap"])
        row.addWidget(self.play_button)
        row.addWidget(self._label("Speed"))
        row.addWidget(self.speed)
        row.addWidget(self.slider, 1)
        row.addWidget(self._label("Average"))
        row.addWidget(self.average)
        row.addWidget(self._label("Colors"))
        row.addWidget(self.colormap)
        row.addWidget(contrast)
        self.image_area = QSplitter()
        self.main_split = QSplitter(Qt.Orientation.Vertical)
        self.main_split.addWidget(self.image_area)
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, SIZE["gap"], 0, 0)
        layout.setSpacing(SIZE["gap"])
        layout.addLayout(row)
        layout.addWidget(self.main_split, 1)
        self.play_button.toggled.connect(self._show_playing)
        self.slider.valueChanged.connect(self._slider_moved)
        self.colormap.currentTextChanged.connect(self._set_colormap)
        contrast.clicked.connect(lambda: [p.adjust_contrast() for p in self.images])
        return tab

    def _text_tab(self) -> QWidget:
        self.text_list = QListWidget()
        set_kind(self.text_list, "sidelist")
        self.text_view = QPlainTextEdit()
        self.text_view.setReadOnly(True)
        set_kind(self.text_view, "log")
        split = QSplitter()
        split.addWidget(self.text_list)
        split.addWidget(self.text_view)
        split.setStretchFactor(1, 1)
        split.setSizes([260, 900])
        self.text_list.currentRowChanged.connect(self._show_text)
        return split

    # ------------------------------------------------------------------ opening
    def open_group(self, k: int) -> None:
        """Open the recording number ``k`` (0-based) of the files; the present one closes."""
        group = self.groups[k]
        self.play_button.setChecked(False)
        self.problems.clear()
        self.position, self._drawn = None, None
        for panel in self.images:
            panel.setParent(None)
            panel.deleteLater()
        self.images = []
        if self.traces is not None:
            self.traces.setParent(None)
            self.traces.deleteLater()
            self.traces = None
        self.time_label.setText("")
        self.status.set_status("active", "Opening")
        self.setWindowTitle(f"{group.name} - calliopy data viewer")
        self.text_list.clear()
        self.text_view.clear()
        self.text_list.addItems([p.name for p in group.texts])
        self.tabs.setTabEnabled(1, bool(group.texts))
        if group.texts:
            self.text_list.setCurrentRow(0)
        if self._opening is not None:
            self._opening.cancel()
        self._opening = self._images_pool.submit(open_recording, group.aux_file, files=group.images)

    def _opened(self, rec: Recording) -> None:
        self.position = Position(rec)
        for line in rec.problems:
            self.problems.add(line)
        for series in rec.series.values():
            panel = ImagePanel(series)
            panel.frame_box.valueChanged.connect(lambda n, name=series.name: self._frame_typed(name, n - 1))
            self.images.append(panel)
            self.image_area.addWidget(panel)
        self.image_area.setVisible(bool(self.images))
        self.image_area.setSizes([1000] * len(self.images))
        self._set_colormap(self.colormap.currentText())
        if rec.aux.size:
            self.traces = TracePanel(rec)
            self.traces.cursor.sigDragged.connect(lambda line: self.go_to_time(line.value()))
            self.traces.plot.scene().sigMouseClicked.connect(self._plot_clicked)
            self.main_split.addWidget(self.traces)
            self.main_split.setSizes([500, 300])
        self.slider.blockSignals(True)
        if self.position.by_time:
            self.slider.setRange(0, round(rec.duration * 1000))
        else:
            self.slider.setRange(0, max([rec.series[n].n_frames - 1 for n in self.position.loose], default=0))
        self.slider.blockSignals(False)
        unknown = [n for n, s in rec.series.items() if not s.linked]
        given = {p.name for p in self.groups[self.recordings.currentIndex()].images}
        for name in sorted(n for n in given if not _opened_name(n, rec)):
            self.problems.add(f"{name} cannot be shown: this type of file is not known to the viewer")
        if not rec.series and not rec.aux.size:
            self.status.set_status("warning", "Nothing to show")
        elif unknown:
            self.status.set_status("warning", "Open, not all images are linked in time")
        else:
            self.status.set_status("ok", "Open")

    # ------------------------------------------------------------------ moving
    def go_to_time(self, at: float) -> None:
        if self.position is not None:
            self.position.go_to_time(at)

    def step(self, n: int) -> None:
        self.play_button.setChecked(False)
        if self.position is not None:
            self.position.step(n)

    def toggle_play(self) -> None:
        self.play_button.toggle()

    def _show_playing(self, playing: bool) -> None:
        self.play_button.setText("Pause" if playing else "Play")
        self.play_button.setIcon(icon("pause" if playing else "play", "on_accent"))

    def _slider_moved(self, value: int) -> None:
        if self.position is None:
            return
        if self.position.by_time:
            self.position.go_to_time(value / 1000)
        else:
            self.position.go_to_loose(value)

    def _frame_typed(self, name: str, frame: int) -> None:
        if self.position is not None:
            self.position.go_to_frame(name, frame)

    def _plot_clicked(self, event) -> None:
        view = self.traces.plot.getViewBox()
        if event.button() == Qt.MouseButton.LeftButton and view.sceneBoundingRect().contains(event.scenePos()):
            self.go_to_time(view.mapSceneToView(event.scenePos()).x())

    # ------------------------------------------------------------------ showing
    def _set_colormap(self, name: str) -> None:
        for panel in self.images:
            panel.image.setColorMap(pyqtgraph.colormap.get(_COLORMAPS[name]))

    def _show_text(self, row: int) -> None:
        group = self.groups[max(self.recordings.currentIndex(), 0)]
        if not 0 <= row < len(group.texts):
            return
        self.text_view.setPlainText(_read_text(group.texts[row]))

    def tick(self) -> None:
        """Take what the threads have read, and ask them for what the present position needs."""
        now = time.monotonic()
        passed, self._last_tick = now - self._last_tick, now
        if self._opening is not None and self._opening.done():
            opening, self._opening = self._opening, None
            try:
                rec = opening.result()
            except Exception as err:  # noqa: BLE001 - whatever it is, the user has to see it
                self.status.set_status("error", "Not opened")
                self.problems.add(f"The recording cannot be opened: {err}")
            else:
                self._opened(rec)
        if self.position is None:
            return
        if self.play_button.isChecked() and not self.position.play(
                min(passed, 0.25) * _SPEEDS[self.speed.currentIndex()]):
            self.play_button.setChecked(False)
        frames = self.position.frames()
        self._read_images(frames)
        self._read_traces()
        state = (self.position.time, tuple(frames.items()), len(self.traces.loaded) if self.traces else 0)
        if state == self._drawn:
            return
        self._drawn = state
        for panel in self.images:
            panel.show_position(frames[panel.series.name])
        if self.traces is not None:
            self.traces.show_time(self.position.time)
        self.slider.blockSignals(True)
        if self.position.by_time:
            self.slider.setValue(round(self.position.time * 1000))
            self.time_label.setText(f"{self.position.time:.3f} s of {self.position.rec.duration:.3f} s")
        else:
            self.slider.setValue(next(iter(self.position.loose.values()), 0))
        self.slider.blockSignals(False)

    def _read_images(self, frames: dict[str, int | None]) -> None:
        """At most one image per panel is under way, so a slow disk leaves frames out but never lags."""
        for panel in self.images:
            if panel.pending is not None and panel.pending[1].done():
                (what, future), panel.pending = panel.pending, None
                try:
                    panel.set_image(future.result(), what)
                except Exception as err:  # noqa: BLE001 - whatever it is, the user has to see it
                    panel.shown = what
                    self.problems.add(f"{panel.series.name}, frame {what[0] + 1} cannot be read: {err}")
            frame = frames[panel.series.name]
            what = (frame, self.average.value())
            if frame is not None and panel.pending is None and panel.shown != what:
                panel.pending = what, self._images_pool.submit(mean_image, panel.series, *what)

    def _read_traces(self) -> None:
        traces = self.traces
        if traces is None:
            return
        if traces.pending is not None and traces.pending[1].done():
            (channels, future), traces.pending = traces.pending, None
            try:
                traces.loaded.update(zip(channels, future.result(), strict=True))
            except Exception as err:  # noqa: BLE001 - whatever it is, the user has to see it
                nothing = Trace(np.full(traces.rec.aux.shape[1], np.nan, np.float32), traces.rec.aux_rate)
                traces.loaded.update(dict.fromkeys(channels, nothing))
                self.problems.add(f"The aux file cannot be read: {err}")
            traces.draw()
        missing = [k for k in traces.chosen() if k not in traces.loaded]
        if missing and traces.pending is None:
            traces.pending = missing, self._traces_pool.submit(load_traces, traces.rec, missing)

    def closeEvent(self, event) -> None:
        self.timer.stop()
        for pool in (self._images_pool, self._traces_pool):
            pool.shutdown(wait=False, cancel_futures=True)
        event.accept()


def _opened_name(file_name: str, rec: Recording) -> bool:
    """Is this file among the series, or named in one of the problems?"""
    rest = file_name[len(rec.path.stem):].lstrip("_")
    name = (rest.rsplit(".", 1)[0] if rest.endswith((".bin", ".wid", ".avi")) else rest.replace(".", " ")).strip()
    name = name or "video"  # an .avi with nothing but the stack ID
    return any(s == name or s.startswith(f"{name} layer") for s in rec.series) or any(
        file_name in p for p in rec.problems)


def _read_text(path: Path) -> str:
    """The text of a file as the lab's programs write it (UTF-8, else Windows); never fails."""
    try:
        with open(path, "rb") as fh:
            raw = fh.read(_TEXT_LIMIT + 1)
    except OSError as err:
        return f"This file cannot be read: {err}"
    try:
        text = raw[:_TEXT_LIMIT].decode("utf-8")
    except UnicodeDecodeError:
        text = raw[:_TEXT_LIMIT].decode("cp1252", errors="replace")
    return text + ("\n\n(only the beginning is shown)" if len(raw) > _TEXT_LIMIT else "")
