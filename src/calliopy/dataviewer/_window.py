"""The window of the data viewer. It shows what the engine finds; all reading is done in threads."""

from __future__ import annotations

import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..data import Recording, open_recording
from ..labstyle import SIZE, ProblemStrip, StatusDot, icon, set_kind
from ._analysis import Progress, Stopped, area_activity, average
from ._dialogs import StillsWindow, VideoDialog, add_image_exports, ask_file, choose_view
from ._engine import (
    Position,
    Trace,
    channel,
    contrast,
    good_levels,
    group_files,
    load_traces,
)
from ._export import save_areas, save_video
from ._panels import Area, ImagePanel, TracePanel, color_tables
from ._playback import ReadAhead

log = logging.getLogger(__name__)

_SPEEDS = (0.1, 0.25, 0.5, 1, 2, 4, 8, 16)
_TICK_MS = 33
_TICK_PLAYING_MS = 16
_FILL = 0.5  # seconds of playback that are read before it begins
_FILL_MOST = 1.5  # seconds that it waits for them
_TEXT_LIMIT = 2_000_000  # characters of a text file


class ViewerWindow(QMainWindow):
    """Images and aux traces of a recording, moved together; see :func:`calliopy.dataviewer.open_viewer`."""

    opening_at = Signal(str, int)  # what is read while a recording opens, and percent (-1: not known)
    opening_ended = Signal()  # it is open, or an error is shown

    def __init__(self, paths, parent=None, *, adata_file=None, stack_ids=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("calliopy data viewer")
        self.resize(1280, 820)
        self.groups = group_files(paths)
        self.adata_file, self.stack_ids = adata_file, stack_ids
        self.position: Position | None = None
        self.images: list[ImagePanel] = []
        self.traces: TracePanel | None = None
        self._opening: tuple[Progress, Future] | None = None
        self._drawn = None
        self._images_pool = ThreadPoolExecutor(4, "images")
        self._traces_pool = ThreadPoolExecutor(1, "traces")
        self._areas_pool = ThreadPoolExecutor(4, "areas")  # a new area does not wait for the one before
        self._jobs_pool = ThreadPoolExecutor(1, "jobs")
        self.ahead: ReadAhead | None = None
        self._filling: float | None = None  # since when playback waits for its first images
        self._job: tuple[str, Progress, Future, object] | None = None  # what, how far, result, what to do with it

        self.status = StatusDot("idle", "No recording")
        self.recordings = QComboBox()
        self.recordings.addItems([g.name for g in self.groups])
        bar = QFrame()
        set_kind(bar, "bar")
        row = QHBoxLayout(bar)
        row.addWidget(self._label("Recording"))
        row.addWidget(self.recordings)
        row.addWidget(self.status)
        self.job_status = StatusDot("active", "")
        self.job_stop = QPushButton("Stop")
        self.job_stop.setIcon(icon("stop"))
        self.job_stop.clicked.connect(self._stop_job)
        for part in (self.job_status, self.job_stop):
            part.hide()
            row.addWidget(part)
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

        self._menus()

        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, self._stop_drawing)
        for key, act in ((Qt.Key.Key_Space, self.toggle_play), (Qt.Key.Key_Left, lambda: self.step(-1)),
                         (Qt.Key.Key_Right, lambda: self.step(1)),
                         ("Shift+Left", lambda: self.step(-10)), ("Shift+Right", lambda: self.step(10))):
            QShortcut(QKeySequence(key), self, act)
        self.recordings.currentIndexChanged.connect(self.open_group)
        self._last_tick = time.monotonic()
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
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

    def _menus(self) -> None:
        view = self.menuBar().addMenu("View")
        self.unregistered = view.addAction("Show unregistered images")
        self.unregistered.setCheckable(True)
        self.unregistered.toggled.connect(lambda _: self._compute_areas())
        self.square = view.addAction("Two-photon images as squares")
        self.square.setCheckable(True)
        self.square.setChecked(True)
        self.square.toggled.connect(self._set_square)
        view.addSeparator()
        self.average_action = view.addAction("Average of all frames", self.show_average)
        self.ends_action = view.addAction("First and last frames...", self.show_ends)
        view.addSeparator()
        self.clear_action = view.addAction("Clear areas", self.remove_areas)
        export = self.menuBar().addMenu("Export")
        add_image_exports(export, self, self.problems, lambda: self.images, self._export_name)
        self.csv_action = export.addAction("Activity of the areas (CSV)...", self.export_areas)
        self.video_action = export.addAction("Video (MP4)...", self.export_video)
        for menu in (view, export):
            menu.aboutToShow.connect(self._update_menus)

    def _update_menus(self) -> None:
        areas = self.traces.areas if self.traces is not None else []
        self.unregistered.setEnabled(any(p.series.shifts is not None for p in self.images))
        for action in (self.average_action, self.ends_action, self.video_action):
            action.setEnabled(bool(self.images) and self._job is None)
        self.clear_action.setEnabled(bool(areas))
        self.csv_action.setEnabled(bool(areas) and all(a.future is not None and a.future.done() for a in areas))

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
        self.colormap.addItems(list(color_tables()))
        self.contrast = QPushButton("Contrast")
        self.contrast.setCheckable(True)
        self.contrast.setToolTip("Show the histograms, on which black and white of each image can be moved")
        self.adjust = QPushButton("Adjust to image")
        self.adjust.setToolTip("Black and white from the images that are on the screen now, the same for all layers")
        self.adjust.hide()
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
        self.clear_button = QPushButton("Clear areas")
        self.clear_button.setToolTip("Remove all areas and their traces")
        self.clear_button.setEnabled(False)
        self.clear_button.clicked.connect(self.remove_areas)
        row.addWidget(self.clear_button)
        row.addWidget(self.contrast)
        row.addWidget(self.adjust)
        self.image_area = QSplitter()
        self.main_split = QSplitter(Qt.Orientation.Vertical)
        self.main_split.addWidget(self.image_area)
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, SIZE["gap"], 0, 0)
        layout.setSpacing(SIZE["gap"])
        layout.addLayout(row)
        layout.addWidget(self.main_split, 1)
        layout.addWidget(self._opening_panel(), 1)
        self.play_button.toggled.connect(self._show_playing)
        self.slider.valueChanged.connect(self._slider_moved)
        self.colormap.currentTextChanged.connect(self._set_colormap)
        self.contrast.toggled.connect(self._show_contrast)
        self.adjust.clicked.connect(self.adjust_contrast)
        return tab

    def _opening_panel(self) -> QWidget:
        """What is shown instead of the images until the recording is open."""
        self.opening_text = QLabel()
        self.opening_bar = QProgressBar()
        self.opening_bar.setTextVisible(False)
        self.opening_bar.setFixedWidth(420)
        self.opening = QWidget()
        layout = QVBoxLayout(self.opening)
        layout.setSpacing(SIZE["gap"])
        layout.addStretch()
        layout.addWidget(self.opening_text, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(self.opening_bar, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addStretch()
        self.opening.hide()
        return self.opening

    def _show_opening(self, progress: Progress | None) -> None:
        """How far the opening is; None: it has ended."""
        self.opening.setVisible(progress is not None)
        self.main_split.setVisible(progress is None)
        if progress is None:
            self.opening_ended.emit()
            return
        known = bool(progress.what and progress.total)
        self.opening_bar.setRange(0, 100 if known else 0)  # 0: a bar that moves
        self.opening_bar.setValue(progress.percent if known else 0)
        self.opening_at.emit(progress.what, progress.percent if known else -1)
        self.opening_text.setText(f"Opening the recording: {progress.what or 'Files'}"
                                  + (f", {progress.percent} %" if known else ""))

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
        self._stop_job()
        self.remove_areas()
        self.problems.clear()
        self.position, self._drawn = None, None
        self._close_ahead()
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
        self._stop_opening()
        progress = Progress()
        self._opening = progress, self._images_pool.submit(
            _open, group.aux_file, files=group.images, adata_file=self.adata_file, stack_ids=self.stack_ids,
            progress=progress)
        self._show_opening(progress)

    def _stop_opening(self) -> None:
        if self._opening is not None:
            self._opening[0].stop = True
            self._opening[1].cancel()

    def _opened(self, rec: Recording, levels: dict[str, tuple[float, float]]) -> None:
        self.position = Position(rec)
        self.ahead = ReadAhead(self.position)
        for line in rec.problems:
            self.problems.add(line)
        for series in rec.series.values():
            panel = ImagePanel(series)
            panel.frame_box.valueChanged.connect(lambda n, name=series.name: self._frame_typed(name, n - 1))
            panel.view.drawn.connect(lambda place, panel=panel: self.add_area(panel, place))
            if self.position.by_time and not series.linked:
                panel.area_button.setEnabled(False)
                panel.area_button.setToolTip("These images have no times, so there is no place for them "
                                             "among the traces.")
            if channel(series) in levels:
                panel.set_levels(*levels[channel(series)])
            self.images.append(panel)
            self.image_area.addWidget(panel)
        self._show_contrast(self.contrast.isChecked())
        self._set_square(self.square.isChecked())
        self.image_area.setVisible(bool(self.images))
        self.image_area.setSizes([1000] * len(self.images))
        self._set_colormap(self.colormap.currentText())
        self.traces = TracePanel(rec, self.position.by_time)
        self.traces.moved.connect(self._cursor_moved)
        self.traces.area_changed.connect(self._compute_area)
        self.traces.area_removed.connect(lambda _: self.clear_button.setEnabled(bool(self.traces.areas)))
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
            self._jumped()

    def _jumped(self) -> None:
        """What was read ahead is of no use: playback waits a moment until there is enough again."""
        self._filling = time.monotonic()
        if self.ahead is not None:
            self.ahead.start(self._filling)

    def step(self, n: int) -> None:
        self.play_button.setChecked(False)
        if self.position is not None:
            self.position.step(n)

    def toggle_play(self) -> None:
        self.play_button.toggle()

    def _show_playing(self, playing: bool) -> None:
        self.play_button.setText("Pause" if playing else "Play")
        self.play_button.setIcon(icon("pause" if playing else "play", "on_accent"))
        self.timer.start(_TICK_PLAYING_MS if playing else _TICK_MS)
        if playing:
            self._jumped()
            self._played = {p.series.name: [] for p in self.images}
        elif self.ahead is not None:
            self._report_playback()

    def _report_playback(self) -> None:
        """How smooth it was, in the log and when the mouse rests on the button."""
        shown = []
        for name, times in self._played.items():
            if len(times) > 2:
                gaps = np.diff(times)
                shown.append(f"{name}: {1 / np.mean(gaps):.1f} images/s, longest gap {1000 * np.max(gaps):.0f} ms")
        if shown:
            reading = list(self.ahead.read_times)
            took = f"{1000 * np.median(reading):.0f} ms, longest {1000 * max(reading):.0f} ms" if reading else "not known"
            text = "\n".join([f"Last playback, {self.speed.currentText()}", *shown, f"Reading an image: {took}",
                              *([f"Too slow: 1 of {self.ahead.sparse} images is shown"] if self.ahead.sparse > 1 else [])])
            self.play_button.setToolTip(text)
            log.info("%s", text.replace("\n", "; "))

    def _close_ahead(self) -> None:
        if self.ahead is not None:
            self.ahead.close()
            self.ahead = None

    def _slider_moved(self, value: int) -> None:
        if self.position is None:
            return
        if self.position.by_time:
            self.position.go_to_time(value / 1000)
        else:
            self.position.go_to_loose(value)
        self._jumped()

    def _frame_typed(self, name: str, frame: int) -> None:
        if self.position is not None:
            self.position.go_to_frame(name, frame)
            self._jumped()

    def _cursor_moved(self, to: float) -> None:
        if self.position is None:
            return
        if self.position.by_time:
            self.position.go_to_time(to)
        else:
            self.position.go_to_loose(round(to) - 1)
        self._jumped()

    # ------------------------------------------------------------------ areas, averages, export
    @property
    def registered(self) -> bool:
        """Images are shown as the registration moves them, where there is one."""
        return not self.unregistered.isChecked()

    def add_area(self, panel: ImagePanel, place: QRectF) -> Area | None:
        """An area on an image, with its activity; that is computed again whenever the user has moved the area.

        ``place``: in pixels, x and y from the top left corner. None if it is beside the image.
        """
        height, width = panel.series.data.shape[:2]
        if not place.intersects(QRectF(0, 0, width, height)):
            return None
        area = self.traces.add_area(panel, place)
        self.clear_button.setEnabled(True)
        self._compute_area(area)
        return area

    def _stop_drawing(self) -> None:
        for panel in self.images:
            panel.area_button.setChecked(False)

    def remove_areas(self) -> None:
        for area in list(self.traces.areas if self.traces is not None else []):
            self.traces.remove_area(area)

    def _compute_areas(self) -> None:
        for area in self.traces.areas if self.traces is not None else []:
            self._compute_area(area)

    def _compute_area(self, area: Area) -> None:
        if area.progress is not None:
            area.progress.stop = True
        area.progress, area.drawn, area.reported = Progress(), None, False
        area.values, area.rough = np.full((2, area.panel.series.n_frames), np.nan, np.float32)
        area.future = self._areas_pool.submit(area_activity, area.panel.series, *area.pixels(),
                                              registered=self.registered, out=area.values, rough=area.rough,
                                              progress=area.progress)

    def _start_job(self, what: str, done, function, *args, **kwargs) -> None:
        """Run ``function(..., progress=)`` in a thread; ``done(result)`` in the window when it has ended."""
        if self._job is not None:
            return
        progress = Progress()
        self._job = what, progress, self._jobs_pool.submit(function, *args, progress=progress, **kwargs), done
        self.job_status.set_status("active", what)
        self.job_status.show()
        self.job_stop.show()

    def _stop_job(self) -> None:
        if self._job is not None:
            self._job[1].stop = True

    def _look_at_job(self) -> None:
        if self._job is None:
            return
        what, progress, future, done = self._job
        if not future.done():
            self.job_status.set_status("active", f"{what}, {progress.percent} %")
            return
        self._job = None
        self.job_status.hide()
        self.job_stop.hide()
        try:
            result = future.result()
        except Stopped:
            return
        except Exception as err:  # noqa: BLE001 - whatever it is, the user has to see it
            self.problems.add(f"{what} did not work: {err}")
        else:
            done(result)

    def _show_stills(self, title: str, images, same_place: bool) -> None:
        name = self.groups[self.recordings.currentIndex()].name
        self.stills = StillsWindow(f"{title} - {name}", name, images, color_tables()[self.colormap.currentText()],
                                   same_place=same_place, parent=self)
        self.stills.show()

    def show_average(self) -> None:
        """The mean of all frames of every series, in a window of its own (key ``t`` of ``view_stack.m``)."""
        def compute(panels, registered, progress):
            progress.total = sum(p.series.n_frames for p in panels)
            return [(f"{p.title}, average", average(p.series, registered=registered, progress=progress), p) for p in panels]

        self._start_job("Averaging", lambda images: self._show_stills("Average of all frames", images, False),
                        compute, [p for p in self.images if p.series.n_frames], self.registered)

    def show_ends(self, n: int | None = None) -> None:
        """The means of the first and of the last ``n`` frames of an image, beside each other (key ``r``)."""
        panel = choose_view(self, "First and last frames", self.images)
        if panel is None:
            return
        series = panel.series
        most = max(series.n_frames // 2, 1)
        if n is None:
            n, yes = QInputDialog.getInt(self, "First and last frames", "Frames to average at each end",
                                         min(100, most), 1, most)
            if not yes:
                return

        def compute(registered, progress):
            progress.total = 2 * n
            ends = ((f"{series.name}, first {n} frames", 0), (f"{series.name}, last {n} frames", series.n_frames - n))
            return [(title, average(series, a, a + n, registered=registered, progress=progress), panel)
                    for title, a in ends]

        self._start_job("Averaging", lambda images: self._show_stills("First and last frames", images, True),
                        compute, self.registered)

    def _export_name(self) -> str:
        return self.groups[self.recordings.currentIndex()].name

    def export_areas(self) -> None:
        path = ask_file(self, "Export the activity of the areas", f"{self._export_name()}_areas", ".csv", "CSV")
        if path is None:
            return
        try:
            save_areas(path, [(a.name, a.panel.series, *a.pixels(), a.values) for a in self.traces.areas])
        except OSError as err:
            self.problems.add(f"The activity was not saved: {err}")

    def export_video(self) -> None:
        panel = choose_view(self, "Export video", self.images)
        if panel is None:
            return
        dialog = VideoDialog(panel.series, self.average.value(), self.traces.isVisible(), self)
        if not dialog.exec():
            return
        path = ask_file(self, "Export video", f"{self._export_name()}_{panel.title}".replace(" ", "_"), ".mp4", "MP4")
        if path is None:
            return
        self._start_job("Writing the video", lambda _: self.job_done(f"{path.name} is saved"), save_video, path,
                        panel.series, *dialog.frames(), levels=panel.levels, lut=panel.lut, pixel=panel.pixel,
                        average=dialog.average.value(), rate=dialog.rate.value(), registered=self.registered,
                        label=dialog.label.isChecked(), strip=self.traces.strip() if dialog.traces.isChecked() else None)

    def job_done(self, text: str) -> None:
        self.job_status.set_status("ok", text)
        self.job_status.show()

    # ------------------------------------------------------------------ showing
    def _channels(self) -> list[list[ImagePanel]]:
        """The panels that get the same contrast at first: all layers of a channel."""
        groups: dict[str, list[ImagePanel]] = {}
        for panel in self.images:
            groups.setdefault(channel(panel.series), []).append(panel)
        return list(groups.values())

    def _show_contrast(self, on: bool) -> None:
        self.adjust.setVisible(on)
        self.contrast.setText("Hide contrast" if on else "Contrast")
        for panel in self.images:
            panel.show_histogram(on)

    def adjust_contrast(self) -> None:
        for panels in self._channels():
            images = [p.values for p in panels if p.values is not None]
            if images:
                levels = good_levels(images)
                for panel in panels:
                    panel.set_levels(*levels)

    def _set_square(self, on: bool) -> None:
        for panel in self.images:
            panel.set_square(on and panel.series.kind == "two-photon")

    def _set_colormap(self, name: str) -> None:
        for panel in self.images:
            panel.set_colors(color_tables()[name])

    def _show_text(self, row: int) -> None:
        group = self.groups[max(self.recordings.currentIndex(), 0)]
        if not 0 <= row < len(group.texts):
            return
        self.text_view.setPlainText(_read_text(group.texts[row]))

    def tick(self) -> None:
        """Take what the threads have read, and ask them for what the present position needs."""
        now = time.monotonic()
        passed, self._last_tick = now - self._last_tick, now
        if self._opening is not None and not self._opening[1].done():
            self._show_opening(self._opening[0])
        elif self._opening is not None:
            (_, opening), self._opening = self._opening, None
            self._show_opening(None)
            try:
                opened = opening.result()
            except Exception as err:  # noqa: BLE001 - whatever it is, the user has to see it
                self.status.set_status("error", "Not opened")
                self.problems.add(f"The recording cannot be opened: {err}")
            else:
                self._opened(*opened)
        self._look_at_job()
        if self.position is None:
            return
        if self.play_button.isChecked():
            frames = self._play(now, passed)
        else:
            frames = self.position.frames()
            self._read_images(frames)
        self._read_traces()
        for area in self.traces.areas:
            if not area.reported and area.future.done() and area.future.exception() is not None:
                area.reported = True
                self.problems.add(f"{area.name} cannot be computed: {area.future.exception()}")
        self.traces.draw_areas()
        self.traces.show_frames(frames)
        state = (self.position.time, tuple(frames.items()), len(self.traces.loaded), self.registered)
        if state == self._drawn:
            return
        self._drawn = state
        for panel in self.images:
            panel.show_position(frames[panel.series.name], self.registered)
        self.traces.show_time(self.position.time if self.position.by_time
                              else self.position.loose_frame + 1)
        self.slider.blockSignals(True)
        if self.position.by_time:
            self.slider.setValue(round(self.position.time * 1000))
            self.time_label.setText(f"{self.position.time:.3f} s of {self.position.rec.duration:.3f} s")
        else:
            self.slider.setValue(self.position.loose_frame)
        self.slider.blockSignals(False)

    def _play(self, now: float, passed: float) -> dict[str, int | None]:
        """One step of the playback, with images from those read ahead. The time goes on if they are late."""
        speed = _SPEEDS[self.speed.currentIndex()]
        kind = self.average.value(), self.registered
        if self._filling is not None:
            self.ahead.aim(speed, *kind)
            if self.ahead.filled(_FILL, speed) or now - self._filling > _FILL_MOST:
                self._filling = None
                self.ahead.begin(now, speed)
        else:
            self.position.play(min(passed, 0.25) * speed)
            self.ahead.aim(speed, *kind, late=False)
            self.ahead.adapt(now, speed)
        frames = self.position.frames()
        for panel in self.images:
            panel.pending = None  # an image from before the playback
            taken = None if frames[panel.series.name] is None else self.ahead.take(panel.series.name)
            if taken is not None and taken[0] != panel.shown:
                self._show_image(panel, *taken)
                self._played.setdefault(panel.series.name, []).append(now)
        return frames

    def _show_image(self, panel: ImagePanel, what: tuple, future: Future) -> None:
        try:
            panel.set_image(future.result(), what)
        except Exception as err:  # noqa: BLE001 - whatever it is, the user has to see it
            panel.shown = what
            self.problems.add(f"{panel.series.name}, frame {what[0] + 1} cannot be read: {err}")

    def _read_images(self, frames: dict[str, int | None]) -> None:
        """At most one image per panel is under way, so a slow disk leaves frames out but never lags."""
        for panel in self.images:
            if panel.pending is not None and panel.pending[1].done():
                (what, future), panel.pending = panel.pending, None
                self._show_image(panel, what, future)
            frame = frames[panel.series.name]
            what = (frame, self.average.value(), self.registered)
            if frame is not None and panel.pending is None and panel.shown != what:
                panel.pending = what, self._images_pool.submit(self.ahead.image, panel.series.name, *what)

    def _read_traces(self) -> None:
        traces = self.traces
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
        self._close_ahead()
        self._stop_opening()
        self._stop_job()
        for area in self.traces.areas if self.traces is not None else []:
            area.progress.stop = True
        for pool in (self._images_pool, self._traces_pool, self._areas_pool, self._jobs_pool):
            pool.shutdown(wait=False, cancel_futures=True)
        event.accept()


def _open(*args, progress: Progress, **kwargs) -> tuple[Recording, dict[str, tuple[float, float]]]:
    progress.report("Files", 0, 0)
    rec = open_recording(*args, progress=progress.report, **kwargs)
    try:
        levels = contrast(rec.series.values(), progress.report)
    except (OSError, ValueError):  # the first image that can be read decides, and the error shows with its frame
        levels = {}
    log.info("%s is open: %s", rec.path.stem, progress.times())
    return rec, levels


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
