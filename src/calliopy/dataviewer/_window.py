"""The window of the data viewer. It shows what the engine finds; all reading is done in threads."""

from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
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
from ._engine import Position, Trace, group_files, load_traces, mean_image
from ._export import save_areas, save_video
from ._panels import Area, ImagePanel, TracePanel, color_tables

_SPEEDS = (0.1, 0.25, 0.5, 1, 2, 4, 8, 16)
_TICK_MS = 33
_TEXT_LIMIT = 2_000_000  # characters of a text file


class ViewerWindow(QMainWindow):
    """Images and aux traces of a recording, moved together; see :func:`calliopy.dataviewer.open_viewer`."""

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
        self._opening: Future | None = None
        self._drawn = None
        self._images_pool = ThreadPoolExecutor(1, "images")
        self._traces_pool = ThreadPoolExecutor(1, "traces")
        self._areas_pool = ThreadPoolExecutor(1, "areas")
        self._jobs_pool = ThreadPoolExecutor(1, "jobs")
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

    def _menus(self) -> None:
        view = self.menuBar().addMenu("View")
        self.unregistered = view.addAction("Show unregistered images")
        self.unregistered.setCheckable(True)
        self.unregistered.toggled.connect(lambda _: self._compute_areas())
        view.addSeparator()
        self.average_action = view.addAction("Average of all frames", self.show_average)
        self.ends_action = view.addAction("First and last frames...", self.show_ends)
        view.addSeparator()
        self.clear_action = view.addAction("Remove all areas", self.remove_areas)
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
        self._stop_job()
        self.remove_areas()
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
        self._opening = self._images_pool.submit(
            open_recording, group.aux_file, files=group.images, adata_file=self.adata_file, stack_ids=self.stack_ids)

    def _opened(self, rec: Recording) -> None:
        self.position = Position(rec)
        for line in rec.problems:
            self.problems.add(line)
        for series in rec.series.values():
            panel = ImagePanel(series)
            panel.frame_box.valueChanged.connect(lambda n, name=series.name: self._frame_typed(name, n - 1))
            panel.area_button.clicked.connect(lambda _=False, panel=panel: self.add_area(panel))
            if self.position.by_time and not series.linked:
                panel.area_button.setEnabled(False)
                panel.area_button.setToolTip("These images have no times, so there is no place for them "
                                             "among the traces.")
            self.images.append(panel)
            self.image_area.addWidget(panel)
        self.image_area.setVisible(bool(self.images))
        self.image_area.setSizes([1000] * len(self.images))
        self._set_colormap(self.colormap.currentText())
        self.traces = TracePanel(rec, self.position.by_time)
        self.traces.moved.connect(self._cursor_moved)
        self.traces.area_changed.connect(self._compute_area)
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

    def _cursor_moved(self, to: float) -> None:
        if self.position is None:
            return
        if self.position.by_time:
            self.position.go_to_time(to)
        else:
            self.position.go_to_loose(round(to) - 1)

    # ------------------------------------------------------------------ areas, averages, export
    @property
    def registered(self) -> bool:
        """Images are shown as the registration moves them, where there is one."""
        return not self.unregistered.isChecked()

    def add_area(self, panel: ImagePanel) -> Area:
        """Draw a rectangle on an image and compute its activity; again whenever the user has moved it."""
        area = self.traces.add_area(panel)
        self._compute_area(area)
        return area

    def remove_areas(self) -> None:
        for area in list(self.traces.areas if self.traces is not None else []):
            self.traces.remove_area(area)

    def _compute_areas(self) -> None:
        for area in self.traces.areas if self.traces is not None else []:
            self._compute_area(area)

    def _compute_area(self, area: Area) -> None:
        if area.progress is not None:
            area.progress.stop = True
        area.progress, area.drawn, area.reported = Progress(), -1, False
        area.values = np.full(area.panel.series.n_frames, np.nan, np.float32)
        area.future = self._areas_pool.submit(area_activity, area.panel.series, *area.pixels(),
                                              registered=self.registered, out=area.values, progress=area.progress)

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

    def _show_stills(self, title: str, images, same_contrast: bool) -> None:
        name = self.groups[self.recordings.currentIndex()].name
        self.stills = StillsWindow(f"{title} - {name}", name, images, color_tables()[self.colormap.currentText()],
                                   same_contrast=same_contrast, parent=self)
        self.stills.show()

    def show_average(self) -> None:
        """The mean of all frames of every series, in a window of its own (key ``t`` of ``view_stack.m``)."""
        def compute(series, registered, progress):
            progress.total = sum(s.n_frames for s in series)
            return [(f"{s.name}, average", average(s, registered=registered, progress=progress)) for s in series]

        self._start_job("Averaging", lambda images: self._show_stills("Average of all frames", images, False),
                        compute, [p.series for p in self.images if p.series.n_frames], self.registered)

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
            return [(title, average(series, a, a + n, registered=registered, progress=progress)) for title, a in ends]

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
                        panel.series, *dialog.frames(), levels=panel.levels, lut=panel.lut,
                        average=dialog.average.value(), rate=dialog.rate.value(), registered=self.registered,
                        label=dialog.label.isChecked(), strip=self.traces.strip() if dialog.traces.isChecked() else None)

    def job_done(self, text: str) -> None:
        self.job_status.set_status("ok", text)
        self.job_status.show()

    # ------------------------------------------------------------------ showing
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
        if self._opening is not None and self._opening.done():
            opening, self._opening = self._opening, None
            try:
                rec = opening.result()
            except Exception as err:  # noqa: BLE001 - whatever it is, the user has to see it
                self.status.set_status("error", "Not opened")
                self.problems.add(f"The recording cannot be opened: {err}")
            else:
                self._opened(rec)
        self._look_at_job()
        if self.position is None:
            return
        if self.play_button.isChecked() and not self.position.play(
                min(passed, 0.25) * _SPEEDS[self.speed.currentIndex()]):
            self.play_button.setChecked(False)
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
                              else next(iter(self.position.loose.values()), 0) + 1)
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
            what = (frame, self.average.value(), self.registered)
            if frame is not None and panel.pending is None and panel.shown != what:
                panel.pending = what, self._images_pool.submit(
                    mean_image, panel.series, *what[:2], registered=what[2])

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
        self._stop_job()
        for area in self.traces.areas if self.traces is not None else []:
            area.progress.stop = True
        for pool in (self._images_pool, self._traces_pool, self._areas_pool, self._jobs_pool):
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
