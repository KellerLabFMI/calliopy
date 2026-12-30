"""Further windows of the data viewer: averages beside each other, and the questions before an export."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PySide6.QtCore import QStandardPaths, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..data import FrameSeries
from ..labstyle import SIZE, ProblemStrip, set_kind
from ._export import save_png, save_tiff
from ._panels import ImageView, link_contrast

_folder = ""  # where the last file was saved


def ask_file(parent: QWidget, title: str, name: str, ending: str, kind: str) -> Path | None:
    """Where to save, None if the user cancels. The first time in the documents folder."""
    global _folder
    folder = _folder or QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
    chosen, _ = QFileDialog.getSaveFileName(parent, title, os.path.join(folder, name + ending), f"{kind} (*{ending})")
    if not chosen:
        return None
    _folder = str(Path(chosen).parent)
    return Path(chosen) if chosen.lower().endswith(ending) else Path(chosen + ending)


def choose_view(parent: QWidget, title: str, views: list[ImageView]) -> ImageView | None:
    """One of the images, asked only if there are several."""
    views = [v for v in views if v.values is not None]
    if len(views) < 2:
        return views[0] if views else None
    names = [v.title for v in views]
    name, yes = QInputDialog.getItem(parent, title, "Image", names, 0, False)
    return views[names.index(name)] if yes else None


def export_image(parent: QWidget, problems: ProblemStrip, views: list[ImageView], name: str, *, values: bool) -> None:
    """Save an image as TIFF with its ``values``, or as PNG as it is shown."""
    title = "Export image values" if values else "Export image as shown"
    view = choose_view(parent, title, views)
    if view is None:
        return
    name = f"{name}_{view.title}".replace(" ", "_").replace(",", "")
    path = ask_file(parent, title, name, ".tif" if values else ".png", "TIFF" if values else "PNG")
    if path is None:
        return
    try:
        if values:
            save_tiff(path, view.values)
        else:
            save_png(path, view.values, view.levels, view.lut, view.pixel)
    except OSError as err:
        problems.add(f"The image was not saved: {err}")


def add_image_exports(menu: QMenu, parent: QWidget, problems: ProblemStrip, views, name) -> None:
    """The two exports of an image. ``views`` and ``name`` are functions, asked when the user chooses."""
    menu.addAction("Image as shown (PNG)...", lambda: export_image(parent, problems, views(), name(), values=False))
    menu.addAction("Image values (TIFF)...", lambda: export_image(parent, problems, views(), name(), values=True))


class StillsWindow(QMainWindow):
    """Images beside each other that belong to no time, for example the first and the last frames.

    ``images``: title, values, and the view of the same series, which gives contrast and proportions. With
    ``same_place`` all of them zoom and get their contrast together.
    """

    def __init__(self, title: str, name: str, images: list[tuple[str, np.ndarray, ImageView]], lut: np.ndarray, *,
                 same_place: bool = False, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(title)
        self.resize(min(520 * len(images), 1280), 520)
        self.problems = ProblemStrip()
        self.views = []
        row = QHBoxLayout()
        for caption, values, like in images:
            view = ImageView(caption, like.square)
            view.set_colors(lut)
            view.set_levels(*like.levels)
            view.set_values(values)
            self.views.append(view)
            row.addWidget(view)
        if same_place:
            link_contrast(self.views)
            for view in self.views[1:]:
                view.view.setXLink(self.views[0].view)
                view.view.setYLink(self.views[0].view)
        middle = QWidget()
        layout = QVBoxLayout(middle)
        layout.setSpacing(SIZE["gap"])
        layout.addWidget(self.problems)
        layout.addLayout(row, 1)
        self.setCentralWidget(middle)
        self.contrast = self.menuBar().addMenu("View").addAction("Contrast control")
        self.contrast.setCheckable(True)
        self.contrast.toggled.connect(lambda on: [view.show_histogram(on) for view in self.views])
        add_image_exports(self.menuBar().addMenu("Export"), self, self.problems, lambda: self.views, lambda: name)


class VideoDialog(QDialog):
    """Which frames become a video, and how fast it plays."""

    def __init__(self, series: FrameSeries, average: int, has_traces: bool, parent=None):
        super().__init__(parent)
        self.series = series
        self.setWindowTitle(f"Export video of {series.name}")
        self.first, self.last, self.average = QSpinBox(), QSpinBox(), QSpinBox()
        for box, value in ((self.first, 1), (self.last, series.n_frames)):
            box.setRange(1, series.n_frames)
            box.setValue(value)
            box.setPrefix("Frame ")
        self.average.setRange(1, 1000)
        self.average.setValue(average)
        self.average.setSuffix(" frames")
        self.rate = QDoubleSpinBox()
        self.rate.setRange(1, 60)
        self.rate.setDecimals(1)
        self.rate.setSuffix(" images/s")
        self.rate.setValue(float(np.clip(1 / series.period, 1, 60)) if series.period > 0 else 15.0)
        self.label = QCheckBox("Write the time into the images" if series.linked else "Write the frame into the images")
        self.label.setChecked(True)
        self.traces = QCheckBox("Traces below the images, as they are on the screen now")
        self.traces.setEnabled(has_traces and series.linked)
        self.result_label = QLabel()
        set_kind(self.result_label, "numbers")
        layout = QVBoxLayout(self)
        layout.setSpacing(SIZE["gap"])
        for text, *boxes in (("From, to", self.first, self.last), ("Average for each image of the video", self.average),
                             ("Speed of the video", self.rate)):
            label = QLabel(text)
            set_kind(label, "secondary")
            layout.addWidget(label)
            row = QHBoxLayout()
            for box in boxes:
                row.addWidget(box)
            layout.addLayout(row)
        layout.addWidget(self.label)
        layout.addWidget(self.traces)
        layout.addWidget(self.result_label)
        cancel, export = QPushButton("Cancel"), QPushButton("Export video")
        set_kind(cancel, "quiet")
        set_kind(export, "primary")
        export.setDefault(True)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(cancel)
        row.addWidget(export)
        layout.addLayout(row)
        cancel.clicked.connect(self.reject)
        export.clicked.connect(self.accept)
        for box in (self.first, self.last, self.average, self.rate):
            box.valueChanged.connect(self._describe)
        self._describe()

    def frames(self) -> tuple[int, int]:
        """First and last + 1, 0-based."""
        a, b = sorted((self.first.value(), self.last.value()))
        return a - 1, b

    def _describe(self) -> None:
        a, b = self.frames()
        images = -(-(b - a) // self.average.value())
        text = f"{images / self.rate.value():.1f} s long"
        if self.series.period > 0:
            text += f", {self.series.period * self.average.value() * self.rate.value():.2g} x real speed"
        self.result_label.setText(text)
