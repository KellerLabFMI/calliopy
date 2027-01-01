"""The ROI templates that come with calliopy, and the window in which one of them is chosen.

The files in ``templates/`` are those of calliope ``12_Widefield/ROItemplate_library``, without their picture (``img_ROIs``) and the
folder that they were made in.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PySide6.QtCore import QRect, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from calliopy.widefield import load_roi_template

from .. import _qt as qt
from ..labstyle import COLOR, SIZE, Panel
from ._load import _struct_items
from ._session import EEG_RING_TEMPLATE_FILE

__all__ = ["Template", "TemplateChooser", "read_template", "templates", "templates_dir"]

PICTURE = 230
"""Width and height of the picture of a template, and the most pixels that are kept of it."""

TITLES = {
    "14_cortical_regions_of_interest_based_on_lambda-bregma": "14 cortical regions",
    "EEG_electrode_positions_based_on_lambda-bregma": "EEG electrode positions",
    "Grid_for_circular_cranial_window": "Grid for a round window",
    "Grid_whole_cortex_based_on_lambda-bregma": "Grid, whole cortex",
    "Grid_whole_cortex_based_on_lambda-inferior_cerebral_vein": "Grid, whole cortex, by vein",
    "Grid_whole_cortex_based_on_lambda-inferior_cerebral_vein_stim_points_128_676_338_177_374_384_193_667_623":
        "Grid by vein, 9 stimulation points",
    "Grid_whole_cortex_plus_Ring_Rois_around_electrode_positions_based_on_lambda-bregma": "Grid and electrode rings",
    "Ring_Rois_around_electrode_positions_based_on_lambda-bregma": "EEG electrode rings",
}


def title(path: Path) -> str:
    """What a template is called on the screen."""
    return TITLES.get(path.stem, path.stem.replace("_", " "))


def templates_dir() -> Path:
    """The folder with the templates that come with calliopy."""
    return Path(str(files("calliopy.roiquest") / "templates"))


def templates() -> list[Path]:
    """The templates that come with calliopy."""
    return sorted(templates_dir().glob("*.mat"))


class Template(NamedTuple):
    path: Path
    title: str
    n_rois: int
    names: tuple[str, ...]
    """What the two points are called."""
    points: np.ndarray
    """Their rows and columns, as parts of the height and width."""
    picture: np.ndarray
    """Strength of the outlines, 0 to 255."""


@lru_cache(64)
def read_template(path: Path) -> Template:
    """What is shown of a template."""
    struct = load_roi_template(path)
    rows, columns = (int(v) for v in np.ravel(struct["parameters"]["SIZE_TEMPLATE"])[:2])
    rois = _struct_items(struct["ROIs"])
    places = [np.ravel(np.asarray(r["indices"], float)).astype(int) - 1 for r in rois]
    label = np.zeros((rows + 1, columns + 1), int)
    for k, index in enumerate(places[2:], 1):
        label[index % rows, index // rows] = k
    edge = (label[:-1, :-1] != label[1:, :-1]) | (label[:-1, :-1] != label[:-1, 1:])
    step = max(1, int(np.ceil(max(rows, columns) / (2 * PICTURE))))  # 2: screens with more pixels than points
    edge = edge[:rows // step * step, :columns // step * step].reshape(rows // step, step, columns // step, step)
    points = np.array([(p[0] % rows / rows, p[0] // rows / columns) for p in places[:2]])
    return Template(Path(path), title(Path(path)), len(rois) - 2, tuple(str(r["name"]) for r in rois[:2]), points,
                    (edge.max(axis=(1, 3)) * 255).astype(np.uint8))


class _Picture(QWidget):
    """The outlines of the ROIs of a template and its two points."""

    clicked = Signal()

    def __init__(self, template: Template):
        super().__init__()
        self.template = template
        self.setFixedSize(PICTURE, PICTURE)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()

    def paintEvent(self, _event) -> None:
        picture = self.template.picture
        h, w = picture.shape
        image = QImage(np.ascontiguousarray(picture).tobytes(), w, h, w, QImage.Format.Format_Alpha8)
        scale = PICTURE / max(h, w)
        place = QRect(round((PICTURE - w * scale) / 2), round((PICTURE - h * scale) / 2), round(w * scale), round(h * scale))
        outlines = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
        outlines.fill(QColor(COLOR["text"]))
        p = QPainter(outlines)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
        p.drawImage(0, 0, image)
        p.end()
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.SmoothPixmapTransform | QPainter.RenderHint.Antialiasing)
        p.drawImage(place, outlines)
        p.setPen(QPen(QColor(COLOR["accent"]), 2))
        for r, c in self.template.points:
            x, y = round(place.x() + c * place.width()), round(place.y() + r * place.height())
            p.drawLine(x - 6, y, x + 6, y)
            p.drawLine(x, y - 6, x, y + 6)


class TemplateChooser(qt.Window):
    """The templates with their pictures. ``picked`` has the file that was chosen; then the window closes. ``other`` is called for a file of one's own."""

    picked = Signal(object)
    other = Signal()

    def __init__(self, parent: QWidget, shown: Sequence[Template], chosen: Path | None = None):
        super().__init__("Choose a template", parent)
        self.buttons: dict[Path, QPushButton] = {}
        grid = QGridLayout()
        grid.setSpacing(SIZE["gap"])
        for k, t in enumerate(shown):
            panel = Panel(t.title)
            picture = _Picture(t)
            button = self.buttons[t.path] = qt.button("Use this", lambda path=t.path: self.pick(path), "primary" if t.path == chosen else "")
            picture.clicked.connect(button.click)
            panel.body.addWidget(picture, 0, Qt.AlignmentFlag.AlignHCenter)
            eeg = " For recordings with EEG: opens the window for electrodes." if t.path.name == EEG_RING_TEMPLATE_FILE else ""
            about = qt.label(f"{t.n_rois} ROIs. Click {' and '.join(t.names)}.{eeg}", wrap=True)
            about.setFixedWidth(PICTURE)
            panel.body.addWidget(about)
            panel.body.addStretch(1)
            panel.body.addWidget(button)
            grid.addWidget(panel, k // 4, k % 4)
        inside = QWidget()
        inside.setLayout(grid)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(inside)
        line = QHBoxLayout()
        line.addWidget(qt.label("The crosses are the two points that you click on the image of the first day."))
        line.addStretch(1)
        self.other_button = qt.button("Another file...", self._other)
        line.addWidget(self.other_button)
        line.addWidget(qt.button("Cancel", self.close))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(*[SIZE["gap"]] * 4)
        layout.addWidget(scroll, 1)
        layout.addLayout(line)
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.fit(1120, 860)
        self.show()

    def pick(self, path: Path) -> None:
        self.close()
        self.picked.emit(path)

    def _other(self) -> None:
        self.close()
        self.other.emit()
