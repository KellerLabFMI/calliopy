"""ActiQuest window: activity traces of the ROIs selected in RoiQuest.

Port of the window parts of calliope ``08_RoiQuest/ActiQuest/ActiQuest.m`` and
``AQ_createMainFigure.m`` (Leonardo Lupori, 2024): a window with the raster and the traces of
:class:`~calliopy.roiquest.ActiQuestView`, the keys of ``AQ_keyParser`` and matplotlib's pan
and zoom toolbar (MATLAB ``enableDefaultInteractivity``).
"""

from __future__ import annotations

from collections.abc import Sequence

from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtWidgets import QVBoxLayout

from .. import _qt as qt
from ._actiquest import ActiQuestSession
from ._render import ActiQuestView

__all__ = ["ActiQuestWindow"]

TITLE = "ActiQuest - take a look at those traces! (by RoiQuest)"


class ActiQuestWindow(qt.Window):
    """ActiQuest as a window.

    Parameters
    ----------
    rois, roi_indices
        ROIs with activity and their 0-based indices (:meth:`RoiQuestSession.activity_selection`).
    size
        ``(width, height)`` in pixels (default half the screen, ``AQ_createMainFigure``).

    Keys (``AQ_keyParser``): Shift + Up / Shift + Down raise / lower the raster's upper colour
    limit by 0.2 (not below 0.4); ``d`` toggles the dark mode.
    """

    def __init__(self, rois: Sequence, roi_indices: Sequence[int] | None = None, *, size=None, parent=None):
        super().__init__(TITLE, parent)
        self.session = ActiQuestSession(rois, roi_indices)
        screen = self.screen().availableGeometry()
        w, h = size or (screen.width() // 2, screen.height() // 2)
        self.figure = Figure(figsize=(w / 100, h / 100), dpi=100)
        self.canvas = qt.canvas_of(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.toolbar)
        self.resize(w, h)
        self.view = ActiQuestView(self.figure, self.session)
        self.canvas.mpl_connect("key_press_event", self._on_key)
        self.show()

    def _on_key(self, event) -> None:
        self.key_press(event.key or "")

    def key_press(self, key: str, modifiers: Sequence[str] = ()) -> None:
        """Forward a key to :meth:`ActiQuestSession.key_press` and redraw."""
        self.view.refresh(self.session.key_press(key, modifiers))
        self.canvas.draw_idle()

    def load_new_rois(self, rois: Sequence, roi_indices: Sequence[int] | None = None) -> None:
        """Show other ROIs (MATLAB ``ActiQuest.loadNewRois``)."""
        self.view.refresh(self.session.load_new_rois(rois, roi_indices))
        self.canvas.draw_idle()
        self.raise_window()
