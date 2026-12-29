"""Shared parts of the viewer windows (PySide6 with matplotlib canvases). Imported when a window opens."""

from __future__ import annotations

import logging
from collections.abc import Callable

from matplotlib.figure import Figure

from .. import _qt as qt

__all__: list[str] = []

log = logging.getLogger("calliopy.viewers")


def split_key(key: str | None) -> tuple[str, tuple[str, ...]]:
    """matplotlib key string (``'ctrl+shift+right'``) -> (``'right'``, modifiers)."""
    if not key:
        return "", ()
    if key == "+" or key.endswith("++"):
        parts = key[:-2].split("+") if key.endswith("++") else []
        return "+", tuple(p for p in parts if p)
    parts = key.split("+")
    mods = tuple("control" if p in ("ctrl", "control") else p for p in parts[:-1])
    return parts[-1], mods


class ViewerWindow(qt.Window):
    """A window with one matplotlib canvas; base of the viewer windows.

    Parameters
    ----------
    title
        Window title.
    parent
        Window that this one stays in front of (optional).
    dialogs
        Object with the methods of ``calliopy._qt.Dialogs`` (tests pass a fake).
    """

    def __init__(self, title: str, parent=None, *, dialogs=None, figsize=(10, 6), facecolor="k") -> None:
        super().__init__(title, parent)
        self.dialogs = dialogs if dialogs is not None else qt.Dialogs(self)
        self.figure = Figure(figsize=figsize, dpi=100, facecolor=facecolor)
        self.canvas = qt.canvas_of(self.figure)
        self.figure_windows: dict[str, qt.Window] = {}

    def draw(self) -> None:
        if self.exists():
            self.canvas.draw_idle()

    def show_figure(self, fig: Figure, title: str, *, key: str | None = None,
                    on_key: Callable | None = None) -> qt.Window:
        """Show a figure in its own window (MATLAB ``figure(n)``; the one with the same ``key`` is replaced)."""
        key = key or title
        old = self.figure_windows.pop(key, None)
        window = qt.figure_window(fig, title)
        if old is not None:
            if old.exists():
                window.setGeometry(old.geometry())
            old.close()
        if on_key is not None:
            window.canvas.mpl_connect("key_press_event", on_key)
        self.figure_windows[key] = window
        return window

    def closeEvent(self, event) -> None:
        """Close the figure windows too."""
        super().closeEvent(event)
        for window in self.figure_windows.values():
            window.close()
