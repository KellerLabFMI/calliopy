"""The cell browser window: calliope ``20_MetaData/cell_browser.m``.

All state lives in :class:`~calliopy.viewers.CellBrowserSession`; this module turns key
presses, clicks, list selections and text entries into session calls and redraws.
"""

from __future__ import annotations

import logging
from os import PathLike
from pathlib import Path

from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QVBoxLayout,
)

from .. import _qt as qt
from ..labstyle import SIZE, set_kind
from ._cell_browser import N_CHANNEL_ROWS, CellBrowserSession, CellBrowserView
from ._qt_common import ViewerWindow, split_key

__all__ = ["CellBrowserWindow", "run_cell_browser"]

log = logging.getLogger("calliopy.viewers")

_HELP = (("< >  cells", "Shift < >  layers", "Alt < >  sites"),
         ("^ v  time points", "Space  zoom", "S V M A T  plugins"))


class CellBrowserWindow(ViewerWindow):
    """Window of a :class:`CellBrowserSession` (MATLAB figure ``cbh.mf``).

    Header: animal, site, cell and timepoint, the site and cell annotation fields (Return
    or leaving the field stores the text), the comment, the save and update buttons and
    the key help. Left: five channel lists (row 0 at the bottom, multiple selection).
    Right: traces and ROI thumbnail (:class:`CellBrowserView`). Keys go to the canvas (see
    :data:`CELL_BROWSER_KEYS`); plugin figures open in their own windows, one per MATLAB
    figure number.

    Differences from MATLAB: a channel list selection redraws at once (MATLAB applied it at
    the next redraw or with "update"); "save" asks for a file name when the session has none
    and does not open the file afterwards (MATLAB ``winopen``); the window size, not
    MATLAB's screen position, is kept in ``win_pos``.
    """

    def __init__(self, session: CellBrowserSession, parent=None, *, dialogs=None) -> None:
        super().__init__(session.title or "Cell browser", parent, dialogs=dialogs, figsize=(10, 5))
        self.session = session
        gap = SIZE["gap"]
        header = QFrame()
        set_kind(header, "bar")
        line = QHBoxLayout(header)
        line.setSpacing(3 * gap)
        self.texts = {k: qt.label("", "") for k in ("animal", "site", "cell", "tp", "comment")}
        grid = QGridLayout()
        grid.setHorizontalSpacing(2 * gap)
        for i, (text, key) in enumerate((("Animal", "animal"), ("Site", "site"), ("Time point", "tp"), ("Cell", "cell"))):
            grid.addLayout(qt.field(text, self.texts[key]), i // 2, i % 2)
        line.addLayout(grid)
        self.site_entry, self.cell_entry = qt.Line(), qt.Line()
        self.site_entry.editingFinished.connect(self.commit_site_annotation)
        self.cell_entry.editingFinished.connect(self.commit_cell_annotation)
        notes = QGridLayout()
        notes.setHorizontalSpacing(gap)
        notes.addLayout(qt.field("Note on the site", self.site_entry), 0, 0)
        notes.addLayout(qt.field("Note on the cell", self.cell_entry), 0, 1)
        notes.addWidget(self.texts["comment"], 1, 0, 1, 2)
        line.addLayout(notes, 1)
        for part in _HELP:
            line.addWidget(qt.label("\n".join(part)))
        buttons = QVBoxLayout()
        buttons.setSpacing(gap)
        buttons.addWidget(qt.button("Save notes", self.save, "primary"))
        buttons.addWidget(qt.button("Update", self.redraw))
        line.addLayout(buttons)

        lists = QVBoxLayout()
        lists.setSpacing(gap)
        self.lists: list[qt.TextList] = []
        for row in range(N_CHANNEL_ROWS):
            box = qt.TextList(several=True)
            box.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)  # each click adds or takes away
            box.setFixedWidth(180)
            box.fill([str(name) for name in session.rdfields])
            box.choose(session.channels[row])
            box.changed.connect(lambda r=row: self.on_select(r))
            self.lists.append(box)
        for box in reversed(self.lists):  # row 0 at the bottom, as MATLAB
            lists.addWidget(box)
        body = QHBoxLayout()
        body.setContentsMargins(gap, gap, gap, gap)
        body.setSpacing(gap)
        body.addLayout(lists)
        body.addWidget(self.canvas, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(header)
        layout.addLayout(body, 1)

        self.view = CellBrowserView(self.figure, session)
        self.canvas.mpl_connect("key_press_event", self._on_key)
        self.canvas.mpl_connect("button_press_event", self._on_click)
        w, h = int(session.win_pos[2]), int(session.win_pos[3])
        self.resize(*((w, h) if w > 50 and h > 50 else (1200, 760)))
        self.redraw()
        self.show()
        self.canvas.setFocus()

    # --------------------------------------------------------------------------------
    def redraw(self) -> None:
        """MATLAB ``plot_all``: update the header texts, traces and thumbnail."""
        if not self.exists():
            return
        labels = self.session.labels()
        for k, text in self.texts.items():
            text.setText(labels[k])
        self.site_entry.set_text(labels["site_annotation"])
        self.cell_entry.set_text(labels["cell_annotation"])
        self.view.refresh()
        self.draw()

    def on_select(self, row: int) -> None:
        self.session.set_channels(row, self.lists[row].chosen())
        self.redraw()

    def commit_site_annotation(self) -> None:
        self.session.set_site_annotation(self.site_entry.text())

    def commit_cell_annotation(self) -> None:
        self.session.set_cell_annotation(self.cell_entry.text())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        s = self.session
        s.win_pos = (float(s.win_pos[0]), float(s.win_pos[1]), float(self.width()), float(self.height()))

    def _on_key(self, event) -> None:
        key, mods = split_key(event.key)
        if key:
            self.key_press(key, mods)

    def key_press(self, key: str, modifiers=()) -> None:
        """Forward a key to the session and complete what it asks for."""
        if key == "escape" and self.session.pending_zoom is not None:
            self.session.cancel_zoom()
            self.redraw()
            return
        action = self.session.key_press(key, modifiers)
        if action is None:
            return
        if action.startswith("plugin:"):
            self.show_plugin(action.split(":", 1)[1])
            return
        if action == "pick_zoom":
            log.info("click twice on the traces to set the zoom window (Escape cancels)")
        self.redraw()

    def _on_click(self, event) -> None:
        if event.inaxes is self.view.ax and event.xdata is not None and self.session.pending_zoom is not None:
            self.session.add_zoom_click(event.xdata)
            self.redraw()

    def show_plugin(self, name: str) -> None:
        """Open the figures of a plugin for the current cell."""
        try:
            figs = self.session.plugin_figures(name)
        except (KeyError, IndexError, ValueError) as err:
            self.dialogs.errordlg("cell browser", f"{name} plugin: {err}")
            return
        for fig in figs:
            label = fig.get_label() or name
            self.show_figure(fig, label, key=label)

    def save(self) -> Path | None:
        """MATLAB ``cba_save``: write the annotations file."""
        s = self.session
        path = s.annotations_file
        if path is None:
            chosen = self.dialogs.asksaveasfilename("Save CB annotations", filetypes=(("MAT-files", "*.mat"),),
                                                    defaultextension=".mat")
            if not chosen:
                return None
            path = Path(chosen)
        self.commit_site_annotation()
        self.commit_cell_annotation()
        return s.save_annotations(path)


def run_cell_browser(proj_meta, *, cdisp: int = 1, good_cells: bool = False,
                     annotations_file: str | PathLike | None = None, comments=None, block: bool = True,
                     parent=None, dialogs=None) -> CellBrowserWindow:
    """Open the cell browser (MATLAB ``cell_browser(proj_meta, cdisp, good_cells)``).

    Parameters
    ----------
    proj_meta : struct array or path
        The proj_meta, or a metafile path (read with :func:`calliopy.io.load_metafile`).
    cdisp, good_cells, annotations_file, comments
        See :class:`CellBrowserSession`.
    block : bool, default True
        Wait until the window is closed. ``False`` inside a running application or in tests.
    parent
        Window that this one stays in front of (optional).
    dialogs
        Replacement dialog object (tests).

    Returns
    -------
    CellBrowserWindow
        ``window.session`` holds the state (annotations, position) after closing.

    Notes
    -----
    Keys: see :data:`calliopy.viewers.CELL_BROWSER_KEYS`.
    """
    if isinstance(proj_meta, (str, PathLike)):
        from calliopy.io import load_metafile

        proj_meta = load_metafile(proj_meta)
    session = CellBrowserSession(proj_meta, cdisp=cdisp, good_cells=good_cells,
                                 annotations_file=annotations_file, comments=comments)
    win = CellBrowserWindow(session, parent, dialogs=dialogs)
    if block:
        win.wait()
    return win
