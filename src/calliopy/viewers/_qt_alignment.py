"""The y/n decision window of ``11_TwoPhoton/tpi_alignment_visualize.m`` and
``12_Widefield/wid_alignment_visualize.m``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from os import PathLike
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from PySide6.QtGui import QShortcut
from PySide6.QtWidgets import QTabWidget, QVBoxLayout

from .. import _qt as qt
from ..labstyle import SIZE
from ._alignment_check import AlignmentDecision, tpi_alignment_figures, wid_alignment_figures

__all__ = ["AlignmentDecisionWindow", "run_tpi_alignment_visualize", "run_wid_alignment_visualize"]

log = logging.getLogger("calliopy.viewers")


class AlignmentDecisionWindow(qt.Window):
    """Figures of an :class:`AlignmentDecision` in tabs, the check summary and two buttons.

    "Yes, set passed" (key ``y``) writes ``check_raw.passed = 1``; "No change" (key ``n``)
    and closing the window leave the file as it is. ``window.result`` / ``session.update``
    is MATLAB's output ``update`` (1 or 0).

    Differences from MATLAB: the question is asked in the window (MATLAB ``input`` in the
    Command Window); any answer other than yes is no, as in MATLAB.
    """

    def __init__(self, session: AlignmentDecision, parent=None, *, dialogs=None) -> None:
        super().__init__("Alignment check", parent)
        self.dialogs = dialogs if dialogs is not None else qt.Dialogs(self)
        self.session = session
        self.result: int | None = None
        layout = QVBoxLayout(self)
        layout.setSpacing(SIZE["gap"])
        layout.addWidget(qt.label("\n".join(session.text), "numbers"))
        self.canvases = [qt.canvas_of(fig) for _, fig in session.figures]
        if session.figures:
            book = QTabWidget()
            for (title, _), canvas in zip(session.figures, self.canvases):
                book.addTab(canvas, title)
            layout.addWidget(book, 1)
        else:
            layout.addWidget(qt.label("There are no figures to show."), 1)
        line = qt.row(qt.label(session.question(), ""))
        line.addWidget(qt.button("No change (N)", lambda: self.answer(False)))
        line.addWidget(qt.button("Yes, set passed (Y)", lambda: self.answer(True), "primary"))
        layout.addLayout(line)
        for key, passed in (("Y", True), ("N", False)):
            QShortcut(key, self, lambda p=passed: self.answer(p))
        self.fit(max(700, self.sizeHint().width()), max(400, self.sizeHint().height()))
        self.show()

    def answer(self, passed: bool) -> int:
        """Apply the answer, close the window and return ``update``."""
        if self.result is None:
            try:
                self.result = self.session.decide(bool(passed))
            except (OSError, KeyError, ValueError) as err:
                self.dialogs.errordlg("Alignment check", f"check_raw not updated: {err}")
                self.result = 0
                self.session.update = 0
        self.close()
        return self.result

    def closeEvent(self, event) -> None:
        """Closing the window is "No change"."""
        super().closeEvent(event)
        if self.result is None:
            self.answer(False)


def run_tpi_alignment_visualize(adata_path: str | PathLike, *, data: Sequence[Any] | None = None,
                                site_figures: Sequence[Figure] | None = None, block: bool = True,
                                parent=None, dialogs=None) -> AlignmentDecisionWindow:
    """Inspect a failed two-photon check and decide (MATLAB ``tpi_alignment_visualize``).

    Figures: :func:`calliopy.viewers.tpi_alignment_figures`. "Yes" sets
    ``check_raw.passed = 1`` in the adata file (:func:`calliopy.viewers.set_check_raw_passed`).
    The RawDataStatus / ExpLog side is not part of calliopy.

    Returns
    -------
    AlignmentDecisionWindow
        ``window.result`` is MATLAB's ``update`` (1 or 0) once answered.
    """
    win = AlignmentDecisionWindow(tpi_alignment_figures(adata_path, data=data, site_figures=site_figures),
                                  parent, dialogs=dialogs)
    if block:
        win.wait()
    return win


def run_wid_alignment_visualize(adata_path: str | PathLike, site_adata_path: str | PathLike | None = None, *,
                                exp_id: int | None = None, site_id: int | None = None,
                                tforms: Mapping[str, Any] | None = None, rng: np.random.Generator | None = None,
                                block: bool = True, parent=None, dialogs=None) -> AlignmentDecisionWindow:
    """Inspect a widefield check and decide (MATLAB ``wid_alignment_visualize``).

    Figures: :func:`calliopy.viewers.wid_alignment_figures` (same arguments). "Yes" sets
    ``check_raw.passed = 1`` in the adata file. The RawDataStatus / ExpLog side is not part
    of calliopy.

    Returns
    -------
    AlignmentDecisionWindow
        ``window.result`` is MATLAB's ``update`` (1 or 0) once answered.
    """
    decision = wid_alignment_figures(adata_path, site_adata_path, exp_id=exp_id, site_id=site_id,
                                     tforms=tforms, rng=rng)
    win = AlignmentDecisionWindow(decision, parent, dialogs=dialogs)
    if block:
        win.wait()
    return win
