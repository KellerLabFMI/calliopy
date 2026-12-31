"""The window in which the ROIs of a widefield site are placed, on all of its days at once.

Two points on the image of the first day (such as lambda and bregma) place the ROIs of a template; the registration of the other
days moves them there. All days are shown with their ROIs, so that a person sees at once whether they fit.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QTransform
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from calliopy.io import MatStruct, load_mat
from calliopy.protect import check_write
from calliopy.rois._wf import _first_cell, _status_failed

from .. import _qt as qt
from .._walkthrough import Seen, Step, Walkthrough, start_once
from ..labstyle import COLOR, SIZE, Panel, ProblemStrip, StatusDot, set_kind
from . import _persist
from ._load import _struct_items, var_names
from ._session import EEG_RING_TEMPLATE_FILE, RoiQuestSession
from ._site_window import CellImage, limits, outline_path

__all__ = ["WidefieldSite", "WidefieldWindow"]

log = logging.getLogger("calliopy.roiquest")

THUMB = 280
"""Height of the image of a day on the screen."""


class WidefieldSite:
    """The widefield ROIs of a site, without a window.

    ``path``: adata file of the first experiment. ``tform_of(path, name)`` reads a transform as 3x3 matrix.
    """

    def __init__(self, path: Path, exp_log: Any, adata_dir: Path, tform_of: Callable[[Path, str], np.ndarray]):
        self.session = s = RoiQuestSession(exp_log=exp_log, adata_dir=adata_dir)
        s.load_new_adata(path)
        self.tform_of = tform_of
        self.two = s.is_wf_two_channels
        self.names = ("first point", "second point")
        self.points: list[tuple[float, float]] = [tuple(p) for p in s.ref_points]
        self.template: Path | None = None
        self.changed = False
        self.exp_ids: list[int] = []
        self.images: dict[int, np.ndarray] = {}
        self.unregistered: dict[int, str] = {}
        self.stored: dict[int, list[Mapping[str, Any]]] = {}
        self.paths: dict[int, Path] = {}
        self.tforms: dict[int, dict[str, np.ndarray]] = {}
        self.new: dict[int, MatStruct] = {}
        for e in s.exp_group:
            p = _persist.series_file(s, e)
            if p is not None:
                self._read(e, Path(p))
        if s.rois and s.rois[0]:
            self.names = tuple(str(r.name) for r in s.rois[0][:2])
            self._place()

    def _read(self, e: int, path: Path) -> None:
        names, end = var_names(path), "_ch525" if self.two else ""
        if f"first_frame{end}" not in names:
            return
        wanted = [f"first_frame{end}", *(n for n in ("ROIs", f"registration_parameters{end}") if n in names)]
        m = load_mat(path, wanted)
        self.exp_ids.append(e)
        self.paths[e] = path
        self.images[e] = np.asarray(m[f"first_frame{end}"], float)
        self.stored[e] = [r for r in _struct_items(_first_cell(m["ROIs"])) if len(r)] if "ROIs" in m else []
        params = m.get(f"registration_parameters{end}")
        if not isinstance(params, Mapping) or _status_failed(params):
            self.unregistered[e] = "Not registered"
        elif e != self.exp_ids[0]:
            self.tforms[e] = {}
            for n in ("tform_ch525", "tform_ch610") if self.two else ("tform",):
                try:
                    self.tforms[e][n] = self.tform_of(path, n)
                except (KeyError, ValueError) as err:
                    raise ValueError(f"The registration of exp {e} cannot be read: {err}") from err

    # ------------------------------------------------------------------ changes
    def set_template(self, path: Path) -> None:
        """Take the ROIs of a template file. They are placed as soon as there are two points."""
        from calliopy.widefield import load_roi_template

        if Path(path).name == EEG_RING_TEMPLATE_FILE:
            raise ValueError("This template is for EEG electrodes, which are moved one by one. It cannot be used here.")
        names = tuple(str(r["name"]) for r in _struct_items(load_roi_template(path)["ROIs"])[:2])
        self.template, self.names = Path(path), names
        self._from_template()

    def set_point(self, row: float, column: float) -> None:
        """The next point; if there are both already, the nearer one moves there."""
        if len(self.points) < 2:
            self.points.append((row, column))
        else:
            far = [np.hypot(row - r, column - c) for r, c in self.points]
            self.points[int(np.argmin(far))] = (row, column)
        self._from_template()

    def clear_points(self) -> None:
        self.points, self.new, self.changed = [], {}, True

    def _from_template(self) -> None:
        if self.template is None or len(self.points) < 2:
            return
        self.session.wf_add_ref_points(self.points)
        self.session.wf_add_rois(self.template)
        self.changed = True
        self._place()

    def _place(self) -> None:
        """Calculate the ROIs of all days."""
        self.new, _ = _persist.wf_variables(self.session, True, "overwrite", self.tforms)

    # ------------------------------------------------------------------ results
    @property
    def end(self) -> str:
        return "_ch525" if self.two else ""

    def rois(self, e: int) -> list[Mapping[str, Any]]:
        """The ROIs of an experiment as they will be after saving."""
        if e in self.new and (self.changed or not self.stored.get(e)):
            return _struct_items(_first_cell(self.new[e]["ROIs"]))
        return [] if self.changed else self.stored.get(e, [])

    def outlines(self, e: int) -> list[np.ndarray]:
        rows = self.images[e].shape[0]
        out = []
        for r in self.rois(e):
            index = np.ravel(np.asarray(r[f"indices{self.end}"], float))
            index = index[np.isfinite(index)].astype(int) - 1
            if index.size > 1:
                out.append(np.column_stack([index % rows, index // rows]))
        return out

    def _differs(self, e: int) -> bool:
        fields = ("indices_ch525", "indices_ch610") if self.two else ("indices",)
        old, new = self.stored[e], _struct_items(_first_cell(self.new[e]["ROIs"]))
        return len(old) != len(new) or any(not np.array_equal(np.ravel(a[f]), np.ravel(b[f]), equal_nan=True)
                                           for a, b in zip(old, new, strict=True) for f in fields)

    def to_save(self) -> list[int]:
        """The experiments whose files have to be written: those without ROIs, and all that differ after a change."""
        return [e for e in self.new if e in self.stored and (not self.stored[e] or (self.changed and self._differs(e)))]

    def loses_activity(self, e: int) -> bool:
        return any(k.startswith("activity") and np.size(v) for r in self.stored[e] for k, v in r.items())

    def save(self, write: Callable[[Path, Mapping[str, Any]], Any]) -> list[int]:
        """Write the ROIs with ``write(path, variables)``. No file is written if one of them is protected."""
        todo = self.to_save()
        for e in todo:
            check_write(self.paths[e])
        for e in todo:
            write(self.paths[e], self.new[e])
            self.stored[e] = _struct_items(_first_cell(self.new[e]["ROIs"]))
        self.changed = False
        return todo


class DayImage(QWidget):
    """One day with its ROIs."""

    chosen = Signal(int)

    def __init__(self, exp_id: int, image: np.ndarray):
        super().__init__()
        self.exp_id = exp_id
        low, high = limits(image)
        grey = np.clip((image - low) / (high - low) * 255, 0, 255).astype(np.uint8)
        self._data = np.ascontiguousarray(grey).tobytes()
        self._image = QImage(self._data, image.shape[1], image.shape[0], image.shape[1], QImage.Format.Format_Grayscale8)
        self._scale = THUMB / image.shape[0]
        self.setFixedSize(round(image.shape[1] * self._scale), THUMB)
        self._path = QPainterPath()

    def show_rois(self, outlines: list[np.ndarray]) -> None:
        self._path = QTransform().scale(self._scale, self._scale).map(outline_path(outlines))
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(self.rect(), self._image)
        p.setPen(QPen(QColor(COLOR["accent"]), 1))
        p.drawPath(self._path)


class WidefieldWindow(qt.Window):
    """Place the ROIs of a widefield site; see the text of the module.

    ``open_site()`` gives the :class:`WidefieldSite`. ``may_save(ExpIDs)``: whether the files can be
    written now; it tells the person why not. ``seen``: where it is kept that the person knows the walkthrough.
    ``saved(text)`` is told what was saved; then the window closes. ``eeg``: opens the window for EEG electrodes instead, when their template is chosen.
    """

    def __init__(self, open_site: Callable[[], WidefieldSite], *, dialogs: Any = None,
                 may_save: Callable[[list[int]], bool] = lambda _: True, seen: Seen | None = None,
                 eeg: Callable[[], Any] | None = None, saved: Callable[[str], None] = lambda _: None):
        super().__init__("RoiQuest")
        self.dialogs = dialogs if dialogs is not None else qt.Dialogs(self)
        self.may_save, self.seen, self.eeg, self.saved = may_save, seen, eeg, saved
        self.walkthrough: Walkthrough | None = None
        self.backups: dict[Path, Path] = {}
        self.settings = qt.settings("roiquest")
        self.site: WidefieldSite | None = None
        self.days: dict[int, tuple[DayImage, QLabel]] = {}
        self._build()
        self.fit(1600, 980)
        self.show()
        qt.application().processEvents()
        try:
            self.site = open_site()
        except Exception as err:  # noqa: BLE001 - shown
            self.problem("The site cannot be opened", err)
        else:
            self._show_site()
            start_once("roiquest widefield", self.seen, self.walk)

    def _build(self) -> None:
        self.title_text = qt.label("", "")
        self.state = StatusDot("idle", "")
        self.walk_button = qt.button("Walk me through this", self.walk)
        self.save_button = qt.button("Save", self.save, "primary")
        bar = QFrame()
        set_kind(bar, "bar")
        line = QHBoxLayout(bar)
        line.addWidget(self.title_text)
        line.addStretch(1)
        for part in (self.state, self.walk_button, self.save_button):
            line.addWidget(part)
        self.problems = ProblemStrip()
        self.problems.findChild(QLabel).setTextFormat(Qt.TextFormat.PlainText)

        self.picture = CellImage("First day")
        self.picture.set_square(False)
        self.picture.clicked.connect(self.click)
        self.prompt = qt.label("", "", wrap=True)
        self.template_button = qt.button("Template...", self.choose_template)
        self.template_text = qt.label("")
        self.outlines_box = QCheckBox("ROIs")
        self.outlines_box.setChecked(True)
        self.outlines_box.toggled.connect(lambda _: self.draw())
        contrast = QCheckBox("Contrast")
        contrast.toggled.connect(self.picture.show_histogram)
        self.picture.body.addWidget(self.prompt)
        self.picture.body.addLayout(qt.row(self.template_button, self.template_text,
                                           qt.button("Set both points again", self.again), self.outlines_box, contrast))
        days = self.days_panel = Panel("All days: do the ROIs fit?")
        self.grid = QGridLayout()
        self.grid.setSpacing(SIZE["gap"])
        inside = QWidget()
        holder = QVBoxLayout(inside)
        holder.addLayout(self.grid)
        holder.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(inside)
        days.body.addWidget(scroll, 1)
        split = QSplitter()
        split.setChildrenCollapsible(False)
        split.setHandleWidth(SIZE["gap"])
        split.addWidget(self.picture)
        split.addWidget(days)
        split.setSizes([850, 750])
        content = QVBoxLayout()
        content.setContentsMargins(*[SIZE["gap"]] * 4)
        content.setSpacing(SIZE["gap"])
        content.addWidget(self.problems)
        content.addWidget(split, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(bar)
        layout.addLayout(content, 1)

    def problem(self, what: str, err: Exception | str) -> None:
        """An error that stays until it is acknowledged."""
        log.error("ROIs, %s: %s", what, err, exc_info=err if isinstance(err, Exception) else None)
        self.problems.add(f"{what}: {err}")

    def _show_site(self) -> None:
        site = self.site
        first = site.exp_ids[0]
        self.title_text.setText(f"Site {first}, {len(site.exp_ids)} days")
        self.picture.set_values(site.images[first])
        self.picture.set_levels(*limits(site.images[first]))
        for k, e in enumerate(site.exp_ids):
            image, text = DayImage(e, site.images[e]), qt.label("", "")
            self.days[e] = image, text
            self.grid.addWidget(text, 2 * (k // 2), k % 2)
            self.grid.addWidget(image, 2 * (k // 2) + 1, k % 2)
        self.grid.setColumnStretch(2, 1)
        try:
            for p in site.paths.values():
                check_write(p)
        except PermissionError as err:
            self.problem("Saving", f"You can look at the ROIs, but not save them: {err}")
        last = self.settings.value("template", "")
        if not site.points and last and Path(last).is_file():  # the ROIs of a site that has some stay as they are
            self._do(lambda: site.set_template(Path(last)))
        self.draw()

    def _do(self, fn: Callable[[], Any]) -> None:
        try:
            fn()
        except Exception as err:  # noqa: BLE001 - shown
            self.problem("The ROIs cannot be placed", err)
        self.draw()

    # ------------------------------------------------------------------ what is shown
    def draw(self) -> None:
        site = self.site
        if site is None:
            self.save_button.setEnabled(False)
            return
        on, todo = self.outlines_box.isChecked(), site.to_save()
        for k, (e, (image, text)) in enumerate(self.days.items()):
            outlines = site.outlines(e)
            image.show_rois(outlines if on else [])
            text.setText(f"Day {k + 1}   {e}" + (f"   {site.unregistered[e]}, gets no ROIs" if e in site.unregistered else ""))
        self.picture.show_cells("cells", site.outlines(site.exp_ids[0]) if on else [])
        size = max(2, round(site.images[site.exp_ids[0]].shape[0] / 100))
        cross = [np.unique([(r + i, c) for i in range(-size, size + 1)] + [(r, c + i) for i in range(-size, size + 1)], axis=0)
                 for r, c in np.round(np.array(site.points).reshape(-1, 2)).astype(int)]
        self.picture.show_cells("chosen", cross)
        n = len(site.points)
        self.template_text.setText(site.template.stem if site.template is not None else "")
        if n < 2:
            self.prompt.setText(f"Click {site.names[n]} on the image.")
        elif site.template is None and not site.rois(site.exp_ids[0]):
            self.prompt.setText("Choose a template with ROIs.")
        elif site.template is None:
            self.prompt.setText("These are the ROIs in the files. Choose a template to place them again.")
        else:
            self.prompt.setText(f"Click again to correct {site.names[0]} or {site.names[1]}: the nearer one moves there.")
        self.state.set_status(*(("warning", "Not saved") if todo else ("ok", "Saved") if site.rois(site.exp_ids[0]) else ("idle", "No ROIs")))
        self.save_button.setEnabled(bool(todo))

    # ------------------------------------------------------------------ actions
    def click(self, row: float, column: float, _several: bool = False) -> None:
        site = self.site
        if site is None or not (0 <= row < site.images[site.exp_ids[0]].shape[0] and 0 <= column < site.images[site.exp_ids[0]].shape[1]):
            return
        if len(site.points) == 2 and site.template is None:  # nothing to place
            return
        self._do(lambda: site.set_point(row, column))

    def again(self) -> None:
        if self.site is not None:
            self.site.clear_points()
            self.draw()

    def choose_template(self) -> None:
        if self.site is None:
            return
        last = self.settings.value("template", "")
        name = self.dialogs.askopenfilename("Choose a template with ROIs", str(Path(last).parent) if last else None)
        if name and self.eeg is not None and Path(name).name == EEG_RING_TEMPLATE_FILE:
            if self.close():
                self.eeg()
        elif name:
            self._do(lambda: self.site.set_template(Path(name)))
            if self.site.template == Path(name):
                self.settings.setValue("template", str(name))

    def _write(self, path: Path, variables: Any) -> None:
        with _persist.backups_until_saved(self):
            _persist.write(self, path, variables)

    def save(self, *, close: bool = True) -> None:
        """Ask what has to be asked, and write the files. Then the window closes."""
        site = self.site
        todo = site.to_save() if site is not None else []
        if not todo or not self.may_save(todo):
            return
        lost = [e for e in todo if site.loses_activity(e)]
        if lost and self.dialogs.questdlg(
                "Save ROIs", f"The activity of exp {', '.join(map(str, lost))} is deleted, because the ROIs are at another place. Calculate it "
                             "again afterwards. This needs the raw data.", ("Save", "Cancel"), "Save") != "Save":
            return
        self.state.set_status("active", "Saving")
        self.repaint()
        try:
            log.info("ROIs saved in %d adata files", len(site.save(self._write)))
        except Exception as err:  # noqa: BLE001 - shown
            self.problem("The ROIs are not saved", err)
        self.draw()
        if not site.to_save():
            self.saved(f"ROIs saved for exp {', '.join(map(str, todo))}.")
            if close:
                self.close()

    def walk(self) -> None:
        """Lead through the steps in the window."""
        if self.site is None or self.walkthrough is not None:
            return

        def over() -> None:
            self.walkthrough = None

        self.walkthrough = Walkthrough(self, [
            Step(self.template_button, "Choose a template", "It has the ROIs. The one that you used last is chosen already."),
            Step(self.picture, "Click the two points", f"Click {self.site.names[0]} and {self.site.names[1]} on the first day. "
                 "The ROIs are placed by them. Another click corrects the nearer point."),
            Step(self.days_panel, "Look at the other days", "They have the same ROIs, moved as the registration says. If they do not fit on one "
                 "day, correct its registration in Check registration."),
            Step(self.save_button, "Save", "This writes the ROIs into the files of all days. Then calculate the activity in calliopy. "
                 "You can see this again with \"Walk me through this\"."),
        ])
        self.walkthrough.finished.connect(over)

    def closeEvent(self, event) -> None:
        if self.site is not None and self.site.changed and self.site.to_save():
            answer = self.dialogs.questdlg("RoiQuest", "The changes are not saved.", ("Save", "Do not save", "Cancel"), "Save")
            if answer == "Save":
                self.save(close=False)
            if answer not in ("Save", "Do not save") or (answer == "Save" and self.site.to_save()):
                event.ignore()
                return
        super().closeEvent(event)
