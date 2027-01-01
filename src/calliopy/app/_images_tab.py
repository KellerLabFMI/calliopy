"""The page "Import images" of the calliopy window: images from microscopes that the lab does not run itself (new in Python).

Such a microscope knows neither mouse nor stack ID, and names the files itself. The page lists the images that were not
imported yet, the user says what they are, and ``import_images`` of ``Site.saves`` imports them (:data:`calliopy.app.TAB_FUNCTIONS`).
What is one image, its time and its preview come from :mod:`calliopy.microscopy`.
"""

from __future__ import annotations

import datetime
import logging
import re
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QCheckBox, QGridLayout, QHBoxLayout, QLabel, QSizePolicy, QWidget

from .. import _qt as qt
from ..labstyle import SIZE, Panel
from ..microscopy import FoundImages, ImageInfo, ImageSet, read_image_info, read_preview
from ._mice_tab import DATE_FORMAT, parse_date
from ._session import SELECT_USER

if TYPE_CHECKING:
    from ._window import CalliopyWindow

__all__: list[str] = []

log = logging.getLogger("calliopy.app")

MOST_READ = 300
"""Images whose time is read for the list; that of the others is read when they are chosen."""
SETTLED_S = 60
"""A file that was changed less than this ago may still be arriving."""
NO_PREVIEW = "No preview"
TIP = "Choose one image, or several of the same mouse and region. Each gets a stack ID of its own."


def parse_clock(text: str) -> datetime.time:
    """A time of day typed as ``hh:mm``."""
    if m := re.fullmatch(r"\s*(\d{1,2})[:.](\d\d)\s*", text):
        try:
            return datetime.time(int(m[1]), int(m[2]))
        except ValueError:
            pass
    raise ValueError("Time of imaging: please enter the time as hh:mm")


def as_one(images: Sequence[ImageSet]) -> ImageSet:
    """Several images as one. They keep their names if they have to, or if two are called the same in different folders."""
    if len(images) == 1:
        return images[0]
    files = tuple(f for i in images for f in i.files)
    root = files[0].parent
    while not all(f.is_relative_to(root) for f in files):
        root = root.parent
    names = [f.name.lower() for f in files]
    return ImageSet(images[0].name, files, root, any(i.linked for i in images) or len(set(names)) < len(names))


def _size(n: float) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB"


class _Picture(QLabel):
    """A preview that uses the room there is."""

    def __init__(self):
        super().__init__(NO_PREVIEW)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(160, 160)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._whole: QPixmap | None = None

    def show_picture(self, picture: np.ndarray | None, text: str = NO_PREVIEW) -> None:
        self._whole = None
        self.setText(text)
        if picture is not None:
            data = np.ascontiguousarray(picture)
            form = QImage.Format.Format_Grayscale8 if data.ndim == 2 else QImage.Format.Format_RGB888
            image = QImage(data.data, data.shape[1], data.shape[0], data.strides[0], form)
            self._whole = QPixmap.fromImage(image.copy())
            self._fit()

    def _fit(self) -> None:
        if self._whole is not None:
            self.setPixmap(self._whole.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit()


class ImagesTab(QWidget):
    """List of the user's images that can be imported and the form beside it, in the window ``win``."""

    _read = Signal(int, object, object, str)  # which choice it was for, {name: info}, preview, why there is none

    def __init__(self, win: CalliopyWindow):
        super().__init__()
        self.win, self.site = win, win.session.site
        self.user = ""  # user whose images are in the list
        self.found = FoundImages((), {}, {}, {})
        self.shown: list[ImageSet] = []
        self.infos: dict[str, ImageInfo] = {}
        self._asked = 0
        self._read.connect(self._show_read)
        gap = SIZE["gap"]

        left = Panel("Images")
        left.body.addWidget(qt.label(TIP, wrap=True))
        self.list = qt.TextList(several=True)
        self.list.changed.connect(self.on_select)
        left.body.addWidget(self.list, 1)
        self.others = qt.label(wrap=True)
        left.body.addWidget(self.others)
        self.all_box = QCheckBox("Show imported ones too")
        self.all_box.clicked.connect(lambda: self.fill_list())
        self.reload_button = qt.button("Look again", self.reload)
        left.body.addLayout(qt.row(self.reload_button, self.all_box))

        right = Panel("Import")
        self.picture = _Picture()
        right.body.addWidget(self.picture, 1)
        self.about = qt.label("", "", wrap=True)
        right.body.addWidget(self.about)
        self.one_box = QCheckBox("The chosen files are one image (one stack ID)")
        self.one_box.clicked.connect(lambda: self._show_times())
        right.body.addWidget(self.one_box)
        grid = QGridLayout()
        grid.setSpacing(gap)
        self.mouse, self.project = qt.Choice(free=True), qt.Choice()
        self.region, self.comment = qt.Choice(free=True), qt.Line()
        self.day, self.clock = qt.DateLine(), qt.Line()
        self.clock.setPlaceholderText("hh:mm")
        for i, (text, widget) in enumerate((("Mouse", self.mouse), ("Project", self.project), ("Region", self.region), ("Comment", self.comment),
                                            ("Day of imaging", self.day), ("Time of imaging", self.clock))):
            grid.addLayout(qt.field(text, widget), *divmod(i, 2))
        for column in range(2):
            grid.setColumnStretch(column, 1)
        right.body.addLayout(grid)
        self.time_note = qt.label(wrap=True)
        right.body.addWidget(self.time_note)
        self.import_button = qt.button("Import", self.on_import, "primary")
        right.body.addLayout(qt.row(self.import_button))
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(gap)
        layout.addWidget(left, 1)
        layout.addWidget(right, 1)

    # ------------------------------------------------------------------ list
    def show_user(self) -> None:
        """Look for images when the page is in front and shows those of another user."""
        s = self.win.session
        if self.win.busy or self.win.tabs.currentWidget() is not self or s.user in (self.user, SELECT_USER):
            return
        self.reload()

    def reload(self) -> None:
        """Look for the user's images, and read the time of those that were not imported (in a worker thread)."""
        user, find = self.win.session.user, self.site.save_function("found_images")
        if user == SELECT_USER or find is None:
            return

        def look() -> tuple[FoundImages, dict[str, ImageInfo]]:
            found = find(user)
            new = [i for i in found.images if not found.imported.get(i.name, (0, False))[1]]
            with ThreadPoolExecutor(8) as pool:  # each file is a request to a file server
                infos = dict(zip((i.name for i in new[:MOST_READ]), pool.map(self._info, new[:MOST_READ])))
            return found, {name: info for name, info in infos.items() if info is not None}

        def done(result):
            self.win.status.setText("")
            self.found, self.infos = result
            other_user, self.user = self.user != user, user
            for key, box in (("mouse", self.mouse), ("project", self.project), ("region", self.region)):
                box.set_items(self.found.choices.get(key, ()))
                if other_user:
                    box.set_text(self.win.session.project if key == "project" and self.win.session.project in box.items() else "")
            n = sum(self.found.others.values())
            kinds = ", ".join(sorted(self.found.others, key=self.found.others.get, reverse=True)[:8])
            self.others.setText(f"{n} other {'file' if n == 1 else 'files'}, not listed ({kinds})" if n else "")
            self.fill_list()

        def failed(err):
            self.found, self.infos, self.user = FoundImages((), {}, {}, {}), {}, user  # not again by itself; "Look again" does
            self.fill_list()
            self.win._error("Import images", err)

        self.win.run_job("Looking for images", look, done, failed, note=False)

    @staticmethod
    def _info(image: ImageSet) -> ImageInfo | None:
        try:
            return read_image_info(image)
        except OSError as err:
            log.warning("%s cannot be read: %s", image.name, err)
            return None

    def _line(self, image: ImageSet) -> str:
        info = self.infos.get(image.name)
        more = f"  ({len(image.files)} files)" if len(image.files) > 1 else ""
        return f"{image.name}{more}" + (f"   {info.time:{DATE_FORMAT} %H:%M}" if info and info.time else "")

    def _state(self, image: ImageSet) -> tuple[str, str]:
        if image.name in self.found.imported:
            stack, finished = self.found.imported[image.name]
            return (f"imported, {stack}", "ok") if finished else (f"not finished, {stack}", "warning")
        info = self.infos.get(image.name)
        if info and time.time() - info.changed.timestamp() < SETTLED_S:
            return "still arriving", "idle"
        return "", ""

    def fill_list(self) -> None:
        """Show the images, new ones first by the time of imaging."""
        def finished(i):
            return self.found.imported.get(i.name, (0, False))[1]

        def when(i):
            info = self.infos.get(i.name)
            return (info.time or info.changed) if info else datetime.datetime.min

        rows = [i for i in self.found.images if self.all_box.isChecked() or not finished(i)]
        self.shown = sorted(sorted(rows, key=when, reverse=True), key=finished)
        self.list.fill([self._line(i) for i in self.shown], [self._state(i) for i in self.shown])
        self.list.choose([])
        self.on_select()

    @property
    def selected(self) -> list[ImageSet]:
        return [self.shown[i] for i in self.list.chosen() if i < len(self.shown)]

    # ------------------------------------------------------------------ what was chosen
    def on_select(self) -> None:
        """Other images were chosen: their time, and the preview of the first."""
        chosen = self.selected
        self._asked += 1
        self.one_box.setChecked(False)
        self.picture.show_picture(None, "Reading ..." if chosen else "")
        mice = {m for m in self.found.choices.get("mouse", ()) for i in chosen if m.lower() in i.name.lower()}
        if len(mice) == 1:  # its name is in that of the file or folder
            self.mouse.set_text(mice.pop())
        self._show_times()
        self.update_state()
        if not chosen:
            return
        asked, missing = self._asked, [i for i in chosen if i.name not in self.infos]

        def read():
            infos = {i.name: info for i in missing if (info := self._info(i)) is not None}
            picture, why = None, NO_PREVIEW
            try:
                picture = read_preview(chosen[0])
            except Exception as err:  # noqa: BLE001 - a file of an unknown program can have anything in it
                why = f"{NO_PREVIEW} ({err})"
            try:
                self._read.emit(asked, infos, picture, why)
            except RuntimeError:  # the window was closed meanwhile
                pass

        if self.win.threaded:
            threading.Thread(target=read, name="calliopy-preview", daemon=True).start()
        else:
            read()

    def _show_read(self, asked: int, infos: dict[str, ImageInfo], picture: np.ndarray | None, why: str) -> None:
        self.infos.update(infos)
        if asked != self._asked:
            return
        self.picture.show_picture(picture, why)
        if infos:
            self._show_times()

    def _show_times(self) -> None:
        """What is known about the chosen images. The fields for the time are for one image, or for those without a time."""
        chosen = self.selected
        infos = [self.infos.get(i.name) for i in chosen]
        times = [i.time for i in infos if i and i.time]
        one = len(chosen) == 1 or bool(chosen) and self.one_box.isChecked()
        without = [i.name for i, info in zip(chosen, infos) if not (info and info.time)]
        self.one_box.setVisible(len(chosen) > 1)
        self.day.set_text(min(times).strftime(DATE_FORMAT) if one and times else "")
        self.clock.set_text(min(times).strftime("%H:%M") if one and times else "")
        for field in (self.day, self.clock):
            field.setEnabled(one or bool(without))
        note = ""
        if chosen and not times:
            changed = [i.changed for i in infos if i]
            note = "The file does not say when the image was taken, so please enter it."
            if changed:
                note += f" It was last changed on {max(changed):{DATE_FORMAT} %H:%M}, which may be the time of a copy."
        elif not one and chosen:
            note = "Each image keeps its own time." + (f" The time that you enter is for: {', '.join(without)}" if without else "")
        self.time_note.setText(note)
        about = []
        if len(chosen) == 1:
            about = [chosen[0].name, *(infos[0] and [f"{_size(infos[0].size)}{', ' if infos[0].about else ''}{infos[0].about}"] or [])]
        elif chosen:
            about = [f"{len(chosen)} images, {_size(sum(i.size for i in infos if i))}"]
        for i in chosen:
            stack, finished = self.found.imported.get(i.name, (0, True))
            if not finished:
                about.append(f"The import of {i.name} was interrupted. It goes on with the same stack ID, {stack}.")
        self.about.setText("\n".join(about))

    def update_state(self) -> None:
        """Enable what can be used now."""
        usable = not self.win.busy and not self.win.explog_problem and self.win.session.user != SELECT_USER
        finished = any(self.found.imported.get(i.name, (0, False))[1] for i in self.selected)
        self.reload_button.setEnabled(usable)
        self.all_box.setEnabled(usable)
        self.list.setEnabled(usable)
        self.import_button.setEnabled(usable and bool(self.selected) and not finished)

    # ------------------------------------------------------------------ import
    def form(self) -> dict[str, Any]:
        """What was entered, for ``import_images``. Raises ValueError if something is missing."""
        values = {"mouse": self.mouse.text().strip(), "project": self.project.text().strip(), "region": self.region.text().strip()}
        for key, value in values.items():
            if not value:
                raise ValueError(f"The {key} is missing")
        chosen = self.selected
        typed = None
        if self.day.isEnabled():
            typed = datetime.datetime.combine(parse_date(self.day.text(), "Day of imaging"), parse_clock(self.clock.text()))
            if typed > self.win.session.clock():
                raise ValueError("The time of imaging is in the future")
        if len(chosen) == 1 or self.one_box.isChecked():
            read = [i.time for c in chosen if (i := self.infos.get(c.name)) and i.time]
            if read and min(read).replace(second=0) == typed:  # as it was read, with the seconds
                typed = min(read)
            images = [(as_one(chosen), typed)]
        else:
            images = [(i, info.time if (info := self.infos.get(i.name)) and info.time else typed) for i in chosen]
        return {"user": self.user, **values, "comment": self.comment.text().strip(), "images": images}

    def on_import(self) -> None:
        try:
            form = self.form()
        except ValueError as err:
            self.win.dialogs.msgbox("Import images", str(err), "warn")
            return

        def done():
            self.comment.set_text("")
            self.reload()

        entered = [(text, form[key] or "-") for key, text in (("mouse", "Mouse"), ("project", "Project"), ("region", "Region"), ("comment", "Comment"))]
        entered += [(i.name, f"{when:{DATE_FORMAT} %H:%M}") for i, when in form["images"][:10]]
        if len(form["images"]) > 10:
            entered.append(("...", f"{len(form['images'])} images in all"))
        self.win.check_and_save("Import images", "import_images", form, done, self.reload, entered=entered, yes="Import")
