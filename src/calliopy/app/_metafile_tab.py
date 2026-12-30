"""The Metafile tab of the calliopy window: describe, load, browse and make metafiles.

Port of the "Meta files" tab of calliope ``kalliope.mlapp`` (``updateMetaFilesList``, ``updateMetaFileInfo``,
``LoadMetaButtonPushed``, ``CellBrowserMetaButtonPushed``, ``NewMetafileButtonPushed``, ``MetaDocButtonPushed``,
``MetaSaveButtonPushed``). What saves in the ExpLog is the function ``describe_metafile`` of ``Site.saves``, with
the form ``metadataname``, ``projectid``, ``description``, ``recordinglocation``, ``stimulationlocation``,
``paradigm``, ``marker``. It makes a new entry or changes the one there is.

Differences from MATLAB
-----------------------
- The text of a new entry is there as soon as the metafile is selected (MATLAB has the button "Doc." for it).
- "Cell browser" shows the selected metafile and loads it if needed; MATLAB shows the one in the workspace.
- A new metafile is made for the project of the Data tab. The questions come in two windows, and before an
  existing file is replaced the window asks.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
)

from .. import _qt as qt
from ..labstyle import SIZE, Panel
from ..protect import ProtectedError, check_write
from ._metafiles import (
    DESCRIBED,
    NO_FILE,
    NOT_DESCRIBED,
    PLACES,
    Metafile,
    MetafileList,
    NewMetafile,
    first_description,
    list_metafiles,
    metafile_dir,
    read_metafile,
    without_video,
)
from ._session import SELECT_USER

if TYPE_CHECKING:
    from ._window import CalliopyWindow

__all__ = ["Choice", "MetafileTab", "ask_choices"]

log = logging.getLogger(__name__)

_STATES = {DESCRIBED: ("", ""), NOT_DESCRIBED: ("not described", "warning"), NO_FILE: ("no file", "idle")}
_TITLES = dict(zip(PLACES, ("Recording location", "Stimulation location", "Paradigm", "Marker")))
_REPLACE, _CANCEL, _AGAIN, _NEW_CHANNEL = "Replace", "Cancel", "Try again", "A new channel"


class Choice:
    """A list in :func:`ask_choices`: ``title``, ``items``, the ``chosen`` items to begin with, ``needed``: at least one."""

    def __init__(self, title: str, items: Sequence[str], chosen: Sequence[str] = (), needed: bool = True):
        self.title, self.items, self.chosen, self.needed = title, list(items), list(chosen), needed


def ask_choices(win: CalliopyWindow, title: str, text: str, lists: Sequence[Choice], check: str = "",
                entry: str = "") -> tuple[list[list[str]], bool, str] | None:
    """Ask with one window: lists with several choices, a check box and a line of text. None if it was closed."""
    top = QDialog(win)
    top.setWindowTitle(title)
    layout = QVBoxLayout(top)
    layout.setSpacing(SIZE["gap"])
    layout.addWidget(qt.label(text, "", wrap=True))
    columns = QHBoxLayout()
    columns.setSpacing(SIZE["gap"])
    boxes = []
    for choice in lists:
        box = qt.TextList(several=True)
        box.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)  # each click adds or takes away
        box.fill(choice.items)
        box.choose([i for i, item in enumerate(choice.items) if item in choice.chosen])
        columns.addLayout(qt.field(choice.title, box))
        boxes.append(box)
    layout.addLayout(columns, 1)
    checked, typed = QCheckBox(check), qt.Line()
    if check:
        layout.addWidget(checked)
    if entry:
        layout.addLayout(qt.field(entry, typed))
    ok = qt.button("Continue", top.accept, "primary")
    line = QHBoxLayout()
    line.addStretch(1)
    line.addWidget(qt.button(_CANCEL, top.reject, "quiet"))
    line.addWidget(ok)
    layout.addLayout(line)

    def chosen() -> list[list[str]]:
        return [[c.items[i] for i in b.chosen()] for c, b in zip(lists, boxes)]

    def update():
        ok.setEnabled(not any(c.needed and c.items and not picked for c, picked in zip(lists, chosen())))

    for box in boxes:
        box.itemSelectionChanged.connect(update)
    update()
    top.resize(max(420, 320 * len(lists)), 480)
    return (chosen(), checked.isChecked(), typed.text()) if top.exec() == QDialog.DialogCode.Accepted else None


class MetafileTab(QWidget):
    """List of the metafiles of the user's projects and the form beside it, in the window ``win``."""

    def __init__(self, win: CalliopyWindow):
        super().__init__()
        self.win, self.site = win, win.session.site
        self.found = MetafileList()
        self.user = ""  # user whose metafiles are in the list
        self.loaded: tuple[str, Any] | None = None  # name and proj_meta of the last one
        self._begun = ""  # description that a new entry began with
        self.ask: Callable[..., Any] = ask_choices
        gap = SIZE["gap"]
        left = Panel("Metafiles")
        self.list = qt.TextList()
        self.list.changed.connect(self.on_select)
        self.load_button = qt.button("Load", self.on_load)
        self.browse_button = qt.button("Cell browser", self.on_browse)
        self.new_button = qt.button("New metafile", self.on_new)
        left.body.addWidget(self.list, 1)
        left.body.addLayout(qt.row(self.load_button, self.browse_button))
        left.body.addLayout(qt.row(self.new_button))

        form = Panel("Description")
        self.boxes = {"projectid": qt.Choice(), **{key: qt.Choice(free=True) for key in _TITLES}}
        grid = QGridLayout()
        grid.setSpacing(gap)
        for i, (key, text) in enumerate({"projectid": "Project", **_TITLES}.items()):
            grid.addLayout(qt.field(text, self.boxes[key]), *divmod(i, 3))
        for column in range(3):
            grid.setColumnStretch(column, 1)
        form.body.addLayout(grid)
        self.description = qt.text_area(wrap=False)  # the lines of a summary are long
        form.body.addWidget(qt.label("Description"))
        form.body.addWidget(self.description, 1)
        self.save_button = qt.button("Save", self.on_save, "primary")
        form.body.addLayout(qt.row(self.save_button))
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, gap, 0, 0)
        layout.setSpacing(gap)
        layout.addWidget(left, 2)
        layout.addWidget(form, 3)

    # ------------------------------------------------------------------ list
    def show_user(self) -> None:
        """Read the metafiles when the tab is in front and shows those of another user."""
        s = self.win.session
        if self.win.busy or self.win.tabs.currentWidget() is not self:
            return
        if s.user not in (self.user, SELECT_USER):
            self.reload()
        self.update_state()

    def reload(self, select: str = "") -> None:
        """Read the metafiles of the user again and show ``select``, or else the first that is not described."""
        session, user = self.win.session, self.win.session.user
        if user == SELECT_USER:
            return
        self.user = user  # also after an error: not again by itself
        self.found = self.win._guard(lambda: list_metafiles(session, user), "Metafiles") or MetafileList()
        files = self.found.files
        self.list.fill([f.name for f in files], [_STATES[f.state] for f in files])
        for key, box in self.boxes.items():
            box.set_items(self.found.projects if key == "projectid" else self.found.menus.get(key, []))
        count = sum(f.state == NOT_DESCRIBED for f in files)
        if count:
            log.info("Metafiles of %s that are not described: %d", user, count)
        first = [i for i, f in enumerate(files) if f.name == select] or [i for i, f in enumerate(files) if f.state == NOT_DESCRIBED]
        self.list.choose([first[0] if first else 0])
        self.on_select()

    @property
    def selected(self) -> Metafile | None:
        chosen = self.list.chosen()
        return self.found.files[chosen[0]] if chosen else None

    def on_select(self) -> None:
        """MATLAB ``MetafilesListBoxValueChanged``; for a new entry also ``MetaDocButtonPushed``."""
        file = self.selected
        for key, box in self.boxes.items():
            box.set_text(file.values[key] if file else "")
        new = file is not None and file.state == NOT_DESCRIBED
        self._begun = first_description(self.site, file.name) if new else ""
        self._write(self._begun if new else file.values["description"] if file else "")
        self.update_state()

    def _write(self, text: str) -> None:
        self.description.setPlainText(text.replace("\r\n", "\n"))

    def _text(self) -> str:
        return self.description.toPlainText().strip()

    # ------------------------------------------------------------------ save
    def update_state(self) -> None:
        """Enable what can be used now."""
        win, file = self.win, self.selected
        usable = not win.busy and not win.explog_problem and win.session.user != SELECT_USER
        ok = usable and file is not None and bool(self.site.save_function("describe_metafile"))
        for widget in (*self.boxes.values(), self.description, self.save_button):
            widget.setEnabled(ok)
        for button in (self.load_button, self.browse_button):
            button.setEnabled(usable and file is not None and file.state != NO_FILE)
        project = win.session.project
        has_project = bool(project) and project != "none"
        self.new_button.setEnabled(usable and has_project)
        self.new_button.setText(f"New metafile of {project}" if has_project else "New metafile")

    def on_save(self) -> None:
        """MATLAB ``MetaSaveButtonPushed``."""
        file, text = self.selected, self._text()
        if file is None:
            return
        title = "Describe metafile"
        if not text or file.state == NOT_DESCRIBED and text == self._begun.strip():
            self.win.dialogs.msgbox(title, "Please describe the experiment first", "warn")
            return
        form = {"metadataname": file.name, "description": text, **{k: box.text().strip() for k, box in self.boxes.items()}}
        # after an error the form keeps what was typed
        self.win.check_and_save(title, "describe_metafile", form, lambda: self.reload(file.name), self.update_state)

    # ------------------------------------------------------------------ load
    def on_load(self) -> None:
        """MATLAB ``LoadMetaButtonPushed``."""
        self._load(lambda proj_meta: None)

    def on_browse(self) -> None:
        """MATLAB ``CellBrowserMetaButtonPushed``."""
        file = self.selected
        if file and self.loaded and self.loaded[0] == file.name:
            self._browse(self.loaded[1])
        else:
            self._load(self._browse)

    def _browse(self, proj_meta) -> None:
        from ..viewers import run_cell_browser

        window = run_cell_browser(proj_meta, block=False, parent=None,
                                  dialogs=self.win.dialogs if self.win._fake_dialogs() else None)
        self.win.figures.append(window)

    def _load(self, then: Callable[[Any], None]) -> None:
        file = self.selected
        if file is None:
            return
        self.loaded = None  # two of them may not fit into the memory

        def done(proj_meta):
            self.win.status.setText("")
            self.loaded = file.name, proj_meta
            log.info("Loaded metafile: %s", file.name)
            if self.selected is file and file.state == NOT_DESCRIBED and self._text() == self._begun.strip():
                self.on_select()  # now with the summary
            then(proj_meta)

        self.win.run_job(f"Load {file.name}", lambda: read_metafile(self.site, file.name), done)

    # ------------------------------------------------------------------ new
    def on_new(self) -> None:
        """MATLAB ``NewMetafileButtonPushed``: its questions, then the metafile."""
        project, title = self.win.session.project, "New metafile"

        def ask_codes(new: NewMetafile):
            self.win.status.setText("")
            if not new.codes:
                self.win.dialogs.msgbox(title, f"No experiment of {project} has an analysis code. Set one in the Data tab first.", "warn")
                return
            items = {f"{code:g}   ({len(ids)} experiment{'s' * (len(ids) != 1)})": code for code, ids in new.codes.items()}
            answer = self.ask(self.win, title, f"Which experiments of {project}?", [Choice("Analysis codes", list(items))])
            if answer:
                codes = [items[i] for i in answer[0][0]]
                self.win.run_job("Look at the raw files", lambda: (new.read(codes), new)[1], ask_files, note=False)

        def ask_channel(name, known):
            i = self.win.dialogs.listdlg(title, f'Channel "{name}" is not in all experiments. Which one is it?', [_NEW_CHANNEL, *known])
            if i is None:
                raise _Stopped
            return i - 1 if i else None

        def ask_files(new: NewMetafile):
            self.win.status.setText("")
            if self.win.in_jobs(title, new.exp_ids):
                return
            try:
                new.align(ask_channel)
            except _Stopped:
                return
            files, channels = new.suggested()
            text = "What should be in the metafile? The images themselves (.bin, .wid) are usually left out."
            if new.not_read:
                text += f"\n\nLeft out, because nothing from them goes into a metafile yet: {', '.join(new.not_read)}"
            lists = [Choice("Types of files", new.file_types, files)]
            if new.channels:
                lists.append(Choice("Aux channels", new.channels, channels, needed=False))
            answer = self.ask(self.win, title, text, lists, "Without images: keep only every 10th sample of the aux channels",
                              f"Name: {new.filename()}, with this addition:")
            if not answer:
                return
            (files, *rest), downsample, addition = answer
            name = new.filename(addition)
            path = metafile_dir(self.site) / name
            if path.exists():
                try:
                    check_write(path)
                except ProtectedError as err:
                    self.win.dialogs.msgbox(title, f"{name} exists already and cannot be replaced: {err}", "warn")
                    return
                if self.win.dialogs.questdlg(title, f"{name} exists already.", [_REPLACE, _CANCEL], _CANCEL) != _REPLACE:
                    return
            self.loaded = None
            self.win.run_job(f"Make {name}", lambda: new.generate(files, rest[0] if rest else [], downsample),
                             lambda proj_meta: save(new, name, proj_meta))

        def save(new, name, proj_meta):
            def saved(_):
                self.win.status.setText("")
                self.loaded = name, proj_meta
                log.info("Saved metafile: %s", name)
                self.reload(name)
                missing = without_video(proj_meta)
                if missing:
                    text = f"{name} has no values from these camera files. They are missing, cannot be read, or there are no image frames:"
                    self.win.dialogs.msgbox(title, "\n".join([text, *missing]), "warn")

            def failed(err):  # making it took long: do not lose it
                text = f"{name} was not saved: {err}"
                if self.win.dialogs.questdlg(title, text, [_AGAIN, _CANCEL], _CANCEL) == _AGAIN:
                    save(new, name, proj_meta)
                else:
                    self.win.status.setText("")
                    log.warning(text)

            self.win.run_job(f"Save {name}", lambda: new.save(name, proj_meta), saved, failed)

        self.win.run_job(f"Read the experiments of {project}", lambda: NewMetafile(self.site, project), ask_codes, note=False)


class _Stopped(Exception):
    """A question was closed without an answer."""
