"""The page "Merged datasets" of the calliopy window: describe, load, browse and make metafiles.

Port of the "Meta files" tab of calliope ``kalliope.mlapp`` (``updateMetaFilesList``, ``updateMetaFileInfo``,
``LoadMetaButtonPushed``, ``CellBrowserMetaButtonPushed``, ``NewMetafileButtonPushed``, ``MetaDocButtonPushed``,
``MetaSaveButtonPushed``). What saves in the ExpLog is the function ``describe_metafile`` of ``Site.saves``, with
the form ``metadataname``, ``projectid``, ``description``, ``recordinglocation``, ``stimulationlocation``,
``paradigm``, ``marker``. It makes a new entry or changes the one there is.

Differences from MATLAB
-----------------------
- The text of a new entry is there as soon as the metafile is selected (MATLAB has the button "Doc." for it).
- "Cell browser" shows the selected metafile and loads it if needed; MATLAB shows the one in the workspace.
- A new metafile is called a merged dataset, and is made for the project of the Data tab. People choose exp group
  codes and then single experiments (MATLAB takes a filtered ExpLog for that), and have to say what the file is for.
- Its name is ``<project>_M<number>.h5`` with the next number of the project, so no file is ever replaced. The
  function ``create_merged_dataset`` of ``Site.saves`` gives the number and saves the description.
- It gets the fields of the experiments (Project tab) in place of the columns of the MetaInfo Excel table, and the
  question for the files says which are not filled in.
- A metafile can be deleted with a reason (``delete_metafile`` of ``Site.saves``). Its entry in the ExpLog stays, and deleted ones
  can be shown. One that a posting or a paper uses is locked.
- The list says when experiments got one of the codes of a merged dataset after it was made.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from .. import _qt as qt
from ..labstyle import SIZE, Panel
from ._code_dialogs import ask_experiments
from ._metafiles import (
    DELETED,
    DELETED_BUT_THERE,
    DESCRIBED,
    NO_FILE,
    NOT_DESCRIBED,
    PLACES,
    Metafile,
    MetafileList,
    NewMetafile,
    check_deletion,
    count_new,
    delete_metafile,
    first_description,
    list_metafiles,
    projects_to_read,
    read_metafile,
    without_video,
)
from ._session import SELECT_USER

if TYPE_CHECKING:
    from ._window import CalliopyWindow

__all__ = ["Choice", "MetafileTab", "ask_choices", "ask_reason"]

log = logging.getLogger(__name__)

_STATES = {DESCRIBED: ("", ""), NOT_DESCRIBED: ("not described", "warning"), NO_FILE: ("no file", "idle"),
           DELETED: ("deleted", "idle"), DELETED_BUT_THERE: ("deleted, file still there", "warning")}
_TITLES = dict(zip(PLACES, ("Recording location", "Stimulation location", "Paradigm", "Marker")))
_CANCEL, _AGAIN, _NEW_CHANNEL = "Cancel", "Try again", "A new channel"


class Choice:
    """A list in :func:`ask_choices`: ``title``, ``items``, the ``chosen`` items to begin with, ``needed``: at least one."""

    def __init__(self, title: str, items: Sequence[str], chosen: Sequence[str] = (), needed: bool = True):
        self.title, self.items, self.chosen, self.needed = title, list(items), list(chosen), needed


def ask_choices(win: CalliopyWindow, title: str, text: str, lists: Sequence[Choice], check: str = "",
                entry: str = "") -> tuple[list[list[str]], bool, str] | None:
    """Ask with one window: lists with several choices, a check box and a line of text, which cannot stay empty.

    None if it was closed.
    """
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
        ok.setEnabled(not any(c.needed and c.items and not picked for c, picked in zip(lists, chosen()))
                      and (not entry or bool(typed.text().strip())))

    typed.textChanged.connect(update)

    for box in boxes:
        box.itemSelectionChanged.connect(update)
    update()
    top.resize(max(420, 320 * len(lists)), 480)
    return (chosen(), checked.isChecked(), typed.text()) if top.exec() == QDialog.DialogCode.Accepted else None


def ask_reason(win: CalliopyWindow, file: Metafile, others: Sequence[str]) -> dict[str, str] | None:
    """Show what is about to be deleted and ask why: the form ``reason``, ``supersededby``. None if it was closed.

    ``others``: the metafiles that can take its place.
    """
    top = QDialog(win)
    top.setWindowTitle("Delete merged dataset")
    layout = QVBoxLayout(top)
    layout.setSpacing(SIZE["gap"])
    purpose = file.values["description"].strip().split("\n", 1)[0]
    layout.addWidget(qt.label(file.text if file.contents or not purpose else f"{file.name} - {purpose}", "", wrap=True))
    layout.addWidget(qt.label("The file will be deleted. Its entry in the ExpLog, its number, and the reason will stay.", wrap=True))
    group = QButtonGroup(top)
    unused, superseded, other = (QRadioButton(t) for t in ("No longer needed", "Superseded by", "Another reason"))
    successor, words = qt.Choice(), qt.Line()
    successor.set_items(["", *others])
    superseded.setEnabled(bool(others))
    for button in (unused, superseded, other):
        group.addButton(button)
    grid = QGridLayout()
    grid.setSpacing(SIZE["gap"])
    grid.setColumnStretch(1, 1)
    grid.addWidget(unused, 0, 0)
    for i, (button, box) in enumerate(((superseded, successor), (other, words)), 1):
        grid.addWidget(button, i, 0)
        grid.addWidget(box, i, 1)
    layout.addLayout(grid)
    cancel, go = qt.button(_CANCEL, top.reject, "quiet"), qt.button("Delete", top.accept, "danger")
    line = QHBoxLayout()
    line.addStretch(1)
    line.addWidget(cancel)
    line.addWidget(go)
    layout.addLayout(line)
    go.setAutoDefault(False)
    cancel.setDefault(True)

    def answer() -> dict[str, str]:
        if superseded.isChecked():
            name = successor.text().strip()
            return {"reason": f"superseded by {name}" if name else "", "supersededby": name}
        return {"reason": "no longer needed" if unused.isChecked() else words.text().strip() if other.isChecked() else "", "supersededby": ""}

    def update(*_):
        successor.setEnabled(superseded.isChecked())
        words.setEnabled(other.isChecked())
        go.setEnabled(bool(answer()["reason"]))

    group.buttonToggled.connect(update)
    successor.currentTextChanged.connect(update)
    words.textChanged.connect(update)
    update()
    top.resize(560, 260)
    return answer() if top.exec() == QDialog.DialogCode.Accepted else None


class MetafileTab(QWidget):
    """List of the metafiles of the user's projects and the form beside it, in the window ``win``."""

    def __init__(self, win: CalliopyWindow):
        super().__init__()
        self.win, self.site = win, win.session.site
        self.found = MetafileList()
        self._listed: list[Metafile] = []  # those in the list
        self.user = ""  # user whose metafiles are in the list
        self.loaded: tuple[str, Any] | None = None  # name and proj_meta of the last one
        self._begun = ""  # description that a new entry began with
        self.ask: Callable[..., Any] = ask_choices
        self.ask_experiments: Callable[..., Any] = ask_experiments
        self.ask_reason: Callable[..., Any] = ask_reason
        self._locked: frozenset[str] | None = None  # names in lower case; None: not read yet
        gap = SIZE["gap"]
        left = Panel("Merged datasets and metafiles")
        self.list = qt.TextList()
        self.list.changed.connect(self.on_select)
        self.load_button = qt.button("Load", self.on_load)
        self.browse_button = qt.button("Cell browser", self.on_browse)
        self.new_button = qt.button("New merged dataset", self.on_new)
        self.delete_button = qt.button("Delete", self.on_delete, "danger")
        self.show_deleted = QCheckBox("Show deleted")
        self.show_deleted.toggled.connect(self.on_show_deleted)
        left.body.addWidget(self.list, 1)
        left.body.addWidget(self.show_deleted)
        left.body.addLayout(qt.row(self.load_button, self.browse_button))
        left.body.addLayout(qt.row(self.new_button, self.delete_button))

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
        self.history = qt.label("", wrap=True)
        form.body.addWidget(self.history)
        form.body.addWidget(qt.label("Description"))
        form.body.addWidget(self.description, 1)
        self.save_button = qt.button("Save", self.on_save, "primary")
        form.body.addLayout(qt.row(self.save_button))
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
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
        self._lock()
        count_new(self.site, files)
        self._fill()
        for key, box in self.boxes.items():
            box.set_items(self.found.projects if key == "projectid" else self.found.menus.get(key, []))
        count = sum(f.state == NOT_DESCRIBED for f in files)
        if count:
            log.info("Metafiles of %s that are not described: %d", user, count)
        shown = self.shown
        first = [i for i, f in enumerate(shown) if f.name == select] or [i for i, f in enumerate(shown) if f.state == NOT_DESCRIBED]
        self.list.choose([first[0] if first else 0])
        self.on_select()
        self._look_for_new()

    @property
    def shown(self) -> list[Metafile]:
        """The metafiles in the list: without deleted ones unless they were asked for."""
        return [f for f in self.found.files if f.state != DELETED or self.show_deleted.isChecked()]

    def on_show_deleted(self) -> None:
        file = self.selected
        self._fill()
        self.list.choose([self.shown.index(file)] if file in self.shown else [])
        self.on_select()

    def _lock(self) -> None:
        for f in self.found.files:
            f.locked = f.name.lower() in (self._locked or ())

    def _fill(self) -> None:
        def state(f: Metafile) -> tuple[str, str]:
            if f.locked and f.state == DESCRIBED and not f.new:
                return "locked", "text_secondary"
            return (f"{f.new} new experiment{'s' * (f.new != 1)}", "text_secondary") if f.new and f.state == DESCRIBED else _STATES[f.state]

        files = self._listed = self.shown
        self.list.fill([f.text for f in files], [state(f) for f in files])

    def _look_for_new(self) -> None:
        """Read which metafiles are locked, and the projects that are not known yet, to say which merged datasets have new
        experiments with their codes."""
        found, projects = self.found, projects_to_read(self.site, self.found.files)
        locked = self.site.save_function("locked_metafiles") if self._locked is None else None
        if not projects and not locked:
            return

        def read():
            names: frozenset[str] = frozenset()
            if locked:
                try:
                    names = frozenset(n.lower() for n in locked())
                except Exception as err:  # noqa: BLE001 - only the word in the list is missing: deleting checks it again
                    log.warning("It is not known which metafiles are locked: %s", err)
            return names, {p: self.site.fetch_project(p, False) for p in projects}

        def done(answer):
            self.win.status.setText("")
            names, tables = answer
            if locked:
                self._locked = names
                self._lock()
            for project, table in tables.items():
                self.site.keep_project(project, False, table)
            if self.found is found:
                count_new(self.site, found.files)
                chosen = self.list.chosen()
                self._fill()
                self.list.choose(chosen)
                self._say_history()

        self.win.run_job("Look for new experiments", read, done, note=False)

    @property
    def selected(self) -> Metafile | None:
        chosen = self.list.chosen()
        return self._listed[chosen[0]] if chosen else None

    def on_select(self) -> None:
        """MATLAB ``MetafilesListBoxValueChanged``; for a new entry also ``MetaDocButtonPushed``."""
        file = self.selected
        for key, box in self.boxes.items():
            box.set_text(file.values[key] if file else "")
        new = file is not None and file.state == NOT_DESCRIBED
        self._say_history()
        self._begun = first_description(self.site, file.name) if new else ""
        self._write(self._begun if new else file.values["description"] if file else "")
        self.update_state()

    def _say_history(self) -> None:
        text = self.selected.history if self.selected else ""
        self.history.setText(text)
        self.history.setVisible(bool(text))

    def _write(self, text: str) -> None:
        self.description.setPlainText(text.replace("\r\n", "\n"))

    def _text(self) -> str:
        return self.description.toPlainText().strip()

    # ------------------------------------------------------------------ save
    def update_state(self) -> None:
        """Enable what can be used now."""
        win, file = self.win, self.selected
        usable = not win.busy and not win.explog_problem and win.session.user != SELECT_USER
        gone = file is not None and file.state in (DELETED, DELETED_BUT_THERE)
        ok = usable and file is not None and not gone and bool(self.site.save_function("describe_metafile"))
        for widget in (*self.boxes.values(), self.description, self.save_button):
            widget.setEnabled(ok)
        for button in (self.load_button, self.browse_button):
            button.setEnabled(usable and file is not None and not gone and file.state != NO_FILE)
        self.delete_button.setEnabled(usable and file is not None and file.state in (DESCRIBED, DELETED_BUT_THERE) and not file.locked
                                      and bool(self.site.save_function("delete_metafile")))
        project = win.session.project
        has_project = bool(project) and project != "none"
        self.new_button.setEnabled(usable and has_project)
        self.new_button.setText(f"New merged dataset of {project}" if has_project else "New merged dataset")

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

    # ------------------------------------------------------------------ delete
    def on_delete(self) -> None:
        """Check whether the metafile may be deleted, ask why, mark it in the ExpLog, and delete the file."""
        file, title = self.selected, "Delete merged dataset"
        if file is None:
            return

        def refused(report):
            self.win._error(title, RuntimeError("; ".join(report.errors) or "No reason was given."))

        def checked(answer):
            self.win.status.setText("")
            now, report = answer
            if report.errors:
                refused(report)
                return
            why: dict[str, str] | None = {}
            if file.state == DESCRIBED:
                others = [f.name for f in self.found.files if f.state == DESCRIBED and f is not file
                          and f.values["projectid"] == file.values["projectid"]]
                why = self.ask_reason(self.win, file, others)
                if not why:
                    return
            if self.loaded and self.loaded[0] == file.name:
                self.loaded = None
            details = [why["reason"]] if why else []
            self.win.run_job(f"Delete {file.name}", lambda: delete_metafile(self.site, file, now, why), deleted, lost, details=details)

        def deleted(report):
            self.win.status.setText("")
            self.reload(file.name)
            if report.errors or not report.saved:
                refused(report)
            else:
                log.info("Deleted merged dataset: %s", file.name)

        def lost(err):  # it may be marked already: show what is there now
            self.win.status.setText("")
            self.reload(file.name)
            self.win._error(title, err)

        self.win.run_job(f"{title}: check", lambda: check_deletion(self.site, file), checked, note=False)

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
        """MATLAB ``NewMetafileButtonPushed``: its questions, then the merged dataset."""
        project, title = self.win.session.project, "New merged dataset"

        def ask_codes(new: NewMetafile):
            self.win.status.setText("")
            if not new.codes:
                self.win.dialogs.msgbox(title, f"No experiment of {project} has an exp group code. Set one in the Data tab first.", "warn")
                return
            items = {}
            for code, ids in new.codes.items():
                about = " ".join(new.descriptions.get(f"{code:g}", "").split())
                items[f"{new.code_name(code)}   ({len(ids)} experiment{'s' * (len(ids) != 1)})" + (f"   {about}" if about else "")] = code
            answer = self.ask(self.win, title, f"Which experiments of {project}?", [Choice("Exp group codes", list(items))])
            if not answer:
                return
            codes, chosen = [items[i] for i in answer[0][0]], None
            while True:
                chosen = self.ask_experiments(self.win, title, "Which of these experiments should be in the merged dataset? "
                                              "All are selected, take out what does not belong.", new.experiments(codes), chosen)
                if not chosen:
                    return
                without = new.codes_without(codes, chosen)
                if not without:
                    break
                text = f"None of the chosen experiments has the code {' or '.join(without)}. Choose one, or start again without this code."
                self.win.dialogs.msgbox(title, text, "warn")
            self.win.run_job("Look at the raw files", lambda: (new.read(codes, chosen), new)[1], ask_files, note=False)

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
            text = "What should be in the merged dataset? The images themselves (.bin, .wid) are usually left out."
            if new.not_read:
                text += f"\n\nLeft out, because nothing from them goes into a merged dataset yet: {', '.join(new.not_read)}"
            if empty := new.not_filled_in():
                text += "\n\nThese fields are not filled in for all experiments and stay empty there. The Project tab has them:\n"
                text += "\n".join(empty)
            lists = [Choice("Types of files", new.file_types, files)]
            if new.channels:
                lists.append(Choice("Aux channels", new.channels, channels, needed=False))
            answer = self.ask(self.win, title, text, lists, "Without images: keep only every 10th sample of the aux channels",
                              "What is this file for?")
            if not answer or not answer[2].strip():
                return
            (files, *rest), downsample, purpose = answer

            def make():
                report = new.register(purpose)  # a check, so that a long calculation does not end with a refusal
                if report.errors:
                    raise RuntimeError("; ".join(report.errors))
                return new.generate(files, rest[0] if rest else [], downsample)

            self.loaded = None
            self.win.run_job(f"Make a merged dataset of {project}", make, lambda proj_meta: save(new, purpose, proj_meta))

        def save(new, purpose, proj_meta):
            def work():
                if not new.name:  # kept when only the file could not be written
                    report = new.register(purpose, proj_meta)
                    if report.errors or not report.saved:
                        raise RuntimeError("; ".join(report.errors) or "it got no name")
                    for line in report.warnings:
                        log.warning(line)
                new.save(proj_meta)

            def saved(_):
                self.win.status.setText("")
                self.loaded = new.name, proj_meta
                log.info("Saved merged dataset: %s", new.name)
                self.reload(new.name)
                if new.no_notes:
                    text = f"{new.name} has no lab notes, because they could not be read: {new.no_notes}"
                    self.win.dialogs.msgbox(title, text, "warn")
                missing = without_video(proj_meta)
                if missing:
                    text = f"{new.name} has no values from these camera files. They are missing, cannot be read, or there are no image frames:"
                    self.win.dialogs.msgbox(title, "\n".join([text, *missing]), "warn")

            def failed(err):  # making it took long: do not lose it
                text = f"The merged dataset was not saved{f' as {new.name}' if new.name else ''}: {err}"
                if self.win.dialogs.questdlg(title, text, [_AGAIN, _CANCEL], _CANCEL) == _AGAIN:
                    save(new, purpose, proj_meta)
                else:
                    self.win.status.setText("")
                    log.warning(text)

            self.win.run_job(f"Save the merged dataset of {project}", work, saved, failed)

        self.win.run_job(f"Read the experiments of {project}", lambda: NewMetafile(self.site, project), ask_codes, note=False)


class _Stopped(Exception):
    """A question was closed without an answer."""
