"""The page "Merged datasets" of the calliopy window: describe, make and delete the metafiles of a project.

Port of the "Meta files" tab of calliope ``kalliope.mlapp`` (``updateMetaFilesList``, ``updateMetaFileInfo``,
``NewMetafileButtonPushed``, ``MetaDocButtonPushed``, ``MetaSaveButtonPushed``). What saves in the ExpLog is the
function ``describe_metafile`` of ``Site.saves``, with the form ``metadataname``, ``projectid``, ``description``, ``recordinglocation``, ``stimulationlocation``,
``paradigm``, ``marker``. It makes a new entry or changes the one there is.

Differences from MATLAB
-----------------------
- The text of a new entry is there as soon as the metafile is selected (MATLAB has the button "Doc." for it).
- The list shows the metafiles of one project, which is chosen above it; MATLAB lists those of all projects of the user.
- In place of "Load" and "Cell browser" there is "Cell responses" (:mod:`calliopy.responses`), which reads the file itself.
- A new metafile is called a merged dataset, and is made for the chosen project. People choose exp group
  codes and then single experiments (MATLAB takes a filtered ExpLog for that), and can say what the file is for.
- calliopy writes what is in it (:mod:`calliopy.app._describe`). People can change only the sentence above it.
- Its name is ``<project>_M<number>.h5`` with the next number of the project, so no file is ever replaced. The
  function ``create_merged_dataset`` of ``Site.saves`` gives the number and saves the description.
- It gets the fields of the experiments (Project tab) in place of the columns of the MetaInfo Excel table, and the
  question for the files says which are not filled in.
- A metafile can be deleted with a reason (``delete_metafile`` of ``Site.saves``). Its entry in the ExpLog stays, and deleted ones
  can be shown. One that a posting or a paper uses is locked.
- What goes into a file is ticked. What it needs, and what cannot or should not go in (images, shutter and frame signals, channels
  without a processing step), is gray and says why. Experiments that miss a step, such as the registration, are named before the
  file is made. Keeping every 10th sample is offered only without imaging data.
- The list says when experiments got one of the codes of a merged dataset after it was made.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtWidgets import (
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
from .._progress import part as part_of_all
from .._progress import report as report_share
from ..io._guard import changing
from ..labstyle import SIZE, Panel, set_kind
from ..responses import launch_responses
from ._code_dialogs import ask_experiments
from ._describe import split_description
from ._jobs import LAST_STOP, MERGED, RUNNING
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
    metafile_dir,
    projects_to_read,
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
_PURPOSE = "Purpose of this merged data file:"
_WHY = "A short description of why you want to create this file - should help you in 3 years understand why you created it"
_DOWNSAMPLE = "Keep only every 10th sample of the aux channels"
_CANCEL, _AGAIN, _NEW_CHANNEL = "Cancel", "Try again", "A new channel"


class Choice:
    """A list in :func:`ask_choices`: ``title``, ``items``, the ``chosen`` items to begin with, ``needed``: at least one,
    ``fixed``: the reason for each item that stays as it is, chosen or not."""

    def __init__(self, title: str, items: Sequence[str], chosen: Sequence[str] = (), needed: bool = True,
                 fixed: Mapping[str, str] | None = None):
        self.title, self.items, self.chosen, self.needed = title, list(items), list(chosen), needed
        self.fixed = dict(fixed or {})


def ask_choices(win: CalliopyWindow, title: str, text: str, lists: Sequence[Choice], check: str = "",
                entry: str = "") -> tuple[list[list[str]], bool, str] | None:
    """Ask with one window: lists of items to tick, a check box and a line of text, which can stay empty.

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
        box = qt.TickList()
        box.fill(choice.items, {i: choice.fixed[item] for i, item in enumerate(choice.items) if item in choice.fixed})
        box.choose([i for i, item in enumerate(choice.items) if item in choice.chosen])
        columns.addLayout(qt.field(choice.title, box))
        boxes.append(box)
    layout.addLayout(columns, 1)
    checked, typed = QCheckBox(check), qt.Line()
    if check:
        layout.addWidget(checked)
    if entry:
        typed.setPlaceholderText(_WHY)
        layout.addLayout(qt.field(entry, typed))
        typed.ensurePolished()  # with its font, so that the whole text fits
        typed.setMinimumWidth(typed.fontMetrics().horizontalAdvance(_WHY) + 4 * SIZE["gap"])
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
        box.changed.connect(update)
    update()
    top.resize(max(520, 460 * len(lists)), 520)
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
    """A project of the user, the list of its metafiles and the form beside it, in the window ``win``."""

    def __init__(self, win: CalliopyWindow):
        super().__init__()
        self.win, self.site = win, win.session.site
        self.found = MetafileList()
        self._listed: list[Metafile] = []  # those in the list
        self.user = ""  # user whose metafiles are in the list
        self._data_project = ""  # project of the Data tab when it was last taken over
        self._begun = ""  # description that a new entry began with
        self._written = ""  # the part of the description that calliopy wrote
        self._read: tuple[str, ...] = ()  # the form before anything was typed
        self.ask: Callable[..., Any] = ask_choices
        self.ask_experiments: Callable[..., Any] = ask_experiments
        self.ask_reason: Callable[..., Any] = ask_reason
        self._locked: frozenset[str] | None = None  # names in lower case; None: not read yet
        gap = SIZE["gap"]
        self.project_box = qt.Choice()
        self.project_box.picked.connect(lambda _: self.on_project())
        left = Panel("Merged datasets and metafiles")
        self.list = qt.TextList(columns=("Name", "Code", "Mice", "Exp.", "Purpose", "Status"))
        self.list.changed.connect(self.on_select)
        self.new_button = qt.button("New merged dataset", self.on_new)
        self.delete_button = qt.button("Delete", self.on_delete, "danger")
        self.responses_button = qt.button("Cell responses", self.on_responses)
        self.show_deleted = QCheckBox("Show deleted")
        self.show_deleted.toggled.connect(self.on_show_deleted)
        left.body.addWidget(self.list, 1)
        left.body.addWidget(self.show_deleted)
        left.body.addLayout(qt.row(self.new_button, self.responses_button, self.delete_button))
        self.making = qt.label("", wrap=True)
        self.making.setVisible(False)
        left.body.addWidget(self.making)

        form = Panel("Description")
        self.boxes = {"projectid": qt.Choice(), **{key: qt.Choice(free=True) for key in _TITLES}}
        grid = QGridLayout()
        grid.setSpacing(gap)
        for i, (key, text) in enumerate({"projectid": "Project", **_TITLES}.items()):
            grid.addLayout(qt.field(text, self.boxes[key]), *divmod(i, 3))
        for column in range(3):
            grid.setColumnStretch(column, 1)
        self.by_hand = QWidget()  # only for files that people describe themselves
        grid.setContentsMargins(0, 0, 0, 0)
        self.by_hand.setLayout(grid)
        self.by_itself = QWidget()  # only for merged datasets, whose description calliopy has written
        self.purpose = qt.Line()
        line = qt.field(_PURPOSE, self.purpose)
        line.setContentsMargins(0, 0, 0, 0)
        self.by_itself.setLayout(line)
        self.description = qt.text_area(wrap=False)  # the lines of a summary are long
        set_kind(self.description, "log")  # its columns need letters of the same width
        self.history = qt.label("", wrap=True)
        self.heading = qt.label()
        for widget in (self.history, self.by_hand, self.by_itself, self.heading):
            form.body.addWidget(widget)
        form.body.addWidget(self.description, 1)
        self.save_button = qt.button("Save", self.on_save, "primary")
        form.body.addLayout(qt.row(self.save_button))
        top, below = QHBoxLayout(), QHBoxLayout()
        top.addLayout(qt.field("Project", self.project_box), 2)
        top.addStretch(3)
        below.addWidget(left, 1)
        below.addWidget(form, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addLayout(below, 1)
        for part in (top, below, layout):
            part.setSpacing(gap)

    # ------------------------------------------------------------------ list
    def show_user(self) -> None:
        """Read the metafiles when the tab is in front and shows those of another user, and follow the project of the Data tab."""
        s = self.win.session
        if self.win.busy or self.win.tabs.currentWidget() is not self:
            return
        if s.user not in (self.user, SELECT_USER):
            self.reload()
        elif s.project != self._data_project and s.project in self.project_box.items():
            self._data_project = s.project
            if s.project != self.project:
                self.project_box.set_text(s.project)
                self.on_project()
        self.update_state()

    @property
    def project(self) -> str:
        """The chosen project."""
        return self.project_box.text()

    def on_project(self) -> None:
        """Show the metafiles of the chosen project."""
        self._show()
        self._look_for_new()

    def reload(self, select: str = "") -> None:
        """Read the metafiles of the user again and show ``select`` and its project, or else the first that is not described.

        For another user the project is the one of the Data tab.
        """
        session, user = self.win.session, self.win.session.user
        if user == SELECT_USER:
            return
        wanted = self.project if user == self.user else session.project
        self.user, self._data_project = user, session.project  # also after an error: not again by itself
        self.found = self.win._guard(lambda: list_metafiles(session, user), "Metafiles") or MetafileList()
        files = self.found.files
        self._lock()
        count_new(self.site, files)
        projects = self.found.projects
        wanted = next((f.values["projectid"] for f in files if f.name == select), wanted)
        self.project_box.set_items(projects)
        if projects:
            self.project_box.set_text(wanted if wanted in projects else projects[0])
        for key, box in self.boxes.items():
            box.set_items(projects if key == "projectid" else self.found.menus.get(key, []))
        missing = [f.values["projectid"] for f in files if f.state == NOT_DESCRIBED]
        if missing:
            counts = ", ".join(f"{p}: {missing.count(p)}" for p in sorted(set(missing)))
            log.info("Metafiles of %s that are not described: %d (%s)", user, len(missing), counts)
        self._show(select)
        self._look_for_new()

    def _show(self, select: str = "") -> None:
        """Fill the list and choose ``select``, or else the first that is not described."""
        self._fill()
        shown = self.shown
        first = [i for i, f in enumerate(shown) if f.name == select] or [i for i, f in enumerate(shown) if f.state == NOT_DESCRIBED]
        self.list.choose([first[0] if first else 0] if shown else [])
        self.on_select()

    @property
    def shown(self) -> list[Metafile]:
        """The metafiles in the list: those of the project, without deleted ones unless they were asked for."""
        return [f for f in self.found.files if f.values["projectid"] == self.project
                and (f.state != DELETED or self.show_deleted.isChecked())]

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
            if f.state != DESCRIBED:
                return _STATES[f.state]
            return ", ".join(["locked"] * f.locked + [f"{f.new} new experiment{'s' * (f.new != 1)}"] * bool(f.new)), "text_secondary"

        files = self._listed = self.shown
        self.list.fill([f.cells for f in files], [state(f) for f in files])

    def _look_for_new(self) -> None:
        """Read which metafiles are locked, and the project if it is not known yet, to say which merged datasets have new
        experiments with their codes."""
        found, projects = self.found, projects_to_read(self.site, self.shown)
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
        text = self._begun if new else file.values["description"] if file else ""
        purpose, self._written = split_description(text) if not new else ("", "")
        self.by_hand.setVisible(not self._written)
        self.by_itself.setVisible(bool(self._written))
        self.heading.setText("What is in it (written by calliopy)" if self._written else "Description")
        self.purpose.set_text(purpose if self._written else "")
        self.description.setReadOnly(bool(self._written))
        self._write(self._written or text)
        self._read = self._form()
        self.update_state()

    def _say_history(self) -> None:
        text = self.selected.history if self.selected else ""
        self.history.setText(text)
        self.history.setVisible(bool(text))

    def _write(self, text: str) -> None:
        self.description.setPlainText(text.replace("\r\n", "\n"))

    def _text(self) -> str:
        """The whole description."""
        if self._written:
            return "\n\n".join(filter(None, [" ".join(self.purpose.text().split()), self._written]))
        return self.description.toPlainText().strip()

    # ------------------------------------------------------------------ save
    def update_state(self) -> None:
        """Enable what can be used now."""
        win, file = self.win, self.selected
        usable = not win.busy and not win.explog_problem and win.session.user != SELECT_USER
        gone = file is not None and file.state in (DELETED, DELETED_BUT_THERE)
        ok = usable and file is not None and not gone and bool(self.site.save_function("describe_metafile"))
        for widget in (*self.boxes.values(), self.purpose, self.save_button):
            widget.setEnabled(ok)
        self.description.setEnabled(ok or bool(self._written))  # what calliopy wrote can always be read and copied
        self.project_box.setEnabled(usable and bool(self.found.projects))
        self.delete_button.setEnabled(usable and file is not None and file.state in (DESCRIBED, DELETED_BUT_THERE) and not file.locked
                                      and bool(self.site.save_function("delete_metafile")))
        self.responses_button.setEnabled(file is not None and file.state in (DESCRIBED, NOT_DESCRIBED))
        self.new_button.setEnabled(usable and bool(self.project))

    # ------------------------------------------------------------------ cells
    def on_responses(self) -> None:
        """Show what the cells of the selected file respond to, in a program of its own."""
        file = self.selected
        if file is None:
            return
        win = self.win
        viewer = win._guard(lambda: launch_responses(metafile_dir(self.site) / file.name), "Cell responses")
        if viewer:
            win.viewers = [v for v in win.viewers if v.poll() is None] + [viewer]
            log.info("Cell responses: %s", file.name)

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

    # ------------------------------------------------------------------ new
    def on_new(self) -> None:
        """MATLAB ``NewMetafileButtonPushed``: its questions, then the merged dataset."""
        project, title = self.project, "New merged dataset"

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
            ask_which(new, [items[i] for i in answer[0][0]], None)

        def ask_which(new: NewMetafile, codes: list[float], chosen: Sequence[int] | None):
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
            self.win.run_job("Look at the raw files", lambda: (new.read(codes, chosen), new)[1], lambda _: check(new, codes), note=False)

        def check(new: NewMetafile, codes: list[float]):
            self.win.status.setText("")
            if self.win.in_jobs(title, new.exp_ids, besides=MERGED):  # those only read the adata
                return
            if new.blocked:
                text = "These experiments cannot be in the merged dataset as they are now:\n\n" + "\n".join(new.blocked_text())
                self.win.dialogs.msgbox(title, text + "\n\nThey are not ticked in the list that follows. Go on without them, or cancel and "
                                        "do the missing steps first.", "warn")
                ask_which(new, codes, [e for e in new.exp_ids if e not in new.blocked])
            else:
                ask_files(new)

        def ask_channel(name, known):
            i = self.win.dialogs.listdlg(title, f'Channel "{name}" is not in all experiments. Which one is it?', [_NEW_CHANNEL, *known])
            if i is None:
                raise _Stopped
            return i - 1 if i else None

        def ask_files(new: NewMetafile):
            try:
                new.align(ask_channel)
            except _Stopped:
                return
            (files, fixed_files), (channels, fixed_channels) = new.type_choices(), new.channel_choices()
            text = "What should be in the merged dataset? What is gray cannot be changed."
            if not new.has_images:
                text += "\n\nNone of the experiments has imaging data, so this will be a dataset of behavior only."
            if new.incomplete:
                text += "\n\nThese experiments have no activity in it:\n" + "\n".join(new.incomplete_text())
            if empty := new.not_filled_in():
                text += "\n\nThese fields are not filled in for all experiments and stay empty there. The Project tab has them:\n"
                text += "\n".join(empty)
            lists = [Choice("Types of files", new.file_types, files, needed=False, fixed=fixed_files)]
            if new.channels:
                lists.append(Choice("Aux channels", new.channels, channels, needed=False, fixed=fixed_channels))
            answer = self.ask(self.win, title, text, lists, "" if new.has_images else _DOWNSAMPLE, _PURPOSE)
            if not answer:
                return
            (files, *rest), downsample, purpose = answer

            def check():  # before the long calculation, so that it does not end with a refusal
                report = new.register(purpose)
                if report.errors:
                    raise RuntimeError("; ".join(report.errors))

            def add(_):
                self.win.status.setText("")
                networks = Path(qt.settings("users").fileName()).with_name("spike_networks")
                self._add(new, purpose, lambda: new.generate(files, rest[0] if rest else [], downsample, spike_networks_dir=networks))

            self.win.run_job(f"{title}: check", check, add, note=False)

        self.win.run_job(f"Read the experiments of {project}", lambda: NewMetafile(self.site, project), ask_codes, note=False)

    def _add(self, new: NewMetafile, purpose: str, generate: Callable[[], Any], proj_meta: Any = None) -> None:
        """Make and save a merged dataset in the list of jobs. ``proj_meta``: it was made already, and only has to be saved."""
        title, user, made = "New merged dataset", self.user, [] if proj_meta is None else [proj_meta]

        def make():
            if not made:
                with part_of_all(0, LAST_STOP):
                    made.append(generate())
            report_share(LAST_STOP)  # the last place where it can be stopped
            with changing():  # a name in the ExpLog without its file would be left if calliopy closed in between
                if not new.name:  # kept when only the file could not be written
                    report = new.register(purpose, made[0])
                    if report.errors or not report.saved:
                        raise RuntimeError("; ".join(report.errors) or "it got no name")
                    for line in report.warnings:
                        log.warning(line)
                new.save(made[0], purpose)

        def done(error: Exception | None):
            if error is not None:
                if made and not self.win.stopped:  # making it took long: do not lose it
                    text = f"The merged dataset was not saved{f' as {new.name}' if new.name else ''}: {error}"
                    if self.win.dialogs.questdlg(title, text, [_AGAIN, _CANCEL], _CANCEL) == _AGAIN:
                        self._add(new, purpose, generate, made[0])
                    else:
                        log.warning(text)
                return
            log.info("Saved merged dataset: %s", new.name)
            if self.user == user:
                self._show_made(new)
            if new.no_notes:
                text = f"{new.name} has no lab notes, because they could not be read: {new.no_notes}"
                self.win.dialogs.msgbox(title, text, "warn")
            if missing := without_video(made[0]):
                text = f"{new.name} has no values from these camera files. They are missing, cannot be read, or there are no image frames:"
                self.win.dialogs.msgbox(title, "\n".join([text, *missing]), "warn")

        self.win.add_merging("Merged dataset", new.project, new.exp_ids, make, done, measured=proj_meta is None)

    def _form(self) -> tuple[str, ...]:
        """What is typed on the page."""
        return (self.purpose.text(), self.description.toPlainText(), *(box.text() for box in self.boxes.values()))

    def _show_made(self, new: NewMetafile) -> None:
        """Select a new merged dataset, unless the page shows another project or something is typed that is not saved."""
        file, typed = self.selected, self._form()
        if typed == self._read and new.project == self.project:
            self.reload(new.name)
            return
        changed = typed != self._read
        self.reload(file.name if file else "")
        if changed and file and self.selected and self.selected.name == file.name:
            purpose, description, *values = typed
            self.purpose.set_text(purpose)
            if description != self.description.toPlainText():
                self._write(description)
            for box, value in zip(self.boxes.values(), values, strict=True):
                box.set_text(value)

    def jobs_changed(self) -> None:
        """Say that merged datasets are being made: the list of jobs is in the Data tab."""
        jobs = [j for j in self.win.jobs.active() if j.kind == MERGED]
        text = ""
        if jobs:
            share = jobs[0].share
            text = "Waits for the jobs before it" if jobs[0].state != RUNNING else "Is being made" + ("" if share is None else f", {int(100 * share)} %")
            more = f" {len(jobs) - 1} more wait{'s' * (len(jobs) == 2)}." if len(jobs) > 1 else ""
            text = f"New merged dataset of {jobs[0].whose}: {text[0].lower()}{text[1:]}.{more} See the jobs in the Data tab."
        self.making.setText(text)
        self.making.setVisible(bool(text))


class _Stopped(Exception):
    """A question was closed without an answer."""
