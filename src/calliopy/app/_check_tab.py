"""The page To check of the calliopy window: experiments whose automatic steps wait for a person. New in Python.

:func:`calliopy.app.run_chain` does the steps, usually on another computer, and leaves a note where it needs somebody.
The page is there if it has run for the adata folder. It shows the experiments of the selected user, or of everybody if none
is selected, and is read again while it is shown.
"""

from __future__ import annotations

import datetime
import logging
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from .. import _qt as qt
from ..labstyle import SIZE, Panel
from . import _chain
from ._session import SELECT_USER

if TYPE_CHECKING:
    from ._window import CalliopyWindow

__all__ = ["CheckTab"]

log = logging.getLogger(__name__)

_WORDS = {"registration": ("registration", "warning"), "cells": ("ROIs", "text_secondary"),
          "result": ("check failed", "error"), "problem": ("stopped", "error")}
_OPEN = {"registration": "Check registration", "cells": "Select ROIs", "result": "Inspect the check", "problem": "Show in the Data tab"}
_EVERY_MS = 60_000
STATUS = "set_raw_data_status"


def _since(text: str) -> str:
    try:
        return f"{datetime.datetime.fromisoformat(text):%d %b %H:%M}"
    except ValueError:
        return ""


class CheckTab(QWidget):
    """The list, and beside it why the selected experiment waits and what can be done, in the window ``win``."""

    _read = Signal(object)

    def __init__(self, win: CalliopyWindow):
        super().__init__()
        self.win, self.site = win, win.session.site
        self.entries: list[_chain.ToCheck] = []
        self.checks: dict[int, int] = {}
        self._user, self._reading, self._ran = None, False, {}
        left = Panel("Waiting for you")
        self.list = qt.TextList()
        self.list.changed.connect(self._show)
        left.body.addWidget(self.list, 1)
        self.count = qt.label("")
        left.body.addWidget(self.count)
        self.ran = qt.label("")
        left.body.addWidget(self.ran)

        right = Panel("What to do")
        right.setFixedWidth(380)
        self.title = qt.label("", "", wrap=True)
        self.text = qt.label("", "", wrap=True)
        self.open_button = qt.button("", self.on_open, "primary")
        self.good_button = qt.button("The registration is good", self.on_good)
        self.good_button.setToolTip("Go on with the registration that is saved, although the program has doubts")
        self.again_button = qt.button("Try again", self.on_again)
        for part in (self.title, self.text, self.open_button, self.good_button, self.again_button):
            right.body.addWidget(part)
        right.body.addStretch(1)

        saved = Panel("Checks not saved in ExpLog")
        saved.setFixedWidth(380)
        self.checks_text = qt.label("", "", wrap=True)
        self.save_button = qt.button("Save in ExpLog", self.on_save)
        saved.body.addWidget(self.checks_text)
        saved.body.addWidget(self.save_button)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(SIZE["gap"])
        layout.addWidget(left, 1)
        column = QVBoxLayout()
        column.setSpacing(SIZE["gap"])
        column.addWidget(right, 1)
        column.addWidget(saved)
        layout.addLayout(column)
        self._read.connect(self._show_read)
        self._timer = QTimer(self)
        self._timer.setInterval(_EVERY_MS)
        self._timer.timeout.connect(lambda: self.isVisible() and self.reload())
        self._timer.start()
        self._show()

    # ------------------------------------------------------------------ reading
    def user(self) -> str:
        """The selected user, empty if there is none."""
        user = self.win.session.user
        return "" if user == SELECT_USER else user

    def show_user(self) -> None:
        """The page was opened, or another user was selected."""
        if self.user() != self._user or self.win.tabs.currentWidget() is self:
            self.reload()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.reload()

    def reload(self, before: Callable[[], Any] | None = None) -> None:
        """Read the notes in a thread, after ``before``."""
        if self._reading and before is None:
            return
        self._reading, self._user = True, self.user()
        site, user = self.site, self._user

        def work():
            try:
                if before is not None:
                    before()
                for e in _chain.to_check(site, user):  # what was done in the window since
                    _chain.look_again(site, e.exp_id)
                got = user, _chain.to_check(site, user), _chain.unsaved_checks(site, user), _chain.last_rounds(site)
            except Exception as err:  # noqa: BLE001 - shown in the window
                got = err
            self._read.emit(got)

        if self.win.threaded:
            threading.Thread(target=work, name="calliopy-to-check", daemon=True).start()
        else:
            work()

    def _show_read(self, got) -> None:
        self._reading = False
        if isinstance(got, Exception):
            self.win._error("To check", got)
            return
        user, entries, checks, self._ran = got
        if user != self.user():  # another one was selected meanwhile
            self.reload()
            return
        chosen = self.chosen()
        self.entries, self.checks = entries, checks
        tell = user and entries and self.win.tabs.currentWidget() is not self
        self.win.notify("to check", f"{len(entries)} of your experiments wait for you." if tell else "",
                        "Show", lambda: self.win.tabs.setCurrentWidget(self))
        self.list.fill([f"{e.mouse}   Exp {e.exp_id}   {e.project}" for e in entries],
                       [(f"{_WORDS[e.step][0]}  {_since(e.since)}", _WORDS[e.step][1]) for e in entries])
        ids = [e.exp_id for e in entries]
        self.list.choose([ids.index(chosen.exp_id)] if chosen and chosen.exp_id in ids else [0] if ids else [])
        self._show()

    # ------------------------------------------------------------------ what is shown
    def chosen(self) -> _chain.ToCheck | None:
        rows = self.list.chosen()
        return self.entries[rows[0]] if rows and rows[0] < len(self.entries) else None

    def _show(self) -> None:
        entry, n = self.chosen(), len(self.entries)
        whose = f" of {self._user}" if self._user else ""
        self.count.setText(f"{n} experiment{'s' * (n != 1)}{whose}" if n else f"No experiment{whose} waits.")
        self.ran.setText(f"The automatic steps last ran on {_since(next(iter(self._ran.values())))}." if self._ran else "")
        self.ran.setToolTip("\n".join(f"{name}: {_since(when)}" for name, when in self._ran.items()))
        self.title.setText(f"Exp {entry.exp_id}, {entry.mouse}" if entry else "")
        self.text.setText(entry.text if entry else "Select an experiment." if n else "")
        self.open_button.setVisible(entry is not None)
        self.good_button.setVisible(entry is not None and entry.step == "registration")
        self.again_button.setVisible(entry is not None and entry.step == "problem")
        if entry:
            self.open_button.setText(_OPEN[entry.step])
            can = entry.step != "result" or self.site.save_function(STATUS) is not None
            self.open_button.setEnabled(can)
            self.open_button.setToolTip("" if can else f"This installation supplies no function {STATUS}")
        passed, failed = sum(self.checks.values()), len(self.checks) - sum(self.checks.values())
        self.checks_text.setText(f"{passed} passed, {failed} failed." if self.checks else "All are saved.")
        self.save_button.setEnabled(bool(self.checks) and self.site.save_function(STATUS) is not None)

    # ------------------------------------------------------------------ buttons
    def on_open(self) -> None:
        """The window in which the selected experiment can be dealt with."""
        e = self.chosen()
        if e is None:
            return
        if e.step == "registration":
            self.win.open_registration([e.exp_id])
        elif e.step == "result":
            self.win.inspect(e.exp_id)
        else:
            self.win.go_to(e.user, e.project, e.mouse, e.exp_id, self.win.on_roi_data if e.step == "cells" else None)

    def on_good(self) -> None:
        e = self.chosen()
        if e is None or self.win.in_jobs("Registration", [e.exp_id]):
            return
        self.win.note_action("Registration confirmed", [e.exp_id], state="saved")

        self.reload(lambda: _chain.confirm_registration(self.site, e.exp_id))

    def on_again(self) -> None:
        e = self.chosen()
        if e is not None:
            self.reload(lambda: _chain.try_again(self.site, e.exp_id))

    def on_save(self) -> None:
        """Save the results of the checks as raw data status in ExpLog."""
        status = dict(self.checks)

        def done():
            self.reload(lambda: _chain.note_saved(self.site, status))
            self.win.reload_experiments()

        self.win.check_and_save("Save checks", STATUS, {"status": status}, done, self.reload)
