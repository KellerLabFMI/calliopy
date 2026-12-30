"""For the tests of the windows: Qt without a screen, a fake for the dialogs, and what a window shows."""

from __future__ import annotations

import os
import tempfile

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6", exc_type=ImportError)

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QLabel, QPushButton

from calliopy import _qt as qt

QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, tempfile.mkdtemp())  # not those of the person


class FakeDialogs:
    """Records every dialog; ``q`` answers questdlg and confirm, ``s`` askstring (keyed by title)."""

    def __init__(self, q=None, s=None):
        self.q, self.s, self.calls = dict(q or {}), dict(s or {}), []

    def questdlg(self, title, message, buttons, default=None):
        self.calls.append(("questdlg", title, tuple(buttons), default))
        return self.q.get(title, default)

    def confirm(self, title, parts, yes="Save", notes=()):
        self.calls.append(("confirm", title, parts, yes, tuple(notes)))
        return self.q.get(title) == yes

    def askstring(self, title, prompt, initial=""):
        self.calls.append(("askstring", title))
        return self.s.get(title)

    def errordlg(self, title, message):
        self.calls.append(("errordlg", title, message))

    def msgbox(self, title, message, icon="info"):
        self.calls.append(("msgbox", title, message, icon))

    def kinds(self, kind):
        return [c for c in self.calls if c[0] == kind]


def process():
    """Let Qt do what is waiting."""
    qt.application().processEvents()


def errors(win) -> list[str]:
    """The errors in the red strip, which stay until they are acknowledged."""
    assert win.problems.isHidden() == (not win.problems._messages)
    return win.problems._messages


def info_text(win) -> str:
    return win.info.toPlainText()


def texts(widget) -> list[str]:
    """Texts of the labels and buttons in ``widget``."""
    return [w.text() for kind in (QLabel, QPushButton) for w in widget.findChildren(kind)]
