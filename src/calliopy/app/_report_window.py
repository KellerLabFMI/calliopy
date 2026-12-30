"""The window behind "Report a problem": the person reads and changes the text, then GitHub opens with it."""

from __future__ import annotations

import webbrowser

from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import QCheckBox, QVBoxLayout

from .. import _qt as qt
from ..labstyle import SIZE
from . import _report as report

HINT = ("Everybody can read the issues of calliopy. Folders, computers, people, mice and experiments were taken out: "
        "please look whether anything private is left.")
HINT_LAB = "This goes to the lab's own list, which only the lab can read. Folders, people and mice were taken out here too."
NOT_SENT = "Nothing is sent before you press Create on GitHub. You need a GitHub account for that."


class ReportWindow(qt.Window):
    """``win`` is the :class:`~calliopy.app.CalliopyWindow` that the report is about."""

    def __init__(self, win):
        super().__init__("Report a problem - calliopy", win)
        self.win = win
        self.names = win.private_names()
        self.lab = win.session.site.issues
        self.kind = "problem"
        self.kind_box = qt.Choice(["A problem", "A request"])
        self.kind_box.picked.connect(lambda _: self.on_kind())
        self.lab_box = QCheckBox("Concerns the lab's settings, not calliopy")
        self.lab_box.setChecked(bool(self.lab) and win.last_problem is not None and report.of_the_lab(win.last_problem.error))
        self.lab_box.toggled.connect(lambda _: self.show_hint())
        self.hint = qt.label(wrap=True)
        self.title, self.text = qt.Line(), qt.text_area()
        self.status = qt.label(NOT_SENT, wrap=True)

        layout = QVBoxLayout(self)
        layout.setSpacing(SIZE["gap"])
        layout.setContentsMargins(*[SIZE["padding"]] * 4)
        layout.addLayout(qt.row(self.kind_box, self.lab_box))
        self.lab_box.setVisible(bool(self.lab))
        layout.addWidget(self.hint)
        layout.addLayout(qt.field("Title", self.title))
        layout.addWidget(qt.label("Text"))
        layout.addWidget(self.text, 1)
        layout.addWidget(self.status)
        line = qt.row(qt.button("Copy", self.on_copy))
        line.addWidget(qt.button("Close", self.close, "quiet"))
        line.addWidget(qt.button("Open on GitHub", self.on_open, "primary"))
        layout.addLayout(line)
        self.resize(760, 620)
        self.show_hint()
        self.fill()

    # ------------------------------------------------------------------ text
    def fill(self) -> None:
        """The text to begin with, for the kind of report that is chosen."""
        if self.kind == "request":
            title, text = report.request()
        else:
            title, text = report.report(self.win.last_problem, self.win.steps, self.names)
        self.set(title, text)

    def set(self, title: str, text: str) -> None:
        self.title.set_text(title)
        self.text.setPlainText(text)
        for asked in (report.ASKED, report.WISHED):  # what only the person knows is written first
            if (at := text.find(asked)) >= 0:
                cursor = self.text.textCursor()
                cursor.setPosition(at)
                cursor.setPosition(at + len(asked), QTextCursor.MoveMode.KeepAnchor)
                self.text.setTextCursor(cursor)
        self.text.setFocus()

    def content(self) -> tuple[str, str]:
        return self.title.text(), self.text.toPlainText()

    def on_kind(self) -> None:
        kind = "request" if self.kind_box.currentIndex() == 1 else "problem"
        if kind != self.kind:
            self.kind = kind
            self.fill()

    def show_hint(self) -> None:
        self.hint.setText(HINT_LAB if self.lab_box.isChecked() else HINT)

    def ready(self) -> bool:
        """Look through what was written as well. False, with a line that says why, when the person has to look again."""
        title, text = self.content()
        safe = report.clean(title, self.names), report.cleaned(text, self.names)
        if safe != (title, text):
            self.set(*safe)
            self.status.setText("Something private was taken out of what you wrote (see the words in < >). Please look, then press again.")
        elif not title.strip():
            self.status.setText("Please say in the title in a few words what it is about.")
        else:
            return True
        return False

    # ------------------------------------------------------------------ buttons
    def on_copy(self) -> None:
        if self.ready():
            qt.application().clipboard().setText("\n\n".join(self.content()))
            self.status.setText("Copied, to send it from another computer.")

    def on_open(self) -> None:
        if not self.ready():
            return
        title, text = self.content()
        if over := report.too_long(title, text):
            self.status.setText(f"Too long for GitHub: please take out about {over} characters.")
            return
        issues = self.lab if self.lab_box.isChecked() else report.ISSUES
        if webbrowser.open(report.link(title, text, issues)):
            self.status.setText("GitHub opens in the browser. Sign in if it asks, then press Create there: only that sends it.")
        else:
            self.status.setText("No browser could be opened. Press Copy, and send the text from another computer.")

    def closeEvent(self, event) -> None:
        self.win.report_window = None
        super().closeEvent(event)
