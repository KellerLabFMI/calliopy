"""The window behind "Report a problem": the person reads and changes the text, then GitHub opens with it."""

from __future__ import annotations

import tkinter as tk
import webbrowser
from tkinter import ttk

from . import _report as report
from . import _theme as theme

HINT = ("Everybody can read the issues of calliopy. Folders, computers, people, mice and experiments were taken out: "
        "please look whether anything private is left.")
HINT_LAB = "This goes to the lab's own list, which only the lab can read. Folders, people and mice were taken out here too."
NOT_SENT = "Nothing is sent before you press Create on GitHub. You need a GitHub account for that."


class ReportWindow:
    """``win`` is the :class:`~calliopy.kalliope.KalliopeWindow` that the report is about."""

    def __init__(self, win):
        self.win = win
        self.names = win.private_names()
        self.lab = win.session.site.issues
        self.top = tk.Toplevel(win.top)
        self.top.title("kalliope: report a problem")
        self.top.transient(win.top)  # stays above it
        self.top.configure(bg=win.palette.bg)
        self.top.geometry("760x620")
        self.top.minsize(560, 420)
        self.top.columnconfigure(0, weight=1)
        self.top.rowconfigure(5, weight=1)
        pad = {"padx": theme.PAD, "sticky": "ew"}

        self.kind = tk.StringVar(value="problem")
        self.for_lab = tk.BooleanVar(value=bool(self.lab) and win.last_problem is not None
                                     and report.of_the_lab(win.last_problem.error))
        choices = ttk.Frame(self.top, style="K.TFrame")
        choices.grid(row=0, column=0, pady=(theme.PAD, 0), **pad)
        self.kind_box = win._combo(choices, tk.StringVar(value="A problem"), 22, values=["A problem", "A request"])
        self.kind_box.current(0)
        self.kind_box.bind("<<ComboboxSelected>>", lambda e: self.on_kind())
        self.kind_box.pack(side="left")
        if self.lab:
            self.lab_box = ttk.Checkbutton(choices, text="Concerns the lab's settings, not calliopy", variable=self.for_lab,
                                           command=self.show_hint, style="K.Header.TCheckbutton")
            self.lab_box.pack(side="left", padx=(14, 0))
        self.hint = ttk.Label(self.top, style="K.Status.TLabel", wraplength=720, justify="left")
        self.hint.grid(row=1, column=0, pady=(8, 0), **pad)
        ttk.Label(self.top, text="TITLE", style="K.Field.TLabel").grid(row=2, column=0, pady=(8, 0), **pad)
        self.title = tk.StringVar()
        ttk.Entry(self.top, textvariable=self.title, style="K.TEntry").grid(row=3, column=0, **pad)
        ttk.Label(self.top, text="TEXT", style="K.Field.TLabel").grid(row=4, column=0, pady=(8, 0), **pad)
        self.text = tk.Text(self.top, wrap="word", undo=True)
        theme.style_text(self.text, win.fonts, win.palette)
        self.text.grid(row=5, column=0, padx=theme.PAD, sticky="nsew")
        self.status = tk.StringVar(value=NOT_SENT)
        ttk.Label(self.top, textvariable=self.status, style="K.Status.TLabel", wraplength=720, justify="left").grid(
            row=6, column=0, pady=(8, 0), **pad)
        buttons = ttk.Frame(self.top, style="K.TFrame")
        buttons.grid(row=7, column=0, pady=theme.PAD, **pad)
        ttk.Button(buttons, text="Copy", command=self.on_copy, style="K.TButton").pack(side="left")
        ttk.Button(buttons, text="Open on GitHub", command=self.on_open, style="K.Primary.TButton").pack(side="right")
        ttk.Button(buttons, text="Close", command=self.close, style="K.TButton").pack(side="right", padx=(0, 8))
        self.top.protocol("WM_DELETE_WINDOW", self.close)
        self.show_hint()
        self.fill()

    # ------------------------------------------------------------------ text
    def fill(self) -> None:
        """The text to begin with, for the kind of report that is chosen."""
        if self.kind.get() == "request":
            title, text = report.request()
        else:
            title, text = report.report(self.win.last_problem, self.win.steps, self.names)
        self.set(title, text)

    def set(self, title: str, text: str) -> None:
        self.title.set(title)
        self.text.delete("1.0", "end")
        self.text.insert("1.0", text)
        for asked in (report.ASKED, report.WISHED):  # what only the person knows is written first
            if at := self.text.search(asked, "1.0", "end"):
                self.text.tag_add("sel", at, f"{at}+{len(asked)}c")
                self.text.mark_set("insert", at)
        self.text.focus_set()

    def content(self) -> tuple[str, str]:
        return self.title.get(), self.text.get("1.0", "end-1c")

    def on_kind(self) -> None:
        kind = "request" if self.kind_box.current() == 1 else "problem"
        if kind != self.kind.get():
            self.kind.set(kind)
            self.fill()

    def show_hint(self) -> None:
        self.hint.configure(text=HINT_LAB if self.for_lab.get() else HINT)

    def ready(self) -> bool:
        """Look through what was written as well. False, with a line that says why, when the person has to look again."""
        title, text = self.content()
        safe = report.clean(title, self.names), report.cleaned(text, self.names)
        if safe != (title, text):
            self.set(*safe)
            self.status.set("Something private was taken out of what you wrote (see the words in < >). Please look, then press again.")
        elif not title.strip():
            self.status.set("Please say in the title in a few words what it is about.")
        else:
            return True
        return False

    # ------------------------------------------------------------------ buttons
    def on_copy(self) -> None:
        if self.ready():
            self.top.clipboard_clear()
            self.top.clipboard_append("\n\n".join(self.content()))
            self.status.set("Copied, to send it from another computer.")

    def on_open(self) -> None:
        if not self.ready():
            return
        title, text = self.content()
        if over := report.too_long(title, text):
            self.status.set(f"Too long for GitHub: please take out about {over} characters.")
            return
        issues = self.lab if self.for_lab.get() else report.ISSUES
        if webbrowser.open(report.link(title, text, issues)):
            self.status.set("GitHub opens in the browser. Sign in if it asks, then press Create there: only that sends it.")
        else:
            self.status.set("No browser could be opened. Press Copy, and send the text from another computer.")

    def close(self) -> None:
        if self.kind_box in self.win._combos:
            self.win._combos.remove(self.kind_box)
        self.win.report_window = None
        self.top.destroy()
