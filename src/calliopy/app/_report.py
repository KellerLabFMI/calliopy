"""The text of a report about a problem in calliopy, for a list of issues on GitHub.

The issues of calliopy are public. So a report has only what is chosen here: the error, where in
the program it happened, which buttons were pressed before, and the versions. :func:`clean` takes
out what could be private (folders, servers, people, mice, experiments), also from what the person
writes. The log is not added, because it is full of such names. Nothing is sent from here:
:func:`link` is the page of GitHub with the text filled in, and the person sends it there.
"""

from __future__ import annotations

import getpass
import importlib.metadata
import platform
import re
import socket
import sys
import traceback
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING
from urllib.parse import quote

if TYPE_CHECKING:
    from ._crash import Crash

ISSUES = "https://github.com/KellerLabFMI/calliopy/issues"
ASKED = "(What did you do just before? Does it happen again?)"
WISHED = "(What should calliopy do, and what do you need it for?)"
LONGEST = 7000
"""Characters of the link, which GitHub and its sign-in page still take."""
FRAMES = 15
LAB = "a part of the lab"
"""Stands for code that is not public."""

_SEP = r"(?:\\{1,2}|/)"
_REST = r"[^\"'`<>|*?\n,;()\[\]]*"  # a folder can have spaces: rather too much is taken out than too little
_RULES = [(re.compile(rule), put) for rule, put in (
    (r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", "<address>"),
    (r"(?i)\b(?:https?|ftp|file)://(?!github\.com/KellerLabFMI/calliopy\b)[^\s\"'<>)]+", "<link>"),
    (rf"(?<![A-Za-z])[A-Za-z]:{_SEP}{_REST}", "<path>"),
    (rf"(?<![\w\\:/<])(?:\\{{2,4}}|//)[\w.$-]+{_SEP}{_REST}", "<path>"),
    (rf"(?<![\w.<>/])~?/[\w.-]+/{_REST}", "<path>"),
    (r"(?<![\d.])\d{1,3}(?:\.\d{1,3}){3}(?![\d.])", "<address>"),
    (r"(?<![A-Za-z0-9])[A-Za-z]{1,4}_\d{6}(?:_h?\d+)?(?![0-9])", "<mouse>"),
    (r"(?<![\w.-])\d{5,}(?![\w.])", "<number>"),  # ExpIDs, StackIDs, days
)]
_VERSIONS = re.compile(r"(?m)(^- calliopy \S+\n- Python \S+, \w+ \S+$)")
_ORDINARY = {"user", "admin", "root", "localhost", "none", "test", "data", "error", "file", "calliopy", "kalliope",
             "--select--", "mouse", "path", "link", "number", "address", "name"}
_PUBLIC = ("numpy", "scipy", "matplotlib", "h5py", "tifffile", "openpyxl", "PIL")


def clean(text: str, names: Iterable[str] = ()) -> str:
    """``text`` without paths, addresses, mice and long numbers, and without the whole words ``names``."""
    for rule, put in _RULES:
        text = rule.sub(put, text)
    words = {str(n).strip() for n in names}
    words = sorted((w for w in words if len(w) > 2 and w.lower() not in _ORDINARY), key=len, reverse=True)
    if words:
        found = "|".join(re.escape(w) for w in words)
        text = re.sub(rf"(?i)(?<![A-Za-z0-9<])(?:{found})(?![A-Za-z0-9>])", "<name>", text)
    return text


def names_here() -> set[str]:
    """This computer and the account that uses it."""
    found = {socket.gethostname(), socket.gethostname().partition(".")[0]}
    try:
        found.add(getpass.getuser())
    except (OSError, KeyError, ImportError):
        pass
    return found


def place(filename: str) -> str:
    """File of calliopy or of a public package, without the folders of this computer; empty for all others."""
    path = filename.replace("\\", "/")
    if "/site-packages/" in path:
        path = path.rpartition("/site-packages/")[2]
        return path if path.split("/")[0] in ("calliopy", *_PUBLIC) else ""
    if "/src/calliopy/" in path:
        return "calliopy/" + path.rpartition("/src/calliopy/")[2]
    base = sys.base_prefix.replace("\\", "/")
    return "python/" + path.rpartition("/")[2] if path.lower().startswith(base.lower() + "/") else ""


def where(err: BaseException) -> list[str]:
    """Where ``err`` happened, outermost first. What is not public is only counted as "a part of the lab"."""
    lines = []
    for frame in traceback.extract_tb(err.__traceback__):
        file = place(frame.filename)
        line = f"{file}, line {frame.lineno}, in {frame.name}" if file else LAB
        if not lines or line != lines[-1]:
            lines.append(line)
    return lines if len(lines) <= FRAMES else [*lines[:3], "...", *lines[3 - FRAMES:]]


def of_the_lab(err: BaseException | None) -> bool:
    """The error came from a part of the installation that is not in calliopy."""
    places = [p for p in where(err) if not p.startswith("python/")] if err is not None else []
    return bool(places) and places[-1] == LAB


@dataclass(frozen=True)
class Problem:
    """An error that calliopy has shown: what was running, and the exception."""

    label: str
    error: BaseException

    @property
    def places(self) -> list[str]:
        return where(self.error)

    @property
    def of_the_lab(self) -> bool:
        return of_the_lab(self.error)

    def __str__(self) -> str:
        return f"{self.label} failed: {type(self.error).__name__}: {self.error}"


def versions() -> str:
    try:
        version = importlib.metadata.version("calliopy")
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
    return f"- calliopy {version}\n- Python {platform.python_version()}, {platform.system()} {platform.release()}"


def _block(text: str) -> str:
    return "```text\n" + text.replace("```", "'''") + "\n```"


def report(problem: Problem | Crash | None, steps: Iterable[str] = (), names: Iterable[str] = ()) -> tuple[str, str]:
    """Title and text for the last error, or for a problem without one. A crash has steps and versions of its own."""
    names, version = set(names), versions()
    parts = ["**What happened**", ASKED]
    title = ""
    if problem is not None:
        title = " ".join(clean(str(problem), names).split())
        title = title if len(title) <= 100 else title[:99].rstrip() + "…"
        said = clean(str(problem), names)
        if not isinstance(problem, Problem):
            steps, version = problem.steps, problem.versions or version
            if problem.doing:
                said += "\nRunning: " + clean(", ".join(problem.doing), names)
        parts += ["**What calliopy says**", _block(said if len(said) <= 1500 else said[:1500] + "…")]
        if places := problem.places:
            parts += ["**Where**", _block(clean("\n".join(places), names))]
    if steps := list(steps):
        parts += ["**The last steps**", _block(clean("\n".join(steps), names))]
    return title, "\n\n".join([*parts, version])  # a version has numbers that clean() would take out


def request() -> tuple[str, str]:
    """Title and text to begin a request with."""
    return "", f"**What is missing**\n\n{WISHED}\n\n{versions()}"


def cleaned(text: str, names: Iterable[str] = ()) -> str:
    """:func:`clean` for a whole report: the lines of :func:`versions` stay as they are, also those of an earlier version."""
    parts = _VERSIONS.split(text)  # every second one is what was found
    return "".join(part if i % 2 else clean(part, names) for i, part in enumerate(parts))


def link(title: str, text: str, issues: str = ISSUES) -> str:
    """The page of GitHub for a new issue, with the text filled in."""
    return f"{issues.rstrip('/')}/new?title={quote(title, safe='')}&body={quote(text, safe='')}"


def too_long(title: str, text: str) -> int:
    """Roughly how many characters have to go before GitHub takes the link; 0 for none."""
    over = len(quote(link(title, text), safe="")) - LONGEST
    return max(1, over * len(text) // (LONGEST + over)) if over > 0 else 0
