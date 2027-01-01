"""What belongs to each person who uses calliopy: their settings, and the log of what they did.

  <folder>/<user>/settings.json                       see :meth:`UserFiles.remember`
  <folder>/<user>/logs/<day>_<computer>_<process>.jsonl   one entry in each line

The folder is there twice: on this computer, and on the file server (``Site.user_dir``) for all computers.
Everything is written on this computer first. A thread copies it to the server, so nothing waits for the
server, and what could not be copied follows later, also after a new start. (pyRIS does the same.)

Log files only grow. Each process has its own, so that two computers never write into the same file.
Settings: the ones that were saved last count. Nothing here uses Qt.
"""

from __future__ import annotations

import contextlib
import datetime
import json
import logging
import os
import queue
import re
import socket
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .. import __version__

__all__ = ["ACTION", "LINE", "UserFiles", "add_left", "folder_name", "line_of"]

log = logging.getLogger(__name__)

LINE, ACTION = "line", "action"
"""Kinds of entries: a line of the Log panel, and something that the person did."""
AGAIN_S = 30.0  # until a server that did not answer is tried again
KEEP_DAYS = 30  # log files on this computer that are on the server too
LEFT_S = 600.0  # a log file that did not grow for so long is not that of an open calliopy
MOST = 500
"""Lines of earlier entries that are shown."""


def folder_name(user: str) -> str:
    """Name of a user as the name of a folder."""
    name = re.sub(r"[^\w.@-]+", "_", user.strip()).strip(". ")[:60]
    if not name:
        raise ValueError(f"no name for a folder: {user!r}")
    return name


def _now() -> datetime.datetime:
    return datetime.datetime.now()


def line_of(entry: dict[str, Any], here: str = "") -> str:
    """An entry as a line of the Log panel, with the computer if it is not this one (``here``)."""
    when = datetime.datetime.fromisoformat(entry["time"])
    text = str(entry.get("text", ""))
    if entry.get("kind") == ACTION:
        parts = [text]
        if ids := entry.get("exp_ids"):
            shown = ", ".join(str(e) for e in ids[:5])
            parts.append(f"exp {shown}" + (f" and {len(ids) - 5} more" if len(ids) > 5 else ""))
        text = ", ".join(parts) + (f": {entry['state']}" if entry.get("state") else "")
        if entry.get("error"):
            text += f" ({entry['error']})"
        if entry.get("seconds", 0) >= 60:
            text += f", {entry['seconds'] / 60:.0f} min"
    computer = entry.get("computer", "")
    return f"{when:%H:%M %d.%m.%y} - {' '.join(text.split())}" + (f"  [{computer}]" if computer and computer != here else "")


def _entries(file: Path) -> list[dict[str, Any]]:
    """The entries of a log file. A line that is not finished is left out."""
    out = []
    with contextlib.suppress(OSError), open(file, encoding="utf-8", errors="replace") as f:
        for line in f:
            with contextlib.suppress(ValueError, KeyError, TypeError):
                entry = json.loads(line)
                datetime.datetime.fromisoformat(entry["time"])
                out.append(entry)
    return out


def _saved(settings: dict[str, Any]) -> str:
    return str(settings.get("saved") or "")


def _read_settings(file: Path) -> dict[str, Any]:
    """Empty when there are none, or the file is damaged. Raises OSError when the folder cannot be reached."""
    try:
        got = json.loads(file.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


def _replace(file: Path, data: bytes) -> None:
    """Write a file so that nobody ever sees half of it."""
    file.parent.mkdir(parents=True, exist_ok=True)
    new = file.with_name(f"{file.name}.{socket.gethostname()}-{os.getpid()}.new")
    try:
        new.write_bytes(data)
        os.replace(new, file)
    finally:
        with contextlib.suppress(OSError):
            new.unlink(missing_ok=True)


def add_left(local: str | os.PathLike, user: str, process: str, entry: dict[str, Any], **common: Any) -> None:
    """Add an entry to the log of a process that has ended on this computer. :class:`UserFiles` copies it at its next start."""
    computer = socket.gethostname().partition(".")[0].lower()
    file = Path(local) / folder_name(user) / "logs" / f"{entry['time'][:10]}_{computer}_{process}.jsonl"
    file.parent.mkdir(parents=True, exist_ok=True)
    with open(file, "a+b") as f:
        if f.seek(0, os.SEEK_END):
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":  # the process ended within a line
                f.write(b"\n")
        f.write((json.dumps({**entry, "user": user, "computer": computer, **common}, ensure_ascii=False) + "\n").encode("utf-8"))
    ended = time.time() - LEFT_S - 1  # nobody writes into it any more: it need not wait
    os.utime(file, (ended, ended))


class UserFiles:
    """Settings and log of one person, while calliopy is open.

    Parameters
    ----------
    user : str
        User name; it is the name of the folder.
    server, local : path
        The folder of all users on the file server and on this computer.
    person : str, optional
        The name with which the person has signed in, for the log.
    ready : callable, optional
        ``ready(lines)`` after the earlier entries of the person were read, newest first. It is called in
        another thread.
    """

    def __init__(self, user: str, server: str | os.PathLike, local: str | os.PathLike, *, person: str = "",
                 ready: Callable[[list[str]], None] | None = None):
        self.user, self.name = user, folder_name(user)
        self.server, self.local = Path(server), Path(local)
        self.computer = socket.gethostname().partition(".")[0].lower()
        self.error = ""
        """Why the server does not have what is here (empty: it has)."""
        self.settings = self._local_settings()
        self._common = {"user": user, **({"person": person} if person and person != user else {}),
                        "computer": self.computer, "version": __version__}
        self._ready = ready
        self._queue: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._read = threading.Event()
        self._told = False
        self._tidied = False
        self._copied: dict[Path, int] = {}  # own log files, bytes that the server has
        self._thread = threading.Thread(target=self._run, name="calliopy-user", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ what the window calls; none of it waits
    def note(self, kind: str, text: str, **more: Any) -> None:
        """Add an entry to the log. ``more``: ``exp_ids``, ``state``, ``error``, ``details``, ``seconds``, ``memory_gb``."""
        self.add({"time": _now().isoformat(timespec="seconds"), "kind": kind, "text": text,
                  **{k: v for k, v in more.items() if v not in (None, "", [], ())}})

    def add(self, entry: dict[str, Any]) -> None:
        """Add an entry that has its time already."""
        self._queue.put(entry)

    def remember(self, **choices: Any) -> None:
        """Change settings of the person. Those that are not named stay, also ones that this version does not know."""
        with self._lock:
            if all(k in self.settings and self.settings[k] == v for k, v in choices.items()):
                return
            self.settings = {**self.settings, **choices, "saved": _now().isoformat(timespec="milliseconds")}
        self._queue.put("settings")

    def wait_settings(self, seconds: float) -> dict[str, Any]:
        """The settings, after those on the server were read. If that takes longer: those of this computer."""
        self._read.wait(seconds)
        return self.settings

    def close(self, seconds: float = 5.0) -> None:
        """Finish the log. What is not on the server by then is copied after the next start."""
        self._queue.put(None)
        self._thread.join(seconds)

    # ------------------------------------------------------------------ the thread
    def _run(self) -> None:
        try:
            self._server_settings()
        finally:
            self._read.set()
        if self._ready is not None:
            try:
                self._ready(self.history())
            except Exception as err:  # noqa: BLE001 - only what was done before is missing then
                log.warning("the earlier entries of the log cannot be shown: %s", err)
        self._copy()
        going = True
        while going:
            try:
                items = [self._queue.get(timeout=AGAIN_S if self.error else None)]
            except queue.Empty:
                self._copy()
                continue
            with contextlib.suppress(queue.Empty):
                while True:
                    items.append(self._queue.get_nowait())
            going = None not in items
            try:
                self._write([i for i in items if isinstance(i, dict)])
                if "settings" in items:
                    with self._lock:
                        data = self._bytes(self.settings)
                    _replace(self.local / self.name / "settings.json", data)
            except OSError as err:
                self._tell(f"the log and the settings of {self.user} cannot be written on this computer: {err}")
            if going or not self.error:  # a server that is away does not hold up the end
                self._copy()

    def _tell(self, text: str) -> None:
        if not self._told:  # once: the message is a line of the log too
            self._told = True
            log.warning(text)

    # ------------------------------------------------------------------ settings
    @staticmethod
    def _bytes(settings: dict[str, Any]) -> bytes:
        return json.dumps(settings, indent=1, ensure_ascii=False).encode("utf-8")

    def _local_settings(self) -> dict[str, Any]:
        try:
            return _read_settings(self.local / self.name / "settings.json")
        except OSError:
            return {}

    def _server_settings(self) -> None:
        """Take the settings of the server if they were saved later than those here."""
        try:
            theirs = _read_settings(self.server / self.name / "settings.json")
        except OSError as err:
            self.error = str(err)
            return
        with self._lock:
            newer = _saved(theirs) > _saved(self.settings)
            if newer:
                self.settings = theirs
        if newer:
            with contextlib.suppress(OSError):
                _replace(self.local / self.name / "settings.json", self._bytes(theirs))

    # ------------------------------------------------------------------ log
    def _write(self, entries: list[dict[str, Any]]) -> None:
        by_day: dict[str, list[str]] = {}
        for entry in entries:
            line = json.dumps({**entry, **self._common}, ensure_ascii=False, default=str)
            by_day.setdefault(entry["time"][:10], []).append(line + "\n")
        for day, lines in by_day.items():
            file = self.local / self.name / "logs" / f"{day}_{self.computer}_{os.getpid()}.jsonl"
            file.parent.mkdir(parents=True, exist_ok=True)
            with open(file, "ab") as f:
                f.write("".join(lines).encode("utf-8"))
            self._copied.setdefault(file, 0)

    def history(self, most: int = MOST) -> list[str]:
        """The last entries of the person on all computers, newest first."""
        files: dict[str, Path] = {}
        for root in (self.local, self.server):  # the server last: it has those of all computers
            with contextlib.suppress(OSError):
                for file in (root / self.name / "logs").glob("*.jsonl"):
                    if file.name not in files or file.stat().st_size >= files[file.name].stat().st_size:
                        files[file.name] = file
        found: list[dict[str, Any]] = []
        for day in sorted({name[:10] for name in files}, reverse=True):
            of_day = [e for name in sorted(files) if name[:10] == day for e in _entries(files[name])]
            found += sorted(of_day, key=lambda e: e["time"])[::-1]
            if len(found) >= most:
                break
        return [line_of(e, self.computer) for e in found[:most]]

    # ------------------------------------------------------------------ to the server
    def _copy(self) -> None:
        """Bring to the server what it does not have: the settings, the own log, and what earlier processes left here."""
        try:
            with self._lock:
                mine = dict(self.settings)
            if mine:
                file = self.server / self.name / "settings.json"
                if _saved(_read_settings(file)) < _saved(mine):
                    _replace(file, self._bytes(mine))
            for file, done in list(self._copied.items()):
                if done < file.stat().st_size:
                    self._copied[file] = self._append(file)
            if not self._tidied:
                self._copy_left()
                self._tidied = True
            self.error = ""
        except OSError as err:
            self.error = str(err)
            self._tell(f"the log and the settings of {self.user} stay on this computer until the file server can be reached: {err}")

    def _append(self, file: Path) -> int:
        """Add to the file on the server what it lacks at its end. Returns its size."""
        target = self.server / file.relative_to(self.local)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(file, "rb") as f, open(target, "ab") as to:
            f.seek(to.seek(0, os.SEEK_END))
            to.write(f.read())
            return to.tell()

    def _copy_left(self) -> None:
        """Log files of processes that have ended, of everybody who uses this account of the computer."""
        now = time.time()
        for file in self.local.glob("*/logs/*.jsonl"):
            age = now - file.stat().st_mtime
            if file in self._copied or age < LEFT_S:
                continue
            target = self.server / file.relative_to(self.local)
            size = target.stat().st_size if target.is_file() else 0
            if size < file.stat().st_size:
                self._append(file)
            elif age > KEEP_DAYS * 86400:
                file.unlink()
