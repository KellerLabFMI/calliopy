"""Primary backup in the calliopy window: recordings that are still only on the recording computers (new in Python).

:mod:`calliopy.backup` copies and compares. This is what the window needs around it: which folders a setup records into
(``Site.recordings``), which experiments have files there, and whether a recording is complete afterwards.

- Nobody has to say where a recording is: the folders of all recording computers are listed at the same time, and every file of the
  recording that is found is copied. Images and aux files can be on different computers. Listing is light; copying is not, and begins
  only after a person has confirmed.
- A computer that cannot be read, or does not answer in ``ANSWER_S`` seconds, can have files that nobody knows of. A person can go on
  without it, but the recording then stays "not backed up" until all computers were read.
- Only one window at a time copies on one computer: two would write the same unfinished file.
"""

from __future__ import annotations

import contextlib
import logging
import os
import socket
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .. import backup
from .._progress import report
from ..explog._client import is_client
from . import _chain
from ._crash import _lock
from ._dispatch import ExpResult
from ._site import Site

__all__ = ["Found", "check", "copy", "find", "one_at_a_time"]

log = logging.getLogger(__name__)

ANSWER_S = 20.0
"""How long to wait for the lists of files. A computer that is off can take minutes to fail."""
BEFORE, ENOUGH = 5, 3
"""With how many of the last recordings of a mouse a new one is compared, and how many there have to be."""
WAIT_S = 2.0
"""How often to look whether another window has finished."""


class Found(NamedTuple):
    """What :func:`find` has found.

    ``files``: by experiment and stack, all files on the recording computers, for the experiments that have something to do.
    ``sizes``: bytes to read there, by experiment. ``computers``: those that the files of each experiment are on. ``there``:
    experiments whose files are all in the raw data already. ``nowhere``: experiments with a stack of which no file was found, also
    not in the raw data. ``away``: computers that cannot be read, and why. ``unusual``: kinds of files that an experiment of ``files``
    lacks although the last recordings of the mouse had them (:func:`_lacking`).
    """

    files: dict[int, dict[int, list[Path]]]
    sizes: dict[int, int]
    computers: dict[int, list[str]]
    there: list[int]
    nowhere: list[int]
    away: dict[str, str]
    unusual: dict[int, list[str]]


def _lacking(stacks: Sequence[int], names: Sequence[str]) -> list[str]:
    """Kinds of files, such as ``.eye``, that some stack lacks although all of the last recordings of the mouse have them.

    ``names``: all files of the mouse. The last ``BEFORE`` stacks before these count, if there are at least ``ENOUGH``.
    """
    kinds: dict[int, set[str]] = {s: set() for s in stacks}
    for name in names:
        s = backup.stack_of(name)
        kinds.setdefault(s, set()).add(name.partition(f"T{s}")[2])
    before = sorted(s for s in kinds if s < min(stacks))[-BEFORE:]
    if len(before) < ENOUGH:
        return []
    return sorted(set.intersection(*(kinds[s] for s in before)) - set.intersection(*(kinds[s] for s in stacks)))


def _listed(site: Site, stacks: Sequence[int]) -> tuple[dict[str, dict[int, list[Path]]], dict[str, str]]:
    """The files of stacks by computer, and the computers that cannot be read, with the reason."""
    got: dict[str, dict[int, list[Path]] | OSError] = {}

    def look(computer, folders):
        try:
            got[computer] = backup.files_of_stacks(folders, stacks)
        except OSError as err:
            got[computer] = err

    threads = [threading.Thread(target=look, args=item, name="calliopy-recordings", daemon=True) for item in site.recordings.items()]
    for t in threads:
        t.start()
    end = time.monotonic() + ANSWER_S
    for t in threads:
        t.join(max(0.0, end - time.monotonic()))
    now = {computer: got.get(computer, OSError(f"no answer in {ANSWER_S:g} s")) for computer in site.recordings}
    return ({c: files for c, files in now.items() if not isinstance(files, OSError)},
            {c: str(err) for c, err in now.items() if isinstance(err, OSError)})


def _server(folder: Path) -> dict[str, int]:
    """Name and size of the files in a folder of the raw data, without the addition of files that are marked for deletion."""
    out = {}
    with contextlib.suppress(FileNotFoundError), os.scandir(folder) as files:
        for f in files:
            if backup.stack_of(f.name) is not None:
                out[f.name.removesuffix(backup.DELETE)] = f.stat().st_size
    return out


def find(site: Site, exp_ids: Sequence[int], *, everything: bool = False) -> Found:
    """Look for the files of experiments on all recording computers.

    ``everything``: also experiments whose files are all in the raw data with the same size, to compare them.

    Raises
    ------
    ConnectionError
        The raw data folder cannot be reached.
    """
    if not site.raw_data_dir.is_dir():
        raise ConnectionError("the raw data folder cannot be reached, so nothing was done")
    stacks = {int(e): site.stack_ids(int(e)).tolist() for e in exp_ids}
    found, away = _listed(site, [s for of_exp in stacks.values() for s in of_exp])
    listed: dict[Path, dict[str, int]] = {}
    out = Found({}, {}, {}, [], [], away, {})
    for e, of_exp in stacks.items():
        folder = site.raw_data_folder(e)
        server = listed[folder] if folder in listed else listed.setdefault(folder, _server(folder))
        have = {backup.stack_of(name) for name in server}
        here = {s: files for s in of_exp if (files := [p for by_stack in found.values() for p in by_stack[s]])}
        if any(s not in here and s not in have for s in of_exp):
            out.nowhere.append(e)
        if not here:
            continue
        sizes = {p: p.stat().st_size for files in here.values() for p in files}
        new = {p: n for p, n in sizes.items() if server.get(p.name) != n}
        if new or everything or _chain.copied_without(site, e):
            out.files[e], out.sizes[e] = here, sum((sizes if everything else new).values())
            out.computers[e] = [c for c, by_stack in found.items() if any(by_stack[s] for s in of_exp)]
            if lacks := _lacking(of_exp, [*server, *(p.name for p in sizes)]):
                out.unusual[e] = lacks
        else:
            out.there.append(e)
    return out


@contextlib.contextmanager
def one_at_a_time(site: Site) -> Iterator[None]:
    """Wait until no other window on this computer copies, whoever has opened it."""
    folder = site.adata_dir / _chain.FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    told = False
    with open(folder / f"primary_backup-{socket.gethostname()}.lock", "ab") as file:  # the system lets go of it if calliopy ends
        while not _lock(file):
            if not told:
                log.info("Another calliopy on this computer is copying recordings. This one goes on when that experiment is done")
                told = True
            time.sleep(WAIT_S)
        yield


def _run(step, site: Site, exp_id: int, files: Mapping[int, Sequence[Path]]) -> list[int]:
    """Copy or compare the files of an experiment; the stacks. Raises with everything that went wrong."""
    wrong: list[str] = []

    def tell(level: str, text: str) -> None:
        log.log({"ERROR": logging.ERROR, "WARN": logging.WARNING}.get(level, logging.INFO), "%s", text)
        if level == "ERROR":
            wrong.append(text)

    connection = site.connection if is_client(site.connection) else None  # user and mouse as they are now
    who = None
    if connection is None:
        table, folder = site.exp_log_of(exp_id), site.raw_data_folder(exp_id)
        gone = np.asarray(table["expid"]) == exp_id
        if (np.asarray(table["datadeleted"], dtype=object)[gone].astype(str) == "1").any():
            raise RuntimeError("its data are deleted according to the ExpLog")
        who = dict.fromkeys(files, (folder.parent.name, folder.name))
    good = step((), list(files), [site.raw_data_dir], files=files, exp_log=connection, who=who, log=tell, progress=report)
    if not all(good.values()):
        left = ", ".join(str(s) for s, ok in good.items() if not ok)
        raise RuntimeError(" ".join(wrong[:5]) or f"stack {left} is not in the raw data; the info area says why")
    return list(good)


def _complete(site: Site, exp_id: int, done: str) -> None:
    """Images and aux files can come from different computers, so the files that were found need not be all."""
    if problem := _chain.raw_problem(site, exp_id):
        raise RuntimeError(f"All files that were found are {done}, but the recording is not complete. {problem}")


def copy(site: Site, exp_id: int, files: Mapping[int, Sequence[Path]], away: Sequence[str] = ()) -> list[ExpResult]:
    """Copy the files of an experiment into the raw data and compare each copy (:func:`calliopy.backup.primary_backup`).

    ``away``: recording computers that could not be read. Raises ``RuntimeError`` if there are any, or if the recording is not complete
    in the raw data afterwards.
    """
    if away:  # before the copying, which can be cut off
        for s in files:
            _chain.note_without(site, s, away)
    with one_at_a_time(site):
        stacks = _run(backup.primary_backup, site, exp_id, files)
    if away:
        raise RuntimeError(f"All files that were found are copied, but {', '.join(away)} could not be reached and may have more. Start "
                           "the primary backup again when it can")
    _complete(site, exp_id, "copied")
    try:
        names = _server(site.raw_data_folder(exp_id))
        for s in stacks:
            _chain.note_copied(site, s, {n: size for n, size in names.items() if backup.stack_of(n) == s})
    except OSError as err:  # the next steps then wait until the files have not changed for a while
        log.warning("it could not be noted that exp %d was copied: %s", exp_id, err)
    return [ExpResult(exp_id, ("primary_backup",), None, None)]


def check(site: Site, exp_id: int, files: Mapping[int, Sequence[Path]], away: Sequence[str] = ()) -> list[ExpResult]:
    """Compare the files of an experiment with those in the raw data (:func:`calliopy.backup.check_backup`). Nothing is written.

    ``away``: as for :func:`copy`.
    """
    _run(backup.check_backup, site, exp_id, files)
    if away:
        raise RuntimeError(f"All files that were found are in the raw data, but {', '.join(away)} could not be reached and may have more")
    _complete(site, exp_id, "in the raw data")
    return [ExpResult(exp_id, ("check_backup",), None, None)]
