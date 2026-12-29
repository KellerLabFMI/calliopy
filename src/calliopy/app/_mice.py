"""Logic of calliopy's Mice tab, without a window toolkit.

Port of the mouse part of calliope ``kalliope.mlapp`` (r2003): ``updateMouseList``,
``updateNewMouseDefaults``, ``MiceListBoxClicked`` and ``RecordobservationButtonPushed``. The
score sheets are read and written with :mod:`calliopy.twophoton`; new mice and dates of death
are saved by the functions of ``Site.saves`` (:class:`~calliopy.app.SaveReport`).
"""

from __future__ import annotations

import datetime
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..protect import ProtectedError, check_write, keep_changeable
from ..twophoton import (
    ObservationScore,
    check_score_sheet_mouse,
    observation_score,
    read_score_sheet,
    score_sheet_path,
    score_sheet_weights,
    update_score_sheet,
)
from ..twophoton._scoresheet_xlsx import _date_format, _last_data_index, _parse_sheet_date, _txt_at

__all__ = ["Mouse", "RecordResult", "list_mice", "record_observations", "suggest_mouse_name"]

log = logging.getLogger("calliopy.app")

NO_OBSERVATION = {"Selfmutliation": 0, "Lackofgrooming": 0, "Hunchedposture": 1, "Orbitaltightening": 1,
                  "Notresponsivetotouch": 0, "Swelling": 0, "Minorbleeding": 0, "Infectionofmajorbleeding": 0}
"""Observation without any finding (the two drop-down lists count from 1, as in MATLAB)."""


@dataclass(frozen=True)
class Mouse:
    """A living mouse of a user, with what its score sheet says.

    ``days_in_experiment`` and ``days_since_observation`` are infinite without a score sheet.
    ``problem`` says what is wrong with the sheet (empty: nothing). Weights in grams, NaN when
    the sheet does not have them.
    """

    name: str
    gender: str = ""
    genotype: str = ""
    date_of_birth: str = ""
    origin: str = ""
    pyrat_id: str = ""
    sheet: Path | None = None
    days_in_experiment: float = math.inf
    days_since_observation: float = math.inf
    initial_weight: float = math.nan
    last_weight: float = math.nan
    problem: str = ""

    @property
    def text(self) -> str:
        """Line of the list: ``name   | days in experiment - days since the last observation``."""
        if self.sheet is None:
            return f"{self.name}   | no score sheet"
        days = [str(int(d)) if math.isfinite(d) else "?" for d in (self.days_in_experiment, self.days_since_observation)]
        return f"{self.name}   | {days[0]} - {days[1]}"

    def score(self, observations: Mapping[str, Any], weight: float) -> ObservationScore:
        """:func:`calliopy.twophoton.observation_score` for this mouse with the new ``weight``.

        Raises
        ------
        ValueError
            The score sheet has no initial weight.
        """
        if not self.initial_weight > 0:
            raise ValueError(f"{self.name}: the initial weight is not in the score sheet - please enter it there")
        return observation_score({**observations, "BodyWeight": weight}, self.initial_weight, self.last_weight)


def _cell(table: Mapping[str, Any], name: str, row: int) -> str:
    value = np.asarray(table[name], dtype=object)[row] if name in table else None
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value)


def _sheet_days(sheet: Path, now: datetime.datetime) -> tuple[float, float]:
    """Whole days since the start of the experiment and since the last observation."""
    xl = read_score_sheet(sheet, now=now)
    if xl.num_origin[1] > 2:  # nothing in column B, and every position after it would be shifted
        raise ValueError("the initial weight is missing (cell B18)")
    start = _txt_at(xl.txt, 1, 3, "the start date")
    last = _txt_at(xl.txt, 1, _last_data_index(xl.num) + 1, "the date of the last observation")
    since = [math.floor((now - _parse_sheet_date(text, _date_format(start))).total_seconds() / 86400)
             for text in (start, last)]
    return float(since[0]), float(since[1])


def list_mice(animals: Mapping[str, Any], user_folder: str | os.PathLike, *,
              now: datetime.datetime | None = None) -> list[Mouse]:
    """The mice of ``animals`` with the state of their score sheets (``updateMouseList``).

    Parameters
    ----------
    animals
        The living mice of a user (:func:`calliopy.explog.get_mice_exp_log` with ``uname``).
    user_folder
        Folder with one subfolder per mouse (:func:`calliopy.twophoton.score_sheet_path`).
    now
        Reference time (default: the current time).

    Differences from MATLAB
    -----------------------
    - Every score sheet is checked now; MATLAB marked the mice that the last daily check had
      saved in an error log. A sheet that cannot be read is a problem as well.
    - The days come from the dates in the sheet. MATLAB (``getLastMouseObservation``) took the
      time when the file was last saved for the last observation, so that a sheet that was only
      opened and saved looked observed, and the date in the mouse name for the start.
    """
    now = now or datetime.datetime.now()
    mice = []
    for row, name in enumerate(str(a) for a in animals["animalid"]):
        about = {"name": name, "gender": _cell(animals, "gender", row), "genotype": _cell(animals, "strain", row),
                 "date_of_birth": _cell(animals, "dob", row), "origin": _cell(animals, "source", row),
                 "pyrat_id": _cell(animals, "pyratid", row)}
        sheet = score_sheet_path(user_folder, name)
        if not sheet.is_file():
            mice.append(Mouse(**about))
            continue
        problem, days, weights = "", (math.inf, math.inf), (math.nan, math.nan)
        try:
            days = _sheet_days(sheet, now)
            if check_score_sheet_mouse(sheet, now):
                problem = "the last observation is too long ago"
            weights = tuple(score_sheet_weights(sheet, now=now))
        except Exception as err:  # noqa: BLE001 - any broken file; shown with the mouse
            problem = f"the score sheet cannot be read: {err}"
        mice.append(Mouse(**about, sheet=sheet, days_in_experiment=days[0], days_since_observation=days[1],
                          initial_weight=weights[0], last_weight=weights[1], problem=problem))
    return mice


def suggest_mouse_name(user: str, date: datetime.date) -> str:
    """Beginning of the name of a new mouse, ``'XX_yymmdd_'`` (``updateNewMouseDefaults``).

    The initials are characters 5 and 1 of the user name; without them the name starts with
    the date.
    """
    initials = (user[4] + user[0]).upper() if len(user) > 4 else ""
    return f"{initials}_{date:%y%m%d}_"


@dataclass
class RecordResult:
    """What :func:`record_observations` did.

    ``recorded``: mice whose sheet has the observation. ``late``: ``{mouse: question}`` of
    observations that come too late and were not entered; ask, then call again with
    ``allow_late=True`` for these mice. ``failed``: ``{mouse: reason}``.
    """

    recorded: list[str] = field(default_factory=list)
    late: dict[str, str] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)


def record_observations(mice: Sequence[Mouse], observations: Mapping[str, Any], weights: Mapping[str, float],
                        date: datetime.date, *, allow_late: bool = False,
                        today: datetime.date | None = None) -> RecordResult:
    """Enter one observation into the score sheet of each mouse (``RecordobservationButtonPushed``).

    Parameters
    ----------
    observations
        The fields of :data:`NO_OBSERVATION`, the same for all ``mice``.
    weights
        New weight of each mouse, in grams.
    date
        Day of the observation.

    Raises
    ------
    ValueError
        A weight is missing, the day is in the future, or several mice are given and one of
        them has a score above 0. Nothing has been written then.

    Differences from MATLAB
    -----------------------
    - Each mouse has its own weight. MATLAB wrote one weight into the sheets of all selected
      mice, and compared only the score of the mouse clicked last with 0.
    - Without a weight nothing is recorded; MATLAB recorded a weight of 0 g.
    """
    if not mice:
        raise ValueError("no mouse is selected")
    if date > (today or datetime.date.today()):
        raise ValueError("the day of the observation is in the future")
    for mouse in mice:
        if mouse.sheet is None:
            raise ValueError(f"{mouse.name} has no score sheet")
        if not weights.get(mouse.name, 0) > 0:
            raise ValueError(f"the weight of {mouse.name} is missing")
        if mouse.score(observations, weights[mouse.name]).total > 0 and len(mice) > 1:
            raise ValueError(f"the score of {mouse.name} is above 0 - record one mouse at a time")
    result = RecordResult()
    for mouse in mice:
        asked: list[str] = []
        try:
            check_write(mouse.sheet)
            done = update_score_sheet(mouse.sheet, {**observations, "BodyWeight": weights[mouse.name], "Date": date},
                                      allow_late=lambda text, a=asked: a.append(text) or allow_late)
        except Exception as err:  # noqa: BLE001 - the other mice go on; the reason is returned
            result.failed[mouse.name] = str(err)
            continue
        if done.success:
            result.recorded.append(mouse.name)
        elif done.cancelled is not None:
            result.late[mouse.name] = asked[0]
        else:
            result.failed[mouse.name] = "the score sheet cannot be written - it might be open in Excel"
    return result


def open_file(path: str | os.PathLike) -> None:
    """Open a file in the program of the computer that belongs to it (``openScoreSheet.m``)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"there is no file {path.name}")
    try:
        keep_changeable(path)  # the other program will save it
    except ProtectedError:  # the other program could change it: show a copy
        copy = Path(tempfile.mkdtemp(prefix="calliopy-")) / path.name
        shutil.copyfile(path, copy)
        copy.chmod(0o444)
        log.info("%s is protected: a copy is opened, what you change in it is not kept", path.name)
        path = copy
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])
