"""Animal score-sheet rules (computational cores of calliope ``04_Calliope`` score-sheet code).

Ports of the logic in ``checkScoreSheetMouse.m`` and ``updateScoreSheet.m``. The functions
take the values already read from the sheet; reading and writing the ``.xlsx`` score sheets
is in ``_scoresheet_xlsx.py`` (``check_score_sheet_mouse``, ``update_score_sheet``, ...).

Where these functions belong (here, or with the animal/ExpLog tooling) is left to the user.

None of these functions has been compared with MATLAB output.
"""

from __future__ import annotations

import datetime
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np

from .._matlab import mround

__all__ = [
    "ObservationScore",
    "body_weight_score",
    "excel_column_name",
    "observation_score",
    "observation_too_late",
    "score_sheet_problem",
    "score_sheet_row_values",
]


def _days(a: datetime.datetime | datetime.date, b: datetime.datetime | datetime.date) -> float:
    """``datenum(a) - datenum(b)`` in days."""
    if isinstance(a, datetime.date) and not isinstance(a, datetime.datetime):
        a = datetime.datetime(a.year, a.month, a.day)
    if isinstance(b, datetime.date) and not isinstance(b, datetime.datetime):
        b = datetime.datetime(b.year, b.month, b.day)
    return (a - b).total_seconds() / 86400.0


def score_sheet_problem(start_date: datetime.date, observations: Sequence[tuple[Any, float]],
                        relative_to: datetime.datetime) -> bool:
    """Whether a score sheet is out of spec (``checkScoreSheetMouse.m``).

    Rule: observe daily, or weekly while the last three observations had a total score of 0.
    The last observation may be at most 1.5 days (daily) or 7 days (weekly) before
    ``relative_to``.

    Parameters
    ----------
    start_date
        Start of the experiment (third column of the date row).
    observations
        ``(date, total_score)`` of every filled observation column, in sheet order.
    relative_to
        Reference time (MATLAB default ``now``).

    Notes
    -----
    Gaps between earlier observations are not flagged, as in MATLAB. Its code was meant to flag
    them, but computes ``start - last_observation``, which is never positive. Flagging them would
    mark a mouse for good, because the past cannot be corrected (open in
    ``docs/matlab_errors.md``).

    Differences from MATLAB: weekly checks need three observations with a score of 0. MATLAB took
    days without an observation as days with a score of 0.
    """
    last = start_date
    scores: list[float] = []
    for date, score in observations:
        if _days(date, start_date) > 0:
            scores.append(float(score))
        last = date
    return _days(relative_to, last) > (7 if weekly_checks_allowed(scores) else 1.5)


def weekly_checks_allowed(scores: Sequence[float]) -> bool:
    """Whether the last three observations all have a total score of 0; a missing score (NaN)
    does not count as 0."""
    last_3 = [float(s) for s in scores][-3:]
    return len(last_3) == 3 and all(s == 0 for s in last_3)


def observation_too_late(n_days_since_last_observation: float, last_3_scores: Sequence[float]) -> bool:
    """``updateScoreSheet.m``'s late-entry warning: weekly checks allowed only after three
    zero scores (:func:`weekly_checks_allowed`), else daily."""
    zero = weekly_checks_allowed(last_3_scores)
    return (zero and n_days_since_last_observation > 7) or (not zero and n_days_since_last_observation > 1)


def body_weight_score(body_weight: float, initial_weight: float, last_weight: float) -> int:
    """Body-weight score 0-3 from the loss relative to ``max(initial, last)`` (``updateScoreSheet.m``).

    Loss below 5 % gives 0, 5-10 % 1, 10-20 % 2, 20 % or more 3. A NaN ``last_weight`` is
    replaced by the initial weight.

    Raises
    ------
    ValueError
        NaN weight (MATLAB failed with an undefined score).

    Differences from MATLAB
    -----------------------
    A loss of exactly 10 % scores 2 and of exactly 20 % scores 3. In MATLAB they could score 1
    and 2, because ``(18 / 20 - 1) * 100`` is slightly above -10 in floating point (decided
    2026-12-29).
    """
    if np.isnan(last_weight):
        last_weight = initial_weight
    ch = (body_weight / max(initial_weight, last_weight) - 1) * 100
    if np.isnan(ch):
        raise ValueError("weight change is NaN")
    if ch > -5:
        return 0
    if ch > -10 + 1e-9:  # exactly 10 % and 20 % count, whatever the rounding
        return 1
    if ch > -20 + 1e-9:
        return 2
    return 3


def score_sheet_row_values(observations: Mapping[str, Any], initial_weight: float,
                           last_weight: float) -> dict:
    """Values ``updateScoreSheet.m`` writes into the new observation column, by sheet row.

    ``observations`` holds MATLAB's fields ``Selfmutliation``, ``Lackofgrooming``,
    ``Hunchedposture``, ``Orbitaltightening``, ``Notresponsivetotouch``, ``Swelling``,
    ``Minorbleeding``, ``Infectionofmajorbleeding`` and ``BodyWeight``. Returns
    ``{row (1-based sheet row): value}`` for rows 5-8, 10, 12-15 and 20-22 (the date rows 1-2
    are the caller's).
    """
    if np.isnan(last_weight):
        last_weight = initial_weight
    o = observations
    bw = float(o["BodyWeight"])
    return {
        5: o["Selfmutliation"] * 3,
        6: o["Lackofgrooming"] * 0.5,
        7: (o["Hunchedposture"] - 1) * 0.5,
        8: (o["Orbitaltightening"] - 1) * 0.5,
        10: o["Notresponsivetotouch"] * 3,
        12: o["Swelling"] * 0.5,
        13: o["Minorbleeding"] * 1,
        14: o["Infectionofmajorbleeding"] * 3,
        15: body_weight_score(bw, initial_weight, last_weight),
        20: bw,
        21: float(mround((bw / initial_weight - 1) * 100)),
        22: float(mround((bw / last_weight - 1) * 100)),
    }


class ObservationScore(NamedTuple):
    """Result of :func:`observation_score`: the total score and the measures to take."""

    total: float
    measures: str


def observation_score(observations: Mapping[str, Any], initial_weight: float,
                      last_weight: float) -> ObservationScore:
    """Total score of an observation and the measures to take (``updateScore`` of ``kalliope.mlapp``).

    ``observations`` as in :func:`score_sheet_row_values`. A ``BodyWeight`` of 0 or NaN is a
    weight that has not been entered yet: it does not count, and ``measures`` asks for it.

    Differences from MATLAB
    -----------------------
    The termination criterion "total score above 5" uses the total of this observation. MATLAB
    compared the total that was displayed before the last change of the form, so the warning
    could appear one change late.
    """
    o = observations
    weight = float(o["BodyWeight"])
    entered = weight > 0
    rows = score_sheet_row_values({**o, "BodyWeight": weight if entered else 1.0}, *(
        (initial_weight, last_weight) if entered else (1.0, 1.0)))
    appearance = rows[5] + rows[6] + rows[7] + rows[8]
    wound = rows[12] + rows[13] + rows[14]
    total = float(appearance + rows[10] + wound + rows[15])
    if not entered:
        return ObservationScore(total, "Enter the weight to see the score and the measures")
    if rows[5] or rows[14] or rows[10] or rows[15] == 3 or total > 5:
        return ObservationScore(total, "Termination criteria reached - euthanize mouse")
    measures = [text for score, text in ((appearance, "Give painkillers"), (rows[15], "Give wet food"),
                                         (wound, "Care for wound")) if score > 0]
    return ObservationScore(total, " and ".join(measures) or "No measures necessary")


def excel_column_name(col: int) -> str:
    """Excel column letters of a 1-based column number (``xlC2A1`` in ``updateScoreSheet.m``)."""
    col = int(col)
    if col < 1 or col > 16384:
        raise ValueError("Column does not exist in Excel")
    out = ""
    while col > 0:
        col, rem = divmod(col - 1, 26)
        out = chr(65 + rem) + out
    return out
