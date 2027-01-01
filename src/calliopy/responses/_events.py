"""The events in a recording of a merged dataset: when a stimulus, a pulse, running, or visual flow begins.

The names of the traces differ between projects, so a trace is judged by its name only where it has to be (speeds and codes). Every
other trace counts as pulses if it has two levels.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from ..projmeta._aux import pulse_threshold

__all__ = ["MOVING", "SPEEDS", "Events", "base_name", "find_events", "moving_at", "speed_of"]

SPEEDS = ("Running", "velM", "Running_Rot", "RotStage", "VisualFlow", "velP", "Visual_Rot")
"""Traces that are a speed, in V per sample of the auxiliary recording."""
MOVING = 10.0
"""V/s above which the mouse, or the visual flow, moves. It is the threshold of ``WF_onsets.m`` (0.001 V per sample at 10000 samples/s)."""
QUIET = 1.0
"""Seconds without the event before an onset: a train of pulses, or a bout of running, is one event."""
_CODES = ("gratings", "ps_id", "stim_id", "condition", "stimulationlocation")
_NO_EVENTS = {"pupil_diam", "pupil_diamr", "pupil_pos", "pupil_posr", "blink", "blinkr", "facial_mov", "facial_movr", "whisker_pos", "whisker_posr", "lick_times",
              "frame_times", "licktimes", "nbr_frames", "dx", "dy", "vis_speed", "vrx", "vry", "vrangle", "vrxpos", "vrypos", "pb_x", "pb_y", "pb_angle", "y_resets"}

Events = dict[str, np.ndarray]
"""Name of the event -> times in s, in the order of the traces."""


def base_name(name: str) -> str:
    """The channel of a trace: MATLAB also keeps smoothed and lengthened copies of it."""
    for ending in ("_smoothed", "_extended", "_cont"):
        name = name.removesuffix(ending)
    return name


def _mean_around(x: np.ndarray, n: int) -> np.ndarray:
    """Mean over ``n`` samples around each one, and over fewer at the ends."""
    total = np.concatenate(([0.0], np.cumsum(x)))
    i = np.arange(x.size)
    a, b = np.maximum(i - n // 2, 0), np.minimum(i - n // 2 + n, x.size)
    return (total[b] - total[a]) / (b - a)


def speed_of(trace: np.ndarray, aux_rate: float, dt: float) -> np.ndarray:
    """A speed in V/s, averaged over a quarter of a second."""
    return _mean_around(np.nan_to_num(np.asarray(trace, np.float64)) * aux_rate, max(1, round(0.25 / dt)))


def _after_quiet(on: np.ndarray, quiet: int) -> np.ndarray:
    """First samples of ``on`` (boolean) after at least ``quiet`` samples without it."""
    at = np.flatnonzero(on)
    if not at.size:
        return at
    first = at[np.concatenate(([True], np.diff(at) > quiet))]
    return first[first >= quiet]  # before the first sample nobody knows


def _bouts(speed: np.ndarray, dt: float) -> np.ndarray:
    """Onsets of a speed: still for a second, and then faster than the threshold for most of the next one."""
    n = max(1, round(1 / dt))
    on = speed > MOVING
    starts = _after_quiet(on, round(QUIET / dt))
    return np.array([i for i in starts if i + n <= on.size and on[i:i + n].mean() > 0.5], dtype=np.int64)


def _codes(trace: np.ndarray, dt: float) -> dict[float, np.ndarray]:
    """Onsets of each number that a code trace shows; 0 is nothing. Gratings are coded in steps of half a volt."""
    x = np.rint(2 * np.nan_to_num(np.asarray(trace, np.float64))) / 2
    nxt = np.append(x[1:], x[-1:])
    before = np.concatenate(([x[0]], x[:-1])) if x.size else x
    starts = (x != before) & (x != 0) & ((nxt == x) | ((nxt == 0) & (before == 0)))  # no value on the way to another one
    out = {}
    for value in np.unique(x[starts]):
        since = _after_quiet(x == value, round(QUIET / dt))
        out[float(value)] = since[starts[since]]
    return {k: v for k, v in out.items() if v.size}


def _pulses(name: str, trace: np.ndarray, dt: float) -> np.ndarray:
    """Onsets of a trace with two levels; none for any other trace."""
    x = np.nan_to_num(np.asarray(trace, np.float64))
    low, high = float(x.min()), float(x.max())
    if high - low < 2 * (pulse_threshold(name) or 0.25):
        return np.zeros(0, np.int64)
    level = (x - low) / (high - low)
    if np.mean((level > 0.2) & (level < 0.8)) > 0.05 * max(np.mean(level >= 0.8), 0.01) + 0.01:
        return np.zeros(0, np.int64)
    return _after_quiet(level > 0.5, round(QUIET / dt))


def find_events(traces: Mapping[str, np.ndarray], times: np.ndarray, aux_rate: float, starts: Sequence[int] = ()) -> Events:
    """All events of a recording.

    Parameters
    ----------
    traces : mapping
        Name -> trace with one value for each of ``times``.
    times : array
        Time of each frame in s.
    aux_rate : float
        Samples/s of the auxiliary recording: speeds are stored per sample.
    starts : sequence of int
        First frame (0-based) of each stack. What is there already in this frame began at a time that nobody knows, and is no event.

    Returns
    -------
    dict
        Times of the onsets in s. A code (``GratingID``) has one entry for all its numbers, and, if there are several, one for each
        (``GratingID 2.5``).
    """
    if times.size < 3:
        return {}
    dt = float(np.median(np.diff(times)))
    plain = {n for n in traces if base_name(n) == n}
    out: Events = {}
    for name, trace in traces.items():
        base = base_name(name)
        if base in out or base != name and base in plain or base.lower() in _NO_EVENTS or base.lower().startswith("cam") or not np.any(np.isfinite(trace)):
            continue
        if base in SPEEDS:
            found = {base: _bouts(speed_of(trace, aux_rate, dt), dt)}
        elif base.lower() in _CODES or base.lower().endswith("id"):
            codes = _codes(trace, dt)
            found = {base: np.sort(np.concatenate(list(codes.values())))} if codes else {}
            if len(codes) > 1:
                found |= {f"{base} {k:g}": v for k, v in codes.items()}
        else:
            found = {base: _pulses(base, trace, dt)}
        found = {k: v[~np.isin(v, starts)] for k, v in found.items()}
        out |= {k: times[v] for k, v in found.items() if v.size}
    return out


def moving_at(events: np.ndarray, times: np.ndarray, speed: np.ndarray) -> np.ndarray:
    """Whether the mouse runs at each event: its mean speed from half a second before to half a second after it."""
    a, b = np.searchsorted(times, events - 0.5), np.searchsorted(times, events + 0.5)
    return np.array([speed[i:max(j, i + 1)].mean() > MOVING for i, j in zip(a, b, strict=True)], dtype=bool)
