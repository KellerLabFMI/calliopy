"""What the window shows, without the window: the recordings of a merged dataset and the average responses of their cells.

Only the recording that is being averaged is in the memory. Of each one stay the averages, 15 values/s for every cell and event.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from scipy import special

from ..io import load_metafile_records
from ..io._mat import MatFile, _h5_rd_objects, _site_rd_objects, metafile_info
from ..twophoton._activity import is_present
from ._events import SPEEDS, Events, base_name, find_events, moving_at, speed_of

__all__ = ["ALL", "GRID", "RUNNING", "SITTING", "Cell", "CellData", "Dataset", "Recording", "Response", "Summary", "event_counts", "responses", "shown_traces"]

RATE = 15.0
BEFORE, AFTER = 2.0, 5.0
GRID = np.arange(-round(BEFORE * RATE), round(AFTER * RATE) + 1) / RATE
"""Times of the average responses in s from the onset."""
_BASELINE = (GRID >= -1) & (GRID < 0)
_RESPONSE = (GRID > 0) & (GRID <= 2)
ALL, RUNNING, SITTING = "All", "While running", "While sitting"
_P = 0.01
_KEEP = 2e9
"""Bytes of one layer that may stay in the memory while its cells are looked at."""
_NOT_TRACES = {"act", "act_raw", "act_fissa", "spks", "act_map", "template", "template_sec", "ROIinfo", "dx", "dy", "corners", "reference_points", "median_act",
               "fnames", "comments", "session", "nbr_frames", "frame_times", "lickTimes", "lick", "vrd", "timepoint", "piezo_layer", "spines",
               "filled_frames_ch610"}


@dataclass(frozen=True)
class Recording:
    """One site at one time point with all its layers, 0-based."""

    site: int
    day: int
    layers: tuple[int, ...]
    animal: str


@dataclass(frozen=True)
class Cell:
    """A cell or ROI: its recording, its layer and its row in ``act``, 0-based."""

    recording: Recording
    layer: int
    row: int


@dataclass
class _Sum:
    """Responses to one kind of event, added up: ``total`` [cells x GRID], and for the test the size of each and its square."""

    total: np.ndarray
    n: np.ndarray
    size: np.ndarray
    square: np.ndarray

    def add(self, other: _Sum) -> _Sum:
        return _Sum(self.total + other.total, self.n + other.n, self.size + other.size, self.square + other.square)


@dataclass
class Summary:
    """What stays of a recording that was read."""

    recording: Recording
    cells: list[Cell]
    present: np.ndarray
    places: list[dict[str, Any]]
    """One for each layer: ``image`` and ``labels`` [rows x columns], the index in ``cells`` of each pixel's cell or -1."""
    areas: list[str]
    sums: dict[tuple[str, str, bool | None, int], _Sum]
    """By event, session, whether the mouse ran (None: not known), and half of the events (0 or 1)."""
    counts: dict[tuple[str, str, bool | None], int]
    rate_assumed: float | None = None
    """Samples/s that were taken for the auxiliary recording because the file does not say it."""


@dataclass
class Response:
    """Responses of the cells of some recordings to one event, in percent of F0 for fluorescence."""

    n_events: int
    first: np.ndarray
    """[cells x GRID], the average over one half of the events: for the order."""
    second: np.ndarray
    """The average over the other half: to show. Where a cell has only one event, both are its response to it."""
    mean: np.ndarray
    """The average over all events."""
    up: np.ndarray
    down: np.ndarray
    """Cells that respond with more or less activity, t-test on the single events, p < 0.01."""

    def order_by(self) -> np.ndarray:
        """Size of the response in the first half."""
        return _mean(self.first[:, _RESPONSE])

    def size(self) -> np.ndarray:
        """Size of the response in all events."""
        return _mean(self.mean[:, _RESPONSE])


@dataclass
class CellData:
    """One cell as it was recorded."""

    cell: Cell
    times: np.ndarray
    activity: np.ndarray
    traces: dict[str, np.ndarray]
    events: Events
    single: dict[str, np.ndarray] = field(default_factory=dict)
    """Event -> [events x GRID]; NaN where the recording does not go on for the whole time."""
    kinds: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    """Event -> session and 1 (the mouse ran), 0 or -1 (not known) of each event."""

    def chosen(self, event: str, session: str = ALL, mouse: str = ALL) -> np.ndarray:
        """Which of the events count for a choice of session and mouse, and have the whole response."""
        if event not in self.single:
            return np.zeros(0, bool)
        sessions, ran = self.kinds[event]
        ok = np.isfinite(self.single[event]).all(axis=1)
        if session != ALL:
            ok &= sessions == session
        return ok if mouse == ALL else ok & (ran == (mouse == RUNNING))


def _mean(x: np.ndarray) -> np.ndarray:
    """Mean over the last axis, NaN without a warning where all is NaN."""
    return x.mean(axis=-1)


def _numbers(value: Any) -> np.ndarray:
    a = np.asarray(value)
    return a if a.dtype.kind in "biuf" else np.zeros(0)


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _texts(value: Any) -> list[str]:
    return [_text(v) for v in np.ravel(value)] if isinstance(value, np.ndarray) and value.dtype == object else [_text(value)]


class _Record:
    """One layer of a recording as it is in the file, with times in s."""

    def __init__(self, r: dict[str, Any], assumed: float):
        rate = _numbers(r.get("aux_rate_hz"))
        self.stated = rate.size == 1 and float(rate.flat[0]) > 0
        self.aux_rate = float(rate.flat[0]) if self.stated else assumed
        self.times = _numbers(r.get("frame_times")).ravel().astype(np.float64) / self.aux_rate
        n = self.times.size
        self.traces = {k: _numbers(v).reshape(-1) for k, v in r.items()
                       if k not in _NOT_TRACES and not k.startswith("act") and isinstance(v, np.ndarray) and v.dtype.kind in "biuf" and v.size == n and n}
        frames = _numbers(r.get("nbr_frames")).ravel().astype(np.int64)
        ends = np.cumsum(frames)
        self.starts = np.concatenate(([0], ends[:-1])) if ends.size and ends[-1] <= n else np.array([0])
        self.ends = np.append(self.starts[1:], n)
        names = _texts(r.get("session"))
        self.sessions = names if len(names) == self.starts.size else [""] * self.starts.size

    def stack_of(self, times: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.times[self.starts], times, side="right") - 1

    @property
    def speed(self) -> np.ndarray | None:
        name = next((n for n in SPEEDS[:2] if n in self.traces), None)
        if name is None or self.times.size < 3:
            return None
        return speed_of(self.traces[name], self.aux_rate, float(np.median(np.diff(self.times))))


class _Cutter:
    """Cuts the activity around events from one layer, at about 15 frames/s and never across the end of a stack."""

    def __init__(self, rec: _Record, n_frames: int):
        n = min(rec.times.size, n_frames)
        steps = np.diff(rec.times[:n])
        self.every = max(1, round(1 / (RATE * float(np.median(steps))))) if steps.size else 1
        self.parts = [(a, a + (min(b, n) - a) // self.every * self.every) for a, b in zip(rec.starts, rec.ends, strict=True) if a < n]
        self.times = self.reduce(rec.times[None, :n])[0]
        sizes = [(b - a) // self.every for a, b in self.parts]
        self.stack = np.repeat(np.arange(len(sizes)), sizes)
        self.dt = float(np.median(np.diff(self.times))) if self.times.size > 1 else 1 / RATE
        self.window = np.arange(-int(np.ceil(BEFORE / self.dt)), int(np.ceil(AFTER / self.dt)) + 1)

    def reduce(self, x: np.ndarray) -> np.ndarray:
        """Means over ``every`` frames."""
        parts = [x[:, a:b].reshape(len(x), -1, self.every).mean(axis=2, dtype=np.float32 if x.dtype == np.float32 else None) for a, b in self.parts]
        return np.concatenate(parts, axis=1) if parts else np.zeros((len(x), 0))

    def frames(self, events: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The frame nearest to each event, and whether the whole window around it is in one stack."""
        last = self.times.size - 1
        if last < 0:
            return np.zeros(events.size, np.int64), np.zeros(events.size, bool)
        i = np.clip(np.searchsorted(self.times, events), 1, max(last, 1))
        i = np.minimum(i - (events - self.times[i - 1] < self.times[np.minimum(i, last)] - events), last)
        a, b = i + self.window[0], i + self.window[-1]
        ok = (a >= 0) & (b <= last)
        ok[ok] = self.stack[a[ok]] == self.stack[b[ok]]
        return i, ok

    def cut(self, act: np.ndarray, frames: np.ndarray) -> np.ndarray:
        """[cells x events x GRID], minus the mean over the second before each event."""
        x = act[:, frames[:, None] + self.window]
        at = (GRID / self.dt) - self.window[0]
        i = np.minimum(at.astype(np.int64), self.window.size - 2)
        w = (at - i).astype(act.dtype)
        x = x[:, :, i] * (1 - w) + x[:, :, i + 1] * w
        return x - x[:, :, _BASELINE].mean(axis=2, keepdims=True)


@dataclass
class _Open:
    """The layer that the last cell was read from. Another cell of it needs nothing more from the file."""

    which: tuple[Recording, int, str]
    layer: _Record
    events: Events
    kinds: dict[str, tuple[np.ndarray, np.ndarray]]
    act: np.ndarray | None
    """Activity of all its cells, if the file has them in pieces that hold many cells each."""


class Dataset:
    """A merged dataset or metafile, read from the file when needed. Nothing is ever written.

    Raises :class:`ValueError` if it holds no cells or ROIs (EEG).
    """

    def __init__(self, path: str | PathLike):
        self.path = Path(path)
        sites = metafile_info(self.path)
        fields = {f for s in sites for f in s.rd_fields}
        self.signals = [f for f in ("act", *sorted(f for f in fields if f.startswith("act_ch")), "act_fissa", "spks") if f in fields]
        if not self.signals or "ROIinfo" not in fields or "frame_times" not in fields:
            raise ValueError(f"{self.path.name} has no cells or ROIs with activity")
        self._fields = [set(s.rd_fields) for s in sites]
        self.recordings = [Recording(i, day, tuple(range(s.rd_size[0])), _text(s.get("animal")))
                           for i, s in enumerate(sites) if s.rd_fields for day in range(s.rd_size[1])]
        self.n_sites = len(sites)
        self._open: _Open | None = None
        self.days = max((r.day for r in self.recordings), default=-1) + 1

    # ------------------------------------------------------------------ reading
    def _read(self, rec: Recording, layer: int, without: set[str]) -> dict[str, Any]:
        fields = [f for f in self._fields[rec.site] if f not in without]
        return load_metafile_records(self.path, [(rec.site, layer, rec.day)], rd_fields=fields)[0]

    def _without(self, *needed: str) -> set[str]:
        return {"act", "act_raw", "act_fissa", "spks", "act_map", "template", "template_sec", "ROIinfo", "dx", "dy", "corners", "reference_points", "median_act",
                "vrd", "fnames", "spines", *(f for s in self._fields for f in s if f.startswith(("act_raw", "median_act", "act_ch")))} - set(needed)

    @staticmethod
    def _assumed(rois: list[Any]) -> float:
        """Samples/s of old files, which do not say it: 10000 at the widefield microscopes, 1000 at the two-photon ones."""
        return 10000.0 if rois and isinstance(rois[0], dict) and "ML_index" in rois[0] else 1000.0

    def read(self, rec: Recording, signal: str = "act") -> Summary:
        """Read one recording and average its responses."""
        cells: list[Cell] = []
        present, places, areas = [], [], []
        sums: dict[tuple[str, str, bool | None, int], list[_Sum]] = {}
        counts: dict[tuple[str, str, bool | None], int] = {}
        times = first = None
        for z in rec.layers:
            r = self._read(rec, z, self._without(signal, "ROIinfo", "template"))
            act = _numbers(r.get(signal))
            rois = list(np.ravel(r["ROIinfo"])) if isinstance(r.get("ROIinfo"), np.ndarray) else [r["ROIinfo"]] if isinstance(r.get("ROIinfo"), dict) else []
            if act.ndim == 0 and rois:
                act = act.reshape(1, 1)
            if act.ndim != 2 or not act.size:
                continue
            act = act.astype(np.float32, copy=False)
            layer = _Record(r, self._assumed(rois))
            if times is None:  # all layers have the same auxiliary recording
                first, times = layer, find_events(layer.traces, layer.times, layer.aux_rate, layer.starts)
                kinds = self._kinds(layer, times)
            offset, n = len(cells), len(act)
            cells += [Cell(rec, z, i) for i in range(n)]
            rois = rois if len(rois) == n else [{}] * n
            present += [is_present(roi) for roi in rois]
            areas += [_text(roi.get("Allen_acronym")) for roi in rois]
            places.append(_place(rois, r.get("template"), offset))
            cutter = _Cutter(layer, act.shape[1])
            act = cutter.reduce(act[:, :layer.times.size]) * (1 if signal == "spks" else 100)
            for event, at in times.items():
                frames, ok = cutter.frames(at)
                before = 0
                for session, ran in dict.fromkeys(zip(*kinds[event])):
                    these = np.flatnonzero(ok & (kinds[event][0] == session) & (kinds[event][1] == ran))
                    moves = None if ran < 0 else bool(ran)
                    if z == rec.layers[0]:
                        counts[event, session, moves] = these.size
                    for half in (0, 1):
                        part = frames[these[(half - before) % 2::2]]  # in turn through all sessions, so that both halves get some of a few events
                        sums.setdefault((event, session, moves, half), []).append(_add_up(cutter, act, part))
                    before += these.size
        joined = {k: _Sum(*(np.concatenate([getattr(s, f) for s in v]) for f in ("total", "n", "size", "square"))) for k, v in sums.items()
                  if sum(len(s.n) for s in v) == len(cells)}
        return Summary(rec, cells, np.array(present, bool), places, areas, joined, {k: v for k, v in counts.items() if v},
                       None if first is None or first.stated else first.aux_rate)

    @staticmethod
    def _kinds(rec: _Record, events: Events) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Session and state of the mouse (1 running, 0 sitting, -1 not known) of each event."""
        speed, names = rec.speed, np.array(rec.sessions, dtype=object)
        return {k: (names[np.maximum(rec.stack_of(v), 0)],
                    np.full(v.size, -1) if speed is None else moving_at(v, rec.times, speed).astype(np.int64)) for k, v in events.items()}

    def read_cell(self, cell: Cell, signal: str = "act") -> CellData:
        """The whole trace of one cell with the other traces, and its response to each event."""
        which = (cell.recording, cell.layer, signal)
        if self._open is None or self._open.which != which:
            self._open = None  # its memory is needed for the next one
            r = self._read(cell.recording, cell.layer, self._without("ROIinfo"))
            rois = np.ravel(r["ROIinfo"]) if isinstance(r.get("ROIinfo"), np.ndarray) else [r.get("ROIinfo")]
            layer = _Record(r, self._assumed(list(rois)))
            events = find_events(layer.traces, layer.times, layer.aux_rate, layer.starts)
            self._open = _Open(which, layer, events, self._kinds(layer, events), self._rows(cell, signal))
        layer, events, act = self._open.layer, self._open.events, self._open.act
        activity = (self._rows(cell, signal, one=True) if act is None else act[cell.row]).astype(np.float64)
        n = min(activity.size, layer.times.size)
        data = CellData(cell, layer.times[:n], activity[:n], {k: v[:n] for k, v in layer.traces.items()}, events, kinds=self._open.kinds)
        cutter = _Cutter(layer, n)
        act = cutter.reduce(activity[None, :n]) * (1 if signal == "spks" else 100)
        for event, at in events.items():
            frames, ok = cutter.frames(at)
            single = np.full((at.size, GRID.size), np.nan)
            single[ok] = cutter.cut(act, frames[ok])[0]
            data.single[event] = single
        return data

    def _rows(self, cell: Cell, signal: str, one: bool = False) -> np.ndarray | None:
        """``act`` of the layer of a cell, or with ``one`` only the row of the cell.

        None if it is better to read each row when it is needed: the pieces of the file hold few cells, or it is too large to keep.
        """
        rec = cell.recording
        with MatFile(self.path) as mf:
            top = mf._file["proj_meta"]
            rd = (_h5_rd_objects(top) if mf._h5 else _site_rd_objects(mf._file, top))[rec.site]
            if mf._h5:
                data = (rd[f"{cell.layer}_{rec.day}"] if "array" in rd.attrs else rd)[signal]
            else:
                data = rd[signal]
                if "MATLAB_class" not in data.attrs and h5py.check_ref_dtype(data.dtype) is not None:
                    data = mf._file[data[rec.day, cell.layer]]
            if isinstance(data, h5py.Dataset) and data.ndim == 2 and data.dtype.kind in "biuf":
                if one:
                    return data[cell.row, :] if mf._h5 else data[:, cell.row]
                by_cell = 0 if mf._h5 else 1
                if data.chunks is None or data.chunks[by_cell] < data.shape[by_cell] / 4 or data.size * 4 > _KEEP:
                    return None
                act = data.astype(np.float32)[...]
                return act if mf._h5 else act.T
        act = np.atleast_2d(load_metafile_records(self.path, [(rec.site, cell.layer, rec.day)], rd_fields=[signal])[0][signal])
        return act[cell.row] if one else act


def _add_up(cutter: _Cutter, act: np.ndarray, frames: np.ndarray) -> _Sum:
    n = len(act)
    out = _Sum(np.zeros((n, GRID.size), np.float32), np.zeros(n, np.int64), np.zeros(n), np.zeros(n))
    for i in range(0, frames.size, 50):  # a few at a time, they can be large
        x = cutter.cut(act, frames[i:i + 50])
        ok = np.isfinite(x).all(axis=2)
        x[~ok] = 0
        size = x[:, :, _RESPONSE].mean(axis=2, dtype=np.float64)
        out.total += x.sum(axis=1)
        out.n += ok.sum(axis=1)
        out.size += size.sum(axis=1)
        out.square += (size ** 2).sum(axis=1)
    return out


def _place(rois: list[Any], template: Any, offset: int) -> dict[str, Any]:
    """Where the cells of a layer are: on its average image, or for widefield on the grid of the ROIs, which has no image."""
    image = _numbers(template)
    if image.ndim == 2 and min(image.shape) > 1:
        labels = np.full(image.size, -1, np.int64)
        for i, roi in enumerate(rois):
            at = _numbers(roi.get("indices")).ravel().astype(np.int64) - 1  # MATLAB's, by column
            labels[at[(at >= 0) & (at < image.size)]] = offset + i
        return {"image": image, "labels": labels.reshape(image.shape, order="F")}
    ml, ap = (np.array([float(v.flat[0]) if (v := _numbers(roi.get(k))).size == 1 else np.nan for roi in rois]) for k in ("ML_index", "AP_index"))
    ok = np.isfinite(ml) & np.isfinite(ap)
    if not ok.any():
        return {"image": None, "labels": None}
    row, column = (np.nanmax(ap[ok]) - ap[ok]).astype(np.int64), (ml[ok] - np.nanmin(ml[ok])).astype(np.int64)
    labels = np.full((row.max() + 1, column.max() + 1), -1, np.int64)
    labels[row, column] = offset + np.flatnonzero(ok)
    return {"image": None, "labels": labels}


def _matching(summary: Summary, event: str, session: str, mouse: str) -> Iterator[tuple[str, str, bool | None]]:
    for key in summary.counts:
        if key[0] == event and session in (ALL, key[1]) and (mouse == ALL or key[2] is (mouse == RUNNING)):
            yield key


def responses(summaries: list[Summary], event: str, session: str = ALL, mouse: str = ALL) -> Response:
    """Responses of all cells of ``summaries`` to an event, NaN where there was none."""
    halves: tuple[list[np.ndarray], list[np.ndarray]] = ([], [])
    means, up, down, count = [], [], [], 0
    for s in summaries:
        keys = list(_matching(s, event, session, mouse))
        count += sum(s.counts[k] for k in keys)
        zero = _Sum(np.zeros((len(s.cells), GRID.size), np.float32), *(np.zeros(len(s.cells)) for _ in range(3)))
        parts = [zero, zero]
        for k in keys:
            parts = [p.add(s.sums[*k, half]) for half, p in enumerate(parts)]
        both = parts[0].add(parts[1])
        with np.errstate(divide="ignore", invalid="ignore"):
            means.append(both.total / both.n[:, None])
            for half, p in zip(halves, parts, strict=True):  # a single event has no second half: it is shown as it is
                half.append(np.where(p.n[:, None] > 0, p.total / p.n[:, None], means[-1]))
            size, n = both.size / both.n, both.n
            t = size / np.sqrt(np.maximum(both.square / n - size ** 2, 0) / (n - 1))
            small = (n >= 3) & (2 * special.stdtr(np.maximum(n - 1, 1), -np.abs(t)) < _P)
        up.append(small & (size > 0))
        down.append(small & (size < 0))
    if not summaries:
        nothing = np.zeros((0, GRID.size))
        return Response(0, nothing, nothing, nothing, np.zeros(0, bool), np.zeros(0, bool))
    return Response(count, *(np.concatenate(x) for x in (*halves, means, up, down)))


def event_counts(summaries: list[Summary]) -> dict[str, int]:
    """All events of some recordings with their number, in the order of the traces."""
    out: dict[str, int] = {}
    for s in summaries:
        for (event, *_), n in s.counts.items():
            out[event] = out.get(event, 0) + n
    return out


def shown_traces(traces: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The traces that are drawn below the activity: speeds and the pupil."""
    return {k: v for k, v in traces.items() if base_name(k) == k and (k in SPEEDS or k == "pupil_diam")}
