"""What the data viewer shows and where it stands, without a window."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..data import FrameSeries, Recording

_TEXT = {".ini", ".ach", ".txt", ".csv", ".json", ".log", ".xml", ".yaml", ".yml", ".md"}
_STACK = re.compile(r"(S\d+-T\d+)")
_CONTRAST_FRAMES = 6  # of each series
_UNLINKED_RATE = 15.0  # frames per second of images without a time, when they are played


@dataclass
class RecordingFiles:
    """The files of one stack ID: ``aux_file`` (it need not exist), ``images`` and ``texts``."""

    name: str
    aux_file: Path
    images: list[Path] = field(default_factory=list)
    texts: list[Path] = field(default_factory=list)


def group_files(paths: Iterable[str | os.PathLike]) -> list[RecordingFiles]:
    """The files by recording, in the order in which they come.

    A recording is what has the same ``S1-T<stack ID>`` at the start of the name, in the same folder.
    A file with another name is a recording of its own. Text files (``.ini``, ``.ach``, ``.csv``, ...)
    are kept apart; every other file but the ``.lvd`` is taken for images.
    """
    groups: dict[tuple[Path, str], RecordingFiles] = {}
    for path in map(Path, paths):
        found = _STACK.match(path.name)
        name = found[1] if found else path.stem
        group = groups.setdefault((path.parent, name), RecordingFiles(name, path.parent / f"{name}.lvd"))
        if path.suffix.lower() in _TEXT:
            group.texts.append(path)
        elif path.suffix.lower() != ".lvd":
            group.images.append(path)
    return list(groups.values())


def mean_image(series: FrameSeries, frame: int, n: int = 1, *, registered: bool = False) -> np.ndarray:
    """The 0-based ``frame``, or the average of ``n`` frames around it (fewer at the ends).
    ``registered``: moved as in the registration, if there is one."""
    if n <= 1:
        return series.image(frame, registered=registered)
    if not 0 <= frame < series.n_frames:
        raise IndexError(f"{series.name}: no frame {frame}, there are {series.n_frames}")
    first = max(frame - n // 2, 0)
    images = series.images(first, max(frame - n // 2 + n, 1), registered=registered)
    return np.mean(images, axis=2, dtype=np.float32)


def channel(series: FrameSeries) -> str:
    """The name without the layer: all layers of a channel begin with the same contrast."""
    return series.name.split(" layer ")[0]


def good_levels(images) -> tuple[float, float]:
    """Black and white at the 0.5th and 99.7th percentile of these images."""
    low, high = np.nanpercentile(np.concatenate([np.ravel(i) for i in images]), (0.5, 99.7))
    return float(low), float(max(high, low + 1))


def contrast(series: Iterable[FrameSeries], progress=None) -> dict[str, tuple[float, float]]:
    """Black and white for each :func:`channel`, from a few frames of the whole recording, so that they
    hold for all of it. ``progress(what, done, total)`` as in :func:`calliopy.data.open_recording`."""
    series = list(series)
    samples: dict[str, list[np.ndarray]] = {}
    for k, s in enumerate(series):
        if progress is not None:
            progress("Contrast", k, len(series))
        frames = np.linspace(0, s.n_frames - 1, _CONTRAST_FRAMES + 2)[1:-1] if s.n_frames else np.empty(0)
        for frame in np.unique(frames.astype(int)):
            samples.setdefault(channel(s), []).append(s.image(frame))
    return {name: good_levels(images) for name, images in samples.items()}


def load_channels(rec: Recording, channels: Sequence[int], block: int = 1 << 20) -> np.ndarray:
    """The 0-based aux ``channels`` as float32 ``(channels, samples)``, read in one pass."""
    channels = list(channels)
    n = rec.aux.shape[1]
    out = np.empty((len(channels), n), dtype=np.float32)
    for start in range(0, n, block):
        out[:, start : start + block] = np.asarray(rec.aux[:, start : start + block])[channels]
    return out


class Trace:
    """One aux channel, ready to be drawn at every zoom: ``values`` (float32, one per sample) and the
    smallest and largest value of ever longer blocks of samples, so that no peak gets lost."""

    STEP = 8

    def __init__(self, values: np.ndarray, rate: float):
        self.values, self.rate = values, rate
        self._levels = [np.stack([values, values])]  # lowest, highest
        while self._levels[-1].shape[1] > 4 * self.STEP:
            low, high = self._levels[-1]
            starts = np.arange(0, low.size, self.STEP)
            self._levels.append(np.stack([np.fmin.reduceat(low, starts), np.fmax.reduceat(high, starts)]))
        self.low, self.high = ((float(np.nanmin(self._levels[-1])), float(np.nanmax(self._levels[-1])))
                               if np.isfinite(values).any() else (0.0, 0.0))

    def points(self, start: float, stop: float, most: int = 4000) -> tuple[np.ndarray, np.ndarray]:
        """Times (s) and values to draw from ``start`` to ``stop`` (s) and a little beyond, at most
        about ``most`` points."""
        first, last = max(int(start * self.rate) - 1, 0), min(int(np.ceil(stop * self.rate)) + 2, self.values.size)
        level, block = 0, 1
        while (last - first) / block * (2 if level else 1) > most and level < len(self._levels) - 1:
            level, block = level + 1, block * self.STEP
        if level == 0:
            return np.arange(first, last) / self.rate, self.values[first:last]
        a, b = first // block, -(-last // block)
        times = (np.arange(a, b)[:, None] * block + np.array([0.25, 0.75]) * block) / self.rate
        return times.ravel(), self._levels[level][:, a:b].T.ravel()


def load_traces(rec: Recording, channels: Sequence[int]) -> list[Trace]:
    """:func:`load_channels` as one :class:`Trace` for each channel."""
    return [Trace(y, rec.aux_rate) for y in load_channels(rec, channels)]


class Position:
    """Where the viewer stands in a recording.

    ``time`` (seconds on the aux clock) holds for every linked series. Series without times have a
    frame of their own in ``loose`` (0-based) and move together.
    """

    def __init__(self, rec: Recording):
        self.rec = rec
        self.linked = [n for n, s in rec.series.items() if s.linked]
        self.loose = {n: 0 for n, s in rec.series.items() if not s.linked and s.n_frames}
        known = [np.nanmin(rec.series[n].times) for n in self.linked]
        # the first image, or a little later, when all layers and what started with them have one
        self.time = float(max(t for t in known if t < min(known) + 1)) if known else 0.0
        self._start, self._rest = self.time, 0.0

    @property
    def by_time(self) -> bool:
        """False when there is nothing that a time could be matched with."""
        return bool(self.linked) or self.rec.duration > 0

    @property
    def end(self) -> float:
        """Last time of the recording, seconds."""
        return max([self.rec.duration] + [float(np.nanmax(self.rec.series[n].times)) for n in self.linked])

    @property
    def loose_frame(self) -> int:
        """0-based frame of the longest series without times."""
        return max(self.loose.values(), default=0)

    def go_to_time(self, time: float) -> None:
        """Set the time, kept within the recording."""
        self.time = float(np.clip(time, 0.0, self.end))

    def go_to_frame(self, name: str, frame: int) -> None:
        """Set the 0-based ``frame`` of one series, and with it the time if the frame has one."""
        frame = int(np.clip(frame, 0, max(self.rec.series[name].n_frames - 1, 0)))
        if name in self.loose:
            self.loose[name] = frame
        elif np.isfinite(at := self.rec.time_of(name, frame)):
            self.go_to_time(at)

    def go_to_loose(self, frame: int) -> None:
        """Set the 0-based ``frame`` of every series without times."""
        for name in self.loose:
            self.go_to_frame(name, frame)

    def step(self, n: int) -> None:
        """Move by ``n`` frames of the first linked series; without one, of those without times."""
        if not self.linked:
            self.go_to_loose(self.loose_frame + n)
            return
        times = self.rec.series[self.linked[0]].times
        times = times[np.isfinite(times)]
        k = int(np.searchsorted(times, self.time, side="right")) - 1
        self.go_to_time(float(times[np.clip(k + n, 0, times.size - 1)]))

    def play(self, seconds: float) -> None:
        """Move on by ``seconds`` of the recording. After the end it goes on where the recording was opened."""
        if self.by_time:
            self.go_to_time(self.time + seconds if self.time < self.end else self._start)
            return
        self._rest += seconds * _UNLINKED_RATE
        n, self._rest = int(self._rest), self._rest % 1
        last = max((self.rec.series[name].n_frames for name in self.loose), default=1) - 1
        self.go_to_loose(self.loose_frame + n if self.loose_frame < last or not n else 0)

    def rate(self, name: str) -> float:
        """Images of a series per second of the recording."""
        if name in self.loose:
            return 0.0 if self.by_time else _UNLINKED_RATE
        period = self.rec.series[name].period
        return 1 / period if period > 0 else 0.0

    def until(self, name: str, frame: int) -> float:
        """Seconds of the recording until :meth:`play` comes to the 0-based ``frame``; 0 for the present one, negative
        for one that it shows only after the end."""
        if name in self.loose:
            return 0.0 if self.by_time else (frame - self.loose_frame) / _UNLINKED_RATE
        at = self.rec.time_of(name, frame) - self.time
        return 0.0 if -self.rec.series[name].period < at < 0 else at

    def coming(self, name: str, seconds: float) -> np.ndarray:
        """0-based frames of a series that :meth:`play` shows from now on for ``seconds`` of the recording, in this order."""
        series = self.rec.series[name]
        if name in self.loose:
            if self.by_time:
                return np.array([self.loose[name]])
            last = max(self.rec.series[n].n_frames for n in self.loose) - 1
            stop = self.loose_frame + int(np.ceil(seconds * _UNLINKED_RATE))
            frames = np.arange(self.loose_frame, min(stop, last) + 1)
            again = np.arange(max(stop - last, 0))
            return np.concatenate([np.minimum(frames, series.n_frames - 1)[: max(series.n_frames - self.loose_frame, 1)],
                                   again[: series.n_frames]])
        if name not in self.linked:
            return np.empty(0, np.int64)
        frames = series.frames_between(self.time, self.time + seconds)
        if (rest := self.time + seconds - self.end) > 0:
            again = series.frames_between(self._start, min(self._start + rest, self.end))
            frames = np.concatenate([frames, again[~np.isin(again, frames)]])
        return frames

    def frames(self) -> dict[str, int | None]:
        """The 0-based frame of every series, None where there is no image at this time."""
        return {**self.rec.frames_at(self.time), **self.loose}
