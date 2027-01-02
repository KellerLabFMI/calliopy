"""One recording with its files matched in time (new in Python).

MATLAB's ``load_exp.m`` reads the files into the base workspace and leaves it to the user to
relate a position in the aux trace to an image. :func:`open_recording` opens the files as memory
maps, so that only what is looked at is read, and gives every image its time on the clock of the
aux recording.
"""

from __future__ import annotations

import csv
import logging
import os
import re
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..io import (
    Adata,
    load_ach_chans,
    load_bin,
    load_eye_monitor_data,
    load_lvd,
    load_vid_data,
    load_wid_data,
    read_ini,
)
from ..io._aux import read_lvd_channels
from ..preprocessing import get_frame_times
from ..twophoton import get_iframe_times
from ..widefield import frame_times_widefield
from ..widefield._frames import shift_data
from ._files import EXTRA_FRAMES

__all__ = ["FrameSeries", "Recording", "open_recording"]

log = logging.getLogger(__name__)

_EYE_ENDINGS = (".eye", ".eyeR", "sec.eye")
_VIDEO_ENDINGS = (".run", ".vid", ".vid2")  # what load_exp reads with load_vid_data


@dataclass
class FrameSeries:
    """The images of one camera or channel, with the time of each.

    ``name``: what the file name says after the stack ID, for example ``'ch525'`` or ``'eye'``;
    with several piezo layers ``'ch525 layer 1'`` and so on (layers counted from 1). ``kind``:
    ``'two-photon'``, ``'widefield'``, ``'eye'`` or ``'video'``. ``data``: ``(rows, columns, frames)``, a
    read-only memory map where the file allows it. ``times``: float64 ``(frames,)``, the start of
    each frame in seconds from the first aux sample; NaN where it is not known. ``period``: median
    distance of the frames in seconds, NaN if unknown.

    ``shifts``: ``(frames, 2)`` rows and columns by which the registration of the adata file moves each
    frame (``dx``, ``dy``, as in calliope ``shift_data.m``), NaN for frames that were not
    registered; None without a registration. ``line_shift``: columns by which it moves the rows
    0, 2, 4, ... (:func:`calliopy.data.correct_line_shift`).
    """

    name: str
    kind: str
    data: np.ndarray
    times: np.ndarray
    shifts: np.ndarray | None = None
    line_shift: int = 0
    period: float = field(init=False)

    def __post_init__(self) -> None:
        self.times = np.asarray(self.times, dtype=np.float64).ravel()
        if self.times.size != self.n_frames:
            raise ValueError(f"{self.name}: {self.times.size} times for {self.n_frames} frames")
        if self.shifts is not None and np.shape(self.shifts) != (self.n_frames, 2):
            raise ValueError(f"{self.name}: {np.shape(self.shifts)[0]} shifts for {self.n_frames} frames")
        known = np.isfinite(self.times)
        self._known = np.flatnonzero(known)
        self._sorted = self.times[known]
        steps = np.diff(self._sorted)
        if np.any(steps < 0):
            raise ValueError(f"{self.name}: the frame times do not increase")
        self.period = float(np.median(steps)) if steps.size else float("nan")

    @property
    def n_frames(self) -> int:
        return int(self.data.shape[2])

    @property
    def linked(self) -> bool:
        """False when no frame has a time."""
        return self._known.size > 0

    def frame_at(self, time: float) -> int | None:
        """0-based number of the frame that was being taken at ``time`` (seconds), the last one
        that began until then. None before the first frame, and later than one period after the
        start of the last."""
        k = int(np.searchsorted(self._sorted, time, side="right")) - 1
        if k < 0 or np.isnan(time):
            return None
        if k == self._sorted.size - 1 and self.period > 0 and time >= self._sorted[-1] + self.period:
            return None
        return int(self._known[k])

    def frames_between(self, start: float, stop: float) -> np.ndarray:
        """0-based frames that were being taken at some time from ``start`` to ``stop`` (seconds)."""
        first = int(np.searchsorted(self._sorted, start, side="right")) - 1
        return self._known[max(first, 0) : int(np.searchsorted(self._sorted, stop, side="right"))]

    def image(self, frame: int, *, registered: bool = False) -> np.ndarray:
        """A copy of the 0-based ``frame``; only this one is read from the file. ``registered``: moved
        as in the registration, if there is one."""
        if not 0 <= frame < self.n_frames:
            raise IndexError(f"{self.name}: no frame {frame}, there are {self.n_frames}")
        if registered and self.shifts is not None:
            return self.images(frame, frame + 1, registered=True)[:, :, 0]
        return np.array(self.data[:, :, frame])

    def images(self, first: int, last: int, *, registered: bool = False) -> np.ndarray:
        """A copy of the frames from ``first`` up to, without, ``last`` (0-based), ``(rows, columns, frames)``."""
        block = np.array(self.data[:, :, first:last])
        return self.move(block, first) if registered else block

    def move(self, block: np.ndarray, first: int) -> np.ndarray:
        """The images ``block`` ``(rows, columns, frames)``, which begin with the 0-based frame ``first``, moved as in the
        registration, if there is one."""
        if self.shifts is None or not block.size:
            return block
        by = np.nan_to_num(self.shifts[first : first + block.shape[2]])
        block = shift_data(block, by[:, 0], by[:, 1])
        if self.line_shift:
            block[0::2] = np.roll(block[0::2], self.line_shift, axis=1)
        return block


@dataclass
class Recording:
    """The files of one stack ID on the clock of its aux recording.

    ``aux``: ``(channels, samples)``, read-only memory map of the ``.lvd`` file. ``aux_names``: the
    labels in the ``.ach`` file as written. ``aux_rate``: samples per second. ``series``: the images,
    :class:`FrameSeries` by name. ``problems``: what does not fit, in words; has to be shown
    to the user.
    """

    path: Path
    aux: np.ndarray
    aux_names: list[str]
    aux_rate: float
    series: dict[str, FrameSeries] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        """Seconds of the aux recording."""
        return self.aux.shape[1] / self.aux_rate

    def sample_at(self, time: float) -> int:
        """0-based aux sample at ``time`` (seconds), the nearest one within the recording."""
        return int(np.clip(np.floor(time * self.aux_rate + 0.5), 0, self.aux.shape[1] - 1))

    def frames_at(self, time: float) -> dict[str, int | None]:
        """0-based frame of every series at ``time`` (seconds), see :meth:`FrameSeries.frame_at`."""
        return {name: s.frame_at(time) for name, s in self.series.items()}

    def time_of(self, name: str, frame: int) -> float:
        """Start of the 0-based ``frame`` of a series in seconds, NaN if it is not known."""
        s = self.series[name]
        if not 0 <= frame < s.n_frames:
            raise IndexError(f"{name}: no frame {frame}, there are {s.n_frames}")
        return float(s.times[frame])


class _Video:
    """An ``.avi`` file as ``(rows, columns, frames)`` uint8 in gray, for the indexing that is needed
    here: ``[rows, columns, frame]`` and ``[rows, columns, first:last]``. An image is decoded when it is asked for."""

    def __init__(self, path: Path):
        from ..behavior._avi import AviFrames

        self._frames = AviFrames(path)
        rows, columns, _, n = self._frames.shape
        self.shape = (rows, columns, n)

    def __getitem__(self, key):
        rows, columns, frames = key
        if isinstance(frames, slice):
            return np.stack([self[rows, columns, k] for k in range(*frames.indices(self.shape[2]))], axis=2)
        return np.round(self._frames.frame(int(frames))[rows, columns].mean(axis=2)).astype(np.uint8)


def _video_times(path: Path, n: int) -> np.ndarray:
    """Milliseconds from the start signal to each of the ``n`` images of an ``.avi`` file, NaN where unknown.

    From the files that pyRIS writes beside it: ``_times.csv`` (``saved`` is the number of the image
    in the video, ``image`` in the recording, both from 0; ``ms`` its arrival) and, if there is one,
    ``_exposures.csv`` (``image``, ``on_ms``), which has the exposure as the aux recorder saw it.
    """
    def table(ending: str) -> list[dict[str, str]]:
        with open(path.with_name(f"{path.stem}_{ending}.csv"), newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    times = np.full(n, np.nan)
    try:
        rows = [r for r in table("times") if r["saved"]]
    except FileNotFoundError:
        raise ValueError(f"there is no {path.stem}_times.csv") from None
    except (KeyError, csv.Error) as err:
        raise ValueError(f"{path.stem}_times.csv does not have the expected columns") from err
    exposed = {}
    if path.with_name(f"{path.stem}_exposures.csv").is_file():
        exposed = {r["image"]: float(r["on_ms"]) for r in table("exposures") if r.get("image") and r.get("on_ms")}
    for row in rows:
        if int(row["saved"]) < n:
            times[int(row["saved"])] = exposed.get(row["image"], float(row["ms"]) if not exposed else np.nan)
    return times


def _image_files(aux_file: Path, files: Sequence[Path] | None) -> tuple[list[Path], ...]:
    """The ``.bin``, ``.wid``, eye and LabVIEW video, and ``.avi`` files with the stack ID of the aux file, sorted by name: all in
    its folder, or those among ``files``."""
    stem = aux_file.stem
    beside = sorted(p for p in (aux_file.parent.iterdir() if files is None else files) if p.name.startswith(stem))
    image = re.compile(re.escape(stem) + r"_ch\d+\.(bin|wid)")
    images = [p for p in beside if image.fullmatch(p.name)]
    eyes = [p for p in beside if p.name[len(stem):] in _EYE_ENDINGS + _VIDEO_ENDINGS]
    videos = [p for p in beside if p.suffix.lower() == ".avi" and not p.name[len(stem)].isdigit()]
    return [p for p in images if p.suffix == ".bin"], [p for p in images if p.suffix == ".wid"], eyes, videos


def _match_scanner(starts: np.ndarray, n: int, name: str, problems: list[str]) -> np.ndarray:
    """Times for ``n`` saved frames from the ``starts`` in the galvo signal, by the rules of load_exp."""
    if starts.size == n:
        return starts
    steps = np.diff(starts[:n])  # what the scanner does after the last saved frame does not matter
    regular = steps.size > 0 and np.max(steps) / np.median(steps) < 1.5
    if starts.size > n:
        if starts.size > n + EXTRA_FRAMES:
            problems.append(f"{name}: the scanner made {starts.size} frames, {n} are in the file; "
                            "taken as the first ones")
        elif n > 1 and not regular:
            problems.append(f"{name}: the scanner signal has gaps; the times of the frames may be wrong")
        return starts[:n]
    if regular:
        problems.append(f"{name}: the scanner signal has only {starts.size} of the {n} frames in the file; "
                        "the others have no time")
        return np.concatenate([starts, np.full(n - starts.size, np.nan)])
    problems.append(f"{name}: scanner signal ({starts.size} frames, with gaps) and file ({n} frames) do not match; "
                    "not linked")
    return np.full(n, np.nan)


def _line_shift(series: FrameSeries, template: np.ndarray, registered: int, n: int = 50) -> int:
    """The line shift that is in the ``template`` of an adata file, which is the mean of the images after
    the correction. Found by comparing it with the mean of ``n`` of the ``registered`` images
    without it."""
    frames = np.unique(np.linspace(0, registered - 1, n).astype(int))
    return line_shift_between(np.mean([series.image(int(k), registered=True) for k in frames], axis=0, dtype=np.float64), template)


def line_shift_between(mean: np.ndarray, template: np.ndarray) -> int:
    """By how many columns the rows 0, 2, 4, ... of ``mean`` have to be moved to fit those of ``template``."""
    mean = np.asarray(mean, dtype=np.float64)[0::2]
    lines = np.asarray(template, dtype=np.float64)[0::2]
    both = np.fft.rfft(lines - lines.mean()) * np.conj(np.fft.rfft(mean - mean.mean()))
    columns = mean.shape[1]
    best = int(np.argmax(np.fft.irfft(both.sum(axis=0), n=columns)))
    return best - columns if best > columns // 2 else best


def _add_registration(rec: Recording, adata_file: Path, stack_ids: Sequence[int]) -> None:
    """Give the two-photon series the shifts of an adata file; what does not fit is a problem."""
    if not adata_file.is_file() or not (scanned := [s for s in rec.series.values() if s.kind == "two-photon"]):
        return
    def cells(value) -> list[np.ndarray]:
        value = np.asarray(value)
        one = value.ravel(order="F") if value.dtype == object else [value]
        return [np.asarray(v, dtype=np.float64) for v in one]

    log.info("reading the registration in %s", adata_file.name)
    try:
        adata = Adata(adata_file)
        if not {"dx", "dy", "nbr_frames"} <= set(adata.variables):
            return
        dx, dy = cells(adata["dx"]), cells(adata["dy"])
        templates = cells(adata["template"]) if "template" in adata.variables else []
        counts = np.ravel(np.asarray(adata["nbr_frames"], dtype=np.float64)).astype(np.int64)
    except (OSError, ValueError, KeyError, AttributeError) as err:
        rec.problems.append(f"the registration cannot be read from {adata_file.name}: {err}")
        return
    ids = [int(i) for i in stack_ids]
    found = re.search(r"T(\d+)$", rec.path.stem)
    if found is None or int(found[1]) not in ids or len(ids) != counts.size:
        rec.problems.append(f"{adata_file.name} has a registration of {counts.size} files, the experiment has "
                            f"{len(ids)}; images shown as recorded")
        return
    k = ids.index(int(found[1]))
    n_layers = len(dx)
    start, n = int(counts[:k].sum()) // n_layers, int(counts[k]) // n_layers
    for s in scanned:
        layer = int(s.name.rsplit(" layer ", 1)[1]) - 1 if " layer " in s.name else 0
        layers = max(int(o.name.rsplit(" layer ", 1)[1]) if " layer " in o.name else 1 for o in scanned)
        fits = layers == n_layers and dx[layer].size == dy[layer].size == int(counts.sum()) // n_layers
        if not fits or n == 0:
            rec.problems.append(f"{s.name}: the registration in {adata_file.name} does not fit the file; "
                                "shown as recorded")
            continue
        shifts = np.full((s.n_frames, 2), np.nan)
        m = min(n, s.n_frames)
        shifts[:m] = np.stack([np.ravel(d[layer], order="F")[start : start + m] for d in (dx, dy)], axis=1)
        s.shifts = shifts
        if layer < len(templates) and templates[layer].shape == s.data.shape[:2]:
            s.line_shift = _line_shift(s, templates[layer], m)
        if m < s.n_frames:
            rec.problems.append(f"{s.name}: only the first {m} of {s.n_frames} frames are registered")


def open_recording(
    aux_file: str | os.PathLike,
    *,
    files: Sequence[str | os.PathLike] | None = None,
    frame_channel: str | int = 1,
    shutter_channel: str = "Shutter",
    camera_channel: str = "CamExp",
    nbr_piezo_layers: int | None = None,
    adata_file: str | os.PathLike | None = None,
    stack_ids: Sequence[int] | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> Recording:
    """Open the files of one stack ID, with the time of every image on the aux clock.

    New in Python; the times are those of calliope ``05_LoadData/load_exp.m``. Nothing is written,
    and the images stay on the disk until they are looked at.

    Parameters
    ----------
    aux_file : path
        The ``S1-T<stack ID>.lvd`` file. Images are looked for beside it: ``_ch<n>.bin``,
        ``_ch<n>.wid``, ``.eye``, ``.eyeR``, ``sec.eye``, ``.run``, ``.vid``, ``.vid2`` and
        ``.avi`` with the same stack ID.
    files : sequence of paths, optional
        Open only the images among these files (those with the same stack ID). With them the aux file
        may be missing: the images open without times, and ``aux`` has no channels.
    frame_channel : str or int, default 1
        Aux channel with the frame galvo, as name or 0-based number (MATLAB reads the second one).
    shutter_channel, camera_channel : str
        Names of the aux channels with the shutter and the camera exposure. For eye files the
        first aux channel is taken when there is no channel ``shutter_channel``, as in MATLAB.
    nbr_piezo_layers : int, optional
        Default: ``piezo.nbrlayers`` of the ``.ini`` file beside each ``.bin`` file, 1 without it.
    adata_file : path, optional
        The adata file of the experiment. If it has a two-photon registration, the series get its
        ``shifts`` and ``line_shift``, for ``image(..., registered=True)``. It need not exist.
    stack_ids : sequence of int, optional
        All stack IDs of the experiment in the order of the ExpLog, which is that of the frames in the
        adata file. Default: only this one.
    progress : callable, optional
        Called as ``progress(what, done, total)`` while it reads: what is read, in words, and how far it is (``total`` 0:
        not known). What it raises ends the opening.

    Returns
    -------
    Recording

    Raises
    ------
    FileNotFoundError
        There is no such aux file, and ``files`` is not given. Whatever else is wrong with one of the image files is in
        ``Recording.problems``, and the others are opened.

    Notes
    -----
    - Two-photon: :func:`calliopy.preprocessing.get_frame_times`. All layers share the scanner
      signal; layer ``k`` has every ``n``-th time.
    - Widefield: the camera's time stamps, from the first exposure after the shutter opened
      (:func:`calliopy.widefield.frame_times_widefield`). Each channel is placed by itself, so
      channels that take turns can be up to one frame early.
    - Eye and video: the clock in the file, from the opening of the shutter
      (:func:`calliopy.twophoton.get_iframe_times`).
    - ``.avi``: the ``_times.csv`` and ``_exposures.csv`` that pyRIS writes, counted from the opening of
      the shutter. Without them the images open without times. Colors are shown in gray.

    Differences from MATLAB
    -----------------------
    - ``get_iframe_times.m`` adds milliseconds to aux samples, which is right only at 1000 samples
      per second. Here the times are in seconds and hold for every rate.
    - Two-photon images are as recorded, unless they are asked for as registered. The number of
      frames is that of the file, not that in the adata file.
    - Where ``load_exp`` stops or cuts the data because frames and aux signal do not match,
      the images are kept and those that cannot be placed have no time.
    """
    aux_file = Path(aux_file)
    problems: list[str] = []
    names: list[str] = []
    if files is not None and not aux_file.is_file():
        problems.append(f"there is no aux file {aux_file.name}")
        aux, rate = np.empty((0, 0)), 1000.0  # no samples, so any rate gives no time
    else:
        lvd = load_lvd(aux_file, mmap=True)
        aux, rate = lvd.data, lvd.scan_rate
        try:
            names = [str(n) for n in load_ach_chans(aux_file.with_suffix(".ach"))]
        except (OSError, ValueError) as err:
            problems.append(f"no names of the aux channels: {err}")
    names = names[: aux.shape[0]] + [f"Channel {k}" for k in range(len(names), aux.shape[0])]
    rec = Recording(aux_file, aux, names, rate, {}, problems)
    bins, wids, eyes, videos = _image_files(aux_file, None if files is None else [Path(f) for f in files])

    tell = progress or (lambda what, done, total: None)
    read: dict[int, np.ndarray] = {}
    needed = [names.index(c) for c, used in ((shutter_channel, wids or eyes or videos), (camera_channel, wids),
                                             (frame_channel, bins)) if used and c in names]
    if bins and isinstance(frame_channel, int) and frame_channel >= 0:
        needed.append(frame_channel)

    def channel(which: str | int) -> np.ndarray:
        if isinstance(which, str):
            if which not in names:
                raise ValueError(f"no aux channel {which}")
            which = names.index(which)
        elif not 0 <= which < aux.shape[0]:
            raise ValueError(f"no aux channel number {which}")
        if which not in read:
            wanted = sorted({which, *(c for c in needed if c < aux.shape[0])} - read.keys())
            values = read_lvd_channels(aux_file, wanted, *aux.shape, lambda *at: tell("Aux file", *at))
            values.flags.writeable = False
            read.update(zip(wanted, values, strict=True))
        return read[which]

    def times_or_none(name: str, n: int, find) -> np.ndarray:
        """``find()``, with its warnings among the problems; no times if it fails."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                times = np.ravel(find())
            except (ValueError, IndexError) as err:
                problems.append(f"{name}: not linked, {err}")
                times = np.full(n, np.nan)
        problems.extend(f"{name}: {w.message}" for w in caught)
        return times

    def add(name: str, kind: str, data: np.ndarray, times: np.ndarray) -> None:
        try:
            rec.series[name] = FrameSeries(name, kind, data, times)
        except ValueError as err:
            problems.append(f"{err}; not linked")
            rec.series[name] = FrameSeries(name, kind, data, np.full(data.shape[2], np.nan))

    for p in bins:
        name = p.stem[len(aux_file.stem) + 1:]
        try:
            layers = nbr_piezo_layers
            if layers is None:
                ini = p.with_suffix(".ini")
                piezo = read_ini(ini, conflicts="details").get("piezo") if ini.is_file() else None
                layers = int(np.ravel(piezo["nbrlayers"])[0]) if piezo is not None and "nbrlayers" in piezo else 1
            loaded = load_bin(p, layers)
        except (OSError, ValueError) as err:
            problems.append(f"{p.name} cannot be opened: {err}")
            continue
        n = int(loaded.nbr_frames.sum())

        def scanner(name=name, n=n):
            starts = get_frame_times(channel(frame_channel))
            if starts.size == 1:  # what get_frame_times returns when there is no frame
                raise ValueError("no frames in the scanner signal")
            return _match_scanner((starts - 1) / rate, n, name, problems)

        times = times_or_none(name, n, scanner)
        for k, data in enumerate(loaded.data):
            add(name if layers == 1 else f"{name} layer {k + 1}", "two-photon", data, times[k::layers])

    for p in wids:
        name = p.stem[len(aux_file.stem) + 1:]
        try:
            data = load_wid_data(p).wid_data
        except (OSError, ValueError) as err:
            problems.append(f"{p.name} cannot be opened: {err}")
            continue

        def camera(p=p, name=name):
            meta = load_wid_data(p, "meta", progress=lambda *at: tell(f"Times of the images, {name}", *at)).wid_meta_info
            found = frame_times_widefield(channel(camera_channel), channel(shutter_channel), meta, rate)
            return (found.frame_times_timestamp - 1) / rate

        add(name, "widefield", data, times_or_none(name, data.shape[2], camera))

    def shutter_opens() -> float:
        signal = channel(shutter_channel if shutter_channel in names else 0)
        return (get_iframe_times(np.zeros((2, 1)), signal, 1, scan_rate=rate).shutter_open[0, 0] - 1) / rate

    for p in eyes:
        name = p.name[len(aux_file.stem):].replace(".", " ").strip()
        try:
            if p.suffix in _VIDEO_ENDINGS:
                kind, (images, meta) = "video", load_vid_data(p)
            else:
                kind, (images, meta) = "eye", load_eye_monitor_data(p)
        except (OSError, ValueError) as err:
            problems.append(f"{p.name} cannot be opened: {err}")
            continue

        def shutter(clock=meta[1]):
            return shutter_opens() + (clock - clock[0]) / 1000

        # the file has x first; as an image the lines go down
        add(name, kind, images.transpose(1, 0, 2), times_or_none(name, images.shape[2], shutter))
    for p in videos:
        name = p.name[len(aux_file.stem):].removesuffix(p.suffix).strip("_") or "video"
        try:
            data = _Video(p)
        except (OSError, ValueError, NotImplementedError) as err:
            problems.append(f"{p.name} cannot be opened: {err}")
            continue

        def start_signal(p=p, n=data.shape[2]):
            return shutter_opens() + _video_times(p, n) / 1000

        add(name, "video", data, times_or_none(name, data.shape[2], start_signal))
    if adata_file is not None:
        own = re.search(r"T(\d+)$", aux_file.stem)
        tell("Registration", 0, 0)
        _add_registration(rec, Path(adata_file), stack_ids if stack_ids is not None else [int(own[1])] if own else [])
    for line in problems:
        log.warning("%s: %s", aux_file.stem, line)
    return rec
