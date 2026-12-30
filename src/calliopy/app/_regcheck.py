"""What the window Check registration shows and calculates (no Qt).

Two-photon: the shifts of an experiment (:class:`TwoPhotonCheck`), the frames in which they jump, what a fix would
make of them, and the registered images at any place of the recording (:class:`RawImages`). Widefield: the pairs of
images that a transform connects (:class:`WidPair`) and new transforms for them (:class:`Candidate`).
Frames and layers are 0-based. New in Python; it takes the place of the figures of calliope
``21_Analysis/check_registration.m`` and ``04_Calliope/check_registration_widefield.m``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from .._matlab import mround
from ..data._recording import line_shift_between
from ..io import Adata, MatStruct
from ..projmeta._struct import as_cell_list
from ..twophoton._streaming import BinFrames
from ..viewers import save_manual_registration
from ..widefield import compute_tform, compute_tform_manual, warp_image
from ..widefield._frames import shift_data
from ..widefield._registration import _local_normalise
from ._session import text_of
from ._site import Site
from ._twophoton import has_roi_activity, open_raw
from ._widefield import read_adata_tform

__all__ = [
    "Candidate",
    "Entry",
    "NotRegistered",
    "RawImages",
    "TwoPhotonCheck",
    "WidPair",
    "WidefieldCheck",
    "aligned",
    "copy_layer",
    "false_color",
    "find_jumps",
    "from_points",
    "jump_limit",
    "limits",
    "load_check",
    "register_again",
    "replace_jumps",
    "runs",
    "save_candidate",
    "site_entries",
    "summary",
]

LEAST_LIMIT = 10.0
"""Smallest limit for a jump that :func:`jump_limit` proposes, in pixels."""
_SDS = 6.0


# ---------------------------------------------------------------------------------- experiments
class Entry(NamedTuple):
    """A line in the list of experiments."""

    exp_id: int
    site_id: int
    comment: str


def site_entries(site: Site, exp_ids: Sequence[int]) -> list[Entry]:
    """All experiments of the sites of ``exp_ids``, the first of each site first."""
    out: dict[int, Entry] = {}
    for e in exp_ids:
        if int(e) in out:
            continue
        table = site.exp_log_of(int(e))
        ids, sites = np.asarray(table["expid"]), np.asarray(table["siteid"])
        at = sites[ids == e]
        if not at.size:
            continue
        found = {}
        for row in np.flatnonzero(sites == at[0]):
            found.setdefault(int(ids[row]), Entry(int(ids[row]), int(at[0]), text_of(table["comment"][row])))
        out.update({k: found[k] for k in sorted(found, key=lambda k: (k != int(at[0]), k))})
    return list(out.values())


class NotRegistered(NamedTuple):
    """An experiment without a registration that could be looked at. ``reason``: a sentence for the user."""

    exp_id: int
    word: str
    reason: str


# ---------------------------------------------------------------------------------- two-photon
@dataclass
class TwoPhotonCheck:
    """The registration in the adata file of a two-photon experiment, one item per layer in each list."""

    exp_id: int
    dx: list[np.ndarray]
    """Shift along the rows (up and down), ``[nFrames x 1]``."""
    dy: list[np.ndarray]
    template: list[np.ndarray]
    act_map: list[np.ndarray]
    template_sec: list[np.ndarray]
    starts: list[int]
    """First frame of each file."""
    history: list[str]
    """Entries of ``registration_log``."""
    has_activity: bool

    @property
    def n_layers(self) -> int:
        return len(self.dx)

    @property
    def n_frames(self) -> int:
        return self.dx[0].size


@dataclass
class WidPair:
    """Two widefield images and the stored transform from ``moving`` to ``fixed``."""

    suffix: str
    """Ending of the variables: ``''``, ``'_ch525'``, ``'_ch610'`` or ``'_ch_map'``."""
    name: str
    fixed_name: str
    fixed: np.ndarray
    moving: np.ndarray
    tform: np.ndarray
    status: str
    similarity: float


@dataclass
class WidefieldCheck:
    """The registration of a widefield experiment. An origin with one channel has no ``pairs``, only an ``image``."""

    exp_id: int
    site_id: int
    image: np.ndarray
    pairs: list[WidPair] = field(default_factory=list)
    has_rois: bool = False


def _layers(adata: Adata, name: str) -> list[np.ndarray]:
    if name not in adata.variables:
        return []
    return [np.asarray(v, dtype=np.float64) for v in as_cell_list(adata[name]) if np.size(v)]


def load_check(site: Site, exp_id: int) -> TwoPhotonCheck | WidefieldCheck | NotRegistered:
    """The registration of an experiment, as its adata file says which kind of data it has."""
    path = site.adata_path(exp_id)
    if not path.is_file():
        return NotRegistered(exp_id, "not registered", "This experiment is not registered yet. Use Register data.")
    adata = Adata(path)
    names = set(adata.variables)
    if "mean_data" in names:
        return NotRegistered(exp_id, "z stack", "This is a z stack. There is no registration over time to check.")
    if {"dx", "dy", "template"} <= names:
        return _two_photon(exp_id, path, adata)
    if {"first_frame", "first_frame_ch525", "first_frame_ch610"} & names:
        return _widefield(site, exp_id, path, adata)
    return NotRegistered(exp_id, "no registration", "The adata file of this experiment has no registration.")


def _two_photon(exp_id: int, path: Path, adata: Adata) -> TwoPhotonCheck:
    dx, dy = ([v.reshape(-1, 1) for v in _layers(adata, n)] for n in ("dx", "dy"))
    if not dx or len(dx) != len(dy) or len({v.size for v in (*dx, *dy)}) != 1:
        raise ValueError(f"{path.name}: the layers have different numbers of shifts")
    counts = np.ravel(np.asarray(adata["nbr_frames"], dtype=np.float64)) if "nbr_frames" in adata.variables else np.zeros(0)
    starts = np.concatenate([[0], np.cumsum(counts // len(dx))[:-1]]).astype(int).tolist() if counts.size else [0]
    log = as_cell_list(adata["registration_log"]) if "registration_log" in adata.variables else []
    return TwoPhotonCheck(exp_id, dx, dy, _layers(adata, "template"), _layers(adata, "act_map"),
                          [t if t.ndim == 2 else np.nanmean(t, axis=2) for t in _layers(adata, "template_sec")],
                          [s for s in starts if s < dx[0].size], [str(v) for v in log if np.size(v)], has_roi_activity(path))


def _widefield(site: Site, exp_id: int, path: Path, adata: Adata) -> WidefieldCheck:
    site_id = int(site.exp_info(exp_id)["site_id"])
    names = set(adata.variables)

    def pair(suffix, name, fixed_name, fixed, moving):
        tform = read_adata_tform(path, f"tform{suffix}") if f"tform{suffix}" in names else np.zeros(0)
        params = adata[f"registration_parameters{suffix}"] if f"registration_parameters{suffix}" in names else {}
        params = params if isinstance(params, dict) else MatStruct()
        value = params.get("similarity", np.nan)
        return WidPair(suffix, name, fixed_name, np.asarray(fixed), np.asarray(moving), tform if tform.size else np.eye(3),
                       str(params.get("status", "")), float(np.ravel(value)[0]) if np.size(value) else np.nan)

    endings = [""] if "first_frame" in names else [e for e in ("_ch525", "_ch610") if f"first_frame{e}" in names]
    out = WidefieldCheck(exp_id, site_id, np.asarray(adata[f"first_frame{endings[0]}"]), has_rois="ROIs" in names)
    if exp_id == site_id:
        if len(endings) == 2:
            out.pairs.append(pair("_ch_map", "ch610 onto ch525", "ch525", adata["first_frame_ch525"],
                                  np.fliplr(np.asarray(adata["first_frame_ch610"]))))
        return out
    origin = site.adata_path(site_id)
    if not origin.is_file():
        raise FileNotFoundError(f"the first experiment of the site, {site_id}, is not registered")
    first = Adata(origin)
    for e in endings:
        if f"first_frame{e}" not in first.variables:
            raise ValueError(f"the first experiment of the site, {site_id}, has no image first_frame{e}")
        out.pairs.append(pair(e, e.lstrip("_"), f"Exp {site_id}", first[f"first_frame{e}"], adata[f"first_frame{e}"]))
    return out


# ---------------------------------------------------------------------------------- jumps
def _distances(dx: Sequence[np.ndarray], dy: Sequence[np.ndarray]) -> np.ndarray:
    """Distance of each shift from the median of its layer, the larger one of both directions: ``[layers x frames]``."""
    return np.array([np.maximum(*(np.abs(np.ravel(d) - np.median(d)) for d in pair)) for pair in zip(dx, dy, strict=True)])


def jump_limit(dx: Sequence[np.ndarray], dy: Sequence[np.ndarray]) -> float:
    """A limit for :func:`find_jumps`, in pixels: 6 SD as estimated from the median distance, at least 10.

    Many frames with large jumps hardly change it, unlike the SD itself.
    """
    spread = max(float(np.median(np.abs(np.ravel(d) - np.median(d)))) for d in (*dx, *dy))
    return max(LEAST_LIMIT, float(np.ceil(_SDS * 1.4826 * spread)))


def find_jumps(dx: Sequence[np.ndarray], dy: Sequence[np.ndarray], limit: float) -> np.ndarray:
    """``[layers x frames]``, True where a shift is more than ``limit`` pixels from the median of its layer."""
    return _distances(dx, dy) > limit


def runs(marks: np.ndarray) -> np.ndarray:
    """First frame and last frame + 1 of each run of True: ``[n x 2]``."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], np.ravel(marks), [False]]).astype(np.int8)))
    return edges.reshape(-1, 2)


def replace_jumps(dx: Sequence[np.ndarray], dy: Sequence[np.ndarray], marks: np.ndarray, *, source: int | None = None,
                  layers: Iterable[int] | None = None) -> tuple[list, list, list[int]]:
    """Other shifts for the marked frames of ``layers`` (default all). Returns ``dx``, ``dy`` and the changed layers.

    Without ``source`` each run of marked frames gets the rounded mean of the shifts before and after it. With it, they
    get the shifts of that layer, moved by the usual difference between the two layers; where that layer jumps too, the mean.
    """
    new = [np.array(d, dtype=np.float64).reshape(-1, 1) for d in dx], [np.array(d, dtype=np.float64).reshape(-1, 1) for d in dy]
    if source is not None and not 0 <= source < len(dx):
        raise ValueError(f"there is no layer {source + 1}")
    changed = []
    for k in range(len(dx)) if layers is None else sorted(set(layers)):
        if not 0 <= k < len(dx) or not marks[k].any():
            continue
        if marks[k].all():
            raise ValueError(f"layer {k + 1}: every frame is a jump, choose a higher limit")
        rest = marks[k].copy()
        if source is not None and source != k:
            both, take = ~marks[k] & ~marks[source], marks[k] & ~marks[source]
            for d in new:
                usual = mround(np.median(d[k][both, 0] - d[source][both, 0])) if both.any() else 0
                d[k][take, 0] = d[source][take, 0] + usual
            rest &= marks[source]
        for a, b in runs(rest):
            for d in new:
                ends = [d[k][i, 0] for i in (a - 1, b) if 0 <= i < d[k].size]
                d[k][a:b] = mround(np.mean(ends))
        changed.append(k)
    return *new, changed


def copy_layer(dx: Sequence[np.ndarray], dy: Sequence[np.ndarray], source: int, layers: Iterable[int]) -> tuple[list, list, list[int]]:
    """All shifts of layer ``source`` for ``layers``; returns as :func:`replace_jumps`."""
    new, changed = ([np.array(d) for d in dx], [np.array(d) for d in dy]), sorted(set(layers) - {source})
    for k in changed:
        for d in new:
            d[k] = d[source].copy()
    return *new, changed


# ---------------------------------------------------------------------------------- images of the recording
def _coarse(image: np.ndarray, n: int = 4) -> np.ndarray:
    """The inner part of an image in blocks of ``n x n`` pixels."""
    h, w = image.shape
    n = n if min(h, w) >= 16 * n else 1
    inner = image[h // 10 : h - h // 10, w // 10 : w - w // 10]
    h, w = inner.shape[0] // n * n, inner.shape[1] // n * n
    return inner[:h, :w].reshape(h // n, n, w // n, n).mean(axis=(1, 3))


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    size = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / size) if size > 0 else np.nan


class RawImages:
    """Registered images from the raw files of a two-photon experiment. No file stays open."""

    def __init__(self, site: Site, check: TwoPhotonCheck):
        self.check = check
        self.source: BinFrames = open_raw(site, check.exp_id, check.dx)[0]
        self.lines: list[int] | None = None

    def _read(self, frame: int, n: int) -> tuple[int, list[np.ndarray]]:
        """Up to ``n`` frames of all layers around ``frame``, all from the same file, and the first one's number."""
        src, start = self.source, 0
        for path, count in zip(src.paths, src.counts, strict=True):
            length = count // src.n_layers
            if frame < start + length:
                break
            start += length
        first = min(max(frame - n // 2, start), max(start + length - n, start))
        n = min(n, start + length - first)
        size = src.n_layers * src.frame_shape[0] * src.frame_shape[1]
        with open(path, "rb") as fh:
            fh.seek(4 + 2 * (first - start) * size)
            data = np.frombuffer(fh.read(2 * n * size), dtype="<i2")
        if data.size != n * size:
            raise EOFError(f"{path.name} ends before frame {first + n - start}")
        data = data.reshape(n * src.n_layers, *src.frame_shape)
        return first, [data[k :: src.n_layers].transpose(1, 2, 0) for k in src.order]

    def _means(self, frame: int, n: int, dx: Sequence[np.ndarray], dy: Sequence[np.ndarray]) -> list[np.ndarray]:
        first, stacks = self._read(frame, n)
        out = []
        for s, x, y in zip(stacks, dx, dy, strict=True):
            part = slice(first, first + s.shape[2])
            out.append(shift_data(s, x[part], y[part]).mean(axis=2, dtype=np.float64))
        return out

    def images(self, frame: int, n: int = 25, dx: Sequence[np.ndarray] | None = None,
               dy: Sequence[np.ndarray] | None = None) -> list[np.ndarray]:
        """Mean of ``n`` registered frames around ``frame`` for each layer, with these shifts or the stored ones."""
        c = self.check
        if self.lines is None:  # the correction of the scan lines that is in the template
            good = np.flatnonzero(~find_jumps(c.dx, c.dy, jump_limit(c.dx, c.dy)).any(axis=0))
            some = good[np.linspace(0, good.size - 1, 5).astype(int)] if good.size else [0]
            parts = [self._means(int(f), 10, c.dx, c.dy) for f in some]
            self.lines = [line_shift_between(np.mean(p, axis=0), t) for p, t in zip(zip(*parts), c.template, strict=True)]
        out = self._means(frame, n, c.dx if dx is None else dx, c.dy if dy is None else dy)
        for image, shift in zip(out, self.lines, strict=True):
            image[0::2] = np.roll(image[0::2], shift, axis=1)
        return out

    def match(self, places: int = 120, n: int = 5, stop: Callable[[], bool] = lambda: False) -> Iterator[tuple[int, list[float]]]:
        """Correlation of the registered images with the template at up to ``places`` frames, in an order that
        covers the whole recording soon: ``(frame, one value per layer)``."""
        frames = np.unique(np.linspace(0, self.check.n_frames - 1, places).astype(int)).tolist()
        templates = [_coarse(t) for t in self.check.template]
        step, seen = max(1, 2 ** int(np.log2(max(len(frames), 1)))), set()
        while step >= 1:
            for i in range(0, len(frames), step):
                if i in seen:
                    continue
                if stop():
                    return
                seen.add(i)
                yield frames[i], [_correlation(_coarse(m), t) for m, t in zip(self.images(frames[i], n), templates, strict=True)]
            step //= 2


# ---------------------------------------------------------------------------------- widefield
class Candidate(NamedTuple):
    """A new transform that is not saved yet."""

    tform: np.ndarray
    similarity: float
    kind: str
    """``'automatic'`` or ``'manual'``."""
    frac_boundary: float


def register_again(pair: WidPair, *, frac_boundary: float = 0.1, large_shift: bool = True) -> Candidate:
    """Register the two images automatically, without the outer ``frac_boundary`` of the image on each side.

    ``large_shift``: begin at the shift that fits best (phase correlation) instead of at none, as MATLAB does. That
    finds shifts of more than about 5 pixels. The images are in the adata files: no raw data are read.
    """
    found = compute_tform(pair.moving, pair.fixed, frac_boundary=frac_boundary, initialize_translation=large_shift)
    return Candidate(found.tform, float(found.registration_parameters.similarity), "automatic", frac_boundary)


def from_points(pair: WidPair, fixed: Sequence[tuple[float, float]], moving: Sequence[tuple[float, float]],
                *, frac_boundary: float = 0.1) -> Candidate:
    """The transform that brings the points ``moving`` onto ``fixed``: at least two ``(x, y)``, 1-based, pixel centres at integers."""
    if len(fixed) < 2 or len(fixed) != len(moving):
        raise ValueError("mark at least two places in both images")
    found = compute_tform_manual(pair.moving, pair.fixed, np.asarray(moving), np.asarray(fixed), frac_boundary=frac_boundary)
    return Candidate(found.tform, float(found.similarity), "manual", frac_boundary)


def save_candidate(path: Path, suffix: str, new: Candidate) -> None:
    """Write a new transform into an adata file. ROIs in it are deleted, as MATLAB does after a manual registration."""
    save_manual_registration(path, new.tform, similarity=new.similarity, frac_boundary=new.frac_boundary, rp_string=suffix,
                             registration_type=new.kind)


def aligned(pair: WidPair, tform: np.ndarray | None, *, vessels: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """The fixed image and the moving one after ``tform`` (None: as recorded). ``vessels``: both divided by their local
    mean, which evens out the light, so that the vessels can be compared."""
    fixed, moving = pair.fixed.astype(np.float64), pair.moving.astype(np.float64)
    if vessels:
        size = max(3, int(mround(min(fixed.shape) / 20)))
        fixed, moving = (np.nan_to_num(_local_normalise(i, size), nan=1.0, posinf=1.0) for i in (fixed, moving))
    return fixed, moving if tform is None else warp_image(moving, tform, fixed.shape)


def limits(image: np.ndarray) -> tuple[float, float]:
    """Black and white for an image: its 1st and 99.5th percentile."""
    low, high = np.nanpercentile(image, (1, 99.5))
    return float(low), float(high if high > low else low + 1)


def false_color(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """``first`` in magenta and ``second`` in green, uint8 RGB: what is in both is grey or white."""
    def scaled(image):
        low, high = limits(image)
        return np.clip(255 * (np.nan_to_num(image) - low) / (high - low), 0, 255).astype(np.uint8)

    a, b = scaled(first), scaled(second)
    return np.dstack([a, b, a])


def summary(check: Any) -> tuple[str, str]:
    """A word on an experiment for the list, and its role in ``labstyle.COLOR``."""
    if isinstance(check, NotRegistered):
        return check.word, "idle"
    if isinstance(check, TwoPhotonCheck):
        n = int(find_jumps(check.dx, check.dy, jump_limit(check.dx, check.dy)).any(axis=0).sum())
        return (f"{n} jumps" if n > 1 else "1 jump", "warning") if n else ("no jumps", "ok")
    if not check.pairs:
        return "first", "text_secondary"
    worst = min(check.pairs, key=lambda p: (p.status != "FAILED", p.similarity))
    match = "" if np.isnan(worst.similarity) else f" {worst.similarity:.2f}"
    return ("failed" + match, "error") if worst.status == "FAILED" else ("match" + match if match else "registered", "ok")
