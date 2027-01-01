"""What the window Check registration shows and calculates (no Qt).

Two-photon: the shifts of an experiment (:class:`TwoPhotonCheck`), the frames in which they jump, a better
registration (:func:`suggest`, :func:`register_robust`), and the registered images at any place of the recording (:class:`RawImages`). Widefield: the pairs of
images that a transform connects (:class:`WidPair`) and new transforms for them (:class:`Candidate`).
Frames and layers are 0-based. New in Python; it takes the place of the figures of calliope
``21_Analysis/check_registration.m`` and ``04_Calliope/check_registration_widefield.m``.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from scipy.ndimage import binary_dilation, uniform_filter

from .._matlab import mround
from ..data._recording import line_shift_between
from ..io import Adata, MatStruct, history_text, read_history
from ..projmeta._struct import as_cell_list
from ..twophoton import (
    Averaging,
    RobustPlan,
    plan_robust_registration,
    robust_shifts,
    save_correct_dxdy_results,
)
from ..twophoton._robust import Stopped
from ..twophoton._streaming import BinFrames
from ..viewers import save_manual_registration
from ..widefield import compute_tform, compute_tform_manual, registration_similarity, warp_image
from ..widefield._frames import shift_data
from ._session import text_of
from ._site import Site
from ._twophoton import has_roi_activity, open_raw, with_shifts
from ._widefield import read_adata_tform

__all__ = [
    "Candidate",
    "Entry",
    "NewRegistration",
    "NotRegistered",
    "RawImages",
    "Suggestion",
    "TwoPhotonCheck",
    "WidPair",
    "WidefieldCheck",
    "aligned",
    "averaging_text",
    "doubts",
    "false_color",
    "find_jumps",
    "from_points",
    "jump_limit",
    "limits",
    "load_check",
    "register_again",
    "register_robust",
    "runs",
    "save_candidate",
    "save_registration",
    "site_entries",
    "suggest",
    "summary",
]

LEAST_LIMIT, LARGEST_LIMIT = 10.0, 20.0
"""Smallest and largest limit for a jump that :func:`jump_limit` proposes, in pixels."""
_SDS = 6.0
OFF = 5
"""Pixels by which a saved shift may differ from the new one before it counts as wrong. Single images are not placed more exactly:
in recordings with a good registration about 1 to 4 % of the frames differ by more than 3 pixels, hardly any by more than 5."""
MANY_OFF, MANY_JUMPS = 0.01, 0.001
"""Parts of the frames of a layer that may be wrong, or jump, in a good registration."""
TOO_DIM = 0.5
"""No fix is suggested if the halves of fewer images agree."""
STRETCH = 50
AROUND, MOST_PLACES = 10, 200
"""Frames before and after a jump, and places with jumps, that are compared with the new shifts. If there are more places, these are
spread over all of them, and the other jumps count as wrong if most of those in a layer were."""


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
    """What was done to the adata file, oldest first."""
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
    even: tuple[np.ndarray, np.ndarray] | None = None
    """``fixed`` and ``moving`` with the light evened out, once :func:`aligned` has calculated them."""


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
    return TwoPhotonCheck(exp_id, dx, dy, _layers(adata, "template"), _layers(adata, "act_map"),
                          [t if t.ndim == 2 else np.nanmean(t, axis=2) for t in _layers(adata, "template_sec")],
                          [s for s in starts if s < dx[0].size], [history_text(e) for e in read_history(path)], has_roi_activity(path))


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
    """A limit for :func:`find_jumps`, in pixels: 6 SD as estimated from the median distance, but from 10 to 20.

    Many frames with large jumps hardly change it, unlike the SD itself. If most frames are at random places, as in dim images,
    the largest limit still finds them.
    """
    spread = max(float(np.median(np.abs(np.ravel(d) - np.median(d)))) for d in (*dx, *dy))
    return float(np.clip(np.ceil(_SDS * 1.4826 * spread), LEAST_LIMIT, LARGEST_LIMIT))


def find_jumps(dx: Sequence[np.ndarray], dy: Sequence[np.ndarray], limit: float) -> np.ndarray:
    """``[layers x frames]``, True where a shift is more than ``limit`` pixels from the median of its layer."""
    return _distances(dx, dy) > limit


def jump_words(jumps: Sequence[int]) -> list[str]:
    """How many frames jump, a line for each layer with jumps. ``jumps``: their number in each layer."""
    return [f"Layer {k + 1}: " + ("1 frame jumps" if n == 1 else f"{n} frames jump") for k, n in enumerate(jumps) if n]


def runs(marks: np.ndarray) -> np.ndarray:
    """First frame and last frame + 1 of each run of True: ``[n x 2]``."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], np.ravel(marks), [False]]).astype(np.int8)))
    return edges.reshape(-1, 2)


# ---------------------------------------------------------------------------------- a better registration
class Suggestion(NamedTuple):
    """What :func:`suggest` found out about a two-photon registration."""

    kind: str
    """``'good'``: nothing to fix; ``'fix'``: a better registration is likely; ``'dim'``: the images say too little."""
    text: str
    """Why, what would be done, and its price, for the user."""
    plan: RobustPlan


class NewRegistration(NamedTuple):
    """A registration that is not saved yet."""

    dx: list[np.ndarray]
    dy: list[np.ndarray]
    images: MatStruct
    """What :func:`calliopy.twophoton.save_correct_dxdy_results` takes: shifts, templates, activity maps."""
    averaging: Averaging
    match: np.ndarray
    """Mean correlation of the registered images with their template, ``[old, new] x [layers]``."""
    matches: tuple[dict[int, list[float]], dict[int, list[float]]]
    """What ``match`` is the mean of: at some frames one value per layer, for the old and the new registration."""


def averaging_text(averaging: Averaging) -> str:
    """The name of an averaging in a list."""
    parts = [*(["all layers"] if averaging.layers else []), *([f"{averaging.frames} frames"] if averaging.frames > 1 else [])]
    return "Average of " + " and ".join(parts) if parts else "Every image by itself"


def suggest(site: Site, check: TwoPhotonCheck, *, source: BinFrames | None = None, stop: Callable[[], bool] = lambda: False,
            progress: Callable[[float], None] = lambda _: None) -> Suggestion:
    """Compare the saved shifts with those of :func:`calliopy.twophoton.robust_shifts` in pieces of the recording.

    ``source``: the raw files, if they are open already."""
    if source is None:
        source = open_raw(site, check.exp_id, check.dx, "to look for a fix")[0]
    plan = plan_robust_registration(source, stop=stop, progress=lambda f: progress(0.7 * f))
    agreement = plan.agreement[plan.averaging]
    if agreement < TOO_DIM:
        return Suggestion("dim", "The images are too dim to register: the two halves of an image do not agree on where it belongs, "
                                 "also if all layers and many frames are averaged. Use only what you can see in the images.", plan)
    length = min(STRETCH, source.n_frames)

    def difference(a: int, b: int) -> np.ndarray:  # [layers x frames x 2]
        part = robust_shifts(source, plan, frames=(a, b), stop=stop)
        return np.stack([np.hstack([x[a:b] - u, y[a:b] - v]) for x, y, u, v in zip(check.dx, check.dy, part.dx, part.dy, strict=True)])

    marks = find_jumps(check.dx, check.dy, jump_limit(check.dx, check.dy))
    near = binary_dilation(marks.any(axis=0), iterations=AROUND) if marks.any() else marks[0]
    at_jumps = [(a, min(a + STRETCH, int(end))) for first, end in runs(near) for a in range(int(first), int(end), STRETCH)]
    if len(at_jumps) > MOST_PLACES:
        at_jumps = [at_jumps[i] for i in np.linspace(0, len(at_jumps) - 1, MOST_PLACES).astype(int)]
    steps, apart = len(plan.places) + len(at_jumps), []
    for i, a in enumerate(plan.places):
        progress(0.7 + 0.3 * i / steps)
        apart.append(difference(int(a), int(a) + length))
    apart = np.concatenate(apart, axis=1)
    place = np.median(apart, axis=1, keepdims=True)
    apart = np.abs(apart - place).max(axis=2)
    off = (apart > OFF).mean(axis=1)
    found, seen = marks.copy(), np.zeros(marks.shape[1], dtype=bool)
    for i, (a, b) in enumerate(at_jumps, len(plan.places)):  # the brain can really move that far: then the new shifts jump too
        progress(0.7 + 0.3 * i / steps)
        marks[:, a:b] &= np.abs(difference(a, b) - place).max(axis=2) > OFF
        seen[a:b] = True
    marks[:, ~seen] &= (marks[:, seen].sum(axis=1) > found[:, seen].sum(axis=1) / 2)[:, None]
    jumps = marks.sum(axis=1)
    bad = [k for k in range(check.n_layers) if off[k] > MANY_OFF or jumps[k] > MANY_JUMPS * marks.shape[1]]
    if not bad:
        return Suggestion("good", f"The saved registration is good: in {apart[0].size} frames from the whole recording, a second, "
                                  "independent one finds the same shifts.", plan)
    why = [f"Layer {k + 1}: " + ", ".join([*(["1 frame jumps" if jumps[k] == 1 else f"{jumps[k]} frames jump"] if jumps[k] else []),
                                          *([f"about {off[k]:.0%} of the frames are off by more than {OFF} px"] if off[k] > MANY_OFF else [])])
           for k in bad]
    how = "Suggested: register again with a template from the whole recording and without jumps."
    a, price = plan.averaging, []
    if a.layers:
        price.append("all layers get the same shifts")
    if a.frames > 1:
        price.append(f"movement faster than about {a.frames} frames is not corrected")
    if price:
        how += f" The images are dim, so the {averaging_text(a).lower()} is used. The price: " + ", and ".join(price) + "."
    if not plan.reliable:
        how += f" Even so, only {agreement:.0%} of the test images give a clear answer: look closely at the result."
    return Suggestion("fix", "\n".join([*why, how]), plan)


def register_robust(site: Site, check: TwoPhotonCheck, plan: RobustPlan, averaging: Averaging | None = None, *,
                    progress: Callable[[float], None] = lambda _: None, stop: Callable[[], bool] = lambda: False) -> NewRegistration:
    """Calculate a new registration of the whole recording. Nothing is written."""
    opened = open_raw(site, check.exp_id, check.dx, "to calculate a new registration")
    source = opened[0]
    averaging = plan.averaging if averaging is None else averaging
    dx, dy = robust_shifts(source, plan, averaging=averaging, like=(check.dx, check.dy), progress=lambda f: progress(0.6 * f), stop=stop)
    images = with_shifts(site, check.exp_id, dx, dy, range(check.n_layers), opened)
    progress(0.95)
    matches = []
    for x, y, t in ((check.dx, check.dy, check.template), (dx, dy, images["template"])):
        raw = RawImages(site, replace(check, dx=x, dy=y, template=t), source)
        matches.append(dict(raw.match(places=80, stop=stop)))
    match = np.array([np.nanmean(list(m.values()), axis=0) for m in matches])
    return NewRegistration(dx, dy, images, averaging, match, tuple(matches))


def save_registration(path: Path, new: NewRegistration) -> None:
    """Write a new two-photon registration into the adata file. ROIs stay as they are."""
    a = new.averaging
    save_correct_dxdy_results(path, new.images, step="Fix registration, smooth path",
                              settings={"all_layers_together": bool(a.layers), "frames_averaged": a.frames})


def doubts(new: NewRegistration, plan: RobustPlan) -> str:
    """Why a new two-photon registration should not be taken before a person has looked at it; empty if it holds up.

    Nothing here compares it with the old one only: the halves of the images have to agree, the layers, each registered by itself,
    have to move together, and the images must not fit the template worse than before.
    """
    if not plan.reliable:
        return f"only {plan.agreement[plan.averaging]:.0%} of the test images give a clear answer"
    worse = [k + 1 for k, (old, now) in enumerate(zip(*new.match, strict=True)) if not now >= old - 0.01]
    if worse:
        return f"the images of layer {', '.join(map(str, worse))} fit worse than before"
    if len(new.dx) == 1 or new.averaging.layers:  # no layers to compare
        jumps = find_jumps(new.dx, new.dy, jump_limit(new.dx, new.dy)).any(axis=0)
        return f"{jumps.sum()} frames jump" if jumps.mean() > MANY_JUMPS else ""
    moves = np.stack([np.hstack([x, y]) for x, y in zip(new.dx, new.dy, strict=True)])  # [layers x frames x 2]
    moves = moves - np.median(moves, axis=1, keepdims=True)
    apart = np.stack([np.abs(m - np.median(np.delete(moves, k, axis=0), axis=0)).max(axis=1) for k, m in enumerate(moves)])
    part = (apart > OFF).mean(axis=1).max()
    return f"the layers do not move together in {part:.0%} of the frames" if part > MANY_OFF else ""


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

    def __init__(self, site: Site, check: TwoPhotonCheck, source: BinFrames | None = None, purpose: str = "to show images of it"):
        self.check = check
        self.source = open_raw(site, check.exp_id, check.dx, purpose)[0] if source is None else source
        self.lines: list[int] | None = None

    def _read(self, frame: int, n: int) -> tuple[int, list[np.ndarray]]:
        """Up to ``n`` frames of all layers around ``frame``, and the first one's number."""
        first = max(0, min(frame - n // 2, self.source.n_frames - n))
        n = min(n, self.source.n_frames)
        return first, self.source.read(first, n)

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

    def match(self, places: int = 120, n: int = 5, stop: Callable[[], bool] = lambda: False,
              known: Collection[int] = ()) -> Iterator[tuple[int, list[float]]]:
        """Correlation of the registered images with the template at up to ``places`` frames, in an order that
        covers the whole recording soon: ``(frame, one value per layer)``. The frames in ``known`` are left out."""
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
                if frames[i] in known:
                    continue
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


def register_again(pair: WidPair, *, stop: Callable[[], bool] = lambda: False) -> Candidate:
    """Register the two images automatically in several ways, and return the one after which they are most alike.

    The outer 10, 20 or 30 % of the image are left out at each side, which helps if the border is dark or the head bar is in the
    image, and it begins at no shift, as MATLAB does, or at the shift that fits best (phase correlation), which finds shifts of more
    than about 5 pixels. The images are in the adata files: no raw data are read. ``stop`` is asked before each way; if it says
    so, this raises ``Stopped``.
    """
    found = []
    for frac in (0.1, 0.2, 0.3):
        for large_shift in (True, False):
            if stop():
                raise Stopped
            tform = compute_tform(pair.moving, pair.fixed, frac_boundary=frac, initialize_translation=large_shift).tform
            found.append((registration_similarity(pair.moving, pair.fixed, tform, 0.2), -frac, large_shift, tform))
    _, frac, _, tform = max(found, key=lambda f: f[:3])
    return Candidate(tform, float(registration_similarity(pair.moving, pair.fixed, tform, 0.1)), "automatic", -frac)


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


def _even_out(image: np.ndarray, size: int) -> np.ndarray:
    """An image divided by its mean in squares of ``size`` pixels, 1 where that is 0."""
    mean = uniform_filter(image, size, mode="nearest")
    return np.divide(image, mean, out=np.ones_like(image), where=mean > 0)


def aligned(pair: WidPair, tform: np.ndarray | None, *, vessels: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """The fixed image and the moving one after ``tform`` (None: as recorded). ``vessels``: both divided by their local
    mean, which evens out the light, so that the vessels can be compared. For the screen only: the registration has its own."""
    fixed, moving = pair.fixed.astype(np.float64), pair.moving.astype(np.float64)
    if vessels:
        if pair.even is None:
            size = max(3, int(mround(min(fixed.shape) / 20)))
            pair.even = _even_out(fixed, size), _even_out(moving, size)
        fixed, moving = pair.even
    return fixed, moving if tform is None else warp_image(moving, tform, fixed.shape)


def limits(image: np.ndarray) -> tuple[float, float]:
    """Black and white for an image: its 1st and 99.5th percentile."""
    low, high = np.nanpercentile(image, (1, 99.5))
    return float(low), float(high if high > low else low + 1)


def false_color(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """``first`` in magenta and ``second`` in green, uint8 RGB: what is in both is grey or white."""
    def scaled(image):
        h, w = image.shape
        low, high = limits(image[h // 8 : h - h // 8, w // 8 : w - w // 8])  # not the empty border after a shift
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
