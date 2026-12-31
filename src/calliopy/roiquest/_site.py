"""The cells of a two-photon site on all of its days, without a window. New in Python.

:class:`SiteCells` holds the images of every experiment of a site and one list of cells for each layer. A cell has a place in
every experiment, so cell ``k`` is the same cell in all files. It can be marked as not there in an experiment; the file then
has the ROI field ``present`` = 0 and its activity is NaN. ``doubtful`` = 1 says that a person should still look whether it is the
same cell. Files without these fields are read as 1 and 0.

Files with two channels have one list of cells for both, because they have the same registration. The ROI field ``channel`` (1 or 2, missing = 1)
says on which one a cell was selected; that one is used to follow it.

Nothing here needs a person: :func:`select_automatically` finds the cells of a new site and follows them.

Positions are 0-based ``(row, column)`` pixels; what is stored in the files keeps MATLAB's 1-based indices.
"""

from __future__ import annotations

import dataclasses
import itertools
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from scipy.spatial import KDTree

from calliopy.io import MatStruct, load_mat
from calliopy.protect import check_write
from calliopy.rois import valid_area
from calliopy.rois._cells import (
    CellCandidates,
    find_cells,
    outline_at,
    pixel_shape,
    typical_diameter,
)
from calliopy.rois._days import DayMap
from calliopy.rois._roi import _cell_row, _struct_array

from ._load import _cells, _has_var, _struct_items, _var, var_names

__all__ = ["Cell", "Experiment", "SiteCells", "SiteProblem", "read_site", "select_automatically"]

log = logging.getLogger("calliopy.roiquest")

LEAST_SIMILAR = 0.6
"""Correlation of the surround of a cell with that on the first day, below which a person should look."""
LEAST_CONTRAST = 0.15
"""The same for its brightness against the ring around it, as a part of that on the first day."""
MOST_STEP = 0.1
"""The same for its movement against the tissue around it, in diameters: above this."""
ODD_SHIFT, NEIGHBOURS = 0.3, 8
"""A movement since the first day that differs by more than this many diameters from that of this many nearest cells is shown as unusual."""
GONE = 0.15
"""With less than this part of its contrast, a cell is marked as perhaps gone. Only a person says that it is not there."""
LIKELY = 0.3
"""Suggested cells that are at least this likely are taken when nobody chooses."""
USUAL_DIAMETER = 0.033
"""Diameter of a cell by the height of the image, until there are cells to measure."""
MIN_PIXELS = 20
_TRACES = ("activity", "activity_fissa_corrected")
_OWN = ("indices", "shift", "type", "present", "doubtful", "channel", *_TRACES)


class SiteProblem(RuntimeError):
    """The site cannot be opened or saved like this; the text says why."""


@dataclass(frozen=True, eq=False)
class Cell:
    """A cell in all experiments. Never changed: an edit puts a new one into the list, so that it can be undone."""

    pixels: tuple[np.ndarray, ...]
    """Per experiment its 0-based ``(n, 2)`` pixels; they can lie outside of the image."""
    here: tuple[bool, ...]
    """Per experiment whether the cell can be seen there."""
    match: tuple[float, ...]
    """Per experiment how surely it is the same cell: below 1 a person should look. Infinite where a person or a file says so."""
    faint: tuple[bool, ...]
    """Per experiment whether it can hardly be seen there: perhaps it is gone. Not in the files."""
    checked: bool = False
    """A person has looked at all days."""
    tag: float = 0.0
    channel: int = 0
    """The channel (0-based) on whose images it was selected; its pixels are for both."""
    key: int = field(default_factory=itertools.count().__next__)
    """Stays the same when the cell is changed."""

    def center(self, e: int) -> np.ndarray:
        return self.pixels[e].mean(0)

    @property
    def everywhere(self) -> bool:
        return all(self.here)

    def doubts(self) -> tuple[bool, ...]:
        """Per experiment whether a person should look."""
        if self.checked:
            return (False,) * len(self.here)
        return tuple(m < 1 for m in self.match)

    def changed(self, e: int, **values: Any) -> Cell:
        """The cell with other values for experiment ``e``."""
        return dataclasses.replace(self, **{k: (*getattr(self, k)[:e], v, *getattr(self, k)[e + 1 :]) for k, v in values.items()})


@dataclass
class Experiment:
    """One recording of the site."""

    exp_id: int
    path: Path
    template: list[np.ndarray]
    act_map: list[np.ndarray]
    valid: np.ndarray
    """``(H, W, layers)`` pixels that have data in every frame."""
    stored: list[list[Mapping[str, Any]]]
    """Per layer the ROIs of the file, without their traces."""
    saved: list[list[Cell]] = field(default_factory=list)
    """The cells of ``stored``, in the same order."""
    has_activity: bool = False
    follows: bool = False
    """The file had no ROIs that can be used: the cells are placed here by following them."""
    replaces: bool = False
    """The file has ROIs, but they are not those of the other files."""
    written: int = 0
    """When the file was changed last."""
    second: tuple[list[np.ndarray], list[np.ndarray]] | None = None
    """``template`` and ``act_map`` of the second channel, which has the same registration; None if the file has none."""
    indices: list[list[list[float]]] = field(default_factory=list)
    """The pixels of the ROIs in the file, to see whether something else has changed them."""


class Shifts(NamedTuple):
    """Movement of the cells of a layer since the first day."""

    which: list[int]
    """Indices of the cells: those that are there on both days, and those to check."""
    place: np.ndarray
    """``(n, 2)`` rows and columns: where they are."""
    by: np.ndarray
    """``(n, 2)`` rows and columns: their movement, less the median of all cells."""
    odd: np.ndarray
    """``(n,)`` booleans: it differs from that of the nearest cells by more than ``ODD_SHIFT`` diameters."""


@dataclass
class SiteCells:
    """All experiments of a site and their cells. Every change can be undone."""

    experiments: list[Experiment]
    cells: list[list[Cell]]
    """Per layer."""
    diameter: float = 0.0
    messages: list[str] = field(default_factory=list)
    """What the user has to know about the files."""
    left_out: list[tuple[int, str]] = field(default_factory=list)
    """Experiments of the site that are not shown, and why."""

    def __post_init__(self) -> None:
        self.pixel = pixel_shape(self.shape)
        if not self.diameter:
            found = [c.pixels[self.first] for layer in self.cells for c in layer]
            self.diameter = typical_diameter(found, self.pixel) or USUAL_DIAMETER * self.shape[0]
        self.channel = 0
        """The channel (0-based) on whose images cells are suggested, outlined and followed."""
        self._maps: dict[tuple[int, int, int, int], DayMap] = {}
        self._undo: list[list[list[Cell]]] = []
        self._redo: list[list[list[Cell]]] = []

    # ------------------------------------------------------------------ facts
    @property
    def shape(self) -> tuple[int, int]:
        return self.experiments[0].template[0].shape[:2]

    @property
    def n_layers(self) -> int:
        return len(self.cells)

    @property
    def n_channels(self) -> int:
        """2 if every experiment has images of a second channel."""
        return 2 if all(e.second is not None for e in self.experiments) else 1

    @property
    def first(self) -> int:
        """The experiment from which cells are followed: the first with ROIs in its file, else the first."""
        return next((k for k, e in enumerate(self.experiments) if not e.follows), 0)

    @property
    def unsaved(self) -> bool:
        return bool(self.to_save())

    def counts(self) -> tuple[int, int]:
        """Cells that are there in all experiments, and those that are not."""
        every = [c.everywhere for layer in self.cells for c in layer]
        return sum(every), len(every) - sum(every)

    def visible(self, pixels: np.ndarray, e: int, z: int) -> np.ndarray:
        """The pixels that have data in this experiment."""
        inside = ((pixels >= 0) & (pixels < self.shape)).all(1)
        px = pixels[inside]
        return px[self.experiments[e].valid[px[:, 0], px[:, 1], z]]

    def taken(self, e: int, z: int, without: Iterable[int] = ()) -> np.ndarray:
        """Boolean ``(H, W)``: pixels of cells."""
        out, skip = np.zeros(self.shape, bool), set(without)
        for k, cell in enumerate(self.cells[z]):
            if k not in skip:
                px = self.visible(cell.pixels[e], e, z)
                out[px[:, 0], px[:, 1]] = True
        return out

    def cell_at(self, e: int, z: int, row: float, column: float) -> int | None:
        """Index of the cell at a place."""
        at = (int(np.floor(row + 0.5)), int(np.floor(column + 0.5)))
        for k in reversed(range(len(self.cells[z]))):
            if (self.cells[z][k].pixels[e] == at).all(1).any():
                return k
        return None

    def shifts(self, z: int, e: int) -> Shifts:
        """How the cells of a layer have moved in experiment ``e`` since the first day, without the movement that they have in common."""
        which = [k for k, c in enumerate(self.cells[z]) if (c.here[0] and c.here[e]) or c.doubts()[e]]
        start = np.array([self.cells[z][k].center(0) for k in which]).reshape(-1, 2)
        end = np.array([self.cells[z][k].center(e) for k in which]).reshape(-1, 2)
        by = end - start
        if len(by):
            by = by - np.median(by, axis=0)  # not the mean: one cell far off would move all others
        size = (1, self.pixel)
        n = min(NEIGHBOURS + 1, len(which))
        if n < 4:
            around = np.zeros_like(by)
        else:
            near = KDTree(start * size).query(start * size, n)[1][:, 1:]
            around = np.median(by[near], axis=1)
        return Shifts(which, end, by, np.hypot(*((by - around) * size).T) > ODD_SHIFT * self.diameter)

    # ------------------------------------------------------------------ changes
    def _copy(self) -> list[list[Cell]]:
        return [list(layer) for layer in self.cells]

    def _change(self, z: int, layer: list[Cell]) -> None:
        self._undo.append(self._copy())
        self._redo.clear()
        self.cells[z] = layer

    def undo(self) -> bool:
        """Take back the last change; False if there is none."""
        return self._travel(self._undo, self._redo)

    def redo(self) -> bool:
        return self._travel(self._redo, self._undo)

    def _travel(self, here: list, there: list) -> bool:
        if not here:
            return False
        there.append(self._copy())
        self.cells = here.pop()
        return True

    def day_map(self, z: int, ref: int, e: int, channel: int | None = None) -> DayMap:
        """The deformation of a layer from one experiment to another. Takes a second when it is needed first."""
        channel = self.channel if channel is None else channel
        key = (z, ref, e, channel)
        if key not in self._maps:
            self._maps[key] = DayMap(self.images(ref, z, channel)[0], self.images(e, z, channel)[0],
                                     diameter=self.diameter, pixel=self.pixel)
        return self._maps[key]

    def placed(self, z: int, ref: int, outlines: Sequence[np.ndarray], to: Iterable[int] | None = None,
               base: Sequence[Cell] | None = None, channel: int | None = None) -> list[Cell]:
        """Cells with these pixels in experiment ``ref``, found in the experiments ``to`` (all others if None).

        ``base``: the same cells as they are; what is not in ``to`` stays. ``channel``: whose images are used, else ``self.channel``. Nothing is changed, so this can run in a thread.
        """
        n, channel = len(self.experiments), self.channel if channel is None else channel
        targets = [e for e in range(n) if e != ref] if to is None else [e for e in to if e != ref]
        out = list(base) if base is not None else [
            Cell((px,) * n, (True,) * n, (np.inf,) * n, (False,) * n, channel=channel) for px in outlines]
        if not out:
            return out
        centers = np.array([px.mean(0) for px in outlines])
        for e in targets:
            found = self.day_map(z, ref, e, channel).follow(centers)
            step = np.hypot(*((found.displacement - found.surround) * (1, self.pixel)).T) / self.diameter
            contrast = found.contrast[:, 1] / np.maximum(found.contrast[:, 0], 0.1)
            match = np.min([found.similarity / LEAST_SIMILAR, contrast / LEAST_CONTRAST, MOST_STEP / np.maximum(step, 1e-3)], axis=0)
            for k, px in enumerate(outlines):
                moved = px + np.round(found.displacement[k]).astype(int)
                if len(self.visible(moved, e, z)) < max(0.5 * len(px), 1):  # it left the image: no question
                    out[k] = out[k].changed(e, pixels=moved, here=False, match=np.inf)
                else:
                    out[k] = out[k].changed(e, pixels=moved, faint=bool(contrast[k] < GONE), match=float(match[k]))
        return out

    def add(self, z: int, cells: Sequence[Cell]) -> list[int]:
        """Add cells made by :meth:`placed`; their indices."""
        before = len(self.cells[z])
        if cells:
            self._change(z, [*self.cells[z], *cells])
        return list(range(before, len(self.cells[z])))

    def images(self, e: int, z: int, channel: int | None = None) -> list[np.ndarray]:
        """The mean image of a layer, and its activity map if the file has one. ``channel``: 0 or 1, else ``self.channel``."""
        exp = self.experiments[e]
        mean, act = exp.second if (self.channel if channel is None else channel) == 1 and exp.second is not None else (exp.template, exp.act_map)
        return [mean[z], *([act[z]] if len(act) > z and np.shape(act[z]) == self.shape else [])]

    def outline(self, e: int, z: int, row: float, column: float, also: Sequence[np.ndarray] = ()) -> np.ndarray | None:
        """The pixels of the cell at a place that is no cell yet, by the mean image and the activity map together.

        A person says that there is a cell: where no outline fits, it is a disk of the usual size. None if there is no room for one,
        beside the other cells and those in ``also``.
        """
        taken = self.taken(e, z)
        for px in also:
            px = self.visible(px, e, z)
            taken[px[:, 0], px[:, 1]] = True
        free = ~taken & self.experiments[e].valid[:, :, z]
        at = np.floor([row + 0.5, column + 0.5]).astype(int)
        if not ((at >= 0) & (at < self.shape)).all() or not free[tuple(at)]:
            return None
        px = outline_at(self.images(e, z), row, column, diameter=self.diameter, pixel=self.pixel, taken=~free)
        if len(px) < MIN_PIXELS or not (px == at).all(1).any():
            r, c = np.ogrid[: self.shape[0], : self.shape[1]]
            px = np.argwhere(((r - row) ** 2 + ((c - column) * self.pixel) ** 2 <= (self.diameter / 2) ** 2) & free)
        return px if len(px) >= MIN_PIXELS else None

    def traces(self, e: int, z: int, which: Iterable[int]) -> dict[int, np.ndarray]:
        """The activity of cells as it is in the file; without those that have none. Reads the file."""
        exp = self.experiments[e]
        if not exp.has_activity:
            return {}
        number = {c.key: k for k, c in enumerate(exp.saved[z])} if exp.saved else {}
        stored = _layers_of(load_mat(exp.path, [_var(var_names(exp.path), "ROIs")]), self.n_layers)[z]
        found = {k: np.ravel(stored[number[key]].get("activity", ())) for k in which if (key := self.cells[z][k].key) in number}
        return {k: v for k, v in found.items() if np.isfinite(v).any()}

    def suggest(self, z: int, e: int | None = None) -> CellCandidates:
        """Cells that are not in the list yet, the most likely first. Nothing is changed, so this can run in a thread."""
        k = self.first if e is None else e
        exp, images = self.experiments[k], self.images(k, z)
        return find_cells(images[0], images[1] if len(images) > 1 else None, pixel=self.pixel,
                          taken=self.taken(k, z), valid=exp.valid[:, :, z], min_pixels=MIN_PIXELS)

    def delete(self, z: int, which: Iterable[int]) -> None:
        """Delete cells in all experiments."""
        gone = set(which)
        if gone:
            self._change(z, [c for k, c in enumerate(self.cells[z]) if k not in gone])

    def _edit(self, z: int, which: Iterable[int], fn: Callable[[Cell], Cell]) -> None:
        chosen = set(which)
        if chosen:
            self._change(z, [fn(c) if k in chosen else c for k, c in enumerate(self.cells[z])])

    def set_here(self, z: int, which: Iterable[int], e: int, here: bool) -> None:
        """Mark cells as there or not there in one experiment."""
        self._edit(z, which, lambda c: c.changed(e, here=here, match=np.inf))

    def set_checked(self, z: int, which: Iterable[int], checked: bool = True) -> None:
        self._edit(z, which, lambda c: dataclasses.replace(c, checked=checked))

    def set_tag(self, z: int, which: Iterable[int], tag: float) -> None:
        self._edit(z, which, lambda c: dataclasses.replace(c, tag=float(tag)))

    def move(self, z: int, k: int, e: int, row: float, column: float) -> None:
        """Put the middle of a cell at a place in one experiment."""
        cell = self.cells[z][k]
        by = np.round(np.array([row, column]) - cell.center(e)).astype(int)
        self._edit(z, [k], lambda c: c.changed(e, pixels=c.pixels[e] + by, here=True, match=np.inf))

    def shift(self, z: int, which: Iterable[int], e: int, by: tuple[int, int]) -> None:
        """Move cells by pixels in one experiment."""
        self._edit(z, which, lambda c: c.changed(e, pixels=c.pixels[e] + np.array(by), here=True, match=np.inf))

    def resize(self, z: int, k: int, by: int) -> None:
        """Make a cell larger or smaller by ``by`` rows of pixels at its edge, in all experiments."""
        from scipy import ndimage as ndi

        cell = self.cells[z][k]
        px = cell.pixels[self.first]
        low = px.min(0) - abs(by) - 1
        mask = np.zeros(px.max(0) - low + abs(by) + 2, bool)
        mask[tuple((px - low).T)] = True
        far = ndi.distance_transform_edt(~mask if by > 0 else mask, sampling=(1, self.pixel))
        new = np.argwhere(mask | (far <= by) if by > 0 else far > -by) + low
        if len(new) >= MIN_PIXELS:
            offsets = [np.round(p.mean(0) - px.mean(0)).astype(int) for p in cell.pixels]
            self._edit(z, [k], lambda c: dataclasses.replace(c, pixels=tuple(new + o for o in offsets)))

    # ------------------------------------------------------------------ files
    def _same(self, e: int) -> bool:
        """Whether the file of an experiment already says this."""
        exp = self.experiments[e]
        if exp.follows:
            return not exp.replaces and not any(self.cells)
        return all(len(now) == len(old) and all(self._same_place(a, b, e) and (a.tag, a.here[e], a.doubts()[e]) == (b.tag, b.here[e], b.doubts()[e])
                                                for a, b in zip(now, old, strict=True))
                   for now, old in zip(self.cells, exp.saved, strict=True))

    @staticmethod
    def _same_place(a: Cell, b: Cell, e: int) -> bool:
        return a is b or (a.key == b.key and np.array_equal(a.pixels[e], b.pixels[e]))

    def to_save(self) -> list[int]:
        """The experiments whose files have to be written."""
        return [e for e in range(len(self.experiments)) if not self._same(e)]

    def loses_activity(self, e: int) -> bool:
        """Whether the activity in the file does not fit any more, so that it has to be calculated again.

        It stays when cells were only deleted, tagged, or marked as not there.
        """
        exp = self.experiments[e]
        if not exp.has_activity:
            return False
        for layer, saved in zip(self.cells, exp.saved, strict=True):
            before = {c.key: c for c in saved}
            for c in layer:
                old = before.get(c.key)
                if old is None or not self._same_place(c, old, e) or (c.here[e] and not old.here[e]):
                    return True
        return False

    def look_again(self) -> None:
        """Read the ROIs of files that something else has changed since, for example a calculation of the activity.

        Raises
        ------
        SiteProblem
            A file has other ROIs now.
        """
        for exp in self.experiments:
            if exp.path.stat().st_mtime_ns == exp.written:
                continue
            new = read_experiment(exp.exp_id, exp.path)
            if new.indices != exp.indices:
                raise SiteProblem(f"The ROIs of exp {exp.exp_id} were changed by something else since they were opened here. "
                                  "Open the site again.")
            exp.written, exp.has_activity = new.written, new.has_activity
            if exp.saved:
                exp.stored = new.stored

    def _variables(self, e: int) -> dict[str, Any]:
        """``ROIs`` and ``ROItrans`` of one experiment."""
        exp = self.experiments[e]
        keep = exp.has_activity and not self.loses_activity(e)
        traces = _layers_of(load_mat(exp.path, [_var(var_names(exp.path), "ROIs")]), self.n_layers) if keep else None
        rois, trans = [], []
        for z, layer in enumerate(self.cells):
            moved = [c.center(e) - c.center(self.first) for c in layer]
            common = np.round(np.median(moved, axis=0)) if moved else np.zeros(2)
            trans.append(np.array([[common[0]], [common[1]], [0.0]]))
            items, number = [], {c.key: k for k, c in enumerate(exp.saved[z])} if exp.saved else {}
            for c, by in zip(layer, moved, strict=True):
                px = self.visible(c.pixels[e], e, z)
                old = exp.stored[z][number[c.key]] if c.key in number else {}
                index = np.sort(px[:, 0] + px[:, 1] * self.shape[0]) + 1.0
                roi = MatStruct(indices=index.reshape(-1, 1), shift=(np.round(by) - common).reshape(1, 2), type=float(c.tag),
                                present=float(c.here[e]), doubtful=float(c.doubts()[e]))
                if self.n_channels > 1:
                    roi["channel"] = c.channel + 1.0
                roi.update({k: v for k, v in old.items() if k not in _OWN})
                if traces is not None:
                    source = traces[z][number[c.key]]
                    for name in _TRACES:
                        if name in source:
                            values = np.asarray(source[name])
                            roi[name] = values if c.here[e] else np.full(values.shape, np.nan)
                items.append(roi)
            names = list(dict.fromkeys(n for roi in items for n in roi))
            rois.append(_struct_array([MatStruct((n, roi.get(n, np.zeros((0, 0)))) for n in names) for roi in items])
                        if items else np.zeros((0, 0)))
        return {"ROIs": _cell_row(rois), "ROItrans": _cell_row(trans)}

    def save(self, write: Callable[[Path, Mapping[str, Any], str], Any]) -> list[Path]:
        """Write the cells into the files that have to change.

        ``write(path, variables, step)`` writes variables into an adata file. No file is written if one of them is protected.
        If one cannot be written, those before it are saved, and the next call goes on with the others.
        """
        self.look_again()
        todo = self.to_save()
        for e in todo:
            check_write(self.experiments[e].path)
        ready = [(self.experiments[e], self._variables(e), self.loses_activity(e)) for e in todo]
        for exp, variables, lost in ready:
            write(exp.path, variables, "Select ROIs")
            exp.has_activity = exp.has_activity and not lost
            exp.follows = exp.replaces = False
            exp.stored = [[{k: v for k, v in s.items() if k not in _TRACES} for s in layer]
                          for layer in _layers_of(variables, self.n_layers)]
            exp.saved = self._copy()
            exp.indices = _indices(exp.stored)
            exp.written = exp.path.stat().st_mtime_ns
        return [exp.path for exp, _, _ in ready]


# ---------------------------------------------------------------------------------- reading
def _layers_of(variables: Mapping[str, Any], n_layers: int) -> list[list[Mapping[str, Any]]]:
    name = next((n for n in variables if n.lower() == "rois"), None)
    layers = [] if name is None else _cells(variables[name])
    out = [[s for s in _struct_items(x) if len(s)] for x in layers[:n_layers]]
    return out + [[] for _ in range(n_layers - len(out))]


def _indices(layers: list[list[Mapping[str, Any]]]) -> list[list[list[float]]]:
    return [[np.ravel(s["indices"]).astype(float).tolist() for s in layer] for layer in layers]


def read_experiment(exp_id: int, path: Path) -> Experiment:
    """The images and ROIs of a two-photon adata file."""
    written = path.stat().st_mtime_ns
    names = var_names(path)
    if "template" not in names or not {"dx", "dy"} <= names:
        raise SiteProblem("no two-photon images")
    wanted = [n for n in ("template", "act_map", "template_sec", "act_map_sec", "dx", "dy") if n in names]
    if _has_var(names, "ROIs"):
        wanted.append(_var(names, "ROIs"))
    m = load_mat(path, wanted)
    template = [np.asarray(t, float) for t in _cells(m["template"])]
    act = [np.asarray(t, float) for t in _cells(m["act_map"])] if "act_map" in m else []
    mean2, act2 = ([np.asarray(t, float) for t in _cells(m[n])] if n in m else [] for n in ("template_sec", "act_map_sec"))
    # one plane for each recorded file; NaN for a file without this channel
    mean2 = [t if t.ndim == 2 else np.nanmean(t, axis=2) for t in mean2 if t.ndim in (2, 3)]
    second = (mean2, act2) if len(mean2) == len(template) and all(t.shape == template[0].shape for t in mean2) else None
    valid = valid_area(m["dx"], m["dy"], template[0].shape) if "dx" in m and "dy" in m else np.ones((*template[0].shape, len(template)), bool)
    rois = _layers_of(m, len(template))
    active = any("activity" in s and np.size(s["activity"]) for layer in rois for s in layer)
    stored = [[{k: v for k, v in s.items() if k not in _TRACES} for s in layer] for layer in rois]
    return Experiment(exp_id, path, template, act, valid, stored, has_activity=active, follows=not any(stored), written=written, second=second,
                      indices=_indices(stored))


def _pixels(roi: Mapping[str, Any], rows: int) -> np.ndarray:
    index = np.asarray(roi["indices"], float).ravel().astype(int) - 1
    return np.column_stack([index % rows, index // rows])


def _number(value: Any, default: float) -> float:
    return float(np.ravel(value)[0]) if value is not None and np.size(value) else default


def build_site(experiments: list[Experiment], diameter: float = 0.0) -> SiteCells:
    """The cells of experiments that were read, those of the files matched by their number.

    Experiments with other images than the first one with ROIs (else the first one) are left out.
    """
    if not experiments:
        raise SiteProblem("There is no adata file with two-photon images for this site.")
    lead = next((e for e in experiments if not e.follows), experiments[0])
    size, layers = lead.template[0].shape, len(lead.template)
    left_out = [(e.exp_id, f"{len(e.template)} layers of {e.template[0].shape} instead of {layers} of {size}") for e in experiments
                if e.template[0].shape != size or len(e.template) != layers]
    experiments = [e for e in experiments if e.exp_id not in dict(left_out)]
    messages = []
    count = [len(x) for x in lead.stored]
    for exp in experiments:
        if not exp.follows and [len(x) for x in exp.stored] != count:
            exp.follows, exp.replaces, exp.stored = True, True, [[] for _ in range(layers)]
            messages.append(f"Exp {exp.exp_id} has another number of ROIs than exp {lead.exp_id}. Its ROIs are "
                            "placed anew from those; the old ones are replaced when you save.")
    ref = next((k for k, e in enumerate(experiments) if not e.follows), 0)
    cells: list[list[Cell]] = []
    for z in range(layers):
        layer = []
        for k, roi in enumerate(experiments[ref].stored[z]):
            own = next((px for exp in experiments if not exp.follows and len(px := _pixels(exp.stored[z][k], size[0]))), np.zeros((1, 2), int))
            at, here, match = [], [], []
            for exp in experiments:
                s = roi if exp.follows else exp.stored[z][k]
                px = _pixels(s, size[0])
                at.append(px if len(px) else own)
                here.append(bool(len(px)) and _number(s.get("present"), 1.0) != 0)
                match.append(0.0 if _number(s.get("doubtful"), 0.0) else np.inf)
            layer.append(Cell(tuple(at), tuple(here), tuple(match), (False,) * len(at), tag=_number(roi.get("type"), 0.0),
                              channel=int(_number(roi.get("channel"), 1.0) == 2)))
        cells.append(layer)
    for exp in experiments:
        if not exp.follows:
            exp.saved = [list(layer) for layer in cells]
    site = SiteCells(experiments, cells, diameter, messages, left_out)
    if site.n_channels == 1:
        site.cells = cells = [[dataclasses.replace(c, channel=0) for c in layer] for layer in cells]
        for exp in experiments:
            exp.saved = [list(layer) for layer in cells] if exp.saved else exp.saved
        if single := [str(e.exp_id) for e in experiments if e.second is None] if any(e.second is not None for e in experiments) else []:
            messages.append(f"Exp {', '.join(single)} has no images of a second channel, so only channel 1 can be used for this site.")
    else:
        on = [c.channel for layer in cells for c in layer]
        site.channel = int(sum(on) > len(on) / 2)
    return site


def follow_new_days(site: SiteCells) -> list[list[Cell]]:
    """The cells of each layer, placed in the experiments whose files have no ROIs. Can run in a thread."""
    to = [k for k, e in enumerate(site.experiments) if e.follows]
    out = []
    for z, layer in enumerate(site.cells):
        new = list(layer)
        for channel in {c.channel for c in layer}:
            which = [k for k, c in enumerate(layer) if c.channel == channel]
            found = site.placed(z, site.first, [layer[k].pixels[site.first] for k in which], to, [layer[k] for k in which], channel)
            for k, c in zip(which, found, strict=True):
                new[k] = c
        out.append(new)
    return out


def read_site(files: Sequence[tuple[int, Path]], diameter: float = 0.0) -> SiteCells:
    """Open the adata files of a site, ``(ExpID, path)`` in the order of time, and follow the cells to days without ROIs.

    ``diameter``: of a typical cell, in rows of pixels; 0: that of the ROIs in the files, or the usual one.
    """
    read, without = [], []
    for e, p in files:
        try:
            read.append(read_experiment(e, Path(p)))
        except SiteProblem as err:
            without.append((e, str(err)))
    site = build_site(read, diameter)
    site.left_out += without
    if any(site.cells) and any(e.follows for e in site.experiments):
        site.cells = follow_new_days(site)
    return site


def select_automatically(site: SiteCells, min_likely: float = LIKELY) -> int:
    """Find the cells of all layers that have none yet, and follow them to all days; the number of new cells.

    Then each later day is searched for cells that could not be seen before. What is doubtful is marked, so that a person can look at it later.
    """
    count = 0
    for z in range(site.n_layers):
        if site.cells[z]:
            continue
        for e in range(site.first, len(site.experiments)):
            found = site.suggest(z, e)
            outlines = [p for p, likely in zip(found.pixels, found.likely, strict=True) if likely >= min_likely]
            count += len(site.add(z, site.placed(z, e, outlines)))
    return count
