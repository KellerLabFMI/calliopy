"""How far an experiment is: the word at the end of its line in the list of experiments. New in Python.

MATLAB only shows whether there is an adata file. :func:`stage_of` reads the stage from the file: which variables it has,
whether they are empty, and its history. A step counts only if nothing before it was changed later: after a new registration
the activity has to be calculated again, so the experiment is back at "ROIs selected".

This runs beside the window while other steps may change the same files. So a file is opened without HDF5's lock, which would
make the saving of another program fail, and only for a moment: sizes and the history are read, no data.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path

import h5py
import numpy as np

from ..io._history import HISTORY_VARIABLE, _stored
from ..io._mat import _attr_flag, _h5_format, _H5Reader, _Reader

__all__ = ["ACTIVITY", "CHECKED", "FAILED", "NOTHING", "NOT_BACKED_UP", "OTHER", "REGISTERED", "ROIS", "Z_STACK", "Stages", "stage_of"]

log = logging.getLogger(__name__)

NOTHING, OTHER, Z_STACK = "not registered", "has adata", "z stack"
NOT_BACKED_UP = "not backed up"
"""The raw files are still only on the recording computer. Not read from the adata file, but found by the window."""
REGISTERED, ROIS, ACTIVITY = "registered", "ROIs selected", "activity calculated"
CHECKED, FAILED = "check passed", "check failed"

_REGISTRATION = ("dx", "tform", "first_frame")
_PIXELS = ("indices", "indices_ch525")
_ACTIVITY = ("activity", "activity_ch525")
_CALCULATE, _CHECKS = "Calculate activity", ("Check adata", "Mark check as passed")


# ---------------------------------------------------------------------------------- what is in the file
def _filled(obj: h5py.HLObject) -> bool:
    """Whether a field of ``ROIs`` has a value for some ROI, in a calliopy HDF5 file."""
    if isinstance(obj, h5py.Dataset):
        return obj.size > 0
    if obj.attrs.get("kind") == "ragged":
        return obj["values"].size > 0
    return any(_filled(v) for v in obj.values())


def _filled_mat(f: h5py.File, obj: h5py.HLObject) -> bool:
    """The same in a MAT-file. Of many ROIs only the first, the middle and the last are looked at: each is an object of its own,
    and the first and the last ones of a widefield recording can be without activity."""
    if isinstance(obj, h5py.Dataset) and "MATLAB_class" not in obj.attrs and h5py.check_ref_dtype(obj.dtype) is not None:
        refs = np.ravel(obj[()])
        return any(_filled_mat(f, f[refs[i]]) for i in sorted({0, len(refs) // 2, len(refs) - 1}) if len(refs))
    return isinstance(obj, h5py.Dataset) and obj.size > 0 and not _attr_flag(obj, "MATLAB_empty")


def _roi_fields(f: h5py.File, new: bool) -> set[str]:
    """The fields of ``ROIs`` that have a value in some layer."""
    if "ROIs" not in f:
        return set()
    top = f["ROIs"]
    if new:
        layers = [top] if top.attrs.get("kind") in ("table", None) else list(top.values()) if isinstance(top, h5py.Group) else []
    elif isinstance(top, h5py.Dataset):  # a cell with one struct array per layer
        layers = [] if _attr_flag(top, "MATLAB_empty") or h5py.check_ref_dtype(top.dtype) is None else [f[r] for r in np.ravel(top[()])]
    else:
        layers = [top]
    return {k for layer in layers if isinstance(layer, h5py.Group) for k in (*_PIXELS, *_ACTIVITY)
            if k in layer and (_filled(layer[k]) if new else _filled_mat(f, layer[k]))}


def _last(history: list[Mapping], which) -> int:
    return max((i for i, e in enumerate(history) if which(e)), default=-1)


def _stage(f: h5py.File) -> str:
    new = _h5_format(f) is not None
    names = set(f)
    if "mean_data" in names:
        return Z_STACK
    if not any(n.startswith(_REGISTRATION) for n in names):
        return OTHER
    fields = _roi_fields(f, new)
    if not fields.intersection(_PIXELS):
        return REGISTERED
    text = (_H5Reader(True) if new else _Reader(f, True)).read(f[HISTORY_VARIABLE]) if HISTORY_VARIABLE in names else ""
    history = _stored(text)
    # -1: before calliopy, so before everything in the history
    changed = _last(history, lambda e: e["step"] != _CALCULATE and any(v == "ROIs" or v.startswith(("dx", "dy", *_REGISTRATION))
                                                                       for v in (*e["variables"], *e["removed"])))
    calculated = _last(history, lambda e: e["step"] == _CALCULATE and "ROIs" in e["variables"])
    if not fields.intersection(_ACTIVITY) or calculated < changed:
        return ROIS
    checked = _last(history, lambda e: e["step"] in _CHECKS)
    if "check_raw" not in names or "passed" not in f["check_raw"] or checked < max(changed, calculated):
        return ACTIVITY
    passed = np.ravel(f["check_raw"]["passed"][()])
    return CHECKED if passed.size and passed[0] == 1 else FAILED


def stage_of(path: str | os.PathLike) -> str:
    """The stage of an experiment, from its adata file: one of the words of this module.

    Raises ``OSError`` or another error if the file cannot be read, for example because it is being changed.
    """
    with open(path, "rb", buffering=1 << 16) as raw, h5py.File(raw, "r") as f:
        return _stage(f)


# ---------------------------------------------------------------------------------- many files
class Stages:
    """The stages of the experiments that were looked at. A file is read again only when it has changed."""

    def __init__(self) -> None:
        self._known: dict[Path, tuple[tuple[int, int], str]] = {}

    @staticmethod
    def _files(folder: Path) -> dict[int, tuple[Path, tuple[int, int]]]:
        """Adata files of an animal by ExpID, with time and size. If an experiment has both kinds, the ``.h5`` file."""
        out: dict[int, tuple[Path, tuple[int, int]]] = {}
        try:
            with os.scandir(folder) as found:
                for entry in sorted(found, key=lambda e: e.name.lower().endswith(".h5")):
                    if m := re.fullmatch(r"adata.*?(\d+)\.(?:mat|h5)", entry.name, re.IGNORECASE):
                        at = entry.stat()
                        out[int(m[1])] = Path(entry.path), (at.st_mtime_ns, at.st_size)
        except FileNotFoundError:  # nothing of this animal is registered
            pass
        return out

    def read(self, root: Path, folders: Mapping[int, tuple[str, str]], leave: Collection[int] = ()) -> Iterable[tuple[int, str]]:
        """``(ExpID, stage)`` one after the other, as they are read. A folder that cannot be listed is left out.

        ``folders``: ``(user, animal)`` of each ExpID. ``leave``: do not open the files of these, they are being changed.
        """
        if not root.is_dir():
            return
        listed: dict[tuple[str, str], dict | None] = {}
        for exp_id, folder in folders.items():
            if folder not in listed:
                try:
                    listed[folder] = self._files(root.joinpath(*folder))
                except OSError as err:
                    log.debug("the adata files of %s cannot be listed: %s", folder[1], err)
                    listed[folder] = None
            files = listed[folder]
            if files is None:
                continue
            if exp_id not in files:
                yield exp_id, NOTHING
                continue
            path, state = files[exp_id]
            known = self._known.get(path)
            if (known is None or known[0] != state) and exp_id not in leave:
                try:
                    known = self._known[path] = state, stage_of(path)
                except Exception as err:  # noqa: BLE001 - damaged, or it is changed at this moment: tried again the next time
                    log.debug("the stage of %s cannot be read: %s", path.name, err)
            if known is not None:
                yield exp_id, known[1]
            elif exp_id not in leave:
                yield exp_id, OTHER
