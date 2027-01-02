"""Assembling a project meta file (``proj_meta``): calliope ``24_ProjMeta/generate_proj_meta.m``
with its helpers ``hEEG_proj_meta.m``, ``generateMetaInfo.m`` and ``lab_note_page_get.m``.

``generate_proj_meta.m`` asks the user several questions (exp group codes, file types, aux channel
mapping, channels to include, downsampling) and reads the project defaults, the lab paths
and the MetaInfo Excel sheet. Here each answer and each location is an argument, and the
steps that only compute are public functions of their own:

- :func:`project_acodes`, :func:`proj_meta_selection`: which stacks, experiments and sites
- :func:`proj_meta_filename`: the file name MATLAB would save under
- :func:`align_aux_channels`: one channel list for all experiments
- :func:`proj_meta_exp_type`: experiment type from the file types
- :func:`read_frame_rate`: camera frame rate of a ``.wii`` file

Nothing is saved: the proj_meta struct array is returned.
"""

from __future__ import annotations

import http.client
import logging
import math
import os
import re
import time
import uuid as _uuid
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from .._progress import part, report
from .._rates import joined_aux_rate, read_frame_rate, stated_layer_rate
from ..behavior import (
    find_saccades,
    get_lick_times,
    lick_times_video,
    map_eye_data_to_frame_times,
    map_lick_to_frame_times,
)
from ..data import get_adata_filename, list_file_types, load_exp
from ..explog import as_exp_log
from ..explog._query import _num2str
from ..io import (
    Adata,
    MatStruct,
    load_ach_chans,
    load_heeg,
    load_heyetracking,
    load_wid_data,
    parse_vrd,
    read_ini,
)
from ..widefield import match_cameras
from ._aux import (
    assign_aux_method,
    assign_load_ftypes,
    assign_processed_aux,
    pulse_threshold,
    sample_pulses,
)
from ._rois import _wf_endings, get_smoothed_rois, widefield_rois_for_proj_meta
from ._struct import (
    analysis,
    as_cell_list,
    elements,
    empty,
    grid_struct_array,
    is_empty,
    struct_array,
)

__all__ = [
    "DATASET_FIELDS",
    "AlignAuxChannelsResult",
    "ExpTypeResult",
    "ProjMetaSelection",
    "align_aux_channels",
    "generate_meta_info",
    "generate_proj_meta",
    "heeg_proj_meta",
    "lab_note_page_get",
    "proj_meta_exp_type",
    "proj_meta_filename",
    "proj_meta_selection",
    "project_acodes",
    "read_frame_rate",
]

log = logging.getLogger(__name__)

_DEFERRED_LFT = ("vid", "vid3")
# --------------------------------------------------------------------------------------
# selection of stacks
# --------------------------------------------------------------------------------------
def _str2num(s) -> list[float]:
    """MATLAB ``str2num`` for exp group codes ('3', '3 4', '' -> [])."""
    if not isinstance(s, str):
        try:
            v = float(s)
        except (TypeError, ValueError):
            return []
        return [] if np.isnan(v) else [v]
    parts = [p for p in re.split(r"[\s,;]+", s.strip()) if p]
    try:
        return [float(p) for p in parts]
    except ValueError:
        return []


def _deleted(el) -> np.ndarray:
    n = len(np.asarray(el["expid"]))
    if "datadeleted" not in el:
        return np.zeros(n, dtype=bool)
    d = np.asarray(el["datadeleted"], dtype=object)
    out = np.zeros(n, dtype=bool)
    for i, v in enumerate(d):
        if v is None or (isinstance(v, str) and v == ""):
            continue
        fv = float(v)
        out[i] = fv != 0  # NaN counts as deleted, as MATLAB's find()
    return out


def _project_rows(el, proj_id) -> np.ndarray:
    proj = np.asarray(el["project"], dtype=object)
    return np.array([p == proj_id for p in proj], dtype=bool) & ~_deleted(el)


def project_acodes(exp_log, proj_id: str) -> dict:
    """Exp group codes (MATLAB: analysis codes) of a project with their ExpIDs (the list ``generate_proj_meta`` shows).

    Returns
    -------
    dict
        ``{acode (float): sorted ExpIDs (int array)}`` over the stacks of the project whose
        data are not deleted.
    """
    el = as_exp_log(exp_log)
    rows = _project_rows(el, proj_id)
    ac = np.asarray(el["expgroupcode"], dtype=object)
    expid = np.asarray(el["expid"])
    codes = sorted({c for i in np.flatnonzero(rows) for c in _str2num(ac[i])})
    out = {}
    for c in codes:
        sel = rows & np.array([a == _num2str(c) for a in ac], dtype=bool)
        out[c] = np.unique(expid[sel]).astype(np.int64)
    return out


class ProjMetaSelection(NamedTuple):
    """Stacks, experiments and sites of a project and its exp group codes (:func:`proj_meta_selection`)."""

    rows: np.ndarray
    stack_ids: np.ndarray
    exp_ids: np.ndarray
    exp_index: np.ndarray
    unique_stacks: np.ndarray
    site_ids: np.ndarray
    comments: np.ndarray
    paradigms: np.ndarray | None
    animal_ids: list
    site_animals: list
    locations: list
    site_order: np.ndarray


def proj_meta_selection(exp_log, proj_id: str, acodes) -> ProjMetaSelection:
    """The stacks of a project with the given exp group codes, grouped as ``generate_proj_meta`` does.

    Parameters
    ----------
    exp_log : ExpLog
    proj_id : str
    acodes : number or sequence of numbers
        Exp group codes; each must occur in the project (:func:`project_acodes`).

    Returns
    -------
    ProjMetaSelection
        ``rows``: 0-based ExpLog rows (stacks) selected, in ExpLog order;
        ``stack_ids`` [nStacks x 3] (siteid, expid, stackid); ``exp_ids`` [nExps x 2]
        (siteid, expid), sorted by ExpID; ``exp_index``: 0-based row of ``exp_ids`` of
        every stack; ``unique_stacks``: 0-based row of ``stack_ids`` of the first stack
        of every experiment; ``site_ids`` sorted; ``comments`` and ``paradigms`` (None
        without that column) per stack; ``animal_ids`` sorted; per site its animal and
        location (first ExpLog row of the site); ``site_order``: 1-based number of each
        site among the sites of its animal (stored as ``siteNbr``).

    Raises
    ------
    ValueError
        An exp group code that the project does not have (MATLAB asks again).
    """
    el = as_exp_log(exp_log)
    acodes = [float(a) for a in np.atleast_1d(np.asarray(acodes, dtype=np.float64))]
    have = project_acodes(el, proj_id)
    if len(set(have) & set(acodes)) != len(acodes):
        raise ValueError(f"the exp group codes {acodes} are not all codes of project {proj_id}: {sorted(have)}")
    proj = np.asarray(el["project"], dtype=object)
    ac = np.asarray(el["expgroupcode"], dtype=object)
    sel = np.zeros(len(proj), dtype=bool)
    for a in acodes:
        sel |= np.array([p == proj_id for p in proj], dtype=bool) & np.array([c == _num2str(a) for c in ac])
    sel &= ~_deleted(el)
    rows = np.flatnonzero(sel)
    site = np.asarray(el["siteid"], dtype=np.int64)
    expid = np.asarray(el["expid"], dtype=np.int64)
    stack = np.asarray(el["stackid"], dtype=np.int64)
    stack_ids = np.column_stack((site[rows], expid[rows], stack[rows])) if rows.size else np.zeros((0, 3), np.int64)
    _, unique_stacks, exp_index = np.unique(stack_ids[:, 1], return_index=True, return_inverse=True)
    exp_ids = stack_ids[unique_stacks, :2]
    site_ids = np.unique(exp_ids[:, 0])
    comments = np.asarray(el["comment"], dtype=object)[rows].reshape(-1, 1)
    paradigms = np.asarray(el["paradigm"], dtype=object)[rows].reshape(-1, 1) if "paradigm" in el else None
    animal = np.asarray(el["animalid"], dtype=object)
    animal_ids = sorted({str(a) for a in animal[rows]})
    loc = np.asarray(el["location"], dtype=object) if "location" in el else np.full(len(animal), "", object)
    site_animals, locations = [], []
    for s in site_ids:
        i = int(np.flatnonzero(site == s)[0])
        site_animals.append(animal[i])
        locations.append(loc[i])
    site_order = np.zeros(len(site_ids), dtype=np.int64)
    for a in animal_ids:
        cur = np.array([sa == a for sa in site_animals], dtype=bool)
        site_order[cur] = np.arange(1, cur.sum() + 1)
    return ProjMetaSelection(rows, stack_ids, exp_ids, exp_index.astype(np.int64), unique_stacks.astype(np.int64),
                             site_ids, comments, paradigms, animal_ids, site_animals, locations, site_order)


def _acode_str(acodes) -> str:
    """MATLAB ``num2str(Acodes)`` for a row of integer codes."""
    return _num2str(np.atleast_1d(np.asarray(acodes, dtype=np.float64)))


def proj_meta_filename(proj_id: str, acodes, *, filename: str | None = None, snob: bool = False,
                       meta_save_dir: str | os.PathLike | None = None) -> str:
    """File name (without its extension) ``generate_proj_meta`` saves under.

    ``<proj>_<acodes>[<filename>]_meta``, Acodes joined as MATLAB's ``num2str`` with each
    double blank replaced by '-'. With ``snob`` (a filtered ExpLog was given) the name
    becomes ``<proj>_<acodes>_snob[<k>]_<middle>meta``, ``k`` counting up while that file
    exists in ``meta_save_dir``; ``middle`` is the part of a custom name between
    ``<proj>_<acodes>_`` and ``_meta`` (MATLAB's index arithmetic, kept: a custom name
    not starting with '_' is dropped).
    """
    acodefn = _acode_str(acodes).replace("  ", "-")
    base = f"{proj_id}_{acodefn}"
    name = f"{base}{filename}_meta" if filename is not None else f"{base}_meta"
    if not snob:
        return name

    def candidate(k: str) -> str:
        m_end = re.search(re.escape(base), name)
        head = name[: m_end.end()] if m_end else ""
        m_mid = re.search(re.escape(base + "_"), name)
        m_meta = re.search("_meta", name)
        mid = name[m_mid.end(): m_meta.start()] if (m_mid and m_meta) else ""
        return f"{head}_snob{k}_{mid}meta"

    k = ""
    if meta_save_dir is not None:
        while any((Path(meta_save_dir) / (candidate(k) + x)).is_file() for x in (".h5", ".mat")):
            k = "1" if k == "" else str(int(k) + 1)
    return candidate(k)


# --------------------------------------------------------------------------------------
# aux channels
# --------------------------------------------------------------------------------------
class AlignAuxChannelsResult(NamedTuple):
    """Outputs of :func:`align_aux_channels`."""

    total_chan_list: list
    chan_id: list
    chan_present: list


def align_aux_channels(chans, exp_index, unique_stacks, resolution: Mapping | Callable | None = None
                       ) -> AlignAuxChannelsResult:
    """One aux channel list for all experiments of a proj_meta (the ACH step of ``generate_proj_meta.m``).

    Parameters
    ----------
    chans : sequence of sequence of str
        Channel names of every stack (``.ach`` files), in the order of
        :attr:`ProjMetaSelection.stack_ids`.
    exp_index, unique_stacks : array of int
        From :func:`proj_meta_selection`.
    resolution : mapping or callable, optional
        Answer for a channel name that is not in the list so far (MATLAB asks): a 0-based
        index into the list (same channel), ``None`` (a new channel), or ``(index,
        new_name)`` (same channel, renamed in the list). A callable is called as
        ``resolution(name, total_chan_list)``.

    Returns
    -------
    AlignAuxChannelsResult
        ``total_chan_list``; ``chan_id``: per experiment, the 0-based position in
        ``total_chan_list`` of each of its channels; ``chan_present``: per channel a text
        of '0'/'1' per experiment.

    Raises
    ------
    RuntimeError
        Channels differ in number or names between the stacks of one experiment (MATLAB:
        'Fatal problem').
    ValueError
        A new channel name without an answer in ``resolution``.

    Notes
    -----
    Difference from MATLAB (an error corrected): MATLAB meant to stop when the channel names
    differ between the stacks of an experiment, but did so only for a single channel
    (``~sum(...) == length``), and then took the channels of all stacks as those of the first.
    """
    exp_index = np.asarray(exp_index, dtype=np.int64)
    unique_stacks = np.asarray(unique_stacks, dtype=np.int64)
    chans = [list(c) for c in chans]
    for e in range(len(unique_stacks)):
        stacks = np.flatnonzero(exp_index == e)
        ref = chans[stacks[0]]
        for k in stacks[1:]:
            if ref != chans[k]:
                raise RuntimeError("Fatal problem - channels are not consistent within an ExpID: "
                                   f"{ref} in its first stack, {chans[k]} in another one")
    total = list(chans[unique_stacks[0]])
    chan_id: list = [np.arange(len(total), dtype=np.int64)]
    curr_list, curr_id = list(total), np.arange(len(total), dtype=np.int64)
    for knd in range(1, len(unique_stacks)):
        this = chans[unique_stacks[knd]]
        consistent = len(curr_list) == len(this) and all(a == b for a, b in zip(curr_list, this, strict=True))
        if consistent:
            chan_id.append(curr_id.copy())
            continue
        ids: list[int] = []
        for name in this:
            if name in total:
                ids.append(total.index(name))
                continue
            if callable(resolution):
                ans = resolution(name, list(total))
            elif resolution is not None and name in resolution:
                ans = resolution[name]
            else:
                raise ValueError(f'Channel: "{name}" could not be found in list {total}; give its answer in '
                                 "resolution= (0-based index, None for a new channel, or (index, new_name))")
            if ans is None:
                total.append(name)
                ids.append(len(total) - 1)
            elif isinstance(ans, (tuple, list)):
                idx, new_name = int(ans[0]), str(ans[1])
                if not 0 <= idx < len(total):
                    raise ValueError(f"channel index {idx} out of range")
                total[idx] = new_name
                ids.append(idx)
            else:
                idx = int(ans)
                if not 0 <= idx < len(total):
                    raise ValueError(f"channel index {idx} out of range")
                ids.append(idx)
        chan_id.append(np.asarray(ids, dtype=np.int64))
        curr_list, curr_id = list(this), chan_id[-1]
    present = ["".join("1" if np.any(cid == i) else "0" for cid in chan_id) for i in range(len(total))]
    return AlignAuxChannelsResult(total, chan_id, present)


# --------------------------------------------------------------------------------------
# experiment type, small local functions of generate_proj_meta.m
# --------------------------------------------------------------------------------------
class ExpTypeResult(NamedTuple):
    """Outputs of :func:`proj_meta_exp_type`."""

    exp_type: int
    has_image_data: bool
    has_secondary_2p: bool


def proj_meta_exp_type(file_types) -> ExpTypeResult:
    """Experiment type of a proj_meta from its file types (``generate_proj_meta.m``).

    0: two-photon (one '.ini' type; two: with a secondary channel), 1: behaviour only,
    3: miniscope ('min.avi'), 4: widefield (a type matching ``.wii``), 5: EEG ('EEG.dat';
    with widefield data when a ``.wii`` type is present). Later rules win, in this order.

    Raises
    ------
    ValueError
        More than two '.ini' types (MATLAB fails later).
    """
    ft = [str(f) for f in file_types]
    n_ini = sum(f.endswith(".ini") for f in ft)
    if n_ini > 2:
        raise ValueError("more than two .ini file types")
    exp_type, has_image, has_sec = 1, True, n_ini == 2
    if n_ini:
        exp_type = 0
    if "min.avi" in ft:
        exp_type = 3
    has_wii = any(re.search(r".wii", f) for f in ft)
    if has_wii:
        exp_type = 4
    if "EEG.dat" in ft:
        exp_type = 5
        has_image = has_wii
    if exp_type == 1:
        has_image = False
    return ExpTypeResult(exp_type, has_image, has_sec)


def _parse_comment(comments):
    """``parse_comment`` of generate_proj_meta.m (MATLAB's concatenation of chars and cells)."""
    session: Any = None
    for c in comments:
        found = re.findall(r"fb|pb|dk|gr|gratings|dark|ori|omission|flip", str(c).lower())
        temp: Any = found if found else "undef "
        if session is None:
            session = temp
        elif isinstance(session, str) and isinstance(temp, str):
            session = session + temp
        elif isinstance(session, str):
            session = [session, *temp]
        elif isinstance(temp, str):
            session = [*session, temp]
        else:
            session = [*session, *temp]
    return empty() if session is None else session


def _nbr_frames_widefield(meta_info_wid) -> np.ndarray:
    """``generate_nbr_frames_for_widefield``: frames per file from the widefield meta_info."""
    ids = np.array([int(np.ravel(m["file_id"])[0]) for m in elements(meta_info_wid)])
    u = np.unique(ids)
    if not np.array_equal(u, np.arange(1, u.size + 1)):
        raise ValueError("Something is wrong with the file_id assignment of the widefield meta_info field in Adata")
    return np.array([[int(np.sum(ids == i)) for i in u]])


def _second_camera(orig, folder: Path, stacks, counts: np.ndarray):
    """``meta_info`` of the second camera: from the adata file, or for one without it from the raw files. None: there is none,
    or the cameras have the same numbers of images."""
    if "meta_info_ch610" in orig:
        return orig["meta_info_ch610"]
    files = [folder / f"S1-T{int(s)}_ch610.wid" for s in stacks]
    if len(files) != counts.size or not all(f.is_file() for f in files) or [load_wid_data(f).wid_data.shape[2] for f in files] == counts.tolist():
        return None
    try:
        return load_wid_data(files, "meta").wid_meta_info
    except ValueError as err:
        log.warning("The image times of ch610 cannot be read: %s", err)
        return None


def _line_up_cameras(orig, folder: Path, stacks, e: int):
    """The ROIs (one struct array for each layer) with ``activity_ch610`` at the images of the first camera, and the images
    (1-based) that the second camera does not have, or None for one camera and if the times of the second one are not known.

    The cameras do not always take the same number of images. Without this, one image less in a stack moves the activity of
    all later stacks."""
    layers = orig.get("ROIs", [])
    sizes = {np.size(r["activity_ch610"]) for layer in layers for r in elements(layer) if not is_empty(r.get("activity_ch610"))}
    if not sizes:
        return layers, None
    first = elements(orig["meta_info"])
    counts = np.ravel(_nbr_frames_widefield(first))
    second = _second_camera(orig, folder, stacks, counts)
    if second is None:
        if sizes != {int(counts.sum())}:
            log.warning("ExpID %d: ch525 has %d images and ch610 %s, and the times of ch610 are not known. In a recording of several stacks the "
                        "activity of ch610 can be shifted from the second one on", e, counts.sum(), " or ".join(map(str, sorted(sizes))))
        return layers, None
    second = elements(second)
    counts_b = np.ravel(_nbr_frames_widefield(second))
    if sizes != {len(second)} or counts_b.size != counts.size:
        raise ValueError(f"ExpID {e}: the activity of ch610 does not fit to its images ({sorted(sizes)} and {len(second)}). Calculate the activity again")
    at, filled, start, start_b = [], [], 0, 0
    for k, (n, n_b) in enumerate(zip(counts, counts_b, strict=True), 1):
        m = match_cameras(first[start : start + n], second[start_b : start_b + n_b])
        if m.filled.any() or m.left_out:
            log.warning("ExpID %d, stack %d: ch525 has %d images and ch610 %d. %s: %d of ch610 left out, and %d missing, which have the values of "
                        "the image before", e, k, n, n_b,
                        "Matched by their times" if m.sure else "Their times do not say which ones belong together, so matched from the first image on",
                        m.left_out, m.filled.sum())
        at.append(m.images + start_b)
        filled.append(np.flatnonzero(m.filled) + start + 1)
        start, start_b = start + n, start_b + n_b
    at, filled = np.concatenate(at), np.concatenate(filled).astype(np.float64).reshape(1, -1)
    if np.array_equal(at, np.arange(len(second))):
        return layers, filled

    def lined_up(r):
        return r if is_empty(r.get("activity_ch610")) else MatStruct({**r, "activity_ch610": np.ravel(r["activity_ch610"])[at].reshape(-1, 1)})

    return [struct_array([lined_up(r) for r in elements(layer)]) for layer in layers], filled


NO_NOTES = "No lab notes found"
"""What ``lab_notes`` holds for a mouse without a page, as in MATLAB."""


def names_mouse(name: str, mouse_id: str) -> bool:
    """Whether a file name contains this mouse ID, and not only one that begins or ends the same (``AA_1`` in ``AA_12``)."""
    return re.search(rf"(?<![A-Za-z0-9]){re.escape(mouse_id)}(?![0-9])", name, re.IGNORECASE) is not None


def lab_note_page_get(mouse_id: str, exp_log, lab_books_dir) -> list[str]:
    """Contents of the lab note pages of an animal (``24_ProjMeta/lab_note_page_get.m``).

    Every file below ``<lab_books_dir>/<pi>/`` (any depth) whose name contains the animal
    ID, for each PI of the animal in the ExpLog.

    Returns
    -------
    list of str
        File contents, or ``['No lab notes found']``.

    Differences from MATLAB
    -----------------------
    ``lab_books_dir`` is an argument (MATLAB ``set_lab_paths('LabBooks_dir')``); folders
    whose name contains the ID are skipped (MATLAB tries to read them and fails). A page of
    another mouse whose ID begins the same (``AA_1`` and ``AA_12``) is not taken (an error, corrected).
    """
    el = as_exp_log(exp_log)
    animal = np.asarray(el["animalid"], dtype=object)
    pis = sorted({str(p) for p, a in zip(np.asarray(el["pi"], dtype=object), animal, strict=True) if a == mouse_id})
    paths = []
    for pi in pis:
        folder = Path(lab_books_dir) / pi
        if folder.is_dir():
            paths += sorted(p for p in folder.rglob("*") if names_mouse(p.name, mouse_id) and p.is_file())
    if not paths:
        return [NO_NOTES]
    return [p.read_text(encoding="utf-8", errors="replace") for p in paths]


def generate_meta_info(proj_id: str, exp_log, existing=None):
    """Rows of the MetaInfo sheet of a project (``24_ProjMeta/generateMetaInfo.m``).

    Header ``ExpID, SiteID, AnimalID, Date, timepoint, Acode, <empty>, <empty>,
    comment`` and one row per experiment of the project (the ExpLog row whose stack ID
    equals the ExpID), timepoint 0.

    Parameters
    ----------
    proj_id : str
    exp_log : ExpLog
    existing : sequence of rows, optional
        The current sheet (header first). Only experiments not yet in its first column
        are added, padded with 'N/A' to its width (MATLAB's append mode).

    Returns
    -------
    list of list or None
        The table (header first; empty cells are None), or None when there is nothing to
        write.

    Differences from MATLAB
    -----------------------
    The table is returned; writing the Excel file is left to the caller. Kept from
    MATLAB: the 'comment' column holds the exp group code.
    """
    el = as_exp_log(exp_log)
    proj = np.asarray(el["project"], dtype=object)
    expid = np.asarray(el["expid"], dtype=np.int64)
    stack = np.asarray(el["stackid"], dtype=np.int64)
    exps = np.unique(expid[np.array([p == proj_id for p in proj], dtype=bool)])
    if existing is not None:
        old = {int(r[0]) for r in list(existing)[1:] if r and r[0] is not None}
        exps = np.array([e for e in exps if int(e) not in old], dtype=np.int64)
        if exps.size == 0:
            log.info("No new ExpID found to append.")
            return None
    inds = [int(np.flatnonzero(stack == e)[0]) for e in exps if np.any(stack == e)]
    if not inds:
        return None
    header = ["ExpID", "SiteID", "AnimalID", "Date", "timepoint", "Acode", None, None, "comment"]
    cols = {k: np.asarray(el[k], dtype=object) for k in ("expid", "siteid", "animalid", "stackdate", "expgroupcode")}
    body = [[cols["expid"][i], cols["siteid"][i], cols["animalid"][i], cols["stackdate"][i], 0,
             cols["expgroupcode"][i], None, None, cols["expgroupcode"][i]] for i in inds]
    if existing is None:
        return [header, *body]
    existing = [list(r) for r in existing]
    width = max(len(r) for r in existing)
    body = [r + ["N/A"] * (width - len(r)) for r in body]
    return existing + body


DATASET_FIELDS = frozenset((
    "act", "act_fissa", "act_map", "act_raw", "aux_rate_hz", "blink", "blinkR", "channel_types", "channels", "comments", "dendrite", "dendrite_length", "dx", "dy",
    "facial_mov", "facial_movR", "filled_frames_ch610", "fnames", "frame_rate_hz", "frame_times", "lick", "lickTimes", "nbr_frames", "owl", "piezo_layer",
    "pupil_diam", "pupil_diamR", "pupil_pos", "pupil_posR", "rTMS_stim", "ROIinfo", "session", "spine_tracking", "spines",
    "spiny_region", "spks", "template", "template_sec", "trace_rate_hz", "velM", "velM_smoothed", "vrd", "VRypos",
    "whisker_pos", "whisker_posR", "y_resets"))
"""Fields of ``rd`` that a field of an experiment cannot be called (``exp_fields``). The names of aux channels are not all here."""


class _ExpFields:
    """``exp_fields`` and ``channels`` of :func:`generate_proj_meta` for the ``rd`` entries."""

    def __init__(self, given, exp_ids, channels=None):
        rows = {int(e): (given or {}).get(int(e), {}) for e in exp_ids}
        names = list(dict.fromkeys(name for row in rows.values() for name in row))
        if clash := sorted(DATASET_FIELDS.intersection(names)):
            raise ValueError(f"proj_meta has fields of its own that are called {', '.join(clash)}")
        texts = {n for row in rows.values() for n, v in row.items() if isinstance(v, str)}
        self.rows = {e: {n: row.get(n, "" if n in texts else np.nan) for n in names} for e, row in rows.items()}
        if all(isinstance(v := row.get("timepoint", np.nan), float) and np.isnan(v) for row in self.rows.values()):
            for row in self.rows.values():  # nobody filled it in: the count stays
                row.pop("timepoint", None)
        for e, row in self.rows.items() if channels is not None else ():
            for key, texts in zip(("channels", "channel_types"), zip(*channels[e]) if channels[e] else ((), ())):
                row[key] = np.array(texts, dtype=object).reshape(1, -1)

    def __getitem__(self, exp_id) -> dict:
        return self.rows[int(exp_id)]

    def check(self, exp_id, r) -> None:
        """An aux channel must not replace a field without a word."""
        for name, value in self[exp_id].items():
            if r[name] is not value:
                raise ValueError(f"ExpID {int(exp_id)}: there is an aux channel and another field that are both called {name}")


def _meta_info_values(meta_info, columns, exp_id) -> dict:
    out = {}
    if not columns:
        return out
    if meta_info is None:
        raise ValueError("meta_info_columns need meta_info= (the rows of MetaInfo-<proj>.xlsx, header first)")
    table = [list(r) for r in meta_info]
    header = table[0]
    rows = [r for r in table[1:] if r and r[0] is not None and _num2str(r[0]) == _num2str(exp_id)]
    for col in columns:
        if col not in header:
            log.warning("It looks like your meta_info.xls file does not contain a column specified in the "
                        "ProjectDefaults_XXX.m file")
            continue
        j = header.index(col)
        out[col] = rows[0][j] if rows and j < len(rows[0]) else empty()
    return out


# --------------------------------------------------------------------------------------
# hEEG and spine variants
# --------------------------------------------------------------------------------------
def heeg_proj_meta(proj_id: str, uuid: str, exp_log, acodes, site_ids, exp_ids, file_paths) -> np.ndarray:
    """Human EEG proj_meta (``24_ProjMeta/hEEG_proj_meta.m``).

    Per site: ``projID``, ``uuid``, ``Acode``, ``animal``, ``ExpGroup``, ``p`` and ``MM``
    from ``S1-T<first ExpID>.ini``, ``paradigm`` per stack and ``rd`` (one entry per
    stack: :func:`calliopy.io.load_heeg` of ``S1-T<stack>.txt``/``.json``, or
    :func:`calliopy.io.load_heyetracking` when the ini sets ``eye_tracking_only = 1``).

    Parameters
    ----------
    proj_id, uuid : str
    exp_log : ExpLog
    acodes : number or sequence
    site_ids : array
        Site IDs (:attr:`ProjMetaSelection.site_ids`).
    exp_ids : array [nExps x 2]
        (siteid, expid) (:attr:`ProjMetaSelection.exp_ids`).
    file_paths : sequence of paths
        Data folder (``<raw>/<pi>/<animal>``) per experiment.

    Returns
    -------
    numpy.ndarray
        proj_meta struct array (1, nSites); ``rd`` is a (1, nStacks) object array.

    Notes
    -----
    Differences from MATLAB (errors corrected): MATLAB took the folder of experiment ``i``
    for site ``i``, which is the wrong one when a site before it has several experiments;
    and after a site with eye tracking only it treated all later sites as such.
    """
    el = as_exp_log(exp_log)
    expid = np.asarray(el["expid"], dtype=np.int64)
    animal = np.asarray(el["animalid"], dtype=object)
    stack = np.asarray(el["stackid"], dtype=np.int64)
    paradigm = np.asarray(el["paradigm"], dtype=object) if "paradigm" in el else np.full(len(expid), "", object)
    exp_ids = np.asarray(exp_ids, dtype=np.int64).reshape(-1, 2)
    sites = []
    for s in np.ravel(site_ids):
        cur = exp_ids[exp_ids[:, 0] == s, 1]
        rows = np.flatnonzero(expid == cur[0])
        folder = Path(file_paths[int(np.flatnonzero(exp_ids[:, 0] == s)[0])])
        pm = MatStruct(projID=proj_id, uuid=uuid, Acode=_acode_str(acodes), animal=animal[rows[0]],
                       ExpGroup=cur.reshape(1, -1))
        ini = read_ini(folder / f"S1-T{int(cur[0])}.ini", conflicts="details")
        pm["p"] = ini["p"]
        pm["MM"] = ini["MM"]
        eye_only = "eye_tracking_only" in ini and float(np.ravel(ini["eye_tracking_only"])[0]) == 1
        para, rd = [], []
        for st in stack[rows]:
            para.append(paradigm[rows][len(para)])
            if eye_only:
                rd.append(load_heyetracking(folder / f"S1-T{int(st)}.json"))
            else:
                rd.append(load_heeg(folder / f"S1-T{int(st)}.txt", folder / f"S1-T{int(st)}.json"))
        pm["paradigm"] = np.array(para, dtype=object).reshape(1, -1)
        rd_arr = np.empty(len(rd), dtype=object)
        rd_arr[:] = rd
        pm["rd"] = rd_arr.reshape(1, -1)
        sites.append(pm)
    return struct_array(sites)


def _adata_path(exp_id, adata_dir, el) -> tuple[Path, str, str]:
    name, mouse, user, _ = get_adata_filename(int(exp_id), adata_dir, el)
    if not name:
        raise FileNotFoundError(f"found no adata file for ExpID {int(exp_id)}")
    return Path(adata_dir) / user / mouse / name, mouse, user


def _cells(v) -> list:
    return as_cell_list(v) if not isinstance(v, dict) else [v]


def _spines_proj_meta(proj_id, uid, acodes, sel, el, adata_dir, meta_info, meta_info_columns, notes_of, fields):
    sites = []
    for knd, cur_site in enumerate(sel.site_ids):
        cur_exps = sel.exp_ids[sel.exp_ids[:, 0] == cur_site, 1]
        log.info("************ Adding site %d to meta file ************", cur_site)
        pm = MatStruct()
        cells: dict = {}
        for tp, e in enumerate(cur_exps):
            path, mouse, _ = _adata_path(e, adata_dir, el)
            orig = Adata(path)
            regions = _cells(orig["spiny_regions"])
            if tp == 0:
                pm.update(projID=proj_id, uuid=uid, Acode=_acode_str(acodes), exp_type=6, animal=mouse,
                          animalNbr=sel.animal_ids.index(mouse) + 1, siteNbr=int(sel.site_order[knd]),
                          cortical_layer=sel.locations[knd], ExpGroup=cur_exps.reshape(1, -1),
                          lab_notes=notes_of(mouse), nbr_spiny_regions=len(regions))
            spines, dendrite = _cells(orig["spines"]), _cells(orig["dendrite"])
            first = e == cur_site
            tracking = _cells(orig["spine_tracking"]) if first else None
            dlen = _cells(orig["dendrite_length"]) if first else None
            for sr in range(len(regions)):
                r = MatStruct(timepoint=tp + 1, comments=sel.comments[sel.stack_ids[:, 1] == e])
                r.update(_meta_info_values(meta_info, meta_info_columns, e))
                r.update(fields[e])
                r["spiny_region"] = regions[sr]
                r["spines"] = empty() if is_empty(spines[sr]) else spines[sr]
                r["dendrite"] = empty() if is_empty(dendrite[sr]) else dendrite[sr]
                if first:
                    r["spine_tracking"] = empty() if is_empty(tracking[sr]) else tracking[sr]
                    r["dendrite_length"] = empty() if is_empty(dlen[sr]) else dlen[sr]
                else:
                    r["spine_tracking"] = empty()
                    r["dendrite_length"] = empty()
                cells[(sr, tp)] = r
        n_rows = max((k[0] for k in cells), default=-1) + 1
        pm["rd"] = grid_struct_array(cells, n_rows, len(cur_exps))
        sites.append(pm)
    return sites


def _lab_notes(mouse, el, lab_books_dir, given=None):
    if given is not None:
        notes = [str(text) for text in given.get(mouse, ())] or [NO_NOTES]
    elif lab_books_dir is None:
        log.info("no lab_books_dir given: lab_notes not searched")
        notes = [NO_NOTES]
    else:
        notes = lab_note_page_get(mouse, el, lab_books_dir)
    arr = np.empty(len(notes), dtype=object)
    arr[:] = notes
    return arr.reshape(1, -1)


# --------------------------------------------------------------------------------------
# generate_proj_meta
# --------------------------------------------------------------------------------------
def _is_cell(v) -> bool:
    if not isinstance(v, np.ndarray) or v.dtype != object:
        return False
    return v.size == 0 or not isinstance(v.ravel(order="F")[0], dict)


def _matlab_length(v) -> int:
    if isinstance(v, dict):
        return 1
    a = np.asarray(v, dtype=object) if not isinstance(v, np.ndarray) else v
    return int(max(a.shape)) if a.size else 0


def _n_cols(v) -> int:
    if isinstance(v, dict):
        return 1
    if isinstance(v, np.ndarray):
        return v.shape[1] if v.ndim == 2 else v.size
    return len(v)


def _basename(p) -> str:
    return re.split(r"[\\/]", str(p))[-1]


def _eye_values(ws: dict, side: str, frame_times: np.ndarray, exp_id: int) -> dict[str, np.ndarray] | None:
    """The eye fields of ``rd`` at the frame times. ``side``: '' or 'R'. None without a video."""
    if "idata" + side not in ws:
        return None
    if is_empty(ws["iframe_times" + side]):
        raise ValueError(f"ExpID {exp_id}: the shutter openings do not match the .eye{side} files, so the images have no times")
    try:
        found = find_saccades(ws["idata" + side])
    except ValueError as err:
        raise ValueError(f"ExpID {exp_id}, .eye{side}: {err}") from err
    values = map_eye_data_to_frame_times(found.pupil_diam, found.pupil_pos, found.blink, found.facial_mov,
                                         ws["imeta_data" + side][2:4], frame_times, ws["iframe_times" + side])
    return values._asdict()


def _stack_starts(nbr_frames, n_layers: int = 1, layer: int = 0) -> np.ndarray:
    """The first frame of each stack among those of ``layer``, 0-based. ``nbr_frames``: of one layer, as in ``rd``."""
    before = np.cumsum(np.ravel(np.asarray(nbr_frames, dtype=np.float64)) * n_layers)[:-1]
    return np.concatenate(([0], np.ceil((before - layer) / n_layers).astype(np.int64)))


def _frame_rate(frame_times: np.ndarray, nbr_frames, aux_rate: float, stated: float | None, what: str) -> float | np.ndarray:
    """Frames/s of one layer, from the median step of its frame times within the stacks. Empty if there are fewer than two frames.

    ``stated``: the rate that the camera or the microscope wrote down, only compared.
    """
    steps = np.diff(frame_times)
    ends = _stack_starts(nbr_frames)[1:] - 1
    steps = np.delete(steps, ends[(ends >= 0) & (ends < steps.size)])
    if not steps.size or not np.median(steps) > 0:
        return empty()
    rate = aux_rate / float(np.median(steps))
    if stated and math.isfinite(stated) and abs(rate - stated) > 0.02 * stated:
        warnings.warn(f"{what}: {rate:.4g} frames/s from the frame times, but {stated:.4g} in the file of the images", stacklevel=3)
    return rate


def _spike_estimation(folder) -> Callable[[np.ndarray], np.ndarray] | None:
    """:func:`calliopy.analysis.act2spks` with its networks, or None without them: a merged dataset is also of use without spikes."""
    if folder is None:
        return None
    try:
        networks = analysis("get_spike_networks")(folder)
    except (OSError, ValueError, http.client.HTTPException) as err:
        log.warning("The networks for spike estimation could not be had, so this dataset has no spikes (spks): %s", err)
        return None
    return lambda act: analysis("act2spks")(act, networks)


def _check_spike_rate(rate, what: str) -> None:
    """Say so if the networks for spike estimation were trained for another frame rate."""
    trained = analysis("SPIKE_RATE_HZ")
    if np.size(rate) and abs(float(rate) - trained) > 0.1 * trained:
        log.warning("%s has %.3g frames/s per layer; spikes are estimated as if it were %g, so their size and times are less reliable",
                    what, float(rate), trained)


class _Steps:
    """The steps of an experiment: how far they are, and how long they took, for the log."""

    def __init__(self, before: float, n: int):
        self.before, self.n, self.k = before, n, -1  # ``before``: share of all that was done before the first experiment

    def next(self) -> None:
        self.k, self.seconds = self.k + 1, {}
        report(self._at(0))

    def _at(self, share: float) -> float:
        return self.before + (1 - self.before) * (self.k + share) / self.n

    @contextmanager
    def step(self, name: str, begin: float, end: float) -> Iterator[None]:
        """``begin`` and ``end``: roughly which share of the experiment this is."""
        began = time.monotonic()
        report(self._at(begin))
        with part(self._at(begin), self._at(end)):
            yield
        self.seconds[name] = self.seconds.get(name, 0) + time.monotonic() - began

    def __str__(self) -> str:
        return ", ".join(f"{name} {s:.0f} s" for name, s in self.seconds.items())


def generate_proj_meta(
    proj_id: str,
    acodes,
    *,
    exp_log,
    adata_dir: str | os.PathLike,
    raw_data_dir: str | os.PathLike | None = None,
    file_types=None,
    chans_to_include=None,
    channel_resolution: Mapping | Callable | None = None,
    meta_info=None,
    meta_info_columns=(),
    raw_act: bool = False,
    downsample_behavior: bool = False,
    uuid: str | None = None,
    main_channel: str = "ch525",
    secondary_channels=(),
    channels: Mapping[int, Sequence[tuple[str, str]]] | None = None,
    lab_books_dir: str | os.PathLike | None = None,
    lab_notes: Mapping[str, Sequence[str]] | None = None,
    exp_fields: Mapping[int, Mapping[str, float | str]] | None = None,
    spike_networks_dir: str | os.PathLike | None = None,
    heeg: bool = False,
    filtered_exp_log: bool = False,
) -> np.ndarray:
    """Assemble the project meta file of a project (calliope ``24_ProjMeta/generate_proj_meta.m``).

    For every site (all stacks of ``proj_id`` with the given exp group codes, data not deleted)
    and every timepoint (experiment of the site), the experiment's files are loaded with
    :func:`calliopy.data.load_exp`, the aux channels are processed
    (:func:`assign_aux_method`, :func:`assign_processed_aux`) and sampled at the frame
    times, and the ROI activity is smoothed and normalised (two-photon:
    :func:`get_smoothed_rois`; widefield: :func:`widefield_rois_for_proj_meta`).
    Spine-imaging projects (adata with ``spiny_regions``) and human EEG projects
    (``heeg``) have their own layout.

    Parameters
    ----------
    proj_id : str
        Project ID.
    acodes : number or sequence of numbers
        Exp group codes to include (MATLAB asks; see :func:`project_acodes`).
    exp_log : ExpLog
        The ExpLog, or a filtered one (:func:`calliopy.explog.qexp` +
        :func:`calliopy.explog.format_qexp_output`).
    adata_dir : path
        Adata root (MATLAB ``set_lab_paths``).
    raw_data_dir : path
        Raw data root ``<raw>/<pi>/<animal>/S1-T...`` (MATLAB ``get_data_path``); needed
        except for spine projects.
    file_types : sequence of str
        File types to load (MATLAB asks among :func:`calliopy.data.list_file_types`; its
        advice: all except '.wid' and '.bin'). Required except for spine and hEEG
        projects.
    chans_to_include : sequence of int or str
        Aux channels to include: 0-based indices into the aligned channel list
        (:func:`align_aux_channels`) or channel names (MATLAB asks; not Shutter or
        FrameGalvo). Required when the project has ``.lvd`` files.
    channel_resolution : mapping or callable, optional
        Answers for channels that differ between experiments (:func:`align_aux_channels`).
    meta_info : sequence of rows, optional
        The MetaInfo sheet (header first, ExpID in the first column); needed with
        ``meta_info_columns``.
    meta_info_columns : sequence of str
        MetaInfo columns copied into every ``rd`` entry (MATLAB
        ``pdef.meta_info_columns``).
    raw_act : bool, default False
        Also store the unsmoothed activity (``act_raw``).
    downsample_behavior : bool, default False
        Without image data, keep every 10th aux sample (MATLAB asks).
    uuid : str, optional
        Default: a new random UUID.
    main_channel, secondary_channels
        Imaging channels of all experiments (MATLAB ``ProjectDefaults_<proj>``), without ``channels``.
    channels : mapping, optional
        ``{ExpID: [(channel, type), ...]}`` for every experiment, the primary channel first, such as
        ``[('ch525', 'activity'), ('ch610', 'structural')]``; no channels for an experiment without images. Used in place of
        ``main_channel`` and ``secondary_channels``, and stored in ``rd`` as ``channels`` and ``channel_types``. Not in the
        human EEG variant.
    lab_books_dir : path, optional
        Lab books root for ``lab_notes`` (:func:`lab_note_page_get`); without it
        ``lab_notes`` is ``['No lab notes found']``.
    lab_notes : mapping, optional
        ``{animal: texts}``, the lab note pages of the animals, if they are not files in a folder. Used in
        place of ``lab_books_dir``; an animal without texts gets ``['No lab notes found']``.
    exp_fields : mapping, optional
        ``{ExpID: {name: value}}``, more fields of the experiments, such as the drug, for every ``rd`` entry. A value is a
        number or a text; where an experiment has none, the field is NaN, or an empty text. ``timepoint`` replaces the
        count of the experiments of the site, unless no experiment has a value. Not in the human EEG variant.
    spike_networks_dir : path, optional
        Folder for the networks that estimate spikes from two-photon activity; they are downloaded once if they are not there
        (:func:`calliopy.analysis.get_spike_networks`). Without it, ``spks`` is left out.
    heeg : bool, default False
        Build the human EEG variant (:func:`heeg_proj_meta`).
    filtered_exp_log : bool, default False
        ``exp_log`` is a filtered ExpLog: it is stored in ``proj_meta[0].ExpLog`` (MATLAB
        does so when the 'explog' argument is given; the file name gets '_snob', see
        :func:`proj_meta_filename`).

    Returns
    -------
    numpy.ndarray
        The proj_meta struct array, shape (1, nSites). Site fields ``projID``, ``uuid``,
        ``Acode``, ``nbr_piezo_layers``, ``animal``, ``animalNbr`` and ``siteNbr``
        (1-based numbers), ``cortical_layer``, ``ExpGroup``, ``lab_notes``, ``rd``
        ([nLayers x nTimepoints]). ``rd`` fields as MATLAB (``timepoint`` and
        ``piezo_layer`` 1-based, ``frame_times`` and ``lickTimes`` 1-based sample indices,
        ``y_resets`` 1-based), and the sampling rates of the recording: ``aux_rate_hz``
        (``frame_times`` and ``lickTimes`` count these samples), ``frame_rate_hz`` (images per layer,
        ``act``; only with image data) and ``trace_rate_hz`` (the traces of the aux channels: the
        frame rate with image data, else the rate of the auxiliary recording, a tenth of it with
        ``downsample_behavior``). Two-channel widefield also has ``filled_frames_ch610``: the images (1-based) that the
        second camera does not have; there ``act_ch610`` has the value of the image before.

    Raises
    ------
    NotImplementedError
        File types that cannot be processed: body video ('.vid': MATLAB fails too, because
        nothing calculates its ``vid_vel``; '.vid3'), EEG ('EEG.dat'); also everything :func:`calliopy.data.load_exp` defers.
    ValueError
        Missing answers (``file_types``, ``chans_to_include``, ``raw_data_dir``) or bad
        exp group codes. A recording that does not say its sampling rate, or whose files disagree about it.
    ImportError
        ``psmooth``/``ftfil``/``smooth2`` of :mod:`calliopy.analysis` are not available.

    Differences from MATLAB
    -----------------------
    - Two-channel widefield (an error corrected): if the cameras took different numbers of images, MATLAB moved the activity of
      ch610 against that of ch525 from the second stack on. Here the images are matched in each stack
      (:func:`calliopy.widefield.match_cameras`), and the log says so.
    - The sampling rates are stored (new fields), and a recording without one is an error. MATLAB stores
      none, and took the rate of the first stack for all stacks of an experiment.
    - A pulse (rewards, air puffs, stimulation, triggers) covers at least one sample of its trace. MATLAB takes the
      value at each frame time, so a pulse between two frames of a layer is lost. The traces that MATLAB lengthens against
      that (``_extended``, ``_cont``, the envelope of ``StimulationPower``) are plain traces here (``Reward``, ``Stim``).
    - Every question is an argument; nothing is saved and ``pm_info`` is not run (call
      :func:`proj_meta_filename`, :func:`pm_info` and a writer yourself).
    - ``channels`` is new; MATLAB stores no imaging channels. The ``.ini`` file of the primary channel is read (MATLAB: always
      ``_ch525.ini``).
    - ``exp_fields`` can take the place of the MetaInfo sheet. MATLAB writes an empty matrix where a value is missing, which
      is skipped when the values of all experiments are put side by side; here it is NaN or an empty text.
    - The MetaInfo sheet and the project defaults are arguments (MATLAB reads
      ``MetaInfo-<proj>.xlsx`` and ``ProjectDefaults_<proj>``).
    - Two-photon ``act``, ``act_raw``, ``act_fissa`` and ``spks`` are in single precision, as widefield
      activity is in MATLAB too (MATLAB: double, more than twice the space). They are calculated in
      double precision and rounded at the end, by at most 6e-8 of the value.
    - ``spks`` is left out with one warning if the networks for it cannot be had (MATLAB: a message for each layer).
    - Without an adata file for the first experiment the project is not treated as spine
      imaging (MATLAB fails on the missing file).
    - An experiment without an eye or tongue video, or with one that cannot be read, gets empty
      fields and a warning. MATLAB uses the video of the experiment before it again, or fails if
      there is none.
    - ``lick`` (brightness in the tongue video) has the frames of its own layer (MATLAB: of all
      layers), and its times are right in every stack (:func:`calliopy.behavior.get_lick_times`).
    - Kept from MATLAB: without image data the eye fields are empty, because there
      are no frame times.
    - Data that an experiment does not have are left out. MATLAB loads all experiments into the
      same workspace and used those of the experiment before (an error, corrected).
    - One ROI per layer is used when it has activity. MATLAB took it for "no ROIs" and left
      out the activity; its count of ROIs also included layers of earlier experiments (errors,
      corrected).
    - Kept from MATLAB: the number of layers of non-two-photon data is ``length(ROIs)``.
    """
    el = as_exp_log(exp_log)
    uid = str(_uuid.uuid4()) if uuid is None else str(uuid)
    sel = proj_meta_selection(el, proj_id, acodes)
    if sel.exp_ids.shape[0] == 0:
        raise ValueError(f"no experiments for project {proj_id} with the exp group codes {acodes}")
    acode_s = _acode_str(acodes)
    animal_col = np.asarray(el["animalid"], dtype=object)
    expid_col = np.asarray(el["expid"], dtype=np.int64)
    pi_col = np.asarray(el["pi"], dtype=object)

    def notes_of(mouse):
        return _lab_notes(mouse, el, lab_books_dir, lab_notes)

    def folder_of(e) -> Path:
        i = int(np.flatnonzero(expid_col == e)[0])
        return Path(raw_data_dir) / str(pi_col[i]) / str(animal_col[i])

    fields = _ExpFields(exp_fields, sel.exp_ids[:, 1], channels)

    def channels_of(e) -> list[str]:
        return [main_channel, *secondary_channels] if channels is None else [name for name, _ in channels[e]] or [main_channel]

    if heeg:
        if raw_data_dir is None:
            raise ValueError("raw_data_dir is required (MATLAB get_data_path)")
        paths = [folder_of(e) for e in sel.exp_ids[:, 1]]
        out = heeg_proj_meta(proj_id, uid, el, acodes, sel.site_ids, sel.exp_ids, paths)
        return out

    try:
        first_path, _, _ = _adata_path(sel.exp_ids[0, 1], adata_dir, el)
        spines_flag = "spiny_regions" in Adata(first_path).variables
    except FileNotFoundError:
        spines_flag = False
    if spines_flag:
        sites = _spines_proj_meta(proj_id, uid, acodes, sel, el, adata_dir, meta_info, meta_info_columns,
                                  notes_of, fields)
        if filtered_exp_log:
            sites[0]["ExpLog"] = el
        return struct_array(sites)

    if raw_data_dir is None:
        raise ValueError("raw_data_dir is required (MATLAB get_data_path)")
    if file_types is None:
        raise ValueError("file_types is required (MATLAB asks which file types to include)")
    file_types = [str(f) for f in file_types]
    all_types = sorted({t for e in sel.exp_ids[:, 1] for t in list_file_types(int(e), raw_data_dir, el)})
    has_aux = any(".lvd" in t for t in all_types)
    lft = assign_load_ftypes(file_types)
    deferred = [k for k in _DEFERRED_LFT if lft[k]] + (["EEG.dat"] if "EEG.dat" in file_types else [])
    if deferred:
        raise NotImplementedError(f"generate_proj_meta: file types not ported yet: {deferred}")

    total_chan_list: list = []
    chan_id: list = []
    include: list[int] = []
    if has_aux:
        chans = [load_ach_chans(folder_of(e) / f"S1-T{int(st)}.ach")
                 for e, st in zip(sel.stack_ids[:, 1], sel.stack_ids[:, 2], strict=True)]
        total_chan_list, chan_id, _ = align_aux_channels(chans, sel.exp_index, sel.unique_stacks,
                                                         channel_resolution)
        if chans_to_include is None:
            raise ValueError(f"chans_to_include is required; channels: {total_chan_list}")
        for c in chans_to_include:
            include.append(total_chan_list.index(c) if isinstance(c, str) else int(c))

    exp_type, has_image_data, has_secondary_2p = proj_meta_exp_type(file_types)
    nbr_piezo_layers = 1
    paradigms = sel.paradigms
    nan_paradigm = paradigms is None or all(
        (x is None) or (isinstance(x, str) and x == "") or (isinstance(x, float) and np.isnan(x))
        for x in np.ravel(paradigms))
    with part(0, 0.02):
        spikes = _spike_estimation(spike_networks_dir) if has_image_data and exp_type == 0 else None
    sites, steps = [], _Steps(0.02, len(sel.exp_ids))
    for knd, cur_site in enumerate(sel.site_ids):
        cur_exps = sel.exp_ids[sel.exp_ids[:, 0] == cur_site, 1]
        log.info("************ Adding site %d to meta file ************", cur_site)
        pm = MatStruct()
        cells: dict = {}
        for tp, e in enumerate(cur_exps):
            steps.next()
            e = int(e)
            stack_sel = sel.stack_ids[:, 1] == e
            folder = folder_of(e)
            vrd = parse_vrd(folder / f"S1-T{e}.vrd")[0] if lft.vrd else None
            main, *others = channels_of(e)
            with steps.step("files", 0, 0.3):
                ws = load_exp(e, file_types, el, raw_data_dir=raw_data_dir, adata_dir=adata_dir,
                              main_channel=main, secondary_channels=others)
            orig: dict = {}
            no_rois: list[int] = []
            if has_image_data:
                path, mouse_id, _ = _adata_path(e, adata_dir, el)
                ad = Adata(path)
                with steps.step("adata", 0.3, 0.3):
                    for k in ("ROIs", "template", "act_map", "dx", "dy", "nbr_frames", "fnames", "meta_info", "meta_info_ch610"):
                        if k in ad.variables:
                            orig[k] = ws["ROIs"] if k == "ROIs" and k in ws else ad[k]  # load_exp has read them: not twice
                sec_template = ad["template_sec"] if (has_secondary_2p and "template_sec" in ad.variables) else None
                if channels is not None and exp_type == 0 and len(orig.get("fnames", [])):
                    name = _basename(as_cell_list(orig["fnames"])[0])
                    if (used := re.search(r"_(ch\d+|min)\.\w+$", name)) and used[1] != main:
                        raise ValueError(f"ExpID {e} was registered with {used[1]} as the primary channel, which is {main} now")
                if exp_type == 0:
                    if tp == 0:
                        ini = read_ini(folder / f"S1-T{e}_{main}.ini", conflicts="details")
                        try:
                            nbr_piezo_layers = int(np.ravel(ini["piezo"]["nbrlayers"])[0])
                        except (KeyError, IndexError, TypeError):
                            nbr_piezo_layers = 1
                else:
                    if "ROIs" not in ws:
                        raise KeyError("non-two-photon data need ROIs in the adata file (MATLAB length(ROIs))")
                    nbr_piezo_layers = _matlab_length(ws["ROIs"])
                if _is_cell(orig.get("ROIs")):
                    for k in ("ROIs", "template", "act_map", "dx", "dy"):
                        if k in orig:
                            orig[k] = as_cell_list(orig[k])
                else:
                    for k in ("ROIs", "template", "act_map", "dx", "dy"):
                        if k in orig:
                            orig[k] = [orig[k]]
                filled = None
                if exp_type == 4:
                    orig["ROIs"], filled = _line_up_cameras(orig, folder, sel.stack_ids[stack_sel, 2], e)
                rois_l = orig.get("ROIs", [])
                no_rois = [0] * nbr_piezo_layers
                if rois_l and all(_n_cols(r) == 1 and is_empty(elements(r)[0].get("activity")) for r in rois_l):
                    log.info("No ROIs selected")
                    no_rois = [1] * nbr_piezo_layers
                elif exp_type == 0:  # the activity of widefield ROIs has the name of its channel
                    for z in range(nbr_piezo_layers):
                        try:
                            if "activity" not in elements(rois_l[z])[0]:
                                log.info("Activity has not been calculated for layer %d", z + 1)
                                no_rois[z] = 1
                        except (IndexError, TypeError, KeyError):
                            log.info("There is a problem with layer %d", z + 1)
                            no_rois[z] = 1
            else:
                mouse_id = str(animal_col[np.flatnonzero(expid_col == e)[0]])
                sec_template = None

            if nan_paradigm:
                session = _parse_comment(np.ravel(sel.comments[stack_sel]))
            else:
                session = paradigms[stack_sel]

            aux_rate = joined_aux_rate(folder, sel.stack_ids[stack_sel, 2]) if has_aux else None
            analysed: list = []
            if "aux_data" in ws and has_aux:
                aux_data = np.asarray(ws["aux_data"], dtype=np.float64)
                uexp = int(np.flatnonzero(sel.exp_ids[:, 1] == e)[0])
                with steps.step("aux channels", 0.3, 0.4):
                    for i, c in enumerate(include):
                        report(i / len(include))
                        name = total_chan_list[c]
                        methods = assign_aux_method(name, proj_id)
                        hit = np.flatnonzero(chan_id[uexp] == c)
                        if hit.size:
                            pdata = assign_processed_aux(aux_data[hit[0], :], methods, name, None, aux_rate)
                        else:
                            pdata = [(name, np.full((1, aux_data.shape[1]), np.nan))]
                        analysed.extend([*p, pulse_threshold(name) if hit.size else None] for p in pdata)

            frame_times = np.ravel(np.asarray(ws.get("frame_times", np.zeros(0)), dtype=np.float64))
            eyes, sides = {}, [side for side in ("", "R") if lft["eye" + side]]
            for i, side in enumerate(sides):
                with steps.step("eye video", 0.4 + 0.2 * i / len(sides), 0.4 + 0.2 * (i + 1) / len(sides)):
                    eyes[side] = _eye_values(ws, side, frame_times, e)
            licks = empty()
            if lft.ton and "ldata" in ws:
                try:
                    times = get_lick_times(ws["lmeta_data"], ws["aux_data"], ws["nbr_lframes"], scan_rate=ws["aux_scanrate"])
                except ValueError as err:
                    raise ValueError(f"ExpID {e}, .ton: {err}") from err
                licks = map_lick_to_frame_times(lick_times_video(ws["ldata"]), frame_times, times)
            if (eyes or lft.ton) and not frame_times.size:
                log.warning("ExpID %d has no image frames, so its eye and tongue video fields are empty", e)
            for zl in range(nbr_piezo_layers):
                here, layer_share = 0.6 + 0.4 * zl / nbr_piezo_layers, 0.4 / nbr_piezo_layers
                if tp == 0:
                    pm.update(projID=proj_id, uuid=uid, Acode=acode_s, nbr_piezo_layers=nbr_piezo_layers,
                              animal=mouse_id, animalNbr=sel.animal_ids.index(mouse_id) + 1,
                              siteNbr=int(sel.site_order[knd]), cortical_layer=sel.locations[knd],
                              ExpGroup=cur_exps.reshape(1, -1), lab_notes=notes_of(mouse_id))
                r = MatStruct(timepoint=tp + 1)
                r.update(_meta_info_values(meta_info, meta_info_columns, e))
                r.update(fields[e])
                r["piezo_layer"] = zl + 1
                r["comments"] = sel.comments[stack_sel]
                for p in analysed:
                    if p[0][:1].isdigit():
                        p[0] = "Z" + p[0]
                if aux_rate is not None:
                    r["aux_rate_hz"] = aux_rate
                if lft.owl:
                    r["owl"] = ws.get("owl", empty())
                ft_index = frame_times[zl::nbr_piezo_layers]
                if has_image_data:
                    if exp_type == 0:
                        r["fnames"] = np.array([_basename(p) for p in as_cell_list(orig.get("fnames", []))],
                                               dtype=object).reshape(1, -1)
                        if no_rois[zl] == 0:
                            with steps.step("activity", here, here + 0.2 * layer_share):
                                res = get_smoothed_rois(orig["ROIs"][zl])
                            r["act"], r["ROIinfo"] = res.act.astype(np.float32), res.roi_info
                            if res.act_fissa.size:
                                r["act_fissa"] = res.act_fissa.astype(np.float32)
                            if raw_act:
                                r["act_raw"] = np.vstack([np.ravel(x["activity"]) for x in elements(orig["ROIs"][zl])]).astype(np.float32)
                            if spikes is not None:
                                with steps.step(f"spikes of {len(res.act)} ROIs", here + 0.2 * layer_share, here + layer_share):
                                    r["spks"] = spikes(res.act - 1).astype(np.float32)
                        r["dx"] = orig["dx"][zl]
                        r["dy"] = orig["dy"][zl]
                        r["nbr_frames"] = np.asarray(orig["nbr_frames"], dtype=np.float64) / nbr_piezo_layers
                        r["template"] = orig["template"][zl]
                        r["act_map"] = orig["act_map"][zl]
                    if exp_type == 4:
                        r["nbr_frames"] = _nbr_frames_widefield(orig["meta_info"]) / nbr_piezo_layers
                        layer = orig["ROIs"][zl]
                        endings = _wf_endings(list(elements(layer)[0].keys()))
                        if len(endings) > 1:
                            frs = [read_frame_rate(folder / f"S1-T{e}{x}.wii") for x in endings]
                        else:
                            frs = [read_frame_rate(folder / f"S1-T{e}.wii")]
                        if any(f is None for f in frs):
                            raise ValueError(f"no frame rate in the .wii file(s) of ExpID {e}")
                        r.update(widefield_rois_for_proj_meta(layer, frs, raw_act=raw_act, exp_id=e))
                        if filled is not None:
                            r["filled_frames_ch610"] = filled
                    r["frame_times"] = ft_index.reshape(1, -1)
                    if aux_rate is not None:
                        stated = frs[0] if exp_type == 4 else stated_layer_rate(folder / f"S1-T{e}_{main}.ini")
                        r["frame_rate_hz"] = r["trace_rate_hz"] = _frame_rate(ft_index, r.get("nbr_frames", 0), aux_rate, stated, f"ExpID {e}")
                        if "spks" in r and zl == 0:
                            _check_spike_rate(r["frame_rate_hz"], f"ExpID {e}")
                    if sec_template is not None and not is_empty(sec_template):
                        r["template_sec"] = as_cell_list(sec_template)[zl] if _is_cell(sec_template) else sec_template
                    idx = ft_index.astype(np.int64) - 1
                    starts = _stack_starts(r.get("nbr_frames", 0), nbr_piezo_layers, zl)
                    for name, data, threshold in analysed:
                        if name in ("lickTimes", "rTMS_stim"):
                            r[name] = data
                        elif not is_empty(data):
                            d = np.asarray(data, dtype=np.float64).ravel()
                            d = sample_pulses(d, idx, starts, threshold) if threshold else d[idx]
                            r[re.sub(r"\s+", "_", name)] = d.astype(np.float32).reshape(1, -1)
                        else:
                            r[name] = data
                else:
                    if aux_rate is not None:
                        r["trace_rate_hz"] = aux_rate / 10 if downsample_behavior else aux_rate
                    for name, data, threshold in analysed:
                        key = name.replace(" ", "_")
                        d = np.asarray(data)
                        if downsample_behavior:
                            row, d = d.ndim == 2 and d.shape[0] == 1, d.ravel()
                            d = sample_pulses(d, np.arange(0, d.size, 10), threshold=threshold) if threshold else d[::10]
                            d = d.reshape(1, -1) if row else d
                        r[key] = d
                for side, values in eyes.items():
                    for name in ("pupil_diam", "pupil_pos", "blink", "facial_mov", "whisker_pos"):
                        r[name + side] = empty() if values is None else values[name][:, zl::nbr_piezo_layers]
                if lft.ton:
                    r["lick"] = licks[:, zl::nbr_piezo_layers]
                r["session"] = session
                if lft.vrd:
                    r["vrd"] = vrd
                    try:
                        yp = np.ravel(np.asarray(r["VRypos"], dtype=np.float64))
                        r["y_resets"] = (np.flatnonzero(np.diff(yp) < -4.5) + 2).reshape(1, -1)
                    except KeyError:
                        pass
                fields.check(e, r)
                cells[(zl, tp)] = r
            log.info("ExpID %d is done: %s", e, steps)
        n_rows = max((k[0] for k in cells), default=-1) + 1
        pm["rd"] = grid_struct_array(cells, n_rows, len(cur_exps))
        sites.append(pm)
    if filtered_exp_log:
        sites[0]["ExpLog"] = el
    return struct_array(sites)
