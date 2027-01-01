"""Two-photon processing by ExpID: the ExpLog/file shells of calliope's 2P functions.

Ports of the ExpID-level parts of calliope ``05_LoadData/register_bin.m`` (as called by
``04_Calliope/kalliope_callback_register_exp.m``), ``11_TwoPhoton/calc_act.m`` and
``11_TwoPhoton/tpi_adata_check.m``, and of the functions behind "Fix registration"
(``21_Analysis/register_exp_avgplanes.m``, ``register_exp_downsample.m``,
``register_exp_fixoutliers.m``, ``correct_dxdy.m``). Each function finds the files of an experiment through a
:class:`~calliopy.app.Site`, reads them with :mod:`calliopy.io`, calls the array core
in :mod:`calliopy.twophoton` and writes the adata file with the matching ``save_*``
function.

Partial raw data
----------------
Every function takes ``missing``: ``'error'`` (default, MATLAB behaviour) raises
``FileNotFoundError`` when a raw file of a stack is absent; ``'skip'`` processes the stacks
whose files are present and keeps MATLAB's layout for what is produced (see each function
for what a partial result contains). ``max_frames`` (not in MATLAB) reads only the first
frames of every file, for tests and quick looks.

Frame numbers and row offsets used inside this module are 0-based; stored values
(``nbr_frames``, ROI ``indices``) keep MATLAB's values.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from .._rates import adata_rates
from ..data import correct_line_shift
from ..explog import exp_log_rows
from ..io import Adata, MatStruct, load_bin, load_lvd, read_history, write_adata
from ..preprocessing import get_frame_times
from ..twophoton import (
    TPI_ROI_THRESHOLD,
    CalcActResult,
    fix_shift_outliers,
    neuropil_indices,
    plot_check_registration,
    register_bin,
    register_exp_avgplanes,
    register_exp_downsample,
    register_exp_fixoutliers,
    roi_similarity,
    save_calc_act_results,
    save_check_registration_figure,
    save_correct_dxdy_results,
    save_register_bin_results,
    save_register_exp_avgplanes_results,
    save_register_exp_downsample_results,
    save_register_exp_fixoutliers_results,
    tpi_adata_incomplete,
)
from ..twophoton._activity import _as_items, _indices, activity_or_nan
from ..twophoton._activity_streaming import LayerTask, stream_activity
from ..twophoton._registration import _file_frames, _ini_layer_settings, register_bin_frames
from ..twophoton._streaming import BinFrames, open_bin_frames, register_layers
from ..widefield._frames import shift_data
from . import _second_look
from ._site import Site, check_unchanged, file_state

__all__ = [
    "ShiftOutliers",
    "calc_act_exp",
    "correct_dxdy_exp",
    "find_shift_outliers_exp",
    "has_roi_activity",
    "open_raw",
    "register_avgplanes_exp",
    "register_bin_exp",
    "register_downsample_exp",
    "register_fixoutliers_exp",
    "tpi_adata_check_exp",
    "with_shifts",
]

log = logging.getLogger(__name__)

_LAYER_SHIFT_STACKS = {231419: -1}
"""Stacks whose layers ``load_bin.m`` rotates (``circshift(data, -1)``), hard-coded in MATLAB."""

_TEMPLATE_FRAMES = range(10, 30)
"""``register_bin.m``: ``template_frames = 11:30`` (here 0-based)."""


# ----------------------------------------------------------------------------- helpers
def _check_missing(missing: str) -> None:
    if missing not in ("error", "skip"):
        raise ValueError("missing must be 'error' or 'skip'")


def _paths(info: Any, key: str) -> list[str]:
    if key not in info:
        return []
    v = info[key]
    if isinstance(v, str):
        return [v] if v else []
    return [str(x) for x in np.asarray(v, dtype=object).ravel(order="F") if str(x)]


def _present(fnames: Sequence[str], missing: str, what: str = "raw file") -> list[int]:
    """0-based indices of the files that exist; raise for an absent one with ``'error'``."""
    present = [i for i, f in enumerate(fnames) if Path(f).is_file()]
    absent = [Path(fnames[i]).name for i in range(len(fnames)) if i not in present]
    if absent and missing == "error":
        raise FileNotFoundError(f"couldn't find {what} {', '.join(absent)}")
    if absent:
        log.warning("%s(s) absent, processing the present stacks only: %s", what, ", ".join(absent))
    if not present:
        raise FileNotFoundError(f"no {what} of this experiment is present")
    return present


def _frames_to_read(n_frames: int, n_layers: int, max_frames: int | None) -> int:
    if max_frames is None:
        return int(n_frames)
    if max_frames < n_layers:
        raise ValueError(f"max_frames must be at least the number of layers ({n_layers})")
    return int(min(n_frames, (int(max_frames) // n_layers) * n_layers))


def _read_layers(fname: str, n_layers: int, n_read: int | None) -> tuple[list[np.ndarray], int]:
    """First ``n_read`` frames of one ``.bin`` file split by layer (in-memory int16 copies).

    Returns the layers and the number of frames of the file (``load_bin`` ``nbr_frames``).
    """
    b = load_bin(fname, n_layers)
    n_file = int(np.ravel(b.nbr_frames)[0])
    n = n_file if n_read is None else int(n_read)
    if n > n_file:
        raise ValueError(f"{Path(fname).name} has {n_file} frames, {n} were requested")
    per_layer = n // n_layers
    return [np.array(lay[:, :, :per_layer]) for lay in b.data], n_file


def _rotate_layers(layers: list, fnames: Sequence[str]) -> list:
    for stack, k in _LAYER_SHIFT_STACKS.items():
        if any(f"S1-T{stack}" in Path(f).name for f in fnames):
            log.warning("layer order of stack %d rotated by %d (as load_bin.m)", stack, k)
            k = k % len(layers)
            return layers[-k:] + layers[:-k] if k else layers
    return layers


def _read_channel(names: Sequence[str], present: Sequence[int], n_layers: int,
                  max_frames: int | None = None) -> tuple[list[np.ndarray], np.ndarray]:
    """The files ``present`` of one channel joined per layer, and the frames read of each file (0: absent)."""
    layers: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    nbr = np.zeros(len(names))
    for i in present:
        b = load_bin(names[i], n_layers)
        n_read = _frames_to_read(int(np.ravel(b.nbr_frames)[0]), n_layers, max_frames)
        for k in range(n_layers):
            layers[k].append(np.array(b.data[k][:, :, : n_read // n_layers]))
        nbr[i] = n_read
    out = [np.concatenate(x, axis=2) if len(x) > 1 else x[0] for x in layers]
    return _rotate_layers(out, names), nbr


def _open_channel(names: Sequence[str], present: Sequence[int], n_layers: int,
                  max_frames: int | None = None, purpose: str | None = None) -> tuple[BinFrames, np.ndarray]:
    """As :func:`_read_channel`, for files that are read later, while they are registered."""
    if max_frames is not None:
        _frames_to_read(max_frames, n_layers, max_frames)  # refuses less than one frame per layer
    source = open_bin_frames([names[i] for i in present], n_layers, max_frames=max_frames,
                             order=_rotate_layers(list(range(n_layers)), names), purpose=purpose)
    nbr = np.zeros(len(names))
    nbr[list(present)] = source.counts
    return source, nbr


def _cells(value: Any) -> list:
    """A MATLAB ``1 x n`` cell (object array, list or single value) as a list."""
    if isinstance(value, np.ndarray) and value.dtype == object:
        return list(value.ravel(order="F"))
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _n_items(value: Any) -> int:
    """``size(x, 2)`` of a struct (array) as MATLAB reports it."""
    if isinstance(value, np.ndarray):
        return int(value.shape[1]) if value.ndim >= 2 else int(value.size)
    if isinstance(value, (list, tuple)):
        return len(value)
    return 1


def _first_item(value: Any) -> Any:
    items = _cells(value) if not isinstance(value, MatStruct) else [value]
    return items[0] if items else MatStruct()


def _has_field(value: Any, name: str) -> bool:
    item = _first_item(value)
    return isinstance(item, dict) and name in item


def _without_field(layer: Any, name: str) -> Any:
    """A layer's ROI struct array without field ``name`` (unchanged when no ROI has it)."""
    items = [layer] if isinstance(layer, MatStruct) else _cells(layer)
    if not any(isinstance(r, dict) and name in r for r in items):
        return layer
    out = np.empty((1, len(items)), dtype=object)
    out[0, :] = [MatStruct((k, v) for k, v in r.items() if k != name) for r in items]
    return out


def _checked_frame_count(frame_times: np.ndarray, n_frames: int, n_layers: int) -> int:
    """Frames of one stack to read after ``load_exp.m``'s check against the aux frame times."""
    n_aux = int(frame_times.size)
    if n_aux == n_frames:
        return n_frames
    dt = np.diff(frame_times)
    regular = dt.size > 0 and np.max(dt) / np.median(dt) < 1.5
    if regular and n_aux > n_frames:
        log.warning("NC WARNING! Probably scanning too fast for FPGA to stop in the same frame "
                    "--- %d frame(s) too many ---", n_aux - n_frames)
        return n_frames
    if regular and n_aux < n_frames:
        log.warning("CRITICAL WARNING! looks like a crashed stack where line galvo stopped running "
                    "--- %d frame(s) too few ---", n_frames - n_aux)
        return n_layers * (n_aux // n_layers)
    if n_aux > n_frames:
        log.warning("CRITICAL WARNING! This looks like a HD full crash file - careful this is a hack "
                    "that only rarely works --- %d frame(s) too many ---", n_aux - n_frames)
        return n_frames
    raise RuntimeError("Critical error - aux frames and bin frames do not match "
                       "(aux data longer than it should be)")


class _Registered(NamedTuple):
    data: list
    """Registered stacks per layer (int16)."""
    rows: np.ndarray
    """0-based rows of the loaded frames in the per-layer time line of the adata file."""


class _RegisteredFiles(NamedTuple):
    """The files of one channel and the shifts of the frames to read, see :func:`_registered_files`."""

    present: list[int]
    """0-based numbers of the files to read."""
    counts: list[int]
    """Frames to read of each of them, all layers together."""
    rows: np.ndarray
    shifts: list[np.ndarray]
    """``[nFrames x 2]`` per layer of the adata file."""


def _registered_files(fnames: Sequence[str], aux_files: Sequence[str], adata: Adata, n_layers: int,
                      missing: str, max_frames: int | None) -> _RegisteredFiles:
    """Which frames ``load_exp(ExpID, {'.lvd', '<ch>.bin'})`` reads for one channel, and their shifts.

    Frames per file come from ``adata.nbr_frames`` after the check against the aux frame
    times; the shifts of the frames read are taken from ``adata.dx``/``adata.dy`` at the
    file's position in the experiment.
    """
    nbr = np.ravel(np.asarray(adata["nbr_frames"], dtype=np.float64)).astype(np.int64)
    if nbr.size != len(fnames):
        raise ValueError(f"adata has nbr_frames for {nbr.size} files, the ExpLog lists {len(fnames)}")
    wanted = [i for i in range(len(fnames)) if nbr[i] > 0]
    present = _present([fnames[i] for i in wanted], missing)
    present = [wanted[i] for i in present]
    offsets = np.concatenate([[0], np.cumsum(nbr)]) // n_layers
    counts, rows = [], []
    for i in present:
        if i >= len(aux_files) or not Path(aux_files[i]).is_file():
            raise FileNotFoundError(f"no aux (.lvd) file for {Path(fnames[i]).name}")
        ft = get_frame_times(load_lvd(aux_files[i]).data[1])
        n_ok = _checked_frame_count(ft, int(nbr[i]), n_layers)
        per_layer = _frames_to_read(n_ok, n_layers, max_frames) // n_layers
        counts.append(per_layer * n_layers)
        rows.append(np.arange(offsets[i], offsets[i] + per_layer))
    rows_all = np.concatenate(rows)
    shifts = [np.column_stack([np.ravel(np.asarray(v, dtype=np.float64))[rows_all] for v in xy])
              for xy in zip(_cells(adata["dx"]), _cells(adata["dy"]), strict=True)]
    return _RegisteredFiles(present, counts, rows_all, shifts)


def _load_registered(fnames: Sequence[str], aux_files: Sequence[str], adata: Adata, n_layers: int,
                     missing: str, max_frames: int | None) -> _Registered:
    """``load_exp(ExpID, {'.lvd', '<ch>.bin'})`` for one channel: read, shift, correct line shift."""
    files = _registered_files(fnames, aux_files, adata, n_layers, missing, max_frames)
    layers: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    for i, count in zip(files.present, files.counts, strict=True):
        for k, lay in enumerate(_rotate_layers(_read_layers(fnames[i], n_layers, count)[0], fnames)):
            layers[k].append(lay)
    data = []
    for k in range(n_layers):
        d = np.concatenate(layers[k], axis=2) if len(layers[k]) > 1 else layers[k][0]
        layers[k] = []
        if k < len(files.shifts):
            d = shift_data(d, files.shifts[k][:, 0], files.shifts[k][:, 1])
            d = correct_line_shift(d, d.mean(axis=2, dtype=np.float64)).data
        data.append(d)
    return _Registered(data, files.rows)


def _stream_registered(fnames: Sequence[str], aux_files: Sequence[str], adata: Adata, n_layers: int,
                       missing: str, max_frames: int | None, rois: Sequence[Any], *, traces: bool,
                       neuropil: bool, projections: bool) -> list:
    """Activity of ``rois`` (per layer the pixels of every ROI, or None) in one channel.

    As :func:`calliopy.twophoton.calc_act` for the stacks of :func:`_load_registered`, which are never
    in memory as a whole.
    """
    files = _registered_files(fnames, aux_files, adata, n_layers, missing, max_frames)
    source = open_bin_frames([fnames[i] for i in files.present], n_layers,
                             order=_rotate_layers(list(range(n_layers)), fnames))
    if any(have < count for have, count in zip(source.counts, files.counts, strict=True)):
        raise ValueError("a raw data file has fewer frames than the adata file says")
    source = BinFrames(source.paths, source.frame_shape, files.counts, n_layers, source.order)
    tasks = [LayerTask(files.shifts[k] if k < len(files.shifts) else None, ix or [],
                       neuropil and ix is not None, projections)
             if projections or ix is not None else None for k, ix in enumerate(rois)]
    return stream_activity(source, tasks, traces=traces)


# ----------------------------------------------------------------------------- register_bin
def register_bin_exp(site: Site, exp_id: int, *, reg_on_ch: int = 1, missing: str = "error",
                     max_frames: int | None = None,
                     check_figure_dir: str | Path | None = None) -> Path:
    """Register the two-photon raw data of an experiment and create its adata file.

    Port of the ExpID shell of calliope ``05_LoadData/register_bin.m`` (as called by
    ``04_Calliope/kalliope_callback_register_exp.m``): the ``.bin`` files of the experiment
    (``site.exp_info(exp_id).fnames``, second channel ``sec_fnames``) are read with
    :func:`calliopy.io.load_bin`, the piezo layer count and z-step settings come from the
    ``.ini`` file of the first file, :func:`calliopy.twophoton.register_bin` registers
    them and :func:`calliopy.twophoton.save_register_bin_results` writes
    ``<adata_dir>/<user>/<animal>/Adata-S1-T<exp_id>.h5``.

    Parameters
    ----------
    site : Site
        Data locations and ExpLog.
    exp_id : int
        Experiment ID.
    reg_on_ch : int, default 1
        Channel to register on (1 or 2); forced to 1 without a second channel.
    missing : {'error', 'skip'}
        ``'error'``: raise ``FileNotFoundError`` when a ``.bin`` file of a stack is absent
        (MATLAB). ``'skip'``: register the stacks that are present; see Notes.
    max_frames : int, optional
        Read only the first ``max_frames`` frames of every file (rounded down to whole
        layer cycles; at least 30 frames per layer are needed for the template). Not in
        MATLAB.
    check_figure_dir : path, optional
        Folder under which the registration check figure is saved as
        ``<check_figure_dir>/<user>/<animal>/CheckReg-<site>_v<k>.png``; no figure when
        None.

    Returns
    -------
    pathlib.Path
        The adata file. When it already exists nothing is done (MATLAB: "Adata file
        already exists. Skipping.") and its path is returned.

    Notes
    -----
    With ``missing='skip'`` (or ``max_frames``) the file keeps MATLAB's layout: ``fnames``
    and ``aux_files`` list every stack of the ExpLog; ``nbr_frames`` (``1 x nFiles``)
    holds the frames registered from each file, **0 for an absent file**; ``dx``/``dy``
    hold one shift per registered frame. ``template``, ``act_map`` (and the line-shift
    estimate and the pad value they rest on) are computed from the registered frames
    only, so they differ from a registration of the whole experiment.
    ``template_sec`` has one plane per file, NaN for an absent one.

    Differences from MATLAB
    -----------------------
    - Locations come from ``site``; the adata file is found by name only
      (``Adata-S1-T<exp_id>.h5``; MATLAB's ``find_adata_file`` also finds other names).
    - The ``.ini`` file is read as MATLAB's ``readini`` reads it also when
      :func:`calliopy.io.read_ini` rejects it (conflicting tags).
    - The registration check figure is saved only when ``check_figure_dir`` is given,
      under that folder (MATLAB: a fixed sub-folder of the adata root).
    - ``missing`` and ``max_frames`` are additions.
    - The sampling rates are saved too (``aux_rate_hz``, ``frame_rate_hz``).
    - Kept from MATLAB: the layer rotation that ``load_bin.m`` applies to stack 231419.
    """
    _check_missing(missing)
    exp_id = int(exp_id)
    path = site.adata_path(exp_id)
    if path.is_file():
        log.info("Adata file already exists. Skipping.")
        return path
    before = file_state(path)
    info = site.exp_info(exp_id)
    fnames = _paths(info, "fnames")
    sec_fnames = _paths(info, "sec_fnames")
    if missing == "error":
        site.check_raw_files(exp_id)
    if not fnames:
        raise FileNotFoundError(f"experiment {exp_id} has no .bin files in the ExpLog")
    present = _present(fnames, missing, ".bin file")
    if sec_fnames:
        if len(sec_fnames) != len(fnames):
            raise ValueError("main and second channel list different numbers of files")
        sec_ok = set(_present(sec_fnames, missing, "second-channel .bin file"))
        present = [i for i in present if i in sec_ok]
        if not present:
            raise FileNotFoundError("no stack has both channels present")
    else:
        reg_on_ch = 1
    n_layers, zstep, flayer = _ini_layer_settings(fnames[present[0]][:-3] + "ini")

    if zstep > 0:
        data, nbr_frames = _read_channel(fnames, present, n_layers, max_frames)
        sec_data = _read_channel(sec_fnames, present, n_layers, max_frames)[0] if sec_fnames else None
        log.info("registering experiment %d: z-stack of %d frame(s)", exp_id, data[0].shape[2])
        result = register_bin(data, nbr_frames.reshape(1, -1), sec_data=sec_data, reg_on_ch=reg_on_ch,
                              template_frames=_TEMPLATE_FRAMES, fpga_frames_zstep=zstep,
                              fpga_frames_layer=flayer)
        del data, sec_data
    else:
        # the files are read while they are registered, a few frames at a time
        source, nbr_frames = _open_channel(fnames, present, n_layers, max_frames)
        sec = _open_channel(sec_fnames, present, n_layers, max_frames)[0] if sec_fnames else None
        if source.n_frames < _TEMPLATE_FRAMES[-1] + 1:
            raise ValueError(f"at least {_TEMPLATE_FRAMES[-1] + 1} frames per layer are needed "
                             f"for the registration template, {source.n_frames} were read")
        log.info("registering experiment %d: %d layer(s), %d frame(s) per layer",
                 exp_id, n_layers, source.n_frames)
        result = register_bin_frames(source, nbr_frames.reshape(1, -1), sec=sec, reg_on_ch=reg_on_ch,
                                     template_frames=_TEMPLATE_FRAMES)
    check_unchanged(path, before)
    aux_files = _paths(info, "aux_files")
    rates = None if "mean_data" in result else adata_rates(
        aux_files, images=[f if i in present else None for i, f in enumerate(fnames)], n_layers=n_layers)
    save_register_bin_results(path, result, aux_files=aux_files, fnames=fnames, rates=rates,
                              mouse_id=str(info["mouse_id"]), user_id=str(info["userID"]))
    if check_figure_dir is not None and "mean_data" not in result:
        fig = plot_check_registration(result["dx"], result["dy"], result["template"])
        folder = Path(check_figure_dir) / str(info["userID"]) / str(info["mouse_id"])
        save_check_registration_figure(fig, folder, int(info["site_id"]))
    return path


# ----------------------------------------------------------------------------- fix registration
class ShiftOutliers(NamedTuple):
    """What :func:`find_shift_outliers_exp` finds in the adata file of an experiment."""

    dx: list
    """Stored shifts ``[nFrames x 1]`` per layer."""
    dy: list
    layers: list[int]
    """0-based layers with outliers."""


def has_roi_activity(path: str | Path) -> bool:
    """Whether a ROI of the adata file has ``activity``."""
    path = Path(path)
    if not path.is_file():
        return False
    adata = Adata(path)
    return "ROIs" in adata.variables and any(_has_field(r, "activity") for r in _cells(adata["ROIs"]))


class _Raw(NamedTuple):
    data: list
    sec_data: list | None
    nbr_frames: np.ndarray
    files: dict[str, Any]


def _raw_of(site: Site, exp_id: int) -> _Raw:
    """All unregistered two-photon data of an experiment, both channels, and what a new adata file needs."""
    info = site.exp_info(exp_id)
    fnames, sec_fnames = _paths(info, "fnames"), _paths(info, "sec_fnames")
    if not fnames:
        raise FileNotFoundError(f"experiment {exp_id} has no two-photon (.bin) files")
    everything = _present(fnames, "error", ".bin file")
    if sec_fnames:
        if len(sec_fnames) != len(fnames):
            raise ValueError("main and second channel list different numbers of files")
        _present(sec_fnames, "error", "second-channel .bin file")
    n_layers = _ini_layer_settings(fnames[0][:-3] + "ini")[0]
    data, nbr = _read_channel(fnames, everything, n_layers)
    sec = _read_channel(sec_fnames, everything, n_layers)[0] if sec_fnames else None
    return _Raw(data, sec, nbr.reshape(1, -1),
                {"fnames": fnames, "aux_files": _paths(info, "aux_files"),
                 "mouse_id": str(info["mouse_id"]), "user_id": str(info["userID"])})


def _refuse_z_stack(path: Path) -> None:
    if path.is_file() and "mean_data" in Adata(path).variables:
        raise ValueError(f"{path.name} is a z stack: there is no registration over time to fix")


def _for_template(raw: _Raw) -> _Raw:
    if raw.data[0].shape[2] < _TEMPLATE_FRAMES[-1] + 1:
        raise ValueError(f"at least {_TEMPLATE_FRAMES[-1] + 1} frames per layer are needed "
                         f"for the registration template, there are {raw.data[0].shape[2]}")
    return raw


def _stored_shifts(path: Path) -> tuple[list, list]:
    if not path.is_file():
        raise FileNotFoundError("Found no Adata file - register the data first")
    _refuse_z_stack(path)
    adata = Adata(path)
    if not {"dx", "dy"} <= set(adata.variables):
        raise ValueError(f"{path.name} has no two-photon registration (dx, dy)")
    return tuple([np.asarray(v, dtype=np.float64).reshape(-1, 1) for v in _cells(adata[n])] for n in ("dx", "dy"))


def _matching(raw: _Raw, dx: list) -> _Raw:
    if len(raw.data) != len(dx) or raw.data[0].shape[2] != dx[0].size:
        raise ValueError(f"the raw data have {len(raw.data)} layer(s) of {raw.data[0].shape[2]} frames, the adata "
                         f"file has shifts for {len(dx)} layer(s) of {dx[0].size} frames: register the data again")
    return raw


def register_avgplanes_exp(site: Site, exp_id: int) -> Path:
    """Register all z-planes on their average and save (calliopy's "2p - Average z-planes").

    Port of the ExpID shell of calliope ``21_Analysis/register_exp_avgplanes.m`` with its defaults
    around :func:`calliopy.twophoton.register_exp_avgplanes`. The ROIs of the adata file stay; their
    activity is still that of the old registration (as in MATLAB), see :func:`has_roi_activity`.

    Differences from MATLAB: a z stack is refused, as are fewer than 30 frames per layer.
    """
    path = site.adata_path(exp_id)
    _refuse_z_stack(path)
    raw = _for_template(_raw_of(site, exp_id))
    log.info("Now registering exp %d using a z-plane average", exp_id)
    result = register_exp_avgplanes(raw.data, template_frames=_TEMPLATE_FRAMES, nbr_frames=raw.nbr_frames,
                                    sec_data=raw.sec_data)
    return save_register_exp_avgplanes_results(path, result, template_frames=_TEMPLATE_FRAMES, **raw.files)


def register_downsample_exp(site: Site, exp_id: int, *, fta: int = 3) -> Path:
    """Register on averages of ``fta`` frames and save (calliopy's "2p - Downsample in time").

    Port of the ExpID shell of calliope ``21_Analysis/register_exp_downsample.m`` around
    :func:`calliopy.twophoton.register_exp_downsample`; for the ROIs see :func:`register_avgplanes_exp`.

    Differences from MATLAB: a z stack is refused, as are fewer than 30 frames per layer.
    """
    if int(fta) != fta or fta < 1:
        raise ValueError("the number of frames to average must be a whole number of 1 or more")
    path = site.adata_path(exp_id)
    _refuse_z_stack(path)
    raw = _for_template(_raw_of(site, exp_id))
    if fta > raw.data[0].shape[2]:
        raise ValueError(f"cannot average {fta} frames: there are {raw.data[0].shape[2]} per layer")
    log.info("Now registering exp %d on averages of %d frames", exp_id, fta)
    result = register_exp_downsample(raw.data, fta=int(fta), template_frames=_TEMPLATE_FRAMES,
                                     nbr_frames=raw.nbr_frames, sec_data=raw.sec_data)
    return save_register_exp_downsample_results(path, result, fta=int(fta), template_frames=_TEMPLATE_FRAMES, **raw.files)


def find_shift_outliers_exp(site: Site, exp_id: int) -> ShiftOutliers:
    """The stored shifts of an experiment and the layers where some are more than 5 SD from the mean.

    First half of calliope ``21_Analysis/register_exp_fixoutliers.m``: what it plots before it asks
    "Do you want to correct?". Reads only the adata file.
    """
    dx, dy = _stored_shifts(site.adata_path(exp_id))
    return ShiftOutliers(dx, dy, [k for k, (x, y) in enumerate(zip(dx, dy))
                                  if fix_shift_outliers(x, y, 5, correct=False).corrected])


def register_fixoutliers_exp(site: Site, exp_id: int, *, layers: Sequence[int] | None = None) -> Path:
    """Replace outlying shifts by the mean of their neighbours and save (calliopy's "2p - Fix outliers").

    Port of the ExpID shell of calliope ``21_Analysis/register_exp_fixoutliers.m`` around
    :func:`calliopy.twophoton.register_exp_fixoutliers`. ``layers``: the **0-based** layers to correct
    (default all); MATLAB asks for each. Nothing is read or written when there is nothing to correct.
    """
    path = site.adata_path(exp_id)
    dx, dy, found = find_shift_outliers_exp(site, exp_id)
    wanted = [k in found and (layers is None or k in layers) for k in range(len(dx))]
    if not any(wanted):
        log.info("exp %d: no fixing necessary", exp_id)
        return path
    raw = _matching(_raw_of(site, exp_id), dx)
    result = register_exp_fixoutliers(dx, dy, correct=wanted, data=raw.data, sec_data=raw.sec_data,
                                      nbr_frames=raw.nbr_frames)
    save_register_exp_fixoutliers_results(path, result)
    return path


def with_shifts(site: Site, exp_id: int, dx: list, dy: list, layers: Sequence[int],
                opened: tuple[BinFrames, BinFrames | None, np.ndarray] | None = None) -> MatStruct:
    """What :func:`calliopy.twophoton.correct_dxdy` returns for new shifts of ``layers`` (0-based), from the raw files,
    which are read a few frames at a time. The other layers are None in the images.
    ``opened``: what :func:`open_raw` has returned, if it was called already."""
    source, sec, nbr = open_raw(site, exp_id, dx) if opened is None else opened
    reg = register_layers(source, sec=sec, shifts=[np.column_stack([x, y]) for x, y in zip(dx, dy, strict=True)],
                          segments=_file_frames(nbr, source.n_layers) if sec is not None else ())

    def of_layers(values):
        return [v if k in layers else None for k, v in enumerate(values)]

    out = MatStruct(dx=dx, dy=dy, act_map=of_layers(i.act_map for i in reg.images),
                    template=of_layers(i.template for i in reg.images))
    if sec is not None:
        out["act_map_sec"] = of_layers(i.act_map for i in reg.sec_images)
        out["template_sec"] = of_layers(np.stack(i.segments, axis=2) for i in reg.sec_images)
    return out


def open_raw(site: Site, exp_id: int, dx: list, purpose: str | None = None) -> tuple[BinFrames, BinFrames | None, np.ndarray]:
    """The raw files that the shifts ``dx`` (one array per layer) belong to: both channels, and the frames of each file.
    ``purpose``: what they are read for, for the log.

    Raises :class:`FileNotFoundError` if a file is not there, :class:`ValueError` if they do not fit the shifts.
    """
    info = site.exp_info(exp_id)
    fnames, sec_fnames = _paths(info, "fnames"), _paths(info, "sec_fnames")
    if not fnames:
        raise FileNotFoundError(f"experiment {exp_id} has no two-photon (.bin) files")
    everything = _present(fnames, "error", ".bin file")
    n_layers = _ini_layer_settings(fnames[0][:-3] + "ini")[0]
    source, nbr = _open_channel(fnames, everything, n_layers, None, purpose)
    if source.n_layers != len(dx) or source.n_frames != dx[0].size:
        raise ValueError(f"the raw data have {source.n_layers} layer(s) of {source.n_frames} frames, the adata "
                         f"file has shifts for {len(dx)} layer(s) of {dx[0].size} frames: register the data again")
    sec = None
    if sec_fnames:
        if len(sec_fnames) != len(fnames):
            raise ValueError("main and second channel list different numbers of files")
        sec = _open_channel(sec_fnames, _present(sec_fnames, "error", "second-channel .bin file"), n_layers, None, purpose)[0]
    return source, sec, nbr


def correct_dxdy_exp(site: Site, exp_id: int, *, z_plane: int, z_to_correct: Sequence[int]) -> Path:
    """Give layers the shifts of another layer and save (calliopy's "2p - Replace layers").

    Port of the ExpID shell of calliope ``21_Analysis/correct_dxdy.m`` with ``recalc = 1`` and
    ``'z_plane'`` around :func:`calliopy.twophoton.correct_dxdy`. ``z_plane``: the **0-based** layer
    whose shifts are used, ``z_to_correct``: the **0-based** layers that get them.

    Differences from MATLAB: kalliope calls ``correct_dxdy(ExpID, 1)`` without saying which layers, which
    always fails; here they are arguments.
    """
    path = site.adata_path(exp_id)
    dx, dy = _stored_shifts(path)
    targets = sorted({int(k) for k in z_to_correct})
    if len(dx) < 2:
        raise ValueError(f"experiment {exp_id} has one layer: there is no other to take the shifts from")
    if not targets or z_plane in targets or not all(0 <= k < len(dx) for k in (z_plane, *targets)):
        raise ValueError(f"choose one layer to take the shifts from and others to replace, from 1 to {len(dx)}")
    log.info("Now registering exp %d, layer(s) %s with the shifts of layer %d", exp_id,
             ", ".join(str(k + 1) for k in targets), z_plane + 1)
    for k in targets:
        dx[k], dy[k] = dx[z_plane], dy[z_plane]
    result = with_shifts(site, exp_id, dx, dy, targets)
    return save_correct_dxdy_results(path, result, z_plane=int(z_plane), z_to_correct=targets)


# ----------------------------------------------------------------------------- calc_act
def calc_act_exp(site: Site, exp_id: int, *, calc_on_ch: int = 1, missing: str = "error",
                 override: bool = False, max_frames: int | None = None) -> Path:
    """Calculate ROI and neuropil activity and projections and write them into the adata file.

    Port of the ExpID shell of calliope ``11_TwoPhoton/calc_act.m`` for two-photon data:
    the checks on the adata file, ``load_exp(ExpID, {'.lvd', '<ch>.bin'})`` (raw frames
    shifted with the adata's ``dx``/``dy`` and line-shift corrected), the values of
    :func:`calliopy.twophoton.calc_act`, calculated while the files are read, a few frames at a time, and
    :func:`calliopy.twophoton.save_calc_act_results`.

    Parameters
    ----------
    site : Site
        Data locations and ExpLog.
    exp_id : int
        Experiment ID.
    calc_on_ch : int, default 1
        Channel of the ROI activity (1 main, 2 second channel).
    missing : {'error', 'skip'}
        ``'error'``: raise ``FileNotFoundError`` when a raw file (``.bin`` or ``.lvd``) of a
        stack is absent (MATLAB). ``'skip'``: use the stacks that are present; see Notes.
    override : bool, default False
        Recompute even when the activity exists (MATLAB ``override``).
    max_frames : int, optional
        Read only the first ``max_frames`` frames of every file. Not in MATLAB.

    Returns
    -------
    pathlib.Path
        The adata file (also when MATLAB's checks stop before computing: no ROIs selected,
        activity already calculated, z-stack; this is logged).

    Raises
    ------
    FileNotFoundError
        No adata file (MATLAB: "Found no Adata file - register data and select ROIs
        first") or an absent raw file with ``missing='error'``.
    ValueError
        The adata file is not two-photon data (widefield data:
        ``calc_widefield_act_exp``).

    Notes
    -----
    With ``missing='skip'`` or ``max_frames`` the ROI and neuropil ``activity`` hold only
    the frames read (``[nFramesRead x 1]``, in the order of the files), and the pad value
    of the shift, the line-shift estimate and the ``projections`` rest on those frames.
    ``projections`` is written only when the file has none (MATLAB's ``add_variable``).

    Differences from MATLAB
    -----------------------
    - ``ROI_fissa`` is not run (FISSA is not a dependency): ``activity_fissa_corrected``
      is not written, and when the ROI activity is recomputed an existing
      ``activity_fissa_corrected`` (from an earlier MATLAB run) is removed from the ROIs,
      since it no longer belongs to the new ``activity``.
    - ``calc_on_ch=2`` loads both channels: MATLAB loads only the second one and then
      fails computing the neuropil and projections on the main channel (``data``
      undefined).
    - The shifts of each file's frames are taken at the file's position in ``dx``/``dy``
      also when the aux check shortens a stack (MATLAB then used the first shifts of the
      vector for all frames, misaligning the later stacks).
    - The ``.ach`` file is not read (only the frame channel of the ``.lvd`` is needed).
    - ``override == 2`` (compute without saving) is not ported.
    - The activity of ROIs whose field ``present`` is 0 is NaN.
    """
    _check_missing(missing)
    if calc_on_ch not in (1, 2):
        raise ValueError("calc_on_ch must be 1 or 2")
    exp_id = int(exp_id)
    path = site.adata_path(exp_id)
    if not path.is_file():
        raise FileNotFoundError("Found no Adata file - register data and select ROIs first")
    before = file_state(path)
    adata = Adata(path)
    names = set(adata.variables)
    if "mean_data" in names:
        log.info("This is probably a Z stack - aborting calc act.")
        return path
    fn = _cells(adata["fnames"]) if "fnames" in names else []
    if not fn or str(fn[0]).endswith(".wid"):
        raise ValueError("This is widefield data: use calc_widefield_act_exp")
    if not str(fn[0]).endswith(".bin"):
        raise ValueError("This is an unknown type of experiment (or no fnames in Adata file)")
    rois = _cells(adata["ROIs"])
    skip_act_calc = False
    if not override:
        if all(_n_items(r) == 1 for r in rois):
            log.info("No ROIs selected - select ROIs before calculating activity")
            return path
        if all(_has_field(r, "activity") for r in rois):
            np_cells = _cells(adata["np"]) if "np" in names else []
            if "projections" not in names or not (np_cells and _has_field(np_cells[0], "indices")):
                log.info("Projections and NP have not been calculated - will add these now")
                skip_act_calc = True
            else:
                log.info("ROI activity already calculated")
                return path
    info = site.exp_info(exp_id)
    fnames = _paths(info, "fnames")
    aux_files = _paths(info, "aux_files")
    if missing == "error":
        site.check_raw_files(exp_id)
    if not fnames:
        raise FileNotFoundError(f"experiment {exp_id}: the first stack has no .bin file")
    present = [i for i, f in enumerate(fnames) if Path(f).is_file()] or [0]
    n_layers = _ini_layer_settings(fnames[present[0]][:-3] + "ini")[0]
    sec_fnames = _paths(info, "sec_fnames")
    if calc_on_ch == 2 and not sec_fnames:
        raise ValueError("calc_on_ch=2 but the experiment has no second channel")
    if not skip_act_calc:  # ROI_fissa is not run: drop a FISSA trace of an earlier run
        rois = [_without_field(r, "activity_fissa_corrected") for r in rois]
    items = [_as_items(r) for r in rois]
    indices = [[_indices(s) for s in layer] if layer and all("indices" in s for s in layer) else None for layer in items]
    log.info("Calculating activity")
    # stored projections are kept (add_variable), so they are not calculated in vain
    new_projections = "projections" not in names
    read = (aux_files, adata, n_layers, missing, max_frames, indices)
    main = _stream_registered(fnames, *read, traces=calc_on_ch == 1 and not skip_act_calc, neuropil=True,
                              projections=new_projections)
    act = main if calc_on_ch == 1 or skip_act_calc else _stream_registered(
        sec_fnames, *read, traces=True, neuropil=False, projections=False)
    n_pixels = np.asarray(_cells(adata["template"])[0]).size
    out_np: list = []
    for q, layer in enumerate(items):
        if indices[q] is None:
            out_np.append([])
            continue
        out_np.append([MatStruct(indices=neuropil_indices(n_pixels, layer), activity=main[q].neuropil)])
        if not skip_act_calc:
            items[q] = [MatStruct(s, activity=activity_or_nan(s, act[q].traces[:, i : i + 1])) for i, s in enumerate(layer)]
    res = CalcActResult(items, out_np, MatStruct(
        (k, [layer.projections[k] for layer in main] if new_projections else []) for k in ("mean", "median", "max", "std")))
    check_unchanged(path, before)
    save_calc_act_results(path, res, rois_recalculated=not skip_act_calc)
    log.info("----Done calculating activity of Exp!----")
    return path


# ----------------------------------------------------------------------------- tpi_adata_check
def _stored_rows(rois: list, rows: np.ndarray, n_full: int) -> list:
    """ROIs with ``activity`` cut to the frames loaded (when it covers the whole experiment)."""
    out = []
    for layer in rois:
        items = []
        for r in _cells(layer) if not isinstance(layer, MatStruct) else [layer]:
            r = MatStruct(r)
            act = np.asarray(r["activity"])
            if act.shape[0] == n_full and n_full != rows.size:
                r["activity"] = act[rows]
            elif act.shape[0] != rows.size:
                raise ValueError(f"stored activity has {act.shape[0]} frames, {rows.size} were loaded")
            items.append(r)
        out.append(items)
    return out


def tpi_adata_check_exp(site: Site, exp_id: int, *, missing: str = "error", recheck: bool = False,
                        max_frames: int | None = None) -> Path:
    """Check the adata file of a two-photon experiment against its raw data (``check_raw``).

    Port of the ExpID shell of calliope ``11_TwoPhoton/tpi_adata_check.m`` for one ExpID:
    the skips (already checked in the ExpLog, no adata file, incomplete adata:
    :func:`calliopy.twophoton.tpi_adata_incomplete`), the site's ROIs for the alignment
    check, and the activity of the ROIs calculated again from the raw data, a few frames at a time.

    The ExpLog raw-data status is **not** updated (MATLAB ``update_raw_data_status``):
    the database is read-only here. The result is only written into the adata file as
    ``check_raw`` (``passed``, ``roi_similarity``, ``act_similarity``).

    Parameters
    ----------
    site : Site
        Data locations and ExpLog.
    exp_id : int
        Experiment ID.
    missing : {'error', 'skip'}
        ``'error'``: raise when a raw file of a stack is absent (MATLAB). ``'skip'``: check
        on the stacks that are present: the stored activity is compared on the frames of
        those stacks only.
    recheck : bool, default False
        Check also when the ExpLog already has a raw-data status (MATLAB skips). Not in
        MATLAB.
    max_frames : int, optional
        Read only the first ``max_frames`` frames of every file. Not in MATLAB.

    Returns
    -------
    pathlib.Path
        The adata file (also when the check is skipped; the reason is logged).

    Differences from MATLAB
    -----------------------
    - No ExpLog update (see above); ``recheck``, ``missing`` and ``max_frames`` are
      additions.
    - Besides the mean over the ROIs of a layer (``act_similarity``), each ROI is compared in random frames, with
      code that *Calculate activity* does not use (``app/_second_look.py``). ``rois_wrong`` and ``frames_wrong`` say
      how many differ, ``worst_roi`` which ROI (1-based) differs most.
    - Activity of the second channel is compared with the second channel (as the history of the adata file says);
      MATLAB always takes ``'525.bin'``.
    - The result of a new check replaces an older one; MATLAB keeps the first one in the adata file.
    - A project whose main channel is not ``ch525`` raises ``ValueError``: MATLAB
      requests ``'525.bin'`` and fails when that is not the main channel.
    """
    return _tpi_check(site, exp_id, missing, recheck, max_frames)[0]


def _tpi_check(site: Site, exp_id: int, missing: str = "error", recheck: bool = False,
               max_frames: int | None = None) -> tuple[Path, bool | None]:
    """:func:`tpi_adata_check_exp`, also with whether the check passed (None: it was skipped)."""
    _check_missing(missing)
    exp_id = int(exp_id)
    path = site.adata_path(exp_id)
    el = site.exp_log_of(exp_id)
    rows_el = exp_log_rows(el, exp_id)
    if rows_el.size == 0:
        raise LookupError(f"no experiment {exp_id} in the ExpLog")
    status = np.asarray(el["rawdatastatus"], dtype=object)[rows_el[0]]
    try:
        checked = not math.isnan(float(np.ravel(np.asarray(status, dtype=np.float64))[0]))
    except (TypeError, ValueError, IndexError):
        checked = False
    if checked and not recheck:
        log.info("ExpID %d is already checked - skipping", exp_id)
        return path, None
    if not path.is_file():
        log.info("Found no Adata file - skipping")
        return path, None
    before = file_state(path)
    adata = Adata(path)
    names = set(adata.variables)
    if "ROIs" not in names:
        log.info("Found no ROIs in adata file - skipping")
        return path, None
    values = {n: adata[n] for n in ("ROIs", "template", "act_map", "np", "projections") if n in names}
    values["ROIs"] = _cells(values["ROIs"])
    for n in ("template", "act_map", "np"):
        if n in values:
            values[n] = _cells(values[n])
    if isinstance(values.get("projections"), dict):
        values["projections"] = MatStruct((k, _cells(v)) for k, v in values["projections"].items())
    reason = tpi_adata_incomplete(values)
    if reason:
        log.info("%s - skipping", reason)
        return path, None
    info = site.exp_info(exp_id)
    pdef = site.defaults(site.project(exp_id))
    if pdef.main_channel != "ch525":
        raise ValueError("tpi_adata_check loads '525.bin', which is not the main channel of this project")
    rois = values["ROIs"]
    shapes = [np.shape(t) for t in values["template"]]
    site_id = int(info["site_id"])
    site_rois = site_shapes = None
    if exp_id != site_id:
        sa = Adata(site.adata_path(site_id))
        site_rois = _cells(sa["ROIs"])
        site_shapes = [np.shape(t) for t in _cells(sa["template"])]
    if missing == "error":
        site.check_raw_files(exp_id)
    channel = _activity_channel(path)
    found, rois_cut = _compare(info, adata, rois, channel, missing, max_frames)
    act = np.array([[f.similarity for f in found]])
    n_wrong = np.array([[float(len(f.wrong_rois)) for f in found]])
    roi_sim = 1.0 if exp_id == site_id else roi_similarity(site_rois, site_shapes, rois_cut, shapes)
    passed = bool(all(f.good for f in found) and roi_sim > TPI_ROI_THRESHOLD)
    log.info("ExpID %d %s quality control (activity similarity %s, %d ROIs differ, image similarity %s)", exp_id,
             "passed" if passed else "failed", np.ravel(act), int(n_wrong.sum()), roi_sim)
    check_unchanged(path, before)
    write_adata(path, {"check_raw": MatStruct(passed=np.float64(passed), roi_similarity=np.float64(roi_sim), act_similarity=act,
                                              rois_wrong=n_wrong, frames_wrong=np.array([[float(f.wrong_frames) for f in found]]),
                                              worst_roi=np.array([[float(f.worst + 1) for f in found]]))},
                "Check adata", settings={"passed": passed, "channel": channel})
    return path, passed


def _compare(info: Any, adata: Adata, rois: list, channel: int, missing: str = "error", max_frames: int | None = None,
             only: Sequence[int] | None = None) -> tuple[list[_second_look.Compared], list]:
    """The stored activity of each layer against the raw files, and the ROIs with their activity in the frames that were compared.

    ``only``: one ROI of each layer (0-based, -1: none), in every frame.
    """
    fnames = _paths(info, "sec_fnames" if channel == 2 else "fnames")
    if not fnames:
        raise ValueError(f"the experiment has no two-photon files of channel {channel}")
    _present(fnames, missing)
    shifts = [np.column_stack([np.ravel(np.asarray(v, dtype=np.float64)) for v in xy])
              for xy in zip(_cells(adata["dx"]), _cells(adata["dy"]), strict=True)]
    n_layers = len(shifts)
    counts = (np.ravel(np.asarray(adata["nbr_frames"], dtype=np.float64)).astype(np.int64) // n_layers).tolist()
    n = {np.size(s["activity"]) for layer in rois for s in _as_items(layer)}
    if len(counts) == len(fnames) and n <= {sum(counts)} and max_frames is None and all(Path(f).is_file() for f in fnames):
        names, rois = fnames, [list(_as_items(layer)) for layer in rois]
    else:  # stacks are missing, or were cut off: which frames there are is worked out as for Calculate activity
        files = _registered_files(fnames, _paths(info, "aux_files"), adata, n_layers, missing, max_frames)
        names, counts, shifts = [fnames[i] for i in files.present], [c // n_layers for c in files.counts], files.shifts
        rois = _stored_rows(rois, files.rows, sum(np.ravel(np.asarray(adata["nbr_frames"], dtype=np.float64)).astype(np.int64)) // n_layers)
    keep = [(f, c) for f, c in zip(names, counts, strict=True) if c]
    parts = [_second_look.rois_to_compare(layer) for layer in rois]
    if only is not None:
        parts = [([k], [ix[nr.index(k)]], act[:, [nr.index(k)]]) if k in nr else ([], [], act[:, :0])
                 for k, (nr, ix, act) in zip(only, parts, strict=True)]
    found = _second_look.compare_two_photon(
        [_second_look.two_photon_file(f) for f, _ in keep], [c for _, c in keep], shifts, [p[1] for p in parts], [p[2] for p in parts],
        order=_rotate_layers(list(range(n_layers)), fnames), sample=None if only is not None else _second_look.SAMPLE)
    return [f._replace(wrong_rois=tuple(p[0][k] for k in f.wrong_rois), worst=p[0][f.worst] if f.worst >= 0 else -1)
            for f, p in zip(found, parts, strict=True)], rois


def worst_activity(site: Site, exp_id: int) -> tuple[list, list[np.ndarray]]:
    """Per layer the ROI whose stored activity differs most from the raw data, and its trace calculated again."""
    path = site.adata_path(exp_id)
    adata = Adata(path)
    info, rois, channel = site.exp_info(exp_id), _cells(adata["ROIs"]), _activity_channel(path)
    worst = [int(k) - 1 for k in np.ravel(adata["check_raw"].get("worst_roi", ()))]
    if len(worst) != len(rois):  # an older check
        worst = [f.worst for f in _compare(info, adata, rois, channel)[0]]
    found, rois = _compare(info, adata, rois, channel, only=worst)
    shown = [(layer, k, f.again) for layer, k, f in zip(rois, worst, found, strict=True) if k >= 0]
    return [[layer[k]] for layer, k, _ in shown], [again for _, _, again in shown]


def _activity_channel(path: Path) -> int:
    """The channel the stored activity was calculated on, from the history of the adata file; 1 if it does not say."""
    for entry in reversed(read_history(path)):
        if entry["step"] == "Calculate activity" and "ROIs" in entry["variables"]:
            return int(entry["settings"].get("channel", 1))
    return 1
