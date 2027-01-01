"""Batch processing of experiments by ExpID: the callbacks behind kalliope's data buttons.

Ports of calliope ``04_Calliope/kalliope_callback_register_exp.m``,
``04_Calliope/kalliope_callback_adata_check.m`` and the loop of kalliope's
"Calc act" button. Each function looks at the file types an experiment has and calls the
ExpID-level function of that kind of data.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .. import __version__
from ..io import recording
from ..projmeta._struct import as_cell_list
from ..protect import check_write, save_records
from ._site import Site
from ._usage import Usage

__all__ = ["ExpResult", "adata_check", "calc_act", "fix_registration", "inspect_adata", "register_exp"]

log = logging.getLogger(__name__)

_WID_FIELDS = ("wid_fnames", "roi_fnames", "wid_fnames_ch525")


class ExpResult(NamedTuple):
    """What one batch step did for one experiment.

    ``steps``: names of the functions that ran; ``adata_path``: the adata file written
    (None when nothing ran); ``error``: the exception that stopped the experiment (None
    when all steps ran); ``passed``: result of :func:`adata_check` (None: nothing was checked).
    """

    exp_id: int
    steps: tuple[str, ...]
    adata_path: Path | None
    error: Exception | None
    passed: bool | None = None


def _ids(exp_ids) -> list[int]:
    if isinstance(exp_ids, Iterable):
        return [int(e) for e in exp_ids]
    return [int(exp_ids)]


def _stacks(missing: str) -> dict[str, str]:
    """For the history of the adata file: that it does not hold the whole experiment."""
    return {"stacks": "only those present"} if missing == "skip" else {}


def _changed_at(path: Path) -> int | None:
    return path.stat().st_mtime_ns if path.is_file() else None


def _is_widefield(site: Site, exp_id: int) -> bool:
    """For an experiment whose first stack has no images: from the other stacks, else from the adata file."""
    from ..io import Adata

    path = site.adata_path(exp_id)
    return site.has_widefield(exp_id) or path.is_file() and any(n.startswith("first_frame") for n in Adata(path).variables)


def two_photon(file_types) -> bool:
    """Whether there are images of a two-photon microscope among :meth:`Site.file_types`."""
    return any(re.fullmatch(r"\d+\.bin", t) for t in file_types)


def register_exp(
    site: Site, exp_ids, *, reg_on_ch: int = 1, missing: str = "error", stop_on_error: bool = True
) -> list[ExpResult]:
    """Register the raw data of experiments and write their adata files.

    Port of calliope ``04_Calliope/kalliope_callback_register_exp.m``. Per experiment:
    two-photon data (``525.bin`` or ``610.bin``) are registered with
    :func:`register_bin_exp`, widefield data (any ``.wid``) with :func:`register_wid_exp`,
    and overview-camera videos (``owl.avi``) are processed with :func:`preprocess_owl_exp`.

    Parameters
    ----------
    site : Site
        Data locations and ExpLog.
    exp_ids : int or iterable of int
        Experiment IDs.
    reg_on_ch : int, default 1
        Channel two-photon data are registered on, 1 or 2 (MATLAB asks at the prompt when
        the project has a secondary channel).
    missing : {'error', 'skip'}
        What to do when raw files of some stacks of an experiment are absent: fail (as
        MATLAB), or process the stacks that are present.
    stop_on_error : bool, default True
        Raise the first error (as MATLAB). With False the error is stored in the result
        and the next experiment is processed.

    Returns
    -------
    list of ExpResult
        One entry per experiment, in order.
    """
    from ._behavior import preprocess_owl_exp
    from ._twophoton import register_bin_exp
    from ._widefield import register_wid_exp

    out = []
    for exp_id in _ids(exp_ids):
        log.info("Now processing exp %d", exp_id)
        steps: list[str] = []
        path = None
        error = None
        try:
            check_write(site.adata_path(exp_id))  # before the long calculation
            if not site.adata_path(exp_id).is_file():
                site.check_channels(exp_id)
            ftypes = site.file_types(exp_id)
            with Usage() as used, recording(channel=reg_on_ch, **_stacks(missing)):
                if two_photon(ftypes):
                    path = register_bin_exp(site, exp_id, reg_on_ch=reg_on_ch, missing=missing)
                    steps.append("register_bin")
                if any(".wid" in f for f in ftypes):
                    path = register_wid_exp(site, exp_id, missing=missing)
                    steps.append("register_wid")
                if "owl.avi" in ftypes:
                    path = preprocess_owl_exp(site, exp_id, missing=missing)
                    steps.append("preprocess_owl")
            if not steps and missing == "error" and not site.adata_path(exp_id).is_file():
                site.check_raw_files(exp_id)  # the file types are those of the first stack only
            log.info("exp %d: %s took %s; calliopy %s", exp_id, ", ".join(steps) or "nothing to register", used, __version__)
        except Exception as err:
            if stop_on_error:
                raise
            log.error("exp %d failed: %s", exp_id, err)
            error = err
        save_records()
        out.append(ExpResult(exp_id, tuple(steps), path, error))
    return out


def fix_registration(site: Site, exp_ids, method: str, *, stop_on_error: bool = True, **options) -> list[ExpResult]:
    """Register experiments again whose registration failed (kalliope's "Fix reg" button, ``FixregButtonPushed``).

    Parameters
    ----------
    site, exp_ids, stop_on_error
        As :func:`register_exp`.
    method : str
        One of :data:`FIX_REG_METHODS` except ``'Wid - Manual'``, which is a window
        (:func:`calliopy.viewers.run_register_widefield_exp_manual`).
    options
        ``'2p - Downsample in time'``: ``fta``, frames to average (default 3).
        ``'2p - Fix outliers'``: ``layers``, per ExpID the **0-based** layers to correct (default: all).
        ``'2p - Replace layers'``: ``z_plane`` and ``z_to_correct``, **0-based** layers.

    Notes
    -----
    ``'Wid - Boundary20'`` registers only experiments whose registration status is ``'FAILED'``, with a boundary of
    20 %, and replaces their adata file as a whole, with the ROIs in it, as MATLAB. All raw files have to be there.

    ``steps`` of a result is empty when the adata file was left as it is, because there was nothing to fix.
    """
    from . import _twophoton as tp
    from ._widefield import register_wid_exp

    layers = options.pop("layers", None) or {}
    todo = {
        "2p - Average z-planes": lambda e: tp.register_avgplanes_exp(site, e, **options),
        "2p - Downsample in time": lambda e: tp.register_downsample_exp(site, e, **options),
        "2p - Fix outliers": lambda e: tp.register_fixoutliers_exp(site, e, layers=layers.get(e), **options),
        "2p - Replace layers": lambda e: tp.correct_dxdy_exp(site, e, **options),
        "Wid - Boundary20": lambda e: register_wid_exp(site, e, frac_boundary=0.2, overwrite_flag=2, **options),
    }
    if method not in todo:
        raise ValueError(f"unknown Fix reg method {method!r}")
    out = []
    for exp_id in _ids(exp_ids):
        log.info("Now fixing the registration of exp %d (%s)", exp_id, method)
        path = error = None
        changed = False
        try:
            before = _changed_at(site.adata_path(exp_id))
            check_write(site.adata_path(exp_id))  # before the long calculation
            site.check_channels(exp_id)
            with recording(method=method):
                path = todo[method](exp_id)
            changed = _changed_at(path) != before
        except Exception as err:
            if stop_on_error:
                raise
            log.error("exp %d failed: %s", exp_id, err)
            error = err
        save_records()
        out.append(ExpResult(exp_id, (method,) if changed else (), path, error))
    return out


def calc_act(
    site: Site, exp_ids, *, calc_on_ch: int = 1, missing: str = "error", stop_on_error: bool = True,
    override: bool = False,
) -> list[ExpResult]:
    """Calculate the ROI activity of experiments and write it into their adata files.

    Port of the loop of kalliope's "Calc act" button (``CalcactButtonPushed``):
    :func:`calc_widefield_act_exp` for widefield experiments, :func:`calc_act_exp` for the
    others.

    Parameters
    ----------
    site, exp_ids, missing, stop_on_error
        As :func:`register_exp`.
    calc_on_ch : int, default 1
        Channel of two-photon data, 1 or 2.
    override : bool, default False
        Calculate the activity of two-photon data again if there is one (MATLAB ``override`` of ``calc_act.m``).

    Returns
    -------
    list of ExpResult

    Differences from MATLAB
    -----------------------
    Whether an experiment is widefield is decided per experiment; MATLAB decides from the
    first experiment of the batch and treats all the same.
    """
    from ._twophoton import calc_act_exp
    from ._widefield import calc_widefield_act_exp

    out = []
    for exp_id in _ids(exp_ids):
        log.info("Now calculating ROI act of exp %d", exp_id)
        steps: list[str] = []
        path = None
        error = None
        try:
            check_write(site.adata_path(exp_id))  # before the long calculation
            site.check_channels(exp_id)
            info = site.exp_info(exp_id)
            # the ExpID info lists the files only if the first stack has them
            if any(k in info for k in _WID_FIELDS) or "fnames" not in info and _is_widefield(site, exp_id):
                with recording(**_stacks(missing)):
                    path = calc_widefield_act_exp(site, exp_id, missing=missing)
                steps.append("calc_widefield_act")
            else:
                with recording(channel=calc_on_ch, recalculate=override, **_stacks(missing)):
                    path = calc_act_exp(site, exp_id, calc_on_ch=calc_on_ch, missing=missing, override=override)
                steps.append("calc_act")
        except Exception as err:
            if stop_on_error:
                raise
            log.error("exp %d failed: %s", exp_id, err)
            error = err
        save_records()
        out.append(ExpResult(exp_id, tuple(steps), path, error))
    return out


def adata_check(site: Site, exp_ids, *, stop_on_error: bool = True, recheck: bool = False) -> list[ExpResult]:
    """Run the adata checks of experiments.

    Port of calliope ``04_Calliope/kalliope_callback_adata_check.m``:
    :func:`wid_adata_check_exp` for experiments with ``.wid`` files and
    :func:`tpi_adata_check_exp` for experiments with ``.bin`` images.

    ``recheck``: check two-photon experiments also if the ExpLog has a raw-data status.

    Returns
    -------
    list of ExpResult

    Differences from MATLAB
    -----------------------
    MATLAB returns the ExpLog with the raw-data status the checks set; here the checks
    write their result into the adata file and the ExpLog is left as it is (the calliopy
    window saves :attr:`ExpResult.passed` if the installation can).
    """
    from ._twophoton import _tpi_check
    from ._widefield import _wid_check

    out = []
    for exp_id in _ids(exp_ids):
        steps: list[str] = []
        checks: list[bool | None] = []
        path = None
        error = None
        try:
            check_write(site.adata_path(exp_id))  # before the long calculation
            site.check_channels(exp_id)
            ftypes = site.file_types(exp_id)
            if any(".wid" in f for f in ftypes):
                path, ok = _wid_check(site, exp_id)
                checks.append(ok)
                steps.append("wid_adata_check")
            if two_photon(ftypes):
                path, ok = _tpi_check(site, exp_id, recheck=recheck)
                checks.append(ok)
                steps.append("tpi_adata_check")
            if not steps and site.adata_path(exp_id).is_file():
                site.check_raw_files(exp_id)
        except Exception as err:
            if stop_on_error:
                raise
            log.error("exp %d failed: %s", exp_id, err)
            error = err
        save_records()
        passed = all(checks) if checks and error is None and None not in checks else None
        out.append(ExpResult(exp_id, tuple(steps), path, error, passed))
    return out


def inspect_adata(site: Site, exp_id: int):
    """The figures of an experiment's adata check and the question whether it is good after all.

    Port of calliope ``04_Calliope/kalliope_callback_adata_inspect.m``:
    :func:`calliopy.viewers.wid_alignment_figures` for experiments with ``.wid`` files,
    :func:`calliopy.viewers.tpi_alignment_figures` for experiments with ``.bin`` images.

    Returns
    -------
    calliopy.viewers.AlignmentDecision
        "Yes" writes ``check_raw.passed = 1`` into the adata file.

    Raises
    ------
    ValueError
        The adata file has no ``check_raw``.
    LookupError
        The experiment has neither kind of file (MATLAB: "Something is horribly wrong").

    Differences from MATLAB
    -----------------------
    - An experiment with both kinds of files is asked about once, with the figures of the
      two-photon data (MATLAB asks twice and keeps the second answer).
    - The figure of the activity shows the ROI of each layer that differs most, not the mean of all.
    - Two-photon raw data that cannot be loaded leave out the figure that needs them.
    """
    from ..io import Adata
    from ..viewers import tpi_alignment_figures, wid_alignment_figures
    from ._widefield import read_adata_tform

    exp_id = int(exp_id)
    ftypes, path = site.file_types(exp_id), site.adata_path(exp_id)
    if two_photon(ftypes):
        decision = tpi_alignment_figures(path, site_figures=_site_roi_figures(site, exp_id))
        figure = _worst_activity_figure(site, exp_id)
        if figure is not None:
            decision.figures.append(("activity similarity", figure))
        return decision
    if any(".wid" in f for f in ftypes):
        origin = int(site.exp_info(exp_id)["site_id"])
        tforms = {}
        for name in ("tform", "tform_ch_map", "tform_ch525", "tform_ch610"):
            if name in Adata(path).variables:
                try:
                    matrix = read_adata_tform(path, name)
                except ValueError:
                    continue  # the figures say what is wrong if they need it
                tforms[name] = matrix if matrix.size else np.eye(3)  # an origin: not moved
        return wid_alignment_figures(path, None if origin == exp_id else site.adata_path(origin),
                                     exp_id=exp_id, site_id=origin, tforms=tforms)
    raise LookupError(f"experiment {exp_id} has neither widefield nor two-photon files")


def _check_raw_flags(path: Path) -> tuple[bool, bool]:
    from ..io import Adata
    from ..twophoton import tpi_inspection_flags

    adata = Adata(path)
    return tpi_inspection_flags(adata["check_raw"]) if "check_raw" in adata.variables else (False, False)


def _worst_activity_figure(site: Site, exp_id: int):
    """Stored and recalculated activity of the worst ROI of each layer, if the check found a difference and the raw data are there."""
    from ..io import Adata
    from ..twophoton import TPI_ACT_THRESHOLD, plot_tpi_activity_similarity
    from ._twophoton import worst_activity

    adata = Adata(site.adata_path(exp_id))
    check = adata["check_raw"] if "check_raw" in adata.variables else {}
    good = np.size(check.get("act_similarity", ())) == 0 or np.min(np.asarray(check["act_similarity"], dtype=np.float64)) > TPI_ACT_THRESHOLD
    if good and not any(np.any(np.asarray(check.get(k, 0), dtype=np.float64)) for k in ("rois_wrong", "frames_wrong")):
        return None
    try:
        return plot_tpi_activity_similarity(*worst_activity(site, exp_id))
    except (OSError, LookupError, ValueError) as err:
        log.warning("exp %d: the raw data cannot be loaded for the figure of the activity: %s", exp_id, err)
        return None


def _site_roi_figures(site: Site, exp_id: int) -> list:
    """The ROIs of each experiment of the site on its template, one figure per layer (``check_siteROIs.m``)."""
    from ..io import Adata
    from ..twophoton import plot_site_rois

    if not _check_raw_flags(site.adata_path(exp_id))[0]:
        return []
    table = site.exp_log_of(exp_id)
    expids = np.asarray(table["expid"])
    site_id = np.asarray(table["siteid"])[expids == exp_id][0]
    layers: dict[int, list[tuple]] = {}
    for e in np.unique(expids[np.asarray(table["siteid"]) == site_id]).tolist():
        try:
            adata = Adata(site.adata_path(e))
            templates, rois = as_cell_list(adata["template"]), as_cell_list(adata["ROIs"])
        except (OSError, KeyError, ValueError):
            continue  # not registered or without ROIs
        for k, (template, found) in enumerate(zip(templates, rois)):
            layers.setdefault(k, []).append((template, found, str(e)))
    return [plot_site_rois([t for t, _, _ in found], [r for _, r, _ in found], labels=[n for _, _, n in found],
                           title=f"site {site_id}, layer {k + 1}") for k, found in layers.items()]
