"""Batch processing of experiments by ExpID: the callbacks behind kalliope's data buttons.

Ports of calliope ``04_Calliope/kalliope_callback_register_exp.m``,
``04_Calliope/kalliope_callback_adata_check.m`` and the loop of kalliope's
"Calc act" button. Each function looks at the file types an experiment has and calls the
ExpID-level function of that kind of data.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

from ..protect import check_write, save_records
from ._site import Site

__all__ = ["ExpResult", "adata_check", "calc_act", "register_exp"]

log = logging.getLogger(__name__)

_WID_FIELDS = ("wid_fnames", "roi_fnames", "wid_fnames_ch525")


class ExpResult(NamedTuple):
    """What one batch step did for one experiment.

    ``steps``: names of the functions that ran; ``adata_path``: the adata file written
    (None when nothing ran); ``error``: the exception that stopped the experiment (None
    when all steps ran).
    """

    exp_id: int
    steps: tuple[str, ...]
    adata_path: Path | None
    error: Exception | None


def _ids(exp_ids) -> list[int]:
    if isinstance(exp_ids, Iterable):
        return [int(e) for e in exp_ids]
    return [int(exp_ids)]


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
            ftypes = site.file_types(exp_id)
            if "525.bin" in ftypes or "610.bin" in ftypes:
                path = register_bin_exp(site, exp_id, reg_on_ch=reg_on_ch, missing=missing)
                steps.append("register_bin")
            if any(".wid" in f for f in ftypes):
                path = register_wid_exp(site, exp_id, missing=missing)
                steps.append("register_wid")
            if "owl.avi" in ftypes:
                path = preprocess_owl_exp(site, exp_id, missing=missing)
                steps.append("preprocess_owl")
        except Exception as err:
            if stop_on_error:
                raise
            log.error("exp %d failed: %s", exp_id, err)
            error = err
        save_records()
        out.append(ExpResult(exp_id, tuple(steps), path, error))
    return out


def calc_act(
    site: Site, exp_ids, *, calc_on_ch: int = 1, missing: str = "error", stop_on_error: bool = True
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
            info = site.exp_info(exp_id)
            if any(k in info for k in _WID_FIELDS):
                path = calc_widefield_act_exp(site, exp_id, missing=missing)
                steps.append("calc_widefield_act")
            else:
                path = calc_act_exp(site, exp_id, calc_on_ch=calc_on_ch, missing=missing)
                steps.append("calc_act")
        except Exception as err:
            if stop_on_error:
                raise
            log.error("exp %d failed: %s", exp_id, err)
            error = err
        save_records()
        out.append(ExpResult(exp_id, tuple(steps), path, error))
    return out


def adata_check(site: Site, exp_ids, *, stop_on_error: bool = True) -> list[ExpResult]:
    """Run the adata checks of experiments.

    Port of calliope ``04_Calliope/kalliope_callback_adata_check.m``:
    :func:`wid_adata_check_exp` for experiments with ``.wid`` files and
    :func:`tpi_adata_check_exp` for experiments with ``525.bin`` files.

    Returns
    -------
    list of ExpResult

    Differences from MATLAB
    -----------------------
    MATLAB returns the ExpLog with the raw-data status the checks set; here the checks
    write their result into the adata file and the ExpLog is left as it is.
    """
    from ._twophoton import tpi_adata_check_exp
    from ._widefield import wid_adata_check_exp

    out = []
    for exp_id in _ids(exp_ids):
        steps: list[str] = []
        path = None
        error = None
        try:
            check_write(site.adata_path(exp_id))  # before the long calculation
            ftypes = site.file_types(exp_id)
            if any(".wid" in f for f in ftypes):
                path = wid_adata_check_exp(site, exp_id)
                steps.append("wid_adata_check")
            if any("525.bin" in f for f in ftypes):
                path = tpi_adata_check_exp(site, exp_id)
                steps.append("tpi_adata_check")
        except Exception as err:
            if stop_on_error:
                raise
            log.error("exp %d failed: %s", exp_id, err)
            error = err
        save_records()
        out.append(ExpResult(exp_id, tuple(steps), path, error))
    return out
