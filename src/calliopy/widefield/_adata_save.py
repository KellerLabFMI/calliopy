"""Saving widefield results into adata files.

The adata-writing parts of calliope ``12_Widefield/register_wid.m``,
``propagate_tform_and_ROIs_from_expid.m``, ``calc_widefield_act.m``,
``wid_adata_check.m`` and ``wid_alignment_visualize.m``. Each saver takes the adata
path and the result of the matching function of :mod:`calliopy.widefield` and writes the
variables MATLAB writes, with MATLAB's names and layout.

Timestamps
----------
``meta_info`` holds one ``timestamp`` per frame. The camera stamps every frame with a time
of day to the microsecond (six decimal digits of the second), and MATLAB stores it as a
``datetime`` object, which calliopy cannot write. The savers write the same instant as the
number of whole microseconds since 1970-01-01 00:00:00 on the camera's clock (no time
zone), as float64. This is exact: every such count is an integer below 2**53. In MATLAB,
``datetime(x / 1e6, 'ConvertFrom', 'posixtime')`` gives the time to within 0.25
microseconds, and ``datetime(1970, 1, 1) + seconds(floor(x / 1e6)) +
milliseconds(mod(x, 1e6) / 1000)`` gives it without that rounding.

Transforms
----------
MATLAB stores ``tform`` (and ``tform_ch525``, ``tform_ch610``, ``tform_ch_map``) as a
MATLAB geometric-transform object; calliopy works with its 3x3 matrix ``tform.A`` and
cannot write MATLAB objects. The savers write the matrix as a 3x3 double under the MATLAB
name (``[]`` for an origin experiment, as MATLAB). calliopy reads it back as it reads
other matrices; MATLAB code that passes ``adata.tform`` to ``imwarp`` needs
``affinetform2d(adata.tform)`` (or ``affine2d(adata.tform')`` before R2022b) for such
files.

The ExpLog lookups, the same-mouse/same-user checks, ``overwrite_flag`` decisions based on
the ExpLog and the database updates (``update_raw_data_status``) are not ported: the
adata path is an argument.
"""

from __future__ import annotations

import datetime
import logging
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from ..io import MatStruct, WritableAdata, write_adata
from ..io._adata_write import _as_cell, _existing_v73, _set_check_raw_passed

__all__ = [
    "save_calc_widefield_act_results",
    "save_check_raw_passed",
    "save_propagate_tform_results",
    "save_register_wid_results",
    "save_wid_adata_check_results",
]

logger = logging.getLogger(__name__)

_CALC_ACT_VARIABLES = ("ROIs", "ROIs_wid", "meta_info", "meta_info_ch610", "registration_parameters",
                       "registration_parameters_ch525", "registration_parameters_ch610")


_EPOCH = datetime.datetime(1970, 1, 1)


def _epoch_microseconds(value: datetime.datetime) -> float:
    """Whole microseconds from 1970-01-01 00:00:00 to a naive (wall-clock) datetime.

    Returned as float64; the count is an integer and exact (below 2**53 until the year 2255).
    """
    if value.tzinfo is not None:
        value = value.replace(tzinfo=None)
    delta = value - _EPOCH
    return float((delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds)


def _meta_info_value(meta: Any) -> Any:
    """``meta_info`` with every ``datetime`` field converted to microseconds since 1970 (see module notes)."""
    arr = np.asarray(meta, dtype=object) if not isinstance(meta, np.ndarray) else meta
    if arr.dtype != object:
        return meta
    out = np.empty(arr.shape, dtype=object)
    changed = False
    for idx in np.ndindex(arr.shape):
        item = arr[idx]
        if isinstance(item, Mapping) and any(isinstance(v, datetime.datetime) for v in item.values()):
            item = MatStruct((k, _epoch_microseconds(v) if isinstance(v, datetime.datetime) else v)
                             for k, v in item.items())
            changed = True
        out[idx] = item
    return out if changed else meta


def _tform_value(value: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 0))
    if arr.shape != (3, 3):
        raise ValueError(f"tform must be a 3x3 matrix (tform.A) or empty, got shape {arr.shape}")
    return arr


def save_register_wid_results(
    adata_path: str | PathLike,
    result: Mapping[str, Any],
    *,
    rates: Mapping[str, Any] | None = None,
    overwrite: bool = False,
    create_dir: bool = True,
    adata_root: str | PathLike | None = None,
) -> Path:
    """Create the adata file of a registered widefield experiment (``register_wid.m``).

    All variables of :func:`calliopy.widefield.register_wid` (``meta_info``,
    ``first_frame<ending>``, ``tform<ending>``, ``registration_parameters<ending>``, and
    ``tform_ch_map`` / ``registration_parameters_ch_map`` for a two-colour origin) are
    added in that order to a new file made with :meth:`calliopy.io.WritableAdata.create`
    and saved.

    Parameters
    ----------
    adata_path
        The new file (MATLAB: :func:`calliopy.io.adata_file_path`).
    result
        :func:`calliopy.widefield.register_wid` output.
    rates
        ``aux_rate_hz`` and ``frame_rate_hz`` of the stacks, ``1 x nStacks`` in Hz, saved as they are (not in MATLAB).
    overwrite
        Replace an existing file (MATLAB ``overwrite_flag`` 1, or 2 after the caller found
        the stored status ``'FAILED'``). False raises ``FileExistsError``, MATLAB's
        behaviour for ``overwrite_flag = 0`` (skip).
    create_dir, adata_root
        Passed to :meth:`calliopy.io.WritableAdata.create`.

    Returns
    -------
    pathlib.Path

    Notes
    -----
    Transforms are written as 3x3 double matrices and ``meta_info`` timestamps as
    microseconds since 1970 (see the module docstring).

    Differences from MATLAB: with ``overwrite_flag`` 1 or 2 and an existing file, MATLAB's
    ``Adata.create`` raises ``Adata:FileExists``, so MATLAB never replaced a file (the
    flags cannot have worked since ``register_wid`` moved to ``Adata.create``);
    ``overwrite=True`` does what the flags describe.
    """
    ad = WritableAdata.create(adata_path, create_dir=create_dir, adata_root=adata_root,
                              overwrite=overwrite)
    values = {}
    for name, value in result.items():
        if name.startswith("tform"):
            value = _tform_value(value)
        elif name == "meta_info":
            value = _meta_info_value(value)
        values[name] = value
    ad.add_variable(values | dict(rates or {}))
    ad.save_changes(caller="Register widefield data")
    logger.info("Saved Adata (%s)", ad.path.name)
    return ad.path


def save_propagate_tform_results(adata_path: str | PathLike, result: Any) -> Path:
    """Save a copied transform (``propagate_tform_and_ROIs_from_expid.m``).

    ``tform``, ``registration_parameters`` and, when the origin had ROIs, ``ROIs`` (without
    ``activity``) from :func:`calliopy.widefield.propagate_tform` are written into the
    inheriting experiment's adata file with ``-append`` semantics
    (:func:`calliopy.io.update_mat`); other variables stay.

    Parameters
    ----------
    adata_path
        Existing adata file of the inheriting experiment.
    result
        :class:`calliopy.widefield.PropagateTformResult`.

    Notes
    -----
    ``tform`` is written as a 3x3 double (see the module docstring). Not ported: the
    lookups and the checks that origin and inheriting experiment belong to the same mouse
    and user (the caller's).
    """
    path = _existing_v73(adata_path)
    variables: dict[str, Any] = {
        "tform": _tform_value(result.tform),
        "registration_parameters": MatStruct(result.registration_parameters),
    }
    if result.ROIs is not None:
        variables["ROIs"] = _as_cell(result.ROIs)
    write_adata(path, variables, "Copy registration from another experiment")
    logger.info("Saved adata")
    return path


def save_calc_widefield_act_results(adata_path: str | PathLike, result: Mapping[str, Any]) -> Path:
    """Save widefield ROI activity (``calc_widefield_act.m``).

    The variables of :func:`calliopy.widefield.calc_widefield_act` are written with
    ``-append`` semantics, as MATLAB's three saving modes: ``ROIs`` and
    ``registration_parameters`` (mode 1), plus ``ROIs_wid`` and ``meta_info`` (mode 2) or
    ``meta_info`` (mode 3). Other variables stay.

    Raises
    ------
    ValueError
        ``result`` holds a variable MATLAB does not save here.

    Notes
    -----
    Difference from MATLAB: for two-channel data ``registration_parameters_ch525`` and
    ``_ch610`` are saved, not a new ``registration_parameters`` (see
    :func:`calliopy.widefield.calc_widefield_act`). ``meta_info_ch610``, the image times of the second camera, is new.
    """
    path = _existing_v73(adata_path)
    extra = [k for k in result if k not in _CALC_ACT_VARIABLES]
    if extra:
        raise ValueError(f"calc_widefield_act does not save {extra}")
    variables = {k: _as_cell(result[k]) if k in ("ROIs", "ROIs_wid") else result[k]
                 for k in _CALC_ACT_VARIABLES if k in result}
    for name in ("meta_info", "meta_info_ch610"):
        if name in variables:
            variables[name] = _meta_info_value(variables[name])
    write_adata(path, variables, "Calculate activity")
    return path


def save_wid_adata_check_results(adata_path: str | PathLike, result: Mapping[str, Any]) -> Path:
    """Save ``check_raw`` (save part of ``wid_adata_check.m``).

    ``check_raw`` (``passed``, ``img_similarity``, ``act_similarity``) from
    :func:`calliopy.widefield.wid_adata_check` is written with ``-append`` semantics,
    replacing an earlier one, as MATLAB. The ExpLog update (``update_raw_data_status``)
    that MATLAB does first is not ported.

    ``result`` is the ``check_raw`` struct that :func:`calliopy.widefield.wid_adata_check`
    returns, or a mapping holding it under ``'check_raw'``.

    Raises
    ------
    ValueError
        ``check_raw`` lacks ``passed``, ``img_similarity`` or ``act_similarity``.
    """
    path = _existing_v73(adata_path)
    check = result.get("check_raw", result)
    missing = [k for k in ("passed", "img_similarity", "act_similarity") if k not in check]
    if missing:
        raise ValueError(f"check_raw lacks {missing}")
    write_adata(path, {"check_raw": MatStruct(check)}, "Check adata", settings={"passed": bool(check["passed"])})
    return path


def save_check_raw_passed(adata_path: str | PathLike) -> bool:
    """Set ``check_raw.passed = 1`` (the "y" answer of ``wid_alignment_visualize.m``).

    The same function as :func:`calliopy.twophoton.save_check_raw_passed`.

    Returns
    -------
    bool
        False (with a warning) when the file has no ``check_raw``.
    """
    return _set_check_raw_passed(adata_path)
