"""Saving OII results into adata files: the ``savemaps`` part of calliope
``13_OII/analyzeOII_Fourier.m``."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import Any

from ..io import MatStruct, update_mat
from ..io._h5 import _save_file

__all__ = ["save_analyze_oii_fourier_results"]

logger = logging.getLogger(__name__)


def save_analyze_oii_fourier_results(adata_path: str | PathLike, result: Any) -> Path:
    """Save the Fourier maps of an OII recording (``analyzeOII_Fourier(..., 'savemaps', 1)``).

    MATLAB creates the folder and writes ``Adata-S1-T<ExpID>.mat`` there with the single
    variable ``result`` (``Ibv``, ``FourierSpecs``, ``Power``, ``Phase``, ``PhaseMap``,
    ``PhaseMapHor``, ``PhaseMapVer``, ``PhaseHor``, ``PhaseVer``). In an existing file only
    ``result`` is replaced or added.

    Parameters
    ----------
    adata_path
        The file (MATLAB: ``<adata_dir>/<userID>/<mouse_id>/Adata-S1-T<ExpID>.mat``,
        :func:`calliopy.io.adata_file_path`).
    result
        :class:`calliopy.oii.OiiFourierResult` or its ``result`` struct.

    Returns
    -------
    pathlib.Path

    Notes
    -----
    Difference from MATLAB (an error corrected): MATLAB saved without ``-append``, so all
    other variables of an existing file were lost. v7.3 only (MATLAB used its default
    format).
    """
    res = result.result if hasattr(result, "result") and not isinstance(result, Mapping) else result
    path = Path(adata_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        update_mat(path, {"result": MatStruct(res)})
    else:
        _save_file(path, {"result": MatStruct(res)})
    logger.info(" * Saved maps!")
    return path
