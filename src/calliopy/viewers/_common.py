"""Private helpers shared by the viewer sessions (no windows here).

- MATLAB ``num2str`` for figure titles and labels;
- 3x3 transform matrices from adata variables.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from calliopy.io import MatlabObject

__all__: list[str] = []

log = logging.getLogger("calliopy.viewers")

def tform_from(value: Any, name: str, given: Mapping[str, Any] | None) -> np.ndarray:
    """3x3 ``tform.A`` of adata variable ``name``: from ``given`` first, else the stored value.

    Raises ``ValueError`` when neither is a numeric 3x3 matrix (MATLAB transform objects
    are read as :class:`calliopy.io.MatlabObject` placeholders and cannot be used).
    """
    if given is not None and name in given and given[name] is not None:
        a = np.asarray(given[name], dtype=np.float64)
        if a.shape != (3, 3):
            raise ValueError(f"tforms[{name!r}] must be a 3x3 matrix (tform.A)")
        return a
    if value is not None and not isinstance(value, MatlabObject):
        a = np.asarray(value)
        if a.dtype != object and a.shape == (3, 3):
            return a.astype(np.float64)
    raise ValueError(
        f"{name} is not a numeric 3x3 matrix in the adata file (MATLAB transform objects cannot "
        f"be decoded); pass tforms={{{name!r}: A}} with the 3x3 matrix tform.A")


# ---------------------------------------------------------------------------------------
# MATLAB built-ins for display
# ---------------------------------------------------------------------------------------
def num2str(v: Any) -> str:
    """MATLAB ``num2str`` of a number, a numeric vector or a string (titles and labels)."""
    if isinstance(v, str):
        return v
    a = np.asarray(v)
    if a.dtype.kind in "US":
        return "".join(str(s) for s in np.ravel(a))
    if a.size == 0:
        return ""
    flat = a.ravel(order="F").astype(np.float64)
    if a.size > 1:
        if np.all(np.isfinite(flat)) and np.all(flat == np.round(flat)):
            ints = [str(int(x)) for x in flat]
            width = max(len(s) for s in ints) + 2
            return "".join(s.rjust(width) for s in ints).lstrip()
        return "  ".join(num2str(float(x)) for x in flat)
    x = float(flat[0])
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    if x == round(x) and abs(x) < 1e15:
        return str(int(x))
    d = max(math.floor(math.log10(abs(x))) + 5, 5)
    return f"{x:.{min(d, 16)}g}"
