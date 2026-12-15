"""Comparing MATLAB values (adata variables) from two sources, for the pipeline tests.

``load_any_mat`` reads a MAT-file of any version; ``compare`` walks two values and returns
one ``Diff`` per leaf, so that a test can assert on it and a report can print it.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np


class Diff(NamedTuple):
    """Comparison of one leaf value.

    ``kind``: 'identical' (same shape, dtype and values, NaN equal to NaN), 'close' (same
    shape, numeric, values differ: see ``max_abs``/``max_rel``/``n_diff``), 'dtype' (equal
    values, different dtype), 'shape', 'type', 'missing_a', 'missing_b' or 'different'
    (text or other values that differ).
    """

    path: str
    kind: str
    max_abs: float = 0.0
    max_rel: float = 0.0
    n_diff: int = 0
    size: int = 0
    note: str = ""


def load_any_mat(path, variables=None) -> dict:
    """Variables of a MAT-file: v7.3 with calliopy.io.load_mat, older with scipy.io.loadmat.

    Structs from scipy are converted to dicts (struct arrays to object arrays of dicts);
    arrays keep MATLAB's shape in both cases as far as each reader gives it.
    """
    path = Path(path)
    with open(path, "rb") as fh:
        v73 = b"MATLAB 7.3" in fh.read(128)
    if v73:
        from calliopy.io import load_mat

        data = load_mat(path) if variables is None else load_mat(path, variables=list(variables))
        return dict(data)
    from scipy.io import loadmat

    raw = loadmat(str(path), struct_as_record=False, squeeze_me=False, variable_names=variables)
    return {k: _from_scipy(v) for k, v in raw.items() if not k.startswith("__")}


def _from_scipy(v: Any) -> Any:
    if hasattr(v, "_fieldnames"):
        return {f: _from_scipy(getattr(v, f)) for f in v._fieldnames}
    if isinstance(v, np.ndarray) and v.dtype == object:
        if v.size == 1 and hasattr(v.ravel()[0], "_fieldnames"):
            return _from_scipy(v.ravel()[0])
        out = np.empty(v.shape, dtype=object)
        for i, x in np.ndenumerate(v):
            out[i] = _from_scipy(x)
        return out
    if isinstance(v, np.ndarray) and v.dtype.kind == "U":
        return "".join(v.ravel().tolist()) if v.ndim <= 2 and (v.ndim < 2 or v.shape[0] <= 1) else v
    return v


def _is_mapping(v: Any) -> bool:
    return isinstance(v, Mapping)


def _squeeze(a: np.ndarray) -> np.ndarray:
    return a.reshape([n for n in a.shape if n != 1]) if a.ndim else a


def compare(a: Any, b: Any, path: str = "", *, squeeze: bool = True) -> list[Diff]:
    """Leaf-by-leaf comparison of two values (structs, cells, arrays, text, scalars).

    With ``squeeze`` singleton dimensions are ignored when shapes are compared (the two
    MAT readers differ in how they return vectors and scalars).
    """
    if _is_mapping(a) and _is_mapping(b):
        out: list[Diff] = []
        for k in list(a) + [k for k in b if k not in a]:
            p = f"{path}.{k}" if path else str(k)
            if k not in b:
                out.append(Diff(p, "missing_b"))
            elif k not in a:
                out.append(Diff(p, "missing_a"))
            else:
                out.extend(compare(a[k], b[k], p, squeeze=squeeze))
        return out
    if _is_mapping(a) or _is_mapping(b):
        other = b if _is_mapping(a) else a
        if isinstance(other, np.ndarray) and other.dtype == object and other.size == 1:
            x = other.ravel()[0]
            return compare(a, x, path, squeeze=squeeze) if _is_mapping(a) else compare(x, b, path, squeeze=squeeze)
        return [Diff(path, "type", note=f"{type(a).__name__} vs {type(b).__name__}")]
    if isinstance(a, str) or isinstance(b, str):
        sa = a if isinstance(a, str) else _as_text(a)
        sb = b if isinstance(b, str) else _as_text(b)
        if sa is None or sb is None:
            return [Diff(path, "type", note=f"{type(a).__name__} vs {type(b).__name__}")]
        return [Diff(path, "identical" if sa == sb else "different", note="" if sa == sb else f"{sa[:40]!r} vs {sb[:40]!r}")]
    if isinstance(a, (list, tuple)):
        a = _object_array(a)
    if isinstance(b, (list, tuple)):
        b = _object_array(b)
    xa, xb = np.asarray(a), np.asarray(b)
    if xa.dtype == object or xb.dtype == object:
        if xa.dtype != object or xb.dtype != object:
            return [Diff(path, "type", note=f"{xa.dtype} vs {xb.dtype}")]
        fa, fb = (xa.ravel(order="F"), xb.ravel(order="F"))
        if fa.size != fb.size:
            return [Diff(path, "shape", note=f"{xa.shape} vs {xb.shape}")]
        out = []
        for i in range(fa.size):
            out.extend(compare(fa[i], fb[i], f"{path}{{{i}}}", squeeze=squeeze))
        return out
    sa, sb = (_squeeze(xa), _squeeze(xb)) if squeeze else (xa, xb)
    if sa.shape != sb.shape:
        return [Diff(path, "shape", size=int(xa.size), note=f"{xa.shape} vs {xb.shape}")]
    if sa.dtype.kind in "US" or sb.dtype.kind in "US":
        same = sa.dtype.kind == sb.dtype.kind and np.array_equal(sa, sb)
        return [Diff(path, "identical" if same else "different", size=int(sa.size))]
    fa64, fb64 = sa.astype(np.float64, copy=False), sb.astype(np.float64, copy=False)
    if np.iscomplexobj(sa) or np.iscomplexobj(sb):
        fa64, fb64 = sa.astype(np.complex128), sb.astype(np.complex128)
    nan_a, nan_b = np.isnan(fa64), np.isnan(fb64)
    neq = (fa64 != fb64) & ~(nan_a & nan_b)
    n = int(neq.sum())
    if n == 0:
        kind = "identical" if sa.dtype == sb.dtype else "dtype"
        return [Diff(path, kind, size=int(sa.size), note="" if kind == "identical" else f"{sa.dtype} vs {sb.dtype}")]
    both = neq & ~nan_a & ~nan_b
    d = np.abs(fa64[both] - fb64[both])
    scale = np.maximum(np.abs(fa64[both]), np.abs(fb64[both]))
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(scale > 0, d / scale, 0.0)
    nan_mismatch = int((nan_a != nan_b).sum())
    note = f"{sa.dtype} vs {sb.dtype}" if sa.dtype != sb.dtype else ""
    if nan_mismatch:
        note = (note + f"; {nan_mismatch} NaN in one only").lstrip("; ")
    return [Diff(path, "close", float(d.max()) if d.size else float("nan"), float(rel.max()) if rel.size else float("nan"),
                 n, int(sa.size), note)]


def _as_text(v: Any) -> str | None:
    arr = np.asarray(v)
    if arr.dtype.kind in "US":
        return "".join(str(x) for x in arr.ravel().tolist())
    if arr.size == 0:
        return ""
    return None


def _object_array(v) -> np.ndarray:
    out = np.empty(len(v), dtype=object)
    for i, x in enumerate(v):
        out[i] = x
    return out


def table(diffs: list[Diff]) -> str:
    """The comparison as text, one line per leaf (for reports)."""
    lines = [f"{'variable':50s} {'result':10s} {'max abs':>11s} {'max rel':>11s} {'n diff':>10s} {'size':>10s}  note"]
    for d in diffs:
        nums = (f"{d.max_abs:11.3g} {d.max_rel:11.3g} {d.n_diff:10d}" if d.kind == "close" else " " * 34)
        lines.append(f"{d.path[:50]:50s} {d.kind:10s} {nums} {d.size:10d}  {d.note}")
    return "\n".join(lines)
