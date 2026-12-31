"""The file format of new adata files and metafiles: plain HDF5 (``.h5``).

It holds the same values as a MAT-file (see :mod:`calliopy.io._mat`), but in few large arrays,
which are small on disk and quick to read, also without calliopy. ``docs/file_format.md``
describes the layout for readers of the files; in short:

- An array is a dataset with the shape it has in Python (``act`` is ``[nUnits x nFrames]``), a single
  number a scalar dataset, a text a scalar string dataset, a struct a group.
- A struct array (``ROIs``, ``meta_info``) is a group with one *column* per field, in the order of the
  elements. A cell array is one column with the attribute ``shape``.
- A column is one dataset with the elements along its first dimension if all have the same type and
  shape (then ``item_shape`` is the shape of one element), a group ``values``, ``offsets``, ``shapes``
  if only the shapes differ, and else a group with the elements ``0``, ``1``, ...
- The struct arrays ``proj_meta`` and ``rd`` hold whole recordings and are not split into columns: they
  are groups with one group per element, named by its 0-based index (``proj_meta/0_1/rd/0_2/act``).
"""

from __future__ import annotations

import logging
import os
import tempfile
from collections.abc import Iterable, Mapping
from os import PathLike
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from ..protect import check_write
from ._guard import changing
from ._mat import _H5_VERSION, _NEW, _NUMERIC, MatlabObject, _h5_format
from ._whole import whole

__all__ = ["save_h5"]

logger = logging.getLogger(__name__)

RECORDS = ("proj_meta", "rd")
"""Struct arrays stored element by element."""

_COMPRESS_FROM = 4096  # bytes; a smaller array gets no chunks
_CHUNK_LAST, _CHUNK_ALL = 8192, 8192 * 32  # frames, and frames x units
_DTYPES = {np.dtype(t) for t in (*_NUMERIC.values(), np.complex64, np.complex128, np.bool_)}
_TEXT = h5py.string_dtype("utf-8")


def _chunks(shape: tuple[int, ...]) -> tuple[int, ...]:
    out, left = [], _CHUNK_ALL
    for i, n in enumerate(reversed(shape)):
        c = max(1, min(n, left, _CHUNK_LAST if i == 0 and len(shape) > 1 else left))
        out.append(c)
        left = max(1, left // c)
    return tuple(reversed(out))


def _storage(shape: tuple[int, ...], dtype: np.dtype) -> dict[str, Any]:
    if int(np.prod(shape)) * dtype.itemsize < _COMPRESS_FROM:
        return {}
    return {"chunks": _chunks(shape), "compression": "gzip", "compression_opts": 4, "shuffle": True}


def _is_plain_text(value: Any) -> bool:
    """A text that an HDF5 string can hold (no NUL, no half of a surrogate pair)."""
    if not isinstance(value, str) or "\0" in value:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _object_array(items: Iterable[Any]) -> np.ndarray:
    items = list(items)
    out = np.empty(len(items), dtype=object)
    for i, v in enumerate(items):
        out[i] = v
    return out


class _H5Writer:
    def __init__(self, oned_as: str = "row") -> None:
        self.oned_as = oned_as

    def _shaped(self, arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 0:
            return arr.reshape(1, 1)
        if arr.ndim == 1:
            return arr.reshape(1, -1) if self.oned_as == "row" else arr.reshape(-1, 1)
        return arr

    def _numeric(self, value: Any) -> np.ndarray | None:
        """A numeric or logical value as an array of two or more dimensions; None for anything else."""
        if value is None:
            return np.zeros((0, 0))
        if not isinstance(value, (np.ndarray, np.generic, bool, int, float, complex)):
            return None
        arr = np.asarray(value)
        if arr.dtype.kind in "OU":
            return None
        if arr.dtype.newbyteorder("=") not in _DTYPES:
            raise TypeError(f"numpy dtype {arr.dtype} cannot be saved")
        return self._shaped(arr.astype(arr.dtype.newbyteorder("="), copy=False))

    def write(self, parent: h5py.Group, name: str, value: Any) -> None:
        if isinstance(value, MatlabObject):
            raise TypeError(f"cannot write a MATLAB {value.class_name} object (MatlabObject placeholder)")
        if isinstance(value, Mapping):
            self._struct(parent, name, value)
        elif isinstance(value, str):
            self._text(parent, name, value)
        elif isinstance(value, (bytes, bytearray, memoryview)):
            raise TypeError("bytes cannot be saved; decode to str or use a uint8 array")
        elif hasattr(value, "tocsc"):
            self._sparse(parent, name, value)
        elif isinstance(value, (list, tuple)):
            self._cell(parent, name, self._shaped(_object_array(value)))
        elif (arr := self._numeric(value)) is not None:
            data = arr.reshape(()) if arr.size == 1 else arr
            parent.create_dataset(name, data=data, **_storage(data.shape, data.dtype))
        elif isinstance(value, (np.ndarray, np.generic)):
            arr = self._shaped(np.asarray(value))
            structs = arr.dtype.kind == "O" and arr.size and all(isinstance(v, Mapping) for v in arr.flat)
            if structs and (fields := _common_fields(arr.flat)):
                self._struct_array(parent, name, arr, fields)
            elif structs and name in RECORDS:
                raise ValueError(f"all elements of {name} need the same fields, at least one")
            else:
                self._cell(parent, name, arr)
        else:
            raise TypeError(f"cannot save a value of type {type(value).__name__}")

    # -- single values ------------------------------------------------------------
    @staticmethod
    def _text(parent: h5py.Group, name: str, text: str) -> None:
        if _is_plain_text(text):
            parent.create_dataset(name, data=text, dtype=_TEXT)
        else:
            codes = np.frombuffer(text.encode("utf-16-le", "surrogatepass"), dtype="<u2")
            parent.create_dataset(name, data=codes).attrs["kind"] = "utf-16"

    def _struct(self, parent: h5py.Group, name: str, value: Mapping) -> None:
        grp = parent.create_group(name, track_order=True)
        for field, v in value.items():
            self.write(grp, _check(field, "field"), v)

    @staticmethod
    def _sparse(parent: h5py.Group, name: str, value: Any) -> None:
        from scipy import sparse

        mat = sparse.csc_array(value)
        mat.sum_duplicates()
        mat.sort_indices()
        if mat.dtype.kind not in "biufc":
            raise TypeError(f"sparse dtype {mat.dtype} cannot be saved")
        # as MATLAB, which has only double and logical sparse arrays
        data = mat.data if mat.dtype.kind in "bc" else mat.data.astype(np.float64)
        grp = parent.create_group(name, track_order=True)
        grp.attrs["kind"] = "sparse"
        grp.attrs["shape"] = np.array(mat.shape, dtype=np.int64)
        for key, v in (("data", data), ("indices", mat.indices.astype(np.int64)),
                       ("indptr", mat.indptr.astype(np.int64))):
            grp.create_dataset(key, data=v, **_storage(v.shape, v.dtype))

    # -- arrays of values ----------------------------------------------------------
    def _cell(self, parent: h5py.Group, name: str, cell: np.ndarray) -> None:
        obj = self._column(parent, name, [str(v) for v in cell.flat] if cell.dtype.kind == "U" else list(cell.flat))
        obj.attrs["array"] = "cell"
        obj.attrs["shape"] = np.array(cell.shape, dtype=np.int64)

    def _struct_array(self, parent: h5py.Group, name: str, arr: np.ndarray, fields: list[str]) -> None:
        if name in RECORDS:
            grp = parent.create_group(name, track_order=True)
            grp.attrs["kind"] = "records"
            for idx in np.ndindex(arr.shape):
                self._struct(grp, "_".join(map(str, idx)), {k: arr[idx][k] for k in fields})
        else:
            grp = self._table(parent, name, list(arr.flat), fields)
        grp.attrs["array"] = "struct"
        grp.attrs["shape"] = np.array(arr.shape, dtype=np.int64)

    def _table(self, parent: h5py.Group, name: str, items: list[Mapping], fields: list[str]) -> h5py.Group:
        grp = parent.create_group(name, track_order=True)
        grp.attrs["kind"] = "table"
        grp.attrs["length"] = len(items)
        for field in fields:
            self._column(grp, _check(field, "field"), [v[field] for v in items])
        return grp

    def _column(self, parent: h5py.Group, name: str, items: list[Any]) -> h5py.HLObject:
        """One value per element, in as few datasets as possible; :class:`calliopy.io._mat._H5Reader` reads it."""
        if items and all(map(_is_plain_text, items)):
            ds = parent.create_dataset(name, data=np.array(items, dtype=object), dtype=_TEXT)
            ds.attrs["kind"] = "column"
            return ds
        if items and all(isinstance(v, Mapping) for v in items) and (fields := _common_fields(items)):
            return self._table(parent, name, items, fields)
        if items and self._numeric_or_none(items[0]) is not None:
            arrays = [self._numeric_or_none(v) for v in items]
            if all(a is not None and a.dtype == arrays[0].dtype and a.ndim == arrays[0].ndim for a in arrays):
                if all(a.shape == arrays[0].shape for a in arrays):
                    return self._stacked(parent, name, arrays)
                return self._ragged(parent, name, arrays)
        grp = parent.create_group(name, track_order=True)
        grp.attrs["kind"] = "list"
        grp.attrs["length"] = len(items)
        for i, v in enumerate(items):
            self.write(grp, str(i), v)
        return grp

    def _numeric_or_none(self, value: Any) -> np.ndarray | None:
        return None if hasattr(value, "tocsc") else self._numeric(value)

    @staticmethod
    def _stacked(parent: h5py.Group, name: str, arrays: list[np.ndarray]) -> h5py.Dataset:
        item = arrays[0].shape
        shape = (len(arrays), *(n for n in item if n != 1))
        ds = parent.create_dataset(name, shape=shape, dtype=arrays[0].dtype, **_storage(shape, arrays[0].dtype))
        if ds.size:
            step = ds.chunks[0] if ds.chunks else len(arrays)  # whole chunks: each is compressed once
            for i in range(0, len(arrays), step):
                block = np.stack(arrays[i:i + step])
                ds[i:i + step] = block.reshape(len(block), *shape[1:])
        ds.attrs["kind"] = "column"
        ds.attrs["item_shape"] = np.array(item, dtype=np.int64)
        return ds

    @staticmethod
    def _ragged(parent: h5py.Group, name: str, arrays: list[np.ndarray]) -> h5py.Group:
        grp = parent.create_group(name, track_order=True)
        grp.attrs["kind"] = "ragged"
        for key, v in (("values", np.concatenate([a.ravel() for a in arrays])),
                       ("offsets", np.cumsum([0, *(a.size for a in arrays)], dtype=np.int64)),
                       ("shapes", np.array([a.shape for a in arrays], dtype=np.int64))):
            grp.create_dataset(key, data=v, **_storage(v.shape, v.dtype))
        return grp


def _check(name: object, what: str) -> str:
    from ._save import _check_name

    return _check_name(name, what)


def _common_fields(items: Iterable[Mapping]) -> list[str] | None:
    """The fields that all elements have, in the order of the first; None if they differ or are none."""
    items = iter(items)
    fields = list(next(items))
    same = set(fields)
    return fields if fields and all(v.keys() == same for v in items) else None


# ---------------------------------------------------------------------------- whole files
def _check_arguments(variables: Mapping[str, Any], oned_as: str) -> list[str]:
    if oned_as not in ("row", "column"):
        raise ValueError(f"oned_as must be 'row' or 'column', not {oned_as!r}")
    if not isinstance(variables, Mapping):
        raise TypeError("variables must be a mapping of variable name -> value")
    return [_check(k, "variable") for k in variables]


@changing()
def save_h5(path: str | PathLike, variables: Mapping[str, Any], *, oned_as: str = "row") -> None:
    """Save variables to a calliopy HDF5 file (``.h5``), the format of new adata files and metafiles.

    :func:`calliopy.io.load_mat`, :func:`~calliopy.io.load_adata` and
    :func:`~calliopy.io.load_metafile` read it and return what they return for a MAT-file with the
    same variables. ``docs/file_format.md`` describes the layout.

    Parameters
    ----------
    path
        File to write; an existing file is replaced. ``.h5`` is appended when the name has no
        extension.
    variables
        Variable name -> value, as for :func:`calliopy.io.save_mat`. Stored index values (ROI
        ``indices``) are written as given: 1-based, as in the MAT-files.
    oned_as
        ``"row"`` (default) saves 1-D arrays and lists as 1xN, ``"column"`` as Nx1.

    Raises
    ------
    TypeError, ValueError
        For the values and names that :func:`calliopy.io.save_mat` refuses.

    Notes
    -----
    No MATLAB counterpart. The file is written to a temporary file in the same folder first and
    then renamed, so an error never leaves a half-written file.
    """
    names = _check_arguments(variables, oned_as)
    path = Path(path)
    if path.suffix == "":
        path = path.with_name(path.name + ".h5")
    check_write(path)
    fd, tmp_name = tempfile.mkstemp(suffix=".tmp", prefix=f".{path.stem}_", dir=path.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        # the file remembers its free space, so that a variable saved again does not make it grow
        with h5py.File(tmp, "w", track_order=True, libver=("v110", "v110"), fs_strategy="fsm", fs_persist=True) as f:
            f.attrs["calliopy_format"] = _H5_VERSION
            writer = _H5Writer(oned_as)
            for name in names:
                writer.write(f, name, variables[name])
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    logger.debug("saved %d variable(s) to %s", len(names), path.name)


def _is_h5(path: Path) -> bool:
    """True for a calliopy HDF5 file, False for another HDF5 file, whatever the name."""
    with h5py.File(path, "r") as f:
        return _h5_format(f) is not None


def _save_file(path: str | PathLike, variables: Mapping[str, Any]) -> None:
    """Write a new file, or replace one as a whole: a MAT-file if the name ends in ``.mat``, else ``.h5``."""
    from ._save import save_mat

    (save_mat if Path(path).suffix.lower() == ".mat" else save_h5)(path, variables)


def _update_h5(path: Path, variables: Mapping[str, Any], oned_as: str = "row") -> None:
    """:func:`calliopy.io.update_mat` for a calliopy HDF5 file."""
    names = _check_arguments(variables, oned_as)
    if not names:
        return
    with whole(path) as copy, h5py.File(copy, "r+") as f:
        _h5_format(f)
        if _NEW in f:
            logger.warning("removing what an interrupted update left in %s", path.name)
            del f[_NEW]
        new = f.create_group(_NEW)
        try:
            for name in names:
                _H5Writer(oned_as).write(new, name, variables[name])
        except BaseException:
            del f[_NEW]
            raise
        for name in names:
            if name in f:
                del f[name]
            f.move(f"{_NEW}/{name}", name)
        del f[_NEW]


def _delete_h5_variables(path: Path, names: Iterable[str]) -> list[str]:
    """:func:`calliopy.io.delete_mat_variables` for a calliopy HDF5 file."""
    with whole(path) as copy, h5py.File(copy, "r+") as f:
        _h5_format(f)
        present = [n for n in names if n in f and n != _NEW]
        for n in present:
            del f[n]
    return present
