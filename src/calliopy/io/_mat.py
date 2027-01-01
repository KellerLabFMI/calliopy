"""Reading MATLAB v7.3 MAT-files and calliopy's own HDF5 files.

calliopy writes new adata files and metafiles as plain HDF5 (``.h5``, :mod:`calliopy.io._h5`); the
functions here read them and the MAT-files alike and return the same values for both.

The lab's .mat files (adata files, metafiles) are saved as v7.3, which is HDF5 with
MATLAB conventions on top. This module turns those conventions back into Python:

=====================  ==========================================================
MATLAB                 Python
=====================  ==========================================================
numeric array          ``numpy.ndarray`` with the MATLAB shape (``act`` stays
                       ``[nUnits x nFrames]``); 1x1 values become numpy scalars
                       unless ``squeeze_scalars=False``
logical                ``bool`` array
char                   ``str`` (a char matrix becomes an array of row strings)
struct                 :class:`MatStruct` (a dict whose fields are also attributes)
struct array           object array of :class:`MatStruct` with the MATLAB shape,
                       e.g. ``rd`` stays ``[nLayers x nExpIDs]``
cell                   object array with the MATLAB shape
sparse                 ``scipy.sparse.csc_array``
empty                  empty array (``''`` for char)
objects (table, ...)   :class:`MatlabObject` placeholder (cannot be decoded)
=====================  ==========================================================

Stored values are never changed: MATLAB index fields (e.g. ROI ``indices``) stay
1-based, and nothing is unwrapped or renamed.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable, Iterable, Iterator
from os import PathLike
from pathlib import Path
from typing import Any, Self

import h5py
import numpy as np

__all__ = [
    "Adata",
    "MatFile",
    "MatStruct",
    "MatlabObject",
    "load_adata",
    "load_mat",
    "load_metafile",
    "metafile_info",
]

_NUMERIC = {
    "double": np.float64,
    "single": np.float32,
    "int8": np.int8,
    "uint8": np.uint8,
    "int16": np.int16,
    "uint16": np.uint16,
    "int32": np.int32,
    "uint32": np.uint32,
    "int64": np.int64,
    "uint64": np.uint64,
}


class MatStruct(dict):
    """A MATLAB struct: a dict whose fields can also be read as attributes.

    ``s.act`` and ``s["act"]`` are the same. A field whose name clashes with a dict
    method (``keys``, ``items``, ``values``, ``get``, ...) is only reachable as
    ``s["name"]``. Field order is the order MATLAB stored.
    """

    __slots__ = ()

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"struct has no field {name!r}") from None

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def __delattr__(self, name: str) -> None:
        try:
            del self[name]
        except KeyError:
            raise AttributeError(f"struct has no field {name!r}") from None

    def __dir__(self) -> list[str]:
        fields = {k for k in self if isinstance(k, str) and k.isidentifier()}
        return sorted(set(dir(dict)) | fields)

    def __repr__(self) -> str:
        return f"MatStruct({', '.join(map(str, self.keys()))})"


class MatlabObject:
    """Placeholder for a MATLAB object that cannot be decoded from the file.

    MATLAB stores tables, strings, datetimes and classdef objects in an
    undocumented format. They are returned as this placeholder, with a warning.
    """

    __slots__ = ("class_name",)

    def __init__(self, class_name: str) -> None:
        self.class_name = class_name

    def __repr__(self) -> str:
        return f"<MATLAB {self.class_name} object (not decoded)>"


def _attr_str(obj: h5py.HLObject, name: str) -> str | None:
    value = obj.attrs.get(name)
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        value = value.ravel()[0] if value.size else b""
    if isinstance(value, bytes):
        return value.decode("ascii", "replace")
    return str(value)


def _attr_flag(obj: h5py.HLObject, name: str) -> bool:
    value = obj.attrs.get(name)
    return value is not None and bool(np.ravel(value)[0])


def _decode_chars(codes: np.ndarray) -> str:
    codes = np.asarray(codes)
    if codes.dtype.itemsize == 1:
        return codes.astype(np.uint8).tobytes().decode("latin-1")
    if codes.dtype.itemsize == 4:
        return codes.astype("<u4").tobytes().decode("utf-32-le", "replace")
    return codes.astype("<u2").tobytes().decode("utf-16-le", "replace")


class _Reader:
    """Converts HDF5 objects of one open MAT-file into Python values."""

    def __init__(self, f: h5py.File, squeeze_scalars: bool) -> None:
        self.f = f
        self.squeeze_scalars = squeeze_scalars
        self.skip: Callable[[str], bool] | None = None  # fields of structs that are not read
        self.skipped: set[str] = set()  # those of them that have values

    def read(self, obj: h5py.HLObject) -> Any:
        cls = _attr_str(obj, "MATLAB_class")
        if isinstance(obj, h5py.Group):
            if "MATLAB_sparse" in obj.attrs:
                return self._sparse(obj, cls)
            if _attr_flag(obj, "MATLAB_empty"):
                return np.empty((0, 0), dtype=object)
            if cls in (None, "struct"):
                return self._struct(obj)
            return self._object(cls)
        if _attr_flag(obj, "MATLAB_empty"):
            return self._empty(obj, cls)
        if "MATLAB_object_decode" in obj.attrs:
            return self._object(cls)
        if cls == "char":
            return self._char(obj)
        if cls == "cell" or (cls is None and h5py.check_ref_dtype(obj.dtype) is not None):
            return self._cell(obj)
        if cls == "logical":
            return self._scalar(np.asarray(obj[()]).T.astype(bool))
        if cls is None or cls in _NUMERIC:
            return self._numeric(obj)
        return self._object(cls)

    # -- leaves ------------------------------------------------------------------
    def _scalar(self, arr: np.ndarray) -> Any:
        if self.squeeze_scalars and arr.size == 1:
            return arr[(0,) * arr.ndim]
        return arr

    def _numeric(self, obj: h5py.Dataset) -> Any:
        data = obj[()]
        names = data.dtype.names or ()
        if "real" in names and "imag" in names:
            data = data["real"] + 1j * data["imag"]
        return self._scalar(np.asarray(data).T)

    def _char(self, obj: h5py.Dataset) -> Any:
        codes = np.asarray(obj[()]).T  # MATLAB shape: rows x columns
        if codes.ndim < 2:
            return _decode_chars(codes)
        rows = [_decode_chars(row) for row in codes.reshape(-1, codes.shape[-1])]
        if len(rows) == 1:
            return rows[0]
        return np.array(rows, dtype=object).reshape(codes.shape[:-1])

    def _empty(self, obj: h5py.Dataset, cls: str | None) -> Any:
        # MATLAB stores the dimensions of an empty array as the dataset's data.
        dims = tuple(int(d) for d in np.ravel(obj[()])) if obj.size else (0, 0)
        if cls == "char":
            return ""
        if cls == "struct" and dims == (1, 1):  # struct(): no fields, so MATLAB calls it empty
            return MatStruct()
        if cls in ("cell", "struct"):
            out = np.empty(dims, dtype=object)
            for idx in np.ndindex(dims) if cls == "struct" else ():
                out[idx] = MatStruct()
            return out
        if cls == "logical":
            return np.empty(dims, dtype=bool)
        return np.empty(dims, dtype=_NUMERIC.get(cls or "double", np.float64))

    def _object(self, cls: str | None) -> MatlabObject:
        warnings.warn(
            f"MATLAB {cls} objects cannot be read from v7.3 files; "
            "returned a MatlabObject placeholder",
            stacklevel=4,
        )
        return MatlabObject(cls or "unknown")

    def _sparse(self, obj: h5py.Group, cls: str | None) -> Any:
        from scipy import sparse

        nrows = int(np.ravel(obj.attrs["MATLAB_sparse"])[0])
        jc = np.ravel(obj["jc"][()]).astype(np.int64)
        ir = np.ravel(obj["ir"][()]).astype(np.int64) if "ir" in obj else np.zeros(0, np.int64)
        if "data" in obj:
            data = obj["data"][()]
            names = data.dtype.names or ()
            if "real" in names and "imag" in names:
                data = data["real"] + 1j * data["imag"]
            data = np.ravel(data)
        else:
            data = np.zeros(0)
        if cls == "logical":
            data = data.astype(bool)
        return sparse.csc_array((data, ir, jc), shape=(nrows, len(jc) - 1))

    # -- containers --------------------------------------------------------------
    def _deref(self, ref: h5py.Reference) -> Any:
        if not ref:
            return None
        return self.read(self.f[ref])

    def _cell(self, obj: h5py.Dataset) -> np.ndarray:
        refs = obj[()]
        out = np.empty(refs.shape, dtype=object)
        for idx in np.ndindex(refs.shape):
            out[idx] = self._deref(refs[idx])
        return out.T

    @staticmethod
    def _field_names(obj: h5py.Group) -> list[str]:
        names: list[str] = []
        raw = obj.attrs.get("MATLAB_fields")
        if raw is not None:
            for item in np.ravel(raw):
                name = b"".join(np.ravel(item).tolist()).decode("ascii", "replace")
                if name in obj and name not in names:
                    names.append(name)
        names += [k for k in obj if k not in names]
        return names

    def _struct(self, obj: h5py.Group, only: Iterable[str] | None = None) -> Any:
        """Read a struct (array); with ``only``, read just those fields."""
        fields = self._field_names(obj)
        members = [obj[k] for k in fields]
        # In a struct array every field is a dataset of references without MATLAB_class.
        is_array = bool(members) and all(
            isinstance(m, h5py.Dataset)
            and "MATLAB_class" not in m.attrs
            and h5py.check_ref_dtype(m.dtype) is not None
            for m in members
        )
        if only is not None:
            only = set(only)
            keep = [(k, m) for k, m in zip(fields, members) if k in only]
        else:
            keep = list(zip(fields, members))
        if self.skip is not None:
            for k, m in keep:
                if self.skip(k) and k not in self.skipped:
                    parts = (self.f[r] for r in np.ravel(m[()]) if r) if is_array else (m,)
                    if any(not _attr_flag(v, "MATLAB_empty") for v in parts):
                        self.skipped.add(k)
            keep = [(k, m) for k, m in keep if not self.skip(k)]
        if is_array:
            shapes = {m.shape for m in members}
            if len(shapes) != 1:
                raise ValueError(f"inconsistent struct array field sizes: {sorted(shapes)}")
            return self._struct_array([k for k, _ in keep], [m for _, m in keep], shapes.pop())
        return MatStruct((k, self.read(m)) for k, m in keep)

    def _struct_array(
        self, fields: list[str], members: list[h5py.Dataset], shape: tuple[int, ...]
    ) -> np.ndarray:
        refs = [m[()] for m in members]
        out = np.empty(shape, dtype=object)
        for idx in np.ndindex(shape):
            out[idx] = MatStruct((k, self._deref(r[idx])) for k, r in zip(fields, refs))
        return out.T


# -- calliopy HDF5 files (.h5) ---------------------------------------------------------
_H5_VERSION = 1
_NEW = "calliopy_new"
"""Group in which an update writes the new values before it replaces the old ones."""


def _h5_format(f: h5py.File) -> int | None:
    """Format version of a file that :func:`calliopy.io.save_h5` wrote; None for a MAT-file."""
    version = f.attrs.get("calliopy_format")
    if version is None:
        return None
    if int(version) > _H5_VERSION:
        raise ValueError(f"{Path(f.filename).name} was written by a newer calliopy (file format {version}); update calliopy")
    return int(version)


def _h5_elements(obj: h5py.Group) -> list[h5py.Group]:
    """The elements of ``proj_meta`` or ``rd``, in the order of a C-contiguous array."""
    return [obj["_".join(map(str, idx))] for idx in np.ndindex(tuple(obj.attrs["shape"]))]


def _h5_has_values(obj: h5py.HLObject) -> bool:
    """Whether one of the arrays below an object of a calliopy HDF5 file is not empty."""
    if isinstance(obj, h5py.Dataset):
        return bool(obj.size)
    if obj.attrs.get("kind") == "ragged":
        return bool(obj["values"].size)
    return any(_h5_has_values(v) for v in obj.values())


class _H5Reader:
    """Reads the objects of a calliopy HDF5 file (:mod:`calliopy.io._h5`) as :class:`_Reader` reads a MAT-file."""

    def __init__(self, squeeze_scalars: bool) -> None:
        self.squeeze_scalars = squeeze_scalars
        self.skip: Callable[[str], bool] | None = None  # fields of structs that are not read
        self.skipped: set[str] = set()  # those of them that have values

    def _fields(self, obj: h5py.Group) -> list[tuple[str, h5py.HLObject]]:
        if self.skip is None:
            return list(obj.items())
        out = []
        for k, v in obj.items():
            if not self.skip(k):
                out.append((k, v))
            elif _h5_has_values(v):
                self.skipped.add(k)
        return out

    def read(self, obj: h5py.HLObject) -> Any:
        kind = obj.attrs.get("kind")
        if "array" in obj.attrs:
            items = self._records(obj) if kind == "records" else self._column(obj)
            return self._shaped(items, obj.attrs["shape"])
        if kind == "sparse":
            from scipy import sparse

            return sparse.csc_array((obj["data"][()], obj["indices"][()], obj["indptr"][()]), shape=tuple(obj.attrs["shape"]))
        if isinstance(obj, h5py.Group):
            return MatStruct((k, self.read(v)) for k, v in self._fields(obj))
        if kind == "utf-16":
            return obj[()].astype("<u2").tobytes().decode("utf-16-le", "surrogatepass")
        if h5py.check_string_dtype(obj.dtype) is not None:
            return obj.asstr()[()]
        data = obj[()]
        return data if obj.shape or self.squeeze_scalars else np.asarray(data).reshape(1, 1)

    @staticmethod
    def _shaped(items: list[Any], shape: np.ndarray) -> np.ndarray:
        out = np.empty(len(items), dtype=object)
        for i, v in enumerate(items):
            out[i] = v
        return out.reshape(tuple(shape))

    def _records(self, obj: h5py.Group, only: Iterable[str] | None = None) -> list[MatStruct]:
        """The elements of ``proj_meta`` or ``rd``; with ``only``, only those fields of each."""
        if only is None:
            return [self.read(v) for v in _h5_elements(obj)]
        only = set(only)
        return [MatStruct((k, self.read(m)) for k, m in v.items() if k in only) for v in _h5_elements(obj)]

    def _column(self, obj: h5py.HLObject) -> list[Any]:
        kind = obj.attrs["kind"]
        if kind == "list":
            return [self.read(obj[str(i)]) for i in range(obj.attrs["length"])]
        if kind == "table":
            fields = {k: self._column(v) for k, v in self._fields(obj)}
            return [MatStruct(zip(fields, row)) for row in zip(*fields.values())]
        if kind == "ragged":
            values, at, shapes = obj["values"][()], obj["offsets"][()].tolist(), obj["shapes"][()].tolist()
            return [self._item(values[a:b], shape) for a, b, shape in zip(at, at[1:], shapes)]
        if h5py.check_string_dtype(obj.dtype) is not None:
            return list(obj.asstr()[()])
        data, shape = obj[()], tuple(obj.attrs["item_shape"].tolist())
        if data.ndim == 1 and self.squeeze_scalars:
            return list(data)
        return [v.reshape(shape) for v in data] if data.ndim > 1 else [data[i:i + 1].reshape(shape) for i in range(len(data))]

    def _item(self, values: np.ndarray, shape: list[int]) -> Any:
        return values[0] if values.size == 1 and self.squeeze_scalars else values.reshape(shape)


def _h5_info(obj: h5py.HLObject) -> tuple[str, tuple[int, ...]]:
    """MATLAB class and size of a variable of a calliopy HDF5 file, without reading its data."""
    if "array" in obj.attrs:
        return obj.attrs["array"], tuple(obj.attrs["shape"].tolist())
    kind = obj.attrs.get("kind")
    if kind == "sparse":
        return "logical" if obj["data"].dtype == bool else "double", tuple(obj.attrs["shape"].tolist())
    if isinstance(obj, h5py.Group):
        return "struct", (1, 1)
    if kind == "utf-16":
        return "char", (1, obj.size)
    if h5py.check_string_dtype(obj.dtype) is not None:
        n = len(obj.asstr()[()].encode("utf-16-le")) // 2
        return "char", (1, n) if n else (0, 0)
    part = np.zeros(0, obj.dtype).real.dtype
    cls = "logical" if part == bool else next(k for k, t in _NUMERIC.items() if part == t)
    return cls, obj.shape or (1, 1)


def _matlab_size(obj: h5py.HLObject) -> tuple[int, ...]:
    """MATLAB size of an HDF5 object, without reading its data."""
    if isinstance(obj, h5py.Group):
        if "MATLAB_sparse" in obj.attrs:
            return (int(np.ravel(obj.attrs["MATLAB_sparse"])[0]), obj["jc"].size - 1)
        members = [obj[k] for k in obj]
        if members and all(
            isinstance(m, h5py.Dataset)
            and "MATLAB_class" not in m.attrs
            and h5py.check_ref_dtype(m.dtype) is not None
            for m in members
        ):
            return tuple(members[0].shape[::-1])
        return (1, 1)
    if _attr_flag(obj, "MATLAB_empty"):
        return tuple(int(d) for d in np.ravel(obj[()])) if obj.size else (0, 0)
    return tuple(obj.shape[::-1])


def _check_v73(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    if not h5py.is_hdf5(str(path)):
        with path.open("rb") as fh:
            head = fh.read(20)
        if head.startswith(b"MATLAB"):
            raise ValueError(
                f"{path.name} is a MATLAB v5/v7 MAT-file, not v7.3 (HDF5). calliopy reads "
                "v7.3 only: resave it in MATLAB with save(..., '-v7.3') or read it with "
                "scipy.io.loadmat."
            )
        raise ValueError(f"{path.name} is not an HDF5 file (a calliopy file or a MATLAB v7.3 MAT-file)")


def _variable_names(f: h5py.File) -> list[str]:
    return [k for k in f if not k.startswith("#") and k != _NEW]


class MatFile:
    """An open v7.3 MAT-file, or calliopy HDF5 file, whose variables are read only when accessed.

    Use it when a file holds several large variables and only some are needed::

        with MatFile(path) as mf:
            print(mf.info())          # names, MATLAB classes and sizes; reads no data
            act = mf["act"]           # reads this variable only
    """

    def __init__(self, path: str | PathLike, *, squeeze_scalars: bool = True) -> None:
        self.path = Path(path)
        _check_v73(self.path)
        self._file = h5py.File(self.path, "r")
        try:
            self._h5 = _h5_format(self._file) is not None
        except ValueError:
            self._file.close()
            raise
        self._reader = _H5Reader(squeeze_scalars) if self._h5 else _Reader(self._file, squeeze_scalars)

    def keys(self) -> list[str]:
        """Variable names, in file order."""
        return _variable_names(self._file)

    def info(self) -> dict[str, tuple[str, tuple[int, ...]]]:
        """MATLAB class and size of every variable, without reading data."""
        if self._h5:
            return {name: _h5_info(self._file[name]) for name in self.keys()}
        out = {}
        for name in self.keys():
            obj = self._file[name]
            out[name] = (_attr_str(obj, "MATLAB_class") or "unknown", _matlab_size(obj))
        return out

    def __getitem__(self, name: str) -> Any:
        if name not in self:
            raise KeyError(
                f"{name!r} is not a variable in {self.path.name}; variables: {self.keys()}"
            )
        return self._reader.read(self._file[name])

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self.keys()

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def __len__(self) -> int:
        return len(self.keys())

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        if not self._file.id.valid:
            return f"MatFile({str(self.path)!r}, closed)"
        return f"MatFile({str(self.path)!r}, variables={self.keys()})"


def load_mat(
    path: str | PathLike,
    variables: str | Iterable[str] | None = None,
    *,
    squeeze_scalars: bool = True,
) -> MatStruct:
    """Load variables from a MATLAB v7.3 MAT-file or a calliopy HDF5 file.

    Parameters
    ----------
    path
        A v7.3 MAT-file or a calliopy HDF5 file (``.h5``).
    variables
        One name or a list of names to load; ``None`` loads all variables.
    squeeze_scalars
        Return 1x1 numeric and logical values as numpy scalars (default). With
        ``False`` they stay 1x1 arrays, exactly as in MATLAB.

    Returns
    -------
    MatStruct
        Variable name -> value; ``d.proj_meta`` and ``d["proj_meta"]`` both work.
        See the module docstring for how MATLAB types are converted.
    """
    if isinstance(variables, str):
        variables = [variables]
    with MatFile(path, squeeze_scalars=squeeze_scalars) as mf:
        names = mf.keys() if variables is None else list(variables)
        missing = [n for n in names if n not in mf]
        if missing:
            raise KeyError(f"not in {mf.path.name}: {missing}; variables: {mf.keys()}")
        return MatStruct((n, mf[n]) for n in names)


def load_without(path: str | PathLike, variable: str, skip: Callable[[str], bool]) -> tuple[Any, set[str]]:
    """One variable without the fields of its structs for which ``skip(name)`` is true, such as the activity of ROIs, which
    takes long to read; and the names of those of them that are not empty everywhere."""
    with MatFile(path) as mf:
        mf._reader.skip = skip
        return mf[variable], mf._reader.skipped


# -- lab files -------------------------------------------------------------------


def _as_struct_array(value: Any) -> np.ndarray:
    """A struct read from a MAT-file as a 2-D object array (a 1x1 struct included)."""
    if isinstance(value, MatStruct):
        out = np.empty((1, 1), dtype=object)
        out[0, 0] = value
        return out
    return value


def _h5_site_records(reader: _H5Reader, top: h5py.Group, rd_fields: Iterable[str] | None) -> np.ndarray:
    def rd(obj: h5py.HLObject) -> np.ndarray:
        if rd_fields is None or not isinstance(obj, h5py.Group) or obj.attrs.get("kind") == "list":
            return _as_struct_array(reader.read(obj))
        if "array" in obj.attrs:
            return reader._shaped(reader._records(obj, rd_fields), obj.attrs["shape"])
        return _as_struct_array(MatStruct((k, reader.read(obj[k])) for k in obj if k in set(rd_fields)))

    def site(grp: h5py.Group) -> MatStruct:
        return MatStruct((k, rd(v) if k == "rd" else reader.read(v)) for k, v in grp.items())

    if not isinstance(top, h5py.Group):
        raise ValueError("proj_meta is not a struct")  # noqa: TRY004
    if "array" in top.attrs:
        return reader._shaped([site(v) for v in _h5_elements(top)], top.attrs["shape"])
    return _as_struct_array(site(top))


def _h5_rd_objects(top: h5py.Group) -> list[h5py.HLObject | None]:
    """:func:`_site_rd_objects` for a calliopy HDF5 file."""
    if "array" not in top.attrs:
        return [top.get("rd")]
    sites = _H5Reader._shaped([v.get("rd") for v in _h5_elements(top)], top.attrs["shape"])
    return list(sites.ravel(order="F"))


def _h5_rd_size(rd: h5py.HLObject) -> tuple[int, ...]:
    return _h5_info(rd)[1]


def _h5_rd_fields(rd: h5py.HLObject) -> list[str]:
    if rd.attrs.get("kind") == "records":
        return list(_h5_elements(rd)[0])
    return list(rd) if isinstance(rd, h5py.Group) and "array" not in rd.attrs else []


def _h5_record(reader: _H5Reader, rd: h5py.HLObject | None, ilayer: int, iexp: int, rd_fields: list[str] | None) -> MatStruct:
    """:func:`_read_record` for a calliopy HDF5 file."""
    fields = [] if rd is None else _h5_rd_fields(rd)
    if not fields:
        raise IndexError("this site has no records (rd is empty)")
    n_layers, n_exp = _h5_rd_size(rd)
    if not (0 <= ilayer < n_layers and 0 <= iexp < n_exp):
        raise IndexError(f"record ({ilayer}, {iexp}) is outside rd of size ({n_layers}, {n_exp})")
    if rd_fields is not None:
        missing = [k for k in rd_fields if k not in fields]
        if missing:
            raise KeyError(f"rd has no field(s) {missing}; fields: {fields}")
        fields = [k for k in fields if k in set(rd_fields)]
    record = rd[f"{ilayer}_{iexp}"] if "array" in rd.attrs else rd
    return MatStruct((k, reader.read(record[k])) for k in fields)


def _site_records(reader: _Reader | _H5Reader, f: h5py.File, rd_fields: Iterable[str] | None) -> np.ndarray:
    top = f["proj_meta"]
    if isinstance(reader, _H5Reader):
        return _h5_site_records(reader, top, rd_fields)
    if not isinstance(top, h5py.Group):
        raise ValueError("proj_meta is not a struct")  # noqa: TRY004
    fields = reader._field_names(top)
    members = [top[k] for k in fields]

    def read_field(name: str, obj: h5py.HLObject) -> Any:
        if name != "rd":
            return reader.read(obj)
        if rd_fields is not None and isinstance(obj, h5py.Group) and not _attr_flag(obj, "MATLAB_empty"):
            return _as_struct_array(reader._struct(obj, only=rd_fields))
        return _as_struct_array(reader.read(obj))

    is_array = bool(members) and all(
        isinstance(m, h5py.Dataset)
        and "MATLAB_class" not in m.attrs
        and h5py.check_ref_dtype(m.dtype) is not None
        for m in members
    )
    if not is_array:
        site = MatStruct((k, read_field(k, m)) for k, m in zip(fields, members))
        return _as_struct_array(site)
    refs = [m[()] for m in members]
    shape = members[0].shape
    out = np.empty(shape, dtype=object)
    for idx in np.ndindex(shape):
        out[idx] = MatStruct(
            (k, read_field(k, f[r[idx]]) if r[idx] else None) for k, r in zip(fields, refs)
        )
    return out.T


def load_metafile(
    path: str | PathLike,
    *,
    rd_fields: str | Iterable[str] | None = None,
    squeeze_scalars: bool = True,
) -> np.ndarray:
    """Load ``proj_meta`` from a metafile.

    Parameters
    ----------
    path
        The metafile (``.h5``, or v7.3 ``.mat``, with a ``proj_meta`` variable).
    rd_fields
        Read only these fields of every record (e.g. ``["act", "frame_times"]``),
        which saves time and memory on large metafiles. ``None`` reads all fields.
    squeeze_scalars
        As in :func:`load_mat`.

    Returns
    -------
    numpy.ndarray
        ``proj_meta`` as a ``[1 x nSites]`` object array of :class:`MatStruct`.
        Each site's ``rd`` is a ``[nLayers x nExpIDs]`` object array of records, so
        ``proj_meta[0, isite].rd[ilayer, iexp].act`` mirrors MATLAB's
        ``proj_meta(isite).rd(ilayer, iexp).act`` (0-based).

    Differences from MATLAB
    -----------------------
    - Only reads a file given by path; the search, filter and ExpLog autocomplete of
      ``load_meta`` are not ported (they need ExpLog).
    - Returns ``proj_meta`` only and never writes into a workspace; read other
      variables of the file with :func:`load_mat`.
    - ``proj_meta`` and every ``rd`` are always 2-D object arrays, also when MATLAB
      stored a single site or a single record as a 1x1 struct.
    - Values are as stored: widefield fields wrapped in 1x1 cells stay wrapped.
    """
    if isinstance(rd_fields, str):
        rd_fields = [rd_fields]
    with MatFile(path, squeeze_scalars=squeeze_scalars) as mf:
        if "proj_meta" not in mf:
            raise KeyError(f"{mf.path.name} has no proj_meta variable; variables: {mf.keys()}")
        return _site_records(mf._reader, mf._file, rd_fields)


def _site_rd_objects(f: h5py.File, top: h5py.Group) -> list[h5py.HLObject | None]:
    """The ``rd`` HDF5 object of every site, in MATLAB's linear site order (``None`` if absent)."""
    if "rd" not in top:
        n = int(np.prod(_matlab_size(top))) if isinstance(top, h5py.Group) else 1
        return [None] * n
    rd = top["rd"]
    is_ref_array = (
        isinstance(rd, h5py.Dataset)
        and h5py.check_ref_dtype(rd.dtype) is not None
        and "MATLAB_class" not in rd.attrs
    )
    if is_ref_array:
        refs = rd[()].T
        return [f[r] if r else None for r in refs.ravel(order="F")]
    return [rd]


def _read_record(
    reader: _Reader, rd: h5py.HLObject | None, ilayer: int, iexp: int, rd_fields: list[str] | None
) -> MatStruct:
    """Read record ``rd(ilayer + 1, iexp + 1)`` of one site, optionally only some fields."""
    if rd is None or not isinstance(rd, h5py.Group) or _attr_flag(rd, "MATLAB_empty"):
        raise IndexError("this site has no records (rd is empty)")
    n_layers, n_exp = _matlab_size(rd)
    if not (0 <= ilayer < n_layers and 0 <= iexp < n_exp):
        raise IndexError(f"record ({ilayer}, {iexp}) is outside rd of size ({n_layers}, {n_exp})")
    fields = reader._field_names(rd)
    if rd_fields is not None:
        missing = [k for k in rd_fields if k not in fields]
        if missing:
            raise KeyError(f"rd has no field(s) {missing}; fields: {fields}")
        fields = [k for k in fields if k in set(rd_fields)]
    members = {k: rd[k] for k in fields}
    is_array = bool(members) and all(
        isinstance(m, h5py.Dataset)
        and "MATLAB_class" not in m.attrs
        and h5py.check_ref_dtype(m.dtype) is not None
        for m in members.values()
    )
    if not is_array:  # a 1x1 struct: fields are stored directly
        return MatStruct((k, reader.read(m)) for k, m in members.items())
    # struct array: each field is a dataset of references, stored transposed ([nExpIDs x nLayers])
    return MatStruct((k, reader._deref(m[iexp, ilayer])) for k, m in members.items())


def load_metafile_records(
    path: str | PathLike,
    records: Iterable[tuple[int, int, int]],
    *,
    rd_fields: str | Iterable[str] | None = None,
    squeeze_scalars: bool = True,
) -> list[MatStruct]:
    """Read selected records of a metafile without reading the others.

    Use it on large metafiles when an analysis needs only a few recordings: choose
    them first from a cheap read (e.g. ``load_metafile(path, rd_fields=["drug"])``
    or :func:`metafile_info`), then read the large fields (``act``) of only those.

    Parameters
    ----------
    path
        The metafile (``.h5``, or v7.3 ``.mat``, with a ``proj_meta`` variable).
    records
        ``(isite, ilayer, iexp)`` per record, 0-based and indexing the same
        positions as :func:`load_metafile`: ``proj_meta[0, isite].rd[ilayer, iexp]``
        (``isite`` counts sites in MATLAB's linear order).
    rd_fields
        Read only these fields of each record; ``None`` reads all. A field that the
        records do not have raises ``KeyError``.
    squeeze_scalars
        As in :func:`load_mat`.

    Returns
    -------
    list of MatStruct
        One record per entry of ``records``, in the same order.

    Differences from MATLAB
    -----------------------
    - No MATLAB counterpart: MATLAB loads the whole ``proj_meta``.
    """
    if isinstance(rd_fields, str):
        rd_fields = [rd_fields]
    fields = None if rd_fields is None else list(rd_fields)
    with MatFile(path, squeeze_scalars=squeeze_scalars) as mf:
        if "proj_meta" not in mf:
            raise KeyError(f"{mf.path.name} has no proj_meta variable; variables: {mf.keys()}")
        top = mf._file["proj_meta"]
        rd_objs = _h5_rd_objects(top) if mf._h5 else _site_rd_objects(mf._file, top)
        read = _h5_record if mf._h5 else _read_record
        out = []
        for isite, ilayer, iexp in records:
            if not 0 <= isite < len(rd_objs):
                raise IndexError(f"site {isite} is outside proj_meta with {len(rd_objs)} sites")
            out.append(read(mf._reader, rd_objs[isite], int(ilayer), int(iexp), fields))
    return out


def metafile_info(path: str | PathLike) -> list[MatStruct]:
    """Describe a metafile without reading the records' data.

    Returns one :class:`MatStruct` per site with the site-level fields (``animal``,
    ``ExpGroup``, ...) plus ``rd_size`` (nLayers, nExpIDs) and ``rd_fields``.
    """
    sites = load_metafile(path, rd_fields=())
    with MatFile(path) as mf:
        f = mf._file
        top = f["proj_meta"]
        if mf._h5:
            rd_objs = _h5_rd_objects(top)
        elif "rd" not in top:
            rd_objs = [None] * sites.size
        elif isinstance(top["rd"], h5py.Dataset) and h5py.check_ref_dtype(top["rd"].dtype) is not None and "MATLAB_class" not in top["rd"].attrs:
            refs = top["rd"][()].T
            rd_objs = [f[r] for r in refs.ravel(order="F")]
        else:
            rd_objs = [top["rd"]]
        out = []
        for site, rd in zip(sites.ravel(order="F"), rd_objs):
            info = MatStruct((k, v) for k, v in site.items() if k != "rd")
            if rd is None:
                info.rd_size, info.rd_fields = (0, 0), []
            elif mf._h5:
                info.rd_size, info.rd_fields = _h5_rd_size(rd), _h5_rd_fields(rd)
            elif isinstance(rd, h5py.Group):
                info.rd_size = _matlab_size(rd)
                info.rd_fields = _Reader._field_names(rd)
            else:
                info.rd_size, info.rd_fields = _matlab_size(rd), []
            out.append(info)
    return out


_ADATA_TYPES = (("is_eeg", "wf_eeg"), ("first_frame_ch525", "2ch_wf"), ("dx", "2p"), ("first_frame", "wf"))


class Adata:
    """Read-only, lazy view of an adata file.

    Variables are read from the file the first time they are accessed, as
    attributes or items: ``ad.first_frame`` or ``ad["first_frame"]``. A variable
    whose name clashes with an attribute of this class (``path``, ``type``,
    ``exp_id``, ``variables``, ``loaded``, ``info``, ``load_all``, ``keys``) is
    only reachable as ``ad["name"]``.

    Attributes
    ----------
    path : pathlib.Path
    variables : tuple of str
        Names of the variables in the file.
    exp_id : int or None
        ExpID parsed from ``S1-T<number>`` in the file name.
    type : str
        ``"wf_eeg"``, ``"2ch_wf"``, ``"2p"``, ``"wf"`` or ``"unknown"``, decided from the
        variables present, as in MATLAB.

    Differences from MATLAB
    -----------------------
    - Read-only: no ``add_variable``/``save_changes`` (writing adata stays in MATLAB
      for now) and no ``is_raw_data_available`` (needs ExpLog).
    - Takes a path only; ``Adata(expid)`` needs ExpLog and comes later.
    - ``exp_id`` is ``None`` (MATLAB: 0 with a warning) when the name has no ``S1-T<n>``.
    """

    def __init__(self, path: str | PathLike, *, squeeze_scalars: bool = True) -> None:
        self.path = Path(path)
        _check_v73(self.path)
        with h5py.File(self.path, "r") as f:
            _h5_format(f)
            names = _variable_names(f)
        self.variables: tuple[str, ...] = tuple(names)
        match = re.search(r"S1-T(\d+)", self.path.stem)
        self.exp_id: int | None = int(match.group(1)) if match else None
        self.type: str = next((t for v, t in _ADATA_TYPES if v in names), "unknown")
        self._squeeze = squeeze_scalars
        self._cache: dict[str, Any] = {}

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or name not in self.__dict__.get("variables", ()):
            raise AttributeError(f"{type(self).__name__} has no attribute or variable {name!r}")
        return self[name]

    def __getitem__(self, name: str) -> Any:
        if name not in self._cache:
            if name not in self.variables:
                raise KeyError(f"{name!r} is not a variable in {self.path.name}; variables: {list(self.variables)}")
            with MatFile(self.path, squeeze_scalars=self._squeeze) as mf:
                self._cache[name] = mf[name]
        return self._cache[name]

    def __contains__(self, name: object) -> bool:
        return name in self.variables

    def __iter__(self) -> Iterator[str]:
        return iter(self.variables)

    def keys(self) -> tuple[str, ...]:
        return self.variables

    @property
    def loaded(self) -> tuple[str, ...]:
        """Variables read so far."""
        return tuple(n for n in self.variables if n in self._cache)

    def info(self) -> dict[str, tuple[str, tuple[int, ...]]]:
        """MATLAB class and size of every variable, without reading data."""
        with MatFile(self.path) as mf:
            return mf.info()

    def load_all(self, exclude: str | Iterable[str] = ()) -> Adata:
        """Read every variable not read yet, except those in ``exclude``."""
        exclude = {exclude} if isinstance(exclude, str) else set(exclude)
        todo = [n for n in self.variables if n not in self._cache and n not in exclude]
        if todo:
            with MatFile(self.path, squeeze_scalars=self._squeeze) as mf:
                for name in todo:
                    self._cache[name] = mf[name]
        return self

    def __dir__(self) -> list[str]:
        return sorted(set(super().__dir__()) | {v for v in self.variables if v.isidentifier()})

    def __repr__(self) -> str:
        return (
            f"Adata({self.path.name!r}, type={self.type!r}, exp_id={self.exp_id}, "
            f"{len(self.loaded)}/{len(self.variables)} variables loaded)"
        )


def load_adata(path: str | PathLike, *, squeeze_scalars: bool = True) -> Adata:
    """Open an adata file for lazy, read-only access; see :class:`Adata`."""
    return Adata(path, squeeze_scalars=squeeze_scalars)
