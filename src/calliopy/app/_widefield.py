"""Widefield processing by ExpID: the ExpLog/adata shells of calliope ``12_Widefield``.

Ports of the parts of ``12_Widefield/register_wid.m``, ``12_Widefield/calc_widefield_act.m``
and ``12_Widefield/wid_adata_check.m`` that look an experiment up in the ExpLog, find its raw
files and its adata file, choose what to do, and save. The computations are the array/file
functions of :mod:`calliopy.widefield`; these functions only connect them to a
:class:`~calliopy.app.Site`.

Partial raw data
----------------
Every function that reads raw files takes ``missing``:

- ``'error'`` (default, MATLAB's behaviour): a raw data file of any stack of the experiment
  that is absent raises :class:`FileNotFoundError` before anything is written;
- ``'skip'``: the stacks whose files are present are processed, in ExpLog order, and the
  result keeps MATLAB's layout for what is produced. Each function's docstring says what a
  partial result holds. A partial result is not what MATLAB would have produced; it is
  meant for checking the present part against a reference.

MATLAB objects in adata files
-----------------------------
MATLAB stores ``tform`` as a ``simtform2d`` (or ``affine2d``/``affinetform2d``) object, which
:func:`calliopy.io.load_mat` returns as a :class:`~calliopy.io.MatlabObject` placeholder.
:func:`read_adata_tform` decodes these objects from v7.3 files (the MCOS subsystem that
MATLAB writes next to the variables), so that adata written by MATLAB can be used here.
"""

from __future__ import annotations

import logging
import math
import os
import struct
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .._rates import adata_rates
from ..io import MatFile, MatlabObject, MatStruct, adata_file_path, load_mat
from ..widefield import (
    calc_widefield_act,
    register_wid,
    save_calc_widefield_act_results,
    save_register_wid_results,
    save_wid_adata_check_results,
    wid_adata_check,
)
from ..widefield._activity import _struct_list
from . import _second_look
from ._site import Site, check_unchanged, file_state

__all__ = [
    "calc_widefield_act_exp",
    "read_adata_tform",
    "register_wid_exp",
    "wid_adata_check_exp",
]

log = logging.getLogger(__name__)

_MISSING = ("error", "skip")
_CORNER_NAMES = ("upper left corner", "upper right corner", "bottom left corner",
                 "bottom right corner")
_TWO_CHANNELS = ("_ch525", "_ch610")


# ======================================================================================
# helpers: files of an experiment
# ======================================================================================


def _check_missing(missing: str) -> None:
    if missing not in _MISSING:
        raise ValueError(f"missing must be 'error' or 'skip', got {missing!r}")


def _as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (str, os.PathLike)):
        return [str(value)]
    return [str(v) for v in np.asarray(value, dtype=object).ravel().tolist()]


def _present(paths: Sequence[str], exp_id: int, what: str, missing: str) -> list[int]:
    """0-based positions of the files that exist; raises for absent ones with 'error'."""
    keep = [i for i, p in enumerate(paths) if os.path.isfile(p)]
    absent = [Path(paths[i]).name for i in range(len(paths)) if i not in keep]
    if absent and missing == "error":
        raise FileNotFoundError(
            f"experiment {exp_id}: {what} file(s) absent: {', '.join(absent)}")
    if not keep:
        raise FileNotFoundError(f"experiment {exp_id}: no {what} file of any stack is present")
    if absent:
        log.warning("experiment %d: processing %d of %d stacks (absent: %s)", exp_id,
                    len(keep), len(paths), ", ".join(absent))
    return keep


def _wid_channels(info: Mapping[str, Any]) -> dict[str, list[str]]:
    """``{ending: wid_fnames<ending>}`` in field order (MATLAB ``WF_names_endings``).

    calliopy's ``read_info_from_exp_log`` also sets ``wid_fnames`` to the main-channel
    files of two-colour data; MATLAB's ExpIDinfo of such data has only the ``_ch525`` /
    ``_ch610`` fields (its adata have no plain ``first_frame``), so that alias is dropped.
    """
    chans = {k[len("wid_fnames"):]: _as_list(info[k]) for k in info if "wid_fnames" in k}
    if "" in chans and any(chans[""] == chans[e] for e in _TWO_CHANNELS if e in chans):
        del chans[""]
    return chans


def _remap_file_id(meta: np.ndarray, kept: Sequence[int]) -> np.ndarray:
    """``file_id`` of meta info read from the present files -> index in the full stack list."""
    if list(kept) == list(range(len(kept))):
        return meta
    out = np.empty(meta.shape, dtype=object)
    for j, m in enumerate(meta.flat):
        s = MatStruct(m)
        if "file_id" in s:
            s["file_id"] = type(s["file_id"])(kept[int(s["file_id"]) - 1] + 1)
        out.flat[j] = s
    return out


def _present_types(site: Site, exp_id: int, info) -> tuple[bool, bool, bool]:
    """Whether any stack of the experiment has a ``.wid``, ``.roi`` and ``.lvd`` file."""
    folder = site.raw_data_dir / str(info["userID"]) / str(info["mouse_id"])
    names = {p.name for p in folder.iterdir()} if folder.is_dir() else set()
    stacks = [int(s) for s in site.stack_ids(exp_id)]

    def has(*suffixes):
        return any(f"S1-T{s}{x}" in names for s in stacks for x in suffixes)

    return has(".wid", "_ch525.wid", "_ch610.wid"), has(".roi"), has(".lvd")


def _matlab_class(path: Path, name: str) -> str | None:
    """MATLAB class of a variable of an HDF5 file (``'cell'``, ``'struct'``, ...), else None."""
    if not h5py.is_hdf5(path):
        return None
    with MatFile(path) as f:
        return f.info().get(name, (None,))[0]


def _load_variables(path: Path, names: Sequence[str]) -> MatStruct:
    """The variables ``names`` of a MAT-file that exist in it (v7.3, or older via scipy)."""
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as h5:
            present = [n for n in names if n in h5]
        if not present:
            return MatStruct()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # MATLAB object placeholders
            return load_mat(path, variables=present)
    from scipy.io import loadmat, whosmat

    have = {w[0] for w in whosmat(str(path))}
    present = [n for n in names if n in have]
    if not present:
        return MatStruct()
    raw = loadmat(str(path), variable_names=present, simplify_cells=False,
                  struct_as_record=False, squeeze_me=False)
    return MatStruct((n, raw[n]) for n in present)


# ======================================================================================
# MATLAB objects (MCOS) in v7.3 files
# ======================================================================================


class _Mcos:
    """Reader of the MCOS subsystem of a v7.3 MAT-file (MATLAB objects).

    MATLAB writes an object variable as a uint32 vector ``[0xDD000000, ndims, dims...,
    object ids..., class id]`` and keeps the property values in the cell array
    ``#subsystem#/MCOS``: cell 0 is the metadata blob (class names, per-object property
    tables), cell ``k + 2`` the ``k``-th stored value. Layout as documented by the
    reverse-engineering notes of the open-source MAT-file readers; only what transform
    and datetime objects need is implemented.
    """

    def __init__(self, h5):
        self.h5 = h5
        self.cells = h5["#subsystem#/MCOS"][()].ravel()
        blob = np.asarray(h5[self.cells[0]][()]).ravel().tobytes()
        self.blob = blob
        _version, n_names = struct.unpack_from("<II", blob, 0)
        offs = struct.unpack_from("<8I", blob, 8)
        pos, names = 40, []
        for _ in range(n_names):
            end = blob.index(b"\0", pos)
            names.append(blob[pos:end].decode("utf-8", "replace"))
            pos = end + 1
        self.names = names
        u32 = np.frombuffer(blob, "<u4")
        self.classes = u32[offs[0] // 4: offs[1] // 4].reshape(-1, 4)
        self.objects = u32[offs[2] // 4: offs[3] // 4].reshape(-1, 6)
        self.type1 = self._props(offs[1], offs[2])
        self.type2 = self._props(offs[3], offs[4])

    def _props(self, start: int, stop: int) -> list[np.ndarray]:
        out, p = [], start + 8  # the first entry is a placeholder
        while p < stop:
            (n,) = struct.unpack_from("<I", self.blob, p)
            p += 4
            out.append(np.frombuffer(self.blob, "<u4", count=3 * n, offset=p).reshape(-1, 3))
            p += 12 * n
            if (4 + 12 * n) % 8:
                p += 4
        return out

    def class_name(self, obj_id: int) -> str:
        cls = self.classes[int(self.objects[obj_id][0])]
        return self.names[cls[1] - 1] if cls[1] else ""

    def properties(self, obj_id: int) -> dict[str, Any]:
        row = self.objects[obj_id]
        table = self.type1[row[3] - 1] if row[3] else self.type2[row[4] - 1] if row[4] else []
        out = {}
        for name_i, kind, value in table:
            name = self.names[name_i - 1]
            if kind == 0:
                out[name] = self.names[value - 1]
            elif kind == 1:
                out[name] = self.value(self.h5[self.cells[value + 2]])
            else:
                out[name] = int(value)
        return out

    def value(self, node) -> Any:
        """Plain value of a dataset or struct group (MATLAB shape, strings as str)."""

        if isinstance(node, h5py.Group):
            return {k: self.value(node[k]) for k in node}
        cls = node.attrs.get("MATLAB_class", b"")
        cls = cls.decode() if isinstance(cls, bytes) else str(cls)
        if node.attrs.get("MATLAB_empty", 0):
            return np.zeros((0, 0))
        data = node[()]
        if cls == "char":
            return "".join(chr(c) for c in np.asarray(data).ravel(order="C"))
        if data.dtype.names and "real" in data.dtype.names:
            data = data["real"] + 1j * data["imag"]
        return np.asarray(data).T

    def object_ids(self, words) -> tuple[tuple[int, ...], list[int]]:
        w = np.asarray(words, dtype=np.uint32).ravel()
        if w.size < 4 or int(w[0]) != 0xDD000000:
            raise ValueError("not a MATLAB object reference")
        ndims = int(w[1])
        dims = tuple(int(d) for d in w[2: 2 + ndims])
        n = int(np.prod(dims))
        return dims, [int(i) for i in w[2 + ndims: 2 + ndims + n]]


def _transform_from_properties(cls: str, props: Mapping[str, Any]) -> np.ndarray:
    """3x3 ``tform.A`` from the stored properties of a MATLAB 2-D transform object."""
    p = dict(props)
    if "any" in p and isinstance(p["any"], Mapping):  # saveobj struct
        p = dict(p["any"])
    if "RotationAngle" in p and "Translation" in p:  # simtform2d / rigidtform2d
        theta = math.radians(float(np.asarray(p["RotationAngle"]).ravel()[0]))
        s = float(np.asarray(p.get("Scale", 1.0)).ravel()[0])
        t = np.asarray(p["Translation"], dtype=np.float64).ravel()
        return np.array([[s * math.cos(theta), -s * math.sin(theta), t[0]],
                         [s * math.sin(theta), s * math.cos(theta), t[1]],
                         [0.0, 0.0, 1.0]])
    if "A" in p:  # affinetform2d
        return np.asarray(p["A"], dtype=np.float64).reshape(3, 3)
    if "T" in p:  # affine2d: T is the transpose of A
        return np.asarray(p["T"], dtype=np.float64).reshape(3, 3).T.copy()
    raise ValueError(f"cannot read a transform from a MATLAB {cls} object")


def read_adata_tform(adata_path, name: str = "tform") -> np.ndarray:
    """A transform variable of an adata file as the 3x3 matrix ``tform.A``.

    Reads numeric ``(3, 3)`` matrices (written by calliopy), ``[]`` (an ORIGIN experiment,
    returned as a ``(0, 0)`` array), and MATLAB transform objects in v7.3 files
    (``simtform2d``, ``rigidtform2d``, ``affinetform2d``, ``affine2d``), which
    :func:`calliopy.io.load_mat` cannot decode.

    Parameters
    ----------
    adata_path
        The adata file.
    name
        Variable name (``'tform'``, ``'tform_ch525'``, ...).

    Returns
    -------
    numpy.ndarray
        float64 ``(3, 3)`` (1-based ``[x; y; 1]``, x = column) or ``(0, 0)``.

    Raises
    ------
    KeyError
        The variable does not exist.
    ValueError
        The variable is neither a 3x3 matrix, empty, nor a supported object.

    Notes
    -----
    MATLAB ``simtform2d`` stores ``Scale``, ``RotationAngle`` (degrees) and ``Translation``;
    ``A = [s*cosd(r) -s*sind(r) tx; s*sind(r) s*cosd(r) ty; 0 0 1]``. The conversion is
    exact up to the rounding of ``cosd``/``sind`` (about 1e-16 relative).
    """
    path = Path(adata_path)
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as h5:
            if name not in h5:
                raise KeyError(f"{name} is not in {path.name}")
            node = h5[name]
            cls = node.attrs.get("MATLAB_class", b"")
            cls = cls.decode() if isinstance(cls, bytes) else str(cls)
            if "MATLAB_object_decode" in node.attrs:
                mcos = _Mcos(h5)
                _dims, ids = mcos.object_ids(node[()])
                if len(ids) != 1:
                    raise ValueError(f"{name} holds {len(ids)} objects, expected one")
                return _transform_from_properties(cls, mcos.properties(ids[0]))
    value = _load_variables(path, [name])
    if name not in value:
        raise KeyError(f"{name} is not in {path.name}")
    v = value[name]
    if isinstance(v, MatlabObject):
        raise ValueError(  # noqa: TRY004 - a bad value of the variable, as documented
            f"{name} is a MATLAB {v.class_name} object that cannot be decoded")
    a = np.asarray(v)
    if a.size == 0:
        return np.zeros((0, 0))
    if a.dtype == object or a.shape != (3, 3):
        raise ValueError(f"{name} is not a 3x3 matrix (shape {a.shape})")
    return a.astype(np.float64)


def _read_datetimes_ms(h5, words) -> np.ndarray:
    """Milliseconds since 1970 (real + fractional part) of a MATLAB datetime object array."""
    mcos = _Mcos(h5)
    dims, ids = mcos.object_ids(words)
    out = np.empty(len(ids))
    for k, i in enumerate(ids):
        data = np.asarray(mcos.properties(i)["data"]).ravel()
        out[k] = sum(float(np.real(x)) + float(np.imag(x)) for x in data[:1])
    return out.reshape(dims, order="F")


# ======================================================================================
# register_wid.m
# ======================================================================================


def _site_first_frames(site: Site, exp_id: int, site_id: int, info, endings,
                       site_adata_dir) -> Any:
    root = site.adata_dir if site_adata_dir is None else Path(site_adata_dir)
    path = adata_file_path(root, str(info["userID"]), str(info["mouse_id"]), int(site_id))
    if not path.is_file():
        raise FileNotFoundError(
            f"experiment {exp_id}: adata of its site {site_id} not found ({path.name}); "
            "register the site's first experiment first")
    names = ["first_frame" + e for e in endings]
    got = _load_variables(path, names)
    lacking = [n for n in names if n not in got]
    if lacking:
        raise KeyError(f"site adata {path.name} has no {', '.join(lacking)}")
    if list(endings) == [""]:
        return np.asarray(got["first_frame"])
    return {e: np.asarray(got["first_frame" + e]) for e in endings}


def _skip_overwrite_flag_2(path: Path) -> bool:
    """MATLAB overwrite_flag 2: True when the stored registration did not fail."""
    names = ["registration_parameters", "registration_parameters_ch_map",
             "registration_parameters_ch525", "registration_parameters_ch610"]
    got = _load_variables(path, names)

    def status(v):
        return str(MatStruct(v).get("status", "")) if isinstance(v, Mapping) else ""

    if "registration_parameters" in got:
        return status(got["registration_parameters"]) != "FAILED"
    if "registration_parameters_ch_map" in got:
        return status(got["registration_parameters_ch_map"]) != "FAILED"
    if "registration_parameters_ch525" in got and "registration_parameters_ch610" in got:
        return (status(got["registration_parameters_ch525"]) != "FAILED"
                and status(got["registration_parameters_ch610"]) != "FAILED")
    return False


def register_wid_exp(
    site: Site,
    exp_id: int,
    *,
    missing: str = "error",
    overwrite_flag: int = 0,
    frac_boundary: float = 0.1,
    normalize_template: bool = True,
    check_stacks: bool = True,
    rng=None,
    initialize_translation: bool = False,
    site_adata_dir=None,
) -> Path:
    """Register the widefield raw data of one experiment and create its adata file.

    Port of the ExpID/ExpLog/file shell of calliope ``12_Widefield/register_wid.m`` (as
    called by ``04_Calliope/kalliope_callback_register_exp.m``) around
    :func:`calliopy.widefield.register_wid` and
    :func:`calliopy.widefield.save_register_wid_results`:

    1. the experiment's files and SiteID from the ExpLog (:meth:`Site.exp_info`); the
       experiment needs ``.wid`` or ``.roi`` files and ``.lvd`` files
       (:meth:`Site.file_types`);
    2. ``overwrite_flag``: 0 = an existing adata file is left alone (logged, its path
       returned); 1 = it is replaced; 2 = it is replaced only when its stored registration
       status is ``'FAILED'``;
    3. channels as MATLAB's ``WF_names_endings``: one channel (``wid_fnames``, ending
       ``''``) or two (``wid_fnames_ch525``, ``wid_fnames_ch610``); trace imaging (only
       ``.roi`` files present) uses ``roi_fnames``;
    4. site logic: when ``exp_id`` is its own SiteID it is the site's origin
       (``tform = []``, status ``'ORIGIN'``, and for two colours the channel map). Otherwise
       ``first_frame<ending>`` of the site's adata (``Adata-S1-T<SiteID>.mat`` in the same
       user/animal folder) is the fixed image of the registration;
    5. the variables are written into a new ``Adata-S1-T<exp_id>.h5``.

    Parameters
    ----------
    site : Site
        Data locations and ExpLog; the adata file is written under ``site.adata_dir``.
    exp_id : int
        Experiment ID.
    missing : {'error', 'skip'}
        ``'error'`` (MATLAB): raise when a data file of any stack is absent. ``'skip'``:
        register the stacks that are present (see Notes).
    overwrite_flag : {0, 1, 2}
        As MATLAB's parameter (see step 2).
    frac_boundary, normalize_template, check_stacks
        MATLAB's parameters of the same names (defaults 0.1, 1, 1).
    rng, initialize_translation
        Passed to :func:`calliopy.widefield.compute_tform` (seed of the optimiser; ``None``
        = seed 0; identity start by default, as MATLAB).
    site_adata_dir : path, optional
        Adata root to read the site's first frame from (default ``site.adata_dir``, as
        MATLAB). Lets a site's adata made elsewhere (for example by MATLAB) be used.

    Returns
    -------
    pathlib.Path
        The adata file (also when it existed and was left alone).

    Raises
    ------
    LookupError
        The experiment is not in the ExpLog.
    FileNotFoundError
        No raw data, no ``.wid``/``.roi`` or no ``.lvd`` files (MATLAB printed a reason and
        returned), absent stacks with ``missing='error'``, or no site adata.
    calliopy.widefield.StackAlignmentError
        The stacks are shifted against each other by more than 5 px.

    Notes
    -----
    With ``missing='skip'`` the file types are taken from every stack whose files are
    present (MATLAB's ``list_file_types`` looks at the first stack only).

    A partial result (``missing='skip'``) holds ``meta_info`` of the present stacks only
    (``file_id`` is still the 1-based position of the stack in the experiment's full stack
    list, as in a complete MATLAB result), ``first_frame<ending>`` = frame 100 of the first
    *present* stack (MATLAB's when the first stack is present; otherwise a different frame,
    with a warning), the stack-alignment check over the present stacks, and the transform
    computed from that frame.

    Differences from MATLAB:

    - The skips with a reason (no raw data, not widefield, no ``.lvd``) raise
      :class:`FileNotFoundError`; the ``overwrite_flag = 0`` skip returns the path.
    - ``overwrite_flag = 2`` with two-colour non-origin data: MATLAB loads the misspelled
      ``registration_parameters_ch520`` and then tests ``registration_parameters_ch525``,
      so it never skips; here both channels' statuses are tested as intended.
    - ``overwrite_flag`` 1/2: MATLAB's ``Adata.create`` refuses an existing file, so MATLAB
      never replaced one; here the file is replaced (see
      :func:`calliopy.widefield.save_register_wid_results`).
    - Two-colour data: calliopy's ExpLog reader also lists the main channel as
      ``wid_fnames``; that duplicate is not treated as a third channel (MATLAB's ExpIDinfo
      does not have it, see :func:`_wid_channels`).
    - The transform comes from calliopy's re-implementation of ``imregtform`` and does not
      equal MATLAB's digit for digit (design decision, see
      :func:`calliopy.widefield.imregtform_similarity`).
    - ``verbose`` (figures) is not a parameter; use
      :func:`calliopy.widefield.plot_registration_check`.
    - The sampling rates are saved too (``aux_rate_hz``, ``frame_rate_hz``).
    """
    _check_missing(missing)
    if overwrite_flag not in (0, 1, 2):
        raise ValueError("overwrite_flag must be 0, 1 or 2")
    exp_id = int(exp_id)
    info = site.exp_info(exp_id)
    ftypes = site.file_types(exp_id)
    has_wid = any(".wid" in f for f in ftypes)
    has_roi = any(".roi" in f for f in ftypes)
    has_lvd = any(".lvd" in f for f in ftypes)
    if missing == "skip":  # list_file_types looks at the first stack only
        p_wid, p_roi, p_lvd = _present_types(site, exp_id, info)
        has_wid, has_roi, has_lvd = has_wid or p_wid, has_roi or p_roi, has_lvd or p_lvd
    if not (has_wid or has_roi or has_lvd or ftypes):
        raise FileNotFoundError(f"experiment {exp_id}: raw data files are not found")
    if not has_wid and not has_roi:
        raise FileNotFoundError(f"experiment {exp_id}: neither .wid nor .roi files are found - "
                                "data is not of widefield type")
    if not has_lvd:
        raise FileNotFoundError(f"experiment {exp_id}: .lvd files are not found")

    adata_path = site.adata_path(exp_id)
    if adata_path.is_file():
        if overwrite_flag == 0:
            log.info("Skipping ExpID %d because Adata file already exists and overwrite_flag=0",
                     exp_id)
            return adata_path
        if overwrite_flag == 2 and _skip_overwrite_flag_2(adata_path):
            log.info("Skipping ExpID %d because overwrite_flag=2 and its registration status is "
                     "either SUCCESS or ORIGIN", exp_id)
            return adata_path

    if missing == "error":
        site.check_raw_files(exp_id)
    before = file_state(adata_path)
    stacks = site.stack_ids(exp_id)
    chans = _wid_channels(info)
    trace = has_roi and not has_wid
    if trace:
        roi = _as_list(info["roi_fnames"])
        kept = _present(roi, exp_id, ".roi", missing)
        wii = [str(Path(roi[i]).with_suffix(".wii")) for i in kept]
        _present(wii, exp_id, ".wii", "error")
        wid_paths: Any = [roi[i] for i in kept]
        endings = [""]
    else:
        if not chans:
            raise FileNotFoundError(f"experiment {exp_id}: the ExpLog lists no .wid files")
        kept_per = {e: _present(p, exp_id, f"wid{e}", missing) for e, p in chans.items()}
        kept = sorted(set.intersection(*(set(k) for k in kept_per.values())))
        if not kept:
            raise FileNotFoundError(f"experiment {exp_id}: no stack has all channels present")
        endings = list(chans)
        if endings == [""]:
            wid_paths = [chans[""][i] for i in kept]
        else:
            wid_paths = {e: [chans[e][i] for i in kept] for e in endings}
    if kept[0] != 0:
        warnings.warn(
            f"experiment {exp_id}: the first stack ({int(stacks[0])}) is absent; first_frame is "
            f"taken from stack {int(stacks[kept[0]])} and differs from MATLAB's", stacklevel=2)

    site_id = int(info["site_id"])
    if exp_id == site_id:
        site_first = None
    else:
        site_first = _site_first_frames(site, exp_id, site_id, info, endings, site_adata_dir)

    result = register_wid(
        wid_paths,
        site_first_frame=site_first,
        frac_boundary=frac_boundary,
        normalize_template=normalize_template,
        check_stacks=check_stacks,
        rng=rng,
        initialize_translation=initialize_translation,
    )
    result["meta_info"] = _remap_file_id(result["meta_info"], kept)
    check_unchanged(adata_path, before)
    images = roi if trace else next(iter(chans.values()))
    rates = adata_rates(_as_list(info["aux_files"]), images=[f if i in kept else None for i, f in enumerate(images)])
    path = save_register_wid_results(adata_path, result, rates=rates, overwrite=adata_path.is_file(),
                                     create_dir=True)
    log.info("Saved Adata (%s)", path.name)
    return path


# ======================================================================================
# calc_widefield_act.m
# ======================================================================================


def _roi_items(rois) -> list[MatStruct]:
    arr = np.asarray(rois, dtype=object) if not isinstance(rois, np.ndarray) else rois
    if arr.dtype == object and arr.size == 1 and not isinstance(arr.ravel()[0], Mapping):
        arr = np.asarray(arr.ravel()[0], dtype=object)
    return [MatStruct(s) for s in np.asarray(arr, dtype=object).ravel(order="F")]


def _strip_activity(rois) -> np.ndarray:
    """ROIs without activity fields and without the four corner ROIs calc_widefield_act adds."""
    items = _roi_items(rois)
    names = [str(s.get("name", "")) for s in items]
    if len(items) >= 4 and tuple(names[-4:]) == _CORNER_NAMES:
        items = items[:-4]
    for s in items:
        for k in ("activity", "activity_ch525", "activity_ch610"):
            s.pop(k, None)
    out = np.empty((1, len(items)), dtype=object)
    for j, s in enumerate(items):
        out[0, j] = s
    return out


def _n_roi_cells(rois) -> int:
    arr = np.asarray(rois, dtype=object) if not isinstance(rois, np.ndarray) else rois
    if arr.dtype == object and arr.size and not isinstance(arr.ravel()[0], Mapping):
        return int(arr.size)
    return 1


def calc_widefield_act_exp(
    site: Site,
    exp_id: int,
    *,
    missing: str = "error",
    overwrite: bool = False,
    chunk_frames: int | None = None,
) -> Path:
    """Calculate the ROI activity of one widefield experiment and append it to its adata.

    Port of the ExpID/adata shell of calliope ``12_Widefield/calc_widefield_act.m`` around
    :func:`calliopy.widefield.calc_widefield_act` and
    :func:`calliopy.widefield.save_calc_widefield_act_results`:

    1. ``ROIs`` of the adata file; nothing is done when every ROI cell already has
       ``activity`` (or ``activity_ch525``) (MATLAB: "ROI activity already calculated");
    2. one channel (ROIs with ``indices``): ``registration_parameters`` and
       ``first_frame``; two channels (``indices_ch525``): ``first_frame_ch525`` /
       ``first_frame_ch610`` and ``registration_parameters_ch525`` / ``_ch610``;
    3. full-frame data (``.wid``; two channels ``_ch525`` / ``_ch610``), or trace imaging
       when the ExpLog lists ``.roi`` files (``ROIs`` from the ``.roi`` traces, plus
       ``ROIs_wid`` when every ``.wid`` file is present);
    4. the result is appended to the adata file with MATLAB's variable names.

    Parameters
    ----------
    site : Site
        Data locations and ExpLog; the adata file is read and written under
        ``site.adata_dir``.
    exp_id : int
        Experiment ID.
    missing : {'error', 'skip'}
        ``'error'`` (MATLAB): raise when a data file (``.wid`` per channel, or ``.roi``) of
        any stack is absent. ``'skip'``: use the stacks that are present (see Notes).
    overwrite : bool, default False
        Recalculate when activity is already stored: the stored activity fields and the
        four corner ROIs that an earlier run appended are removed first. MATLAB has no such
        option (it always returns).
    chunk_frames : int, optional
        Frames read at a time from a ``.wid`` file (default about 32 MB).

    Returns
    -------
    pathlib.Path
        The adata file.

    Raises
    ------
    FileNotFoundError
        No adata file, or absent stacks with ``missing='error'``.
    LookupError
        The adata file has no ``ROIs`` (MATLAB printed and returned).
    ValueError
        Several ROI cells (MATLAB ``error``), and the cases of
        :func:`calliopy.widefield.calc_widefield_act`.

    Notes
    -----
    A partial result (``missing='skip'``) holds, for every ROI, the activity of the present
    stacks concatenated in ExpLog order (fewer rows than MATLAB's), and in the ``.roi``
    modes ``meta_info`` of the present ``.roi`` files (``file_id`` = position in the full
    stack list). Which ``.roi`` mode is used follows MATLAB: ``ROIs_wid`` only when every
    listed ``.wid`` file exists.

    Differences from MATLAB: no ROIs raises :class:`LookupError` (MATLAB printed and
    returned); ``overwrite`` is new; the differences of
    :func:`calliopy.widefield.calc_widefield_act` apply.
    """
    _check_missing(missing)
    exp_id = int(exp_id)
    path = site.adata_path(exp_id)
    if not path.is_file():
        raise FileNotFoundError(
            f"experiment {exp_id}: found no Adata file - register data and select ROIs first")
    before = file_state(path)
    got = _load_variables(path, ["ROIs"])
    if "ROIs" not in got:
        raise LookupError(f"ExpID {exp_id} does not have ROIs")
    rois = got["ROIs"]
    if _n_roi_cells(rois) > 1:
        raise ValueError("Can't deal with several types of ROIs yet")
    items = _roi_items(rois)
    calculated = bool(items) and ("activity" in items[0] or "activity_ch525" in items[0])
    if calculated and not overwrite:
        log.info("ExpID %d: ROI activity already calculated", exp_id)
        return path
    if calculated:
        rois = _strip_activity(rois)
        items = _roi_items(rois)
    if not items:
        raise ValueError("ROIs is empty")
    is1ch = "indices" in items[0]
    is2ch = "indices_ch525" in items[0]

    info = site.exp_info(exp_id)
    if is1ch:
        v = _load_variables(path, ["registration_parameters", "first_frame"])
        if "first_frame" not in v:
            raise KeyError(f"{path.name} has no first_frame")
        frame_size = np.asarray(v["first_frame"]).shape
        regp = {"registration_parameters": v.get("registration_parameters")}
        frame_size_ch610 = None
    elif is2ch:
        names = [f"registration_parameters{e}" for e in _TWO_CHANNELS]
        v = _load_variables(path, ["first_frame_ch525", "first_frame_ch610", *names])
        frame_size = np.asarray(v["first_frame_ch525"]).shape
        frame_size_ch610 = np.asarray(v["first_frame_ch610"]).shape
        regp = {n: v.get(n) for n in names}
    else:
        raise ValueError("ROIs have neither 'indices' nor 'indices_ch525'")

    if missing == "error":
        site.check_raw_files(exp_id)
    kwargs: dict[str, Any] = {}
    if "roi_fnames" in info:
        roi = _as_list(info["roi_fnames"])
        kept = _present(roi, exp_id, ".roi", missing)
        kwargs["roi_fnames"] = [roi[i] for i in kept]
        kwargs["wid_fnames"] = _as_list(info.get("wid_fnames"))  # mode 2 only if all exist
    elif is1ch:
        wid = _as_list(info.get("wid_fnames"))
        kept = _present(wid, exp_id, ".wid", missing)
        kwargs["wid_fnames"] = [wid[i] for i in kept]
    else:
        lists = {e: _as_list(info.get("wid_fnames" + e)) for e in _TWO_CHANNELS}
        kept_per = {e: _present(p, exp_id, f"wid{e}", missing) for e, p in lists.items()}
        kept = sorted(set.intersection(*(set(k) for k in kept_per.values())))
        for e in _TWO_CHANNELS:
            kwargs["wid_fnames" + e] = [lists[e][i] for i in kept]
    result = calc_widefield_act(rois, frame_size, frame_size_ch610=frame_size_ch610,
                                chunk_frames=chunk_frames, **regp, **kwargs)
    for name in ("meta_info", "meta_info_ch610"):
        if name in result:
            result[name] = _remap_file_id(result[name], kept)
    check_unchanged(path, before)
    save_calc_widefield_act_results(path, result)
    log.info("ExpID %d: ROI activity saved (%s)", exp_id, path.name)
    return path


# ======================================================================================
# wid_adata_check.m
# ======================================================================================


def _stack_frames(path: str) -> int:
    """Number of frames of a .wid file (from its size and the first frame's header)."""
    with open(path, "rb") as fh:
        h, w = struct.unpack("<HH", fh.read(4))
    return os.path.getsize(path) // (4 + 2 * int(h) * int(w))


def _truncate_activity(rois, n_frames: int, fields: Sequence[str]) -> np.ndarray:
    items = _roi_items(rois)
    for s in items:
        for k in fields:
            if k in s:
                a = np.asarray(s[k])
                if a.size:
                    s[k] = a.reshape(-1, 1)[:n_frames]
    out = np.empty((1, len(items)), dtype=object)
    for j, s in enumerate(items):
        out[0, j] = s
    return out


def wid_adata_check_exp(
    site: Site,
    exp_id: int,
    *,
    missing: str = "error",
    site_adata_dir=None,
    img_similarity: float | None = None,
    rng=None,
    chunk_frames: int | None = None,
) -> Path:
    """Check the stored ROI activity and registration of one widefield experiment.

    Port of the ExpID/adata shell of calliope ``12_Widefield/wid_adata_check.m`` around
    :func:`calliopy.widefield.wid_adata_check` and
    :func:`calliopy.widefield.save_wid_adata_check_results`: reads ``ROIs``,
    ``first_frame`` and ``tform`` (two channels: ``_ch525`` / ``_ch610``) from the adata
    file, the site's first frame(s) from the site's adata (unless the experiment is its own
    site), recomputes the mean ROI trace from the ``.wid`` files and saves ``check_raw``
    (``passed``, ``img_similarity``, ``act_similarity``) into the adata file.

    The ExpLog raw-data-status update that MATLAB makes (``update_raw_data_status``) is
    NOT done: the ExpLog database is read-only here. For the same reason MATLAB's skip of
    experiments whose ExpLog ``rawdatastatus`` is already set is not done either: the check
    always runs and replaces a stored ``check_raw``.

    Parameters
    ----------
    site : Site
        Data locations and ExpLog; the adata file is read and written under
        ``site.adata_dir``.
    exp_id : int
        Experiment ID.
    missing : {'error', 'skip'}
        ``'error'`` (MATLAB): raise when a ``.wid`` file of any stack is absent. ``'skip'``:
        only when the present stacks are the first stacks of the experiment; the stored
        activity is cut to their frames before the check (see Notes).
    site_adata_dir : path, optional
        Adata root to read the site's first frame from (default ``site.adata_dir``).
    img_similarity : float, optional
        Use this image similarity instead of computing it. Required for two-colour data
        that is its own site, where MATLAB shows the channel overlay and asks the user
        (``1`` for "y").
    rng
        For the random snippets of the image similarity.
    chunk_frames : int, optional
        Frames read at a time from a ``.wid`` file.

    Returns
    -------
    pathlib.Path
        The adata file.

    Raises
    ------
    FileNotFoundError
        No adata file, absent stacks (``missing='error'``, or not a leading run of stacks
        with ``'skip'``), no site adata.
    LookupError
        No ``ROIs``, or ``ROIs`` not a cell (old data type) (MATLAB printed and skipped).
    ValueError
        Activity not calculated (MATLAB skipped), and the cases of
        :func:`calliopy.widefield.wid_adata_check`.

    Notes
    -----
    A partial check (``missing='skip'``) compares the first frames of the stored activity
    (as many as the present leading stacks have) with the recomputed traces; the saved
    ``check_raw`` then describes those frames only.

    Differences from MATLAB: besides the mean over the ROIs (``act_similarity``), each ROI is compared
    in random frames, with code that *Calculate activity* does not use (``app/_second_look.py``);
    ``rois_wrong`` and ``frames_wrong`` say how many differ; no ExpLog update and no ExpLog-based skip (see above); the
    skips raise; MATLAB transform objects are read with :func:`read_adata_tform`; the
    differences of :func:`calliopy.widefield.wid_adata_check` apply (in particular its image
    similarity is not MATLAB's: identical frames give 1, MATLAB 0.9859).
    """
    return _wid_check(site, exp_id, missing, site_adata_dir, img_similarity, rng, chunk_frames)[0]


def _to_compare(items: list, wid: Any) -> list[tuple]:
    """Per channel the ``.wid`` files, and the pixels and the stored activity of the ROIs."""
    channels = [(f"_{c[-5:]}", files) for c, files in wid.items()] if isinstance(wid, Mapping) else [("", wid)]
    out = []
    for c, files in channels:
        if not all("activity" + c in s for s in items):
            raise ValueError(f"Activity not calculated yet (no ROIs field {'activity' + c!r})")
        _, indices, stored = _second_look.rois_to_compare(items, "indices" + c, "activity" + c)
        if not indices:
            raise ValueError("no ROI activity")
        out.append((files, indices, stored))
    return out


def _wid_check(site: Site, exp_id: int, missing: str = "error", site_adata_dir=None, img_similarity: float | None = None,
               rng=None, chunk_frames: int | None = None) -> tuple[Path, bool]:
    """:func:`wid_adata_check_exp`, also with whether the check passed."""
    _check_missing(missing)
    exp_id = int(exp_id)
    path = site.adata_path(exp_id)
    if not path.is_file():
        raise FileNotFoundError(f"experiment {exp_id}: found no Adata file")
    before = file_state(path)
    got = _load_variables(path, ["ROIs", "first_frame", "first_frame_ch525",
                                 "first_frame_ch610"])
    if "ROIs" not in got:
        raise LookupError(f"experiment {exp_id}: found no ROIs in adata file")
    rois = got["ROIs"]
    cls = _matlab_class(path, "ROIs")
    if cls is not None:
        is_cell = cls == "cell"
    else:  # older MAT-files: scipy gives a cell as an object array of arrays
        is_cell = (isinstance(rois, np.ndarray) and rois.dtype == object and rois.size >= 1
                   and not isinstance(rois.ravel()[0], Mapping))
    if not is_cell:
        raise LookupError(f"experiment {exp_id}: this is an old data type (ROIs is not a cell)")
    is_2ch = "first_frame_ch525" in got
    if missing == "error":
        site.check_raw_files(exp_id)
    info = site.exp_info(exp_id)
    site_id = int(info["site_id"])
    is_site = exp_id == site_id

    if is_2ch:
        lists = {c[1:]: _as_list(info.get("wid_fnames" + c)) for c in _TWO_CHANNELS}
    else:
        lists = {"": _as_list(info.get("wid_fnames"))}
    kept_per = {c: _present(p, exp_id, ".wid", missing) for c, p in lists.items()}
    kept = sorted(set.intersection(*(set(k) for k in kept_per.values())))
    n_total = len(next(iter(lists.values())))
    if len(kept) < n_total:
        if kept != list(range(len(kept))):
            raise FileNotFoundError(
                f"experiment {exp_id}: the present stacks are not the first stacks of the "
                "experiment; their frames cannot be located in the stored activity")
        first_list = next(iter(lists.values()))
        n_frames = sum(_stack_frames(first_list[i]) for i in kept)
        fields = ["activity_ch525", "activity_ch610"] if is_2ch else ["activity"]
        rois = _truncate_activity(rois, n_frames, fields)
        log.warning("experiment %d: partial check on the first %d frames (%d of %d stacks)",
                    exp_id, n_frames, len(kept), n_total)

    first_frame = tform = site_first = None
    if img_similarity is None and not (is_site and not is_2ch):
        if is_2ch:
            first_frame = {c: np.asarray(got["first_frame_" + c]) for c in ("ch525", "ch610")}
            if not is_site:
                tform = {c: read_adata_tform(path, "tform_" + c) for c in ("ch525", "ch610")}
                sff = _site_first_frames(site, exp_id, site_id, info, list(_TWO_CHANNELS),
                                         site_adata_dir)
                site_first = {c[1:]: v for c, v in sff.items()}
        else:
            first_frame = np.asarray(got["first_frame"])
            tform = read_adata_tform(path, "tform")
            site_first = _site_first_frames(site, exp_id, site_id, info, [""], site_adata_dir)
    if is_2ch:
        wid = {c: [lists[c][i] for i in kept] for c in lists}
    else:
        wid = [lists[""][i] for i in kept]
    items = _struct_list(rois)
    found = [_second_look.compare_widefield([_second_look.widefield_file(f) for f in files], indices, stored)
             for files, indices, stored in _to_compare(items, wid)]
    result = wid_adata_check(rois, wid, first_frame=first_frame, tform=tform, site_first_frame=site_first,
                             is_site=is_site, img_similarity=img_similarity, rng=rng, chunk_frames=chunk_frames,
                             act_similarity=min(f.similarity for f in found))
    result["passed"] = np.float64(bool(result["passed"]) and all(f.good for f in found))
    result["rois_wrong"] = np.float64(max(len(f.wrong_rois) for f in found))
    result["frames_wrong"] = np.float64(max(f.wrong_frames for f in found))
    check_unchanged(path, before)
    save_wid_adata_check_results(path, result)
    log.info("ExpID %d: check_raw saved (%s)", exp_id, path.name)
    return path, bool(result["passed"])
