"""calliopy HDF5 files: they give back what a MAT-file with the same variables gives back."""

import subprocess
import sys

import h5py
import numpy as np
import pytest
from scipy import sparse

from calliopy.io import (
    MatFile,
    MatlabObject,
    MatStruct,
    WritableAdata,
    adata_file_path,
    delete_mat_variables,
    load_adata,
    load_mat,
    load_metafile,
    load_metafile_records,
    metafile_info,
    read_history,
    save_h5,
    save_mat,
    update_mat,
)


def same(a, b, where="") -> None:
    """The same types, shapes, field order and values."""
    assert type(a) is type(b), (where, type(a), type(b))
    if isinstance(a, dict):
        assert list(a) == list(b), where
        for k in a:
            same(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, np.ndarray):
        assert (a.dtype, a.shape) == (b.dtype, b.shape), (where, a.dtype, a.shape, b.dtype, b.shape)
        if a.dtype == object:
            for idx in np.ndindex(a.shape):
                same(a[idx], b[idx], f"{where}{idx}")
        else:
            np.testing.assert_array_equal(a, b, where)
    elif sparse.issparse(a):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a.toarray(), b.toarray())
    else:
        np.testing.assert_equal(a, b, where)


def objects(shape, values):
    out = np.empty(len(values), dtype=object)
    for i, v in enumerate(values):
        out[i] = v
    return out.reshape(shape)


def rois(n, frames=50, seed=0):
    rng = np.random.default_rng(seed)
    return objects((1, n), [MatStruct(activity=rng.random((1, frames)).astype(np.float32), indices=np.arange(1.0, k + 3).reshape(-1, 1),
                                      type="cell" if k % 2 else "", shift=np.zeros((1, 2)), name=f"ROI {k} µ")
                            for k in range(n)])


RNG = np.random.default_rng(1)
VALUES = {
    **{t: RNG.integers(0, 100, (3, 4)).astype(t) for t in ("i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8")},
    "scalar": 3.5, "integer": 7, "true": True, "single": np.float32(2.5), "one": np.ones((1, 1)), "one_int": np.array([[5]], np.uint16),
    "big_endian": np.arange(4, dtype=">f8"), "fortran": np.asfortranarray(RNG.random((5, 3))), "stack": RNG.random((4, 5, 6)),
    "row": np.arange(5.0), "column": np.arange(5.0).reshape(-1, 1), "logical": RNG.random((3, 3)) > 0.5, "nan": np.array([[np.nan, np.inf]]),
    "complex": RNG.random((2, 3)) + 1j, "complex64": np.array(1 + 2j, np.complex64),
    "none": None, "empty": np.zeros((0, 3)), "empty_logical": np.zeros((0, 0), bool), "empty_int": np.zeros((1, 0), np.int16),
    "text": "Kalliope", "no_text": "", "umlaut": "Mäuse µm 🐭", "nul": "a\0b",
    "sparse": sparse.csc_array(np.eye(4)), "sparse_logical": sparse.csc_array(np.eye(3) > 0), "sparse_empty": sparse.csc_array((3, 2)),
    "cell_text": ["a", "", "ccc"], "cell_strings": np.array([["a", "b"], ["c", "d"]]), "cell_nul": ["a", "b\0"],
    "cell_same": [np.ones((2, 3)), np.zeros((2, 3))], "cell_ragged": [np.ones((2, 3)), np.zeros((0, 0)), 4.0, np.arange(3.0)],
    "cell_mixed": [np.ones((2, 3)), "a", None, 3, [1.0, "b"], {"x": 1.0}, np.ones((2, 3, 2)), np.float32(1), sparse.csc_array(np.eye(2))],
    "cell_scalars": [1.0, 2.0], "cell_one": [np.ones((3, 4))], "cell_none": [None, None], "cell_logical": [True, False],
    "cell_column": objects((2, 1), ["x", "y"]), "cell_2d": objects((2, 3), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    "cell_complex": [1j, 2 + 1j], "cell_big_endian": [np.arange(3, dtype=">i4"), np.arange(4, dtype=">i4")],
    "cell_empty": [], "object_empty": np.empty((0, 4), object), "cell_of_structs": [{"a": 1.0}, {"a": 2.0}],
    "cell_of_unlike_structs": [{"a": 1.0}, {"b": 2.0}], "cell_of_empty_structs": [{}, {}],
    "struct": {"z": 1.0, "a": "text", "inner": {"m": np.eye(3), "c": [1.0, "x"]}}, "struct_empty": {},
    "rois": rois(12), "roi": rois(1), "struct_2d": objects((2, 2), [MatStruct(a=float(i), b=str(i)) for i in range(4)]),
    "nested": objects((1, 2), [MatStruct(s={"x": float(i), "t": "u"}, arr=rois(i + 1), c=["p", float(i)]) for i in range(2)]),
    "nested_empty": objects((1, 2), [MatStruct(s={}), MatStruct(s={})]),
}


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("h5")
    save_mat(folder / "a.mat", VALUES)
    save_h5(folder / "a.h5", VALUES)
    return folder / "a.mat", folder / "a.h5"


@pytest.mark.parametrize("squeeze", [True, False])
@pytest.mark.parametrize("name", VALUES)
def test_same_as_a_mat_file(files, name, squeeze):
    mat, h5 = (load_mat(f, name, squeeze_scalars=squeeze)[name] for f in files)
    same(h5, mat, name)


def test_same_info_as_a_mat_file(files):
    with MatFile(files[0]) as mat, MatFile(files[1]) as h5:
        assert h5.keys() == list(VALUES)  # in the order they were given; a MAT-file sorts them
        assert h5.info() == mat.info()


def test_what_was_read_is_written_again(files, tmp_path):
    read = load_mat(files[1])
    save_h5(tmp_path / "b.h5", read)
    for name, value in load_mat(tmp_path / "b.h5").items():
        same(value, read[name], name)


def test_half_a_character(tmp_path):
    save_h5(tmp_path / "a.h5", {"a": "x\ud83d"})
    assert load_mat(tmp_path / "a.h5").a == "x\ud83d"


def test_columns(tmp_path):
    r = rois(100, frames=20000)
    save_h5(tmp_path / "a.h5", {"ROIs": r, "act": np.zeros((818, 30000), np.float32)})
    with h5py.File(tmp_path / "a.h5") as f:
        act = f["ROIs/activity"]
        assert act.shape == (100, 20000) and act.chunks == (32, 8192) and act.compression == "gzip" and act.shuffle
        np.testing.assert_array_equal(act[7], r[0, 7].activity[0])
        at = f["ROIs/indices/offsets"]
        np.testing.assert_array_equal(f["ROIs/indices/values"][at[7]:at[8]], r[0, 7].indices[:, 0])
        assert f["ROIs/name"].asstr()[7] == "ROI 7 µ"
        assert f["act"].shape == (818, 30000) and f["act"].chunks == (32, 8192)


def test_one_object_per_field_not_per_frame(tmp_path):
    save_h5(tmp_path / "a.h5", {"meta_info": objects((5000, 1), [MatStruct(framenumber=float(i), timestamp=i / 100, file_id="a") for i in range(5000)])})
    count = []
    with h5py.File(tmp_path / "a.h5") as f:
        f.visit(count.append)
        assert len(count) == 4 and f["meta_info/timestamp"].shape == (5000,)


@pytest.mark.parametrize("value", [b"x", np.float16(1), np.datetime64("2026-01-01"), MatlabObject("table"), object(), np.zeros(2, "S3")])
def test_refused_values_leave_no_file(tmp_path, value):
    with pytest.raises(TypeError):
        save_h5(tmp_path / "a.h5", {"a": value})
    with pytest.raises(TypeError):
        save_h5(tmp_path / "a.h5", {"a": [1.0, value]})
    assert not list(tmp_path.iterdir())


def test_refused_names_and_unlike_structs(tmp_path):
    for variables in ({"a/b": 1.0}, {"a": {"b c": 1.0}}, {"rd": objects((1, 2), [{"a": 1}, {"b": 1}])}):
        with pytest.raises(ValueError):
            save_h5(tmp_path / "a.h5", variables)
    assert not list(tmp_path.iterdir())


def test_a_file_of_a_newer_calliopy_is_refused(tmp_path):
    save_h5(tmp_path / "a.h5", {"a": 1.0})
    with h5py.File(tmp_path / "a.h5", "r+") as f:
        f.attrs["calliopy_format"] = 99
    for read in (load_mat, load_adata, lambda p: update_mat(p, {"a": 2.0}), lambda p: delete_mat_variables(p, ["a"])):
        with pytest.raises(ValueError, match="newer calliopy"):
            read(tmp_path / "a.h5")


def test_structs_without_fields_as_matlab_saves_them(tmp_path):
    """MATLAB marks ``struct()`` as empty and stores its size, 1 x 1."""
    with h5py.File(tmp_path / "a.mat", "w") as f:
        for name, size in (("one", (1, 1)), ("three", (1, 3)), ("none", (0, 0))):
            f[name] = np.array(size, np.uint64)
            f[name].attrs["MATLAB_class"], f[name].attrs["MATLAB_empty"] = np.bytes_("struct"), np.uint8(1)
    read = load_mat(tmp_path / "a.mat")
    same(read, MatStruct(none=np.empty((0, 0), object), one=MatStruct(), three=objects((1, 3), [MatStruct()] * 3)))
    read["bv"] = objects((1, 2), [MatStruct(), MatStruct()])
    save_h5(tmp_path / "a.h5", read)
    same(MatStruct(sorted(load_mat(tmp_path / "a.h5").items())), MatStruct(sorted(read.items())))


# ------------------------------------------------------------------------------ changes
def test_update_and_delete(tmp_path):
    path = tmp_path / "a.h5"
    save_h5(path, {"a": 1.0, "ROIs": rois(3), "c": "x"})
    update_mat(path, {"ROIs": rois(5, seed=2), "new": [1.0, "b"], "rd": objects((1, 1), [MatStruct(act=np.eye(3))])})
    d = load_mat(path)
    same(d.ROIs, rois(5, seed=2))
    assert (d.a, d.c, set(d)) == (1.0, "x", {"a", "ROIs", "c", "new", "rd"})
    with h5py.File(path) as f:
        assert f["rd/0_0/act"].shape == (3, 3)
    assert delete_mat_variables(path, ["a", "missing", "ROIs"]) == ["a", "ROIs"]
    assert set(load_mat(path)) == {"c", "new", "rd"}


def test_a_failed_update_changes_nothing(tmp_path):
    path = tmp_path / "a.h5"
    save_h5(path, {"a": 1.0, "b": 2.0})
    with pytest.raises(TypeError):
        update_mat(path, {"a": 5.0, "b": b"no"})
    assert load_mat(path) == {"a": 1.0, "b": 2.0}


def test_what_an_interrupted_update_left_is_ignored_and_removed(tmp_path):
    path = tmp_path / "a.h5"
    save_h5(path, {"a": 1.0})
    with h5py.File(path, "r+") as f:
        f.create_group("calliopy_new")["a"] = 9.0
    assert load_mat(path) == {"a": 1.0} and load_adata(path).variables == ("a",)
    update_mat(path, {"b": 2.0})
    assert load_mat(path) == {"a": 1.0, "b": 2.0}
    with h5py.File(path) as f:
        assert set(f) == {"a", "b"}


def test_saving_again_does_not_make_the_file_grow(tmp_path):
    path = tmp_path / "a.h5"
    save_h5(path, {"first_frame": RNG.random((100, 100)), "ROIs": rois(200, frames=5000)})
    size = path.stat().st_size
    for seed in range(6):
        update_mat(path, {"ROIs": rois(200, frames=5000, seed=seed)})
    assert path.stat().st_size < 2.3 * size  # old and new are in the file at the same time


# ------------------------------------------------------------------------------ adata files
def test_new_adata_are_h5_and_old_ones_stay_mat(tmp_path):
    folder = tmp_path / "user" / "mouse"
    folder.mkdir(parents=True)
    path = adata_file_path(tmp_path, "user", "mouse", 5)
    assert path == folder / "Adata-S1-T5.h5"
    save_mat(folder / "Adata-S1-T5.mat", {"dx": 1.0})
    assert adata_file_path(tmp_path, "user", "mouse", 5) == folder / "Adata-S1-T5.mat"
    save_h5(path, {"dx": 2.0})
    assert adata_file_path(tmp_path, "user", "mouse", 5) == path


@pytest.mark.parametrize("ending", ["h5", "mat"])
def test_writable_adata(tmp_path, ending):
    path = tmp_path / f"Adata-S1-T5.{ending}"
    ad = WritableAdata.create(path)
    ad.add_variable(dx=np.arange(4.0), fnames=["a", "b"])
    ad.save_changes()
    ad = WritableAdata(path)
    assert (ad.exp_id, ad.type) == (5, "2p")
    ad.dx = np.arange(5.0)
    ad.add_variable(ROIs=rois(2))
    ad.save_changes()
    ad = load_adata(path)
    assert ad.dx.shape == (1, 5) and list(ad.fnames.flat) == ["a", "b"] and len(read_history(path)) == 2
    with h5py.File(path) as f:
        assert ("calliopy_format" in f.attrs) == (ending == "h5")


# ------------------------------------------------------------------------------ metafiles
def proj_meta(n_sites=2, layers=2, exps=11):
    def record(i):
        return MatStruct(act=np.full((3, 10), float(i), np.float32), comments=["a", "b"], ROIinfo=rois(3), drug="none")
    return objects((1, n_sites), [MatStruct(animal=f"M{s}", ExpGroup=np.arange(float(exps)),
                                            rd=objects((layers, exps), [record(100 * s + i) for i in range(layers * exps)]))
                                  for s in range(n_sites)])


@pytest.mark.parametrize("given", [proj_meta(), proj_meta(1, 1, 1), proj_meta(1, 1, 1)[0, 0], proj_meta(12, 1, 1),
                                   MatStruct(animal="M", rd=MatStruct(act=np.eye(3), drug="x")), MatStruct(animal="M", rd=None),
                                   objects((1, 2), [MatStruct(animal="M"), MatStruct(animal="N")])])
def test_metafile_same_as_mat(tmp_path, given):
    paths = tmp_path / "a.mat", tmp_path / "a.h5"
    save_mat(paths[0], {"proj_meta": given})
    save_h5(paths[1], {"proj_meta": given})
    for rd_fields in (None, "act", ["drug", "act"], ()):
        mat, h5 = (load_metafile(p, rd_fields=rd_fields) for p in paths)
        same(h5, mat)
    mat, h5 = map(metafile_info, paths)
    for a, b in zip(h5, mat, strict=True):
        same(a, b)
    has_records = [i for i, s in enumerate(h5) if s.rd_fields]
    for fields in (None, ["act"]):
        for i in has_records:
            last = tuple(n - 1 for n in h5[i].rd_size)
            mat, h5r = (load_metafile_records(p, [(i, *last), (i, 0, 0)], rd_fields=fields) for p in paths)
            for a, b in zip(h5r, mat, strict=True):
                same(a, b)
    for p in paths:
        with pytest.raises(IndexError):
            load_metafile_records(p, [(0, 50, 50)])
        with pytest.raises(IndexError):
            load_metafile_records(p, [(50, 0, 0)])
        if has_records:
            with pytest.raises(KeyError):
                load_metafile_records(p, [(0, 0, 0)], rd_fields=["nothing"])


def test_metafile_layout(tmp_path):
    save_h5(tmp_path / "a.h5", {"proj_meta": proj_meta()})
    with h5py.File(tmp_path / "a.h5") as f:
        assert f["proj_meta/0_1/rd/1_10/act"][0, 0] == 100 + 21
        assert f["proj_meta/0_0/animal"].asstr()[()] == "M0"


def test_read_without_calliopy(tmp_path):
    """The example of docs/file_format.md."""
    save_h5(tmp_path / "a.h5", {"proj_meta": proj_meta(), "ROIs": rois(3)})
    text = (__import__("pathlib").Path(__file__).parents[1] / "docs" / "file_format.md").read_text(encoding="utf-8")
    code = text.split("```python\n")[1].split("```")[0]
    done = subprocess.run([sys.executable, "-c", code.replace("FILE", str(tmp_path / "a.h5").replace("\\", "/"))],
                          capture_output=True, text=True, check=False, timeout=60)
    assert done.returncode == 0 and done.stdout.split() == ["(3,", "10)", "50", "3"], done.stderr


@pytest.mark.parametrize("save", [save_h5, save_mat])
@pytest.mark.parametrize("n", [1, 3])
def test_the_activity_of_rois_can_be_left_out(tmp_path, save, n):
    from calliopy.io._mat import load_without

    def cell(activity):
        rois, out = np.empty((1, n), dtype=object), np.empty((1, 1), dtype=object)
        for i in range(n):
            rois[0, i] = MatStruct(indices=np.arange(3.0 + i)[:, None], name="a", activity=activity, activity_fissa_corrected=np.zeros((0, 0)))
        out[0, 0] = rois
        return out

    for activity, has in ((np.ones((5, 1)), {"activity"}), (np.zeros((0, 0)), set())):
        path = tmp_path / f"{len(has)}.dat"
        save(path, {"ROIs": cell(activity)})
        value, skipped = load_without(path, "ROIs", lambda f: f.startswith("activity"))
        layer = value.ravel()[0]
        items = [layer] if isinstance(layer, MatStruct) else list(layer.ravel())
        assert skipped == has and len(items) == n
        assert all(set(r) == {"indices", "name"} for r in items) and np.array_equal(items[-1]["indices"].ravel(), np.arange(2.0 + n))
