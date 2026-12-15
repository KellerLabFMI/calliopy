"""Tests of calliopy.kalliope.preprocess_owl_exp and the private AVI reader.

Synthetic tests always run. Data-backed tests compare with the adata files MATLAB wrote
(``pipeline`` fixture); by default they use the first frames of each recording, with
CALLIOPY_PIPELINE_FULL=1 the whole recordings.
"""

from __future__ import annotations

import io
import struct

import h5py
import numpy as np
import pytest
import scipy.io

from calliopy.behavior import preprocess_owl, rgb2gray_uint8
from calliopy.behavior._avi import AviFrames
from calliopy.behavior._owl import _largest_blob_centroid
from calliopy.kalliope._behavior import owl_video_path, preprocess_owl_exp

OWL_EXPS = (268936, 269055, 269168, 270884, 270963)
N_QUICK = 300  # frames tracked by the quick data-backed tests


# --------------------------------------------------------------------------- helpers
def _chunk(cid: bytes, data: bytes) -> bytes:
    pad = b"\x00" if len(data) % 2 else b""
    return cid + struct.pack("<I", len(data)) + data + pad


def _list(kind: bytes, body: bytes) -> bytes:
    return b"LIST" + struct.pack("<I", len(body) + 4) + kind + body


def write_avi(path, frames_bytes, width, height, *, fourcc=b"MJPG", rate=60, avix_split=None, bits=24):
    """Minimal AVI writer: one video stream, frames given as encoded chunk bytes.

    ``avix_split``: index of the first frame written into an OpenDML ``RIFF AVIX`` segment.
    """
    n = len(frames_bytes)
    avih = struct.pack("<IIIIIIIIII", 10**6 // rate, 0, 0, 0x10, n, 0, 1, 0, width, height) + bytes(16)
    handler = fourcc if fourcc != b"\x00\x00\x00\x00" else b"DIB "
    strh = b"vids" + handler + struct.pack("<IHHIIIIIIIi", 0, 0, 0, 0, 1, rate, 0, n, 0, 0xFFFFFFFF, 0) + bytes(8)
    strf = struct.pack("<IiiHH4sIiiII", 40, width, height, 1, bits, fourcc, 0, 0, 0, 0, 0)
    hdrl = _list(b"hdrl", _chunk(b"avih", avih) + _list(b"strl", _chunk(b"strh", strh) + _chunk(b"strf", strf)))
    split = n if avix_split is None else avix_split
    movi1 = _list(b"movi", b"".join(_chunk(b"00dc", f) for f in frames_bytes[:split]))
    body = b"AVI " + hdrl + _chunk(b"JUNK", b"\x00" * 6) + movi1
    out = b"RIFF" + struct.pack("<I", len(body)) + body
    if split < n:
        movi2 = _list(b"movi", b"".join(_chunk(b"00dc", f) for f in frames_bytes[split:]))
        body2 = b"AVIX" + movi2
        out += b"RIFF" + struct.pack("<I", len(body2)) + body2
    with open(path, "wb") as f:
        f.write(out)


def jpeg_bytes(img: np.ndarray) -> bytes:
    import matplotlib.image

    buf = io.BytesIO()
    matplotlib.image.imsave(buf, img, format="jpeg")
    return buf.getvalue()


def decode_jpeg_reference(buf: bytes) -> np.ndarray:
    import matplotlib.image

    return np.asarray(matplotlib.image.imread(io.BytesIO(buf), format="jpeg"))[:, :, :3]


def dib_bytes(img: np.ndarray) -> bytes:
    """Bottom-up BGR rows padded to 4 bytes (uncompressed 24-bit DIB)."""
    h, w, _ = img.shape
    stride = (w * 3 + 3) // 4 * 4
    rows = np.zeros((h, stride), dtype=np.uint8)
    rows[:, : w * 3] = img[::-1, :, ::-1].reshape(h, w * 3)
    return rows.tobytes()


def moving_mouse(n_frames=40, h=60, w=80, seed=0):
    """Bright arena with a dark 8x10 'mouse' moving right; RGB uint8 (h, w, 3, n)."""
    rng = np.random.default_rng(seed)
    v = np.full((h, w, 3, n_frames), 200, dtype=np.uint8)
    v += rng.integers(0, 5, size=v.shape, dtype=np.uint8)
    for k in range(n_frames):
        if k % 13 == 5:
            continue  # mouse invisible: NaN expected
        c = 5 + k
        v[20:28, c : c + 10, :, k] = 40
    return v


class StubSite:
    """The three things preprocess_owl_exp uses from a Site."""

    def __init__(self, raw, adata, user="u1", mouse="m1"):
        self.raw_data_dir = raw
        self.adata_dir = adata
        self._info = {"userID": user, "mouse_id": mouse}

    def exp_info(self, exp_id):
        return dict(self._info)


def _read_owl(path) -> dict:
    """``owl`` of an adata file written by calliopy, as plain numpy (v7.3 file)."""
    out = {}
    with h5py.File(path, "r") as f:
        g = f["owl"]
        for k in ("median_frame", "first_frame", "last_frame"):
            out[k] = g[k][()].T
        out["mouse_x"] = g["KP"]["mouse_x"][()].T
        out["mouse_y"] = g["KP"]["mouse_y"][()].T
    return out


# --------------------------------------------------------------------------- MATLAB table columns
def _v7_mcos_cells(path) -> list:
    from scipy.io.matlab._mio5 import MatFile5Reader

    raw = scipy.io.loadmat(path)["__function_workspace__"].tobytes()
    header = b" " * 116 + b"\x00" * 8 + b"\x00\x01" + raw[2:4]
    rd = MatFile5Reader(io.BytesIO(header + raw[8:]), struct_as_record=True, squeeze_me=False)
    rd.initialize_read()
    rd.mat_stream.seek(128)
    hdr, _next = rd.read_var_header()
    ws = rd.read_var_array(hdr, process=True)
    cells = ws[0, 0]["MCOS"][0]["arr"].ravel(order="F")
    out = []
    for c in cells:
        if isinstance(c, np.ndarray) and c.dtype == object:
            items = []
            for x in c.ravel(order="F"):
                x = np.asarray(x)
                items.append(str(x.ravel()[0]) if x.dtype.kind == "U" and x.size else x)
            out.append(items)
        else:
            out.append(c)
    return out


def _v73_mcos_cells(path) -> list:
    out = []
    with h5py.File(path, "r") as f:

        def conv(o):
            if isinstance(o, h5py.Group):
                return None
            cls = o.attrs.get("MATLAB_class", b"")
            cls = cls.decode() if isinstance(cls, bytes) else str(cls)
            if cls == "cell":
                return [conv(f[r]) for r in o[()].ravel()] if o.dtype == object else []
            if cls == "char":
                return "".join(map(chr, o[()].ravel()))
            return o[()].T

        for r in f["#subsystem#"]["MCOS"][()].ravel():
            out.append(conv(f[r]))
    return out


def matlab_table_columns(path, names=("mouse_x", "mouse_y")) -> dict:
    """Columns of a MATLAB ``table`` with variables ``names`` stored in a MAT-file.

    Neither scipy nor calliopy decode MATLAB tables; their data sit in the MCOS subsystem
    as a cell of columns preceded, a few cells later, by the cell of variable names.
    """
    with open(path, "rb") as fh:
        v73 = fh.read(10) == b"MATLAB 7.3"
    cells = _v73_mcos_cells(path) if v73 else _v7_mcos_cells(path)
    for i, c in enumerate(cells):
        is_names = isinstance(c, list) and all(isinstance(x, str) for x in c)
        if is_names and c == list(names):
            for j in range(i - 1, -1, -1):
                cand = cells[j]
                if (
                    isinstance(cand, list)
                    and len(cand) == len(names)
                    and all(isinstance(x, np.ndarray) and x.dtype == np.float64 for x in cand)
                ):
                    return {n: np.asarray(x, dtype=np.float64).reshape(-1, 1) for n, x in zip(names, cand, strict=True)}
    raise LookupError(f"no table with variables {names} in {path.name}")


# =========================================================================== synthetic
class TestAviReader:
    def test_mjpeg_frames_and_avix(self, tmp_path):
        rng = np.random.default_rng(1)
        imgs = [rng.integers(0, 256, (24, 33, 3), dtype=np.uint8) for _ in range(5)]
        enc = [jpeg_bytes(im) for im in imgs]
        p = tmp_path / "v.avi"
        write_avi(p, enc, 33, 24, avix_split=3)
        av = AviFrames(p)
        assert av.shape == (24, 33, 3, 5)
        assert av.fourcc == b"MJPG"
        assert av.frame_rate == 60.0
        for k in range(5):
            np.testing.assert_array_equal(av.frame(k), decode_jpeg_reference(enc[k]))
            np.testing.assert_array_equal(av[:, :, :, k], av.frame(k))
        got = list(av.iter_frames(1, 4))
        assert len(got) == 3
        np.testing.assert_array_equal(got[2], decode_jpeg_reference(enc[3]))
        np.testing.assert_array_equal(av.frame(-1), av.frame(4))

    def test_uncompressed_dib_exact(self, tmp_path):
        rng = np.random.default_rng(2)
        imgs = [rng.integers(0, 256, (7, 5, 3), dtype=np.uint8) for _ in range(3)]  # odd width: row padding
        p = tmp_path / "u.avi"
        write_avi(p, [dib_bytes(im) for im in imgs], 5, 7, fourcc=b"\x00\x00\x00\x00", rate=30)
        av = AviFrames(p)
        assert av.shape == (7, 5, 3, 3)
        assert av.frame_rate == 30.0
        for k in range(3):
            np.testing.assert_array_equal(av.frame(k), imgs[k])

    def test_empty_chunk_repeats_previous_frame(self, tmp_path):
        imgs = [np.full((4, 4, 3), v, dtype=np.uint8) for v in (10, 20)]
        p = tmp_path / "d.avi"
        write_avi(p, [dib_bytes(imgs[0]), b"", dib_bytes(imgs[1])], 4, 4, fourcc=b"\x00\x00\x00\x00")
        av = AviFrames(p)
        assert av.shape[3] == 3
        np.testing.assert_array_equal(av.frame(1), imgs[0])
        np.testing.assert_array_equal(list(av.iter_frames())[1], imgs[0])

    def test_errors(self, tmp_path):
        p = tmp_path / "x.avi"
        p.write_bytes(b"RIFF\x04\x00\x00\x00WAVE")
        with pytest.raises(ValueError):
            AviFrames(p)
        q = tmp_path / "h264.avi"
        write_avi(q, [b"\x00" * 10], 4, 4, fourcc=b"H264")
        with pytest.raises(NotImplementedError):
            AviFrames(q)
        r = tmp_path / "ok.avi"
        write_avi(r, [dib_bytes(np.zeros((4, 4, 3), np.uint8))], 4, 4, fourcc=b"\x00\x00\x00\x00")
        with pytest.raises(IndexError):
            AviFrames(r).frame(1)
        with pytest.raises(TypeError):
            AviFrames(r)[0]


def test_centroid_is_mean_of_one_based_coordinates():
    """Regression: MATLAB's centroid is (sum of 1-based coordinates) / n.

    A 3x2 block at column 1 plus one pixel below it: columns 1,1,1,2,2,2,1 (0-based),
    for which mean(0-based) + 1 differs from mean(1-based) in the last bit.
    """
    mask = np.zeros((6, 6), dtype=bool)
    mask[1:4, 1:3] = True
    mask[4, 1] = True
    cols1 = np.array([2, 2, 2, 3, 3, 3, 2], dtype=np.float64)
    assert cols1.sum() / 7 != (cols1 - 1).mean() + 1  # the case is a real one
    x, y = _largest_blob_centroid(mask, 1)
    assert x == cols1.sum() / 7
    assert y == np.array([2, 3, 4, 2, 3, 4, 5]).sum() / 7


class TestPreprocessOwlExp:
    def test_frames_argument_writes_adata(self, tmp_path):
        v = moving_mouse()
        site = StubSite(tmp_path / "raw", tmp_path / "adata")
        path = preprocess_owl_exp(site, 1234, frames=v)
        assert path == tmp_path / "adata" / "u1" / "m1" / "Adata-S1-T1234.mat"
        got = _read_owl(path)
        want = preprocess_owl(v)["owl"]
        np.testing.assert_array_equal(got["median_frame"], want["median_frame"])
        np.testing.assert_array_equal(got["first_frame"], v[:, :, :, 0])
        np.testing.assert_array_equal(got["last_frame"], rgb2gray_uint8(v[:, :, :, -1]))
        np.testing.assert_array_equal(got["mouse_x"], want["KP"]["mouse_x"])
        np.testing.assert_array_equal(got["mouse_y"], want["KP"]["mouse_y"])
        assert got["mouse_x"].shape == (40, 1)
        assert np.isnan(got["mouse_x"][5, 0]) and np.isnan(got["mouse_y"][18, 0])
        # 8x10 block at rows 20..27, columns 5+k .. 14+k (0-based) -> 1-based centre
        assert got["mouse_x"][0, 0] == 5 + 4.5 + 1
        assert got["mouse_y"][3, 0] == 20 + 3.5 + 1

    def test_existing_adata_is_skipped(self, tmp_path):
        site = StubSite(tmp_path / "raw", tmp_path / "adata")
        first = preprocess_owl_exp(site, 77, frames=moving_mouse(n_frames=6))
        stamp = first.stat().st_mtime_ns
        again = preprocess_owl_exp(site, 77, frames=moving_mouse(n_frames=9))
        assert again == first
        assert first.stat().st_mtime_ns == stamp
        # MATLAB find_adata_file also accepts any file whose name holds the ExpID
        other = tmp_path / "adata" / "u1" / "m1" / "sub"
        other.mkdir()
        (other / "Adata-S1-T88_old.mat").write_bytes(b"")
        assert preprocess_owl_exp(site, 88, frames=moving_mouse(n_frames=6)).name == "Adata-S1-T88_old.mat"

    def test_missing_video(self, tmp_path):
        site = StubSite(tmp_path / "raw", tmp_path / "adata")
        with pytest.raises(FileNotFoundError):
            preprocess_owl_exp(site, 5)
        assert preprocess_owl_exp(site, 5, missing="skip") is None
        assert not (tmp_path / "adata").exists()
        with pytest.raises(ValueError):
            preprocess_owl_exp(site, 5, missing="ignore")

    def test_reads_avi_file(self, tmp_path):
        v = moving_mouse(n_frames=12, h=24, w=40)
        v[8:12, 10:16, :, :] = 30  # a still dark object too
        raw = tmp_path / "raw" / "u1" / "m1"
        raw.mkdir(parents=True)
        h, w = v.shape[:2]
        chunks = [dib_bytes(v[:, :, :, k]) for k in range(12)]
        write_avi(raw / "S1-T42_owl.avi", chunks, w, h, fourcc=b"\x00\x00\x00\x00")
        site = StubSite(tmp_path / "raw", tmp_path / "adata")
        assert owl_video_path(site, 42) == raw / "S1-T42_owl.avi"
        path = preprocess_owl_exp(site, 42)
        got = _read_owl(path)
        want = preprocess_owl(v)["owl"]
        np.testing.assert_array_equal(got["mouse_x"], want["KP"]["mouse_x"])
        np.testing.assert_array_equal(got["median_frame"], want["median_frame"])
        np.testing.assert_array_equal(got["first_frame"], v[:, :, :, 0])


def test_matlab_table_columns_v7(tmp_path):
    """The table helper on a v7 file without MATLAB objects raises LookupError."""
    p = tmp_path / "t.mat"
    scipy.io.savemat(p, {"a": np.zeros((2, 2))})
    with pytest.raises(LookupError):
        matlab_table_columns(p)


# =========================================================================== data-backed
def _ref(pipeline, exp_id):
    pipeline.need(exp_id, "_owl.avi")
    from adata_compare import load_any_mat

    ref_path = pipeline.ref.adata_path(exp_id)
    owl = load_any_mat(ref_path, variables=["owl"])["owl"]
    return ref_path, owl, AviFrames(owl_video_path(pipeline.ref, exp_id))


@pytest.mark.filterwarnings("ignore:MATLAB table objects")
@pytest.mark.parametrize("exp_id", OWL_EXPS)
def test_decoding_and_background_match_matlab(pipeline, exp_id):
    """Frame count, first frame (RGB), last frame (grey) and median background: identical."""
    from calliopy._matlab import linspace, matlab_cast, mround

    ref_path, owl, av = _ref(pipeline, exp_id)
    n = av.shape[3]
    kp = matlab_table_columns(ref_path)
    assert kp["mouse_x"].shape == (n, 1)
    np.testing.assert_array_equal(av.frame(0), np.asarray(owl["first_frame"]))
    np.testing.assert_array_equal(rgb2gray_uint8(av.frame(n - 1)), np.asarray(owl["last_frame"]))
    idx = np.floor(linspace(1, n, 50)).astype(np.int64) - 1
    stack = np.stack([rgb2gray_uint8(av.frame(int(k))) for k in idx], axis=2)
    med = matlab_cast(mround(np.median(stack.astype(np.float64), axis=2)), np.uint8)
    np.testing.assert_array_equal(med, np.asarray(owl["median_frame"]))


@pytest.mark.filterwarnings("ignore:MATLAB table objects")
@pytest.mark.parametrize("exp_id", OWL_EXPS)
def test_tracking_with_matlab_background(pipeline, exp_id):
    """Step test: tracking fed with MATLAB's median_frame gives MATLAB's KP exactly."""
    ref_path, owl, av = _ref(pipeline, exp_id)
    kp = matlab_table_columns(ref_path)
    stop = av.shape[3] if pipeline.full else N_QUICK
    bg = np.asarray(owl["median_frame"]).astype(np.int16)
    xs = np.full(stop, np.nan)
    ys = np.full(stop, np.nan)
    for k, frame in enumerate(av.iter_frames(0, stop)):
        c = _largest_blob_centroid((bg - rgb2gray_uint8(frame).astype(np.int16)) > 20, 50)
        if c is not None:
            xs[k], ys[k] = c
    np.testing.assert_array_equal(xs, kp["mouse_x"][:stop, 0])
    np.testing.assert_array_equal(ys, kp["mouse_y"][:stop, 0])


def test_existing_matlab_adata_is_skipped(pipeline):
    """On the MATLAB adata folder the wrapper skips (MATLAB: 'Adata file already exists')."""
    exp_id = OWL_EXPS[0]
    pipeline.need(exp_id, "_owl.avi")
    ref_path = pipeline.ref.adata_path(exp_id)
    stamp = ref_path.stat().st_mtime_ns
    assert preprocess_owl_exp(pipeline.ref, exp_id) == ref_path
    assert ref_path.stat().st_mtime_ns == stamp


@pytest.mark.filterwarnings("ignore:MATLAB table objects")
@pytest.mark.parametrize("exp_id", OWL_EXPS)
def test_end_to_end_matches_matlab(pipeline, exp_id, tmp_path):
    """Chain test: raw video -> adata through preprocess_owl_exp, every field of owl.

    Whole recordings only (about 30 minutes each): run with CALLIOPY_PIPELINE_FULL=1.
    """
    if not pipeline.full:
        pytest.skip("whole-recording test: set CALLIOPY_PIPELINE_FULL=1")
    ref_path, owl, _av = _ref(pipeline, exp_id)
    path = preprocess_owl_exp(pipeline.site(tmp_path), exp_id)
    got = _read_owl(path)
    kp = matlab_table_columns(ref_path)
    for k in ("median_frame", "first_frame", "last_frame"):
        assert got[k].dtype == np.uint8
        np.testing.assert_array_equal(got[k], np.asarray(owl[k]))
    np.testing.assert_array_equal(got["mouse_x"], kp["mouse_x"])
    np.testing.assert_array_equal(got["mouse_y"], kp["mouse_y"])
