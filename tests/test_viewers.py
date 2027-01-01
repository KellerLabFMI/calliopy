"""calliopy.viewers without a GUI: sessions, figures and the adata writes (synthetic data).

Ports of StackAligner.m, register_widefield_exp_manual.m,
tpi_alignment_visualize.m and wid_alignment_visualize.m. The helpers that build synthetic
adata files are also used by ``test_viewers_tk.py``.
"""

from __future__ import annotations

import logging

import h5py
import numpy as np
import pytest
import scipy.io
import scipy.ndimage
from matplotlib.figure import Figure

from calliopy.io import MatStruct, delete_mat_variables, load_mat, save_mat
from calliopy.projmeta._struct import struct_array
from calliopy.viewers import (
    AlignmentDecision,
    ManualRegistrationSession,
    StackAlignerSession,
    StackAlignerView,
    manual_registration_inputs,
    manual_registration_matlab_code,
    save_manual_registration,
    set_check_raw_passed,
    tpi_alignment_figures,
    wid_alignment_figures,
)
from calliopy.viewers._common import num2str
from calliopy.widefield import fit_similarity, similarity_matrix, warp_image


class _Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())

    @property
    def text(self) -> str:
        return "\n".join(self.messages)


@pytest.fixture
def viewer_log():
    """Messages of the ``calliopy.viewers`` logger (works without pytest's logging plugin)."""
    lg = logging.getLogger("calliopy.viewers")
    h = _Records()
    old = lg.level
    lg.addHandler(h)
    lg.setLevel(logging.DEBUG)
    yield h
    lg.removeHandler(h)
    lg.setLevel(old)



# ---------------------------------------------------------------------------------------
# StackAligner
# ---------------------------------------------------------------------------------------
def _stacks():
    big = np.arange(20 * 30 * 6, dtype=np.float64).reshape(20, 30, 6)
    ref = big[3:8, 10:14, 2:5].copy()
    return ref, big


def test_stack_aligner_crop_and_keys():
    ref, big = _stacks()
    s = StackAlignerSession(ref, big, (10, 3, 2))
    np.testing.assert_array_equal(s.crop(), ref[:, :, 0])
    s.key_press("right")
    np.testing.assert_array_equal(s.crop(), ref[:, :, 1])
    s.key_press("right")
    s.key_press("right")
    assert s.slice == 2
    s.key_press("left", ["shift"])
    assert s.offset[0] == 9
    s.key_press("right", ["ctrl", "shift"])
    assert s.offset[0] == 19
    s.key_press("down", ["shift"])
    assert s.offset[1] == 4
    s.key_press("up")
    assert s.offset[2] == 3
    s.key_press("down", ["control"])  # ctrl alone: z step stays 1
    assert s.offset[2] == 2
    s.offset[:] = (27, 3, 2)  # crop would leave the stack
    assert np.all(s.crop() == 0)
    assert s.key_press("x") is None
    assert s.key_press("enter") == "done" and s.done
    assert s.message() == "Layer: 2 | Offset -> X: 27, Y: 3, Z: 2"


def test_stack_aligner_rounding_and_grid():
    ref, big = _stacks()
    s = StackAlignerSession(ref, big, (-0.5, 1.5, 0.4))
    np.testing.assert_array_equal(s.rounded_offset(), [0, 2, 0])  # MATLAB round of 0.5, 2.5, 1.4
    pts = s.grid_points()
    assert pts.shape == (16, 2)
    np.testing.assert_allclose(pts[0], [np.linspace(1, 4, 6)[1] - 1, np.linspace(1, 5, 6)[1] - 1])
    v = StackAlignerView(Figure(), s)
    assert v.title.get_text().startswith("Layer: 0")
    with pytest.raises(ValueError):
        StackAlignerSession(ref, big, (1, 2))


# ---------------------------------------------------------------------------------------
# register_widefield_exp_manual
# ---------------------------------------------------------------------------------------
def _frame(shape=(64, 72), seed=0):
    rng = np.random.default_rng(seed)
    return 100 + 50 * scipy.ndimage.gaussian_filter(rng.standard_normal(shape), 3)


def _rois_cell():
    rois = np.empty((1, 1), dtype=object)
    rois[0, 0] = struct_array([{"indices": np.array([[1.0], [2.0]]), "name": "a"}], (1, 1))
    return rois


def make_wf_adata(path, first_frame, **extra):
    v = {"first_frame": np.asarray(first_frame), "registration_parameters":
         MatStruct(similarity_threshold=0.5, status="FAILED", registration_type="automatic")}
    v.update(extra)
    save_mat(path, v)
    return path


def test_manual_inputs_variants(tmp_path):
    ff = _frame()
    orig = make_wf_adata(tmp_path / "Adata-S1-T100.mat", ff)
    exp = make_wf_adata(tmp_path / "Adata-S1-T105.mat", ff + 1)
    inp = manual_registration_inputs(exp, orig)
    assert inp.rp_string == "" and not inp.is_2ch_origin
    assert (inp.fixed_exp_id, inp.moving_exp_id) == (100, 105)
    np.testing.assert_array_equal(inp.moving, ff + 1)
    with pytest.raises(ValueError, match="origin_adata_path"):
        manual_registration_inputs(exp)
    two = tmp_path / "Adata-S1-T200.mat"
    asym = np.arange(12.0).reshape(3, 4)
    save_mat(two, {"first_frame_ch525": asym, "first_frame_ch610": asym * 2, "tform_ch_map": np.eye(3)})
    inp = manual_registration_inputs(two)
    assert inp.is_2ch_origin and inp.rp_string == "_ch_map"
    np.testing.assert_array_equal(inp.moving, np.fliplr(asym * 2))
    o2 = tmp_path / "Adata-S1-T300.mat"
    save_mat(o2, {"first_frame_ch525": asym, "first_frame_ch610": asym + 7})
    e2 = tmp_path / "Adata-S1-T301.mat"
    save_mat(e2, {"first_frame_ch525": asym, "first_frame_ch610": asym + 9})
    with pytest.raises(ValueError, match="channel"):
        manual_registration_inputs(e2, o2)
    inp = manual_registration_inputs(e2, o2, channel="ch610")
    assert inp.rp_string == "_ch610"
    np.testing.assert_array_equal(inp.fixed, asym + 7)


def test_manual_session_tform_and_save(tmp_path):
    fixed = _frame()
    true = similarity_matrix(1.0, 3.0, (2.0, -1.5))  # moving -> fixed
    moving = warp_image(fixed, np.linalg.inv(true), fixed.shape)
    orig = make_wf_adata(tmp_path / "Adata-S1-T100.mat", fixed)
    exp = make_wf_adata(tmp_path / "Adata-S1-T105.mat", moving, ROIs=_rois_cell(), other=np.arange(4.0))
    inp = manual_registration_inputs(exp, orig)
    s = ManualRegistrationSession(inp.fixed, inp.moving, adata_path=exp, fixed_exp_id=100, moving_exp_id=105)
    assert s.titles() == ("ExpID 100", "ExpID 105")
    with pytest.raises(ValueError, match="four"):
        s.compute_tform()
    mv = np.array([[20.0, 15.0], [50.0, 40.0]])
    fx = mv @ true[:2, :2].T + true[:2, 2]
    s.set_point("fixed", 0, *fx[0])
    s.set_point("fixed", 1, *fx[1])
    s.set_point("moving", 0, *mv[0])
    s.set_point("moving", 1, *mv[1])
    tform, sim = s.compute_tform()
    np.testing.assert_allclose(tform, true, atol=1e-12)
    np.testing.assert_allclose(tform, fit_similarity(mv, fx))
    assert sim > 0.95
    assert s.overlay_stack().shape == fixed.shape + (2,)
    code = s.matlab_commands()
    assert "adata.tform = simtform2d([" in code and "adata.registration_parameters.status = 'SUCCESS';" in code
    assert "adata.save_changes;" in code and "rmfield(adata_s, 'ROIs')" in code
    written = s.save(export_refpoints=True)
    assert written == ["tform", "registration_parameters", "ROIs"]
    np.testing.assert_allclose(s.exported_refpoints, np.vstack([fx, mv]))
    d = load_mat(exp)
    assert "ROIs" not in d
    np.testing.assert_allclose(d["tform"], true, atol=1e-12)
    rp = d["registration_parameters"]
    assert rp["status"] == "SUCCESS" and rp["registration_type"] == "manual"
    assert rp["similarity_threshold"] == 0.5 and np.isclose(rp["similarity"], sim)
    assert rp["fraction_boundary"] == 0.1
    np.testing.assert_array_equal(d["first_frame"], moving)
    np.testing.assert_array_equal(d["other"], [[0.0, 1.0, 2.0, 3.0]])


def test_manual_session_refpoints_and_normalise(tmp_path):
    f = _frame()
    s = ManualRegistrationSession(f, f, normalize_template=True, previous_refpoints=np.arange(8.0).reshape(4, 2))
    assert not np.allclose(s.fixed, f)
    assert np.all(np.isnan(s.refpoints))
    assert s.retrieve_previous()
    np.testing.assert_array_equal(s.refpoints, np.arange(8.0).reshape(4, 2))
    with pytest.raises(ValueError, match="no adata file"):
        s.save()
    assert ManualRegistrationSession.point_slot("3") == ("moving", 0)
    with pytest.raises(ValueError):
        s.set_refpoints(np.zeros((3, 2)))


def test_save_manual_registration_new_struct_suffix(tmp_path):
    p = tmp_path / "Adata-S1-T7.mat"
    save_mat(p, {"first_frame_ch525": np.ones((4, 4))})
    assert save_manual_registration(p, np.eye(3), similarity=0.7, frac_boundary=0.2, rp_string="_ch525") == \
        ["tform_ch525", "registration_parameters_ch525"]
    d = load_mat(p)
    assert list(d["registration_parameters_ch525"].keys()) == \
        ["similarity", "fraction_boundary", "status", "registration_type"]


def test_manual_registration_matlab_code_exact_numbers():
    a = similarity_matrix(1.01, 2.5, (3.25, -1.0))
    code = manual_registration_matlab_code("x/Adata-S1-T5.mat", a, similarity=0.875, frac_boundary=0.1,
                                           rp_string="_ch610")
    lines = code.splitlines()
    assert lines[0] == "adata_fname = 'x/Adata-S1-T5.mat';"
    row = lines[2][lines[2].index("[") + 1: lines[2].index("]")]
    np.testing.assert_array_equal(np.array([[float(v) for v in r.split()] for r in row.split(";")]), a)
    assert lines[2].startswith("adata.tform_ch610 = simtform2d([")
    assert "adata.registration_parameters_ch610.similarity = 0.875;" in lines
    assert "adata.registration_parameters_ch610.registration_type = 'manual';" in lines


def test_delete_mat_variables_cleans_refs(tmp_path):
    p = tmp_path / "a.mat"
    keep = np.empty((1, 2), dtype=object)
    keep[0, 0] = "x"
    keep[0, 1] = np.ones(3)
    save_mat(p, {"ROIs": _rois_cell(), "keep": keep, "v": 1.0})
    with h5py.File(p, "r") as f:
        n_before = len(f["#refs#"])
    assert delete_mat_variables(p, ["ROIs", "absent"]) == ["ROIs"]
    with h5py.File(p, "r") as f:
        assert "ROIs" not in f and len(f["#refs#"]) < n_before
    d = load_mat(p)
    assert d["keep"][0, 0] == "x" and d["v"] == 1.0


# ---------------------------------------------------------------------------------------
# alignment checks
# ---------------------------------------------------------------------------------------
def _layout(path, name):
    """(field, MATLAB class, shape) of every field of a struct variable in a v7.3 file."""
    out = []
    with h5py.File(path, "r") as f:
        g = f[name]
        fields = [n.decode() if isinstance(n, bytes) else str(n)
                  for n in (b"".join(x) for x in g.attrs["MATLAB_fields"])]
        for k in fields:
            obj = g[k]
            out.append((k, obj.attrs["MATLAB_class"], obj.shape if isinstance(obj, h5py.Dataset) else None))
    return out


def test_set_check_raw_passed(tmp_path):
    p = tmp_path / "Adata-S1-T5.mat"
    cr0 = MatStruct(passed=0.0, img_similarity=0.8, act_similarity=np.array([[0.5, 0.95]]), note="x",
                    ok=np.array([[True, False]]), n=np.array([[3]], dtype=np.int32))
    save_mat(p, {"check_raw": cr0, "z": 2.0})
    before = _layout(p, "check_raw")
    cr = set_check_raw_passed(p)
    assert cr["passed"] == 1.0
    assert _layout(p, "check_raw") == before  # same fields, order, classes and sizes
    d = load_mat(p)
    assert d["check_raw"]["passed"] == 1.0 and d["check_raw"]["note"] == "x" and d["z"] == 2.0
    assert d["check_raw"]["n"].dtype == np.int32 and d["check_raw"]["ok"].dtype == bool


def test_alignment_decision(tmp_path):
    p = tmp_path / "Adata-S1-T5.mat"
    save_mat(p, {"check_raw": MatStruct(passed=0.0)})
    d = AlignmentDecision(p, [], exp_id=5)
    assert d.question() == "5 - Do you want to set the status to passed?"
    assert d.decide(False) == 0 and load_mat(p)["check_raw"]["passed"] == 0.0
    assert d.decide(True) == 1 and load_mat(p)["check_raw"]["passed"] == 1.0


def _check_raw():
    return MatStruct(passed=0.0, img_similarity=0.91234, act_similarity=np.array([[0.5, 0.95]]),
                     roi_similarity=0.97)


def test_wid_alignment_figures_single_channel(tmp_path):
    big = _frame((130, 140), 2)
    site = make_wf_adata(tmp_path / "Adata-S1-T10.mat", big)
    exp = make_wf_adata(tmp_path / "Adata-S1-T11.mat", big, check_raw=_check_raw(), tform=np.eye(3))
    dec = wid_alignment_figures(exp, site, rng=np.random.default_rng(0))
    assert [t for t, _ in dec.figures] == ["Widefield Alignment - Single Channel", "Image Similarity Snippets"]
    titles = [ax.get_title() for ax in dec.figures[0][1].axes]
    assert titles == ["siteID 10", "expID 11", "Passed: 0 - img similarity 0.91234 - act similarity 0.5  0.95"]
    assert dec.exp_id == 11 and any(line.startswith("passed: 0") for line in dec.text)
    with pytest.raises(ValueError, match="not checked"):
        wid_alignment_figures(site)


def test_wid_alignment_figures_two_channels(tmp_path):
    a = _frame((20, 24), 3)
    site = tmp_path / "Adata-S1-T10.mat"
    save_mat(site, {"first_frame_ch525": a, "first_frame_ch610": a, "check_raw": _check_raw(),
                    "tform_ch_map": np.eye(3)})
    dec = wid_alignment_figures(site)
    assert [t for t, _ in dec.figures] == ["Widefield Alignment - Channel 525 (Green)"]
    exp = tmp_path / "Adata-S1-T11.mat"
    save_mat(exp, {"first_frame_ch525": a, "first_frame_ch610": a, "check_raw": _check_raw()})
    with pytest.raises(ValueError, match="tforms="):
        wid_alignment_figures(exp, site)
    dec = wid_alignment_figures(exp, site, tforms={"tform_ch525": np.eye(3), "tform_ch610": np.eye(3)})
    assert len(dec.figures) == 2


def _tpi_file(tmp_path, roi_similarity, act_similarity=0.5):
    rng = np.random.default_rng(4)
    data = [rng.random((6, 5, 40)).astype(np.float32)]
    idx = [np.array([1, 2, 7]), np.array([10, 11])]
    acts = [data[0].reshape(30, 40, order="F")[i - 1].mean(axis=0) for i in idx]
    rois = np.empty((1, 1), dtype=object)
    rois[0, 0] = struct_array([{"indices": i.astype(float).reshape(-1, 1), "activity": a.reshape(-1, 1)}
                               for i, a in zip(idx, acts, strict=True)], (1, 2))
    cr = MatStruct(passed=0.0, act_similarity=np.array([[act_similarity]]), roi_similarity=roi_similarity)
    p = tmp_path / "Adata-S1-T42.mat"
    save_mat(p, {"check_raw": cr, "ROIs": rois})
    return p, data


def test_tpi_alignment_figures(tmp_path, viewer_log):
    p, data = _tpi_file(tmp_path, 0.9, act_similarity=1.0)
    site_fig = Figure()
    dec = tpi_alignment_figures(p, site_figures=[site_fig])
    assert dec.figures == [("site ROIs 1", site_fig)]
    assert "This ExpID failed ROI similarity" in dec.text
    assert "This ExpID failed ROI similarity" in viewer_log.text
    p, data = _tpi_file(tmp_path, 0.99, act_similarity=0.5)
    dec = tpi_alignment_figures(p, data=data)
    assert "This ExpID failed activity similarity" in dec.text
    assert [t for t, _ in dec.figures] == ["activity similarity"]
    assert dec.figures[0][1].axes[0].get_title().startswith("Correlation coefficient: 1")
    assert tpi_alignment_figures(p).figures == []


def test_num2str():
    assert num2str(3.0) == "3" and num2str(0.98765432) == "0.98765" and num2str(np.pi) == "3.1416"
    assert num2str(np.array([[1.0, 10.0]])) == "1  10" and num2str("x") == "x" and num2str(np.zeros(0)) == ""
