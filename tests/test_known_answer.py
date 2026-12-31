"""Made-up recordings whose activity is known, through the whole path: raw file, registration, activity, adata check.

On a real recording two calculations can only be compared with each other, and both may make the same mistake. Here the brightness of
each cell in each frame is chosen first and the raw files are made from it, so the result has to be these numbers. After that something
is broken on purpose, and the adata check has to notice it.
"""

import ast
import struct
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from calliopy.app import Site, _second_look, adata_check, calc_act, register_exp
from calliopy.explog import exp_log_to_sqlite
from calliopy.io import MatStruct, load_mat, write_adata

H, W, LAYERS, FRAMES, STACKS, CELLS = 96, 128, 2, 150, 2, 10
T = FRAMES * STACKS
EDGE = 12  # the shifts are smaller


def obj(values):
    out = np.empty((1, len(values)), dtype=object)
    out[0, :] = values
    return out


def pixels(k, layer):
    """Rows and columns of cell ``k``: a rectangle that is neither square nor in the same place in both layers."""
    row, col = 16 + 14 * (k // 5) * 2 + 5 * layer, 16 + 20 * (k % 5) + 3 * layer
    r, c = np.mgrid[row : row + 7, col : col + 9]
    return r.ravel(), c.ravel()


def explog(folder, stacks):
    n = len(stacks)
    text = lambda t: np.array([t] * n, dtype=object)
    exp_log_to_sqlite({
        "stackid": np.array(stacks), "expid": np.full(n, stacks[0]), "comment": text("a"), "stackdate": text("01.02.2020"),
        "datadeleted": np.zeros(n, dtype=int), "paradigm": text(""), "siteid": np.full(n, stacks[0]), "location": text("V1"),
        "animalid": text("AA_1"), "project": text("PRA"), "pi": text("usera"), "strain": text("s"), "analysiscode": text(""),
        "rawdatastatus": np.full(n, np.nan)}, folder / "explog.sqlite")
    return Site(folder / "raw", folder / "adata", explog=folder / "explog.sqlite")


@pytest.fixture(params=[0, 3], ids=["lines fit", "lines shifted"])
def recording(request, tmp_path):
    """A site with experiment 10, the brightness ``[layer, frame, cell]`` and the movement ``[layer, frame, 2]``."""
    rng = np.random.default_rng(5)
    folder = tmp_path / "raw/usera/AA_1"
    folder.mkdir(parents=True)
    brightness = rng.integers(0, 40, (LAYERS, T, CELLS))
    brightness[0, 100:120, 3] += 50
    brightness[1, 200:210, 7] += 90
    moved = rng.integers(-6, 7, (LAYERS, T, 2))
    moved[:, :30] = 0  # the first template is made of these
    raw = np.empty((LAYERS, T, H, W), dtype="<i2")
    background = np.empty((LAYERS, H, W))
    for k in range(LAYERS):
        tissue = ndimage.gaussian_filter(rng.normal(size=(H + 2 * EDGE, W + 2 * EDGE)), 2.5)
        tissue = np.round(400 + 100 * k + 60 * tissue / tissue.std()).astype(np.int64)
        background[k] = tissue[EDGE:-EDGE, EDGE:-EDGE]
        for t in range(T):
            image = tissue.copy()
            for cell in range(CELLS):
                r, c = pixels(cell, k)
                image[r + EDGE, c + EDGE] += brightness[k, t, cell]
            down, right = moved[k, t]
            raw[k, t] = image[EDGE - down : EDGE - down + H, EDGE - right : EDGE - right + W]
    if request.param:  # the scanner is late in every second line; a line of the image is a line of the scanner, however the brain moves: only sideways then
        moved[..., 0] = 0
        raw = sideways(background, brightness, moved, request.param, rng)
    for s in range(STACKS):
        frames = raw[:, s * FRAMES : (s + 1) * FRAMES].swapaxes(0, 1).reshape(-1, H, W)  # layer 1, layer 2, layer 1, ...
        name = folder / f"S1-T{10 + s}"
        (folder / f"{name.name}_ch525.bin").write_bytes(np.array([H, W], "<i2").tobytes() + frames.tobytes())
        (folder / f"{name.name}_ch525.ini").write_text(
            f'[main]\nFPGA.framesperlayer = "2.0E+2"\nFPGA.framesperzstep = "0.0E+0"\npiezo.nbrlayers = "{LAYERS}"\n')
        saw = np.tile(np.linspace(-1.0, 1.0, 40), len(frames))
        name.with_suffix(".lvd").write_bytes(struct.pack(">4d", 1000.0, 2.0, 0.0, 10.0) + np.vstack([0 * saw, saw]).T.astype(">f8").tobytes())
    truth = np.stack([brightness[k] + np.array([background[k][pixels(c, k)].mean() for c in range(CELLS)]) for k in range(LAYERS)])
    return explog(tmp_path, [10, 11]), truth, moved


def sideways(background, brightness, moved, lines, rng):
    raw = np.empty((LAYERS, T, H, W), dtype="<i2")
    for k in range(LAYERS):
        for t in range(T):
            image = background[k].astype(np.int64)
            for cell in range(CELLS):
                image[pixels(cell, k)] += brightness[k, t, cell]
            image[0::2] = np.roll(image[0::2], -lines, axis=1)
            raw[k, t] = np.roll(image, moved[k, t, 1], axis=1)
    return raw


def register(site):
    register_exp(site, 10)
    return site.adata_path(10)


def rois(change=lambda k, layer, r, c: (r, c)):
    out = []
    for layer in range(LAYERS):
        cells = []
        for k in range(CELLS):
            r, c = change(k, layer, *pixels(k, layer))
            cells.append(MatStruct(indices=(c * H + r + 1.0)[None, :], type=1.0, shift=np.zeros((1, 2)), rot=np.zeros((1, 0)),
                                   prox=np.zeros((1, 0)), dist=np.zeros((1, 0))))
        out.append(obj(cells))
    return obj(out)


def stored(path):
    return np.stack([np.column_stack([np.ravel(cell["activity"]) for cell in np.ravel(layer)]) for layer in np.ravel(load_mat(path)["ROIs"])])


def test_two_photon(recording):
    site, truth, moved = recording
    path = register(site)
    adata = load_mat(path)
    for k in range(LAYERS):
        for name, axis in (("dx", 0), ("dy", 1)):
            np.testing.assert_array_equal(np.ravel(np.ravel(adata[name])[k]), moved[k, :, axis])
    write_adata(path, {"ROIs": rois()}, "Save ROIs")
    calc_act(site, 10)
    np.testing.assert_allclose(stored(path), truth, atol=0.01)
    assert adata_check(site, 10)[0].passed is True
    check = load_mat(path)["check_raw"]
    assert np.min(check["act_similarity"]) > 0.999999 and not np.any(check["rois_wrong"]) and not np.any(check["frames_wrong"])


def a_cell_moved(adata):
    adata["ROIs"][0, 0][0, 4]["indices"] = adata["ROIs"][0, 0][0, 4]["indices"] + 2  # two rows down
    return [1, 0]


def layers_mixed_up(adata):
    first, second = adata["ROIs"].ravel()
    for a, b in zip(first.ravel(), second.ravel(), strict=True):
        a["activity"], b["activity"] = b["activity"], a["activity"]
    return [CELLS, CELLS]


def two_cells_exchanged(adata):  # the mean over all is the same
    a, b = adata["ROIs"][0, 1][0, 2], adata["ROIs"][0, 1][0, 6]
    a["activity"], b["activity"] = b["activity"], a["activity"]
    return [0, 2]


def one_frame_late(adata):
    for cell in adata["ROIs"][0, 0].ravel():
        cell["activity"] = np.roll(cell["activity"], 1, axis=0)
    return [CELLS, 0]


def stacks_exchanged(adata):
    for layer in adata["ROIs"].ravel():
        for cell in layer.ravel():
            cell["activity"] = np.roll(cell["activity"], FRAMES, axis=0)
    return [CELLS, CELLS]


def another_registration(adata):
    adata["dy"][0, 1] = adata["dy"][0, 1] + 1.0
    return [0, CELLS]


def one_frame_of_one_cell(adata):
    adata["ROIs"][0, 0][0, 9]["activity"][123] += 1.0
    return [1, 0]




@pytest.mark.parametrize("mistake", [a_cell_moved, layers_mixed_up, two_cells_exchanged, one_frame_late, stacks_exchanged,
                                     another_registration, one_frame_of_one_cell])
@pytest.mark.parametrize("recording", [0], indirect=True)
def test_the_check_notices(recording, mistake):
    site, *_ = recording
    path = register(site)
    write_adata(path, {"ROIs": rois()}, "Save ROIs")
    calc_act(site, 10)
    adata = load_mat(path)
    wrong = mistake(adata)
    write_adata(path, {k: adata[k] for k in ("ROIs", "dx", "dy")}, "A mistake")
    assert adata_check(site, 10)[0].passed is False
    assert np.ravel(load_mat(path)["check_raw"]["rois_wrong"]).tolist() == wrong


def test_pixels_that_come_from_outside_the_image(recording):
    """Calculate activity fills them with the median of the first pixel. The check does too."""
    site, truth, _ = recording
    path = register(site)

    def to_the_corner(k, layer, r, c):
        return (r - r.min(), c - c.min()) if k == 0 else (r - r.max() + H - 1, c - c.max() + W - 1) if k == 1 else (r, c)

    write_adata(path, {"ROIs": rois(to_the_corner)}, "Save ROIs")
    calc_act(site, 10)
    np.testing.assert_allclose(stored(path)[:, :, 2:], truth[:, :, 2:], atol=0.01)
    assert adata_check(site, 10)[0].passed is True


def test_each_roi_is_compared_in_random_frames(tmp_path):
    n = 5000
    images = np.random.default_rng(0).integers(0, 900, (n, 6, 8)).astype("<i2")
    (tmp_path / "a.bin").write_bytes(np.array([6, 8], "<i2").tobytes() + images.tobytes())
    file = _second_look.two_photon_file(tmp_path / "a.bin")
    truth = images[:, 2:4, 3].mean(axis=1)[:, None]

    def look(act, **more):
        return _second_look.compare_two_photon([file], [n], [np.zeros((n, 2))], [[np.array([21, 22])]], [act], **more)[0]

    # random pictures have no line shift that is meant: take the one that is found
    shift = look(truth, sample=None)
    act = shift.again
    first, second = look(act), look(act)
    assert first.good and first.frames.size == _second_look.SAMPLE and not np.array_equal(first.frames, second.frames)


def test_widefield_check(tmp_path):
    """Frames of a known brightness, in two files."""
    h, w, n = 20, 30, 70
    rng = np.random.default_rng(2)
    truth = rng.integers(100, 50_000, (2 * n, 3)).astype(np.float64)
    images = np.zeros((2 * n, h, w), dtype="<u2")
    places = [(np.s_[2:5], np.s_[4:9]), (np.s_[10:12], np.s_[20:29]), (np.s_[15:19], np.s_[1:3])]
    indices = []
    for k, (r, c) in enumerate(places):
        images[:, r, c] = truth[:, k, None, None]
        rows, cols = np.mgrid[r, c]
        indices.append(cols.ravel() * h + rows.ravel() + 1.0)
    files = []
    for s in range(2):
        with open(tmp_path / f"{s}.wid", "wb") as f:
            f.writelines(np.array([h, w], "<u2").tobytes() + image.tobytes(order="F") for image in images[s * n : (s + 1) * n])
        files.append(_second_look.widefield_file(tmp_path / f"{s}.wid"))
    assert _second_look.compare_widefield(files, indices, truth).good
    assert _second_look.compare_widefield(files, indices, truth.astype(np.float32)).good
    exchanged = _second_look.compare_widefield(files, indices, truth[:, [1, 0, 2]])
    assert exchanged.wrong_rois == (0, 1) and not exchanged.good
    assert not _second_look.compare_widefield(files, indices, np.roll(truth, n, axis=0)).good
    assert not _second_look.compare_widefield(files, indices, truth[:-1]).good


def test_the_second_look_uses_nothing_of_calliopy():
    """The same code would make the same mistake twice."""
    tree = ast.parse(Path(_second_look.__file__).read_text(encoding="utf-8"))
    used = {a.name for x in ast.walk(tree) if isinstance(x, ast.Import) for a in x.names}
    used |= {"." * x.level + (x.module or "") for x in ast.walk(tree) if isinstance(x, ast.ImportFrom)}
    assert used == {"os", "numpy", "__future__", "collections.abc", "pathlib", "typing"}


