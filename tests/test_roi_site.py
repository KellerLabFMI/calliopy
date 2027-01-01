"""Finding cells, following them over days, and the window for all days of a site, on made-up images."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.ndimage as ndi

from calliopy.io import load_mat, save_h5, save_mat
from calliopy.roiquest._site import SiteProblem, read_site, select_automatically
from calliopy.rois import _cells
from calliopy.rois._cells import find_cells, outline_at, pixel_shape
from calliopy.rois._days import DayMap

H, W = 160, 240  # scanned as a square: pixels are 2/3 as wide as high
RADIUS = 6.0
PIXEL = H / W
GONE_AFTER, NEW_FROM = 3, 7  # cells


def cell(items) -> np.ndarray:
    out = np.empty((1, len(items)), dtype=object)
    for i, v in enumerate(items):
        out[0, i] = v
    return out


def centers() -> np.ndarray:
    rng = np.random.default_rng(3)
    grid = np.stack(np.meshgrid(np.arange(24, H - 20, 27.0), np.arange(36, W - 30, 41.0), indexing="ij"), -1).reshape(-1, 2)
    return grid + rng.uniform(-3, 3, grid.shape)


def moved(day: int) -> np.ndarray:
    """Where the cells are on a day: shift and a deformation that differs from place to place."""
    c = centers()
    if day == 0:
        return c
    return c + (3 * day, -4 * day) + 2.0 * np.column_stack([np.sin(c[:, 1] / 50 + day), np.cos(c[:, 0] / 40 + day)])


def image(day: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(100 * seed + day)
    y, x = np.mgrid[:H, :W]
    im = 1 + 0.3 * np.sin(x / 80)
    for k, (r, c) in enumerate(moved(day)):
        if (k == GONE_AFTER and day > 0) or (k == NEW_FROM and day == 0):
            continue
        q = np.hypot(y - r, (x - c) * PIXEL)
        im += (0.6 + 0.1 * (k % 5)) * (1 / (1 + np.exp((q - RADIUS) / 0.6)) - 0.4 * np.exp(-((q / 3) ** 2)))
    return (ndi.gaussian_filter(im, 0.6) + 0.06 * rng.standard_normal((H, W))) * 200


def truth(day: int, k: int) -> np.ndarray:
    y, x = np.mgrid[:H, :W]
    r, c = moved(day)[k]
    return np.argwhere(np.hypot(y - r, (x - c) * PIXEL) <= RADIUS)


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    s, t = set(map(tuple, a.tolist())), set(map(tuple, b.tolist()))
    return len(s & t) / len(s | t)


@pytest.fixture(scope="module")
def made(tmp_path_factory) -> list[tuple[int, Path]]:
    folder = tmp_path_factory.mktemp("site")
    files = []
    for day in range(3):
        path = folder / f"Adata-S1-T{50 + day}.mat"
        save_mat(path, {"template": cell([image(day)]), "act_map": cell([image(day, 1)]), "dx": cell([np.array([[-2.0, 1.0]])]),
                        "dy": cell([np.array([[3.0, 0.0]])]), "other": np.arange(3.0)})
        files.append((50 + day, path))
    return files


@pytest.fixture(params=[".mat", ".h5"])
def files(made, tmp_path, request) -> list[tuple[int, Path]]:
    out = []
    for e, p in made:
        q = (tmp_path / p.name).with_suffix(request.param)
        if request.param == ".h5":
            save_h5(q, load_mat(p))
        else:
            q.write_bytes(p.read_bytes())
        out.append((e, q))
    return out


@pytest.fixture(scope="module")
def selected(made):
    site = read_site(made, 2 * RADIUS)
    select_automatically(site)
    return site


def write(path, variables, step):
    from calliopy.io import update_mat

    update_mat(path, variables)


# ---------------------------------------------------------------------------------- finding
def test_every_cell_is_found_once():
    found = find_cells(image(0), image(0, 1), diameter=2 * RADIUS, pixel=pixel_shape((H, W)))
    likely = [p for p, v in zip(found.pixels, found.likely) if v > 0.5]
    there = [k for k in range(len(centers())) if k != NEW_FROM]
    best = [max(overlap(truth(0, k), p) for p in likely) for k in there]
    assert np.mean(np.array(best) > 0.5) > 0.9
    assert len(likely) <= len(there) + 2
    assert (np.diff(found.likely) <= 0).all()
    used = np.zeros((H, W), int)
    for p in found.pixels:
        used[p[:, 0], p[:, 1]] += 1
    assert used.max() == 1


def test_one_click_finds_the_outline_also_beside_the_middle():
    for k in (0, 5, 12):
        r, c = centers()[k]
        assert overlap(outline_at(image(0), r + 2, c - 3, diameter=2 * RADIUS, pixel=PIXEL), truth(0, k)) > 0.6


def test_taken_and_invalid_pixels_are_left_out():
    taken = np.zeros((H, W), bool)
    taken[:, : W // 2] = True
    found = find_cells(image(0), diameter=2 * RADIUS, pixel=PIXEL, taken=taken)
    assert all((p[:, 1] >= W // 2).all() for p in found.pixels)
    found = find_cells(image(0), diameter=2 * RADIUS, pixel=PIXEL, valid=~taken)
    assert all((p[:, 1] >= W // 2).all() for p in found.pixels)


def test_cells_are_found_at_another_magnification_and_size_of_the_image():
    small = ndi.zoom(image(0), 0.8, order=1)[:-3, :-5]  # an odd number of rows and columns
    found = find_cells(small, diameter=2 * RADIUS * 0.8, pixel=PIXEL)
    likely = np.array([p.mean(0) for p, v in zip(found.pixels, found.likely) if v > 0.4])
    there = np.delete(centers(), NEW_FROM, 0) * 0.8
    assert np.mean([np.hypot(*((likely - c) * (1, PIXEL)).T).min() < 0.5 * RADIUS for c in there]) > 0.9


def test_the_wide_filter_is_the_one_of_scipy():
    im = np.random.default_rng(0).normal(100, 10, (61, 90))
    assert np.allclose(_cells._smooth(im, np.array([17.0, 30.0])), ndi.gaussian_filter(im, (17.0, 30.0)), atol=1e-9)


def test_an_image_without_anything_or_with_nan():
    assert not find_cells(np.ones((60, 60)), diameter=12).pixels
    im = image(0)
    im[:5] = np.nan
    assert find_cells(im, diameter=12, pixel=PIXEL).pixels


# ---------------------------------------------------------------------------------- following
def test_cells_are_followed_through_a_deformation():
    c = centers()
    got = DayMap(image(0), image(2), diameter=2 * RADIUS, pixel=PIXEL).follow(c)
    off = np.hypot(*((c + got.displacement - moved(2)) * (1, PIXEL)).T)
    there = np.array([k not in (GONE_AFTER, NEW_FROM) for k in range(len(c))])
    assert (off[there] < 2).all()
    ratio = got.contrast[:, 1] / got.contrast[:, 0]
    assert ratio[GONE_AFTER] < 0.3 < ratio[there].min()


def test_no_cells_to_follow():
    assert DayMap(image(0), image(1), diameter=12, pixel=PIXEL).follow(np.zeros((0, 2))).displacement.shape == (0, 2)


# ---------------------------------------------------------------------------------- the site
def cell_of(site, k: int, day: int) -> int | None:
    r, c = moved(day)[k]
    return site.cell_at(day, 0, r, c)


def test_automatic_selection_keeps_cells_that_are_there_on_some_days(selected):
    site = selected
    gone, new = site.cells[0][cell_of(site, GONE_AFTER, 0)], site.cells[0][cell_of(site, NEW_FROM, 2)]
    assert gone.here == (True, True, True) and gone.faint == (False, True, True) and gone.doubts() == (False, True, True)  # a person decides
    assert all(new.here) and new.faint == (True, False, False)
    usual = site.cells[0][cell_of(site, 0, 0)]
    assert usual.everywhere and not any(usual.doubts())
    every, some = site.counts()
    assert some <= 4 and every > 0.85 * (len(centers()) - 2)


def test_save_and_open_again(files):
    site = read_site(files, 2 * RADIUS)
    assert site.cells == [[]] and site.first == 0
    select_automatically(site)
    count = len(site.cells[0])
    assert len(site.save(write)) == 3 and not site.to_save() and not site.unsaved
    stored = [load_mat(p) for _, p in files]
    assert all(m["ROIs"].ravel()[0].size == count for m in stored)
    assert np.array_equal(np.ravel(stored[0]["other"]), np.arange(3.0))
    again = read_site(files, 2 * RADIUS)
    assert again.counts() == site.counts() and not again.to_save()
    for a, b in zip(site.cells[0], again.cells[0], strict=True):
        assert a.here == b.here and a.doubts() == b.doubts()
    # RoiQuest and the lab's code find each ROI by ROItrans + shift
    from calliopy.rois import check_roi_matching

    assert check_roi_matching(stored[0]["ROIs"], stored[2]["ROIs"], stored[2]["ROItrans"], (H, W)).matched


def with_activity(path: Path, number: bool = False) -> None:
    m = load_mat(path)
    for k, s in enumerate(m["ROIs"].ravel()[0].ravel()):
        s["activity"] = np.arange(5.0)[:, None] + (k if number else 0)
    write(path, {"ROIs": m["ROIs"]}, "")


def first_roi(path: Path, k: int = 0):
    return load_mat(path)["ROIs"].ravel()[0].ravel()[k]


def test_activity_stays_when_cells_are_deleted_or_marked(files):
    site = read_site(files, 2 * RADIUS)
    select_automatically(site)
    site.save(write)
    for _, p in files:
        with_activity(p)
    site = read_site(files, 2 * RADIUS)
    count = len(site.cells[0])
    site.delete(0, [0])
    site.set_here(0, [2], 1, False)
    assert not any(site.loses_activity(e) for e in range(3))
    site.save(write)
    assert load_mat(files[1][1])["ROIs"].ravel()[0].size == count - 1
    assert np.isnan(first_roi(files[1][1], 2)["activity"]).all() and first_roi(files[1][1], 2)["present"] == 0
    assert np.array_equal(np.ravel(first_roi(files[0][1], 2)["activity"]), np.arange(5.0))
    # at another place on one day: only that day has to be calculated again
    site.move(0, 0, 2, *(site.cells[0][0].center(2) + 3))
    assert site.to_save() == [2] and site.loses_activity(2)
    site.save(write)
    assert "activity" not in first_roi(files[2][1]) and "activity" in first_roi(files[1][1])
    # back on a day on which its activity was thrown away
    site.set_here(0, [2], 1, True)
    assert site.loses_activity(1)


def test_undo_and_redo(files):
    site = read_site(files, 2 * RADIUS)
    select_automatically(site)
    n = len(site.cells[0])
    site.delete(0, [0, 1])
    site.set_tag(0, [0], 3)
    assert site.undo() and site.cells[0][0].tag == 0
    assert site.undo() and len(site.cells[0]) == n
    assert site.redo() and len(site.cells[0]) == n - 2


def test_a_cell_grows_and_shrinks_on_all_days(selected):
    before = [len(p) for p in selected.cells[0][0].pixels]
    selected.resize(0, 0, 1)
    assert all(b > a for a, b in zip(before, (len(p) for p in selected.cells[0][0].pixels)))
    selected.resize(0, 0, -1)
    selected.undo()
    selected.undo()
    assert [len(p) for p in selected.cells[0][0].pixels] == before


def test_a_cell_that_leaves_the_image_is_not_there(files):
    site = read_site(files, 2 * RADIUS)
    edge = np.argwhere(np.hypot(*np.meshgrid(np.arange(H) - 60, (np.arange(W) - 6) * PIXEL, indexing="ij")) <= 5)
    c, = site.placed(0, 0, [edge])
    assert not c.here[2] or c.center(2)[1] > 3  # nothing to see there: no question
    far = c.changed(2, pixels=edge - (0, 200))
    assert not len(site.visible(far.pixels[2], 2, 0))


def test_a_day_with_other_rois_is_followed_again_and_said(files):
    site = read_site(files, 2 * RADIUS)
    select_automatically(site)
    site.save(write)
    m = load_mat(files[2][1])["ROIs"]
    m.ravel()[0] = m.ravel()[0][:, :-3]
    write(files[2][1], {"ROIs": m}, "")
    again = read_site(files, 2 * RADIUS)
    assert "another number" in again.messages[0] and again.to_save() == [2]
    assert overlap(again.cells[0][0].pixels[2], site.cells[0][0].pixels[2]) > 0.5


def test_other_images_are_left_out_and_said(files):
    save_mat(files[1][1], {"template": cell([np.ones((50, 50))]), "dx": cell([np.zeros((1, 2))]), "dy": cell([np.zeros((1, 2))])})
    save_mat(files[2][1], {"mean_data": np.ones((5, 5))})
    site = read_site(files)
    assert [e.exp_id for e in site.experiments] == [50]
    assert {e for e, _ in site.left_out} == {51, 52}
    with pytest.raises(SiteProblem, match="no adata"):
        read_site(files[2:])


def test_a_failed_save_goes_on_later_with_the_right_activity(files):
    site = read_site(files, 2 * RADIUS)
    select_automatically(site)
    site.save(write)
    for _, p in files:
        with_activity(p, number=True)
    site = read_site(files, 2 * RADIUS)
    site.delete(0, [0])

    def broken(path, variables, step):
        if path == files[1][1]:
            raise OSError("disk full")
        write(path, variables, step)

    with pytest.raises(OSError):
        site.save(broken)
    assert site.to_save() == [1, 2]
    site.delete(0, [0])
    site.save(write)
    for _, p in files:
        assert first_roi(p)["activity"].ravel()[0] == 2
    assert site.undo() and site.to_save() == [0, 1, 2] and site.loses_activity(0)  # undo also after saving


def test_activity_that_was_calculated_since_is_kept(files):
    site = read_site(files, 2 * RADIUS)
    select_automatically(site)
    site.save(write)
    for _, p in files:
        with_activity(p)
    site.set_tag(0, [0], 2)
    site.save(write)
    assert "activity" in first_roi(files[0][1])
    m = load_mat(files[0][1])["ROIs"]
    m.ravel()[0] = m.ravel()[0][:, :-1]
    write(files[0][1], {"ROIs": m}, "")
    site.set_tag(0, [0], 1)
    with pytest.raises(SiteProblem, match="something else"):
        site.save(write)
