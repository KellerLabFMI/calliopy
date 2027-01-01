"""calliopy.twophoton.robust_shifts on made-up recordings whose movement is known."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from calliopy.io import load_bin
from calliopy.twophoton import (
    Averaging,
    plan_robust_registration,
    register_bin,
    robust_shifts,
)
from calliopy.twophoton._robust import Stopped, _path
from calliopy.twophoton._streaming import ArrayFrames, open_bin_frames

H, W, N = 128, 140, 240


def recording(photons, *, n_layers=2, bright=False, seed=4, jolt=()):
    """``n_layers`` stacks of cells that move together, and the shifts that undo it. ``bright``: single cells of
    the second layer become very bright, one after the other. ``jolt``: how far all of it moves in addition, in the frames from 120 on."""
    rng, pad = np.random.default_rng(seed), 30
    move = gaussian_filter(rng.normal(size=(N, 2)), (8, 0))
    move = np.round(3 * move / move.std()).astype(int)
    move[120 : 120 + len(jolt), 0] = jolt
    yy, xx = np.ogrid[: H + 2 * pad, : W + 2 * pad]
    stacks = []
    for k in range(n_layers):
        places = rng.uniform(0, (H + 2 * pad, W + 2 * pad), size=(45, 2))
        cells = np.array([np.exp(-(((np.hypot(yy - r, xx - c) - 4) / 1.7) ** 2)) for r, c in places])
        light = np.tile(rng.uniform(0.2, 0.7, len(cells)), (N, 1))
        if bright and k == 1:
            inside = np.flatnonzero((np.abs(places - (H / 2 + pad, W / 2 + pad)) < 40).all(axis=1))
            for i, a in zip(inside[:3], (0, 90, 170), strict=True):
                light[a : a + 50, i] += 60
        frames = np.tensordot(light, cells, 1) + 0.35
        stacks.append(np.stack([rng.poisson(photons * f[pad + r : pad + r + H, pad + c : pad + c + W])
                                for f, (r, c) in zip(frames, move, strict=True)], axis=2).astype(np.int16) * 100)
    return stacks, -move


def wrong(shifts, truth):
    """Fraction of frames per layer that are more than 2 pixels off."""
    out = []
    for x, y in zip(shifts.dx, shifts.dy, strict=True):
        off = np.hstack([x, y]) - truth
        out.append(np.mean(np.abs(off - np.median(off, axis=0)).max(axis=1) > 2))
    return out


def test_bright_cells_do_not_make_the_shifts_jump():
    data, truth = recording(0.4, bright=True)
    old = register_bin(data, np.array([[N]]))
    assert wrong(old, truth)[1] > 0.1  # the problem
    source = ArrayFrames(data)
    plan = plan_robust_registration(source)
    assert plan.reliable and plan.averaging.frames == 1
    new = robust_shifts(source, plan)
    assert max(wrong(new, truth)) < 0.02
    assert new.dx[0].shape == (N, 1) and new.dx[0].dtype == np.float64


def test_dim_images_are_averaged_no_more_than_needed():
    data, truth = recording(0.12)
    source = ArrayFrames(data)
    plan = plan_robust_registration(source)
    assert plan.averaging.layers and plan.reliable
    assert list(plan.agreement)[-1] == plan.averaging  # it stops at the first that is enough
    new = robust_shifts(source, plan)
    assert max(wrong(new, truth)) < 0.05
    np.testing.assert_array_equal(new.dx[0], new.dx[1])


def test_images_that_say_nothing_are_not_called_reliable():
    noise = [np.random.default_rng(k).poisson(0.02, (H, W, N)).astype(np.int16) * 100 for k in range(2)]
    plan = plan_robust_registration(ArrayFrames(noise))
    assert not plan.reliable and max(plan.agreement.values()) < 0.3


def test_new_images_are_placed_as_the_old_ones():
    data, truth = recording(2, n_layers=1)
    source = ArrayFrames(data)
    plan = plan_robust_registration(source)
    old = [truth[:, :1] + 7.0], [truth[:, 1:] - 4.0]
    old[0][0][100:120] = 50
    new = robust_shifts(source, plan, like=old)
    assert np.abs(new.dx[0] - (truth[:, :1] + 7)).max() <= 1 and np.abs(new.dy[0] - (truth[:, 1:] - 4)).max() <= 1
    part = robust_shifts(source, plan, averaging=Averaging(False, 5), frames=(60, 90))
    assert part.dx[0].shape == (30, 1)


def test_it_can_be_stopped():
    data, _ = recording(2, n_layers=1)
    with pytest.raises(Stopped):
        plan_robust_registration(ArrayFrames(data), stop=lambda: True)


def test_path_prefers_a_near_place_to_a_slightly_better_one_far_away():
    where = np.array([[[0, 0], [40, 40]]] * 5)
    height = np.array([[5.0, 1], [5, 1], [4, 4.5], [5, 1], [5, 1]])
    assert _path(where, height).tolist() == [0, 0, 0, 0, 0]
    where[2:], height[2:] = where[2:, ::-1].copy(), [6, 1]  # but it follows when the animal has really moved; the best is first
    assert _path(where, height).tolist() == [0, 0, 0, 0, 0]


def test_frames_from_any_place_of_several_files(tmp_path):
    rng = np.random.default_rng(0)
    paths = []
    for k, n in enumerate((8, 12)):
        paths.append(tmp_path / f"{k}.bin")
        with open(paths[-1], "wb") as fh:
            fh.write(np.array([6, 5], dtype="<i2").tobytes())
            fh.write(rng.integers(0, 99, (n, 6, 5)).astype("<i2").tobytes())
    whole = load_bin([str(p) for p in paths], 2).data
    source = open_bin_frames(paths, 2)
    for first, n in ((0, 3), (2, 5), (6, 4)):
        for got, want in zip(source.read(first, n), whole, strict=True):
            np.testing.assert_array_equal(got, want[:, :, first : first + n])
