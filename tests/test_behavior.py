"""Synthetic tests for calliopy.behavior (calliope 10_Behavior)."""

from __future__ import annotations

import numpy as np
import pytest

from calliopy.behavior import (
    find_saccades,
    leinweber_performance,
    load_eye_values,
    map_eye_data_to_frame_times,
    preprocess_owl,
    rgb2gray_uint8,
)
from calliopy.behavior._owl import _largest_blob_centroid
from calliopy.io import load_eye_monitor_data
from calliopy.twophoton import get_iframe_times


def test_leinweber_performance():
    v = np.ones(10)
    assert leinweber_performance(v, 0 * v, np.full(10, 2.5)) == pytest.approx(1.0)
    assert leinweber_performance(v, 0 * v, np.zeros(10)) == pytest.approx(-1.0)
    vm = np.r_[np.ones(5), np.zeros(5)]
    assert leinweber_performance(vm, 0 * vm, np.full(10, 2.5)) == pytest.approx(0.5)
    # one extra angle sample: the first is dropped
    ang = np.r_[0.0, np.full(10, 2.5)]
    assert leinweber_performance(v, 0 * v, ang) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        leinweber_performance(v, v, np.ones(4))


def test_map_eye_data_to_frame_times():
    it = np.array([0.0, 1.0, 2.0, 3.0])
    ft = np.array([0.4, 0.5, 2.9, -5.0])
    pd = np.array([10.0, 11, 12, 13])
    pos = np.vstack([pd, pd + 100])
    r = map_eye_data_to_frame_times(pd, pos, pd, pd, pos, ft, it)
    np.testing.assert_array_equal(r.pupil_diam, [[10, 10, 13, 10]])  # tie 0.5 -> first
    assert r.pupil_pos.shape == (2, 4) and r.whisker_pos[1, 2] == 113
    it_nan = np.array([np.nan, 1.0, 2.0, 3.0])
    r2 = map_eye_data_to_frame_times(pd, pos, pd, pd, pos, ft, it_nan)
    np.testing.assert_array_equal(r2.blink, [[11, 11, 13, 11]])


def _eye_movie(n_frames=60, jump_at=30):
    h, w = 100, 120
    rr, cc = np.mgrid[1 : h + 1, 1 : w + 1]
    movie = np.full((h, w, n_frames), 50, dtype=np.uint8)
    for k in range(n_frames):
        cr = 50 if k + 1 < jump_at else 58
        disk = (rr - cr) ** 2 + (cc - 60) ** 2 <= 15**2
        movie[:, :, k][disk] = 200
    return movie


def test_find_saccades_tracks_bright_pupil():
    movie = _eye_movie()
    res = find_saccades(movie)
    assert res.pupil_pos.shape == (2, 60)  # one value per frame, also with more pixels than frames
    assert res.pupil_diam.shape == (60, 1) and res.facial_mov.shape == (60, 1)
    np.testing.assert_allclose(res.pupil_pos[:, 9], [50, 60], atol=0.5)
    np.testing.assert_allclose(res.pupil_pos[:, 45], [58, 60], atol=0.5)
    assert 15 <= res.pupil_diam[20, 0] <= 18
    assert np.any(np.abs(res.saccade_frames.ravel() - 30) <= 1)
    assert res.saccade_frames.shape[1] == 1
    np.testing.assert_array_equal(res.pupil_diam[:3, 0], 0)  # frames 1-3 untouched


def test_find_saccades_facial_movement_saturates_for_uint8():
    movie = _eye_movie()
    movie[:50, :50, 40:] += 10  # top-left corner brightens at frame 41, then stays
    movie[:50, :50, 50:] -= 10  # darkens again at frame 51: uint8 diff saturates to 0
    res = find_saccades(movie)
    fm = res.facial_mov.ravel()
    assert fm[39] == pytest.approx(10 * 2500 / 4)
    assert fm[49] == 0.0
    assert fm[-1] == 0.0
    res_f = find_saccades(movie.astype(np.float64))
    assert res_f.facial_mov.ravel()[49] == pytest.approx(-10 * 2500 / 4)
    with pytest.raises(ValueError):
        find_saccades(np.zeros((40, 40, 10)))


HEAD = (
    "image,saved,ms,clock_ms,delay_ms,pupil_x,pupil_y,pupil_likelihood,"
    "pupil_diameter,eye_brightness,face_motion"
)


def _write_values(folder, movie, first=100, fps=30.0):
    """The files of a recording with the exact values of ``_eye_movie``: (.eye, times, points)."""
    x_size, y_size, n = movie.shape  # first axis: x of the camera image
    eye, times, points = (folder / f"rec{end}" for end in (".eye", "_eye_times.csv", "_eye_points.csv"))
    corners = [(slice(0, 50), slice(0, 50)), (slice(0, 50), slice(-50, None)),
               (slice(-50, None), slice(0, 50)), (slice(-50, None), slice(-50, None))]
    records, time_lines, point_lines = [], ["saved,image,ms,clock_ms"], [HEAD]
    for k in range(n):
        ms, clock = 1000 * k / fps, first + 1000 * k / fps
        image = movie[:, :, k]
        records.append(np.array([ms, clock, -1, -1, x_size, y_size, -1, -1, -1], "<f8").tobytes())
        records.append(image.T.tobytes())  # x fastest
        x, y = (v.mean() for v in np.nonzero(image > 100))  # 0-based centre
        bright = image[round(x) - 10 : round(x) + 11, round(y) - 10 : round(y) + 11].mean()
        motion = "" if k == 0 else np.mean(
            [np.clip(movie[c][..., k].astype(float) - movie[c][..., k - 1], 0, None).sum() for c in corners]
        )
        time_lines.append(f"{k},{k},{ms:.3f},{clock:.3f}")
        point_lines.append(f"{k},{k},{ms:.3f},{clock:.3f},5.0,{x:.2f},{y:.2f},1,30.000,{bright:.3f},{motion}")
    eye.write_bytes(b"".join(records))
    times.write_text("\r\n".join(time_lines) + "\r\n", newline="")
    points.write_text("\r\n".join(point_lines) + "\r\n", newline="")
    return eye, times, points


def test_load_eye_values_has_the_form_of_find_saccades(tmp_path):
    movie = _eye_movie(n_frames=140, jump_at=60)
    movie[:50, :50, 40:] += 10
    eye, times, points = _write_values(tmp_path, movie)
    video = load_eye_monitor_data(eye)
    np.testing.assert_array_equal(video.idata, movie)
    from_video = find_saccades(video.idata)
    res = load_eye_values(eye, points)
    inner = slice(3, -2)  # find_saccades leaves the first three and last two images
    np.testing.assert_allclose(res.pupil_pos[:, inner], from_video.pupil_pos[:, inner], atol=0.6)
    np.testing.assert_allclose(res.pupil_diam, 15)
    assert np.all(np.abs(from_video.pupil_diam[inner] - res.pupil_diam[inner]) < 3)
    np.testing.assert_allclose(res.blink[inner], from_video.blink[inner], rtol=0.05)
    np.testing.assert_array_equal(res.facial_mov, from_video.facial_mov)
    assert res.saccade_frames.shape == (1, 1)
    assert abs(res.saccade_frames[0, 0] - from_video.saccade_frames[0, 0]) <= 1
    assert res.pupil_found.all() and res.pupil_found.shape == (140, 1)
    np.testing.assert_array_equal(res.imeta_info, video.imeta_info)

    # without the video: the same values, and the later steps run on them
    alone = load_eye_values(times, points)
    for a, b in zip(alone[1:], res[1:], strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(alone.imeta_info[:2], video.imeta_info[:2], atol=0.001)
    assert np.all(alone.imeta_info[2:] == -1)
    shutter = np.r_[np.zeros(100), np.full(6000, 5.0), np.zeros(10)]
    it = [get_iframe_times(r.imeta_info, shutter, scan_rate=1000).iframe_times for r in (res, alone)]
    np.testing.assert_allclose(it[0], it[1], atol=0.002)
    at = map_eye_data_to_frame_times(
        alone.pupil_diam, alone.pupil_pos, alone.blink, alone.facial_mov, alone.pupil_pos, it[1][0, [5, 70]], it[1]
    )
    np.testing.assert_array_equal(at.pupil_pos, alone.pupil_pos[:, [5, 70]])


def _table(path, *rows, head=HEAD):
    path.write_text("".join(f"{r}\r\n" for r in (head, *rows)), newline="")
    return path


def _times(path, n):
    return _table(path, *(f",{k},{10 * k}.000,{10 * k}.000" for k in range(n)), head="saved,image,ms,clock_ms")


def test_load_eye_values_images_without_values(tmp_path):
    times = _times(tmp_path / "t.csv", 7)
    a = _table(
        tmp_path / "a.csv",
        "1,,10.000,10.000,5,20.00,30.00,1,40.000,200.000,",
        "2,,20.000,20.000,5,,,0,,90.000,7.000",  # not found
        "4,,40.000,40.000,5,28.00,30.00,1,42.000,201.000,8.000",  # nothing for image 3
    )
    b = _table(tmp_path / "b.csv", "6,,60.000,60.000,5,28.00,40.00,1,42.000,202.000,9.000")
    res = load_eye_values(times, a, b)
    np.testing.assert_array_equal(res.pupil_found.ravel(), [0, 1, 0, 0, 1, 0, 1])
    np.testing.assert_array_equal(res.pupil_diam.ravel(), [np.nan, 20, 20, 20, 21, 21, 21])
    np.testing.assert_array_equal(res.pupil_pos[0], [np.nan, 21, 21, 21, 29, 29, 29])
    np.testing.assert_array_equal(res.pupil_pos[1], [np.nan, 31, 31, 31, 31, 31, 41])
    np.testing.assert_array_equal(res.blink.ravel(), [np.nan, 200, 90, np.nan, 201, np.nan, 202])
    np.testing.assert_array_equal(res.facial_mov.ravel(), [np.nan, 7, np.nan, 8, np.nan, 9, 0])
    # steps from image 4 to 5 and from 6 to 7 (1-based); the second ends with the recording
    np.testing.assert_array_equal(res.saccade_frames, [[4], [6]])


def test_load_eye_values_refuses_or_tells(tmp_path):
    times = _times(tmp_path / "t.csv", 3)
    row = "1,,10.000,10.000,5,20.00,30.00,1,40.000,200.000,1.000"
    good = _table(tmp_path / "good.csv", row)
    with pytest.raises(ValueError, match="no file"):
        load_eye_values(times)
    with pytest.raises(ValueError, match="more than once"):
        load_eye_values(times, good, good)
    with pytest.raises(ValueError, match="another recording"):
        load_eye_values(times, _table(tmp_path / "other.csv", row.replace("10.000,10.000", "10.000,11.000")))
    with pytest.raises(ValueError, match="no column pupil_x"):
        load_eye_values(times, _table(tmp_path / "x.csv", "1,,1,1", head="image,saved,ms,clock_ms"))
    with pytest.raises(ValueError, match="only some of the images"):
        load_eye_values(tmp_path / "rec_few.eye", good)
    with pytest.warns(UserWarning, match="not in t.csv"):
        res = load_eye_values(times, _table(tmp_path / "more.csv", row, row.replace("1,,", "9,,", 1)))
    assert res.pupil_found.sum() == 1
    cut = tmp_path / "cut.csv"
    cut.write_text(good.read_text() + "2,,20.000,20.000,5,2")
    with pytest.warns(UserWarning, match="incomplete"):
        res = load_eye_values(times, cut)
    np.testing.assert_array_equal(res.pupil_found.ravel(), [False, True, False])


def test_rgb2gray_uint8():
    rng = np.random.default_rng(0)
    f = rng.integers(0, 256, size=(4, 5, 3), dtype=np.uint8)
    w = np.array([0.298936021293775, 0.587043074451121, 0.114020904255103])
    exp = np.floor(f.astype(float) @ w + 0.5).astype(np.uint8)
    np.testing.assert_array_equal(rgb2gray_uint8(f), exp)
    gray = np.full((2, 2, 3), 200, dtype=np.uint8)
    np.testing.assert_array_equal(rgb2gray_uint8(gray), 200)


def test_largest_blob_order_is_column_major():
    m = np.zeros((40, 40), dtype=bool)
    m[1:4, 30:33] = True  # top right: first in row-major order
    m[30:33, 1:4] = True  # bottom left: first in column-major order (MATLAB)
    x, y = _largest_blob_centroid(m, 1)
    assert (x, y) == (3.0, 32.0)
    m[5, 5] = True
    assert _largest_blob_centroid(m, 10) is None


def test_preprocess_owl_tracks_dark_mouse():
    h, w, t = 60, 80, 12
    frames = np.full((h, w, 3, t), 200, dtype=np.uint8)
    for k in range(t):
        r0, c0 = 10 + 2 * k, 20 + 3 * k
        frames[r0 : r0 + 10, c0 : c0 + 10, :, k] = 40
    frames[50:53, 5:8, :, 3] = 40  # 9-pixel speck, removed by bwareaopen
    out = preprocess_owl(frames, n_samples=50)
    owl = out.owl
    xs, ys = owl.KP.mouse_x.ravel(), owl.KP.mouse_y.ravel()
    np.testing.assert_allclose(xs, 20 + 3 * np.arange(t) + 5.5)  # 1-based centroid
    np.testing.assert_allclose(ys, 10 + 2 * np.arange(t) + 5.5)
    assert owl.median_frame.dtype == np.uint8 and owl.median_frame[0, 0] == 200
    assert owl.first_frame.shape == (h, w, 3)
    assert owl.last_frame.shape == (h, w)
    gray_out = preprocess_owl(frames[:, :, 0, :])
    np.testing.assert_array_equal(gray_out.owl.KP.mouse_x, owl.KP.mouse_x)
    empty = np.full((h, w, 5), 200, dtype=np.uint8)
    assert np.isnan(preprocess_owl(empty).owl.KP.mouse_x).all()
