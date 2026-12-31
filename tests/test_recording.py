"""Tests for calliopy.data.open_recording: every image is on the clock of the aux recording."""

from __future__ import annotations

import struct
from datetime import datetime, timedelta

import numpy as np
import pytest

from calliopy.data import FrameSeries, open_recording
from calliopy.io import save_mat

START, STOP = 1.0, 9.0  # shutter, in s of 10


def _aux(folder, rate, **channels):
    data = np.stack(list(channels.values()))
    (folder / "S1-T7.lvd").write_bytes(struct.pack(">4d", rate, len(data), 0, 10) + data.T.astype(">f8").tobytes())
    (folder / "S1-T7.ach").write_text(
        "[main]\n" + "".join(f'auxrec.channel{k} = "{n}"\n' for k, n in enumerate(channels)))
    return folder / "S1-T7.lvd"


def _signals(rate, fps=10.0):
    t = np.arange(int(10 * rate)) / rate
    is_open = (t >= START) & (t < STOP)
    phase = ((t - START) * fps + 1e-9) % 1
    galvo = np.where(is_open, np.where(phase < 0.9, -1 + 2 * phase / 0.9, 1 - 20 * (phase - 0.9)), 0.0)
    return {"Shutter": 5.0 * is_open, "FrameGalvo": galvo, "CamExp": 5.0 * (is_open & (phase < 0.5)), "Running": t}


def _bin(path, n, shape=(4, 6)):
    frames = np.arange(n)[:, None, None] * 100 + np.arange(shape[0] * shape[1]).reshape(shape)
    path.write_bytes(np.array(shape, "<i2").tobytes() + frames.astype("<i2").tobytes())


def _eye(path, n, fps=20.0, size=(5, 3)):
    with open(path, "wb") as fh:
        for k in range(n):
            meta = [0, 5000 + k * 1000 / fps, -1, -1, *size, -1, -1, -1]
            fh.write(np.array(meta, "<f8").tobytes())
            fh.write((k + np.arange(15)).astype("u1").tobytes())


def _bcd(value, digits):
    text = f"{value:0{digits}d}"
    return [int(text[k]) * 16 + int(text[k + 1]) for k in range(0, digits, 2)]


def _wid(path, n, fps=10.0, shape=(5, 6)):
    first = datetime(2026, 5, 4, 12, 0, 0)
    with open(path, "wb") as fh:
        for k in range(n):
            at = first + timedelta(seconds=k / fps)
            stamp = [*_bcd(k + 1, 8), *_bcd(at.year, 4), *_bcd(at.month, 2), *_bcd(at.day, 2), *_bcd(at.hour, 2),
                     *_bcd(at.minute, 2), *_bcd(at.second, 2), *_bcd(at.microsecond, 6)]
            pixels = np.full(shape[0] * shape[1], k, "<u2")
            pixels[: len(stamp)] = stamp
            fh.write(np.array(shape, "<u2").tobytes() + pixels.tobytes())


@pytest.mark.parametrize("rate", [1000.0, 5000.0])
def test_a_time_gives_the_frame_of_every_file(tmp_path, rate):
    path = _aux(tmp_path, rate, **_signals(rate))
    _bin(tmp_path / "S1-T7_ch525.bin", 80)
    _eye(tmp_path / "S1-T7.eye", 160)
    _wid(tmp_path / "S1-T7_ch610.wid", 80)
    (tmp_path / "S1-T70_ch525.bin").write_bytes(b"another recording")
    rec = open_recording(path)
    assert rec.problems == []
    assert {n: s.kind for n, s in rec.series.items()} == {
        "ch525": "two-photon", "ch610": "widefield", "eye": "eye"}
    assert rec.duration == 10 and rec.aux_names[3] == "Running"
    assert rec.frames_at(5.02) == {"ch525": 40, "ch610": 40, "eye": 80}
    assert rec.aux[3, rec.sample_at(5.02)] == pytest.approx(5.02)
    assert rec.frames_at(0.5) == rec.frames_at(9.5) == {"ch525": None, "ch610": None, "eye": None}
    for name, fps in (("ch525", 10), ("ch610", 10), ("eye", 20)):
        assert rec.time_of(name, 30) == pytest.approx(START + 30 / fps, abs=0.012)
        assert rec.series[name].frame_at(rec.time_of(name, 30)) == 30
    np.testing.assert_array_equal(rec.series["ch525"].image(40), 4000 + np.arange(24).reshape(4, 6))
    np.testing.assert_array_equal(rec.series["eye"].image(80), 80 + np.arange(15).reshape(3, 5))  # lines go down
    assert not rec.series["ch525"].data.flags.writeable and not rec.aux.flags.writeable


def test_piezo_layers_take_turns(tmp_path):
    path = _aux(tmp_path, 1000.0, **_signals(1000.0))
    _bin(tmp_path / "S1-T7_ch525.bin", 80)
    (tmp_path / "S1-T7_ch525.ini").write_text('[main]\npiezo.nbrlayers = "4"\n')
    rec = open_recording(path)
    assert [s.n_frames for s in rec.series.values()] == [20] * 4
    assert rec.time_of("ch525 layer 2", 3) == pytest.approx(START + 13 / 10, abs=0.002)
    assert rec.frames_at(START + 1.35) == {
        "ch525 layer 1": 3, "ch525 layer 2": 3, "ch525 layer 3": 2, "ch525 layer 4": 2}


def test_frames_that_do_not_fit_are_told(tmp_path):
    path = _aux(tmp_path, 1000.0, **_signals(1000.0))
    _bin(tmp_path / "S1-T7_ch525.bin", 90)  # more than the scanner made
    rec = open_recording(path)
    s = rec.series["ch525"]
    assert len(rec.problems) == 1 and "of the 90 frames" in rec.problems[0]
    assert s.n_frames == 90 and np.isnan(s.times[-1]) and s.frame_at(5.05) == 40

    other = tmp_path / "other"  # Windows does not let a file change that is still open
    other.mkdir()
    path = _aux(other, 1000.0, **_signals(1000.0))
    _bin(other / "S1-T7_ch525.bin", 60)
    rec = open_recording(path)
    assert "60 are in the file" in rec.problems[0] and rec.series["ch525"].linked

    for n in (79, 74):  # the scanner does not stop at once after the last saved frame
        some = tmp_path / str(n)
        some.mkdir()
        path = _aux(some, 1000.0, **_signals(1000.0))
        _bin(some / "S1-T7_ch525.bin", n)
        rec = open_recording(path)
        assert rec.problems == [] and np.isfinite(rec.series["ch525"].times).all()


def test_without_a_signal_the_images_open_but_are_not_linked(tmp_path):
    path = _aux(tmp_path, 1000.0, Running=np.zeros(1000))
    (tmp_path / "S1-T7.ach").unlink()
    _bin(tmp_path / "S1-T7_ch525.bin", 5)
    _eye(tmp_path / "S1-T7.eye", 5)
    _wid(tmp_path / "S1-T7_ch610.wid", 5)
    (tmp_path / "S1-T7_ch405.bin").write_bytes(b"\0")
    rec = open_recording(path)
    assert rec.aux_names == ["Channel 0"]
    assert set(rec.series) == {"ch525", "ch610", "eye"}
    assert not any(s.linked for s in rec.series.values())
    assert set(rec.frames_at(0.5).values()) == {None}
    text = "\n".join(rec.problems)
    assert text.count("not linked") == 3 and "S1-T7_ch405.bin cannot be opened" in text


def test_video_with_the_times_beside_it(tmp_path):
    from test_app_behavior import write_avi

    path = _aux(tmp_path, 1000.0, **_signals(1000.0))
    frames = [np.full((4, 8, 3), 10 * k, np.uint8).tobytes() for k in range(6)]
    for word in ("eye", "body", "odd"):
        write_avi(tmp_path / f"S1-T7_{word}.avi", frames, 8, 4, fourcc=bytes(4))
    # the image 2 of the recording was not saved
    rows = [(k, k + (k > 1), 100 * (k + (k > 1)) + 7) for k in range(6)]
    text = "saved,image,ms,clock_ms\n" + "".join(f"{a},{b},{c},0\n" for a, b, c in rows) + ",9,900,0\n"
    for word in ("eye", "body"):
        (tmp_path / f"S1-T7_{word}_times.csv").write_text(text)
    (tmp_path / "S1-T7_body_exposures.csv").write_text(
        "image,on_ms,off_ms,arrived_ms\n" + "".join(f"{k},{100 * k},{100 * k + 5},{100 * k + 7}\n" for k in range(7)))
    rec = open_recording(path)
    eye, body, odd = (rec.series[n] for n in ("eye", "body", "odd"))
    np.testing.assert_allclose(eye.times, START + np.array([7, 107, 307, 407, 507, 607]) / 1000, atol=0.002)
    np.testing.assert_allclose(body.times, START + np.array([0, 100, 300, 400, 500, 600]) / 1000, atol=0.002)
    assert (eye.image(3) == 30).all() and eye.image(3).shape == (4, 8) and eye.data[:, :, 1:3].shape == (4, 8, 2)
    assert not odd.linked and rec.problems == ["odd: not linked, there is no S1-T7_odd_times.csv"]


def _registered_recording(tmp_path, n_layers=1, line_shift=2):
    """Two files of one experiment, S1-T6 and S1-T7, with an adata file. Returns the truth."""
    rng = np.random.default_rng(3)
    truth = rng.integers(100, 1000, (24, 32)).astype(np.int16)
    shifts = {}
    for stack in (6, 7):
        folder = tmp_path / str(stack)
        folder.mkdir()
        path = _aux(folder, 1000.0, **_signals(1000.0))
        for f in (path, path.with_suffix(".ach")):
            f.rename(tmp_path / f.name.replace("T7", f"T{stack}"))
        by = rng.integers(-3, 4, (80, 2))
        # MATLAB's rows 1, 3, ... were recorded line_shift columns too far left
        lines = truth.copy()
        lines[0::2] = np.roll(lines[0::2], -line_shift, axis=1)
        frames = np.stack([np.roll(lines, tuple(b), axis=(0, 1)) for b in by])
        (tmp_path / f"S1-T{stack}_ch525.bin").write_bytes(np.array(truth.shape, "<i2").tobytes() + frames.tobytes())
        if n_layers > 1:
            (tmp_path / f"S1-T{stack}_ch525.ini").write_text(f'[main]\npiezo.nbrlayers = "{n_layers}"\n')
        shifts[stack] = by
    every = np.concatenate([shifts[6], shifts[7]]).astype(float)
    dx, dy, template = (np.empty(n_layers, dtype=object) for _ in range(3))
    for k in range(n_layers):
        dx[k], dy[k], template[k] = every[k::n_layers, :1], every[k::n_layers, 1:], truth.astype(float)
    save_mat(tmp_path / "Adata-S1-T6.mat", {"dx": dx[None], "dy": dy[None], "template": template[None],
                                            "nbr_frames": np.array([[80.0, 80.0]])})
    return truth


@pytest.mark.parametrize("n_layers", [1, 4])
def test_images_as_registered(tmp_path, n_layers):
    truth = _registered_recording(tmp_path, n_layers)
    rec = open_recording(tmp_path / "S1-T7.lvd", adata_file=tmp_path / "Adata-S1-T6.mat", stack_ids=[6, 7])
    assert rec.problems == [] and len(rec.series) == n_layers
    inner = (slice(4, -4), slice(6, -6))
    for s in rec.series.values():
        assert s.line_shift == 2
        for k in (0, 7, 19):
            np.testing.assert_array_equal(s.image(k, registered=True)[inner], truth[inner])
            assert not np.array_equal(s.image(k)[inner], truth[inner])
        np.testing.assert_array_equal(s.images(5, 9, registered=True)[:, :, 2][inner], truth[inner])


def test_a_registration_that_does_not_fit(tmp_path):
    _registered_recording(tmp_path)
    path, adata = tmp_path / "S1-T7.lvd", tmp_path / "Adata-S1-T6.mat"
    rec = open_recording(path, adata_file=adata)  # one stack ID, two in the file
    assert "shown as recorded" in rec.problems[0] and rec.series["ch525"].shifts is None
    rec = open_recording(path, adata_file=adata, stack_ids=[6, 7], nbr_piezo_layers=2)
    assert len(rec.problems) == 2 and all("does not fit" in p for p in rec.problems)
    rec = open_recording(path, adata_file=tmp_path / "none.mat", stack_ids=[6, 7])
    assert rec.problems == [] and rec.series["ch525"].shifts is None
    s = rec.series["ch525"]
    np.testing.assert_array_equal(s.image(3, registered=True), s.image(3))


def test_only_the_chosen_files(tmp_path):
    path = _aux(tmp_path, 1000.0, **_signals(1000.0))
    for name in ("S1-T7_ch525.bin", "S1-T7_ch610.bin"):
        _bin(tmp_path / name, 80)
    rec = open_recording(path, files=[tmp_path / "S1-T7_ch610.bin", tmp_path / "S1-T8_ch525.bin", path])
    assert list(rec.series) == ["ch610"] and rec.series["ch610"].linked and not rec.problems
    other = tmp_path / "other"  # without the aux file
    other.mkdir()
    _bin(other / "S1-T7_ch610.bin", 80)
    rec = open_recording(other / "S1-T7.lvd", files=[other / "S1-T7_ch610.bin"])
    assert "no aux file" in rec.problems[0] and rec.aux.shape == (0, 0) and rec.duration == 0
    assert rec.series["ch610"].n_frames == 80 and not rec.series["ch610"].linked


def test_series_of_one_frame_and_wrong_calls():
    s = FrameSeries("x", "eye", np.zeros((2, 2, 1)), [1.0])
    assert s.frame_at(0.9) is None and s.frame_at(2.0) == 0 and s.frame_at(np.nan) is None
    with pytest.raises(IndexError):
        s.image(-1)
    with pytest.raises(ValueError, match="2 times for 1 frames"):
        FrameSeries("x", "eye", np.zeros((2, 2, 1)), [1.0, 2.0])
    with pytest.raises(FileNotFoundError):
        open_recording("no-such-file.lvd")


def test_the_opening_tells_how_far_it_is(tmp_path):
    path = _aux(tmp_path, 1000.0, **_signals(1000.0))
    _wid(tmp_path / "S1-T7_ch610.wid", 80)
    told = []
    rec = open_recording(path, progress=lambda *at: told.append(at))
    assert rec.problems == [] and {what for what, _, _ in told} == {"Aux file", "Times of the images, ch610"}
    assert told[-1] == ("Aux file", 10000, 10000) and ("Times of the images, ch610", 80, 80) in told

    def stop(what, done, total):
        raise KeyError(what)

    with pytest.raises(KeyError):
        open_recording(path, progress=stop)
