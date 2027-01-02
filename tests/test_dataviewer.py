"""Tests for calliopy.dataviewer: the engine without a window, and the window off the screen."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pytest
from test_recording import START, _aux, _bin, _eye, _registered_recording, _signals

import calliopy.dataviewer
from calliopy import protect
from calliopy.data import FrameSeries, Recording, open_recording
from calliopy.dataviewer import (
    Position,
    Progress,
    Trace,
    area_activity,
    average,
    follow_opening,
    group_files,
    launch_viewer,
    load_channels,
    mean_image,
    save_areas,
    save_png,
    save_tiff,
    save_video,
)
from calliopy.dataviewer._analysis import Stopped, so_far
from calliopy.dataviewer._engine import contrast
from calliopy.dataviewer._export import proportioned
from calliopy.dataviewer._playback import ImageReader, ReadAhead


@pytest.fixture
def recording(tmp_path):
    path = _aux(tmp_path, 1000.0, **_signals(1000.0))
    _bin(tmp_path / "S1-T7_ch525.bin", 80)
    _eye(tmp_path / "S1-T7.eye", 160)
    return path


# ------------------------------------------------------------------ engine
def test_files_are_grouped_by_stack_id():
    names = ["S1-T7.lvd", "S1-T7_ch525.bin", "S1-T70_ch525.wid", "S1-T7_ch525.ini", "S1-T7.eye", "S1-T70.ach", "odd.bin"]
    a, b, c = group_files([Path("x") / n for n in names])
    assert (a.name, a.aux_file, [p.name for p in a.images], [p.name for p in a.texts]) == (
        "S1-T7", Path("x/S1-T7.lvd"), ["S1-T7_ch525.bin", "S1-T7.eye"], ["S1-T7_ch525.ini"])
    assert b.name == "S1-T70" and [p.name for p in b.texts] == ["S1-T70.ach"]
    assert c.name == "odd" and len(c.images) == 1


def test_a_position_moves_every_file(recording):
    pos = Position(open_recording(recording))
    assert pos.time == pytest.approx(START, abs=0.01)
    before_all = pos.time
    pos.go_to_time(5.02)
    assert pos.frames() == {"ch525": 40, "eye": 80}
    pos.step(1)
    assert pos.frames()["ch525"] == 41
    pos.go_to_frame("eye", 100)
    assert pos.frames() == {"ch525": 50, "eye": 100} or pos.frames() == {"ch525": 49, "eye": 100}
    before = pos.time
    pos.play(0.5)
    assert pos.time == pytest.approx(before + 0.5)
    pos.go_to_time(99)
    assert pos.time == 10 and pos.frames() == {"ch525": None, "eye": None}
    pos.play(1)  # from the beginning again
    assert pos.time == before_all
    pos.go_to_time(99)
    pos.step(0)
    assert pos.frames()["ch525"] == 79
    pos.step(-1000)
    assert pos.frames()["ch525"] == 0


def test_a_position_without_times(tmp_path):
    _bin(tmp_path / "S1-T7_ch525.bin", 20)
    _bin(tmp_path / "S1-T7_ch610.bin", 10)
    pos = Position(open_recording(tmp_path / "S1-T7.lvd", files=list(tmp_path.iterdir())))
    assert not pos.by_time
    pos.go_to_loose(12)
    assert pos.frames() == {"ch525": 12, "ch610": 9}
    pos.go_to_frame("ch610", 3)
    pos.step(1)
    assert pos.frames() == {"ch525": 13, "ch610": 9}
    pos.play(0.1)
    assert pos.frames()["ch525"] == 14  # 1.5 frames, the half is kept
    pos.play(0.1)
    assert pos.frames()["ch525"] == 16
    pos.play(10)
    assert pos.frames() == {"ch525": 19, "ch610": 9}
    pos.play(0.1)
    assert pos.frames() == {"ch525": 0, "ch610": 0}  # from the beginning again


def test_what_playback_shows_next(recording, tmp_path):
    pos = Position(open_recording(recording))
    pos.go_to_time(5.02)
    assert pos.coming("ch525", 0.3).tolist() == [40, 41, 42, 43]
    assert pos.until("ch525", 40) == 0 and pos.until("ch525", 42) == pytest.approx(0.18, abs=0.01)
    assert pos.rate("ch525") == pytest.approx(10, rel=0.01)
    pos.go_to_time(8.95)
    coming = pos.coming("ch525", 1.25)  # the recording ends at 10 s, then it begins again
    assert coming[0] == 79 and coming[1:].tolist() == [0, 1, 2] and pos.until("ch525", 0) < 0
    assert pos.coming("ch525", 99).size == 80

    (tmp_path / "other").mkdir()
    _bin(tmp_path / "other" / "S1-T7_ch525.bin", 20)
    _bin(tmp_path / "other" / "S1-T7_ch610.bin", 10)
    pos = Position(open_recording(tmp_path / "other" / "S1-T7.lvd", files=list((tmp_path / "other").iterdir())))
    pos.go_to_loose(8)
    assert pos.coming("ch610", 0.2).tolist() == [8, 9] and pos.coming("ch525", 0.2).tolist() == [8, 9, 10, 11]
    pos.go_to_loose(18)
    assert pos.coming("ch525", 0.2).tolist() == [18, 19, 0, 1] and pos.coming("ch610", 0.2).tolist() == [9, 0, 1]


def test_images_are_read_at_once_as_from_the_map(tmp_path):
    _, s = _registered(tmp_path)
    reader = ImageReader(s)
    for registered in (False, True):
        for frame, n in ((0, 1), (79, 1), (0, 5), (40, 4), (79, 3)):
            inner = (slice(4, -4), slice(6, -6))  # what fills the border depends on the images that are moved together
            np.testing.assert_allclose(reader.image(frame, n, registered)[inner],
                                       mean_image(s, frame, n, registered=registered)[inner], rtol=1e-6)
    with pytest.raises(IndexError, match="no frame 80"):
        reader.image(80)
    reader.close()


def _play(pos, ahead, seconds, clock):
    """Steps of 20 ms; the frames that were shown."""
    shown = []
    for _ in range(round(seconds / 0.02)):
        clock[0] += 0.02
        pos.play(0.02)
        ahead.aim(1.0, late=False)
        ahead.adapt(clock[0], 1.0)
        if (taken := ahead.take("a")) is not None and (not shown or shown[-1] != taken[0][0]):
            shown.append(taken[0][0])
    return shown


def test_images_are_read_ahead(monkeypatch):
    rec = Recording(Path("x.lvd"), np.zeros((1, 100_000)), ["x"], 1000.0)
    data = np.arange(1000, dtype=np.int16).reshape(1, 1, 1000)
    rec.series["a"] = FrameSeries("a", "two-photon", data, np.arange(1000) / 20)
    pos = Position(rec)
    ahead, clock = ReadAhead(pos), [0.0]
    now = []  # calls of the pool are done at once

    class AtOnce:
        def submit(self, function, *args):
            future = Future()
            now.append(args[1])
            future.set_result(function(*args))
            return future

        def shutdown(self, **_):
            pass

    monkeypatch.setattr(ahead, "_pool", AtOnce())
    for _ in range(10):
        ahead.aim(1.0)
    assert ahead.filled(1.0, 1.0) and len(now) == 41  # 2 s and the present one
    assert ahead.take("a")[1].result().tolist() == [[0]]
    assert _play(pos, ahead, 3, clock) == list(range(1, 61)) or pos.time > 2.9
    assert len(now) == len(set(now)) and len(ahead._buffer) <= 42  # each once, and what is over is forgotten
    assert ahead.sparse == 1

    # nothing comes any more: fewer are asked for, and the time goes on
    monkeypatch.setattr(ahead, "_pool", type("Never", (), {"submit": lambda *a: Future(), "shutdown": lambda *a, **k: None})())
    at = pos.time
    _play(pos, ahead, 5, clock)
    assert ahead.sparse > 1 and pos.time == pytest.approx(at + 5)
    monkeypatch.setattr(ahead, "_pool", AtOnce())
    ahead._buffer.clear()
    shown = _play(pos, ahead, 1, clock)
    assert len(shown) >= 1 and all(k % ahead.sparse == 0 for k in shown)
    ahead.close()


def test_the_contrast_is_for_the_whole_recording():
    ramp = np.arange(100.0) * np.ones((4, 5, 1))
    series = [FrameSeries(name, "two-photon", ramp + up, np.arange(100.0))
              for name, up in (("ch525 layer 1", 0), ("ch525 layer 2", 1000), ("ch610 layer 1", 50))]
    levels = contrast([*series, FrameSeries("eye", "eye", np.zeros((2, 2, 0)), [])])
    assert set(levels) == {"ch525", "ch610"}
    assert levels["ch525"][0] < 20 and levels["ch525"][1] > 1080 and 50 < levels["ch610"][0] < 70
    flat = FrameSeries("x", "eye", np.zeros((2, 2, 1)), [0.0])
    assert contrast([flat]) == {"x": (0, 1)}


def test_the_average_is_around_the_frame():
    s = FrameSeries("x", "eye", np.arange(10.0) * np.ones((2, 3, 1)), np.arange(10.0))
    for frame, n, mean in ((5, 1, 5), (5, 3, 5), (5, 4, 4.5), (0, 5, 1), (9, 5, 8)):
        assert mean_image(s, frame, n) == pytest.approx(np.full((2, 3), mean))
    with pytest.raises(IndexError):
        mean_image(s, 10, 3)


def test_channels_are_read_in_blocks(recording):
    rec = open_recording(recording)
    out = load_channels(rec, [3, 0], block=777)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, np.asarray(rec.aux)[[3, 0]].astype(np.float32))


def test_a_trace_keeps_its_peaks_at_every_zoom():
    y = np.zeros(1_000_003, np.float32)
    y[777_777], y[1_000_002] = 5, -3
    trace = Trace(y, 1000.0)
    assert (trace.low, trace.high) == (-3, 5)
    x, v = trace.points(0, 1000.003)
    assert x.size <= 4100 and (v.min(), v.max()) == (-3, 5) and np.all(np.diff(x) > 0)
    assert x[v.argmax()] == pytest.approx(777.777, abs=0.6)
    x, v = trace.points(777, 778)  # every sample
    assert x[v.argmax()] == 777.777 and np.diff(x) == pytest.approx(0.001)
    empty = Trace(np.full(100, np.nan, np.float32), 10.0)
    assert (empty.low, empty.high) == (0, 0) and np.isnan(empty.points(0, 10)[1]).all()
    assert Trace(np.empty(0, np.float32), 10.0).points(0, 1)[0].size == 0


def test_the_engine_needs_no_window():
    code = ("import sys, calliopy.dataviewer, calliopy.data\n"
            "assert not [m for m in sys.modules if m.startswith(('PySide6', 'pyqtgraph', 'calliopy.labstyle'))]")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_the_window_has_no_style_of_its_own():
    for path in Path(calliopy.dataviewer.__file__).parent.glob("*.py"):
        assert not re.findall(r"#[0-9A-Fa-f]{6}\b|setStyleSheet|QFont\(|setFont", path.read_text(encoding="utf-8"))


def _registered(tmp_path, line_shift=2):
    truth = _registered_recording(tmp_path, line_shift=line_shift)
    return truth, open_recording(tmp_path / "S1-T7.lvd", adata_file=tmp_path / "Adata-S1-T6.mat",
                                 stack_ids=[6, 7]).series["ch525"]


@pytest.mark.parametrize("line_shift", [0, 2, -3])
def test_the_activity_of_an_area(tmp_path, monkeypatch, line_shift):
    monkeypatch.setattr("calliopy.dataviewer._analysis._PASS", 15)
    truth, s = _registered(tmp_path, line_shift)
    assert s.line_shift == line_shift
    for rows, columns in (((8, 13), (9, 20)), ((9, 10), (12, 13))):
        area = (slice(*rows), slice(*columns))
        progress = Progress()
        got = area_activity(s, rows, columns, registered=True, progress=progress)
        assert got == pytest.approx(np.full(80, truth[area].mean()), rel=1e-6)  # it does not move any more
        assert progress.percent == 100 and got.dtype == np.float32
        assert area_activity(s, rows, columns) == pytest.approx(s.images(0, 80)[area].mean(axis=(0, 1)), rel=1e-6)
    whole = area_activity(s, (0, 24), (0, 32), registered=True)
    assert np.isfinite(whole).all() and whole == pytest.approx(np.full(80, truth.mean()), rel=0.05)
    with pytest.raises(ValueError, match="not within"):
        area_activity(s, (0, 25), (0, 4))
    progress = Progress()
    progress.stop = True
    with pytest.raises(Stopped):
        area_activity(s, (0, 4), (0, 4), progress=progress)


def test_the_activity_of_an_area_spans_the_recording_at_once(tmp_path, monkeypatch):
    """A few lines of a large area in frames from the first to the last, then all pixels of these frames, then the others."""
    monkeypatch.setattr("calliopy.dataviewer._analysis._PASS", 20)
    monkeypatch.setattr("calliopy.dataviewer._analysis._LARGE", 100)
    monkeypatch.setattr("calliopy.dataviewer._analysis._TOGETHER", 1)
    monkeypatch.setattr("calliopy.dataviewer._analysis._READERS", 1)
    monkeypatch.setattr("calliopy.dataviewer._analysis._READERS_LARGE", 1)
    _, s = _registered(tmp_path)
    out, rough = np.full((2, 80), np.nan, np.float32)
    seen = []

    class Watched(Progress):
        def step(self, n=1):
            super().step(n)
            seen.append((np.isfinite(out), np.isfinite(rough)))

    area_activity(s, (6, 18), (8, 26), registered=True, out=out, rough=rough, progress=Watched())
    first = np.arange(80) % 4 == 0
    exact, lines = seen[18]
    assert not exact.any() and not (lines & ~first).any() and lines.sum() >= 19
    exact, lines = seen[38]
    np.testing.assert_array_equal(lines, first)
    assert exact[first].sum() >= 19 and not exact[~first].any()
    np.testing.assert_array_equal(np.flatnonzero(seen[58][0] & ~first)[:5], [2, 6, 10, 14, 18])
    assert np.isfinite(out).all() and len(seen) == 100
    assert out == pytest.approx(s.images(0, 80, registered=True)[6:18, 8:26].mean(axis=(0, 1)), rel=1e-6)
    small = np.full(80, np.nan, np.float32)
    area_activity(s, (2, 3), (3, 4), rough=small)
    assert np.isnan(small).all()


def test_few_lines_are_moved_to_the_mean_of_all():
    out = np.array([5, np.nan, 7, np.nan, np.nan], np.float32)
    rough = np.array([3, 4, 5, np.nan, 6], np.float32)
    np.testing.assert_array_equal(so_far(out, rough), [5, 6, 7, np.nan, 8])
    np.testing.assert_array_equal(so_far(np.full(5, np.nan, np.float32), rough), rough)


def test_areas_of_files_in_any_layout(tmp_path):
    """Layers, lines along the rows, a header in each frame, and values that are not in a file."""
    values = np.random.default_rng(3).integers(0, 9999, (12, 6, 8), np.uint16)
    records = np.zeros(12, [("head", "<u2", (3,)), ("image", "<u2", (6, 8))])
    records["image"] = values
    records.tofile(tmp_path / "a")
    file = np.memmap(tmp_path / "a", records.dtype, "r")["image"]
    for data in (file.transpose(1, 2, 0), file.transpose(2, 1, 0)[:, :, 1::3], values.transpose(1, 2, 0)):
        s = FrameSeries("a", "eye", data, np.arange(data.shape[2]))
        rough = np.full(data.shape[2], np.nan, np.float32)
        got = area_activity(s, (1, 5), (2, 6), rough=rough)
        assert got == pytest.approx(data[1:5, 2:6].mean(axis=(0, 1)), rel=1e-6)
    with open(tmp_path / "a", "r+b") as fh:
        try:
            fh.truncate(500)
        except OSError:
            return  # Windows: not while it is mapped
    with pytest.raises(OSError, match="cannot be read"):
        area_activity(FrameSeries("a", "eye", file.transpose(1, 2, 0), np.arange(12)), (0, 2), (0, 2))


def test_the_average_of_a_recording(tmp_path):
    truth, s = _registered(tmp_path)
    inner = (slice(4, -4), slice(6, -6))
    np.testing.assert_array_equal(average(s, 3, 60, registered=True)[inner], truth[inner])
    np.testing.assert_allclose(average(s), s.images(0, 80).mean(axis=2), rtol=1e-6)
    with pytest.raises(ValueError, match="no frames"):
        average(s, 5, 5)


# ------------------------------------------------------------------ export
def _grey():
    return np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)


def test_images_and_areas_are_saved(recording, tmp_path):
    Image = pytest.importorskip("PIL.Image")
    import tifffile

    image = np.array([[0, 50, 100], [200, -10, 25]], np.float32)
    save_png(tmp_path / "a.png", image, (0, 100), _grey())
    with Image.open(tmp_path / "a.png") as saved:
        assert np.asarray(saved)[:, :, 0].tolist() == [[0, 128, 255], [255, 0, 64]]
    save_tiff(tmp_path / "a.tif", image)
    np.testing.assert_array_equal(tifffile.imread(tmp_path / "a.tif"), image)
    s = open_recording(recording).series["ch525"]
    save_areas(tmp_path / "a.csv", [("Area 1", s, (0, 2), (3, 4), area_activity(s, (0, 2), (3, 4)))])
    lines = (tmp_path / "a.csv").read_text().splitlines()
    assert len(lines) == 81 and lines[0].startswith("area,image,first_row")
    assert lines[3] == f"Area 1,ch525,1,2,4,4,3,{s.times[2]:.4f},206"


def test_pixels_can_be_wider_than_high():
    image = np.arange(6).reshape(2, 3)
    assert proportioned(image, 1).tolist() == image.tolist()
    assert proportioned(image, 0.5).tolist() == [[0, 1, 2]] * 2 + [[3, 4, 5]] * 2
    assert proportioned(image, 2).tolist() == [[0, 0, 1, 1, 2, 2], [3, 3, 4, 4, 5, 5]]
    assert proportioned(np.zeros((400, 750, 3)), 400 / 750).shape == (750, 750, 3)


def test_a_video_is_saved(recording, tmp_path, monkeypatch):
    ffmpeg = pytest.importorskip("imageio_ffmpeg")
    pytest.importorskip("PIL")
    s = open_recording(recording).series["ch525"]
    path = tmp_path / "out" / "a.mp4"
    path.parent.mkdir()
    save_video(path, s, 0, 80, levels=(0, 8000), lut=_grey(), average=2, rate=10, label=False)
    reader = ffmpeg.read_frames(str(path))
    meta = next(reader)
    frames = [np.frombuffer(f, np.uint8).mean() for f in reader]
    assert (meta["codec"], meta["fps"], len(frames)) == ("h264", 10, 40) and "yuv420p" in meta["pix_fmt"]
    assert np.all(np.diff(frames) > 0)  # the images of _bin get brighter
    assert [p.name for p in path.parent.iterdir()] == ["a.mp4"]
    progress = Progress()
    progress.stop = True
    with pytest.raises(Stopped):
        save_video(path.with_name("b.mp4"), s, 0, 80, levels=(0, 1), lut=_grey(), progress=progress)
    assert [p.name for p in path.parent.iterdir()] == ["a.mp4"]
    with pytest.raises(ValueError, match="no video"):
        save_video(path, s, 5, 5, levels=(0, 1), lut=_grey())

    def refuse(path):
        raise protect.ProtectedError(path)

    monkeypatch.setattr("calliopy.dataviewer._export.check_write", refuse)
    with pytest.raises(protect.ProtectedError):
        save_video(path.with_name("c.mp4"), s, 0, 80, levels=(0, 1), lut=_grey())


# ------------------------------------------------------------------ window
def _place(*pixels):
    from PySide6.QtCore import QRectF

    return QRectF(*pixels)


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("pyqtgraph")
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError as err:
        pytest.skip(f"Qt cannot start here: {err}")
    from calliopy.labstyle import apply_plot_style, apply_style

    app = QApplication.instance() or QApplication([])
    apply_style(app)
    apply_plot_style()
    return app


@pytest.fixture
def show(app):
    windows = []

    def wait(condition, seconds=20):
        end = time.monotonic() + seconds
        while not condition():
            assert time.monotonic() < end, "the window did not get there"
            app.processEvents()
            time.sleep(0.005)

    def show(paths, **registration):
        windows.append(calliopy.dataviewer.open_viewer(paths, **registration))
        return windows[-1], wait

    yield show
    for window in windows:
        window.close()
    app.processEvents()


def test_window_shows_images_and_traces_of_the_same_time(recording, show):
    window, wait = show(sorted(recording.parent.iterdir()))
    wait(lambda: window.traces is not None and len(window.traces.loaded) == 4)
    assert window.problems.isHidden() and [p.series.name for p in window.images] == ["ch525", "eye"]
    window.traces.cursor.setValue(5.02)
    window.traces.cursor.sigDragged.emit(window.traces.cursor)
    wait(lambda: [p.shown for p in window.images] == [(40, 1, True), (80, 1, True)])
    np.testing.assert_array_equal(window.images[0].image.image, 4000 + np.arange(24).reshape(4, 6))
    wait(lambda: window.images[0].frame_box.value() == 41)  # shown from 1, as in MATLAB
    assert window.slider.value() == 5020
    assert window.traces.table.item(3, 1).text() == "5.020"
    window.images[0].frame_box.setValue(11)
    wait(lambda: window.images[0].shown == (10, 1, True) and window.traces.cursor.value() == window.position.time)
    window.average.setValue(3)
    wait(lambda: window.images[0].shown == (10, 3, True))
    window.toggle_play()
    at = window.position.time
    wait(lambda: window.position.time > at + 0.1)
    window.go_to_time(9.99)
    wait(lambda: window.position.time < 5)  # goes on from the beginning
    window.toggle_play()
    assert not window.play_button.isChecked()
    window.go_to_time(10)
    wait(lambda: not window.images[0].image.isVisible())
    assert "scanrate" not in window.text_view.toPlainText() and "FrameGalvo" in window.text_view.toPlainText()


def test_window_says_what_does_not_fit(recording, show):
    folder = recording.parent
    (folder / "S1-T7.xyz").write_bytes(b"?")
    (folder / "S1-T8_ch525.bin").write_bytes(b"\0")
    _bin(folder / "S1-T9_ch525.bin", 5)
    window, wait = show(sorted(folder.iterdir()))
    wait(lambda: window.position is not None)
    assert "S1-T7.xyz cannot be shown" in window.problems._label.text()
    window.recordings.setCurrentIndex(1)
    wait(lambda: window.position is not None)
    assert "S1-T8_ch525.bin cannot be opened" in window.problems._label.text() and not window.images
    window.recordings.setCurrentIndex(2)
    wait(lambda: window.position is not None)
    assert "no aux file" in window.problems._label.text() and window.traces.isHidden()
    window.slider.setValue(3)
    wait(lambda: window.images[0].shown == (3, 1, True))
    assert "Not linked" in window.images[0].state._label.text()


def test_window_shows_registered_images(tmp_path, show):
    truth = _registered_recording(tmp_path)
    window, wait = show([tmp_path / "S1-T7.lvd", tmp_path / "S1-T7_ch525.bin"],
                        adata_file=tmp_path / "Adata-S1-T6.mat", stack_ids=[6, 7])
    wait(lambda: window.images and window.images[0].values is not None)
    panel, inner = window.images[0], (slice(4, -4), slice(6, -6))
    assert panel.shown[2] and "registered" in panel.state._label.text()
    np.testing.assert_array_equal(panel.values[inner], truth[inner])
    area = window.add_area(panel, _place(4, 4, 3, 3))
    area.roi.setSize([6, 4])
    area.roi.setPos([9, 8])
    assert area.pixels() == ((8, 12), (9, 15))
    wait(lambda: area.future.done() and window.traces.area_table.item(0, 1).text() not in ("", "0 %"))
    assert area.values == pytest.approx(np.full(80, truth[8:12, 9:15].mean()), rel=1e-6)
    assert not window.traces.area_plot.isHidden()
    window._update_menus()
    assert window.unregistered.isEnabled() and window.csv_action.isEnabled()
    window.unregistered.setChecked(True)
    wait(lambda: not panel.shown[2] and "unregistered" in panel.state._label.text() and area.future.done())
    np.testing.assert_array_equal(panel.values, panel.series.image(panel.shown[0]))
    assert np.ptp(area.values) > 0
    window.remove_areas()
    assert window.traces.areas == [] and window.traces.area_plot.isHidden() and not window.traces.isHidden()


def test_window_averages_and_exports(recording, tmp_path, show, monkeypatch):
    pytest.importorskip("imageio_ffmpeg")
    out = tmp_path / "out"
    out.mkdir()
    window, wait = show([recording, recording.parent / "S1-T7_ch525.bin"])
    wait(lambda: window.images and window.images[0].values is not None)
    window.colormap.setCurrentText("Grey, sigmoid, inverted")
    assert window.images[0].lut[0, 0] > 250 and window.images[0].lut[-1, 0] < 5
    window.show_average()
    wait(lambda: window._job is None)
    s = window.images[0].series
    np.testing.assert_allclose(window.stills.views[0].values, s.images(0, 80).mean(axis=2), rtol=1e-6)
    window.show_ends(10)
    wait(lambda: window._job is None)
    first, last = window.stills.views
    assert first.image.lut[0, 0] > 250  # the chosen colors, also after the window has been laid out
    np.testing.assert_allclose(last.values, s.images(70, 80).mean(axis=2), rtol=1e-6)
    assert first.levels == last.levels
    first.histogram.setLevels(3, 9000)
    assert last.levels == (3, 9000)

    names = []

    def ask(parent, title, name, ending, kind):
        names.append(name + ending)
        return out / names[-1]

    monkeypatch.setattr("calliopy.dataviewer._window.ask_file", ask)
    monkeypatch.setattr("calliopy.dataviewer._dialogs.ask_file", ask)
    monkeypatch.setattr("calliopy.dataviewer._dialogs.VideoDialog.exec", lambda dialog: dialog.traces.setChecked(True) or 1)
    area = window.add_area(window.images[0], _place(1, 1, 2, 2))
    wait(lambda: area.future.done())
    export = window.menuBar().actions()[1].menu()
    for action in export.actions():
        action.trigger()
    wait(lambda: window._job is None)
    assert names == ["S1-T7_ch525.png", "S1-T7_ch525.tif", "S1-T7_areas.csv", "S1-T7_ch525.mp4"]
    assert window.problems.isHidden(), window.problems._label.text()
    assert sorted(p.name for p in out.iterdir()) == sorted(names) and "is saved" in window.job_status._label.text()

    def broken(*args, **kwargs):
        raise protect.ProtectedError("not into this folder")

    monkeypatch.setattr("calliopy.dataviewer._dialogs.save_tiff", broken)
    export.actions()[1].trigger()
    assert "not into this folder" in window.problems._label.text()


def _on_screen(panel):
    """Width and height of the image in pixels of the screen."""
    panel._area.grab()  # lays it out
    box = panel.image.sceneBoundingRect()
    return box.width(), box.height()


def test_layers_have_one_contrast_that_stays(tmp_path, show):
    path = _aux(tmp_path, 1000.0, **_signals(1000.0))
    _bin(tmp_path / "S1-T7_ch525.bin", 80)
    (tmp_path / "S1-T7_ch525.ini").write_text('[main]\npiezo.nbrlayers = "4"\n')
    window, wait = show([path, tmp_path / "S1-T7_ch525.bin"])
    wait(lambda: len(window.images) == 4 and all(p.values is not None for p in window.images))
    levels = window.images[0].levels
    ranges = [p.histogram.getHistogramRange() for p in window.images]
    for at in (4.0, 5.0, 6.0):
        window.go_to_time(at)
        wait(lambda at=at: all(p.shown and p.shown[0] == p.series.frame_at(at) for p in window.images))
        assert [p.levels for p in window.images] == [levels] * 4
        assert [p.histogram.getHistogramRange() for p in window.images] == ranges
    assert all(p.histogram.scene() is None for p in window.images) and window.adjust.isHidden()
    window.contrast.setChecked(True)
    assert all(p.histogram.scene() is not None for p in window.images) and not window.adjust.isHidden()
    window.images[2].histogram.setLevels(100, 5000)
    assert [p.levels for p in window.images] == [levels, levels, (100, 5000), levels]  # only this one
    window.go_to_time(4.5)
    wait(lambda: window.images[2].shown[0] == window.images[2].series.frame_at(4.5))
    assert window.images[2].levels == (100, 5000)
    window.adjust.click()
    assert len({p.levels for p in window.images}) == 1 and window.images[0].levels != (100, 5000)
    window.contrast.setChecked(False)
    assert all(p.histogram.scene() is None for p in window.images)


def test_the_images_keep_their_places(tmp_path, show):
    path = _aux(tmp_path, 1000.0, **_signals(1000.0))
    _bin(tmp_path / "S1-T7_ch525.bin", 80)
    (tmp_path / "S1-T7_ch525.ini").write_text('[main]\npiezo.nbrlayers = "4"\n')
    window, wait = show([path, tmp_path / "S1-T7_ch525.bin"])
    window.show()
    wait(lambda: len(window.images) == 4 and all(p.values is not None for p in window.images))

    def places():
        window.grab()
        return window.width(), [(p.x(), p.width(), p.view.sceneBoundingRect().getRect()) for p in window.images]

    before = places()
    window.images[0].area_button.click()
    assert window.images[0].view.drawing and places() == before
    window.images[0].area_button.click()
    window.go_to_time(0.5)
    wait(lambda: "No image" in window.images[0].state._label.text())
    assert places() == before


def test_two_photon_images_are_squares(recording, show):
    window, wait = show(sorted(recording.parent.iterdir()))
    window.show()
    wait(lambda: len(window.images) == 2 and all(p.values is not None for p in window.images))
    scan, eye = window.images
    height, width = eye.values.shape
    wide, high = _on_screen(scan)
    assert scan.values.shape == (4, 6) and wide == pytest.approx(high, rel=0.01)
    wide, high = _on_screen(eye)
    assert wide / high == pytest.approx(width / height, rel=0.01)
    window.square.setChecked(False)
    wide, high = _on_screen(scan)
    assert wide / high == pytest.approx(6 / 4, rel=0.01)


def test_an_area_is_drawn_with_the_mouse(recording, show, monkeypatch):
    import pyqtgraph
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtTest import QTest

    monkeypatch.setitem(pyqtgraph.CONFIG_OPTIONS, "mouseRateLimit", 0)  # it leaves out moves that come fast
    window, wait = show([recording, recording.parent / "S1-T7_ch525.bin"])
    window.show()
    wait(lambda: window.images and window.images[0].values is not None)
    panel = window.images[0]

    def drag(x0, y0, x1, y1):
        viewport = panel._area.viewport()
        a, b = (panel._area.mapFromScene(panel.view.mapViewToScene(QPointF(x, y))) for x, y in ((x0, y0), (x1, y1)))
        for near in (QPoint(a.x() + 1, a.y()), a):
            QTest.mouseMove(viewport, near, 20)
        QTest.mousePress(viewport, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, a)
        for k in range(1, 6):
            QTest.mouseMove(viewport, QPoint(a.x() + (b.x() - a.x()) * k // 5, a.y() + (b.y() - a.y()) * k // 5), 20)
        QTest.mouseRelease(viewport, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, b)

    panel.area_button.click()
    assert window.traces.areas == [] and panel.view.drawing
    drag(1, 1, 4, 3)
    area, = window.traces.areas
    assert area.pixels() == ((1, 3), (1, 4)) and not panel.view.drawing
    panel.area_button.click()
    drag(4.9, 3.8, 2.1, 2.1)  # over the first one, from the lower right corner
    assert [a.pixels() for a in window.traces.areas] == [((1, 3), (1, 4)), ((2, 4), (2, 5))]
    window.traces.remove_area(area)
    assert window.clear_button.isEnabled()
    window.clear_button.click()
    assert window.traces.areas == [] and not window.clear_button.isEnabled()
    panel.area_button.click()
    window._stop_drawing()
    assert not panel.view.drawing
    assert window.add_area(panel, _place(-5, -5, 2, 2)) is None


def test_the_window_shows_how_far_the_opening_is(recording, show, monkeypatch):
    go_on = threading.Event()
    real = calliopy.dataviewer._window.open_recording

    def slow(*args, progress, **kwargs):
        progress("Times of the images, ch525", 30, 120)
        go_on.wait(20)
        progress("Times of the images, ch525", 120, 120)
        return real(*args, progress=progress, **kwargs)

    monkeypatch.setattr("calliopy.dataviewer._window.open_recording", slow)
    window, wait = show([recording])
    wait(lambda: window.opening_bar.value() == 25)
    assert window.opening.isVisible() and not window.main_split.isVisible()
    assert window.opening_text.text() == "Opening the recording: Times of the images, ch525, 25 %"
    go_on.set()
    wait(lambda: window.position is not None)
    assert window.main_split.isVisible() and not window.opening.isVisible()


def test_playback_shows_every_image_and_then_the_exact_one(recording, show):
    window, wait = show([recording, *recording.parent.glob("S1-T7_*.bin")])
    wait(lambda: window.images and window.images[0].shown)
    panel, seen = window.images[0], []
    show_it = panel.set_image
    panel.set_image = lambda image, what: (seen.append(what[0]), show_it(image, what))
    window.toggle_play()
    wait(lambda: len(seen) >= 8)
    window.toggle_play()
    assert seen == list(range(seen[0], seen[0] + len(seen)))
    assert "images/s" in window.play_button.toolTip()
    window.average.setValue(5)
    frame = window.position.frames()["ch525"]
    window.go_to_time(window.position.time + 1e-4)
    wait(lambda: panel.shown == (frame, 5, True))
    np.testing.assert_allclose(panel.values, mean_image(panel.series, frame, 5))


def test_areas_without_times(tmp_path, show):
    _bin(tmp_path / "S1-T9_ch525.bin", 5)
    window, wait = show([tmp_path / "S1-T9_ch525.bin"])
    wait(lambda: window.images and window.images[0].values is not None)
    area = window.add_area(window.images[0], _place(1, 1, 2, 2))
    wait(lambda: area.future.done())
    assert not window.traces.isHidden() and area.x.tolist() == [1, 2, 3, 4, 5]
    window.traces.moved.emit(3.2)
    wait(lambda: window.images[0].shown[0] == 2 and window.traces.area_cursor.value() == 3)


def test_the_program_opens_and_reports(recording, app):
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    code = ("import sys\nfrom PySide6.QtCore import QTimer\nimport calliopy.dataviewer.__main__ as m\n"
            "import calliopy.dataviewer as d\nopen_viewer = d.open_viewer\n"
            "def quick(paths, **more):\n    w = open_viewer(paths, **more)\n    QTimer.singleShot(1000, w.close)\n    return w\n"
            "d.open_viewer = quick\nsys.exit(m.main(sys.argv[1:]))")
    done = subprocess.run([sys.executable, "-c", code, str(recording)], env=env, check=False,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and "Traceback" not in done.stderr, done.stderr
    with pytest.raises(ValueError):
        launch_viewer([])


@pytest.mark.parametrize("wait", [0, 4])
def test_the_viewer_closes_with_the_program_that_opened_it(recording, app, monkeypatch, wait):
    pytest.importorskip("imageio_ffmpeg")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    viewer = launch_viewer([recording], attached=True)
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            viewer.wait(wait or 0.01)  # it is open, or just opening
        viewer.stdin.close()
        assert viewer.wait(30) == 0
        told = []
        ended = follow_opening(viewer.stdout, lambda *at: told.append(at))
        assert ended == (told[-1:] == [(None, 100)]) and (ended or not wait)
    finally:
        viewer.kill()


def test_launch_passes_the_registration_on(monkeypatch):
    pytest.importorskip("imageio_ffmpeg")
    called = []
    monkeypatch.setattr("subprocess.Popen", called.append)
    launch_viewer(["a.bin"], adata_file="x.mat", stack_ids=[np.int64(6), 7])
    assert called[0][3:] == ["--adata=x.mat", "--stacks=6,7", "a.bin"]
