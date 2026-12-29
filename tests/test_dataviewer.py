"""Tests for calliopy.dataviewer: the engine without a window, and the window off the screen."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from test_recording import START, _aux, _bin, _eye, _signals

import calliopy.dataviewer
from calliopy.data import FrameSeries, open_recording
from calliopy.dataviewer import (
    Position,
    Trace,
    group_files,
    launch_viewer,
    load_channels,
    mean_image,
)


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
    pos.go_to_time(5.02)
    assert pos.frames() == {"ch525": 40, "eye": 80}
    pos.step(1)
    assert pos.frames()["ch525"] == 41
    pos.go_to_frame("eye", 100)
    assert pos.frames() == {"ch525": 50, "eye": 100} or pos.frames() == {"ch525": 49, "eye": 100}
    before = pos.time
    assert pos.play(0.5) and pos.time == pytest.approx(before + 0.5)
    pos.go_to_time(99)
    assert pos.time == 10 and pos.frames() == {"ch525": None, "eye": None} and not pos.play(1)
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
    assert pos.play(0.1) and pos.frames()["ch525"] == 14  # 1.5 frames, the half is kept
    assert pos.play(0.1) and pos.frames()["ch525"] == 16
    assert not pos.play(10) and pos.frames() == {"ch525": 19, "ch610": 9}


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


# ------------------------------------------------------------------ window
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

    def show(paths):
        windows.append(calliopy.dataviewer.open_viewer(paths))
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
    wait(lambda: [p.shown for p in window.images] == [(40, 1), (80, 1)])
    np.testing.assert_array_equal(window.images[0].image.image, 4000 + np.arange(24).reshape(4, 6))
    wait(lambda: window.images[0].frame_box.value() == 41)  # shown from 1, as in MATLAB
    assert window.slider.value() == 5020
    assert window.traces.table.item(3, 1).text() == "5.020"
    window.images[0].frame_box.setValue(11)
    wait(lambda: window.images[0].shown == (10, 1) and window.traces.cursor.value() == window.position.time)
    window.average.setValue(3)
    wait(lambda: window.images[0].shown == (10, 3))
    window.toggle_play()
    at = window.position.time
    wait(lambda: window.position.time > at + 0.1)
    window.go_to_time(9.99)
    wait(lambda: not window.play_button.isChecked())  # stops at the end
    assert window.images[0].image.isVisible() is False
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
    assert "no aux file" in window.problems._label.text() and window.traces is None
    window.slider.setValue(3)
    wait(lambda: window.images[0].shown == (3, 1))
    assert "Not linked" in window.images[0].state._label.text()


def test_the_program_opens_and_reports(recording, app):
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    code = ("import sys\nfrom PySide6.QtCore import QTimer\nimport calliopy.dataviewer.__main__ as m\n"
            "import calliopy.dataviewer as d\nopen_viewer = d.open_viewer\n"
            "def quick(paths):\n    w = open_viewer(paths)\n    QTimer.singleShot(1000, w.close)\n    return w\n"
            "d.open_viewer = quick\nsys.exit(m.main(sys.argv[1:]))")
    done = subprocess.run([sys.executable, "-c", code, str(recording)], env=env, check=False,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and "Traceback" not in done.stderr, done.stderr
    with pytest.raises(ValueError):
        launch_viewer([])
