"""The wings that open when calliopy starts and fold when it ends."""

import gc
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtTest
from qt_helpers import FakeDialogs, process
from test_app_session import site  # noqa: F401  (fixture)

import calliopy
from calliopy import _qt as qt
from calliopy import symbol


def painted(opening, size=256, small=False, beat=0):
    qt.application()
    image = QtGui.QImage(size, size, QtGui.QImage.Format.Format_ARGB32)
    image.fill(0)
    p = QtGui.QPainter(image)
    p.scale(size / symbol.TILE, size / symbol.TILE)
    symbol.paint_symbol(p, opening, beat, small)
    p.end()
    return pixels(image)


def pixels(image):
    image = image.convertToFormat(QtGui.QImage.Format.Format_ARGB32)
    return np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.width(), 4).astype(int)


def pixels_of(film):
    image = QtGui.QImage(256, 256, QtGui.QImage.Format.Format_ARGB32)
    image.fill(0)
    p = QtGui.QPainter(image)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    p.drawPicture(0, 0, film.pictures[film.picture])
    p.end()
    return pixels(image)


def drawn(picture):
    """Where the wings are."""
    return picture[..., 0] > 120


@pytest.mark.parametrize("closing", [False, True])
def test_the_wings_stay_wings_and_on_their_tile(closing):
    film, opened = symbol.Film(closing), drawn(painted(1)).mean()
    for i in range(len(film.pictures)):
        film.picture = i
        wings = drawn(pixels_of(film))
        assert not wings[:, :3].any() and not wings[:, -3:].any() and not wings[:3].any() and not wings[-3:].any()
        assert np.abs(wings.astype(int) - wings[:, ::-1]).mean() < 0.002  # the two are the same
        assert wings.mean() > 0.6 * opened, i  # never folded so far that only lines are left
    assert pixels_of(film)[0, 0, 3] == 0  # the corners are round


@pytest.mark.parametrize(("closing", "moves"), [(False, [1, -1, 1]), (True, [1, -1])])
def test_they_beat_once(closing, moves):
    """Up, down, up. At the end up, and with one stroke down to rest."""
    film, heights = symbol.Film(closing), []
    for i in range(len(film.pictures)):
        film.picture = i
        wings = drawn(pixels_of(film))
        heights.append(-round(np.nonzero(wings)[0].mean()))  # of the middle of the wings
    steps = [s for s in np.sign(np.diff(heights)) if s]
    assert [a for a, b in zip(steps, steps[1:] + [0], strict=True) if a != b] == moves


def test_the_last_stroke_slows_down():
    film, heights = symbol.Film(closing=True), []
    for i in range(len(film.pictures)):
        film.picture = i
        heights.append(np.nonzero(drawn(pixels_of(film)))[0].mean())
    down = np.diff(heights[int(np.argmin(heights)):])
    third = len(down) // 3
    assert down[:third].sum() > 3 * down[-third:].sum() and down[-3:].max() < 0.2 * down.max()


def test_they_come_to_rest():
    film = symbol.Film()
    film.picture = len(film.pictures) - 1
    assert np.abs(pixels_of(film) - painted(1)).mean() < 0.5
    first, last = symbol.Film(), symbol.Film(closing=True)
    assert np.abs(pixels_of(last) - painted(1)).mean() < 0.5
    last.picture = len(last.pictures) - 1
    assert np.abs(pixels_of(first) - pixels_of(last)).max() <= 1  # closing ends where opening began


def test_icon_file_is_the_symbol(tmp_path):
    file = Path(calliopy.__file__).with_name("calliopy.ico")
    data = file.read_bytes()
    zero, kind, n = struct.unpack_from("<3H", data)
    assert (zero, kind, n) == (0, 1, len(symbol.SIZES))
    for i, size in enumerate(symbol.SIZES):
        length, start = struct.unpack_from("<2I", data, 6 + 16 * i + 8)
        image = QtGui.QImage.fromData(data[start:start + length], "PNG")
        assert image.width() == size and data[6 + 16 * i] == size % 256
        # When the symbol was changed: symbol.save_icon("src/calliopy/calliopy.ico")
        assert np.abs(pixels(image) - painted(1, size, size <= 32)).mean() < 1
    symbol.save_icon(tmp_path / "x.ico", (16, 256))
    assert not QtGui.QIcon(str(tmp_path / "x.ico")).isNull()


@pytest.mark.parametrize("closing", [False, True])
def test_the_film_shows_every_picture_in_order(closing):
    film, seen = symbol.Film(closing), []
    for ms in range(0, film.lasts + 1, 10):
        film.show_at(ms)
        seen.append(film.picture)
    assert sorted(set(seen)) == list(range(len(film.pictures))) and seen == sorted(seen)


def test_it_ends_by_itself():
    start = time.monotonic()
    symbol.play(closing=True)
    lasts = symbol.Film(closing=True).lasts / 1000
    assert lasts - 0.05 <= time.monotonic() - start < lasts + 2


@pytest.mark.parametrize("click", [False, True])
def test_it_stays_open_until_loaded(click):
    done = []

    def load():
        time.sleep(2.7)
        done.append(time.monotonic())

    def look():
        film = next(w for w in qt.application().topLevelWidgets() if isinstance(w, symbol.Film) and w.isVisible())
        assert film.picture == len(film.pictures) - 1 and film.windowOpacity() == 1
        seen.append(film)
        if click:
            QtTest.QTest.mouseClick(film, QtCore.Qt.MouseButton.LeftButton)

    seen = []
    qt.application()
    QtCore.QTimer.singleShot(2300, look)
    symbol.play(load=load)
    assert seen and done and gc.isenabled()  # also after a click everything is loaded


def test_error_while_loading_is_raised():
    def load():
        raise ModuleNotFoundError("no", name="pyqtgraph")

    with pytest.raises(ModuleNotFoundError) as err:
        symbol.play(load=load)
    assert err.value.name == "pyqtgraph" and gc.isenabled()


def test_run_shows_it_before_and_after_the_window(site, monkeypatch):  # noqa: F811
    from calliopy.app import run

    played = []
    monkeypatch.setattr(symbol, "play", lambda closing=False, load=None: played.append(closing) or (load and load()))
    monkeypatch.setattr("matplotlib.use", lambda backend: None)  # for the other tests
    for animation in (True, False):
        played.clear()
        monkeypatch.setattr(symbol, "_opened", False)
        win = run(site, block=False, dialogs=FakeDialogs(), threaded=False, animation=animation)
        assert played == [False] * animation and "calliopy.app._window" in sys.modules
        assert not qt.application().windowIcon().isNull()
        QtCore.QTimer.singleShot(0, win.close)
        win.mainloop()
        process()
        assert played == [False, True] * animation
    symbol._opened = True  # as when the program that starts calliopy has shown it already
    played.clear()
    run(site, block=False, dialogs=FakeDialogs(), threaded=False).close()
    assert played == []


def test_it_needs_nothing_that_takes_long():
    """Otherwise it would come too late."""
    code = "import sys, calliopy.symbol; print([m for m in ('scipy', 'matplotlib', 'numpy', 'calliopy.app') if m in sys.modules])"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60).stdout.strip() == "[]"
