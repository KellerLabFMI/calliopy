"""The bird that opens when calliopy starts and folds when it ends."""

import gc
import struct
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
from calliopy.app import _bird


def painted(opening, size=256, small=False):
    qt.application()
    image = QtGui.QImage(size, size, QtGui.QImage.Format.Format_ARGB32)
    image.fill(0)
    p = QtGui.QPainter(image)
    p.scale(size / _bird.TILE, size / _bird.TILE)
    _bird.paint_symbol(p, opening, small)
    p.end()
    return pixels(image)


def pixels(image):
    image = image.convertToFormat(QtGui.QImage.Format.Format_ARGB32)
    return np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.width(), 4).astype(int)


def test_the_bird_stays_on_its_tile():
    tile = painted(0)[128, 3]
    for opening in np.linspace(0, 1, 21):
        picture = painted(opening)
        for edge in (picture[60:196, :3], picture[60:196, -3:], picture[:3, 60:196], picture[-3:, 60:196]):
            assert np.abs(edge - tile).max() <= 1, opening
    assert picture[0, 0, 3] == 0  # the corners are round


def test_wing_and_throat_open():
    def seen(opening):
        blue, green, red = np.moveaxis(painted(opening)[..., :3], 2, 0)
        return ((blue > 200) & (red < 150)).sum(), ((red > 200) & (green < 170)).sum()

    wings, throats = zip(*(seen(o) for o in (0, 0.5, 1)), strict=True)
    assert wings[0] < wings[1] < wings[2] and wings[2] > 3 * wings[0]
    assert throats[0] < throats[1] < throats[2]


def test_icon_file_is_the_symbol(tmp_path):
    file = Path(calliopy.__file__).with_name("calliopy.ico")
    data = file.read_bytes()
    zero, kind, n = struct.unpack_from("<3H", data)
    assert (zero, kind, n) == (0, 1, len(_bird.SIZES))
    for i, size in enumerate(_bird.SIZES):
        length, start = struct.unpack_from("<2I", data, 6 + 16 * i + 8)
        image = QtGui.QImage.fromData(data[start:start + length], "PNG")
        assert image.width() == size and data[6 + 16 * i] == size % 256
        # When the symbol was changed: _bird.save_icon("src/calliopy/calliopy.ico")
        assert np.abs(pixels(image) - painted(1, size, size <= 32)).mean() < 1
    _bird.save_icon(tmp_path / "x.ico", (16, 256))
    assert not QtGui.QIcon(str(tmp_path / "x.ico")).isNull()


def test_closing_is_opening_backwards():
    opens, closes = _bird.Film(), _bird.Film(closing=True)
    seen = []
    for ms in range(0, _bird.Film.LASTS + 1, 20):
        opens.show_at(ms)
        closes.show_at(_bird.Film.LASTS - ms)
        assert closes.picture == opens.picture
        seen.append(opens.picture)
    assert seen[0] == 0 and seen[-1] == len(opens.pictures) - 1 and seen == sorted(seen)


def test_it_ends_by_itself():
    start = time.monotonic()
    _bird.play(closing=True)
    assert _bird.Film.LASTS / 1000 - 0.05 <= time.monotonic() - start < _bird.Film.LASTS / 1000 + 2


@pytest.mark.parametrize("click", [False, True])
def test_it_stays_open_until_loaded(click):
    done = []

    def load():
        time.sleep(1.8)
        done.append(time.monotonic())

    def look():
        film = next(w for w in qt.application().topLevelWidgets() if isinstance(w, _bird.Film) and w.isVisible())
        assert film.picture == len(film.pictures) - 1 and film.windowOpacity() == 1
        seen.append(film)
        if click:
            QtTest.QTest.mouseClick(film, QtCore.Qt.MouseButton.LeftButton)

    seen = []
    qt.application()
    QtCore.QTimer.singleShot(1600, look)
    _bird.play(load=load)
    assert seen and done and gc.isenabled()  # also after a click everything is loaded


def test_error_while_loading_is_raised():
    def load():
        raise ModuleNotFoundError("no", name="pyqtgraph")

    with pytest.raises(ModuleNotFoundError) as err:
        _bird.play(load=load)
    assert err.value.name == "pyqtgraph" and gc.isenabled()


def test_run_shows_it_before_and_after_the_window(site, monkeypatch):  # noqa: F811
    from calliopy.app import run

    played = []
    monkeypatch.setattr(_bird, "play", lambda closing=False, load=None: played.append(closing) or (load and load()))
    monkeypatch.setattr("matplotlib.use", lambda backend: None)  # for the other tests
    for animation in (True, False):
        played.clear()
        win = run(site, block=False, dialogs=FakeDialogs(), threaded=False, animation=animation)
        assert played == [False] * animation and "calliopy.app._window" in sys.modules
        assert not qt.application().windowIcon().isNull()
        QtCore.QTimer.singleShot(0, win.close)
        win.mainloop()
        process()
        assert played == [False, True] * animation
