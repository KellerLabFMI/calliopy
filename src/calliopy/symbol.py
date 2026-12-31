"""The calliopy symbol, the two wings of a hummingbird, that open when the program starts and fold when it ends.

The calliope hummingbird has the name of the muse. As in the symbol of pyRIS everything is a stiff line that
turns about a pin: the feathers of each wing, whose pins lie along its arm. The outer feather is the longest
and forms the front edge, the others get shorter towards the body. The wings slope down at first, open and
beat once, the front edge ahead and the other feathers after it. At the end they rise
once more, and the stroke down gets slower until they are folded again.

This module is not in :mod:`calliopy.app`, because it has to be there before that is loaded, which takes longest.
"""

from __future__ import annotations

import gc
import importlib
import math
import struct
import threading
from collections.abc import Callable, Sequence
from functools import cache
from os import PathLike
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from . import _qt as qt
from .labstyle import COLOR

__all__ = ["Film", "open_calliopy", "paint_symbol", "play", "save_icon"]

TILE, CORNER = 256, 54  # the symbol is drawn on a tile of 256 x 256
EDGE = 0.8  # dark line around each feather, by which one sees that they lie over each other
SCALE = 0.88  # of the wings on the tile, so that they stay on it also when they are stretched out
SHOULDER = 9, 146  # from the middle of the tile, and from its top
ARM = 20  # length of the part of the wing with the pins
FRONT, FAN = 36, 78  # degrees: the front edge above the horizontal, and from there to the innermost feather
FOLDED, FOLDED_FAN = -45, 47  # the same at the start and the end: still spread, otherwise only lines are left

SIDE = 320  # px on the screen
PICTURE = 16  # ms from one picture to the next
SIZES = 16, 24, 32, 48, 64, 128, 256  # px of the pictures in wings.ico
FADE, STILL, OPENING, FOLDING, OPEN = 120, 60, 1400, 1200, 300  # ms: comes up, stands still, opens or folds, stays open if it opened, goes


@cache
def feathers(small: bool = False) -> list[tuple[float, float, float]]:
    """(place from the front edge, 0, to the body, 1; length; width) of each feather of a wing, the outer one last.

    ``small``: fewer and wider ones, for icons of 32 px and less.
    """
    n, width, short = (5, 21, 44) if small else (13, 7.5, 34)
    places = [1 - i / (n - 1) for i in range(n)]
    return [(at, short + (104 - short) * math.exp(-1.7 * at), width) for at in places]


def _smooth(x: float) -> float:
    return (1 - math.cos(math.pi * min(max(x, 0), 1))) / 2


RAISED = 0.3  # time within the beat at which the wings are highest


def _beat(time: float) -> float:
    """Degrees by which the one beat (``time`` 0 to 1) turns a feather: up, down, and back."""
    if not 0 < time < 1:
        return 0
    return 46 * math.sin(math.pi * time) * (math.sin(2 * math.pi * time) - 0.08 * math.sin(math.pi * time))


def paint_symbol(p: QtGui.QPainter, opening: float, beat: float = 0, small: bool = False) -> None:
    """The symbol on its tile, in units of the tile.

    ``opening``: 0 folded, 1 the symbol. ``beat``: time within the beat, 0 and from 1.1 on at rest.
    ``small``: for a small icon.
    """
    window, front, inner = (QtGui.QColor(COLOR[role]) for role in ("window", "accent", "accent_pressed"))
    p.save()
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    p.setPen(QtCore.Qt.PenStyle.NoPen)
    p.setBrush(window)
    p.drawRoundedRect(QtCore.QRectF(0, 0, TILE, TILE), CORNER, CORNER)
    p.translate(TILE / 2, TILE / 2)
    p.scale(SCALE, SCALE)
    p.translate(0, SHOULDER[1] - TILE / 2)
    front_edge, fan = (a + (b - a) * opening for a, b in ((FOLDED, FRONT), (FOLDED_FAN, FAN)))
    for at, length, width in feathers(small):
        turned = _beat(beat - 0.1 * at)  # the inner ones follow the front edge
        angle = front_edge - fan * at + turned * opening
        arm = front_edge + _beat(beat) * opening
        pin = [ARM * (1 - at) * f(math.radians(arm)) for f in (math.cos, math.sin)]
        tip = [length * f(math.radians(angle)) for f in (math.cos, math.sin)]
        color = QtGui.QColor.fromRgbF(*(a + (b - a) * at for a, b in
                                        zip(front.getRgbF()[:3], inner.getRgbF()[:3], strict=True)))
        for side in (-1, 1):
            start = QtCore.QPointF(side * (SHOULDER[0] + pin[0]), -pin[1])
            end = start + QtCore.QPointF(side * tip[0], -tip[1])
            for pen, wide in ((window, width + 2 * EDGE * (4 if small else 1)), (color, width)):
                p.setPen(QtGui.QPen(pen, wide, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap))
                p.drawLine(start, end)
    p.restore()


def save_icon(path: str | PathLike, sizes: Sequence[int] = SIZES) -> None:
    """Write the symbol as a Windows icon. ``wings.ico`` was made with this.

    When the symbol changes, do it again under a new name: Windows keeps the picture that it has for a file name.
    ``calliopy.bat`` then has to replace the shortcuts with the name before.
    """
    qt.application()
    pictures = []
    for size in sizes:
        image = QtGui.QImage(size, size, QtGui.QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(QtCore.Qt.GlobalColor.transparent)
        p = QtGui.QPainter(image)
        p.scale(size / TILE, size / TILE)
        paint_symbol(p, 1, small=size <= 32)
        p.end()
        data = QtCore.QBuffer()
        data.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
        image.save(data, "PNG")
        pictures.append(data.data().data())
    header, start = struct.pack("<3H", 0, 1, len(sizes)), 6 + 16 * len(sizes)
    for size, picture in zip(sizes, pictures, strict=True):
        header += struct.pack("<4B2H2I", size % 256, size % 256, 0, 0, 1, 32, len(picture), start)
        start += len(picture)
    Path(path).write_bytes(header + b"".join(pictures))


class Film(QtWidgets.QWidget):
    """The wings opening and beating once, or when ``closing`` rising once and folding.

    A small window without a frame. A click ends it.
    """

    ended = QtCore.Signal()

    def __init__(self, closing: bool = False, waiting: Callable[[], bool] = lambda: False):
        qt.application()
        super().__init__(None, QtCore.Qt.WindowType.SplashScreen | QtCore.Qt.WindowType.FramelessWindowHint)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_QuitOnClose, False)  # calliopy goes on after it
        self.setWindowTitle("calliopy")
        self.setFixedSize(SIDE, SIDE)
        screen = QtGui.QGuiApplication.screenAt(QtGui.QCursor.pos()) or QtGui.QGuiApplication.primaryScreen()
        self.move(screen.availableGeometry().center() - self.rect().center())
        self.closing, self.waiting = closing, waiting
        self.held = 0  # ms that it stood still, open, because of waiting()
        # Each picture is recorded, to be painted with one call: while another thread loads modules every call may have to wait
        self.moving = FOLDING if closing else OPENING
        n = self.moving // PICTURE
        self.pictures = [self._record(i / n, closing) for i in range(n + 1)]
        self.lasts = FADE + STILL + self.moving + (STILL if closing else OPEN) + FADE
        self.clock = QtCore.QElapsedTimer()
        self.timer = QtCore.QTimer(self)
        self.timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
        self.timer.setInterval(PICTURE)
        self.timer.timeout.connect(self._next)
        self.show_at(0)

    @staticmethod
    def _record(progress: float, closing: bool) -> QtGui.QPicture:
        picture = QtGui.QPicture()
        p = QtGui.QPainter(picture)
        if closing:
            down = max(progress - 0.25, 0) / 0.75
            paint_symbol(p, 1 - _smooth(down**0.6), RAISED * min(progress / 0.25, 1))  # fast at first, then ever slower
        else:
            paint_symbol(p, _smooth(progress / 0.45), 1.1 * max(progress - 0.2, 0) / 0.8)
        p.end()
        return picture

    def show_at(self, ms: float) -> None:
        """Show the picture at this time of the film."""
        ms = min(max(ms, 0), self.lasts)
        progress = min(max((ms - FADE - STILL) / self.moving, 0), 1)
        self.picture = round(progress * (len(self.pictures) - 1))
        self.setWindowOpacity(min(1, ms / FADE, (self.lasts - ms) / FADE))
        self.update()

    def play(self) -> None:
        self.show()
        self.raise_()
        self.clock.start()
        self.timer.start()

    def _next(self) -> None:
        """By the clock: a slow computer shows fewer pictures, not a longer film."""
        ms = self.clock.elapsed() - self.held
        if ms > self.lasts - FADE and self.waiting():
            self.held += ms - (self.lasts - FADE)
            ms = self.lasts - FADE
        self.show_at(ms)
        if ms >= self.lasts:
            self._end()

    def _end(self) -> None:
        if self.timer.isActive():
            self.timer.stop()
            self.hide()
            self.ended.emit()

    def mousePressEvent(self, event) -> None:
        self._end()

    def paintEvent(self, event) -> None:
        p = QtGui.QPainter(self)
        p.scale(self.width() / TILE, self.height() / TILE)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        p.drawPicture(0, 0, self.pictures[self.picture])


def play(closing: bool = False, load: Callable[[], object] | None = None) -> None:
    """Show the film and return when it is over.

    ``load`` runs in another thread meanwhile, and may only import modules: the wings stay open until it is done.
    Its error is raised here.
    """
    errors: list[BaseException] = []

    def work() -> None:
        try:
            load()
        except BaseException as err:  # noqa: BLE001 - raised below
            errors.append(err)

    thread = threading.Thread(target=work, name="load", daemon=True)
    film, loop = Film(closing, thread.is_alive), QtCore.QEventLoop()
    film.ended.connect(loop.quit)
    collect = gc.isenabled()
    gc.disable()  # it could delete objects of Qt in the other thread
    try:
        film.play()
        if load is not None:
            thread.start()
        loop.exec()
        if load is not None:
            thread.join()  # it still runs if a click ended the film
    finally:
        if collect:
            gc.enable()
    film.deleteLater()
    if errors:
        raise errors[0]


_opened = False


def open_calliopy() -> None:
    """Show the wings opening while the modules of the calliopy window are loaded; only once in a process.

    A program that starts calliopy calls this before it imports :mod:`calliopy.app`, otherwise
    :func:`calliopy.app.run` does.
    """
    global _opened
    if not _opened:
        _opened = True
        play(load=lambda: importlib.import_module("calliopy.app._window"))
