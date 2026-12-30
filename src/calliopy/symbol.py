"""The calliopy symbol, a calliope hummingbird, whose feathers open when the program starts and fold when it ends.

The calliope hummingbird has the name of the muse. Its throat is not one patch of colour but single magenta
rays, which the male spreads to be seen. As in the symbol of pyRIS everything that moves is a stiff line that
turns about a pin: the feathers of the wing about the shoulder, those of the tail about its root, the rays of
the throat about the chin. Folded they lie along the body, open they are the symbol. The feathers of the wing
get shorter as a calcium transient decays. Closing is the same film backwards.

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
from .labstyle.tokens import PLOT_LINES

__all__ = ["Film", "open_calliopy", "paint_symbol", "play", "save_icon"]

TILE, CORNER = 256, 54  # the symbol is drawn on a tile of 256 x 256
EDGE = 1.6  # dark line around each feather, by which one sees that they lie over each other
FEATHERS = 11  # of the wing
MIDDLE = 143, 124  # of the open bird, which comes to the middle of the tile

SIDE = 320  # px on the screen
PICTURE = 16  # ms from one picture to the next
SIZES = 16, 24, 32, 48, 64, 128, 256  # px of the pictures in calliopy.ico
FADE, SHUT, OPENING, OPEN = 120, 100, 700, 300  # ms: comes up folded, stays so, opens, stays open, goes


@cache
def lines(small: bool = False) -> list[tuple[str, tuple[float, float], float, float, float, float]]:
    """(colour, pin, length, width, angle folded, angle open) of each line; degrees clockwise from the right.

    ``small``: fewer and wider ones, for icons of 32 px and less.
    """
    out = []
    tail, wing, throat = (3, 4, 3) if small else (5, FEATHERS, 7)
    for i in range(tail):
        at = 2 * i / (tail - 1) - 1  # -1 to 1
        out.append(("tail", (100, 183), 43 - 5 * abs(at), 50 / tail, 128 + 3 * at, 124 + 26 * at))
    for i in range(wing):  # the longest last and on top
        after = 1 - i / (wing - 1)
        length = 42 + 64 * math.exp(-1.5 * after)
        out.append(("wing", (140, 132), length, 30 if small else 128 / wing, 134 - 0.8 * after, 268 - 84 * after))
    for i in range(throat):
        at = 2 * i / (throat - 1) - 1
        out.append(("throat", (172, 107), 36 - 5 * abs(at), (66 if small else 48) / throat, 108 + 14 * at, 94 + 46 * at))
    return out


@cache
def _line(length: float, width: float) -> QtGui.QPainterPath:
    """A feather along x with its pin at 0: narrow at the pin, round at the end."""
    path, half = QtGui.QPainterPath(QtCore.QPointF(0, -width / 4)), width / 2
    path.lineTo(length * 0.45, -half)
    path.lineTo(length - half, -half)
    path.arcTo(QtCore.QRectF(length - width, -half, width, width), 90, -180)
    path.lineTo(length * 0.45, half)
    path.lineTo(0, width / 4)
    path.closeSubpath()
    return path


@cache
def _body() -> QtGui.QPainterPath:
    """Head and body in one, seen from the side, with the bill to the upper right."""
    path = QtGui.QPainterPath(QtCore.QPointF(92, 192))
    path.cubicTo(98, 160, 118, 130, 138, 112)  # back
    path.cubicTo(140, 86, 164, 74, 184, 88)  # head
    path.cubicTo(188, 91, 190, 95, 190, 100)  # forehead, to the bill
    path.cubicTo(189, 108, 186, 113, 184, 121)  # chin
    path.cubicTo(182, 158, 142, 184, 92, 192)  # breast and belly
    path.closeSubpath()
    return path


@cache
def _bill() -> QtGui.QPainterPath:
    path = QtGui.QPainterPath(QtCore.QPointF(182, 87))
    path.quadTo(212, 84, 238, 69)
    path.quadTo(214, 93, 188, 103)
    path.closeSubpath()
    return path


def paint_symbol(p: QtGui.QPainter, opening: float, small: bool = False) -> None:
    """The symbol on its tile, in units of the tile. ``opening``: 0 folded, 1 the symbol. ``small``: for a small icon."""
    window = QtGui.QColor(COLOR["window"])
    colors = {"tail": COLOR["accent_pressed"], "wing": COLOR["accent"], "throat": PLOT_LINES[3]}
    p.save()
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    p.setPen(QtCore.Qt.PenStyle.NoPen)
    p.setBrush(window)
    p.drawRoundedRect(QtCore.QRectF(0, 0, TILE, TILE), CORNER, CORNER)
    p.translate(TILE / 2, TILE / 2)
    p.scale(*[1.2 if small else 1.1] * 2)
    p.translate(-MIDDLE[0], -MIDDLE[1])
    p.setPen(QtGui.QPen(window, 5 if small else EDGE))

    def feathers(kind: str) -> None:
        p.setBrush(QtGui.QColor(colors[kind]))
        for of, (x, y), length, width, folded, opened in lines(small):
            if of == kind:
                turn = QtGui.QTransform().translate(x, y).rotate(folded + (opened - folded) * opening)
                p.drawPath(turn.map(_line(length, width)))

    feathers("tail")
    p.setBrush(QtGui.QColor(COLOR["text" if small else "text_secondary"]))
    p.drawPath(_bill())
    p.setBrush(QtGui.QColor(colors["tail"]))
    p.drawPath(_body())
    if small:
        p.setPen(QtCore.Qt.PenStyle.NoPen)  # one patch, or nothing of it would be left
    feathers("throat")
    if small:
        p.setPen(QtGui.QPen(window, 6))
    feathers("wing")
    p.setPen(QtCore.Qt.PenStyle.NoPen)
    p.setBrush(window)
    p.drawEllipse(QtCore.QPointF(169, 95), *[7 if small else 4.6] * 2)
    p.restore()


def save_icon(path: str | PathLike, sizes: Sequence[int] = SIZES) -> None:
    """Write the symbol as a Windows icon. ``calliopy.ico`` was made with this: do it again when the symbol changes."""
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
    """The symbol opening, or folding when ``closing``, in a small window without a frame. A click ends it."""

    LASTS = FADE + SHUT + OPENING + OPEN + FADE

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
        self.pictures = [self._record(i / (OPENING // PICTURE)) for i in range(OPENING // PICTURE + 1)]
        self.clock = QtCore.QElapsedTimer()
        self.timer = QtCore.QTimer(self)
        self.timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
        self.timer.setInterval(PICTURE)
        self.timer.timeout.connect(self._next)
        self.show_at(0)

    @staticmethod
    def _record(progress: float) -> QtGui.QPicture:
        picture = QtGui.QPicture()
        p = QtGui.QPainter(picture)
        paint_symbol(p, (1 - math.cos(math.pi * progress)) / 2)
        p.end()
        return picture

    def show_at(self, ms: float) -> None:
        """Show the picture at this time of the film."""
        ms = min(max(ms, 0), self.LASTS)
        if self.closing:
            ms = self.LASTS - ms
        progress = min(max((ms - FADE - SHUT) / OPENING, 0), 1)
        self.picture = round(progress * (len(self.pictures) - 1))
        self.setWindowOpacity(min(1, ms / FADE, (self.LASTS - ms) / FADE))
        self.update()

    def play(self) -> None:
        self.show()
        self.raise_()
        self.clock.start()
        self.timer.start()

    def _next(self) -> None:
        """By the clock: a slow computer shows fewer pictures, not a longer film."""
        ms = self.clock.elapsed() - self.held
        if ms > self.LASTS - FADE and self.waiting():
            self.held += ms - (self.LASTS - FADE)
            ms = self.LASTS - FADE
        self.show_at(ms)
        if ms >= self.LASTS:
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

    ``load`` runs in another thread meanwhile, and may only import modules: the bird stays open until it is done.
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
    """Show the bird opening while the modules of the calliopy window are loaded; only once in a process.

    A program that starts calliopy calls this before it imports :mod:`calliopy.app`, otherwise
    :func:`calliopy.app.run` does.
    """
    global _opened
    if not _opened:
        _opened = True
        play(load=lambda: importlib.import_module("calliopy.app._window"))
