"""Images read ahead of the playback, without a window."""

from __future__ import annotations

import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import zip_longest

import numpy as np

from ..data import FrameSeries
from ._analysis import _Parts
from ._engine import Position

_AHEAD = 2.0  # seconds of playback
_LOW = 0.4  # seconds of playback in the buffer under which fewer images are read
_MEMORY = 400e6  # bytes of all images that are read ahead
_READERS = 8
_UNDER_WAY = 8e6  # bytes that are asked for at the same time; more would only make each image come later
_RATE = 30.0  # images per second and series that are shown at most


class ImageReader:
    """Reads images of one series, each with a single request to the disk or server; for several threads."""

    def __init__(self, series: FrameSeries):
        self.series = series
        self._parts = _Parts(series.data)
        self._one = threading.Lock()  # a video decodes one image at a time
        self._lock = threading.Lock()
        self._recent: dict[tuple[int, bool], Future] = {}  # the images of the last averages, which overlap

    def _single(self, frame: int, registered: bool) -> np.ndarray:
        height, width = self.series.data.shape[:2]
        if self._parts.own is None:
            with self._one:
                image = self._parts.read(frame, 0, height, 0, width)
        else:
            image = self._parts.read(frame, 0, height, 0, width)
        image = self.series.move(image[:, :, None], frame)[:, :, 0] if registered else image
        if image.dtype == np.int16 and image.min() >= 0:
            image = image.astype(np.uint16)  # the same values, which are drawn much faster
        return np.ascontiguousarray(image)

    def _shared(self, frame: int, registered: bool, keep: int) -> np.ndarray:
        key = frame, registered
        with self._lock:
            found = self._recent.get(key)
            if mine := found is None:
                found = self._recent[key] = Future()
                while len(self._recent) > keep:
                    del self._recent[next(iter(self._recent))]
        if mine:
            try:
                found.set_result(self._single(frame, registered))
            except BaseException as err:  # noqa: BLE001 - those who wait for it get it
                found.set_exception(err)
                with self._lock:
                    self._recent.pop(key, None)
        return found.result()

    def image(self, frame: int, n: int = 1, registered: bool = False) -> np.ndarray:
        """As :func:`calliopy.dataviewer.mean_image`: the 0-based ``frame``, or the average of ``n`` around it."""
        if not 0 <= frame < self.series.n_frames:
            raise IndexError(f"{self.series.name}: no frame {frame}, there are {self.series.n_frames}")
        if n <= 1:
            return self._single(frame, registered)
        frames = range(max(frame - n // 2, 0), min(max(frame - n // 2 + n, 1), self.series.n_frames))
        total = np.zeros(self.series.data.shape[:2], np.float64)
        for k in frames:
            total += self._shared(k, registered, n + 2 * _READERS)
        return (total / len(frames)).astype(np.float32)

    def close(self) -> None:
        self._parts.close()


class ReadAhead:
    """The next images of every series, read by several threads into a buffer of limited size.

    The time of the playback goes on whatever the disk does. What comes too late is left out, and if that
    is most of them only every second, third, ... image is read, so that those that are shown come
    regularly. All methods but :meth:`image` are for one thread.
    """

    def __init__(self, position: Position):
        self.position = position
        self.readers = {name: ImageReader(s) for name, s in position.rec.series.items()}
        self._pool = ThreadPoolExecutor(_READERS, "playback")
        self._buffer: dict[tuple, Future] = {}  # by series, frame, average, registered
        self._plan: dict[str, list[tuple]] = {}
        self.start(0.0)

    def start(self, now: float) -> None:
        """Playback begins, or has jumped, at ``now`` (s on any clock)."""
        self.sparse = 1  # 2: every second image of those that would be shown, and so on
        self._patience = 5.0
        self._needed = 0.0  # images per second, if none is left out
        self._came: deque[float] = deque(maxlen=1000)  # when each image was there
        self._changed = now
        self.read_times: deque[float] = deque(maxlen=40)

    def image(self, name: str, frame: int, n: int = 1, registered: bool = False) -> np.ndarray:
        return self.readers[name].image(frame, n, registered)

    def _timed(self, *what) -> np.ndarray:
        begin = time.monotonic()
        image = self.image(*what)
        end = time.monotonic()
        self.read_times.append(end - begin)
        self._came.append(end)
        return image

    def aim(self, speed: float, n: int = 1, registered: bool = False, late: bool = True) -> None:
        """Read what comes next at ``speed`` (recording seconds per second), and forget what is over. ``late``: also what
        will probably come after its time; else the time of the disk is kept for the images after it."""
        one_of_each = sum(r.series.data.shape[0] * r.series.data.shape[1] * (4 if n > 1 else r.series.data.dtype.itemsize)
                          for r in self.readers.values())
        most = max(int(_MEMORY / max(one_of_each, 1)), 2)
        at_once = int(np.clip(_UNDER_WAY * len(self.readers) / max(one_of_each, 1), 2, _READERS))
        self._plan, self._needed = {}, 0.0
        for name in self.readers:
            rate = speed * self.position.rate(name)
            step = max(int(np.ceil(rate / _RATE - 0.05)), 1)
            self._needed += rate / step
            step *= self.sparse
            coming = self.position.coming(name, _AHEAD * speed)
            frames = [int(coming[0]) // step * step, *(int(k) for k in coming[1:] if k % step == 0)] if coming.size else []
            self._plan[name] = [(name, k, n, registered) for k in frames[:most]]
        wanted = [key for keys in zip_longest(*self._plan.values()) for key in keys if key is not None]
        keep = set(wanted)
        for key in [k for k in self._buffer if k not in keep]:
            self._buffer.pop(key).cancel()
        waiting = sum(not f.done() for f in self._buffer.values())
        lead = 0.0 if late or not self.read_times else min(1.5 * float(np.median(self.read_times)), 1.0) * speed
        for key in wanted:
            if waiting >= at_once:
                break
            if key not in self._buffer and not 0 <= self.position.until(*key[:2]) < lead:
                self._buffer[key] = self._pool.submit(self._timed, *key)
                waiting += 1

    def filled(self, seconds: float, speed: float) -> bool:
        """Are all images of the next ``seconds`` of playback there?"""
        for name, keys in self._plan.items():
            coming = set(self.position.coming(name, seconds * speed).tolist())
            if not all(self._there(key) for k, key in enumerate(keys) if k == 0 or key[1] in coming):
                return False
        return True

    def _there(self, key: tuple) -> bool:
        return key in self._buffer and self._buffer[key].done()

    def take(self, name: str) -> tuple[tuple[int, int, bool], Future] | None:
        """The image for the present position, None if it is not there yet: what it is (frame, average, registered) and the image."""
        keys = self._plan.get(name)
        return (keys[0][1:], self._buffer[keys[0]]) if keys and self._there(keys[0]) else None

    def _affordable(self, now: float) -> int:
        """Every how many-th image can be read, by how many came in the last second; some are kept to fill the buffer."""
        came = sum(t > now - 1 for t in list(self._came))
        return int(np.ceil(self._needed / max(0.8 * came, 0.1)))

    def begin(self, now: float, speed: float) -> None:
        """The wait for the first images is over."""
        self._changed = now
        if not self.filled(_LOW, speed):
            self.sparse = min(max(self._affordable(now), 1), 100)

    def adapt(self, now: float, speed: float) -> None:
        """Read fewer images if there are only few left in the buffer, and more again after it has gone well for a while.
        Called at every step of the playback."""
        if now - self._changed < 1.0:
            return  # what was changed needs a moment to show
        if not self.filled(_LOW, speed):
            if (sparse := self._affordable(now)) > self.sparse or now - self._changed > 4:
                self.sparse = min(max(sparse, self.sparse + 1), 100)
                self._patience = min(2 * self._patience, 60.0)
                self._changed = now
        elif self.sparse > 1 and now - self._changed > self._patience:
            self.sparse -= 1
            self._changed = now

    def close(self) -> None:
        """Stop reading; the files are closed when the last image that is under way has come."""
        self._buffer.clear()

        def end() -> None:
            self._pool.shutdown(cancel_futures=True)
            for reader in self.readers.values():
                reader.close()

        threading.Thread(target=end, daemon=True).start()
