"""Frame access to AVI files (RIFF, OpenDML) for overhead-camera videos.

Stand-in for the part of MATLAB ``VideoReader`` that calliope ``10_Behavior/preprocess_owl.m``
uses. Private: the public entry points are :func:`calliopy.behavior.preprocess_owl` (which
takes any frame source) and :func:`calliopy.kalliope.preprocess_owl_exp`.
"""

from __future__ import annotations

import io
import logging
import struct
from os import PathLike
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# fccHandler / biCompression values of uncompressed 24-bit DIB frames
_DIB = {b"\x00\x00\x00\x00", b"DIB ", b"RGB ", b"raw "}
_MJPEG = {b"MJPG", b"mjpg", b"AVRn", b"LJPG", b"dmb1"}


def _decode_jpeg(buf: bytes) -> np.ndarray:
    """Decode one baseline JPEG image to ``uint8`` ``(height, width, 3)``.

    Decoded with Pillow (imported here, when a compressed frame is first read).
    """
    from PIL import Image

    with Image.open(io.BytesIO(buf)) as im:
        if im.mode not in ("L", "RGB"):
            im = im.convert("RGB")
        img = np.asarray(im)
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    return np.ascontiguousarray(img[:, :, :3])


class AviFrames:
    """The video frames of an AVI file, read on demand.

    Indexes the ``##dc``/``##db`` chunks of every ``movi`` list (``RIFF AVI`` and the
    OpenDML ``RIFF AVIX`` extensions) of the first video stream. Frames are decoded when
    accessed: ``MJPG`` (Motion-JPEG) with Pillow, and
    uncompressed 24-bit bottom-up BGR DIB.

    Behaves as a read-only array of shape ``(height, width, 3, n_frames)`` ``uint8`` for
    the indexing :func:`calliopy.behavior.preprocess_owl` does (``frames[:, :, :, k]``).

    Parameters
    ----------
    path : path
        The ``.avi`` file.

    Attributes
    ----------
    shape : tuple
        ``(height, width, 3, n_frames)``.
    frame_rate : float
        ``rate / scale`` of the video stream header (MATLAB ``VideoReader.FrameRate``).
    fourcc : bytes
        Compression of the video stream.

    Notes
    -----
    A chunk of size 0 (a frame the writer dropped) is returned as the previous frame;
    whether MATLAB's ``VideoReader`` does the same was not checked (the test recordings
    have none).
    """

    def __init__(self, path: str | PathLike):
        self.path = Path(path)
        self._parse()

    # ------------------------------------------------------------------ parsing
    def _parse(self) -> None:
        offsets: list[int] = []
        sizes: list[int] = []
        fourcc = None
        width = height = None
        rate = scale = None
        stream = None  # two-digit prefix of the video stream chunks
        with open(self.path, "rb") as f:
            f.seek(0, 2)
            end = f.tell()
            f.seek(0)
            head = f.read(12)
            if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"AVI ":
                raise ValueError(f"{self.path.name} is not an AVI file")
            off = 0
            n_stream = 0
            while off + 12 <= end:
                f.seek(off)
                cid, size, _form = struct.unpack("<4sI4s", f.read(12))
                if cid != b"RIFF":
                    break
                riff_end = min(off + 8 + size, end)
                p = off + 12
                while p + 8 <= riff_end:
                    f.seek(p)
                    c, s = struct.unpack("<4sI", f.read(8))
                    if c == b"LIST":
                        kind = f.read(4)
                        if kind == b"hdrl":
                            q = p + 12
                            while q + 8 <= p + 8 + s:
                                f.seek(q)
                                c2, s2 = struct.unpack("<4sI", f.read(8))
                                if c2 == b"LIST" and f.read(4) == b"strl":
                                    info = self._read_strl(f, q + 12, q + 8 + s2)
                                    if info is not None and stream is None:
                                        fourcc, width, height, rate, scale = info
                                        stream = b"%02d" % n_stream
                                    n_stream += 1
                                q += 8 + s2 + (s2 & 1)
                        elif kind == b"movi":
                            if stream is None:
                                raise ValueError(f"{self.path.name} has no video stream")
                            self._scan_movi(f, p + 12, min(p + 8 + s, riff_end), stream, offsets, sizes)
                    p += 8 + s + (s & 1)
                off += 8 + size + (size & 1)
        if stream is None:
            raise ValueError(f"{self.path.name} has no video stream")
        if fourcc not in _MJPEG and fourcc not in _DIB:
            raise NotImplementedError(
                f"{self.path.name}: video compression {fourcc!r} cannot be decoded "
                "(supported: Motion-JPEG and uncompressed 24-bit)"
            )
        self.fourcc = fourcc
        self.width = int(width)
        self.height = int(abs(height))
        self._bottom_up = height > 0
        self.frame_rate = float(rate) / float(scale) if scale else float("nan")
        self._offsets = np.asarray(offsets, dtype=np.int64)
        self._sizes = np.asarray(sizes, dtype=np.int64)
        self.shape = (self.height, self.width, 3, int(self._offsets.size))
        logger.debug("%s: %s %dx%d, %d frames", self.path.name, fourcc, self.width, self.height, self.shape[3])

    @staticmethod
    def _read_strl(f, start: int, stop: int):
        """``(fourcc, width, height, rate, scale)`` of a video ``strl``, else None."""
        strh = strf = None
        q = start
        while q + 8 <= stop:
            f.seek(q)
            c, s = struct.unpack("<4sI", f.read(8))
            if c == b"strh":
                strh = f.read(s)
            elif c == b"strf":
                strf = f.read(s)
            q += 8 + s + (s & 1)
        if strh is None or strh[:4] != b"vids":
            return None
        handler = strh[4:8]
        scale, rate = struct.unpack("<II", strh[20:28])
        if strf is None or len(strf) < 20:
            raise ValueError("video stream without BITMAPINFOHEADER")
        width, height, _planes, bits = struct.unpack("<iiHH", strf[4:16])
        compression = strf[16:20]
        fourcc = compression if compression not in (b"\x00\x00\x00\x00",) else handler
        if compression == b"\x00\x00\x00\x00":
            fourcc = b"\x00\x00\x00\x00"
            if bits != 24:
                raise NotImplementedError(f"uncompressed video with {bits} bits per pixel")
        return fourcc, width, height, rate, scale

    @staticmethod
    def _scan_movi(f, start: int, stop: int, stream: bytes, offsets: list, sizes: list) -> None:
        q = start
        while q + 8 <= stop:
            f.seek(q)
            c, s = struct.unpack("<4sI", f.read(8))
            if c == b"LIST":  # 'rec ' lists: descend
                q += 12
                continue
            if c[:2] == stream and c[2:] in (b"dc", b"db"):
                offsets.append(q + 8)
                sizes.append(s)
            q += 8 + s + (s & 1)

    # ------------------------------------------------------------------ access
    def __len__(self) -> int:
        return self.shape[3]

    @property
    def ndim(self) -> int:
        return 4

    dtype = np.dtype(np.uint8)

    def _chunk(self, k: int) -> bytes:
        with open(self.path, "rb") as f:
            f.seek(int(self._offsets[k]))
            return f.read(int(self._sizes[k]))

    def frame(self, k: int) -> np.ndarray:
        """Frame ``k`` (0-based) as ``uint8`` ``(height, width, 3)`` RGB."""
        n = self.shape[3]
        if k < 0:
            k += n
        if not 0 <= k < n:
            raise IndexError(f"frame {k} out of range for {n} frames")
        j = k
        while j > 0 and self._sizes[j] == 0:
            j -= 1
        if self._sizes[j] == 0:
            raise ValueError("the video starts with an empty frame chunk")
        return self._decode(self._chunk(j))

    def _decode(self, buf: bytes) -> np.ndarray:
        if self.fourcc in _MJPEG:
            img = _decode_jpeg(buf)
            if img.shape[:2] != (self.height, self.width):
                raise ValueError(f"decoded frame {img.shape[:2]} differs from the header")
            return img
        stride = (self.width * 3 + 3) // 4 * 4
        a = np.frombuffer(buf, dtype=np.uint8, count=stride * self.height)
        a = a.reshape(self.height, stride)[:, : self.width * 3].reshape(self.height, self.width, 3)
        if self._bottom_up:
            a = a[::-1]
        return np.ascontiguousarray(a[:, :, ::-1])

    def iter_frames(self, start: int = 0, stop: int | None = None):
        """Yield frames ``start`` to ``stop - 1`` (0-based) in order, one file handle."""
        stop = self.shape[3] if stop is None else min(stop, self.shape[3])
        prev = None
        with open(self.path, "rb") as f:
            for k in range(start, stop):
                if self._sizes[k] == 0:
                    yield prev if prev is not None else self.frame(k)
                    continue
                f.seek(int(self._offsets[k]))
                prev = self._decode(f.read(int(self._sizes[k])))
                yield prev

    def __getitem__(self, key):
        if not isinstance(key, tuple) or len(key) != 4 or not isinstance(key[3], (int, np.integer)):
            raise TypeError("index as frames[:, :, :, k] with an integer frame k")
        return self.frame(int(key[3]))[key[:3]]
