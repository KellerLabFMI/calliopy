"""Images from microscopes that the lab does not run itself: which files are one image, when it was taken, how it looks.

Nothing here writes. The formats differ in what can be read without the software of their makers:

==================  ==============  =======
Format              time of imaging  preview
==================  ==============  =======
TIFF, OME-TIFF, STK  if it is noted  yes
Zeiss ``.czi``       yes             if the file has a thumbnail
all others           no              no
==================  ==============  =======

Whoever imports an image without a time has to enter it: the time of the file is that of the last copy or export.
"""

from __future__ import annotations

import datetime
import io
import logging
import os
import re
import struct
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

__all__ = ["FoundImages", "ImageInfo", "ImageSet", "find_images", "read_image_info", "read_preview"]

log = logging.getLogger(__name__)

TIFFS = (".tif", ".tiff", ".stk", ".lsm")
IMAGES = (*TIFFS, ".czi", ".nd", ".nd2", ".lif", ".lof", ".xlef", ".vsi", ".ims", ".oib", ".oif", ".oir", ".svs", ".ndpi", ".mrxs", ".scn", ".qptiff",
          ".dv", ".zvi", ".png", ".jpg", ".jpeg")
"""Endings of files that are listed as images."""
_NOT_LISTED = re.compile(r"\..*|~.*|thumbs\.db|desktop\.ini|.*\.(part|partial|tmp|crdownload)", re.IGNORECASE)
PREVIEW = 512
"""Longest side of a preview, about, in pixels."""
MOST_PIXELS = 100_000_000
"""Larger planes are not read for a preview."""


class ImageSet(NamedTuple):
    """The files of one image.

    ``name``: for people, the path in the folder that was looked through. ``files``: all files, the main one first.
    ``linked``: they find each other by their names, so they have to keep them and stay in the same places relative to ``root``.
    """

    name: str
    files: tuple[Path, ...]
    root: Path
    linked: bool = False


class FoundImages(NamedTuple):
    """Answer of ``Site.saves.found_images(user)``.

    ``images``: all images of the user. ``imported``: ``{name: (stack ID, finished)}`` of those that were imported. ``others``: how many
    files are not listed, by ending. ``choices``: what the form offers, for ``mouse``, ``project`` and ``region``; a region can be typed as well.
    """

    images: Sequence[ImageSet]
    imported: Mapping[str, tuple[int, bool]]
    others: Mapping[str, int]
    choices: Mapping[str, Sequence[str]]


class ImageInfo(NamedTuple):
    """``time``: when the image was taken, in the time of this computer; None if the file does not say it or cannot be read.
    ``size``: bytes of all files. ``changed``: when the last of the files was changed. ``about``: what else is known, for people."""

    time: datetime.datetime | None
    size: int
    changed: datetime.datetime
    about: str = ""


# ---------------------------------------------------------------------------------- which files belong together
def find_images(folder: str | os.PathLike) -> tuple[list[ImageSet], dict[str, int]]:
    """The images in ``folder`` and the folders below it, and the number of other files by ending.

    One image each: a ``.vsi`` with the folder ``_<name>_``, a ``.mrxs`` with the folder ``<name>``, a ``.oif`` with ``<name>.oif.files``, a
    MetaMorph ``.nd`` with its ``<name>_*`` images, and every other image file by itself.

    Raises
    ------
    OSError
        ``folder`` cannot be read. A folder below it that cannot be read is left out with a warning.
    """
    folder = Path(folder)
    os.scandir(folder).close()  # os.walk would only say that there is nothing
    below: dict[Path, list[Path]] = {}
    for here, folders, names in os.walk(folder, onerror=lambda err: log.warning("not looked at: %s", err)):
        folders.sort()
        below[Path(here)] = [Path(here, n) for n in sorted(names) if not _NOT_LISTED.fullmatch(n)]
    found, used, others = [], set(), {}

    def all_in(top: Path) -> list[Path]:
        return [f for here, files in below.items() if here == top or top in here.parents for f in files]

    def add(main: Path, more: Iterable[Path]) -> None:
        files = (main, *(f for f in more if f != main))
        used.update(files)
        found.append(ImageSet(main.relative_to(folder).as_posix(), files, main.parent, len(files) > 1))

    everything = [f for files in below.values() for f in files]
    for f in everything:
        match f.suffix.lower():
            case ".vsi":
                add(f, all_in(f.parent / f"_{f.stem}_"))
            case ".mrxs":
                add(f, all_in(f.parent / f.stem))
            case ".oif":
                add(f, all_in(f.parent / f"{f.name}.files"))
            case ".nd":
                add(f, (g for g in below[f.parent] if g.suffix.lower() in TIFFS and g.name.startswith(f"{f.stem}_") and g not in used
                        and not _longer_nd(f, g, below[f.parent])))
    for f in everything:
        if f in used:
            continue
        if f.suffix.lower() in IMAGES:
            add(f, ())
        else:
            others[f.suffix.lower() or "no ending"] = others.get(f.suffix.lower() or "no ending", 0) + 1
    return sorted(found, key=lambda s: s.name.lower()), others


def _longer_nd(nd: Path, image: Path, files: Iterable[Path]) -> bool:
    """``image`` belongs to another ``.nd`` whose name begins like that of ``nd``: a_1.nd and a.nd for a_1_w1.tif."""
    return any(f.suffix.lower() == ".nd" and len(f.stem) > len(nd.stem) and image.name.startswith(f"{f.stem}_") for f in files)


# ---------------------------------------------------------------------------------- time of imaging
def read_image_info(image: ImageSet) -> ImageInfo:
    """Time and size of an image. A file that cannot be understood has no time; one that cannot be read raises ``OSError``."""
    stats = [os.stat(f) for f in image.files]
    changed = datetime.datetime.fromtimestamp(max(s.st_mtime for s in stats))
    time, about = None, ""
    for main in image.files:  # a .nd says less than its images
        if main.suffix.lower() in (*TIFFS, ".czi"):
            try:
                time, about = _czi_time(main) if main.suffix.lower() == ".czi" else _tiff_time(main)
            except Exception as err:  # a file of an unknown program can have anything in it
                if isinstance(err, OSError) and err.errno is not None:  # the file server, not the file
                    raise
                about = f"it cannot be read ({err})"
            break
    return ImageInfo(time, sum(s.st_size for s in stats), changed, about)


def parse_time(text: str | None) -> datetime.datetime | None:
    """A time as microscopes write it, in the time of this computer; without a time zone it is taken as it is."""
    text = (text or "").strip().strip("\0")
    if m := re.fullmatch(r"(\d{4}):(\d\d):(\d\d) (\d\d:\d\d:\d\d)", text):  # TIFF
        text = f"{m[1]}-{m[2]}-{m[3]}T{m[4]}"
    text = re.sub(r"(\.\d{6})\d+", r"\1", text)  # .NET writes seven digits
    try:
        time = datetime.datetime.fromisoformat(text)
    except ValueError:
        return None
    if time.year < 1990:  # a clock that was not set, or an empty field
        return None
    return (time.astimezone().replace(tzinfo=None) if time.tzinfo else time).replace(microsecond=0)


def _elements(xml: str | bytes, *names: str) -> Iterable[tuple[str, str]]:
    """``(name, text)`` of the elements with these names, in whatever name space, in the order of ``names``."""
    found: dict[str, list[str]] = {n: [] for n in names}
    for e in ET.fromstring(xml).iter():
        name = e.tag.rpartition("}")[2] if isinstance(e.tag, str) else ""
        if name in found and e.text:
            found[name].append(e.text)
    return [(n, t) for n in names for t in found[n]]


def _tiff_time(path: Path) -> tuple[datetime.datetime | None, str]:
    import tifffile

    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        shape = f"{page.imagewidth} x {page.imagelength} pixels"
        if tif.is_ome and tif.ome_metadata:
            times = [t for _, text in _elements(tif.ome_metadata.encode(), "AcquisitionDate") if (t := parse_time(text))]
            if times:
                return min(times), shape
        if tif.is_stk and isinstance(made := (tif.stk_metadata or {}).get("DatetimeCreated"), (datetime.datetime, np.ndarray)):
            first = made if isinstance(made, datetime.datetime) else made.ravel()[0]
            time = parse_time(str(np.datetime64(first, "s")))
            if time:
                return time, shape
        tag = page.tags.get("DateTime")  # of the writing: that of the imaging only if the microscope itself wrote the file
        time = parse_time(str(tag.value)) if tag is not None else None
        by = page.tags.get("Software")
        return time, shape + (f". The time is that of the writing by {str(by.value).strip() if by else 'an unknown program'}" if time else "")


# ---------------------------------------------------------------------------------- .czi
def _segment(f, position: int, name: bytes) -> bytes:
    """The first 256 bytes of a segment of a ``.czi`` file, after its header; ``f`` is then behind them."""
    f.seek(position)
    if f.read(32)[:16].rstrip(b"\0") != name:
        raise ValueError(f"not a whole .czi file, {name.decode()} is missing")
    return f.read(256)


def _czi_positions(f) -> tuple[int, int]:
    head = _segment(f, 0, b"ZISRAWFILE")
    return struct.unpack_from("<q", head, 60)[0], struct.unpack_from("<q", head, 72)[0]  # metadata, list of attachments


def _czi_time(path: Path) -> tuple[datetime.datetime | None, str]:
    with open(path, "rb") as f:
        size = struct.unpack_from("<i", _segment(f, _czi_positions(f)[0], b"ZISRAWMETADATA"))[0]
        xml = f.read(size)
    texts = _elements(xml.rstrip(b"\0"), "AcquisitionDateAndTime", "CreationDate", "SizeX", "SizeY")
    time = next((t for n, text in texts if n in ("AcquisitionDateAndTime", "CreationDate") and (t := parse_time(text))), None)
    size_of = dict(reversed(texts))
    return time, f"{size_of['SizeX']} x {size_of['SizeY']} pixels" if "SizeX" in size_of and "SizeY" in size_of else ""


def _czi_thumbnail(path: Path) -> bytes | None:
    """The small picture (JPEG) that the microscope puts into the file."""
    with open(path, "rb") as f:
        attachments = _czi_positions(f)[1]
        if not attachments:
            return None
        n = struct.unpack_from("<i", _segment(f, attachments, b"ZISRAWATTDIR"))[0]
        for entry in [f.read(128) for _ in range(min(n, 1000))]:
            kind, name = entry[40:48].rstrip(b"\0"), entry[48:128].split(b"\0")[0]
            if name == b"Thumbnail" and kind.upper() in (b"JPG", b"JPEG"):
                size = struct.unpack_from("<i", _segment(f, struct.unpack_from("<q", entry, 12)[0], b"ZISRAWATTACH"))[0]
                return f.read(size)
    return None


# ---------------------------------------------------------------------------------- preview
def read_preview(image: ImageSet) -> np.ndarray | None:
    """A small picture of an image, (rows, columns) or (rows, columns, 3) in ``uint8``; None if there is none for this format.

    Of several planes the middle one, of several channels the first. The brightness of TIFF files and of dark
    thumbnails is stretched, so it says nothing about the intensity.
    """
    main = next((f for f in image.files if f.suffix.lower() in (*TIFFS, ".czi", ".png", ".jpg", ".jpeg")), None)
    if main is None:
        return None
    if main.suffix.lower() in TIFFS:
        return _tiff_preview(main)
    from PIL import Image

    source = main
    if main.suffix.lower() == ".czi":
        if (data := _czi_thumbnail(main)) is None:
            return None
        source = io.BytesIO(data)
    with Image.open(source) as picture:
        picture.thumbnail((PREVIEW, PREVIEW))
        rgb = picture.convert("RGB")
        if source is not main:  # thumbnails of fluorescence scans are almost black; grey, because stretching brings out a tint
            grey = np.asarray(rgb.convert("L"), dtype=np.float32)
            if 0 < (high := np.percentile(grey, 99.9)) < 128:
                return (np.clip(grey / high, 0, 1) * 255).astype(np.uint8)
        return np.asarray(rgb)


def _tiff_preview(path: Path) -> np.ndarray | None:
    import tifffile

    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        levels = [level for level in series.levels if max(level.keyframe.shape[:2]) >= PREVIEW] or [series.levels[0]]
        level = levels[-1]  # the smallest that is large enough
        page = level.pages[len(level.pages) // 2]
        if page is None or page.imagewidth * page.imagelength > MOST_PIXELS:
            return None
        plane = page.asarray()
        rgb = page.samplesperpixel >= 3 and page.photometric.name in ("RGB", "YCBCR")
        if plane.ndim == 3 and plane.shape[-1] != page.samplesperpixel:  # one channel after the other
            plane = np.moveaxis(plane, 0, -1)
    if plane.ndim == 3:
        plane = plane[..., :3] if rgb else plane[..., 0]
    step = max(1, -(-max(plane.shape[:2]) // PREVIEW))
    plane = plane[::step, ::step].astype(np.float32)
    low, high = np.nanpercentile(plane, (0.5, 99.5))
    return (np.nan_to_num(np.clip((plane - low) / max(high - low, 1e-9), 0, 1)) * 255).astype(np.uint8)
