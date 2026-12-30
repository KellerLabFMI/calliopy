"""What the data viewer writes: images, traces of areas, and videos. Never into a protected folder."""

from __future__ import annotations

import csv
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..data import FrameSeries
from ..protect import check_write
from ._analysis import Progress

_LEAST_WIDTH = 640  # smaller images are enlarged in a video by a whole factor


def colored(image: np.ndarray, levels: tuple[float, float], lut: np.ndarray) -> np.ndarray:
    """An image as on the screen: uint8 ``(rows, columns, 3)``. ``levels``: the values of the first and the
    last color. ``lut``: uint8 ``(colors, 3)``."""
    low, high = levels
    place = (np.asarray(image, dtype=np.float64) - low) / ((high - low) or 1.0) * len(lut)
    return lut[np.clip(np.nan_to_num(place), 0, len(lut) - 1).astype(np.intp)]


def proportioned(picture: np.ndarray, pixel: float) -> np.ndarray:
    """Repeat rows or columns so that pixels which are ``pixel`` times as wide as high look like that."""
    height, width = picture.shape[:2]
    if pixel < 1:
        rows = max(round(height / pixel), 1)
        return picture[((np.arange(rows) + 0.5) * height / rows).astype(int)]
    columns = max(round(width * pixel), 1)
    return picture[:, ((np.arange(columns) + 0.5) * width / columns).astype(int)]


def save_png(path: str | os.PathLike, image: np.ndarray, levels: tuple[float, float], lut: np.ndarray,
             pixel: float = 1.0) -> None:
    """Save an image as it is shown. ``pixel``: width of a pixel by its height."""
    from PIL import Image

    with open(path, "wb") as fh:
        Image.fromarray(proportioned(colored(image, levels, lut), pixel)).save(fh, "PNG")


def save_tiff(path: str | os.PathLike, image: np.ndarray) -> None:
    """Save the values of an image, with their own type (float32 for an average)."""
    import tifffile

    with open(path, "wb") as fh:
        tifffile.imwrite(fh, np.asarray(image))


def save_areas(path: str | os.PathLike, areas: Sequence[tuple[str, FrameSeries, tuple, tuple, np.ndarray]]) -> None:
    """Save the activity of areas as ``.csv``: a line for each frame of each area.

    ``areas``: name, series, rows and columns (0-based, first and last + 1), and the values. In the file
    frames, rows and columns count from 1 as in MATLAB, and the last ones are included; ``time_s`` is on the
    clock of the aux recording, empty if it is not known.
    """
    with open(path, "w", newline="", encoding="utf-8") as fh:
        table = csv.writer(fh)
        table.writerow(["area", "image", "first_row", "last_row", "first_column", "last_column", "frame", "time_s",
                        "mean"])
        for name, series, rows, columns, values in areas:
            place = [name, series.name, rows[0] + 1, rows[1], columns[0] + 1, columns[1]]
            for k, (at, value) in enumerate(zip(series.times, values, strict=True)):
                table.writerow([*place, k + 1, "" if np.isnan(at) else f"{at:.4f}",
                                "" if np.isnan(value) else f"{value:.6g}"])


@dataclass
class Strip:
    """A picture of the traces that goes below the images of a video, with a moving line for the time.

    ``picture``: uint8 ``(rows, columns, 3)``. ``left``, ``right``: columns of ``start`` and ``stop``
    (seconds). ``color``: of the line, ``(r, g, b)``.
    """

    picture: np.ndarray
    left: float
    right: float
    start: float
    stop: float
    color: tuple[int, int, int]


def video_frames(series: FrameSeries, first: int, last: int, *, levels, lut, average: int = 1,
                 registered: bool = False, label: bool = True, strip: Strip | None = None,
                 pixel: float = 1.0):
    """The pictures of a video, uint8 ``(rows, columns, 3)`` with even sizes, see :func:`save_video`."""
    from PIL import Image, ImageDraw, ImageFont

    height, width = proportioned(np.empty(series.data.shape[:2]), pixel).shape
    zoom = max(-(-_LEAST_WIDTH // width), 1)
    font = ImageFont.load_default(max(height * zoom // 24, 14))
    below = None
    if strip is not None:
        scale = width * zoom / strip.picture.shape[1]
        below = np.asarray(Image.fromarray(strip.picture).resize(
            (width * zoom, max(round(strip.picture.shape[0] * scale), 1)), Image.Resampling.LANCZOS))
    for a in range(first, last, average):
        b = min(a + average, last)
        images = series.images(a, b, registered=registered)
        picture = colored(images.mean(axis=2) if b - a > 1 else images[:, :, 0], levels, lut)
        picture = proportioned(picture, pixel).repeat(zoom, axis=0).repeat(zoom, axis=1)
        at = series.times[a]
        if label:
            image = Image.fromarray(picture)
            ImageDraw.Draw(image).text((font.size // 2, font.size // 3), f"Frame {a + 1}" if np.isnan(at) else f"{at:.1f} s",
                                       font=font, fill=(255, 255, 255), stroke_width=1, stroke_fill=(0, 0, 0))
            picture = np.asarray(image)
        if below is not None:
            traces = below.copy()
            if strip.start <= at <= strip.stop:
                x = strip.left + (at - strip.start) / ((strip.stop - strip.start) or 1.0) * (strip.right - strip.left)
                x = int(np.clip(x * scale, 0, traces.shape[1] - 2))
                traces[:, x : x + 2] = strip.color
            picture = np.concatenate([picture, traces])
        odd = picture.shape[0] % 2, picture.shape[1] % 2
        yield np.pad(picture, ((0, odd[0]), (0, odd[1]), (0, 0))) if any(odd) else picture


def save_video(path: str | os.PathLike, series: FrameSeries, first: int, last: int, *, levels, lut,
               average: int = 1, rate: float = 15.0, registered: bool = False, label: bool = True,
               strip: Strip | None = None, pixel: float = 1.0, progress: Progress | None = None) -> None:
    """Save frames as an MP4 video (H.264, which every player has); key ``m`` of ``view_stack.m``.

    Parameters
    ----------
    path : path
        The ``.mp4`` file. It appears when it is complete.
    series : FrameSeries
    first, last : int
        0-based frames from ``first`` up to, without, ``last``.
    levels, lut
        Contrast and colors, see :func:`colored`.
    average : int, default 1
        Each picture is the mean of so many frames, and the next one begins after them.
    rate : float, default 15
        Pictures per second.
    registered : bool
        Move the frames as in the registration, if there is one.
    label : bool
        Write the time into the picture (the number of the frame, from 1, if it has none).
    strip : Strip, optional
        Traces below the images.
    pixel : float, default 1
        Width of a pixel of the images by its height, on the screen.

    Raises
    ------
    ImportError
        ``imageio-ffmpeg`` (extra ``gui``) is not installed.
    calliopy.protect.ProtectedError
        The file would be in a protected folder.
    """
    if not 0 <= first < last <= series.n_frames or average < 1 or rate <= 0:
        raise ValueError("these frames or this rate make no video")
    path = Path(path)
    check_write(path)  # ffmpeg is a program of its own, which calliopy.protect does not see
    from imageio_ffmpeg import write_frames

    progress = progress or Progress()
    progress.total = -(-(last - first) // average)
    part = path.with_name(f"{path.stem}.part.mp4")
    check_write(part)
    writer = None
    try:
        for picture in video_frames(series, first, last, levels=levels, lut=lut, average=average,
                                    registered=registered, label=label, strip=strip, pixel=pixel):
            if writer is None:
                writer = write_frames(str(part), (picture.shape[1], picture.shape[0]), fps=rate, codec="libx264",
                                      macro_block_size=2, ffmpeg_log_level="error",
                                      output_params=["-crf", "20", "-movflags", "+faststart"])
                writer.send(None)
            writer.send(np.ascontiguousarray(picture))
            progress.step()
        writer.close()
        os.replace(part, path)
    finally:
        if writer is not None:
            writer.close()
        part.unlink(missing_ok=True)
