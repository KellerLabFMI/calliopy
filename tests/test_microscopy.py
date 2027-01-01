"""calliopy.microscopy: which files are one image, its time and preview. All files are made up."""

import datetime
import io
import os
import struct

import numpy as np
import pytest
import tifffile

from calliopy import backup
from calliopy.microscopy import find_images, parse_time, read_image_info, read_preview
from calliopy.protect import ProtectedError, protect_raw_data

XML = """<ImageDocument><Metadata><Information><Document><CreationDate>2026-11-02T09:00:00</CreationDate></Document><Image>
<SizeX>2000</SizeX><SizeY>1000</SizeY><AcquisitionDateAndTime>{}</AcquisitionDateAndTime></Image></Information></Metadata></ImageDocument>"""


def write_czi(path, time="2026-11-03T14:05:06.1234567", thumbnail=True, brightness=200):
    """The parts of a .czi file that are read, as in Zeiss's description of the format: no image data."""
    Image = pytest.importorskip("PIL.Image")

    def segment(name, data, more=b""):
        return struct.pack("<16sqq", name, 256 + len(more), 256 + len(more)) + data.ljust(256, b"\0") + more

    xml = XML.format(time).encode()
    metadata = segment(b"ZISRAWMETADATA", struct.pack("<ii", len(xml), 0), xml)
    jpeg = io.BytesIO()
    picture = np.zeros((50, 100, 3), np.uint8)
    picture[:, 50:] = brightness
    Image.fromarray(picture).save(jpeg, "JPEG")
    attachment = segment(b"ZISRAWATTACH", struct.pack("<i", jpeg.tell()), jpeg.getvalue())
    at = 288 + len(metadata)
    entry = struct.pack("<2s10xqi16s8s80s", b"A1", at, 0, b"", b"JPG", b"Thumbnail")
    directory = segment(b"ZISRAWATTDIR", struct.pack("<i", 1), entry)
    head = struct.pack("<ii8x16s16siqqiq", 1, 0, b"", b"", 0, 0, 288, 0, at + len(attachment) if thumbnail else 0)
    path.write_bytes(segment(b"ZISRAWFILE", head) + metadata + attachment + directory)


def one(folder):
    (image,), _ = find_images(folder)
    return image


def test_which_files_are_one_image(tmp_path):
    for name in ("a/scan.vsi", "a/_scan_/stack1/frame_t.ets", "a/_other_/x.ets", "b.nd", "b_w1.tif", "b_w2.tif", "b_1.nd", "b_1_w1.tif", "c.CZI",
                 "d.tif", "notes.txt", "Thumbs.db", ".hidden.tif", "e.czi.part", "f.oif", "f.oif.files/s1.tif"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"x")
    found, others = find_images(tmp_path)
    assert {i.name: ([f.name for f in i.files], i.linked) for i in found} == {
        "a/scan.vsi": (["scan.vsi", "frame_t.ets"], True), "b.nd": (["b.nd", "b_w1.tif", "b_w2.tif"], True), "b_1.nd": (["b_1.nd", "b_1_w1.tif"], True),
        "c.CZI": (["c.CZI"], False), "d.tif": (["d.tif"], False), "f.oif": (["f.oif", "s1.tif"], True)}
    assert others == {".ets": 1, ".txt": 1}
    with pytest.raises(FileNotFoundError):
        find_images(tmp_path / "gone")


def test_times():
    assert parse_time("2026:11:03 14:05:06") == parse_time("2026-11-03T14:05:06.1234567") == datetime.datetime(2026, 11, 3, 14, 5, 6)
    utc = datetime.datetime(2026, 11, 3, 13, 5, 6, tzinfo=datetime.UTC)
    assert parse_time("2026-11-03T13:05:06Z") == utc.astimezone().replace(tzinfo=None)
    assert parse_time("0001-01-01T00:00:00") is None and parse_time("yesterday") is None and parse_time(None) is None


def test_czi(tmp_path):
    write_czi(tmp_path / "scan.czi")
    info = read_image_info(one(tmp_path))
    assert info.time == datetime.datetime(2026, 11, 3, 14, 5, 6) and info.about == "2000 x 1000 pixels"
    assert info.size == (tmp_path / "scan.czi").stat().st_size
    assert read_preview(one(tmp_path)).shape == (50, 100, 3)
    write_czi(tmp_path / "scan.czi", time="", thumbnail=False)
    assert read_image_info(one(tmp_path)).time == datetime.datetime(2026, 11, 2, 9)  # when the document was made
    assert read_preview(one(tmp_path)) is None


def test_dark_czi_preview_is_made_brighter(tmp_path):
    write_czi(tmp_path / "scan.czi", brightness=(20, 10, 40))
    picture = read_preview(one(tmp_path))
    assert picture.shape == (50, 100) and picture[:, 60:].min() > 230 and picture[:, :40].max() < 30
    write_czi(tmp_path / "scan.czi", brightness=0)
    assert not read_preview(one(tmp_path)).any()


def test_tiff(tmp_path):
    stack = np.zeros((3, 600, 1200), np.uint16)
    stack[1, :, 600:] = 1000
    tifffile.imwrite(tmp_path / "a.tif", stack, datetime="2026:11:03 14:05:06", software="Scope 1", metadata=None, photometric="minisblack")
    info = read_image_info(one(tmp_path))
    assert info.time == datetime.datetime(2026, 11, 3, 14, 5, 6) and "writing by Scope 1" in info.about
    picture = read_preview(one(tmp_path))
    assert picture.shape == (200, 400) and picture[0, 0] == 0 and picture[0, -1] == 255
    (tmp_path / "a.tif").unlink()
    tifffile.imwrite(tmp_path / "b.ome.tif", stack[:2, :64, :64], ome=True, metadata={"axes": "CYX", "AcquisitionDate": "2026-10-01T08:00:00"})
    assert read_image_info(one(tmp_path)).time == datetime.datetime(2026, 10, 1, 8)
    (tmp_path / "b.ome.tif").unlink()
    tifffile.imwrite(tmp_path / "rgb.tif", np.zeros((40, 50, 3), np.uint8), photometric="rgb", metadata=None)
    assert read_image_info(one(tmp_path)).time is None and read_preview(one(tmp_path)).shape == (40, 50, 3)


@pytest.mark.parametrize("name", ["a.czi", "a.tif", "a.nd2"])
def test_files_that_cannot_be_understood(tmp_path, name):
    (tmp_path / name).write_bytes(b"something else" * 100)
    info = read_image_info(one(tmp_path))
    assert info.time is None and info.size == 1400 and ("cannot be read" in info.about) == (name != "a.nd2")


def test_add_raw_file(tmp_path):
    source, raw = tmp_path / "in" / "x.czi", tmp_path / "raw"
    source.parent.mkdir()
    raw.mkdir()
    source.write_bytes(b"image")
    os.utime(source, (1e9, 1e9))
    protect_raw_data(raw)
    target = raw / "usera" / "AA_1" / "S1-T350001_x.czi"
    assert backup.add_raw_file(source, target) and not backup.add_raw_file(source, target)
    assert target.read_bytes() == b"image" and target.stat().st_mtime == 1e9 and source.exists()
    source.write_bytes(b"other image")
    with pytest.raises(FileExistsError, match="It was not replaced"):
        backup.add_raw_file(source, target)
    assert [p.name for p in target.parent.iterdir()] == [target.name] and target.read_bytes() == b"image"
    with pytest.raises(ProtectedError):
        target.unlink()
