"""Which images of two cameras belong together, on made-up times."""

from datetime import datetime, timedelta

import numpy as np
import pytest

from calliopy.io import MatStruct
from calliopy.widefield import match_cameras

START = datetime(2026, 12, 31, 23, 59, 59)


def times(numbers, late=0.0, period=10.0):
    """Of the images with these numbers; ``late``: of the clock, in images."""
    return [START + timedelta(milliseconds=(k + late) * period) for k in numbers]


@pytest.mark.parametrize("numbers, late, images, filled, left_out, sure", [
    (range(6), 0.1, [0, 1, 2, 3, 4, 5], [], 0, True),
    (range(6), 0.5, [0, 1, 2, 3, 4, 5], [], 0, True),  # LEDs that alternate
    (range(6), 700, [0, 1, 2, 3, 4, 5], [], 0, True),  # clocks that do not agree do not matter
    (range(5), 0.1, [0, 1, 2, 3, 4, 4], [5], 0, True),
    (range(1, 6), 0.1, [0, 0, 1, 2, 3, 4], [0], 0, True),
    (range(7), -0.1, [0, 1, 2, 3, 4, 5], [], 1, True),
    (range(-1, 6), -0.1, [1, 2, 3, 4, 5, 6], [], 1, True),
    ([0, 1, 3, 4, 5], 700, [0, 1, 1, 2, 3, 4], [2], 0, True),
    (range(5), 0.5, [0, 1, 2, 3, 4, 4], [5], 0, False),
    (range(1, 6), 700, [0, 1, 2, 3, 4, 4], [5], 0, False),
])
def test_images_of_two_cameras(numbers, late, images, filled, left_out, sure):
    m = match_cameras(times(range(6)), times(numbers, late))
    assert m.images.tolist() == images and np.flatnonzero(m.filled).tolist() == filled
    assert (m.left_out, m.sure) == (left_out, sure)


def test_an_image_that_the_first_camera_lost():
    m = match_cameras(times([0, 1, 3, 4]), times(range(5)))
    assert m.images.tolist() == [0, 1, 3, 4] and not m.filled.any() and (m.left_out, m.sure) == (1, True)


def test_rates_that_differ_a_little():
    """Two clocks that run apart by 50 ppm, over 20 minutes at 100 Hz."""
    m = match_cameras(times(range(120_000)), times(range(120_001), period=10.0005))
    assert np.array_equal(m.images, np.arange(120_000)) and m.left_out == 1


def test_times_as_adata_files_hold_them_and_times_without_sense():
    a = [MatStruct(timestamp=np.array([[(t - datetime(1970, 1, 1)) / timedelta(microseconds=1)]])) for t in times(range(4))]
    assert match_cameras(a, times(range(4))).images.tolist() == [0, 1, 2, 3]
    m = match_cameras(a, [START] * 3)
    assert m.images.tolist() == [0, 1, 2, 2] and not m.sure
    with pytest.raises(ValueError, match="no images"):
        match_cameras(a, [])
