"""`half=True` on a RAW picture too small to halve gives the full-size picture."""

import numpy as np
import pytest
import raw_writer

import pixport


def _dng(tmp_path, h, w, linear=False):
    rng = np.random.default_rng(4)
    shape = (h, w, 3) if linear else (h, w)
    path = tmp_path / f"{'linear' if linear else 'cfa'}-{h}x{w}.dng"
    path.write_bytes(raw_writer.dng(rng.integers(0, 65535, shape).astype(np.uint16), linear=linear))
    return path


@pytest.mark.parametrize("linear", [False, True], ids=["mosaic", "linear"])
@pytest.mark.parametrize(("h", "w"), [(1, 8), (8, 1), (1, 1), (1, 2), (2, 1)])
def test_half_of_a_picture_under_two_rows_or_columns_is_the_full_picture(tmp_path, h, w, linear):
    path = _dng(tmp_path, h, w, linear)

    full = pixport.read(path)
    half = pixport.read(path, half=True)

    assert full.pixels.shape == (h, w, 3)
    assert half.pixels.shape == (h, w, 3)
    np.testing.assert_array_equal(half.pixels, full.pixels)


@pytest.mark.parametrize("linear", [False, True], ids=["mosaic", "linear"])
@pytest.mark.parametrize(("h", "w", "expected"), [(8, 8, (4, 4)), (2, 2, (1, 1)), (2, 8, (1, 4)), (3, 9, (1, 4))])
def test_pictures_with_two_rows_and_columns_are_still_halved(tmp_path, h, w, expected, linear):
    assert pixport.read(_dng(tmp_path, h, w, linear), half=True).pixels.shape == (*expected, 3)
