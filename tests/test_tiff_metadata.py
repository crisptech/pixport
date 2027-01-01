"""Round-trip TIFF metadata through an independent reader."""

import numpy as np
import pytest
from PIL import Image as PillowImage
from PIL.TiffImagePlugin import IFDRational

import pixport


@pytest.mark.parametrize(("dpi", "expected"), [(300, (300, 300)), ((144.5, 96), (144.5, 96))])
def test_tiff_preserves_resolution(tmp_path, dpi, expected):
    image = pixport.Image(np.zeros((3, 4, 3), dtype=np.float32), "srgb", {"dpi": dpi})
    path = tmp_path / "resolution.tif"
    pixport.write(image, path)

    with PillowImage.open(path) as output:
        assert output.info["dpi"] == pytest.approx(expected)
        assert output.tag_v2[296] == 2
        assert np.array_equal(np.asarray(output), image.to_srgb(bits=8))


@pytest.mark.parametrize("dpi", [None, 0, (300, float("nan")), (300,), 1e100, 1e-20])
def test_tiff_omits_missing_or_invalid_resolution(tmp_path, dpi):
    image = pixport.Image(np.zeros((3, 4, 3), dtype=np.float32), "srgb", {"dpi": dpi})
    path = tmp_path / "no-resolution.tif"
    pixport.write(image, path)

    with PillowImage.open(path) as output:
        assert all(tag not in output.tag_v2 for tag in (282, 283, 296))


@pytest.mark.parametrize(("nested", "endian"), [(False, ">"), (True, ">"), (True, "<")])
def test_tiff_keeps_exposure_and_upright_pixels(tmp_path, nested, endian):
    exif = PillowImage.Exif()
    exif.endian = endian
    exif[274] = 6  # Input EXIF cannot rotate the already-developed pixels again.
    photo_tags = {33434: IFDRational(1, 100), 33437: IFDRational(28, 10), 34855: 200}
    if nested:
        exif[34665] = photo_tags
    else:
        exif.update(photo_tags)
    pixels = np.random.default_rng(7).random((132, 11, 1), dtype=np.float32)
    blob = exif.tobytes()[6:]
    assert blob[:2] == (b"II" if endian == "<" else b"MM")
    image = pixport.Image(pixels, "srgb", {"exif": blob, "dpi": (144, 96)})
    path = tmp_path / "camera.tif"
    pixport.write(image, path, bits=16)

    with PillowImage.open(path) as output:
        camera = output.getexif().get_ifd(34665)
        assert float(camera[33434]) == pytest.approx(1 / 100)
        assert float(camera[33437]) == pytest.approx(2.8)
        assert camera[34855] == 200
        assert output.tag_v2[274] == 1
        assert output.info["dpi"] == (144, 96)
        assert np.array_equal(np.asarray(output), image.to_srgb(bits=16)[..., 0])


def test_tiff_ignores_unparseable_exif(tmp_path):
    image = pixport.Image(np.zeros((3, 4, 3), dtype=np.float32), "srgb", {"exif": b"not TIFF"})
    path = tmp_path / "no-camera.tif"
    pixport.write(image, path)

    with PillowImage.open(path) as output:
        assert 34665 not in output.getexif()
        assert output.size == (4, 3)
