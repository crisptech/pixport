"""Nikon's small NEF: packed pixel pairs, already balanced by the camera."""

from pathlib import Path

import numpy as np
import pytest
from raw_writer import Tiff

import pixport
from pixport.raw import nikon


def _nef(width=4, bits=12, count=24, wb=None):
    pairs = [(100, 200, 2048, 2048), (300, 400, 2148, 1948), (2048, 2500, 1700, 2300), (0, 2047, 2048, 2048)]
    strip = b"".join((a | b << 12 | cb << 24 | cr << 36).to_bytes(6, "little") for a, b, cb, cr in pairs)
    wb = wb or (0x0C, 5, [(2, 1), (3, 2)])
    note = Tiff().build([{"entries": [(0x93, 3, [8]), wb, (0x3D, 3, [600] * 4)]}])
    exif = {"entries": [(37500, 7, b"Nikon\0\x02\x10\0\0" + note)]}
    sub = {
        "entries": [
            (254, 4, [0]),
            (256, 4, [width]),
            (257, 4, [2]),
            (258, 3, [bits]),
            (259, 3, [34713]),
            (262, 3, [32803]),
            (273, 4, ("@strip",)),
            (279, 4, [count]),
        ]
    }
    root = {"entries": [(271, 2, "NIKON CORPORATION")], "children": {330: [sub], 34665: [exif]}}
    return Tiff().build([root], {"strip": strip})


@pytest.mark.parametrize("red, blue", [(2, 1.5), (0.5, 1.5), (2, 0.75)])
def test_small_nef_colour(tmp_path, red, blue):
    path = tmp_path / "small.nef"
    path.write_bytes(_nef(wb=(0x0C, 5, [red.as_integer_ratio(), blue.as_integer_ratio()])))
    raw = nikon.decode(path)
    assert raw.cfa is None and raw.linear.shape == (2, 4, 3)
    assert raw.wb == (red, 1.0, blue)
    # The second pixel shares the chroma halfway between its neighbours. The fourth
    # repeats the third's chroma. Only the second row has clipped highlights.
    expected = np.array([[100, 100, 100], [129.9, 218.5, 288.6], [159.8, 337, 477.2], [259.8, 437, 577.2]])
    img = pixport.read(path, tone="linear")
    np.testing.assert_allclose(img.pixels[0], (expected / 2047) ** 1.7, atol=1e-6)
    np.testing.assert_allclose(img.pixels[1], [[1, 1, 1], [1, 1, 1], [0, 0, 0], [1, 1, 1]], atol=1e-6)
    assert pixport.read(path, half=True).pixels.shape == (1, 2, 3)


@pytest.mark.parametrize(
    "data",
    [_nef(width=3), _nef(bits=14), _nef(count=23), _nef()[:-1], _nef(wb=(0x0C, 12, [float("inf"), 1.5]))],
    ids=["odd-width", "14-bit", "short-strip", "truncated", "invalid-wb"],
)
def test_damaged_small_nef(tmp_path, data):
    path = tmp_path / "damaged.nef"
    path.write_bytes(data)
    with pytest.raises(pixport.PixportError):
        pixport.read(path)


@pytest.mark.parametrize("model, sample", [("D4S", 2227), ("D810", 2036)])
def test_small_nef_against_libraw(model, sample):
    """Optional CC0 files from raw.pixls.us, named corpus/D4S.NEF and corpus/D810.NEF."""
    path = Path(__file__).resolve().parents[1] / "corpus" / f"{model}.NEF"
    if not path.is_file():
        pytest.skip(f"needs raw.pixls.us sample {sample} as corpus/{model}.NEF")
    rawpy = pytest.importorskip("rawpy")
    colour = pytest.importorskip("skimage.color")
    with rawpy.imread(str(path)) as ref:
        expected = ref.postprocess(use_camera_wb=True)
    actual = pixport.read(path).to_srgb()
    assert actual.shape == expected.shape
    # Compare every pixel in bands to keep the temporary colour arrays small.
    differences = []
    for top in range(0, len(actual), 128):
        a, b = (colour.rgb2lab(img[top : top + 128]) for img in (actual, expected))
        differences.append(colour.deltaE_ciede2000(a, b))
    median = np.median(np.concatenate(differences))
    print(f"{model} median CIEDE2000: {median:.2f}")
    assert median < 4.1
