"""Read PNG resolution back with an independent decoder."""

import numpy as np
import pytest
from PIL import Image as PillowImage

import pixport


@pytest.mark.parametrize(("dpi", "expected"), [(300.0, (300, 300)), ((144.0, 96.0), (144, 96))])
def test_png_keeps_resolution(tmp_path, dpi, expected):
    img = pixport.Image(np.zeros((2, 3, 3), dtype=np.float32), "srgb", {"dpi": dpi})
    path = tmp_path / "out.png"
    pixport.write(img, path)

    with PillowImage.open(path) as output:
        # PNG stores whole pixels per metre, so the round trip to DPI is approximate.
        assert output.info["dpi"] == pytest.approx(expected, abs=0.013)


@pytest.mark.parametrize("metadata", [{}, {"dpi": 0}, {"dpi": (300, float("nan"))}])
def test_png_does_not_claim_missing_or_invalid_resolution(tmp_path, metadata):
    img = pixport.Image(np.zeros((2, 3, 3), dtype=np.float32), "srgb", metadata)
    path = tmp_path / "out.png"
    pixport.write(img, path)

    with PillowImage.open(path) as output:
        assert "dpi" not in output.info
