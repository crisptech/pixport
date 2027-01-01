"""Keep Radiance exposure and color correction when converting HDR to HDR."""

import numpy as np
import pytest

import pixport
from pixport.__main__ import main


def test_hdr_conversion_preserves_exposure_and_color_correction(tmp_path):
    source = tmp_path / "source.hdr"
    target = tmp_path / "converted.hdr"
    source.write_bytes(
        b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n"
        b"EXPOSURE=2\nEXPOSURE=2.25\nCOLORCORR=2 0.5 1\n\n-Y 1 +X 4\n"
        + bytes((200, 100, 50, 128)) * 4
    )

    assert main([str(source), str(target)]) == 0

    converted = pixport.read(target)
    assert converted.metadata["hdr_exposure"] == 4.5
    assert converted.metadata["hdr_colorcorr"] == (2.0, 0.5, 1.0)
    np.testing.assert_array_equal(converted.pixels, pixport.read(source).pixels)


@pytest.mark.parametrize("metadata", [{}, {"hdr_exposure": 1.0, "hdr_colorcorr": (1.0, 1.0, 1.0)}])
def test_hdr_writer_omits_default_metadata(tmp_path, metadata):
    target = tmp_path / "default.hdr"
    pixport.write(pixport.Image(np.ones((1, 4, 3), np.float32), "linear", metadata), target)

    header = target.read_bytes().split(b"\n\n", maxsplit=1)[0]
    assert b"EXPOSURE=" not in header
    assert b"COLORCORR=" not in header
