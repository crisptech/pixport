"""Read exported XMP back with Pillow, independently of pixport's encoders."""

import numpy as np
import pytest
from PIL import Image as PillowImage
from PIL import __version__ as pillow_version

import pixport
import pixport.__main__ as cli

XMP = '<x:xmpmeta xmlns:x="adobe:ns:meta/">Café</x:xmpmeta>'.encode()


@pytest.mark.parametrize("ext", ["png", "tif"])
def test_keeps_xmp_and_resolution(tmp_path, ext):
    pixels = np.full((4, 4, 3), [0.25, 0.5, 0.75], dtype=np.float32)
    img = pixport.Image(pixels, metadata={"xmp": XMP, "dpi": (300, 150)})
    dst = tmp_path / f"out.{ext}"
    pixport.write(img, dst)

    with PillowImage.open(dst) as output:
        assert np.array_equal(np.asarray(output.convert("RGB")), img.to_srgb())
        assert output.info["dpi"] == pytest.approx((300, 150), abs=0.013)
        if ext == "png":
            assert b"iTXtXML:com.adobe.xmp" + b"\0" * 5 + XMP in dst.read_bytes()
            assert output.text["XML:com.adobe.xmp"].encode("utf-8") == XMP
        else:
            assert output.tag_v2.tagtype[700] == 1  # BYTE
            assert output.tag_v2[700] == XMP
            assert output.tag_v2[273][0] % 2 == 0  # padding after odd-length metadata


@pytest.mark.parametrize("packet", [b"", b"bad\0packet", b"\xff"])
def test_png_omits_invalid_text_without_losing_the_picture(tmp_path, packet):
    img = pixport.Image(np.zeros((4, 4, 3), dtype=np.float32), metadata={"xmp": packet})
    dst = tmp_path / "out.png"
    pixport.write(img, dst)
    with PillowImage.open(dst) as output:
        output.load()
        assert b"XML:com.adobe.xmp" not in dst.read_bytes()


@pytest.mark.parametrize("size", [len(XMP), 65504, 65505])
def test_cli_keeps_xmp_that_fits_in_one_jpeg_marker(tmp_path, monkeypatch, size):
    packet = XMP.ljust(size, b" ")
    source = pixport.Image(np.zeros((4, 4, 3), dtype=np.float32), metadata={"xmp": packet})
    monkeypatch.setattr(cli, "read", lambda _path: source)
    dst = tmp_path / "out.jpg"
    assert cli.main(["source.heic", str(dst)]) == 0

    with PillowImage.open(dst) as output:
        output.load()
        if size <= 65504 and int(pillow_version.split(".")[0]) >= 11:
            assert output.info["xmp"] == packet
        else:
            assert "xmp" not in output.info
