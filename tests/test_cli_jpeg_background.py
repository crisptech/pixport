import subprocess
import sys
from base64 import b64decode
from io import BytesIO

import numpy as np
import pytest
from PIL import Image as PILImage
from PIL import ImageCms
from xcf_writer import L, XcfWriter

import pixport


@pytest.fixture
def alpha_exr(tmp_path):
    src = tmp_path / "alpha.exr"
    rgba = np.zeros((32, 32, 4), dtype=np.float32)
    rgba[:, 16:, 0] = 1
    rgba[:, 16:, 3] = 1
    pixport.write(pixport.Image(rgba, "linear"), src)
    return src


@pytest.mark.parametrize(("ext", "args", "background"), [
    ("jpg", [], (255, 255, 255)),
    ("jpeg", ["--background", "#204060"], (32, 64, 96)),
    ("JpEg", ["--background", "white"], (255, 255, 255)),
])


def test_cli_flattens_alpha_for_jpeg(tmp_path, alpha_exr, ext, args, background):
    dst = tmp_path / f"output.{ext}"
    result = subprocess.run([sys.executable, "-m", "pixport", *args, str(alpha_exr), str(dst)],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "flattened" in result.stderr
    with PILImage.open(dst) as image:
        assert image.mode == "RGB"
        assert image.getpixel((4, 16)) == pytest.approx(background, abs=4)
        assert image.getpixel((27, 16)) == pytest.approx((255, 0, 0), abs=4)


@pytest.mark.parametrize(("ext", "color"), [("png", "black"), ("png", "nonsense"), ("webp", "white")])
def test_cli_rejects_background_for_non_jpeg(tmp_path, alpha_exr, ext, color):
    dst = tmp_path / f"output.{ext}"
    result = subprocess.run([sys.executable, "-m", "pixport", str(alpha_exr), str(dst), "--background", color],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 1
    assert "--background" in result.stderr
    assert not dst.exists()


def test_cli_keeps_alpha_for_webp(tmp_path, alpha_exr):
    dst = tmp_path / "output.webp"
    result = subprocess.run([sys.executable, "-m", "pixport", str(alpha_exr), str(dst)],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "flattened" not in result.stderr
    with PILImage.open(dst) as image:
        assert image.mode == "RGBA"
        assert image.getpixel((4, 16))[3] == 0


@pytest.mark.parametrize(("color", "message"), [("#12345600", "opaque"), ("", "can't write")])
def test_cli_rejects_invalid_jpeg_background(tmp_path, alpha_exr, color, message):
    dst = tmp_path / "output.jpg"
    result = subprocess.run([sys.executable, "-m", "pixport", "--background", color,
                             str(alpha_exr), str(dst)], capture_output=True, text=True, check=False)
    assert result.returncode == 1
    assert message in result.stderr
    assert not dst.exists()



@pytest.mark.parametrize(("args", "mode", "background"), [
    ([], "L", 255),
    (["--background", "#204060"], "RGB", (32, 64, 96)),
])


def test_cli_flattens_grey_xcf_with_gray_icc(tmp_path, args, mode, background):
    # Synthetic Little CMS D50 gray profile with a gamma of 2.2.
    icc = b64decode(
        "AAABXGxjbXMEQAAAbW50ckdSQVlYWVogB+oADAAJABUALAAEYWNzcEFQUEwAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAPbWAAEAAAAA0y1sY21zAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAEZGVzYwAAALQAAAA2Y3BydAAAAOwAAABMd3RwdAAAATgAAAAUa1RS"
        "QwAAAUwAAAAQbWx1YwAAAAAAAAABAAAADGVuVVMAAAAaAAAAHABnAHIAYQB5ACAAYgB1AGkAbAB0"
        "AC0AaQBuAABtbHVjAAAAAAAAAAEAAAAMZW5VUwAAADAAAAAcAE4AbwAgAGMAbwBwAHkAcgBpAGcA"
        "aAB0ACwAIAB1AHMAZQAgAGYAcgBlAGUAbAB5WFlaIAAAAAAAAPbWAAEAAAAA0y1wYXJhAAAAAAAA"
        "AAAAAjMz"
    )
    pixels = np.zeros((32, 32, 2), dtype=np.uint8)
    pixels[:, 16:] = (75, 255)
    src = tmp_path / "grey.xcf"
    src.write_bytes(XcfWriter(32, 32, base=1, icc=icc).build([L("grey", pixels)]))
    dst = tmp_path / "grey.jpg"
    run = subprocess.run([sys.executable, "-m", "pixport", *args, str(src), str(dst)],
                         capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr

    with PILImage.open(dst) as image:
        if mode == "L":
            assert image.info["icc_profile"] == icc
            # A colour-managed reader must be able to use the embedded profile.
            rgb = ImageCms.profileToProfile(image, BytesIO(icc), ImageCms.createProfile("sRGB"),
                                            outputMode="RGB")
            assert rgb.mode == "RGB"
        else:
            assert "icc_profile" not in image.info
        assert image.mode == mode
        assert image.getpixel((4, 16)) == pytest.approx(background, abs=4)
        opaque = 75 if mode == "L" else (75, 75, 75)
        assert image.getpixel((27, 16)) == pytest.approx(opaque, abs=4)
