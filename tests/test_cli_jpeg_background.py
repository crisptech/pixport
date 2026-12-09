import subprocess
import sys

import numpy as np
import pytest
from PIL import Image as PILImage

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


def test_cli_keeps_alpha_for_webp(tmp_path, alpha_exr):
    dst = tmp_path / "output.webp"
    result = subprocess.run([sys.executable, "-m", "pixport", str(alpha_exr), str(dst)],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "flattened" not in result.stderr
    with PILImage.open(dst) as image:
        assert image.mode == "RGBA"
        assert image.getpixel((4, 16))[3] == 0


def test_cli_rejects_transparent_jpeg_background(tmp_path, alpha_exr):
    dst = tmp_path / "output.jpg"
    result = subprocess.run([sys.executable, "-m", "pixport", "--background", "#12345600",
                             str(alpha_exr), str(dst)], capture_output=True, text=True, check=False)
    assert result.returncode == 1
    assert "opaque" in result.stderr
    assert not dst.exists()
