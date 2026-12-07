import numpy as np
import pytest
from PIL import Image as PILImage
from PIL import ImageCms

import pixport.__main__ as cli
from pixport import Image


@pytest.mark.parametrize("ext", ["jpg", "webp"])
def test_cli_keeps_icc_and_upright_exif_for_pillow_formats(tmp_path, monkeypatch, ext):
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    exif = PILImage.Exif()
    exif[271] = "Pixport test camera"
    exif[274] = 6
    source = Image(
        np.full((8, 8, 3), 0.5, dtype=np.float32),
        metadata={"icc": icc, "exif": exif.tobytes()[6:]},
    )
    monkeypatch.setattr(cli, "read", lambda _path: source)
    output = tmp_path / f"output.{ext}"

    assert cli.main(["input.png", str(output)]) == 0

    with PILImage.open(output) as result:
        assert result.info["icc_profile"] == icc
        result_exif = result.getexif()
        assert result_exif[271] == "Pixport test camera"
        assert result_exif[274] == 1
