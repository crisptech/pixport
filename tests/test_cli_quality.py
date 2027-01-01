import pytest

from pixport import __main__ as cli


@pytest.mark.parametrize(("ext", "quality"), [("png", "50"), ("jpg", "0"), ("webp", "101")])
def test_invalid_quality_before_reading(ext, quality, capsys):
    assert cli.main(["missing.png", f"out.{ext}", "--quality", quality]) == 1
    assert "--quality" in capsys.readouterr().err


def test_jpeg_quality(tmp_path):
    import numpy as np

    import pixport

    pytest.importorskip("PIL.Image")
    src = tmp_path / "noise.exr"
    pixels = np.random.default_rng(42).random((128, 128, 3), dtype=np.float32)
    pixport.write(pixport.Image(pixels, "linear"), src)
    sizes = []
    for quality in ("30", "95"):
        dst = tmp_path / f"{quality}.jpg"
        assert cli.main([str(src), str(dst), "--quality", quality]) == 0
        sizes.append(dst.stat().st_size)
    assert sizes[1] > sizes[0]


def test_jxl_quality(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "read", lambda path: object())
    monkeypatch.setattr(cli, "write", lambda img, path, **opts: calls.append(opts))
    assert cli.main(["in.png", "out.jxl", "--quality", "88"]) == 0
    assert calls == [{"quality": 88}]
