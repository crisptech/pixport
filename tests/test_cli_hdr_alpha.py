"""The CLI reports HDR's loss of alpha, without changing the encoded RGB."""

import numpy as np
import pytest

import pixport
import pixport.__main__ as cli


@pytest.fixture
def rgb():
    rgb = np.tile(np.array([[[0.25, 0.75, 1.5], [2.0, 0.5, 0.125]]], np.float32), (2, 5, 1))
    return rgb


def _source(tmp_path, rgb, alpha):
    src = tmp_path / "source.exr"
    pixels = rgb if alpha is None else np.concatenate(
        (rgb, np.full((*rgb.shape[:2], 1), alpha, np.float32)), axis=2
    )
    pixport.write(pixport.Image(pixels, "linear"), src)
    assert pixport.read(src).has_alpha == (alpha is not None)
    return src


@pytest.mark.parametrize("alpha", [None, 0.25, 1.0], ids=["rgb", "transparent", "opaque-alpha"])
def test_cli_hdr_alpha_notice_and_pixels(tmp_path, capsys, rgb, alpha):
    src = _source(tmp_path, rgb, alpha)
    dst = tmp_path / "output.hdr"
    expected = tmp_path / "expected.hdr"
    pixport.write(pixport.Image(rgb, "linear"), expected)

    assert cli.main([str(src), str(dst)]) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    if alpha is None:
        assert captured.err == ""
    else:
        assert captured.err == "pixport: dropped alpha channel for HDR output\n"
    assert dst.read_bytes() == expected.read_bytes()
    back = pixport.read(dst)
    assert back.transfer == "linear" and back.pixels.shape == rgb.shape
    assert np.all(np.abs(back.pixels - rgb) <= rgb.max(axis=2, keepdims=True) / 128)


def test_cli_keeps_alpha_without_hdr_notice(tmp_path, capsys, rgb):
    src = _source(tmp_path, rgb, 0.25)
    dst = tmp_path / "output.exr"

    assert cli.main([str(src), str(dst)]) == 0
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""
    np.testing.assert_array_equal(pixport.read(dst).pixels, pixport.read(src).pixels)


def test_cli_failed_hdr_write_has_no_alpha_notice(tmp_path, capsys, rgb):
    src = _source(tmp_path, rgb, 0.25)
    dst = tmp_path / "missing" / "output.hdr"

    assert cli.main([str(src), str(dst)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "can't write" in captured.err.lower()
    assert "dropped alpha" not in captured.err
    assert not dst.exists()
