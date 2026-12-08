"""CLI stops with exit code 2 without modifying the file when input and output are the same."""

from __future__ import annotations

import os

import numpy as np

import pixport
import pixport.__main__ as cli
from pixport import Image


def _sample_hdr(path):
    arr = np.full((8, 12, 3), 0.5, dtype=np.float32)
    pixport.write(Image(arr, "linear", {}), path)
    return path.read_bytes()


def test_cli_refuses_identical_input_and_output_path(tmp_path, capsys):
    src = tmp_path / "photo.hdr"
    original = _sample_hdr(src)

    rc = cli.main([str(src), str(src)])
    assert rc == 2
    assert src.read_bytes() == original
    assert "same file" in capsys.readouterr().err


def test_cli_refuses_resolved_alias_path(tmp_path, monkeypatch, capsys):
    sub = tmp_path / "sub"
    sub.mkdir()
    src = tmp_path / "photo.hdr"
    original = _sample_hdr(src)
    monkeypatch.chdir(tmp_path)

    rc = cli.main(["photo.hdr", "sub/../photo.hdr"])
    assert rc == 2
    assert src.read_bytes() == original
    assert "same file" in capsys.readouterr().err


def test_cli_refuses_symlink_or_hardlink_to_same_file(tmp_path, capsys):
    src = tmp_path / "photo.hdr"
    original = _sample_hdr(src)
    link = tmp_path / "alias.hdr"
    try:
        link.symlink_to(src)
    except OSError:
        os.link(src, link)

    rc = cli.main([str(src), str(link)])
    assert rc == 2
    assert src.read_bytes() == original
    assert "same file" in capsys.readouterr().err


def test_cli_converts_distinct_output_without_modifying_source(tmp_path):
    src = tmp_path / "src.hdr"
    dst = tmp_path / "out.png"
    original = _sample_hdr(src)

    rc = cli.main([str(src), str(dst)])
    assert rc == 0
    assert src.read_bytes() == original
    assert dst.is_file()
