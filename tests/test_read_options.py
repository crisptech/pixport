"""Unknown keyword arguments to pixport.read() are reported by name, not as a damaged file."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

import pixport

sys.path.insert(0, str(Path(__file__).parent))
import raw_writer  # noqa: E402


def _dng(tmp_path):
    cfa = np.random.default_rng(3).integers(0, 65535, (16, 16)).astype(np.uint16)
    d = tmp_path / "ok.dng"
    d.write_bytes(raw_writer.dng(cfa))
    return d


def test_typo_option_is_named_not_reported_as_damage(tmp_path):
    d = _dng(tmp_path)
    with pytest.raises(pixport.PixportError) as excinfo:
        pixport.read(d, hlaf=True)
    assert "hlaf" in str(excinfo.value)
    assert "damaged" not in str(excinfo.value)


def test_known_option_still_reads(tmp_path):
    d = _dng(tmp_path)
    img = pixport.read(d, half=True)
    assert img.pixels.size > 0
