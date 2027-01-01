"""Tests that Image.to_srgb only accepts bits=8 or bits=16."""

from __future__ import annotations

import numpy as np
import pytest

from pixport import Image


def _img() -> Image:
    rng = np.random.default_rng(9)
    return Image(rng.random((4, 4, 3), dtype=np.float32), "srgb", {})


def test_to_srgb_8_and_16_still_work():
    assert _img().to_srgb(bits=8).dtype == np.uint8
    assert _img().to_srgb(bits=16).dtype == np.uint16


def test_to_srgb_rejects_other_bits():
    with pytest.raises(ValueError):
        _img().to_srgb(bits=10)
