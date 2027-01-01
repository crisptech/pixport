"""A layered picture that is painted on live (needs pixport-native).

``Canvas`` holds layers of pixels, fills, adjustments and groups, with masks, clipping and every one of Photoshop's blend
modes, and shows any part of the picture at any size while it changes: only what changed is mixed again, from the pixels
that are saved, so the screen shows what a file gets.

    from pixport.paint import Canvas
    c = Canvas(4000, 3000, bits=16)
    photo = c.add("pixels", name="Photo")
    c.put(photo, 0, 0, pixels)                  # rows x columns x 4, uint16, alpha not multiplied in
    c.add("hsl", (0.0, -0.3, 0.0))              # a little less colour
    c.step("Brush")                             # what follows is one step to undo
    c.stroke(photo, 60, (1.0, 0.0, 0.0))
    c.stroke_to([(100, 100, 1.0), (400, 160, 1.0)])
    c.stroke_end()
    c.show(1, 0, 0, screen)                     # half size, into a Qt ARGB32_Premultiplied image
"""

from __future__ import annotations

from . import _accel
from .errors import PixportError

__all__ = ["Canvas"]

if not _accel.has("Canvas"):
    raise PixportError("Painting needs pixport-native (the same version as pixport).")

Canvas = _accel.native.Canvas
