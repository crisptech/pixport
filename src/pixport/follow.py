"""Points followed from one picture to the next, as for holding a shaky video still (needs pixport-native).

    was, now = Pyramid(one), Pyramid(two)
    at = was.corners()
    to, found = was.follow(now, at)

`Pyramid(picture)` takes a grey picture (float32, rows x columns, 0 to 255, at least 24 pixels each way).
`corners(inside=None, grid=(9, 16))` gives the best place to follow in each cell of a grid, n x 2 (x, y), or in the box
round what `inside` (bool, rows x columns) marks and only there. `follow(next, points, guess=None)` gives where the points
are in the next picture (n x 2, float64) and which of them were found (n, bool); `guess`: where to begin to look.
Corners are Shi and Tomasi's, the following is Lucas and Kanade's on up to four sizes of the picture, in squares of 17 x 17
pixels less their mean, so a picture that is evenly brighter hasn't moved. Threads may do several pictures at once."""

from __future__ import annotations

from pixport_native import Pyramid

__all__ = ["Pyramid"]
