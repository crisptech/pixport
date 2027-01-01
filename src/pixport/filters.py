"""Picture filters and selection tools, compiled (needs pixport-native).

A picture is an array of rows x columns x 4 (red, green, blue, alpha; colours not multiplied by the alpha) of uint8,
uint16 or float32, C-contiguous, at most 134 million pixels. Every filter returns a new array of the same type and
shape (``resample`` and ``transform`` the size asked for). Where neighbours are mixed, colours are multiplied by the
alpha first, so a clear pixel never lends its colour to the pixels round it. Past the border the border pixels repeat
(``transform`` is the exception: past the border is clear). Work runs on all cores but two with the GIL released;
PIXPORT_SIMD=0 picks the plain (non-AVX2) loops, which give the same results, and PIXPORT_FILTER_THREADS=n sets the
thread count.

    from pixport import filters
    soft = filters.gaussian(photo, 3.5)
    m = filters.flood(photo, 120, 80, tolerance=30)       # the magic wand: a float32 mask, rows x columns, 0 to 1
    m = filters.grow(filters.feather(m, 4), 2)
    cut = filters.refine_edge(photo, m, radius=8)

Editors that work on parts of a picture ask :func:`margin` how many pixels round a part a filter looks at: the filter
run on the part plus that margin (cut off at the picture's own borders) equals the same part of the whole. Filters that
depend on where a pixel is in the whole picture (``noise``, ``mosaic``, ``vignette``, ``distort``, ``fringe`` and the
radial blurs) take ``origin`` (where the part's corner is in the whole) and, for the lens ones, ``size`` of the whole.

Selections are float32 masks, rows x columns, 0 to 1.
"""

from __future__ import annotations

import math

import numpy as np

from . import _accel
from .errors import PixportError

__all__ = [
    "border", "box", "colour_range", "distort", "dust_and_scratches", "ellipse", "emboss", "feather", "find_edges", "flood",
    "fringe", "gaussian", "grow", "high_pass", "margin", "median", "mosaic", "motion", "noise", "offset", "outline",
    "polygon", "quick_select", "radial_spin", "radial_zoom", "rectangle", "reduce_noise", "refine_edge", "resample",
    "shrink", "smooth", "surface", "transform", "unsharp", "vignette",
]

if not _accel.has("filter_gaussian") or not _accel.has("select_flood"):
    raise PixportError("Filters need pixport-native (the same version as pixport).")

_n = _accel.native


def _pair(v, what):
    try:
        a, b = v
        return float(a), float(b)
    except (TypeError, ValueError):
        raise ValueError(f"{what}: two numbers") from None


def _whole(pixels, size):
    """The size (width, height) of the whole picture: the one given, else the pixels' own."""
    if size is None:
        shape = getattr(pixels, "shape", None)
        if shape is None or len(shape) != 3:
            raise TypeError("pixels: a rows x columns x 4 array")
        return int(shape[1]), int(shape[0])
    w, h = size
    return int(w), int(h)


# ---------------------------------------------------------------------------------------------------------------
# Blurs and sharpening


def gaussian(pixels, sigma):
    """Gaussian blur, sigma 0.1 to 1000 (pixels, the standard deviation).

    Sigmas under 4.25 use the weights out to 4.5 sigma. Larger ones blur at sigma 4, halve the picture and go on down to
    a small one, blur the rest there and double back up with 8-point interpolation, so the time stays about that of
    sigma 4 however large the sigma is, and the result is within 2e-3 (half a level of 255) of the true Gaussian."""
    return _n.filter_gaussian(pixels, float(sigma))


def box(pixels, radius):
    """Box blur of width 2 * radius + 1 (radius 0 to 1000, the end weights fractional), by running sums: the time does
    not depend on the radius."""
    return _n.filter_box(pixels, float(radius))


def motion(pixels, angle, length):
    """Motion blur along ``angle`` degrees (0 to the right, 90 up the picture) over ``length`` pixels (0 to 1000): the
    average of ``length`` + 1 bilinear samples along the line, centred on the pixel."""
    return _n.filter_motion(pixels, float(angle), float(length))


def radial_zoom(pixels, centre, amount, origin=(0, 0)):
    """Zoom blur: each pixel is the average of samples along the ray through the centre, from 1 - amount / 2 to
    1 + amount / 2 times its distance from it (``amount`` 0 to 1). ``centre`` is in the whole picture, ``origin`` is where
    these pixels' corner is in it. At most 48 bilinear samples a pixel."""
    cx, cy = _pair(centre, "centre")
    ox, oy = _pair(origin, "origin")
    return _n.filter_radial(pixels, True, cx, cy, float(amount), ox, oy)


def radial_spin(pixels, centre, amount, origin=(0, 0)):
    """Spin blur: the average of samples along the arc round the centre, ``amount`` degrees (0 to 360) in all, centred on
    the pixel. At most 48 bilinear samples a pixel."""
    cx, cy = _pair(centre, "centre")
    ox, oy = _pair(origin, "origin")
    return _n.filter_radial(pixels, False, cx, cy, float(amount), ox, oy)


def unsharp(pixels, radius, amount=1.0, threshold=0):
    """Unsharp mask: colour + amount * (colour - its Gaussian blur of sigma ``radius``), only in a channel where the
    difference is at least ``threshold`` (levels of 255). ``amount`` 0 to 20 (1 is 100 %). The alpha stays."""
    return _n.filter_unsharp(pixels, float(radius), float(amount), float(threshold))


def high_pass(pixels, radius):
    """Colour minus its Gaussian blur of sigma ``radius``, round mid grey. The alpha stays."""
    return _n.filter_high_pass(pixels, float(radius))


def median(pixels, radius):
    """Median over the square of (2 * radius + 1) pixels a side, radius 1 to 100, in each channel of the colours
    multiplied by the alpha (clear pixels count as black). 8-bit pictures are exact, and cost about the same per pixel
    at any radius (a histogram per column, moved along the window). uint16 and float32 pictures use 4096 levels (the
    median is the level's value, colours outside 0 to 1 are clipped) and cost grows with the radius."""
    return _n.filter_median(pixels, int(radius))


def dust_and_scratches(pixels, radius, threshold):
    """The median (radius 1 to 100) put in only where a pixel differs from it by at least ``threshold`` levels of 255 in a
    channel (0 to 255); everything else stays as it was."""
    return _n.filter_dust(pixels, int(radius), float(threshold))


def surface(pixels, radius, threshold):
    """Edge-keeping blur: the guided filter (He, Sun and Tang) with the picture as its own guide, in each channel of the
    colours multiplied by the alpha, box radius 1 to 500, edges higher than ``threshold`` levels of 255 kept. The time
    does not depend on the radius."""
    return _n.filter_surface(pixels, float(radius), float(threshold))


# ---------------------------------------------------------------------------------------------------------------
# Noise


def noise(pixels, amount, distribution="gaussian", monochrome=False, seed=0, origin=(0, 0)):
    """Add noise to the colours (not the alpha): standard deviation ``amount`` levels of 255 (0 to 1000), ``distribution``
    "gaussian" or "uniform", the same value in the three colours when ``monochrome``. The value at a pixel depends only
    on the seed and its place in the whole picture (``origin`` is where these pixels' corner is), so the same seed gives
    the same noise on any number of threads and on any part."""
    if distribution not in ("gaussian", "uniform"):
        raise ValueError("distribution: gaussian or uniform")
    ox, oy = (int(v) for v in origin)
    return _n.filter_noise(pixels, float(amount), distribution == "gaussian", bool(monochrome), int(seed) & (2**64 - 1), ox, oy)


def reduce_noise(pixels, strength, colour=0.5, detail=0.5):
    """Non-local means (Buades, Coll and Morel): each pixel is the weighted average of the pixels within 4 of it, the
    weights from how much their 3 x 3 neighbourhoods look like its own, in a luma / chroma / alpha space of the colours
    multiplied by the alpha. ``strength`` is the noise to remove in levels of 255 (0 to 100), ``colour`` (0 to 1) how much
    harder the chroma is smoothed, ``detail`` (0 to 1) how little the smoothing may flatten fine structure."""
    return _n.filter_reduce_noise(pixels, float(strength), float(colour), float(detail))


# ---------------------------------------------------------------------------------------------------------------
# Looks and moves


def mosaic(pixels, cell, origin=(0, 0)):
    """Cells of ``cell`` pixels square (1 to 10000), each the average of its pixels, the grid starting at the whole
    picture's corner (``origin``: where these pixels' corner is in it)."""
    ox, oy = (int(v) for v in origin)
    return _n.filter_mosaic(pixels, int(cell), ox, oy)


def emboss(pixels, angle, height=2.0, amount=100.0):
    """Relief in grey: 0.5 + amount / 100 * (the luma ``height`` pixels (0 to 100) toward ``angle`` degrees minus the luma
    as far the other way) / 2, of the colours multiplied by the alpha. The alpha stays."""
    return _n.filter_emboss(pixels, float(angle), float(height), float(amount))


def find_edges(pixels):
    """Outlines on white: 1 minus half the Sobel gradient of each colour channel (multiplied by the alpha). The alpha
    stays."""
    return _n.filter_find_edges(pixels)


def offset(pixels, dx, dy, wrap=True):
    """The picture moved ``dx`` right and ``dy`` down: what leaves one side comes in at the other (``wrap``), or the
    border pixels repeat."""
    return _n.filter_offset(pixels, int(dx), int(dy), bool(wrap))


# ---------------------------------------------------------------------------------------------------------------
# Lens corrections


def vignette(pixels, amount, midpoint=0.5, size=None, origin=(0, 0)):
    """Darken (``amount`` below 0, down to -1 for black corners) or lighten (above 0, up to 1) toward the corners of the
    whole picture, from the radius ``midpoint`` (0 to 1, the corner is 1) on, as a smoothstep. ``size`` is the whole
    picture's (width, height), ``origin`` where these pixels' corner is in it."""
    w, h = _whole(pixels, size)
    ox, oy = _pair(origin, "origin")
    return _n.filter_vignette(pixels, float(amount), float(midpoint), w, h, ox, oy)


def distort(pixels, k1, k2=0.0, size=None, origin=(0, 0)):
    """Lens distortion: each pixel takes what is at (1 + k1 r^2 + k2 r^4) times its distance from the centre of the whole
    picture (r is 1 in the corners; k1, k2 from -1 to 1; k1 above 0 is pincushion-correcting, below 0 barrel), sampled
    bicubically (Catmull-Rom) from the colours multiplied by the alpha."""
    w, h = _whole(pixels, size)
    ox, oy = _pair(origin, "origin")
    return _n.filter_distort(pixels, float(k1), float(k2), w, h, ox, oy)


def fringe(pixels, red_scale=1.0, blue_scale=1.0, size=None, origin=(0, 0)):
    """Colour fringing: red and blue are taken from places scaled about the centre of the whole picture by ``red_scale``
    and ``blue_scale`` (0.5 to 2; 1 leaves the channel), green and the alpha stay. Sampled bicubically (Catmull-Rom)."""
    w, h = _whole(pixels, size)
    ox, oy = _pair(origin, "origin")
    return _n.filter_fringe(pixels, float(red_scale), float(blue_scale), w, h, ox, oy)


# ---------------------------------------------------------------------------------------------------------------
# Resizing


def resample(pixels, width, height, how="lanczos"):
    """A new size. ``how``: "lanczos" (3 lobes), "bicubic" (Catmull-Rom), "bilinear", "nearest" or "area" (the share of
    each source pixel the new one covers). The kernel is stretched when shrinking so no pixel is skipped; alpha-correct."""
    return _n.filter_resample(pixels, int(width), int(height), str(how))


def transform(pixels, matrix, width, height, how="bicubic"):
    """Rotate, skew, scale or put in perspective: ``matrix`` (3 x 3, source to destination, on pixel-centre coordinates,
    so the centre of the top left pixel is (0, 0)) into ``width`` x ``height`` pixels. Each new pixel averages n x n
    samples of ``how`` ("lanczos", "bicubic", "bilinear", "nearest") spread over its footprint, n from how much the
    picture shrinks there (at most 4), after a big shrink first brings the source down by whole steps (area average),
    so shrinking is anti-aliased. Past the picture's border is clear."""
    m = np.asarray(matrix, dtype=np.float64).reshape(-1)
    return _n.filter_transform(pixels, [float(v) for v in m], int(width), int(height), str(how))


# ---------------------------------------------------------------------------------------------------------------
# Selections


def polygon(points, width, height, x0=0, y0=0, rule="evenodd"):
    """A polygon (a list of (x, y); may cross itself) as a mask of ``width`` x ``height`` pixels whose corner is (x0, y0):
    each pixel's covered share. ``rule`` "evenodd" or "nonzero". Exact for polygons that do not cross themselves; at the
    pixels where lines cross, close to it."""
    if rule not in ("evenodd", "nonzero"):
        raise ValueError("rule: evenodd or nonzero")
    p = np.asarray(points, dtype=np.float64)
    if p.size and (p.ndim != 2 or p.shape[1] != 2):
        raise ValueError("points: a list of (x, y)")
    p = np.ascontiguousarray(p.reshape(-1))
    return _n.select_polygon(p, int(width), int(height), float(x0), float(y0), rule == "nonzero")


def ellipse(x, y, w, h, width, height, x0=0, y0=0):
    """The ellipse in the box (x, y, w, h), anti-aliased (a polygon within a fiftieth of a pixel, of the same area)."""
    return _n.select_ellipse(float(x), float(y), float(w), float(h), int(width), int(height), float(x0), float(y0))


def rectangle(x, y, w, h, width, height, x0=0, y0=0):
    """The rectangle (x, y, w, h), fractional edges giving partly covered pixels."""
    return _n.select_rectangle(float(x), float(y), float(w), float(h), int(width), int(height), float(x0), float(y0))


def flood(pixels, x, y, tolerance=32.0, contiguous=True, antialias=True):
    """The magic wand: the pixels within ``tolerance`` levels of 255 (0 to 255) of the colour at (x, y), in any of red,
    green, blue (counted as much as the more opaque of the two pixels is) and alpha; with ``contiguous`` only those joined
    to it (4-connected; scanline spans with a stack of their own, no recursion). ``antialias`` softens the stair-steps
    (a 1 2 1 / 4 blur along rows and columns)."""
    return _n.select_flood(pixels, int(x), int(y), float(tolerance), bool(contiguous), bool(antialias))


def colour_range(pixels, colours, fuzziness=40.0):
    """How much each pixel is one of ``colours`` (a list of (red, green, blue[, alpha]), 0 to 255): 1 within half a level,
    falling off linearly to 0 at ``fuzziness`` levels (0 to 255) away; with fuzziness 0, 1 or 0."""
    return _n.select_colour_range(pixels, [[float(v) for v in c] for c in colours], float(fuzziness))


def feather(mask, radius):
    """Soft edges: a Gaussian blur of sigma ``radius`` / 2 (the border repeated)."""
    return _n.select_feather(mask, float(radius))


def grow(mask, px):
    """Grow the selection by ``px`` pixels all round, as a disc: the exact Euclidean distance (Felzenszwalb and
    Huttenlocher), so the time does not depend on ``px``. Pixels at least 0.5 count as selected; the new edge is
    anti-aliased over one pixel and what was selected stays as it was."""
    return _n.select_grow(mask, float(px))


def shrink(mask, px):
    """Shrink the selection by ``px`` pixels all round, as a disc (see :func:`grow`)."""
    return _n.select_shrink(mask, float(px))


def border(mask, px):
    """The band ``px`` wide round the edge of the selection (half of it each side): grown by px / 2 minus shrunk by px / 2."""
    return _n.select_border(mask, float(px))


def smooth(mask, px):
    """Rounds corners and removes specks: a Gaussian blur of sigma ``px`` / 2, then pushed back to a sharp edge (slope
    2.5 sigma at one half, so a straight edge is about a pixel wide again)."""
    return _n.select_smooth(mask, float(px))


def outline(mask, level=0.5, dtype="int32"):
    """The edges of the area where the mask is at least ``level`` (above 0, up to 1), for marching ants: a list of closed
    lines, each an (n, 2) array of corners (x, y) between pixels as int32 or float32, only where the line turns. The
    selected pixels are on the left of the way along (y down), so outer lines have a negative shoelace sum and holes a
    positive one. Pixels touching at a corner are separate areas. Memory is about 10 bytes per turn."""
    if dtype not in ("int32", "float32"):
        raise ValueError("dtype: int32 or float32")
    return _n.select_outline(mask, float(level), dtype == "float32")


def quick_select(pixels, seeds, current=None, subtract=False, edge=1.0):
    """Grow the selection from brush ``seeds`` (a mask; 1 where painted) by colour likeness and edges, after Bai and
    Sapiro's geodesic segmentation: the seeds (and what is ``current``ly selected) are the foreground, their colours make
    a smoothed histogram, pixels of colours not in it are background, and each pixel goes to the nearer of the two by a
    geodesic distance whose steps cost the change in how well the colour fits plus ``edge`` times the change in colour.
    ``subtract`` takes away the region the seeds grow instead. Returns the new selection."""
    if current is None:
        current = np.zeros(np.asarray(seeds).shape, dtype=np.float32)
    return _n.select_quick(pixels, seeds, current, bool(subtract), float(edge))


def refine_edge(pixels, mask, radius, eps=1e-3):
    """Soft edges for hair and fur: within ``radius`` pixels of the mask's edge, the mask is fitted to the picture's own
    colours by a guided filter with a colour guide (He, Sun and Tang), ``eps`` (1e-6 to 1) how much colour variation
    counts as an edge (smaller follows the picture more closely); elsewhere the mask stays."""
    return _n.select_refine(pixels, mask, float(radius), float(eps))


# ---------------------------------------------------------------------------------------------------------------
# Margins


def margin(name, params=None):
    """How many pixels round a part of a picture ``name`` looks at, with the same ``params`` as its call (only the ones
    that matter): a filter run on the part plus this margin (cut off at the picture's own borders) equals the same part of
    the whole, exactly, except for ``gaussian`` with sigma over 4.25 (within 2e-3). The lens filters and the radial blurs
    need ``size`` (the whole picture) and the radial ones ``centre``. ``resample``, ``transform`` and a wrapping
    ``offset`` have no margin (ValueError)."""
    p = dict(params or {})

    def get(key):
        if key not in p:
            raise ValueError(f"{name}: needs {key}")
        return p[key]

    if name in ("gaussian", "unsharp", "high_pass"):
        s = float(get("sigma" if name == "gaussian" else "radius"))
        return math.ceil(4.5 * s) + 1 if s < 4.25 else math.ceil(5 * s) + 12
    if name == "box":
        return math.ceil(float(get("radius"))) + 2
    if name == "motion":
        return math.ceil(float(get("length")) / 2) + 2
    if name in ("median", "dust_and_scratches"):
        return int(get("radius"))
    if name == "surface":
        return math.ceil(2 * float(get("radius"))) + 3
    if name == "reduce_noise":
        return 6
    if name == "mosaic":
        return int(get("cell")) - 1
    if name == "emboss":
        return math.ceil(float(p.get("height", 2.0))) + 2
    if name == "find_edges":
        return 1
    if name in ("noise", "vignette"):
        return 0
    if name == "offset":
        if p.get("wrap", True):
            raise ValueError("offset: wrapping needs the whole picture")
        return max(abs(int(get("dx"))), abs(int(get("dy")))) + 1
    if name == "radial_zoom":
        return math.ceil(float(get("amount")) / 2 * _radial_far(p)) + 3
    if name == "radial_spin":
        far = _radial_far(p)
        return math.ceil(2 * far * math.sin(min(math.radians(float(get("amount"))), 2 * math.pi) / 4)) + 3
    if name == "distort":
        w, h = (int(v) for v in get("size"))
        half = math.hypot(w, h) / 2
        k1, k2 = float(get("k1")), float(p.get("k2", 0.0))
        worst = max(abs(k1 * r * r + k2 * r**4) * r * half for r in (i / 200 for i in range(201)))
        return math.ceil(worst) + 4
    if name == "fringe":
        w, h = (int(v) for v in get("size"))
        half = math.hypot(w, h) / 2
        return math.ceil(max(abs(float(p.get("red_scale", 1.0)) - 1), abs(float(p.get("blue_scale", 1.0)) - 1)) * half) + 4
    raise ValueError(f"{name}: no margin (the whole picture is needed)")


def _radial_far(p):
    cx, cy = (float(v) for v in p["centre"]) if "centre" in p else (None, None)
    if cx is None or "size" not in p:
        raise ValueError("radial blurs: need centre and size")
    w, h = (int(v) for v in p["size"])
    return math.hypot(max(abs(cx), abs(w - 1 - cx)), max(abs(cy), abs(h - 1 - cy)))
