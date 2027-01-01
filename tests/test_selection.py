"""Selections: shapes, the wand, grow and shrink, outlines, quick select and refine edge, against slow NumPy versions."""

from __future__ import annotations

import math
import time
from collections import deque

import numpy as np
import pytest

from pixport import _accel

if not _accel.has("select_flood"):
    pytest.skip("needs pixport-native", allow_module_level=True)

from pixport import filters as F

TYPES = {"u8": (np.uint8, 255.0), "u16": (np.uint16, 65535.0), "f32": (np.float32, 1.0)}


def as_depth(f, depth):
    dt, top = TYPES[depth]
    if depth == "f32":
        return f.astype(np.float32)
    return np.clip(np.floor(f * top + 0.5), 0, top).astype(dt)


def rgba(rng, h, w, depth):
    f = rng.random((h, w, 4))
    return as_depth(f, depth)


# ---------------------------------------------------------------------------------------------------------------
# Shapes


def inside(points, xs, ys, nonzero):
    """Whether each point is inside the polygon: the crossing number (even-odd) or the winding number."""
    pts = np.asarray(points, float)
    wn = np.zeros(xs.shape, int)
    cn = np.zeros(xs.shape, int)
    for i in range(len(pts)):
        (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % len(pts)]
        up = (y0 <= ys) & (y1 > ys)
        down = (y0 > ys) & (y1 <= ys)
        t = (ys - y0) / np.where(y1 != y0, y1 - y0, 1)
        right = xs < x0 + t * (x1 - x0)
        wn += np.where(up & right, 1, 0) - np.where(down & right, 1, 0)
        cn += (up | down) & right
    return (wn != 0) if nonzero else (cn % 2 == 1)


def brute(points, w, h, x0=0, y0=0, nonzero=False, n=32):
    """The covered share of each pixel by n x n sample points."""
    sub = (np.arange(n) + 0.5) / n
    ys = (np.arange(h)[:, None] + sub[None, :]).reshape(-1)[:, None] + y0
    xs = (np.arange(w)[:, None] + sub[None, :]).reshape(-1)[None, :] + x0
    ins = inside(points, np.broadcast_to(xs, (h * n, w * n)), np.broadcast_to(ys, (h * n, w * n)), nonzero)
    return ins.reshape(h, n, w, n).mean((1, 3))


def shoelace(points):
    p = np.asarray(points, float)
    return abs(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])) / 2


def test_a_triangle_covers_what_the_samples_say_and_its_area_is_exact():
    tri = [(2.3, 1.7), (17.4, 4.1), (6.8, 15.2)]
    m = F.polygon(tri, 20, 18)
    assert m.dtype == np.float32 and m.shape == (18, 20)
    assert abs(m.sum() - shoelace(tri)) < 1e-3
    assert np.abs(m - brute(tri, 20, 18)).max() < 0.02


def test_a_concave_polygon_and_a_corner_offset():
    poly = [(1, 1), (14, 2), (13.5, 9), (8, 5), (3.2, 12.8), (1.4, 8)]
    m = F.polygon(poly, 16, 14)
    assert np.abs(m - brute(poly, 16, 14)).max() < 0.02
    # the mask's corner somewhere else
    moved = F.polygon([(x + 100.5, y - 40.25) for x, y in poly], 16, 14, 100.5, -40.25)
    assert np.abs(moved - m).max() < 1e-5


def test_a_polygon_that_runs_off_the_mask_is_cut_by_it():
    poly = [(-10.5, -4.2), (30.7, 3.3), (26.1, 40.9), (-5, 22.4)]
    m = F.polygon(poly, 20, 15)
    assert np.abs(m - brute(poly, 20, 15)).max() < 0.02
    big = F.polygon([(-1e9, -1e9), (1e9, -1e9), (1e9, 1e9), (-1e9, 1e9)], 6, 5)
    assert np.array_equal(big, np.ones((5, 6), np.float32))
    away = F.polygon([(100, 100), (200, 100), (150, 200)], 20, 20)
    assert not away.any()


@pytest.mark.parametrize("rule", ["evenodd", "nonzero"])
def test_a_star_that_crosses_itself_follows_the_rule(rule):
    pts = [(10 + 9 * math.sin(4 * math.pi * k / 5), 10 - 9 * math.cos(4 * math.pi * k / 5)) for k in range(5)]
    m = F.polygon(pts, 20, 20, rule=rule)
    ref = brute(pts, 20, 20, nonzero=rule == "nonzero")
    # exact away from the lines; where two lines cross a pixel the share is close
    assert np.abs(m - ref).max() < 0.3
    assert (np.abs(m - ref) > 0.03).mean() < 0.06
    centre = m[9:11, 9:11]
    assert centre.min() == (1.0 if rule == "nonzero" else 0.0) == centre.max()


def test_a_polygon_with_nothing_or_a_line_covers_nothing():
    assert not F.polygon([], 5, 5).any()
    assert not F.polygon([(1, 1), (4, 4)], 5, 5).any()
    assert not F.polygon([(1, 1), (4, 1), (7, 1)], 5, 5).any()


def test_ellipses_and_rectangles():
    m = F.ellipse(3.3, 2.1, 30.6, 17.2, 40, 25)
    assert abs(m.sum() - math.pi * 15.3 * 8.6) < 0.05
    sub = 16
    ys2 = (np.arange(25 * sub) + 0.5) / sub
    xs2 = (np.arange(40 * sub) + 0.5) / sub
    ref = ((((xs2[None, :] - 18.6) / 15.3) ** 2 + ((ys2[:, None] - 10.7) / 8.6) ** 2) <= 1).reshape(25, sub, 40, sub).mean((1, 3))
    assert np.abs(m - ref).max() < 0.05
    assert F.ellipse(5, 5, 0, 4, 20, 20).sum() == 0
    r = F.rectangle(2.25, 1.5, 7.5, 3.25, 14, 8)
    assert np.allclose(r[1, 2], 0.5 * 0.75) and np.allclose(r[2, 5], 1.0) and np.allclose(r[4, 9], 0.75 * 0.75)
    assert abs(r.sum() - 7.5 * 3.25) < 1e-4
    off = F.rectangle(102.25, 51.5, 7.5, 3.25, 14, 8, 100, 50)
    assert np.allclose(off, r, atol=1e-6)


# ---------------------------------------------------------------------------------------------------------------
# The wand


def ref_flood(px, x, y, tol, contiguous, depth):
    top = TYPES[depth][1]
    f = px.astype(np.float64) / top
    s = f[y, x]
    amax = np.maximum(f[..., 3], s[3])
    d = np.maximum(np.abs(f[..., 3] - s[3]), (np.abs(f[..., :3] - s[:3]) * amax[..., None]).max(-1))
    ok = d <= tol / 255
    if not contiguous:
        return ok
    seen = np.zeros(ok.shape, bool)
    todo = deque([(y, x)])
    seen[y, x] = True
    h, w = ok.shape
    while todo:
        j, i = todo.popleft()
        for dj, di in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = j + dj, i + di
            if 0 <= a < h and 0 <= b < w and not seen[a, b] and ok[a, b]:
                seen[a, b] = True
                todo.append((a, b))
    return seen


def blobs(rng, h, w, depth, noise=0.0):
    """Flat regions of a few colours (some with alpha) with a little noise."""
    f = np.zeros((h, w, 4))
    f[..., :3] = rng.random(3)
    f[..., 3] = 1
    for _ in range(6):
        y0, x0 = rng.integers(0, h - 4), rng.integers(0, w - 4)
        f[y0 : y0 + rng.integers(3, h // 2), x0 : x0 + rng.integers(3, w // 2)] = [*rng.random(3), rng.choice([1, 1, 0.5, 0])]
    f += rng.normal(0, noise, f.shape)
    return as_depth(np.clip(f, 0, 1), depth)


@pytest.mark.parametrize("depth", list(TYPES))
@pytest.mark.parametrize("contiguous", [True, False])
def test_the_wand_selects_what_a_plain_search_does(depth, contiguous):
    rng = np.random.default_rng(1)
    for k in range(4):
        px = blobs(rng, 30, 37, depth, noise=0.01)
        x, y = int(rng.integers(0, 37)), int(rng.integers(0, 30))
        for tol in (3.5, 20.5, 60.5):
            got = F.flood(px, x, y, tol, contiguous, antialias=False)
            assert got.dtype == np.float32 and got.shape == (30, 37)
            ref = ref_flood(px, x, y, tol, contiguous, depth)
            assert np.array_equal(got > 0.5, ref), (k, tol)
            assert set(np.unique(got)) <= {0.0, 1.0}


def test_the_wand_is_four_connected_and_stops_at_a_wall():
    px = np.zeros((7, 7, 4), np.uint8)
    px[..., 3] = 255
    px[3, :] = 255  # a white wall
    px[3, 3] = (0, 0, 0, 255)  # a gap
    m = F.flood(px, 0, 0, 10, True, False)
    assert m[:3].all() and m[3, 3] == 1 and m[4:].all() and not m[3, [0, 1, 2, 4, 5, 6]].any()
    px[3, 3] = 255
    m = F.flood(px, 0, 0, 10, True, False)
    assert m[:3].all() and not m[3:].any()
    # diagonal neighbours are not joined
    d = np.zeros((4, 4, 4), np.uint8)
    d[..., 3] = 255
    d[1, 1] = d[2, 2] = (255, 255, 255, 255)
    m = F.flood(d, 1, 1, 5, True, False)
    assert m[1, 1] == 1 and m.sum() == 1
    assert F.flood(d, 1, 1, 5, False, False).sum() == 2


def test_the_wand_compares_clear_pixels_by_alpha_only_and_softens_its_edges():
    px = np.zeros((6, 6, 4), np.uint8)
    px[..., :3] = np.random.default_rng(2).integers(0, 255, (6, 6, 3))  # clear pixels of any colour
    px[:, 3:] = (200, 10, 10, 255)
    m = F.flood(px, 0, 0, 5, True, False)
    assert m[:, :3].all() and not m[:, 3:].any()
    soft = F.flood(px, 0, 0, 5, True, True)
    assert soft[2, 0] == 1 and 0 < soft[2, 2] < 1 and 0 < soft[2, 3] < 1 and soft[2, 5] == 0


def test_a_big_flood_is_quick_and_deep():
    # a long thin snake, which a recursive fill would not survive
    h, w = 3000, 3000
    px = np.zeros((h, w, 4), np.uint8)
    px[..., 3] = 255
    px[1::2, 1:] = 255
    px[1::2, :1] = 0
    px[2::4, 0] = 0
    px[::4, w - 1] = 0
    px[..., :3] = px[..., 3:4]
    px[1::2, 1:, :3] = 255
    px[1::2, 1:, 3] = 255
    m = F.flood(px, 5, 1, 1, True, False)
    assert m.sum() > 0
    flat = np.full((4000, 6000, 4), 77, np.uint8)
    t = time.perf_counter()
    m = F.flood(flat, 100, 100, 5, True, True)
    el = time.perf_counter() - t
    assert m.min() == 1 and m.shape == (4000, 6000)
    assert el < 3.0, el


@pytest.mark.parametrize("depth", list(TYPES))
def test_colour_range(depth):
    rng = np.random.default_rng(3)
    px = rgba(rng, 15, 18, depth)
    cols = [(200, 30, 90), (10, 250, 40, 128)]
    top = TYPES[depth][1]
    f = px.astype(np.float64) / top
    ds = []
    for c in cols:
        c = np.array(c if len(c) == 4 else [*c, 255]) / 255
        amax = np.maximum(f[..., 3], c[3])
        ds.append(np.maximum(np.abs(f[..., 3] - c[3]), (np.abs(f[..., :3] - c[:3]) * amax[..., None]).max(-1)))
    d = np.minimum(*ds) * 255
    ref = np.where(d <= 0.5, 1.0, np.clip(1 - d / 80, 0, 1))
    got = F.colour_range(px, cols, 80)
    assert np.abs(got - ref).max() < 2e-4
    hard = F.colour_range(px, [tuple(float(v) / top * 255 for v in px[3, 4])], 0)
    assert hard[3, 4] == 1 and set(np.unique(hard)) <= {0.0, 1.0}


# ---------------------------------------------------------------------------------------------------------------
# Feather, grow, shrink, border, smooth


def ref_dist(m, to_set):
    """The distance from each pixel to the nearest pixel where to_set is true, by brute force."""
    h, w = m.shape
    ys, xs = np.nonzero(to_set)
    if len(ys) == 0:
        return np.full((h, w), np.inf)
    gy, gx = np.mgrid[0:h, 0:w]
    return np.sqrt(((gy[..., None] - ys) ** 2 + (gx[..., None] - xs) ** 2).min(-1))


def ref_grow(m, px):
    d = ref_dist(m, m >= 0.5)
    return np.maximum(m, np.clip(px - d + 1, 0, 1))


def ref_shrink(m, px):
    d = ref_dist(m, m < 0.5)
    return np.minimum(m, np.clip(d - px, 0, 1))


def random_mask(rng, h, w, soft=True):
    m = (rng.random((h, w)) > 0.55).astype(np.float32)
    m = np.maximum(m, F.rectangle(5, 4, w // 2, h // 2, w, h))
    if soft:
        m = np.where(rng.random((h, w)) < 0.15, rng.random((h, w)), m).astype(np.float32)
    return m


@pytest.mark.parametrize("px", [0.5, 1.0, 1.7, 3.0, 8.25])
def test_grow_and_shrink_are_discs_by_the_true_distance(px):
    rng = np.random.default_rng(4)
    for soft in (False, True):
        m = random_mask(rng, 26, 31, soft)
        assert np.abs(F.grow(m, px) - ref_grow(m, px)).max() < 1e-5
        assert np.abs(F.shrink(m, px) - ref_shrink(m, px)).max() < 1e-5


def test_grow_and_shrink_edge_cases():
    m = np.zeros((9, 9), np.float32)
    assert not F.grow(m, 5).any() and not F.shrink(m, 5).any()
    full = np.ones((9, 9), np.float32)
    assert F.shrink(full, 3).min() == 1  # nothing to shrink away from
    one = np.zeros((11, 11), np.float32)
    one[5, 5] = 1
    g = F.grow(one, 3)
    # a disc of radius 3 round the pixel: about its area
    assert abs(g.sum() - (math.pi * 3.5**2)) < 5
    assert np.array_equal(F.grow(one, 0), one) and np.array_equal(F.shrink(one, 0), one)
    assert F.shrink(one, 1.0).sum() == 0 and abs(F.shrink(one, 0.6).sum() - 0.4) < 1e-6


def test_grow_takes_the_same_time_for_any_size():
    rng = np.random.default_rng(5)
    m = (rng.random((1500, 1500)) > 0.999).astype(np.float32)
    F.grow(m, 2)
    times = []
    for px in (2, 20, 400):
        t = time.perf_counter()
        F.grow(m, px)
        times.append(time.perf_counter() - t)
    assert times[2] < 3 * times[0] + 0.3, times


def test_grow_by_a_big_size_is_still_a_disc():
    one = np.zeros((301, 301), np.float32)
    one[150, 150] = 1
    g = F.grow(one, 100)
    assert abs(g.sum() - math.pi * 100.5**2) < 0.002 * math.pi * 100**2 + 40


def test_border_is_a_band_round_the_edge():
    rng = np.random.default_rng(6)
    m = random_mask(rng, 28, 33, False)
    ref = np.clip(ref_grow(m, 2.0) - ref_shrink(m, 2.0), 0, 1)
    assert np.abs(F.border(m, 4.0) - ref).max() < 1e-5
    r = F.rectangle(10, 10, 40, 40, 60, 60)
    b = F.border(r, 6)
    assert b[30, 30] == 0 and b[10, 30] == 1 and b[8, 30] == 1 and b[6, 30] == 0 and b[12, 30] == 1 and b[14, 30] == 0


def gauss_ref(m, s):
    r = max(1, math.ceil(4.5 * s))
    k = np.exp(-(np.arange(-r, r + 1) ** 2) / (2 * s * s))
    k /= k.sum()
    p = np.pad(m.astype(np.float64), r, mode="edge")
    rows = sum(k[j] * p[j : j + m.shape[0], :] for j in range(2 * r + 1))
    return sum(k[j] * rows[:, j : j + m.shape[1]] for j in range(2 * r + 1))


@pytest.mark.parametrize("radius", [0.5, 3.0, 7.0, 30.0])
def test_feather_is_a_gaussian_of_half_the_radius(radius):
    rng = np.random.default_rng(7)
    m = random_mask(rng, 40, 45, True)
    tol = 1e-5 if radius / 2 < 4.25 else 2e-3
    assert np.abs(F.feather(m, radius) - gauss_ref(m, radius / 2)).max() < tol
    assert np.array_equal(F.feather(m, 0), m)


def test_smooth_rounds_corners_and_removes_specks():
    m = F.rectangle(10, 10, 30, 30, 60, 60)
    m[3, 3] = 1  # a speck
    m[30, 30] = 0  # a hole
    s = F.smooth(m, 4)
    assert s[3, 3] == 0 and s[30, 30] == 1
    assert s[10, 10] < 0.5 and s[25, 10] > 0.99 and s[25, 8] < 0.01
    g = gauss_ref(m, 2.0)
    k = 5.0
    assert np.abs(s - np.clip((g - 0.5) * k + 0.5, 0, 1)).max() < 1e-4
    assert np.array_equal(F.smooth(m, 0), m)


# ---------------------------------------------------------------------------------------------------------------
# Outline


def edges_count(m):
    p = np.pad(m, 1)
    return int((p[1:, :] != p[:-1, :]).sum() + (p[:, 1:] != p[:, :-1]).sum())


def shoelace_signed(line):
    p = line.astype(np.int64)
    return int(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))


def check_outline(m, level=0.5):
    sel = m >= level
    lines = F.outline(m, level)
    # every line closes (no repeated corner), the lengths add up to the number of edges between selected and not, the
    # signed areas add up to minus the selected area (outer lines negative, holes positive)
    total_len = 0
    area = 0
    for ln in lines:
        assert ln.dtype == np.int32 and ln.ndim == 2 and ln.shape[1] == 2 and len(ln) >= 4
        d = np.abs(np.roll(ln, -1, 0) - ln)
        assert ((d.sum(1) > 0) & ((d == 0).any(1))).all()  # axis-aligned steps that are not nothing
        total_len += int(d.sum())
        area += shoelace_signed(ln)
    assert total_len == edges_count(sel)
    assert area == -2 * int(sel.sum())
    return lines


def test_the_outline_of_one_pixel_a_block_and_a_ring():
    m = np.zeros((6, 7), np.float32)
    m[2, 3] = 1
    (ln,) = F.outline(m)
    assert sorted(map(tuple, ln.tolist())) == [(3, 2), (3, 3), (4, 2), (4, 3)]
    assert shoelace_signed(ln) < 0
    ring = F.rectangle(1, 1, 9, 9, 12, 12)
    ring[4:7, 4:7] = 0
    lines = check_outline(ring)
    assert sorted(len(l_) for l_ in lines) == [4, 4]
    signs = sorted(shoelace_signed(l_) for l_ in lines)
    assert signs[0] == -2 * 81 and signs[1] == 2 * 9
    f = F.outline(m, 0.5, "float32")
    assert f[0].dtype == np.float32 and np.array_equal(f[0], ln.astype(np.float32))


def test_the_outline_levels_and_corner_touching_pixels():
    m = np.zeros((4, 4), np.float32)
    m[1, 1] = m[2, 2] = 1
    lines = check_outline(m)
    assert len(lines) == 2  # two separate areas
    soft = np.zeros((5, 5), np.float32)
    soft[1:4, 1:4] = 0.6
    soft[2, 2] = 0.9
    assert len(F.outline(soft, 0.5)) == 1 and len(F.outline(soft, 0.7)) == 1 and len(F.outline(soft, 0.95)) == 0
    assert F.outline(np.zeros((3, 3), np.float32)) == []
    full = F.outline(np.ones((3, 5), np.float32))
    assert len(full) == 1 and sorted(map(tuple, full[0].tolist())) == [(0, 0), (0, 3), (5, 0), (5, 3)]


def test_the_outline_of_random_masks_is_whole():
    rng = np.random.default_rng(8)
    for density in (0.1, 0.5, 0.9):
        m = (rng.random((60, 70)) < density).astype(np.float32)
        check_outline(m)
    blobs_ = F.feather((rng.random((120, 140)) > 0.8).astype(np.float32), 8)
    for level in (0.1, 0.3, 0.5):
        check_outline(blobs_, level)


def test_a_big_noisy_outline_stays_in_memory():
    rng = np.random.default_rng(9)
    m = (rng.random((2000, 2500)) < 0.5).astype(np.float32)
    lines = check_outline(m)
    pts = sum(len(x) for x in lines)
    assert pts > 1_000_000


# ---------------------------------------------------------------------------------------------------------------
# Quick select and refine edge


def iou(a, b):
    a, b = a >= 0.5, b >= 0.5
    return (a & b).sum() / max((a | b).sum(), 1)


def scene(rng, noise=0.04):
    """A red disc with a darker rim on a blue ground, and a green square, with noise."""
    h, w = 120, 160
    ys, xs = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 4))
    img[..., :3] = (0.15, 0.2, 0.8)
    img[..., 3] = 1
    disc = (xs - 60) ** 2 + (ys - 60) ** 2 < 40**2
    img[disc, :3] = (0.9, 0.2, 0.15)
    rim = disc & ((xs - 60) ** 2 + (ys - 60) ** 2 > 33**2)
    img[rim, :3] = (0.82, 0.18, 0.14)
    sq = (xs > 115) & (xs < 150) & (ys > 20) & (ys < 55)
    img[sq, :3] = (0.2, 0.85, 0.3)
    img[..., :3] += rng.normal(0, noise, (h, w, 3))
    return as_depth(np.clip(img, 0, 1), "u8"), disc, sq


def test_quick_select_grows_a_stroke_to_the_object_and_stops_at_its_edge():
    rng = np.random.default_rng(10)
    img, disc, sq = scene(rng)
    seeds = F.rectangle(50, 55, 22, 6, 160, 120)
    m = F.quick_select(img, seeds)
    assert m.dtype == np.float32 and m.shape == (120, 160)
    assert iou(m, disc) > 0.93, iou(m, disc)
    assert not (m >= 0.5)[sq].any()
    # adding the other object to what is selected
    seeds2 = F.rectangle(125, 30, 10, 5, 160, 120)
    both = F.quick_select(img, seeds2, m)
    assert iou(both, disc | sq) > 0.93 and (both >= m - 1e-6).all()
    # taking the square away again
    back = F.quick_select(img, seeds2, both, subtract=True)
    assert iou(back, disc) > 0.93 and not (back >= 0.5)[sq].any()
    # no seeds, nothing to do
    assert np.array_equal(F.quick_select(img, np.zeros((120, 160), np.float32), m), m)


def test_quick_select_with_a_stroke_on_a_flat_object_on_the_same_colour_ground_stays_in_bounds():
    img = np.full((50, 60, 4), 128, np.uint8)
    img[..., 3] = 255
    img[10:40, 10:30] = (250, 20, 20, 255)
    m = F.quick_select(img, F.rectangle(15, 20, 8, 3, 60, 50))
    assert iou(m, np.pad(np.ones((30, 20), bool), ((10, 10), (10, 30)))) > 0.95


def hair_scene(rng):
    """White foreground on black with a soft, fuzzy edge: the true alpha, the picture, and a hard mask."""
    h, w = 80, 100
    ys, xs = np.mgrid[0:h, 0:w]
    r = np.hypot(xs - 50, ys - 40)
    alpha = np.clip((30 - r) / 6 + 0.5 + 0.35 * np.sin(np.arctan2(ys - 40, xs - 50) * 9), 0, 1)
    fg = np.stack([0.9 - 0.2 * xs / w, 0.7 + 0 * xs, 0.3 + 0.4 * ys / h], -1)
    bg = np.array([0.1, 0.25, 0.6])
    img = np.zeros((h, w, 4))
    img[..., :3] = alpha[..., None] * fg + (1 - alpha[..., None]) * bg
    img[..., 3] = 1
    return as_depth(img, "f32"), alpha.astype(np.float32), (alpha >= 0.5).astype(np.float32)


def test_refine_edge_recovers_a_soft_edge_the_hard_mask_lost():
    rng = np.random.default_rng(11)
    img, alpha, hard = hair_scene(rng)
    out = F.refine_edge(img, hard, 6, 1e-4)
    assert out.dtype == np.float32 and out.shape == hard.shape
    e_hard, e_out = np.abs(hard - alpha).mean(), np.abs(out - alpha).mean()
    assert e_out < e_hard * 0.5, (e_out, e_hard)
    # far from the edge the mask stays what it was
    far = np.hypot(*np.mgrid[0:80, 0:100] - np.array([40, 50])[:, None, None]) < 15
    assert np.array_equal(out[far], hard[far])
    outside = np.hypot(*np.mgrid[0:80, 0:100] - np.array([40, 50])[:, None, None]) > 45
    assert not out[outside].any()
    assert ((out >= 0) & (out <= 1)).all()


# ---------------------------------------------------------------------------------------------------------------
# Wrong input


def test_wrong_masks_and_pictures_are_refused():
    m = np.zeros((5, 6), np.float32)
    px = np.zeros((5, 6, 4), np.uint8)
    with pytest.raises(TypeError):
        F.grow(m.astype(np.float64), 1)
    with pytest.raises(TypeError):
        F.grow(m.astype(np.uint8), 1)
    with pytest.raises(ValueError):
        F.grow(np.zeros((0, 3), np.float32), 1)
    with pytest.raises(ValueError):
        F.grow(np.asfortranarray(np.zeros((5, 6), np.float32)), 1)
    with pytest.raises(ValueError):
        F.grow(np.zeros((5, 12), np.float32)[:, ::2], 1)
    with pytest.raises(TypeError):
        F.grow(np.zeros((5, 6, 1), np.float32), 1)
    with pytest.raises(ValueError):
        F.quick_select(px, np.zeros((4, 6), np.float32))
    with pytest.raises(ValueError):
        F.refine_edge(px, np.zeros((5, 5), np.float32), 3)
    with pytest.raises(TypeError):
        F.flood(np.zeros((5, 6, 4), np.float64), 1, 1)
    with pytest.raises(ValueError):
        F.flood(px, 6, 0)
    with pytest.raises(ValueError):
        F.flood(px, 0, -1)


@pytest.mark.parametrize(
    "call",
    [
        lambda m, px: F.grow(m, -1),
        lambda m, px: F.grow(m, float("nan")),
        lambda m, px: F.shrink(m, float("inf")),
        lambda m, px: F.feather(m, -3),
        lambda m, px: F.feather(m, 5000),
        lambda m, px: F.border(m, float("nan")),
        lambda m, px: F.smooth(m, -1),
        lambda m, px: F.outline(m, 0.0),
        lambda m, px: F.outline(m, 1.5),
        lambda m, px: F.outline(m, 0.5, "int8"),
        lambda m, px: F.flood(px, 1, 1, 300),
        lambda m, px: F.flood(px, 1, 1, float("nan")),
        lambda m, px: F.colour_range(px, [], 10),
        lambda m, px: F.colour_range(px, [(1, 2)], 10),
        lambda m, px: F.colour_range(px, [(1, 2, 300)], 10),
        lambda m, px: F.colour_range(px, [(1, 2, 3)], -1),
        lambda m, px: F.polygon([(0, 0), (1, float("nan")), (2, 2)], 4, 4),
        lambda m, px: F.polygon([(0, 0), (1, 1e12), (2, 2)], 4, 4),
        lambda m, px: F.polygon([(0, 0), (1, 1), (2, 2)], 0, 4),
        lambda m, px: F.polygon([(0, 0), (1, 1), (2, 2)], 10**6, 10**6),
        lambda m, px: F.polygon([(0, 0), (1, 1), (2, 2)], 4, 4, rule="both"),
        lambda m, px: F.polygon([(0, 0, 0), (1, 1, 1)], 4, 4),
        lambda m, px: F.ellipse(1, 1, -2, 3, 4, 4),
        lambda m, px: F.ellipse(float("nan"), 1, 2, 3, 4, 4),
        lambda m, px: F.rectangle(1, 1, 2, 3, 4, 4, float("inf"), 0),
        lambda m, px: F.quick_select(px, m, edge=-1),
        lambda m, px: F.refine_edge(px, m, 0),
        lambda m, px: F.refine_edge(px, m, 3, 0),
    ],
)
def test_wrong_numbers_are_refused_with_a_plain_message(call):
    m = np.zeros((5, 6), np.float32)
    px = np.zeros((5, 6, 4), np.uint8)
    with pytest.raises((ValueError, TypeError)) as e:
        call(m, px)
    assert len(str(e.value)) < 120


def test_masks_in_come_back_clipped_and_unchanged():
    m = np.array([[np.nan, -3, 0.5, 7, np.inf, 1]], np.float32)
    keep = m.copy()
    out = F.feather(m, 0)
    assert out[0].tolist() == [0.0, 0.0, 0.5, 1.0, 0.0, 1.0] or np.isfinite(out).all()
    assert np.array_equal(m, keep, equal_nan=True)
    g = F.grow(m, 1)
    assert np.isfinite(g).all() and g.min() >= 0 and g.max() <= 1


def box_mean_edge(a, r):
    """Mean over a (2r+1) square window, the picture's edge pixels repeated beyond it (integer r)."""
    for axis in (0, 1):
        pad = [(0, 0)] * a.ndim
        pad[axis] = (r, r)
        e = np.pad(a, pad, mode="edge")
        a = sum(np.take(e, np.arange(k, k + a.shape[axis]), axis=axis) for k in range(2 * r + 1)) / (2 * r + 1)
    return a


@pytest.mark.parametrize("eps", [1e-2, 0.3])
def test_refine_edge_is_the_colour_guided_filter_worked_out_apart_inside_the_band(eps):
    rng = np.random.default_rng(77)
    h, w, r = 22, 26, 3
    img = rng.random((h, w, 4)).astype(np.float32)
    img[..., 3] = 1
    ys, xs = np.mgrid[0:h, 0:w]
    mask = (((xs - 12) ** 2 + (ys - 10) ** 2) < 36).astype(np.float32)
    mask[17:21, 2:8] = 0.7  # a soft patch still counts as selected
    mask[:, 22:] = rng.random((h, 4)) * 0.4  # and a noisy margin that does not
    out = F.refine_edge(img, mask, r, eps)
    guide = img[..., :3].astype(np.float64)
    p = mask.astype(np.float64)
    mi = np.stack([box_mean_edge(guide[..., k], r) for k in range(3)], -1)
    mp = box_mean_edge(p, r)
    cov = np.stack([box_mean_edge(guide[..., k] * p, r) - mi[..., k] * mp for k in range(3)], -1)
    var = np.zeros((h, w, 3, 3))
    for j in range(3):
        for k in range(3):
            var[..., j, k] = box_mean_edge(guide[..., j] * guide[..., k], r) - mi[..., j] * mi[..., k]
    a = np.linalg.solve(var + eps * np.eye(3), cov[..., None])[..., 0]
    b = mp - (a * mi).sum(-1)
    q = np.clip((np.stack([box_mean_edge(a[..., k], r) for k in range(3)], -1) * guide).sum(-1) + box_mean_edge(b, r), 0, 1)
    sel = mask >= 0.5
    near = np.zeros((h, w))
    for y in range(h):
        for x in range(w):
            other = ~sel if sel[y, x] else sel
            oy, ox = np.nonzero(other)
            near[y, x] = np.sqrt(((oy - y) ** 2 + (ox - x) ** 2).min()) if len(oy) else 1e9
    want = np.where(near <= r + 1, q, mask)
    assert (near <= r + 1).any() and (near > r + 1).any()
    assert np.abs(out - want).max() < 2e-3


def test_a_big_ellipse_is_still_round():
    cy, rx, ry = 7.7 + 250.1, 350.2, 250.1
    m = F.ellipse(10.3, 7.7, 700.4, 500.2, 720, 520)
    assert abs(m.sum() - math.pi * rx * ry) < 1.0
    # the length of each row's selected stretch: the chord, averaged over the row's height
    sub = 64
    t = (np.arange(520 * sub) + 0.5) / sub
    chord = 2 * rx * np.sqrt(np.clip(1 - ((t - cy) / ry) ** 2, 0, None))
    want = chord.reshape(520, sub).mean(1)
    rows = slice(12, 508)
    assert np.abs(m.sum(1)[rows] - want[rows]).max() < 0.15
