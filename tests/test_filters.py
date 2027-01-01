"""Picture filters against slow direct NumPy versions written here from their definitions, at all three depths."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from pixport import _accel

if not _accel.has("filter_gaussian"):
    pytest.skip("needs pixport-native", allow_module_level=True)

from pixport import filters as F

DEPTHS = {"u8": (np.uint8, 255.0), "u16": (np.uint16, 65535.0), "f32": (np.float32, 1.0)}
ALL = list(DEPTHS)


def pic(rng, h, w, depth, clear=0.2):
    """A random picture with clear, opaque and part clear pixels; clear ones keep a random colour."""
    f = rng.random((h, w, 4))
    a = rng.random((h, w))
    a = np.where(a < clear, 0.0, np.where(a < clear + 0.3, 1.0, 0.05 + 0.95 * rng.random((h, w))))
    f[..., 3] = a
    return back(f, depth)


def back(f, depth):
    dt, top = DEPTHS[depth]
    if depth == "f32":
        return f.astype(np.float32)
    return np.clip(np.floor(f * top + 0.5), 0, top).astype(dt)


def same_visible(a, b):
    """Equal in every channel where the alpha is not 0 (a clear pixel's colour is not kept), to 1e-5 of the range."""
    assert a.dtype == b.dtype and a.shape == b.shape
    top = 1.0 if a.dtype == np.float32 else float(np.iinfo(a.dtype).max)
    assert np.abs(a[..., 3].astype(np.float64) - b[..., 3]).max() <= 1e-5 * top
    v = (a[..., 3] > 1e-3 * top) & (b[..., 3] > 1e-3 * top)
    assert np.abs(a[v].astype(np.float64) - b[v].astype(np.float64)).max() <= 1e-5 * top


def f64(x, depth):
    return x.astype(np.float64) / DEPTHS[depth][1]


def check(out, ref, depth, extra=0.0, what=""):
    """out (any depth) equals ref (floats 0 to 1) to a level (or 1e-4 of float)."""
    dt, top = DEPTHS[depth]
    assert out.dtype == dt and out.shape == ref.shape, what
    tol = (1.01 / top if depth != "f32" else 1e-4) + extra
    got = f64(out, depth)
    if depth != "f32":
        ref = np.clip(ref, 0, 1)
    err = np.abs(got - ref).max()
    assert err <= tol, f"{what}: error {err} over {tol}"


# ---------------------------------------------------------------------------------------------------------------
# References


def premul(f):
    o = f.copy()
    o[..., :3] *= f[..., 3:]
    return o


def unpremul(p):
    a = p[..., 3:]
    o = p.copy()
    o[..., :3] = np.where(a > 1e-6, p[..., :3] / np.maximum(a, 1e-30), 0.0)
    return o


def edge(a, r):
    return np.pad(a, ((r, r), (r, r), (0, 0)), mode="edge")


def conv(p, kernel, axis):
    r = len(kernel) // 2
    q = np.pad(p, [(r, r) if i == axis else (0, 0) for i in range(3)], mode="edge")
    out = np.zeros_like(p)
    n = p.shape[axis]
    for j, k in enumerate(kernel):
        out += k * (q[j : j + n] if axis == 0 else q[:, j : j + n])
    return out


def gauss_kernel(s):
    r = max(1, math.ceil(4.5 * s))
    k = np.exp(-(np.arange(-r, r + 1) ** 2) / (2 * s * s))
    return k / k.sum()


def ref_gauss(f, s):
    p = premul(f)
    p = conv(conv(p, gauss_kernel(s), 0), gauss_kernel(s), 1)
    return unpremul(p)


def ref_box(f, radius):
    r = math.floor(radius)
    fr = radius - r
    k = np.zeros(2 * r + 3)
    k[1:-1] = 1.0
    k[0] = k[-1] = fr
    k /= 2 * radius + 1
    p = premul(f)
    return unpremul(conv(conv(p, k, 0), k, 1))


def bilinear(p, xs, ys):
    h, w = p.shape[:2]
    xs, ys = np.clip(xs, 0, w - 1), np.clip(ys, 0, h - 1)
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (xs - x0)[..., None], (ys - y0)[..., None]
    top = p[y0, x0] * (1 - fx) + p[y0, x1] * fx
    bot = p[y1, x0] * (1 - fx) + p[y1, x1] * fx
    return top * (1 - fy) + bot * fy


def grid(h, w):
    ys, xs = np.mgrid[0:h, 0:w]
    return xs.astype(np.float64), ys.astype(np.float64)


def ref_motion(f, angle, length):
    h, w = f.shape[:2]
    p = premul(f)
    n = max(math.ceil(length) + 1, 2)
    xs, ys = grid(h, w)
    a = math.radians(angle)
    dx, dy = math.cos(a) * length, -math.sin(a) * length
    out = np.zeros_like(p)
    for i in range(n):
        t = i / (n - 1) - 0.5
        out += bilinear(p, xs + t * dx, ys + t * dy)
    return unpremul(out / n)


def ref_radial(f, zoom, c, amount, origin=(0, 0)):
    h, w = f.shape[:2]
    p = premul(f)
    cx, cy = c[0] - origin[0], c[1] - origin[1]
    amt = amount if zoom else math.radians(amount)
    out = np.zeros_like(p)
    for y in range(h):
        for x in range(w):
            dx, dy = x - cx, y - cy
            n = min(max(math.ceil(np.float32(amt) * np.float32(math.hypot(dx, dy))) + 1, 2), 48)
            u = np.arange(n) / (n - 1) - 0.5
            if zoom:
                sx, sy = cx + dx * (1 + amt * u), cy + dy * (1 + amt * u)
            else:
                sx, sy = cx + dx * np.cos(amt * u) - dy * np.sin(amt * u), cy + dx * np.sin(amt * u) + dy * np.cos(amt * u)
            out[y, x] = bilinear(p, sx[None], sy[None])[0].mean(0)
    return unpremul(out)


def ref_median_bins(f, r, levels):
    p = premul(f)
    top = levels - 1
    q = np.floor(np.clip(p, 0, 1) * top + 0.5)
    qp = edge(q, r)
    h, w = f.shape[:2]
    stack = np.stack([qp[j : j + h, i : i + w] for j in range(2 * r + 1) for i in range(2 * r + 1)])
    m = np.sort(stack, axis=0)[(2 * r + 1) ** 2 // 2] / top
    a = m[..., 3:]
    o = m.copy()
    o[..., :3] = np.where(a > 1e-6, np.minimum(m[..., :3] / np.maximum(a, 1e-30), 1.0), 0.0)
    return o


def ref_surface(f, radius, thr):
    p = premul(f)
    k = np.ones(2 * radius + 1) / (2 * radius + 1)

    def bx(a):
        return conv(conv(a, k, 0), k, 1)

    m1, m2 = bx(p), bx(p * p)
    eps = max((thr / 255) ** 2, 1e-8)
    var = np.maximum(m2 - m1 * m1, 0)
    a = var / (var + eps)
    b = (1 - a) * m1
    return unpremul(bx(a) * p + bx(b))


def cmr(t):
    return [-0.5 * t**3 + t**2 - 0.5 * t, 1.5 * t**3 - 2.5 * t**2 + 1, -1.5 * t**3 + 2 * t**2 + 0.5 * t, 0.5 * t**3 - 0.5 * t**2]


def cubic(p, xs, ys):
    h, w = p.shape[:2]
    xf, yf = np.floor(xs), np.floor(ys)
    wx, wy = cmr(xs - xf), cmr(ys - yf)
    out = 0
    for j in range(4):
        for i in range(4):
            xx = np.clip(xf.astype(int) + i - 1, 0, w - 1)
            yy = np.clip(yf.astype(int) + j - 1, 0, h - 1)
            out = out + (wx[i] * wy[j])[..., None] * p[yy, xx]
    return out


def ref_nlm(f, strength, colour, detail, S=4, PR=1):
    h, w = f.shape[:2]
    sigma = strength / 255
    p = premul(f)
    t = np.stack([(p[..., 0] + p[..., 1] + p[..., 2]) / 3, (p[..., 0] - p[..., 2]) / 2, (p[..., 0] - 2 * p[..., 1] + p[..., 2]) / 4, p[..., 3]], -1)
    d0 = 2.42 * sigma**2
    hl2 = sigma**2 * (1.5 - detail)
    hc2 = hl2 * (1 + 8 * colour)
    pad = S + PR
    tp = edge(t, pad)
    acc, sw, wm = np.zeros((h, w, 4)), np.zeros((h, w, 2)), np.zeros((h, w, 2))
    for dy in range(-S, S + 1):
        for dx in range(-S, S + 1):
            if dx == 0 and dy == 0:
                continue
            a = tp[pad - PR : pad + h + PR, pad - PR : pad + w + PR]
            b = tp[pad - PR + dy : pad + h + PR + dy, pad - PR + dx : pad + w + PR + dx]
            d = ((a - b) ** 2).sum(-1)
            dp = sum(d[j : j + h, i : i + w] for j in range(2 * PR + 1) for i in range(2 * PR + 1)) / (2 * PR + 1) ** 2
            e = np.maximum(dp - d0, 0)
            wl, wc = np.exp(-e / hl2), np.exp(-e / hc2)
            nb = tp[pad + dy : pad + dy + h, pad + dx : pad + dx + w]
            acc[..., 0] += wl * nb[..., 0]
            acc[..., 1] += wc * nb[..., 1]
            acc[..., 2] += wc * nb[..., 2]
            acc[..., 3] += wl * nb[..., 3]
            sw[..., 0] += wl
            sw[..., 1] += wc
            wm[..., 0] = np.maximum(wm[..., 0], wl)
            wm[..., 1] = np.maximum(wm[..., 1], wc)
    c = tp[pad : pad + h, pad : pad + w]
    wl, wc = np.where(wm[..., 0] > 0, wm[..., 0], 1), np.where(wm[..., 1] > 0, wm[..., 1], 1)
    y = (acc[..., 0] + wl * c[..., 0]) / (sw[..., 0] + wl)
    u = (acc[..., 1] + wc * c[..., 1]) / (sw[..., 1] + wc)
    v = (acc[..., 2] + wc * c[..., 2]) / (sw[..., 1] + wc)
    al = np.clip((acc[..., 3] + wl * c[..., 3]) / (sw[..., 0] + wl), 0, 1)
    out = np.stack([y + 2 * v / 3 + u, y - 4 * v / 3, y + 2 * v / 3 - u, al], -1)
    return unpremul(out)


def weights(n_src, n_dst, how):
    """For each new pixel the weights over the source pixels; sources past either end repeat the border pixel."""
    scale = n_src / n_dst
    out = np.zeros((n_dst, n_src))
    for i in range(n_dst):
        if how == "nearest":
            out[i, min(max(math.floor((i + 0.5) * scale), 0), n_src - 1)] = 1
        elif how == "area":
            a, b = i * scale, (i + 1) * scale
            k = np.arange(n_src)
            out[i] = np.maximum(np.minimum(k + 1, b) - np.maximum(k, a), 0)
            out[i] /= out[i].sum()
        else:
            fs = max(scale, 1.0)
            k = np.arange(-40, n_src + 40)
            x = np.abs((k - ((i + 0.5) * scale - 0.5)) / fs)
            if how == "lanczos":
                with np.errstate(all="ignore"):
                    v = np.where(x < 3, np.where(x < 1e-9, 1.0, 3 * np.sin(np.pi * x) * np.sin(np.pi * x / 3) / (np.pi * x) ** 2), 0.0)
            elif how == "bicubic":
                v = np.where(x < 1, 1.5 * x**3 - 2.5 * x**2 + 1, np.where(x < 2, -0.5 * x**3 + 2.5 * x**2 - 4 * x + 2, 0.0))
            else:
                v = np.maximum(1 - x, 0)
            v = v / v.sum()
            np.add.at(out[i], np.clip(k, 0, n_src - 1), v)
    return out


def ref_resample(f, w2, h2, how):
    h, w = f.shape[:2]
    p = premul(f)
    wy, wx = weights(h, h2, how), weights(w, w2, how)
    out = np.einsum("ij,jkc->ikc", wy, p)
    out = np.einsum("kj,ijc->ikc", wx, out)
    out = unpremul(out)
    out[..., 3] = np.clip(out[..., 3], 0, 1)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Blurs


@pytest.mark.parametrize("depth", ALL)
@pytest.mark.parametrize("sigma", [0.1, 0.6, 1.0, 2.5, 4.0])
def test_gaussian_is_the_sampled_gaussian(depth, sigma):
    rng = np.random.default_rng(1)
    x = pic(rng, 23, 31, depth)
    check(F.gaussian(x, sigma), ref_gauss(f64(x, depth), sigma), depth, what=f"gaussian {sigma}")


@pytest.mark.parametrize("depth", ALL)
@pytest.mark.parametrize(("h", "w"), [(3, 255), (3, 257), (3, 513), (511, 3), (512, 5), (513, 3), (1030, 9), (530, 270), (1, 1), (2, 700)])
def test_a_small_gaussian_has_no_seams_where_its_pieces_meet(depth, h, w):
    """Small blurs are made in pieces of 256 x 512 pixels, and the weights can reach past a small picture's borders."""
    x = pic(np.random.default_rng(h + w), h, w, depth)
    for sigma in (0.8, 4.0):
        check(F.gaussian(x, sigma), ref_gauss(f64(x, depth), sigma), depth, what=f"gaussian {sigma} of {w} x {h}")



@pytest.mark.parametrize("sigma", [5.0, 12.0, 40.0, 150.0])
def test_a_large_gaussian_is_within_half_a_level_of_the_true_one(sigma):
    rng = np.random.default_rng(2)
    h, w = 120, 150
    f = rng.random((h, w, 4))
    f[..., 3] = 1
    # noise, a hard edge near each border and a gradient: the worst kinds of picture for a shrink and grow
    f[:, 3:9, :3] = 0
    f[-10:-4, :, :3] = 1
    f[40:60, 50:70, :3] = rng.random((20, 20, 3)) > 0.5
    x = f.astype(np.float32)
    out = F.gaussian(x, sigma)
    ref = ref_gauss(x.astype(np.float64), sigma)
    assert np.abs(out - ref).max() < 0.5 / 255, np.abs(out - ref).max()


def test_a_huge_sigma_on_a_small_picture_is_the_mean_colour_with_the_edges_leaning():
    x = np.zeros((9, 7, 4), np.float32)
    x[..., 3] = 1
    x[:, :, 0] = 0.25
    out = F.gaussian(x, 1000)
    assert np.allclose(out[..., 0], 0.25, atol=1e-4) and np.allclose(out[..., 3], 1, atol=1e-4)


@pytest.mark.parametrize("depth", ALL)
@pytest.mark.parametrize("radius", [0.0, 1.0, 2.5, 7.0])
def test_box_is_the_box_with_fractional_ends(depth, radius):
    rng = np.random.default_rng(3)
    x = pic(rng, 22, 27, depth)
    check(F.box(x, radius), ref_box(f64(x, depth), radius), depth, what=f"box {radius}")


@pytest.mark.parametrize("depth", ALL)
def test_motion_blur_is_the_average_along_the_line(depth):
    rng = np.random.default_rng(4)
    x = pic(rng, 24, 29, depth)
    for angle, length in [(0, 8), (30, 11.5), (90, 5), (-135, 14)]:
        check(F.motion(x, angle, length), ref_motion(f64(x, depth), angle, length), depth, extra=2e-5, what=f"motion {angle} {length}")
    assert np.array_equal(F.motion(x, 10, 0), x)


@pytest.mark.parametrize("depth", ALL)
@pytest.mark.parametrize("zoom", [True, False])
def test_radial_blurs_average_along_the_rays_and_arcs(depth, zoom):
    rng = np.random.default_rng(5)
    x = pic(rng, 17, 21, depth)
    amount = 0.3 if zoom else 25.0
    name = F.radial_zoom if zoom else F.radial_spin
    check(name(x, (8.5, 6.0), amount), ref_radial(f64(x, depth), zoom, (8.5, 6.0), amount), depth, extra=2e-5, what="radial")
    # a part of the picture, told where it is, gets what the whole gets there
    # (a part told where it is gets what the whole gets there: see the part tests below)


def test_a_blur_of_nothing_changes_nothing():
    x = pic(np.random.default_rng(6), 12, 14, "u8")
    assert np.array_equal(F.radial_zoom(x, (3, 3), 0), x) and np.array_equal(F.radial_spin(x, (3, 3), 0), x)


@pytest.mark.parametrize("depth", ALL)
def test_unsharp_and_high_pass(depth):
    rng = np.random.default_rng(7)
    x = pic(rng, 21, 26, depth)
    f = f64(x, depth)
    # the blur of the straight colours, the colours of clear places kept as they were
    p = premul(f)
    b = conv(conv(p, gauss_kernel(1.7), 0), gauss_kernel(1.7), 1)
    bs = unpremul(b)
    bs[..., :3] = np.where(b[..., 3:] > 1e-6, bs[..., :3], f[..., :3])
    d = f[..., :3] - bs[..., :3]
    thr = 7.3 / 255
    ref = f.copy()
    ref[..., :3] = f[..., :3] + 1.8 * np.where(np.abs(d) >= thr, d, 0.0)
    check(F.unsharp(x, 1.7, 1.8, 7.3), ref, depth, extra=3e-5, what="unsharp")
    hp = f.copy()
    hp[..., :3] = d + 0.5
    check(F.high_pass(x, 1.7), hp, depth, extra=3e-5, what="high pass")


# ---------------------------------------------------------------------------------------------------------------
# Median, dust, surface


@pytest.mark.parametrize("depth", ALL)
@pytest.mark.parametrize("radius", [1, 2, 4])
def test_median_is_the_median_of_the_square(depth, radius):
    rng = np.random.default_rng(8)
    x = pic(rng, 19, 23, depth)
    levels = 256 if depth == "u8" else 4096
    ref = ref_median_bins(f64(x, depth), radius, levels)
    got = f64(F.median(x, radius), depth)
    tol = 1.01 / DEPTHS[depth][1] if depth != "f32" else 1e-4
    assert np.abs(got - np.clip(ref, 0, 1)).max() <= tol


def test_median_of_a_picture_that_is_all_one_colour_and_of_a_speck():
    x = np.full((15, 18, 4), 200, np.uint8)
    x[7, 9] = (0, 0, 0, 255)
    assert np.array_equal(F.median(x, 1), np.full_like(x, 200))
    # big radius at a corner (the border repeated)
    assert np.array_equal(F.median(x, 100), np.full_like(x, 200))


@pytest.mark.parametrize("depth", ALL)
def test_dust_and_scratches_changes_only_what_differs_enough(depth):
    rng = np.random.default_rng(9)
    x = pic(rng, 20, 24, depth)
    f = f64(x, depth)
    med = ref_median_bins(f, 2, 256 if depth == "u8" else 4096)
    thr = 30.5
    far = (np.abs(f - med) >= thr / 255).any(-1)
    ref = np.where(far[..., None], med, f)
    got = f64(F.dust_and_scratches(x, 2, thr), depth)
    tol = 1.01 / DEPTHS[depth][1] if depth != "f32" else 1e-4
    # pixels whose difference sits within a level of the threshold may go either way
    near = (np.abs(np.abs(f - med).max(-1) - thr / 255) < 1.5 / 255)
    assert np.abs(got - np.clip(ref, 0, 1))[~near].max() <= tol
    assert 0 < far.sum() < far.size


@pytest.mark.parametrize("depth", ALL)
def test_surface_is_the_guided_filter(depth):
    rng = np.random.default_rng(10)
    x = pic(rng, 24, 28, depth)
    check(F.surface(x, 3, 25), ref_surface(f64(x, depth), 3, 25), depth, extra=2e-4, what="surface")


def test_surface_keeps_a_strong_edge_and_flattens_weak_noise():
    rng = np.random.default_rng(11)
    f = np.ones((40, 60, 4), np.float32)
    f[:, 30:, :3] = 0.9
    f[:, :30, :3] = 0.1
    f[..., :3] += rng.normal(0, 0.01, f[..., :3].shape).astype(np.float32)
    out = F.surface(f, 4, 20)
    assert abs(out[20, 28, 0] - 0.1) < 0.03 and abs(out[20, 32, 0] - 0.9) < 0.03
    assert out[5:35, 5:20, 0].std() < f[5:35, 5:20, 0].std() / 2


# ---------------------------------------------------------------------------------------------------------------
# Noise


def test_noise_has_the_standard_deviation_asked_for():
    x = np.full((300, 300, 4), 0.5, np.float32)
    for dist in ("gaussian", "uniform"):
        out = F.noise(x, 20, dist, False, seed=5)
        n = out[..., :3] - 0.5
        assert abs(n.mean()) < 0.002 and abs(n.std() - 20 / 255) < 0.003, (dist, n.std())
        assert np.array_equal(out[..., 3], x[..., 3])
        assert abs(np.corrcoef(n[..., 0].ravel(), n[..., 1].ravel())[0, 1]) < 0.02
    u = F.noise(x, 20, "uniform", False, seed=5)[..., :3] - 0.5
    assert np.abs(u).max() <= 20 / 255 * math.sqrt(3) + 1e-6
    # the heavy tail of a Gaussian is there, a uniform's bound is not exceeded
    g = F.noise(x, 20, "gaussian", False, seed=5)[..., :3] - 0.5
    assert np.abs(g).max() > 3 * 20 / 255


def test_noise_monochrome_is_one_value_in_all_three_colours():
    x = np.full((50, 60, 4), 0.5, np.float32)
    n = F.noise(x, 30, "gaussian", True, seed=1)[..., :3]
    assert np.array_equal(n[..., 0], n[..., 1]) and np.array_equal(n[..., 1], n[..., 2]) and n.std() > 0.05


def test_the_same_seed_gives_the_same_noise_and_another_gives_another():
    x = np.full((40, 40, 4), 0.5, np.float32)
    a = F.noise(x, 10, "gaussian", False, 7)
    assert np.array_equal(a, F.noise(x, 10, "gaussian", False, 7))
    assert not np.array_equal(a, F.noise(x, 10, "gaussian", False, 8))
    # a part told where it is gets the same noise as the whole there
    part = F.noise(np.ascontiguousarray(x[10:30, 5:25]), 10, "gaussian", False, 7, origin=(5, 10))
    assert np.array_equal(part, a[10:30, 5:25])


def run_child(code, env_extra=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    env.pop("PIXPORT_PURE", None)
    env.update(env_extra or {})
    r = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, timeout=300, check=False)
    assert r.returncode == 0, r.stderr.decode()[-2000:]
    return r.stdout


def test_noise_is_the_same_on_any_number_of_threads():
    code = """
        import numpy as np, sys
        from pixport import filters as F
        x = np.full((120, 130, 4), 0.5, np.float32)
        sys.stdout.buffer.write(F.noise(x, 12, "gaussian", False, 99).tobytes())
    """
    one = run_child(code, {"PIXPORT_FILTER_THREADS": "1"})
    three = run_child(code, {"PIXPORT_FILTER_THREADS": "3"})
    assert len(one) == 120 * 130 * 16 and one == three


# ---------------------------------------------------------------------------------------------------------------
# Noise reduction


@pytest.mark.parametrize("depth", ALL)
def test_reduce_noise_is_non_local_means(depth):
    rng = np.random.default_rng(12)
    x = pic(rng, 16, 19, depth)
    got = f64(F.reduce_noise(x, 25, 0.4, 0.3), depth)
    ref = ref_nlm(f64(x, depth), 25, 0.4, 0.3)
    ref[..., :3] = np.clip(ref[..., :3], 0, 1) if depth != "f32" else ref[..., :3]
    # in the colours multiplied by the alpha (a tiny alpha makes a colour out of rounding)
    err = np.abs(premul(got) - premul(ref)).max()
    assert err <= 1.5e-3 + (1.01 / DEPTHS[depth][1] if depth != "f32" else 0), err


def test_reduce_noise_takes_noise_away_and_keeps_an_edge():
    rng = np.random.default_rng(13)
    h, w = 64, 64
    clean = np.ones((h, w, 4), np.float64)
    clean[..., :3] = 0.3 + 0.4 * (np.arange(w)[None, :, None] > 32) + 0.1 * np.sin(np.arange(h) / 9)[:, None, None]
    noisy = clean.copy()
    noisy[..., :3] += rng.normal(0, 12 / 255, (h, w, 3))
    x = noisy.astype(np.float32)
    out = F.reduce_noise(x, 12, 0.6, 0.3)

    def psnr(a):
        return 10 * np.log10(1 / ((a[..., :3] - clean[..., :3]) ** 2).mean())

    assert psnr(out) > psnr(x) + 4, (psnr(out), psnr(x))
    assert abs(out[32, 31, 0] - clean[32, 31, 0]) < 0.08 and abs(out[32, 34, 0] - clean[32, 34, 0]) < 0.08
    assert F.reduce_noise(x, 0, 0.5, 0.5) is not x and np.array_equal(F.reduce_noise(x, 0, 0.5, 0.5), x)


# ---------------------------------------------------------------------------------------------------------------
# Looks and moves


@pytest.mark.parametrize("depth", ALL)
@pytest.mark.parametrize("origin", [(0, 0), (3, 5), (-3, -5), (-20, 4)])
def test_mosaic_averages_cells_of_the_whole_pictures_grid(depth, origin):
    rng = np.random.default_rng(14)
    x = pic(rng, 17, 22, depth)
    f = premul(f64(x, depth))
    cell = 6
    ref = np.zeros_like(f)
    for y in range(17):
        for xx in range(22):
            ky, kx = (y + origin[1]) // cell, (xx + origin[0]) // cell
            ys = [v for v in range(17) if (v + origin[1]) // cell == ky]
            xs = [v for v in range(22) if (v + origin[0]) // cell == kx]
            ref[y, xx] = f[np.ix_(ys, xs)].mean((0, 1))
    check(F.mosaic(x, cell, origin), unpremul(ref), depth, extra=2e-5, what="mosaic")
    same_visible(F.mosaic(x, 1), x)


@pytest.mark.parametrize("depth", ALL)
def test_emboss_is_a_grey_relief_of_the_luma(depth):
    rng = np.random.default_rng(15)
    x = pic(rng, 18, 20, depth)
    p = premul(f64(x, depth))
    luma = 0.299 * p[..., 0] + 0.587 * p[..., 1] + 0.114 * p[..., 2]
    xs, ys = grid(18, 20)
    a = math.radians(40)
    hx, hy = 2.5 * math.cos(a), -2.5 * math.sin(a)
    one = luma[..., None]
    v = 0.5 + 1.5 * 0.5 * (bilinear(one, xs + hx, ys + hy)[..., 0] - bilinear(one, xs - hx, ys - hy)[..., 0])
    ref = np.stack([v, v, v, f64(x, depth)[..., 3]], -1)
    check(F.emboss(x, 40, 2.5, 150), ref, depth, extra=2e-5, what="emboss")


@pytest.mark.parametrize("depth", ALL)
def test_find_edges_is_the_sobel_gradient(depth):
    rng = np.random.default_rng(16)
    x = pic(rng, 14, 17, depth)
    f = f64(x, depth)
    p = edge(premul(f), 1)
    h, w = 14, 17

    def s(j, i):
        return p[j : j + h, i : i + w, :3]

    gx = (s(0, 2) + 2 * s(1, 2) + s(2, 2)) - (s(0, 0) + 2 * s(1, 0) + s(2, 0))
    gy = (s(2, 0) + 2 * s(2, 1) + s(2, 2)) - (s(0, 0) + 2 * s(0, 1) + s(0, 2))
    ref = f.copy()
    ref[..., :3] = 1 - 0.5 * np.sqrt(gx**2 + gy**2)
    check(F.find_edges(x), ref, depth, extra=2e-5, what="edges")
    flat = np.full((6, 6, 4), 0.4, np.float32)
    assert np.allclose(F.find_edges(flat)[..., :3], 1.0)


@pytest.mark.parametrize("depth", ALL)
def test_offset_wraps_or_repeats_the_border(depth):
    x = pic(np.random.default_rng(17), 11, 13, depth)
    assert np.array_equal(F.offset(x, 4, -3), np.roll(x, (-3, 4), (0, 1)))
    assert np.array_equal(F.offset(x, -30, 25), np.roll(x, (25, -30), (0, 1)))
    ys = np.clip(np.arange(11) - 3, 0, 10)
    xs = np.clip(np.arange(13) - 5, 0, 12)
    assert np.array_equal(F.offset(x, 5, 3, wrap=False), x[np.ix_(ys, xs)])
    assert np.array_equal(F.offset(x, 0, 0), x)


# ---------------------------------------------------------------------------------------------------------------
# Lens corrections


@pytest.mark.parametrize("depth", ALL)
def test_vignette_follows_its_formula(depth):
    rng = np.random.default_rng(18)
    x = pic(rng, 20, 30, depth)
    f = f64(x, depth)
    ys, xs = np.mgrid[0:20, 0:30]
    r = np.hypot(xs - 14.5, ys - 9.5) / (math.hypot(30, 20) / 2)
    t = np.clip((r - 0.4) / 0.6, 0, 1)
    for amount in (-0.7, 0.5):
        g = 1 + amount * t * t * (3 - 2 * t)
        ref = f.copy()
        ref[..., :3] *= g[..., None]
        check(F.vignette(x, amount, 0.4), ref, depth, extra=2e-5, what="vignette")
    # a part told where it is
    whole = F.vignette(x, -0.7, 0.4)
    part = F.vignette(np.ascontiguousarray(x[5:15, 8:25]), -0.7, 0.4, size=(30, 20), origin=(8, 5))
    assert np.array_equal(part, whole[5:15, 8:25])
    flat = np.ones((9, 9, 4), np.float32)
    assert abs(F.vignette(flat, -1, 0.0)[4, 4, 0] - 1) < 1e-6 and F.vignette(flat, -1, 0.0)[0, 0, 0] < 0.05


@pytest.mark.parametrize("depth", ALL)
def test_distort_samples_bicubically_at_the_scaled_distance(depth):
    rng = np.random.default_rng(19)
    x = pic(rng, 21, 26, depth)
    p = premul(f64(x, depth))
    h, w = 21, 26
    xs, ys = grid(h, w)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    half = math.hypot(w, h) / 2
    r2 = ((xs - cx) ** 2 + (ys - cy) ** 2) / half**2
    s = np.maximum(1 + 0.15 * r2 - 0.05 * r2 * r2, 0)
    q = cubic(p, cx + (xs - cx) * s, cy + (ys - cy) * s)
    q[..., 3] = np.clip(q[..., 3], 0, 1)
    check(F.distort(x, 0.15, -0.05), unpremul(q), depth, extra=3e-4, what="distort")
    same_visible(F.distort(x, 0, 0), x)


@pytest.mark.parametrize("depth", ALL)
def test_fringe_moves_red_and_blue_only(depth):
    rng = np.random.default_rng(20)
    x = pic(rng, 21, 26, depth)
    f = f64(x, depth)
    p = premul(f)
    h, w = 21, 26
    xs, ys = grid(h, w)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    ref = f.copy()
    for c, sc in ((0, 1.03), (2, 0.97)):
        q = cubic(p, cx + (xs - cx) * sc, cy + (ys - cy) * sc)
        ref[..., c] = np.where(q[..., 3] > 1e-4, q[..., c] / np.maximum(q[..., 3], 1e-9), f[..., c])
    out = F.fringe(x, 1.03, 0.97)
    assert np.array_equal(out[..., 1], x[..., 1]) and np.array_equal(out[..., 3], x[..., 3])
    check(out, ref, depth, extra=2.5e-3, what="fringe")
    same_visible(F.fringe(x, 1, 1), x)


# ---------------------------------------------------------------------------------------------------------------
# Resizing


@pytest.mark.parametrize("depth", ALL)
@pytest.mark.parametrize("how", ["lanczos", "bicubic", "bilinear", "nearest", "area"])
@pytest.mark.parametrize("size", [(11, 9), (40, 33), (23, 31)])
def test_resample_matches_separable_weights_worked_out_from_the_definitions(depth, how, size):
    x = pic(np.random.default_rng(21), 24, 30, depth)
    out = F.resample(x, size[0], size[1], how)
    assert out.shape == (size[1], size[0], 4)
    ref = ref_resample(f64(x, depth), size[0], size[1], how)
    # compared as colours multiplied by the alpha: a lobe that cancels an alpha to nearly nothing makes a colour out of rounding
    err = np.abs(premul(f64(out, depth)) - premul(np.clip(ref, 0, 1) if depth != "f32" else ref)).max()
    assert err <= (3e-5 if how != "nearest" else 0.0) + (1.01 / DEPTHS[depth][1] if depth != "f32" else 1e-5), (how, size, err)


def test_resample_area_by_two_is_the_two_by_two_average_and_a_shrunk_checkerboard_is_grey():
    rng = np.random.default_rng(22)
    f = rng.random((16, 20, 4)).astype(np.float32)
    f[..., 3] = 1
    out = F.resample(f, 10, 8, "area")
    ref = f.reshape(8, 2, 10, 2, 4).mean((1, 3))
    assert np.abs(out - ref).max() < 1e-6
    cb = np.repeat(((np.indices((64, 64)).sum(0) % 2))[..., None], 4, -1).astype(np.float32)
    cb[..., 3] = 1
    for how in ("lanczos", "bicubic", "bilinear", "area"):
        small = F.resample(cb, 16, 16, how)
        assert np.abs(small[..., 0] - 0.5).max() < 0.1, how


def test_resample_keeps_the_colours_of_clear_pixels_out():
    a = np.zeros((20, 20, 4), np.uint8)
    a[:, :10] = (255, 0, 0, 255)
    b = a.copy()
    b[:, 10:, :3] = (0, 255, 0)  # clear pixels, another colour
    for how in ("lanczos", "bicubic", "bilinear", "area"):
        oa, ob = F.resample(a, 7, 9, how), F.resample(b, 7, 9, how)
        assert np.array_equal(oa, ob), how
        assert (oa[..., 3] > 0).any() and oa[(oa[..., 3] > 20)][:, 0].min() >= 250


def rot90_matrix(w, h):
    """source (x, y) to destination (h - 1 - y, x)"""
    return [[0, -1, h - 1], [1, 0, 0], [0, 0, 1]]


@pytest.mark.parametrize("depth", ALL)
@pytest.mark.parametrize("how", ["lanczos", "bicubic", "bilinear", "nearest"])
def test_transform_identity_shift_and_quarter_turn_are_exact(depth, how):
    x = pic(np.random.default_rng(23), 13, 17, depth)
    same_visible(F.transform(x, np.eye(3), 17, 13, how), x)
    out = F.transform(x, rot90_matrix(17, 13), 13, 17, how)
    same_visible(out, np.ascontiguousarray(np.rot90(x, -1)))
    sh = F.transform(x, [[1, 0, 3], [0, 1, -2], [0, 0, 1]], 17, 13, how)
    same_visible(np.ascontiguousarray(sh[0:11, 3:]), np.ascontiguousarray(x[2:, :14]))
    top = DEPTHS[depth][1]
    assert sh[11:, :, 3].max() <= 1e-6 * top and sh[:, :3, 3].max() <= 1e-6 * top


def test_transform_enlarging_by_a_perspective_matches_bilinear_sampling_worked_out_apart():
    rng = np.random.default_rng(24)
    f = rng.random((12, 16, 4)).astype(np.float32)
    f[..., 3] = 0.5 + 0.5 * f[..., 3]
    m = np.array([[1.4, 0.2, 2.0], [-0.1, 1.5, 1.0], [0.0004, 0.0003, 1.0]])
    W, H = 30, 24
    out = F.transform(f, m, W, H, "bilinear")
    inv = np.linalg.inv(m)
    p = premul(f.astype(np.float64))
    ref = np.zeros((H, W, 4))
    for y in range(H):
        for x in range(W):
            X = inv @ [x, y, 1]
            sx, sy = X[0] / X[2], X[1] / X[2]
            x0, y0 = math.floor(sx), math.floor(sy)
            acc = np.zeros(4)
            for j in (0, 1):
                for i in (0, 1):
                    xi, yi = x0 + i, y0 + j
                    wt = (1 - abs(sx - xi)) * (1 - abs(sy - yi))
                    if 0 <= xi < 16 and 0 <= yi < 12:
                        acc += wt * p[yi, xi]
            ref[y, x] = acc
    ref = unpremul(ref)
    ref[..., 3] = np.clip(ref[..., 3], 0, 1)
    assert np.abs(out - ref).max() < 2e-4


def test_transform_shrinking_is_anti_aliased():
    cb = np.repeat(((np.indices((128, 128)).sum(0) % 2))[..., None], 4, -1).astype(np.float32)
    cb[..., 3] = 1
    out = F.transform(cb, [[0.25, 0, 0], [0, 0.25, 0], [0, 0, 1]], 32, 32, "bicubic")
    assert np.abs(out[4:-4, 4:-4, 0] - 0.5).max() < 0.12
    ramp = np.tile(np.linspace(0, 1, 200, dtype=np.float32)[None, :, None], (100, 1, 4))
    ramp[..., 3] = 1
    small = F.transform(ramp, [[0.3, 0, 0], [0, 0.3, 0], [0, 0, 1]], 60, 30, "lanczos")
    want = np.linspace(0, 1, 200)[np.clip(((np.arange(60) + 0.5) / 0.3 - 0.5).round().astype(int), 0, 199)]
    assert np.abs(small[10, 5:50, 0] - want[5:50]).max() < 0.02


# ---------------------------------------------------------------------------------------------------------------
# Properties across filters


MIXING = {
    "gaussian": lambda x: F.gaussian(x, 2.0),
    "gaussian large": lambda x: F.gaussian(x, 9.0),
    "box": lambda x: F.box(x, 2.5),
    "motion": lambda x: F.motion(x, 25, 7),
    "zoom": lambda x: F.radial_zoom(x, (10, 9), 0.2),
    "spin": lambda x: F.radial_spin(x, (10, 9), 20),
    "unsharp": lambda x: F.unsharp(x, 1.5, 1.2, 2),
    "median": lambda x: F.median(x, 2),
    "dust": lambda x: F.dust_and_scratches(x, 2, 20),
    "surface": lambda x: F.surface(x, 3, 20),
    "reduce_noise": lambda x: F.reduce_noise(x, 15),
    "mosaic": lambda x: F.mosaic(x, 5),
    "distort": lambda x: F.distort(x, 0.1, 0.0),
    "resample": lambda x: F.resample(x, 15, 12, "lanczos"),
    "transform": lambda x: F.transform(x, [[0.9, 0.2, 1], [-0.2, 0.9, 3], [0, 0, 1]], 26, 22, "bicubic"),
}


@pytest.mark.parametrize("name", list(MIXING))
@pytest.mark.parametrize("depth", ["u8", "f32"])
def test_clear_pixels_never_lend_their_colour(name, depth):
    rng = np.random.default_rng(25)
    a = pic(rng, 22, 26, depth, clear=0.4)
    b = a.copy()
    clear = a[..., 3] == 0
    assert clear.sum() > 50
    top = DEPTHS[depth][1]
    b[..., :3][clear] = (rng.random((int(clear.sum()), 3)) * top).astype(a.dtype)
    oa, ob = MIXING[name](a), MIXING[name](b)
    visible = oa[..., 3] > (0.05 * top)
    assert visible.sum() > 100
    diff = np.abs(oa.astype(np.float64) - ob.astype(np.float64))[visible][:, :3] / top
    # dust and scratches may pick the pixel itself (clear, so it shows nothing) but never lets its colour into a visible one
    assert diff.max() <= (1e-6 if depth == "f32" else 0), (name, diff.max())


@pytest.mark.parametrize("name", ["gaussian", "box", "median", "surface", "resample", "reduce_noise"])
def test_red_beside_clear_stays_red(name):
    x = np.zeros((24, 24, 4), np.float32)
    x[:, :12] = (1, 0, 0, 1)
    x[:, 12:, :3] = (0, 0, 1)  # clear, blue
    out = MIXING[name](x)
    seen = out[..., 3] > 0.3
    assert seen.any() and out[seen][:, 0].min() > 0.99 and out[seen][:, 2].max() < 0.01


@pytest.mark.parametrize("name", ["gaussian", "box", "motion", "median", "reduce_noise", "surface"])
@pytest.mark.parametrize("depth", ALL)
def test_a_flat_picture_stays_flat(name, depth):
    top = DEPTHS[depth][1]
    x = np.zeros((20, 22, 4), DEPTHS[depth][0])
    x[...] = (0.3 * top, 0.6 * top, 0.9 * top, 0.8 * top) if depth != "f32" else (0.3, 0.6, 0.9, 0.8)
    out = MIXING[name](x)
    # the median of 16 and 32 bit pictures has 4096 levels
    tol = (1.01 if depth == "u8" or name != "median" else 9.0) if depth != "f32" else (1e-5 if name != "median" else 1.5 / 4095)
    assert np.abs(out.astype(np.float64) - x.astype(np.float64)).max() <= tol


# ---------------------------------------------------------------------------------------------------------------
# Parts of a picture with their margins


PART_CASES = {
    "gaussian": ({"sigma": 2.2}, lambda x, o: F.gaussian(x, 2.2), 1e-4),
    "gaussian large": ({"sigma": 6.0}, lambda x, o: F.gaussian(x, 6.0), 2e-3),
    "box": ({"radius": 3.5}, lambda x, o: F.box(x, 3.5), 1e-4),
    "motion": ({"length": 12}, lambda x, o: F.motion(x, 33, 12), 1e-4),
    "unsharp": ({"radius": 2.0}, lambda x, o: F.unsharp(x, 2.0, 1.4, 1), 1e-4),
    "high_pass": ({"radius": 2.0}, lambda x, o: F.high_pass(x, 2.0), 1e-4),
    "median": ({"radius": 3}, lambda x, o: F.median(x, 3), 1e-4),
    "dust_and_scratches": ({"radius": 2}, lambda x, o: F.dust_and_scratches(x, 2, 10.5), 1e-4),
    "surface": ({"radius": 3}, lambda x, o: F.surface(x, 3, 25), 2e-3),
    "reduce_noise": ({}, lambda x, o: F.reduce_noise(x, 20), 1e-4),
    "mosaic": ({"cell": 9}, lambda x, o: F.mosaic(x, 9, o), 1e-5),
    "emboss": ({"height": 3.0}, lambda x, o: F.emboss(x, 20, 3.0, 100), 1e-5),
    "find_edges": ({}, lambda x, o: F.find_edges(x), 1e-5),
    "noise": ({}, lambda x, o: F.noise(x, 9, "gaussian", False, 3, o), 1e-6),
    "offset": ({"dx": 4, "dy": -3, "wrap": False}, lambda x, o: F.offset(x, 4, -3, wrap=False), 0.0),
    "radial_zoom": (
        {"centre": (30, 20), "amount": 0.2, "size": (80, 60)},
        lambda x, o: F.radial_zoom(x, (30, 20), 0.2, o),
        1e-4,
    ),
    "radial_spin": (
        {"centre": (30, 20), "amount": 30, "size": (80, 60)},
        lambda x, o: F.radial_spin(x, (30, 20), 30, o),
        1e-4,
    ),
    "vignette": ({}, lambda x, o: F.vignette(x, -0.8, 0.3, (80, 60), o), 1e-6),
    "distort": ({"k1": 0.2, "k2": -0.1, "size": (80, 60)}, lambda x, o: F.distort(x, 0.2, -0.1, (80, 60), o), 1e-4),
    "fringe": (
        {"red_scale": 1.02, "blue_scale": 0.97, "size": (80, 60)},
        lambda x, o: F.fringe(x, 1.02, 0.97, (80, 60), o),
        1e-4,
    ),
}


@pytest.mark.parametrize("name", list(PART_CASES))
def test_a_part_with_its_margin_equals_the_same_part_of_the_whole(name):
    params, call, tol = PART_CASES[name]
    kind = name.split()[0]
    rng = np.random.default_rng(26)
    whole_in = pic(rng, 60, 80, "f32").astype(np.float32)
    whole = call(whole_in, (0, 0))
    m = F.margin(kind, params)
    assert m >= 0
    for (y0, y1, x0, x1) in [(10, 25, 12, 40), (0, 14, 0, 20), (45, 60, 60, 80), (20, 35, 0, 30), (0, 60, 33, 47)]:
        ya, yb, xa, xb = max(0, y0 - m), min(60, y1 + m), max(0, x0 - m), min(80, x1 + m)
        part = call(np.ascontiguousarray(whole_in[ya:yb, xa:xb]), (xa, ya))
        got = part[y0 - ya : y1 - ya, x0 - xa : x1 - xa]
        want = whole[y0:y1, x0:x1]
        assert np.abs(got - want).max() <= tol, (name, (y0, y1, x0, x1), np.abs(got - want).max(), m)


def test_margin_refuses_what_has_none():
    for name, params in [("resample", {}), ("transform", {}), ("offset", {"dx": 1, "dy": 1, "wrap": True})]:
        with pytest.raises(ValueError):
            F.margin(name, params)
    with pytest.raises(ValueError):
        F.margin("distort", {"k1": 0.1})
    assert F.margin("median", {"radius": 5}) == 5 and F.margin("noise") == 0


# ---------------------------------------------------------------------------------------------------------------
# AVX2 and the plain loops


def test_the_avx2_loops_give_the_same_results_as_the_plain_ones():
    code = """
        import numpy as np, sys
        from pixport import filters as F
        rng = np.random.default_rng(5)
        x = rng.random((70, 90, 4)).astype(np.float32)
        x[..., 3] = np.where(rng.random((70, 90)) < 0.2, 0, x[..., 3])
        outs = [F.gaussian(x, 1.5), F.gaussian(x, 11.0), F.box(x, 4.5), F.motion(x, 20, 9), F.radial_zoom(x, (40, 30), 0.2),
                F.radial_spin(x, (40, 30), 20), F.unsharp(x, 2, 1.5, 3), F.high_pass(x, 3), F.median(x, 3),
                F.median(np.round(x * 255).astype(np.uint8), 4), F.dust_and_scratches(x, 2, 10.5), F.surface(x, 4, 20),
                F.noise(x, 8), F.reduce_noise(x, 20, 0.5, 0.5), F.mosaic(x, 7), F.emboss(x, 30), F.find_edges(x),
                F.offset(x, 3, 4), F.vignette(x, -0.5), F.distort(x, 0.1, 0.05), F.fringe(x, 1.01, 0.99),
                F.resample(x, 51, 37, "lanczos"), F.transform(x, [[0.9, 0.3, 1], [-0.3, 0.9, 2], [0, 0, 1]], 80, 60, "bicubic")]
        for o in outs:
            sys.stdout.buffer.write(np.ascontiguousarray(o).astype(np.float32).tobytes())
    """
    fast = np.frombuffer(run_child(code), np.float32)
    plain = np.frombuffer(run_child(code, {"PIXPORT_SIMD": "0"}), np.float32)
    assert fast.size == plain.size and fast.size > 100000
    assert np.abs(fast - plain).max() <= 1e-6, np.abs(fast - plain).max()


# ---------------------------------------------------------------------------------------------------------------
# Wrong input


BAD_PIXELS = [
    (np.zeros((4, 4, 3), np.uint8), ValueError),
    (np.zeros((4, 4, 4), np.float64), TypeError),
    (np.zeros((4, 4, 4), np.int32), TypeError),
    (np.zeros((4, 4), np.uint8), TypeError),
    (np.zeros((0, 4, 4), np.uint8), ValueError),
    (np.zeros((4, 4, 4), np.uint8)[:, ::2], ValueError),
    (np.asfortranarray(np.zeros((4, 5, 4), np.uint8)), ValueError),
    ([[1, 2, 3, 4]], TypeError),
    (None, TypeError),
]


@pytest.mark.parametrize("bad,exc", BAD_PIXELS)
def test_wrong_pixels_are_refused(bad, exc):
    with pytest.raises(exc):
        F.gaussian(bad, 2)
    with pytest.raises(exc):
        F.resample(bad, 3, 3)


BAD_ARGS = [
    lambda x: F.gaussian(x, 0.05),
    lambda x: F.gaussian(x, 1001),
    lambda x: F.gaussian(x, float("nan")),
    lambda x: F.gaussian(x, float("inf")),
    lambda x: F.box(x, -1),
    lambda x: F.motion(x, 0, 5000),
    lambda x: F.motion(x, float("nan"), 3),
    lambda x: F.radial_zoom(x, (1, 1), 1.5),
    lambda x: F.radial_spin(x, (1, 1), 400),
    lambda x: F.radial_spin(x, (float("nan"), 1), 40),
    lambda x: F.radial_spin(x, (1,), 40),
    lambda x: F.unsharp(x, 2, -1, 0),
    lambda x: F.unsharp(x, 2, 1, 300),
    lambda x: F.median(x, 0),
    lambda x: F.median(x, 101),
    lambda x: F.dust_and_scratches(x, 1, 256),
    lambda x: F.surface(x, 0.5, 10),
    lambda x: F.noise(x, -1),
    lambda x: F.noise(x, 5, "pink"),
    lambda x: F.reduce_noise(x, 101),
    lambda x: F.reduce_noise(x, 5, 2.0),
    lambda x: F.mosaic(x, 0),
    lambda x: F.emboss(x, 0, 200),
    lambda x: F.vignette(x, 2, 0.5),
    lambda x: F.vignette(x, 0.5, 0.5, size=(0, 4)),
    lambda x: F.distort(x, 2),
    lambda x: F.fringe(x, 3, 1),
    lambda x: F.resample(x, 0, 4),
    lambda x: F.resample(x, 4, 4, "magic"),
    lambda x: F.resample(x, 1 << 20, 1 << 20),
    lambda x: F.transform(x, np.eye(3).tolist() + [[1, 2, 3]], 4, 4),
    lambda x: F.transform(x, np.zeros((3, 3)), 4, 4),
    lambda x: F.transform(x, [[1, 0, float("nan")], [0, 1, 0], [0, 0, 1]], 4, 4),
    lambda x: F.transform(x, np.eye(3), 4, -4),
]


@pytest.mark.parametrize("i", range(len(BAD_ARGS)))
def test_wrong_numbers_are_refused_with_a_plain_message(i):
    x = np.zeros((6, 6, 4), np.uint8)
    with pytest.raises((ValueError, TypeError)) as e:
        BAD_ARGS[i](x)
    assert len(str(e.value)) < 120


def test_results_are_new_arrays_and_the_input_is_left_alone():
    x = pic(np.random.default_rng(27), 10, 12, "u8")
    keep = x.copy()
    for fn in MIXING.values():
        out = fn(x)
        assert out is not x and not np.shares_memory(out, x)
    assert np.array_equal(x, keep)


def test_the_most_extreme_values_survive():
    for dt, top in [(np.uint8, 255), (np.uint16, 65535)]:
        x = np.full((9, 9, 4), top, dt)
        x[4, 4] = 0
        for name in ("gaussian", "box", "median", "surface", "unsharp", "reduce_noise"):
            out = MIXING[name](x)
            assert out.dtype == dt and out.shape == x.shape
    f = np.full((9, 9, 4), 1e30, np.float32)
    f[0, 0] = np.nan
    f[1, 1] = np.inf
    for name in ("gaussian", "box", "median", "resample"):
        out = MIXING[name](f)
        assert np.isfinite(out).all()
