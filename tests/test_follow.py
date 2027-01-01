"""Points followed between pictures, against a direct NumPy version written here and against movement that is known."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from pixport import _accel

if not _accel.has("Pyramid"):
    pytest.skip("needs pixport-native", allow_module_level=True)

from pixport.follow import Pyramid

R, PAD, MARGIN = 8, 11, 10


# ---- the slow version

def ref_pyramid(a):
    a = a.astype(float)
    for axis in (0, 1):
        n = a.shape[axis]
        at = [a.take(np.clip(np.arange(n) + d, 0, n - 1), axis) for d in range(-2, 3)]
        a = (at[0] + at[4] + 4 * (at[1] + at[3]) + 6 * at[2]) / 16
    out = [a]
    while len(out) < 4 and min(a.shape) >= 40:
        h, w = a.shape[0] // 2, a.shape[1] // 2
        a = a[:h * 2, :w * 2].reshape(h, 2, w, 2).mean((1, 3))
        out.append(a)
    return out


def ref_square(a, x, y, r):
    a = np.pad(a, PAD, "edge")
    h, w = a.shape
    x, y = np.clip(x + PAD, r, w - r - 2.001), np.clip(y + PAD, r, h - r - 2.001)
    i, j = int(x), int(y)
    u, v = x - i, y - j
    q = a[j - r:j + r + 2, i - r:i + r + 2]
    q = q[:, :-1] * (1 - u) + q[:, 1:] * u
    return q[:-1] * (1 - v) + q[1:] * v


def ref_weak(a):
    gy, gx = np.gradient(a)
    h, w = a.shape
    out = np.zeros_like(a)
    for y in range(MARGIN, h - MARGIN):
        for x in range(MARGIN, w - MARGIN):
            s = np.s_[y - 7:y + 8, x - 7:x + 8]
            m = np.array([[(gx[s] ** 2).mean(), (gx[s] * gy[s]).mean()], [(gx[s] * gy[s]).mean(), (gy[s] ** 2).mean()]])
            out[y, x] = np.linalg.eigvalsh(m)[0]
    return out


def ref_follow(one, two, at, guess):
    to, found = [], []
    for p, g in zip(at, guess, strict=True):
        d = (g - p) / 2 ** (len(one) - 1)
        for level in range(len(one) - 1, -1, -1):
            c = (p + 0.5) / 2 ** level - 0.5
            big = ref_square(one[level], *c, R + 1)
            t, gx, gy = big[1:-1, 1:-1], (big[1:-1, 2:] - big[1:-1, :-2]) / 2, (big[2:, 1:-1] - big[:-2, 1:-1]) / 2
            m = np.array([[(gx * gx).sum(), (gx * gy).sum()], [(gx * gy).sum(), (gy * gy).sum()]])
            good = np.linalg.det(m) > 1e-5 * (np.trace(m) + 1) ** 2
            for _ in range((8 if level == 0 else 4) if good else 0):
                e = t - ref_square(two[level], *(c + d), R)
                e -= e.mean()
                s = np.linalg.solve(m, [(e * gx).sum(), (e * gy).sum()])
                far = np.hypot(*s)
                d = d + s * min(1.0, 4 / max(far, 1e-9))
                if far < (0.01 if level == 0 else 0.05):
                    break
            if level:
                d = d * 2
        e = t - ref_square(two[0], *(c + d), R)
        q, (h, w) = p + d, two[0].shape
        to.append(q)
        found.append(good and np.abs(e - e.mean()).mean() < 12 and 2 < q[0] < w - 3 and 2 < q[1] < h - 3)
    return np.array(to), np.array(found)


# ---- pictures

def cloth(h, w, dx=0.0, dy=0.0, seed=1):
    """Soft waves of many lengths, moved by any part of a pixel."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:h, :w].astype(float)
    x, y = x - dx, y - dy
    out = np.zeros((h, w))
    for size in (7, 11, 16, 25, 40, 70):
        for _ in range(4):
            a = rng.uniform(0, 2 * np.pi)
            out += np.sin((x * np.cos(a) + y * np.sin(a)) * 2 * np.pi / size + rng.uniform(0, 7))
    return (128 + out * 14).clip(0, 255).astype(np.float32)


@pytest.mark.parametrize(("h", "w"), [(24, 24), (39, 90), (61, 83), (90, 131)])
def test_corners_are_the_best_place_of_each_cell(h, w):
    a = cloth(h, w, seed=h)
    weak = ref_weak(ref_pyramid(a)[0])
    inside = np.zeros((h, w), bool)
    inside[h // 4:h - 3, w // 3:w - 5] = True
    inside[::3, ::2] &= False
    for m, (rows, cols) in ((None, (3, 4)), (inside, (2, 3)), (None, (1, 1))):
        q = weak if m is None else np.where(m, weak, 0)
        ys, xs = (np.arange(h), np.arange(w)) if m is None else np.nonzero(m)
        t, b, lo, hi = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        want = []
        for r in range(rows):
            for c in range(cols):
                y0, x0 = t + (b - t) * r // rows, lo + (hi - lo) * c // cols
                cell = q[y0:t + (b - t) * (r + 1) // rows, x0:lo + (hi - lo) * (c + 1) // cols]
                if cell.size and cell.max() > 0.6:
                    j, i = np.unravel_index(cell.argmax(), cell.shape)
                    want.append((x0 + i, y0 + j))
        got = Pyramid(a).corners(m, (rows, cols))
        assert got.dtype == np.float64 and np.array_equal(got, np.array(want, float).reshape(-1, 2)), (m is None, rows)
    assert len(Pyramid(a).corners(np.zeros((h, w), bool))) == 0


def test_the_first_of_equal_corners_is_taken():
    a = np.tile(np.pad(np.full((8, 8), 200, np.float32), 12), (3, 4))  # the same square over and over
    x, y = Pyramid(a).corners(None, (1, 1))[0]
    assert x < 32 and y < 32
    assert np.array_equal(Pyramid(a[::-1, ::-1].copy()).corners(None, (1, 1))[0], (x, y))


@pytest.mark.parametrize(("h", "w"), [(24, 30), (45, 90), (130, 180)])
def test_points_are_followed_as_by_the_slow_version(h, w):
    rng = np.random.default_rng(w)
    a, b = cloth(h, w), cloth(h, w, 2.3, -1.6) * 0.9 + rng.normal(0, 4, (h, w)).astype(np.float32) + 9
    at = rng.uniform((0, 0), (w - 1, h - 1), (60, 2))  # also ones at the border, whose squares reach past it
    one, two = ref_pyramid(a), ref_pyramid(b)
    for guess in (None, at + rng.normal(0, 2, at.shape), at + rng.normal(0, 12, at.shape)):  # from far off a step is at most 4 pixels
        to, found = Pyramid(a).follow(Pyramid(b), at, guess)
        want, there = ref_follow(one, two, at, at if guess is None else guess)
        assert np.array_equal(found, there) and there.any()
        assert np.abs(to - want)[there].max() < 2e-3


def test_a_step_is_at_most_four_pixels():
    """A faint picture followed by one of six times the contrast: the steps asked for are far too long."""
    a, b = cloth(130, 180) * np.float32(0.05), cloth(130, 180, 1.5, 1) * np.float32(0.3)
    at = np.random.default_rng(4).uniform((3, 3), (176, 126), (80, 2))
    to, found = Pyramid(a).follow(Pyramid(b), at)
    want, there = ref_follow(ref_pyramid(a), ref_pyramid(b), at, at)
    assert np.array_equal(found, there) and there.sum() > 40
    assert np.abs(to - want)[there].max() < 0.05  # 32 bits against 64, where there is little to hold on to


def test_known_movement_is_found_in_a_brighter_picture():
    a, b = Pyramid(cloth(270, 480) * 0.8), Pyramid(cloth(270, 480, 9.4, -6.7) * 0.8 + 30)
    at = a.corners()
    to, found = a.follow(b, at)
    assert len(at) > 120 and found.mean() > 0.9
    off = np.hypot(*(to - at - (9.4, -6.7))[found].T)
    assert np.median(off) < 0.03 and np.quantile(off, 0.9) < 0.1
    # nothing to hold on to, and another picture altogether
    flat = Pyramid(np.full((270, 480), 90, np.float32))
    assert len(flat.corners()) == 0 and not flat.follow(flat, at)[1].any()
    assert a.follow(Pyramid(cloth(270, 480, seed=5)), at)[1].mean() < 0.5


def test_threads_get_the_same():
    p = [Pyramid(cloth(120, 200, k * 1.3, k)) for k in range(6)]
    def one(k):
        return p[k].follow(p[k + 1], p[k].corners())[0]
    with ThreadPoolExecutor(4) as pool:
        for a, b in zip(pool.map(one, list(range(5)) * 4), [one(k) for k in range(5)] * 4, strict=True):
            assert np.array_equal(a, b)


def test_what_makes_no_sense_is_refused():
    a = cloth(40, 60)
    p = Pyramid(a)
    assert p.shape == (40, 60)
    to, found = p.follow(p, np.zeros((0, 2)))
    assert to.shape == (0, 2) and found.shape == (0,)
    bad = a.copy()
    bad[3, 3] = np.nan
    at = np.array([[20.0, 20.0]])
    for f in (lambda: Pyramid(a[:23]), lambda: Pyramid(bad), lambda: Pyramid(a[:, ::2]), lambda: p.corners(np.zeros((40, 59), bool)),
              lambda: p.corners(None, (0, 4)), lambda: p.follow(Pyramid(cloth(40, 61)), at), lambda: p.follow(p, at, np.zeros((2, 2))),
              lambda: p.follow(p, at * np.nan), lambda: p.follow(p, np.zeros((2, 3)))):
        with pytest.raises(ValueError):
            f()
