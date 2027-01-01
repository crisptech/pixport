"""Gaps filled from what is round them, and pixels pushed about."""
import os

import numpy as np
import pytest

pixport_native = pytest.importorskip("pixport_native")
if not hasattr(pixport_native, "retouch_fill") or os.environ.get("PIXPORT_PURE"):
    pytest.skip("no native module with retouching, or switched off", allow_module_level=True)

from pixport import retouch

H, W = 150, 210


def stripes(dtype=np.uint8):
    y, x = np.mgrid[:H, :W]
    v = (x + y) // 8 % 2
    a = np.dstack([v * 150 + 50, v * 100 + 50, 200 - v * 150, np.full((H, W), 255)]).astype(np.uint8)
    return a if dtype == np.uint8 else a.astype(np.uint16) * 257 if dtype == np.uint16 else a.astype(np.float32) / 255


def hole(a, x=80, y=50, w=45, h=40):
    gap = np.zeros(a.shape[:2], bool)
    gap[y:y + h, x:x + w] = True
    b = a.copy()
    b[gap] = np.array([1, 0, 1, 1], np.float32) if a.dtype == np.float32 else np.iinfo(a.dtype).max * np.array([1, 0, 1, 1], a.dtype)
    return b, gap


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_stripes_go_on_through_the_gap(dtype):
    a = stripes(dtype)
    b, gap = hole(a)
    was = b.copy()
    out = retouch.fill_gap(b, gap)
    assert out.dtype == dtype and (out[~gap] == a[~gap]).all() and (b == was).all()
    assert (out[gap] == a[gap]).all(1).mean() > 0.97


def test_every_pixel_put_in_was_somewhere_outside_the_gap():
    a = np.random.default_rng(1).integers(0, 256, (H, W, 4), np.uint8)
    b, gap = hole(a)
    out = retouch.fill_gap(b, gap)
    there = {tuple(p) for p in a[~gap]}
    assert all(tuple(p) in there for p in out[gap])


def test_only_what_may_be_taken_is_taken():
    a = stripes()
    a[:, W // 2:] = [9, 9, 9, 255]
    b, gap = hole(a, x=40, w=30)
    ok = np.zeros((H, W), np.uint8)
    ok[:, W // 2:] = 1
    assert (retouch.fill_gap(b, gap, ok)[gap] == [9, 9, 9, 255]).all()


def test_a_speckled_floor_stays_speckled_beside_a_plain_wall():
    rng = np.random.default_rng(2)
    a = np.full((300, 400, 4), 255, np.uint8)
    a[..., :3] = 120
    a[:, :260, :3] = np.where(rng.random((300, 260, 1)) < 0.5, 60, 180)  # the same mean as the wall
    b, gap = hole(a, x=110, y=110, w=80, h=80)
    out = retouch.fill_gap(b, gap)
    assert (out[gap][:, 0] != 120).mean() > 0.95


def test_a_large_gap_on_a_large_picture():
    y, x = np.mgrid[:901, :1203]
    v = (x // 20 + y // 20) % 2 * 200
    a = np.dstack([v, v, v, np.full(v.shape, 255)]).astype(np.uint8)
    b, gap = hole(a, 500, 350, 220, 190)
    out = retouch.fill_gap(b, gap)
    assert (out[gap][:, 1] != 0).mean() == pytest.approx(0.5, abs=0.08) and (out[~gap] == a[~gap]).all()
    assert (out[gap] == a[gap]).all(1).mean() > 0.8


def test_gaps_at_the_corner_and_nothing_to_do():
    a = stripes()
    b, gap = hole(a, 0, 0, 30, 30)
    assert (retouch.fill_gap(b, gap)[gap] == a[gap]).all(1).mean() > 0.9
    assert (retouch.fill_gap(a, np.zeros((H, W))) == a).all()


def test_what_cant_be_done_is_said():
    a = stripes()
    with pytest.raises(ValueError, match="whole patch"):
        retouch.fill_gap(a, np.ones((H, W)))
    with pytest.raises(ValueError, match="rows"):
        retouch.fill_gap(a, np.ones((H, W - 1)))
    with pytest.raises(ValueError, match="rows"):
        retouch.fill_gap(a, np.ones((H, W)), np.ones((3, 3)))
    with pytest.raises(ValueError):
        retouch.displace(a, np.zeros((H, W - 1)), np.zeros((H, W - 1)))
    with pytest.raises(ValueError):
        pixport_native.retouch_fill(np.zeros((9, 9, 5), np.float32), np.zeros((9, 9), np.uint8), np.zeros((9, 8), np.uint8))


def test_starting_places_that_make_no_sense_do_no_harm():
    x = np.random.default_rng(3).random((60, 60, 5), np.float32)
    gap = np.zeros((60, 60), np.uint8)
    gap[20:30, 20:30] = 1
    start = np.full((60, 60), -5, np.int64)
    start[25:] = 10 ** 12
    got = pixport_native.retouch_fill(x, gap, 1 - gap, 7, start, 2)
    assert got.min() >= 0 and got.max() < 3600 and not gap.ravel()[got[gap > 0]].any()


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_displace(dtype):
    a = stripes(dtype)
    zero = np.zeros((H, W), np.float32)
    assert (retouch.displace(a, zero, zero) == a).all()
    by = np.asarray(retouch.displace(a, zero + 5, zero - 3), np.float64)
    assert np.abs(by[3:, :-5] - a[:-3, 5:]).max() <= (1e-5 if dtype == np.float32 else 1)
    part = zero.copy()
    part[40:60, 40:60] = 2.5
    some = retouch.displace(a, part, zero)
    assert (some[part == 0] == a[part == 0]).all() and (some[part > 0] != a[part > 0]).any()
    assert (retouch.displace(a, zero + 1e6, zero)[:, :, 0] == a[:, -1:, 0]).all()
    bad = zero.copy()
    bad[3, 3] = np.nan
    assert (retouch.displace(a, bad, zero) == a).all()


def test_displace_half_a_pixel_and_no_colour_from_clear_places():
    x = np.zeros((20, 40, 4), np.float32)
    x[..., 0] = np.arange(40) / 40
    x[..., 3] = 1
    zero = np.zeros((20, 40), np.float32)
    out = retouch.displace(x, zero + 0.5, zero)
    assert np.abs(out[:, 3:-4, 0] - (np.arange(3, 36) + 0.5) / 40).max() < 1e-5
    x[:, 20:] = [0, 1, 0, 0]
    out = retouch.displace(x, zero + 0.5, zero)
    assert out[..., 1][out[..., 3] > 0.01].max() < 1e-4


def slow_push(field, was, area, centre, r, does, a, b=0.0, hold=None):
    """The same by the book, pixel by pixel."""
    x0, y0, w, h = area
    fh, fw = field.shape[:2]
    new, out = field.copy(), np.zeros((h, w, 4))

    def mix(img, x, y, weights, first):
        x, y = min(max(x, 0), fw - 1), min(max(y, 0), fh - 1)
        xi, yi = int(np.floor(x)), int(np.floor(y))
        total = 0
        for j, wy in enumerate(weights(y - yi)):
            for i, wx in enumerate(weights(x - xi)):
                total = total + wx * wy * img[min(max(yi + j + first, 0), fh - 1), min(max(xi + i + first, 0), fw - 1)]
        return total

    def cubic(t):
        return (-.5 * t ** 3 + t * t - .5 * t, 1.5 * t ** 3 - 2.5 * t * t + 1, -1.5 * t ** 3 + 2 * t * t + .5 * t, .5 * t ** 3 - .5 * t * t)
    mult = was.astype(float)
    mult[..., :3] *= mult[..., 3:]
    for j in range(h):
        for i in range(w):
            x, y = x0 + i, y0 + j
            dx, dy = x + .5 - centre[0], y + .5 - centre[1]
            share = max(0, 1 - (dx * dx + dy * dy) / r / r) ** 2 * (1 if hold is None else hold[j, i])
            if does == "back":
                new[y, x] = field[y, x] * (1 - min(1, a * share))
            elif share:
                t = a * share
                s = {"push": (a * share, b * share), "scale": (dx * t, dy * t),
                     "turn": (dx - dx * np.cos(t) - dy * np.sin(t), dy - dy * np.cos(t) + dx * np.sin(t))}[does]
                new[y, x] = mix(field, x - s[0], y - s[1], lambda t: (1 - t, t), 0) - s
            v = mix(mult, x + new[y, x, 0], y + new[y, x, 1], cubic, -1)
            v[3] = min(max(v[3], 0), 1)
            out[j, i] = np.maximum([*(v[:3] / v[3]), v[3]], 0) if v[3] > 1e-6 else 0
    return new, out


@pytest.mark.parametrize(("does", "a", "b"), [("push", 4.3, -2.1), ("scale", 0.2, 0), ("scale", -0.2, 0), ("turn", 0.7, 0), ("back", 0.6, 0)])
@pytest.mark.parametrize("held", [False, True])
def test_a_go_of_the_brush_is_as_by_the_book(does, a, b, held):
    rng = np.random.default_rng(4)
    was = rng.random((50, 60, 4), np.float32)
    was[10:20, 10:30, 3] = 0
    field = (rng.random((50, 60, 2), np.float32) - 0.5) * 6
    area, centre = (12, 5, 35, 33), (29.5, 21.25)
    hold = rng.random((33, 35), np.float32) if held else None
    new, want = slow_push(field, was, area, centre, 17.0, does, a, b, hold)
    out, most = pixport_native.retouch_push(field, was, area, centre, 17.0, does, a, b, hold)
    assert np.abs(field - new).max() < 1e-4
    assert most == pytest.approx(np.abs(new[5:38, 12:47]).max(), abs=1e-4)
    sure = want[..., 3] > 0.05  # the colour of a nearly clear pixel is not exact in float32
    assert np.abs(out - want)[sure].max() < 2e-3 and np.abs(out[..., 3] - want[..., 3]).max() < 1e-4


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_a_go_on_whole_numbers(dtype):
    was = stripes(dtype)
    field = np.zeros((H, W, 2), np.float32)
    out, most = pixport_native.retouch_push(field, was, (50, 40, 60, 60), (80, 70), 30.0, "push", 0.0)
    assert (out == was[40:100, 50:110]).all() and most == 0
    out, most = pixport_native.retouch_push(field, was, (50, 40, 60, 60), (80, 70), 30.0, "push", 3.0)
    assert out.dtype == dtype and (out != was[40:100, 50:110]).any() and 2.5 < most <= 3
    for area in ((200, 40, 60, 60), (50, 140, 60, 60), (0, 0, 0, 5)):
        with pytest.raises(ValueError):
            pixport_native.retouch_push(field, was, area, (80, 70), 30.0, "push", 3.0)
    with pytest.raises(ValueError):
        pixport_native.retouch_push(field, was, (0, 0, 5, 5), (80, 70), 30.0, "fold", 3.0)
    with pytest.raises(ValueError):
        pixport_native.retouch_push(field, was, (0, 0, 5, 5), (80, 70), float("nan"), "push", 3.0)


# ---------------------------------------------------------------------------------------------------------------
# Added: what the first tests did not pin down (each was found by planting a mistake that no test noticed)

import hashlib


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_displace_repeats_the_border_whichever_way_it_is_pushed(dtype):
    a = stripes(dtype)
    zero = np.zeros((H, W), np.float32)
    far = zero + 1e6
    assert (retouch.displace(a, zero, far) == a[-1:, :]).all()
    assert (retouch.displace(a, zero, -far) == a[:1, :]).all()
    assert (retouch.displace(a, -far, zero) == a[:, :1]).all()
    assert (retouch.displace(a, far, zero) == a[:, -1:]).all()


def test_displace_keeps_alpha_between_clear_and_solid():
    x = np.zeros((20, 40, 4), np.float32)
    x[:, :20] = 1  # a solid half and a clear half: bicubic samples ring on both sides of the step
    zero = np.zeros((20, 40), np.float32)
    for by in (0.37, -0.37, 1.5):
        a = retouch.displace(x, zero + by, zero)[..., 3]
        assert a.min() >= 0 and a.max() <= 1


def test_put_back_takes_back_all_and_no_more():
    rng = np.random.default_rng(5)
    was = rng.random((40, 40, 4), np.float32)
    field = (rng.random((40, 40, 2), np.float32) - 0.5) * 8
    old = field.copy()
    pixport_native.retouch_push(field, was, (0, 0, 40, 40), (20, 20), 15.0, "back", 5.0)
    assert (np.abs(field) <= np.abs(old) + 1e-6).all() and (field * old >= -1e-6).all()  # never turned over
    assert np.abs(field[18:22, 18:22]).max() == 0  # at the middle all of it is taken back
    assert (field[0, 0] == old[0, 0]).all()


def test_what_the_brush_leaves_alone_is_copied_exactly_clear_pixels_too():
    rng = np.random.default_rng(6)
    was = rng.integers(0, 256, (60, 70, 4), np.uint8)
    was[..., 3] = np.where(rng.random((60, 70)) < 0.5, 0, was[..., 3])  # half of it clear, with colour under it
    field = np.zeros((60, 70, 2), np.float32)
    out, _ = pixport_native.retouch_push(field, was, (5, 5, 60, 50), (30.0, 30.0), 10.0, "push", 3.0)
    assert (out[0:10] == was[5:15, 5:65]).all() and (out[:, :10] == was[5:55, 5:15]).all() and (out[-5:] == was[50:55, 5:65]).all()


def test_a_single_pixel_gap_is_made_up_from_another_place():
    a = np.random.default_rng(8).integers(0, 256, (60, 70, 4), np.uint8)
    gap = np.zeros((60, 70), bool)
    for y, x in ((10, 10), (30, 40), (50, 20), (7, 63)):
        gap[y, x] = True
    b = a.copy()
    b[gap] = 255 * np.array([1, 0, 1, 1], np.uint8)
    out = retouch.fill_gap(b, gap)
    there = {tuple(p) for p in a[~gap]}
    assert all(tuple(p) in there for p in out[gap]) and (out[~gap] == a[~gap]).all()


def far_scene(far, passes):
    """A pixel to fill, a near place that is a little off and a far one that is exact; where does it take its colour from?"""
    x = np.full((100, 10, 5), 0.5, np.float32)
    gap = np.zeros((100, 10), np.uint8)
    gap[50, 5] = 1
    src = np.zeros((100, 10), np.uint8)
    src[55:58, 4:7] = 1
    x[55:58, 4:7, :3] = 0.53
    src[89:92, 4:7] = 1
    return divmod(int(pixport_native.retouch_fill(x, gap, src, 3, None, passes, far, False)[50, 5]), 10)


@pytest.mark.parametrize(("far", "passes", "row"), [(0.0, 0, 90), (0.003, 0, 90), (1.0, 0, 56), (0.003, 3, 90), (1.0, 3, 56)])
def test_taking_from_far_away_costs_by_the_pictures_size(far, passes, row):
    assert far_scene(far, passes) == (row, 5)


def test_what_is_far_in_texture_is_not_taken_however_near():
    x = np.full((100, 10, 5), 0.5, np.float32)
    x[..., 3] = 8.0
    gap = np.zeros((100, 10), np.uint8)
    gap[50, 5] = 1
    src = np.zeros((100, 10), np.uint8)
    src[55:58, 4:7] = 1
    x[55:58, 4:7, 3] = 15.0
    src[89:92, 4:7] = 1
    for passes in (0, 3):
        assert divmod(int(pixport_native.retouch_fill(x, gap, src, 3, None, passes, 0.15, False)[50, 5]), 10) == (90, 5)


def test_the_native_fill_never_takes_from_the_gap_or_from_what_is_not_allowed():
    x = np.random.default_rng(9).random((60, 60, 5), np.float32)
    gap = np.zeros((60, 60), np.uint8)
    gap[20:35, 20:35] = 1
    nowhere = np.zeros((60, 60), bool)
    nowhere[:, 40:] = True
    for start in (None, np.full((60, 60), 25 * 60 + 25, np.int64), np.full((60, 60), 10 * 60 + 50, np.int64)):
        for passes in (0, 3):
            got = pixport_native.retouch_fill(x, gap, np.ones((60, 60), np.uint8) - nowhere, 7, start, passes)[gap > 0]
            assert not gap.ravel()[got].any() and not nowhere.ravel()[got].any()


def test_more_passes_find_better_places():
    h, w = 60, 80
    y, x = np.mgrid[:h, :w]
    v = ((x + y) // 6 % 2).astype(np.float32)
    x5 = np.zeros((h, w, 5), np.float32)
    x5[..., 0], x5[..., 1], x5[..., 2] = v, 1 - v, 0.3
    gap = np.zeros((h, w), np.uint8)
    gap[20:40, 25:55] = 1
    start = np.random.default_rng(1).choice(np.flatnonzero((1 - gap).ravel()), (h, w)).astype(np.int64)

    def right(passes):
        got = pixport_native.retouch_fill(x5, gap, 1 - gap, 7, start, passes, 0.15, False)
        return (x5.reshape(-1, 5)[got.ravel()][:, 0].reshape(h, w)[gap > 0] == v[gap > 0]).mean()
    none, one, many = right(0), right(1), right(8)
    assert one > none + 0.15 and many >= one and many > 0.9


def test_numbers_that_are_not_numbers_do_no_harm():
    x = np.random.default_rng(10).random((50, 50, 5), np.float32)
    x[5, 5] = np.nan
    x[6, 6] = np.inf
    x[7, 7] = -1e30
    gap = np.zeros((50, 50), np.uint8)
    gap[20:30, 20:30] = 1
    got = pixport_native.retouch_fill(x, gap, 1 - gap, 7)
    assert got.min() >= 0 and got.max() < 2500 and not gap.ravel()[got[gap > 0]].any()


def golden_scene(kind):
    rng = np.random.default_rng(11 + kind)
    h, w = 40, 56
    y, x = np.mgrid[:h, :w]
    x5 = np.zeros((h, w, 5), np.float32)
    x5[..., 0] = 0.5 + 0.4 * np.sin(x / 5.0) * np.cos(y / 7.0)
    x5[..., 1] = 0.5 + 0.3 * np.sin((x + y) / 6.0)
    x5[..., 2] = (x // 9 + y // 7) % 2 * 0.6 + rng.random((h, w)) * 0.1
    x5[..., 3:] = rng.random((h, w, 2)) * 0.5
    gap = np.zeros((h, w), np.uint8)
    source = np.ones((h, w), np.uint8)
    if kind == 4:
        gap[2:12, 0:14] = 1  # a gap in the corner
        source[20:, 30:] = 0  # and a part that may not be taken from
        source[:, :4] = 0
    else:
        gap[14:27, 20:36] = 1
        gap[31, 8] = 1
    start = rng.choice(np.flatnonzero((source * (1 - gap)).ravel()), (h, w)).astype(np.int64)
    return x5, gap, source, start


# The answers of the fill by its own earlier build, frozen: the order patches are filled in, the places searched and the way
# they are averaged are a long chain of small choices, and a mistake in any of them shows only as another picture. These
# do not say the answers are the best ones: they say nothing has changed them. They are the same at any number of threads.
FROZEN = {
    "fill0": (0, False, 0, False, "6ec4db9fb0918ad5"),
    "fill3": (1, False, 3, False, "cbb4bb271a01c895"),
    "pass": (2, True, 3, False, "8fd1fd9479408dc7"),
    "wide": (3, True, 3, True, "29d5a848f420ad77"),
    "corner_pass": (4, True, 3, False, "ec592137876c63df"),
    "corner_fill": (4, False, 3, False, "fd3008f19f12e3e0"),
}


@pytest.mark.parametrize("name", list(FROZEN))
def test_the_native_fill_gives_the_same_places_as_before(name):
    kind, start, passes, wide, want = FROZEN[name]
    x5, gap, source, st = golden_scene(kind)
    assert digest(pixport_native.retouch_fill(x5, gap, source, 7, st if start else None, passes, 0.15, wide)) == want


def frozen_picture(kind):
    rng = np.random.default_rng(30 + kind)
    if kind == 0:  # large enough to be worked on at a smaller size first
        y, x = np.mgrid[:901, :1203]
        v = (x // 20 + y // 20) % 2 * 200
        a = np.dstack([v, v, v, np.full(v.shape, 255)]).astype(np.uint8)
        gap = np.zeros(v.shape, bool)
        gap[350:540, 500:720] = True
        return a, gap, None
    if kind == 1:  # odd sides, a gap at the corner, parts that may not be taken from
        h, w = 301, 403
        y, x = np.mgrid[:h, :w]
        a = np.dstack([x * 255 // w, y * 255 // h, (x // 13 + y // 11) % 2 * 255, np.full((h, w), 255)]).astype(np.uint8)
        a[..., :3] = np.clip(a[..., :3].astype(int) + rng.integers(-6, 7, (h, w, 3)), 0, 255)
        gap = np.zeros((h, w), bool)
        gap[240:301, 330:403] = True
        gap[40:75, 100:150] = True
        src = np.ones((h, w), np.uint8)
        src[:, :61] = 0  # edges between pixels of one pair that the halving makes of two
        src[151:200, :] = 0
        return a, gap, src
    if kind == 3:  # a big picture with a small gap: it is worked on at a smaller size all the same
        y, x = np.mgrid[:900, :1200]
        v = (np.sin(x / 7.0) * 60 + np.cos(y / 11.0 + x / 53.0) * 60 + (x * 7 + y * 13) % 37 + 120).astype(int)
        gap = np.zeros(v.shape, bool)
        gap[400:420, 600:620] = True
        return np.dstack([v, v // 2, 255 - v, np.full(v.shape, 255)]).astype(np.uint8), gap, None
    a = np.full((300, 400, 4), 255, np.uint8)  # a speckled floor beside a plain wall, the gap across the line between them
    a[..., :3] = 120
    a[:, :230, :3] = np.where(rng.random((300, 230, 1)) < 0.5, 60, 180)
    gap = np.zeros((300, 400), bool)
    gap[100:190, 180:290] = True
    return a, gap, None


@pytest.mark.parametrize(("kind", "want"), [(0, "007dde3a861fca84"), (1, "ce56afe486132e99"), (2, "72356f17a47b08a4"), (3, "97f5a43ae49eefd2")])
def test_fill_gap_gives_the_same_picture_as_before(kind, want):
    a, gap, src = frozen_picture(kind)
    assert digest(retouch.fill_gap(a, gap, src)) == want


def wall(dtype=np.float32):
    """Two plain colours with a soft slanted line between them, and a gap over the line."""
    y, x = np.mgrid[:300, :300]
    v = 1 / (1 + np.exp(-((x - 150) * 0.8 + (y - 150) * 0.6 + 14 * np.sin(y / 40.0)) / 6))
    a = np.dstack([0.35 + 0.3 * v, 0.55 + 0.25 * v, 0.9 + 0.05 * v, np.ones_like(v)]).astype(np.float32)
    return a if dtype == np.float32 else np.rint(a * np.iinfo(dtype).max).astype(dtype)


def hardest(a, gap):
    """The largest change from one pixel to the next in and round the gap, as a share of white."""
    a = a[..., :3].astype(np.float64) / (1 if a.dtype == np.float32 else np.iinfo(a.dtype).max)
    big = np.zeros(gap.shape)
    big[1:] = np.maximum(big[1:], np.abs(np.diff(a, axis=0)).max(2))
    big[:, 1:] = np.maximum(big[:, 1:], np.abs(np.diff(a, axis=1)).max(2))
    return big[gap].max()


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_no_step_shows_where_two_pieces_meet_in_a_smooth_place(dtype, monkeypatch):
    a = wall(dtype)
    b, gap = hole(a, x=110, y=100, w=80, h=90)
    out = retouch.fill_gap(b, gap)
    assert (out[~gap] == b[~gap]).all() and (out[gap][:, 3] == a[gap][:, 3]).all()
    monkeypatch.setattr(retouch, "_mended", lambda out, *rest: out)
    bare = retouch.fill_gap(b, gap)
    assert hardest(out, gap) < 0.6 * hardest(bare, gap)


def test_what_may_not_be_taken_does_not_colour_the_fill():
    a = np.zeros((120, 160, 4), np.uint8)
    a[...] = [100, 120, 140, 255]
    a[:, :70] = [104, 120, 140, 255]  # as smooth as the rest, but not allowed
    b, gap = hole(a, x=70, y=40, w=30, h=30)
    ok = np.zeros((120, 160), np.uint8)
    ok[:, 70:] = 1
    assert (retouch.fill_gap(b, gap, ok)[gap] == [100, 120, 140, 255]).all()


def evened(a, gap, start, hold, look):
    """What evening out adds, solved in one go from what it says: every change from a pixel of the gap to the next one as
    near as can be to the change where it was taken from (the mean of both, where both are in the gap)."""
    h, w = gap.shape
    ids = np.full((h, w), -1)
    ids[gap] = np.arange(gap.sum())
    ties, rows, want = [], [], []

    def change(p, q):
        inside = 0 <= q[0] < h and 0 <= q[1] < w
        return a[q][:3].astype(float) - a[p][:3] if inside and look[p] and look[q] and a[p][3] == a[q][3] else None

    for y, x in np.ndindex(h, w):
        for dy, dx in ((0, 1), (1, 0)):
            p, q = (y, x), (y + dy, x + dx)
            if q[0] >= h or q[1] >= w or not (gap[p] or gap[q]) or change(p, q) is None:
                continue
            s, t = divmod(int(start[p]), w), divmod(int(start[q]), w)
            told = [change(s, (s[0] + dy, s[1] + dx))] if gap[p] else []
            if gap[q] and t[0] >= dy and t[1] >= dx:
                told.append(change((t[0] - dy, t[1] - dx), t))
            told = [v for v in told if v is not None]
            if not told:
                continue
            row = np.zeros(gap.sum())
            if gap[q]:
                row[ids[q]] = 1
            if gap[p]:
                row[ids[p]] = -1
            ties.append(1.0)
            rows.append(row)
            want.append(np.mean(told, 0) - change(p, q))
    rows += list(np.eye(gap.sum()))
    ties += list(hold[gap] + 1e-9)
    want += [np.zeros(3)] * int(gap.sum())
    k = np.sqrt(ties)[:, None]
    out = np.zeros((h, w, 3))
    out[gap] = np.linalg.lstsq(np.array(rows) * k, np.array(want) * k, rcond=None)[0]
    return out


@pytest.mark.parametrize("kind", ["smooth", "held", "clear", "at the edge"])
def test_evening_out_agrees_with_its_definition(kind):
    r = np.random.default_rng(len(kind))
    h, w = 34, 41
    a = r.random((h, w, 4), np.float32)
    a[..., 3] = 1
    gap = np.zeros((h, w), bool)
    gap[(0 if kind == "at the edge" else 9):24, 12:(w if kind == "at the edge" else 30)] = True
    gap[15:18, 20:23] = False
    y, x = np.mgrid[:h, :w]
    start = (y * w + x).astype(np.int64)
    start[gap] = (r.integers(0, 6, (h, w)) * w + x)[gap]  # pieces from the rows at the top
    start[:, :20][gap[:, :20]] = ((y - 8).clip(0) * w + x)[:, :20][gap[:, :20]]
    hold = (r.random((h, w)) * 3 * (kind == "held")).astype(np.float32)
    look = np.ones((h, w), np.uint8)
    if kind == "clear":
        a[:, 25:, 3], look[24:, :16] = 0.5, 0
    got = pixport_native.retouch_even(a, gap.astype(np.uint8), start, hold, look)
    want = evened(a, gap, start, hold, look)
    assert abs(want).max() > 0.1 and np.abs(got - want).max() < 5e-4
    assert not got[~gap].any()


def test_evening_out_leaves_what_fits_and_what_is_held_alone():
    y, x = np.mgrid[:60, :80].astype(np.float32)
    a = np.dstack([x / 80, y / 60, x * 0 + 0.5, x * 0 + 1])
    gap = np.zeros((60, 80), bool)
    gap[20:40, 35:60] = True
    at = (np.arange(60)[:, None] * 80 + np.arange(80)).astype(np.int64)
    none, ones = np.zeros((60, 80), np.float32), np.ones((60, 80), np.uint8)
    assert not pixport_native.retouch_even(a, gap.astype(np.uint8), at, none, ones).any()
    dark = a.copy()
    dark[gap, :3] -= 0.2  # the slopes are right and the brightness is not
    at[gap] -= 30
    got = pixport_native.retouch_even(dark, gap.astype(np.uint8), at, none, ones)
    assert np.allclose(got[gap], 0.2, atol=1e-4)
    assert abs(pixport_native.retouch_even(dark, gap.astype(np.uint8), at, none + 1e6, ones)).max() < 1e-3
    assert not pixport_native.retouch_even(dark, gap.astype(np.uint8), at, none, ones * 0).any()
    dark[0, 0] = np.nan  # a broken pixel spoils nothing else
    at[30, 40] = 0
    assert np.isfinite(pixport_native.retouch_even(dark, gap.astype(np.uint8), at, none, ones)).all()
    with pytest.raises(ValueError):
        pixport_native.retouch_even(dark, gap.astype(np.uint8), at - 90, none, ones)


def test_a_large_gap_is_evened_out_all_the_way():
    n = 700
    a = np.full((n, n, 4), 0.6, np.float32)
    gap = np.zeros((n, n), bool)
    gap[20:-20, 20:-20] = True
    a[gap, :3] = 0.3
    at = np.zeros((n, n), np.int64) + 5 * n + 5
    got = pixport_native.retouch_even(a, gap.astype(np.uint8), at, np.zeros((n, n), np.float32), np.ones((n, n), np.uint8))
    assert np.allclose(got[gap], 0.3, atol=1e-3)


def test_rings_with_a_grain_go_on_through_the_gap():
    """With 8 seeds this gave 28.6 to 29.6 dB; before the edge of the gap looked at every place round it, 26.1 to 26.6."""
    h, w = 260, 300
    y, x = np.mgrid[:h, :w].astype(np.float32)
    v = 0.5 + 0.3 * np.sin(np.hypot(x - 150, y - 400) / 6) + 0.02 * np.random.default_rng(0).normal(0, 1, (h, w))
    a = np.dstack([v, v * 0.8, v * 0.6, np.ones_like(v)]).clip(0, 1).astype(np.float32)
    b, gap = hole(a, x=110, y=90, w=80, h=70)
    out = retouch.fill_gap(b, gap)
    assert -10 * np.log10(((out[gap] - a[gap])[:, :3] ** 2).mean()) > 28


@pytest.mark.parametrize(("soft", "seed"), [(2, 5), (4, 4), (2, 0)])
def test_nothing_strange_is_put_in_the_middle_of_a_plain_place(soft, seed):
    """A lawn with pale things lying at its side: they fit in with themselves, but nothing round the gap is pale. The first
    two put 293 and 473 pale pixels in the gap before there was a colour to expect; the third never did."""
    ndimage = pytest.importorskip("scipy.ndimage")
    y, x = np.mgrid[:300, :360]
    rng = np.random.default_rng(seed)
    grain = ndimage.gaussian_filter(rng.normal(0, 1, (300, 360)), soft)
    v = 0.45 + 0.15 * grain / ndimage.gaussian_filter(rng.normal(0, 1, (300, 360)), soft).std()
    a = np.dstack([v * 0.4, v, v * 0.3, np.ones_like(v)]).clip(0, 1).astype(np.float32)
    for k in range(6):
        a[np.hypot(x - rng.integers(240, 350), y - 25 - 50 * k) < 13, :3] = [0.8, 0.6, 0.5]
    b, gap = hole(a, x=130, y=100, w=90, h=80)
    assert not (retouch.fill_gap(b, gap)[gap][:, 0] > 0.6).any()


def test_the_colour_to_expect_is_what_is_round_the_gap():
    y, x = np.mgrid[:90, :120].astype(np.float32)
    a = np.dstack([x / 120, y / 90, np.full_like(x, 0.3), np.zeros_like(x), np.zeros_like(x)])
    gap = np.zeros((90, 120), bool)
    gap[30:60, 40:80] = True
    was = a.copy()
    a[gap] = 7.0
    got = retouch._expected(a, gap, ~gap)
    assert got.dtype == np.float32 and np.abs(got[gap] - was[gap][:, :3]).max() < 0.05  # a slope goes on through it
    ok = ~gap
    ok[:, 80:] = False
    a[:, 80:] = 9.0  # not to be used: not to be expected either
    assert retouch._expected(a, gap, ok)[gap].max() < 1


def test_the_fill_that_fits_best_is_kept(monkeypatch):
    a = stripes()
    b, gap = hole(a)
    real, sides = pixport_native.retouch_fill, []

    def fill(*args):
        sides.append(args[3])
        got = real(*args)
        if args[4] is None and args[3] != 13:  # all but one are spoilt
            got = got.copy()
            got[args[1] > 0] = 0
        return got
    monkeypatch.setattr(retouch.pixport_native, "retouch_fill", fill)
    out = retouch.fill_gap(b, gap)
    assert sorted(sides[:3]) == [9, 13, 17] and (out[gap] == a[gap]).all(1).mean() > 0.97


def test_a_hint_of_the_wrong_shape_is_refused_and_one_that_is_not_a_number_does_no_harm():
    x = np.random.default_rng(4).random((50, 50, 5), np.float32)
    gap = np.zeros((50, 50), np.uint8)
    gap[20:30, 20:30] = 1
    with pytest.raises(ValueError, match="hint"):
        pixport_native.retouch_fill(x, gap, 1 - gap, 7, None, 3, 0.1, True, np.zeros((50, 49, 3), np.float32), 0.1, 0.3)
    got = pixport_native.retouch_fill(x, gap, 1 - gap, 7, None, 3, 0.1, True, np.full((50, 50, 3), np.nan, np.float32), 0.1, 0.3)
    assert not gap.ravel()[got[gap > 0]].any()


def test_a_small_gap_in_a_large_picture_is_filled_from_what_is_near_it(monkeypatch):
    a = np.random.default_rng(8).integers(0, 256, (1300, 2600, 4), np.uint8)
    gap = np.zeros((1300, 2600), bool)
    gap[300:340, 900:960] = True
    real, sizes = pixport_native.retouch_fill, []

    def fill(*args):
        sizes.append(args[1].shape)
        return real(*args)
    monkeypatch.setattr(retouch.pixport_native, "retouch_fill", fill)
    out = retouch.fill_gap(a, gap)
    assert max(sizes) == (840, 1060)
    assert np.array_equal(out[~gap], a[~gap]) and not np.array_equal(out[gap], a[gap])
    part = (slice(0, 840), slice(400, 1460))
    assert np.array_equal(out[part], retouch.fill_gap(np.ascontiguousarray(a[part]), gap[part]))
    far = np.zeros((1300, 2600), bool)  # only what is far away may be used: then the whole picture is looked at
    far[1000:1100, 2300:2400] = True
    sizes.clear()
    out = retouch.fill_gap(a, gap, far)
    assert max(sizes) == (1300, 2600)
    allowed = {tuple(v) for v in a[far]}
    assert all(tuple(v) in allowed for v in out[gap][:200])


def rough(x, gap, n):
    """The mean change to the next row, and column, over n pixels to each side, straight from what it says."""
    h, w = gap.shape
    out = np.zeros((h, w, 2))
    for axis, (dy, dx) in enumerate(((1, 0), (0, 1))):
        a, b = x[:h - dy, :w - dx, :3].astype(float), x[dy:, dx:, :3].astype(float)
        change, sure = np.zeros((h, w)), np.zeros((h, w), bool)
        change[:h - dy, :w - dx] = abs(a - b).mean(2)
        sure[:h - dy, :w - dx] = ~(gap[:h - dy, :w - dx] | gap[dy:, dx:])
        for i in range(h):
            for j in range(w):
                box = slice(max(i - n, 0), i + n + 1), slice(max(j - n, 0), j + n + 1)
                if sure[box].any():
                    out[i, j, axis] = change[box][sure[box]].mean()
    return out


@pytest.mark.parametrize("h, w", [(1, 1), (1, 9), (9, 1), (40, 71), (17, 130)])
@pytest.mark.parametrize("share", [0, 0.3, 1])
def test_how_rough_a_place_is_agrees_with_its_definition(h, w, share):
    r = np.random.default_rng(h * w)
    x = r.random((h, w, 4), np.float32)
    gap = r.random((h, w)) < share
    got = pixport_native.retouch_rough(x, gap.astype(np.uint8), 4, 2.0)
    assert np.array_equal(got[..., :3], x[..., :3])
    assert np.allclose(got[..., 3:], 2 * rough(x, gap, 4), atol=1e-6)


def test_the_roughness_refuses_what_it_cannot_read():
    x = np.zeros((4, 5, 4), np.float32)
    with pytest.raises(ValueError):
        pixport_native.retouch_rough(x, np.zeros((5, 4), np.uint8), 4, 2.0)
    with pytest.raises(ValueError):
        pixport_native.retouch_rough(x, np.zeros((4, 5), np.uint8), 0, 2.0)


def pulled(a, gap, rough=None, look=None, smooth=0.01, tension=0.06, much=1.0):
    h, w = gap.shape
    rough = np.zeros((h, w), np.float32) if rough is None else rough
    look = np.ones((h, w), np.uint8) if look is None else look.astype(np.uint8)
    return pixport_native.retouch_plain(np.ascontiguousarray(a, np.float32), gap.astype(np.uint8), rough, look, smooth, tension, much)


def plate(v, solve, know, tension):
    """The surface that bends least, every bend and step written out in a table (least squares)."""
    ys, xs = np.nonzero(solve)
    at = {(y, x): k for k, (y, x) in enumerate(zip(ys, xs))}
    rows, want = [], []
    bends = [([(0, 0), (0, 1), (0, 2)], [1, -2, 1], 1), ([(0, 0), (1, 0), (2, 0)], [1, -2, 1], 1),
             ([(0, 0), (0, 1), (1, 0), (1, 1)], [1, -1, -1, 1], 2**0.5), ([(0, 0), (0, 1)], [-1, 1], tension), ([(0, 0), (1, 0)], [-1, 1], tension)]
    for places, share, weight in bends:
        for y, x in np.ndindex(solve.shape):
            here = [(y + a, x + b) for a, b in places]
            if any(q[0] >= solve.shape[0] or q[1] >= solve.shape[1] or not (solve[q] or know[q]) for q in here) or not any(solve[q] for q in here):
                continue
            row, r = np.zeros(len(ys)), 0.0
            for q, c in zip(here, share):
                if solve[q]:
                    row[at[q]] += c * weight
                else:
                    r -= c * weight * v[q]
            rows.append(row)
            want.append(r)
    out = v.astype(np.float64).copy()
    out[solve] = np.linalg.lstsq(np.array(rows), np.array(want), rcond=None)[0]
    return out


@pytest.mark.parametrize(("h", "w"), [(24, 31), (31, 24)])
def test_the_smoothest_way_through_a_gap_agrees_with_its_definition(h, w):
    y, x = np.mgrid[:h, :w] / 20
    a = np.dstack([0.3 + 0.2 * np.sin(x + y * y), 0.5 + 0.1 * x * y, 0.6 - 0.2 * np.cos(2 * y), np.ones((h, w))]).astype(np.float32)
    gap = np.zeros((h, w), bool)
    gap[6:16, 7:18] = gap[10:20, 12:15] = True
    rough = np.zeros((h, w), np.float32)
    rough[12:, 16:] = 1  # a rough corner, in the gap and out of it: neither changed nor looked at
    a[12:, 16:, :3] = 0
    a[gap, :3] = 0.45
    near = grown(gap, 2) & ~gap & (rough == 0)
    solve = gap & (rough == 0)
    got = pulled(a, gap, rough)
    assert not got[~solve].any()
    for c in range(3):
        exact = plate(a[..., c], solve, near, 0.06)
        assert exact[solve].min() > a[near, c].min() - 0.02 and exact[solve].max() < a[near, c].max() + 0.02
        assert np.abs((a[..., c] + got[..., c])[solve] - exact[solve]).max() < 1e-4
    assert np.abs(pulled(a, gap, rough, much=0.5) - got / 2).max() < 1e-6


def grown(m, n):
    """What lies within `n` pixels, corners too."""
    out = np.zeros_like(m)
    for y, x in np.argwhere(m):
        out[max(0, y - n) : y + n + 1, max(0, x - n) : x + n + 1] = True
    return out


def curved_sky(size=240):
    """A cloud's soft edge that bends, and a hole over the bend."""
    y, x = np.mgrid[:size, :size]
    v = 1 / (1 + np.exp((np.hypot(x - size * 0.9, y + size * 0.1) - size * 0.62) / (size / 40)))
    gap = np.zeros((size, size), bool)
    gap[size * 3 // 8 : size * 5 // 8, size * 3 // 10 : size * 6 // 10] = True
    return np.dstack([0.4 + 0.3 * v, 0.6 + 0.24 * v, 0.95 + 0.04 * v, np.ones_like(v)]).astype(np.float32), gap


def cloud_over_grass(seed):
    """A cloud's edge that comes down to the grass inside the hole: no copied piece fits there."""
    y, x = np.mgrid[:512, :512]
    blades = np.cumsum(np.random.default_rng(seed).normal(0, 1, (512, 512)), 0)
    blades = ((blades - blades.mean(0)) / blades.std(0))[..., None]
    v = 1 - 1 / (1 + np.exp(-(np.hypot(x - 300, (y - 220) * 1.6) - 120) / 6))[..., None]
    a = np.array([0.35, 0.55, 0.9]) + v * [0.3, 0.25, 0.05] + y[..., None] / 5120
    a[301:] = (np.array([0.2, 0.45, 0.15]) + blades * [0.05, 0.12, 0.04])[301:]
    gap = np.zeros((512, 512), bool)
    gap[250:312, 212:290] = True
    return np.dstack([a.clip(0, 1), np.ones((512, 512))]).astype(np.float32), gap


def test_a_soft_edge_that_bends_goes_on_above_a_rough_place(monkeypatch):
    before, now = [], []
    for seed in range(6):
        a, gap = cloud_over_grass(seed)
        sky = gap & (np.arange(512)[:, None] < 298)
        holed = a.copy()
        holed[gap] = 0
        monkeypatch.setattr(retouch, "PULLED", 0.5)
        o = retouch.fill_gap(holed, gap)
        monkeypatch.setattr(retouch, "PULLED", 0.0)
        p = retouch.fill_gap(holed, gap)
        now.append(float(((o - a)[sky] ** 2).mean()))
        before.append(float(((p - a)[sky] ** 2).mean()))
        assert np.array_equal(o[304:], p[304:])  # the grass is as it was filled
    assert np.mean(now) < 0.8 * np.mean(before), (before, now)


def test_what_fits_is_not_pulled(monkeypatch):
    a, gap = curved_sky(240)
    a[150:, :, :3] = np.random.default_rng(0).uniform(0.1, 0.5, (90, 240, 1))
    gap[:] = False
    gap[100:170, 70:150] = True
    holed = a.copy()
    holed[gap] = 0
    off = lambda: float(np.sqrt(((retouch.fill_gap(holed, gap) - a)[100:147, 70:150] ** 2).mean())) * 255
    now = off()
    monkeypatch.setattr(retouch, "PULLED", 0.0)
    assert now < off() + 0.4


def test_the_pull_keeps_the_grain_and_the_edge_of_the_gap():
    h, w = 400, 400  # large enough to be worked out on a smaller copy
    a = np.ones((h, w, 4), np.float32)
    a[..., :3] = (0.3 + np.arange(w) / 1000)[None, :, None]  # a slope, which a plate goes on exactly
    gap = np.zeros((h, w), bool)
    gap[150:250, 120:240] = True
    bump = np.zeros((h, w), np.float32)
    bump[gap] = (0.1 * np.sin(np.pi * np.arange(0.5, 100) / 100)[:, None] * np.sin(np.pi * np.arange(0.5, 120) / 120)).ravel()
    bad = a.copy()
    bad[..., :3] += bump[..., None]
    fine = np.zeros((h, w), np.float32)
    fine[gap] = np.where(np.indices((100, 120)).sum(0) % 2, 0.004, -0.004).ravel()  # a grain that is nothing on the small copy
    got = pulled(bad, gap)
    assert np.abs(got + bump[..., None]).max() < 0.012  # a tenth of the bump is left at most
    grained = bad.copy()
    grained[..., :3] += fine[..., None]
    assert np.abs(pulled(grained, gap) - got).max() < 1e-4
    parts = got[gap].reshape(100, 120, 3)
    assert max(np.abs(np.diff(parts, axis=k)).max() for k in (0, 1)) < 0.006
    assert np.abs(np.concatenate([parts[0], parts[-1], parts[:, 0], parts[:, -1]])).max() < 0.006  # nothing to see at the edge


def test_the_pull_leaves_alone_what_it_should():
    a, gap = curved_sky(120)
    a[gap, :3] = 0.2
    assert np.abs(pulled(a, gap)).max() > 0.1
    assert not pulled(a, gap, np.full(gap.shape, 0.01, np.float32)).any()  # not smooth enough
    assert not pulled(a, gap, look=gap).any()  # nothing round it may be looked at
    assert not pulled(a, np.zeros_like(gap)).any() and not pulled(a, np.ones_like(gap)).any()
    assert not pulled(a, gap, much=0.0).any()
    clear = a.copy()
    clear[~gap, 3] = 0.5
    assert not pulled(clear, gap).any()  # only what is as solid is compared
    few = np.zeros_like(gap)
    few[50:55, 50:55] = True
    assert not pulled(a, few).any()
    low = gap & (np.arange(120)[:, None] >= 60)  # what may not be looked at counts for nothing
    odd = a.copy()
    odd[:40, :, :3] = 9
    look = np.arange(120)[:, None] * np.ones(120) >= 40
    assert np.array_equal(pulled(a, low, look=look), pulled(odd, low, look=look))
    for wrong in ({"tension": -1.0}, {"tension": float("nan")}, {"much": 1.5}):
        with pytest.raises(ValueError):
            pulled(a, gap, **wrong)
    odd[45, 45, 0] = float("nan")
    assert np.isfinite(pulled(odd, gap)).all()


def test_the_pull_at_the_border_of_the_picture():
    for size in (400, 401):
        a, _ = curved_sky(size)
        gap = np.zeros(a.shape[:2], bool)
        gap[-90:, -110:] = True
        bad = a.copy()
        bad[gap, :3] += 0.05
        got = pulled(bad, gap)[gap]
        assert np.abs(got + 0.05).mean() < 0.02 and np.abs(got).max() < 0.3


@pytest.mark.parametrize("at", [0, 1, 2, 3])
def test_a_gap_that_does_not_line_up_with_the_small_copy(at):
    a = np.full((400, 400, 4), 0.5, np.float32)
    a[..., 3] = 1
    gap = np.zeros((400, 400), bool)
    gap[150 + at : 250, 120 + at : 241] = True
    a[gap, :3] = 0.6  # a block that is partly gap must not count as known
    assert np.abs(pulled(a, gap)[160:240, 130:230] + 0.1).max() < 1e-3


def test_a_part_that_hardly_touches_what_is_smooth_is_left_alone():
    a = np.ones((80, 80, 4), np.float32)
    a[..., :3] = 0.5
    gap = np.zeros((80, 80), bool)
    gap[20:60, 20:60] = True
    a[gap, :3] = 0.6
    rough = np.ones((80, 80), np.float32)
    rough[gap] = 0
    rough[10:20, 30:36] = 0  # six smooth pixels wide: too little to tell how the picture goes on
    assert not pulled(a, gap, rough).any()
    rough[10:20, 25:50] = 0
    assert np.abs(pulled(a, gap, rough)[gap] + 0.1).max() < 0.02
