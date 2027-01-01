"""The layered canvas: every blend mode against a NumPy one written apart from it, and what its layers do."""

from __future__ import annotations

import numpy as np
import pytest

from pixport import _accel

if not _accel.has("Canvas"):
    pytest.skip("needs pixport-native", allow_module_level=True)

import blend_reference as ref

from pixport.paint import Canvas

TYPE = {8: np.uint8, 16: np.uint16, 32: np.float32}
FULL = {8: 255, 16: 65535, 32: 1}


def picture(rng, h, w, bits):
    x = rng.random((h, w, 4))
    x[rng.random(x.shape) < 0.08] = 0  # plenty of the awkward values
    x[rng.random(x.shape) < 0.08] = 1
    return (x * FULL[bits] + (0.5 if bits != 32 else 0)).astype(TYPE[bits])


def multiplied(x):
    return np.concatenate([x[..., :3] * x[..., 3:], x[..., 3:]], -1)


def solid(c, rgba, w=8, h=8, **settings):
    n = c.add("pixels")
    c.put(n, 0, 0, np.tile(np.array(rgba, np.float32), (h, w, 1)))
    c.set(n, **settings)
    return n


def colour(c):
    return tuple(round(v, 4) for v in c.flat(0, 0, 1, 1)[0, 0].tolist())


@pytest.mark.parametrize("bits", [8, 16, 32])
@pytest.mark.parametrize("mode", list(ref.MODES))
def test_modes_match_their_formulas(mode, bits):
    rng = np.random.default_rng(len(mode) * bits)
    below, above = picture(rng, 130, 300, bits), picture(rng, 130, 300, bits)
    c = Canvas(300, 130, bits)
    for p in (below, above):
        n = c.add("pixels")
        c.put(n, 0, 0, p)
    c.set(n, mode=mode, opacity=0.7)
    got = multiplied(c.flat(0, 0, 300, 130).astype(np.float64))
    want = ref.composite(mode, below / float(FULL[bits]), above / float(FULL[bits]), float(np.float32(0.7)))
    off = np.abs(got - multiplied(want)).max()
    assert off < 1e-4, f"{off * 255:.3f} of 255"


@pytest.mark.parametrize("clipped", [False, True])
@pytest.mark.parametrize("mode", [*ref.PART, "multiply"])
def test_fill_and_opacity_mix_as_photoshop_mixes_them(mode, clipped):
    """Clipped, the layer goes over a base that is all there; the base then goes over nothing."""
    rng = np.random.default_rng(len(mode))
    below, above = picture(rng, 60, 300, 8), picture(rng, 60, 300, 8)
    if clipped:
        below[..., 3] = 255
    c = Canvas(300, 60, 8)
    for p in (below, above):
        n = c.add("pixels")
        c.put(n, 0, 0, p)
    c.set(n, mode=mode, opacity=0.7, fill=0.4, clipped=clipped)
    want = ref.composite(mode, below / 255.0, above / 255.0, 0.7, fill=0.4)
    off = np.abs(multiplied(c.flat(0, 0, 300, 60).astype(np.float64)) - multiplied(want)).max()
    assert off < 1e-3, f"{off * 255:.3f} of 255"  # 1e-3: vivid light and hard mix are steep


# colour below, colour above, what Photoshop 24.2 shows with 60 % opacity and with 60 % fill, of 255
SHOWN = {
    "color-dodge": [((60, 236, 207), (40, 186, 83), (66, 255, 255), (66, 255, 255)),
        ((170, 92, 119), (90, 28, 123), (216, 99, 168), (216, 99, 168)),
        ((110, 41, 167), (200, 217, 211), (208, 84, 255), (208, 84, 255))],
    "color-burn": [((60, 236, 207), (40, 186, 83), (0, 232, 174), (0, 232, 174)),
        ((170, 92, 119), (90, 28, 123), (116, 0, 58), (116, 0, 58)),
        ((110, 41, 167), (200, 217, 211), (88, 20, 157), (88, 20, 157))],
    "difference": [((60, 236, 207), (40, 186, 83), (36, 124, 157), (36, 124, 157)),
        ((170, 92, 119), (90, 28, 123), (116, 75, 45), (116, 75, 45)),
        ((110, 41, 167), (200, 217, 211), (10, 89, 40), (10, 89, 40))],
    "linear-dodge": [((60, 236, 207), (40, 186, 83), (84, 247, 236), (84, 255, 255)),
        ((170, 92, 119), (90, 28, 123), (221, 109, 193), (224, 109, 193)),
        ((110, 41, 167), (200, 217, 211), (197, 169, 220), (230, 171, 255))],
    "linear-burn": [((60, 236, 207), (40, 186, 83), (24, 195, 104), (0, 195, 104)),
        ((170, 92, 119), (90, 28, 123), (71, 37, 48), (71, 0, 40)),
        ((110, 41, 167), (200, 217, 211), (77, 18, 141), (77, 18, 141))],
    "vivid-light": [((60, 236, 207), (40, 186, 83), (24, 247, 191), (0, 255, 194)),
        ((170, 92, 119), (90, 28, 123), (148, 37, 115), (151, 0, 116)),
        ((110, 41, 167), (200, 217, 211), (197, 99, 220), (167, 71, 255))],
    "linear-light": [((60, 236, 207), (40, 186, 83), (24, 247, 153), (0, 255, 153)),
        ((170, 92, 119), (90, 28, 123), (124, 37, 113), (124, 0, 113)),
        ((110, 41, 167), (200, 217, 211), (196, 148, 220), (196, 147, 255))],
    "hard-mix": [((60, 236, 207), (40, 186, 83), (24, 247, 236), (0, 255, 255)),
        ((170, 92, 119), (90, 28, 123), (221, 37, 48), (178, 0, 99)),
        ((110, 41, 167), (200, 217, 211), (197, 169, 220), (191, 45, 255))],
}


@pytest.mark.parametrize("mode", list(SHOWN))
def test_part_transparent_colours_as_photoshop_shows_them(mode):
    for below, above, by_opacity, by_fill in SHOWN[mode]:
        for want, how in ((by_opacity, {"opacity": 0.6}), (by_fill, {"fill": 0.6})):
            c = Canvas(8, 8, 32)
            solid(c, (*(v / 255 for v in below), 1))
            solid(c, (*(v / 255 for v in above), 1), mode=mode, **how)
            got = [round(v * 255) for v in colour(c)[:3]]
            assert max(abs(a - b) for a, b in zip(got, want)) <= 3, (how, below, above, got, want)


def test_the_screen_shows_what_is_saved():
    rng = np.random.default_rng(1)
    c = Canvas(700, 500, 8)
    for mode in ("normal", "multiply", "screen"):
        n = c.add("pixels")
        c.put(n, 0, 0, picture(rng, 500, 700, 8))
        c.set(n, mode=mode)
    out = np.zeros((500, 700, 4), np.uint8)
    c.show(0, 0, 0, out)
    want = np.floor(multiplied(c.flat(0, 0, 700, 500)) * 255 + 0.5)[..., [2, 1, 0, 3]]
    assert np.abs(out.astype(int) - want).max() <= 1  # 1: multiplied again here from the divided values
    assert (out != want).mean() < 1e-3


def test_a_picture_with_a_border_and_rows_set_apart():
    c = Canvas(10, 10, 32)
    solid(c, (1, 0.5, 0, 1), 10, 10)
    whole = np.full((14, 20, 4), 7, np.uint8)
    c.show(0, -2, -2, whole[:, :14])  # two pixels of nothing round the picture, in a wider array
    assert (whole[:, 14:] == 7).all() and (whole[:2, :14] == 0).all() and (whole[2:12, 12:14] == 0).all()
    assert (whole[2:12, 2:12] == (0, 128, 255, 255)).all()


def test_what_goes_in_comes_out():
    rng = np.random.default_rng(2)
    for bits in (8, 16, 32):
        c = Canvas(600, 400, bits)
        n = c.add("pixels")
        p = picture(rng, 300, 520, bits)
        c.put(n, -100, 70, p)
        assert (c.get(n, -100, 70, 520, 300) == p).all()
        assert (c.get(n, -101, 70, 1, 300) == 0).all()
        c.set_mask(n, 1.0)
        m = p[..., :1].copy()
        c.put(n, 5, 5, m, mask=True)
        assert (c.get(n, 5, 5, 520, 300, mask=True) == m).all()
        assert (c.get(n, 0, 0, 5, 5, mask=True) == FULL[bits]).all()
        c.shift(n, 13, -9)
        assert (c.get(n, -87, 61, 520, 300) == p).all()
        assert (c.get(n, 18, -4, 520, 300, mask=True) == m).all()


def test_a_group_by_itself_and_one_that_passes_through():
    for through, want in ((False, (0.5, 0.0, 0.0, 1.0)), (True, (0.25, 0.0, 0.0, 1.0))):
        c = Canvas(8, 8, 32)
        solid(c, (0.5, 0.5, 0.5, 1))
        g = c.add("pass" if through else "group")
        n = c.add("fill", (0.5, 0.0, 0.0, 1.0), group=g)
        c.set(n, mode="multiply")  # alone in its group it has nothing to multiply with
        assert colour(c) == want
        c.set(g, opacity=0.5)
        assert colour(c) == tuple(round((a + b) / 2, 4) for a, b in zip(want, (0.5, 0.5, 0.5, 1.0)))


def test_clipped_layers_stay_inside_the_one_they_are_on():
    c = Canvas(8, 8, 32)
    solid(c, (0, 0, 1, 1))
    solid(c, (1, 0, 0, 1), 4, 8)  # the left half
    top = solid(c, (0, 1, 0, 1), clipped=True)
    assert c.flat(0, 0, 8, 1)[0].round(3).tolist() == [[0, 1, 0, 1]] * 4 + [[0, 0, 1, 1]] * 4
    c.set(top, clipped=False)
    assert c.flat(0, 0, 8, 1)[0].round(3).tolist() == [[0, 1, 0, 1]] * 8


def test_adjustments():
    c = Canvas(8, 8, 32)
    solid(c, (0.2, 0.4, 0.6, 1))
    invert = np.tile(np.linspace(1, 0, Canvas.TABLE, dtype=np.float32), (3, 1))
    a = c.add("tables", invert)
    assert colour(c) == (0.8, 0.6, 0.4, 1.0)
    c.set(a, opacity=0.5)
    assert colour(c) == (0.5, 0.5, 0.5, 1.0)
    c.remove(a)
    a = c.add("matrix", [0, 0, 1, 0, 0, 1, 0, 0.1, 1, 0, 0, 0])
    assert colour(c) == (0.6, 0.5, 0.2, 1.0)
    c.remove(a)
    a = c.add("hsl", (1 / 3, 0.0, 0.0))  # blue to red
    assert colour(c) == (0.6, 0.2, 0.4, 1.0)
    c.set_values(a, "hsl", (0.0, -1.0, 0.0))
    assert colour(c) == (0.4, 0.4, 0.4, 1.0)
    c.set_values(a, "hsl", (0.0, 0.0, 0.5))
    assert colour(c) == (0.6, 0.7, 0.8, 1.0)
    with pytest.raises(ValueError, match="stays what it is"):
        c.set_values(a, "fill", (0, 0, 0, 1))


def test_a_cube_and_a_matrix_with_tables():
    rng = np.random.default_rng(3)
    p = picture(rng, 60, 90, 32)
    p[..., 3] = 1
    c = Canvas(90, 60, 32)
    c.put(c.add("pixels"), 0, 0, p)
    steps = np.linspace(0, 1, 9, dtype=np.float32)
    b, g, r = np.meshgrid(steps, steps, steps, indexing="ij")
    m = np.array([[0.2, 0.5, 0.3], [0.9, 0, 0.1], [0, 0.3, 0.6]], np.float32)  # what is linear comes out exactly
    a = c.add("cube", np.ascontiguousarray(np.stack([r, g, b], -1) @ m.T))
    assert np.abs(c.flat(0, 0, 90, 60)[..., :3] - p[..., :3] @ m.T).max() < 1e-6
    c.set_values(a, "cube", np.ascontiguousarray(np.stack([r, g, b], -1) ** 2))  # greys go along the diagonal
    grey = np.tile(np.linspace(0, 1, 90, dtype=np.float32)[None, :, None], (60, 1, 4))
    grey[..., 3] = 1
    c.put(c.layers()[0]["id"], 0, 0, grey)
    got = c.flat(0, 0, 90, 60)
    assert (got[..., 0] == got[..., 1]).all() and np.abs(got[0, :, 0] - np.interp(grey[0, :, 0], steps, steps ** 2)).max() < 1e-6
    c.remove(a)
    c.put(c.layers()[0]["id"], 0, 0, p)
    grey = [0.3, 0.59, 0.11, 0] * 3  # black and white at half brightness
    half = np.tile((np.linspace(0, 1, Canvas.TABLE) >= 0.5).astype(np.float32), (3, 1))
    c.add("mapped", (grey, half))
    got, y = c.flat(0, 0, 90, 60)[..., 0], p[..., :3] @ np.array(grey[:3], np.float32)
    sure = np.abs(y - 0.5) > 1e-3
    assert (got[sure] == (y >= 0.5)[sure]).all() and 0.2 < got.mean() < 0.8


def test_strokes_keep_to_the_selection_and_the_mask_can_be_painted():
    c = Canvas(100, 100, 8)
    n = solid8(c, (255, 255, 255, 255))
    half = np.zeros((100, 50), np.float32)
    half[:] = 1
    c.select(half)
    c.stroke(n, 40, (0.0, 0.0, 0.0), hardness=1.0)
    assert c.stroke_to([(50, 50, 1.0)]) == (29, 29, 42, 42)
    c.stroke_end()
    row = c.get(n, 0, 50, 100, 1)[0, :, 0]
    assert (row[31:50] == 0).all() and (row[50:] == 255).all() and (row[:29] == 255).all()
    c.select(None)
    c.set_mask(n, 1.0)
    c.stroke(n, 40, does="erase", mask=True, hardness=1.0)
    c.stroke_to([(50, 50, 1.0)])
    assert c.flat(50, 50, 1, 1)[0, 0, 3] == 0 and c.flat(5, 5, 1, 1)[0, 0, 3] == 1
    assert c.get(n, 60, 50, 1, 1)[0, 0, 3] == 255  # the pixels themselves are still there


def solid8(c, rgba):
    n = c.add("pixels")
    c.put(n, 0, 0, np.tile(np.array(rgba, np.uint8), (c.height, c.width, 1)))
    return n


def test_fills_and_pixels_go_in_through_the_selection():
    rng = np.random.default_rng(5)
    for bits in (8, 16, 32):
        c = Canvas(300, 200, bits)
        n = c.add("pixels")
        old, new = picture(rng, 200, 300, bits), picture(rng, 200, 300, bits)
        sel = rng.random((200, 300)).astype(np.float32)
        sel[:40] = 0
        sel[40:80] = 1
        c.put(n, 0, 0, old)
        c.select(sel)
        a, b = old / float(FULL[bits]), new / float(FULL[bits])
        for does in ("normal", "multiply", "replace"):
            c.put(n, 0, 0, old)
            c.mix(n, 0, 0, new, opacity=0.5 if does != "replace" else 1.0, does=does)
            got = c.get(n, 0, 0, 300, 200) / float(FULL[bits])
            assert (c.get(n, 0, 0, 300, 40) == old[:40]).all()
            if does == "replace":
                assert (c.get(n, 0, 40, 300, 40) == new[40:80]).all()
                want = multiplied(a) + (multiplied(b) - multiplied(a)) * sel[..., None]
            else:
                b2 = b.copy()
                b2[..., 3] *= sel * 0.5
                want = multiplied(ref.composite(does, a, b2, 1.0))
            assert np.abs(multiplied(got) - want).max() < (1.1 / 255 if bits == 8 else 2e-4)
        c.put(n, 0, 0, old)
        c.flood(n, (1.0, 0.0, 0.5), 10, 50, 100, 20)
        got = c.get(n, 10, 50, 100, 20) / float(FULL[bits])
        assert np.abs(got - (1, 0, 0.5, 1)).max() < 0.5 / min(FULL[bits], 254) + 1e-6
        assert (c.get(n, 110, 50, 100, 20) == old[50:70, 110:210]).all()
        c.select(None)
        c.flood(n, (0, 0, 0), 0, 0, 300, 200, does="erase", opacity=1.0)
        assert (c.get(n, 0, 0, 300, 200)[..., 3] == 0).all()


def test_a_clone_takes_what_was_there_when_it_began():
    c = Canvas(200, 100, 8)
    n = solid8(c, (0, 0, 255, 255))
    c.put(n, 0, 0, np.full((100, 50, 4), 255, np.uint8))  # white on the left
    c.stroke(n, 20, hardness=1.0, clone=(n, -60, 0))
    c.stroke_to([(100, 50, 1.0), (105, 50, 1.0)])
    assert c.get(n, 100, 50, 1, 1)[0, 0].tolist() == [255] * 4
    assert c.get(n, 112, 50, 1, 1)[0, 0].tolist() == [0, 0, 255, 255]  # 112 - 60 is blue
    assert c.covered(100, 50, 1, 1)[0, 0, 0] == 1 and c.covered(150, 50, 1, 1)[0, 0, 0] == 0
    other = c.add("pixels")
    c.stroke(other, 20, hardness=1.0, clone=(n, 500, 0))  # from outside the picture: nothing
    c.stroke_to([(20, 50, 1.0)])
    assert c.get(other, 0, 0, 200, 100).max() == 0


def test_copies_sizes_and_stamps():
    c = Canvas(100, 100, 32)
    g = c.add("group")
    n = c.add("pixels", group=g)
    c.put(n, 10, 10, np.ones((5, 5, 4), np.float32))
    c.set_mask(n, 1.0)
    stamp = c.layers()[0]["layers"][0]["stamp"]
    c.step("Copy")
    g2 = c.copy(g)
    one, two = c.layers()
    assert (one["id"], two["id"]) == (g, g2) and two["layers"][0]["id"] not in (g, n)
    assert two["layers"][0]["stamp"] == stamp  # the same pixels
    c.step("Crop")
    c.resize(50, 40, -8, -9)
    inner = c.layers()[0]["layers"][0]
    assert (c.width, c.height, inner["at"], inner["mask_at"], inner["stamp"]) == (50, 40, (-8, -9), (-8, -9), stamp)
    assert c.flat(2, 1, 5, 5)[..., 3].min() == 1 and c.flat(0, 0, 50, 40)[..., 3].sum() == 25
    c.step("Dot")
    c.put(n, 0, 0, np.ones((1, 1, 4), np.float32))
    assert c.layers()[0]["layers"][0]["stamp"] != stamp
    c.undo()
    assert c.layers()[0]["layers"][0]["stamp"] == stamp
    c.undo()
    assert (c.width, c.height) == (100, 100) and c.flat(10, 10, 5, 5)[..., 3].min() == 1
    c.undo()
    assert len(c.layers()) == 1


def test_some_layers_by_themselves():
    c = Canvas(8, 8, 32)
    a, b, d = solid(c, (1, 0, 0, 1)), solid(c, (0, 1, 0, 0.5)), solid(c, (0, 0, 1, 1))
    assert c.flat(0, 0, 1, 1, only=[a, b])[0, 0].tolist() == [0.5, 0.5, 0, 1]
    assert c.flat(0, 0, 1, 1, only=[b])[0, 0].tolist() == [0, 1, 0, 0.5]
    g = c.add("group")
    c.put_at(a, 0, g)
    with pytest.raises(ValueError, match="side by side"):
        c.flat(0, 0, 1, 1, only=[a, d])
    assert c.flat(0, 0, 1, 1, only=[a])[0, 0].tolist() == [1, 0, 0, 1]


def test_a_look_changes_the_screen_only():
    c = Canvas(8, 8, 32)
    n = solid(c, (0.25, 0.5, 1, 0.5))
    out = np.zeros((1, 1, 4), np.uint8)
    c.show(0, 0, 0, out)
    assert out[0, 0].tolist() == [128, 64, 32, 128]
    c.look("tables", np.tile(np.linspace(1, 0, Canvas.TABLE, dtype=np.float32), (3, 1)))
    c.show(0, 0, 0, out)
    assert out[0, 0].tolist() == [0, 64, 96, 128] and c.flat(0, 0, 1, 1)[0, 0].tolist() == [0.25, 0.5, 1, 0.5]
    c.look()
    c.show(0, 0, 0, out)
    assert out[0, 0].tolist() == [128, 64, 32, 128]
    for wrong in ("fill", "pixels"):
        with pytest.raises(ValueError):
            c.look(wrong, (0, 0, 0, 1))
    assert c.layers()[0]["id"] == n


def test_clear():
    c = Canvas(300, 300, 8)
    n = solid8(c, (1, 2, 3, 255))
    out = np.zeros((300, 300, 4), np.uint8)
    c.show(0, 0, 0, out)
    c.step("Clear")
    c.clear(n)
    c.show(0, 0, 0, out)
    assert c.bounds(n) is None and out.max() == 0 and c.bytes()[0] == 0
    c.undo()
    c.show(0, 0, 0, out)
    assert (out == (3, 2, 1, 255)).all()


def test_a_snapshot_is_read_on_another_thread_while_the_canvas_changes():
    import threading
    c = Canvas(700, 600, 8)
    n = c.add("pixels")
    rng = np.random.default_rng(3)
    c.put(n, 0, 0, rng.integers(0, 256, (600, 700, 4), np.uint8))
    c.step("a step")
    was, held = c.flat(0, 0, 700, 600), c.bytes()[0]
    s = c.snapshot()
    assert s.steps() == ([], []) and s.bytes()[0] == held and s.layers()[0]["stamp"] == c.layers()[0]["stamp"]
    wrong = []

    def read():
        for _ in range(12):
            wrong.append(not (s.flat(0, 0, 700, 600) == was).all())
    t = threading.Thread(target=read)
    t.start()
    while t.is_alive():
        c.stroke(n, 60, (1, 0, 0))
        c.stroke_to([tuple(rng.random(2) * 600) + (1.0,) for _ in range(5)])
        c.stroke_end()
    t.join()
    assert len(wrong) == 12 and not any(wrong)
    assert (c.flat(0, 0, 700, 600) != was).any()
    m = s.add("pixels")
    assert m != n and c.add("pixels") is not None


def test_steps():
    c = Canvas(8, 8, 32)
    c.step("New layer")
    n = solid(c, (1, 0, 0, 1))
    c.step("Rename")
    c.set(n, name="Red", note="kept with it")
    c.step("Remove")
    c.remove(n)
    assert (c.layers(), c.steps()) == ([], (["New layer", "Rename", "Remove"], []))
    assert c.undo() == "Remove" and c.layers()[0]["name"] == "Red" and colour(c) == (1, 0, 0, 1)
    assert c.undo() == "Rename" and c.layers()[0]["note"] == ""
    assert c.undo() == "New layer" and c.undo() is None and c.layers() == []
    assert [c.redo() for _ in range(4)] == ["New layer", "Rename", "Remove", None]


@pytest.mark.parametrize("wrong", [
    lambda c, n: Canvas(0, 5),
    lambda c, n: Canvas(5, 300001),
    lambda c, n: Canvas(5, 5, 12),
    lambda c, n: c.add("paint"),
    lambda c, n: c.add("fill"),
    lambda c, n: c.add("fill", (0, 0, 0, 2)),
    lambda c, n: c.add("matrix", [float("nan")] * 12),
    lambda c, n: c.add("tables", np.zeros((3, 5), np.float32)),
    lambda c, n: c.add("cube", np.zeros((3, 3, 4, 3), np.float32)),
    lambda c, n: c.add("cube", np.zeros((1, 1, 1, 3), np.float32)),
    lambda c, n: c.add("mapped", ([0] * 11, np.zeros((3, 4097), np.float32))),
    lambda c, n: c.add("pixels", group=n),
    lambda c, n: c.set(99, opacity=1),
    lambda c, n: c.set(n, opacity=1.5),
    lambda c, n: c.set(n, opacity=float("nan")),
    lambda c, n: c.set(n, mode="nope"),
    lambda c, n: c.set(n, through=True),
    lambda c, n: c.put(n, 0, 0, np.full((2, 2, 4), np.inf, np.float32)),
    lambda c, n: c.put(n, 0, 0, np.zeros((2, 2, 1), np.float32), mask=True),
    lambda c, n: c.put(n, 2**62, 0, np.zeros((2, 2, 4), np.float32)),
    lambda c, n: c.get(n, 0, 0, 0, 5),
    lambda c, n: c.get(n, 0, 0, 2**40, 5),
    lambda c, n: c.stroke_to([(0, 0, 1)]),
    lambda c, n: c.stroke(n, float("nan")),
    lambda c, n: c.stroke(n, 10, opacity=2),
    lambda c, n: c.select(np.full((2, 2), 2, np.float32)),
    lambda c, n: c.flood(n, (0, 0, 0), 0, 0, 0, 1),
    lambda c, n: c.mix(n, 0, 0, np.full((2, 2, 4), np.nan, np.float32)),
    lambda c, n: c.mix(n, 0, 0, np.zeros((2, 2, 4), np.float32), does="nope"),
    lambda c, n: c.stroke(n, 5, clone=(99, 0, 0)),
    lambda c, n: c.covered(0, 0, 5, 5),
    lambda c, n: c.resize(0, 5),
    lambda c, n: c.show(99, 0, 0, np.zeros((2, 2, 4), np.uint8)),
])
def test_wrong_values_are_refused_and_change_nothing(wrong):
    c = Canvas(8, 8, 32)
    n = solid(c, (1, 0, 0, 1))
    before = c.layers()
    with pytest.raises(ValueError):
        wrong(c, n)
    assert c.layers() == before and colour(c) == (1, 0, 0, 1)


def test_wrong_arrays_are_refused():
    c = Canvas(8, 8, 8)
    n = c.add("pixels")
    for p in (np.zeros((2, 2, 4), np.float32), np.zeros((2, 2, 3), np.uint8), np.zeros((4, 4, 4), np.uint8)[:, ::2], [1]):
        with pytest.raises(TypeError):
            c.put(n, 0, 0, p)
    for out in (np.zeros((4, 4, 3), np.uint8), np.zeros((4, 4, 4), np.uint8)[:, ::2], np.zeros((4, 4, 4), np.uint8)[::-1]):
        with pytest.raises(TypeError):
            c.show(0, 0, 0, out)


# ---- a pen that leans


def canvas(w, h):
    c = Canvas(w, h, 8)
    return c, solid8(c, (255, 255, 255, 255))


def leaning(lean, size=40, hardness=1.0, points=((100, 100, 1.0),)):
    c, n = canvas(200, 200)
    c.stroke(n, size, (0.0, 0.0, 0.0), hardness=hardness)
    c.stroke_to(list(points), lean)
    out = np.array(c.covered(0, 0, 200, 200))[..., 0]
    c.stroke_end()
    return out


@pytest.mark.parametrize("lean", [(1, 0), (0, 1), (0.5, 0), (-0.6, 0.8), (0.3, -0.4), (9, 0)])
def test_a_leaning_pen_marks_an_ellipse_the_way_it_leans(lean):
    """Against the ellipse itself: every pixel's middle, and its edge no wider than a round dab's."""
    flat = min(np.hypot(*lean), 1)
    long, (ux, uy) = 1 + 2 * flat, np.array(lean) / np.hypot(*lean)
    y, x = np.mgrid[0:200, 0:200] + 0.5 - 100
    far = np.hypot((x * ux + y * uy) / long, y * ux - x * uy)
    got = leaning(lean)
    inside, outside = far < 20 - 1.2, far > 20 + 1.2
    assert (got[inside] > 0.999).all() and (got[outside] < 0.001).all()
    assert got.sum() == pytest.approx(np.pi * 20 * 20 * long, rel=0.01)
    soft = ((got > 0.01) & (got < 0.99)).sum()
    around = np.pi * (3 * (20 + 20 * long) - np.sqrt((60 + 20 * long) * (20 + 60 * long)))  # Ramanujan's
    assert soft < around * 1.5
    # the controls: upright it is round, and the mark of another direction is another
    assert np.abs(got - leaning((0, 0))).max() > 0.9 and np.abs(got - leaning((lean[1], -lean[0]))).max() > 0.9


def test_an_upright_pen_marks_what_it_always_did():
    c, n = canvas(200, 200)
    c.stroke(n, 33, (0.2, 0.4, 0.6), hardness=0.4, flow=0.7)
    c.stroke_to([(60.3, 70.1, 1.0), (140.2, 120.9, 0.5)])
    was = np.array(c.covered(0, 0, 200, 200))
    c.stroke_end()
    c, n = canvas(200, 200)
    c.stroke(n, 33, (0.2, 0.4, 0.6), hardness=0.4, flow=0.7)
    c.stroke_to([(60.3, 70.1, 1.0), (140.2, 120.9, 0.5)], (0.0, 0.0))
    assert np.array_equal(was, np.array(c.covered(0, 0, 200, 200)))


def test_a_soft_leaning_dab_is_soft_all_the_way_and_the_lean_changes_along_a_stroke():
    got = leaning((1, 0), hardness=0.0)
    for k in (0.25, 0.5, 0.75):
        assert got[100, 100 + round(60 * k)] == pytest.approx(got[100 + round(20 * k), 100], abs=0.04)
    c, n = canvas(300, 200)
    c.stroke(n, 20, (0.0, 0.0, 0.0), hardness=1.0)
    c.stroke_to([(60, 100, 1.0)], (0, 0))
    c.stroke_to([(240, 100, 1.0)], (0, 1))
    tall = (np.array(c.covered(0, 0, 300, 200))[..., 0] > 0.5).sum(0)
    assert tall[60] == pytest.approx(20, abs=2) and tall[150] == pytest.approx(40, abs=3) and tall[238] == pytest.approx(60, abs=3)
    assert (np.diff(tall[62:238].astype(int)) >= -1).all()


def test_a_lean_that_is_no_number_is_refused():
    c, n = canvas(20, 20)
    c.stroke(n, 5)
    with pytest.raises(ValueError):
        c.stroke_to([(5, 5, 1.0)], (float("nan"), 0))
