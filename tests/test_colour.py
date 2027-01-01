"""pixport.colour: the nine copy formats against hand-worked strings, reading colours back, harmonies, Lab and
CIEDE2000 against published values, named colours. Each group has a control: a broken version must fail it."""

from fractions import Fraction

import numpy as np
import pytest

from pixport import colour
from pixport.colour import names

# Worked by hand from the definitions (exact fractions, then rounded half up):
#  (194, 65, 12): max 194 (red), min 12, d 182. Hue 60*53/182 = 17.4725; HSV s 100*182/194 = 93.814,
#    v 100*194/255 = 76.078; HSL l 100*206/510 = 40.392, s 100*182/206 = 88.350; CMYK k 100*61/255 = 23.922,
#    m 100*129/194 = 66.495, y 100*182/194 = 93.814; GLSL 0.76078, 0.25490, 0.04706.
#  (255, 0, 1): hue 60*(0-1)/255 = -0.235 -> 359.765 (CSS hsl rounds it to 360, which is 0).
#  (16, 3, 0): hue 60*3/16 = 11.25 exactly: half up 11.3 (Python's round gives 11.2); CMYK m 100*13/16 = 81.25
#    -> 81.3; v 100*16/255 = 6.275; l 100*16/510 = 3.137; GLSL 0.06275, 0.01176.
EXPECTED = {
    (194, 65, 12): {
        "rgb": "194, 65, 12", "hex": "#C2410C", "hsv": "(17.5°, 93.8%, 76.1%)", "hsl": "(17.5°, 88.3%, 40.4%)",
        "cmyk": "(0.0%, 66.5%, 93.8%, 23.9%)", "css_rgb": "rgb(194, 65, 12)", "css_hsl": "hsl(17, 88%, 40%)",
        "argb": "#FFC2410C", "glsl": "vec3(0.761, 0.255, 0.047)"},
    (255, 0, 1): {
        "rgb": "255, 0, 1", "hex": "#FF0001", "hsv": "(359.8°, 100.0%, 100.0%)", "hsl": "(359.8°, 100.0%, 50.0%)",
        "cmyk": "(0.0%, 100.0%, 99.6%, 0.0%)", "css_rgb": "rgb(255, 0, 1)", "css_hsl": "hsl(0, 100%, 50%)",
        "argb": "#FFFF0001", "glsl": "vec3(1.000, 0.000, 0.004)"},
    (16, 3, 0): {
        "rgb": "16, 3, 0", "hex": "#100300", "hsv": "(11.3°, 100.0%, 6.3%)", "hsl": "(11.3°, 100.0%, 3.1%)",
        "cmyk": "(0.0%, 81.3%, 100.0%, 93.7%)", "css_rgb": "rgb(16, 3, 0)", "css_hsl": "hsl(11, 100%, 3%)",
        "argb": "#FF100300", "glsl": "vec3(0.063, 0.012, 0.000)"},
    (0, 0, 0): {
        "rgb": "0, 0, 0", "hex": "#000000", "hsv": "(0.0°, 0.0%, 0.0%)", "hsl": "(0.0°, 0.0%, 0.0%)",
        "cmyk": "(0.0%, 0.0%, 0.0%, 100.0%)", "css_rgb": "rgb(0, 0, 0)", "css_hsl": "hsl(0, 0%, 0%)",
        "argb": "#FF000000", "glsl": "vec3(0.000, 0.000, 0.000)"},
    (255, 255, 255): {
        "rgb": "255, 255, 255", "hex": "#FFFFFF", "hsv": "(0.0°, 0.0%, 100.0%)", "hsl": "(0.0°, 0.0%, 100.0%)",
        "cmyk": "(0.0%, 0.0%, 0.0%, 0.0%)", "css_rgb": "rgb(255, 255, 255)", "css_hsl": "hsl(0, 0%, 100%)",
        "argb": "#FFFFFFFF", "glsl": "vec3(1.000, 1.000, 1.000)"},
}


def mismatches(fmt=colour.format) -> list:
    return [(rgb, key, fmt(rgb, key), want) for rgb, table in EXPECTED.items() for key, want in table.items()
            if fmt(rgb, key) != want]


def test_there_are_nine_formats_in_order():
    assert list(colour.FORMATS) == ["rgb", "hex", "hsv", "hsl", "cmyk", "css_rgb", "css_hsl", "argb", "glsl"]
    assert all(list(t) == list(colour.FORMATS) for t in EXPECTED.values())


@pytest.mark.parametrize("rgb", list(EXPECTED))
def test_each_format_is_the_hand_worked_string(rgb):
    assert colour.formats(rgb) == EXPECTED[rgb]


def test_control_pythons_round_half_to_even_fails_the_table(monkeypatch):
    """ChromaClick's rounding (round(), half to even, on floats): 11.25 became 11.2 and 81.25 81.2."""
    monkeypatch.setattr(colour, "half_up", lambda x, places=0: Fraction(round(float(x), places)).limit_denominator(10 ** 6))
    bad = mismatches()
    assert ("(11.2°, 100.0%, 6.3%)" in {m[2] for m in bad}) and len(bad) >= 2


def test_control_a_hue_not_turned_back_from_360_fails():
    """ChromaClick's CSS hsl() of (255, 0, 1) said hue 360."""
    def unwrapped(rgb, key):
        if key == "css_hsl":
            h, s, lt = colour.hsl(rgb)
            return f"hsl({int(colour.half_up(h))}, {int(colour.half_up(s))}%, {int(colour.half_up(lt))}%)"
        return colour.format(rgb, key)
    assert [m[:2] for m in mismatches(unwrapped)] == [((255, 0, 1), "css_hsl")]


def test_control_one_digit_off_fails():
    assert mismatches(lambda rgb, key: colour.format(rgb, key).replace("C2410C", "C2410D"))


def test_unknown_format_and_bad_colours_are_refused():
    with pytest.raises(KeyError):
        colour.format((1, 2, 3), "lab")
    for bad in [(256, 0, 0), (-1, 0, 0), (1, 2), (1.5, 2, 3), "red", None]:
        with pytest.raises(ValueError):
            colour.formats(bad)


# ---- reading back ----

@pytest.mark.parametrize("text, rgb", [
    ("#C2410C", (194, 65, 12)), ("c2410c", (194, 65, 12)), ("#fff", (255, 255, 255)), ("#FFC2410C", (194, 65, 12)),
    ("194, 65, 12", (194, 65, 12)), ("rgb(194, 65, 12)", (194, 65, 12)), ("rgba(194,65,12,0.5)", (194, 65, 12)),
    ("hsl(0, 100%, 50%)", (255, 0, 0)), ("hsl(120deg, 100%, 25%)", (0, 128, 0)), ("hsv(240, 100%, 100%)", (0, 0, 255)),
    ("(0.0°, 100.0%, 100.0%)", (255, 0, 0)), ("vec3(1.000, 0.502, 0.000)", (255, 128, 0)),
])
def test_parse_reads_the_formats(text, rgb):
    assert colour.parse(text) == rgb


@pytest.mark.parametrize("text", ["", "#12", "#12345", "red", "300, 0, 0", "rgb(1.5, 2, 3)", "hsl(1%, 2, 3)",
                                  "vec3(2, 0, 0)", "1, 2", "rgb(1, 2, 3, 4)"])
def test_parse_refuses_what_isnt_a_colour(text):
    with pytest.raises(ValueError):
        colour.parse(text)


def test_formats_read_back_to_the_colour():
    rng = np.random.default_rng(9)
    worst = {}
    for rgb in [tuple(int(v) for v in c) for c in rng.integers(0, 256, (600, 3))] + list(EXPECTED):
        for key, text in colour.formats(rgb).items():
            got = colour.parse("hsl" + text if key == "hsl" else text)  # the bracketed form alone is HSV
            worst[key] = max(worst.get(key, 0), max(abs(a - b) for a, b in zip(got, rgb)))
    # exact where the format holds every bit; HSV/HSL to a tenth and CSS hsl() to a whole percent lose a little
    assert {k: worst[k] for k in ("rgb", "hex", "css_rgb", "argb", "glsl")} == dict.fromkeys(
        ("rgb", "hex", "css_rgb", "argb", "glsl"), 0)
    assert worst["hsv"] <= 1 and worst["hsl"] <= 1 and worst["css_hsl"] <= 4 and worst["cmyk"] <= 1


# ---- harmonies ----

def test_harmonies_of_red_by_hand():
    # hue 0, s 100, v 100: +180 cyan; -30 is hue 330: (255, 0, 127.5 -> 128); v 80 -> 204, v 60 -> 153;
    # tints s 90 v 100 -> 255*0.1 = 25.5 -> 26, s 80 -> 51
    got = dict(colour.harmonies((255, 0, 0)))
    assert got["Complementary"] == [("+180°", (0, 255, 255))]
    assert got["Analogous"] == [("-30°", (255, 0, 128)), ("+30°", (255, 128, 0))]
    assert got["Triadic"] == [("-120°", (0, 0, 255)), ("+120°", (0, 255, 0))]
    assert got["Split-complementary"] == [("+150°", (0, 255, 128)), ("+210°", (0, 128, 255))]
    assert got["Tetradic"] == [("+90°", (128, 255, 0)), ("+180°", (0, 255, 255)), ("+270°", (128, 0, 255))]
    assert got["Shades"] == [("20% darker", (204, 0, 0)), ("40% darker", (153, 0, 0))]
    assert got["Tints"] == [("15% lighter", (255, 26, 26)), ("30% lighter", (255, 51, 51))]


def test_control_float_harmonies_miss_the_hand_worked_tint():
    """ChromaClick's float maths: m = 1.0 - 1.0 * 0.9 is 0.0999..., so the tint of red came out 25, not 26."""
    m = 1.0 - 1.0 * 0.9
    assert round(m * 255) == 25 != dict(colour.harmonies((255, 0, 0)))["Tints"][0][1][1]


# ---- Lab, CIEDE2000, contrast ----

def test_lab_of_known_colours():
    assert colour.lab((255, 255, 255)) == pytest.approx((100, 0, 0), abs=1e-9)
    assert colour.lab((255, 0, 0)) == pytest.approx((53.2408, 80.0925, 67.2032), abs=1e-3)
    assert colour.lab((0, 0, 0)) == pytest.approx((0, 0, 0), abs=1e-9)


# Sharma, Wu and Dalal (2005), "The CIEDE2000 color-difference formula: implementation notes, supplementary test
# data and mathematical observations", Table 1.
SHARMA = [
    ((50.0000, 2.6772, -79.7751), (50.0000, 0.0000, -82.7485), 2.0425),
    ((50.0000, 3.1571, -77.2803), (50.0000, 0.0000, -82.7485), 2.8615),
    ((50.0000, 2.8361, -74.0200), (50.0000, 0.0000, -82.7485), 3.4412),
    ((50.0000, 0.0000, 0.0000), (50.0000, -1.0000, 2.0000), 2.3669),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0009), 7.1792),
    ((50.0000, 2.5000, 0.0000), (73.0000, 25.0000, -18.0000), 27.1492),
    ((50.0000, 2.5000, 0.0000), (61.0000, -5.0000, 29.0000), 22.8977),
    ((50.0000, 2.5000, 0.0000), (56.0000, -27.0000, -3.0000), 31.9030),
    ((50.0000, 2.5000, 0.0000), (58.0000, 24.0000, 15.0000), 19.4535),
    ((50.0000, 2.5000, 0.0000), (50.0000, 3.1736, 0.5854), 1.0000),
    ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
    ((63.0109, -31.0961, -5.8663), (62.8187, -29.7946, -4.0864), 1.2630),
    ((61.2901, 3.7196, -5.3901), (61.4292, 2.2480, -4.9620), 1.8731),
    ((35.0831, -44.1164, 3.7933), (35.0232, -40.0716, 1.5901), 1.8645),
    ((22.7233, 20.0904, -46.6940), (23.0331, 14.9730, -42.5619), 2.0373),
    ((36.4612, 47.8580, 18.3852), (36.2715, 50.5065, 21.2231), 1.4146),
    ((90.8027, -2.0831, 1.4410), (91.1528, -1.6435, 0.0447), 1.4441),
    ((90.9257, -0.5406, -0.9208), (88.6381, -0.8985, -0.7239), 1.5381),
    ((6.7747, -0.2908, -2.4247), (5.8714, -0.0985, -2.2286), 0.6377),
    ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
]


@pytest.mark.parametrize("a, b, want", SHARMA)
def test_ciede2000_matches_the_published_test_data(a, b, want):
    assert colour.delta_e(a, b) == pytest.approx(want, abs=1e-4)
    assert colour.delta_e(b, a) == pytest.approx(want, abs=1e-4)  # it's symmetric


def test_control_plain_lab_distance_fails_the_published_data():
    """CIE76 (straight distance in Lab) is what CIEDE2000 corrects: it misses most rows of the table."""
    wrong = sum(abs(float(np.linalg.norm(np.subtract(a, b))) - want) > 1e-4 for a, b, want in SHARMA)
    assert wrong >= 15


def test_contrast():
    assert colour.contrast((0, 0, 0), (255, 255, 255)) == pytest.approx(21.0)
    assert colour.contrast((255, 255, 255), (255, 255, 255)) == pytest.approx(1.0)
    # #777777 on white is the classic just-under-4.5 grey: L = 0.18447, (1.05)/(0.23447) = 4.478
    assert colour.contrast((119, 119, 119), (255, 255, 255)) == pytest.approx(4.478, abs=1e-3)


# ---- named colours ----

def test_the_table_has_every_name():
    assert len(names.TABLE_NAMES) == 32502
    by = {}
    for s in names.TABLE_NAMES.sources:
        by[s] = by.get(s, 0) + 1
    assert by == {"css": 147, "xkcd": 946, "names": 31409}


def test_a_named_colour_is_its_own_nearest():
    got = names.nearest((255, 0, 0))
    assert got.hex == "#FF0000" and got.delta_e < 1e-9  # not quite 0 on every processor
    assert "red" in [n.name for n in names.named("#ff0000")]
    assert [n.name for n in names.named((0, 128, 128)) if n.source == "css"] == ["teal"]


def test_nearest_is_perceptual_not_rgb_distance():
    """Grey (128, 128, 128) between a bluish grey 32 away in RGB and a lighter grey 38 away: the eye sees the
    lighter grey as nearer (CIEDE2000), RGB distance picks the blue one (ChromaClick's way)."""
    table = names.Names([("bluish", "#8080a0", "t"), ("lighter grey", "#969696", "t")])
    q = (128, 128, 128)
    rgb_pick = min(table._rows, key=lambda r: sum((a - b) ** 2 for a, b in zip(colour.parse(r[1]), q)))[0]
    assert rgb_pick == "bluish"  # the control: RGB distance gets it wrong
    assert table.nearest(q).name == "lighter grey"
    assert colour.delta_e(colour.lab(q), colour.lab((150, 150, 150))) < colour.delta_e(colour.lab(q), colour.lab((128, 128, 160)))


def test_nearest_agrees_with_one_at_a_time():
    rng = np.random.default_rng(3)
    t = names.TABLE_NAMES
    for c in rng.integers(0, 256, (5, 3)):
        q = tuple(int(v) for v in c)
        got = t.nearest(q)
        ref = colour.lab(q)
        sample = rng.choice(len(t), 400, replace=False)
        assert all(colour.delta_e(ref, t.labs[i]) >= got.delta_e - 1e-9 for i in sample)
        assert got.delta_e == pytest.approx(colour.delta_e(ref, colour.lab(colour.parse(got.hex))), abs=1e-9)
    assert [n.delta_e for n in t.nearest((10, 20, 30), k=5)] == sorted(n.delta_e for n in t.nearest((10, 20, 30), k=5))


def test_search_goes_both_ways_and_keeps_names_made_of_hex_letters():
    table = names.Names([("Faded Rose", "#aa5555", "names"), ("Teal", "#008080", "css"), ("Bright", "#fade00", "names"),
                         ("Zürich Blue", "#248bcc", "names")])
    hits, n = table.search("fade")
    assert {h.name for h in hits} == {"Faded Rose", "Bright"} and n == 2
    # ChromaClick's rule, the control: a hex-looking word kept only names whose code starts with it
    chroma = [r[0] for r in table._rows if (("fade" in r[0].lower()) and r[1][1:].startswith("fade"))
              or ("fade" not in r[0].lower() and r[1][1:].startswith("fade"))]
    assert chroma == ["Bright"]
    assert [h.name for h in table.search("zurich")[0]] == ["Zürich Blue"]
    assert [h.name for h in table.search("#0080")[0]] == ["Teal"]
    first = table.search("rgb(0, 128, 129)")[0][0]
    assert first.name == "Teal" and 0 < first.delta_e < 1


def test_search_of_the_real_table():
    hits, n = names.search("teal")
    assert n > 50 and all("teal" in h.name.lower() for h in hits)
    hits, n = names.search("", limit=10)
    assert len(hits) == 10 and n == 32502


def test_the_quick_nearest_is_the_full_search(monkeypatch):
    rng = np.random.default_rng(20261124)
    t = names.TABLE_NAMES
    cols = [tuple(int(v) for v in c) for c in rng.integers(0, 256, (1000, 3))]
    assert all(t.nearest(c).delta_e == pytest.approx(t.nearest(c, exact=True).delta_e, abs=1e-12) for c in cols)
    # the control: with one candidate (plain Lab distance alone) it differs often
    monkeypatch.setattr(names, "CANDIDATES", 1)
    assert sum(t.nearest(c).delta_e > t.nearest(c, exact=True).delta_e + 1e-9 for c in cols[:200]) > 20


def test_colours_alone_dont_load_numpy():
    """import pixport and pixport.colour leave NumPy unloaded (its start-up commits about 32 MB of private memory per
    CPU thread through OpenBLAS); the control: pixport.read, a picture function, loads it."""
    import subprocess
    import sys
    code = ("import sys, pixport, pixport.colour as c; c.format((194, 65, 12), 'hsl'); a = 'numpy' in sys.modules; "
            "pixport.read; print(a, 'numpy' in sys.modules)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120)
    assert r.stdout.split() == ["False", "True"]
