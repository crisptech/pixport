"""Colour maths for one colour at a time: the copy formats a colour picker offers, harmonies, CIE Lab and the
CIEDE2000 difference, WCAG contrast, and reading a colour typed in any of those forms. Named colours, with the
perceptually nearest name, are in ``pixport.colour.names``.

    from pixport import colour
    colour.formats((194, 65, 12))      # {"rgb": "194, 65, 12", "hex": "#C2410C", ..., "glsl": "vec3(0.761, ...)"}
    colour.parse("hsl(21, 88%, 40%)")  # (192, 75, 12)
    colour.harmonies((194, 65, 12))    # [("Complementary", [("+180", (12, 141, 194))]), ...]

Colours are sRGB triples of ints 0 to 255. The maths is done in exact fractions, and every number shown is
rounded half up from the exact value (never rounded twice), so a format's string is the same on every machine.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction

RGB = tuple[int, int, int]

# The nine copy formats, in the order they're shown: key -> label.
FORMATS = {
    "rgb": "RGB",
    "hex": "HEX",
    "hsv": "HSV",
    "hsl": "HSL",
    "cmyk": "CMYK",
    "css_rgb": "CSS rgb()",
    "css_hsl": "CSS hsl()",
    "argb": "Android ARGB",
    "glsl": "GLSL vec3",
}


def rgb_of(value) -> RGB:
    """(r, g, b) as ints 0 to 255; a ValueError for anything else."""
    try:
        r, g, b = (int(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(f"not an (r, g, b) colour: {value!r}") from None
    if not all(0 <= v <= 255 for v in (r, g, b)) or any(int(v) != v for v in value):
        raise ValueError(f"not an (r, g, b) colour: {value!r}")
    return r, g, b


def half_up(x, places: int = 0) -> Fraction:
    """x rounded half away from zero (as people round, not Python's half to even), exactly."""
    q = Fraction(10) ** places
    v = Fraction(x) * q
    n = math.floor(abs(v) + Fraction(1, 2))
    return Fraction(-n if v < 0 else n) / q


def _num(x, places: int) -> str:
    v = half_up(x, places)
    if v == 0:
        v = Fraction(0)  # never "-0.0"
    return f"{float(v):.{places}f}" if places else str(int(v))


# ---- spaces (exact) ----

def _hue(rgb: RGB) -> tuple[Fraction, int, int]:
    r, g, b = rgb
    mx, mn = max(rgb), min(rgb)
    d = mx - mn
    if d == 0:
        return Fraction(0), mx, mn
    if mx == r:
        h = 60 * Fraction(g - b, d)
    elif mx == g:
        h = 60 * (Fraction(b - r, d) + 2)
    else:
        h = 60 * (Fraction(r - g, d) + 4)
    return h % 360, mx, mn


def hsv(rgb) -> tuple[Fraction, Fraction, Fraction]:
    """Hue in degrees [0, 360), saturation and value in percent, exact."""
    h, mx, mn = _hue(rgb_of(rgb))
    s = Fraction(0) if mx == 0 else Fraction(100 * (mx - mn), mx)
    return h, s, Fraction(100 * mx, 255)


def hsl(rgb) -> tuple[Fraction, Fraction, Fraction]:
    """Hue in degrees [0, 360), saturation and lightness in percent, exact."""
    h, mx, mn = _hue(rgb_of(rgb))
    total = mx + mn  # lightness is total / 510
    d = mx - mn
    if d == 0:
        s = Fraction(0)
    else:
        s = Fraction(100 * d, total if total <= 255 else 510 - total)
    return h, s, Fraction(100 * total, 510)


def cmyk(rgb) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    """Cyan, magenta, yellow and black in percent (the simple device-free conversion), exact."""
    r, g, b = rgb_of(rgb)
    mx = max(r, g, b)
    if mx == 0:
        return Fraction(0), Fraction(0), Fraction(0), Fraction(100)
    k = Fraction(100 * (255 - mx), 255)
    return Fraction(100 * (mx - r), mx), Fraction(100 * (mx - g), mx), Fraction(100 * (mx - b), mx), k


def _to8(x) -> int:
    return int(half_up(min(max(Fraction(x), 0), 1) * 255))


def from_hsv(h, s, v) -> RGB:
    """The sRGB colour of hue h (degrees, any value), saturation s and value v (percent, clamped to 0..100)."""
    h = Fraction(h) % 360
    s = Fraction(min(max(Fraction(s), 0), 100)) / 100
    v = Fraction(min(max(Fraction(v), 0), 100)) / 100
    c = v * s
    hp = h / 60
    x = c * (1 - abs(hp % 2 - 1))
    m = v - c
    i = int(hp)  # 0..5
    r, g, b = [(c, x, 0), (x, c, 0), (0, c, x), (0, x, c), (x, 0, c), (c, 0, x)][i]
    return _to8(r + m), _to8(g + m), _to8(b + m)


def from_hsl(h, s, l) -> RGB:
    """The sRGB colour of hue h (degrees), saturation s and lightness l (percent, clamped to 0..100)."""
    s = Fraction(min(max(Fraction(s), 0), 100)) / 100
    l = Fraction(min(max(Fraction(l), 0), 100)) / 100
    v = l + s * min(l, 1 - l)
    sv = 0 if v == 0 else 2 * (1 - l / v)
    return from_hsv(h, sv * 100, v * 100)


def to_hex(rgb) -> str:
    r, g, b = rgb_of(rgb)
    return f"#{r:02X}{g:02X}{b:02X}"


# ---- the nine formats ----

def format(rgb, key: str) -> str:
    """One of FORMATS for this colour, as it is copied."""
    rgb = rgb_of(rgb)
    r, g, b = rgb
    if key == "rgb":
        return f"{r}, {g}, {b}"
    if key == "hex":
        return to_hex(rgb)
    if key in ("hsv", "hsl"):
        h, s, x = hsv(rgb) if key == "hsv" else hsl(rgb)
        h = half_up(h, 1) % 360  # 359.96 is shown as 0.0, not 360.0
        return f"({_num(h, 1)}°, {_num(s, 1)}%, {_num(x, 1)}%)"
    if key == "cmyk":
        return "(" + ", ".join(f"{_num(v, 1)}%" for v in cmyk(rgb)) + ")"
    if key == "css_rgb":
        return f"rgb({r}, {g}, {b})"
    if key == "css_hsl":
        h, s, lt = hsl(rgb)
        return f"hsl({int(half_up(h) % 360)}, {_num(s, 0)}%, {_num(lt, 0)}%)"
    if key == "argb":
        return f"#FF{r:02X}{g:02X}{b:02X}"
    if key == "glsl":
        return "vec3(" + ", ".join(_num(Fraction(v, 255), 3) for v in rgb) + ")"
    raise KeyError(f"no such format: {key!r} (one of {', '.join(FORMATS)})")


def formats(rgb) -> dict[str, str]:
    """Every format of FORMATS for this colour, in order."""
    return {key: format(rgb, key) for key in FORMATS}


# ---- reading a colour back ----

_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)")


def parse(text: str) -> RGB:
    """A colour typed in any of the formats: #RGB, #RRGGBB, bare hex, #AARRGGBB (Android: the alpha is dropped),
    "r, g, b", rgb()/rgba(), hsl()/hsla(), hsv(), cmyk(), vec3()/vec4(), the bracketed "(c%, m%, y%, k%)" of the CMYK
    format and "(h°, s%, v%)" of the HSV
    format (with "hsl" in front for HSL). A ValueError when it isn't one."""
    t = str(text).strip()
    m = re.fullmatch(r"#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})", t)
    if m:
        h = m.group(1)
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        if len(h) == 8:
            h = h[2:]
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    m = re.fullmatch(r"(rgba?|hsla?|hsv|cmyk|vec[34])?\s*\(?([^()]*)\)?", t, re.IGNORECASE)
    if not m:
        raise ValueError(f"not a colour: {text!r}")
    kind = (m.group(1) or "").lower()
    parts = [p.strip().lower() for p in m.group(2).split(",")]
    if kind in ("", "cmyk") and len(parts) == 4 and all(p.endswith("%") for p in parts):  # the CMYK format
        if not all(_NUMBER.fullmatch(p[:-1].strip()) for p in parts):
            raise ValueError(f"not a colour: {text!r}")
        c, mg, y, k = (Fraction(p[:-1].strip()) for p in parts)
        if not all(0 <= v <= 100 for v in (c, mg, y, k)):
            raise ValueError(f"not a colour: {text!r}")
        r, g, b = (_to8((1 - v / 100) * (1 - k / 100)) for v in (c, mg, y))
        return r, g, b
    if len(parts) not in (3, 4) or (len(parts) == 4 and kind not in ("rgba", "hsla", "vec4")):
        raise ValueError(f"not a colour: {text!r}")
    nums = []
    for i, p in enumerate(parts[:3]):
        unit = ""
        for u in ("deg", "°", "%"):
            if p.endswith(u):
                p, unit = p[: -len(u)].strip(), u
        if not _NUMBER.fullmatch(p) or (unit == "%" and i == 0) or (unit in ("deg", "°") and i != 0):
            raise ValueError(f"not a colour: {text!r}")
        nums.append((Fraction(p), unit))
    (a, ua), (b, ub), (c, uc) = nums
    if kind.startswith("hsl"):
        return from_hsl(a, b, c)
    if kind == "hsv" or (kind == "" and ub == "%" and uc == "%"):
        return from_hsv(a, b, c)
    if kind.startswith("vec"):
        if not all(0 <= v <= 1 for v in (a, b, c)):
            raise ValueError(f"not a colour: {text!r}")
        return _to8(a), _to8(b), _to8(c)
    if kind in ("", "rgb", "rgba") and not (ua or ub or uc) and all(0 <= v <= 255 and v.denominator == 1 for v in (a, b, c)):
        return int(a), int(b), int(c)
    raise ValueError(f"not a colour: {text!r}")


# ---- harmonies ----

def harmonies(rgb) -> list[tuple[str, list[tuple[str, RGB]]]]:
    """Colours that go with this one: the hue turned on the HSV wheel (complementary, analogous, triadic,
    split-complementary, tetradic), then shades (darker) and tints (lighter, a little less saturated)."""
    h, s, v = hsv(rgb)

    def turn(deg):
        return from_hsv(h + deg, s, v)
    return [
        ("Complementary", [("+180°", turn(180))]),
        ("Analogous", [("-30°", turn(-30)), ("+30°", turn(30))]),
        ("Triadic", [("-120°", turn(-120)), ("+120°", turn(120))]),
        ("Split-complementary", [("+150°", turn(150)), ("+210°", turn(210))]),
        ("Tetradic", [("+90°", turn(90)), ("+180°", turn(180)), ("+270°", turn(270))]),
        ("Shades", [("20% darker", from_hsv(h, s, v - 20)), ("40% darker", from_hsv(h, s, v - 40))]),
        ("Tints", [("15% lighter", from_hsv(h, s - 10, v + 15)), ("30% lighter", from_hsv(h, s - 20, v + 30))]),
    ]


# ---- light, Lab and differences (floats) ----

# IEC 61966-2-1 (sRGB): linear RGB to CIE XYZ, D65; the white is the matrix's own row sums, so white is L 100, a 0, b 0
M_XYZ = ((0.4124564, 0.3575761, 0.1804375), (0.2126729, 0.7151522, 0.0721750), (0.0193339, 0.1191920, 0.9503041))
WHITE = tuple(sum(row) for row in M_XYZ)


def linear(c8: int) -> float:
    """An 8-bit sRGB value as linear light 0..1 (the sRGB curve undone)."""
    c = c8 / 255
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def luminance(rgb) -> float:
    """Relative luminance, 0 (black) to 1 (white), as WCAG 2 defines it."""
    r, g, b = (linear(v) for v in rgb_of(rgb))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b) -> float:
    """The WCAG 2 contrast ratio of two colours, 1 to 21 (4.5 is the bar for body text, 3 for large text)."""
    la, lb = luminance(a), luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def _f(t: float) -> float:
    d = 6 / 29
    return t ** (1 / 3) if t > d ** 3 else t / (3 * d * d) + 4 / 29


def lab(rgb) -> tuple[float, float, float]:
    """CIE L*a*b* (D65) of an sRGB colour."""
    lin = [linear(v) for v in rgb_of(rgb)]
    x, y, z = (sum(m * c for m, c in zip(row, lin)) / w for row, w in zip(M_XYZ, WHITE))
    fx, fy, fz = _f(x), _f(y), _f(z)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def delta_e(lab1, lab2) -> float:
    """CIEDE2000 colour difference of two Lab colours (Sharma, Wu and Dalal's formulation): about 1 is the
    smallest difference people see side by side."""
    import numpy as np
    return float(delta_e_many(np.asarray(lab1, dtype=np.float64)[None, :], lab2)[0])


def delta_e_many(labs, ref):
    """CIEDE2000 of each row of labs (an (n, 3) array) against one Lab colour, as an (n,) NumPy array."""
    import numpy as np
    L1, a1, b1 = (np.asarray(labs, dtype=np.float64)[:, i] for i in range(3))
    L2, a2, b2 = (float(v) for v in ref)
    C1 = np.hypot(a1, b1)
    C2 = math.hypot(a2, b2)
    Cm = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cm ** 7 / (Cm ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    h1p = np.where((a1p == 0) & (b1 == 0), 0.0, h1p)
    h2p = np.where((a2p == 0) & (b2 == 0), 0.0, h2p)
    dL = L2 - L1
    dC = C2p - C1p
    zero = (C1p * C2p) == 0
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(zero, 0.0, dh)
    dH = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lm = (L1 + L2) / 2
    Cmp = (C1p + C2p) / 2
    hs = h1p + h2p
    hm = np.where(np.abs(h1p - h2p) <= 180, hs / 2, np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2))
    hm = np.where(zero, hs, hm)
    T = (1 - 0.17 * np.cos(np.radians(hm - 30)) + 0.24 * np.cos(np.radians(2 * hm))
         + 0.32 * np.cos(np.radians(3 * hm + 6)) - 0.20 * np.cos(np.radians(4 * hm - 63)))
    dtheta = 30 * np.exp(-(((hm - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cmp ** 7 / (Cmp ** 7 + 25.0 ** 7))
    Sl = 1 + 0.015 * (Lm - 50) ** 2 / np.sqrt(20 + (Lm - 50) ** 2)
    Sc = 1 + 0.045 * Cmp
    Sh = 1 + 0.015 * Cmp * T
    Rt = -np.sin(np.radians(2 * dtheta)) * Rc
    return np.sqrt((dL / Sl) ** 2 + (dC / Sc) ** 2 + (dH / Sh) ** 2 + Rt * (dC / Sc) * (dH / Sh))


__all__ = [
    "FORMATS",
    "cmyk",
    "contrast",
    "delta_e",
    "delta_e_many",
    "format",
    "formats",
    "from_hsl",
    "from_hsv",
    "half_up",
    "harmonies",
    "hsl",
    "hsv",
    "lab",
    "linear",
    "luminance",
    "parse",
    "rgb_of",
    "to_hex",
]
