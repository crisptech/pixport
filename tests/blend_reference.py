"""Blend modes in NumPy, written from the formulas apart from the compiled ones, to check those against.

W3C Compositing and Blending Level 1: section 5.1 (source over), 10.1 and 10.2 (the modes). The linear modes are the
formulas commonly given for them: linear burn a + b - 1, linear dodge a + b, linear light a + 2b - 1, divide a / b, each
kept within 0..1.

Eight modes mix a part-transparent layer in another way in Photoshop, and here (PART, measured from its output): the
layer's colour is first brought towards the one that changes nothing, by all of its alpha or by the fill alone.
"""
import numpy as np

F32 = np.float32


# ---------------------------------------------------------------- non-separable helpers (W3C 10.2)

def lum(c):
    return F32(0.3) * c[..., 0] + F32(0.59) * c[..., 1] + F32(0.11) * c[..., 2]


def sat(c):
    return c.max(axis=-1) - c.min(axis=-1)


def clip_color(c):
    l = lum(c)[..., None]
    n = c.min(axis=-1)[..., None]
    x = c.max(axis=-1)[..., None]
    # as the spec's pseudo-code: n, x and l are taken once; the second step works on the first step's result
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(n < 0, l + (c - l) * l / (l - n), c)
        return np.where(x > 1, l + (c - l) * (1 - l) / (x - l), c)


def set_lum(c, l):
    d = l - lum(c)
    return clip_color(c + d[..., None])


def set_sat(c, s):
    mn = c.min(axis=-1)[..., None]
    rng = c.max(axis=-1)[..., None] - mn
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (c - mn) * s[..., None] / rng
    return np.where(rng > 0, out, F32(0))


# ---------------------------------------------------------------- blend functions B(cb, cs)

def _hard_light(cb, cs):
    t = 2 * cs - 1
    return np.where(cs <= 0.5, cb * 2 * cs, cb + t - cb * t)


def _dodge(cb, cs):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(cb == 0, F32(0), np.where(cs == 1, F32(1), np.minimum(F32(1), cb / (1 - cs))))


def _burn(cb, cs):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(cb == 1, F32(1), np.where(cs == 0, F32(0), 1 - np.minimum(F32(1), (1 - cb) / cs)))


def _soft_light(cb, cs):
    d = np.where(cb <= 0.25, ((16 * cb - 12) * cb + 4) * cb, np.sqrt(cb))
    return np.where(cs <= 0.5, cb - (1 - 2 * cs) * cb * (1 - cb), cb + (2 * cs - 1) * (d - cb))


def _divide(cb, cs):
    # cs = 0: anything over 0 is infinite, clamped to 1; 0 / 0 is taken as 0
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(cs == 0, np.where(cb > 0, F32(1), F32(0)), np.minimum(F32(1), cb / cs))


MODES = {
    "normal": lambda cb, cs: cs,
    "multiply": lambda cb, cs: cb * cs,
    "screen": lambda cb, cs: cb + cs - cb * cs,
    "overlay": lambda cb, cs: _hard_light(cs, cb),
    "darken": np.minimum,
    "lighten": np.maximum,
    "color-dodge": _dodge,
    "color-burn": _burn,
    "hard-light": _hard_light,
    "soft-light": _soft_light,
    "difference": lambda cb, cs: np.abs(cb - cs),
    "exclusion": lambda cb, cs: cb + cs - 2 * cb * cs,
    "hue": lambda cb, cs: set_lum(set_sat(cs, sat(cb)), lum(cb)),
    "saturation": lambda cb, cs: set_lum(set_sat(cb, sat(cs)), lum(cb)),
    "color": lambda cb, cs: set_lum(cs, lum(cb)),
    "luminosity": lambda cb, cs: set_lum(cb, lum(cs)),
    "linear-burn": lambda cb, cs: np.clip(cb + cs - 1, 0, 1),
    "linear-dodge": lambda cb, cs: np.clip(cb + cs, 0, 1),
    "linear-light": lambda cb, cs: np.clip(cb + 2 * cs - 1, 0, 1),
    "divide": _divide,
    "vivid-light": lambda cb, cs: np.where(cs <= 0.5, _burn(cb, 2 * cs), _dodge(cb, 2 * cs - 1)),
    "hard-mix": lambda cb, cs: np.where(cb + cs >= 1 - 1e-6, F32(1), F32(0)),
}
PART = {"color-dodge": ("alpha", 0), "color-burn": ("alpha", 1), "difference": ("alpha", 0), "linear-dodge": ("fill", 0),
        "linear-burn": ("fill", 1), "vivid-light": ("fill", 0.5), "linear-light": ("fill", 0.5), "hard-mix": ("fill", 0.5)}
SEPARABLE = ("normal", "multiply", "screen", "overlay", "darken", "lighten", "color-dodge", "color-burn",
             "hard-light", "soft-light", "difference", "exclusion", "linear-burn", "linear-dodge", "linear-light",
             "divide")
NON_SEPARABLE = ("hue", "saturation", "color", "luminosity")

# Photoshop blend keys (as in psd_cases.KEYS) for the modes above
PSD_KEYS = {"norm": "normal", "mul ": "multiply", "scrn": "screen", "over": "overlay", "dark": "darken",
            "lite": "lighten", "div ": "color-dodge", "idiv": "color-burn", "hLit": "hard-light", "diff": "difference",
            "smud": "exclusion", "hue ": "hue", "sat ": "saturation", "colr": "color", "lum ": "luminosity",
            "lbrn": "linear-burn", "lddg": "linear-dodge", "lLit": "linear-light", "fdiv": "divide"}


def blend(mode, cb, cs):
    """B(cb, cs) for float32 colour arrays of shape (..., 3), result in [0, 1]."""
    cb = np.asarray(cb, F32)
    cs = np.asarray(cs, F32)
    return np.clip(MODES[mode](cb, cs), 0, 1).astype(F32, copy=False)


# ---------------------------------------------------------------- compositing

def _composite_chunk(mode, bd, src, opacity, fill):
    cb, ab = bd[..., :3], bd[..., 3:4]
    cs, a_s = src[..., :3], src[..., 3:4] * F32(opacity)
    how, rest = PART.get(mode, ("", 0))
    if how == "fill" and fill < 1:
        # out = (1 - a) below + a mix, where both are; the layer alone counts by its fill too
        if mode == "hard-mix":
            b = np.clip((cb - fill * (1 - cs)) / (1 - fill), 0, 1)
        else:
            b = blend(mode, cb, rest * (1 - fill) + cs * fill)
        alone = a_s * F32(fill) * (1 - ab)
        ao = ab + alone
        co = alone * cs + ab * (a_s * b + (1 - a_s) * cb)
    else:
        a_s = a_s * F32(fill)
    if how == "alpha":
        ao = ab + a_s * (1 - ab)
        co = a_s * (1 - ab) * cs + ab * blend(mode, cb, rest * (1 - a_s) + cs * a_s)
    if how == "alpha" or (how == "fill" and fill < 1):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.clip(np.concatenate([np.where(ao > 0, co / ao, F32(0)), ao], -1), 0, 1).astype(F32)
    b = blend(mode, cb, cs)
    # W3C general formula, premultiplied output:
    # co = as (1 - ab) Cs + as ab B(Cb, Cs) + (1 - as) ab Cb ;  ao = as + ab (1 - as)
    co = a_s * (1 - ab) * cs + a_s * ab * b + (1 - a_s) * ab * cb
    ao = a_s + ab * (1 - a_s)
    out = np.empty(bd.shape, F32)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[..., :3] = np.where(ao > 0, co / ao, F32(0))
    out[..., 3:4] = ao
    np.clip(out, 0, 1, out=out)
    return out


def composite(mode, backdrop, source, opacity=1.0, rows=128, fill=1.0):
    """Source over backdrop with a blend mode and a layer opacity (0..1). Straight-alpha float32 RGBA in and out.
    Works in bands of `rows` rows so a 12-megapixel image does not need gigabytes of temporaries."""
    if mode not in MODES:
        raise ValueError(f"unknown blend mode {mode!r}")
    if not 0.0 <= opacity <= 1.0:
        raise ValueError("opacity must be 0..1")
    backdrop = np.asarray(backdrop, F32)
    source = np.asarray(source, F32)
    if backdrop.shape != source.shape or backdrop.ndim != 3 or backdrop.shape[2] != 4:
        raise ValueError("backdrop and source must both be (H, W, 4)")
    out = np.empty(backdrop.shape, F32)
    for r in range(0, backdrop.shape[0], rows):
        out[r:r + rows] = _composite_chunk(mode, backdrop[r:r + rows], source[r:r + rows], opacity, fill)
    return out


def composite_u8(mode, backdrop, source, opacity=1.0, rows=128):
    """The same on uint8 RGBA (0..255); the result is rounded to the nearest level."""
    f = composite(mode, np.asarray(backdrop, F32) / 255, np.asarray(source, F32) / 255, opacity, rows)
    return np.rint(f * 255).astype(np.uint8)
