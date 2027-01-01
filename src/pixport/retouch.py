"""Gaps filled from what is round them, and pixels pushed about."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import repeat

import numpy as np
import pixport_native

from . import filters

__all__ = ["displace", "fill_gap"]

PATCH = 9  # the side of a patch
FIRST = (17, 13, 9)  # the sides tried on the smallest copy, where the places are found; the fill that fits best is kept
SMALL = 800  # the picture is made smaller until its gap has about this many pixels
WORK = 30e6  # up to this many places times pixels of the gap every place is looked at for every pixel
PASSES = 30  # at most: it stops when nothing changes any more
LATE = 2500  # a gap of more pixels than this gets at most FEW: by then the places are found and only shift a little
FEW = 4
TEXTURE = 3.0  # how much roughness counts beside the colours
ROUND = 8  # over how many pixels to each side it is measured
FAR = 0.02  # what taking from far away costs
PULL, CAP = 0.1, 0.3  # what taking from a place costs whose broad colour is not the one to expect, and how far off counts at most
BROAD = 0.04  # how broad: a share of the square root of the gap's pixels
SMOOTH, ROUGH = 0.015, 0.045  # steps are evened out where the picture changes less than SMOOTH from pixel to pixel, and less and less up to ROUGH
PLAIN, TENSION, PULLED = 0.01, 0.06, 0.5  # what changes less than PLAIN is pulled this much towards the smoothest way through the gap
APART, SPREAD = 4 / 255, 8.0  # less where the pieces fitted together: in full from steps of APART, the mean of about SPREAD pixels round it
HOLD = 16.0  # how firmly a rough place keeps the colours it was given


def displace(pixels: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Each pixel becomes what lies (`dx`, `dy`) pixels from it, both float32, rows x columns: the pixels seem pushed the
    other way. Where both are 0 the pixel stays exactly as it is; past the border the border repeats."""
    return pixport_native.retouch_displace(pixels, np.ascontiguousarray(dx, np.float32), np.ascontiguousarray(dy, np.float32))


def _halved(x: np.ndarray, gap: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = gap.shape
    if h % 2 or w % 2:
        x = np.pad(x, ((0, h % 2), (0, w % 2), (0, 0)), "edge")
        gap, ok = (np.pad(m, ((0, h % 2), (0, w % 2)), "edge") for m in (gap, ok))
    four = [(slice(a, None, 2), slice(b, None, 2)) for a in (0, 1) for b in (0, 1)]
    share = [(~gap[s]).astype(np.float32)[..., None] for s in four]
    total = np.maximum(sum(share), 1)
    small = sum(x[s] * k for s, k in zip(four, share)) / total
    return small, np.logical_or.reduce([gap[s] for s in four]), np.logical_and.reduce([ok[s] for s in four])


def fill_gap(pixels: np.ndarray, gap: np.ndarray, source: np.ndarray | None = None) -> np.ndarray:
    """`pixels` (rows x columns x 4: uint8, uint16 or float32) with what `gap` marks (rows x columns, true or over 0) made
    up from the rest of the picture (from what is near it when the picture is much larger), in colour and alpha. source: what may be used for it (everything else there is).
    Every pixel put in is one that was somewhere else in the picture, and where two pieces meet in a smooth place (a sky,
    a wall) its colour is moved as little as it takes for no step to show; in the smoothest places, where the pieces did not fit, the
    broad colours also run on through the gap, as a cloud's soft edge does. The others stay exactly as they are."""
    gap = np.asarray(gap) > 0
    if pixels.ndim != 3 or pixels.shape[2] != 4 or gap.shape != pixels.shape[:2]:
        raise ValueError("pixels: rows x columns x 4, and gap as many rows and columns")
    if not gap.any():
        return pixels.copy()
    if source is not None and np.shape(source) != gap.shape:
        raise ValueError("source: as many rows and columns as the pixels")
    ok = ~gap if source is None else (np.asarray(source) > 0) & ~gap
    near = _near(gap)
    if (near[0].stop - near[0].start) * (near[1].stop - near[1].start) * 2 < gap.size and _fits(ok[near]):
        out = pixels.copy()
        out[near] = fill_gap(np.ascontiguousarray(pixels[near]), gap[near], ok[near])
        return out
    x = pixels.astype(np.float32)
    if pixels.dtype != np.float32:
        x /= np.iinfo(pixels.dtype).max
    levels = [(_deep(x, gap), gap, ok)]
    while (gap.sum() > SMALL or gap.size > 1 << 18) and min(gap.shape) > 4 * PATCH:
        less = _halved(*levels[-1])
        if not _fits(less[2]):
            break
        gap = less[1]
        levels.append(less)
    start = None
    for x, gap, ok in reversed(levels):
        h, w = gap.shape
        rest = (np.ascontiguousarray(x), gap.astype(np.uint8), ok.astype(np.uint8))
        if start is None:
            hint = _expected(x, gap, ok)
            sides = [n for n in FIRST if n == PATCH or _fits(ok, n)]
            with ThreadPoolExecutor(len(sides)) as pool:
                found = list(pool.map(_tried, repeat(x), repeat(gap), repeat(rest), repeat(hint), sides))
            start = min(found, key=lambda v: v[0])[1]
            continue
        hw = start.shape[1]
        y, at = (np.repeat(np.repeat(v, 2, 0), 2, 1)[:h, :w] * 2 for v in (start // hw, start % hw))
        y += np.arange(h)[:, None] % 2
        at += np.arange(w)[None] % 2
        start = np.ascontiguousarray(np.minimum(y, h - 1) * w + np.minimum(at, w - 1))
        hint = np.ascontiguousarray(np.repeat(np.repeat(hint, 2, 0), 2, 1)[:h, :w])
        few = PASSES if gap.sum() <= LATE else FEW
        start = pixport_native.retouch_fill(*rest, PATCH, start, few, FAR, float(gap.sum()) * ok.sum() < WORK, hint, PULL, CAP)
    out = pixels.copy()
    gap = levels[0][1]
    out[gap] = pixels.reshape(-1, 4)[start[gap]]
    return _mended(out, gap, levels[0][2], start, levels[0][0][..., 3:].max(2) / TEXTURE)


def _near(gap: np.ndarray) -> tuple[slice, slice]:
    """The part of the picture a gap is filled from. On real photos 500 pixels to each side did as well as all of a photo
    (19.87 and 19.91 dB on 60 holes); twice the gap's size, for a small one, did not (19.65)."""
    y, x = (np.nonzero(gap.any(a))[0] for a in (1, 0))
    far = max(500, 2 * int(max(np.ptp(y), np.ptp(x)) + 1))
    return tuple(slice(max(0, int(v[0]) - far), min(n, int(v[-1]) + 1 + far)) for v, n in zip((y, x), gap.shape))


def _mended(out: np.ndarray, gap: np.ndarray, ok: np.ndarray, start: np.ndarray, rough: np.ndarray) -> np.ndarray:
    """The filled picture without steps where two pieces meet, or meet what was there, in a smooth place."""
    own = np.ascontiguousarray(rough.reshape(-1)[start].astype(np.float32))  # how rough it was where each pixel comes from
    hold = (HOLD * np.clip((own - SMOOTH) / (ROUGH - SMOOTH), 0, 1) ** 2).astype(np.float32)
    most = 1 if out.dtype == np.float32 else np.iinfo(out.dtype).max
    add = pixport_native.retouch_even(np.ascontiguousarray(out.astype(np.float32) / np.float32(most)), gap.astype(np.uint8), start, hold, (gap | ok).astype(np.uint8))
    if (gap & (own < PLAIN)).any():
        even = np.ascontiguousarray(out.astype(np.float32) / np.float32(most))
        even[..., :3] += add
        pull = pixport_native.retouch_plain(even, gap.astype(np.uint8), own, (gap | ok).astype(np.uint8), PLAIN, TENSION, PULLED)
        moved = pull.any(2)
        if moved.any():
            step = np.abs(add).max(2)
            apart = filters.gaussian(np.ascontiguousarray(np.dstack([step, step, step, moved]).astype(np.float32)), SPREAD)[..., :1]
            add = add + pull * np.minimum(1, apart / APART)
    todo = add.any(2)
    new = out[todo][:, :3].astype(np.float32) + add[todo] * most
    if out.dtype != np.float32:
        new = np.rint(new).clip(0, most)
    else:
        new = np.maximum(new, np.minimum(out[todo][:, :3], 0))
    out[todo, :3] = new.astype(out.dtype)
    return out


def _deep(x: np.ndarray, gap: np.ndarray) -> np.ndarray:
    """The colours and how rough the picture is round each pixel: the mean change from one column, and one row, to the next.
    Without it a plain place fits a speckled one better than other speckles do, and fills turn smooth."""
    return pixport_native.retouch_rough(np.ascontiguousarray(x), gap.astype(np.uint8), ROUND, TEXTURE)


def _tried(x: np.ndarray, gap: np.ndarray, rest: tuple, hint: np.ndarray, n: int) -> tuple[float, np.ndarray]:
    """The places found with patches of n pixels a side, and how badly they fit."""
    at = pixport_native.retouch_fill(*rest, n, None, PASSES, FAR, True, hint, PULL, CAP)
    return _misfit(x, gap, at), at


def _expected(x: np.ndarray, gap: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """The broad colour round each pixel, and in the gap the one to expect there: what is round it, spread in evenly."""
    a = np.dstack([x[..., :3], ok]).astype(np.float32)
    broad = filters.gaussian(np.ascontiguousarray(a), max(1.0, BROAD * float(np.sqrt(gap.sum()))))
    known = ok & (broad[..., 3] > 0.01)
    return np.ascontiguousarray(_spread(np.where(known[..., None], broad[..., :3], 0), known))


def _spread(v: np.ndarray, known: np.ndarray) -> np.ndarray:
    """What is not known made up from what is round it: first on ever smaller copies, then evened out."""
    if known.all() or not known.any():
        return v
    if min(known.shape) > 1:
        less, _, _ = _halved(v, ~known, known)
        h, w = known.shape
        some = np.pad(known, ((0, h % 2), (0, w % 2)), "edge")
        some = some[::2, ::2] | some[1::2, ::2] | some[::2, 1::2] | some[1::2, 1::2]
        v = np.where(known[..., None], v, np.repeat(np.repeat(_spread(less, some), 2, 0), 2, 1)[:h, :w])
    else:
        v = np.where(known[..., None], v, v[known].mean(0))
    for _ in range(20):
        p = np.pad(v, ((1, 1), (1, 1), (0, 0)), "edge")
        v = np.where(known[..., None], v, (p[2:, 1:-1] + p[:-2, 1:-1] + p[1:-1, 2:] + p[1:-1, :-2]) / 4)
    return v.astype(np.float32)


def _misfit(x: np.ndarray, gap: np.ndarray, start: np.ndarray, r: int = 5) -> float:
    """How unlike the surroundings of each filled pixel are those of the place it was taken from."""
    h, w = gap.shape
    a = x[..., :3].copy()
    a[gap] = x.reshape(-1, x.shape[2])[start[gap], :3]
    y, at = np.nonzero(gap)
    u, v = start[gap] // w, start[gap] % w
    total, n = np.zeros(len(y)), np.zeros(len(y))
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            here = (y + dy >= 0) & (at + dx >= 0) & (y + dy < h) & (at + dx < w) & (u + dy >= 0) & (v + dx >= 0) & (u + dy < h) & (v + dx < w)
            i, j = ((y + dy) * w + at + dx)[here], ((u + dy) * w + v + dx)[here]
            true = ~gap.reshape(-1)[j]
            i, j, k = i[true], j[true], np.nonzero(here)[0][true]
            total[k] += ((a.reshape(-1, 3)[i] - a.reshape(-1, 3)[j]) ** 2).sum(1)
            n[k] += 1
    return float((total / np.maximum(n, 1)).mean())


def _fits(ok: np.ndarray, n: int = PATCH) -> bool:
    """Whether a whole patch lies anywhere in it."""
    if min(ok.shape) < n:
        return False
    s = np.pad(ok.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return bool((s[n:, n:] - s[:-n, n:] - s[n:, :-n] + s[:-n, :-n] == n * n).any())
