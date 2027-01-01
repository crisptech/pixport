"""PNG reading, PackBits and the pictures a Canvas gives for files: against Pillow and against their definitions."""

from __future__ import annotations

import io
import struct
import zlib

import numpy as np
import pytest
from PIL import Image as Pil

from pixport import PixportError, _accel, png, tiffwrite

pytestmark = pytest.mark.skipif(not _accel.has("png_decode"), reason="needs pixport-native")


def noise(h, w, c, deep=False, seed=1):
    """Half grain, half smooth, so that every filter is the best one somewhere."""
    rng = np.random.default_rng(seed)
    top = 65535 if deep else 255
    y, x = np.mgrid[0:h, 0:w]
    a = np.stack([(np.sin(x / 9 + k) + np.cos(y / 7)) * 0.2 + 0.5 for k in range(c)], -1) * top
    a[: h // 2] += rng.normal(0, top / 40, (h // 2, w, c))
    return np.clip(a, 0, top).astype(np.uint16 if deep else np.uint8)


def spread(x):
    """What Pillow or the test's own array is as red, green, blue and alpha."""
    x = x[..., None] if x.ndim == 2 else x
    full = np.iinfo(x.dtype).max
    c = x.shape[2]
    rgb = x[..., :3] if c >= 3 else np.repeat(x[..., :1], 3, 2)
    return np.dstack([rgb, x[..., -1:] if c in (2, 4) else np.full((*x.shape[:2], 1), full, x.dtype)])


def made(x, kinds, chunks=(), parts=1):
    """A PNG with the filters `kinds` in turn, written here by the format's own description."""
    h, w, c = x.shape
    bpp = c * x.dtype.itemsize
    rows = x.astype(">u2").tobytes() if x.dtype == np.uint16 else x.tobytes()
    rows = np.frombuffer(rows, np.uint8).reshape(h, w * bpp).astype(int)
    out = b""
    for y in range(h):
        k, r = kinds[y % len(kinds)], rows[y]
        up = rows[y - 1] if y else r * 0
        left, ul = (np.concatenate([np.zeros(bpp, int), v[:-bpp]]) for v in (r, up))
        p = left + up - ul
        pa, pb, pc = abs(p - left), abs(p - up), abs(p - ul)
        guess = [r * 0, left, up, (left + up) // 2, np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, up, ul))][k]
        out += bytes([k]) + ((r - guess) % 256).astype(np.uint8).tobytes()
    z = zlib.compress(out)
    step = len(z) // parts + 1
    colour = {1: 0, 2: 4, 3: 2, 4: 6}[c]
    return b"".join([b"\x89PNG\r\n\x1a\n", png._chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, x.itemsize * 8, colour, 0, 0, 0)),
                     *[png._chunk(k, v) for k, v in chunks], *[png._chunk(b"IDAT", z[i:i + step]) for i in range(0, len(z), step)],
                     png._chunk(b"IEND", b"")])


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("c", [1, 2, 3, 4])
def test_every_filter_and_kind_of_colour(tmp_path, c, deep):
    x = noise(37, 53, c, deep)
    for kinds in ((0,), (1,), (2,), (3,), (4,), (4, 3, 1, 2, 0)):
        f = tmp_path / "a.png"
        f.write_bytes(made(x, kinds, parts=3))
        got, info = png.read(f)
        assert got.dtype == x.dtype and (got == spread(x)).all() and info == {}, kinds
        if not deep:  # Pillow cuts most 16-bit kinds to 8: the test's own array is the judge there
            assert (got == spread(np.asarray(Pil.open(io.BytesIO(f.read_bytes()))))).all()


@pytest.mark.parametrize("deep", [False, True])
def test_what_is_written_comes_back_with_its_details(tmp_path, deep):
    x, f = noise(90, 130, 4, deep), tmp_path / "a.png"
    exif = Pil.Exif()
    exif[0x0112] = 6
    f.write_bytes(png.encode(x, exif=exif.tobytes()[6:], icc=b"profile" * 99, dpi=300))
    got, info = png.read(f)
    assert (got == x).all() and info["icc"] == b"profile" * 99 and abs(info["dpi"][0] - 300) < 0.02
    with Pil.open(f) as seen:
        assert seen.info["icc_profile"] == info["icc"] and seen.info["dpi"] == info["dpi"] and seen.getexif()[0x0112] == 6


def test_what_it_leaves_to_others(tmp_path):
    x = noise(20, 30, 3)
    good = made(x, (4,))
    f = tmp_path / "a.png"

    def read(data, **more):
        f.write_bytes(data)
        return png.read(f, **more)
    assert read(good) is not None and read(good, max_pixels=600) is not None
    assert read(good, max_pixels=599) is None
    assert read(made(x, (4,), [(b"tRNS", b"\0" * 6)])) is None
    assert read(made(x, (4,), [(b"acTL", struct.pack(">II", 2, 0))])) is None
    for save in ({"mode": "P"}, {"mode": "1"}, {"mode": "RGB", "interlace": 1}):
        b = io.BytesIO()
        Pil.fromarray(x).convert(save["mode"]).save(b, "PNG")
        d = bytearray(b.getvalue())
        if "interlace" in save:
            d[28] = 1
            d[29:33] = struct.pack(">I", zlib.crc32(d[12:29]))
        assert read(bytes(d)) is None, save
    for cut in range(0, len(good), 7):
        assert read(good[:cut]) is None
    for i in range(8, len(good), 5):  # one bit wrong anywhere: seen by a check sum
        assert read(good[:i] + bytes([good[i] ^ 4]) + good[i + 1:]) is None, i
    big = bytearray(good)  # claims 2 billion pixels a side
    big[16:24] = struct.pack(">II", 2**31 - 1, 2**31 - 1)
    big[29:33] = struct.pack(">I", zlib.crc32(big[12:29]))
    assert read(bytes(big)) is None


def test_a_row_with_no_such_filter_is_refused():
    z = zlib.compress(b"\5" + bytes(12))
    with pytest.raises(PixportError, match="filter"):
        _accel.native.png_decode(z, 4, 1, 3, 8)
    with pytest.raises(PixportError, match="cut short"):
        _accel.native.png_decode(zlib.compress(bytes(12)), 4, 1, 3, 8)
    with pytest.raises(PixportError, match="damaged"):
        _accel.native.png_decode(zlib.compress(bytes(14)), 4, 1, 3, 8)


@pytest.mark.parametrize("deep", [False, True])
def test_tiffs_from_threads_open_elsewhere(tmp_path, deep, monkeypatch):
    x, f = noise(300, 70, 3, deep), tmp_path / "a.tif"
    f.write_bytes(tiffwrite.encode(x, dpi=299.5, icc=b"icc"))
    t = Pil.open(io.BytesIO(f.read_bytes()))
    assert t.size == (70, 300) and abs(float(t.info["dpi"][0]) - 299.5) < 0.001 and t.info["icc_profile"] == b"icc"
    if deep:  # Pillow doesn't take 16-bit colour: undone here
        d, tags = f.read_bytes(), t.tag_v2
        got = b"".join(np.cumsum(np.frombuffer(zlib.decompress(d[o:o + n]), "<u2").reshape(-1, 70, 3), 1, np.uint16).tobytes()
                       for o, n in zip(tags[273], tags[279], strict=True))
        assert got == x.tobytes()
    else:
        assert (np.asarray(t) == x).all()
    fast = f.stat().st_size
    monkeypatch.setattr(_accel, "native", None)  # and as before, without the compiled part
    assert abs(len(tiffwrite.encode(x, dpi=299.5, icc=b"icc")) / fast - 1) < 0.05


def test_packbits_there_and_back():
    N = _accel.native
    rng = np.random.default_rng(3)
    for wide in (False, True):
        for row in (1, 2, 129, 1000):
            x = np.repeat(rng.integers(0, 4, (40, row), np.uint8), 1 + row % 3, 1)[:, :row]
            x[::7] = 5
            data = N.packbits_pack(x.tobytes(), row, wide)
            assert (N.packbits_unpack(data, row, 40, wide) == x).all()
            cb = 4 if wide else 2
            sizes = np.frombuffer(data, ">u4" if wide else ">u2", 40)
            assert sizes.sum() + 40 * cb == len(data) and (row < 1000 or sizes[0] == 2 * 8)
            im = Pil.frombytes("L", (row, 1), data[40 * cb:40 * cb + int(sizes[0])], "packbits", "L")  # Pillow's own reader
            assert im.tobytes() == x[0].tobytes()
            for bad in (data[:-1], data[:cb * 39], b"\0" * len(data)):
                with pytest.raises(PixportError):
                    N.packbits_unpack(bad, row, 40, wide)
    assert N.packbits_pack(rng.integers(0, 256, 70000, np.uint8).tobytes(), 70000, False) is None
    assert N.packbits_pack(rng.integers(0, 256, 70000, np.uint8).tobytes(), 70000, True) is not None
    with pytest.raises(PixportError):  # a row may not go on into the next
        N.packbits_unpack(struct.pack(">HH", 2, 0) + bytes([257 - 8, 1]), 4, 2, False)


@pytest.mark.parametrize("bits", [8, 16, 32])
def test_a_canvas_gives_its_own_depth_and_the_same_small_pictures(bits):
    from pixport.paint import Canvas
    kind = {8: np.uint8, 16: np.uint16, 32: np.float32}[bits]
    full = {8: 255, 16: 65535, 32: 1}[bits]
    rng = np.random.default_rng(bits)
    c = Canvas(1500, 1100, bits)
    group = c.add("group", name="g")
    for i in range(6):
        n = c.add("pixels", name=str(i), group=group if i % 2 else None)
        h, w = 300 + 90 * i, 700 - 40 * i
        c.put(n, 150 * i - 90, 97 * i - 60, (rng.random((h, w, 4)) * full).astype(kind))
        c.set(n, opacity=0.8, mode=("normal", "multiply", "screen")[i % 3])
        if i == 3:
            c.set_mask(n, 0.0)
            c.put(n, 400, 250, (rng.random((400, 300, 1)) * full).astype(kind), mask=True)
    before = c.snapshot()
    for level in (0, 1, 3):
        w, h = ((1500 - 1) >> level) + 1, ((1100 - 1) >> level) + 1
        as_floats = c.flat(0, 0, w, h, level)
        own = c.flat(0, 0, w, h, level, own=True)
        assert own.dtype == kind and as_floats.dtype == np.float32
        want = as_floats if bits == 32 else np.floor(np.clip(as_floats, 0, 1) * np.float32(full) + np.float32(0.5)).astype(kind)
        assert (own == want).all()
        # one pixel at a time never has two threads or two tiles at once: the plain way there
        for x, y in rng.integers(0, (w, h), (25, 2)).tolist():
            assert (before.snapshot().flat(x, y, 1, 1, level)[0, 0] == as_floats[y, x]).all()
