"""HEIF / HEIC through pixport's own HEVC decoder (pixport-native): pictures pillow-heif (x265) wrote,
put in containers of the tests' own making (heif_writer.py) to reach grids, identity items,
transforms, alpha, metadata and idat, compared with pillow-heif's decode; damaged, hostile and
unsupported files ending in PixportError (or UnsupportedError, TooLargeError); the Pillow opener."""

from __future__ import annotations

import io

import heif_writer as hw
import numpy as np
import pytest

import pixport
from pixport import PixportError, UnsupportedError, heif
from pixport.limits import TooLargeError

needs_native = pytest.mark.skipif(not heif.available(), reason="pixport-native isn't installed")
pillow_heif = pytest.importorskip("pillow_heif") if heif.available() else None

EXIF = b"II*\x00\x08\x00\x00\x00\x01\x00\x12\x01\x03\x00\x01\x00\x00\x00\x06\x00\x00\x00\x00\x00\x00\x00"  # Orientation 6
XMP = b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF/></x:xmpmeta>'


def scene(h: int = 64, w: int = 96, seed: int = 1) -> np.ndarray:
    """A photo-like uint8 RGB picture: gradients, an edge and gentle noise."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    rng = np.random.default_rng(seed)
    rgb = np.stack([128 + 90 * np.sin(x / 9 + seed), 128 + 80 * np.cos(y / 7), 128 + 60 * np.sin((x + y) / 13)], -1)
    rgb[(x // 16 + y // 16) % 5 == 0] *= 0.6
    return np.clip(rgb + rng.normal(0, 3, rgb.shape), 0, 255).astype(np.uint8)


def pillow_heif_rgb(data: bytes) -> np.ndarray:
    from PIL import Image

    pillow_heif.register_heif_opener()
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("RGBA" if im.mode == "RGBA" else "RGB"))


def single(px: np.ndarray, props: list | None = None, **kw) -> bytes:
    cfg, data = hw.hevc_of(px)
    it = hw.Item(1, b"hvc1", data, [(hw.hvcc(cfg), True), (hw.ispe(px.shape[1], px.shape[0]), False),
                                    (hw.nclx(), False)] + (props or []))
    return hw.heif([it], 1, **kw)


def test_without_native_says_so(monkeypatch, tmp_path):
    monkeypatch.setattr(pixport._accel, "native", None)
    assert not heif.available()
    f = tmp_path / "a.heic"
    f.write_bytes(hw.box(b"ftyp", b"heic\0\0\0\0heicmif1") + bytes(40))
    assert pixport.detect(f) == "heic"
    with pytest.raises(UnsupportedError, match="HEIC needs pixport-native"):
        pixport.read(f)


@needs_native
def test_reads_what_pillow_heif_wrote(tmp_path):
    px = scene(67, 101)  # odd sizes: the picture is cropped from whole coding blocks
    f = tmp_path / "x.heic"
    from PIL import Image

    pillow_heif.register_heif_opener()
    Image.fromarray(px).save(f, "HEIF", quality=90)
    assert pixport.detect(f) == "heic"
    img = pixport.read(f)
    ref = pillow_heif_rgb(f.read_bytes())
    got = np.rint(img.pixels * 255).astype(np.int16)
    assert got.shape == ref.shape == (67, 101, 3)
    # pillow-heif repeats each colour over its 2 x 2 pixels; pixport looks colours up between their samples, which
    # libheif puts between two pixels: nearer to what was encoded, and never far from pillow-heif
    off, theirs = np.abs(got.astype(np.float32) - px).mean(), np.abs(ref.astype(np.float32) - px).mean()
    assert off < theirs * 0.9 and np.abs(got - ref).mean() < 3, (off, theirs)
    assert img.metadata["bits"] == 8 and img.metadata["nclx"]["matrix"] in (1, 5, 6)
    assert np.abs(got.astype(np.float32) - px).mean() < 6  # and near what was encoded


@needs_native
def test_ten_bits_are_read_as_ten_bits():
    px = scene(48, 64)
    cfg, data = hw.hevc_of(px, bits=10)
    it = hw.Item(1, b"hvc1", data, [(hw.hvcc(cfg), True), (hw.ispe(64, 48), False), (hw.nclx(), False)])
    file = hw.heif([it], 1)
    rgb16, depth, _meta = heif.decode_parts(file, 0)
    assert depth == 10 and rgb16.dtype == np.uint16 and int(rgb16.max()) <= 1023
    rgb8, _d, _m = heif.decode_parts(file, 8)
    assert np.abs((rgb16.astype(np.float32) * 255 / 1023) - rgb8).max() <= 1
    assert np.abs(rgb8.astype(np.float32) - px).mean() < 6


@needs_native
def test_a_grid_of_tiles_is_put_together():
    px = scene(100, 120, seed=3)
    tiles = [px[r * 64:(r + 1) * 64, c * 64:(c + 1) * 64] for r in range(2) for c in range(2)]
    tiles = [np.pad(t, ((0, 64 - t.shape[0]), (0, 64 - t.shape[1]), (0, 0)), mode="edge") for t in tiles]
    items = [hw.Item(1, b"grid", hw.grid(2, 2, 120, 100), [(hw.ispe(120, 100), False), (hw.nclx(), False)], in_idat=True)]
    for k, t in enumerate(tiles):
        cfg, data = hw.hevc_of(t)
        items.append(hw.Item(2 + k, b"hvc1", data, [(hw.hvcc(cfg), True), (hw.ispe(64, 64), False)], hidden=True))
    file = hw.heif(items, 1, refs=[(b"dimg", 1, [2, 3, 4, 5])])
    rgb, _d, _m = heif.decode_parts(file, 8)
    assert rgb.shape == (100, 120, 3)
    for k, t in enumerate(tiles):
        alone, _d, _m = heif.decode_parts(single(t), 8)
        r, c = divmod(k, 2)
        part = rgb[r * 64:(r + 1) * 64, c * 64:(c + 1) * 64]
        # the same inside; at its sides colours are looked up in the next tile too
        assert np.array_equal(part[2:-2, 2:-2], alone[:part.shape[0], :part.shape[1]][2:-2, 2:-2]), f"tile {k}"
    # across the seams the picture runs on: no edge where the tiles meet that the encoded picture doesn't have
    seam = np.abs(np.diff(rgb.astype(int), axis=1)[:, 63]).mean()
    assert seam < np.abs(np.diff(px.astype(int), axis=1)[:, 63]).mean() + 4
    # control: the tiles in another order give another picture
    swapped = hw.heif(items, 1, refs=[(b"dimg", 1, [3, 2, 4, 5])])
    assert not np.array_equal(heif.decode_parts(swapped, 8)[0], rgb)


@needs_native
@pytest.mark.parametrize("iloc_version", [0, 1, 2])
def test_item_locations_of_every_version(iloc_version):
    px = scene(32, 48)
    a = heif.decode_parts(single(px, iloc_version=iloc_version), 8)[0]
    b = heif.decode_parts(single(px), 8)[0]
    assert np.array_equal(a, b)


@needs_native
def test_rotation_mirroring_and_clean_aperture_in_the_files_order():
    px = scene(64, 96, seed=5)
    plain = heif.decode_parts(single(px), 8)[0]
    turned = heif.decode_parts(single(px, [(hw.irot(1), True)]), 8)[0]
    assert np.array_equal(turned, np.rot90(plain, 1))  # anticlockwise
    upside = heif.decode_parts(single(px, [(hw.imir(0), True)]), 8)[0]
    assert np.array_equal(upside, plain[::-1])
    swapped = heif.decode_parts(single(px, [(hw.imir(1), True)]), 8)[0]
    assert np.array_equal(swapped, plain[:, ::-1])
    cropped = heif.decode_parts(single(px, [(hw.clap(40, 30, 4, -2), True)]), 8)[0]
    left, top = round(4 + (96 - 40) / 2), round(-2 + (64 - 30) / 2)
    assert np.array_equal(cropped, plain[top:top + 30, left:left + 40])
    # crop then turn, and turn then crop, differ: the file's order is kept
    a = heif.decode_parts(single(px, [(hw.clap(40, 30, 10, 0), True), (hw.irot(1), True)]), 8)[0]
    b = heif.decode_parts(single(px, [(hw.irot(1), True), (hw.clap(40, 30, 10, 0), True)]), 8)[0]
    assert a.shape == (40, 30, 3) and b.shape == (30, 40, 3)


@needs_native
def test_an_identity_item_of_an_identity_item():
    px = scene(64, 96)
    cfg, data = hw.hevc_of(px)
    items = [hw.Item(1, b"hvc1", data, [(hw.hvcc(cfg), True), (hw.ispe(96, 64), False)], hidden=True),
             hw.Item(2, b"iden", b"", [(hw.irot(1), True)], hidden=True),
             hw.Item(3, b"iden", b"", [(hw.imir(1), True)])]
    file = hw.heif(items, 3, refs=[(b"dimg", 2, [1]), (b"dimg", 3, [2])])
    plain = heif.decode_parts(single(px), 8)[0]
    assert np.array_equal(heif.decode_parts(file, 8)[0], np.rot90(plain, 1)[:, ::-1])
    loop = hw.heif(items, 3, refs=[(b"dimg", 2, [3]), (b"dimg", 3, [2])])
    with pytest.raises(PixportError):
        heif.decode_parts(loop, 8)


@needs_native
def test_alpha_from_its_auxiliary_picture():
    px = scene(48, 64)
    a = np.clip(np.mgrid[0:48, 0:64][1] * 4, 0, 255).astype(np.uint8)
    cfg, data = hw.hevc_of(px)
    acfg, adata = hw.hevc_of(np.dstack([a, a, a]))  # a grey picture: its luma is the alpha
    items = [hw.Item(1, b"hvc1", data, [(hw.hvcc(cfg), True), (hw.ispe(64, 48), False), (hw.nclx(), False)]),
             hw.Item(2, b"hvc1", adata, [(hw.hvcc(acfg), True), (hw.ispe(64, 48), False), (hw.alpha_type(), True)],
                     hidden=True)]
    file = hw.heif(items, 1, refs=[(b"auxl", 2, [1])])
    rgba = heif.decode_parts(file, 8)[0]
    assert rgba.shape == (48, 64, 4)
    assert np.abs(rgba[..., 3].astype(np.int16) - a).max() <= 12  # lossy, and grey went through full-range YUV
    assert heif.decode(file).pixels.shape == (48, 64, 4)


@needs_native
def test_icc_exif_and_xmp_are_kept_and_exif_says_upright():
    px = scene(32, 32)
    cfg, data = hw.hevc_of(px)
    profile = b"\0\0\0\x80fake icc profile" + bytes(100)
    items = [hw.Item(1, b"hvc1", data, [(hw.hvcc(cfg), True), (hw.ispe(32, 32), False), (hw.icc(profile), False)]),
             hw.Item(2, b"Exif", struct_exif(EXIF)), hw.Item(3, b"mime", XMP, content_type="application/rdf+xml")]
    file = hw.heif(items, 1, refs=[(b"cdsc", 2, [1]), (b"cdsc", 3, [1])])
    img = heif.decode(file)
    assert img.metadata["icc"] == profile
    assert img.metadata["xmp"] == XMP
    assert img.metadata["exif"][:4] == b"II*\x00" and img.metadata["exif"] != EXIF  # orientation set to 1
    assert img.metadata["exif"][18:20] == b"\x01\x00"


def struct_exif(tiff: bytes) -> bytes:
    """An Exif item: the offset to the TIFF header, then "Exif\\0\\0" and the TIFF data."""
    return (6).to_bytes(4, "big") + b"Exif\0\0" + tiff


@needs_native
def test_the_pillow_opener(tmp_path):
    from PIL import Image

    px = scene(40, 56)
    cfg, data = hw.hevc_of(px)
    items = [hw.Item(1, b"hvc1", data, [(hw.hvcc(cfg), True), (hw.ispe(56, 40), False), (hw.irot(1), True)]),
             hw.Item(2, b"Exif", struct_exif(EXIF))]
    f = tmp_path / "x.heic"
    f.write_bytes(hw.heif(items, 1, refs=[(b"cdsc", 2, [1])]))
    pillow_heif.register_heif_opener()
    assert heif.register_pillow()
    with Image.open(f) as im:
        assert type(im).__module__ == "pixport._pillow" and im.format == "HEIF"
        assert im.size == (40, 56) and im.mode == "RGB"  # turned: 56 x 40 becomes 40 x 56
        assert im.getexif().get(0x0112) == 1
        im.load()
        assert np.array_equal(np.asarray(im), heif.decode_parts(f.read_bytes(), 8)[0])
    # what pixport doesn't read goes on to the next opener
    other = tmp_path / "y.heic"
    other.write_bytes(hw.heif([hw.Item(1, b"av01", b"\0" * 10, [(hw.ispe(8, 8), False)])], 1, brands=(b"heic", b"mif1")))
    with pytest.raises(Exception) as e:  # whichever opener comes next decides what it raises
        Image.open(other).load()
    assert "pixport" not in type(e.value).__module__


@needs_native
def test_what_isnt_read_says_why(tmp_path):
    px = scene(16, 16)
    _cfg, data = hw.hevc_of(px)
    for kind, name in ((b"av01", "AV1"), (b"jpeg", "JPEG"), (b"iovl", "overlay")):
        file = hw.heif([hw.Item(1, kind, data, [(hw.ispe(16, 16), False)])], 1)
        with pytest.raises(UnsupportedError, match=name):
            heif.decode_parts(file, 8)
    unknown = hw.box(b"zzzz", b"\0\0\0\0")
    with pytest.raises(UnsupportedError, match="zzzz"):
        heif.decode_parts(single(px, [(unknown, True)]), 8)
    assert heif.decode_parts(single(px, [(unknown, False)]), 8)[0].shape == (16, 16, 3)  # not essential: ignored


@needs_native
def test_giant_sizes_are_refused_before_decoding():
    px = scene(16, 16)
    cfg, data = hw.hevc_of(px)
    for w, h in ((100_000, 100_000), (1 << 31, 2)):
        it = hw.Item(1, b"hvc1", data, [(hw.hvcc(cfg), True), (hw.ispe(w, h), False)])
        with pytest.raises(TooLargeError):
            heif.decode_parts(hw.heif([it], 1), 8)
    items = [hw.Item(1, b"grid", hw.grid(1, 1, 65535, 65535), [], in_idat=True),
             hw.Item(2, b"hvc1", data, [(hw.hvcc(cfg), True), (hw.ispe(16, 16), False)])]
    with pytest.raises(TooLargeError):
        heif.decode_parts(hw.heif(items, 1, refs=[(b"dimg", 1, [2])]), 8)
    with pytest.raises(TooLargeError), pixport.limits.budget(100):
        heif.decode_parts(single(px), 8)


@needs_native
def test_damaged_files_end_in_pixport_error(tmp_path):
    good = single(scene(48, 64))
    rng = np.random.default_rng(7)
    outcomes = {"refused": 0, "decoded": 0}
    for k in range(300):
        d = bytearray(good)
        if k % 3 == 0:
            d = d[:int(rng.integers(1, len(d)))]
        else:
            for _ in range(int(rng.integers(1, 6))):
                d[int(rng.integers(0, len(d)))] = int(rng.integers(0, 256))
        try:
            heif.decode_parts(bytes(d), 8)
            outcomes["decoded"] += 1
        except PixportError:
            outcomes["refused"] += 1
    assert outcomes["refused"] > 100 and sum(outcomes.values()) == 300
    with pytest.raises(PixportError):
        heif.decode_parts(b"\0\0\0\x10ftypheic\0\0\0\0", 8)


@needs_native
def test_hevc_streams_check_their_picture_hashes():
    import pixport_native

    h = heif.parse(single(scene(32, 32)))
    lp, ls = heif._hevc_units(h, h.items[1])
    log = pixport_native.hevc_decode_stream(lp, length_size=ls, threads=1)
    assert len(log) == 1 and log[0]["decoded"] and log[0]["width"] >= 32  # x265 may code a larger picture than ispe
    bad = bytearray(lp)
    bad[-20] ^= 0x55  # a damaged slice: an error or another picture, never a crash
    try:
        other = pixport_native.hevc_decode_stream(bytes(bad), length_size=ls, threads=1)
        assert other[0]["md5"] != log[0]["md5"]
    except PixportError:
        pass
