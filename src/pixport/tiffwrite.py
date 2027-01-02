"""TIFF writing, 8 or 16 bits a channel (Pillow can't write 16-bit colour): Deflate-compressed strips
with the horizontal predictor, the ICC profile, resolution, and the photo's camera metadata."""

from __future__ import annotations

import struct
import zlib
from fractions import Fraction
from numbers import Real
from pathlib import Path

import numpy as np

from . import _accel
from .image import Image, each
from .raw.tiff import EXIF_IFD, _le_value, _pack_ifd, read_ifd

ROWS_PER_STRIP = 64
BYTE, ASCII, SHORT, LONG, RATIONAL, UNDEFINED = 1, 2, 3, 4, 5, 7

# Capture metadata describes the source photo, not the new TIFF's dimensions or pixel encoding.
_CAMERA_TAGS = {
    33434, 33437, 34850, 34855, 34864, 34865, 34866, 34867, 34868, 34869, 36864, 36867, 36868,
    36880, 36881, 36882, 37377, 37378, 37379, 37380, 37381, 37383, 37384, 37385, 37386,
    37520, 37521, 37522, 41986, 41987, 41989, 42034, 42035, 42036,
}


def _resolution(dpi: float | tuple[float, float] | None) -> list[bytes]:
    """Pack both DPI axes as unsigned TIFF rationals, or omit both."""
    axes = dpi if isinstance(dpi, tuple) else (dpi, dpi)
    max_uint = (1 << 32) - 1
    if len(axes) != 2 or not all(isinstance(axis, Real) and 0 < axis <= max_uint for axis in axes):
        return []
    values = []
    for axis in axes:
        value = float(axis)
        denom_limit = min(10_000, int(max_uint / max(value, 1)))
        rational = Fraction(value).limit_denominator(denom_limit)
        if not rational:
            return []
        values.append(struct.pack("<II", rational.numerator, rational.denominator))
    return values


def _camera_entries(exif: bytes | None) -> list[tuple[int, int, int, bytes]]:
    """Read capture tags from a sub-IFD, with a fallback for flat EXIF blobs."""
    if not isinstance(exif, bytes) or len(exif) < 8 or exif[:4] not in (b"II*\0", b"MM\0*"):
        return []
    order = "<" if exif[:2] == b"II" else ">"
    try:
        first = read_ifd(exif, struct.unpack_from(order + "I", exif, 4)[0], 0, order)
    except (ValueError, struct.error):
        return []
    candidates = dict(first)
    pointer = first.get(EXIF_IFD)
    if pointer is not None and pointer.type == LONG and pointer.count == 1:
        try:
            candidates.update(read_ifd(exif, int(pointer.value), 0, order))
        except (ValueError, struct.error):
            pass
    result = []
    for tag, entry in candidates.items():
        if tag in _CAMERA_TAGS and 0 < entry.size <= 1 << 16 and entry.type in (ASCII, SHORT, LONG, RATIONAL, UNDEFINED, 10):
            value = _le_value(entry)
            if value is not None:
                result.append((tag, entry.type, entry.count, value))
    return result


def _predict(block: np.ndarray, c: int) -> np.ndarray:
    """TIFF predictor 2: each sample minus the same channel one pixel to the left (wrapping)."""
    out = block.copy()
    out[:, c:] = block[:, c:] - block[:, :-c]
    return out


def _packer(middle: bytes, level: int):
    """What packs a strip. With pixport-native, at the usual level, libdeflate: at its quickest where the middle strip
    gets no smaller by trying harder (photos)."""
    if level != 6 or not _accel.has("png_deflate"):
        return lambda raw: zlib.compress(raw, level)
    fast, usual = (len(_accel.native.png_deflate(middle, n, 1, len(middle))) for n in (1, 6))
    own = 1 if fast <= usual * 1.01 else 6
    return lambda raw: _accel.native.png_deflate(raw, own, 1, len(raw))


def encode(pixels: np.ndarray, *, icc: bytes | None = None, text: dict[int, str] | None = None, level: int = 6,
           dpi: float | tuple[float, float] | None = None, exif: bytes | None = None, xmp: bytes | None = None) -> bytes:
    if pixels.ndim == 2:
        pixels = pixels[:, :, None]
    h, w, c = pixels.shape
    if c not in (1, 2, 3, 4) or pixels.dtype not in (np.uint8, np.uint16):
        raise ValueError("TIFF takes 1 to 4 channels of 8 or 16 bits")
    bits = 16 if pixels.dtype == np.uint16 else 8
    flat = np.ascontiguousarray(pixels).reshape(h, w * c)

    def rows(y: int) -> bytes:
        return _predict(flat[y:y + ROWS_PER_STRIP], c).astype("<u2" if bits == 16 else np.uint8, copy=False).tobytes()
    pack = _packer(rows(h // 2 // ROWS_PER_STRIP * ROWS_PER_STRIP), level)
    strips = each(lambda y: pack(rows(y)), range(0, h, ROWS_PER_STRIP))
    entries: list[tuple[int, int, int, bytes]] = []  # tag, type, count, value bytes

    def add(tag, typ, values):
        if typ in (BYTE, ASCII, UNDEFINED):
            data = values if isinstance(values, bytes) else values.encode("latin-1", "replace") + b"\0"
            entries.append((tag, typ, len(data), data))
        else:
            fmt = {SHORT: "<H", LONG: "<I"}[typ]
            entries.append((tag, typ, len(values), b"".join(struct.pack(fmt, v) for v in values)))

    photometric = 2 if c >= 3 else 1
    add(256, LONG, [w])
    add(257, LONG, [h])
    add(258, SHORT, [bits] * c)
    add(259, SHORT, [8])  # Deflate
    add(262, SHORT, [photometric])
    for tag, value in sorted((text or {}).items()):
        if value:
            add(tag, ASCII, value)
    add(273, LONG, [0] * len(strips))
    add(274, SHORT, [1])  # upright
    add(277, SHORT, [c])
    add(278, LONG, [ROWS_PER_STRIP])
    add(279, LONG, [len(s) for s in strips])
    add(284, SHORT, [1])
    resolution = _resolution(dpi)
    if resolution:
        entries.extend((tag, RATIONAL, 1, val) for tag, val in zip((282, 283), resolution))
        add(296, SHORT, [2])  # inches
    add(317, SHORT, [2])  # horizontal predictor
    if c in (2, 4):
        add(338, SHORT, [2])  # unassociated alpha
    if xmp:
        add(700, BYTE, xmp)
    if icc:
        add(34675, UNDEFINED, icc)
    camera = _camera_entries(exif)
    if camera:
        add(EXIF_IFD, LONG, [0])
    entries.sort(key=lambda e: e[0])
    ifd_size = 2 + 12 * len(entries) + 4
    pos = 8 + ifd_size
    extra = []
    for _tag, _typ, _count, data in entries:  # values over 4 bytes go after the IFD
        if len(data) > 4:
            extra.append(data + (b"\0" if len(data) % 2 else b""))
    # The EXIF sub-IFD is before the strips; all of its offsets are relative to the TIFF header.
    camera_at = pos + sum(len(x) for x in extra)
    camera_ifd = _pack_ifd(camera, camera_at) if camera else b""
    if camera:
        i = next(i for i, e in enumerate(entries) if e[0] == EXIF_IFD)
        entries[i] = (EXIF_IFD, LONG, 1, struct.pack("<I", camera_at))
    camera_ifd += b"\0" * (len(camera_ifd) % 2)
    data_start = camera_at + len(camera_ifd)
    offsets, at = [], data_start
    for s in strips:
        offsets.append(at)
        at += len(s)
    i = next(i for i, e in enumerate(entries) if e[0] == 273)
    entries[i] = (273, LONG, len(offsets), b"".join(struct.pack("<I", o) for o in offsets))
    ifd = [struct.pack("<H", len(entries))]
    blobs, at = [], pos
    for tag, typ, count, data in entries:
        if len(data) <= 4:
            ifd.append(struct.pack("<HHI", tag, typ, count) + data.ljust(4, b"\0"))
        else:
            ifd.append(struct.pack("<HHII", tag, typ, count, at))
            padded = data + (b"\0" if len(data) % 2 else b"")
            blobs.append(padded)
            at += len(padded)
    ifd.append(struct.pack("<I", 0))
    return b"II*\0" + struct.pack("<I", 8) + b"".join(ifd) + b"".join(blobs) + camera_ifd + b"".join(strips)


def write(img: Image, path: Path, bits: int | None = None, *, exposure: float = 0.0,
          tonemap: str = "clip", level: int = 6) -> None:
    if bits is None:
        bits = 16 if img.transfer == "linear" or img.metadata.get("bits", 8) > 8 else 8
    px = img.to_srgb(bits=bits, exposure=exposure, tonemap=tonemap)
    md = img.metadata
    text = {271: str(md.get("make", "") or ""), 272: str(md.get("model", "") or ""),
            306: str(md.get("datetime", "") or ""), 305: "pixport"}
    Path(path).write_bytes(encode(px, icc=img.display_icc(), text=text, level=level,
                                 dpi=md.get("dpi"), exif=md.get("exif"), xmp=md.get("xmp")))
