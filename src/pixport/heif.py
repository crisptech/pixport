"""HEIF / HEIC (ISO/IEC 23008-12) still pictures coded with HEVC, read with pixport-native's own
HEVC decoder.

The container is read here: the file type, the meta box (handler, primary item, item infos,
locations, references, properties) and the items' data. The primary picture is decoded (a grid of
tiles is put together), turned upright as its properties say (clean aperture, rotation and
mirroring, in the order the file gives them), with alpha from its auxiliary alpha picture, and
its ICC profile, Exif and XMP kept. Thumbnails, depth and gain maps are left alone. Pictures
coded another way (AV1, JPEG, uncompressed) and properties marked essential that this reader
doesn't know are refused with UnsupportedError. Reading gives 8-bit or 10-bit ``"srgb"`` values
in the picture's own colour space (``metadata["icc"]`` or ``metadata["nclx"]`` say which).

``register_pillow()`` lets ``PIL.Image.open`` read HEIC through pixport.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import _accel, limits
from .errors import PixportError, UnsupportedError
from .image import Image, threads, upright_exif

NATIVE_MAX_PIXELS = 1 << 28  # the budget pixport-native keeps to when it is given none
MAX_TILES = 4096  # grids larger than this are refused before anything is decoded
MAX_BOXES = 100_000
BRANDS = {b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"mif1", b"msf1", b"miaf", b"mif2", b"MiHE",
          b"MiPr", b"avif", b"avis", b"jpeg", b"jpgs"}
HEVC_BRANDS = {b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx"}
ALPHA_TYPES = ("urn:mpeg:mpegB:cicp:systems:auxiliary:alpha", "urn:mpeg:hevc:2015:auxid:1")
# properties this reader understands, so their being marked essential is no reason to refuse a file
KNOWN = {b"hvcC", b"ispe", b"colr", b"pixi", b"irot", b"imir", b"clap", b"auxC", b"pasp", b"clli", b"mdcv",
         b"cclv", b"amve", b"rloc", b"lsel", b"udes"}
OTHER_CODECS = {b"av01": "AV1 (AVIF)", b"jpeg": "JPEG", b"unci": "uncompressed", b"vvc1": "VVC (H.266)",
                b"avc1": "AVC (H.264)", b"j2k1": "JPEG 2000", b"mski": "mask", b"iovl": "overlay",
                b"tmap": "tone-mapped"}


def _native():
    n = _accel.native
    if n is None or not hasattr(n, "heif_decode"):
        raise UnsupportedError("HEIC needs pixport-native (pip install pixport-native)")
    return n


def available() -> bool:
    """Whether HEIC can be read here (pixport-native with its HEVC decoder is installed)."""
    n = _accel.native
    return n is not None and hasattr(n, "heif_decode")


def is_heif(head: bytes) -> bool:
    """Whether the first bytes of a file are an HEIF file type box with an HEVC brand."""
    if len(head) < 12 or head[4:8] != b"ftyp":
        return False
    size = struct.unpack(">I", head[:4])[0]
    brands = [head[8:12]] + [head[i:i + 4] for i in range(16, min(size, len(head)) - 3, 4)]
    return any(b in HEVC_BRANDS for b in brands)


@dataclass
class Item:
    id: int
    type: bytes = b""
    hidden: bool = False
    content_type: str = ""
    method: int = 0
    base: int = 0
    extents: list = field(default_factory=list)  # (offset, length)
    props: list = field(default_factory=list)  # (index, essential)


@dataclass
class Heif:
    data: bytes
    brands: list
    primary: int
    items: dict
    refs: dict  # (type, from) -> [to ...]
    props: list  # (type, payload start, payload end) by 1-based index - 1
    idat: tuple | None

    def item_data(self, item: Item) -> bytes:
        """An item's bytes from its extents, in the file (method 0) or in idat (method 1)."""
        if item.method == 0:
            src, lo, hi = self.data, 0, len(self.data)
        elif item.method == 1:
            if self.idat is None:
                raise PixportError("an HEIC item lives in an idat box the file doesn't have")
            src, (lo, hi) = self.data, self.idat
        else:
            raise UnsupportedError("HEIC items made from other items (iloc construction method 2) aren't read")
        total = sum(n for _o, n in item.extents)
        if total > len(self.data) + 16:
            raise PixportError("an HEIC item claims more data than the file holds")
        parts = []
        for off, n in item.extents:
            start = lo + item.base + off
            end = hi if n == 0 else start + n
            if start < lo or end > hi or start > end:
                raise PixportError("an HEIC item's data lies outside the file")
            parts.append(src[start:end])
        return b"".join(parts)

    def prop(self, item: Item, kind: bytes):
        """(payload start, end) of the item's first property of a kind, or None."""
        for i, _e in item.props:
            t, s, e = self.props[i]
            if t == kind:
                return s, e
        return None

    def refs_from(self, kind: bytes, item_id: int) -> list:
        return self.refs.get((kind, item_id), [])

    def refs_to(self, kind: bytes, item_id: int) -> list:
        return [f for (k, f), tos in self.refs.items() if k == kind and item_id in tos]


def _boxes(d: bytes, start: int, end: int):
    """(type, payload start, box end) of each box between start and end."""
    pos = start
    n = 0
    while pos + 8 <= end:
        size, kind = struct.unpack_from(">I4s", d, pos)
        head = 8
        if size == 1:
            if pos + 16 > end:
                raise PixportError("an HEIC box is cut short")
            size = struct.unpack_from(">Q", d, pos + 8)[0]
            head = 16
        elif size == 0:
            size = end - pos
        if size < head or pos + size > end:
            raise PixportError(f"an HEIC {kind.decode('latin-1')!r} box runs past its parent")
        yield kind, pos + head, pos + size
        pos += size
        n += 1
        if n > MAX_BOXES:
            raise PixportError("an HEIC file has too many boxes")


def _uint(d: bytes, pos: int, size: int) -> int:
    if size == 0:
        return 0
    if size == 4:
        return struct.unpack_from(">I", d, pos)[0]
    if size == 8:
        return struct.unpack_from(">Q", d, pos)[0]
    if size == 2:
        return struct.unpack_from(">H", d, pos)[0]
    if size == 1:
        return d[pos]
    raise PixportError(f"an HEIC field is {size} bytes long")


# what a damaged container makes the box reading raise; turned into PixportError
DAMAGE = (struct.error, IndexError, KeyError, ValueError, OverflowError, UnicodeDecodeError)


def parse(data: bytes) -> Heif:
    """The container's structure (nothing decoded yet)."""
    try:
        return _parse(bytes(data))
    except PixportError:
        raise
    except DAMAGE as e:
        raise PixportError(f"a damaged HEIF file ({type(e).__name__}: {e})") from None


def _parse(d: bytes) -> Heif:
    top = list(_boxes(d, 0, len(d)))
    if not top or top[0][0] != b"ftyp":
        raise PixportError("not an HEIF file (no file type box first)")
    _k, s, e = top[0]
    brands = [d[s:s + 4]] + [d[i:i + 4] for i in range(s + 8, e - 3, 4)]
    meta = next(((s, e) for k, s, e in top if k == b"meta"), None)
    if meta is None:
        raise PixportError("an HEIF file without a meta box")
    ms, me = meta[0] + 4, meta[1]  # full box
    if ms > me:
        raise PixportError("an HEIF meta box is cut short")
    primary = None
    items: dict[int, Item] = {}
    refs: dict = {}
    props: list = []
    assoc: list = []
    idat = None
    handler = None
    for kind, s, e in _boxes(d, ms, me):
        if kind == b"hdlr":
            handler = d[s + 8:s + 12]
        elif kind == b"pitm":
            primary = _uint(d, s + 4, 4 if d[s] else 2)
        elif kind == b"iinf":
            v = d[s]
            pos = s + 4 + (4 if v else 2)
            for k2, s2, _e2 in _boxes(d, pos, e):
                if k2 != b"infe":
                    continue
                v2 = d[s2]
                if v2 < 2:
                    continue  # versions 0 and 1 describe files, not pictures
                hidden = bool(d[s2 + 3] & 1)
                iid = _uint(d, s2 + 4, 4 if v2 >= 3 else 2)
                p = s2 + 4 + (4 if v2 >= 3 else 2) + 2
                it = items.setdefault(iid, Item(iid))
                it.type = d[p:p + 4]
                it.hidden = hidden
                if it.type == b"mime":
                    name_end = d.find(b"\0", p + 4, _e2)
                    if name_end >= 0:
                        ct_end = d.find(b"\0", name_end + 1, _e2)
                        it.content_type = d[name_end + 1:ct_end if ct_end >= 0 else _e2].decode("latin-1")
        elif kind == b"iloc":
            v = d[s]
            if v > 2:
                raise UnsupportedError(f"HEIC item locations version {v} aren't read")
            off_size, len_size = d[s + 4] >> 4, d[s + 4] & 15
            base_size, idx_size = d[s + 5] >> 4, (d[s + 5] & 15 if v else 0)
            count = _uint(d, s + 6, 4 if v == 2 else 2)
            pos = s + 6 + (4 if v == 2 else 2)
            for _ in range(count):
                iid = _uint(d, pos, 4 if v == 2 else 2)
                pos += 4 if v == 2 else 2
                method = 0
                if v:
                    method = _uint(d, pos, 2) & 15
                    pos += 2
                pos += 2  # data_reference_index
                base = _uint(d, pos, base_size)
                pos += base_size
                n = _uint(d, pos, 2)
                pos += 2
                ext = []
                for _x in range(n):
                    pos += idx_size
                    off = _uint(d, pos, off_size)
                    pos += off_size
                    ln = _uint(d, pos, len_size)
                    pos += len_size
                    ext.append((off, ln))
                if pos > e:
                    raise PixportError("an HEIC item location box is cut short")
                it = items.setdefault(iid, Item(iid))
                it.method, it.base, it.extents = method, base, ext
        elif kind == b"iref":
            wide = d[s] != 0
            for k2, s2, e2 in _boxes(d, s + 4, e):
                frm = _uint(d, s2, 4 if wide else 2)
                p = s2 + (4 if wide else 2)
                n = _uint(d, p, 2)
                p += 2
                if p + n * (4 if wide else 2) > e2:
                    raise PixportError("an HEIC item reference box is cut short")
                tos = [_uint(d, p + i * (4 if wide else 2), 4 if wide else 2) for i in range(n)]
                refs.setdefault((k2, frm), []).extend(tos)
        elif kind == b"iprp":
            for k2, s2, e2 in _boxes(d, s, e):
                if k2 == b"ipco":
                    props.extend(_boxes(d, s2, e2))
                elif k2 == b"ipma":
                    assoc.append((s2, e2))
        elif kind == b"idat":
            idat = (s, e)
    if handler != b"pict":
        raise PixportError("an HEIF file whose meta box isn't for pictures")
    for s, e in assoc:
        v, flags = d[s], d[s + 3]
        n = _uint(d, s + 4, 4)
        pos = s + 8
        for _ in range(n):
            iid = _uint(d, pos, 4 if v else 2)
            pos += 4 if v else 2
            count = d[pos]
            pos += 1
            it = items.get(iid)
            for _x in range(count):
                if flags & 1:
                    a = _uint(d, pos, 2)
                    pos += 2
                    essential, index = bool(a >> 15), a & 0x7FFF
                else:
                    a = d[pos]
                    pos += 1
                    essential, index = bool(a >> 7), a & 0x7F
                if index == 0:
                    continue
                if index > len(props):
                    raise PixportError("an HEIC item uses a property the file doesn't have")
                if it is not None:
                    it.props.append((index - 1, essential))
            if pos > e:
                raise PixportError("an HEIC property association box is cut short")
    if primary is None or primary not in items:
        raise PixportError("an HEIF file without its primary picture")
    return Heif(d, brands, primary, items, refs, props, idat)


# ---- the primary picture's parts ----

def _ispe(h: Heif, it: Item) -> tuple[int, int] | None:
    p = h.prop(it, b"ispe")
    if p is None:
        return None
    return struct.unpack_from(">II", h.data, p[0] + 4)


def _check_essential(h: Heif, it: Item) -> None:
    for i, essential in it.props:
        kind = h.props[i][0]
        if essential and kind not in KNOWN:
            raise UnsupportedError(f"this HEIC picture needs a property pixport doesn't read ({kind.decode('latin-1')!r})")


def _hevc_units(h: Heif, it: Item) -> tuple[bytes, int]:
    """The tile's HEVC data: the hvcC parameter sets, then the item's NAL units, each prefixed by
    its length (length_size bytes)."""
    if it.type != b"hvc1":
        raise UnsupportedError(_codec_message(it.type))
    _check_essential(h, it)
    p = h.prop(it, b"hvcC")
    if p is None:
        raise PixportError("an HEVC picture in an HEIC file has no decoder configuration (hvcC)")
    d = h.data
    s, e = p
    if e - s < 23:
        raise PixportError("an HEIC decoder configuration (hvcC) is cut short")
    length_size = (d[s + 21] & 3) + 1
    if length_size == 3:
        raise PixportError("an HEIC decoder configuration has 3-byte NAL lengths")
    out = bytearray()
    pos = s + 23
    for _ in range(d[s + 22]):
        if pos + 3 > e:
            raise PixportError("an HEIC decoder configuration (hvcC) is cut short")
        n = _uint(d, pos + 1, 2)
        pos += 3
        for _x in range(n):
            ln = _uint(d, pos, 2)
            if pos + 2 + ln > e:
                raise PixportError("an HEIC decoder configuration (hvcC) is cut short")
            out += ln.to_bytes(length_size, "big") + d[pos + 2:pos + 2 + ln]
            pos += 2 + ln
    out += h.item_data(it)
    return bytes(out), length_size


def _check_hvcc(h: Heif, it: Item) -> None:
    """Refuses, before anything is decoded, HEVC pictures the decoder doesn't read: chroma other
    than 4:2:0 or none, more than 10 bits."""
    if it.type != b"hvc1":
        raise UnsupportedError(_codec_message(it.type))
    _check_essential(h, it)
    p = h.prop(it, b"hvcC")
    if p is None:
        raise PixportError("an HEVC picture in an HEIC file has no decoder configuration (hvcC)")
    s, e = p
    if e - s < 23:
        raise PixportError("an HEIC decoder configuration (hvcC) is cut short")
    d = h.data
    chroma = d[s + 16] & 3
    if chroma not in (0, 1):
        raise UnsupportedError(f"HEVC with {('4:2:2', '4:4:4')[chroma - 2]} chroma (only 4:2:0 and monochrome are read)")
    if (d[s + 17] & 7) > 2 or (d[s + 18] & 7) > 2:
        raise UnsupportedError("HEVC with more than 10 bits a sample (Main and Main 10 are read)")


def _codec_message(kind: bytes) -> str:
    name = OTHER_CODECS.get(kind)
    if name:
        return f"HEIF pictures coded as {name} aren't read by pixport (only HEVC)"
    return f"HEIF pictures of type {kind.decode('latin-1')!r} aren't read by pixport"


def _layout(h: Heif, it: Item, depth: int = 0) -> dict:
    """How to decode an item: its HEVC tiles, the grid they make and the output size."""
    if it.type == b"grid":
        _check_essential(h, it)
        g = h.item_data(it)
        if len(g) < 8:
            raise PixportError("an HEIC grid description is cut short")
        wide = g[1] & 1
        rows, cols = g[2] + 1, g[3] + 1
        if wide:
            if len(g) < 12:
                raise PixportError("an HEIC grid description is cut short")
            w, hh = struct.unpack_from(">II", g, 4)
        else:
            w, hh = struct.unpack_from(">HH", g, 4)
        limits.check(w, hh)
        tiles = h.refs_from(b"dimg", it.id)
        if len(tiles) != rows * cols:
            raise PixportError(f"an HEIC grid of {rows} x {cols} has {len(tiles)} tiles")
        if rows * cols > MAX_TILES:
            raise PixportError(f"an HEIC grid of {rows * cols} tiles is more than pixport reads")
        items = []
        for t in tiles:
            ti = h.items.get(t)
            if ti is None:
                raise PixportError("an HEIC grid tile isn't there")
            items.append(ti)
        for ti in {t.id: t for t in items}.values():
            _check_hvcc(h, ti)
        size = _ispe(h, items[0])
        if size is None:
            raise PixportError("an HEIC grid tile has no size (ispe)")
        tw, th = size
        limits.check(tw * cols, th * rows, "grid of tiles")
        if tw * cols < w or th * rows < hh or tw * (cols - 1) >= w or th * (rows - 1) >= hh:
            raise PixportError("an HEIC grid's tiles don't cover its picture")
        return {"tiles": items, "rows": rows, "cols": cols, "width": w, "height": hh, "tile": (tw, th)}
    if it.type == b"hvc1":
        _check_hvcc(h, it)
        size = _ispe(h, it)
        if size is None:
            raise PixportError("an HEIC picture has no size (ispe)")
        w, hh = size
        limits.check(w, hh)
        return {"tiles": [it], "rows": 1, "cols": 1, "width": w, "height": hh, "tile": (w, hh)}
    if it.type == b"iden":
        _check_essential(h, it)
        return _layout(h, _iden_source(h, it, depth), depth + 1)
    raise UnsupportedError(_codec_message(it.type))


def _iden_source(h: Heif, it: Item, depth: int) -> Item:
    """The one picture an identity derived item shows."""
    src = h.refs_from(b"dimg", it.id)
    if len(src) != 1 or src[0] not in h.items:
        raise PixportError("an HEIC identity picture without one picture to show")
    if depth >= 8:
        raise PixportError("an HEIC file derives a picture from itself or too deeply")
    return h.items[src[0]]


def _colour(h: Heif, it: Item, lay: dict) -> tuple[dict | None, bytes | None]:
    """The nclx values and the ICC profile, from the item or else its first tile."""
    nclx, icc = None, None
    for src in (it, lay["tiles"][0]):
        for i, _e in src.props:
            t, s, e = h.props[i]
            if t != b"colr" or e - s < 4:
                continue
            kind = h.data[s:s + 4]
            if kind == b"nclx" and nclx is None and e - s >= 11:
                p, tr, m = struct.unpack_from(">HHH", h.data, s + 4)
                nclx = {"primaries": p, "transfer": tr, "matrix": m, "full_range": bool(h.data[s + 10] >> 7)}
            elif kind in (b"prof", b"rICC") and icc is None:
                icc = h.data[s + 4:e]
        if nclx is not None or icc is not None:
            break
    return nclx, icc


def _transforms(h: Heif, it: Item, depth: int = 0) -> list:
    """The item's clap, irot and imir properties in the order the file gives them, after those of
    the picture an identity item shows."""
    out = _transforms(h, _iden_source(h, it, depth), depth + 1) if it.type == b"iden" else []
    for i, _e in it.props:
        t, s, e = h.props[i]
        if t == b"irot" and e > s:
            out.append(("rot", h.data[s] & 3))
        elif t == b"imir" and e > s:
            out.append(("mir", h.data[s] & 1))
        elif t == b"clap" and e - s >= 32:
            out.append(("clap", struct.unpack_from(">IIIIiIiI", h.data, s)))
    return out


def _clap_box(w: int, hh: int, v) -> tuple[int, int, int, int]:
    """The clean aperture's (left, top, width, height) inside a w x hh picture."""
    wn, wd, hn, hd, xn, xd, yn, yd = v
    if not (wd and hd and xd and yd):
        raise PixportError("an HEIC clean aperture has a zero denominator")
    cw = wn / wd
    ch = hn / hd
    # its centre is horizOff, vertOff from the picture's centre
    left = xn / xd + (w - 1) / 2 - (cw - 1) / 2
    top = yn / yd + (hh - 1) / 2 - (ch - 1) / 2
    left, top = round(left), round(top)
    cw, ch = round(cw), round(ch)
    left, top = max(0, left), max(0, top)
    cw, ch = min(cw, w - left), min(ch, hh - top)
    if cw < 1 or ch < 1:
        raise PixportError("an HEIC clean aperture leaves nothing of the picture")
    return left, top, cw, ch


def output_size(w: int, hh: int, steps: list) -> tuple[int, int]:
    """The picture's size once its transforms are applied."""
    for kind, v in steps:
        if kind == "clap":
            _l, _t, w, hh = _clap_box(w, hh, v)
        elif kind == "rot" and v % 2:
            w, hh = hh, w
    return w, hh


def apply_transforms(px: np.ndarray, steps: list) -> np.ndarray:
    """Crop, rotate (anticlockwise, in quarter turns) and mirror as listed. Mirroring follows
    the conformance files' reading of imir (and other readers'): axis 0 turns the picture upside
    down ("vertically mirrored"), axis 1 swaps left and right."""
    for kind, v in steps:
        if kind == "clap":
            left, top, cw, ch = _clap_box(px.shape[1], px.shape[0], v)
            px = px[top:top + ch, left:left + cw]
        elif kind == "rot" and v:
            px = np.rot90(px, v)
        elif kind == "mir":
            px = px[::-1] if v == 0 else px[:, ::-1]
    return np.ascontiguousarray(px)


def _alpha_item(h: Heif, primary: Item) -> Item | None:
    for a in h.refs_to(b"auxl", primary.id):
        it = h.items.get(a)
        if it is None:
            continue
        p = h.prop(it, b"auxC")
        if p is None:
            continue
        s, e = p
        end = h.data.find(b"\0", s + 4, e)
        urn = h.data[s + 4:end if end >= 0 else e].decode("latin-1")
        if urn in ALPHA_TYPES:
            return it
    return None


def _metadata_items(h: Heif, primary: Item) -> tuple[bytes | None, bytes | None]:
    exif = xmp = None
    for m in h.refs_to(b"cdsc", primary.id):
        it = h.items.get(m)
        if it is None:
            continue
        if it.type == b"Exif" and exif is None:
            try:
                raw = h.item_data(it)
            except PixportError:
                continue
            if len(raw) >= 4:
                skip = struct.unpack(">I", raw[:4])[0]
                body = raw[4 + skip:] if 4 + skip <= len(raw) else b""
                if body.startswith(b"Exif\0\0"):
                    body = body[6:]
                exif = body or None
        elif it.type == b"mime" and "rdf+xml" in it.content_type and xmp is None:
            try:
                xmp = h.item_data(it) or None
            except PixportError:
                continue
    return exif, xmp


def _budget() -> dict:
    n = limits.max_pixels()
    return {} if n == NATIVE_MAX_PIXELS else {"max_pixels": n}


def _job(h: Heif, lay: dict) -> tuple:
    tiles = []
    length_size = None
    for t in lay["tiles"]:
        data, ls = _hevc_units(h, t)
        if length_size not in (None, ls):
            raise UnsupportedError("HEIC grid tiles with different NAL length sizes aren't read")
        length_size = ls
        tiles.append(data)
    return tiles, length_size, lay["cols"], lay["rows"], lay["width"], lay["height"]


def decode_parts(data: bytes, bits: int = 0) -> tuple[np.ndarray, int, dict]:
    """The primary picture as a (height, width, 3 or 4) uint8 array (bits 8) or uint16 array of
    its own bit depth (bits 0), upright, with its bit depth and metadata."""
    try:
        return _decode_parts(data, bits)
    except PixportError:
        raise
    except DAMAGE as e:
        raise PixportError(f"a damaged HEIF file ({type(e).__name__}: {e})") from None


def header(data: bytes) -> dict:
    """What PIL needs before decoding: the upright size, whether there is alpha, ICC, Exif and
    XMP. Refuses (UnsupportedError) what decode_parts would refuse for its format."""
    try:
        h = parse(data)
        primary = h.items[h.primary]
        lay = _layout(h, primary)
        w, hh = output_size(lay["width"], lay["height"], _transforms(h, primary))
        alpha = _alpha_item(h, primary)
        if alpha is not None:
            alay = _layout(h, alpha)
            if (alay["width"], alay["height"]) != (lay["width"], lay["height"]):
                alpha = None
        _nclx, icc = _colour(h, primary, lay)
        exif, xmp = _metadata_items(h, primary)
    except PixportError:
        raise
    except DAMAGE as e:
        raise PixportError(f"a damaged HEIF file ({type(e).__name__}: {e})") from None
    return {"size": (w, hh), "alpha": alpha is not None, "icc": icc, "exif": exif, "xmp": xmp}


def _decode_parts(data: bytes, bits: int) -> tuple[np.ndarray, int, dict]:
    n = _native()
    h = parse(data)
    primary = h.items[h.primary]
    lay = _layout(h, primary)
    nclx, icc = _colour(h, primary, lay)
    alpha = _alpha_item(h, primary)
    alpha_job = None
    if alpha is not None:
        alay = _layout(h, alpha)
        if (alay["width"], alay["height"]) != (lay["width"], lay["height"]):
            alpha_job = None  # an alpha plane of another size is left out rather than scaled
        else:
            alpha_job = _job(h, alay)
    matrix = nclx["matrix"] if nclx else -1
    full = int(nclx["full_range"]) if nclx else -1
    px, depth = n.heif_decode(_job(h, lay), alpha_job, matrix, full, bits, threads=threads(), premultiplied=bool(
        alpha is not None and h.refs_from(b"prem", primary.id)), **_budget())
    px = apply_transforms(px, _transforms(h, primary))
    exif, xmp = _metadata_items(h, primary)
    meta: dict = {"bits": depth}
    if icc:
        meta["icc"] = icc
    if nclx:
        meta["nclx"] = nclx
    if exif:
        meta["exif"] = exif
    if xmp:
        meta["xmp"] = xmp
    return px, depth, meta


def decode(data: bytes) -> Image:
    """An HEIC file's bytes as an Image (see the module notes)."""
    px, depth, meta = decode_parts(data, 0)
    scale = np.float32(1 / ((1 << depth) - 1))
    pixels = px.astype(np.float32) * scale
    if "exif" in meta:
        meta["exif"] = upright_exif(meta["exif"])
    return Image(pixels, "srgb", meta, "heic")


def read(path: str | os.PathLike, fmt: str = "heic", **_options) -> Image:
    """Decode a .heic file's primary picture."""
    _native()
    return decode(Path(path).read_bytes())


# ---- PIL.Image.open ----

_registered = False


def register_pillow(first: bool = True) -> bool:
    """Lets PIL.Image.open read HEIC files through pixport (ahead of any other HEIF opener when
    ``first``). Files pixport doesn't read (other codecs, unknown essential properties) are left
    to the next opener. Returns whether pixport-native is here to do it."""
    global _registered
    if not available():
        return False
    from PIL import Image as PILImage

    from . import _pillow

    if not _registered:
        _pillow.register(PILImage)
        _registered = True
    if first:
        ids = PILImage.ID
        if _pillow.FORMAT in ids:
            ids.remove(_pillow.FORMAT)
        ids.insert(0, _pillow.FORMAT)
    return True
