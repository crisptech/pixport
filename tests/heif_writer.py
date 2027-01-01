"""A small HEIF writer for pixport's tests: HEVC pictures (taken from files pillow-heif wrote) put in
containers of our own making, with grids, identity items, rotation, mirroring, clean apertures,
alpha, Exif and XMP, data in idat, and the item location box in each of its versions."""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass, field

import numpy as np


def box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", 8 + len(payload)) + kind + payload


def full(kind: bytes, version: int, flags: int, payload: bytes) -> bytes:
    return box(kind, struct.pack(">I", (version << 24) | flags) + payload)


def hevc_of(px: np.ndarray, quality: int = 90, bits: int = 8) -> tuple[bytes, bytes]:
    """(hvcC payload, item data) of a picture encoded by pillow-heif (x265)."""
    import pillow_heif

    from pixport import heif

    mode = {3: "RGB", 4: "RGBA"}[px.shape[2]] if bits == 8 else "RGB;16"
    if bits != 8:
        px = px.astype(np.uint16) * 257 if px.dtype != np.uint16 else px  # 16-bit samples, written as 10 bits
    f = pillow_heif.from_bytes(mode=mode, size=(px.shape[1], px.shape[0]), data=np.ascontiguousarray(px).tobytes())
    out = io.BytesIO()
    f.save(out, quality=quality)
    h = heif.parse(out.getvalue())
    it = h.items[h.primary]
    s, e = h.prop(it, b"hvcC")
    return h.data[s:e], h.item_data(it)


@dataclass
class Item:
    id: int
    type: bytes
    data: bytes = b""
    props: list = field(default_factory=list)  # (property box, essential)
    hidden: bool = False
    in_idat: bool = False
    content_type: str = ""


def hvcc(payload: bytes) -> bytes:
    return box(b"hvcC", payload)


def ispe(w: int, h: int) -> bytes:
    return full(b"ispe", 0, 0, struct.pack(">II", w, h))


def irot(quarter_turns: int) -> bytes:
    return box(b"irot", bytes([quarter_turns & 3]))


def imir(axis: int) -> bytes:
    return box(b"imir", bytes([axis & 1]))


def clap(w: int, h: int, x_off: int = 0, y_off: int = 0) -> bytes:
    return box(b"clap", struct.pack(">IIIIiIiI", w, 1, h, 1, x_off, 1, y_off, 1))


def nclx(primaries: int = 1, transfer: int = 13, matrix: int = 6, full_range: bool = True) -> bytes:
    return box(b"colr", b"nclx" + struct.pack(">HHHB", primaries, transfer, matrix, 0x80 if full_range else 0))


def icc(profile: bytes) -> bytes:
    return box(b"colr", b"prof" + profile)


def alpha_type() -> bytes:
    return full(b"auxC", 0, 0, b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0")


def grid(rows: int, cols: int, w: int, h: int) -> bytes:
    return struct.pack(">BBBBHH", 0, 0, rows - 1, cols - 1, w, h)


def heif(items: list[Item], primary: int, refs: list[tuple[bytes, int, list[int]]] = (), iloc_version: int = 1,
         brands: tuple[bytes, ...] = (b"heic", b"mif1")) -> bytes:
    """The file: ftyp, meta (hdlr, pitm, iinf, iref, iprp, iloc, idat) and mdat."""
    ftyp = box(b"ftyp", brands[0] + struct.pack(">I", 0) + b"".join(brands))
    hdlr = full(b"hdlr", 0, 0, b"\0" * 4 + b"pict" + b"\0" * 12 + b"\0")
    pitm = full(b"pitm", 0, 0, struct.pack(">H", primary))
    infes = []
    for it in items:
        body = struct.pack(">HH", it.id, 0) + it.type + b"\0"
        if it.type == b"mime":
            body += it.content_type.encode() + b"\0"
        infes.append(full(b"infe", 2, 1 if it.hidden else 0, body))
    iinf = full(b"iinf", 0, 0, struct.pack(">H", len(items)) + b"".join(infes))
    iref = full(b"iref", 0, 0, b"".join(box(k, struct.pack(">HH", f, len(t)) + b"".join(struct.pack(">H", x) for x in t))
                                       for k, f, t in refs)) if refs else b""
    ipco_list: list[bytes] = []
    assoc = []
    for it in items:
        a = []
        for p, essential in it.props:
            if p not in ipco_list:
                ipco_list.append(p)
            a.append((ipco_list.index(p) + 1) | (0x80 if essential else 0))
        assoc.append((it.id, a))
    ipco = box(b"ipco", b"".join(ipco_list))
    ipma = full(b"ipma", 0, 0, struct.pack(">I", len(assoc)) + b"".join(
        struct.pack(">HB", i, len(a)) + bytes(a) for i, a in assoc))
    iprp = box(b"iprp", ipco + ipma)
    idat_data = b"".join(it.data for it in items if it.in_idat)
    idat = box(b"idat", idat_data) if idat_data else b""

    def iloc(mdat_start: int) -> bytes:
        rows = []
        mdat_pos, idat_pos = mdat_start, 0
        for it in items:
            if not it.data:
                continue
            method = 1 if it.in_idat else 0
            off = idat_pos if it.in_idat else mdat_pos
            if it.in_idat:
                idat_pos += len(it.data)
            else:
                mdat_pos += len(it.data)
            idw = 4 if iloc_version == 2 else 2
            row = it.id.to_bytes(idw, "big")
            if iloc_version:
                row += struct.pack(">H", method)
            row += struct.pack(">H", 0) + struct.pack(">I", 0) + struct.pack(">H", 1) + struct.pack(">II", off, len(it.data))
            rows.append(row)
        count = struct.pack(">I" if iloc_version == 2 else ">H", len(rows))
        return full(b"iloc", iloc_version, 0, bytes([0x44, 0x40]) + count + b"".join(rows))

    def meta(mdat_start: int) -> bytes:
        return full(b"meta", 0, 0, hdlr + pitm + iinf + iref + iprp + iloc(mdat_start) + idat)

    head = len(ftyp) + len(meta(0)) + 8
    mdat = box(b"mdat", b"".join(it.data for it in items if it.data and not it.in_idat))
    return ftyp + meta(head) + mdat
