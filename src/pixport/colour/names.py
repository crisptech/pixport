"""Named colours: 32,502 names from CSS (147), the xkcd colour survey (946) and meodai's color-names (31,409),
with the perceptually nearest name of any colour (CIEDE2000, not distance in RGB) and a search that goes both
ways (a name to its colour, a code to its names).

    from pixport.colour import names
    names.nearest((194, 65, 12))   # Named(name='...', hex='#....', source='names', delta_e=0.8)
    names.search("teal")           # every name with "teal" in it, plus names of a colour typed as a code
    names.named("#ff0000")         # the names of exactly this colour

The table (names.tsv.gz beside this file) is loaded the first time it's needed, about 50 ms.
"""

from __future__ import annotations

import gzip
import re
import threading
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import RGB, delta_e_many, lab, parse, rgb_of, to_hex

TABLE = Path(__file__).with_name("names.tsv.gz")
SOURCES = {"css": "CSS", "xkcd": "xkcd survey", "names": "color-names"}
CANDIDATES = 512  # nearest(): CIEDE2000 for this many names nearest in plain Lab distance


@dataclass(frozen=True)
class Named:
    name: str
    hex: str       # "#RRGGBB"
    source: str    # "css", "xkcd" or "names"
    delta_e: float = 0.0  # CIEDE2000 from the colour asked about (nearest), 0 for a search

    @property
    def rgb(self) -> RGB:
        return parse(self.hex)


def _fold(text: str) -> str:
    """Lower case without accents, so "zurich" finds "Zürich"."""
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))


class Names:
    """A table of named colours (the built-in one, or rows of (name, "#rrggbb", source) for tests)."""

    def __init__(self, rows=None):
        self._rows = rows
        self._lock = threading.Lock()
        self._ready = False

    def _load(self) -> None:
        if self._ready:
            return
        with self._lock:
            if self._ready:
                return
            if self._rows is None:
                text = gzip.decompress(TABLE.read_bytes()).decode("utf-8")
                rows = [line.split("\t") for line in text.splitlines() if line]
                self.names = [r[1] for r in rows]
                self.sources = [r[2] for r in rows]
                hexes = [r[0] for r in rows]
            else:
                self.names = [r[0] for r in self._rows]
                self.sources = [r[2] for r in self._rows]
                hexes = [r[1].lstrip("#").lower() for r in self._rows]
            self.hexes = hexes
            self.rgb = np.array([[int(h[i:i + 2], 16) for i in (0, 2, 4)] for h in hexes], dtype=np.uint8).reshape(-1, 3)
            self.labs = _labs(self.rgb)
            self.folded = [_fold(n) for n in self.names]
            self._ready = True

    def __len__(self) -> int:
        self._load()
        return len(self.names)

    def _named(self, i: int, de: float = 0.0) -> Named:
        return Named(self.names[i], "#" + self.hexes[i].upper(), self.sources[i], de)

    def nearest(self, rgb, k: int = 1, exact: bool = False) -> Named | list[Named]:
        """The perceptually nearest name (CIEDE2000), or the k nearest as a list when k > 1.

        For one name, CIEDE2000 is worked out for the CANDIDATES names nearest in plain Lab distance (a fraction of
        a millisecond) instead of all 32,502 (about 10 ms); the tests check this gives the same name as the full
        search, on thousands of colours. exact=True does the full search."""
        rgb = rgb_of(rgb)
        self._load()
        ref = lab(rgb)
        if k <= 1 and not exact and len(self.hexes) > CANDIDATES:
            d76 = np.einsum("ij,ij->i", self.labs - ref, self.labs - ref)
            near = np.argpartition(d76, CANDIDATES)[:CANDIDATES]
            d = delta_e_many(self.labs[near], ref)
            j = int(np.argmin(d))
            return self._named(int(near[j]), float(d[j]))
        d = delta_e_many(self.labs, ref)
        if k <= 1:
            i = int(np.argmin(d))
            return self._named(i, float(d[i]))
        order = np.argsort(d, kind="stable")[:k]
        return [self._named(int(i), float(d[i])) for i in order]

    def named(self, colour) -> list[Named]:
        """Every name of exactly this colour."""
        h = to_hex(parse(colour) if isinstance(colour, str) else colour)[1:].lower()
        self._load()
        return [self._named(i) for i, x in enumerate(self.hexes) if x == h]

    def search(self, query: str, limit: int = 400) -> tuple[list[Named], int]:
        """Both ways at once: names containing the words typed (any case, accents ignored), names whose code starts
        with what's typed when it looks like hex, and, when it's a whole colour in any format, the names of that
        colour and the nearest ones. Returns (up to limit matches, how many there are in all). Exact and nearest
        come first, then by name."""
        self._load()
        q = _fold(query.strip())
        if not q:
            order = sorted(range(len(self.names)), key=lambda i: self.folded[i])
            return [self._named(i) for i in order[:limit]], len(order)
        first: list[int] = []
        try:
            whole = parse(query)
        except ValueError:
            whole = None
        if whole is not None:
            d = delta_e_many(self.labs, lab(whole))
            first = [int(i) for i in np.argsort(d, kind="stable")[:8]]
        hexq = q.removeprefix("#")
        hexq = hexq if re.fullmatch(r"[0-9a-f]{1,6}", hexq) else None
        words = q.lstrip("#").split() if q.startswith("#") else q.split()
        found = set(first)
        rest = []
        for i, name in enumerate(self.folded):
            if i in found:
                continue
            # a name match counts whatever the words look like: "fade" and "bead" are names and hex alike
            if all(w in name for w in words) or (hexq is not None and self.hexes[i].startswith(hexq)):
                rest.append(i)
        rest.sort(key=lambda i: self.folded[i])
        hits = first + rest
        out = [self._named(i, float(d[i]) if whole is not None and i in first else 0.0) for i in hits[:limit]]
        return out, len(hits)


def _labs(rgb8: np.ndarray) -> np.ndarray:
    """Lab of many sRGB colours at once (the same maths as colour.lab)."""
    from . import M_XYZ, WHITE
    c = rgb8.astype(np.float64) / 255
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = lin @ np.array(M_XYZ).T / np.array(WHITE)
    d = 6 / 29
    f = np.where(xyz > d ** 3, np.cbrt(xyz), xyz / (3 * d * d) + 4 / 29)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], axis=1)


TABLE_NAMES = Names()  # the built-in table


def nearest(rgb, k: int = 1, exact: bool = False):
    return TABLE_NAMES.nearest(rgb, k, exact)


def named(colour) -> list[Named]:
    return TABLE_NAMES.named(colour)


def search(query: str, limit: int = 400) -> tuple[list[Named], int]:
    return TABLE_NAMES.search(query, limit)


__all__ = ["SOURCES", "TABLE_NAMES", "Named", "Names", "named", "nearest", "search"]
