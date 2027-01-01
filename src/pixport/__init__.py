"""pixport: camera RAW, GIMP XCF, OpenEXR, Radiance HDR, JPEG XL and HEIC pictures in Python with NumPy.

    import pixport
    img = pixport.read("photo.cr3")          # an Image: pixels as a NumPy array, plus metadata
    rgb = img.to_srgb(bits=8)                # display-ready sRGB, (height, width, 3) uint8
    pixport.write(img, "photo.exr")          # EXR, HDR and JPEG XL can be written

Formats (``pixport.formats()``): RAW from Canon (CR2, CR3), Nikon (NEF), Sony (ARW), Olympus/OM
(ORF), Panasonic (RW2), Fujifilm (RAF, Bayer and X-Trans), Pentax (PEF) and any DNG; GIMP's XCF
(layers composited as GIMP shows them); OpenEXR; Radiance HDR; JPEG XL; HEIF / HEIC (read with
pixport-native's own HEVC decoder; ``pixport.heif.register_pillow()`` lets PIL.Image.open use it).

Colours (``pixport.colour``): the copy formats of a colour picker, harmonies, CIE Lab, CIEDE2000, WCAG
contrast, and 32,502 named colours with the perceptually nearest name (``pixport.colour.names``).
"""

from __future__ import annotations

__version__ = "0.3.0"

import importlib
from typing import TYPE_CHECKING

from .errors import PixportError, UnsupportedError

if TYPE_CHECKING:
    from .image import Image
    from .registry import detect, formats, read, write

__all__ = ["Image", "PixportError", "UnsupportedError", "__version__", "colour", "detect", "formats", "read", "write"]

# Loaded when first used: pictures need NumPy, and NumPy's start-up isn't free (its OpenBLAS commits hundreds of MB
# of private memory on a many-core PC), so a program that only wants colours (pixport.colour) never pays for it.
_LAZY = {"Image": ".image", "detect": ".registry", "formats": ".registry", "read": ".registry", "write": ".registry"}


def __getattr__(name: str):
    if name == "colour":  # colour maths and named colours (pixport.colour), loaded only when asked for
        return importlib.import_module(".colour", __name__)
    if name in _LAZY:
        value = getattr(importlib.import_module(_LAZY[name], __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
