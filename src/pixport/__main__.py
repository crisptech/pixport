"""pixport on the command line: ``pixport photo.cr3 photo.png`` (JPEG and the formats pixport
doesn't write itself need Pillow)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import PixportError, __version__, formats, read, write
from .image import upright_exif

_JPEG_MAX_APP1_PAYLOAD = 65533  # The 16-bit segment length includes its two length bytes.
_JPEG_MAX_XMP = _JPEG_MAX_APP1_PAYLOAD - len(b"http://ns.adobe.com/xap/1.0/\0")


def _same_file(src: Path, dst: Path) -> bool:
    try:
        if src.resolve() == dst.resolve():
            return True
    except OSError:
        pass
    try:
        return os.path.samefile(src, dst)
    except OSError:
        return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pixport", description="Convert camera RAW, XCF, EXR, HDR and JPEG XL pictures.")
    ap.add_argument("src", nargs="?")
    ap.add_argument("dst", nargs="?")
    ap.add_argument("--bits", type=int, choices=(8, 16), default=None,
                    help="bits per channel for PNG/TIFF (default: 16 for RAW, EXR, HDR and high-bit XCF, else 8)")
    ap.add_argument("--exposure", type=float,
                    help="stops brighter (+) or darker (-) for linear input when writing PNG, TIFF or via Pillow")
    ap.add_argument("--quality", type=int, help="encoding quality from 1 to 100 for JPEG, WebP or JPEG XL")
    ap.add_argument("--background",
                    help="background color for transparent JPEG output (default: white)")
    ap.add_argument("--formats", action="store_true", help="list the formats and exit")
    ap.add_argument("--version", action="version", version=f"pixport {__version__}")
    a = ap.parse_args(argv)
    if a.formats:
        for k, v in formats().items():
            print(f"{k:5} {'read' if v['read'] else '    '} {'write' if v['write'] else '     '}  {v['name']}")
        return 0
    if not a.src or not a.dst:
        ap.error("give a picture to read and a file to write")
    try:
        src = Path(a.src)
        dst = Path(a.dst)
        if _same_file(src, dst):
            print(f"pixport: {a.src} and {a.dst} are the same file", file=sys.stderr)
            return 2
        ext = dst.suffix.lower().lstrip(".")
        if a.quality is not None:
            if not 1 <= a.quality <= 100:
                raise PixportError("--quality must be between 1 and 100")
            if ext not in ("jpg", "jpeg", "webp", "jxl"):
                raise PixportError(f"--quality is not supported for {ext.upper()} output")
        own = ext not in ("png", "tif", "tiff") and ext in {k for k, v in formats().items() if v["write"]}
        if own and a.exposure is not None:  # checked before reading: decoding a big picture takes a while
            raise PixportError(f"--exposure is not supported for {ext.upper()} output")
        if own and a.bits is not None:
            raise PixportError(f"--bits is not supported for {ext.upper()} output")
        if a.background is None:
            a.background = "white"
        elif ext not in ("jpg", "jpeg"):
            raise PixportError(f"--background is not supported for {ext.upper()} output")
        img = read(a.src)
        if ext in ("png", "tif", "tiff"):
            write(img, dst, bits=a.bits, exposure=a.exposure or 0.0)
        elif own:
            if a.quality is None:
                write(img, dst)
            else:
                write(img, dst, quality=a.quality)
            if ext == "exr" and img.format == "exr":
                names = set("RGB" if img.channels >= 3 else "Y")
                if img.has_alpha:
                    names.add("A")
                missing = [repr(c) for c in img.metadata["exr_channels"] if c not in names]
                if missing:
                    print(f"pixport: EXR channels not written by name: {', '.join(missing)}", file=sys.stderr)
                parts = [repr(p) for i, p in enumerate(img.metadata.get("exr_parts", []))
                         if i != img.metadata["exr_part"]]
                if parts:
                    print(f"pixport: skipped EXR parts: {', '.join(parts)}", file=sys.stderr)
            if ext == "hdr" and img.has_alpha:
                print("pixport: dropped alpha channel for HDR output", file=sys.stderr)
        else:
            pil = img.to_pil(bits=a.bits or 8, exposure=a.exposure or 0.0)
            icc = img.display_icc() if ext in ("jpg", "jpeg", "webp") else None
            flattened = ext in ("jpg", "jpeg") and pil.mode in ("LA", "RGBA")
            if flattened:
                from PIL import Image as PILImage
                from PIL import ImageColor

                background = ImageColor.getrgb(a.background)
                if len(background) == 4 and background[3] != 255:
                    raise PixportError("JPEG background color must be opaque")
                red, green, blue = background[:3]
                # The ICC header's data colour space signature starts at byte 16.
                gray_profile = pil.mode == "LA" and icc is not None and icc[16:20] == b"GRAY"
                if gray_profile and red == green == blue:
                    pil = PILImage.composite(pil.getchannel("L"), PILImage.new("L", pil.size, red),
                                             pil.getchannel("A"))
                else:
                    backdrop = PILImage.new("RGBA", pil.size, (red, green, blue, 255))
                    pil = PILImage.alpha_composite(backdrop, pil.convert("RGBA")).convert("RGB")
                    if gray_profile:
                        icc = None  # An RGB JPEG cannot use the source's gray profile.
            save_options = {}
            if a.quality is not None:
                save_options["quality"] = a.quality
            if ext in ("jpg", "jpeg", "webp"):
                if icc:
                    save_options["icc_profile"] = icc
                if exif := upright_exif(img.metadata.get("exif")):
                    exif = b"Exif\x00\x00" + exif
                    if ext == "webp" or len(exif) <= _JPEG_MAX_APP1_PAYLOAD:
                        save_options["exif"] = exif
            xmp = img.metadata.get("xmp")
            if ext in ("jpg", "jpeg") and xmp and len(xmp) <= _JPEG_MAX_XMP:
                save_options["xmp"] = xmp  # Pillow 11 and later
            pil.save(dst, **save_options)
            if flattened:
                print(f"pixport: flattened transparency onto {a.background} for JPEG output", file=sys.stderr)
    except PixportError as e:
        print(f"pixport: {e}", file=sys.stderr)
        return 1
    except ImportError:
        print(f"pixport: writing {Path(a.dst).suffix or 'that'} needs Pillow (pip install pillow)", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError) as e:  # Pillow: an unknown extension, a folder that isn't there
        print(f"pixport: can't write {a.dst}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
