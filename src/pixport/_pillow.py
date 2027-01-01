"""PIL.Image.open for HEIC through pixport (see heif.register_pillow).

The picture is read when Pillow loads it: 8-bit RGB, or RGBA with alpha, upright, as other HEIF
openers give it. ``info`` carries ``exif`` (with its Orientation set to 1, since the pixels are
upright already), ``icc_profile`` and ``xmp``. Files pixport doesn't read are passed on to the
next opener Pillow has (another HEIF plugin, Pillow's own AVIF)."""

from __future__ import annotations

from . import heif
from .errors import PixportError
from .image import upright_exif

FORMAT = "PIXPORT_HEIF"  # the opener's id; the pictures it opens say "HEIF", as other HEIF openers' do
MAJOR = {b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"mif1", b"msf1", b"miaf"}


def _accept(prefix: bytes) -> bool:
    return len(prefix) >= 12 and prefix[4:8] == b"ftyp" and prefix[8:12] in MAJOR


def register(PILImage) -> None:
    from PIL import ImageFile

    class PixportHeifImageFile(ImageFile.ImageFile):
        format = "HEIF"
        format_description = "HEIF image (pixport)"

        def _open(self):
            data = self.fp.read()
            try:
                head = heif.header(data)
            except PixportError as e:
                raise SyntaxError(f"pixport doesn't read this HEIF file: {e}") from None
            self._data = data
            self._mode = "RGBA" if head["alpha"] else "RGB"
            self._size = head["size"]
            if head["icc"]:
                self.info["icc_profile"] = head["icc"]
            if head["exif"]:
                self.info["exif"] = b"Exif\x00\x00" + (upright_exif(head["exif"]) or b"")
            if head["xmp"]:
                self.info["xmp"] = head["xmp"]
            self.tile = []

        def load(self):
            if self._data is not None:
                try:
                    px, _depth, _meta = heif.decode_parts(self._data, 8)
                except PixportError as e:
                    raise OSError(f"pixport can't decode this HEIF file: {e}") from None
                self._data = None
                if (px.shape[1], px.shape[0]) != self.size or px.shape[2] != len(self.mode):
                    raise OSError("the HEIF picture came out another size than its header says")
                self.im = PILImage.frombuffer(self.mode, self.size, px, "raw", self.mode, 0, 1).im
                self.readonly = 0
            return super().load()

    PILImage.register_open(FORMAT, PixportHeifImageFile, _accept)
    for ext in (".heic", ".heif", ".hif"):
        if ext not in PILImage.EXTENSION:
            PILImage.register_extension(FORMAT, ext)
