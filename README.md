# pixport

A Python library that reads camera RAW, GIMP XCF, OpenEXR, Radiance HDR, JPEG XL and HEIC pictures and writes PNG, TIFF, EXR, HDR and JPEG XL, with NumPy and no ImageMagick, LibRaw or libheif. It is written for [Latheport](https://github.com/crisptech/Latheport).

What's new: the [changelog](CHANGELOG.md).

## Install

```
pip install git+https://github.com/crisptech/pixport
pip install https://github.com/crisptech/pixport/releases/download/v0.3.0/pixport_native-0.3.0-cp310-abi3-win_amd64.whl
```

Installing from `git+` needs Git. The second line adds pixport-native, the compiled add-on, for 64-bit Windows (each [release](https://github.com/crisptech/pixport/releases) has Linux and macOS wheels too).

**pixport-native is needed for** JPEG XL, HEIC, `pixport.paint`, `pixport.filters`, `pixport.retouch` and `pixport.follow`. Everything else works without it, using NumPy code, more slowly: a big RAW photo takes up to a minute.

## Use

```python
import pixport

img = pixport.read("photo.cr3")             # an Image: float32 pixels (h, w, channels) and metadata
rgb = img.to_srgb(bits=8)                   # display-ready sRGB as a uint8 array
pixport.write(img, "photo.png")             # 16 bits a channel, with the photo's EXIF
pixport.write(img, "photo.exr")             # EXR, HDR and JPEG XL too
```

From a terminal:

```
pixport photo.nef photo.png
pixport scan.exr scan.png --bits 8        # PNG and TIFF: 16 bits a channel for RAW, EXR, HDR and deep XCF, unless told
pixport --formats
```

PNG and TIFF are written by pixport itself. **JPEG, WebP and other formats need Pillow** (`pip install pillow`), which is not installed with pixport:

```
pixport render.exr render.jpg --exposure -1
pixport cutout.xcf page.jpg --background "#f0f0f0"   # what shows through in a JPEG (white without it)
```

## What it reads and writes

| Format | Read | Write |
|---|---|---|
| Camera RAW: CR2 (with sRAW and mRAW), CR3 (with cRAW), NEF (Nikon's High Efficiency RAW and small NEF excepted), ARW (with Sony's medium and small RAW), ORF, RW2, RAF (Bayer and X-Trans), PEF, DNG | ✓ | |
| GIMP XCF (8 to 32 bits, layers, masks, groups, every layer mode) | ✓ | |
| OpenEXR (scanline and tiled, multi-part, every compression: RLE, ZIPS, ZIP, PIZ, PXR24, B44, B44A, DWAA, DWAB) | ✓ | ✓ (ZIP or PIZ) |
| Radiance HDR (RGBE) | ✓ | ✓ |
| JPEG XL (with pixport-native) | ✓ | ✓ (lossy, lossless, and a JPEG repacked without loss) |
| HEIF / HEIC with HEVC pictures, 8 or 10 bits, 4:2:0 (with pixport-native) | ✓ | |
| PNG, TIFF | | ✓ (8 or 16 bits a channel) |
| JPEG, WebP and other formats Pillow saves (with Pillow; the `pixport` command) | | ✓ |

What each format keeps and how it is developed or composited: [docs/formats.md](docs/formats.md).

Also included: a [colour picker's maths and 32,502 named colours](docs/api.md#colours), a [layered canvas that is painted on](docs/api.md#painting-on-layers), and [filters, selections, gap filling and point following](docs/api.md#filters-selections-and-following).

## What it does not do

- It does not read PNG, TIFF, JPEG or WebP.
- AVIF, HEIC chroma formats other than 4:2:0 and HEIC pictures coded from other pictures are refused.
- Nikon's High Efficiency RAW and small NEFs are refused.
- Camera RAW is read, never written.

## Results

Against ImageMagick 7.1.2 on the same PC, one conversion at a time, the two taking turns on each file, best of 3, with pixport-native. HEIC is against pillow-heif 1.8.1.

| Files | ImageMagick | pixport |
|---|---|---|
| 12 RAW photos → 16-bit PNG, through Latheport | 91.7 s, 1,054 MB | 59.0 s, 1,032 MB |
| 71 EXR files → PNG | 25.7 s, **71 MB** | 19.3 s, 92.5 MB (26.5 MB at `bits=8`) |
| 16 HDR files → PNG | 28.2 s, **39 MB** | 12.4 s, 51 MB (18 MB at `bits=8`) |
| 28 XCF files → PNG | 7.1 s, 3.6 MB | 4.5 s, 3.1 MB |
| 27 JPEG XL files → PNG | 18.3 s, 42.0 MB | 11.6 s, 39.6 MB |
| 12-megapixel HEIC photo → 8-bit RGB | pillow-heif: 820 ms | 177 ms |

Where the others are ahead: ImageMagick's 16-bit PNGs of HDR and EXR files are smaller, and it reads many more formats. On one core pillow-heif decodes slightly faster than pixport. Details and how it is tested: [docs/measured.md](docs/measured.md).

## More

- [docs/api.md](docs/api.md): colours, painting, filters, following
- [docs/formats.md](docs/formats.md): what each format keeps, limits on untrusted files
- [docs/measured.md](docs/measured.md): speed, size and how it is tested
- [CONTRIBUTING.md](CONTRIBUTING.md) (building pixport-native, code layout), [SECURITY.md](SECURITY.md)

## Requirements

Python 3.10 or later and NumPy. The tests run on Windows and Linux with Python 3.10, 3.11 and 3.13.

## Credits

Written from the formats' specifications and public descriptions: Adobe's DNG specification, TIFF 6.0, ITU-T T.81 (lossless JPEG), the OpenEXR file layout, Greg Ward's RGBE format, GIMP's XCF documentation, ITU-T H.265 (HEVC), the Library of Congress's and Nokia's descriptions of HEIF, and public notes on Canon's CR3 and the makers' RAW layouts. LibRaw, OpenEXR, djxl, FFmpeg and pillow-heif were used only as black boxes to check results; no GPL or LGPL code is in pixport. pixport-native contains libjxl (BSD-3-Clause) with Highway, Brotli and skcms; their licenses ship in the wheel (see `native/THIRD-PARTY.md`).

## License

MIT, see [LICENSE](LICENSE).
