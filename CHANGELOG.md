# Changelog

Newest first.

## Unreleased

### Added

- The command line takes `--quality` for JPEG, WebP and JPEG XL. Contributed by [@Ankitkumar1141](https://github.com/Ankitkumar1141) in [#40](https://github.com/crisptech/pixport/pull/40).

### Fixed

- 2027-01-02 — PNG and TIFF output keep XMP metadata such as captions and rights. With Pillow 11 or later, the command line also keeps XMP in JPEG when it fits in a single APP1 segment.
- EXR files written from EXR files keep their comments and owner, and the command line names the channels and parts it leaves out. Contributed by [@helmipradita](https://github.com/helmipradita) in [#33](https://github.com/crisptech/pixport/pull/33).
- The command line says when a Radiance HDR file was written without the picture's transparency. Contributed by [@DushsK](https://github.com/DushsK) in [#43](https://github.com/crisptech/pixport/pull/43).
- The command line refuses `--background` for any output but JPEG, before it reads the picture, instead of ignoring it. Contributed by [@Luffyfan789](https://github.com/Luffyfan789) in [#41](https://github.com/crisptech/pixport/pull/41).
- `pixport.write()` names an option the format doesn't know in a `PixportError`, before anything is written, instead of ignoring it. Contributed by [@SatyaA27](https://github.com/SatyaA27) in [#42](https://github.com/crisptech/pixport/pull/42).
- Radiance HDR files written from Radiance HDR files keep their exposure and colour correction lines. The stored pixel values don't change. Contributed by [@Anshieee](https://github.com/Anshieee) in [#31](https://github.com/crisptech/pixport/pull/31).

## 2026-12-26: pixport 0.3.0, a layered canvas, picture filters, HEIC, and faster PNG

### Added

- HEIC reading (8-bit and 10-bit 4:2:0 HEVC pictures, as phones take them) with pixport-native's own decoder; `pixport.heif.register_pillow()` for Pillow. AVIF is refused.
- A 12-megapixel HEIC photo decodes to RGB in 177 ms, where pillow-heif 1.8.1 takes 820.
- `pixport.paint.Canvas` (needs pixport-native): layers, groups, masks, adjustments, 27 blend modes, brush strokes and undo, at 8, 16 or 32 bits a channel.
- `pixport.filters` (needs pixport-native): 21 picture filters and the selection tools of a photo editor, on uint8, uint16 and float32 RGBA.
- `pixport.retouch` (needs pixport-native): `fill_gap` makes up what was removed from a picture, and `displace` moves pixels.
- `pixport.follow` (needs pixport-native): finds corners in a grey picture and follows them into the next one.
- `pixport.colour`: nine copy formats, harmonies, CIE Lab, CIEDE2000 and WCAG contrast.
- `pixport.colour.names`: 32,502 named colours, with the perceptually nearest name of any colour and a search.
- `develop(..., gain=...)` keeps RAW brightness fixed while the white balance changes.
- 24-bit floating-point DNG samples are read, uncompressed or Deflate, with or without the floating-point predictors, in either byte order. Contributed by [@jonhsmi](https://github.com/jonhsmi) in [#8](https://github.com/crisptech/pixport/pull/8).

### Changed

- `import pixport` no longer loads NumPy until a picture function is first used.
- With pixport-native, PNG is unpacked and packed on several threads: a 24-megapixel photo becomes a PNG through Latheport in 1.2 s instead of 5.5, 1.2% larger.
- Pure Tech is now Crisp Tech. The repository is at [github.com/crisptech/pixport](https://github.com/crisptech/pixport) (old links still lead there); the license and package details say Crisp Tech.
- JPEG output from the command line flattens transparency onto white or the `--background` color, and says so. Grayscale JPEGs keep their profile when the background is neutral. Contributed by [@friedman-max](https://github.com/friedman-max) in [#27](https://github.com/crisptech/pixport/pull/27).

### Fixed

- `--exposure` and `--bits` are checked before the source picture is decoded. Contributed by [@5UM-4N](https://github.com/5UM-4N) in [#10](https://github.com/crisptech/pixport/pull/10).
- `--exposure` and `--bits` with EXR, HDR or JPEG XL output were ignored; the command now stops with an error and writes nothing. Contributed by [@Crazy-ChenMiLin](https://github.com/Crazy-ChenMiLin) in [#7](https://github.com/crisptech/pixport/pull/7).
- Reading OpenEXR images on ARM Linux and macOS no longer prints an "invalid value encountered in cast" warning. Contributed by [@friedman-max](https://github.com/friedman-max) in [#28](https://github.com/crisptech/pixport/pull/28).
- `half=True` on a RAW picture one row or column in size no longer says the file "looks damaged"; it is developed at full size. Contributed by [@dongheun89](https://github.com/dongheun89) in [#26](https://github.com/crisptech/pixport/pull/26).
- JPEG and WebP output keep the ICC profile and upright EXIF; EXIF over JPEG's 64 KB limit is left out. Contributed by [@pranavyewale25](https://github.com/pranavyewale25) in [#24](https://github.com/crisptech/pixport/pull/24).
- `pixport` refuses to overwrite the source file, also through relative paths or links, and exits with status 2. Contributed by [@helmipradita](https://github.com/helmipradita) in [#23](https://github.com/crisptech/pixport/pull/23).
- TIFF output keeps the resolution and camera capture metadata, including exposure time. Contributed by [@friedman-max](https://github.com/friedman-max) in [#25](https://github.com/crisptech/pixport/pull/25).
- PNG output keeps the picture's resolution when its metadata supplies DPI. Contributed by [@friedman-max](https://github.com/friedman-max) in [#22](https://github.com/crisptech/pixport/pull/22).
- `Image.to_srgb` raises `ValueError` for `bits` other than 8 or 16 instead of writing 16-bit output. Contributed by [@victorvlr](https://github.com/victorvlr) in [#19](https://github.com/crisptech/pixport/pull/19).
- `pixport.write` rejects pictures with zero width or height before creating a file. Contributed by [@yuqin-dot](https://github.com/yuqin-dot) in [#20](https://github.com/crisptech/pixport/pull/20).
- `pixport.read` reports an unknown keyword argument by name instead of "looks damaged". Contributed by [@victorvlr](https://github.com/victorvlr) in [#21](https://github.com/crisptech/pixport/pull/21).

## 2026-11-12: pixport 0.2.0, a pixel budget, neutral HDR colours, faster RAW and a hardening pass

- **Greys stay grey in EXR and HDR with a non-D65 white**: the chromaticities are now adapted to D65 with the Bradford transform. ACES AP0 grey (D60) came out sRGB (1.047, 0.995, 0.915) and now comes out (1.000, 1.000, 1.000); XYZE white (1, 1, 1) came out (1.205, 0.948, 0.909) and now comes out (1.000, 1.000, 1.000). A D65 file is unchanged.
- **Radiance HDR shows the stored pixels as they are**: `COLORCORR` is no longer divided out (as other viewers do); it and `EXPOSURE` are kept in `metadata["hdr_colorcorr"]` and `metadata["hdr_exposure"]`.
- **A pixel budget for every reader**: a header can claim any size, so pictures over 2^28 pixels (268 million) are refused before anything is made for them, with `pixport.limits.TooLargeError`; `pixport.read(path, max_pixels=n)` allows more. A 54-byte XCF claiming 20000 x 20000 is now refused using under 5 MB, where it set out to build a 400-million-pixel picture. JPEG XL keeps to the same budget, and pixport-native now reports a picture it has no memory for as an error instead of ending the program.
- Fixed: files far too small for the picture they claim are refused: a 394-byte CR3 claiming 4096 x 4096 (it used 769 MB, now 4 MB), an HDR with fewer than 8 bytes a scanline, and an EXR whose display window is more than 64 times its data and over 16 million pixels (a few bytes could claim 20000 x 10000 of black around 16 pixels; the picture is now the data window, noted in `metadata["exr_cropped"]`). A Deflate DNG tile is inflated no further than the tile needs (8 bytes a sample were let through).
- Faster XCF with less memory: the result is made in place and the sRGB curve without full-size copies. An empty 3000 x 3000 canvas: 279 MB at the peak instead of 639 MB, 0.24 s instead of 0.62 s; a 4-layer 1200 x 1200 file 0.64 s instead of 0.71 s, the same pixels.
- Faster RAW developing: the colour matrix is one matrix product and the black levels, scale and white balance work per position in the mosaic's repeat. A 24-megapixel photo develops in 1.02 s instead of 2.10 s, 834 MB at the peak instead of 1,050 MB; 0.05% of 16-bit values differ, by at most 5 in 65535 (rounding).
- Faster packed 14-bit NEF and other unusual bit depths without pixport-native: a 24-megapixel 14-bit unpack takes 0.28 s and 144 MB instead of 0.46 s and 1,776 MB, the same values.
- Faster HDR without pixport-native: scanlines with no run-length coding are read whole, 1024 x 512 in 0.005 s instead of 0.35 s.
- Fixed: clipped highlights in CR3, Panasonic, Olympus, Pentax and Fujifilm photos stopped short of white and turned pink after white balance when the sensor clips below its bit depth. The white level is now where the picture shows the sensor clipping, as for CR2.
- Fixed: Sony compressed ARWs without their SR2 levels were developed with a white level of 4095 though their values go up to 17204, so they came out blown out.
- Fixed: Nikon's High Efficiency RAW (HE, HE*) and small NEFs were read as ordinary compressed NEFs (garbage or "bad Huffman code"); they now say plainly that they aren't supported.
- Fixed: a DNG whose rows per strip don't divide its height ("A DNG strip is cut short").
- Fixed: reading a RAW's IFDs a second time lost every SubIFD, so the colour matrix was never fitted from a SubIFD preview (Nikon, Sony).
- Fixed: a Pentax maker note in a DNG or JPEG (counting from the file's start, not the note's) was read with the wrong base and lost its levels.
- Fixed: Pentax and Olympus per-colour black levels were placed as if every sensor were RGGB.
- Fixed: an XCF Normal layer ignored its composite mode (clip to backdrop, clip to layer, intersection) and was always composited as union.
- Fixed: an EXR chunk wasn't checked against its slot in the offset table, so a damaged table read with 7 of 8 rows black; it is now an error, as in OpenEXR.
- Fixed: an ARW with no data offset and an EXR with a non-integer data window ended in a bare TypeError; damaged files now always raise `PixportError`, also from writers (a folder that isn't there, a TIFF over 4 GB).
- Fixed: hostile values in CR3 quantisation, CR3 colour data, NEF curves and lossless JPEG point transforms ended in wrong pixels or a confusing error instead of a clear one.
- Fixed: a linear picture's ICC profile (an XCF in linear precision, say) was attached to the sRGB values written to PNG, TIFF and Pillow, so viewers showed it far too bright.
- Fixed: JPEG XL files kept the source's EXIF orientation although their pixels are already upright, so viewers turned them a second time.
- Fixed: `Image.to_pil(bits=16)` on a grey picture failed on Pillow 13.
- Fixed: the `pixport` command ignored `--bits` and `--exposure` for PNG and TIFF, and an unknown extension or a missing folder ended in a traceback. `--bits` now defaults to 16 for RAW, EXR, HDR and deep XCF, as `pixport.write` does.
- `pixport.detect` tells an ordinary TIFF from a DNG (it said "dng" for any `.tif`, then gave a misleading DNG error).
- `pixport.read(path, max_pixels=0)` raises `ValueError` ("max_pixels must be at least 1"), not a "looks damaged" error naming the file.
- pixport-native: JPEG XL only tries a file again as sRGB when its own colours can't be given (any damage made it decode twice), and libjxl's memory budget counts what it already holds.

## 2026-11-05: pixport 0.1.0

First release: camera RAW, GIMP XCF, OpenEXR, Radiance HDR and JPEG XL in Python with NumPy, plus PNG and TIFF writing, written to replace ImageMagick in Latheport. Measured against ImageMagick 7.1.2 on the same PC:

- **Camera RAW** from Canon (CR2 with sRAW and mRAW, CR3 with cRAW), Nikon, Sony (with its medium and small RAW), Olympus and OM System, Panasonic, Fujifilm (Bayer and X-Trans), Pentax and any DNG. 12 photos to 16-bit PNG through Latheport: 59.0 s instead of 91.7 s, 1,032 MB instead of 1,054 MB. The sensor values of 70 of 76 files from 11 makers are bit for bit LibRaw's (the other 6 hold full colour, not a mosaic); against ImageMagick's pictures, the median colour difference is ΔE2000 2.08 (none above 4.1).
- **OpenEXR**, every compression, multi-part and tiled: 251 of 251 parts decode as OpenEXR does; 71 files to PNG in 19.3 s instead of 25.7 s (48 of them faster, the others within 0.4 s; 16 keep their whole picture, four times the pixels ImageMagick writes), and the 14 mipmapped ones ImageMagick can't read are read. Written as ZIP or PIZ, 0.1 to 6.4% smaller than ImageMagick's for the same pixels.
- **Radiance HDR**: 16 files to PNG in 12.4 s instead of 28.2 s; written 0.8% smaller.
- **GIMP XCF**, composited in linear light as GIMP 2.10 does: 28 files in 4.5 s instead of 7.1 s, PNGs 13% smaller.
- **JPEG XL** through libjxl, in the optional pixport-native: 27 files to PNG in 11.6 s instead of 18.3 s, encoded to the same bytes as ImageMagick 1.4 to 2.5 times faster, and a JPEG repacked without loss: 17% smaller (median of 22, 12 to 28%), the very same JPEG back with `jxl.to_jpeg`.
- **PNG and TIFF**, 8 or 16 bits a channel, with EXIF and ICC profiles. PNGs are stored as small as they losslessly go (palette, grey, no opaque alpha, 8 bits when 16 hold only 8; filter and zlib strategy chosen by packing samples) and packed on several cores, with libdeflate when pixport-native is installed: ImageMagick's own pictures packed again by pixport come out 8.8% smaller, 109 of 112 of them.
- **pixport-native** (optional, Rust): the RAW decoders, demosaicing, EXR, XCF and HDR codecs and PNG's Paeth filter compiled, with the same results as the NumPy code, JPEG XL, and PNG packing with libdeflate. Its wheels carry libjxl's, Highway's, Brotli's, skcms's and libdeflate's licenses.
