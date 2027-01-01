# Formats

The table of what is read and written is in the [README](../README.md#what-it-reads-and-writes).

## Camera RAW

Camera RAW is developed the way LibRaw (and so ImageMagick) does by default: black and white levels, the camera's white balance, demosaicing, the camera's colour matrix, automatic brightness and the BT.709 curve, turned as the camera was held, with EXIF kept. The colour matrix comes from the file when it has one (DNG, Olympus, Sony) or is fitted to the camera's own preview of the same picture; `img.metadata["colour"]` says which. `pixport.read` takes `half=True` (a quick half-size picture), `white_balance="daylight"` and `tone="linear"` for scene-linear values.

## XCF

XCF pictures are composited as GIMP 2.10 shows them, in linear light.

## OpenEXR and Radiance HDR

**EXR** keeps every part, channel and layer the file has; the picture is its display window, as OpenEXR defines it (unless that window is more than 64 times the pixels the file holds and over 16 million pixels, which a few bytes can claim: then it is the data window, and `metadata["exr_cropped"]` says so).

EXR and HDR pictures whose primaries have a white other than D65 (ACES's D60, an XYZ file's equal-energy white) are adapted to D65 with the Bradford transform, so greys stay grey. An HDR file's `EXPOSURE` and `COLORCORR` are kept in `metadata["hdr_exposure"]` and `metadata["hdr_colorcorr"]` but not applied: the stored pixels are shown as they are, as other viewers do.

## JPEG XL

**JPEG XL** goes through libjxl, the reference library; `pixport.jxl.from_jpeg` repacks a JPEG into JPEG XL without changing a pixel, and `to_jpeg` gives the very same JPEG back.

## HEIC

**HEIC** is decoded by pixport-native's own HEVC decoder (written from ITU-T H.265; no libheif, no libde265): grids of tiles, alpha, the clean aperture, rotation and mirroring, with the ICC profile, Exif and XMP kept. It reads 8-bit and 10-bit 4:2:0 pictures, the kind phones and cameras make; other chroma formats, AV1 (AVIF) and pictures coded from other pictures are refused with `UnsupportedError`. The decoder works on several cores at once (wavefront rows, tiles, a parse and a rebuild thread). `pixport.heif.register_pillow()` lets `PIL.Image.open` read HEIC through pixport, ahead of any other HEIC plugin, which still gets the files pixport refuses.

## PNG

**PNG** is written as small as it losslessly goes: 16 bits that only hold 8 become 8, an opaque alpha channel is dropped, grey stays grey, 256 colours or fewer become a palette, and the filter (one for the band, or each row's own) and zlib strategy are chosen per band of rows by packing a sample each way. It packs on several cores. With pixport-native the packing is libdeflate's: on photos about 4 times as fast as zlib at the same size, and 4 to 6% smaller on HDR, XCF and JPEG XL pictures.

## Hostile files

A header is a few bytes and can claim a picture of any size, so every reader checks the claimed size before it makes anything for it: past 2^28 pixels (268 million, a 16384 x 16384 picture, above the point where Pillow refuses) `pixport.read` raises `pixport.limits.TooLargeError`, a `PixportError`. `pixport.read(path, max_pixels=n)` allows more for one call, and `pixport.limits.MAX_PIXELS` sets it for the process. Readers also refuse files far too short for the picture they claim.
