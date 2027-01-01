# How it was measured

## Speed and size

Measured on the same PC against ImageMagick 7.1.2, one conversion at a time, the two taking turns on each file, best of 3, with pixport-native installed and Python already running, as Latheport calls it (the `pixport` command adds about 0.25 s of start-up to each file):

| Files | ImageMagick | pixport |
|---|---|---|
| 12 RAW photos (Apple DNG, Canon CR2 and CR3, sRAW, mRAW) → 16-bit PNG, through Latheport | 91.7 s, 1,054 MB | 59.0 s, 1,032 MB (10 of 12 faster) |
| 71 EXR files → PNG | 25.7 s, 71 MB | 19.3 s, 92.5 MB; 26.5 MB at `bits=8` (48 of 71 faster, the others within 0.4 s) |
| 16 HDR files → PNG | 28.2 s, 39 MB | 12.4 s, 51 MB; 18 MB at `bits=8` (every one faster) |
| 28 XCF files → PNG (ImageMagick with `-flatten`) | 7.1 s, 3.6 MB | 4.5 s, 3.1 MB (22 of 28 faster) |
| 27 JPEG XL files → PNG | 18.3 s, 42.0 MB | 11.6 s, 39.6 MB (21 of 27 faster) |
| JPEG XL encoding, same settings | | the same bytes, 1.4 to 2.5 times faster |
| 22 JPEGs → JPEG XL | encoded again, with loss | 17% smaller (median, 12 to 28%), every pixel the same, and the JPEG rebuilds byte for byte |

The scripts behind these figures are not in the repository.

## HEIC speed

HEIC against pillow-heif 1.8.1 (libheif with libde265), decoding to 8-bit RGB, the two taking turns, median of 5, on a 16-thread PC: a 12-megapixel photo in 177 ms instead of 820 ms, 1080p in 41 ms instead of 142 ms, and each of the 15 test files both decode faster (0.22 to 0.75 of the time).

pillow-heif uses one core for a single picture and pixport up to 8; on one core pixport takes 1.07 times as long (879 ms against 826 ms). In a second run, over 30 files (the 6 photos and every larger Nokia file both decode), each was faster, at 0.24 to 0.98 of pillow-heif's time. A 24-megapixel photo (5712 x 4284) that pillow-heif can't decode takes 326 ms.

## PNG size

HDR and EXR PNGs come out bigger than ImageMagick's at 16 bits a channel, for a reason. ImageMagick writes an HDR file's PNG as linear light marked `gAMA 1.0`, which most viewers (Windows Photos, Pillow, anything ignoring that chunk) show far too dark; pixport writes sRGB, which looks right everywhere and packs less tightly. For 16 of the EXR files ImageMagick keeps only the data window, pixport the whole display window, four times the pixels. `bits=8` makes them smaller than ImageMagick's.

To compare the PNG writers alone, the 112 PNGs ImageMagick made in these runs were packed again by pixport: 8.8% smaller in all, 109 of the 112 smaller.

## How it's tested

The suite has 1062 tests with pixport-native installed; any warning fails one. With `PIXPORT_PURE=1` it runs in pure Python and the tests that need pixport-native skip. Its results are checked against:

- **LibRaw** (through rawpy): the raw sensor values of 70 of 76 RAW files from 11 makers (raw.pixls.us, CC0) are bit for bit the same; the other 6 store full colour instead of a mosaic (Canon sRAW and mRAW, Sony's medium and small ARW) and are checked by colour. Against ImageMagick's developed pictures the median colour difference is ΔE2000 2.08 (no file above 4.1) and the median PSNR 36.5 dB; the difference is the colour matrix, which ImageMagick takes from Adobe's tables.
- **OpenEXR 3**: 251 of 251 parts of the OpenEXR sample images decode to the same values, every compression included; ImageMagick fails on 14 mipmapped files and mixes up stereo views.
- **djxl** (libjxl): the JPEG XL conformance files decode to the same pixels.
- **HEVC conformance**: all 451 intra-coded pictures of the 147 ITU-T HEVC conformance streams (Main and Main 10) decode without an error, the same at 1 and 4 threads; 364 of 364 carrying a picture hash match it, and 442 are byte for byte among FFmpeg's frames. Of the other 9, 8 match their hash or the stream's published checksum where FFmpeg leaves them out or fails, and one differs from FFmpeg in 2 chroma samples (FFmpeg's output of that stream doesn't match its published checksum either).
- **HEIF conformance**: every one of the 146 HEVC items pixport reads in Nokia's 63 HEIF conformance files and 6 phone-sized photos is byte for byte FFmpeg's decode. The RGB pictures are within 1 of an exact conversion of those samples (99.83% or more exactly equal) and within 1 of pillow-heif's (3 for a 10-bit photo, which pillow-heif cuts to 8 bits before converting). 10,000 damaged HEIC files raise `PixportError` and nothing else.
- **XCF**: files built in the tests for every precision, compression and colour mode, and every layer mode checked against values worked out from GIMP's definitions.
- **Pillow** and **OpenCV** read back every PNG and TIFF written (8 and 16 bits, palettes, every filter), and a decoder written in the tests apart from pixport's code checks each filter.
- **pixport-native against NumPy**: the same results both ways for every decoder and the PNG filter.
- **Damaged and hostile files** (cut short, impossible sizes and counts, a few bytes claiming gigapixels) raise `pixport.PixportError`, never anything else, without huge allocations; so do write errors (a folder that isn't there, a picture too big for the format).
