# Contributing

Thanks for helping. Bug reports, new cameras and fixes are all welcome.

## Reporting a bug

Open an issue with the file that fails, if you can share it (for a RAW photo, the camera it came from), what you expected, what you got, and whether pixport-native is installed (`pip show pixport-native`).

Security problems go through [SECURITY.md](SECURITY.md) instead, not a public issue.

## Making a change

```
python -m venv .venv
.venv\Scripts\pip install -e .[dev]
.venv\Scripts\python -m pytest
.venv\Scripts\ruff check .
```

Set `PIXPORT_PURE=1` to run the suite in pure Python: the tests that need pixport-native skip. GitHub Actions runs the tests (Python 3.10, 3.11 and 3.13, on Windows and Linux) and `ruff check` on every pull request.

- **Write from published descriptions.** No GPL or LGPL code goes into pixport. LibRaw, OpenEXR and djxl are for checking results, as black boxes.
- **The same results both ways.** Whatever pixport-native computes, the NumPy code has to compute too, except JPEG XL, and a test has to compare the two.
- **Hostile files:** readers must raise `PixportError` and nothing else, and never allocate what a file's header merely claims.
- **Check against real tools.** New output should be read back by an independent reader (Pillow, OpenCV), new input checked against one (LibRaw, OpenEXR, djxl).
- **Changelog:** add a dated entry to [CHANGELOG.md](CHANGELOG.md) for anything a user would notice.

## Building pixport-native

It needs Rust, maturin, CMake and a C++17 compiler (it builds libjxl from source): `maturin develop --release -m native/Cargo.toml`. On Windows, with Visual Studio 2022's CMake on PATH, set `CMAKE_GENERATOR=Visual Studio 17 2022` if a newer Visual Studio is installed too. A Rust build keeps the paths of its sources; for a wheel you'll hand out, set `RUSTFLAGS=--remap-path-prefix=%USERPROFILE%=~` first (the release's wheels are built by GitHub Actions). libjxl's own paths are trimmed by `native/build.rs`.

## Code layout

`src/pixport/`:

- `image.py` (the Image, sRGB curves), `registry.py` (formats, read, write), `limits.py` (the pixel budget)
- `png.py`, `tiffwrite.py`, `exr.py`, `hdr.py`, `xcf.py`, `jxl.py`, `heif.py` (the HEIF container; `_pillow.py` is its Pillow opener)
- `colour/` (colour maths and named colours)
- `raw/`: a TIFF reader, lossless JPEG, a module per maker, `develop.py` and the colour matrices (`colour.py`, `preview.py`)
- `_accel.py` loads pixport-native, whose Rust source is in `native/` (the HEVC decoder in `native/src/hevc/`)

## License

By contributing, you agree that your contribution is licensed under the [MIT License](LICENSE).
