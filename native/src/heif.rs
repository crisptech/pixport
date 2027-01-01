//! HEIF/HEIC pictures for pixport's heif.py: the HEVC decoder (hevc/) driven over a picture's
//! tiles in parallel, grids put together, and YUV turned into RGB by the file's matrix and range.
//! Also `hevc_decode_stream`, which decodes a whole HEVC stream (for tests against conformance
//! streams and FFmpeg).

use crate::hevc::{self, decoder::Options, Error};
use pyo3::exceptions::PyRuntimeError;
use numpy::{PyArray1, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::{PyBytes, PyDict, PyList};

pub const MAX_PIXELS: u64 = 1 << 28;

fn raise(py: Python<'_>, e: Error) -> PyErr {
    let (module, cls) = match e {
        Error::Bad(_) => ("pixport.errors", "PixportError"),
        Error::Unsupported(_) => ("pixport.errors", "UnsupportedError"),
        Error::TooLarge(_) => ("pixport.limits", "TooLargeError"),
    };
    match py.import(module).and_then(|m| m.getattr(cls)) {
        Ok(c) => PyErr::from_value(c.call1((e.message(),)).unwrap_or_else(|x| x.into_value(py).into_bound(py).into_any())),
        Err(_) => PyRuntimeError::new_err(e.message().to_string()),
    }
}

pub fn threads_for(asked: usize) -> usize {
    let n = std::thread::available_parallelism().map_or(1, |n| n.get());
    if asked == 0 { n } else { asked.min(n) }
}

/// A frame's bytes as FFmpeg's raw output lays them out (yuv420p, gray, or their 10-bit little
/// endian forms): the cropped planes one after another.
pub fn frame_bytes(p: &hevc::decoder::Picture) -> Vec<u8> {
    let mut out = Vec::new();
    let comps = if p.chroma { 3 } else { 1 };
    for c in 0..comps {
        let deep = (if c == 0 { p.bit_depth_y } else { p.bit_depth_c }) > 8;
        let (plane, _, _) = p.cropped(c);
        if deep {
            for v in plane {
                out.extend_from_slice(&v.to_le_bytes());
            }
        } else {
            out.extend(plane.iter().map(|&v| v as u8));
        }
    }
    out
}

/// Decodes an HEVC stream: Annex B (length_size 0) or NAL units prefixed by length_size-byte
/// lengths (hvcC style). Returns one dict per picture in decoding order: poc, cvs, nal_type,
/// output, decoded, hash (None, True or False), and for decoded pictures width, height, bits and
/// md5 (of frame_bytes); `planes=True` adds the frame bytes themselves. Inter pictures are listed
/// with decoded False.
#[pyfunction]
#[pyo3(signature = (data, length_size=0, check_hash=true, threads=0, max_pixels=None, planes=false))]
pub fn hevc_decode_stream<'py>(
    py: Python<'py>,
    data: &[u8],
    length_size: usize,
    check_hash: bool,
    threads: usize,
    max_pixels: Option<u64>,
    planes: bool,
) -> PyResult<Bound<'py, PyList>> {
    let opts = Options { max_pixels: max_pixels.unwrap_or(MAX_PIXELS).max(1), threads: threads_for(threads), check_hash, skip_inter: true };
    let d = py
        .detach(|| -> hevc::Res<hevc::decoder::Decoder> {
            let units = if length_size == 0 { hevc::bits::annexb_units(data) } else { hevc::bits::length_units(data, length_size)? };
            hevc::decode_units(&units, opts)
        })
        .map_err(|e| raise(py, e))?;
    let list = PyList::empty(py);
    for e in &d.log {
        let item = PyDict::new(py);
        item.set_item("poc", e.poc)?;
        item.set_item("cvs", e.cvs)?;
        item.set_item("nal_type", e.nal_type)?;
        item.set_item("output", e.output)?;
        item.set_item("decoded", e.decoded.is_some())?;
        if let Some(i) = e.decoded {
            let p = &d.out[i];
            item.set_item("hash", p.hash_ok)?;
            let w = p.width - (p.crop[0] + p.crop[1]) as usize;
            let h = p.height - (p.crop[2] + p.crop[3]) as usize;
            item.set_item("width", w)?;
            item.set_item("height", h)?;
            item.set_item("bits", p.bit_depth_y)?;
            item.set_item("chroma", p.chroma)?;
            item.set_item("vui_full_range", p.full_range)?; // None when the SPS has no video signal info
            item.set_item("vui_matrix", p.matrix)?;
            let bytes = frame_bytes(p);
            let digest = hevc::sei::md5(&bytes);
            item.set_item("md5", digest.iter().map(|b| format!("{b:02x}")).collect::<String>())?;
            if planes {
                item.set_item("planes", PyBytes::new(py, &bytes))?;
            }
        } else {
            item.set_item("hash", py.None())?;
        }
        list.append(item)?;
    }
    Ok(list)
}

/// One picture to decode: its HEVC tiles (each the parameter sets and the item's NAL units,
/// length-prefixed), the NAL length size, the grid (columns, rows) and the output size.
type Job = (Vec<PyBackedBytes>, usize, usize, usize, usize, usize);

struct Tiles {
    pics: Vec<hevc::decoder::Picture>,
    cols: usize,
    width: usize,
    height: usize,
    tw: usize,
    th: usize,
}

fn decode_tiles(job: &Job, max_pixels: u64, threads: usize) -> hevc::Res<Tiles> {
    let (tiles, ls, cols, rows, width, height) = job;
    let (cols, rows, width, height) = (*cols, *rows, *width, *height);
    if tiles.is_empty() || cols == 0 || rows == 0 || cols * rows != tiles.len() || width == 0 || height == 0 {
        return Err(hevc::bad("an HEIC grid doesn't add up"));
    }
    if (width as u64) * (height as u64) > max_pixels {
        return Err(hevc::too_large(width as u32, height as u32, max_pixels));
    }
    let n = tiles.len();
    // every tile may be no larger than the picture's share of the budget allows (with room for
    // tiles that overhang the picture's edge)
    let per_tile = (max_pixels / n as u64).saturating_mul(4).max(1 << 20).min(max_pixels);
    let outer = threads.min(n).max(1);
    let inner = (threads / outer).max(1);
    let one = |i: usize| -> hevc::Res<hevc::decoder::Picture> {
        let units = hevc::bits::length_units(&tiles[i], *ls)?;
        let opts = Options { max_pixels: per_tile, threads: inner, check_hash: false, skip_inter: false };
        let mut d = hevc::decode_units(&units, opts)?;
        if d.out.is_empty() {
            return Err(hevc::bad("an HEIC picture holds no HEVC picture"));
        }
        Ok(d.out.swap_remove(0))
    };
    let mut slots: Vec<Option<hevc::Res<hevc::decoder::Picture>>> = (0..n).map(|_| None).collect();
    if outer == 1 {
        for (i, s) in slots.iter_mut().enumerate() {
            *s = Some(one(i));
        }
    } else {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let results = std::sync::Mutex::new(&mut slots);
        std::thread::scope(|sc| {
            for _ in 0..outer {
                sc.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let r = one(i);
                    if let Ok(mut g) = results.lock() {
                        g[i] = Some(r);
                    }
                });
            }
        });
    }
    let mut pics = Vec::with_capacity(n);
    for s in slots {
        pics.push(s.unwrap_or_else(|| Err(hevc::bad("an HEIC tile wasn't decoded")))?);
    }
    let (tw, th) = pics[0].visible();
    for p in &pics {
        if p.visible() != (tw, th) || p.chroma != pics[0].chroma || p.bit_depth_y != pics[0].bit_depth_y || p.bit_depth_c != pics[0].bit_depth_c {
            return Err(hevc::bad("an HEIC grid's tiles differ in size or format"));
        }
    }
    if tw * cols < width || th * rows < height {
        return Err(hevc::bad("an HEIC grid's tiles don't cover its picture"));
    }
    Ok(Tiles { pics, cols, width, height, tw, th })
}

/// Kr and Kb of a matrix_coefficients value (H.273); None for identity (GBR).
fn kr_kb(matrix: i32) -> Option<(f64, f64)> {
    match matrix {
        0 => None,
        1 => Some((0.2126, 0.0722)),
        4 => Some((0.30, 0.11)),
        7 => Some((0.212, 0.087)),
        9 | 10 => Some((0.2627, 0.0593)),
        _ => Some((0.299, 0.114)), // 5, 6, unspecified and the rest: BT.601
    }
}

/// Fixed-point YUV to RGB for one bit depth in and out.
struct Rgb {
    identity: bool,
    y_off: i32,
    c_off: i32,
    cy: i32,
    cr_r: i32,
    cb_g: i32,
    cr_g: i32,
    cb_b: i32,
    max: i32,
}

const FIX: u32 = 16;

impl Rgb {
    fn new(matrix: i32, full: bool, bits_in: u32, bits_out: u32) -> Rgb {
        let max_out = ((1u32 << bits_out) - 1) as f64;
        let s = (1u32 << (bits_in - 8)) as f64;
        let (y_off, y_range, c_range) = if full {
            (0.0, ((1u32 << bits_in) - 1) as f64, ((1u32 << bits_in) - 1) as f64)
        } else {
            (16.0 * s, 219.0 * s, 224.0 * s)
        };
        let one = (1u64 << FIX) as f64;
        let f = |v: f64| (v * one).round() as i32;
        match kr_kb(matrix) {
            None => Rgb {
                identity: true,
                y_off: y_off as i32,
                c_off: y_off as i32,
                cy: f(max_out / y_range),
                cr_r: f(max_out / y_range),
                cb_g: 0,
                cr_g: 0,
                cb_b: f(max_out / y_range),
                max: max_out as i32,
            },
            Some((kr, kb)) => {
                let kg = 1.0 - kr - kb;
                let cs = max_out / c_range;
                Rgb {
                    identity: false,
                    y_off: y_off as i32,
                    c_off: 1 << (bits_in - 1),
                    cy: f(max_out / y_range),
                    cr_r: f(2.0 * (1.0 - kr) * cs),
                    cb_g: f(2.0 * kb * (1.0 - kb) / kg * cs),
                    cr_g: f(2.0 * kr * (1.0 - kr) / kg * cs),
                    cb_b: f(2.0 * (1.0 - kb) * cs),
                    max: max_out as i32,
                }
            }
        }
    }

    #[inline(always)]
    fn px(&self, y: i32, cb: i32, cr: i32) -> [i32; 3] {
        let half = 1 << (FIX - 1);
        if self.identity {
            // GBR: Y is green, Cb blue, Cr red
            let g = ((y - self.y_off) * self.cy + half) >> FIX;
            let b = ((cb - self.c_off) * self.cb_b + half) >> FIX;
            let r = ((cr - self.c_off) * self.cr_r + half) >> FIX;
            return [r.clamp(0, self.max), g.clamp(0, self.max), b.clamp(0, self.max)];
        }
        let yy = (y - self.y_off) * self.cy + half;
        let u = cb - self.c_off;
        let v = cr - self.c_off;
        let r = (yy + self.cr_r * v) >> FIX;
        let g = (yy - self.cb_g * u - self.cr_g * v) >> FIX;
        let b = (yy + self.cb_b * u) >> FIX;
        [r.clamp(0, self.max), g.clamp(0, self.max), b.clamp(0, self.max)]
    }

    /// A grey sample (monochrome pictures): luma alone, through the same range mapping.
    #[inline(always)]
    fn grey(&self, y: i32) -> i32 {
        (((y - self.y_off) * self.cy + (1 << (FIX - 1))) >> FIX).clamp(0, self.max)
    }
}

/// Writes the colour of every tile into out (rows y0..y1 of width x channels samples).
fn colour_rows<T: Copy + TryFrom<i32>>(t: &Tiles, conv: &Rgb, out: &mut [T], channels: usize, y0: usize, y1: usize) {
    #[cfg(target_arch = "x86_64")]
    if hevc::simd::avx2() {
        // SAFETY: the CPU has AVX2
        unsafe { colour_rows_avx2(t, conv, out, channels, y0, y1) };
        return;
    }
    colour_rows_any(t, conv, out, channels, y0, y1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn colour_rows_avx2<T: Copy + TryFrom<i32>>(t: &Tiles, conv: &Rgb, out: &mut [T], channels: usize, y0: usize, y1: usize) {
    colour_rows_any(t, conv, out, channels, y0, y1)
}

/// One row of a colour plane (1 or 2) over the whole picture, the tiles' rows side by side: `row` counts colour rows from
/// the top of the picture. Colour tiles are half as wide and high as the brightness (rounded up).
#[inline(always)]
fn colour_row(t: &Tiles, plane: usize, row: usize, into: &mut [u16]) {
    let (cw, ch) = (t.tw.div_ceil(2), t.th.div_ceil(2));
    let ty = row / ch;
    for (tx, part) in into.chunks_mut(cw).enumerate() {
        let p = &t.pics[ty * t.cols + tx];
        let at = (row - ty * ch + p.crop[2] as usize / 2) * p.stride[plane] + p.crop[0] as usize / 2;
        part.copy_from_slice(&p.planes[plane][at..at + part.len()]);
    }
}

#[inline(always)]
fn colour_rows_any<T: Copy + TryFrom<i32>>(t: &Tiles, conv: &Rgb, out: &mut [T], channels: usize, y0: usize, y1: usize) {
    let Ok(zero) = T::try_from(0) else { return };
    let cast = |v: i32| T::try_from(v).unwrap_or(zero);
    // Colours lie between their two pixels and between two rows, as libheif writes them. Rows y0..y1 look them up
    // between their samples, over the borders of the tiles as well.
    let (wide, high) = (t.width.div_ceil(2), t.height.div_ceil(2));
    let colour = t.pics.first().is_some_and(|p| p.chroma);
    let mut near = [vec![0u16; wide], vec![0u16; wide]];
    let mut far = near.clone();
    let mut mixed = [vec![0i32; wide + 1], vec![0i32; wide + 1]];
    for y in y0..y1 {
        if colour {
            let other = if y % 2 == 0 { (y / 2).saturating_sub(1) } else { (y / 2 + 1).min(high - 1) };
            for k in 0..2 {
                colour_row(t, k + 1, y / 2, &mut near[k]);
                colour_row(t, k + 1, other, &mut far[k]);
                for ((m, &a), &b) in mixed[k].iter_mut().zip(&near[k]).zip(&far[k]) {
                    *m = 3 * a as i32 + b as i32;
                }
                mixed[k][wide] = mixed[k][wide - 1]; // past the right edge: the last one again
            }
        }
        let ty = y / t.th;
        let row = &mut out[(y - y0) * t.width * channels..(y - y0 + 1) * t.width * channels];
        let mut x = 0;
        while x < t.width {
            let tx = x / t.tw;
            let p = &t.pics[ty * t.cols + tx];
            let ly = y - ty * t.th + p.crop[2] as usize;
            let lx0 = p.crop[0] as usize;
            let n = t.tw.min(t.width - x);
            let yrow = &p.planes[0][ly * p.stride[0] + lx0..ly * p.stride[0] + lx0 + n];
            let dst = &mut row[x * channels..(x + n) * channels];
            if !p.chroma {
                for (o, &yv) in dst.chunks_exact_mut(channels).zip(yrow) {
                    let v = cast(conv.grey(yv as i32));
                    o[0] = v;
                    o[1] = v;
                    o[2] = v;
                }
            } else {
                // a tile begins on a colour sample (its sides are even, but for the last one's)
                let (us, vs) = (&mixed[0], &mixed[1]);
                for (k, (o, &yv)) in dst.chunks_exact_mut(channels).zip(yrow).enumerate() {
                    let c = (x + k) / 2;
                    let other = if (x + k) % 2 == 0 { c.saturating_sub(1) } else { (c + 1).min(wide - 1) };
                    let [r, g, b] = conv.px(yv as i32, (3 * us[c] + us[other] + 8) >> 4, (3 * vs[c] + vs[other] + 8) >> 4);
                    o[0] = cast(r);
                    o[1] = cast(g);
                    o[2] = cast(b);
                }
            }
            x += n;
        }
    }
}

/// Writes the alpha tiles' luma into channel 3 of out, scaled from bits_in to bits_out.
fn alpha_rows<T: Copy + TryFrom<i32>>(t: &Tiles, bits_in: u32, bits_out: u32, out: &mut [T], y0: usize, y1: usize) {
    let Ok(zero) = T::try_from(0) else { return };
    let max_in = (1i32 << bits_in) - 1;
    let max_out = (1i32 << bits_out) - 1;
    for y in y0..y1 {
        let ty = y / t.th;
        let row = &mut out[(y - y0) * t.width * 4..(y - y0 + 1) * t.width * 4];
        let mut x = 0;
        while x < t.width {
            let tx = x / t.tw;
            let p = &t.pics[ty * t.cols + tx];
            let ly = y - ty * t.th + p.crop[2] as usize;
            let lx0 = p.crop[0] as usize;
            let n = t.tw.min(t.width - x);
            let yrow = &p.planes[0][ly * p.stride[0] + lx0..ly * p.stride[0] + lx0 + n];
            for (o, &a) in row[x * 4..(x + n) * 4].as_chunks_mut::<4>().0.iter_mut().zip(yrow) {
                let v = if bits_in == bits_out { a as i32 } else { (a as i32 * max_out + max_in / 2) / max_in };
                o[3] = T::try_from(v).unwrap_or(zero);
            }
            x += n;
        }
    }
}

fn unpremultiply<T: Copy + Into<i32> + TryFrom<i32>>(out: &mut [T], max: i32) {
    for px in out.as_chunks_mut::<4>().0 {
        let a: i32 = px[3].into();
        if a == 0 || a == max {
            continue;
        }
        for c in px.iter_mut().take(3) {
            let v: i32 = (*c).into();
            if let Ok(n) = T::try_from(((v * max + a / 2) / a).min(max)) {
                *c = n;
            }
        }
    }
}

fn convert<T: Copy + Send + Sync + Into<i32> + TryFrom<i32>>(color: &Tiles, alpha: Option<&Tiles>, conv: &Rgb, bits_out: u32, premultiplied: bool, threads: usize) -> Vec<T> {
    let channels = if alpha.is_some() { 4 } else { 3 };
    let Ok(zero) = T::try_from(0) else { return Vec::new() };
    let (w, h) = (color.width, color.height);
    let mut out = vec![zero; w * h * channels];
    let band = h.div_ceil(threads.max(1)).max(16);
    let work = |y0: usize, chunk: &mut [T]| {
        let y1 = (y0 + band).min(h);
        colour_rows(color, conv, chunk, channels, y0, y1);
        if let Some(a) = alpha {
            alpha_rows(a, a.pics[0].bit_depth_y, bits_out, chunk, y0, y1);
            if premultiplied {
                unpremultiply(chunk, (1i32 << bits_out) - 1);
            }
        }
    };
    if threads <= 1 || h <= band {
        work(0, &mut out);
    } else {
        std::thread::scope(|sc| {
            for (i, chunk) in out.chunks_mut(band * w * channels).enumerate() {
                let work = &work;
                sc.spawn(move || work(i * band, chunk));
            }
        });
    }
    out
}

type Decoded = (Option<Vec<u8>>, Option<Vec<u16>>, u32, usize, usize, usize);

/// Decodes an HEIF picture: `color` and `alpha` are Jobs (see the type); matrix and full_range
/// come from the file's nclx (-1: take the HEVC stream's own VUI values). bits 8 gives uint8
/// samples; bits 0 gives uint16 samples of the picture's own bit depth. Returns the
/// (height, width, 3 or 4) array and the bit depth of its samples.
#[pyfunction]
#[pyo3(signature = (color, alpha, matrix, full_range, bits, premultiplied=false, threads=0, max_pixels=None))]
#[allow(clippy::too_many_arguments)]
pub fn heif_decode<'py>(
    py: Python<'py>,
    color: Job,
    alpha: Option<Job>,
    matrix: i32,
    full_range: i32,
    bits: u32,
    premultiplied: bool,
    threads: usize,
    max_pixels: Option<u64>,
) -> PyResult<(Bound<'py, PyAny>, u32)> {
    let max_pixels = max_pixels.unwrap_or(MAX_PIXELS).max(1);
    let threads = threads_for(threads);
    let r = py.detach(|| -> hevc::Res<Decoded> {
        let c = decode_tiles(&color, max_pixels, threads)?;
        let a = match &alpha {
            Some(j) => {
                let a = decode_tiles(j, max_pixels, threads)?;
                if a.width != c.width || a.height != c.height {
                    None
                } else {
                    Some(a)
                }
            }
            None => None,
        };
        let p0 = &c.pics[0];
        let full = if full_range >= 0 { full_range > 0 } else { p0.full_range.unwrap_or(false) };
        let m = if matrix >= 0 { matrix } else { p0.matrix as i32 };
        let channels = if a.is_some() { 4 } else { 3 };
        if bits == 8 {
            let conv = Rgb::new(m, full, p0.bit_depth_y, 8);
            Ok((Some(convert::<u8>(&c, a.as_ref(), &conv, 8, premultiplied, threads)), None, 8, c.width, c.height, channels))
        } else {
            let depth = p0.bit_depth_y;
            let conv = Rgb::new(m, full, p0.bit_depth_y, depth);
            Ok((None, Some(convert::<u16>(&c, a.as_ref(), &conv, depth, premultiplied, threads)), depth, c.width, c.height, channels))
        }
    });
    let (v8, v16, depth, w, h, ch) = r.map_err(|e| raise(py, e))?;
    let shape = [h, w, ch];
    let arr = match (v8, v16) {
        (Some(v), _) => PyArray1::from_vec(py, v).reshape(shape)?.into_any(),
        (_, Some(v)) => PyArray1::from_vec(py, v).reshape(shape)?.into_any(),
        _ => return Err(PyRuntimeError::new_err("no pixels")),
    };
    Ok((arr, depth))
}
