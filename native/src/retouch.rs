//! Retouching: pixels pushed about by a field of distances, and gaps filled from what is round them.
//!
//! A gap is filled patch by patch from its edge inwards, strong lines first, each patch from the place in the picture
//! that fits best (Criminisi, Perez and Toyama, "Region filling and object removal by exemplar-based image inpainting",
//! 2004). On finer levels of the picture every pixel starts from the place its neighbour below found and tries the
//! places next to those its neighbours use (Ashikhmin's coherent search, 2001). The patches at the edge of the gap look
//! at every place round it instead, and what is made up counts less the deeper it lies, so what is found out there
//! spreads inwards.
use crate::filters::{bad, bicubic, catmull, geom, num, par_for, par_rows, premul_all, run, twin, unpremul_all, Px, Shared};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray2, PyReadonlyArray3, PyReadwriteArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

fn flat<'a, T: numpy::Element>(a: &'a PyReadonlyArray2<'_, T>, h: usize, w: usize, what: &str) -> PyResult<&'a [T]> {
    if a.shape() != [h, w] || !a.is_c_contiguous() {
        return Err(bad(format!("{what}: as many rows and columns as the pixels, C-contiguous")));
    }
    a.as_slice().map_err(|_| bad(format!("{what}: C-contiguous")))
}

/// Each pixel becomes what lies `dx`, `dy` pixels from it (two float32 arrays, rows x columns), sampled bicubically from
/// the colours multiplied by the alpha. Past the border the border repeats.
#[pyfunction]
pub fn retouch_displace(
    py: Python<'_>,
    pixels: &Bound<'_, PyAny>,
    dx: PyReadonlyArray2<'_, f32>,
    dy: PyReadonlyArray2<'_, f32>,
) -> PyResult<Py<PyAny>> {
    let sh = dx.shape();
    let (h, w) = (sh[0], sh[1]);
    let (ax, ay) = (flat(&dx, h, w, "dx")?, flat(&dy, h, w, "dy")?);
    let got: Vec<usize> = pixels.getattr("shape")?.extract()?;
    if got.len() != 3 || got[0] != h || got[1] != w {
        return Err(bad("dx, dy: as many rows and columns as the pixels"));
    }
    run(py, pixels, move |p| {
        premul_all(&mut p.d, w);
        let src = std::mem::take(&mut p.d);
        let mut out = src.clone();
        par_rows(&mut out, w * 4, 0, |ya, rows| {
            for (i, row) in rows.chunks_mut(w * 4).enumerate() {
                let y = ya + i;
                for (x, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let (mx, my) = (ax[y * w + x], ay[y * w + x]);
                    if (mx == 0.0 && my == 0.0) || !mx.is_finite() || !my.is_finite() {
                        continue;
                    }
                    let sx = (x as f32 + mx).clamp(0.0, (w - 1) as f32);
                    let sy = (y as f32 + my).clamp(0.0, (h - 1) as f32);
                    px.copy_from_slice(&bicubic(&src, w, h, sx, sy));
                    px[3] = px[3].clamp(0.0, 1.0);
                }
            }
        });
        unpremul_all(&mut out, w);
        p.d = out;
    })
}

/// What a go of the brush does, by how far each pixel under it is to be taken from elsewhere.
#[derive(Clone, Copy)]
enum Go {
    Push(f32, f32),
    Scale(f32),
    Turn(f32),
    Back(f32),
}

/// A pixel of `was` (rows of w) by bicubic sampling, the colours multiplied by the alpha, the border repeated.
#[inline(always)]
fn sharp<T: Px>(was: &[T], w: usize, h: usize, x: f32, y: f32) -> [f32; 4] {
    let (x, y) = (x.clamp(0.0, (w - 1) as f32), y.clamp(0.0, (h - 1) as f32));
    let (xf, yf) = (x.floor(), y.floor());
    let (wx, wy) = (catmull(x - xf), catmull(y - yf));
    let (xi, yi) = (xf as i64, yf as i64);
    let mut o = [0f32; 4];
    for (j, &b) in wy.iter().enumerate() {
        let yy = (yi + j as i64 - 1).clamp(0, h as i64 - 1) as usize;
        for (i, &a) in wx.iter().enumerate() {
            let xx = (xi + i as i64 - 1).clamp(0, w as i64 - 1) as usize;
            let p = &was[(yy * w + xx) * 4..(yy * w + xx) * 4 + 4];
            let (k, q) = (a * b, p[3].up());
            for c in 0..3 {
                o[c] += k * q * p[c].up();
            }
            o[3] += k * q;
        }
    }
    o[3] = o[3].clamp(0.0, 1.0);
    if o[3] > 1e-6 {
        for c in 0..3 {
            o[c] /= o[3];
        }
    } else {
        o = [0.0; 4];
    }
    o
}

/// How far the pixels at x, y are moved, between four of them.
#[inline(always)]
fn moved(field: &[f32], w: usize, h: usize, x: f32, y: f32) -> (f32, f32) {
    let (x, y) = (x.clamp(0.0, (w - 1) as f32), y.clamp(0.0, (h - 1) as f32));
    let (x0, y0) = (x as usize, y as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let at = |c: usize| {
        let top = field[(y0 * w + x0) * 2 + c] * (1.0 - fx) + field[(y0 * w + x1) * 2 + c] * fx;
        let low = field[(y1 * w + x0) * 2 + c] * (1.0 - fx) + field[(y1 * w + x1) * 2 + c] * fx;
        top * (1.0 - fy) + low * fy
    };
    (at(0), at(1))
}

#[allow(clippy::too_many_arguments)]
fn go<T: Px>(
    py: Python<'_>,
    field: &mut [f32],
    was: &PyReadonlyArray3<'_, T>,
    (x0, y0, w, h): (usize, usize, usize, usize),
    (cx, cy, r): (f32, f32, f32),
    does: Go,
    hold: Option<&[f32]>,
) -> PyResult<(Py<PyAny>, f32)> {
    let (fh, fw, px) = geom(was, "was")?;
    if field.len() != fw * fh * 2 || x0 + w > fw || y0 + h > fh || w == 0 || h == 0 {
        return Err(bad("field, box: the field as large as the picture, the box inside it"));
    }
    let (out, most) = py.detach(|| {
        let mut out = vec![T::down(0.0); w * h * 4];
        let mut new = vec![0f32; w * h * 2];
        let spare = Shared::new(&mut new);
        let old = &*field;
        par_rows(&mut out, w * 4, if w * h < 4096 { h } else { 0 }, |ya, rows| {
            for (k, row) in rows.chunks_mut(w * 4).enumerate() {
                let y = ya + k;
                // Safety: each row belongs to one band
                let to = unsafe { spare.part(y * w * 2, (y + 1) * w * 2) };
                let fy = (y0 + y) as f32;
                let dy = fy + 0.5 - cy;
                for x in 0..w {
                    let fx = (x0 + x) as f32;
                    let dx = fx + 0.5 - cx;
                    let i = (y0 + y) * fw + x0 + x;
                    let near = (1.0 - (dx * dx + dy * dy) / (r * r)).max(0.0);
                    let share = near * near * hold.map_or(1.0, |m| m[y * w + x]);
                    let mut d = (old[i * 2], old[i * 2 + 1]);
                    if share > 0.0 {
                        let (sx, sy) = match does {
                            Go::Push(a, b) => (a * share, b * share),
                            Go::Scale(a) => (dx * a * share, dy * a * share),
                            Go::Turn(a) => {
                                let (s, c) = (a * share).sin_cos();
                                (dx - (dx * c + dy * s), dy - (dy * c - dx * s))
                            }
                            Go::Back(_) => (0.0, 0.0),
                        };
                        d = if let Go::Back(a) = does {
                            let k = 1.0 - (a * share).min(1.0);
                            (d.0 * k, d.1 * k)
                        } else {
                            let n = moved(old, fw, fh, fx - sx, fy - sy);
                            (n.0 - sx, n.1 - sy)
                        };
                    }
                    (to[x * 2], to[x * 2 + 1]) = d;
                    let o = &mut row[x * 4..x * 4 + 4];
                    if d == (0.0, 0.0) {
                        o.copy_from_slice(&px[i * 4..i * 4 + 4]);
                    } else {
                        let v = sharp(px, fw, fh, fx + d.0, fy + d.1);
                        for c in 0..4 {
                            o[c] = T::down(v[c].max(0.0));
                        }
                    }
                }
            }
        });
        let mut most = 0f32;
        for y in 0..h {
            let row = &new[y * w * 2..(y + 1) * w * 2];
            most = row.iter().fold(most, |m, v| m.max(v.abs()));
            let i = ((y0 + y) * fw + x0) * 2;
            field[i..i + w * 2].copy_from_slice(row);
        }
        (out, most)
    });
    Ok((PyArray1::from_vec(py, out).reshape([h, w, 4])?.into_any().unbind(), most))
}

/// One go of a round brush that moves pixels about. `field` (float32, rows x columns x 2) says from how far away each pixel
/// is taken, `was` holds the pixels as they were. Inside `area` (x, y, width, height) the field is changed and the pixels
/// are made anew from `was`; gives them and the furthest any is taken from. `does`: "push" (by a, b pixels), "scale" (a
/// above 0: bigger), "turn" (by a, in radians), "back" (a: the share taken back). `hold`: the share of each pixel of the
/// area that may move.
#[pyfunction]
#[pyo3(signature = (field, was, area, centre, radius, does, a, b=0.0, hold=None))]
#[allow(clippy::too_many_arguments)]
pub fn retouch_push(
    py: Python<'_>,
    mut field: PyReadwriteArray3<'_, f32>,
    was: &Bound<'_, PyAny>,
    area: (usize, usize, usize, usize),
    centre: (f64, f64),
    radius: f64,
    does: &str,
    a: f64,
    b: f64,
    hold: Option<PyReadonlyArray2<'_, f32>>,
) -> PyResult<(Py<PyAny>, f32)> {
    let (a, b) = (num(a, -1e5, 1e5, "a")? as f32, num(b, -1e5, 1e5, "b")? as f32);
    let at = (num(centre.0, -1e7, 1e7, "centre")? as f32, num(centre.1, -1e7, 1e7, "centre")? as f32, num(radius, 0.1, 1e6, "radius")? as f32);
    let does = match does {
        "push" => Go::Push(a, b),
        "scale" => Go::Scale(a),
        "turn" => Go::Turn(a),
        "back" => Go::Back(a.max(0.0)),
        _ => return Err(bad("does: push, scale, turn or back")),
    };
    if area.2 > 1 << 20 || area.3 > 1 << 20 || area.0 > 1 << 27 || area.1 > 1 << 27 {
        return Err(bad("field, box: the field as large as the picture, the box inside it"));
    }
    let hold = match &hold {
        Some(m) => Some(flat(m, area.3, area.2, "hold")?),
        None => None,
    };
    let field = field.as_slice_mut().map_err(|_| bad("field: C-contiguous"))?;
    if let Ok(p) = was.extract::<PyReadonlyArray3<u8>>() {
        go(py, field, &p, area, at, does, hold)
    } else if let Ok(p) = was.extract::<PyReadonlyArray3<u16>>() {
        go(py, field, &p, area, at, does, hold)
    } else if let Ok(p) = was.extract::<PyReadonlyArray3<f32>>() {
        go(py, field, &p, area, at, does, hold)
    } else {
        Err(PyTypeError::new_err("was: a uint8, uint16 or float32 array (rows x columns x 4)"))
    }
}

/// How much less a pixel of the gap counts for each step it lies deeper, where patches are compared and where they vote.
const DOUBT: f32 = 0.26;
/// How deep the patches lie that look at every place round the gap, and how many looks that may take in all.
const EDGE: f32 = 3.0;
const LOOKS: usize = 5_000_000;
/// How many times every patch looks at every place there is, on a small copy; in between, the cheap looks near by settle.
const WIDE: usize = 2;

/// The numbers of a pixel: red, green, blue, and how much the picture changes there from column to column and row to row
/// (measured at full size, so that a speckled place is still told from a plain one on a small copy).
const DEEP: usize = 5;

#[inline(always)]
fn apart(a: &[f32; DEEP], b: &[f32; DEEP]) -> f32 {
    let mut s = 0.0;
    for k in 0..DEEP {
        s += (a[k] - b[k]) * (a[k] - b[k]);
    }
    s
}

struct Work {
    w: usize,
    h: usize,
    far: f32, // what a place costs for each pixel it is away, as a share of the picture, squared
    px: Vec<[f32; DEEP]>, // and SPARE more, so that a row can be read 16 numbers at a time
    ok: Vec<bool>,     // what may be taken
    source: Vec<bool>, // whether a whole patch round it may be taken
    trust: Vec<f32>,   // how much each pixel counts: 1 outside the gap
    deep: Vec<f32>,    // how many steps into the gap it lies
    hint: Vec<[f32; 3]>, // the broad colour round each pixel, and in the gap the one to expect there (empty: none)
    pull: f32,         // what a place whose broad colour is off costs
    cap: f32,          // off by more than this (squared) costs no more
    // the patches something changed under (or beside) since they last looked near, and everywhere: the others would find
    // the same again
    fresh: [Vec<bool>; 2],
    heard: Vec<bool>,
}

/// How many steps (to any of the 8 neighbours) each pixel of the gap is from the rest.
fn inward(gap: &[bool], w: usize, h: usize) -> Vec<f32> {
    let mut d: Vec<f32> = gap.iter().map(|&g| if g { f32::INFINITY } else { 0.0 }).collect();
    let mut step = |i: usize, near: [(i64, i64); 4]| {
        if d[i] == 0.0 {
            return;
        }
        let (x, y) = ((i % w) as i64, (i / w) as i64);
        for (dx, dy) in near {
            let (u, v) = (x + dx, y + dy);
            if u >= 0 && v >= 0 && u < w as i64 && v < h as i64 {
                d[i] = d[i].min(d[v as usize * w + u as usize] + 1.0);
            }
        }
    };
    for i in 0..w * h {
        step(i, [(-1, 0), (-1, -1), (0, -1), (1, -1)]);
    }
    for i in (0..w * h).rev() {
        step(i, [(1, 0), (1, 1), (0, 1), (-1, 1)]);
    }
    d
}

/// So many pixels hold at least 15 numbers.
const SPARE: usize = 3;

/// The patch round a pixel of the gap, ready to be compared with many others: the rows of what is known or made up, and
/// what each number counts (as much in all as if each pixel counted 1), filled up with numbers that count nothing.
struct Want {
    rows: Vec<(i64, usize)>, // how far each row's first pixel is from the middle one, and how much it counts most first
    wide: usize,             // pixels in a row
    long: usize,             // sixteens in a row
    has: Vec<[f32; 16]>,
    counts: Vec<[f32; 16]>,
    all: f32,
    at: (f32, f32),
    far: f32,
    hint: [f32; 3],
}

twin! {
    /// The best of `places` (each with a whole patch round it) for the patch, where it is better than `best`.
    fn better(want: &Want, px: &[[f32; DEEP]], hint: &[[f32; 3]], pull: f32, cap: f32, w: usize, places: &[usize], best: &mut (f32, usize)) {
        let px = px.as_flattened();
        for &j in places {
            let (dx, dy) = (want.at.0 - (j % w) as f32, want.at.1 - (j / w) as f32);
            let mut s = want.far * (dx * dx + dy * dy) * want.all;
            if pull > 0.0 {
                let (a, b) = (&want.hint, &hint[j]);
                let off = (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]);
                s += pull * off.min(cap) * want.all;
                if s >= best.0 {
                    continue;
                }
            }
            for &(d, k) in &want.rows {
                let a = (j as i64 + d) as usize * DEEP;
                let there = px[a..a + want.long * 16].as_chunks::<16>().0;
                let (has, counts) = (&want.has[k..k + want.long], &want.counts[k..k + want.long]);
                // sixteen sums side by side: one alone would wait for each addition to end before the next
                let mut sum = [0f32; 16];
                for ((q, p), c) in there.iter().zip(has).zip(counts) {
                    for l in 0..16 {
                        sum[l] += c[l] * (p[l] - q[l]) * (p[l] - q[l]);
                    }
                }
                let mut half = [0f32; 8];
                for l in 0..8 {
                    half[l] = sum[l] + sum[l + 8];
                }
                s += (half[0] + half[4]) + (half[1] + half[5]) + ((half[2] + half[6]) + (half[3] + half[7]));
                if s >= best.0 {
                    break;
                }
            }
            if s < best.0 {
                *best = (s, j);
            }
        }
    }
}

/// Where the whole square of `r` round a pixel lies in the picture and on allowed pixels.
fn whole(ok: &[bool], w: usize, h: usize, r: usize) -> Vec<bool> {
    let mut sum = vec![0u32; (w + 1) * (h + 1)];
    for y in 0..h {
        let mut row = 0;
        for x in 0..w {
            row += !ok[y * w + x] as u32;
            sum[(y + 1) * (w + 1) + x + 1] = sum[y * (w + 1) + x + 1] + row;
        }
    }
    let mut out = vec![false; w * h];
    for y in r..h.saturating_sub(r) {
        for x in r..w.saturating_sub(r) {
            let (a, b, c, d) = (x - r, y - r, x + r + 1, y + r + 1);
            let s = sum[d * (w + 1) + c] + sum[b * (w + 1) + a] - sum[b * (w + 1) + c] - sum[d * (w + 1) + a];
            out[y * w + x] = s == 0;
        }
    }
    out
}

impl Work {
    fn away(&self, i: usize, j: usize) -> f32 {
        let (dx, dy) = ((i % self.w) as f32 - (j % self.w) as f32, (i / self.w) as f32 - (j / self.w) as f32);
        let mut s = self.far * (dx * dx + dy * dy) / (self.w * self.w + self.h * self.h) as f32;
        if self.pull > 0.0 {
            let (a, b) = (&self.hint[i], &self.hint[j]);
            s += self.pull * (0..3).map(|c| (a[c] - b[c]) * (a[c] - b[c])).sum::<f32>().min(self.cap);
        }
        s
    }

    fn luma(&self, i: usize) -> f32 {
        let p = self.px[i];
        0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
    }

    /// Confidence times how strongly a line of the picture runs into the gap here.
    fn priority(&self, i: usize, known: &[bool], conf: &[f32], r: usize) -> f32 {
        let (w, h) = (self.w, self.h);
        let (x, y) = (i % w, i / w);
        let (mut c, mut n) = (0.0, 0.0f32);
        let mut best = 0.0f32;
        let (xa, xb) = (x.saturating_sub(r), (x + r).min(w - 1));
        let (ya, yb) = (y.saturating_sub(r), (y + r).min(h - 1));
        // which way the gap lies
        let at = |xx: i64, yy: i64| xx < 0 || yy < 0 || xx >= w as i64 || yy >= h as i64 || known[yy as usize * w + xx as usize];
        let (xi, yi) = (x as i64, y as i64);
        let nx = at(xi + 1, yi) as i32 - at(xi - 1, yi) as i32;
        let ny = at(xi, yi + 1) as i32 - at(xi, yi - 1) as i32;
        let long = ((nx * nx + ny * ny) as f32).sqrt().max(1.0);
        for yy in ya..=yb {
            for xx in xa..=xb {
                let j = yy * w + xx;
                n += 1.0;
                if !known[j] {
                    continue;
                }
                c += conf[j];
                if xx > 0 && yy > 0 && xx + 1 < w && yy + 1 < h && known[j - 1] && known[j + 1] && known[j - w] && known[j + w] {
                    let gx = self.luma(j + 1) - self.luma(j - 1);
                    let gy = self.luma(j + w) - self.luma(j - w);
                    let runs = (-gy * nx as f32 + gx * ny as f32).abs() / long;
                    best = best.max(runs);
                }
            }
        }
        c / n * (best + 0.001)
    }

    /// The place whose patch is most like what is known of the one round `i`.
    fn nearest(&self, i: usize, known: &[bool], r: usize) -> Option<usize> {
        let (w, h) = (self.w, self.h);
        let (x, y) = ((i % w) as i64, (i / w) as i64);
        let ri = r as i64;
        let mut want: Vec<(i64, [f32; DEEP])> = Vec::with_capacity((2 * r + 1) * (2 * r + 1));
        for yy in (y - ri).max(0)..=(y + ri).min(h as i64 - 1) {
            for xx in (x - ri).max(0)..=(x + ri).min(w as i64 - 1) {
                let j = yy * w as i64 + xx;
                if known[j as usize] {
                    want.push((j - i as i64, self.px[j as usize]));
                }
            }
        }
        if want.is_empty() {
            return None;
        }
        let mut rows = vec![(f32::INFINITY, usize::MAX); h];
        let out = Shared::new(&mut rows);
        par_for(h.div_ceil(16), |band| {
            let mut low = f32::INFINITY;
            for yy in band * 16..((band + 1) * 16).min(h) {
                let mut best = (f32::INFINITY, usize::MAX);
                for j in yy * w..(yy + 1) * w {
                    if !self.source[j] {
                        continue;
                    }
                    let mut s = self.away(i, j) * want.len() as f32;
                    for part in want.chunks(9) {
                        for &(d, c) in part {
                            let q = self.px[(j as i64 + d) as usize];
                            s += apart(&q, &c);
                        }
                        if s >= low {
                            break;
                        }
                    }
                    if s < low {
                        low = s;
                        best = (s, j);
                    }
                }
                // Safety: each row belongs to one band
                unsafe { out.part(yy, yy + 1)[0] = best };
            }
        });
        rows.iter().copied().filter(|b| b.1 != usize::MAX).min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))).map(|b| b.1)
    }

    fn fill(&mut self, gap: &[bool], r: usize) -> Option<Vec<usize>> {
        let (w, h) = (self.w, self.h);
        let n = w * h;
        let mut from: Vec<usize> = (0..n).collect();
        let mut known: Vec<bool> = gap.iter().map(|g| !g).collect();
        let mut conf: Vec<f32> = known.iter().map(|&k| k as u8 as f32).collect();
        let mut rank = vec![-1.0f32; n]; // below 0: not at the edge of the gap
        let edge = |i: usize, known: &[bool]| {
            let (x, y) = (i % w, i / w);
            !known[i] && ((x > 0 && known[i - 1]) || (x + 1 < w && known[i + 1]) || (y > 0 && known[i - w]) || (y + 1 < h && known[i + w]))
        };
        let mut front: Vec<usize> = (0..n).filter(|&i| edge(i, &known)).collect();
        for &i in &front {
            rank[i] = self.priority(i, &known, &conf, r);
        }
        while let Some((at, &i)) = front.iter().enumerate().max_by(|a, b| rank[*a.1].total_cmp(&rank[*b.1]).then(b.1.cmp(a.1))) {
            if known[i] {
                front.swap_remove(at);
                continue;
            }
            let j = self.nearest(i, &known, r)?;
            let (x, y) = (i % w, i / w);
            let (xa, xb) = (x.saturating_sub(r), (x + r).min(w - 1));
            let (ya, yb) = (y.saturating_sub(r), (y + r).min(h - 1));
            let mut c = 0.0;
            for yy in ya..=yb {
                for xx in xa..=xb {
                    c += conf[yy * w + xx] * known[yy * w + xx] as u8 as f32;
                }
            }
            let c = c / ((2 * r + 1) * (2 * r + 1)) as f32;
            let mut new = Vec::new();
            for yy in ya..=yb {
                for xx in xa..=xb {
                    let t = yy * w + xx;
                    if !known[t] {
                        let s = (j as i64 + t as i64 - i as i64) as usize;
                        self.px[t] = self.px[s];
                        from[t] = s;
                        conf[t] = c;
                        new.push(t);
                    }
                }
            }
            for &t in &new {
                known[t] = true;
                rank[t] = -1.0;
            }
            front.retain(|&t| !known[t]);
            let far = r + 1;
            for yy in ya.saturating_sub(far)..=(yb + far).min(h - 1) {
                for xx in xa.saturating_sub(far)..=(xb + far).min(w - 1) {
                    let t = yy * w + xx;
                    if edge(t, &known) {
                        if rank[t] < 0.0 {
                            front.push(t);
                        }
                        rank[t] = self.priority(t, &known, &conf, r).max(0.0);
                    }
                }
            }
        }
        Some(from)
    }

    fn want(&self, i: usize, r: usize) -> Want {
        let (w, h) = (self.w, self.h);
        let (x, y) = (i % w, i / w);
        let (xa, xb) = (x.saturating_sub(r), (x + r).min(w - 1));
        let (ya, yb) = (y.saturating_sub(r), (y + r).min(h - 1));
        let (wide, all) = (xb - xa + 1, ((2 * r + 1) * (2 * r + 1)) as f32);
        let long = (wide * DEEP).div_ceil(16);
        let sums: Vec<f32> = (ya..=yb).map(|yy| self.trust[yy * w + xa..=yy * w + xb].iter().sum()).collect();
        let up = all / sums.iter().sum::<f32>();
        let mut has = vec![[0f32; 16]; long * sums.len()];
        let mut counts = has.clone();
        for (k, yy) in (ya..=yb).enumerate() {
            let a = yy * w + xa;
            let to = has[k * long..(k + 1) * long].as_flattened_mut();
            to[..wide * DEEP].copy_from_slice(self.px[a..a + wide].as_flattened());
            let to = counts[k * long..(k + 1) * long].as_flattened_mut();
            for (c, t) in to.chunks_mut(DEEP).zip(&self.trust[a..a + wide]) {
                c.fill(t * up);
            }
        }
        // the rows that count most first: a bad place is seen to be one sooner
        let mut order: Vec<usize> = (0..sums.len()).collect();
        order.sort_by(|&a, &b| sums[b].total_cmp(&sums[a]));
        let rows = order.into_iter().map(|k| (((ya + k) * w + xa) as i64 - i as i64, k * long)).collect();
        Want { rows, wide, long, has, counts, all, at: (x as f32, y as f32), far: self.far / (w * w + h * h) as f32, hint: if self.pull > 0.0 { self.hint[i] } else { [0.0; 3] } }
    }

    /// Whether the patch round `j` is more like the one wanted than `best`; where it sticks out of what may be taken, by
    /// the rest of it.
    fn look(&self, i: usize, want: &Want, j: usize, best: &mut (f32, usize)) {
        if self.source[j] {
            return better(want, &self.px, &self.hint, self.pull, self.cap, self.w, &[j], best);
        }
        let (w, h) = (self.w as i64, self.h as i64);
        let (x, y) = (i as i64 % w, i as i64 / w);
        let (u, v) = (j as i64 % w, j as i64 / w);
        let (mut part, mut n, mut all) = (0.0, 0.0f32, 0.0f32);
        for &(d, k) in &want.rows {
            let (has, counts) = (want.has[k..].as_flattened(), want.counts[k..].as_flattened());
            for c in 0..want.wide {
                let t = i as i64 + d + c as i64;
                let (dx, dy) = (t % w - x, t / w - y);
                let much = counts[c * DEEP];
                all += much;
                if u + dx < 0 || v + dy < 0 || u + dx >= w || v + dy >= h {
                    continue;
                }
                let q = ((v + dy) * w + u + dx) as usize;
                if self.ok[q] {
                    part += much * has[c * DEEP..(c + 1) * DEEP].iter().zip(&self.px[q]).map(|(a, b)| (a - b) * (a - b)).sum::<f32>();
                    n += much;
                }
            }
        }
        // where little of it may be taken there is little to go by
        let s = self.away(i, j) * want.all + part * all / n.max(all * 0.02);
        if s < best.0 {
            *best = (s, j);
        }
    }

    /// One look of the patches at the edge of the gap at every place round it, in a box as large as there is time for.
    fn round(&mut self, todo: &[usize], from: &mut [usize], r: usize) {
        let w = self.w;
        let edge: Vec<usize> = todo.iter().copied().filter(|&i| self.deep[i] <= EDGE).collect();
        let (mut a, mut b, mut c, mut d) = (w, self.h, 0, 0);
        for &i in todo {
            (a, b, c, d) = (a.min(i % w), b.min(i / w), c.max(i % w), d.max(i / w));
        }
        let most = LOOKS / edge.len().max(1);
        let mut m = 16;
        while m < w.max(self.h) && (c - a + 2 * m) * (d - b + 2 * m) < most {
            m += m / 4;
        }
        let places: Vec<usize> = (b.saturating_sub(m)..=(d + m).min(self.h - 1))
            .flat_map(|y| y * w + a.saturating_sub(m)..=y * w + (c + m).min(w - 1))
            .filter(|&j| self.source[j])
            .collect();
        self.wide(&edge, &places, from, r);
        self.agree(todo, from, r);
        self.fresh[0].fill(true);
    }

    /// Looks near by until nothing changes any more, or `passes` of them.
    fn near(&mut self, todo: &[usize], from: &mut [usize], r: usize, passes: usize) {
        for _ in 0..passes {
            if !self.pass(todo, from, r) {
                break;
            }
        }
    }

    /// Looks at every place there is, and after each the cheap ones near by.
    fn settle(&mut self, todo: &[usize], places: &[usize], from: &mut [usize], r: usize, passes: usize) {
        for k in 0..WIDE.min(passes) {
            if !self.wide(todo, places, from, r) {
                break;
            }
            if k == 0 {
                self.agree(todo, from, r); // all of them: until now they held what was put in first
            }
            self.near(todo, from, r, passes);
        }
    }

    /// One look of every pixel of `todo` at every one of the places.
    fn wide(&mut self, todo: &[usize], places: &[usize], from: &mut [usize], r: usize) -> bool {
        let todo = &self.stirred(1, todo);
        let mut now = vec![0usize; todo.len()];
        {
            let (me, was) = (&*self, &*from);
            par_rows(&mut now, 1, 16, |a, part| {
                for (k, to) in part.iter_mut().enumerate() {
                    let i = todo[a + k];
                    let want = me.want(i, r);
                    let mut best = (f32::INFINITY, was[i]);
                    me.look(i, &want, was[i], &mut best);
                    better(&want, &me.px, &me.hint, me.pull, me.cap, me.w, places, &mut best);
                    *to = best.1;
                }
            });
        }
        self.take(1, todo, &now, from, r)
    }

    /// The places found are taken up, and each pixel of the gap becomes the mean of what the patches over it say; whether
    /// anything changed.
    fn take(&mut self, kind: usize, todo: &[usize], now: &[usize], from: &mut [usize], r: usize) -> bool {
        let mut other = false;
        let mut news = Vec::new(); // the pixels a patch that changed its place lies over
        for &i in todo {
            self.fresh[kind][i] = false;
        }
        for (&i, &j) in todo.iter().zip(now) {
            if from[i] != j {
                other = true;
                from[i] = j;
                self.stir(i, 1); // the patches next to it try its place
                let (x, y) = (i % self.w, i / self.w);
                for yy in y.saturating_sub(r)..=(y + r).min(self.h - 1) {
                    for q in yy * self.w + x.saturating_sub(r)..=yy * self.w + (x + r).min(self.w - 1) {
                        if self.deep[q] > 0.0 && !self.heard[q] {
                            self.heard[q] = true;
                            news.push(q);
                        }
                    }
                }
            }
        }
        for &q in &news {
            self.heard[q] = false;
        }
        self.agree(&news, from, r);
        other
    }

    fn agree(&mut self, todo: &[usize], from: &[usize], r: usize) {
        let mut new = vec![[0f32; DEEP]; todo.len()];
        let me = &*self;
        par_rows(&mut new, 1, 256, |a, part| {
            let (w, h, ri) = (me.w as i64, me.h as i64, r as i64);
            for (k, to) in part.iter_mut().enumerate() {
                let i = todo[a + k] as i64;
                let (x, y) = (i % w, i / w);
                let (mut sum, mut n) = ([0f32; DEEP], 0.0f32);
                for yy in (y - ri).max(0)..=(y + ri).min(h - 1) {
                    for xx in (x - ri).max(0)..=(x + ri).min(w - 1) {
                        let q = yy * w + xx;
                        let f = from[q as usize] as i64;
                        if f == q {
                            continue; // not in the gap
                        }
                        let (u, v) = (f % w + x - xx, f / w + y - yy);
                        if u < 0 || v < 0 || u >= w || v >= h || !me.ok[(v * w + u) as usize] {
                            continue;
                        }
                        let near = (ri + 1 - (x - xx).abs().max((y - yy).abs())) as f32 * me.trust[q as usize];
                        let c = &me.px[(v * w + u) as usize];
                        for d in 0..DEEP {
                            sum[d] += near * c[d];
                        }
                        n += near;
                    }
                }
                *to = if n > 0.0 { sum.map(|v| v / n) } else { me.px[from[i as usize]] };
            }
        });
        for (&i, c) in todo.iter().zip(new) {
            if self.px[i] != c {
                self.px[i] = c;
                self.stir(i, r);
            }
        }
    }

    /// Those of the patches that are to look again.
    fn stirred(&self, kind: usize, todo: &[usize]) -> Vec<usize> {
        todo.iter().copied().filter(|&i| self.fresh[kind][i]).collect()
    }

    /// The patches round the pixels up to `r` from this one are to look again.
    fn stir(&mut self, i: usize, r: usize) {
        let (x, y) = (i % self.w, i / self.w);
        for yy in y.saturating_sub(r)..=(y + r).min(self.h - 1) {
            for f in &mut self.fresh {
                f[yy * self.w + x.saturating_sub(r)..=yy * self.w + (x + r).min(self.w - 1)].fill(true);
            }
        }
    }

    /// One look of every pixel of the gap at the places its neighbours use, and at those next to its own.
    fn pass(&mut self, todo: &[usize], from: &mut [usize], r: usize) -> bool {
        let w = self.w as i64;
        let todo = &self.stirred(0, todo);
        let mut now = vec![0usize; todo.len()];
        {
            let (me, was) = (&*self, &*from);
            par_rows(&mut now, 1, 256, |a, part| {
                for (k, to) in part.iter_mut().enumerate() {
                    let i = todo[a + k];
                    let want = me.want(i, r);
                    let mut best = (f32::INFINITY, was[i]);
                    let mut tried = [usize::MAX; 17];
                    let mut n = 0;
                    let mut look = |j: i64, best: &mut (f32, usize)| {
                        if j < 0 || j as usize >= me.source.len() || !me.ok[j as usize] || tried[..n].contains(&(j as usize)) {
                            return;
                        }
                        tried[n] = j as usize;
                        n += 1;
                        me.look(i, &want, j as usize, best);
                    };
                    look(was[i] as i64, &mut best);
                    for (dx, dy) in [(0, -1), (-1, 0), (1, 0), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
                        let (x, y) = (i as i64 % w + dx, i as i64 / w + dy);
                        if x >= 0 && y >= 0 && x < w && y < me.h as i64 {
                            let d = dy * w + dx;
                            let q = (i as i64 + d) as usize;
                            if was[q] != q {
                                look(was[q] as i64 - d, &mut best);
                            }
                        }
                        look(was[i] as i64 + dy * w + dx, &mut best);
                    }
                    *to = best.1;
                }
            });
        }
        self.take(0, todo, &now, from, r)
    }
}

/// The colours and how rough the picture is round each pixel (rows x columns x 5): the mean change of the colours from one
/// row, and one column, to the next, over `round` pixels to each side, times `much`; what `gap` marks (uint8) is left out.
/// `pixels` float32, rows x columns x 4.
#[pyfunction]
pub fn retouch_rough(py: Python<'_>, pixels: PyReadonlyArray3<'_, f32>, gap: PyReadonlyArray2<'_, u8>, round: usize, much: f32) -> PyResult<Py<PyAny>> {
    let (h, w, px) = geom(&pixels, "pixels")?;
    let gap = flat(&gap, h, w, "gap")?;
    let round = num(round as f64, 1.0, 1000.0, "round")? as usize;
    let out = py.detach(|| rough(px, gap, h, w, round, much));
    Ok(PyArray1::from_vec(py, out).reshape([h, w, DEEP])?.into_any().unbind())
}

fn rough(px: &[f32], gap: &[u8], h: usize, w: usize, round: usize, much: f32) -> Vec<f32> {
    const STRIP: usize = 64;
    let mut out = vec![0f32; h * w * DEEP];
    par_rows(&mut out, w * DEEP, 0, |y0, rows| {
        for (o, p) in rows.as_chunks_mut::<DEEP>().0.iter_mut().zip(px[y0 * w * 4..].as_chunks::<4>().0) {
            o[..3].copy_from_slice(&p[..3]);
        }
    });
    for (axis, next, count) in [(0, w, h), (1, 1, w)] {
        if count < 2 {
            continue;
        }
        // the change to the next one, and whether both are known, summed down the columns
        let mut sums = vec![[0f32; 2]; h * w];
        let to = Shared::new(&mut sums);
        par_for(w.div_ceil(STRIP), |k| {
            let (a, n) = (k * STRIP, STRIP.min(w - k * STRIP));
            let mut c = vec![[0f64; 2]; (h + 1) * n]; // the sums from the top
            for y in 0..h {
                let (above, below) = c[y * n..(y + 2) * n].split_at_mut(n);
                for x in 0..n {
                    let i = y * w + a + x;
                    let last = if axis == 0 { y + 1 == h } else { a + x + 1 == w };
                    let mut v = [0f64; 2];
                    if !last && gap[i] == 0 && gap[i + next] == 0 {
                        let (p, q) = (&px[i * 4..i * 4 + 3], &px[(i + next) * 4..(i + next) * 4 + 3]);
                        v = [1.0, (((q[0] - p[0]).abs() + (q[1] - p[1]).abs() + (q[2] - p[2]).abs()) / 3.0) as f64];
                    }
                    below[x] = [above[x][0] + v[0], above[x][1] + v[1]];
                }
            }
            for y in 0..h {
                let (top, end) = (&c[y.saturating_sub(round) * n..], &c[(y + round + 1).min(h) * n..]);
                // the strips are different columns
                let row = unsafe { to.part(y * w + a, y * w + a + n) };
                for x in 0..n {
                    row[x] = [(end[x][0] - top[x][0]) as f32, (end[x][1] - top[x][1]) as f32];
                }
            }
        });
        // then along the rows
        let sums = &sums;
        par_rows(&mut out, w * DEEP, 0, |y0, rows| {
            let mut c = vec![[0f64; 2]; w + 1];
            for (y, row) in rows.chunks_exact_mut(w * DEEP).enumerate() {
                for (x, v) in sums[(y0 + y) * w..(y0 + y + 1) * w].iter().enumerate() {
                    c[x + 1] = [c[x][0] + v[0] as f64, c[x][1] + v[1] as f64];
                }
                for (x, o) in row.as_chunks_mut::<DEEP>().0.iter_mut().enumerate() {
                    let (a, b) = (c[x.saturating_sub(round)], c[(x + round + 1).min(w)]);
                    let (n, sum) = ((b[0] - a[0]) as f32, (b[1] - a[1]) as f32);
                    o[3 + axis] = if n > 0.5 { sum / n } else { 0.0 } * much;
                }
            }
        });
    }
    out
}

/// Where each pixel of a gap takes its colour from: rows x columns (int64, a place as row * columns + column; every other
/// pixel has its own). `pixels` float32 rows x columns x 5
/// (red, green, blue and two numbers for the texture), `gap` and `source` (what may be taken) uint8, 0 or 1.
/// Without `start` the gap is filled from nothing; with it (places found on the picture half as big, at this size) they
/// are made better in up to `passes` looks at those the neighbours use, after one of the patches at the edge of the gap
/// at every place round it. `far`: what it costs to take from far away. `wide`: every patch also looks at every place there
/// is, twice. `patch` is the side of a patch, odd.
#[pyfunction]
#[pyo3(signature = (pixels, gap, source, patch=9, start=None, passes=3, far=0.0, wide=false, hint=None, pull=0.0, cap=1.0))]
#[allow(clippy::too_many_arguments)]
pub fn retouch_fill(
    py: Python<'_>,
    pixels: PyReadonlyArray3<'_, f32>,
    gap: PyReadonlyArray2<'_, u8>,
    source: PyReadonlyArray2<'_, u8>,
    patch: usize,
    start: Option<PyReadonlyArray2<'_, i64>>,
    passes: usize,
    far: f64,
    wide: bool,
    hint: Option<PyReadonlyArray3<'_, f32>>,
    pull: f64,
    cap: f64,
) -> PyResult<Py<PyAny>> {
    let sh = pixels.shape();
    let (h, w) = (sh[0], sh[1]);
    if sh[2] != DEEP || !pixels.is_c_contiguous() || h == 0 || w == 0 {
        return Err(bad("pixels: rows x columns x 5, C-contiguous"));
    }
    let px = pixels.as_slice().map_err(|_| bad("pixels: C-contiguous"))?;
    let far = num(far, 0.0, 1e6, "far")? as f32;
    let r = num(patch as f64, 3.0, 31.0, "patch")? as usize / 2;
    let passes = num(passes as f64, 0.0, 50.0, "passes")? as usize;
    if start.is_none() && w * h > 1 << 22 {
        return Err(bad("pixels: at most 4 million without start"));
    }
    let gap: Vec<bool> = flat(&gap, h, w, "gap")?.iter().map(|&v| v != 0).collect();
    let ok: Vec<bool> = flat(&source, h, w, "source")?.iter().zip(&gap).map(|(&v, &g)| v != 0 && !g).collect();
    let before = match &start {
        Some(s) => Some(flat(s, h, w, "start")?.to_vec()),
        None => None,
    };
    let hint: Vec<[f32; 3]> = match &hint {
        Some(t) if t.shape() == [h, w, 3] && t.is_c_contiguous() => {
            t.as_slice().map_err(|_| bad("hint: C-contiguous"))?.as_chunks::<3>().0.iter().map(|p| p.map(|v| if v.is_finite() { v.clamp(-16.0, 16.0) } else { 0.0 })).collect()
        }
        Some(_) => return Err(bad("hint: rows x columns x 3, C-contiguous")),
        None => Vec::new(),
    };
    let pull = if hint.is_empty() { 0.0 } else { num(pull, 0.0, 1e6, "pull")? as f32 };
    let cap = num(cap, 0.0, 1e6, "cap")? as f32;
    let clean = |v: f32| if v.is_finite() { v.clamp(-16.0, 16.0) } else { 0.0 };
    let px: Vec<[f32; DEEP]> = px.as_chunks::<DEEP>().0.iter().map(|p| p.map(clean)).chain([[0.0; DEEP]; SPARE]).collect();
    let out = py.detach(move || -> Option<Vec<i64>> {
        let deep = inward(&gap, w, h);
        let trust = deep.iter().map(|d| (-DOUBT * d.min(200.0)).exp()).collect();
        let mut k = Work { w, h, far, px, source: whole(&ok, w, h, r), ok, trust, deep, hint, pull, cap, fresh: [vec![true; w * h], vec![true; w * h]], heard: vec![false; w * h] };
        let places: Vec<usize> = if wide || before.is_none() { (0..w * h).filter(|&j| k.source[j]).collect() } else { Vec::new() };
        let first = k.source.iter().position(|&s| s)?;
        let from = match before {
            None => {
                let todo: Vec<usize> = (0..w * h).filter(|&i| gap[i]).collect();
                let mut from = k.fill(&gap, r)?;
                k.settle(&todo, &places, &mut from, r, passes);
                from
            }
            Some(s) => {
                let todo: Vec<usize> = (0..w * h).filter(|&i| gap[i]).collect();
                let mut from: Vec<usize> = (0..w * h).collect();
                let mut last = first;
                for &i in &todo {
                    let j = s[i];
                    if j >= 0 && (j as usize) < w * h && k.ok[j as usize] {
                        last = j as usize;
                    }
                    from[i] = last;
                }
                k.agree(&todo, &from, r);
                if wide {
                    k.settle(&todo, &places, &mut from, r, passes);
                } else if passes > 0 {
                    k.round(&todo, &mut from, r);
                    k.near(&todo, &mut from, r, passes);
                }
                from
            }
        };
        Some(from.into_iter().map(|v| v as i64).collect())
    });
    match out {
        Some(v) => Ok(PyArray1::from_vec(py, v).reshape([h, w])?.into_any().unbind()),
        None => Err(bad("source: nowhere a whole patch can be taken from")),
    }
}

/// What to add to the colours of a filled gap so that no step shows where two pieces meet, or where one meets the picture
/// (rows x columns x 3, float32): the colours whose changes from pixel to pixel are nearest to those of the places they
/// were taken from (least squares), with the picture round the gap as it is. `pixels` (float32, rows x columns x 4) is the
/// filled picture, `start` what `retouch_fill` gave, `hold` (float32, rows x columns) how firmly each pixel keeps the colour
/// it has, `look` (uint8, 0 or 1) what may be looked at. Only what is just as opaque is compared.
#[pyfunction]
pub fn retouch_even(
    py: Python<'_>,
    pixels: PyReadonlyArray3<'_, f32>,
    gap: PyReadonlyArray2<'_, u8>,
    start: PyReadonlyArray2<'_, i64>,
    hold: PyReadonlyArray2<'_, f32>,
    look: PyReadonlyArray2<'_, u8>,
) -> PyResult<Py<PyAny>> {
    let (h, w, px) = geom(&pixels, "pixels")?;
    let (gap, from) = (flat(&gap, h, w, "gap")?, flat(&start, h, w, "start")?);
    let (hold, look) = (flat(&hold, h, w, "hold")?, flat(&look, h, w, "look")?);
    if from.iter().any(|&j| j < 0 || j as usize >= w * h) {
        return Err(bad("start: places in the picture"));
    }
    let px = px.as_chunks::<4>().0;
    let out = py.detach(|| evened(px, gap, from, hold, look, h, w));
    Ok(PyArray1::from_vec(py, out).reshape([h, w, 3])?.into_any().unbind())
}

/// What to add to the colours of a filled gap so that broad, smooth colours run on through it (rows x columns x 3,
/// float32): copied pieces can't bend, so a soft edge that curves, a cloud's, comes out as steps. Where the picture is
/// plain (`rough`, float32, below `smooth`; in the gap that of the place a pixel was taken from) the colours are pulled by
/// `much` towards the surface that bends least from what is round the gap (a thin plate, stretched by `tension`: Duchon
/// 1977), and their grain stays. `pixels` (float32, rows x columns x 4) is the filled picture, `look` (uint8, 0 or 1) what
/// may be looked at. Found on a copy small enough to be solved exactly.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn retouch_plain(
    py: Python<'_>,
    pixels: PyReadonlyArray3<'_, f32>,
    gap: PyReadonlyArray2<'_, u8>,
    rough: PyReadonlyArray2<'_, f32>,
    look: PyReadonlyArray2<'_, u8>,
    smooth: f32,
    tension: f64,
    much: f32,
) -> PyResult<Py<PyAny>> {
    let (h, w, px) = geom(&pixels, "pixels")?;
    let (gap, rough, look) = (flat(&gap, h, w, "gap")?, flat(&rough, h, w, "rough")?, flat(&look, h, w, "look")?);
    let (tension, much) = (num(tension, 0.0, 100.0, "tension")?, num(much as f64, 0.0, 1.0, "much")? as f32);
    let px = px.as_chunks::<4>().0;
    let out = py.detach(|| plain(px, gap, rough, look, h, w, smooth, tension, much));
    Ok(PyArray1::from_vec(py, out).reshape([h, w, 3])?.into_any().unbind())
}

/// How many pixels of the gap the plate is solved for at most, how far round the gap is looked at, and how many pixels
/// there a part of the gap must touch.
const PLATE: usize = 2000;
const RIM: usize = 2;
const TOUCH: usize = 12;

/// One size of the picture round the gap: the colours, which pixels are plain, and which are the gap's.
struct Plain {
    w: usize,
    h: usize,
    px: Vec<[f32; 3]>,
    ok: Vec<bool>,
    gap: Vec<bool>,
}

impl Plain {
    fn half(&self) -> Plain {
        let (w, h) = (self.w / 2, self.h / 2);
        let mut o = Plain { w, h, px: Vec::with_capacity(w * h), ok: Vec::with_capacity(w * h), gap: Vec::with_capacity(w * h) };
        for y in 0..h {
            for x in 0..w {
                let four = [0, 1, self.w, self.w + 1].map(|d| 2 * (y * self.w + x) + d);
                o.px.push([0, 1, 2].map(|c| four.iter().map(|&i| self.px[i][c]).sum::<f32>() / 4.0));
                o.ok.push(four.iter().all(|&i| self.ok[i]));
                o.gap.push(four.iter().any(|&i| self.gap[i]));
            }
        }
        o
    }

    /// The change towards the plate for each pixel, and how much there is to go by there (0: not solved for, no rim).
    fn change(&self, tension: f64) -> Option<Vec<[f32; 4]>> {
        let (w, h) = (self.w, self.h);
        let near = |i: usize, r: usize, f: &dyn Fn(usize) -> bool| {
            let (x, y) = (i % w, i / w);
            (y.saturating_sub(r)..=(y + r).min(h - 1)).any(|yy| (x.saturating_sub(r)..=(x + r).min(w - 1)).any(|xx| f(yy * w + xx)))
        };
        let rim: Vec<bool> = (0..w * h).map(|i| self.ok[i] && !self.gap[i] && near(i, RIM, &|j| self.gap[j])).collect();
        // the parts of the gap that are plain and touch enough of the rim
        let mut kind = vec![0u8; w * h]; // 1 the rim, 2 to be solved for
        let mut seen = vec![false; w * h];
        for s in 0..w * h {
            if rim[s] {
                kind[s] = 1;
            }
            if seen[s] || !self.gap[s] || !self.ok[s] {
                continue;
            }
            let (mut part, mut k, mut touch) = (vec![s], 0, 0);
            seen[s] = true;
            while k < part.len() {
                let i = part[k];
                k += 1;
                touch += near(i, 1, &|j| rim[j]) as usize;
                let (x, y) = (i % w, i / w);
                for (on, j) in [(x > 0, i.wrapping_sub(1)), (x + 1 < w, i + 1), (y > 0, i.wrapping_sub(w)), (y + 1 < h, i + w)] {
                    if on && !seen[j] && self.gap[j] && self.ok[j] {
                        seen[j] = true;
                        part.push(j);
                    }
                }
            }
            if touch >= TOUCH {
                part.iter().for_each(|&i| kind[i] = 2);
            }
        }
        // numbered across the shorter side, so that neighbours have near numbers
        let across = w <= h;
        let mut number = vec![usize::MAX; w * h];
        let mut all = Vec::new();
        for k in 0..w * h {
            let i = if across { k } else { (k % h) * w + k / h };
            if kind[i] == 2 {
                number[i] = all.len();
                all.push(i);
            }
        }
        let n = all.len();
        if n == 0 {
            return None;
        }
        // least squares: every bend, and every step, as small as can be
        type Bend = (&'static [(usize, usize)], &'static [f64]);
        let stretch = tension * tension;
        let bends: [(Bend, f64); 5] = [
            ((&[(0, 0), (1, 0), (2, 0)], &[1.0, -2.0, 1.0]), 1.0),
            ((&[(0, 0), (0, 1), (0, 2)], &[1.0, -2.0, 1.0]), 1.0),
            ((&[(0, 0), (1, 0), (0, 1), (1, 1)], &[1.0, -1.0, -1.0, 1.0]), 2.0),
            ((&[(0, 0), (1, 0)], &[-1.0, 1.0]), stretch),
            ((&[(0, 0), (0, 1)], &[-1.0, 1.0]), stretch),
        ];
        let mut terms: Vec<(usize, usize, f64)> = Vec::new();
        let mut right = vec![[0f64; 3]; n];
        let mut band = 0;
        for ((at, share), weight) in bends {
            let (dx, dy) = at.iter().fold((0, 0), |a, p| (a.0.max(p.0), a.1.max(p.1)));
            for y in 0..h.saturating_sub(dy) {
                for x in 0..w.saturating_sub(dx) {
                    let i = at.iter().map(|p| (y + p.1) * w + x + p.0);
                    if weight == 0.0 || i.clone().any(|i| kind[i] == 0) || i.clone().all(|i| kind[i] == 1) {
                        continue;
                    }
                    for (a, p) in i.clone().zip(share).filter(|a| kind[a.0] == 2) {
                        for (b, q) in i.clone().zip(share) {
                            let (s, t) = (number[a], number[b]);
                            if kind[b] == 1 {
                                less(&mut right[s], weight * p * q, &self.px[b].map(f64::from));
                            } else if t <= s {
                                band = band.max(s - t);
                                terms.push((s, t, weight * p * q));
                            }
                        }
                    }
                }
            }
        }
        let wide = band + 1;
        let mut a = vec![0f64; n * wide]; // row s holds the columns s - band ..= s
        for (s, t, v) in terms {
            a[s * wide + t + band - s] += v;
        }
        for s in 0..n {
            a[s * wide + band] += 1e-9;
        }
        // Cholesky within the band
        for s in 0..n {
            let from = s.saturating_sub(band);
            let (done, row) = a.split_at_mut(s * wide);
            let row = &mut row[..wide];
            for t in from..=s {
                let first = from.max(t.saturating_sub(band));
                let mut v = row[t + band - s];
                if t < s {
                    let other = &done[t * wide..(t + 1) * wide];
                    let long = t - first;
                    v -= dot(&row[first + band - s..][..long], &other[first + band - t..][..long]);
                    row[t + band - s] = v / other[band];
                } else {
                    let long = s - first;
                    v -= dot(&row[band - long..band], &row[band - long..band]);
                    row[band] = v.max(1e-12).sqrt();
                }
            }
        }
        for s in 0..n {
            for t in s.saturating_sub(band)..s {
                let v = a[s * wide + t + band - s];
                let done = right[t];
                less(&mut right[s], v, &done);
            }
            right[s] = right[s].map(|v| v / a[s * wide + band]);
        }
        for s in (0..n).rev() {
            right[s] = right[s].map(|v| v / a[s * wide + band]);
            for t in s.saturating_sub(band)..s {
                let v = a[s * wide + t + band - s];
                let done = right[s];
                less(&mut right[t], v, &done);
            }
        }
        // no colour much beyond those round the gap
        let (mut low, mut high) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for i in (0..w * h).filter(|&i| rim[i]) {
            for c in 0..3 {
                low[c] = low[c].min(self.px[i][c] - 0.02);
                high[c] = high[c].max(self.px[i][c] + 0.02);
            }
        }
        let mut out: Vec<[f32; 4]> = kind.iter().map(|&k| [0.0, 0.0, 0.0, (k > 0) as u8 as f32]).collect();
        for (&i, v) in all.iter().zip(&right) {
            for c in 0..3 {
                let v = v[c] as f32;
                if v.is_finite() {
                    out[i][c] = v.max(low[c]).min(high[c]) - self.px[i][c];
                }
            }
        }
        Some(out)
    }
}

/// `a` less `much` times `b`.
fn less(a: &mut [f64; 3], much: f64, b: &[f64; 3]) {
    for (a, b) in a.iter_mut().zip(b) {
        *a -= much * b;
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (p, q) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut s = [0f64; 8];
    for (p, q) in p.0.iter().zip(q.0) {
        for k in 0..8 {
            s[k] += p[k] * q[k];
        }
    }
    s.iter().sum::<f64>() + p.1.iter().zip(q.1).map(|(a, b)| a * b).sum::<f64>()
}

#[allow(clippy::too_many_arguments)]
fn plain(px: &[[f32; 4]], gap: &[u8], rough: &[f32], look: &[u8], h: usize, w: usize, smooth: f32, tension: f64, much: f32) -> Vec<f32> {
    let mut out = vec![0f32; h * w * 3];
    let is = |i: usize| look[i] != 0 && rough[i] < smooth && px[i][3] > 0.999 && px[i].iter().all(|v| v.is_finite());
    let (mut x0, mut x1, mut y0, mut y1, mut many) = (w, 0, h, 0, 0usize);
    for i in (0..h * w).filter(|&i| gap[i] != 0) {
        (x0, x1, y0, y1) = (x0.min(i % w), x1.max(i % w), y0.min(i / w), y1.max(i / w));
        many += is(i) as usize;
    }
    if many < 30 || much == 0.0 {
        return out;
    }
    let mut steps = 0;
    while many >> (2 * steps) > PLATE {
        steps += 1;
    }
    let size = 1usize << steps;
    let far = (RIM + 2) * size;
    (x0, y0) = (x0.saturating_sub(far), y0.saturating_sub(far));
    // whole blocks of the small copy; past the border nothing is known
    let (bw, bh) = (((x1 + far + 1).min(w) - x0).next_multiple_of(size), ((y1 + far + 1).min(h) - y0).next_multiple_of(size));
    let mut p = Plain { w: bw, h: bh, px: vec![[0.0; 3]; bw * bh], ok: vec![false; bw * bh], gap: vec![false; bw * bh] };
    for y in 0..bh.min(h - y0) {
        for x in 0..bw.min(w - x0) {
            let (i, k) = ((y0 + y) * w + x0 + x, y * bw + x);
            p.px[k] = [px[i][0], px[i][1], px[i][2]];
            p.ok[k] = is(i);
            p.gap[k] = gap[i] != 0;
        }
    }
    for _ in 0..steps {
        p = p.half();
    }
    let Some(change) = p.change(tension) else { return out };
    // back at full size: between the four blocks round each pixel, by those that know
    for y in 0..bh.min(h - y0) {
        for x in 0..bw.min(w - x0) {
            let i = (y0 + y) * w + x0 + x;
            if gap[i] == 0 || !is(i) {
                continue;
            }
            let at = |v: usize, n: usize| {
                let v = ((v as f32 + 0.5) / size as f32 - 0.5).max(0.0);
                let a = (v as usize).min(n - 1);
                [(a, 1.0 - (v - a as f32)), ((a + 1).min(n - 1), v - a as f32)]
            };
            let (mut sum, mut n) = ([0f32; 3], 0f32);
            for (v, q) in at(y, p.h) {
                for (u, r) in at(x, p.w) {
                    let c = &change[v * p.w + u];
                    let s = q * r * c[3];
                    n += s;
                    (0..3).for_each(|k| sum[k] += s * c[k]);
                }
            }
            if n > 0.0 {
                (0..3).for_each(|k| out[i * 3 + k] = much * sum[k] / n);
            }
        }
    }
    out
}

fn evened(px: &[[f32; 4]], gap: &[u8], from: &[i64], hold: &[f32], look: &[u8], h: usize, w: usize) -> Vec<f32> {
    let mut out = vec![0f32; h * w * 3];
    let inside = || (0..h * w).filter(|&i| gap[i] != 0);
    let Some(first) = inside().next() else { return out };
    let (mut x0, mut x1, y0, mut y1) = (w, 0, first / w, 0);
    for i in inside() {
        (x0, x1, y1) = (x0.min(i % w), x1.max(i % w), i / w);
    }
    let (bw, bh) = (x1 + 1 - x0, y1 + 1 - y0);
    let mut grid = Grid::new(bw, bh);
    let mut rhs = [vec![0f64; bw * bh], vec![0f64; bw * bh], vec![0f64; bw * bh]];
    // the place at (dx, dy) from i, if it is in the picture
    let step = |i: usize, dx: i64, dy: i64| {
        let (x, y) = ((i % w) as i64 + dx, (i / w) as i64 + dy);
        (x >= 0 && y >= 0 && x < w as i64 && y < h as i64).then(|| y as usize * w + x as usize)
    };
    // how the picture changes from p to q, if both may be looked at and are as opaque as `clear`
    let change = |p: usize, q: Option<usize>, clear: f32| {
        let q = q?;
        let (a, b) = (&px[p], &px[q]);
        let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        (look[p] != 0 && look[q] != 0 && a[3] == clear && b[3] == clear && d.iter().all(|v| v.is_finite())).then_some(d)
    };
    for y in 0..bh {
        for x in 0..bw {
            let (i, k) = ((y + y0) * w + x + x0, y * bw + x);
            if gap[i] == 0 {
                continue;
            }
            // held a hair even in a smooth place, for pieces that touch nothing known
            grid.own[k] += 1e-9 + if hold[i].is_finite() { hold[i].max(0.0) as f64 } else { 0.0 };
            let clear = px[i][3];
            for (dx, dy) in [(1, 0), (0, 1), (-1, 0), (0, -1)] {
                let Some(q) = step(i, dx, dy) else { continue };
                let other = gap[q] != 0;
                if other && dx + dy < 0 {
                    continue; // done from the other one
                }
                let Some(now) = change(i, Some(q), clear) else { continue };
                let (s, t) = (from[i] as usize, from[q] as usize);
                let mine = change(s, step(s, dx, dy), clear);
                let its = if other { step(t, -dx, -dy).and_then(|p| change(p, Some(t), clear)) } else { None };
                let want = match (mine, its) {
                    (Some(a), Some(b)) => [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, (a[2] + b[2]) / 2.0],
                    (Some(a), None) | (None, Some(a)) => a,
                    _ => continue,
                };
                for c in 0..3 {
                    let off = (now[c] - want[c]) as f64;
                    rhs[c][k] += off;
                    if other {
                        rhs[c][k + if dx == 1 { 1 } else { bw }] -= off;
                    }
                }
                match (other, dx) {
                    (true, 1) => grid.right[k] = 1.0,
                    (true, _) => grid.down[k] = 1.0,
                    _ => grid.own[k] += 1.0,
                }
            }
        }
    }
    let grids = grid.coarser();
    let mut found = [Vec::new(), Vec::new(), Vec::new()];
    {
        let to = Shared::new(&mut found);
        par_for(3, |c| {
            // each its own colour
            let to = unsafe { to.part(c, c + 1) };
            to[0] = solved(&grids, &rhs[c]);
        });
    }
    for (c, found) in found.iter().enumerate() {
        for (k, &v) in found.iter().enumerate() {
            out[((k / bw + y0) * w + k % bw + x0) * 3 + c] = v as f32;
        }
    }
    out
}

/// A grid of numbers tied to their neighbours and to nothing: `own` how firmly each to nothing, `right` and `down` how
/// firmly to the next one. Where all are 0 there is no number.
struct Grid {
    w: usize,
    h: usize,
    own: Vec<f64>,
    right: Vec<f64>,
    down: Vec<f64>,
    all: Vec<f64>, // the sum of a number's ties
}

impl Grid {
    fn new(w: usize, h: usize) -> Self {
        Self { w, h, own: vec![0.0; w * h], right: vec![0.0; w * h], down: vec![0.0; w * h], all: Vec::new() }
    }

    /// This grid and ever coarser ones, 2 x 2 numbers of one being one number of the next.
    fn coarser(self) -> Vec<Self> {
        let mut grids = vec![self];
        loop {
            let g = grids.last_mut().unwrap();
            let (w, h) = (g.w, g.h);
            g.all = (0..w * h)
                .map(|k| {
                    let (left, up) = (if k % w > 0 { g.right[k - 1] } else { 0.0 }, if k >= w { g.down[k - w] } else { 0.0 });
                    g.own[k] + g.right[k] + g.down[k] + left + up
                })
                .collect();
            if w.max(h) <= 2 {
                return grids;
            }
            let mut less = Self::new(w.div_ceil(2), h.div_ceil(2));
            for k in 0..w * h {
                let (x, y) = (k % w, k / w);
                let to = y / 2 * less.w + x / 2;
                less.own[to] += g.own[k];
                // half: a step between two flat halves is steeper than the slope it stands for
                if x % 2 == 1 {
                    less.right[to] += g.right[k] / 2.0;
                }
                if y % 2 == 1 {
                    less.down[to] += g.down[k] / 2.0;
                }
            }
            grids.push(less);
        }
    }

    /// What the numbers `x` pull with, all ties together.
    fn pull(&self, x: &[f64], out: &mut [f64]) {
        let w = self.w;
        for k in 0..w * self.h {
            let mut v = self.all[k] * x[k];
            if k % w + 1 < w {
                v -= self.right[k] * x[k + 1];
            }
            if k % w > 0 {
                v -= self.right[k - 1] * x[k - 1];
            }
            if k + w < x.len() {
                v -= self.down[k] * x[k + w];
            }
            if k >= w {
                v -= self.down[k - w] * x[k - w];
            }
            out[k] = v;
        }
    }

    fn eased(&self, x: &mut [f64], rhs: &[f64], room: &mut [f64], much: f64) {
        self.pull(x, room);
        for k in 0..x.len() {
            if self.all[k] > 0.0 {
                x[k] += much * (rhs[k] - room[k]) / self.all[k];
            }
        }
    }
}

/// A rough answer, by way of the coarser grids.
fn roughly(grids: &[Grid], rhs: &[f64]) -> Vec<f64> {
    const MUCH: f64 = 0.8;
    let (g, rest) = grids.split_first().unwrap();
    let mut x: Vec<f64> = rhs.iter().zip(&g.all).map(|(r, a)| if *a > 0.0 { MUCH * r / a } else { 0.0 }).collect();
    let mut room = vec![0.0; x.len()];
    if rest.is_empty() {
        for _ in 0..20 {
            g.eased(&mut x, rhs, &mut room, MUCH);
        }
        return x;
    }
    g.eased(&mut x, rhs, &mut room, MUCH);
    g.pull(&x, &mut room);
    let mut less = vec![0.0; rest[0].w * rest[0].h];
    for k in 0..x.len() {
        less[k / g.w / 2 * rest[0].w + k % g.w / 2] += rhs[k] - room[k];
    }
    let less = roughly(rest, &less);
    for k in 0..x.len() {
        if g.all[k] > 0.0 {
            x[k] += less[k / g.w / 2 * rest[0].w + k % g.w / 2];
        }
    }
    g.eased(&mut x, rhs, &mut room, MUCH);
    g.eased(&mut x, rhs, &mut room, MUCH);
    x
}

/// The numbers whose ties pull with `rhs` (conjugate gradients, led by `roughly`).
fn solved(grids: &[Grid], rhs: &[f64]) -> Vec<f64> {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let mut x = vec![0.0; rhs.len()];
    let mut left = rhs.to_vec();
    let enough = dot(rhs, rhs) * 1e-10;
    if enough <= 0.0 {
        return x; // the pieces fit
    }
    let mut z = roughly(grids, &left);
    let mut way = z.clone();
    let mut was = dot(&left, &z);
    let mut pull = vec![0.0; rhs.len()];
    for _ in 0..60 {
        grids[0].pull(&way, &mut pull);
        let far = was / dot(&way, &pull);
        if !far.is_finite() {
            break;
        }
        for k in 0..x.len() {
            x[k] += far * way[k];
            left[k] -= far * pull[k];
        }
        if dot(&left, &left) <= enough {
            break;
        }
        z = roughly(grids, &left);
        let now = dot(&left, &z);
        let on = now / was;
        was = now;
        for (v, z) in way.iter_mut().zip(&z) {
            *v = z + on * *v;
        }
    }
    x
}
