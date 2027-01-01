//! Selections: masks (rows x columns float32, 0 to 1) from shapes and from colours, and what is done to them.
//!
//! Shapes are covered exactly where they cut a pixel (an accumulation of signed areas along each edge). The wand
//! walks spans of pixels with its own stack. Grow and shrink use the exact Euclidean distance (Felzenszwalb and
//! Huttenlocher's lower envelope of parabolas), so their time does not depend on the size asked for. The outline
//! follows the cracks between selected and unselected pixels. Quick select is a geodesic distance (Bai and Sapiro,
//! Criminisi et al.) and refine edge a colour-guided filter (He, Sun and Tang).
use crate::filters::{bad, box_blur, gaussian, geom, num, par_for, par_rows, Px, Shared, MOST_PIXELS};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyList;

const INF: f64 = 1e30;

fn mask_out(py: Python<'_>, v: Vec<f32>, h: usize, w: usize) -> PyResult<Py<PyAny>> {
    Ok(PyArray1::from_vec(py, v).reshape([h, w])?.into_any().unbind())
}

/// A mask argument: float32, rows x columns, C-contiguous. Values outside 0 to 1 (or not numbers) are clipped.
fn mask_in(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<(usize, usize, Vec<f32>)> {
    let a = obj
        .extract::<PyReadonlyArray2<f32>>()
        .map_err(|_| PyTypeError::new_err(format!("{what}: a float32 array (rows x columns)")))?;
    let sh = a.shape();
    if sh[0] == 0 || sh[1] == 0 || sh[0].saturating_mul(sh[1]) > MOST_PIXELS {
        return Err(bad(format!("{what}: at least one pixel, at most {} million", MOST_PIXELS >> 20)));
    }
    if !a.is_c_contiguous() {
        return Err(bad(format!("{what}: C-contiguous")));
    }
    let s = a.as_slice().map_err(|_| bad(format!("{what}: C-contiguous")))?;
    Ok((sh[0], sh[1], s.iter().map(|&v| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }).collect()))
}

fn canvas(width: i64, height: i64) -> PyResult<(usize, usize)> {
    if width < 1 || height < 1 || (width as i128 * height as i128) > MOST_PIXELS as i128 {
        return Err(bad(format!("width, height: at least 1, at most {} million pixels", MOST_PIXELS >> 20)));
    }
    Ok((width as usize, height as usize))
}

// ---------------------------------------------------------------------------------------------------------------
// Shapes

/// Adds one edge, in mask coordinates, to the accumulation (rows of w + 2).
fn edge_line(a: &mut [f32], w: usize, h: usize, p0: (f64, f64), p1: (f64, f64)) {
    if p0.1 == p1.1 {
        return;
    }
    let (dir, p0, p1) = if p0.1 < p1.1 { (1.0f64, p0, p1) } else { (-1.0, p1, p0) };
    if p1.1 <= 0.0 || p0.1 >= h as f64 {
        return;
    }
    // cut the edge where it crosses the left and right sides, and move what lies outside onto the side
    let mut ts = vec![0.0f64, 1.0];
    for xs in [0.0, w as f64] {
        if p1.0 != p0.0 {
            let t = (xs - p0.0) / (p1.0 - p0.0);
            if t > 0.0 && t < 1.0 {
                ts.push(t);
            }
        }
    }
    ts.sort_by(|a, b| a.total_cmp(b));
    for k in 0..ts.len() - 1 {
        let (ta, tb) = (ts[k], ts[k + 1]);
        let at = |t: f64| (p0.0 + (p1.0 - p0.0) * t, p0.1 + (p1.1 - p0.1) * t);
        let (mut qa, mut qb) = (at(ta), at(tb));
        let mid = (qa.0 + qb.0) / 2.0;
        if mid <= 0.0 {
            qa.0 = 0.0;
            qb.0 = 0.0;
        } else if mid >= w as f64 {
            qa.0 = w as f64;
            qb.0 = w as f64;
        } else {
            qa.0 = qa.0.clamp(0.0, w as f64);
            qb.0 = qb.0.clamp(0.0, w as f64);
        }
        piece(a, w, h, qa, qb, dir);
    }
}

/// One piece of an edge that is inside the columns 0 to w, going down (after the sign `dir`).
fn piece(a: &mut [f32], w: usize, h: usize, p0: (f64, f64), p1: (f64, f64), dir: f64) {
    if p1.1 <= p0.1 {
        return;
    }
    let stride = w + 2;
    let dxdy = (p1.0 - p0.0) / (p1.1 - p0.1);
    let mut x = p0.0;
    if p0.1 < 0.0 {
        x -= p0.1 * dxdy;
    }
    let ya = p0.1.max(0.0) as usize;
    let yb = (p1.1.ceil().min(h as f64)) as usize;
    for y in ya..yb {
        let line = y * stride;
        let dy = ((y + 1) as f64).min(p1.1) - (y as f64).max(p0.1);
        let xn = (x + dxdy * dy).clamp(0.0, w as f64);
        let d = dy * dir;
        let (x0, x1) = if x < xn { (x, xn) } else { (xn, x) };
        let (x0f, x1c) = (x0.floor(), x1.ceil());
        let (x0i, x1i) = (x0f as usize, x1c as usize);
        if x1i <= x0i + 1 {
            let xmf = 0.5 * (x + xn) - x0f;
            a[line + x0i] += (d - d * xmf) as f32;
            a[line + x0i + 1] += (d * xmf) as f32;
        } else {
            let s = 1.0 / (x1 - x0);
            let x0fr = x0 - x0f;
            let a0 = 0.5 * s * (1.0 - x0fr) * (1.0 - x0fr);
            let x1fr = x1 - x1c + 1.0;
            let am = 0.5 * s * x1fr * x1fr;
            a[line + x0i] += (d * a0) as f32;
            if x1i == x0i + 2 {
                a[line + x0i + 1] += (d * (1.0 - a0 - am)) as f32;
            } else {
                let a1 = s * (1.5 - x0fr);
                a[line + x0i + 1] += (d * (a1 - a0)) as f32;
                for xi in x0i + 2..x1i - 1 {
                    a[line + xi] += (d * s) as f32;
                }
                let a2 = a1 + (x1i - x0i - 3) as f64 * s;
                a[line + x1i - 1] += (d * (1.0 - a2 - am)) as f32;
            }
            a[line + x1i] += (d * am) as f32;
        }
        x = xn.clamp(0.0, w as f64);
    }
}

/// The coverage of polygons (lists of points, in mask coordinates) by the winding number (nonzero) or the parity
/// (even-odd) of the edges around each point.
fn fill(polys: &[Vec<(f64, f64)>], w: usize, h: usize, nonzero: bool) -> Vec<f32> {
    let stride = w + 2;
    let mut acc = vec![0f32; h * stride + 2];
    for poly in polys {
        let n = poly.len();
        for i in 0..n {
            edge_line(&mut acc, w, h, poly[i], poly[(i + 1) % n]);
        }
    }
    let mut out = vec![0f32; w * h];
    par_rows(&mut out, w, 0, |y0, rows| {
        for (i, row) in rows.chunks_mut(w).enumerate() {
            let mut s = 0f32;
            for (x, o) in row.iter_mut().enumerate() {
                s += acc[(y0 + i) * stride + x];
                let c = s.abs();
                *o = if nonzero {
                    c.min(1.0)
                } else {
                    let t = c % 2.0;
                    if t > 1.0 {
                        2.0 - t
                    } else {
                        t
                    }
                };
                if *o < 1e-6 {
                    *o = 0.0;
                } else if *o > 1.0 - 1e-6 {
                    *o = 1.0;
                }
            }
        }
    });
    out
}

/// A polygon (x, y, x, y, ...) as a mask of width x height pixels whose corner is (x0, y0): each pixel's coverage.
#[pyfunction]
#[pyo3(signature = (points, width, height, x0, y0, nonzero))]
pub fn select_polygon(
    py: Python<'_>,
    points: PyReadonlyArray1<f64>,
    width: i64,
    height: i64,
    x0: f64,
    y0: f64,
    nonzero: bool,
) -> PyResult<Py<PyAny>> {
    let (w, h) = canvas(width, height)?;
    let (x0, y0) = (num(x0, -1e9, 1e9, "x0")?, num(y0, -1e9, 1e9, "y0")?);
    let p = points.as_slice().map_err(|_| bad("points: C-contiguous"))?;
    if p.len() % 2 != 0 || p.len() > 4_000_000 {
        return Err(bad("points: x, y pairs, at most 2 million"));
    }
    if p.iter().any(|v| !v.is_finite() || v.abs() > 1e9) {
        return Err(bad("points: finite numbers within a billion"));
    }
    let poly: Vec<(f64, f64)> = p.as_chunks::<2>().0.iter().map(|c| (c[0] - x0, c[1] - y0)).collect();
    let out = py.detach(|| fill(&[poly], w, h, nonzero));
    mask_out(py, out, h, w)
}

/// The ellipse in the box x, y, ew, eh, as a polygon fine enough to be within a fiftieth of a pixel of it (and of the
/// same area).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn select_ellipse(
    py: Python<'_>,
    x: f64,
    y: f64,
    ew: f64,
    eh: f64,
    width: i64,
    height: i64,
    x0: f64,
    y0: f64,
) -> PyResult<Py<PyAny>> {
    let (w, h) = canvas(width, height)?;
    let (x, y) = (num(x, -1e9, 1e9, "x")?, num(y, -1e9, 1e9, "y")?);
    let (ew, eh) = (num(ew, 0.0, 1e9, "w")?, num(eh, 0.0, 1e9, "h")?);
    let (x0, y0) = (num(x0, -1e9, 1e9, "x0")?, num(y0, -1e9, 1e9, "y0")?);
    let (rx, ry) = (ew / 2.0, eh / 2.0);
    let n = ((15.7 * rx.max(ry).sqrt()).ceil() as usize).clamp(24, 400_000);
    // a polygon with its corners on a circle is smaller than the circle: stretch it to the same area
    let grow = (std::f64::consts::TAU / n as f64 / (std::f64::consts::TAU / n as f64).sin()).sqrt();
    let poly: Vec<(f64, f64)> = (0..n)
        .map(|i| {
            let t = std::f64::consts::TAU * i as f64 / n as f64;
            (x + rx + rx * grow * t.cos() - x0, y + ry + ry * grow * t.sin() - y0)
        })
        .collect();
    let out = py.detach(|| fill(&[poly], w, h, true));
    mask_out(py, out, h, w)
}

/// A rectangle with edges between pixels: the product of how much of each column and each row it covers.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn select_rectangle(
    py: Python<'_>,
    x: f64,
    y: f64,
    rw: f64,
    rh: f64,
    width: i64,
    height: i64,
    x0: f64,
    y0: f64,
) -> PyResult<Py<PyAny>> {
    let (w, h) = canvas(width, height)?;
    let (x, y) = (num(x, -1e9, 1e9, "x")?, num(y, -1e9, 1e9, "y")?);
    let (rw, rh) = (num(rw, 0.0, 1e9, "w")?, num(rh, 0.0, 1e9, "h")?);
    let (x0, y0) = (num(x0, -1e9, 1e9, "x0")?, num(y0, -1e9, 1e9, "y0")?);
    let cover = |n: usize, a: f64, b: f64, o: f64| -> Vec<f32> {
        (0..n).map(|i| ((b.min(o + i as f64 + 1.0) - a.max(o + i as f64)).clamp(0.0, 1.0)) as f32).collect()
    };
    let (cx, cy) = (cover(w, x, x + rw, x0), cover(h, y, y + rh, y0));
    let mut out = vec![0f32; w * h];
    par_rows(&mut out, w, 0, |y0, rows| {
        for (i, row) in rows.chunks_mut(w).enumerate() {
            for (o, &c) in row.iter_mut().zip(&cx) {
                *o = c * cy[y0 + i];
            }
        }
    });
    mask_out(py, out, h, w)
}

// ---------------------------------------------------------------------------------------------------------------
// Pixels as floats without making a copy

/// The part of picture reading that is the same for every sample type.
macro_rules! with_pixels {
    ($obj:expr, $what:expr, |$h:ident, $w:ident, $s:ident| $body:expr) => {{
        if let Ok(a) = $obj.extract::<PyReadonlyArray3<u8>>() {
            let ($h, $w, $s) = geom(&a, $what)?;
            $body
        } else if let Ok(a) = $obj.extract::<PyReadonlyArray3<u16>>() {
            let ($h, $w, $s) = geom(&a, $what)?;
            $body
        } else if let Ok(a) = $obj.extract::<PyReadonlyArray3<f32>>() {
            let ($h, $w, $s) = geom(&a, $what)?;
            $body
        } else {
            Err(PyTypeError::new_err(format!("{}: a uint8, uint16 or float32 array (rows x columns x 4)", $what)))
        }
    }};
}

/// How far the picture's pixel i is from the colour c (red, green, blue, alpha, 0 to 1): the biggest difference in a
/// colour, counted as much as the more opaque of the two pixels is, or in the alpha.
#[inline(always)]
fn distance<T: Px>(s: &[T], i: usize, c: &[f32; 4]) -> f32 {
    let p = &s[i * 4..i * 4 + 4];
    let (a, ca) = (p[3].up(), c[3]);
    let amax = a.max(ca);
    let mut d = (a - ca).abs();
    for k in 0..3 {
        d = d.max((p[k].up() - c[k]).abs() * amax);
    }
    d
}

struct Bits(Vec<u64>);
impl Bits {
    fn new(n: usize) -> Bits {
        Bits(vec![0; n.div_ceil(64)])
    }
    #[inline(always)]
    fn get(&self, i: usize) -> bool {
        self.0[i >> 6] >> (i & 63) & 1 != 0
    }
    #[inline(always)]
    fn set(&mut self, i: usize) {
        self.0[i >> 6] |= 1 << (i & 63);
    }
}

/// The wand: the pixels within `tol` (0 to 1) of the seed's colour that join it (4-connected) or, not contiguous, all.
fn flood_t<T: Px>(s: &[T], w: usize, h: usize, sx: usize, sy: usize, tol: f32, contiguous: bool) -> Vec<f32> {
    let seed = {
        let p = &s[(sy * w + sx) * 4..(sy * w + sx) * 4 + 4];
        [p[0].up(), p[1].up(), p[2].up(), p[3].up()]
    };
    let mut out = vec![0f32; w * h];
    if !contiguous {
        par_rows(&mut out, w, 0, |y0, rows| {
            for (i, o) in rows.iter_mut().enumerate() {
                *o = if distance(s, y0 * w + i, &seed) <= tol { 1.0 } else { 0.0 };
            }
        });
        return out;
    }
    let mut seen = Bits::new(w * h);
    let hit = |seen: &Bits, x: usize, y: usize| !seen.get(y * w + x) && distance(s, y * w + x, &seed) <= tol;
    // runs of pixels still to be spread from: first, last, row
    let mut stack: Vec<(u32, u32, u32)> = vec![(sx as u32, sx as u32, sy as u32)];
    while let Some((xs, xe, y)) = stack.pop() {
        let (xs, xe, y) = (xs as usize, xe as usize, y as usize);
        if seen.get(y * w + xs) {
            continue; // a run is taken whole, so one pixel of it taken means all
        }
        let mut l = xs;
        while l > 0 && hit(&seen, l - 1, y) {
            l -= 1;
        }
        let mut r = xe;
        while r + 1 < w && hit(&seen, r + 1, y) {
            r += 1;
        }
        for xx in l..=r {
            seen.set(y * w + xx);
            out[y * w + xx] = 1.0;
        }
        for ny in [y.wrapping_sub(1), y + 1] {
            if ny >= h {
                continue;
            }
            let mut xx = l;
            while xx <= r {
                if hit(&seen, xx, ny) {
                    let a = xx;
                    while xx < r && hit(&seen, xx + 1, ny) {
                        xx += 1;
                    }
                    stack.push((a as u32, xx as u32, ny as u32));
                }
                xx += 1;
            }
        }
    }
    out
}

/// A little softening of a mask's stair-steps: a blur of 1 2 1 over 4 along the rows and the columns.
fn soften(m: Vec<f32>, w: usize, h: usize) -> Vec<f32> {
    let mut t = vec![0f32; m.len()];
    par_rows(&mut t, w, 0, |y0, rows| {
        for (i, row) in rows.chunks_mut(w).enumerate() {
            let s = &m[(y0 + i) * w..(y0 + i + 1) * w];
            for (x, o) in row.iter_mut().enumerate() {
                *o = 0.25 * s[x.saturating_sub(1)] + 0.5 * s[x] + 0.25 * s[(x + 1).min(w - 1)];
            }
        }
    });
    let mut out = vec![0f32; m.len()];
    par_rows(&mut out, w, 0, |y0, rows| {
        for (i, row) in rows.chunks_mut(w).enumerate() {
            let y = y0 + i;
            let (up, mid, dn) = (y.saturating_sub(1) * w, y * w, (y + 1).min(h - 1) * w);
            for (x, o) in row.iter_mut().enumerate() {
                *o = 0.25 * t[up + x] + 0.5 * t[mid + x] + 0.25 * t[dn + x];
            }
        }
    });
    out
}

/// The magic wand.
#[pyfunction]
pub fn select_flood(
    py: Python<'_>,
    pixels: &Bound<'_, PyAny>,
    x: i64,
    y: i64,
    tolerance: f64,
    contiguous: bool,
    antialias: bool,
) -> PyResult<Py<PyAny>> {
    let tol = (num(tolerance, 0.0, 255.0, "tolerance")? / 255.0) as f32;
    let (out, h, w) = with_pixels!(pixels, "pixels", |h, w, s| {
        if x < 0 || y < 0 || x as usize >= w || y as usize >= h {
            return Err(bad("x, y: inside the picture"));
        }
        let out = py.detach(|| {
            let m = flood_t(s, w, h, x as usize, y as usize, tol, contiguous);
            if antialias {
                soften(m, w, h)
            } else {
                m
            }
        });
        Ok((out, h, w))
    })?;
    mask_out(py, out, h, w)
}

/// How much each pixel is one of the colours: 1 within half a level, then falling off to 0 at `fuzziness` levels (of
/// 255) away (the nearest colour counts); with no fuzziness, 1 or 0.
#[pyfunction]
pub fn select_colour_range(
    py: Python<'_>,
    pixels: &Bound<'_, PyAny>,
    colours: Vec<Vec<f64>>,
    fuzziness: f64,
) -> PyResult<Py<PyAny>> {
    let fz = num(fuzziness, 0.0, 255.0, "fuzziness")? as f32;
    if colours.is_empty() || colours.len() > 64 {
        return Err(bad("colours: 1 to 64 colours"));
    }
    let mut cs = vec![];
    for c in &colours {
        if !(c.len() == 3 || c.len() == 4) || c.iter().any(|v| !v.is_finite() || !(0.0..=255.0).contains(v)) {
            return Err(bad("colours: red, green, blue (and alpha) from 0 to 255"));
        }
        cs.push([c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, c.get(3).map_or(1.0, |&a| a as f32 / 255.0)]);
    }
    let (out, h, w) = with_pixels!(pixels, "pixels", |h, w, s| {
        let out = py.detach(|| {
            let mut out = vec![0f32; w * h];
            par_rows(&mut out, w, 0, |y0, rows| {
                for (i, o) in rows.iter_mut().enumerate() {
                    let d = cs.iter().map(|c| distance(s, y0 * w + i, c)).fold(f32::MAX, f32::min) * 255.0;
                    *o = if d <= 0.5 {
                        1.0
                    } else if fz <= 0.0 {
                        0.0
                    } else {
                        (1.0 - d / fz).clamp(0.0, 1.0)
                    };
                }
            });
            out
        });
        Ok((out, h, w))
    })?;
    mask_out(py, out, h, w)
}

// ---------------------------------------------------------------------------------------------------------------
// Distances

/// One line of the transform: d[q] = min over p of (q - p)^2 + f[p] (f of INF is left out).
fn parabolas(f: &[f64], d: &mut [f64], v: &mut Vec<usize>, z: &mut Vec<f64>) {
    v.clear();
    z.clear();
    for (q, &fq) in f.iter().enumerate() {
        if fq >= INF {
            continue;
        }
        let cut = |p: usize| ((fq + (q * q) as f64) - (f[p] + (p * p) as f64)) / (2.0 * q as f64 - 2.0 * p as f64);
        while let Some(&p) = v.last() {
            let s = cut(p);
            if s <= z[v.len() - 1] {
                v.pop();
                z.pop();
            } else {
                break;
            }
        }
        let s = match v.last() {
            Some(&p) => cut(p),
            None => -INF,
        };
        v.push(q);
        z.push(s);
    }
    if v.is_empty() {
        d.fill(INF);
        return;
    }
    let mut k = 0;
    for (q, o) in d.iter_mut().enumerate() {
        while k + 1 < v.len() && z[k + 1] < q as f64 {
            k += 1;
        }
        let p = v[k];
        *o = ((q as f64 - p as f64).powi(2)) + f[p];
    }
}

/// The squared distance from each pixel to the nearest of the pixels where `set` is 1 (1e30 where there is none).
pub(crate) fn edt2(set: &[bool], w: usize, h: usize) -> Vec<f32> {
    let mut g = vec![0f32; w * h];
    // along each row
    par_rows(&mut g, w, 0, |y0, rows| {
        for (i, row) in rows.chunks_mut(w).enumerate() {
            let s = &set[(y0 + i) * w..(y0 + i + 1) * w];
            let mut last = f32::MAX;
            for x in 0..w {
                if s[x] {
                    last = 0.0;
                } else if last < f32::MAX {
                    last += 1.0;
                }
                row[x] = last;
            }
            let mut last = f32::MAX;
            for x in (0..w).rev() {
                if s[x] {
                    last = 0.0;
                } else if last < f32::MAX {
                    last += 1.0;
                }
                row[x] = row[x].min(last);
            }
            for v in row.iter_mut() {
                *v = if *v < f32::MAX { *v * *v } else { INF as f32 };
            }
        }
    });
    // then down each column, a few columns at a time
    let sh = Shared::new(&mut g);
    let group = 8usize;
    par_for(w.div_ceil(group), |gi| {
        let (xa, xb) = (gi * group, ((gi + 1) * group).min(w));
        let (mut f, mut d) = (vec![0f64; h], vec![0f64; h]);
        let (mut v, mut z) = (Vec::with_capacity(h), Vec::with_capacity(h + 1));
        for x in xa..xb {
            for (y, fy) in f.iter_mut().enumerate() {
                let t = unsafe { sh.part(y * w + x, y * w + x + 1)[0] };
                *fy = if t >= INF as f32 { INF } else { t as f64 };
            }
            parabolas(&f, &mut d, &mut v, &mut z);
            for (y, &dy) in d.iter().enumerate() {
                unsafe { sh.part(y * w + x, y * w + x + 1)[0] = if dy >= INF { INF as f32 } else { dy as f32 } };
            }
        }
    });
    g
}

fn dist(set: &[bool], w: usize, h: usize) -> Vec<f32> {
    let mut d = edt2(set, w, h);
    par_rows(&mut d, w, 0, |_, rows| rows.iter_mut().for_each(|v| *v = v.sqrt()));
    d
}

/// The selection grown by `px` pixels all round (a disc): each pixel not in it takes how far inside the grown edge it
/// is, over one pixel; what was there stays.
fn grown(m: &[f32], w: usize, h: usize, px: f32) -> Vec<f32> {
    let set: Vec<bool> = m.iter().map(|&v| v >= 0.5).collect();
    let d = dist(&set, w, h);
    m.iter().zip(&d).map(|(&v, &d)| v.max((px - d + 1.0).clamp(0.0, 1.0))).collect()
}

fn shrunk(m: &[f32], w: usize, h: usize, px: f32) -> Vec<f32> {
    let set: Vec<bool> = m.iter().map(|&v| v < 0.5).collect();
    let d = dist(&set, w, h);
    m.iter().zip(&d).map(|(&v, &d)| v.min((d - px).clamp(0.0, 1.0))).collect()
}

/// Grow by px pixels (a round shape: the true distance, so the time does not depend on px).
#[pyfunction]
pub fn select_grow(py: Python<'_>, mask: &Bound<'_, PyAny>, px: f64) -> PyResult<Py<PyAny>> {
    let px = num(px, 0.0, 1e6, "px")? as f32;
    let (h, w, m) = mask_in(mask, "mask")?;
    let out = py.detach(|| if px == 0.0 { m } else { grown(&m, w, h, px) });
    mask_out(py, out, h, w)
}

#[pyfunction]
pub fn select_shrink(py: Python<'_>, mask: &Bound<'_, PyAny>, px: f64) -> PyResult<Py<PyAny>> {
    let px = num(px, 0.0, 1e6, "px")? as f32;
    let (h, w, m) = mask_in(mask, "mask")?;
    let out = py.detach(|| if px == 0.0 { m } else { shrunk(&m, w, h, px) });
    mask_out(py, out, h, w)
}

/// The band px wide round the edge (half of it each side): grown by px/2 minus shrunk by px/2.
#[pyfunction]
pub fn select_border(py: Python<'_>, mask: &Bound<'_, PyAny>, px: f64) -> PyResult<Py<PyAny>> {
    let half = (num(px, 0.0, 1e6, "px")? / 2.0) as f32;
    let (h, w, m) = mask_in(mask, "mask")?;
    let out = py.detach(|| {
        let (g, s) = (grown(&m, w, h, half), shrunk(&m, w, h, half));
        g.iter().zip(&s).map(|(&a, &b)| (a - b).clamp(0.0, 1.0)).collect()
    });
    mask_out(py, out, h, w)
}

/// Soft edges: a Gaussian blur of sigma radius/2 (the border repeated).
#[pyfunction]
pub fn select_feather(py: Python<'_>, mask: &Bound<'_, PyAny>, radius: f64) -> PyResult<Py<PyAny>> {
    let radius = num(radius, 0.0, 2000.0, "radius")?;
    let (h, w, m) = mask_in(mask, "mask")?;
    let out = py.detach(|| if radius < 0.05 { m } else { gaussian(m, w, h, 1, radius / 2.0) });
    mask_out(py, out, h, w)
}

/// Rounded corners and no stray specks: a Gaussian blur of sigma px/2, then pushed back to a sharp edge (a slope of
/// 2.5 sigma at one half, so a straight edge is about a pixel wide again).
#[pyfunction]
pub fn select_smooth(py: Python<'_>, mask: &Bound<'_, PyAny>, px: f64) -> PyResult<Py<PyAny>> {
    let px = num(px, 0.0, 2000.0, "px")?;
    let (h, w, m) = mask_in(mask, "mask")?;
    let out = py.detach(|| {
        if px < 0.05 {
            return m;
        }
        let sigma = px / 2.0;
        let k = (sigma * 2.5).max(1.0) as f32;
        let mut b = gaussian(m, w, h, 1, sigma);
        b.iter_mut().for_each(|v| *v = ((*v - 0.5) * k + 0.5).clamp(0.0, 1.0));
        b
    });
    mask_out(py, out, h, w)
}

// ---------------------------------------------------------------------------------------------------------------
// Outline

/// The edges of the selected area (mask at least `level`) as closed lines of corners between pixels (x, y), the
/// selected pixels on the left of the way along (so the outer lines of an area have a negative shoelace sum, as y goes
/// down the picture, and holes a positive one). Only the corners where the line turns are kept. Selected pixels that
/// touch only at a corner are separate areas.
fn trace(m: &[f32], w: usize, h: usize, level: f32) -> Vec<Vec<(i32, i32)>> {
    let ins =
        |x: i64, y: i64| x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h && m[y as usize * w + x as usize] >= level;
    // each edge is walked once: horizontal ones between (x, y - 1) and (x, y), vertical between (x - 1, y) and (x, y)
    let mut hv = Bits::new(w * (h + 1));
    let mut vv = Bits::new((w + 1) * h);
    let mut lines = vec![];
    let max_steps = 2 * w * h + w + h + 2;
    let run = |sx: i64, sy: i64, sd: u8, hv: &mut Bits, vv: &mut Bits| {
        let (mut x, mut y, mut d) = (sx, sy, sd);
        let mut pts: Vec<(i32, i32)> = vec![];
        for _ in 0..max_steps {
            match d {
                0 => hv.set(y as usize * w + x as usize),
                2 => hv.set(y as usize * w + x as usize - 1),
                1 => vv.set(y as usize * (w + 1) + x as usize),
                _ => vv.set((y as usize - 1) * (w + 1) + x as usize),
            }
            let (nx, ny) = match d {
                0 => (x + 1, y),
                1 => (x, y + 1),
                2 => (x - 1, y),
                _ => (x, y - 1),
            };
            let (al, ar) = match d {
                0 => ((nx, ny - 1), (nx, ny)),
                1 => ((nx, ny), (nx - 1, ny)),
                2 => ((nx - 1, ny), (nx - 1, ny - 1)),
                _ => ((nx - 1, ny - 1), (nx, ny - 1)),
            };
            let nd = if !ins(al.0, al.1) {
                (d + 3) % 4
            } else if ins(ar.0, ar.1) {
                (d + 1) % 4
            } else {
                d
            };
            if nd != d {
                pts.push((nx as i32, ny as i32));
            }
            (x, y, d) = (nx, ny, nd);
            if (x, y, d) == (sx, sy, sd) {
                break;
            }
        }
        pts
    };
    for y in 0..=h as i64 {
        for x in 0..w as i64 {
            let (a, b) = (ins(x, y - 1), ins(x, y));
            if a != b && !hv.get(y as usize * w + x as usize) {
                let pts = if a { run(x, y, 0, &mut hv, &mut vv) } else { run(x + 1, y, 2, &mut hv, &mut vv) };
                lines.push(pts);
            }
        }
        if (y as usize) < h {
            for x in 0..=w as i64 {
                let (l, r) = (ins(x - 1, y), ins(x, y));
                if l != r && !vv.get(y as usize * (w + 1) + x as usize) {
                    let pts = if r { run(x, y, 1, &mut hv, &mut vv) } else { run(x, y + 1, 3, &mut hv, &mut vv) };
                    lines.push(pts);
                }
            }
        }
    }
    lines
}

/// The outline of the selected area for marching ants: a list of (n, 2) arrays of corners (x, y), int32 or float32.
#[pyfunction]
pub fn select_outline<'py>(
    py: Python<'py>,
    mask: &Bound<'py, PyAny>,
    level: f64,
    as_float: bool,
) -> PyResult<Bound<'py, PyList>> {
    let level = num(level, 0.0, 1.0, "level")? as f32;
    if level <= 0.0 {
        return Err(bad("level: above 0 and up to 1"));
    }
    let (h, w, m) = mask_in(mask, "mask")?;
    let lines = py.detach(|| trace(&m, w, h, level));
    let list = PyList::empty(py);
    for l in lines {
        let n = l.len();
        if as_float {
            let v: Vec<f32> = l.iter().flat_map(|&(x, y)| [x as f32, y as f32]).collect();
            list.append(PyArray1::from_vec(py, v).reshape([n, 2])?)?;
        } else {
            let v: Vec<i32> = l.iter().flat_map(|&(x, y)| [x, y]).collect();
            list.append(PyArray1::from_vec(py, v).reshape([n, 2])?)?;
        }
    }
    Ok(list)
}

// ---------------------------------------------------------------------------------------------------------------
// Quick select

/// Colours as 8-bit red, green, blue (the picture over mid grey where it is clear).
fn rgb8<T: Px>(s: &[T], w: usize, h: usize) -> Vec<[u8; 3]> {
    let mut out = vec![[0u8; 3]; w * h];
    par_rows(&mut out, w, 0, |y0, rows| {
        for (i, o) in rows.iter_mut().enumerate() {
            let p = &s[(y0 * w + i) * 4..(y0 * w + i) * 4 + 4];
            let a = p[3].up().clamp(0.0, 1.0);
            for k in 0..3 {
                o[k] = ((p[k].up().clamp(0.0, 1.0) * a + 0.5 * (1.0 - a)) * 255.0 + 0.5) as u8;
            }
        }
    });
    out
}

/// A geodesic distance from the pixels where `seed` is true: the cheapest way to each pixel, a step costing its length
/// times `base`, plus the change in `like` plus `edge` times the change in colour. Raster sweeps (forward and back,
/// twice) give it to within a few percent of the exact one.
fn geodesic(seed: &[bool], like: &[f32], rgb: &[[u8; 3]], w: usize, h: usize, edge: f32) -> Vec<f32> {
    let big = 1e9f32;
    let mut d: Vec<f32> = seed.iter().map(|&s| if s { 0.0 } else { big }).collect();
    let cost = |a: usize, b: usize, len: f32| -> f32 {
        let (p, q) = (rgb[a], rgb[b]);
        let dc = (0..3).map(|k| (p[k] as f32 - q[k] as f32).abs()).fold(0.0, f32::max) * (1.0 / 255.0);
        // colour changes below the size of ordinary noise cost nothing
        len * 0.002 + (like[a] - like[b]).abs() + edge * (dc - 0.08).max(0.0)
    };
    let root2 = std::f32::consts::SQRT_2;
    for _ in 0..2 {
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let mut v = d[i];
                if x > 0 {
                    v = v.min(d[i - 1] + cost(i, i - 1, 1.0));
                }
                if y > 0 {
                    v = v.min(d[i - w] + cost(i, i - w, 1.0));
                    if x > 0 {
                        v = v.min(d[i - w - 1] + cost(i, i - w - 1, root2));
                    }
                    if x + 1 < w {
                        v = v.min(d[i - w + 1] + cost(i, i - w + 1, root2));
                    }
                }
                d[i] = v;
            }
        }
        for y in (0..h).rev() {
            for x in (0..w).rev() {
                let i = y * w + x;
                let mut v = d[i];
                if x + 1 < w {
                    v = v.min(d[i + 1] + cost(i, i + 1, 1.0));
                }
                if y + 1 < h {
                    v = v.min(d[i + w] + cost(i, i + w, 1.0));
                    if x + 1 < w {
                        v = v.min(d[i + w + 1] + cost(i, i + w + 1, root2));
                    }
                    if x > 0 {
                        v = v.min(d[i + w - 1] + cost(i, i + w - 1, root2));
                    }
                }
                d[i] = v;
            }
        }
    }
    d
}

/// How like the colours of the pixels in `inside` each pixel is (1 for the most common colour): a histogram of 32
/// levels a channel, smoothed three times with a 3 x 3 x 3 box, as a share of 3 % of its highest value (so a rare colour of the
/// seeds counts as much as a common one), square-rooted.
fn likeness(rgb: &[[u8; 3]], inside: &[bool]) -> Vec<f32> {
    let bin = |c: [u8; 3]| ((c[0] as usize >> 3) << 10) | ((c[1] as usize >> 3) << 5) | (c[2] as usize >> 3);
    let mut hist = vec![0f32; 32768];
    for (c, &s) in rgb.iter().zip(inside) {
        if s {
            hist[bin(*c)] += 1.0;
        }
    }
    for _ in 0..3 {
        for axis in 0..3 {
            let step = [1024usize, 32, 1][axis];
            let mut out = vec![0f32; 32768];
            for (i, o) in out.iter_mut().enumerate() {
                let pos = (i / step) % 32;
                let mut s = hist[i];
                if pos > 0 {
                    s += hist[i - step];
                }
                if pos < 31 {
                    s += hist[i + step];
                }
                *o = s;
            }
            hist = out;
        }
    }
    let top = hist.iter().cloned().fold(0.0, f32::max).max(1e-9);
    let table: Vec<f32> = hist.iter().map(|&v| (v / (0.03 * top)).min(1.0).sqrt()).collect();
    rgb.iter().map(|&c| table[bin(c)]).collect()
}

fn quick_t<T: Px>(s: &[T], w: usize, h: usize, seeds: &[f32], cur: &[f32], subtract: bool, edge: f32) -> Vec<f32> {
    let rgb = rgb8(s, w, h);
    if !seeds.iter().any(|&v| v >= 0.5) {
        return cur.to_vec();
    }
    let fg: Vec<bool> = (0..w * h).map(|i| seeds[i] >= 0.5 || (!subtract && cur[i] >= 0.5)).collect();
    if !fg.iter().any(|&b| b) {
        return cur.to_vec();
    }
    // averaged over 5 x 5 so that a speck of noise in a flat area is not taken for another colour
    let like = box_blur(&likeness(&rgb, &fg), w, h, 1, 2.0);
    // pixels of a colour nothing like the seeds' are background; with none of those, the ones far from the seeds are
    let mut bg: Vec<bool> = like.iter().zip(&fg).map(|(&l, &f)| l < 0.08 && !f).collect();
    if !bg.iter().any(|&b| b) {
        let d = edt2(&fg, w, h);
        let (mut near, mut n) = (0f32, 0usize);
        for (&f, &dd) in fg.iter().zip(&d) {
            if f {
                n += 1;
            } else {
                near = near.max(dd);
            }
        }
        let r2 = (n as f32).max(256.0);
        bg = d.iter().zip(&fg).map(|(&dd, &f)| !f && dd >= r2.min(near)).collect();
    }
    let (df, db) = std::thread::scope(|sc| {
        let a = sc.spawn(|| geodesic(&fg, &like, &rgb, w, h, edge));
        let db = geodesic(&bg, &like, &rgb, w, h, edge);
        (a.join().unwrap_or_default(), db)
    });
    let mut out = vec![0f32; w * h];
    par_rows(&mut out, w, 0, |y0, rows| {
        for (i, o) in rows.iter_mut().enumerate() {
            let t = y0 * w + i;
            let m = if fg[t] { 1.0 } else { ((db[t] / (db[t] + df[t] + 1e-9) - 0.5) * 8.0 + 0.5).clamp(0.0, 1.0) };
            *o = if subtract { cur[t] * (1.0 - m) } else { cur[t].max(m) };
        }
    });
    out
}

/// Grows the selection from brush seeds. Seeds (and, adding, what is selected already) are the foreground; their
/// colours make a smoothed colour histogram, and pixels of colours not in it are background. Each pixel goes to the
/// nearer of the two by a geodesic distance in which a step costs the change in how well the colour fits the
/// foreground plus `edge` times the change in colour, so the growth stops at edges.
#[pyfunction]
pub fn select_quick(
    py: Python<'_>,
    pixels: &Bound<'_, PyAny>,
    seeds: &Bound<'_, PyAny>,
    current: &Bound<'_, PyAny>,
    subtract: bool,
    edge: f64,
) -> PyResult<Py<PyAny>> {
    let edge = num(edge, 0.0, 100.0, "edge")? as f32;
    let (sh, sw, sd) = mask_in(seeds, "seeds")?;
    let (ch, cw, cd) = mask_in(current, "current")?;
    let (out, h, w) = with_pixels!(pixels, "pixels", |h, w, s| {
        if (sh, sw) != (h, w) || (ch, cw) != (h, w) {
            return Err(bad("seeds and current: the same rows and columns as the pixels"));
        }
        let out = py.detach(|| quick_t(s, w, h, &sd, &cd, subtract, edge));
        Ok((out, h, w))
    })?;
    mask_out(py, out, h, w)
}

// ---------------------------------------------------------------------------------------------------------------
// Refine edge

/// The guided filter with a colour guide (He, Sun and Tang): in each box the mask is fitted by a linear function of
/// the picture's red, green and blue, q = a . I + b with a = (cov(I) + eps) ^ -1 cov(I, p); the answer averages the
/// fits of the boxes that hold the pixel. Within `radius` of the mask's edge it takes the answer, elsewhere the mask.
fn refine_t<T: Px>(s: &[T], w: usize, h: usize, m: &[f32], radius: f64, eps: f32) -> Vec<f32> {
    let n = w * h;
    let mut ic: Vec<Vec<f32>> = (0..3).map(|_| vec![0f32; n]).collect();
    for (t, p) in s.as_chunks::<4>().0.iter().enumerate() {
        let a = p[3].up().clamp(0.0, 1.0);
        for k in 0..3 {
            ic[k][t] = p[k].up().clamp(0.0, 1.0) * a + 0.5 * (1.0 - a);
        }
    }
    let bx = |v: &[f32]| box_blur(v, w, h, 1, radius);
    let prod = |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(x, y)| x * y).collect() };
    let mi: Vec<Vec<f32>> = ic.iter().map(|c| bx(c)).collect();
    let mp = bx(m);
    let cov: Vec<Vec<f32>> = (0..3)
        .map(|k| {
            let c = bx(&prod(&ic[k], m));
            c.iter().zip(mi[k].iter().zip(&mp)).map(|(&c, (&i, &p))| c - i * p).collect()
        })
        .collect();
    let mut var: Vec<Vec<f32>> = vec![];
    for (j, k) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)] {
        let c = bx(&prod(&ic[j], &ic[k]));
        var.push(c.iter().zip(mi[j].iter().zip(&mi[k])).map(|(&c, (&a, &b))| c - a * b).collect());
    }
    let mut a: Vec<Vec<f32>> = (0..3).map(|_| vec![0f32; n]).collect();
    let mut b = vec![0f32; n];
    for t in 0..n {
        let (rr, rg, rb, gg, gb, bb) = (var[0][t] + eps, var[1][t], var[2][t], var[3][t] + eps, var[4][t], var[5][t] + eps);
        let c = [cov[0][t], cov[1][t], cov[2][t]];
        // the inverse of the symmetric 3 x 3 matrix by its cofactors
        let (c00, c01, c02) = (gg * bb - gb * gb, gb * rb - rg * bb, rg * gb - gg * rb);
        let det = rr * c00 + rg * c01 + rb * c02;
        let k = if det.abs() > 1e-20 { 1.0 / det } else { 0.0 };
        let (c11, c12, c22) = (rr * bb - rb * rb, rg * rb - rr * gb, rr * gg - rg * rg);
        let at = [
            (c00 * c[0] + c01 * c[1] + c02 * c[2]) * k,
            (c01 * c[0] + c11 * c[1] + c12 * c[2]) * k,
            (c02 * c[0] + c12 * c[1] + c22 * c[2]) * k,
        ];
        for j in 0..3 {
            a[j][t] = at[j];
        }
        b[t] = mp[t] - at[0] * mi[0][t] - at[1] * mi[1][t] - at[2] * mi[2][t];
    }
    drop((var, cov));
    let ma: Vec<Vec<f32>> = a.iter().map(|v| bx(v)).collect();
    let mb = bx(&b);
    let sel: Vec<bool> = m.iter().map(|&v| v >= 0.5).collect();
    let (din, dout) = (dist(&sel.iter().map(|&v| !v).collect::<Vec<_>>(), w, h), dist(&sel, w, h));
    let mut out = vec![0f32; n];
    par_rows(&mut out, w, 0, |y0, rows| {
        for (i, o) in rows.iter_mut().enumerate() {
            let t = y0 * w + i;
            let near = if sel[t] { din[t] } else { dout[t] };
            *o = if (near as f64) <= radius + 1.0 {
                (ma[0][t] * ic[0][t] + ma[1][t] * ic[1][t] + ma[2][t] * ic[2][t] + mb[t]).clamp(0.0, 1.0)
            } else {
                m[t]
            };
        }
    });
    out
}

/// Soft edges for hair and fur: the selection fitted to the picture's own colours near its edge.
#[pyfunction]
pub fn select_refine(
    py: Python<'_>,
    pixels: &Bound<'_, PyAny>,
    mask: &Bound<'_, PyAny>,
    radius: f64,
    eps: f64,
) -> PyResult<Py<PyAny>> {
    let radius = num(radius, 1.0, 500.0, "radius")?;
    let eps = num(eps, 1e-6, 1.0, "eps")? as f32;
    let (mh, mw, m) = mask_in(mask, "mask")?;
    let (out, h, w) = with_pixels!(pixels, "pixels", |h, w, s| {
        if (mh, mw) != (h, w) {
            return Err(bad("mask: the same rows and columns as the pixels"));
        }
        let out = py.detach(|| refine_t(s, w, h, &m, radius, eps));
        Ok((out, h, w))
    })?;
    mask_out(py, out, h, w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_triangle_has_its_exact_area() {
        let tri = vec![(2.3, 1.7), (17.4, 4.1), (6.8, 15.2)];
        let m = fill(&[tri], 20, 18, true);
        let area = 0.5 * ((17.4 - 2.3) * (15.2 - 1.7) - (6.8 - 2.3) * (4.1 - 1.7));
        let sum: f32 = m.iter().sum();
        assert!((sum as f64 - area).abs() < 1e-3, "{sum} {area}");
        // the same cut off by the mask on every side
        let big = vec![(-5.0, -5.0), (30.0, -5.0), (30.0, 30.0), (-5.0, 30.0)];
        assert!(fill(&[big], 7, 6, false).iter().all(|&v| v == 1.0));
    }

    #[test]
    fn the_distance_is_the_nearest_one() {
        let (w, h) = (17, 13);
        let set: Vec<bool> = (0..w * h).map(|i| (i * 7919) % 23 == 0).collect();
        let d = edt2(&set, w, h);
        for y in 0..h {
            for x in 0..w {
                let best = (0..w * h)
                    .filter(|&i| set[i])
                    .map(|i| {
                        let (sx, sy) = ((i % w) as f32 - x as f32, (i / w) as f32 - y as f32);
                        sx * sx + sy * sy
                    })
                    .fold(f32::MAX, f32::min);
                assert_eq!(d[y * w + x], best);
            }
        }
        assert!(edt2(&[false; 6], 3, 2).iter().all(|&v| v >= 1e29));
    }

    #[test]
    fn the_outline_encloses_the_selection() {
        let (w, h) = (23, 19);
        let m: Vec<f32> = (0..w * h).map(|i| if (i * 31 + i / 7) % 5 < 2 { 1.0 } else { 0.0 }).collect();
        let lines = trace(&m, w, h, 0.5);
        let area: i64 = lines
            .iter()
            .map(|l| {
                (0..l.len())
                    .map(|i| l[i].0 as i64 * l[(i + 1) % l.len()].1 as i64 - l[(i + 1) % l.len()].0 as i64 * l[i].1 as i64)
                    .sum::<i64>()
            })
            .sum();
        assert_eq!(area, -2 * m.iter().filter(|&&v| v >= 0.5).count() as i64);
    }

    #[test]
    fn the_stack_wand_goes_round_a_maze() {
        let (w, h) = (40, 40);
        // a spiral wall of 0s in a field of 1s, in u8 grey with full alpha
        let mut px = vec![255u8; w * h * 4];
        for r in (2..18).step_by(4) {
            for i in r..w - r {
                for (x, y) in [(i, r), (i, h - 1 - r), (r, i), (w - 1 - r, i)] {
                    px[(y * w + x) * 4..(y * w + x) * 4 + 3].fill(0);
                }
            }
        }
        let m = flood_t(&px, w, h, 0, 0, 0.1, true);
        assert_eq!(m[0], 1.0);
        assert_eq!(m[2 * w + 20], 0.0);
        assert_eq!(m[w * 10 + 10], 0.0);
        assert!(m.iter().sum::<f32>() > 100.0);
    }
}
