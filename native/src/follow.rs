//! Points followed from one picture to the next by Lucas and Kanade's method, on a pyramid of smaller pictures
//! (Bouguet, "Pyramidal implementation of the affine Lucas Kanade feature tracker", 2000), and the corners worth
//! following (Shi and Tomasi, "Good features to track", 1994).
use crate::filters::{bad, twin};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;

/// Half of the square round a point that is compared, and its side; one pixel more each way for its slopes.
const R: usize = 8;
const N: usize = 2 * R + 1;
const NN: usize = N * N;
const B: usize = N + 2;
/// Half of the square a corner's slopes are summed over.
const K: usize = 7;
const LEVELS: usize = 4;
const ROUNDS: usize = 8;
/// A corner this near the border is not taken.
const MARGIN: usize = R + 2;
/// The border repeated round each picture, so that squares near it can be read.
const PAD: usize = R + 3;
/// The smaller eigenvalue of the slopes from which a place is a corner.
const WEAK: f32 = 0.6;
/// Mean difference (of 255) from which a point counts as lost.
const LOST: f32 = 12.0;

/// A picture with its border repeated PAD pixels each way.
struct Wide {
    a: Vec<f32>,
    w: usize,
    h: usize,
}

/// A grey picture and up to three smaller ones, each half the one before.
#[pyclass(frozen, module = "pixport_native")]
pub struct Pyramid {
    first: Vec<f32>,
    w: usize,
    h: usize,
    wide: Vec<Wide>,
}

twin! {
    /// A small soft focus (1 4 6 4 1 each way): noise and single pixels don't pull.
    fn soft(a: &[f32], w: usize, h: usize, out: &mut [f32]) {
        let five = |p: f32, q: f32, r: f32, s: f32, t: f32| (p + t + 4.0 * (q + s) + 6.0 * r) / 16.0;
        let mut line = vec![0f32; w + 4];
        for y in 0..h {
            let row = |d: isize| {
                let y = y.saturating_add_signed(d).min(h - 1);
                &a[y * w..(y + 1) * w]
            };
            let (p, q, r, s, t) = (row(-2), row(-1), row(0), row(1), row(2));
            for (x, v) in line[2..w + 2].iter_mut().enumerate() {
                *v = five(p[x], q[x], r[x], s[x], t[x]);
            }
            let (l, e) = (line[2], line[w + 1]);
            line[..2].fill(l);
            line[w + 2..].fill(e);
            let l = &line[..w + 4];
            for (x, v) in out[y * w..(y + 1) * w].iter_mut().enumerate() {
                *v = five(l[x], l[x + 1], l[x + 2], l[x + 3], l[x + 4]);
            }
        }
    }
}

fn half(a: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    let (nw, nh) = (w / 2, h / 2);
    let mut out = Vec::with_capacity(nw * nh);
    for y in 0..nh {
        let (p, q) = (&a[2 * y * w..(2 * y + 1) * w], &a[(2 * y + 1) * w..(2 * y + 2) * w]);
        out.extend(p.as_chunks::<2>().0.iter().zip(q.as_chunks::<2>().0).map(|(p, q)| (p[0] + q[0] + p[1] + q[1]) / 4.0));
    }
    (out, nw, nh)
}

fn widened(a: &[f32], w: usize, h: usize) -> Wide {
    let (ww, wh) = (w + 2 * PAD, h + 2 * PAD);
    let mut out = Vec::with_capacity(ww * wh);
    for y in 0..wh {
        let row = &a[y.saturating_sub(PAD).min(h - 1) * w..][..w];
        out.extend(std::iter::repeat_n(row[0], PAD));
        out.extend_from_slice(row);
        out.extend(std::iter::repeat_n(row[w - 1], PAD));
    }
    Wide { a: out, w: ww, h: wh }
}

impl Pyramid {
    fn made(a: &[f32], w: usize, h: usize) -> Pyramid {
        let mut first = vec![0f32; w * h];
        soft(a, w, h, &mut first);
        let mut wide = vec![widened(&first, w, h)];
        let mut at = (first.clone(), w, h);
        while wide.len() < LEVELS && at.1.min(at.2) >= 4 * MARGIN {
            at = half(&at.0, at.1, at.2);
            wide.push(widened(&at.0, at.1, at.2));
        }
        Pyramid { first, w, h, wide }
    }

    /// The best place to follow in each cell of a grid (rows, columns) over the picture, or over the box round `inside`.
    fn best(&self, inside: Option<&[bool]>, grid: (usize, usize)) -> Vec<f64> {
        let (w, h) = (self.w, self.h);
        let mut weak = weakest(&self.first, w, h);
        let (mut x0, mut y0, mut x1, mut y1) = (0, 0, w, h);
        if let Some(m) = inside {
            let (mut l, mut t, mut r, mut b) = (w, h, 0, 0);
            for (i, (v, &m)) in weak.iter_mut().zip(m).enumerate() {
                if m {
                    let (x, y) = (i % w, i / w);
                    (l, t, r, b) = (l.min(x), t.min(y), r.max(x + 1), b.max(y + 1));
                } else {
                    *v = 0.0;
                }
            }
            if l < r {
                (x0, y0, x1, y1) = (l, t, r, b);
            }
        }
        let mut out = Vec::new();
        for r in 0..grid.0 {
            for c in 0..grid.1 {
                let (t, b) = (y0 + (y1 - y0) * r / grid.0, y0 + (y1 - y0) * (r + 1) / grid.0);
                let (lo, hi) = (x0 + (x1 - x0) * c / grid.1, x0 + (x1 - x0) * (c + 1) / grid.1);
                let (mut most, mut at) = (WEAK, None);
                for y in t..b {
                    for (x, &v) in weak[y * w + lo..y * w + hi].iter().enumerate() {
                        if v > most {
                            (most, at) = (v, Some((lo + x, y)));
                        }
                    }
                }
                if let Some((x, y)) = at {
                    out.extend([x as f64, y as f64]);
                }
            }
        }
        out
    }
}

twin! {
    /// For each pixel the smaller eigenvalue of its square's summed slopes: large where edges run both ways.
    fn weakest_into(a: &[f32], w: usize, h: usize, out: &mut [f32]) {
        // slopes across, down, and their products, a row at a time; sums over 2 K + 1 rows kept for each column
        let mut kept = vec![[0f32; 3]; w * h];
        let mut col = vec![[0f64; 3]; w];
        let row = |y: usize| &a[y * w..(y + 1) * w];
        for y in 0..h {
            let (me, up, down) = (row(y), row(y.saturating_sub(1)), row((y + 1).min(h - 1)));
            let tall = if y == 0 || y == h - 1 { 1.0 } else { 0.5 };
            for x in 0..w {
                let (l, r) = (x.saturating_sub(1), (x + 1).min(w - 1));
                let gx = (me[r] - me[l]) * if r - l == 2 { 0.5 } else { 1.0 };
                let gy = (down[x] - up[x]) * tall;
                kept[y * w + x] = [gx * gx, gy * gy, gx * gy];
            }
            for (c, k) in col.iter_mut().zip(&kept[y * w..(y + 1) * w]) {
                for i in 0..3 {
                    c[i] += k[i] as f64;
                }
            }
            if y > 2 * K {
                for (c, k) in col.iter_mut().zip(&kept[(y - 2 * K - 1) * w..(y - 2 * K) * w]) {
                    for i in 0..3 {
                        c[i] -= k[i] as f64;
                    }
                }
            }
            if y < MARGIN + K || y >= h - MARGIN + K {
                continue;
            }
            let to = &mut out[(y - K) * w..(y - K + 1) * w];
            let mut s = [0f64; 3];
            for x in 0..w {
                for i in 0..3 {
                    s[i] += col[x][i] - if x > 2 * K { col[x - 2 * K - 1][i] } else { 0.0 };
                }
                if x >= MARGIN + K && x < w - MARGIN + K {
                    let n = ((2 * K + 1) * (2 * K + 1)) as f64;
                    let [xx, yy, xy] = s.map(|v| (v / n) as f32);
                    let d = (xx - yy) / 2.0;
                    to[x - K] = (xx + yy) / 2.0 - (d * d + xy * xy).sqrt();
                }
            }
        }
    }
}

fn weakest(a: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0f32; w * h];
    weakest_into(a, w, h, &mut out);
    out
}

/// The S-wide square of a picture round a place between its pixels.
#[inline(always)]
fn square<const S: usize>(p: &Wide, x: f64, y: f64) -> [[f32; S]; S] {
    let r = (S / 2) as f64;
    let x = (x + PAD as f64).clamp(r, p.w as f64 - r - 2.001);
    let y = (y + PAD as f64).clamp(r, p.h as f64 - r - 2.001);
    let (i, j) = (x as usize, y as usize);
    let (u, v) = ((x - i as f64) as f32, (y - j as f64) as f32);
    let line = |j: usize| -> [f32; S] {
        let from = (j - S / 2) * p.w + i - S / 2;
        let (a, b): (&[f32; S], &[f32; S]) = (p.a[from..].first_chunk().unwrap(), p.a[from + 1..].first_chunk().unwrap());
        std::array::from_fn(|c| a[c] * (1.0 - u) + b[c] * u)
    };
    let mut out = [[0f32; S]; S];
    let mut above = line(j);
    for (k, o) in out.iter_mut().enumerate() {
        let below = line(j + k + 1);
        *o = std::array::from_fn(|c| above[c] * (1.0 - v) + below[c] * v);
        above = below;
    }
    out
}

#[inline(always)]
fn dot(a: &[f32; NN], b: &[f32; NN]) -> f64 {
    let mut s = [0f32; 16];
    let ((a, a1), (b, b1)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    for (a, b) in a.iter().zip(b) {
        for i in 0..16 {
            s[i] += a[i] * b[i];
        }
    }
    s.iter().chain(&[a1[0] * b1[0]]).map(|&v| v as f64).sum()
}

/// One square less another, less their mean difference: brighter or darker is no movement.
#[inline(always)]
fn differ(a: &[f32; NN], b: &[[f32; N]; N]) -> [f32; NN] {
    let b = b.as_flattened();
    let mut e: [f32; NN] = std::array::from_fn(|i| a[i] - b[i]);
    let mean = dot(&e, &[1.0; NN]) as f32 / NN as f32;
    e.iter_mut().for_each(|v| *v -= mean);
    e
}

twin! {
    /// Where the points at (x, y, first guess of the way in x and y) of `a` are in `b`: x, y and 1 where found.
    fn track(a: &Pyramid, b: &Pyramid, points: &mut [[f64; 4]], found: &mut [bool]) {
        let top = a.wide.len() - 1;
        for (p, found) in points.iter_mut().zip(found) {
            let mut d = [p[2] / (1 << top) as f64, p[3] / (1 << top) as f64];
            let mut ok = false;
            for level in (0..=top).rev() {
                let (pa, pb) = (&a.wide[level], &b.wide[level]);
                // a pixel of the next picture up lies in the middle of four
                let half = (1 << level) as f64;
                let (x, y) = ((p[0] + 0.5) / half - 0.5, (p[1] + 0.5) / half - 0.5);
                let big = square::<B>(pa, x, y);
                let one: [f32; NN] = std::array::from_fn(|i| big[i / N + 1][i % N + 1]);
                let gx: [f32; NN] = std::array::from_fn(|i| (big[i / N + 1][i % N + 2] - big[i / N + 1][i % N]) / 2.0);
                let gy: [f32; NN] = std::array::from_fn(|i| (big[i / N + 2][i % N + 1] - big[i / N][i % N + 1]) / 2.0);
                let (xx, yy, xy) = (dot(&gx, &gx), dot(&gy, &gy), dot(&gx, &gy));
                let det = xx * yy - xy * xy;
                let good = det > 1e-5 * (xx + yy + 1.0) * (xx + yy + 1.0);
                if good {
                    let (rounds, near) = if level == 0 { (ROUNDS, 0.01) } else { (ROUNDS / 2, 0.05) };
                    for _ in 0..rounds {
                        let e = differ(&one, &square::<N>(pb, x + d[0], y + d[1]));
                        let (bx, by) = (dot(&e, &gx), dot(&e, &gy));
                        let (sx, sy) = ((yy * bx - xy * by) / det, (xx * by - xy * bx) / det);
                        let far = sx.hypot(sy);
                        let k = (4.0 / far.max(1e-9)).min(1.0);
                        d = [d[0] + sx * k, d[1] + sy * k];
                        if far.is_nan() || far < near {
                            break;
                        }
                    }
                }
                if level > 0 {
                    d = [d[0] * 2.0, d[1] * 2.0];
                } else if good {
                    let e = differ(&one, &square::<N>(pb, x + d[0], y + d[1]));
                    ok = e.iter().map(|v| v.abs()).sum::<f32>() / (NN as f32) < LOST;
                }
            }
            let to = [p[0] + d[0], p[1] + d[1]];
            *found = ok && to[0] > 2.0 && to[1] > 2.0 && to[0] < b.w as f64 - 3.0 && to[1] < b.h as f64 - 3.0;
            *p = [to[0], to[1], 0.0, 0.0];
        }
    }
}

fn pairs(a: &PyReadonlyArray2<'_, f64>, what: &str) -> PyResult<Vec<[f64; 2]>> {
    if a.shape()[1] != 2 {
        return Err(bad(format!("{what}: n x 2")));
    }
    let v: Vec<[f64; 2]> = a.as_array().rows().into_iter().map(|r| [r[0], r[1]]).collect();
    if !v.iter().flatten().all(|v| v.abs() <= 1e6) {
        return Err(bad(format!("{what}: finite numbers near the picture")));
    }
    Ok(v)
}

#[pymethods]
impl Pyramid {
    /// A grey picture (float32, rows x columns, 0 to 255), at least 24 pixels each way.
    #[new]
    fn new(py: Python<'_>, picture: PyReadonlyArray2<'_, f32>) -> PyResult<Pyramid> {
        let (h, w) = (picture.shape()[0], picture.shape()[1]);
        if h.min(w) < 2 * MARGIN + 4 || h.max(w) > 65536 {
            return Err(bad("picture: 24 to 65536 pixels each way"));
        }
        let a = picture.as_slice().map_err(|_| bad("picture: C-contiguous"))?;
        if !a.iter().all(|v| v.is_finite()) {
            return Err(bad("picture: finite numbers"));
        }
        Ok(py.detach(|| Pyramid::made(a, w, h)))
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.h, self.w)
    }

    #[pyo3(signature = (inside=None, grid=(9, 16)))]
    fn corners<'py>(&self, py: Python<'py>, inside: Option<PyReadonlyArray2<'py, bool>>, grid: (usize, usize)) -> PyResult<Bound<'py, PyArray2<f64>>> {
        if !(1..=1000).contains(&grid.0) || !(1..=1000).contains(&grid.1) {
            return Err(bad("grid: 1 to 1000 rows and columns"));
        }
        let m = match &inside {
            Some(m) if m.shape() != [self.h, self.w] => return Err(bad("inside: as many rows and columns as the picture")),
            Some(m) => Some(m.as_slice().map_err(|_| bad("inside: C-contiguous"))?),
            None => None,
        };
        let v = py.detach(|| self.best(m, grid));
        let n = v.len() / 2;
        PyArray1::from_vec(py, v).reshape([n, 2])
    }

    #[pyo3(signature = (next, points, guess=None))]
    #[allow(clippy::type_complexity)]
    fn follow<'py>(
        &self, py: Python<'py>, next: &Pyramid, points: PyReadonlyArray2<'py, f64>, guess: Option<PyReadonlyArray2<'py, f64>>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<bool>>)> {
        if (next.w, next.h) != (self.w, self.h) {
            return Err(bad("next: a picture of the same size"));
        }
        let at = pairs(&points, "points")?;
        let to = guess.map_or_else(|| Ok(at.clone()), |g| pairs(&g, "guess"))?;
        if to.len() != at.len() {
            return Err(bad("guess: as many as the points"));
        }
        let mut p: Vec<[f64; 4]> = at.iter().zip(&to).map(|(a, g)| [a[0], a[1], g[0] - a[0], g[1] - a[1]]).collect();
        let mut found = vec![false; p.len()];
        py.detach(|| track(self, next, &mut p, &mut found));
        let out: Vec<f64> = p.iter().flat_map(|p| [p[0], p[1]]).collect();
        Ok((PyArray1::from_vec(py, out).reshape([p.len(), 2])?, found.into_pyarray(py)))
    }
}
