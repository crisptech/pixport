//! Picture filters: blurs, sharpening, noise, geometry and lens corrections, resampling.
//!
//! A picture is rows x columns x 4 (red, green, blue, alpha; colours not multiplied by the alpha) as uint8, uint16 or
//! float32. Every filter returns a new array of the same type and shape. Inside, colours are floats between 0 and 1,
//! and wherever neighbours are mixed the colours are multiplied by the alpha first, so a clear pixel never bleeds its
//! colour into the pixels around it. The picture is extended past its border by repeating the border pixels.
//!
//! Work runs on all cores but two with the GIL released. The row loops are compiled twice, plain and for AVX2, with
//! the same results (PIXPORT_SIMD=0 picks the plain ones; PIXPORT_FILTER_THREADS=n sets the thread count).
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

pub(crate) fn bad(m: impl Into<String>) -> PyErr {
    PyValueError::new_err(m.into())
}

/// A number within bounds (and finite).
pub(crate) fn num(v: f64, lo: f64, hi: f64, what: &str) -> PyResult<f64> {
    if v.is_finite() && v >= lo && v <= hi {
        Ok(v)
    } else {
        Err(bad(format!("{what}: {lo} to {hi}")))
    }
}

/// Whether this processor has AVX2 (PIXPORT_SIMD=0 says no, for the tests: the results are the same).
pub(crate) fn avx2() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        return std::env::var("PIXPORT_SIMD").as_deref() != Ok("0") && std::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        false
    })
}

/// A function compiled twice, plain and for AVX2 (without FMA, so both give the same bits), picked when it is called.
macro_rules! twin {
    ($(#[$m:meta])* $v:vis fn $name:ident($($a:ident: $t:ty),* $(,)?) $body:block) => {
        $(#[$m])*
        #[allow(clippy::too_many_arguments)]
        $v fn $name($($a: $t),*) {
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            fn body($($a: $t),*) $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn fast($($a: $t),*) {
                    body($($a),*)
                }
                if $crate::filters::avx2() {
                    return unsafe { fast($($a),*) };
                }
            }
            body($($a),*)
        }
    };
}
pub(crate) use twin;

/// How many threads to use: all cores but two.
pub(crate) fn threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        if let Some(n) = std::env::var("PIXPORT_FILTER_THREADS").ok().and_then(|v| v.parse::<usize>().ok()) {
            return n.clamp(1, 256);
        }
        std::thread::available_parallelism().map_or(1, |n| n.get()).saturating_sub(2).max(1)
    })
}

/// Runs `work` on n threads, this one among them.
fn side_by_side(n: usize, work: impl Fn() + Sync) {
    std::thread::scope(|s| {
        for _ in 1..n {
            s.spawn(&work);
        }
        work();
    });
}

/// Calls f(first_row, rows) on bands of rows of `data`, on threads (band 0: picked from the size).
pub(crate) fn par_rows<T: Send>(data: &mut [T], row_len: usize, band: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    if row_len == 0 || data.is_empty() {
        return;
    }
    let n = threads();
    let rows = data.len() / row_len;
    let band = if band == 0 { (rows / (n * 4)).clamp(1, 32) } else { band };
    let chunks = Mutex::new(data.chunks_mut(row_len * band).enumerate());
    let work = || loop {
        let item = chunks.lock().unwrap_or_else(|e| e.into_inner()).next();
        match item {
            Some((i, c)) => f(i * band, c),
            None => break,
        }
    };
    side_by_side(n.min(rows.div_ceil(band)), work);
}

/// Calls f(i) for i in 0..count on threads.
pub(crate) fn par_for(count: usize, f: impl Fn(usize) + Sync) {
    let next = AtomicUsize::new(0);
    let work = || loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= count {
            break;
        }
        f(i);
    };
    side_by_side(threads().min(count), work);
}

/// A slice that threads write to in parts that do not overlap.
pub(crate) struct Shared<T>(*mut T, usize);
unsafe impl<T: Send> Send for Shared<T> {}
unsafe impl<T: Send> Sync for Shared<T> {}
impl<T> Shared<T> {
    pub fn new(s: &mut [T]) -> Self {
        Shared(s.as_mut_ptr(), s.len())
    }
    /// # Safety
    /// The parts asked for at the same time must not overlap.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn part(&self, a: usize, b: usize) -> &mut [T] {
        assert!(a <= b && b <= self.1);
        unsafe { std::slice::from_raw_parts_mut(self.0.add(a), b - a) }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Pictures in and out

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Kind {
    U8,
    U16,
    F32,
}

/// Sample types of a picture.
pub(crate) trait Px: numpy::Element + Copy + Send + Sync {
    const KIND: Kind;
    fn up(self) -> f32;
    fn down(v: f32) -> Self;
}
impl Px for u8 {
    const KIND: Kind = Kind::U8;
    fn up(self) -> f32 {
        self as f32 * (1.0 / 255.0)
    }
    fn down(v: f32) -> u8 {
        (v * 255.0 + 0.5) as u8
    }
}
impl Px for u16 {
    const KIND: Kind = Kind::U16;
    fn up(self) -> f32 {
        self as f32 * (1.0 / 65535.0)
    }
    fn down(v: f32) -> u16 {
        (v * 65535.0 + 0.5) as u16
    }
}
impl Px for f32 {
    const KIND: Kind = Kind::F32;
    fn up(self) -> f32 {
        if self.is_finite() {
            self
        } else {
            0.0
        }
    }
    fn down(v: f32) -> f32 {
        if v.is_finite() {
            v
        } else {
            0.0
        }
    }
}

/// The most pixels a picture may have.
pub(crate) const MOST_PIXELS: usize = 1 << 27;

/// A picture as floats: straight (not multiplied) red, green, blue, alpha, 0 to 1.
pub(crate) struct Pic {
    pub w: usize,
    pub h: usize,
    pub kind: Kind,
    pub d: Vec<f32>,
}

impl Pic {
    fn load<T: Px>(s: &[T], w: usize, h: usize) -> Pic {
        let mut d = vec![0f32; s.len()];
        par_rows(&mut d, w * 4, 0, |y0, rows| {
            let base = y0 * w * 4;
            for (i, v) in rows.iter_mut().enumerate() {
                *v = s[base + i].up();
            }
        });
        Pic { w, h, kind: T::KIND, d }
    }

    fn save<T: Px>(&self) -> Vec<T> {
        let w4 = self.w * 4;
        let mut out = vec![T::down(0.0); self.d.len()];
        par_rows(&mut out, w4, 0, |y0, rows| {
            let base = y0 * w4;
            for (i, v) in rows.iter_mut().enumerate() {
                *v = T::down(self.d[base + i]);
            }
        });
        out
    }
}

/// The rows, columns and pixels of a picture argument, which must be C-contiguous and rows x columns x 4.
pub(crate) fn geom<'a, T: Px>(a: &'a PyReadonlyArray3<'_, T>, what: &str) -> PyResult<(usize, usize, &'a [T])> {
    let sh = a.shape();
    if sh[2] != 4 {
        return Err(bad(format!("{what}: rows x columns x 4 (red, green, blue, alpha)")));
    }
    if sh[0] == 0 || sh[1] == 0 {
        return Err(bad(format!("{what}: at least one pixel")));
    }
    if sh[0].saturating_mul(sh[1]) > MOST_PIXELS {
        return Err(bad(format!("{what}: at most {} million pixels", MOST_PIXELS >> 20)));
    }
    if !a.is_c_contiguous() {
        return Err(bad(format!("{what}: C-contiguous")));
    }
    let s = a.as_slice().map_err(|_| bad(format!("{what}: C-contiguous")))?;
    Ok((sh[0], sh[1], s))
}

fn run_t<T: Px, F: FnOnce(Pic) -> Pic + Send>(py: Python<'_>, a: &PyReadonlyArray3<'_, T>, f: F) -> PyResult<Py<PyAny>> {
    let (h, w, s) = geom(a, "pixels")?;
    let (out, ow, oh): (Vec<T>, usize, usize) = py.detach(move || {
        let p = f(Pic::load(s, w, h));
        (p.save::<T>(), p.w, p.h)
    });
    let arr = PyArray1::from_vec(py, out).reshape([oh, ow, 4])?;
    Ok(arr.into_any().unbind())
}

/// Reads a picture of any of the three types, makes a new one of it as floats and gives back the same type.
pub(crate) fn run_new<F: FnOnce(Pic) -> Pic + Send>(py: Python<'_>, obj: &Bound<'_, PyAny>, f: F) -> PyResult<Py<PyAny>> {
    if let Ok(a) = obj.extract::<PyReadonlyArray3<u8>>() {
        run_t(py, &a, f)
    } else if let Ok(a) = obj.extract::<PyReadonlyArray3<u16>>() {
        run_t(py, &a, f)
    } else if let Ok(a) = obj.extract::<PyReadonlyArray3<f32>>() {
        run_t(py, &a, f)
    } else {
        Err(PyTypeError::new_err("pixels: a uint8, uint16 or float32 array (rows x columns x 4)"))
    }
}

/// Reads a picture, runs f on it as floats (the same size) and gives back the same type.
pub(crate) fn run<F: FnOnce(&mut Pic) + Send>(py: Python<'_>, obj: &Bound<'_, PyAny>, f: F) -> PyResult<Py<PyAny>> {
    run_new(py, obj, move |mut p| {
        f(&mut p);
        p
    })
}

twin! {
    pub(crate) fn premul(d: &mut [f32]) {
        for p in d.as_chunks_mut::<4>().0.iter_mut() {
            let a = p[3];
            p[0] *= a;
            p[1] *= a;
            p[2] *= a;
        }
    }
}

twin! {
    pub(crate) fn unpremul(d: &mut [f32]) {
        for p in d.as_chunks_mut::<4>().0.iter_mut() {
            let a = p[3];
            if a > 1e-6 {
                let k = 1.0 / a;
                p[0] *= k;
                p[1] *= k;
                p[2] *= k;
            } else {
                p[0] = 0.0;
                p[1] = 0.0;
                p[2] = 0.0;
            }
        }
    }
}

/// Colours multiplied by the alpha (in place, on all cores).
pub(crate) fn premul_all(d: &mut [f32], w: usize) {
    par_rows(d, w * 4, 0, |_, r| premul(r));
}

pub(crate) fn unpremul_all(d: &mut [f32], w: usize) {
    par_rows(d, w * 4, 0, |_, r| unpremul(r));
}

// ---------------------------------------------------------------------------------------------------------------
// Row kernels

/// Floats of a row done at a time by the loops that add weighted rows into one.
const BLOCK: usize = 2048;

twin! {
    /// out += k * src
    pub(crate) fn acc(out: &mut [f32], src: &[f32], k: f32) {
        for (o, &v) in out.iter_mut().zip(src) {
            *o += k * v;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Separable resampling with weights worked out per output position

/// For each output position: the first source index, and the weights (indexes past either end repeat the border).
pub(crate) struct Axis {
    start: Vec<i64>,
    off: Vec<usize>,
    wts: Vec<f32>,
    n_src: usize,
}

impl Axis {
    fn from_taps(n_src: usize, taps: Vec<(i64, Vec<f64>)>) -> Axis {
        let mut a = Axis { start: vec![], off: vec![0], wts: vec![], n_src };
        for (s, w) in taps {
            a.start.push(s);
            a.wts.extend(w.iter().map(|&v| v as f32));
            a.off.push(a.wts.len());
        }
        a
    }
    pub fn len(&self) -> usize {
        self.start.len()
    }
}

/// Lagrange weights of the points `nodes` for a value at t.
fn lagrange(t: f64, nodes: &[f64]) -> Vec<f64> {
    (0..nodes.len())
        .map(|i| {
            let mut v = 1.0;
            for (j, &nj) in nodes.iter().enumerate() {
                if j != i {
                    v *= (t - nj) / (nodes[i] - nj);
                }
            }
            v
        })
        .collect()
}

/// Every second sample at 2j + 0.5 (pixel centres at the integers), by 8-point interpolation.
#[cfg(test)]
fn axis_half(n: usize) -> Axis {
    let nodes: Vec<f64> = (-3..=4).map(|v| v as f64).collect();
    let wt = lagrange(0.5, &nodes);
    Axis::from_taps(n, (0..n.div_ceil(2)).map(|j| (2 * j as i64 - 3, wt.clone())).collect())
}

/// Sampling kernels for resizing.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum How {
    Lanczos,
    Bicubic,
    Bilinear,
    Nearest,
    Area,
}

impl How {
    pub fn named(s: &str) -> Option<How> {
        Some(match s {
            "lanczos" => How::Lanczos,
            "bicubic" => How::Bicubic,
            "bilinear" => How::Bilinear,
            "nearest" => How::Nearest,
            "area" => How::Area,
            _ => return None,
        })
    }
    fn support(self) -> f64 {
        match self {
            How::Lanczos => 3.0,
            How::Bicubic => 2.0,
            _ => 1.0,
        }
    }
    fn at(self, x: f64) -> f64 {
        let x = x.abs();
        match self {
            How::Lanczos => {
                if x >= 3.0 {
                    0.0
                } else if x < 1e-9 {
                    1.0
                } else {
                    let p = std::f64::consts::PI * x;
                    3.0 * p.sin() * (p / 3.0).sin() / (p * p)
                }
            }
            How::Bicubic => {
                // Catmull-Rom
                if x < 1.0 {
                    1.5 * x * x * x - 2.5 * x * x + 1.0
                } else if x < 2.0 {
                    -0.5 * x * x * x + 2.5 * x * x - 4.0 * x + 2.0
                } else {
                    0.0
                }
            }
            _ => (1.0 - x).max(0.0),
        }
    }
}

/// Weights for n_dst pixels from n_src, the kernel stretched when shrinking so that it never skips pixels.
fn axis_resize(n_src: usize, n_dst: usize, how: How) -> Axis {
    let scale = n_src as f64 / n_dst as f64;
    let mut taps = Vec::with_capacity(n_dst);
    for i in 0..n_dst {
        match how {
            How::Nearest => {
                let s = (((i as f64 + 0.5) * scale).floor() as i64).clamp(0, n_src as i64 - 1);
                taps.push((s, vec![1.0]));
            }
            How::Area => {
                let (a, b) = (i as f64 * scale, (i + 1) as f64 * scale);
                let (k0, k1) = (a.floor() as i64, (b.ceil() as i64).max(a.floor() as i64 + 1));
                let w: Vec<f64> = (k0..k1).map(|k| ((k + 1) as f64).min(b) - (k as f64).max(a)).map(|v| v.max(0.0)).collect();
                let s: f64 = w.iter().sum();
                taps.push((k0, w.iter().map(|v| v / s).collect()));
            }
            _ => {
                let fs = scale.max(1.0);
                let c = (i as f64 + 0.5) * scale - 0.5;
                let r = how.support() * fs;
                let (k0, k1) = ((c - r).ceil() as i64, (c + r).floor() as i64);
                let mut w: Vec<f64> = (k0..=k1).map(|k| how.at((k as f64 - c) / fs)).collect();
                let s: f64 = w.iter().sum();
                if w.is_empty() || s.abs() < 1e-12 {
                    let k = c.round() as i64;
                    taps.push((k, vec![1.0]));
                    continue;
                }
                w.iter_mut().for_each(|v| *v /= s);
                taps.push((k0, w));
            }
        }
    }
    Axis::from_taps(n_src, taps)
}

/// A picture of nc channels through the weights of two axes: columns first, then rows.
pub(crate) fn resample_axes(src: &[f32], w: usize, h: usize, nc: usize, ax: &Axis, ay: &Axis) -> Vec<f32> {
    debug_assert!(ax.n_src == w && ay.n_src == h);
    let (w2, h2) = (ax.len(), ay.len());
    let mut tmp = vec![0f32; h * w2 * nc];
    par_rows(&mut tmp, w2 * nc, 0, |y0, rows| {
        for (i, out) in rows.chunks_mut(w2 * nc).enumerate() {
            let s = &src[(y0 + i) * w * nc..(y0 + i + 1) * w * nc];
            for x in 0..w2 {
                let mut a = [0f32; 4];
                let (st, wt) = (ax.start[x], &ax.wts[ax.off[x]..ax.off[x + 1]]);
                for (k, &wk) in wt.iter().enumerate() {
                    let sx = (st + k as i64).clamp(0, w as i64 - 1) as usize;
                    for c in 0..nc {
                        a[c] += wk * s[sx * nc + c];
                    }
                }
                out[x * nc..(x + 1) * nc].copy_from_slice(&a[..nc]);
            }
        }
    });
    let mut out = vec![0f32; h2 * w2 * nc];
    par_rows(&mut out, w2 * nc, 0, |y0, rows| {
        for (i, o) in rows.chunks_mut(w2 * nc).enumerate() {
            axis_row(&tmp, w2 * nc, ay, y0 + i, o);
        }
    });
    out
}

// ---------------------------------------------------------------------------------------------------------------
// Gaussian blur

/// How many halvings a sigma gets (0: the weights are written out). Each halving first blurs with sigma 4 at that
/// size, which leaves nothing above a quarter of the sampling rate, and what is left over is blurred on the small
/// picture, never with a sigma under 0.7 (a narrower Gaussian is not sampled finely enough).
fn pyramid_levels(sigma: f64) -> i32 {
    let mut n = 0;
    loop {
        let m = n + 1;
        if 16.0 * (4f64.powi(m) - 1.0) / 3.0 + 0.5 * 4f64.powi(m) <= sigma * sigma {
            n = m;
        } else {
            return n;
        }
    }
}

/// One row of an axis applied: out = the weights of output row y over the rows of src (each row `len` floats).
fn axis_row(src: &[f32], len: usize, ax: &Axis, y: usize, out: &mut [f32]) {
    out.fill(0.0);
    let (st, wt) = (ax.start[y], &ax.wts[ax.off[y]..ax.off[y + 1]]);
    for start in (0..len).step_by(BLOCK) {
        let end = (start + BLOCK).min(len);
        for (k, &wk) in wt.iter().enumerate() {
            let sy = (st + k as i64).clamp(0, ax.n_src as i64 - 1) as usize;
            acc(&mut out[start..end], &src[sy * len + start..sy * len + end], wk);
        }
    }
}

/// A signal of n samples of c channels (interleaved) through one axis.
#[cfg(test)]
fn axis_rows(src: &[f32], c: usize, ax: &Axis) -> Vec<f32> {
    let mut out = vec![0f32; ax.len() * c];
    for (y, o) in out.chunks_mut(c).enumerate() {
        axis_row(src, c, ax, y, o);
    }
    out
}

/// Floats in a strip's row: 16 pixels of 4 channels (or 64 of 1), blurred side by side, so that every loop runs along
/// the strip's row and vectorises.
const LANES: usize = 64;
/// Rows of repeated border kept before and after each signal in a strip (taps of the kernels reach this far).
const MARGIN: usize = 22;

twin! {
    /// dst row (doff + j * dstep) = sum over u of k[u] * src row (sfirst + j * sstride + u), for j < n_out (rows of LANES floats)
    fn conv_rows(src: &[f32], dst: &mut [f32], n_out: usize, k: &[f32], sstride: usize, sfirst: usize, dstep: usize, doff: usize) {
        for j in 0..n_out {
            let base = (sfirst + j * sstride) * LANES;
            let o = (doff + j * dstep) * LANES;
            for c in (0..LANES).step_by(32) {
                let mut acc = [0f32; 32];
                for (u, &wt) in k.iter().enumerate() {
                    let s = &src[base + u * LANES + c..base + u * LANES + c + 32];
                    for (a, &v) in acc.iter_mut().zip(s) {
                        *a += wt * v;
                    }
                }
                dst[o + c..o + c + 32].copy_from_slice(&acc);
            }
        }
    }
}

/// The Gaussian weights for this sigma on pixels, out to 4.5 sigma, adding up to 1.
fn gauss_kernel64(sigma: f64) -> Vec<f64> {
    let r = (4.5 * sigma).ceil().max(1.0) as i64;
    let mut k: Vec<f64> = (-r..=r).map(|i| (-((i * i) as f64) / (2.0 * sigma * sigma)).exp()).collect();
    let s: f64 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= s);
    k
}

/// How a signal is blurred: the weights for a small sigma, else blur at 4 and halve (one set of weights for both),
/// and so on down to a small signal, blur the rest there and double back up with 8-point interpolation.
struct Plan {
    levels: usize,
    /// blur at sigma 4 then every second sample at 2j + 0.5 (8-point), as one set of weights from 2j - 21
    fused: Vec<f32>,
    /// the blur of what is left, on the smallest signal
    last: Vec<f32>,
    even: Vec<f32>,
    odd: Vec<f32>,
    /// repeated border added to both ends, so that the border is dealt with as exactly as the weights would
    pad: usize,
}

/// The rows of one strip at every size, reused from strip to strip by a thread.
#[derive(Default)]
struct Scratch {
    lv: Vec<Vec<f32>>,
    tmp: Vec<f32>,
}

impl Plan {
    fn new(sigma: f64) -> Plan {
        let levels = pyramid_levels(sigma) as usize;
        let var = (sigma * sigma - 16.0 * (4f64.powi(levels as i32) - 1.0) / 3.0) / 4f64.powi(levels as i32);
        let last: Vec<f32> = gauss_kernel64(var.sqrt()).into_iter().map(|v| v as f32).collect();
        assert!(last.len() / 2 <= MARGIN);
        let nodes: Vec<f64> = (-3..=4).map(|v| v as f64).collect();
        let half = lagrange(0.5, &nodes);
        let k4 = gauss_kernel64(4.0);
        let mut fused = vec![0f64; k4.len() + half.len() - 1];
        for (t, h) in half.iter().enumerate() {
            for (m, k) in k4.iter().enumerate() {
                fused[t + m] += h * k;
            }
        }
        assert_eq!(fused.len(), 2 * MARGIN);
        Plan {
            levels,
            fused: fused.into_iter().map(|v| v as f32).collect(),
            last,
            even: lagrange(0.75, &nodes).into_iter().map(|v| v as f32).collect(),
            odd: lagrange(0.25, &nodes).into_iter().map(|v| v as f32).collect(),
            pad: if levels == 0 { 0 } else { (3.6 * sigma).ceil() as usize + 8 },
        }
    }

    fn sizes(&self, n: usize) -> Vec<usize> {
        let mut s = vec![n];
        for l in 0..self.levels {
            s.push(s[l].div_ceil(2));
        }
        s
    }

    /// Room for signals of n samples (row MARGIN of `sc.lv[0]` is the first one).
    fn prepare(&self, sc: &mut Scratch, n: usize) {
        let sizes = self.sizes(n);
        sc.lv.resize_with(sizes.len(), Vec::new);
        for (v, &m) in sc.lv.iter_mut().zip(&sizes) {
            v.resize((m + 2 * MARGIN) * LANES, 0.0);
        }
        sc.tmp.resize((sizes[self.levels] + 2 * MARGIN) * LANES, 0.0);
    }

    /// Blurs the n samples put in `sc.lv[0]` from row MARGIN; they come back there.
    fn run(&self, sc: &mut Scratch, n: usize) {
        let sizes = self.sizes(n);
        let (m0, ml) = (MARGIN * LANES, self.levels);
        for l in 0..ml {
            fill_margins(&mut sc.lv[l], sizes[l]);
            let (a, b) = sc.lv.split_at_mut(l + 1);
            conv_rows(&a[l], &mut b[0][m0..], sizes[l + 1], &self.fused, 2, MARGIN - 21, 1, 0);
        }
        fill_margins(&mut sc.lv[ml], sizes[ml]);
        conv_rows(&sc.lv[ml], &mut sc.tmp[m0..], sizes[ml], &self.last, 1, MARGIN - self.last.len() / 2, 1, 0);
        std::mem::swap(&mut sc.lv[ml], &mut sc.tmp);
        for l in (0..ml).rev() {
            fill_margins(&mut sc.lv[l + 1], sizes[l + 1]);
            let m = sizes[l];
            let (a, b) = sc.lv.split_at_mut(l + 1);
            conv_rows(&b[0], &mut a[l][m0..], m.div_ceil(2), &self.even, 1, MARGIN - 4, 2, 0);
            conv_rows(&b[0], &mut a[l][m0..], m / 2, &self.odd, 1, MARGIN - 3, 2, 1);
        }
    }
}

/// The first and last of n rows repeated into the margins.
fn fill_margins(a: &mut [f32], n: usize) {
    let (first, last) = (MARGIN * LANES, (MARGIN + n - 1) * LANES);
    for i in 0..MARGIN {
        a.copy_within(first..first + LANES, i * LANES);
        a.copy_within(last..last + LANES, last + (i + 1) * LANES);
    }
}

/// Calls f(i, scratch) for i in 0..count on threads, each with a scratch of its own.
fn par_scratch(count: usize, f: impl Fn(usize, &mut Scratch) + Sync) {
    let next = AtomicUsize::new(0);
    let work = || {
        let mut sc = Scratch::default();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= count {
                break;
            }
            f(i, &mut sc);
        }
    };
    side_by_side(threads().min(count), work);
}

/// A Gaussian blur of NC interleaved channels (1 or 4) into `buf`: strips of LANES floats of the rows (then of the
/// columns) are blurred together, each with `Plan`. `read(buf, y, x)` gives the pixels, and `write(buf, at, v)` puts the
/// finished floats v where they belong, float `at` of the picture on: what else is to be done to a pixel is done there,
/// while it is at hand, for a large picture takes longer to fetch than to work out. Large sigmas put 3.6 sigma of the repeated border at both ends of a
/// signal first: the cost stays about that of sigma 4 however large the sigma is, and the difference from the real
/// Gaussian stays under 2e-3.
fn blur_into<const NC: usize>(
    buf: &mut [f32],
    w: usize,
    h: usize,
    sigma: f64,
    read: impl Fn(&Shared<f32>, usize, usize) -> [f32; NC] + Sync,
    write: impl Fn(&Shared<f32>, usize, &mut [f32]) + Sync,
) {
    let plan = Plan::new(sigma);
    let (pad, row, per) = (plan.pad, w * NC, LANES / NC);
    let m0 = MARGIN * LANES;
    let sh = Shared::new(buf);
    // blocks of rows, along each row
    par_scratch(h.div_ceil(per), |bi, sc| {
        let (y0, n0) = (bi * per, w + 2 * pad);
        let rn = per.min(h - y0);
        plan.prepare(sc, n0);
        for (p, d) in sc.lv[0][m0..].as_chunks_mut::<LANES>().0.iter_mut().take(n0).enumerate() {
            let sx = p.saturating_sub(pad).min(w - 1);
            for (r, o) in d.as_chunks_mut::<NC>().0.iter_mut().take(rn).enumerate() {
                *o = read(&sh, y0 + r, sx);
            }
        }
        plan.run(sc, n0);
        // each block works on rows of its own
        let mut rows: Vec<&mut [f32]> = (0..rn).map(|r| unsafe { sh.part((y0 + r) * row, (y0 + r + 1) * row) }).collect();
        for (x, s) in sc.lv[0][m0 + pad * LANES..].as_chunks::<LANES>().0.iter().take(w).enumerate() {
            for (r, line) in rows.iter_mut().enumerate() {
                line[x * NC..(x + 1) * NC].copy_from_slice(&s[r * NC..(r + 1) * NC]);
            }
        }
    });
    // strips of columns, down each column
    par_scratch(w.div_ceil(per), |gi, sc| {
        let (x0, n0) = (gi * per, h + 2 * pad);
        let vx = per.min(w - x0);
        plan.prepare(sc, n0);
        for (p, d) in sc.lv[0][m0..].as_chunks_mut::<LANES>().0.iter_mut().take(n0).enumerate() {
            let sy = p.saturating_sub(pad).min(h - 1);
            d[..vx * NC].copy_from_slice(unsafe { sh.part(sy * row + x0 * NC, sy * row + (x0 + vx) * NC) });
        }
        plan.run(sc, n0);
        for (y, s) in sc.lv[0][m0 + pad * LANES..].as_chunks_mut::<LANES>().0.iter_mut().take(h).enumerate() {
            write(&sh, y * row + x0 * NC, &mut s[..vx * NC]);
        }
    });
}

fn gaussian_nc<const NC: usize>(mut src: Vec<f32>, w: usize, h: usize, sigma: f64) -> Vec<f32> {
    // a thread reads only the rows, and writes only the columns, that are its own at the time
    let read = |sh: &Shared<f32>, y: usize, x: usize| {
        let at = (y * w + x) * NC;
        std::array::from_fn(|c| unsafe { sh.part(at, at + NC) }[c])
    };
    blur_into::<NC>(&mut src, w, h, sigma, read, |sh, at, v| unsafe { sh.part(at, at + v.len()) }.copy_from_slice(v));
    src
}

/// Pixels across a strip, and rows down a job, of a small blur.
const STRIP: usize = 256;
const DOWN: usize = 512;

twin! {
    /// dst[i] = sum over u of k[u] * src[i + 4 * u]: one row of pixels blurred along (dst a multiple of 32 long)
    fn conv_along(src: &[f32], dst: &mut [f32], k: &[f32]) {
        let src = &src[..dst.len() + (k.len() - 1) * 4];
        for (c, d) in dst.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let mut acc = [0f32; 32];
            for (u, &wt) in k.iter().enumerate() {
                let at = c * 32 + u * 4;
                for (a, &v) in acc.iter_mut().zip(&src[at..at + 32]) {
                    *a += wt * v;
                }
            }
            *d = acc;
        }
    }
}

twin! {
    /// dst[i] = sum over u of k[u] * ring row ((first + u) % k.len())[i]: one row blurred down from the rows kept
    fn conv_down(ring: &[f32], first: usize, dst: &mut [f32], k: &[f32]) {
        let n = dst.len();
        let ring = &ring[..n * k.len()];
        for (c, d) in dst.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let mut acc = [0f32; 32];
            let mut row = first;
            for &wt in k {
                let at = row * n + c * 32;
                for (a, &v) in acc.iter_mut().zip(&ring[at..at + 32]) {
                    *a += wt * v;
                }
                row = if row + 1 == k.len() { 0 } else { row + 1 };
            }
            *d = acc;
        }
    }
}

/// `blurred_px` for a small sigma, whose weights are used as they are. A strip of the picture is blurred along and down
/// in one go: of the rows blurred along only as many are kept as the weights reach over, so all of it stays in the
/// processor's cache, and a picture of whole numbers is never laid out as floats, four times its size.
fn blurred_small<T: Px>(s: &[T], w: usize, h: usize, k: &[f32], finish: impl Fn(usize, &mut [f32]) + Sync) -> Vec<T> {
    let (taps, r) = (k.len(), k.len() / 2);
    let mut out = vec![T::down(0.0); s.len()];
    let to = Shared::new(&mut out);
    let (across, down) = (w.div_ceil(STRIP), h.div_ceil(DOWN));
    par_scratch(across * down, |job, sc| {
        let (x0, y0) = (job % across * STRIP, job / across * DOWN);
        let (vx, y1) = (STRIP.min(w - x0), (y0 + DOWN).min(h));
        let n = vx.next_multiple_of(8) * 4;
        sc.lv.resize_with(2, Vec::new);
        let (line, ring) = sc.lv.split_at_mut(1);
        let (line, ring, done) = (&mut line[0], &mut ring[0], &mut sc.tmp);
        line.resize(n + 2 * r * 4, 0.0);
        ring.resize(n * taps, 0.0);
        done.resize(n, 0.0);
        // step t brings in row y0 + t - r; from step 2 r on, row y0 + t - 2 r can be finished
        for t in 0..y1 - y0 + 2 * r {
            let sy = (y0 + t).saturating_sub(r).min(h - 1);
            let from = s[sy * w * 4..(sy + 1) * w * 4].as_chunks::<4>().0;
            let read = |p: &[T; 4]| {
                let a = p[3].up();
                [p[0].up() * a, p[1].up() * a, p[2].up() * a, a]
            };
            let px = &mut line.as_chunks_mut::<4>().0[..vx + 2 * r];
            // the pixels past the left and right borders are the border's
            let (a, b) = (r.saturating_sub(x0), (w + r - x0).min(vx + 2 * r));
            px[..a].fill(read(&from[0]));
            for (o, p) in px[a..b].iter_mut().zip(&from[x0 + a - r..x0 + b - r]) {
                *o = read(p);
            }
            px[b..].fill(read(&from[w - 1]));
            conv_along(line, &mut ring[t % taps * n..(t % taps + 1) * n], k);
            if t >= 2 * r {
                conv_down(ring, (t + 1) % taps, done, k);
                let (at, v) = (((y0 + t - 2 * r) * w + x0) * 4, &mut done[..vx * 4]);
                finish(at, v);
                // each job writes a box of its own
                for (o, &v) in unsafe { to.part(at, at + v.len()) }.iter_mut().zip(v.iter()) {
                    *o = T::down(v);
                }
            }
        }
    });
    out
}

/// A picture blurred (colours multiplied by the alpha), then `finish(at, v)` on each run v of its floats, `at` on, which
/// makes them what they shall be. No copy of the picture is made but the one that is given back (and floats to work on,
/// where it is of whole numbers).
fn blurred_px<T: Px + 'static>(s: &[T], w: usize, h: usize, sigma: f64, finish: impl Fn(usize, &mut [f32]) + Sync) -> Vec<T> {
    let plan = Plan::new(sigma);
    if plan.levels == 0 {
        return blurred_small(s, w, h, &plan.last, finish);
    }
    let floats = T::KIND == Kind::F32;
    let mut buf = vec![0f32; s.len()];
    let mut out = if floats { Vec::new() } else { vec![T::down(0.0); s.len()] };
    let to = Shared::new(&mut out);
    let read = |_: &Shared<f32>, y: usize, x: usize| {
        let p: &[T; 4] = s[(y * w + x) * 4..].first_chunk().unwrap();
        let a = p[3].up();
        [p[0].up() * a, p[1].up() * a, p[2].up() * a, a]
    };
    blur_into::<4>(&mut buf, w, h, sigma, read, |sh, at, v| {
        finish(at, v);
        // the runs of different threads are different columns
        if floats {
            for (o, &v) in unsafe { sh.part(at, at + v.len()) }.iter_mut().zip(v.iter()) {
                *o = f32::down(v);
            }
        } else {
            for (o, &v) in unsafe { to.part(at, at + v.len()) }.iter_mut().zip(v.iter()) {
                *o = T::down(v);
            }
        }
    });
    if floats {
        let b: Box<dyn std::any::Any> = Box::new(buf);
        return *b.downcast().unwrap(); // T is f32
    }
    out
}

/// Makes a picture of the same size and type out of one of any of the three types: $f is generic over the type.
macro_rules! same_size {
    ($py:ident, $obj:ident, $f:ident($($a:expr),*)) => {{
        fn go<T: Px + 'static>(py: Python<'_>, a: &PyReadonlyArray3<'_, T>, f: impl FnOnce(&[T], usize, usize) -> Vec<T> + Send) -> PyResult<Py<PyAny>> {
            let (h, w, s) = geom(a, "pixels")?;
            let out = py.detach(move || f(s, w, h));
            Ok(PyArray1::from_vec(py, out).reshape([h, w, 4])?.into_any().unbind())
        }
        if let Ok(a) = $obj.extract::<PyReadonlyArray3<u8>>() {
            go($py, &a, |s, w, h| $f(s, w, h, $($a),*))
        } else if let Ok(a) = $obj.extract::<PyReadonlyArray3<u16>>() {
            go($py, &a, |s, w, h| $f(s, w, h, $($a),*))
        } else if let Ok(a) = $obj.extract::<PyReadonlyArray3<f32>>() {
            go($py, &a, |s, w, h| $f(s, w, h, $($a),*))
        } else {
            Err(PyTypeError::new_err("pixels: a uint8, uint16 or float32 array (rows x columns x 4)"))
        }
    }};
}

/// A Gaussian blur of nc (1 or 4) interleaved channels.
pub(crate) fn gaussian(src: Vec<f32>, w: usize, h: usize, nc: usize, sigma: f64) -> Vec<f32> {
    match nc {
        1 => gaussian_nc::<1>(src, w, h, sigma),
        4 => gaussian_nc::<4>(src, w, h, sigma),
        _ => panic!("gaussian: {nc} channels"),
    }
}

/// A box blur (width 2 * radius + 1, the end weights fractional) of nc interleaved channels, in time that does not
/// depend on the radius.
pub(crate) fn box_blur(src: &[f32], w: usize, h: usize, nc: usize, radius: f64) -> Vec<f32> {
    let rr = radius.floor() as i64;
    let f = radius - rr as f64;
    let n = 2.0 * radius + 1.0;
    let row = w * nc;
    let mut tmp = vec![0f32; src.len()];
    par_rows(&mut tmp, row, 0, |y0, rows| {
        for (i, out) in rows.chunks_mut(row).enumerate() {
            let s = &src[(y0 + i) * row..(y0 + i + 1) * row];
            for c in 0..nc {
                let at = |i: i64| s[i.clamp(0, w as i64 - 1) as usize * nc + c] as f64;
                let mut sum: f64 = (-rr..=rr).map(at).sum();
                for x in 0..w as i64 {
                    out[x as usize * nc + c] = ((sum + f * (at(x - rr - 1) + at(x + rr + 1))) / n) as f32;
                    sum += at(x + rr + 1) - at(x - rr);
                }
            }
        }
    });
    let mut out = vec![0f32; src.len()];
    let strip = 1024usize;
    let sh = Shared::new(&mut out);
    par_for(row.div_ceil(strip), |si| {
        let (a, b) = (si * strip, ((si + 1) * strip).min(row));
        let mut sum = vec![0f64; b - a];
        let at = |y: i64| &tmp[y.clamp(0, h as i64 - 1) as usize * row + a..y.clamp(0, h as i64 - 1) as usize * row + b];
        for y in -rr..=rr {
            for (s, &v) in sum.iter_mut().zip(at(y)) {
                *s += v as f64;
            }
        }
        for y in 0..h as i64 {
            let (u, v) = (at(y - rr - 1), at(y + rr + 1));
            // the strips are different columns of the same rows, so the parts never overlap
            let o = unsafe { sh.part(y as usize * row + a, y as usize * row + b) };
            for t in 0..b - a {
                o[t] = ((sum[t] + f * (u[t] as f64 + v[t] as f64)) / n) as f32;
            }
            let (add, sub) = (v, at(y - rr));
            for t in 0..b - a {
                sum[t] += add[t] as f64 - sub[t] as f64;
            }
        }
    });
    out
}

/// What the straight colours of a picture look like blurred (the colours multiplied by the alpha, blurred, divided
/// by the blurred alpha; where nothing is there, the colours the pixel had).
fn blurred_straight(p: &Pic, sigma: f64) -> Vec<f32> {
    let w4 = p.w * 4;
    let mut m = vec![0f32; p.d.len()];
    par_rows(&mut m, w4, 0, |y0, rows| {
        rows.copy_from_slice(&p.d[y0 * w4..y0 * w4 + rows.len()]);
        premul(rows);
    });
    let mut b = gaussian(m, p.w, p.h, 4, sigma);
    par_rows(&mut b, w4, 0, |y0, rows| {
        unpremul(rows);
        let orig = &p.d[y0 * w4..y0 * w4 + rows.len()];
        for (b, o) in rows.as_chunks_mut::<4>().0.iter_mut().zip(orig.as_chunks::<4>().0) {
            if b[3] <= 1e-6 {
                b[..3].copy_from_slice(&o[..3]);
            }
        }
    });
    b
}

pub(crate) fn box_pic(p: &mut Pic, radius: f64) {
    premul_all(&mut p.d, p.w);
    p.d = box_blur(&p.d, p.w, p.h, 4, radius);
    unpremul_all(&mut p.d, p.w);
}

/// Gaussian blur, sigma 0.1 to 1000.
fn gaussian_px<T: Px + 'static>(s: &[T], w: usize, h: usize, sigma: f64) -> Vec<T> {
    blurred_px(s, w, h, sigma, |_, v| unpremul(v))
}

#[pyfunction]
pub fn filter_gaussian(py: Python<'_>, pixels: &Bound<'_, PyAny>, sigma: f64) -> PyResult<Py<PyAny>> {
    let sigma = num(sigma, 0.1, 1000.0, "sigma")?;
    same_size!(py, pixels, gaussian_px(sigma))
}

#[pyfunction]
pub fn filter_box(py: Python<'_>, pixels: &Bound<'_, PyAny>, radius: f64) -> PyResult<Py<PyAny>> {
    let radius = num(radius, 0.0, 1000.0, "radius")?;
    run(py, pixels, move |p| box_pic(p, radius))
}

// ---------------------------------------------------------------------------------------------------------------
// Sampling at places between pixels (pixel centres at the integers, colours multiplied by the alpha)

#[inline(always)]
pub(crate) fn bilin(img: &[f32], w: usize, h: usize, x: f32, y: f32) -> [f32; 4] {
    let x = x.clamp(0.0, (w - 1) as f32);
    let y = y.clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (x as usize, y as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let px = |xx: usize, yy: usize| &img[(yy * w + xx) * 4..(yy * w + xx) * 4 + 4];
    let (a, b, c, d) = (px(x0, y0), px(x1, y0), px(x0, y1), px(x1, y1));
    let mut o = [0f32; 4];
    for k in 0..4 {
        let t = a[k] + (b[k] - a[k]) * fx;
        let u = c[k] + (d[k] - c[k]) * fx;
        o[k] = t + (u - t) * fy;
    }
    o
}

#[inline(always)]
pub(crate) fn catmull(t: f32) -> [f32; 4] {
    let (t2, t3) = (t * t, t * t * t);
    [-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2]
}

/// Bicubic (Catmull-Rom) sampling, the border repeated.
#[inline(always)]
pub(crate) fn bicubic(img: &[f32], w: usize, h: usize, x: f32, y: f32) -> [f32; 4] {
    let x = x.clamp(-1.0, w as f32);
    let y = y.clamp(-1.0, h as f32);
    let (xf, yf) = (x.floor(), y.floor());
    let (wx, wy) = (catmull(x - xf), catmull(y - yf));
    let (xi, yi) = (xf as i64, yf as i64);
    let mut o = [0f32; 4];
    for (j, &wyj) in wy.iter().enumerate() {
        let yy = (yi + j as i64 - 1).clamp(0, h as i64 - 1) as usize;
        for (i, &wxi) in wx.iter().enumerate() {
            let xx = (xi + i as i64 - 1).clamp(0, w as i64 - 1) as usize;
            let p = &img[(yy * w + xx) * 4..(yy * w + xx) * 4 + 4];
            let k = wxi * wyj;
            for c in 0..4 {
                o[c] += k * p[c];
            }
        }
    }
    o
}

/// A line of blur along an angle (degrees, 0 to the right, 90 up the picture) of this length in pixels.
pub(crate) fn motion_pic(p: &mut Pic, angle: f64, length: f64) {
    if length < 1e-6 {
        return;
    }
    let (w, h) = (p.w, p.h);
    premul_all(&mut p.d, w);
    let src = std::mem::take(&mut p.d);
    let a = angle.to_radians();
    let (dx, dy) = ((a.cos() * length) as f32, (-a.sin() * length) as f32);
    let n = (length.ceil() as usize + 1).max(2);
    let offs: Vec<f32> = (0..n).map(|i| i as f32 / (n - 1) as f32 - 0.5).collect();
    let mut out = vec![0f32; src.len()];
    par_rows(&mut out, w * 4, 0, |y0, rows| {
        for (i, o) in rows.chunks_mut(w * 4).enumerate() {
            let y = (y0 + i) as f32;
            for x in 0..w {
                let mut s = [0f32; 4];
                for &t in &offs {
                    let v = bilin(&src, w, h, x as f32 + t * dx, y + t * dy);
                    for c in 0..4 {
                        s[c] += v[c];
                    }
                }
                let k = 1.0 / n as f32;
                for c in 0..4 {
                    o[x * 4 + c] = s[c] * k;
                }
            }
        }
    });
    unpremul_all(&mut out, w);
    p.d = out;
}

#[pyfunction]
pub fn filter_motion(py: Python<'_>, pixels: &Bound<'_, PyAny>, angle: f64, length: f64) -> PyResult<Py<PyAny>> {
    let angle = num(angle, -3600.0, 3600.0, "angle")?;
    let length = num(length, 0.0, 1000.0, "length")?;
    run(py, pixels, move |p| motion_pic(p, angle, length))
}

/// Blur along rays from a centre (zoom: the amount is the share of the distance, 0 to 1) or round it (spin: the
/// amount is the angle in degrees, 0 to 360). (x0, y0) is where this picture sits in the whole one, which the
/// centre is given in.
pub(crate) fn radial_pic(p: &mut Pic, zoom: bool, cx: f64, cy: f64, amount: f64, x0: f64, y0: f64) {
    if amount < 1e-9 {
        return;
    }
    let (w, h) = (p.w, p.h);
    premul_all(&mut p.d, w);
    let src = std::mem::take(&mut p.d);
    let (cx, cy) = ((cx - x0) as f32, (cy - y0) as f32);
    let amt = if zoom { amount as f32 } else { amount.to_radians() as f32 };
    let mut out = vec![0f32; src.len()];
    par_rows(&mut out, w * 4, 0, |ya, rows| {
        for (i, o) in rows.chunks_mut(w * 4).enumerate() {
            let y = (ya + i) as f32;
            for x in 0..w {
                let (dx, dy) = (x as f32 - cx, y - cy);
                let dist = (dx * dx + dy * dy).sqrt();
                let n = ((amt * dist).ceil() as usize + 1).clamp(2, 48);
                let mut s = [0f32; 4];
                // the spin turns the first offset by the same small angle for each sample
                let (sn0, cs0) = (-0.5 * amt).sin_cos();
                let (sd, cd) = (amt / (n - 1) as f32).sin_cos();
                let (mut vx, mut vy) = (dx * cs0 - dy * sn0, dx * sn0 + dy * cs0);
                for t in 0..n {
                    let (sx, sy) = if zoom {
                        let u = t as f32 / (n - 1) as f32 - 0.5;
                        (cx + dx * (1.0 + amt * u), cy + dy * (1.0 + amt * u))
                    } else {
                        let at = (cx + vx, cy + vy);
                        (vx, vy) = (vx * cd - vy * sd, vx * sd + vy * cd);
                        at
                    };
                    let v = bilin(&src, w, h, sx, sy);
                    for c in 0..4 {
                        s[c] += v[c];
                    }
                }
                let k = 1.0 / n as f32;
                for c in 0..4 {
                    o[x * 4 + c] = s[c] * k;
                }
            }
        }
    });
    unpremul_all(&mut out, w);
    p.d = out;
}

#[pyfunction]
#[pyo3(signature = (pixels, zoom, cx, cy, amount, x0=0.0, y0=0.0))]
#[allow(clippy::too_many_arguments)]
pub fn filter_radial(
    py: Python<'_>,
    pixels: &Bound<'_, PyAny>,
    zoom: bool,
    cx: f64,
    cy: f64,
    amount: f64,
    x0: f64,
    y0: f64,
) -> PyResult<Py<PyAny>> {
    let amount = num(amount, 0.0, if zoom { 1.0 } else { 360.0 }, "amount")?;
    let (cx, cy) = (num(cx, -1e7, 1e7, "centre")?, num(cy, -1e7, 1e7, "centre")?);
    let (x0, y0) = (num(x0, -1e7, 1e7, "x0")?, num(y0, -1e7, 1e7, "y0")?);
    run(py, pixels, move |p| radial_pic(p, zoom, cx, cy, amount, x0, y0))
}

fn unsharp_px<T: Px + 'static>(s: &[T], w: usize, h: usize, radius: f64, amount: f32, thr: f32) -> Vec<T> {
    blurred_px(s, w, h, radius, |at, v| {
        unpremul(v);
        for (b, o) in v.as_chunks_mut::<4>().0.iter_mut().zip(s[at..].as_chunks::<4>().0) {
            let clear = b[3] <= 1e-6; // nothing there: the colours stay
            for c in 0..3 {
                let o = o[c].up();
                let d = if clear { 0.0 } else { o - b[c] };
                b[c] = if d.abs() >= thr { o + amount * d } else { o };
            }
            b[3] = o[3].up();
        }
    })
}

/// Sharpening: the picture plus amount times what the blur takes away, where that is at least `threshold` (levels
/// of 255) in a channel. The alpha stays.
#[pyfunction]
pub fn filter_unsharp(
    py: Python<'_>,
    pixels: &Bound<'_, PyAny>,
    radius: f64,
    amount: f64,
    threshold: f64,
) -> PyResult<Py<PyAny>> {
    let radius = num(radius, 0.1, 1000.0, "radius")?;
    let amount = num(amount, 0.0, 20.0, "amount")? as f32;
    let thr = num(threshold, 0.0, 255.0, "threshold")? as f32 / 255.0;
    same_size!(py, pixels, unsharp_px(radius, amount, thr))
}

/// The picture minus its blur, around mid grey. The alpha stays.
#[pyfunction]
pub fn filter_high_pass(py: Python<'_>, pixels: &Bound<'_, PyAny>, radius: f64) -> PyResult<Py<PyAny>> {
    let radius = num(radius, 0.1, 1000.0, "radius")?;
    run(py, pixels, move |p| {
        let b = blurred_straight(p, radius);
        let w4 = p.w * 4;
        let src = &b;
        par_rows(&mut p.d, w4, 0, |y0, rows| {
            for (i, px) in rows.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let bl = &src[y0 * w4 + i * 4..y0 * w4 + i * 4 + 4];
                for c in 0..3 {
                    px[c] = px[c] - bl[c] + 0.5;
                }
            }
        });
    })
}

// ---------------------------------------------------------------------------------------------------------------
// Median

twin! {
    fn add_hist(dst: &mut [u16], src: &[u16]) {
        for (d, s) in dst.iter_mut().zip(src) {
            *d = d.wrapping_add(*s);
        }
    }
}

twin! {
    fn sub_hist(dst: &mut [u16], src: &[u16]) {
        for (d, s) in dst.iter_mut().zip(src) {
            *d = d.wrapping_sub(*s);
        }
    }
}

/// The smallest level with at least `target` pixels at or below it (a coarse histogram of every `step` levels first).
fn find_level(fine: &[u16], coarse: &[u16], step: usize, target: u32) -> usize {
    let mut acc = 0u32;
    let mut b = 0;
    while b + 1 < coarse.len() && acc + coarse[b] as u32 <= target.saturating_sub(1) {
        acc += coarse[b] as u32;
        b += 1;
    }
    let mut v = b * step;
    loop {
        acc += fine[v] as u32;
        if acc >= target || v + 1 == (b + 1) * step {
            return v;
        }
        v += 1;
    }
}

/// Rows y0.. of the median of a plane of 256 levels over the square window of radius r. A histogram is kept for
/// every column and the window's is moved along by adding one column and taking one away, so the time per pixel does
/// not depend on r.
fn median_band_256(plane: &[u16], w: usize, h: usize, r: usize, y0: usize, out: &mut [u16]) {
    let rows = out.len() / w;
    let mut col = vec![0u16; w * 256];
    let mut colc = vec![0u16; w * 16];
    let row_at = |y: i64| y.clamp(0, h as i64 - 1) as usize;
    for k in -(r as i64)..=r as i64 {
        let yy = row_at(y0 as i64 + k);
        for x in 0..w {
            let v = plane[yy * w + x] as usize;
            col[x * 256 + v] += 1;
            colc[x * 16 + (v >> 4)] += 1;
        }
    }
    let target = ((2 * r + 1) * (2 * r + 1)).div_ceil(2) as u32;
    let colx = |x: i64| x.clamp(0, w as i64 - 1) as usize;
    for i in 0..rows {
        let y = (y0 + i) as i64;
        let (mut kh, mut kc) = ([0u16; 256], [0u16; 16]);
        for x in -(r as i64)..=r as i64 {
            let c = colx(x);
            add_hist(&mut kh, &col[c * 256..c * 256 + 256]);
            add_hist(&mut kc, &colc[c * 16..c * 16 + 16]);
        }
        for x in 0..w {
            out[i * w + x] = find_level(&kh, &kc, 16, target) as u16;
            let (a, b) = (colx(x as i64 + r as i64 + 1), colx(x as i64 - r as i64));
            add_hist(&mut kh, &col[a * 256..a * 256 + 256]);
            add_hist(&mut kc, &colc[a * 16..a * 16 + 16]);
            sub_hist(&mut kh, &col[b * 256..b * 256 + 256]);
            sub_hist(&mut kc, &colc[b * 16..b * 16 + 16]);
        }
        if i + 1 < rows {
            let (ya, yb) = (row_at(y - r as i64), row_at(y + r as i64 + 1));
            for x in 0..w {
                let (u, v) = (plane[ya * w + x] as usize, plane[yb * w + x] as usize);
                col[x * 256 + u] -= 1;
                colc[x * 16 + (u >> 4)] -= 1;
                col[x * 256 + v] += 1;
                colc[x * 16 + (v >> 4)] += 1;
            }
        }
    }
}

/// The same for 4096 levels, with the window's histogram moved along by its columns' pixels (the time grows with r).
fn median_band_4096(plane: &[u16], w: usize, h: usize, r: usize, y0: usize, out: &mut [u16]) {
    let rows = out.len() / w;
    let target = ((2 * r + 1) * (2 * r + 1)).div_ceil(2) as u32;
    let (mut kh, mut kc) = (vec![0u16; 4096], [0u16; 64]);
    for i in 0..rows {
        let y = (y0 + i) as i64;
        let ys: Vec<usize> = (-(r as i64)..=r as i64).map(|k| (y + k).clamp(0, h as i64 - 1) as usize).collect();
        kh.fill(0);
        kc.fill(0);
        for &yy in &ys {
            for x in -(r as i64)..=r as i64 {
                let v = plane[yy * w + x.clamp(0, w as i64 - 1) as usize] as usize;
                kh[v] += 1;
                kc[v >> 6] += 1;
            }
        }
        for x in 0..w {
            out[i * w + x] = find_level(&kh, &kc, 64, target) as u16;
            let (a, b) = ((x + r + 1).min(w - 1), x.saturating_sub(r));
            for &yy in &ys {
                let (u, v) = (plane[yy * w + b] as usize, plane[yy * w + a] as usize);
                kh[u] -= 1;
                kc[u >> 6] -= 1;
                kh[v] += 1;
                kc[v >> 6] += 1;
            }
        }
    }
}

/// The median of each channel over the square of radius r around each pixel, of the colours multiplied by the alpha
/// (so clear pixels count as black, not as their own colour). 8-bit pictures use 256 levels, the others 4096 (colours
/// outside 0 to 1 are clipped), the result is the level's value. Gives straight colours.
fn median_of(p: &Pic, r: usize) -> Vec<f32> {
    let (w, h) = (p.w, p.h);
    let levels = if p.kind == Kind::U8 { 256usize } else { 4096 };
    let mut m = p.d.clone();
    premul_all(&mut m, w);
    let top = (levels - 1) as f32;
    for c in 0..4 {
        let mut plane = vec![0u16; w * h];
        par_rows(&mut plane, w, 0, |y0, rows| {
            for (i, v) in rows.iter_mut().enumerate() {
                *v = (m[(y0 * w + i) * 4 + c].clamp(0.0, 1.0) * top + 0.5) as u16;
            }
        });
        let mut res = vec![0u16; w * h];
        let band = (h / (threads() * 2)).clamp(8, 64);
        par_rows(&mut res, w, band, |y0, rows| {
            if levels == 256 {
                median_band_256(&plane, w, h, r, y0, rows)
            } else {
                median_band_4096(&plane, w, h, r, y0, rows)
            }
        });
        let sh = Shared::new(&mut m);
        par_for(h, |y| {
            let row = unsafe { sh.part(y * w * 4, (y + 1) * w * 4) };
            for x in 0..w {
                row[x * 4 + c] = res[y * w + x] as f32 / top;
            }
        });
    }
    for px in m.as_chunks_mut::<4>().0.iter_mut() {
        let a = px[3];
        for v in &mut px[..3] {
            *v = if a > 1e-6 { (*v / a).min(1.0) } else { 0.0 };
        }
    }
    m
}

#[pyfunction]
pub fn filter_median(py: Python<'_>, pixels: &Bound<'_, PyAny>, radius: i64) -> PyResult<Py<PyAny>> {
    if !(1..=100).contains(&radius) {
        return Err(bad("radius: 1 to 100"));
    }
    run(py, pixels, move |p| p.d = median_of(p, radius as usize))
}

/// A median that only replaces the pixels that differ from it by at least `threshold` levels (of 255) in a channel.
#[pyfunction]
pub fn filter_dust(py: Python<'_>, pixels: &Bound<'_, PyAny>, radius: i64, threshold: f64) -> PyResult<Py<PyAny>> {
    if !(1..=100).contains(&radius) {
        return Err(bad("radius: 1 to 100"));
    }
    let thr = num(threshold, 0.0, 255.0, "threshold")? as f32 / 255.0;
    run(py, pixels, move |p| {
        let m = median_of(p, radius as usize);
        let w4 = p.w * 4;
        par_rows(&mut p.d, w4, 0, |y0, rows| {
            for (i, px) in rows.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let mm = &m[y0 * w4 + i * 4..y0 * w4 + i * 4 + 4];
                if (0..4).any(|c| (px[c] - mm[c]).abs() >= thr) {
                    px.copy_from_slice(mm);
                }
            }
        });
    })
}

// ---------------------------------------------------------------------------------------------------------------
// Surface blur (a guided filter)

/// An edge-keeping blur: the guided filter with the picture as its own guide (He, Sun and Tang), in each channel of
/// the colours multiplied by the alpha: q = mean(a) * I + mean(b) with a = var / (var + eps), b = (1 - a) * mean(I)
/// over boxes of this radius. Where the box holds a flat patch the result is its mean; where it holds an edge higher
/// than the threshold the edge stays.
#[pyfunction]
pub fn filter_surface(py: Python<'_>, pixels: &Bound<'_, PyAny>, radius: f64, threshold: f64) -> PyResult<Py<PyAny>> {
    let radius = num(radius, 1.0, 500.0, "radius")?;
    let eps = ((num(threshold, 0.0, 255.0, "threshold")? / 255.0).powi(2)).max(1e-8) as f32;
    run(py, pixels, move |p| {
        let (w, h) = (p.w, p.h);
        premul_all(&mut p.d, w);
        let m1 = box_blur(&p.d, w, h, 4, radius);
        let mut sq: Vec<f32> = p.d.iter().map(|v| v * v).collect();
        let mut m2 = box_blur(&sq, w, h, 4, radius);
        // a goes into m2 and b into sq
        sq.clear();
        sq.extend(m2.iter().zip(&m1).map(|(&e2, &e1)| {
            let var = (e2 - e1 * e1).max(0.0);
            let a = var / (var + eps);
            (1.0 - a) * e1
        }));
        for (t, v) in m2.iter_mut().enumerate() {
            let var = (*v - m1[t] * m1[t]).max(0.0);
            *v = var / (var + eps);
        }
        drop(m1);
        let ma = box_blur(&m2, w, h, 4, radius);
        drop(m2);
        let mb = box_blur(&sq, w, h, 4, radius);
        for (t, v) in p.d.iter_mut().enumerate() {
            *v = ma[t] * *v + mb[t];
        }
        unpremul_all(&mut p.d, w);
    })
}

// ---------------------------------------------------------------------------------------------------------------
// Noise

fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A number from 0 to 1 that depends only on the seed, the place and k.
fn unit(seed: u64, x: i64, y: i64, k: u64) -> f32 {
    let z = mix64(
        seed ^ mix64((x as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ mix64((y as u64).wrapping_mul(0xA076_1D64_78BD_642F) ^ k)),
    );
    (z >> 40) as f32 * (1.0 / 16_777_216.0)
}

/// Noise of this standard deviation (levels of 255) on the colours, from the seed and each pixel's place in the
/// whole picture (x0, y0 is where this part sits), so any part, on any number of threads, gets the same noise.
#[pyfunction]
#[pyo3(signature = (pixels, amount, gaussian, monochrome, seed, x0=0, y0=0))]
#[allow(clippy::too_many_arguments)]
pub fn filter_noise(
    py: Python<'_>,
    pixels: &Bound<'_, PyAny>,
    amount: f64,
    gaussian: bool,
    monochrome: bool,
    seed: u64,
    x0: i64,
    y0: i64,
) -> PyResult<Py<PyAny>> {
    let sd = num(amount, 0.0, 1000.0, "amount")? as f32 / 255.0;
    if x0.abs() > 1 << 40 || y0.abs() > 1 << 40 {
        return Err(bad("x0, y0: out of range"));
    }
    run(py, pixels, move |p| {
        let w = p.w;
        par_rows(&mut p.d, w * 4, 0, |ya, rows| {
            for (i, row) in rows.chunks_mut(w * 4).enumerate() {
                let y = y0 + (ya + i) as i64;
                for (x, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let x = x0 + x as i64;
                    let mut n = [0f32; 3];
                    for (c, v) in n.iter_mut().enumerate() {
                        if monochrome && c > 0 {
                            break;
                        }
                        *v = if gaussian {
                            let u1 = 1.0 - unit(seed, x, y, 2 * c as u64);
                            let u2 = unit(seed, x, y, 2 * c as u64 + 1);
                            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
                        } else {
                            (unit(seed, x, y, c as u64) - 0.5) * 3.464_101_6
                        };
                    }
                    for c in 0..3 {
                        px[c] += sd * if monochrome { n[0] } else { n[c] };
                    }
                }
            }
        });
    })
}

/// exp(x) for x from -80 to 0 to about 1e-5.
#[inline(always)]
fn fexp(x: f32) -> f32 {
    let t = x.max(-80.0) * std::f32::consts::LOG2_E;
    let i = t.floor();
    let f = t - i;
    let p = 1.0
        + f * (std::f32::consts::LN_2
            + f * (0.240_226_5 + f * (0.055_504_1 + f * (0.009_618_13 + f * (0.001_333_36 + f * 0.000_154_0)))));
    p * f32::from_bits(((i as i32 + 127) << 23) as u32)
}

twin! {
    /// d[x] = squared differences of the four channels of a[x] and b[x], added up
    fn diff_row(a: &[f32], b: &[f32], d: &mut [f32]) {
        for ((d, a), b) in d.iter_mut().zip(a.as_chunks::<4>().0.iter()).zip(b.as_chunks::<4>().0.iter()) {
            let (e0, e1, e2, e3) = (a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]);
            *d = e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
        }
    }
}

twin! {
    /// out[x] = sum of d[x..x + n]
    fn run_sum(d: &[f32], out: &mut [f32], n: usize) {
        out.fill(0.0);
        for k in 0..n {
            for (o, &v) in out.iter_mut().zip(&d[k..]) {
                *o += v;
            }
        }
    }
}

twin! {
    /// out += d
    fn add_row(out: &mut [f32], d: &[f32]) {
        for (o, &v) in out.iter_mut().zip(d) {
            *o += v;
        }
    }
}

twin! {
    /// The weights of one neighbour for a row: from the patch distances `dp` (sums) and adds the neighbour's channels.
    fn weigh_acc(dp: &[f32], nb: &[f32], acc: &mut [f32], sw: &mut [f32], wm: &mut [f32], inv_n: f32, d0: f32, il: f32, ic: f32) {
        for (x, &d) in dp.iter().enumerate() {
            let e = (d * inv_n - d0).max(0.0);
            let (wl, wc) = (fexp(-e * il), fexp(-e * ic));
            let n = &nb[x * 4..x * 4 + 4];
            let a = &mut acc[x * 4..x * 4 + 4];
            a[0] += wl * n[0];
            a[1] += wc * n[1];
            a[2] += wc * n[2];
            a[3] += wl * n[3];
            sw[x * 2] += wl;
            sw[x * 2 + 1] += wc;
            wm[x * 2] = wm[x * 2].max(wl);
            wm[x * 2 + 1] = wm[x * 2 + 1].max(wc);
        }
    }
}

/// Non-local means (Buades, Coll and Morel): each pixel becomes the average of the pixels within 4 of it, weighted by
/// how much their 3x3 neighbourhoods look like its own. Done in a luma / two chroma space of the colours multiplied
/// by the alpha, where strength is the noise to remove (levels of 255), `colour` 0 to 1 how much harder the two
/// chroma channels are smoothed, and `detail` 0 to 1 how little the smoothing may flatten fine structure.
#[pyfunction]
pub fn filter_reduce_noise(
    py: Python<'_>,
    pixels: &Bound<'_, PyAny>,
    strength: f64,
    colour: f64,
    detail: f64,
) -> PyResult<Py<PyAny>> {
    let sigma = num(strength, 0.0, 100.0, "strength")? as f32 / 255.0;
    let colour = num(colour, 0.0, 1.0, "colour")? as f32;
    let detail = num(detail, 0.0, 1.0, "detail")? as f32;
    run(py, pixels, move |p| {
        if sigma <= 0.0 {
            return;
        }
        let (w, h) = (p.w, p.h);
        const S: i64 = 4; // search radius
        const PR: usize = 1; // patch radius
        let pad = S as usize + PR;
        let pw = w + 2 * pad;
        premul_all(&mut p.d, w);
        // luma, two chroma and the alpha, with the border repeated sideways
        let mut t = vec![0f32; h * pw * 4];
        par_rows(&mut t, pw * 4, 0, |y0, rows| {
            for (i, row) in rows.chunks_mut(pw * 4).enumerate() {
                for x in 0..pw {
                    let sx = x.saturating_sub(pad).min(w - 1);
                    let s = &p.d[((y0 + i) * w + sx) * 4..((y0 + i) * w + sx) * 4 + 4];
                    let o = &mut row[x * 4..x * 4 + 4];
                    o[0] = (s[0] + s[1] + s[2]) * (1.0 / 3.0);
                    o[1] = (s[0] - s[2]) * 0.5;
                    o[2] = (s[0] - 2.0 * s[1] + s[2]) * 0.25;
                    o[3] = s[3];
                }
            }
        });
        let d0 = 2.42 * sigma * sigma;
        let hl2 = sigma * sigma * (1.5 - detail);
        let hc2 = hl2 * (1.0 + 8.0 * colour);
        let (il, ic) = (1.0 / hl2, 1.0 / hc2);
        let inv_n = 1.0 / ((2 * PR + 1) * (2 * PR + 1)) as f32;
        let mut out = vec![0f32; p.d.len()];
        let band = (h / (threads() * 2)).clamp(4, 32);
        par_rows(&mut out, w * 4, band, |ya, rows| {
            let nrows = rows.len() / (w * 4);
            let nr = nrows + 2 * PR;
            let ew = w + 2 * PR;
            let mut dd = vec![0f32; nr * ew];
            let mut hs = vec![0f32; nr * w];
            let mut dp = vec![0f32; w];
            let mut acc = vec![0f32; nrows * w * 4];
            let mut sw = vec![0f32; nrows * w * 2];
            let mut wm = vec![0f32; nrows * w * 2];
            let row_of = |y: i64| y.clamp(0, h as i64 - 1) as usize;
            for dy in -S..=S {
                for dx in -S..=S {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    for r in 0..nr {
                        let ye = ya as i64 + r as i64 - PR as i64;
                        let (y, y2) = (row_of(ye), row_of(ye + dy));
                        let a0 = (y * pw + pad - PR) * 4;
                        let b0 = ((y2 * pw + pad - PR) as i64 + dx) as usize * 4;
                        diff_row(&t[a0..a0 + ew * 4], &t[b0..b0 + ew * 4], &mut dd[r * ew..(r + 1) * ew]);
                        run_sum(&dd[r * ew..(r + 1) * ew], &mut hs[r * w..(r + 1) * w], 2 * PR + 1);
                    }
                    for i in 0..nrows {
                        dp.fill(0.0);
                        for k in 0..=2 * PR {
                            add_row(&mut dp, &hs[(i + k) * w..(i + k + 1) * w]);
                        }
                        let y2 = row_of((ya + i) as i64 + dy);
                        let n0 = ((y2 * pw + pad) as i64 + dx) as usize * 4;
                        weigh_acc(
                            &dp,
                            &t[n0..n0 + w * 4],
                            &mut acc[i * w * 4..(i + 1) * w * 4],
                            &mut sw[i * w * 2..(i + 1) * w * 2],
                            &mut wm[i * w * 2..(i + 1) * w * 2],
                            inv_n,
                            d0,
                            il,
                            ic,
                        );
                    }
                }
            }
            for i in 0..nrows {
                for x in 0..w {
                    let c = &t[((ya + i) * pw + pad + x) * 4..((ya + i) * pw + pad + x) * 4 + 4];
                    let (k, e) = (i * w + x, wm[(i * w + x) * 2]);
                    let (wl, wc) = (
                        if e > 0.0 { e } else { 1.0 },
                        if wm[(i * w + x) * 2 + 1] > 0.0 { wm[(i * w + x) * 2 + 1] } else { 1.0 },
                    );
                    let a = &acc[k * 4..k * 4 + 4];
                    let y = (a[0] + wl * c[0]) / (sw[k * 2] + wl);
                    let u = (a[1] + wc * c[1]) / (sw[k * 2 + 1] + wc);
                    let v = (a[2] + wc * c[2]) / (sw[k * 2 + 1] + wc);
                    let al = (a[3] + wl * c[3]) / (sw[k * 2] + wl);
                    let o = &mut rows[k * 4..k * 4 + 4];
                    o[0] = y + 2.0 * v / 3.0 + u;
                    o[1] = y - 4.0 * v / 3.0;
                    o[2] = y + 2.0 * v / 3.0 - u;
                    o[3] = al;
                }
            }
        });
        for px in out.as_chunks_mut::<4>().0.iter_mut() {
            px[3] = px[3].clamp(0.0, 1.0);
        }
        unpremul_all(&mut out, w);
        p.d = out;
    })
}

// ---------------------------------------------------------------------------------------------------------------
// Mosaic, emboss, edges, offset

/// Cells of `cell` pixels square, each its average, the grid starting at the whole picture's corner (x0, y0 is where
/// this part sits).
#[pyfunction]
#[pyo3(signature = (pixels, cell, x0=0, y0=0))]
pub fn filter_mosaic(py: Python<'_>, pixels: &Bound<'_, PyAny>, cell: i64, x0: i64, y0: i64) -> PyResult<Py<PyAny>> {
    if !(1..=10_000).contains(&cell) || x0.abs() > 1 << 40 || y0.abs() > 1 << 40 {
        return Err(bad("cell: 1 to 10000"));
    }
    run(py, pixels, move |p| {
        let (w, h) = (p.w, p.h);
        premul_all(&mut p.d, w);
        let spans = |n: usize, o: i64| -> Vec<(usize, usize)> {
            let mut v = vec![];
            let mut a = 0i64;
            while a < n as i64 {
                let k = (a + o).div_euclid(cell);
                let b = ((k + 1) * cell - o).min(n as i64);
                v.push((a as usize, b as usize));
                a = b;
            }
            v
        };
        let (xs, ys) = (spans(w, x0), spans(h, y0));
        let src = p.d.clone();
        let sh = Shared::new(&mut p.d);
        par_for(ys.len(), |bi| {
            let (ya, yb) = ys[bi];
            for &(xa, xb) in &xs {
                let mut s = [0f64; 4];
                for y in ya..yb {
                    for x in xa..xb {
                        for c in 0..4 {
                            s[c] += src[(y * w + x) * 4 + c] as f64;
                        }
                    }
                }
                let n = ((yb - ya) * (xb - xa)) as f64;
                for y in ya..yb {
                    let row = unsafe { sh.part((y * w + xa) * 4, (y * w + xb) * 4) };
                    for px in row.as_chunks_mut::<4>().0.iter_mut() {
                        for c in 0..4 {
                            px[c] = (s[c] / n) as f32;
                        }
                    }
                }
            }
        });
        unpremul_all(&mut p.d, w);
    })
}

fn luma_plane(d: &[f32]) -> Vec<f32> {
    d.as_chunks::<4>().0.iter().map(|p| 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]).collect()
}

fn bilin1(l: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let x = x.clamp(0.0, (w - 1) as f32);
    let y = y.clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (x as usize, y as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let a = l[y0 * w + x0] + (l[y0 * w + x1] - l[y0 * w + x0]) * fx;
    let b = l[y1 * w + x0] + (l[y1 * w + x1] - l[y1 * w + x0]) * fx;
    a + (b - a) * fy
}

/// Relief in grey: 0.5 + amount * (the luma `height` pixels along the light's angle minus the luma as far the other
/// way) / 2, of the colours multiplied by the alpha. The alpha stays.
#[pyfunction]
pub fn filter_emboss(py: Python<'_>, pixels: &Bound<'_, PyAny>, angle: f64, height: f64, amount: f64) -> PyResult<Py<PyAny>> {
    let angle = num(angle, -3600.0, 3600.0, "angle")?;
    let height = num(height, 0.0, 100.0, "height")? as f32;
    let amount = num(amount, 0.0, 1000.0, "amount")? as f32 / 100.0;
    run(py, pixels, move |p| {
        let (w, h) = (p.w, p.h);
        let mut m = p.d.clone();
        premul_all(&mut m, w);
        let l = luma_plane(&m);
        let (hx, hy) = (height * angle.to_radians().cos() as f32, -height * angle.to_radians().sin() as f32);
        par_rows(&mut p.d, w * 4, 0, |y0, rows| {
            for (i, row) in rows.chunks_mut(w * 4).enumerate() {
                let y = (y0 + i) as f32;
                for (x, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let x = x as f32;
                    let v = 0.5 + amount * 0.5 * (bilin1(&l, w, h, x + hx, y + hy) - bilin1(&l, w, h, x - hx, y - hy));
                    px[..3].fill(v);
                }
            }
        });
    })
}

/// Outlines: 1 minus half the Sobel gradient of each channel of the colours multiplied by the alpha. The alpha stays.
#[pyfunction]
pub fn filter_find_edges(py: Python<'_>, pixels: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    run(py, pixels, move |p| {
        let (w, h) = (p.w, p.h);
        let mut m = p.d.clone();
        premul_all(&mut m, w);
        par_rows(&mut p.d, w * 4, 0, |y0, rows| {
            for (i, row) in rows.chunks_mut(w * 4).enumerate() {
                let y = (y0 + i) as i64;
                let ry = [(y - 1).clamp(0, h as i64 - 1) as usize, y as usize, (y + 1).min(h as i64 - 1) as usize];
                for (x, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let cx = [x.saturating_sub(1), x, (x + 1).min(w - 1)];
                    for c in 0..3 {
                        let g = |yy: usize, xx: usize| m[(ry[yy] * w + cx[xx]) * 4 + c];
                        let gx = (g(0, 2) + 2.0 * g(1, 2) + g(2, 2)) - (g(0, 0) + 2.0 * g(1, 0) + g(2, 0));
                        let gy = (g(2, 0) + 2.0 * g(2, 1) + g(2, 2)) - (g(0, 0) + 2.0 * g(0, 1) + g(0, 2));
                        px[c] = 1.0 - 0.5 * (gx * gx + gy * gy).sqrt();
                    }
                }
            }
        });
    })
}

/// The picture moved dx right and dy down: what leaves one side comes in at the other (wrap) or the border repeats.
#[pyfunction]
pub fn filter_offset(py: Python<'_>, pixels: &Bound<'_, PyAny>, dx: i64, dy: i64, wrap: bool) -> PyResult<Py<PyAny>> {
    if dx.abs() > 1 << 40 || dy.abs() > 1 << 40 {
        return Err(bad("dx, dy: out of range"));
    }
    run(py, pixels, move |p| {
        let (w, h) = (p.w as i64, p.h as i64);
        let src = std::mem::take(&mut p.d);
        let mut out = vec![0f32; src.len()];
        par_rows(&mut out, p.w * 4, 0, |y0, rows| {
            for (i, row) in rows.chunks_mut(p.w * 4).enumerate() {
                let y = (y0 + i) as i64 - dy;
                let sy = if wrap { y.rem_euclid(h) } else { y.clamp(0, h - 1) } as usize;
                for (x, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let sx = x as i64 - dx;
                    let sx = if wrap { sx.rem_euclid(w) } else { sx.clamp(0, w - 1) } as usize;
                    px.copy_from_slice(&src[(sy * p.w + sx) * 4..(sy * p.w + sx) * 4 + 4]);
                }
            }
        });
        p.d = out;
    })
}

// ---------------------------------------------------------------------------------------------------------------
// Lens corrections (x0, y0 is where the part sits in the whole picture, which is `width` x `height`)

fn lens_args(width: i64, height: i64, x0: f64, y0: f64) -> PyResult<(f32, f32, f32, f32, f32)> {
    if !(1..=1 << 20).contains(&width) || !(1..=1 << 20).contains(&height) {
        return Err(bad("width, height: 1 to 1048576"));
    }
    let (x0, y0) = (num(x0, -1e7, 1e7, "x0")?, num(y0, -1e7, 1e7, "y0")?);
    let (cx, cy) = ((width - 1) as f64 / 2.0, (height - 1) as f64 / 2.0);
    let half = ((width * width + height * height) as f64).sqrt() / 2.0;
    Ok((cx as f32, cy as f32, half as f32, x0 as f32, y0 as f32))
}

/// Darkening (amount below 0) or lightening (above 0) toward the corners, from the radius `midpoint` (0 to 1, the
/// corner is 1) on, as a smoothstep. amount -1 is black in the corners.
#[pyfunction]
#[pyo3(signature = (pixels, amount, midpoint, width, height, x0=0.0, y0=0.0))]
#[allow(clippy::too_many_arguments)]
pub fn filter_vignette(
    py: Python<'_>,
    pixels: &Bound<'_, PyAny>,
    amount: f64,
    midpoint: f64,
    width: i64,
    height: i64,
    x0: f64,
    y0: f64,
) -> PyResult<Py<PyAny>> {
    let amount = num(amount, -1.0, 1.0, "amount")? as f32;
    let mid = num(midpoint, 0.0, 1.0, "midpoint")? as f32;
    let (cx, cy, half, x0, y0) = lens_args(width, height, x0, y0)?;
    run(py, pixels, move |p| {
        let w = p.w;
        par_rows(&mut p.d, w * 4, 0, |ya, rows| {
            for (i, row) in rows.chunks_mut(w * 4).enumerate() {
                let dy = (ya + i) as f32 + y0 - cy;
                for (x, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let dx = x as f32 + x0 - cx;
                    let r = (dx * dx + dy * dy).sqrt() / half;
                    let t = if mid >= 1.0 { 0.0 } else { ((r - mid) / (1.0 - mid)).clamp(0.0, 1.0) };
                    let g = 1.0 + amount * t * t * (3.0 - 2.0 * t);
                    px[0] *= g;
                    px[1] *= g;
                    px[2] *= g;
                }
            }
        });
    })
}

/// Barrel and pincushion: each pixel takes what is at (1 + k1 r^2 + k2 r^4) times its distance from the centre (r is
/// 1 in the corners), sampled bicubically (Catmull-Rom) from the colours multiplied by the alpha.
#[pyfunction]
#[pyo3(signature = (pixels, k1, k2, width, height, x0=0.0, y0=0.0))]
#[allow(clippy::too_many_arguments)]
pub fn filter_distort(
    py: Python<'_>,
    pixels: &Bound<'_, PyAny>,
    k1: f64,
    k2: f64,
    width: i64,
    height: i64,
    x0: f64,
    y0: f64,
) -> PyResult<Py<PyAny>> {
    let k1 = num(k1, -1.0, 1.0, "k1")? as f32;
    let k2 = num(k2, -1.0, 1.0, "k2")? as f32;
    let (cx, cy, half, x0, y0) = lens_args(width, height, x0, y0)?;
    run(py, pixels, move |p| {
        let (w, h) = (p.w, p.h);
        premul_all(&mut p.d, w);
        let src = std::mem::take(&mut p.d);
        let mut out = vec![0f32; src.len()];
        par_rows(&mut out, w * 4, 0, |ya, rows| {
            for (i, row) in rows.chunks_mut(w * 4).enumerate() {
                let dy = (ya + i) as f32 + y0 - cy;
                for (x, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let dx = x as f32 + x0 - cx;
                    let r2 = (dx * dx + dy * dy) / (half * half);
                    let s = (1.0 + k1 * r2 + k2 * r2 * r2).max(0.0);
                    let v = bicubic(&src, w, h, cx + dx * s - x0, cy + dy * s - y0);
                    px.copy_from_slice(&v);
                    px[3] = px[3].clamp(0.0, 1.0);
                }
            }
        });
        unpremul_all(&mut out, w);
        p.d = out;
    })
}

/// Colour fringes: red and blue are taken from places scaled about the centre by red_scale and blue_scale (1 leaves
/// the channel), green and the alpha stay. Sampled bicubically from the colours multiplied by the alpha, the colour
/// divided by the alpha taken there.
#[pyfunction]
#[pyo3(signature = (pixels, red_scale, blue_scale, width, height, x0=0.0, y0=0.0))]
#[allow(clippy::too_many_arguments)]
pub fn filter_fringe(
    py: Python<'_>,
    pixels: &Bound<'_, PyAny>,
    red_scale: f64,
    blue_scale: f64,
    width: i64,
    height: i64,
    x0: f64,
    y0: f64,
) -> PyResult<Py<PyAny>> {
    let rs = num(red_scale, 0.5, 2.0, "red_scale")? as f32;
    let bs = num(blue_scale, 0.5, 2.0, "blue_scale")? as f32;
    let (cx, cy, _, x0, y0) = lens_args(width, height, x0, y0)?;
    run(py, pixels, move |p| {
        let (w, h) = (p.w, p.h);
        let straight = p.d.clone();
        premul_all(&mut p.d, w);
        let src = std::mem::take(&mut p.d);
        let mut out = straight;
        par_rows(&mut out, w * 4, 0, |ya, rows| {
            for (i, row) in rows.chunks_mut(w * 4).enumerate() {
                let dy = (ya + i) as f32 + y0 - cy;
                for (x, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let dx = x as f32 + x0 - cx;
                    for (c, s) in [(0usize, rs), (2usize, bs)] {
                        let v = bicubic(&src, w, h, cx + dx * s - x0, cy + dy * s - y0);
                        if v[3] > 1e-4 {
                            px[c] = v[c] / v[3];
                        }
                    }
                }
            }
        });
        p.d = out;
    })
}

// ---------------------------------------------------------------------------------------------------------------
// Resizing and transforming

/// A new size: separable weights of the chosen kernel, stretched when shrinking so every source pixel counts (area:
/// the share of each source pixel the new pixel covers). Alpha-correct: the colours are multiplied by the alpha first.
#[pyfunction]
pub fn filter_resample(py: Python<'_>, pixels: &Bound<'_, PyAny>, width: i64, height: i64, how: &str) -> PyResult<Py<PyAny>> {
    let how = How::named(how).ok_or_else(|| bad("how: lanczos, bicubic, bilinear, nearest or area"))?;
    if !(1..=1 << 20).contains(&width) || !(1..=1 << 20).contains(&height) || (width * height) as usize > MOST_PIXELS {
        return Err(bad("width, height: at least 1, at most 134 million pixels"));
    }
    let (ow, oh) = (width as usize, height as usize);
    run_new(py, pixels, move |mut p| {
        premul_all(&mut p.d, p.w);
        let (ax, ay) = (axis_resize(p.w, ow, how), axis_resize(p.h, oh, how));
        let mut d = resample_axes(&p.d, p.w, p.h, 4, &ax, &ay);
        unpremul_all(&mut d, ow);
        for v in d.as_chunks_mut::<4>().0.iter_mut() {
            v[3] = v[3].clamp(0.0, 1.0);
        }
        Pic { w: ow, h: oh, kind: p.kind, d }
    })
}

fn invert3(m: &[f64; 9]) -> Option<[f64; 9]> {
    let c = [
        m[4] * m[8] - m[5] * m[7],
        m[2] * m[7] - m[1] * m[8],
        m[1] * m[5] - m[2] * m[4],
        m[5] * m[6] - m[3] * m[8],
        m[0] * m[8] - m[2] * m[6],
        m[2] * m[3] - m[0] * m[5],
        m[3] * m[7] - m[4] * m[6],
        m[1] * m[6] - m[0] * m[7],
        m[0] * m[4] - m[1] * m[3],
    ];
    let det = m[0] * c[0] + m[1] * c[3] + m[2] * c[6];
    if det.abs() < 1e-12 * m.iter().map(|v| v.abs()).fold(0.0, f64::max).powi(3).max(1e-300) {
        return None;
    }
    Some(c.map(|v| v / det))
}

fn apply3(m: &[f64; 9], x: f64, y: f64) -> Option<(f64, f64)> {
    let w = m[6] * x + m[7] * y + m[8];
    (w > 1e-9).then(|| ((m[0] * x + m[1] * y + m[2]) / w, (m[3] * x + m[4] * y + m[5]) / w))
}

/// A sample at a place between pixels, the colours multiplied by the alpha, nothing (clear) past the border.
fn sample_zero(img: &[f32], w: usize, h: usize, x: f32, y: f32, how: How) -> [f32; 4] {
    let fetch = |xx: i64, yy: i64, k: f32, o: &mut [f32; 4]| {
        if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h {
            let q = &img[(yy as usize * w + xx as usize) * 4..(yy as usize * w + xx as usize) * 4 + 4];
            for c in 0..4 {
                o[c] += k * q[c];
            }
        }
    };
    let mut o = [0f32; 4];
    match how {
        How::Nearest => fetch((x + 0.5).floor() as i64, (y + 0.5).floor() as i64, 1.0, &mut o),
        How::Bilinear | How::Area => {
            let (xf, yf) = (x.floor(), y.floor());
            let (fx, fy) = (x - xf, y - yf);
            let (xi, yi) = (xf as i64, yf as i64);
            fetch(xi, yi, (1.0 - fx) * (1.0 - fy), &mut o);
            fetch(xi + 1, yi, fx * (1.0 - fy), &mut o);
            fetch(xi, yi + 1, (1.0 - fx) * fy, &mut o);
            fetch(xi + 1, yi + 1, fx * fy, &mut o);
        }
        How::Bicubic => {
            let (xf, yf) = (x.floor(), y.floor());
            let (wx, wy) = (catmull(x - xf), catmull(y - yf));
            for (j, &b) in wy.iter().enumerate() {
                for (i, &a) in wx.iter().enumerate() {
                    fetch(xf as i64 + i as i64 - 1, yf as i64 + j as i64 - 1, a * b, &mut o);
                }
            }
        }
        How::Lanczos => {
            let (xf, yf) = (x.floor(), y.floor());
            let (fx, fy) = ((x - xf) as f64, (y - yf) as f64);
            let wx: Vec<f64> = (-2..=3).map(|k| How::Lanczos.at(k as f64 - fx)).collect();
            let wy: Vec<f64> = (-2..=3).map(|k| How::Lanczos.at(k as f64 - fy)).collect();
            let (sx, sy): (f64, f64) = (wx.iter().sum(), wy.iter().sum());
            for (j, &b) in wy.iter().enumerate() {
                for (i, &a) in wx.iter().enumerate() {
                    fetch(xf as i64 + i as i64 - 2, yf as i64 + j as i64 - 2, (a * b / (sx * sy)) as f32, &mut o);
                }
            }
        }
    }
    o
}

/// The picture moved by a 3x3 matrix (source to destination, on pixel-centre coordinates), into width x height pixels:
/// each new pixel is the average of n x n samples spread over its footprint, n from how much the picture shrinks
/// there (at most 4), after a big shrink first brings the source down by whole steps (area). Past the border is clear.
#[pyfunction]
pub fn filter_transform(
    py: Python<'_>,
    pixels: &Bound<'_, PyAny>,
    matrix: Vec<f64>,
    width: i64,
    height: i64,
    how: &str,
) -> PyResult<Py<PyAny>> {
    let how = How::named(how).ok_or_else(|| bad("how: lanczos, bicubic, bilinear, nearest or area"))?;
    if !(1..=1 << 20).contains(&width) || !(1..=1 << 20).contains(&height) || (width * height) as usize > MOST_PIXELS {
        return Err(bad("width, height: at least 1, at most 134 million pixels"));
    }
    let m: [f64; 9] = matrix.try_into().map_err(|_| bad("matrix: 9 numbers (3 x 3, row by row)"))?;
    if m.iter().any(|v| !v.is_finite() || v.abs() > 1e12) {
        return Err(bad("matrix: finite numbers"));
    }
    let inv = invert3(&m).ok_or_else(|| bad("matrix: cannot be turned round (it flattens the picture)"))?;
    let (ow, oh) = (width as usize, height as usize);
    run_new(py, pixels, move |mut p| {
        let (w, h) = (p.w, p.h);
        // how much the source shrinks: the longest of the two steps a destination pixel makes in the source
        let step = |x: f64, y: f64| -> f64 {
            let (Some(a), Some(b), Some(c)) = (apply3(&inv, x, y), apply3(&inv, x + 1.0, y), apply3(&inv, x, y + 1.0)) else {
                return 1.0;
            };
            ((b.0 - a.0).hypot(b.1 - a.1)).max((c.0 - a.0).hypot(c.1 - a.1))
        };
        let mut smax: f64 = 1.0;
        for i in 0..=6 {
            for j in 0..=6 {
                smax = smax.max(step(ow as f64 * i as f64 / 6.0, oh as f64 * j as f64 / 6.0));
            }
        }
        premul_all(&mut p.d, w);
        let k = (smax / 1.5).floor().max(1.0);
        let (mut src, mut sw, mut sh) = (std::mem::take(&mut p.d), w, h);
        let (mut kx, mut ky) = (1.0f64, 1.0f64);
        if k >= 2.0 {
            sw = ((w as f64 / k).ceil() as usize).max(1);
            sh = ((h as f64 / k).ceil() as usize).max(1);
            src = resample_axes(&src, w, h, 4, &axis_resize(w, sw, How::Area), &axis_resize(h, sh, How::Area));
            (kx, ky) = (w as f64 / sw as f64, h as f64 / sh as f64);
        }
        let to_src = |x: f64, y: f64| -> Option<(f32, f32)> {
            let (a, b) = apply3(&inv, x, y)?;
            Some((((a + 0.5) / kx - 0.5) as f32, ((b + 0.5) / ky - 0.5) as f32))
        };
        let mut out = vec![0f32; ow * oh * 4];
        par_rows(&mut out, ow * 4, 0, |y0, rows| {
            for (i, row) in rows.chunks_mut(ow * 4).enumerate() {
                let y = (y0 + i) as f64;
                for (x, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let x = x as f64;
                    let n = match (to_src(x, y), to_src(x + 1.0, y), to_src(x, y + 1.0)) {
                        (Some(a), Some(b), Some(c)) => {
                            let s = (b.0 - a.0).hypot(b.1 - a.1).max((c.0 - a.0).hypot(c.1 - a.1));
                            ((s - 0.01).ceil() as usize).clamp(1, 4)
                        }
                        _ => 1,
                    };
                    let mut s = [0f32; 4];
                    for j in 0..n {
                        for l in 0..n {
                            let (u, v) = (x + (l as f64 + 0.5) / n as f64 - 0.5, y + (j as f64 + 0.5) / n as f64 - 0.5);
                            if let Some((sx, sy)) = to_src(u, v) {
                                let q = sample_zero(&src, sw, sh, sx, sy, how);
                                for c in 0..4 {
                                    s[c] += q[c];
                                }
                            }
                        }
                    }
                    let kk = 1.0 / (n * n) as f32;
                    for c in 0..4 {
                        px[c] = s[c] * kk;
                    }
                }
            }
        });
        unpremul_all(&mut out, ow);
        for v in out.as_chunks_mut::<4>().0.iter_mut() {
            v[3] = v[3].clamp(0.0, 1.0);
        }
        Pic { w: ow, h: oh, kind: p.kind, d: out }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize) -> Vec<f32> {
        let mut s = 12345u64;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (s >> 40) as f32 / 16_777_216.0
            })
            .collect()
    }

    #[test]
    fn weights_add_up_and_reproduce_a_ramp() {
        let nodes: Vec<f64> = (-3..=4).map(|v| v as f64).collect();
        for t in [0.25, 0.5, 0.75] {
            let w = lagrange(t, &nodes);
            assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            let at: f64 = w.iter().zip(&nodes).map(|(a, b)| a * b).sum();
            assert!((at - t).abs() < 1e-12);
        }
        let ramp: Vec<f32> = (0..21).map(|i| i as f32).collect();
        let half = axis_rows(&ramp, 1, &axis_half(21));
        // away from the ends, a ramp comes through at the half-way places
        for (j, v) in half.iter().enumerate().take(8).skip(2) {
            assert!((v - ((2 * j) as f32 + 0.5)).abs() < 1e-4);
        }
    }

    #[test]
    fn the_large_gaussian_is_the_direct_one_in_a_picture_with_edges() {
        let (w, h) = (53, 41);
        let src = noise(w * h * 4);
        // a sigma just over the switch, against the weights written out for it
        let big = gaussian(src.clone(), w, h, 4, 4.5);
        let k: Vec<f32> = gauss_kernel64(4.5).into_iter().map(|v| v as f32).collect();
        let mut want = vec![0f32; src.len()];
        let r = k.len() / 2;
        let mut tmp = vec![0f32; src.len()];
        for y in 0..h {
            for x in 0..w {
                for c in 0..4 {
                    tmp[(y * w + x) * 4 + c] =
                        (0..k.len()).map(|j| k[j] * src[(y * w + (x + j).saturating_sub(r).min(w - 1)) * 4 + c]).sum();
                }
            }
        }
        for y in 0..h {
            for x in 0..w {
                for c in 0..4 {
                    want[(y * w + x) * 4 + c] =
                        (0..k.len()).map(|j| k[j] * tmp[(((y + j).saturating_sub(r)).min(h - 1) * w + x) * 4 + c]).sum();
                }
            }
        }
        let worst = big.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(worst < 2e-3, "{worst}");
    }

    #[test]
    fn the_box_blur_is_the_average_of_the_box() {
        let (w, h) = (9, 7);
        let src = noise(w * h);
        let out = box_blur(&src, w, h, 1, 2.0);
        let at = |x: i64, y: i64| src[y.clamp(0, h as i64 - 1) as usize * w + x.clamp(0, w as i64 - 1) as usize] as f64;
        for y in 0..h as i64 {
            for x in 0..w as i64 {
                let m: f64 =
                    (-2..=2).flat_map(|j| (-2..=2).map(move |i| (i, j))).map(|(i, j)| at(x + i, y + j)).sum::<f64>() / 25.0;
                assert!((out[y as usize * w + x as usize] as f64 - m).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn the_median_of_256_levels_is_the_median() {
        let (w, h, r) = (13, 11, 2);
        let plane: Vec<u16> = noise(w * h).iter().map(|v| (v * 255.0) as u16).collect();
        let mut out = vec![0u16; w * h];
        median_band_256(&plane, w, h, r, 0, &mut out);
        let mut out2 = vec![0u16; w * h];
        median_band_4096(&plane.iter().map(|&v| v << 4).collect::<Vec<_>>(), w, h, r, 0, &mut out2);
        for y in 0..h {
            for x in 0..w {
                let mut v: Vec<u16> = (0..5)
                    .flat_map(|j| (0..5).map(move |i| (i, j)))
                    .map(|(i, j)| plane[(y + j).saturating_sub(r).min(h - 1) * w + (x + i).saturating_sub(r).min(w - 1)])
                    .collect();
                v.sort();
                assert_eq!(out[y * w + x], v[12]);
                assert_eq!(out2[y * w + x] >> 4, v[12]);
            }
        }
    }

    #[test]
    fn exp_is_close() {
        for i in 0..800 {
            let x = -(i as f32) / 10.0;
            let (a, b) = (fexp(x), (x as f64).exp());
            assert!(((a as f64) - b).abs() <= 3e-5 * b + 1e-30, "{x}");
        }
    }

    #[test]
    fn the_noise_depends_on_the_place_only() {
        assert_eq!(unit(7, 3, 4, 1), unit(7, 3, 4, 1));
        assert_ne!(unit(7, 3, 4, 1), unit(7, 4, 3, 1));
        let m: f32 = (0..10000).map(|i| unit(1, i % 100, i / 100, 0)).sum::<f32>() / 10000.0;
        assert!((m - 0.5).abs() < 0.02);
    }

    #[test]
    fn a_matrix_and_its_inverse() {
        let m = [1.4, 0.2, 2.0, -0.1, 1.5, 1.0, 0.0004, 0.0003, 1.0];
        let i = invert3(&m).unwrap();
        let (x, y) = apply3(&m, 3.0, 4.0).unwrap();
        let (a, b) = apply3(&i, x, y).unwrap();
        assert!((a - 3.0).abs() < 1e-9 && (b - 4.0).abs() < 1e-9);
        assert!(invert3(&[0.0; 9]).is_none());
        assert!(invert3(&[1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 1.0, 1.0, 1.0]).is_none());
    }
}
