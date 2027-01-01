//! `pixport_native.Canvas`: the layered picture for Python. Colours go in and out as the document keeps them: uint8,
//! uint16 or float32, red, green, blue and alpha, not multiplied by the alpha.
use super::blend::{Mode, NAMES};
use super::brush::{Brush, Does, Stroke};
use super::canvas::Canvas;
use super::pool::{pool, Parts};
use super::stack::{Adjust, Kind, Layer, STEPS};
use super::tiles::{store, Buf, Depth, Plane, Rect, LEVELS, T};
use numpy::{
    Element, PyArray1, PyArray3, PyArrayMethods, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArray4,
    PyReadwriteArray3, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::sync::Arc;

const MOST: i64 = 300_000; // pixels a side, as PSB has it

type Box4 = (i64, i64, i64, i64); // x, y, width, height

#[pyclass(name = "Canvas")]
pub struct PyCanvas {
    c: Canvas,
    selection: Option<Plane>,
}

fn bad(e: impl Into<String>) -> PyErr {
    PyValueError::new_err(e.into())
}

fn mode(name: &str) -> PyResult<Mode> {
    Mode::named(name).ok_or_else(|| bad(format!("no blend mode {name:?}")))
}

fn share(v: f32, what: &str) -> PyResult<f32> {
    if (0.0..=1.0).contains(&v) {
        Ok(v)
    } else {
        Err(bad(format!("{what}: 0 to 1")))
    }
}

fn rect(x: i64, y: i64, w: i64, h: i64) -> PyResult<Rect> {
    let far = |v: i64| !(-4 * MOST..=4 * MOST).contains(&v);
    if !(1..=MOST).contains(&w) || !(1..=MOST).contains(&h) || far(x) || far(y) {
        return Err(bad("a box of at least one pixel, at most 300000 a side"));
    }
    Ok(Rect(x, y, x + w, y + h))
}

fn boxed(r: Rect) -> Option<Box4> {
    (!r.empty()).then_some((r.0, r.1, r.2 - r.0, r.3 - r.1))
}

/// Samples of the kind a tile holds.
trait Sample: Element + Copy + Default + Send + Sync {
    fn of(b: &Buf) -> &[Self];
    fn of_mut(b: &mut Buf) -> &mut [Self];
    fn made(v: f32) -> Self;
    fn fine(p: &[Self]) -> bool;
}

macro_rules! sample {
    ($t:ty, $kind:ident, $made:expr, $fine:expr) => {
        impl Sample for $t {
            fn of(b: &Buf) -> &[Self] {
                if let Buf::$kind(b) = b { b } else { unreachable!("a plane's tiles are of its depth") }
            }
            fn of_mut(b: &mut Buf) -> &mut [Self] {
                if let Buf::$kind(b) = b { b } else { unreachable!("a plane's tiles are of its depth") }
            }
            fn made(v: f32) -> Self {
                $made(v)
            }
            fn fine(p: &[Self]) -> bool {
                $fine(p)
            }
        }
    };
}
sample!(u8, U8, |v: f32| (v * 255.0 + 0.5) as u8, |_: &[u8]| true);
sample!(u16, U16, |v: f32| (v * 65535.0 + 0.5) as u16, |_: &[u16]| true);
sample!(f32, F32, |v: f32| v, |p: &[f32]| p.iter().all(|v| v.is_finite()));

/// Writes rows of samples, `wide` pixels of the plane's channels each, into box r.
fn write<S: Sample>(plane: &mut Plane, r: Rect, p: &[S]) {
    let (ch, wide) = (plane.ch, (r.2 - r.0) as usize);
    plane.change(r, &|t, tx, ty, b| {
        let t = S::of_mut(t);
        let n = (b.2 - b.0) * ch;
        for y in b.1..b.3 {
            let from = ((ty + y as i64 - r.1) as usize * wide + (tx + b.0 as i64 - r.0) as usize) * ch;
            let to = (y * T + b.0) * ch;
            t[to..to + n].copy_from_slice(&p[from..from + n]);
        }
    });
}

fn mixed<'py, S: Sample>(
    py: Python<'py>, c: &Canvas, r: Rect, level: usize, only: &[u64], to: impl Fn(f32) -> S + Send + Sync,
) -> PyResult<Bound<'py, PyAny>> {
    let a = PyArray3::<S>::zeros(py, [(r.3 - r.1) as usize, (r.2 - r.0) as usize, 4], false);
    // Safety: the array was just made and nobody else has it
    let out = unsafe { a.as_slice_mut() }.map_err(|_| bad("no room for the pixels"))?;
    py.detach(|| c.flat(r, level, only, out, to)).map_err(bad)?;
    Ok(a.into_any())
}

fn put_as<S: Sample>(py: Python<'_>, c: &mut Canvas, id: u64, mask: bool, at: (i64, i64), pixels: &Bound<'_, PyAny>) -> PyResult<()> {
    let ch = if mask { 1 } else { 4 };
    let say = || PyTypeError::new_err(format!("pixels: a C-contiguous array of rows x columns x {ch}, in the document's depth"));
    let a: PyReadonlyArray3<'_, S> = pixels.extract().map_err(|_| say())?;
    if a.shape()[2] != ch {
        return Err(say());
    }
    let r = rect(at.0, at.1, a.shape()[1] as i64, a.shape()[0] as i64)?;
    let p = a.as_slice().map_err(|_| say())?;
    if !S::fine(p) {
        return Err(bad("pixels: finite numbers"));
    }
    py.detach(|| {
        c.draw(id, mask, |q| {
            write(q, r, p);
            r
        })
    })
    .map(drop)
    .map_err(bad)
}

/// `new` in the place of `before`, by opacity and selection; colours go by their alpha.
fn instead(plane: &mut Plane, before: &Plane, new: &Plane, r: Rect, opacity: f32, selection: Option<&Plane>) {
    plane.change(r, &|t, tx, ty, b| {
        let n = b.2 - b.0;
        for y in b.1..b.3 {
            let (px, py) = (tx + b.0 as i64, ty + y as i64);
            let mut k = [[opacity; T]; 4];
            if let Some(s) = selection {
                if !s.row(0, px, py, n, &mut k) {
                    continue;
                }
                k[0][..n].iter_mut().for_each(|k| *k *= opacity);
            }
            let (mut d, mut e) = ([[0.0; T]; 4], [[0.0; T]; 4]);
            before.row(0, px, py, n, &mut d);
            new.row(0, px, py, n, &mut e);
            for i in 0..n {
                let (k, a, b) = (k[0][i], d[3][i], e[3][i]);
                if k <= 0.0 {
                    continue;
                }
                let both = if k >= 1.0 { b } else { a + (b - a) * k };
                for c in 0..3 {
                    // the new colour itself where all of it goes in: no rounding by its alpha
                    d[c][i] = if k >= 1.0 {
                        e[c][i]
                    } else if both > 0.0 {
                        (d[c][i] * a * (1.0 - k) + e[c][i] * b * k) / both
                    } else {
                        d[c][i]
                    };
                }
                d[3][i] = both;
            }
            store(t, (y * T + b.0) * 4, 4, 0, n, &d);
        }
    });
}

fn read<'py, S: Sample>(py: Python<'py>, p: &Plane, r: Rect) -> PyResult<Bound<'py, PyAny>> {
    let (w, h, ch) = ((r.2 - r.0) as usize, (r.3 - r.1) as usize, p.ch);
    let a = PyArray3::<S>::zeros(py, [h, w, ch], false);
    // Safety: the array was just made and nobody else has it
    let out = unsafe { a.as_slice_mut() }.map_err(|_| bad("no room for the pixels"))?;
    let outside = S::made(p.outside);
    py.detach(|| {
        let rows = Parts::new(out);
        pool().each(h, &|y| {
            // Safety: each y has its own row
            let line = unsafe { rows.get(y * w * ch, w * ch) };
            line.fill(outside);
            let (px, py) = (r.0 - p.at.0, r.1 + y as i64 - p.at.1);
            let side = T as i64;
            let mut x = 0;
            while x < w {
                let at = px + x as i64;
                let ix = at.rem_euclid(side) as usize;
                let n = (T - ix).min(w - x);
                if let Some(t) = p.tile(0, at.div_euclid(side), py.div_euclid(side)) {
                    let from = (py.rem_euclid(side) as usize * T + ix) * ch;
                    line[x * ch..(x + n) * ch].copy_from_slice(&S::of(t)[from..from + n * ch]);
                }
                x += n;
            }
        });
    });
    Ok(a.into_any())
}

#[pymethods]
impl PyCanvas {
    #[new]
    #[pyo3(signature = (width, height, bits=8))]
    fn new(width: i64, height: i64, bits: u32) -> PyResult<Self> {
        rect(0, 0, width, height)?;
        let depth = match bits {
            8 => Depth::U8,
            16 => Depth::U16,
            32 => Depth::F32,
            _ => return Err(bad("bits: 8, 16 or 32")),
        };
        Ok(PyCanvas { c: Canvas::new(width, height, depth), selection: None })
    }

    #[getter]
    fn width(&self) -> i64 {
        self.c.w
    }
    #[getter]
    fn height(&self) -> i64 {
        self.c.h
    }
    #[getter]
    fn bits(&self) -> u32 {
        match self.c.depth {
            Depth::U8 => 8,
            Depth::U16 => 16,
            Depth::F32 => 32,
        }
    }
    /// The blend modes: (name, Photoshop's key).
    #[staticmethod]
    fn modes() -> Vec<(&'static str, &'static str)> {
        NAMES.to_vec()
    }
    /// How many sizes the picture can be shown in: 0 is full size, each next one half of it.
    #[classattr]
    const LEVELS: usize = LEVELS;
    /// How many values a row of an adjustment's tables has.
    #[classattr]
    const TABLE: usize = STEPS + 1;

    /// Adds a layer and returns its number. kind: "pixels", "fill" (values: r, g, b, a), "group", "pass" (a group that
    /// mixes straight with what is below it), or an adjustment: "tables" (3 rows of TABLE values), "matrix" (12
    /// numbers: 3 rows of from red, from green, from blue, plus), "mapped" (a pair of those: the matrix, then the tables),
    /// "cube" (n x n x n x 3, float32, indexed by blue, green, red: any change of colour) or "hsl" (turn, saturation,
    /// lightness).
    #[pyo3(signature = (kind, values=None, *, name="", group=None, index=None))]
    fn add(&mut self, kind: &str, values: Option<Bound<'_, PyAny>>, name: &str, group: Option<u64>, index: Option<usize>) -> PyResult<u64> {
        let kind = self.kind(kind, values)?;
        let l = Layer { name: name.into(), ..self.blank(kind) };
        self.c.add(l, group, index).map_err(bad)
    }

    /// Gives a fill or adjustment layer other values (as for `add`); an adjustment may become another kind of adjustment.
    fn set_values(&mut self, id: u64, kind: &str, values: Bound<'_, PyAny>) -> PyResult<()> {
        let kind = self.kind(kind, Some(values))?;
        let fits = match (&self.c.layer(id).map_err(bad)?.kind, &kind) {
            (Kind::Fill(_), Kind::Fill(_)) => true,
            (Kind::Adjust(_), Kind::Adjust(_)) => true, // the same adjustment may need another form at other settings
            _ => false,
        };
        if !fits {
            return Err(bad("a layer stays what it is"));
        }
        self.c.change(id, false, |l| l.kind = kind).map_err(bad)
    }

    /// A copy of a layer, and of what is in it, right above it. Returns its number.
    fn copy(&mut self, id: u64) -> PyResult<u64> {
        self.c.copy(id).map_err(bad)
    }

    /// The picture becomes width x height, and everything in it moves by dx, dy. Part of a step.
    #[pyo3(signature = (width, height, dx=0, dy=0))]
    fn resize(&mut self, width: i64, height: i64, dx: i64, dy: i64) -> PyResult<()> {
        rect(dx, dy, width, height)?;
        self.c.resize(width, height, dx, dy);
        Ok(())
    }

    /// The same picture as it is now, to be read (saved, say) on another thread while this one changes. Made at once:
    /// the pixels are shared until one of the two changes. It has no steps and no selection.
    fn snapshot(&self) -> PyCanvas {
        PyCanvas { c: self.c.snapshot(), selection: None }
    }

    /// How colours are shown (an adjustment, as for `add`): a profile, or linear light. `flat` stays as it is.
    #[pyo3(signature = (kind=None, values=None))]
    fn look(&mut self, kind: Option<&str>, values: Option<Bound<'_, PyAny>>) -> PyResult<()> {
        let look = match kind.map(|k| self.kind(k, values)).transpose()? {
            None => None,
            Some(Kind::Adjust(a)) => Some(a),
            Some(_) => return Err(bad("a look is an adjustment")),
        };
        self.c.look(look);
        Ok(())
    }

    fn remove(&mut self, id: u64) -> PyResult<()> {
        self.c.remove(id).map(drop).map_err(bad)
    }

    /// Puts a layer at `index` (from the bottom, counted without it) of a group, or outermost.
    #[pyo3(signature = (id, index, group=None))]
    fn put_at(&mut self, id: u64, index: usize, group: Option<u64>) -> PyResult<()> {
        self.c.put_at(id, group, index).map_err(bad)
    }

    /// Changes a layer's settings: those given. through: a group mixes straight with what is below it.
    #[pyo3(signature = (id, *, name=None, note=None, mode=None, opacity=None, fill=None, shown=None, clipped=None, masked=None, through=None))]
    #[allow(clippy::too_many_arguments)]
    fn set(
        &mut self, id: u64, name: Option<String>, note: Option<String>, mode: Option<&str>, opacity: Option<f32>,
        fill: Option<f32>, shown: Option<bool>, clipped: Option<bool>, masked: Option<bool>, through: Option<bool>,
    ) -> PyResult<()> {
        let mode = mode.map(self::mode).transpose()?;
        let opacity = opacity.map(|v| share(v, "opacity")).transpose()?;
        let fill = fill.map(|v| share(v, "fill")).transpose()?;
        if through.is_some() && !matches!(self.c.layer(id).map_err(bad)?.kind, Kind::Group(..)) {
            return Err(bad("only a group can pass through"));
        }
        let looks = mode.is_some() || opacity.is_some() || fill.is_some() || shown.is_some() || masked.is_some();
        let shape = clipped.is_some() || through.is_some();
        let f = |l: &mut Layer| {
            l.name = name.unwrap_or(std::mem::take(&mut l.name));
            l.note = note.unwrap_or(std::mem::take(&mut l.note));
            l.mode = mode.unwrap_or(l.mode);
            l.opacity = opacity.unwrap_or(l.opacity);
            l.fill = fill.unwrap_or(l.fill);
            l.shown = shown.unwrap_or(l.shown);
            l.clipped = clipped.unwrap_or(l.clipped);
            l.masked = masked.unwrap_or(l.masked);
            if let (Some(v), Kind::Group(_, p)) = (through, &mut l.kind) {
                *p = v;
            }
        };
        if looks || shape { self.c.change(id, shape, f) } else { self.c.rename(id, f) }.map_err(bad)
    }

    /// Gives a layer a mask that is `value` all over (0 hides, 1 shows); None takes it away.
    #[pyo3(signature = (id, value=Some(1.0)))]
    fn set_mask(&mut self, id: u64, value: Option<f32>) -> PyResult<()> {
        let value = value.map(|v| share(v, "value")).transpose()?;
        let depth = self.c.depth;
        self.c.change(id, true, |l| l.mask = value.map(|v| Plane::new(depth, 1, v))).map_err(bad)
    }

    /// Moves a layer's pixels and mask.
    fn shift(&mut self, id: u64, dx: i64, dy: i64) -> PyResult<()> {
        self.c.shift(id, dx, dy).map_err(bad)
    }

    /// Writes pixels (rows x columns x 4, or x 1 for the mask) with their corner at x, y.
    #[pyo3(signature = (id, x, y, pixels, mask=false))]
    fn put(&mut self, py: Python<'_>, id: u64, x: i64, y: i64, pixels: Bound<'_, PyAny>, mask: bool) -> PyResult<()> {
        match self.c.depth {
            Depth::U8 => put_as::<u8>(py, &mut self.c, id, mask, (x, y), &pixels),
            Depth::U16 => put_as::<u16>(py, &mut self.c, id, mask, (x, y), &pixels),
            Depth::F32 => put_as::<f32>(py, &mut self.c, id, mask, (x, y), &pixels),
        }
    }

    /// Takes every pixel of a layer (or of its mask) away.
    #[pyo3(signature = (id, mask=false))]
    fn clear(&mut self, id: u64, mask: bool) -> PyResult<()> {
        self.c
            .draw(id, mask, |p| {
                let was = p.bounds();
                *p = Plane::new(p.depth, p.ch, p.outside);
                was
            })
            .map(drop)
            .map_err(bad)
    }

    /// Reads pixels (or the mask's) back.
    #[pyo3(signature = (id, x, y, width, height, mask=false))]
    #[allow(clippy::too_many_arguments)]
    fn get<'py>(&self, py: Python<'py>, id: u64, x: i64, y: i64, width: i64, height: i64, mask: bool) -> PyResult<Bound<'py, PyAny>> {
        let r = rect(x, y, width, height)?;
        let p = self.c.plane(id, mask).map_err(bad)?;
        match p.depth {
            Depth::U8 => read::<u8>(py, p, r),
            Depth::U16 => read::<u16>(py, p, r),
            Depth::F32 => read::<f32>(py, p, r),
        }
    }

    /// The box of tiles that hold something: (x, y, width, height), or None.
    #[pyo3(signature = (id, mask=false))]
    fn bounds(&self, id: u64, mask: bool) -> PyResult<Option<Box4>> {
        Ok(boxed(self.c.plane(id, mask).map_err(bad)?.bounds()))
    }

    /// The layers, bottom first: a dict each, a group's own in "layers".
    fn layers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        listed(py, &self.c.roots)
    }

    /// What is below layer `id` is kept ready from now on, as it will be changed again and again.
    #[pyo3(signature = (id=None))]
    fn work_on(&mut self, id: Option<u64>) {
        self.c.work_on(id);
    }

    /// Draws the picture from x, y (pixels of `level`: 1 is half size, 2 a quarter...) into `out`, an array of rows x
    /// columns x 4 bytes: blue, green, red, alpha, multiplied by the alpha (Qt's ARGB32_Premultiplied).
    fn show(&mut self, py: Python<'_>, level: usize, x: i64, y: i64, mut out: PyReadwriteArray3<'_, u8>) -> PyResult<()> {
        if level >= LEVELS {
            return Err(bad(format!("level: 0 to {}", LEVELS - 1)));
        }
        let (h, w, ch) = (out.shape()[0], out.shape()[1], out.shape()[2]);
        let r = rect(x, y, w as i64, h as i64)?;
        let s = [out.strides()[0], out.strides()[1], out.strides()[2]];
        if ch != 4 || s[2] != 1 || s[1] != 4 || s[0] < w as isize * 4 || s[0] % 4 != 0 {
            return Err(PyTypeError::new_err("out: a uint8 array of rows x columns x 4, each row in one piece"));
        }
        let wide = s[0] as usize;
        let start = out.as_array_mut().as_mut_ptr();
        // Safety: the array is borrowed for writing, and by its strides, checked above, its last byte is that far on
        let bytes = unsafe { std::slice::from_raw_parts_mut(start, (h - 1) * wide + w * 4) };
        let c = &mut self.c;
        py.detach(|| c.show(level, r, bytes, wide / 4));
        Ok(())
    }

    /// The picture, or just the layers of `only` (side by side), as float32: red, green, blue and alpha, not
    /// multiplied; with `own`, in the document's depth. For saving, merging and copying.
    #[pyo3(signature = (x, y, width, height, level=0, only=vec![], own=false))]
    #[allow(clippy::too_many_arguments)]
    fn flat<'py>(
        &self, py: Python<'py>, x: i64, y: i64, width: i64, height: i64, level: usize, only: Vec<u64>, own: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let r = rect(x, y, width, height)?;
        if level >= LEVELS {
            return Err(bad(format!("level: 0 to {}", LEVELS - 1)));
        }
        match self.c.depth {
            Depth::U8 if own => mixed::<u8>(py, &self.c, r, level, &only, |v| u8::made(v.clamp(0.0, 1.0))),
            Depth::U16 if own => mixed::<u16>(py, &self.c, r, level, &only, |v| u16::made(v.clamp(0.0, 1.0))),
            _ => mixed::<f32>(py, &self.c, r, level, &only, |v| v),
        }
    }

    /// What strokes reach: rows x columns, float32 0..1, its corner at x, y and nothing outside it; None: everything.
    #[pyo3(signature = (pixels=None, x=0, y=0))]
    fn select(&mut self, py: Python<'_>, pixels: Option<PyReadonlyArray2<'_, f32>>, x: i64, y: i64) -> PyResult<()> {
        let Some(a) = pixels else {
            self.selection = None;
            return Ok(());
        };
        let r = rect(x, y, a.shape()[1] as i64, a.shape()[0] as i64)?;
        let p = a.as_slice().map_err(|_| bad("pixels: C-contiguous"))?;
        if !p.iter().all(|v| (0.0..=1.0).contains(v)) {
            return Err(bad("a selection is 0 to 1"));
        }
        let mut s = Plane::new(Depth::F32, 1, 0.0);
        py.detach(|| write(&mut s, r, p));
        self.selection = Some(s);
        Ok(())
    }

    /// Starts a stroke on a layer, or on its mask. does: a blend mode's name, or "erase". clone: (layer, dx, dy): its
    /// colours are those of that layer as it is now, dx, dy away from the place painted.
    #[pyo3(signature = (id, size, colour=(0.0, 0.0, 0.0), *, hardness=0.8, opacity=1.0, flow=1.0, spacing=0.1, does="normal", mask=false, keep_alpha=false, thin=false, faint=false, clone=None))]
    #[allow(clippy::too_many_arguments)]
    fn stroke(
        &mut self, id: u64, size: f32, colour: (f32, f32, f32), hardness: f32, opacity: f32, flow: f32, spacing: f32,
        does: &str, mask: bool, keep_alpha: bool, thin: bool, faint: bool, clone: Option<(u64, i64, i64)>,
    ) -> PyResult<()> {
        if !(0.5..=20000.0).contains(&size) || !(0.01..=10.0).contains(&spacing) {
            return Err(bad("size: 0.5 to 20000 pixels; spacing: 0.01 to 10"));
        }
        let colour = [colour.0, colour.1, colour.2];
        if !colour.iter().all(|v| v.is_finite()) {
            return Err(bad("colour: finite numbers"));
        }
        let brush = Brush { size, hardness: share(hardness, "hardness")?, flow: share(flow, "flow")?, spacing, thin, faint };
        let opacity = share(opacity, "opacity")?;
        let does = if does == "erase" { Does::Erase } else { Does::Paint(mode(does)?) };
        let before = self.c.plane(id, mask).map_err(bad)?.clone();
        let mut s = Stroke::new(id, mask, brush, colour, opacity, does, keep_alpha, before);
        if let Some((from, dx, dy)) = clone {
            if mask || dx.abs() > MOST || dy.abs() > MOST {
                return Err(bad("clone: pixels of a layer, at most 300000 away"));
            }
            s.from = Some((self.c.plane(from, false).map_err(bad)?.clone(), dx, dy));
        }
        self.c.begin(s);
        Ok(())
    }

    /// Fills a box of a layer, or of its mask, as a stroke would that covers it: where the selection is.
    #[pyo3(signature = (id, colour, x, y, width, height, *, opacity=1.0, does="normal", mask=false, keep_alpha=false))]
    #[allow(clippy::too_many_arguments)]
    fn flood(
        &mut self, py: Python<'_>, id: u64, colour: (f32, f32, f32), x: i64, y: i64, width: i64, height: i64, opacity: f32,
        does: &str, mask: bool, keep_alpha: bool,
    ) -> PyResult<()> {
        let r = rect(x, y, width, height)?;
        let s = self.whole(id, [colour.0, colour.1, colour.2], opacity, does, mask, keep_alpha)?;
        let (c, sel) = (&mut self.c, self.selection.as_ref());
        py.detach(|| c.flood(s, r, sel)).map_err(bad)
    }

    /// Mixes pixels (as for `put`) into a layer where the selection is: over what is there by a blend mode, or in its
    /// place (does="replace"), as a filter's result goes.
    #[pyo3(signature = (id, x, y, pixels, *, opacity=1.0, does="normal", keep_alpha=false))]
    #[allow(clippy::too_many_arguments)]
    fn mix(&mut self, py: Python<'_>, id: u64, x: i64, y: i64, pixels: Bound<'_, PyAny>, opacity: f32, does: &str, keep_alpha: bool) -> PyResult<()> {
        // a canvas of its own takes the pixels and checks them
        let mut other = Canvas::new(1, 1, self.c.depth);
        let l = self.blank(Kind::Pixels(Plane::new(self.c.depth, 4, 0.0)));
        let from = other.add(l, None, None).map_err(bad)?;
        match self.c.depth {
            Depth::U8 => put_as::<u8>(py, &mut other, from, false, (x, y), &pixels),
            Depth::U16 => put_as::<u16>(py, &mut other, from, false, (x, y), &pixels),
            Depth::F32 => put_as::<f32>(py, &mut other, from, false, (x, y), &pixels),
        }?;
        let shape = pixels.cast::<PyUntypedArray>().map_err(|_| bad("pixels: an array"))?.shape().to_vec();
        let r = rect(x, y, shape[1] as i64, shape[0] as i64)?;
        let new = other.plane(from, false).map_err(bad)?.clone();
        if does == "replace" {
            let opacity = share(opacity, "opacity")?;
            let before = self.c.plane(id, false).map_err(bad)?.clone();
            let (c, sel) = (&mut self.c, self.selection.as_ref());
            return py.detach(|| c.draw(id, false, |p| {
                instead(p, &before, &new, r, opacity, sel);
                r
            })).map(drop).map_err(bad);
        }
        let mut s = self.whole(id, [0.0; 3], opacity, does, false, keep_alpha)?;
        s.from = Some((new, 0, 0));
        let (c, sel) = (&mut self.c, self.selection.as_ref());
        py.detach(|| c.flood(s, r, sel)).map_err(bad)
    }

    /// How much the stroke being made covers of a box: rows x columns x 1, float32, before opacity and selection.
    fn covered<'py>(&self, py: Python<'py>, x: i64, y: i64, width: i64, height: i64) -> PyResult<Bound<'py, PyAny>> {
        let r = rect(x, y, width, height)?;
        read::<f32>(py, self.c.covered().ok_or_else(|| bad("no stroke was begun"))?, r)
    }

    /// The pen goes through `points` (x, y, pressure 0..1). Returns the box that changed: (x, y, width, height).
    /// leans: how far the pen leans to the right and down on the way through them (0 upright .. 1 lying down): its mark is
    /// up to three times as long that way.
    #[pyo3(signature = (points, leans=(0.0, 0.0)))]
    fn stroke_to(&mut self, py: Python<'_>, points: Vec<(f32, f32, f32)>, leans: (f32, f32)) -> PyResult<Option<Box4>> {
        if !(leans.0.is_finite() && leans.1.is_finite()) {
            return Err(bad("leans: two finite numbers"));
        }
        if !points.iter().all(|p| p.0.abs() <= 1e6 && p.1.abs() <= 1e6 && p.2.is_finite()) {
            return Err(bad("points: finite numbers near the picture"));
        }
        let (c, s) = (&mut self.c, self.selection.as_ref());
        py.detach(|| c.stroke_to(&points, leans, s)).map(boxed).map_err(bad)
    }

    fn stroke_end(&mut self) {
        self.c.end();
    }

    /// What follows is one step for `undo`. Steps in a row with the same `same` (not empty) are one.
    #[pyo3(signature = (said, same=""))]
    fn step(&mut self, said: &str, same: &str) {
        self.c.step(said, same);
    }
    fn undo(&mut self) -> Option<String> {
        self.c.undo()
    }
    fn redo(&mut self) -> Option<String> {
        self.c.redo()
    }
    /// The names of the steps that can be undone, and of those that can be done again; the next one last.
    fn steps(&self) -> (Vec<&str>, Vec<&str>) {
        self.c.steps()
    }
    /// Forgets the oldest steps until `most` are left.
    fn keep_steps(&mut self, most: usize) {
        self.c.keep_steps(most);
    }
    /// Bytes of pixels held: (by the layers, with the undo steps).
    fn bytes(&self) -> (usize, usize) {
        self.c.bytes()
    }
}

impl PyCanvas {
    fn blank(&self, kind: Kind) -> Layer {
        Layer {
            id: 0,
            name: String::new(),
            note: String::new(),
            kind,
            mode: Mode::Normal,
            opacity: 1.0,
            fill: 1.0,
            shown: true,
            clipped: false,
            mask: None,
            masked: true,
        }
    }

    /// A stroke that will cover everything at once.
    fn whole(&self, id: u64, colour: [f32; 3], opacity: f32, does: &str, mask: bool, keep_alpha: bool) -> PyResult<Stroke> {
        if !colour.iter().all(|v| v.is_finite()) {
            return Err(bad("colour: finite numbers"));
        }
        let does = if does == "erase" { Does::Erase } else { Does::Paint(mode(does)?) };
        let before = self.c.plane(id, mask).map_err(bad)?.clone();
        let brush = Brush { size: 1.0, hardness: 1.0, flow: 1.0, spacing: 1.0, thin: false, faint: false };
        Ok(Stroke::new(id, mask, brush, colour, share(opacity, "opacity")?, does, keep_alpha, before))
    }

    fn kind(&self, kind: &str, values: Option<Bound<'_, PyAny>>) -> PyResult<Kind> {
        let need = || values.as_ref().ok_or_else(|| bad(format!("{kind} needs its values")));
        let finite = |v: &[f32]| if v.iter().all(|x| x.is_finite()) { Ok(()) } else { Err(bad(format!("{kind}: finite numbers"))) };
        Ok(match kind {
            "pixels" => Kind::Pixels(Plane::new(self.c.depth, 4, 0.0)),
            "fill" => {
                let c: [f32; 4] = need()?.extract()?;
                finite(&c)?;
                share(c[3], "alpha")?;
                Kind::Fill(c)
            }
            "group" | "pass" => Kind::Group(vec![], kind == "pass"),
            "matrix" => {
                let m: [f32; 12] = need()?.extract()?;
                finite(&m)?;
                Kind::Adjust(Adjust::Matrix(m))
            }
            "hsl" => {
                let (h, s, l): (f32, f32, f32) = need()?.extract()?;
                finite(&[h, s, l])?;
                if s.abs() > 1.0 || l.abs() > 1.0 {
                    return Err(bad("hsl: saturation and lightness from -1 to 1"));
                }
                Kind::Adjust(Adjust::Hsl(h, s, l))
            }
            "mapped" => {
                let (m, t): (Bound<'_, PyAny>, Bound<'_, PyAny>) = need()?.extract()?;
                let (Kind::Adjust(Adjust::Matrix(m)), Kind::Adjust(Adjust::Tables(t))) =
                    (self.kind("matrix", Some(m))?, self.kind("tables", Some(t))?)
                else {
                    unreachable!()
                };
                Kind::Adjust(Adjust::Mapped(m, t))
            }
            "cube" => {
                let say = || bad("cube: n x n x n x 3, float32, C-contiguous, n from 2 to 129");
                let a: PyReadonlyArray4<'_, f32> = need()?.extract().map_err(|_| say())?;
                let (s, v) = (a.shape(), a.as_slice().map_err(|_| say())?);
                if s != [s[0], s[0], s[0], 3] || !(2..=129).contains(&s[0]) {
                    return Err(say());
                }
                finite(v)?;
                Kind::Adjust(Adjust::Cube(s[0], Arc::new(v.as_chunks::<3>().0.to_vec())))
            }
            "tables" => {
                let mut rows: Vec<Vec<f32>> = vec![];
                for r in need()?.try_iter()? {
                    let r = r?;
                    let row = match r.cast::<PyArray1<f32>>() {
                        Ok(a) => a.readonly().as_array().to_vec(),
                        Err(_) => r.extract()?,
                    };
                    finite(&row)?;
                    rows.push(row);
                }
                let t = <[Vec<f32>; 3]>::try_from(rows).ok().filter(|t| t.iter().all(|r| r.len() == STEPS + 1));
                Kind::Adjust(Adjust::Tables(Arc::new(t.ok_or_else(|| bad(format!("tables: 3 rows of {} values", STEPS + 1)))?)))
            }
            _ => return Err(bad(format!("no kind of layer {kind:?}"))),
        })
    }
}

fn listed<'py>(py: Python<'py>, nodes: &[Arc<Layer>]) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for l in nodes {
        let d = PyDict::new(py);
        let kind = match &l.kind {
            Kind::Pixels(p) => {
                d.set_item("at", p.at)?;
                d.set_item("stamp", p.stamp)?;
                "pixels"
            }
            Kind::Fill(c) => {
                d.set_item("values", c.to_vec())?;
                "fill"
            }
            Kind::Adjust(Adjust::Tables(t)) => {
                d.set_item("values", t.iter().map(|r| PyArray1::from_slice(py, r)).collect::<Vec<_>>())?;
                "tables"
            }
            Kind::Adjust(Adjust::Matrix(m)) => {
                d.set_item("values", m.to_vec())?;
                "matrix"
            }
            // what these two were given isn't handed back: they are made from settings the caller keeps (see `note`)
            Kind::Adjust(Adjust::Mapped(..)) => "mapped",
            Kind::Adjust(Adjust::Cube(..)) => "cube",
            Kind::Adjust(Adjust::Hsl(h, s, v)) => {
                d.set_item("values", vec![*h, *s, *v])?;
                "hsl"
            }
            Kind::Group(inner, through) => {
                d.set_item("layers", listed(py, inner)?)?;
                if *through { "pass" } else { "group" }
            }
        };
        d.set_item("id", l.id)?;
        d.set_item("kind", kind)?;
        d.set_item("name", &l.name)?;
        d.set_item("note", &l.note)?;
        d.set_item("mode", l.mode.name())?;
        d.set_item("opacity", l.opacity)?;
        d.set_item("fill", l.fill)?;
        d.set_item("shown", l.shown)?;
        d.set_item("clipped", l.clipped)?;
        d.set_item("mask", l.mask.is_some())?;
        if let Some(m) = &l.mask {
            d.set_item("mask_at", m.at)?;
            d.set_item("mask_outside", m.outside)?;
            d.set_item("mask_stamp", m.stamp)?;
        }
        d.set_item("masked", l.masked)?;
        out.append(d)?;
    }
    Ok(out)
}
