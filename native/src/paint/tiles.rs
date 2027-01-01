//! A layer's pixels or a mask, as sparse tiles with smaller levels.
//!
//! Level 0 holds the pixels; level n is half as wide and high as n - 1 and made from it when first asked for. Colours are
//! stored as they are in files, not multiplied by their alpha, and averaged weighted by it.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};

pub const T: usize = 256;
pub const LEVELS: usize = 8;
const SIDE: i64 = T as i64;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Depth {
    U8,
    U16,
    F32,
}

/// A tile's samples, rows of pixels of 4 (or, in a mask, 1) samples.
#[derive(Clone)]
pub enum Buf {
    U8(Vec<u8>),
    U16(Vec<u16>),
    F32(Vec<f32>),
}

/// x0, y0, x1, y1 (the last two just outside); empty when x0 >= x1 or y0 >= y1.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Rect(pub i64, pub i64, pub i64, pub i64);

impl Rect {
    pub fn empty(&self) -> bool {
        self.0 >= self.2 || self.1 >= self.3
    }
    pub fn and(&self, o: &Rect) -> Rect {
        Rect(self.0.max(o.0), self.1.max(o.1), self.2.min(o.2), self.3.min(o.3))
    }
    pub fn or(&self, o: &Rect) -> Rect {
        if self.empty() {
            *o
        } else if o.empty() {
            *self
        } else {
            Rect(self.0.min(o.0), self.1.min(o.1), self.2.max(o.2), self.3.max(o.3))
        }
    }
    pub fn moved(&self, dx: i64, dy: i64) -> Rect {
        Rect(self.0 + dx, self.1 + dy, self.2 + dx, self.3 + dy)
    }
    /// The pixels of `level` this touches.
    pub fn at_level(&self, level: usize) -> Rect {
        if self.empty() {
            return *self;
        }
        Rect(self.0 >> level, self.1 >> level, ((self.2 - 1) >> level) + 1, ((self.3 - 1) >> level) + 1)
    }
    /// The tiles this touches.
    fn tiles(&self) -> Rect {
        self.at_level(T.trailing_zeros() as usize)
    }
}

/// Part of a tile: x0, y0, x1, y1 from its corner.
pub type Part = (usize, usize, usize, usize);
/// What changes a tile: `f(tile, x, y, part)`.
type Changer<'a> = dyn Fn(&mut Buf, i64, i64, Part) + Sync + 'a;

pub fn to_f32(v: &Buf, i: usize) -> f32 {
    match v {
        Buf::U8(p) => p[i] as f32 * (1.0 / 255.0),
        Buf::U16(p) => p[i] as f32 * (1.0 / 65535.0),
        Buf::F32(p) => p[i],
    }
}

impl Buf {
    pub fn filled(depth: Depth, n: usize, v: f32) -> Buf {
        match depth {
            Depth::U8 => Buf::U8(vec![(v * 255.0 + 0.5) as u8; n]),
            Depth::U16 => Buf::U16(vec![(v * 65535.0 + 0.5) as u16; n]),
            Depth::F32 => Buf::F32(vec![v; n]),
        }
    }
    #[inline(always)]
    pub fn set(&mut self, i: usize, v: f32) {
        match self {
            Buf::U8(p) => p[i] = (v * 255.0 + 0.5) as u8,
            Buf::U16(p) => p[i] = (v * 65535.0 + 0.5) as u16,
            Buf::F32(p) => p[i] = v,
        }
    }
    pub fn bytes(&self) -> usize {
        match self {
            Buf::U8(p) => p.len(),
            Buf::U16(p) => p.len() * 2,
            Buf::F32(p) => p.len() * 4,
        }
    }
}

type Slot = OnceLock<Option<Arc<Buf>>>;

/// The tiles of one level: x0, y0 is the first tile, `wide` how many lie beside it.
#[derive(Clone, Default)]
struct Grid {
    x0: i64,
    y0: i64,
    wide: i64,
    high: i64,
    slots: Vec<Slot>,
}

impl Grid {
    fn index(&self, tx: i64, ty: i64) -> Option<usize> {
        let (x, y) = (tx - self.x0, ty - self.y0);
        (x >= 0 && y >= 0 && x < self.wide && y < self.high).then(|| (y * self.wide + x) as usize)
    }
    /// Makes room for tiles `r`; new ones hold nothing at level 0 and are not known yet above it.
    fn grow(&mut self, r: &Rect, known: bool) {
        let now = Rect(self.x0, self.y0, self.x0 + self.wide, self.y0 + self.high);
        let all = now.or(r);
        if all == now {
            return;
        }
        let mut g = Grid { x0: all.0, y0: all.1, wide: all.2 - all.0, high: all.3 - all.1, slots: vec![] };
        g.slots = (0..g.wide * g.high)
            .map(|i| match self.index(g.x0 + i % g.wide, g.y0 + i / g.wide) {
                Some(j) => std::mem::take(&mut self.slots[j]),
                None if known => Slot::from(None),
                None => Slot::new(),
            })
            .collect();
        *self = g;
    }
}

#[derive(Clone)]
pub struct Plane {
    pub depth: Depth,
    pub ch: usize,
    /// Where the plane's 0, 0 lies in the document: moving a layer changes nothing else.
    pub at: (i64, i64),
    /// What is read where there is no tile (a mask may be white outside; a layer is clear).
    pub outside: f32,
    /// Another number after every change of the pixels, the same one when undone; moving the plane leaves it.
    pub stamp: u64,
    levels: Vec<Grid>,
}

fn new_stamp() -> u64 {
    static LAST: AtomicU64 = AtomicU64::new(0);
    LAST.fetch_add(1, Relaxed) + 1
}

impl Plane {
    pub fn new(depth: Depth, ch: usize, outside: f32) -> Plane {
        Plane { depth, ch, at: (0, 0), outside, stamp: new_stamp(), levels: vec![Grid::default(); LEVELS] }
    }

    #[cfg(test)]
    pub fn tiles(&self) -> usize {
        self.levels[0].slots.iter().filter(|s| matches!(s.get(), Some(Some(_)))).count()
    }

    /// The box of tiles that hold something, in the document.
    pub fn bounds(&self) -> Rect {
        let g = &self.levels[0];
        let mut r = Rect(0, 0, 0, 0);
        for (i, s) in g.slots.iter().enumerate() {
            if matches!(s.get(), Some(Some(_))) {
                let (x, y) = ((g.x0 + i as i64 % g.wide) * SIDE, (g.y0 + i as i64 / g.wide) * SIDE);
                r = r.or(&Rect(x, y, x + SIDE, y + SIDE));
            }
        }
        r.moved(self.at.0, self.at.1)
    }

    /// Tile tx, ty of a level, made from the level below when it is new. None: nothing there.
    pub fn tile(&self, level: usize, tx: i64, ty: i64) -> Option<&Arc<Buf>> {
        let g = &self.levels[level];
        let i = g.index(tx, ty)?;
        g.slots[i].get_or_init(|| if level == 0 { None } else { self.shrunk(level, tx, ty) }).as_ref()
    }

    /// Gives `f` the tiles that box `r` of a level (its pixels, in the document) needs and that are not made yet.
    pub fn missing(&self, level: usize, r: &Rect, f: &mut dyn FnMut(i64, i64)) {
        let ts = r.moved(-(self.at.0 >> level), -(self.at.1 >> level)).tiles();
        let g = &self.levels[level];
        let ts = ts.and(&Rect(g.x0, g.y0, g.x0 + g.wide, g.y0 + g.high));
        for ty in ts.1..ts.3 {
            for tx in ts.0..ts.2 {
                if g.index(tx, ty).is_some_and(|i| g.slots[i].get().is_none()) {
                    f(tx, ty);
                }
            }
        }
    }

    fn shrunk(&self, level: usize, tx: i64, ty: i64) -> Option<Arc<Buf>> {
        let four = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(qx, qy)| self.tile(level - 1, tx * 2 + qx, ty * 2 + qy));
        if four.iter().all(|t| t.is_none()) {
            return None;
        }
        let mut out = Buf::filled(self.depth, T * T * self.ch, self.outside);
        for (k, t) in four.iter().enumerate() {
            if let Some(t) = t {
                half(t, &mut out, self.ch, (k % 2) * T / 2, (k / 2) * T / 2, (0, 0, T / 2, T / 2));
            }
        }
        Some(Arc::new(out))
    }

    /// Changes the pixels of `r` (in the document): `f(tile, x, y, box)` gets each tile it touches, where the tile's
    /// first pixel lies in the document, and the part of r in it (from the tile's own corner). Smaller levels that
    /// are there follow.
    pub fn change(&mut self, r: Rect, f: &Changer) {
        self.change_in(&[r], f);
    }

    /// The same for several boxes, which may lie over each other: each tile is changed once, in the smallest box that
    /// holds its part of all of them, and a tile that none of them touches is left alone.
    pub fn change_in(&mut self, boxes: &[Rect], f: &Changer) {
        let boxes: Vec<Rect> = boxes.iter().filter(|r| !r.empty()).map(|r| r.moved(-self.at.0, -self.at.1)).collect();
        let r = boxes.iter().fold(Rect(0, 0, 0, 0), |a, b| a.or(b));
        if r.empty() {
            return;
        }
        self.stamp = new_stamp();
        let ts = r.tiles();
        let wide = (ts.2 - ts.0) as usize;
        let mut parts = vec![Rect(0, 0, 0, 0); wide * (ts.3 - ts.1) as usize];
        for b in &boxes {
            let t = b.tiles();
            for ty in t.1..t.3 {
                for tx in t.0..t.2 {
                    let p = &mut parts[(ty - ts.1) as usize * wide + (tx - ts.0) as usize];
                    *p = p.or(&b.and(&Rect(tx * SIDE, ty * SIDE, (tx + 1) * SIDE, (ty + 1) * SIDE)));
                }
            }
        }
        for (level, g) in self.levels.iter_mut().enumerate() {
            g.grow(&r.at_level(level).tiles(), level == 0);
        }
        let (depth, ch, outside, at) = (self.depth, self.ch, self.outside, self.at);
        let g = &mut self.levels[0];
        let mut work: Vec<(i64, i64, Rect, Option<Arc<Buf>>)> = vec![];
        for (k, r) in parts.into_iter().enumerate().filter(|(_, r)| !r.empty()) {
            let (tx, ty) = (ts.0 + (k % wide) as i64, ts.1 + (k / wide) as i64);
            let i = g.index(tx, ty).unwrap();
            work.push((tx, ty, r, g.slots[i].take().flatten()));
        }
        let n = work.len();
        let parts = super::pool::Parts::new(&mut work);
        super::pool::pool().each(n, &|k| {
            let w = unsafe { &mut parts.get(k, 1)[0] };
            let t = w.3.get_or_insert_with(|| Arc::new(Buf::filled(depth, T * T * ch, outside)));
            let (x, y) = (w.0 * SIDE, w.1 * SIDE);
            let part = w.2.moved(-x, -y);
            f(Arc::make_mut(t), x + at.0, y + at.1, (part.0 as usize, part.1 as usize, part.2 as usize, part.3 as usize));
        });
        let mut done = vec![];
        for (tx, ty, r, t) in work {
            let i = g.index(tx, ty).unwrap();
            let _ = g.slots[i].set(t);
            done.push(r);
        }
        done.into_iter().for_each(|r| self.follow(r));
    }

    /// Brings the smaller levels that are there up to date after level 0 changed in `r` (the plane's own pixels).
    fn follow(&mut self, r: Rect) {
        for level in 1..LEVELS {
            let a = r.at_level(level);
            let ts = a.tiles();
            let mut any = false;
            for ty in ts.1..ts.3 {
                for tx in ts.0..ts.2 {
                    let i = self.levels[level].index(tx, ty).unwrap();
                    let Some(was) = self.levels[level].slots[i].take() else { continue }; // not asked for yet
                    any = true;
                    let mut t = was.unwrap_or_else(|| Arc::new(Buf::filled(self.depth, T * T * self.ch, self.outside)));
                    let out = Arc::make_mut(&mut t);
                    for (qx, qy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let (x, y) = (tx * SIDE + qx * SIDE / 2, ty * SIDE + qy * SIDE / 2);
                        let p = a.and(&Rect(x, y, x + SIDE / 2, y + SIDE / 2)).moved(-x, -y);
                        if p.empty() {
                            continue;
                        }
                        if let Some(b) = self.tile(level - 1, tx * 2 + qx, ty * 2 + qy) {
                            let p = (p.0 as usize, p.1 as usize, p.2 as usize, p.3 as usize);
                            half(b, out, self.ch, qx as usize * T / 2, qy as usize * T / 2, p);
                        }
                    }
                    let _ = self.levels[level].slots[i].set(Some(t));
                }
            }
            if !any {
                // a level that nobody has asked for has none above it either, at least here
                for up in level + 1..LEVELS {
                    let ts = r.at_level(up).tiles();
                    for ty in ts.1..ts.3 {
                        for tx in ts.0..ts.2 {
                            let i = self.levels[up].index(tx, ty).unwrap();
                            self.levels[up].slots[i].take();
                        }
                    }
                }
                return;
            }
        }
    }

    /// `n` pixels from x, y of a level of the document, into out's first `ch` rows. False: nothing there (out is then
    /// not written).
    pub fn row(&self, level: usize, x: i64, y: i64, n: usize, out: &mut [[f32; T]; 4]) -> bool {
        let (px, py) = (x - (self.at.0 >> level), y - (self.at.1 >> level));
        let (ty, iy) = (py.div_euclid(SIDE), py.rem_euclid(SIDE) as usize);
        let mut any = false;
        let mut done = 0;
        while done < n {
            let at = px + done as i64;
            let (tx, ix) = (at.div_euclid(SIDE), at.rem_euclid(SIDE) as usize);
            let m = (T - ix).min(n - done);
            match self.tile(level, tx, ty) {
                Some(t) => {
                    if !any {
                        any = true;
                        out[..self.ch].iter_mut().for_each(|c| c[..done].fill(self.outside));
                    }
                    load(t, (iy * T + ix) * self.ch, self.ch, done, m, out);
                }
                None if any => out[..self.ch].iter_mut().for_each(|c| c[done..done + m].fill(self.outside)),
                None => {}
            }
            done += m;
        }
        any
    }

    pub fn each_tile<'a>(&'a self, f: &mut dyn FnMut(&'a Arc<Buf>)) {
        self.levels.iter().flat_map(|g| &g.slots).filter_map(|s| s.get()?.as_ref()).for_each(f);
    }

    /// The box in which two planes hold different tiles; None when all of it may differ.
    pub fn unlike(&self, o: &Plane) -> Option<Rect> {
        if self.at != o.at || self.outside != o.outside {
            return None;
        }
        let of = |p: &Plane| Rect(p.levels[0].x0, p.levels[0].y0, p.levels[0].x0 + p.levels[0].wide, p.levels[0].y0 + p.levels[0].high);
        let all = of(self).or(&of(o));
        let mut r = Rect(0, 0, 0, 0);
        for ty in all.1..all.3 {
            for tx in all.0..all.2 {
                let same = match (self.tile(0, tx, ty), o.tile(0, tx, ty)) {
                    (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                    (None, None) => true,
                    _ => false,
                };
                if !same {
                    r = r.or(&Rect(tx * SIDE, ty * SIDE, tx * SIDE + SIDE, ty * SIDE + SIDE));
                }
            }
        }
        Some(r.moved(self.at.0, self.at.1))
    }

    /// Drops tiles of `r` that hold only what is read without them (an eraser leaves them).
    pub fn tidy(&mut self, r: Rect) {
        let ts = r.moved(-self.at.0, -self.at.1).tiles();
        let (ch, outside) = (self.ch, self.outside);
        for ty in ts.1..ts.3 {
            for tx in ts.0..ts.2 {
                let Some(i) = self.levels[0].index(tx, ty) else { continue };
                let blank = match self.levels[0].slots[i].get() {
                    Some(Some(t)) => (0..T * T).all(|k| to_f32(t, k * ch + ch - 1) == outside),
                    _ => false,
                };
                if blank {
                    self.levels[0].slots[i] = Slot::from(None);
                }
            }
        }
    }
}

simd! {
/// `m` pixels of a tile from sample `from` on, into out from column `at` on.
fn load(t: &Buf, from: usize, ch: usize, at: usize, m: usize, out: &mut [[f32; T]; 4]) {
    #[inline(always)]
    fn go<S: Copy>(p: &[S], ch: usize, at: usize, m: usize, out: &mut [[f32; T]; 4], f: impl Fn(S) -> f32) {
        if ch == 1 {
            for (o, v) in out[0][at..at + m].iter_mut().zip(p) {
                *o = f(*v);
            }
            return;
        }
        let [r, g, b, a] = out;
        let (r, g, b, a) = (&mut r[at..at + m], &mut g[at..at + m], &mut b[at..at + m], &mut a[at..at + m]);
        for (i, q) in p.as_chunks::<4>().0.iter().enumerate() {
            r[i] = f(q[0]);
            g[i] = f(q[1]);
            b[i] = f(q[2]);
            a[i] = f(q[3]);
        }
    }
    match t {
        Buf::U8(p) => go(&p[from..from + m * ch], ch, at, m, out, |v| v as f32 * (1.0 / 255.0)),
        Buf::U16(p) => go(&p[from..from + m * ch], ch, at, m, out, |v| v as f32 * (1.0 / 65535.0)),
        Buf::F32(p) => go(&p[from..from + m * ch], ch, at, m, out, |v| v),
    }
}
}

simd! {
/// The other way: columns at..at + m of `row` into a tile from sample `from` on.
pub fn store(t: &mut Buf, from: usize, ch: usize, at: usize, m: usize, row: &[[f32; T]; 4]) {
    #[inline(always)]
    fn go<S: Copy>(p: &mut [S], ch: usize, at: usize, m: usize, row: &[[f32; T]; 4], f: impl Fn(f32) -> S) {
        if ch == 1 {
            for (o, v) in p.iter_mut().zip(&row[0][at..at + m]) {
                *o = f(*v);
            }
            return;
        }
        let [r, g, b, a] = row;
        let (r, g, b, a) = (&r[at..at + m], &g[at..at + m], &b[at..at + m], &a[at..at + m]);
        for (i, q) in p.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            q[0] = f(r[i]);
            q[1] = f(g[i]);
            q[2] = f(b[i]);
            q[3] = f(a[i]);
        }
    }
    let part = from..from + m * ch;
    match t {
        Buf::U8(p) => go(&mut p[part], ch, at, m, row, |v| (v * 255.0 + 0.5) as u8),
        Buf::U16(p) => go(&mut p[part], ch, at, m, row, |v| (v * 65535.0 + 0.5) as u16),
        Buf::F32(p) => go(&mut p[part], ch, at, m, row, |v| v),
    }
}
}

/// The part (x0, y0, x1, y1, in pixels of the half) of tile `p` at half its size, into `out` from ox, oy on.
fn half(p: &Buf, out: &mut Buf, ch: usize, ox: usize, oy: usize, part: Part) {
    for y in part.1..part.3 {
        for x in part.0..part.2 {
            let i = (y * 2 * T + x * 2) * ch;
            let four = [i, i + ch, i + T * ch, i + T * ch + ch];
            let o = ((oy + y) * T + ox + x) * ch;
            match (p, &mut *out) {
                (Buf::U8(p), Buf::U8(out)) => {
                    if ch == 1 {
                        out[o] = ((four.iter().map(|&i| p[i] as u32).sum::<u32>() + 2) / 4) as u8;
                        continue;
                    }
                    let a: u32 = four.iter().map(|&i| p[i + 3] as u32).sum();
                    for c in 0..3 {
                        let v: u32 = four.iter().map(|&i| p[i + c] as u32 * p[i + 3] as u32).sum();
                        out[o + c] = (v + a / 2).checked_div(a).unwrap_or(0) as u8;
                    }
                    out[o + 3] = ((a + 2) / 4) as u8;
                }
                (p, out) => {
                    if ch == 1 {
                        out.set(o, four.iter().map(|&i| to_f32(p, i)).sum::<f32>() / 4.0);
                        continue;
                    }
                    let a: f32 = four.iter().map(|&i| to_f32(p, i + 3)).sum();
                    for c in 0..3 {
                        let v: f32 = four.iter().map(|&i| to_f32(p, i + c) * to_f32(p, i + 3)).sum();
                        out.set(o + c, if a == 0.0 { 0.0 } else { v / a });
                    }
                    out.set(o + 3, a / 4.0);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot(p: &mut Plane, x: i64, y: i64, v: [f32; 4]) {
        p.change(Rect(x, y, x + 1, y + 1), &|t, _, _, b| (0..4).for_each(|c| t.set((b.1 * T + b.0) * 4 + c, v[c])));
    }
    fn pixel(p: &Plane, level: usize, x: i64, y: i64) -> [f32; 4] {
        let mut out = [[0.0; T]; 4];
        p.row(level, x, y, 1, &mut out);
        [out[0][0], out[1][0], out[2][0], out[3][0]]
    }

    #[test]
    fn pixels_land_where_they_are_put_also_left_of_zero() {
        for depth in [Depth::U8, Depth::U16, Depth::F32] {
            let mut p = Plane::new(depth, 4, 0.0);
            p.at = (5, -300);
            for (i, (x, y)) in [(0, 0), (-1, -1), (255, 256), (-700, 900), (1000, -301)].into_iter().enumerate() {
                let v = [0.2 * i as f32, 1.0, 0.0, 1.0];
                dot(&mut p, x, y, v);
                let got = pixel(&p, 0, x, y);
                assert!((0..4).all(|c| (got[c] - v[c]).abs() < 0.003), "{depth:?} {x} {y} {got:?}");
                assert_eq!(pixel(&p, 0, x + 1, y)[3], 0.0);
            }
            assert_eq!(p.tiles(), 4); // two share one
        }
    }

    #[test]
    fn boxes_that_lie_over_each_other_change_each_tile_once_and_no_other() {
        let side = SIDE;
        let boxes = [Rect(10, 10, 60, 40), Rect(50, 30, 90, 80), Rect(0, 0, 0, 0), Rect(3 * side - 5, 2 * side + 7, 3 * side + 5, 2 * side + 9)];
        let mut p = Plane::new(Depth::F32, 1, 0.0);
        p.tile(2, 0, 0); // a smaller level that has to follow
        let seen = std::sync::Mutex::new(vec![]);
        p.change_in(&boxes, &|t, x, y, b| {
            seen.lock().unwrap().push((x, y, b));
            (b.1..b.3).for_each(|iy| (b.0..b.2).for_each(|ix| t.set(iy * T + ix, 1.0)));
        });
        let mut seen = seen.into_inner().unwrap();
        seen.sort();
        let t = T;
        assert_eq!(seen, [(0, 0, (10, 10, 90, 80)), (2 * side, 2 * side, (t - 5, 7, t, 9)), (3 * side, 2 * side, (0, 7, 5, 9))]);
        assert_eq!(p.tiles(), 3);
        let mut out = [[0.0; T]; 4];
        assert!(p.row(2, 0, 10, T, &mut out) && out[0][5] == 1.0 && out[0][30] == 0.0);
    }

    #[test]
    fn a_changed_box_gives_the_levels_a_fresh_plane_has() {
        for depth in [Depth::U8, Depth::U16, Depth::F32] {
            let paint = |p: &mut Plane, r: Rect, seed: i64| {
                p.change(r, &|t, x, y, b| {
                    for iy in b.1..b.3 {
                        for ix in b.0..b.2 {
                            for c in 0..4 {
                                let v = (x + ix as i64) * 31 + (y + iy as i64) * 17 + c as i64 * 5 + seed;
                                t.set((iy * T + ix) * 4 + c, v.rem_euclid(97) as f32 / 96.0);
                            }
                        }
                    }
                })
            };
            let boxes = [Rect(-40, 10, 700, 600), Rect(100, 100, 103, 101), Rect(255, 255, 513, 258), Rect(-300, -300, -290, 0), Rect(1400, 900, 1500, 905)];
            let mut kept = Plane::new(depth, 4, 0.0);
            let mut fresh = Plane::new(depth, 4, 0.0);
            for (i, r) in boxes.into_iter().enumerate() {
                paint(&mut kept, r, i as i64);
                for level in [3, 5] {
                    kept.tile(level, 0, 0); // asked for, so later boxes have to bring it along
                    kept.tile(level, -1, -1);
                }
                paint(&mut fresh, r, i as i64);
            }
            for level in 0..LEVELS {
                for y in (-310i64 >> level)..=(910 >> level) {
                    for x in (-310i64 >> level)..=(1510 >> level) {
                        assert_eq!(pixel(&kept, level, x, y), pixel(&fresh, level, x, y), "{depth:?} {level} {x} {y}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_copy_shares_its_tiles_until_one_is_written() {
        let mut p = Plane::new(Depth::U8, 4, 0.0);
        (0..4).for_each(|i| dot(&mut p, i * 256, 0, [1.0; 4]));
        let q = p.clone();
        dot(&mut p, 0, 0, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(pixel(&q, 0, 0, 0), [1.0; 4]);
        let same = |tx| Arc::ptr_eq(p.tile(0, tx, 0).unwrap(), q.tile(0, tx, 0).unwrap());
        assert!(!same(0) && same(1) && same(2) && same(3));
    }

    #[test]
    fn colours_shrink_by_their_alpha_and_masks_keep_their_outside() {
        let mut p = Plane::new(Depth::U8, 4, 0.0);
        dot(&mut p, 0, 0, [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(pixel(&p, 1, 0, 0), [1.0, 0.0, 0.0, 64.0 / 255.0]); // red, not dark red
        let mut m = Plane::new(Depth::U8, 1, 1.0);
        m.change(Rect(0, 0, 2, 2), &|t, _, _, _| (0..2).for_each(|i| (0..2).for_each(|j| t.set(j * T + i, 0.0))));
        let mut out = [[9.0; T]; 4];
        assert!(m.row(1, -2, 0, 4, &mut out));
        assert_eq!(out[0][..4], [1.0, 1.0, 0.0, 1.0]);
        assert!(!m.row(0, 5000, 0, 4, &mut out));
    }
}
