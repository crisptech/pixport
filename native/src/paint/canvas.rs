//! The document: its layers, what was done to them, and the view that follows.
use super::brush::{Does, Stroke};
use super::pool::{pool, Parts};
use super::stack::{at_path, cut_path, find, mix, planes, Adjust, At, Kind, Layer};
use super::tiles::{Depth, Plane, Rect, LEVELS, T};
use super::view::View;
use std::sync::Arc;

type Layers = Vec<Arc<Layer>>;

struct Step {
    said: String,
    before: Layers,
    size: (i64, i64),
}

pub struct Canvas {
    pub w: i64,
    pub h: i64,
    pub depth: Depth,
    pub roots: Layers,
    done: Vec<Step>,
    undone: Vec<Step>,
    same: String, // a drag's steps are one: what they have in common
    view: View,
    working: Option<u64>,
    stroke: Option<Stroke>,
    last_id: u64,
    look: Option<Adjust>,
}

pub type Res<X> = Result<X, String>;

impl Canvas {
    pub fn new(w: i64, h: i64, depth: Depth) -> Canvas {
        Canvas {
            w, h, depth,
            roots: vec![],
            done: vec![],
            undone: vec![],
            same: String::new(),
            view: View::default(),
            working: None,
            stroke: None,
            last_id: 0,
            look: None,
        }
    }

    /// The same picture on its own: its pixels are shared until one of the two changes. No steps, no stroke.
    pub fn snapshot(&self) -> Canvas {
        Canvas { roots: self.roots.clone(), last_id: self.last_id, look: self.look.clone(), ..Canvas::new(self.w, self.h, self.depth) }
    }

    pub fn size_at(&self, level: usize) -> (i64, i64) {
        (((self.w - 1) >> level) + 1, ((self.h - 1) >> level) + 1)
    }

    // ---- layers

    pub fn path(&self, id: u64) -> Res<Vec<usize>> {
        find(&self.roots, id).ok_or_else(|| format!("no layer {id}"))
    }

    pub fn layer(&self, id: u64) -> Res<&Arc<Layer>> {
        Ok(at_path(&self.roots, &self.path(id)?).expect("a path that was just found"))
    }

    fn layer_mut(&mut self, path: &[usize]) -> &mut Layer {
        let (last, way) = path.split_last().expect("a path has a step");
        let mut nodes = &mut self.roots;
        for &i in way {
            let Kind::Group(inner, _) = &mut Arc::make_mut(&mut nodes[i]).kind else { unreachable!() };
            nodes = inner;
        }
        Arc::make_mut(&mut nodes[*last])
    }

    /// The layers of group `id`, or the outermost ones.
    fn inside(&mut self, id: Option<u64>) -> Res<&mut Layers> {
        let Some(id) = id else { return Ok(&mut self.roots) };
        let path = self.path(id)?;
        match &mut self.layer_mut(&path).kind {
            Kind::Group(inner, _) => Ok(inner),
            _ => Err(format!("layer {id} isn't a group")),
        }
    }

    /// What follows is one step for `undo`, named `said`. With `same` not empty, it joins the step before it when that
    /// had the same: the many small changes of a drag.
    pub fn step(&mut self, said: &str, same: &str) {
        self.end();
        if same.is_empty() || same != self.same || self.done.is_empty() {
            self.done.push(Step { said: said.into(), before: self.roots.clone(), size: (self.w, self.h) });
        }
        self.same = same.into();
        self.undone.clear();
    }

    pub fn add(&mut self, mut l: Layer, group: Option<u64>, index: Option<usize>) -> Res<u64> {
        self.last_id += 1;
        l.id = self.last_id;
        let into = self.inside(group)?;
        let i = index.unwrap_or(into.len()).min(into.len());
        into.insert(i, Arc::new(l));
        self.reshaped();
        Ok(self.last_id)
    }

    pub fn remove(&mut self, id: u64) -> Res<Arc<Layer>> {
        let path = self.path(id)?;
        let (last, way) = path.split_last().unwrap();
        let l = if way.is_empty() {
            self.roots.remove(*last)
        } else {
            let Kind::Group(inner, _) = &mut self.layer_mut(way).kind else { unreachable!() };
            inner.remove(*last)
        };
        self.reshaped();
        Ok(l)
    }

    /// The picture becomes w x h, and everything in it moves by dx, dy.
    pub fn resize(&mut self, w: i64, h: i64, dx: i64, dy: i64) {
        fn moved(nodes: &mut Layers, dx: i64, dy: i64) {
            for l in nodes {
                let l = Arc::make_mut(l);
                if let Some(m) = &mut l.mask {
                    m.at = (m.at.0 + dx, m.at.1 + dy);
                }
                match &mut l.kind {
                    Kind::Pixels(p) => p.at = (p.at.0 + dx, p.at.1 + dy),
                    Kind::Group(inner, _) => moved(inner, dx, dy),
                    _ => {}
                }
            }
        }
        self.end();
        (self.w, self.h) = (w, h);
        moved(&mut self.roots, dx, dy);
        self.reshaped();
    }

    /// A copy of a layer, and of what is in it, above it.
    pub fn copy(&mut self, id: u64) -> Res<u64> {
        fn numbered(l: &mut Layer, last: &mut u64) {
            *last += 1;
            l.id = *last;
            if let Kind::Group(inner, _) = &mut l.kind {
                inner.iter_mut().for_each(|l| numbered(Arc::make_mut(l), last));
            }
        }
        let path = self.path(id)?;
        let (last, way) = path.split_last().unwrap();
        let mut l = (**self.layer(id)?).clone();
        numbered(&mut l, &mut self.last_id);
        let new = l.id;
        let into = match way.is_empty() {
            true => &mut self.roots,
            false => match &mut self.layer_mut(way).kind {
                Kind::Group(inner, _) => inner,
                _ => unreachable!(),
            },
        };
        into.insert(last + 1, Arc::new(l));
        self.reshaped();
        Ok(new)
    }

    /// How colours are shown on this screen (a profile, linear light); what is saved stays as it is.
    pub fn look(&mut self, look: Option<Adjust>) {
        self.look = look;
        self.view.forget();
    }

    /// Puts a layer elsewhere: at `index` in a group (None: outermost), counted without the layer itself.
    pub fn put_at(&mut self, id: u64, group: Option<u64>, index: usize) -> Res<()> {
        if let Some(g) = group {
            let way = self.path(g)?;
            if way.starts_with(&self.path(id)?) {
                return Err("a group can't go into itself".into());
            }
            self.inside(Some(g))?;
        }
        let l = self.remove(id)?;
        let into = self.inside(group)?;
        let i = index.min(into.len());
        into.insert(i, l);
        self.reshaped();
        Ok(())
    }

    /// The order of the layers changed, or what they are.
    fn reshaped(&mut self) {
        self.view.forget();
        self.follow_work();
    }

    fn follow_work(&mut self) {
        let path = self.working.and_then(|id| find(&self.roots, id));
        self.view.work_at(path.map_or(vec![], |p| cut_path(&self.roots, &p)));
    }

    /// Layer `id` will be changed again and again: what is below it is kept ready.
    pub fn work_on(&mut self, id: Option<u64>) {
        if id != self.working {
            self.working = id;
            self.follow_work();
        }
    }

    /// Changes a layer's settings; `shape`: whether it may mix in another way than before (clipping, pass through).
    pub fn change(&mut self, id: u64, shape: bool, f: impl FnOnce(&mut Layer)) -> Res<()> {
        let path = self.path(id)?;
        f(self.layer_mut(&path));
        if shape {
            self.reshaped();
        } else {
            self.touched(&path, None);
        }
        Ok(())
    }

    /// Moves a layer's pixels and mask.
    pub fn shift(&mut self, id: u64, dx: i64, dy: i64) -> Res<()> {
        self.change(id, false, |l| {
            let pixels = if let Kind::Pixels(p) = &mut l.kind { Some(p) } else { None };
            pixels.into_iter().chain(l.mask.as_mut()).for_each(|p| p.at = (p.at.0 + dx, p.at.1 + dy));
        })
    }

    /// Changes what doesn't show: a layer's name or note.
    pub fn rename(&mut self, id: u64, f: impl FnOnce(&mut Layer)) -> Res<()> {
        let path = self.path(id)?;
        f(self.layer_mut(&path));
        Ok(())
    }

    fn touched(&mut self, path: &[usize], r: Option<Rect>) {
        let cut = cut_path(&self.roots, path);
        self.view.changed(&cut, r);
    }

    /// Changes pixels of a layer, or of its mask, through `f(plane) -> the box that changed`.
    pub fn draw(&mut self, id: u64, mask: bool, f: impl FnOnce(&mut Plane) -> Rect) -> Res<Rect> {
        let path = self.path(id)?;
        let l = self.layer_mut(&path);
        let plane = match (&mut l.kind, &mut l.mask, mask) {
            (_, Some(m), true) => m,
            (_, None, true) => return Err(format!("layer {id} has no mask")),
            (Kind::Pixels(p), _, false) => p,
            _ => return Err(format!("layer {id} has no pixels")),
        };
        let r = f(plane);
        self.touched(&path, Some(r));
        Ok(r)
    }

    pub fn plane(&self, id: u64, mask: bool) -> Res<&Plane> {
        let l = self.layer(id)?;
        match (&l.kind, &l.mask, mask) {
            (_, Some(m), true) => Ok(m),
            (Kind::Pixels(p), _, false) => Ok(p),
            _ => Err(format!("layer {id} has no {}", if mask { "mask" } else { "pixels" })),
        }
    }

    // ---- strokes

    pub fn begin(&mut self, s: Stroke) {
        self.work_on(Some(s.id));
        self.stroke = Some(s);
    }

    pub fn stroke_to(&mut self, points: &[(f32, f32, f32)], leans: (f32, f32), selection: Option<&Plane>) -> Res<Rect> {
        let mut s = self.stroke.take().ok_or("no stroke was begun")?;
        let got = self.draw(s.id, s.on_mask, |p| s.to(p, points, leans, selection));
        self.stroke = Some(s);
        got
    }

    /// How much the stroke being made covers of `r`.
    pub fn covered(&self) -> Option<&Plane> {
        self.stroke.as_ref().map(|s| s.cover())
    }

    /// All of `r` filled as a stroke would that covers it.
    pub fn flood(&mut self, mut s: Stroke, r: Rect, selection: Option<&Plane>) -> Res<()> {
        self.end();
        let (id, on_mask) = (s.id, s.on_mask);
        self.draw(id, on_mask, |p| {
            s.flood(p, r, selection);
            r
        })
        .map(drop)
    }

    pub fn end(&mut self) {
        let Some(s) = self.stroke.take() else { return };
        if s.does == Does::Erase && !s.on_mask {
            // what was rubbed out altogether needs no room; nothing looks different
            let Ok(path) = self.path(s.id) else { return };
            if let Kind::Pixels(p) = &mut self.layer_mut(&path).kind {
                p.tidy(p.bounds());
            }
        }
    }

    // ---- undo

    pub fn undo(&mut self) -> Option<String> {
        self.back(false)
    }

    pub fn redo(&mut self) -> Option<String> {
        self.back(true)
    }

    fn back(&mut self, again: bool) -> Option<String> {
        self.end();
        self.same.clear();
        let s = if again { self.undone.pop()? } else { self.done.pop()? };
        let was = std::mem::replace(&mut self.roots, s.before);
        let mut found = vec![];
        let size = (self.w, self.h);
        (self.w, self.h) = s.size;
        if size == s.size && differences(&was, &self.roots, &mut vec![], &mut found) {
            found.iter().for_each(|(path, r)| self.touched(path, *r));
        } else {
            self.reshaped();
        }
        let other = Step { said: s.said.clone(), before: was, size };
        if again { self.done.push(other) } else { self.undone.push(other) }
        Some(s.said)
    }

    pub fn steps(&self) -> (Vec<&str>, Vec<&str>) {
        (self.done.iter().map(|s| &*s.said).collect(), self.undone.iter().map(|s| &*s.said).collect())
    }

    /// Forgets the oldest steps until `most` are left.
    pub fn keep_steps(&mut self, most: usize) {
        let n = self.done.len().saturating_sub(most);
        self.done.drain(..n);
    }

    /// Bytes held: (the layers as they are, everything with the undo steps). Shared tiles count once.
    pub fn bytes(&self) -> (usize, usize) {
        let mut seen = std::collections::HashSet::new();
        let mut sum = 0;
        let mut count = |layers: &Layers, sum: &mut usize| {
            planes(layers, &mut |p| p.each_tile(&mut |t| if seen.insert(Arc::as_ptr(t)) { *sum += t.bytes() }));
        };
        count(&self.roots, &mut sum);
        let now = sum;
        self.done.iter().chain(&self.undone).for_each(|s| count(&s.before, &mut sum));
        (now, sum)
    }

    // ---- what it looks like

    pub fn show(&mut self, level: usize, r: Rect, out: &mut [u8], wide: usize) {
        let size = self.size_at(level);
        self.view.show(&self.roots, level.min(LEVELS - 1), r, size, self.look.as_ref(), out, wide);
    }

    /// The layers mixed (or just those of `only`, siblings that stay in their order): rows of red, green, blue (not
    /// multiplied) and alpha, each float made a sample by `to`.
    pub fn flat<S: Send>(&self, r: Rect, level: usize, only: &[u64], out: &mut [S], to: impl Fn(f32) -> S + Sync) -> Res<()> {
        let mut some = vec![];
        if let Some(first) = only.first() {
            let path = self.path(*first)?;
            let beside = match at_path(&self.roots, &path[..path.len() - 1]).map(|l| &l.kind) {
                Some(Kind::Group(inner, _)) => inner,
                _ => &self.roots,
            };
            some = beside.iter().filter(|l| only.contains(&l.id)).cloned().collect();
            if some.len() != only.len() {
                return Err("only layers side by side can be mixed by themselves".into());
            }
        }
        let nodes = if only.is_empty() { &self.roots } else { &some };
        let (w, h) = ((r.2 - r.0) as usize, (r.3 - r.1) as usize);
        assert_eq!(out.len(), w * h * 4);
        super::stack::ready(nodes, level, &r);
        let rows = Parts::new(out);
        pool().each(h, &|y| {
            let line = unsafe { rows.get(y * w * 4, w * 4) };
            for (k, part) in line.chunks_mut(T * 4).enumerate() {
                let n = part.len() / 4;
                let mut d = [[0.0; T]; 4];
                mix(nodes, At { level, x: r.0 + (k * T) as i64, y: r.1 + y as i64, n }, &mut d, None, 0);
                super::blend::straight(&mut d, n);
                part.as_chunks_mut::<4>().0.iter_mut().enumerate().for_each(|(i, p)| (0..4).for_each(|c| p[c] = to(d[c][i])));
            }
        });
        Ok(())
    }
}

/// What differs between two states of the same layers: places and boxes (None: the whole layer). False when layers came,
/// went or moved, or mix in another way.
fn differences(a: &Layers, b: &Layers, path: &mut Vec<usize>, out: &mut Vec<(Vec<usize>, Option<Rect>)>) -> bool {
    if a.len() != b.len() {
        return false;
    }
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        if Arc::ptr_eq(a, b) {
            continue;
        }
        if a.id != b.id || a.clipped != b.clipped || a.mask.is_some() != b.mask.is_some() {
            return false;
        }
        path.push(i);
        let same = a.mode == b.mode && a.opacity == b.opacity && a.fill == b.fill && a.shown == b.shown && a.masked == b.masked;
        let mut r = same.then_some(Rect(0, 0, 0, 0));
        let mut join = |q: Option<Rect>| r = r.zip(q).map(|(r, q)| r.or(&q));
        if let (Some(m), Some(n)) = (&a.mask, &b.mask) {
            join(m.unlike(n));
        }
        match (&a.kind, &b.kind) {
            (Kind::Pixels(p), Kind::Pixels(q)) => join(p.unlike(q)),
            (Kind::Group(p, x), Kind::Group(q, y)) => {
                if x != y || !differences(p, q, path, out) {
                    return false;
                }
            }
            _ => join(None),
        }
        if r != Some(Rect(0, 0, 0, 0)) {
            out.push((path.clone(), r));
        }
        path.pop();
    }
    true
}

#[cfg(test)]
mod tests {
    use super::super::blend::Mode;
    use super::super::brush::Brush;
    use super::super::stack::Adjust;
    use super::*;

    struct Dice(u64);
    impl Dice {
        fn upto(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as usize % n
        }
        fn part(&mut self) -> f32 {
            self.upto(1001) as f32 / 1000.0
        }
    }

    fn layer(kind: Kind) -> Layer {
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

    /// (number, has pixels, is a group) of every layer.
    fn all(nodes: &Layers, out: &mut Vec<(u64, bool, bool)>) {
        for l in nodes {
            out.push((l.id, matches!(l.kind, Kind::Pixels(_)), matches!(l.kind, Kind::Group(..))));
            if let Kind::Group(inner, _) = &l.kind {
                all(inner, out);
            }
        }
    }

    fn blot(c: &mut Canvas, id: u64, mask: bool, d: &mut Dice) {
        let (x, y) = (d.upto(700) as i64 - 60, d.upto(500) as i64 - 60);
        let r = Rect(x, y, x + 1 + d.upto(300) as i64, y + 1 + d.upto(200) as i64);
        let seed = d.upto(1000) as i64;
        c.draw(id, mask, |p| {
            let ch = p.ch;
            p.change(r, &|t, tx, ty, b| {
                for iy in b.1..b.3 {
                    for ix in b.0..b.2 {
                        for k in 0..ch {
                            let v = (tx + ix as i64) * 3 + (ty + iy as i64) * 7 + k as i64 * 61 + seed;
                            t.set((iy * T + ix) * ch + k, v.rem_euclid(256) as f32 / 255.0);
                        }
                    }
                }
            });
            r
        })
        .unwrap();
    }

    fn looks(c: &mut Canvas, level: usize) -> Vec<u8> {
        let (w, h) = c.size_at(level);
        let mut out = vec![9; ((w + 20) * (h + 10) * 4) as usize];
        c.show(level, Rect(-10, -5, w + 10, h + 5), &mut out, (w + 20) as usize);
        out
    }

    /// What a view that has kept nothing shows.
    fn fresh(c: &mut Canvas, level: usize) -> Vec<u8> {
        let view = std::mem::take(&mut c.view);
        let out = looks(c, level);
        c.view = view;
        out
    }

    /// Whatever is done, in whatever order, the kept view is what a new one shows, and undo brings back what was.
    #[test]
    fn the_kept_view_is_always_right() {
        let mut did = [0; 15];
        for seed in 0..12u64 {
            let mut d = Dice(seed * 977 + 5);
            let depth = [Depth::U8, Depth::U16, Depth::F32][seed as usize % 3];
            let mut c = Canvas::new(600, 400, depth);
            let mut pictures: Vec<Vec<u8>> = vec![];
            for turn in 0..120 {
                let mut have = vec![];
                all(&c.roots, &mut have);
                let mut into = vec![None];
                into.extend(have.iter().filter(|a| a.2).map(|a| Some(a.0)));
                let drawn: Vec<u64> = have.iter().filter(|a| a.1).map(|a| a.0).collect();
                let what = if drawn.len() < 2 { 0 } else { d.upto(15) };
                let any = if have.is_empty() { 0 } else { have[d.upto(have.len())].0 };
                did[what] += 1;
                if what < 12 || what == 14 {
                    pictures.push(looks(&mut c, 0));
                    c.step("x", "");
                }
                match what {
                    0 | 1 => {
                        let kind = match d.upto(8) {
                            0 => Kind::Group(vec![], d.upto(2) == 0),
                            1 => Kind::Fill([d.part(), d.part(), d.part(), d.part()]),
                            2 => Kind::Adjust(Adjust::Matrix([0.9, 0.1, 0.0, 0.0, 0.0, 1.0, 0.1, -0.1, 0.2, 0.0, 0.8, 0.0])),
                            3 => Kind::Adjust(Adjust::Hsl(d.part(), d.part() * 2.0 - 1.0, 0.1)),
                            _ => Kind::Pixels(Plane::new(depth, 4, 0.0)),
                        };
                        let pixels = matches!(kind, Kind::Pixels(_));
                        let g = into[d.upto(into.len())];
                        let mut l = layer(kind);
                        l.mode = Mode::ALL[d.upto(Mode::ALL.len())];
                        l.clipped = d.upto(4) == 0;
                        let id = c.add(l, g, Some(d.upto(6))).unwrap();
                        if pixels {
                            blot(&mut c, id, false, &mut d);
                            blot(&mut c, id, false, &mut d);
                        }
                    }
                    2 | 3 => {
                        let id = drawn[d.upto(drawn.len())];
                        blot(&mut c, id, false, &mut d);
                    }
                    4 | 5 => {
                        let id = drawn[d.upto(drawn.len())];
                        let size = 1.0 + d.upto(120) as f32;
                        let brush = Brush { size, hardness: d.part(), flow: d.part(), spacing: 0.2, thin: true, faint: false };
                        let mode = Mode::ALL[d.upto(Mode::ALL.len())];
                        let does = if d.upto(3) == 0 { Does::Erase } else { Does::Paint(mode) };
                        let before = c.plane(id, false).unwrap().clone();
                        let colour = [d.part(), d.part(), d.part()];
                        c.begin(Stroke::new(id, false, brush, colour, d.part(), does, d.upto(2) == 0, before));
                        for _ in 0..4 {
                            let p = (d.upto(640) as f32 - 20.0, d.upto(440) as f32 - 20.0, d.part());
                            c.stroke_to(&[p], (0.0, 0.0), None).unwrap();
                            let level = d.upto(3);
                            looks(&mut c, level);
                        }
                    }
                    6 => {
                        let v = d.part();
                        c.change(any, false, |l| l.opacity = v).unwrap();
                    }
                    7 => {
                        let v = d.upto(3) > 0;
                        c.change(any, false, |l| l.shown = v).unwrap();
                    }
                    8 => {
                        let v = d.upto(2) == 0;
                        c.change(any, true, |l| l.clipped = v).unwrap();
                    }
                    9 => {
                        let v = d.upto(2) as f32;
                        c.change(any, true, |l| l.mask = Some(Plane::new(depth, 1, v))).unwrap();
                        blot(&mut c, any, true, &mut d);
                    }
                    10 => {
                        let g = into[d.upto(into.len())];
                        let _ = c.put_at(any, g, d.upto(5)); // a group into itself is refused
                    }
                    11 if have.len() > 8 => drop(c.remove(any).unwrap()),
                    12 => c.work_on(Some(any)),
                    13 if !pictures.is_empty() => {
                        let now = looks(&mut c, 0);
                        assert!(c.undo().is_some());
                        let was = pictures.pop().unwrap();
                        assert!(looks(&mut c, 0) == was, "seed {seed} turn {turn}: undo");
                        if d.upto(2) == 0 {
                            c.redo().unwrap();
                            assert!(looks(&mut c, 0) == now, "seed {seed} turn {turn}: redo");
                            pictures.push(was);
                        }
                    }
                    14 => {
                        let (dx, dy) = (d.upto(300) as i64 - 150, d.upto(300) as i64 - 150);
                        let id = drawn[d.upto(drawn.len())];
                        c.shift(id, dx, dy).unwrap();
                    }
                    _ => {}
                }
                for level in [0, 1 + d.upto(3)] {
                    assert!(looks(&mut c, level) == fresh(&mut c, level), "seed {seed} turn {turn} did {what}, level {level}");
                }
            }
            while c.undo().is_some() {
                assert!(looks(&mut c, 0) == pictures.pop().unwrap(), "seed {seed}: undoing all");
            }
            assert!(pictures.is_empty() && c.roots.is_empty());
        }
        assert!(did.iter().all(|n| *n > 20), "some kinds of edit were hardly tried: {did:?}");
    }

    #[test]
    fn a_drag_is_one_step_and_a_shared_tile_counts_once() {
        let mut c = Canvas::new(1000, 1000, Depth::U8);
        c.step("New layer", "");
        let id = c.add(layer(Kind::Pixels(Plane::new(Depth::U8, 4, 0.0))), None, None).unwrap();
        blot(&mut c, id, false, &mut Dice(3));
        for i in 0..50 {
            c.step("Opacity", "opacity 1");
            c.change(id, false, |l| l.opacity = i as f32 / 50.0).unwrap();
        }
        assert_eq!(c.steps().0, ["New layer", "Opacity"]);
        let (now, all) = c.bytes();
        assert!(now == all && now > 0, "{now} {all}");
        c.undo();
        assert_eq!(c.layer(id).unwrap().opacity, 1.0);
        c.step("Opacity", "opacity 1"); // after an undo it is a step of its own
        assert_eq!(c.steps().0, ["New layer", "Opacity"]);
        assert!(c.steps().1.is_empty());
    }

    #[test]
    fn a_stroke_over_itself_gets_no_darker_than_its_opacity() {
        let mut c = Canvas::new(200, 200, Depth::U8);
        let id = c.add(layer(Kind::Pixels(Plane::new(Depth::U8, 4, 0.0))), None, None).unwrap();
        let brush = Brush { size: 20.0, hardness: 1.0, flow: 1.0, spacing: 0.1, thin: false, faint: false };
        let before = c.plane(id, false).unwrap().clone();
        c.begin(Stroke::new(id, false, brush, [1.0, 0.0, 0.0], 0.5, Does::Paint(Mode::Normal), false, before));
        c.stroke_to(&[(50.0, 50.0, 1.0), (150.0, 50.0, 1.0), (50.0, 50.0, 1.0), (150.0, 50.0, 1.0)], (0.0, 0.0), None).unwrap();
        let mut row = [[0.0; T]; 4];
        c.plane(id, false).unwrap().row(0, 0, 50, 200, &mut row);
        assert_eq!((row[0][100], row[3][100]), (1.0, 128.0 / 255.0));
        let across: f32 = row[3].iter().sum::<f32>() / (128.0 / 255.0);
        assert!((across - 120.0).abs() < 0.5, "{across} pixels long, not 100 + 20");
    }

    #[test]
    fn a_line_is_the_same_in_one_piece_or_many_and_lies_on_what_was_there() {
        let draw = |points: &[(f32, f32, f32)]| {
            let mut c = Canvas::new(300, 100, Depth::F32);
            let id = c.add(layer(Kind::Pixels(Plane::new(Depth::F32, 4, 0.0))), None, None).unwrap();
            c.draw(id, false, |p| {
                let r = Rect(0, 0, 300, 100);
                p.change(r, &|t, _, _, _| (0..T * T).for_each(|i| (0..4).for_each(|k| t.set(i * 4 + k, [0.0, 0.0, 1.0, 1.0][k]))));
                r
            })
            .unwrap();
            let brush = Brush { size: 30.0, hardness: 0.3, flow: 0.2, spacing: 0.25, thin: false, faint: false };
            let before = c.plane(id, false).unwrap().clone();
            c.begin(Stroke::new(id, false, brush, [1.0, 0.0, 0.0], 0.5, Does::Paint(Mode::Normal), false, before));
            c.stroke_to(points, (0.0, 0.0), None).unwrap();
            let mut row = [[0.0; T]; 4];
            c.plane(id, false).unwrap().row(0, 0, 50, T, &mut row);
            row
        };
        let one = draw(&[(40.0, 50.0, 1.0), (240.0, 50.0, 1.0)]);
        let many: Vec<_> = (0..=100).map(|i| (40.0 + 2.0 * i as f32, 50.0, 1.0)).collect();
        let many = draw(&many);
        for x in 0..T {
            assert!((one[0][x] - many[0][x]).abs() < 1e-3, "{x}: {} {}", one[0][x], many[0][x]);
            assert!((one[0][x] + one[2][x] - 1.0).abs() < 1e-5 && one[3][x] == 1.0, "{x}: blue and red don't make one");
        }
        assert!(one[0][140] > 0.2 && one[0][140] <= 0.5 && one[0][5] == 0.0, "{}", one[0][140]);
    }

    #[test]
    fn an_upright_pen_marks_round_and_a_leaning_one_longer_that_way() {
        // the coverage of one dab along the row and along the column through its middle
        let mark = |leans| {
            let mut c = Canvas::new(200, 200, Depth::U8);
            let id = c.add(layer(Kind::Pixels(Plane::new(Depth::U8, 4, 0.0))), None, None).unwrap();
            let brush = Brush { size: 20.0, hardness: 1.0, flow: 1.0, spacing: 0.1, thin: false, faint: false };
            let before = c.plane(id, false).unwrap().clone();
            c.begin(Stroke::new(id, false, brush, [1.0, 0.0, 0.0], 1.0, Does::Paint(Mode::Normal), false, before));
            c.stroke_to(&[(100.5, 100.5, 1.0)], leans, None).unwrap();
            let at = |x, y| {
                let mut k = [[0.0; T]; 4];
                c.covered().unwrap().row(0, x, y, 1, &mut k);
                k[0][0]
            };
            ((0..200).map(|x| at(x, 100)).collect::<Vec<f32>>(), (0..200).map(|y| at(100, y)).collect::<Vec<f32>>())
        };
        let long = |line: &[f32]| line.iter().sum::<f32>();
        let (across, down) = mark((0.0, 0.0));
        assert!(across == down && (long(&across) - 20.0).abs() < 0.5, "upright: {} by {}", long(&across), long(&down));
        for (leans, wide, high) in [((1.0, 0.0), 60.0, 20.0), ((0.0, 1.0), 20.0, 60.0), ((0.5, 0.0), 40.0, 20.0)] {
            let (across, down) = mark(leans);
            let got = (long(&across), long(&down));
            assert!((got.0 - wide).abs() < 0.5 && (got.1 - high).abs() < 0.5, "{leans:?}: {got:?}, not {wide} by {high}");
        }
    }

    #[test]
    fn what_is_rubbed_out_gives_its_room_back() {
        let mut c = Canvas::new(1000, 1000, Depth::U8);
        let id = c.add(layer(Kind::Pixels(Plane::new(Depth::U8, 4, 0.0))), None, None).unwrap();
        let brush = |size| Brush { size, hardness: 1.0, flow: 1.0, spacing: 0.1, thin: false, faint: false };
        let go = |c: &mut Canvas, size, does| {
            let before = c.plane(id, false).unwrap().clone();
            c.begin(Stroke::new(id, false, brush(size), [1.0, 0.0, 0.0], 1.0, does, false, before));
            c.stroke_to(&[(300.0, 300.0, 1.0), (700.0, 300.0, 1.0)], (0.0, 0.0), None).unwrap();
            c.end();
            c.plane(id, false).unwrap().tiles()
        };
        let tiles = go(&mut c, 40.0, Does::Paint(Mode::Normal));
        assert!(tiles >= 2);
        assert_eq!(go(&mut c, 20.0, Does::Erase), tiles); // only its middle
        assert_eq!(go(&mut c, 60.0, Does::Erase), 0);
    }
}
