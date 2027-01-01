//! Layers, groups, masks, clipping and adjustments, mixed one row of up to 256 pixels at a time.
use super::blend::{atop, between, dissolve, over, straight, Mode, Row};
use super::pool::pool;
use super::tiles::{Plane, Rect, T};
use std::sync::Arc;

pub const STEPS: usize = 4096; // of a curve's table

/// What an adjustment layer does to the colours below it (0..1, as stored).
#[derive(Clone, Debug)]
pub enum Adjust {
    /// A table each for red, green and blue, STEPS + 1 values over 0..1: curves, levels, invert, posterise...
    Tables(Arc<[Vec<f32>; 3]>),
    /// Three rows of (from red, from green, from blue, plus): channel mixer, black and white, warmth...
    Matrix([f32; 12]),
    /// The matrix, then the tables: threshold, a gradient by brightness...
    Mapped([f32; 12], Arc<[Vec<f32>; 3]>),
    /// Any change of colour at all: n x n x n colours (red changes fastest), between which it is interpolated.
    Cube(usize, Arc<Vec<[f32; 3]>>),
    /// Hue turned (parts of a turn), saturation and lightness (-1..1 each).
    Hsl(f32, f32, f32),
}

#[derive(Clone)]
pub enum Kind {
    Pixels(Plane),
    Fill([f32; 4]),
    Adjust(Adjust),
    /// The layers in it, bottom first; whether they mix straight with what is below the group ("pass through").
    Group(Vec<Arc<Layer>>, bool),
}

#[derive(Clone)]
pub struct Layer {
    pub id: u64,
    pub name: String,
    /// What the app keeps with the layer (text settings, a PSD block's place...); undone with everything else.
    pub note: String,
    pub kind: Kind,
    pub mode: Mode,
    pub opacity: f32,
    pub fill: f32,
    pub shown: bool,
    /// Only where the layer under it is.
    pub clipped: bool,
    pub mask: Option<Plane>,
    pub masked: bool,
}

/// Where a row lies: `n` pixels from x, y of `level`.
#[derive(Clone, Copy)]
pub struct At {
    pub level: usize,
    pub x: i64,
    pub y: i64,
    pub n: usize,
}

/// What is below the layer being worked on, kept for a tile: per group on the way to it, the row mixed so far.
pub struct Cut<'a> {
    pub path: &'a [usize],
    pub kept: &'a [&'a [f32]], // this row's 4 * 256 values, for each depth
    pub column: usize,
}

impl Cut<'_> {
    fn load(&self, depth: usize, d: &mut Row, n: usize) {
        for (c, d) in d.iter_mut().enumerate() {
            let from = c * T + self.column;
            d[..n].copy_from_slice(&self.kept[depth][from..from + n]);
        }
    }
}

/// Where the layer at i and those clipped to it end.
fn unit(nodes: &[Arc<Layer>], i: usize) -> usize {
    i + 1 + nodes[i + 1..].iter().take_while(|l| l.clipped).count()
}

/// Mixes `nodes`, bottom first, over d. With a cut, starts from what it kept.
pub fn mix(nodes: &[Arc<Layer>], at: At, d: &mut Row, cut: Option<&Cut>, depth: usize) {
    let mut cut = cut.filter(|c| depth < c.path.len());
    let mut i = 0;
    if let Some(c) = cut {
        c.load(depth, d, at.n);
        i = c.path[depth];
    }
    while i < nodes.len() {
        let end = unit(nodes, i);
        let base = &nodes[i];
        let alone = end == i + 1 || matches!(base.kind, Kind::Adjust(_) | Kind::Group(_, true));
        if !alone {
            clip(base, &nodes[i + 1..end], at, d);
        } else {
            for l in &nodes[i..end] {
                one(l, at, d, cut, depth);
            }
        }
        cut = None;
        i = end;
    }
}

/// `whole` * mask for the row; None when it is 0 all along.
fn share(l: &Layer, at: At, whole: f32) -> Option<[f32; T]> {
    if !l.shown || whole <= 0.0 {
        return None;
    }
    let mut k = [whole; T];
    if let (Some(m), true) = (&l.mask, l.masked) {
        let mut r = [[0.0; T]; 4];
        if m.row(at.level, at.x, at.y, at.n, &mut r) {
            for (k, m) in k[..at.n].iter_mut().zip(&r[0]) {
                *k *= m;
            }
            if k[..at.n].iter().all(|v| *v == 0.0) {
                return None;
            }
        } else if m.outside == 0.0 {
            return None;
        } else {
            k.iter_mut().for_each(|k| *k *= m.outside);
        }
    }
    Some(k)
}

/// The layer's own colours and alpha (not multiplied, without its opacity and mask). False: nothing there.
fn own(l: &Layer, at: At, s: &mut Row, cut: Option<&Cut>, depth: usize) -> bool {
    match &l.kind {
        Kind::Pixels(p) => p.row(at.level, at.x, at.y, at.n, s),
        Kind::Fill(c) => {
            s.iter_mut().zip(c).for_each(|(s, c)| s[..at.n].fill(*c));
            c[3] > 0.0
        }
        Kind::Group(inner, _) => {
            s.iter_mut().for_each(|s| s[..at.n].fill(0.0));
            mix(inner, at, s, cut, depth + 1);
            straight(s, at.n);
            !inner.is_empty()
        }
        Kind::Adjust(_) => false,
    }
}

fn times(s: &mut Row, k: &[f32; T], n: usize) {
    s[3][..n].iter_mut().zip(&k[..n]).for_each(|(a, k)| *a *= k);
}

/// The layer's opacity and fill, for `share` and for the mixing. A group that passes through has no mode of its own.
fn shares(l: &Layer) -> (f32, f32) {
    let mode = if matches!(l.kind, Kind::Group(_, true)) { Mode::Normal } else { l.mode };
    mode.shares(l.opacity, l.fill)
}

/// One layer over d.
fn one(l: &Layer, at: At, d: &mut Row, cut: Option<&Cut>, depth: usize) {
    let (whole, fill) = shares(l);
    let Some(k) = share(l, at, whole) else { return };
    match &l.kind {
        Kind::Adjust(a) => adjusted(a, l.mode, d, &k, fill, at.n),
        Kind::Group(inner, true) => {
            if k[..at.n].iter().all(|k| *k == 1.0) {
                return mix(inner, at, d, cut, depth + 1);
            }
            let was = *d;
            mix(inner, at, d, cut, depth + 1);
            between(d, &was, &k, at.n);
        }
        _ => {
            let mut s = [[0.0; T]; 4];
            if own(l, at, &mut s, cut, depth) {
                times(&mut s, &k, at.n);
                if l.mode == Mode::Dissolve {
                    dissolve(&mut s, at.x, at.y, at.n);
                }
                over(l.mode, d, &s, fill, at.n);
            }
        }
    }
}

fn adjusted(a: &Adjust, mode: Mode, d: &mut Row, k: &[f32; T], fill: f32, n: usize) {
    let mut s = *d;
    straight(&mut s, n);
    a.run(&mut s, n);
    s[3] = *k;
    atop(mode, d, &s, fill, n);
}

/// A layer with others clipped to it: they are mixed onto it first, and it then goes over d as one.
fn clip(base: &Layer, clipped: &[Arc<Layer>], at: At, d: &mut Row) {
    let Some(k) = share(base, at, 1.0) else { return };
    let mut e = [[0.0; T]; 4];
    if !own(base, at, &mut e, None, 0) {
        return;
    }
    times(&mut e, &k, at.n);
    let [r, g, b, a] = &mut e;
    for c in [r, g, b] {
        c[..at.n].iter_mut().zip(&a[..at.n]).for_each(|(c, a)| *c *= a);
    }
    for l in clipped {
        let (whole, fill) = shares(l);
        let Some(k) = share(l, at, whole) else { continue };
        if let Kind::Adjust(a) = &l.kind {
            adjusted(a, l.mode, &mut e, &k, fill, at.n);
            continue;
        }
        let mut s = [[0.0; T]; 4];
        if own(l, at, &mut s, None, 0) {
            times(&mut s, &k, at.n);
            if l.mode == Mode::Dissolve {
                dissolve(&mut s, at.x, at.y, at.n);
            }
            atop(l.mode, &mut e, &s, fill, at.n);
        }
    }
    straight(&mut e, at.n);
    let (whole, fill) = shares(base);
    times(&mut e, &[whole; T], at.n);
    if base.mode == Mode::Dissolve {
        dissolve(&mut e, at.x, at.y, at.n);
    }
    over(base.mode, d, &e, fill, at.n);
}

impl Adjust {
    pub fn run(&self, s: &mut Row, n: usize) {
        match self {
            Adjust::Tables(t) => {
                for (c, t) in s.iter_mut().zip(t.iter()) {
                    looked_up(&mut c[..n], t);
                }
            }
            Adjust::Matrix(m) => by_matrix(s, m, n),
            Adjust::Mapped(m, t) => {
                by_matrix(s, m, n);
                for (c, t) in s.iter_mut().zip(t.iter()) {
                    looked_up(&mut c[..n], t);
                }
            }
            Adjust::Cube(side, c) => by_cube(s, *side, c, n),
            Adjust::Hsl(h, sat, l) => hsl(s, *h, *sat, *l, n),
        }
    }
}

simd! {
fn looked_up(c: &mut [f32], t: &[f32]) {
    let t: &[f32; STEPS + 1] = t.try_into().expect("a table of STEPS + 1 values");
    for v in c {
        let x = v.clamp(0.0, 1.0) * STEPS as f32;
        let i = (x as usize).min(STEPS - 1);
        *v = t[i] + (t[i + 1] - t[i]) * (x - i as f32);
    }
}
}

simd! {
fn by_matrix(s: &mut Row, m: &[f32; 12], n: usize) {
    let [r, g, b, _] = s;
    let (r, g, b) = (&mut r[..n], &mut g[..n], &mut b[..n]);
    for i in 0..n {
        let c = [r[i], g[i], b[i]];
        let row = |k: usize| (m[k] * c[0] + m[k + 1] * c[1] + m[k + 2] * c[2] + m[k + 3]).clamp(0.0, 1.0);
        r[i] = row(0);
        g[i] = row(4);
        b[i] = row(8);
    }
}
}

/// Between the four corners of the tetrahedron the colour lies in: greys stay on the cube's diagonal.
fn by_cube(s: &mut Row, side: usize, cube: &[[f32; 3]], n: usize) {
    let [r, g, b, _] = s;
    let last = side - 1;
    for i in 0..n {
        let at = [r[i], g[i], b[i]].map(|v| v.clamp(0.0, 1.0) * last as f32);
        let from = at.map(|v| (v as usize).min(last - 1));
        let part = [at[0] - from[0] as f32, at[1] - from[1] as f32, at[2] - from[2] as f32];
        let base = (from[2] * side + from[1]) * side + from[0];
        let step = [1, side, side * side];
        let mut order = [0, 1, 2]; // from the biggest part to the smallest
        if part[order[0]] < part[order[1]] { order.swap(0, 1) }
        if part[order[1]] < part[order[2]] { order.swap(1, 2) }
        if part[order[0]] < part[order[1]] { order.swap(0, 1) }
        let (p, q) = (base + step[order[0]], base + step[order[0]] + step[order[1]]);
        let corners = [cube[base], cube[p], cube[q], cube[q + step[order[2]]]];
        let (x, y, z) = (part[order[0]], part[order[1]], part[order[2]]);
        let share = [1.0 - x, x - y, y - z, z];
        for (c, o) in [&mut r[i], &mut g[i], &mut b[i]].into_iter().enumerate() {
            *o = (0..4).map(|k| corners[k][c] * share[k]).sum();
        }
    }
}

/// Hue, saturation and lightness as the HSL colour model has them.
fn hsl(s: &mut Row, turn: f32, sat: f32, light: f32, n: usize) {
    let [r, g, b, _] = s;
    for i in 0..n {
        let c = [r[i].clamp(0.0, 1.0), g[i].clamp(0.0, 1.0), b[i].clamp(0.0, 1.0)];
        let (low, top) = (c[0].min(c[1]).min(c[2]), c[0].max(c[1]).max(c[2]));
        let (mid, wide) = ((low + top) / 2.0, top - low);
        // the hue, 0..6, turned; the colour then rebuilt about the same middle
        let h = if wide <= 0.0 {
            0.0
        } else if top == c[0] {
            (c[1] - c[2]) / wide
        } else if top == c[1] {
            (c[2] - c[0]) / wide + 2.0
        } else {
            (c[0] - c[1]) / wide + 4.0
        };
        let h = (h + turn * 6.0).rem_euclid(6.0);
        let room = 1.0 - (2.0 * mid - 1.0).abs(); // the widest this middle allows
        let wide = if sat <= 0.0 { wide * (1.0 + sat) } else { (wide / (1.0 - sat).max(1e-4)).min(room) };
        for (o, k) in [&mut r[i], &mut g[i], &mut b[i]].into_iter().zip([0.0f32, 4.0, 2.0]) {
            let t = (((h + k).rem_euclid(6.0) - 3.0).abs() - 1.0).clamp(0.0, 1.0);
            let v = mid + wide * (t - 0.5);
            *o = if light >= 0.0 { v + (1.0 - v) * light } else { v * (1.0 + light) };
        }
    }
}

/// The places (an index per group) on the way to layer `id`, and the layer.
pub fn find(nodes: &[Arc<Layer>], id: u64) -> Option<Vec<usize>> {
    for (i, l) in nodes.iter().enumerate() {
        if l.id == id {
            return Some(vec![i]);
        }
        if let Kind::Group(inner, _) = &l.kind {
            if let Some(mut p) = find(inner, id) {
                p.insert(0, i);
                return Some(p);
            }
        }
    }
    None
}

pub fn at_path<'a>(mut nodes: &'a [Arc<Layer>], path: &[usize]) -> Option<&'a Arc<Layer>> {
    let (last, way) = path.split_last()?;
    for i in way {
        let Kind::Group(inner, _) = &nodes.get(*i)?.kind else { return None };
        nodes = inner;
    }
    nodes.get(*last)
}

/// The same way as far as what is below it can be kept: to a layer, or the one it is clipped to.
pub fn cut_path(mut nodes: &[Arc<Layer>], path: &[usize]) -> Vec<usize> {
    let mut out = vec![];
    for &i in path {
        let start = (0..=i).rev().find(|&k| k == 0 || !nodes[k].clipped).unwrap();
        out.push(start);
        if start != i || unit(nodes, start) != start + 1 {
            break;
        }
        match &nodes[i].kind {
            Kind::Group(inner, _) => nodes = inner,
            _ => break,
        }
    }
    out
}

/// Mixes what a cut at `path` keeps and gives each depth's rows to `keep`.
pub fn below(nodes: &[Arc<Layer>], path: &[usize], at: At, mut keep: impl FnMut(usize, &Row)) {
    let mut d = [[0.0; T]; 4];
    let mut nodes = nodes;
    for (depth, &i) in path.iter().enumerate() {
        mix(&nodes[..i], at, &mut d, None, 0);
        keep(depth, &d);
        if depth + 1 < path.len() {
            let Kind::Group(inner, pass) = &nodes[i].kind else { unreachable!("a way goes through groups") };
            if !pass {
                d.iter_mut().for_each(|c| c.fill(0.0));
            }
            nodes = inner;
        }
    }
}

/// Makes the tiles that mixing box `r` of a smaller level will read, a thread for each: rows are mixed side by side, and
/// those that need the same new tile would wait for one another.
pub fn ready(nodes: &[Arc<Layer>], level: usize, r: &Rect) {
    fn look<'a>(nodes: &'a [Arc<Layer>], f: &mut dyn FnMut(&'a Plane)) {
        for l in nodes.iter().filter(|l| l.shown) {
            if let (Some(m), true) = (&l.mask, l.masked) {
                f(m);
            }
            match &l.kind {
                Kind::Pixels(p) => f(p),
                Kind::Group(inner, _) => look(inner, f),
                _ => {}
            }
        }
    }
    if level == 0 {
        return;
    }
    let mut todo: Vec<(&Plane, i64, i64)> = vec![];
    look(nodes, &mut |p| p.missing(level, r, &mut |tx, ty| todo.push((p, tx, ty))));
    pool().each(todo.len(), &|i| {
        let (p, tx, ty) = todo[i];
        p.tile(level, tx, ty);
    });
}

/// Every plane in the layers.
pub fn planes<'a>(nodes: &'a [Arc<Layer>], f: &mut dyn FnMut(&'a Plane)) {
    for l in nodes {
        if let Some(m) = &l.mask {
            f(m);
        }
        match &l.kind {
            Kind::Pixels(p) => f(p),
            Kind::Group(inner, _) => planes(inner, f),
            _ => {}
        }
    }
}
