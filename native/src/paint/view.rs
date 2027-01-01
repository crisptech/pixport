//! The part of the picture on screen: kept tile by tile, and only what changed mixed again.
use super::pool::{pool, Parts};
use super::blend::straight;
use super::stack::{below, mix, ready, Adjust, At, Cut, Layer};
use super::tiles::{Rect, T};
use std::collections::HashMap;
use std::sync::Arc;

const SIDE: i64 = T as i64;
const BAND: usize = 16; // rows a thread takes at a time
const SPARE: usize = 96; // tiles kept beyond those on screen (25 MB, and 1 MB more each under a layer worked on)

struct Seen {
    out: Vec<u8>,        // blue, green, red, alpha, multiplied by alpha, as Qt draws them
    kept: Vec<Vec<f32>>, // what is below the layer worked on
    whole: bool,         // whether `kept` is good
    stale: Rect,         // of this tile's pixels
    used: u64,
}

#[derive(Default)]
pub struct View {
    tiles: HashMap<(usize, i64, i64), Seen>,
    path: Vec<usize>,
    count: u64,
}

const ALL: Rect = Rect(0, 0, SIDE, SIDE);

impl View {
    /// Everything is to be mixed again.
    pub fn forget(&mut self) {
        self.tiles.clear();
    }

    /// The layer worked on lies at `path` (stack::cut_path's): what is below it is kept from now on.
    pub fn work_at(&mut self, path: Vec<usize>) {
        if path != self.path {
            self.path = path;
            self.tiles.values_mut().for_each(|s| s.whole = false);
        }
    }

    /// The picture changed in `r` of the document (None: anywhere), through the layer at `path`.
    pub fn changed(&mut self, path: &[usize], r: Option<Rect>) {
        let mut under = true; // the change is in what is kept
        for (a, b) in path.iter().zip(&self.path) {
            if a != b {
                under = a < b;
                break;
            }
            under = false;
        }
        for (&(level, tx, ty), s) in &mut self.tiles {
            // a layer that was moved by less than a pixel of this level may show a pixel to the left or above
            let off = (level > 0) as i64;
            let wider = |r: Rect| if r.empty() { r } else { Rect(r.0 - off, r.1 - off, r.2, r.3) };
            let r = r.map_or(ALL, |r| wider(r.at_level(level)).moved(-tx * SIDE, -ty * SIDE).and(&ALL));
            if !r.empty() {
                s.stale = s.stale.or(&r);
                s.whole &= !under;
            }
        }
    }

    /// Pixels `r` of `level` as they look now, into `out` (rows of `wide` pixels); clear outside the document, whose
    /// size at that level is w, h.
    #[allow(clippy::too_many_arguments)]
    pub fn show(
        &mut self, nodes: &[Arc<Layer>], level: usize, r: Rect, size: (i64, i64), look: Option<&Adjust>, out: &mut [u8],
        wide: usize,
    ) {
        self.count += 1;
        let inside = r.and(&Rect(0, 0, size.0, size.1));
        let (rw, rh) = ((r.2 - r.0) as usize, (r.3 - r.1) as usize);
        assert!(wide >= rw && out.len() >= (rh.max(1) - 1) * wide * 4 + rw * 4);
        if inside != r {
            (0..rh).for_each(|y| out[y * wide * 4..(y * wide + rw) * 4].fill(0));
        }
        if inside.empty() {
            return;
        }
        let mut now: Vec<((i64, i64), Seen)> = vec![];
        for ty in inside.1.div_euclid(SIDE)..=(inside.3 - 1).div_euclid(SIDE) {
            for tx in inside.0.div_euclid(SIDE)..=(inside.2 - 1).div_euclid(SIDE) {
                let s = self.tiles.remove(&(level, tx, ty)).unwrap_or_else(|| Seen {
                    out: vec![0; T * T * 4],
                    kept: vec![],
                    whole: false,
                    stale: ALL,
                    used: 0,
                });
                now.push(((tx, ty), s));
            }
        }
        // only what is asked for is mixed; the rest of a tile stays stale
        let mut jobs: Vec<(usize, Rect, bool)> = vec![];
        for (i, ((tx, ty), s)) in now.iter_mut().enumerate() {
            s.used = self.count;
            if s.stale.and(&inside.moved(-*tx * SIDE, -*ty * SIDE)).empty() {
                continue;
            }
            let anew = !self.path.is_empty() && !s.whole;
            if anew {
                s.kept.resize_with(self.path.len(), Vec::new);
                s.kept.iter_mut().for_each(|k| k.resize(T * T * 4, 0.0));
                s.whole = true;
            }
            // what is kept is made for the whole tile, and then so is the tile
            let d = if anew { ALL } else { s.stale };
            s.stale = Rect(0, 0, 0, 0);
            let mut y = d.1;
            while y < d.3 {
                jobs.push((i, Rect(d.0, y, d.2, (y + BAND as i64).min(d.3)), anew));
                y += BAND as i64;
            }
        }
        struct Place<'a>((i64, i64), Parts<'a, u8>, Vec<Parts<'a, f32>>);
        let path = &self.path;
        for (i, part, _) in &jobs {
            let (tx, ty) = now[*i].0;
            ready(nodes, level, &part.moved(tx * SIDE, ty * SIDE));
        }
        {
            let places: Vec<Place> = now
                .iter_mut()
                .map(|(at, s)| Place(*at, Parts::new(&mut s.out), s.kept.iter_mut().map(|k| Parts::new(k)).collect()))
                .collect();
            pool().each(jobs.len(), &|j| {
                let (i, part, anew) = jobs[j];
                let Place((tx, ty), out, kept) = &places[i];
                for y in part.1..part.3 {
                    let (iy, ix, n) = (y as usize, part.0 as usize, (part.2 - part.0) as usize);
                    let at = At { level, x: tx * SIDE + part.0, y: ty * SIDE + y, n };
                    // Safety: each job has rows of its own
                    let line = unsafe { out.get((iy * T + ix) * 4, n * 4) };
                    if anew {
                        below(nodes, path, at, |depth, d| {
                            for (c, d) in d.iter().enumerate() {
                                unsafe { kept[depth].get((iy * 4 + c) * T + ix, n) }.copy_from_slice(&d[..n]);
                            }
                        });
                    }
                    let mut d = [[0.0; T]; 4];
                    if path.is_empty() {
                        mix(nodes, at, &mut d, None, 0);
                    } else {
                        let kept: Vec<&[f32]> = kept.iter().map(|k| unsafe { &*k.get(iy * 4 * T, 4 * T) }).collect();
                        mix(nodes, at, &mut d, Some(&Cut { path, kept: &kept, column: ix }), 0);
                    }
                    if let Some(look) = look {
                        straight(&mut d, n);
                        look.run(&mut d, n);
                        let [r, g, b, a] = &mut d;
                        [r, g, b].into_iter().for_each(|c| c[..n].iter_mut().zip(&a[..n]).for_each(|(c, a)| *c *= a));
                    }
                    shown(&d, line, n);
                }
            });
        }
        for ((tx, ty), s) in now {
            let (x, y) = (tx * SIDE, ty * SIDE);
            let p = inside.and(&Rect(x, y, x + SIDE, y + SIDE));
            let n = (p.2 - p.0) as usize * 4;
            for py in p.1..p.3 {
                let from = ((py - y) as usize * T + (p.0 - x) as usize) * 4;
                let to = ((py - r.1) as usize * wide + (p.0 - r.0) as usize) * 4;
                out[to..to + n].copy_from_slice(&s.out[from..from + n]);
            }
            self.tiles.insert((level, tx, ty), s);
        }
        self.drop_old();
    }

    fn drop_old(&mut self) {
        let on_screen = self.tiles.values().filter(|s| s.used == self.count).count();
        if self.tiles.len() <= on_screen + SPARE {
            return;
        }
        let mut ages: Vec<u64> = self.tiles.values().map(|s| s.used).collect();
        ages.sort_unstable();
        let limit = ages[self.tiles.len() - on_screen - SPARE / 2];
        let count = self.count;
        self.tiles.retain(|_, s| s.used == count || s.used >= limit);
    }
}

simd! {
/// Mixed floats as screen bytes.
fn shown(d: &[[f32; T]; 4], line: &mut [u8], n: usize) {
    let [r, g, b, a] = d;
    let (r, g, b, a) = (&r[..n], &g[..n], &b[..n], &a[..n]);
    for (i, p) in line.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let a = a[i].clamp(0.0, 1.0);
        // never more colour than alpha: Qt takes that as given
        let v = |c: f32| (c.clamp(0.0, a) * 255.0 + 0.5) as u8;
        p[0] = v(b[i]);
        p[1] = v(g[i]);
        p[2] = v(r[i]);
        p[3] = (a * 255.0 + 0.5) as u8;
    }
}
}
