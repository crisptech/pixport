//! A stroke: round dabs along the way of the pen, gathered as coverage and then put on the layer as it was before, so a
//! stroke that crosses itself gets no darker than its opacity.
use super::blend::{atop, over, straight, Mode};
use super::tiles::{store, Buf, Depth, Plane, Rect, T};

#[derive(Clone, Copy, Debug)]
pub struct Brush {
    pub size: f32,     // pixels across
    pub hardness: f32, // 0 soft all the way .. 1 a sharp edge
    pub flow: f32,     // what one dab puts down
    pub spacing: f32,  // between dabs, in parts of the size
    pub thin: bool,    // a light pen makes it smaller
    pub faint: bool,   // a light pen makes it fainter
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Does {
    Paint(Mode),
    Erase,
}

pub struct Stroke {
    pub id: u64,
    pub on_mask: bool,
    pub brush: Brush,
    pub colour: [f32; 3],
    pub opacity: f32,
    pub does: Does,
    pub keep_alpha: bool,
    pub before: Plane,
    /// Where a clone's colours come from: what to read, and how far from the place painted.
    pub from: Option<(Plane, i64, i64)>,
    cover: Plane,
    last: Option<(f32, f32, f32)>,
    leans: (f32, f32), // how far the pen leant to the right and down there (0 upright .. 1 lying down)
    to_go: f32, // along the way until the next dab
}

/// How many times as long as wide the dab of a pen lying down is.
const LONGEST: f32 = 3.0;

struct Dab {
    x: f32,
    y: f32,
    r: f32,
    flow: f32,
    long: f32,       // how many times r it reaches the way the pen leans
    way: (f32, f32), // that way, of length 1
}

impl Dab {
    /// The pixels it may touch.
    fn reach(&self) -> Rect {
        let e = self.r * self.long + 1.0;
        Rect((self.x - e).floor() as i64, (self.y - e).floor() as i64, (self.x + e).ceil() as i64, (self.y + e).ceil() as i64)
    }
}

impl Stroke {
    #[allow(clippy::too_many_arguments)]
    pub fn new(id: u64, on_mask: bool, brush: Brush, colour: [f32; 3], opacity: f32, does: Does, keep_alpha: bool, before: Plane) -> Stroke {
        let cover = Plane::new(Depth::F32, 1, 0.0);
        Stroke { id, on_mask, brush, colour, opacity, does, keep_alpha, before, from: None, cover, last: None, leans: (0.0, 0.0), to_go: 0.0 }
    }

    fn dab(&self, x: f32, y: f32, pen: f32, (lx, ly): (f32, f32)) -> Dab {
        let pen = pen.clamp(0.0, 1.0);
        let size = self.brush.size * if self.brush.thin { pen } else { 1.0 };
        let flow = self.brush.flow * if self.brush.faint { pen } else { 1.0 };
        let lean = lx.hypot(ly);
        let way = if lean > 0.0 { (lx / lean, ly / lean) } else { (1.0, 0.0) };
        Dab { x, y, r: (size / 2.0).max(0.5), flow, long: 1.0 + (LONGEST - 1.0) * lean.min(1.0), way }
    }

    /// The pen went to `points`: x, y (pixels of the document; 0.5, 0.5 is the middle of the first) and its pressure.
    /// Returns the box that changed in `plane`, the layer's pixels or mask. `leans`: how far the pen leans to the right
    /// and down (0 upright .. 1 lying down); its dabs are longer that way. All the dabs go down first and the layer
    /// is written once, tile by tile: what it looks like depends on the whole coverage only.
    pub fn to(&mut self, plane: &mut Plane, points: &[(f32, f32, f32)], leans: (f32, f32), selection: Option<&Plane>) -> Rect {
        let mut dabs = vec![];
        points.iter().for_each(|&(x, y, pen)| self.along(x, y, pen, leans, &mut dabs));
        let boxes: Vec<Rect> = dabs.iter().map(Dab::reach).collect();
        let hard = self.brush.hardness;
        self.cover.change_in(&boxes, &|t, tx, ty, b| {
            let Buf::F32(t) = t else { unreachable!() };
            for (d, e) in dabs.iter().zip(&boxes) {
                let (y0, y1) = ((e.1 - ty).max(b.1 as i64), (e.3 - ty).min(b.3 as i64));
                let (x0, x1) = ((e.0 - tx).max(b.0 as i64), (e.2 - tx).min(b.2 as i64));
                if x0 >= x1 {
                    continue;
                }
                for y in y0..y1 {
                    let line = &mut t[y as usize * T + x0 as usize..y as usize * T + x1 as usize];
                    let (dx, dy) = ((tx + x0) as f32 + 0.5 - d.x, (ty + y) as f32 + 0.5 - d.y);
                    if d.long == 1.0 {
                        dab_row(line, dx, dy, d.r, hard, d.flow);
                    } else {
                        long_row(line, dx, dy, d, hard);
                    }
                }
            }
        });
        self.put(plane, &boxes, selection);
        boxes.iter().fold(Rect(0, 0, 0, 0), |a, b| a.or(b))
    }

    /// The dabs on the way from where the pen was to x, y.
    fn along(&mut self, x: f32, y: f32, pen: f32, leans: (f32, f32), dabs: &mut Vec<Dab>) {
        match self.last {
            None => {
                let d = self.dab(x, y, pen, leans);
                self.to_go = self.step(&d);
                dabs.push(d);
            }
            Some((lx, ly, lp)) => {
                let way = (x - lx).hypot(y - ly);
                let (ax, ay) = self.leans;
                let mut at = self.to_go;
                while at <= way && way > 0.0 {
                    let k = at / way;
                    let d = self.dab(lx + (x - lx) * k, ly + (y - ly) * k, lp + (pen - lp) * k, (ax + (leans.0 - ax) * k, ay + (leans.1 - ay) * k));
                    at += self.step(&d);
                    dabs.push(d);
                }
                self.to_go = at - way;
            }
        }
        (self.last, self.leans) = (Some((x, y, pen)), leans);
    }

    /// All of `r` at once, as if a stroke had covered it.
    pub fn flood(&mut self, plane: &mut Plane, r: Rect, selection: Option<&Plane>) {
        self.cover = Plane::new(Depth::F32, 1, 1.0);
        self.put(plane, &[r], selection);
    }

    /// How much the stroke covers, before its opacity and the selection.
    pub fn cover(&self) -> &Plane {
        &self.cover
    }

    fn step(&self, d: &Dab) -> f32 {
        (d.r * 2.0 * self.brush.spacing).max(0.5)
    }

    /// The layer as it was, with the coverage so far on it, in `boxes`.
    fn put(&self, plane: &mut Plane, boxes: &[Rect], selection: Option<&Plane>) {
        let (ch, before, cover) = (plane.ch, &self.before, &self.cover);
        plane.change_in(boxes, &|t, tx, ty, b| {
            let n = b.2 - b.0;
            for y in b.1..b.3 {
                let (px, py) = (tx + b.0 as i64, ty + y as i64);
                let mut k = [[0.0; T]; 4];
                if !cover.row(0, px, py, n, &mut k) {
                    if cover.outside == 0.0 {
                        continue;
                    }
                    k[0] = [cover.outside; T];
                }
                k[0][..n].iter_mut().for_each(|k| *k *= self.opacity);
                if let Some(s) = selection {
                    let mut q = [[s.outside; T]; 4];
                    s.row(0, px, py, n, &mut q);
                    k[0][..n].iter_mut().zip(&q[0]).for_each(|(k, q)| *k *= q);
                }
                let mut d = [[before.outside; T]; 4];
                before.row(0, px, py, n, &mut d);
                let was = d;
                if ch == 1 {
                    let to = if self.does == Does::Erase { 0.0 } else { self.colour[0] };
                    d[0][..n].iter_mut().zip(&k[0]).for_each(|(d, k)| *d += (to - *d) * k);
                } else if self.does == Does::Erase {
                    d[3][..n].iter_mut().zip(&k[0]).for_each(|(d, k)| *d *= 1.0 - k);
                } else if let Does::Paint(mode) = self.does {
                    let [r, g, b, a] = &mut d;
                    [r, g, b].into_iter().for_each(|c| c[..n].iter_mut().zip(&a[..n]).for_each(|(c, a)| *c *= a));
                    let mut s = [[self.colour[0]; T], [self.colour[1]; T], [self.colour[2]; T], k[0]];
                    if let Some((from, dx, dy)) = &self.from {
                        if !from.row(0, px + dx, py + dy, n, &mut s) {
                            continue;
                        }
                        s[3][..n].iter_mut().zip(&k[0]).for_each(|(a, k)| *a *= k);
                    }
                    if self.keep_alpha { atop(mode, &mut d, &s, 1.0, n) } else { over(mode, &mut d, &s, 1.0, n) }
                    straight(&mut d, n);
                }
                // where nothing is put down, not even a clear pixel's colour changes
                for (d, w) in d[..ch].iter_mut().zip(&was) {
                    d[..n].iter_mut().zip(&w[..n]).zip(&k[0]).for_each(|((d, w), k)| if *k == 0.0 { *d = *w });
                }
                store(t, (y * T + b.0) * ch, ch, 0, n, &d);
            }
        });
    }
}

simd! {
/// One row of a dab put down on the coverage: `dx` is how far the first pixel's middle lies right of the dab's.
fn dab_row(line: &mut [f32], dx: f32, dy: f32, r: f32, hard: f32, flow: f32) {
    // from full to nothing over the soft part, and over a pixel at least so that the edge is smooth
    let soft = (r * (1.0 - hard)).max(1.0);
    let end = r + 0.5 * (1.0 - (soft - 1.0).min(1.0)); // a hard dab's edge is in the middle of that pixel
    for (i, o) in line.iter_mut().enumerate() {
        let x = dx + i as f32;
        let k = ((end - (x * x + dy * dy).sqrt()) / soft).clamp(0.0, 1.0);
        let k = k * k * (3.0 - 2.0 * k) * flow;
        *o += (1.0 - *o) * k;
    }
}
}

simd! {
/// The same for a dab that is longer one way.
fn long_row(line: &mut [f32], dx: f32, dy: f32, d: &Dab, hard: f32) {
    let (wx, wy) = d.way;
    for (i, o) in line.iter_mut().enumerate() {
        let x = dx + i as f32;
        let (u, v) = ((x * wx + dy * wy) / d.long, dy * wx - x * wy);
        let far = (u * u + v * v).sqrt().max(1e-6);
        // what a pixel is there, counted as `far` is: its edge is as sharp at the long ends as at the sides
        let pixel = ((u / d.long) * (u / d.long) + v * v).sqrt().max(1e-6 / d.long) / far;
        let soft = (d.r * (1.0 - hard)).max(pixel);
        let end = d.r + 0.5 * pixel * (1.0 - (soft / pixel - 1.0).min(1.0));
        let k = ((end - far) / soft).clamp(0.0, 1.0);
        let k = k * k * (3.0 - 2.0 * k) * d.flow;
        *o += (1.0 - *o) * k;
    }
}
}
