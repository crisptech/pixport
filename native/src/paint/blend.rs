//! The blend modes, and a row of a layer put over what is below it.
//!
//! Formulas: W3C Compositing and Blending Level 1 (10.1, 10.2); the linear modes, vivid, pin and hard mix, subtract,
//! divide and the two colour-picking modes as they are commonly published, each kept within 0..1. What is below is held
//! multiplied by its alpha, a layer's own colours are not.
use super::tiles::T;

pub type Row = [[f32; T]; 4];

macro_rules! modes {
    ($($name:ident $key:literal $text:literal),* $(,)?) => {
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        pub enum Mode { $($name),* }
        impl Mode {
            #[cfg(test)]
            pub const ALL: &'static [Mode] = &[$(Mode::$name),*];
            /// By the name W3C and this engine use, or by Photoshop's four letters.
            pub fn named(s: &str) -> Option<Mode> {
                match s { $($key | $text => Some(Mode::$name),)* _ => None }
            }
            pub fn name(self) -> &'static str {
                match self { $(Mode::$name => $text),* }
            }
        }
        pub const NAMES: &[(&str, &str)] = &[$(($text, $key)),*];
    };
}
modes! {
    Normal "norm" "normal", Dissolve "diss" "dissolve",
    Darken "dark" "darken", Multiply "mul " "multiply", ColorBurn "idiv" "color-burn", LinearBurn "lbrn" "linear-burn",
    DarkerColor "dkCl" "darker-color",
    Lighten "lite" "lighten", Screen "scrn" "screen", ColorDodge "div " "color-dodge", LinearDodge "lddg" "linear-dodge",
    LighterColor "lgCl" "lighter-color",
    Overlay "over" "overlay", SoftLight "sLit" "soft-light", HardLight "hLit" "hard-light", VividLight "vLit" "vivid-light",
    LinearLight "lLit" "linear-light", PinLight "pLit" "pin-light", HardMix "hMix" "hard-mix",
    Difference "diff" "difference", Exclusion "smud" "exclusion", Subtract "fsub" "subtract", Divide "fdiv" "divide",
    Hue "hue " "hue", Saturation "sat " "saturation", Color "colr" "color", Luminosity "lum " "luminosity",
}

/// White, or so near it that only rounding keeps it from being: colours lose a little when they are multiplied by their
/// alpha and divided by it again, and two modes have a step there.
const WHITE: f32 = 1.0 - 1e-6;

#[inline(always)]
fn hard_light(b: f32, s: f32) -> f32 {
    if s <= 0.5 { b * 2.0 * s } else { b + (2.0 * s - 1.0) - b * (2.0 * s - 1.0) }
}
#[inline(always)]
fn dodge(b: f32, s: f32) -> f32 {
    if b <= 0.0 { 0.0 } else if s >= 1.0 { 1.0 } else { (b / (1.0 - s)).min(1.0) }
}
#[inline(always)]
fn burn(b: f32, s: f32) -> f32 {
    if b >= WHITE { 1.0 } else if s <= 0.0 { 0.0 } else { 1.0 - ((1.0 - b) / s).min(1.0) }
}
#[inline(always)]
fn soft_light(b: f32, s: f32) -> f32 {
    let d = if b <= 0.25 { ((16.0 * b - 12.0) * b + 4.0) * b } else { b.max(0.0).sqrt() };
    if s <= 0.5 { b - (1.0 - 2.0 * s) * b * (1.0 - b) } else { b + (2.0 * s - 1.0) * (d - b) }
}

#[inline(always)]
fn lum(c: [f32; 3]) -> f32 {
    0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}
#[inline(always)]
fn low(c: [f32; 3]) -> f32 {
    c[0].min(c[1]).min(c[2])
}
#[inline(always)]
fn top(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2])
}
#[inline(always)]
fn set_lum(c: [f32; 3], l: f32) -> [f32; 3] {
    let d = l - lum(c);
    let c = [c[0] + d, c[1] + d, c[2] + d];
    let (l, n, x) = (lum(c), low(c), top(c));
    let k = if n < 0.0 { l / (l - n) } else { 1.0 };
    let c = [l + (c[0] - l) * k, l + (c[1] - l) * k, l + (c[2] - l) * k];
    let k = if x > 1.0 { (1.0 - l) / (x - l) } else { 1.0 };
    [l + (c[0] - l) * k, l + (c[1] - l) * k, l + (c[2] - l) * k]
}
#[inline(always)]
fn set_sat(c: [f32; 3], s: f32) -> [f32; 3] {
    let (n, r) = (low(c), top(c) - low(c));
    let k = if r > 0.0 { s / r } else { 0.0 };
    [(c[0] - n) * k, (c[1] - n) * k, (c[2] - n) * k]
}

/// Calls $go with a closure (below, layer) -> mixed colour for the mode, so each mode's loop is compiled on its own.
macro_rules! with_mode {
    ($m:expr, $go:ident) => {{
        macro_rules! each { // one channel by itself
            ($f:expr) => {{ let f = $f; $go!(|b: [f32; 3], s: [f32; 3]| [f(b[0], s[0]), f(b[1], s[1]), f(b[2], s[2])]) }};
        }
        match $m {
            Mode::Normal | Mode::Dissolve => each!(|_: f32, s: f32| s),
            Mode::Darken => each!(|b: f32, s: f32| b.min(s)),
            Mode::Multiply => each!(|b: f32, s: f32| b * s),
            Mode::ColorBurn => each!(burn),
            Mode::LinearBurn => each!(|b: f32, s: f32| (b + s - 1.0).max(0.0)),
            Mode::DarkerColor => $go!(|b: [f32; 3], s: [f32; 3]| if lum(s) < lum(b) { s } else { b }),
            Mode::Lighten => each!(|b: f32, s: f32| b.max(s)),
            Mode::Screen => each!(|b: f32, s: f32| b + s - b * s),
            Mode::ColorDodge => each!(dodge),
            Mode::LinearDodge => each!(|b: f32, s: f32| (b + s).min(1.0)),
            Mode::LighterColor => $go!(|b: [f32; 3], s: [f32; 3]| if lum(s) > lum(b) { s } else { b }),
            Mode::Overlay => each!(|b: f32, s: f32| hard_light(s, b)),
            Mode::SoftLight => each!(soft_light),
            Mode::HardLight => each!(hard_light),
            Mode::VividLight => each!(|b: f32, s: f32| if s <= 0.5 { burn(b, 2.0 * s) } else { dodge(b, 2.0 * s - 1.0) }),
            Mode::LinearLight => each!(|b: f32, s: f32| (b + 2.0 * s - 1.0).clamp(0.0, 1.0)),
            Mode::PinLight => each!(|b: f32, s: f32| if s <= 0.5 { b.min(2.0 * s) } else { b.max(2.0 * s - 1.0) }),
            Mode::HardMix => each!(|b: f32, s: f32| if b + s >= WHITE { 1.0 } else { 0.0 }),
            Mode::Difference => each!(|b: f32, s: f32| (b - s).abs()),
            Mode::Exclusion => each!(|b: f32, s: f32| b + s - 2.0 * b * s),
            Mode::Subtract => each!(|b: f32, s: f32| (b - s).max(0.0)),
            Mode::Divide => each!(|b: f32, s: f32| if s <= 0.0 { if b > 0.0 { 1.0 } else { 0.0 } } else { (b / s).min(1.0) }),
            Mode::Hue => $go!(|b: [f32; 3], s: [f32; 3]| set_lum(set_sat(s, top(b) - low(b)), lum(b))),
            Mode::Saturation => $go!(|b: [f32; 3], s: [f32; 3]| set_lum(set_sat(b, top(s) - low(s)), lum(b))),
            Mode::Color => $go!(|b: [f32; 3], s: [f32; 3]| set_lum(s, lum(b))),
            Mode::Luminosity => $go!(|b: [f32; 3], s: [f32; 3]| set_lum(b, lum(s))),
        }
    }};
}

/// How a layer that is partly see-through mixes, as Photoshop shows it (measured, see tests/test_paint.py).
#[derive(Clone, Copy, PartialEq)]
enum Part {
    /// The mixed colour goes over what is below by the layer's alpha.
    Result,
    /// The layer's colour goes towards the one that changes nothing by its alpha, and the mixed colour is all there is.
    Colour(f32),
    /// As `Result` for the opacity, as `Colour` for the fill.
    Fill(f32),
}

impl Mode {
    fn part(self) -> Part {
        match self {
            Mode::ColorDodge | Mode::Difference => Part::Colour(0.0),
            Mode::ColorBurn => Part::Colour(1.0),
            Mode::LinearDodge => Part::Fill(0.0),
            Mode::LinearBurn => Part::Fill(1.0),
            Mode::VividLight | Mode::LinearLight | Mode::HardMix => Part::Fill(0.5),
            _ => Part::Result,
        }
    }

    /// A layer's opacity and fill as `over` and `atop` want them: the share its alpha is multiplied by, and the fill.
    pub fn shares(self, opacity: f32, fill: f32) -> (f32, f32) {
        if matches!(self.part(), Part::Fill(_)) { (opacity, fill) } else { (opacity * fill, 1.0) }
    }
}

/// The layer's colours as its mode takes them, and 1 where the mixed colour is all there is.
#[inline(always)]
fn towards(mode: Mode, s: &Row, fill: f32, n: usize) -> (Row, f32) {
    let mut c = *s;
    let [r, g, b, a] = &mut c;
    match mode.part() {
        Part::Colour(rest) => {
            for v in [r, g, b] {
                v[..n].iter_mut().zip(&a[..n]).for_each(|(v, a)| *v = rest + (*v - rest) * a);
            }
            (c, 1.0)
        }
        Part::Fill(rest) if fill < 1.0 && mode != Mode::HardMix => {
            for v in [r, g, b] {
                v[..n].iter_mut().for_each(|v| *v = rest + (*v - rest) * fill);
            }
            (c, 0.0)
        }
        _ => (c, 0.0),
    }
}

/// Hard mix with a fill below 1: a steep slope in place of the step.
#[inline(always)]
fn sloped(b: f32, s: f32, fill: f32) -> f32 {
    ((b + (s - 1.0) * fill) / (1.0 - fill)).clamp(0.0, 1.0)
}

/// Splits rows into `n` long slices the compiler can see are as long as each other.
macro_rules! cut {
    ($d:ident, $n:ident => $r:ident $g:ident $b:ident $a:ident mut) => {
        let [$r, $g, $b, $a] = $d;
        let ($r, $g, $b, $a) = (&mut $r[..$n], &mut $g[..$n], &mut $b[..$n], &mut $a[..$n]);
    };
    ($d:ident, $n:ident => $r:ident $g:ident $b:ident $a:ident) => {
        let [$r, $g, $b, $a] = $d;
        let ($r, $g, $b, $a) = (&$r[..$n], &$g[..$n], &$b[..$n], &$a[..$n]);
    };
}

simd! {
/// The first n pixels of layer row s (its alpha already times mask and opacity, see `Mode::shares`) over d.
pub fn over(mode: Mode, d: &mut Row, s: &Row, fill: f32, n: usize) {
    let n = n.min(T);
    cut!(d, n => dr dg db da mut);
    cut!(s, n => sr sg sb sa);
    if matches!(mode, Mode::Normal | Mode::Dissolve) {
        for i in 0..n {
            let (a, k) = (sa[i], 1.0 - sa[i]);
            dr[i] = a * sr[i] + k * dr[i];
            dg[i] = a * sg[i] + k * dg[i];
            db[i] = a * sb[i] + k * db[i];
            da[i] = a + k * da[i];
        }
        return;
    }
    let (c, whole) = towards(mode, s, fill, n);
    let c = &c;
    cut!(c, n => cr cg cb _ca);
    macro_rules! go {
        ($f:expr) => {{
            let f = $f;
            for i in 0..n {
                let (a, ab) = (sa[i], da[i]);
                let un = if ab > 0.0 { 1.0 / ab } else { 0.0 };
                let m = f([dr[i] * un, dg[i] * un, db[i] * un], [cr[i], cg[i], cb[i]]);
                let w = if a > 0.0 { a.max(whole) } else { 0.0 };
                let (alone, both, k) = (a * fill * (1.0 - ab), w * ab, 1.0 - w);
                dr[i] = alone * sr[i] + both * m[0] + k * dr[i];
                dg[i] = alone * sg[i] + both * m[1] + k * dg[i];
                db[i] = alone * sb[i] + both * m[2] + k * db[i];
                da[i] = alone + ab;
            }
        }};
    }
    if mode == Mode::HardMix && fill < 1.0 {
        return go!(|b: [f32; 3], s: [f32; 3]| [sloped(b[0], s[0], fill), sloped(b[1], s[1], fill), sloped(b[2], s[2], fill)]);
    }
    with_mode!(mode, go)
}
}

simd! {
/// As `over`, but only where d already is something, and d's alpha stays: a clipped layer, or an adjustment.
pub fn atop(mode: Mode, d: &mut Row, s: &Row, fill: f32, n: usize) {
    let n = n.min(T);
    let (s, whole) = towards(mode, s, fill, n);
    let s = &s;
    cut!(d, n => dr dg db da mut);
    cut!(s, n => sr sg sb sa);
    macro_rules! go {
        ($f:expr) => {{
            let f = $f;
            for i in 0..n {
                let (a, ab) = (sa[i], da[i]);
                let un = if ab > 0.0 { 1.0 / ab } else { 0.0 };
                let m = f([dr[i] * un, dg[i] * un, db[i] * un], [sr[i], sg[i], sb[i]]);
                let w = if a > 0.0 { a.max(whole) } else { 0.0 };
                let (both, k) = (w * ab, 1.0 - w);
                dr[i] = both * m[0] + k * dr[i];
                dg[i] = both * m[1] + k * dg[i];
                db[i] = both * m[2] + k * db[i];
            }
        }};
    }
    if mode == Mode::HardMix && fill < 1.0 {
        return go!(|b: [f32; 3], s: [f32; 3]| [sloped(b[0], s[0], fill), sloped(b[1], s[1], fill), sloped(b[2], s[2], fill)]);
    }
    with_mode!(mode, go)
}
}

simd! {
/// Colours no longer multiplied by their alpha.
pub fn straight(d: &mut Row, n: usize) {
    let n = n.min(T);
    cut!(d, n => dr dg db da mut);
    for i in 0..n {
        let un = if da[i] > 0.0 { 1.0 / da[i] } else { 0.0 };
        dr[i] *= un;
        dg[i] *= un;
        db[i] *= un;
    }
}
}

simd! {
/// d goes back to `was` by 1 - k (both multiplied by their alpha).
pub fn between(d: &mut Row, was: &Row, k: &[f32; T], n: usize) {
    for (d, w) in d.iter_mut().zip(was) {
        for ((d, w), k) in d[..n].iter_mut().zip(&w[..n]).zip(&k[..n]) {
            *d = w + (*d - w) * k;
        }
    }
}
}

/// Dissolve: a pixel is there or not, by a pattern that is the same each time for a place.
pub fn dissolve(s: &mut Row, x: i64, y: i64, n: usize) {
    for (i, a) in s[3][..n].iter_mut().enumerate() {
        let mut v = (x as u32).wrapping_add(i as u32).wrapping_mul(0x9E37_79B1) ^ (y as u32).wrapping_mul(0x85EB_CA77);
        v ^= v >> 15;
        v = v.wrapping_mul(0x2C1B_3C6D);
        v ^= v >> 12;
        v = v.wrapping_mul(0x297A_2D39);
        v ^= v >> 15;
        *a = if *a > 0.0 && (v >> 8) as f32 * (1.0 / 16_777_216.0) < *a { 1.0 } else { 0.0 };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one(mode: Mode, b: [f32; 4], s: [f32; 4], clipped: bool) -> [f32; 4] {
        let mut d = [[0.0; T]; 4];
        let mut r = [[0.0; T]; 4];
        for c in 0..4 {
            d[c].fill(if c < 3 { b[c] * b[3] } else { b[3] });
            r[c].fill(s[c]);
        }
        if clipped { atop(mode, &mut d, &r, 1.0, 37) } else { over(mode, &mut d, &r, 1.0, 37) }
        assert!((0..4).all(|c| (1..37).all(|i| d[c][i].to_bits() == d[c][0].to_bits())), "{mode:?}: pixels differ");
        assert!(d[3][37] == b[3], "wrote past the end");
        [d[0][0], d[1][0], d[2][0], d[3][0]]
    }

    #[test]
    fn modes_not_in_the_reference_engine() {
        let opaque = |m, b: f32, s: f32| one(m, [b, b, b, 1.0], [s, s, s, 1.0], false)[0];
        for (m, b, s, want) in [
            (Mode::ColorDodge, 0.0, 1.0, 0.0), (Mode::ColorDodge, 0.1, 1.0, 1.0), (Mode::VividLight, 0.6, 0.25, 0.2), (Mode::VividLight, 0.3, 0.75, 0.6), (Mode::PinLight, 0.6, 0.2, 0.4),
            (Mode::PinLight, 0.3, 0.9, 0.8), (Mode::PinLight, 0.5, 0.6, 0.5), (Mode::HardMix, 0.5, 0.49, 0.0),
            (Mode::HardMix, 0.5, 0.5, 1.0), (Mode::Subtract, 0.7, 0.2, 0.5), (Mode::Subtract, 0.2, 0.7, 0.0),
        ] {
            assert!((opaque(m, b, s) - want).abs() < 1e-6, "{m:?} {b} {s}: {} not {want}", opaque(m, b, s));
        }
        let (light, dark) = ([0.2, 0.9, 0.1, 1.0], [0.9, 0.1, 0.9, 1.0]); // by weight, not by any one channel
        assert_eq!(one(Mode::LighterColor, dark, light, false), light);
        assert_eq!(one(Mode::DarkerColor, dark, light, false), dark);
    }

    #[test]
    fn nothing_below_and_nothing_above() {
        for &m in Mode::ALL {
            let s = [0.3, 0.6, 0.9, 0.5];
            let got = one(m, [0.0; 4], s, false);
            assert!((0..3).all(|c| (got[c] - s[c] * 0.5).abs() < 1e-6) && got[3] == 0.5, "{m:?} over nothing: {got:?}");
            assert_eq!(one(m, [0.0; 4], s, true), [0.0; 4], "{m:?} clipped to nothing");
            let b = [0.25, 0.5, 0.75, 1.0];
            assert_eq!(one(m, b, [0.9, 0.1, 0.4, 0.0], false), b, "{m:?} with nothing in it");
            let got = one(m, b, [0.0, 0.5, 1.0, 1.0], true);
            assert!(got.iter().all(|v| v.is_finite() && (-1e-6..=1.000001).contains(v)), "{m:?}: {got:?}");
        }
    }

    #[test]
    fn white_below_stays_white_whatever_its_alpha() {
        for a in 1..=255 {
            let (a, v) = (a as f32 / 255.0, a as f32 / 255.0);
            let burnt = one(Mode::ColorBurn, [1.0, 1.0, 1.0, a], [0.0, 0.0, 0.0, 1.0], true);
            assert!((burnt[0] - a).abs() < 1e-6, "burnt, alpha {a}: {burnt:?}");
            let mixed = one(Mode::HardMix, [v, v, v, a], [1.0 - v, 1.0 - v, 1.0 - v, 1.0], true);
            assert!((mixed[0] - a).abs() < 1e-6, "hard mix of {v}: {mixed:?}");
        }
    }

    #[test]
    fn dissolve_keeps_the_share_and_stays_put() {
        let mut hits = 0;
        for y in 0..100 {
            let mut s = [[0.3; T]; 4];
            dissolve(&mut s, 1000, y, T);
            assert!(s[3].iter().all(|a| *a == 0.0 || *a == 1.0));
            hits += s[3].iter().filter(|a| **a == 1.0).count();
            let mut t = [[0.3; T]; 4];
            dissolve(&mut t, 1100, y, 50);
            assert_eq!(t[3][..50], s[3][100..150]);
        }
        assert!((hits as f32 / 25600.0 - 0.3).abs() < 0.01, "{hits}");
    }

    #[test]
    fn names_are_found_both_ways() {
        assert_eq!(NAMES.len(), 27);
        for (text, key) in NAMES {
            assert_eq!(Mode::named(text), Mode::named(key));
            assert_eq!(Mode::named(text).unwrap().name(), *text);
        }
        assert_eq!(Mode::named("nope"), None);
    }
}
