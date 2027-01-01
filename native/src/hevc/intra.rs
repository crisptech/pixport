//! Intra sample prediction (H.265 8.4.4.2): neighbouring sample filtering, planar, DC and the 33
//! angular modes. References come in one array `r` of 4N + 1 samples: r[0..2N] is the left column
//! from p[-1][2N-1] up to p[-1][0], r[2N] is p[-1][-1] and r[2N+1..] is the top row p[0..2N-1][-1]
//! (the order of the substitution search in 8.4.4.2.2).

use super::tables::{INTRA_PRED_ANGLE, INV_ANGLE};

/// p[-1][y]
#[inline(always)]
fn left(r: &[i32], n: usize, y: isize) -> i32 {
    r[(2 * n as isize - 1 - y) as usize]
}

/// p[x][-1] (x = -1 is the corner)
#[inline(always)]
fn top(r: &[i32], n: usize, x: isize) -> i32 {
    r[(2 * n as isize + 1 + x) as usize]
}

/// 8.4.4.2.3: smooths r in place when the mode and size call for it (luma, or 4:4:4 chroma).
fn filter_refs(r: &mut [i32], n: usize, mode: u32, strong: bool, bit_depth: u32) {
    if mode == 1 || n == 4 {
        return;
    }
    let dist = (mode as i32 - 26).abs().min((mode as i32 - 10).abs());
    let thres = match n {
        8 => 7,
        16 => 1,
        _ => 0,
    };
    if dist <= thres {
        return;
    }
    let len = 4 * n + 1;
    let corner = r[2 * n];
    let bottom = r[0]; // p[-1][2N-1]
    let right = r[4 * n]; // p[2N-1][-1]
    if strong
        && n == 32
        && (corner + right - 2 * top(r, n, n as isize - 1)).abs() < (1 << (bit_depth - 5))
        && (corner + bottom - 2 * left(r, n, n as isize - 1)).abs() < (1 << (bit_depth - 5))
    {
        // bi-linear: pF[-1][y] = ((63 - y) * corner + (y + 1) * bottom + 32) >> 6, likewise the top
        for y in 0..63usize {
            r[63 - y] = ((63 - y as i32) * corner + (y as i32 + 1) * bottom + 32) >> 6;
        }
        for x in 0..63usize {
            r[65 + x] = ((63 - x as i32) * corner + (x as i32 + 1) * right + 32) >> 6;
        }
        return;
    }
    let mut f = [0i32; 129];
    f[0] = r[0];
    f[len - 1] = r[len - 1];
    for i in 1..len - 1 {
        f[i] = (r[i - 1] + 2 * r[i] + r[i + 1] + 2) >> 2;
    }
    r[..len].copy_from_slice(&f[..len]);
}

/// Writes the prediction of an n x n block (n = 4..32) at `dst` (row stride `stride`).
///
/// # Safety
/// `dst` must be valid for n rows of n samples at `stride`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn predict(
    r: &mut [i32; 129],
    n: usize,
    mode: u32,
    luma: bool,
    bit_depth: u32,
    strong: bool,
    edge_filters: bool,
    dst: *mut u16,
    stride: usize,
) {
    if luma {
        filter_refs(r, n, mode, strong, bit_depth);
    }
    let maxv = (1i32 << bit_depth) - 1;
    let put = |x: usize, y: usize, v: i32| unsafe { *dst.add(y * stride + x) = v as u16 };
    let log2 = n.trailing_zeros();
    match mode {
        0 => {
            let tr = top(r, n, n as isize);
            let bl = left(r, n, n as isize);
            for y in 0..n {
                let l = left(r, n, y as isize);
                for x in 0..n {
                    let t = top(r, n, x as isize);
                    let v = ((n - 1 - x) as i32 * l + (x + 1) as i32 * tr + (n - 1 - y) as i32 * t + (y + 1) as i32 * bl + n as i32)
                        >> (log2 + 1);
                    put(x, y, v);
                }
            }
        }
        1 => {
            let mut sum = n as i32;
            for i in 0..n {
                sum += top(r, n, i as isize) + left(r, n, i as isize);
            }
            let dc = sum >> (log2 + 1);
            for y in 0..n {
                for x in 0..n {
                    put(x, y, dc);
                }
            }
            if luma && n < 32 && edge_filters {
                put(0, 0, (left(r, n, 0) + 2 * dc + top(r, n, 0) + 2) >> 2);
                for x in 1..n {
                    put(x, 0, (top(r, n, x as isize) + 3 * dc + 2) >> 2);
                }
                for y in 1..n {
                    put(0, y, (left(r, n, y as isize) + 3 * dc + 2) >> 2);
                }
            }
        }
        _ => {
            let angle = INTRA_PRED_ANGLE[mode as usize];
            // ref[] with ref[0] = p[-1][-1]; indices -n..2n through an offset of n
            let mut refa = [0i32; 3 * 32 + 2];
            let base = n;
            let vertical = mode >= 18;
            // main reference: the top row for vertical modes, the left column for horizontal ones
            let main = |k: isize| if vertical { top(r, n, k) } else { left(r, n, k) };
            let side = |k: isize| if vertical { left(r, n, k) } else { top(r, n, k) };
            for x in 0..=n {
                refa[base + x] = main(x as isize - 1);
            }
            if angle < 0 {
                let last = (n as i32 * angle) >> 5;
                if last < -1 {
                    let inv = INV_ANGLE[mode as usize - 11];
                    let mut x = -1i32;
                    while x >= last {
                        refa[(base as i32 + x) as usize] = side(-1 + ((x * inv + 128) >> 8) as isize);
                        x -= 1;
                    }
                }
            } else {
                for x in n + 1..=2 * n {
                    refa[base + x] = main(x as isize - 1);
                }
            }
            for j in 0..n {
                let pos = (j as i32 + 1) * angle;
                let idx = pos >> 5;
                let fact = pos & 31;
                for i in 0..n {
                    let k = (base as i32 + i as i32 + idx + 1) as usize;
                    let v = if fact != 0 { ((32 - fact) * refa[k] + fact * refa[k + 1] + 16) >> 5 } else { refa[k] };
                    if vertical {
                        put(i, j, v);
                    } else {
                        put(j, i, v);
                    }
                }
            }
            if luma && n < 32 && edge_filters {
                if mode == 26 {
                    for y in 0..n {
                        put(0, y, (top(r, n, 0) + ((left(r, n, y as isize) - top(r, n, -1)) >> 1)).clamp(0, maxv));
                    }
                } else if mode == 10 {
                    for x in 0..n {
                        put(x, 0, (left(r, n, 0) + ((top(r, n, x as isize) - top(r, n, -1)) >> 1)).clamp(0, maxv));
                    }
                }
            }
        }
    }
}
