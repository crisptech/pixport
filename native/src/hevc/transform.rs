//! Scaling (dequantization, 8.6.3) and the inverse transforms (8.6.4): DCT 4 to 32, the 4x4 DST,
//! transform skip and bypass, adding the residual to the prediction already in the picture (8.6.7).
//! Coefficients are row-major: c[y * n + x], x the horizontal frequency.

use super::tables::{dct32, DST4};
use std::sync::OnceLock;

pub const LEVEL_SCALE: [i64; 6] = [40, 45, 51, 57, 64, 72];

fn matrix() -> &'static [[i32; 32]; 32] {
    static M: OnceLock<[[i32; 32]; 32]> = OnceLock::new();
    M.get_or_init(dct32)
}

/// 8.6.3 in place. `m` is the scaling factor matrix (row-major, n x n) or None for flat 16.
/// Only coefficients up to (max_x, max_y) can be non-zero.
pub fn dequant(c: &mut [i32], n: usize, qp: i32, bit_depth: u32, m: Option<&[u8]>, max_x: usize, max_y: usize) {
    let log2 = n.trailing_zeros();
    let bd_shift = bit_depth + log2 - 5; // BitDepth + Log2(nTbS) + 10 - 15
    let add = 1i64 << (bd_shift - 1);
    let scale = LEVEL_SCALE[(qp % 6) as usize] << (qp / 6);
    for y in 0..=max_y {
        for x in 0..=max_x {
            let i = y * n + x;
            let v = c[i];
            if v != 0 {
                let f = m.map_or(16, |m| m[i] as i64);
                c[i] = (((v as i64 * f * scale) + add) >> bd_shift).clamp(-32768, 32767) as i32;
            }
        }
    }
}

/// One inverse transform of N inputs (only the first `nz` may be non-zero) into N outputs: the
/// basis rows of the non-zero inputs, weighted and summed (rows of N lanes, which vectorize).
#[inline(always)]
fn inv1d<const N: usize>(input: &[i32], stride_in: usize, nz: usize, dst: bool, out: &mut [i32; 32]) {
    let m = matrix();
    let step = 32 / N;
    let o = &mut out[..N];
    o.fill(0);
    for j in 0..nz.min(N) {
        let v = input[j * stride_in];
        if v == 0 {
            continue;
        }
        let row: &[i32] = if dst { &DST4[j] } else { &m[j * step][..N] };
        for (a, &b) in o.iter_mut().zip(row) {
            *a = a.wrapping_add(b.wrapping_mul(v));
        }
    }
}

/// Inverse transform of c (n x n, non-zero only in [0..=max_x] x [0..=max_y]) added to the n x n
/// block at dst.
///
/// # Safety
/// `dst` must be valid for n rows of n samples at `stride`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn inverse_add(c: &[i32], n: usize, max_x: usize, max_y: usize, dst4: bool, bit_depth: u32, dst: *mut u16, stride: usize) {
    #[cfg(target_arch = "x86_64")]
    if super::simd::avx2() {
        return inverse_add_avx2(c, n, max_x, max_y, dst4, bit_depth, dst, stride);
    }
    inverse_add_any(c, n, max_x, max_y, dst4, bit_depth, dst, stride)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn inverse_add_avx2(c: &[i32], n: usize, max_x: usize, max_y: usize, dst4: bool, bit_depth: u32, dst: *mut u16, stride: usize) {
    inverse_add_any(c, n, max_x, max_y, dst4, bit_depth, dst, stride)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn inverse_add_any(c: &[i32], n: usize, max_x: usize, max_y: usize, dst4: bool, bit_depth: u32, dst: *mut u16, stride: usize) {
    match n {
        4 => inverse_add_n::<4>(c, max_x, max_y, dst4, bit_depth, dst, stride),
        8 => inverse_add_n::<8>(c, max_x, max_y, false, bit_depth, dst, stride),
        16 => inverse_add_n::<16>(c, max_x, max_y, false, bit_depth, dst, stride),
        _ => inverse_add_n::<32>(c, max_x, max_y, false, bit_depth, dst, stride),
    }
}

#[inline(always)]
unsafe fn inverse_add_n<const N: usize>(c: &[i32], max_x: usize, max_y: usize, dst4: bool, bit_depth: u32, dst: *mut u16, stride: usize) {
    // first stage: columns (over y) for each x with data, kept transposed (gt[x][y]) so the
    // second stage reads rows
    let mut gt = [[0i32; 32]; 32];
    let mut col = [0i32; 32];
    let mut colin = [0i32; 32];
    for x in 0..=max_x.min(N - 1) {
        for y in 0..=max_y.min(N - 1) {
            colin[y] = c[y * N + x];
        }
        inv1d::<N>(&colin, 1, max_y + 1, dst4, &mut col);
        for y in 0..N {
            gt[y][x] = ((col[y] + 64) >> 7).clamp(-32768, 32767);
        }
    }
    let shift = 20 - bit_depth;
    let add = 1 << (shift - 1);
    let maxv = (1i32 << bit_depth) - 1;
    let mut row = [0i32; 32];
    for (y, g) in gt.iter().enumerate().take(N) {
        inv1d::<N>(g, 1, max_x + 1, dst4, &mut row);
        let p = std::slice::from_raw_parts_mut(dst.add(y * stride), N);
        for (s, &r) in p.iter_mut().zip(row.iter()) {
            let res = (r + add) >> shift;
            *s = (*s as i32 + res).clamp(0, maxv) as u16;
        }
    }
}

/// Transform skip (8.6.2, nTbS 4): r = (d << 7 + rounding) >> (20 - bitDepth), added to dst.
///
/// # Safety
/// As `inverse_add`.
pub unsafe fn skip_add(c: &[i32], n: usize, bit_depth: u32, dst: *mut u16, stride: usize) {
    let ts_shift = 5 + n.trailing_zeros();
    let shift = 20 - bit_depth;
    let add = 1 << (shift - 1);
    let maxv = (1i32 << bit_depth) - 1;
    for y in 0..n {
        let p = dst.add(y * stride);
        for x in 0..n {
            let r = ((c[y * n + x] << ts_shift) + add) >> shift;
            *p.add(x) = (*p.add(x) as i32 + r).clamp(0, maxv) as u16;
        }
    }
}

/// cu_transquant_bypass: the levels are the residual.
///
/// # Safety
/// As `inverse_add`.
pub unsafe fn bypass_add(c: &[i32], n: usize, bit_depth: u32, dst: *mut u16, stride: usize) {
    let maxv = (1i32 << bit_depth) - 1;
    for y in 0..n {
        let p = dst.add(y * stride);
        for x in 0..n {
            *p.add(x) = (*p.add(x) as i32 + c[y * n + x]).clamp(0, maxv) as u16;
        }
    }
}
