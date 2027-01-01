//! In-loop filters of an intra picture: deblocking (H.265 8.7.2; every edge marked is a bS 2 edge,
//! since all blocks are intra) and sample adaptive offset (8.7.3). Both work on bands of rows so
//! several threads can share a picture.

use super::ctu::PicCtx;
use super::picture::{E_HOR, E_VER, F_PCM_LF_OFF};
use super::tables::{qpc_420, BETA_TABLE, TC_TABLE};

#[inline(always)]
fn seg_of(p: &PicCtx, x: usize, y: usize) -> usize {
    let s = p.pic.slice_of(p.geo.ctb_of(x, y));
    if s == u32::MAX { 0 } else { s as usize }
}

#[inline(always)]
fn i4(p: &PicCtx, x: usize, y: usize) -> usize {
    (y >> 2) * p.geo.w4 + (x >> 2)
}

/// Filters one 4-sample luma edge segment. `at(k, i)` addresses sample i (negative: p side) of
/// line k across the edge; (xq, yq) is q0 of line 0, (xp, yp) is p0 of line 0.
///
/// # Safety
/// `base` must point at q0 of line 0 with `along` the step between lines and `across` the step
/// over the edge, valid for 4 samples each side.
#[allow(clippy::too_many_arguments)]
unsafe fn luma_edge(base: *mut u16, along: isize, across: isize, qp_p: i32, qp_q: i32, beta_off: i32, tc_off: i32, bd: u32, keep_p: bool, keep_q: bool) {
    let px = |k: isize, i: isize| -> i32 { *base.offset(k * along - (i + 1) * across) as i32 };
    let qx = |k: isize, i: isize| -> i32 { *base.offset(k * along + i * across) as i32 };
    let qpl = (qp_q + qp_p + 1) >> 1;
    let qb = (qpl + (beta_off << 1)).clamp(0, 51);
    let beta = (BETA_TABLE[qb as usize] as i32) << (bd - 8);
    let qt = (qpl + 2 + (tc_off << 1)).clamp(0, 53); // bS 2
    let tc = (TC_TABLE[qt as usize] as i32) << (bd - 8);
    if tc == 0 && beta == 0 {
        return;
    }
    let dp0 = (px(0, 2) - 2 * px(0, 1) + px(0, 0)).abs();
    let dp3 = (px(3, 2) - 2 * px(3, 1) + px(3, 0)).abs();
    let dq0 = (qx(0, 2) - 2 * qx(0, 1) + qx(0, 0)).abs();
    let dq3 = (qx(3, 2) - 2 * qx(3, 1) + qx(3, 0)).abs();
    let dpq0 = dp0 + dq0;
    let dpq3 = dp3 + dq3;
    let dp = dp0 + dp3;
    let dq = dq0 + dq3;
    let d = dpq0 + dpq3;
    if d >= beta {
        return;
    }
    let dsam = |k: isize, dpq: i32| -> bool {
        dpq < (beta >> 2) && (px(k, 3) - px(k, 0)).abs() + (qx(k, 0) - qx(k, 3)).abs() < (beta >> 3) && (px(k, 0) - qx(k, 0)).abs() < ((5 * tc + 1) >> 1)
    };
    let strong = dsam(0, 2 * dpq0) && dsam(3, 2 * dpq3);
    let dep = dp < ((beta + (beta >> 1)) >> 3);
    let deq = dq < ((beta + (beta >> 1)) >> 3);
    let maxv = (1i32 << bd) - 1;
    for k in 0..4isize {
        let (p0, p1, p2, p3) = (px(k, 0), px(k, 1), px(k, 2), px(k, 3));
        let (q0, q1, q2, q3) = (qx(k, 0), qx(k, 1), qx(k, 2), qx(k, 3));
        let pp = |i: isize| base.offset(k * along - (i + 1) * across);
        let qq = |i: isize| base.offset(k * along + i * across);
        if strong {
            let t2 = 2 * tc;
            if !keep_p {
                *pp(0) = ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3).clamp(p0 - t2, p0 + t2) as u16;
                *pp(1) = ((p2 + p1 + p0 + q0 + 2) >> 2).clamp(p1 - t2, p1 + t2) as u16;
                *pp(2) = ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3).clamp(p2 - t2, p2 + t2) as u16;
            }
            if !keep_q {
                *qq(0) = ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3).clamp(q0 - t2, q0 + t2) as u16;
                *qq(1) = ((p0 + q0 + q1 + q2 + 2) >> 2).clamp(q1 - t2, q1 + t2) as u16;
                *qq(2) = ((p0 + q0 + q1 + 3 * q2 + 2 * q3 + 4) >> 3).clamp(q2 - t2, q2 + t2) as u16;
            }
        } else {
            let mut delta = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4;
            if delta.abs() >= tc * 10 {
                continue;
            }
            delta = delta.clamp(-tc, tc);
            if !keep_p {
                *pp(0) = (p0 + delta).clamp(0, maxv) as u16;
                if dep {
                    let dp = ((((p2 + p0 + 1) >> 1) - p1 + delta) >> 1).clamp(-(tc >> 1), tc >> 1);
                    *pp(1) = (p1 + dp).clamp(0, maxv) as u16;
                }
            }
            if !keep_q {
                *qq(0) = (q0 - delta).clamp(0, maxv) as u16;
                if deq {
                    let dq = ((((q2 + q0 + 1) >> 1) - q1 - delta) >> 1).clamp(-(tc >> 1), tc >> 1);
                    *qq(1) = (q1 + dq).clamp(0, maxv) as u16;
                }
            }
        }
    }
}

/// # Safety
/// As `luma_edge`, for 2 samples each side.
#[allow(clippy::too_many_arguments)]
unsafe fn chroma_edge(base: *mut u16, along: isize, across: isize, qp_p: i32, qp_q: i32, pic_off: i32, tc_off: i32, bd: u32, keep_p: bool, keep_q: bool) {
    let qpi = ((qp_q + qp_p + 1) >> 1) + pic_off;
    let qpc = qpc_420(qpi);
    let q = (qpc + 2 + (tc_off << 1)).clamp(0, 53);
    let tc = (TC_TABLE[q as usize] as i32) << (bd - 8);
    if tc == 0 {
        return;
    }
    let maxv = (1i32 << bd) - 1;
    for k in 0..4isize {
        let p0p = base.offset(k * along - across);
        let p1 = *base.offset(k * along - 2 * across) as i32;
        let q0p = base.offset(k * along);
        let q1 = *base.offset(k * along + across) as i32;
        let (p0, q0) = (*p0p as i32, *q0p as i32);
        let delta = ((((q0 - p0) << 2) + p1 - q1 + 4) >> 3).clamp(-tc, tc);
        if !keep_p {
            *p0p = (p0 + delta).clamp(0, maxv) as u16;
        }
        if !keep_q {
            *q0p = (q0 - delta).clamp(0, maxv) as u16;
        }
    }
}

/// Deblocks the vertical edges (vertical = true) or the horizontal edges of luma rows y0..y1
/// (multiples of 8; horizontal edges at y0 belong to this band).
pub fn deblock(p: &PicCtx, vertical: bool, y0: usize, y1: usize) {
    let g = p.geo;
    let (w, h) = (g.width, g.height);
    let bd_y = p.sps.bit_depth_y;
    let bd_c = p.sps.bit_depth_c;
    let flag = if vertical { E_VER } else { E_HOR };
    let s0 = p.pic.stride[0] as isize;
    let (along, across) = if vertical { (s0, 1isize) } else { (1, s0) };
    let y1 = y1.min(h);
    // luma
    let mut y = y0;
    while y < y1 {
        let mut x = 0;
        while x < w {
            let k = i4(p, x, y);
            let e = p.pic.get4(p.pic.edges, k);
            if e & flag != 0 {
                let (xp, yp) = if vertical { (x - 1, y) } else { (x, y - 1) };
                let kp = i4(p, xp, yp);
                let seg = &p.segs[seg_of(p, x, y)];
                if let Some(base) = p.pic.at(0, x, y, 1) {
                    let keep_q = p.pic.get4(p.pic.flags, k) & F_PCM_LF_OFF != 0;
                    let keep_p = p.pic.get4(p.pic.flags, kp) & F_PCM_LF_OFF != 0;
                    unsafe {
                        luma_edge(base, along, across, p.pic.qp_at(kp), p.pic.qp_at(k), seg.beta_offset_div2, seg.tc_offset_div2, bd_y, keep_p, keep_q);
                    }
                }
            }
            x += if vertical { 8 } else { 4 };
        }
        y += if vertical { 4 } else { 8 };
    }
    if !g.chroma {
        return;
    }
    // chroma: edges on its own 8x8 grid (16 luma samples apart), 4 chroma samples a segment
    let sc = p.pic.stride[1] as isize;
    let (along, across) = if vertical { (sc, 1isize) } else { (1, sc) };
    let mut y = y0;
    while y < y1 {
        if !vertical && !y.is_multiple_of(16) {
            y += 8;
            continue;
        }
        let mut x = 0;
        while x < w {
            if vertical && x % 16 != 0 {
                x += 8;
                continue;
            }
            let k = i4(p, x, y);
            if p.pic.get4(p.pic.edges, k) & flag != 0 {
                let (xp, yp) = if vertical { (x - 1, y) } else { (x, y - 1) };
                let kp = i4(p, xp, yp);
                let seg = &p.segs[seg_of(p, x, y)];
                let keep_q = p.pic.get4(p.pic.flags, k) & F_PCM_LF_OFF != 0;
                let keep_p = p.pic.get4(p.pic.flags, kp) & F_PCM_LF_OFF != 0;
                let (qp_p, qp_q) = (p.pic.qp_at(kp), p.pic.qp_at(k));
                for (c, off) in [(1usize, p.pps.cb_qp_offset), (2, p.pps.cr_qp_offset)] {
                    if let Some(base) = p.pic.at(c, x / 2, y / 2, 1) {
                        unsafe { chroma_edge(base, along, across, qp_p, qp_q, off, seg.tc_offset_div2, bd_c, keep_p, keep_q) };
                    }
                }
            }
            x += 8;
        }
        y += 8;
    }
}

/// SAO (8.7.3) of the CTB rows ry0..ry1, reading the deblocked planes `src` and writing `dst`
/// (which starts as a copy of them).
///
/// # Safety
/// src and dst are the picture's planes and their copies (same layout as the picture).
pub unsafe fn sao(p: &PicCtx, src: [*const u16; 3], dst: [*mut u16; 3], ry0: usize, ry1: usize) {
    let g = p.geo;
    let comps = if g.chroma { 3 } else { 1 };
    for ry in ry0..ry1.min(g.hctb) {
        for rx in 0..g.wctb {
            let rs = ry * g.wctb + rx;
            let s = p.pic.slice_of(rs);
            if s == u32::MAX {
                continue;
            }
            let seg = &p.segs[s as usize];
            let params = p.pic.sao_at(rs);
            for (c, sp) in params.iter().enumerate().take(comps) {
                if sp.kind == 0 || (c == 0 && !seg.sao_luma) || (c > 0 && !seg.sao_chroma) {
                    continue;
                }
                let sub = if c == 0 { 1 } else { 2 };
                let ctb = g.ctb / sub;
                let (pw, ph) = (g.width / sub, g.height / sub);
                let (x0, y0) = (rx * ctb, ry * ctb);
                let (x1, y1) = ((x0 + ctb).min(pw), (y0 + ctb).min(ph));
                let stride = p.pic.stride[c];
                let bd = if c == 0 { p.sps.bit_depth_y } else { p.sps.bit_depth_c };
                let maxv = (1i32 << bd) - 1;
                let s_ptr = src[c];
                let d_ptr = dst[c];
                let keep_any = p.sps.pcm_loop_filter_disabled || p.pps.transquant_bypass;
                if sp.kind == 1 {
                    let mut table = [0usize; 32];
                    for k in 0..4 {
                        table[(k + sp.class as usize) & 31] = k + 1;
                    }
                    let shift = bd - 5;
                    for y in y0..y1 {
                        for x in x0..x1 {
                            if keep_any && p.pic.get4(p.pic.flags, i4(p, x * sub, y * sub)) & F_PCM_LF_OFF != 0 {
                                continue;
                            }
                            let v = *s_ptr.add(y * stride + x) as i32;
                            let b = table[(v >> shift) as usize];
                            if b != 0 {
                                *d_ptr.add(y * stride + x) = (v + sp.offsets[b] as i32).clamp(0, maxv) as u16;
                            }
                        }
                    }
                    continue;
                }
                let (hp, vp): ([isize; 2], [isize; 2]) = match sp.class {
                    0 => ([-1, 1], [0, 0]),
                    1 => ([0, 0], [-1, 1]),
                    2 => ([-1, 1], [-1, 1]),
                    _ => ([1, -1], [-1, 1]),
                };
                // neighbour CTBs in another slice or tile need the per-sample checks of 8.7.3.2
                let mut simple = true;
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        let (nx, ny) = (rx as isize + dx, ry as isize + dy);
                        if nx < 0 || ny < 0 || nx >= g.wctb as isize || ny >= g.hctb as isize {
                            continue;
                        }
                        let n = ny as usize * g.wctb + nx as usize;
                        let ns = p.pic.slice_of(n);
                        if g.tile_id[n] != g.tile_id[rs] || ns == u32::MAX || p.segs[ns as usize].slice_addr != seg.slice_addr {
                            simple = false;
                        }
                    }
                }
                for y in y0..y1 {
                    for x in x0..x1 {
                        if keep_any && p.pic.get4(p.pic.flags, i4(p, x * sub, y * sub)) & F_PCM_LF_OFF != 0 {
                            continue;
                        }
                        let mut skip = false;
                        for k in 0..2 {
                            let (nx, ny) = (x as isize + hp[k], y as isize + vp[k]);
                            if nx < 0 || ny < 0 || nx >= pw as isize || ny >= ph as isize {
                                skip = true;
                                break;
                            }
                            if !simple {
                                let (lx, ly) = (nx as usize * sub, ny as usize * sub);
                                let nctb = g.ctb_of(lx, ly);
                                if nctb == rs {
                                    continue;
                                }
                                if !p.pps.loop_filter_across_tiles && g.tile_id[nctb] != g.tile_id[rs] {
                                    skip = true;
                                    break;
                                }
                                let ns = p.pic.slice_of(nctb);
                                if ns == u32::MAX {
                                    skip = true;
                                    break;
                                }
                                let nseg = &p.segs[ns as usize];
                                if nseg.slice_addr != seg.slice_addr {
                                    let n_first = g.rs2ts[nctb] < g.rs2ts[rs];
                                    if (n_first && !seg.loop_filter_across_slices) || (!n_first && !nseg.loop_filter_across_slices) {
                                        skip = true;
                                        break;
                                    }
                                }
                            }
                        }
                        if skip {
                            continue;
                        }
                        let v = *s_ptr.add(y * stride + x) as i32;
                        let a = *s_ptr.offset((y as isize + vp[0]) * stride as isize + x as isize + hp[0]) as i32;
                        let b = *s_ptr.offset((y as isize + vp[1]) * stride as isize + x as isize + hp[1]) as i32;
                        let e = 2 + (v - a).signum() + (v - b).signum();
                        let e = match e {
                            0 => 1,
                            1 => 2,
                            2 => 0,
                            e => e,
                        } as usize;
                        if e != 0 {
                            *d_ptr.add(y * stride + x) = (v + sp.offsets[e] as i32).clamp(0, maxv) as u16;
                        }
                    }
                }
            }
        }
    }
}
