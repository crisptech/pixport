//! Slice segment data (H.265 7.3.8): CTUs, SAO parameters, the coding quadtree, intra coding units,
//! transform trees and residual coding, decoded with CABAC (9.3) and reconstructed (8.4 intra
//! prediction, 8.6 scaling and transforms) as they are read, or later on another thread from the
//! list of work `Deferred` keeps (parsing never reads the picture's samples). Deblocking and SAO
//! come after the picture.

use super::cabac::{Cabac, Contexts};
use super::intra;
use super::params::{Pps, ScalingList, Sps};
use super::picture::{Geometry, SaoComp, Shared, E_HOR, E_VER, F_PCM_LF_OFF};
use super::slice::SliceHeader;
use super::tables::{ctx, qpc_420, Scans, CTX_IDX_MAP};
use super::transform;
use super::{bad, Res};

/// What every CTU of a picture shares: parameter sets, geometry, the picture and its segments.
pub struct PicCtx<'a> {
    pub sps: &'a Sps,
    pub pps: &'a Pps,
    pub geo: &'a Geometry,
    pub pic: Shared,
    pub scans: &'a Scans,
    pub scaling: Option<&'a ScalingList>,
    pub segs: &'a [SliceHeader],
}

impl<'a> PicCtx<'a> {
    /// 6.4.1: whether the block covering luma (xn, yn) is available to the one at (xc, yc).
    #[inline]
    pub fn avail(&self, xc: usize, yc: usize, xn: isize, yn: isize) -> bool {
        let g = self.geo;
        if xn < 0 || yn < 0 || xn as usize >= g.width || yn as usize >= g.height {
            return false;
        }
        let (xn, yn) = (xn as usize, yn as usize);
        let cn = g.ctb_of(xn, yn);
        let cc = g.ctb_of(xc, yc);
        if cn == cc {
            return g.zscan_in_ctb(xn, yn) <= g.zscan_in_ctb(xc, yc);
        }
        if g.rs2ts[cn] > g.rs2ts[cc] || g.tile_id[cn] != g.tile_id[cc] {
            return false;
        }
        let sn = self.pic.slice_of(cn);
        let sc = self.pic.slice_of(cc);
        sn != u32::MAX && sc != u32::MAX && self.segs[sn as usize].slice_addr == self.segs[sc as usize].slice_addr
    }

    #[inline(always)]
    fn i4(&self, x: usize, y: usize) -> usize {
        (y >> 2) * self.geo.w4 + (x >> 2)
    }
}

/// Reconstruction left for another thread: predictions and residuals in decoding order, the
/// residuals' scaled coefficients (only the part that can be non-zero) in `coeffs`.
#[derive(Default)]
pub struct Deferred {
    pub ops: Vec<Op>,
    pub coeffs: Vec<i32>,
}

#[derive(Clone, Copy)]
pub enum Op {
    Predict { c: u8, x: u32, y: u32, log2: u8, mode: u8 },
    /// kind: 0 DCT, 1 DST, 2 transform skip, 3 transquant bypass
    Residual { c: u8, x: u32, y: u32, log2: u8, kind: u8, max_x: u8, max_y: u8, at: u32 },
}

/// Does the deferred work of `d` in order (`refs` and `buf` are scratch space).
pub fn run_deferred(p: &PicCtx, d: &Deferred, refs: &mut [i32; 129], buf: &mut [i32; 32 * 32]) -> Res<()> {
    for op in &d.ops {
        match *op {
            Op::Predict { c, x, y, log2, mode } => predict_block(p, refs, c as usize, x as usize, y as usize, log2 as u32, mode as u32)?,
            Op::Residual { c, x, y, log2, kind, max_x, max_y, at } => {
                let n = 1usize << log2;
                let (mx, my) = (max_x as usize, max_y as usize);
                buf[..n * n].fill(0);
                let mut k = at as usize;
                for row in 0..=my {
                    let src = d.coeffs.get(k..k + mx + 1).ok_or_else(|| bad("deferred coefficients are missing"))?;
                    buf[row * n..row * n + mx + 1].copy_from_slice(src);
                    k += mx + 1;
                }
                reconstruct(p, &buf[..], c as usize, x as usize, y as usize, log2 as u32, kind, mx, my)?;
            }
        }
    }
    Ok(())
}

/// Adds a residual (scaled coefficients `coeffs`, n x n) to the prediction at (x0, y0).
#[allow(clippy::too_many_arguments)]
fn reconstruct(p: &PicCtx, coeffs: &[i32], c: usize, x0: usize, y0: usize, log2: u32, kind: u8, max_x: usize, max_y: usize) -> Res<()> {
    let n = 1usize << log2;
    let bd = if c == 0 { p.sps.bit_depth_y } else { p.sps.bit_depth_c };
    p.pic.at(c, x0, y0 + n - 1, n).ok_or_else(|| bad("a block lies outside its picture"))?;
    let dst = p.pic.at(c, x0, y0, n).ok_or_else(|| bad("a block lies outside its picture"))?;
    let stride = p.pic.stride[c];
    // SAFETY: both the first and the last row of the block are inside the plane (checked above)
    unsafe {
        match kind {
            3 => transform::bypass_add(coeffs, n, bd, dst, stride),
            2 => transform::skip_add(coeffs, n, bd, dst, stride),
            k => transform::inverse_add(coeffs, n, max_x, max_y, k == 1, bd, dst, stride),
        }
    }
    Ok(())
}

pub struct CtuDecoder<'p, 'd> {
    p: &'p PicCtx<'p>,
    sh: &'p SliceHeader,
    seg: u32,
    pub cabac: Cabac<'d>,
    pub ctx: Contexts,
    /// QpY of the last coding unit decoded (qPY_PREV for the next quantization group)
    pub last_qpy: i32,
    qpy_prev: i32,
    cu_qp_delta_coded: bool,
    cu_qp_delta: i32,
    qpy: i32,
    log2_min_qg: u32,
    // the current coding unit
    cu_bypass: bool,
    cu_x: usize,
    cu_y: usize,
    cu_log2: u32,
    chroma_mode: u32,
    coeffs: [i32; 32 * 32],
    refs: [i32; 129],
    ctb_ts: usize,
    /// Some: reconstruction is listed here for another thread instead of done now
    pub defer: Option<Deferred>,
}

impl<'p, 'd> CtuDecoder<'p, 'd> {
    pub fn new(p: &'p PicCtx<'p>, seg: u32, data: &'d [u8], ctx: Contexts, last_qpy: i32) -> Self {
        let sh = &p.segs[seg as usize];
        CtuDecoder {
            p,
            sh,
            seg,
            cabac: Cabac::new(data),
            ctx,
            last_qpy,
            qpy_prev: last_qpy,
            cu_qp_delta_coded: false,
            cu_qp_delta: 0,
            qpy: last_qpy,
            log2_min_qg: p.sps.log2_ctb - p.pps.diff_cu_qp_delta_depth,
            cu_bypass: false,
            cu_x: 0,
            cu_y: 0,
            cu_log2: 3,
            chroma_mode: 0,
            coeffs: [0; 32 * 32],
            refs: [0; 129],
            ctb_ts: 0,
            defer: None,
        }
    }

    pub fn restart(&mut self, data: &'d [u8]) {
        self.cabac = Cabac::new(data);
    }

    /// coding_tree_unit() for the CTB at raster address rs; returns end_of_slice_segment_flag.
    pub fn ctu(&mut self, rs: usize) -> Res<bool> {
        let g = self.p.geo;
        self.ctb_ts = g.rs2ts[rs] as usize;
        self.p.pic.set_slice_of(rs, self.seg);
        let rx = rs % g.wctb;
        let ry = rs / g.wctb;
        if self.sh.sao_luma || self.sh.sao_chroma {
            self.sao(rs, rx, ry);
        }
        self.quadtree(rx << g.log2_ctb, ry << g.log2_ctb, g.log2_ctb, 0)?;
        let end = self.cabac.terminate() == 1;
        if self.cabac.overrun() {
            return Err(bad("an HEVC slice is cut short or damaged"));
        }
        Ok(end)
    }

    /// end_of_subset_one_bit; the next substream's data starts at the next byte, returned.
    pub fn end_of_subset(&mut self) -> Res<&'d [u8]> {
        if self.cabac.terminate() != 1 {
            return Err(bad("an HEVC slice is damaged (a substream doesn't end where it should)"));
        }
        let pos = self.cabac.aligned_position();
        Ok(self.cabac.data().get(pos..).unwrap_or(&[]))
    }

    pub fn reset_qp(&mut self) {
        self.last_qpy = self.sh.qp;
    }

    // ---- SAO (7.3.8.3, 7.4.9.3)

    fn sao(&mut self, rs: usize, rx: usize, ry: usize) {
        let g = self.p.geo;
        let slice_addr = self.sh.slice_addr as usize;
        let mut merge_left = false;
        let mut merge_up = false;
        if rx > 0 && rs > slice_addr && g.tile_id[rs] == g.tile_id[rs - 1] {
            merge_left = self.cabac.bin(&mut self.ctx.0[ctx::SAO_MERGE]) == 1;
        }
        if ry > 0 && !merge_left && rs - g.wctb >= slice_addr && g.tile_id[rs] == g.tile_id[rs - g.wctb] {
            merge_up = self.cabac.bin(&mut self.ctx.0[ctx::SAO_MERGE]) == 1;
        }
        if merge_left {
            let v = self.p.pic.sao_at(rs - 1);
            self.p.pic.set_sao(rs, v);
            return;
        }
        if merge_up {
            let v = self.p.pic.sao_at(rs - g.wctb);
            self.p.pic.set_sao(rs, v);
            return;
        }
        let mut out = [SaoComp::default(); 3];
        let comps = if g.chroma { 3 } else { 1 };
        for c in 0..comps {
            if !((self.sh.sao_luma && c == 0) || (self.sh.sao_chroma && c > 0)) {
                continue;
            }
            let kind = if c == 2 {
                out[1].kind
            } else if self.cabac.bin(&mut self.ctx.0[ctx::SAO_TYPE]) == 0 {
                0
            } else if self.cabac.bypass() == 0 {
                1
            } else {
                2
            };
            out[c].kind = kind;
            if kind == 0 {
                continue;
            }
            let bd = if c == 0 { self.p.sps.bit_depth_y } else { self.p.sps.bit_depth_c };
            let cmax = (1 << (bd.min(10) - 5)) - 1;
            let mut abs = [0i32; 4];
            for a in abs.iter_mut() {
                let mut v = 0;
                while v < cmax && self.cabac.bypass() == 1 {
                    v += 1;
                }
                *a = v;
            }
            if kind == 1 {
                for a in abs.iter_mut() {
                    if *a != 0 && self.cabac.bypass() == 1 {
                        *a = -*a;
                    }
                }
                out[c].class = self.cabac.bypass_bits(5) as u8;
            } else {
                abs[2] = -abs[2];
                abs[3] = -abs[3];
                // Cr shares Cb's edge class
                out[c].class = if c < 2 { self.cabac.bypass_bits(2) as u8 } else { out[1].class };
            }
            for (o, &a) in out[c].offsets[1..].iter_mut().zip(abs.iter()) {
                *o = a as i8; // log2_sao_offset_scale is 0 without range extensions
            }
        }
        self.p.pic.set_sao(rs, out);
    }

    // ---- coding quadtree (7.3.8.4)

    fn quadtree(&mut self, x0: usize, y0: usize, log2: u32, depth: u32) -> Res<()> {
        let p = self.p;
        let g = p.geo;
        let size = 1usize << log2;
        let split = if x0 + size <= g.width && y0 + size <= g.height && log2 > p.sps.log2_min_cb {
            let mut inc = 0;
            if p.avail(x0, y0, x0 as isize - 1, y0 as isize) && p.pic.get4(p.pic.depth, p.i4(x0 - 1, y0)) as u32 > depth {
                inc += 1;
            }
            if p.avail(x0, y0, x0 as isize, y0 as isize - 1) && p.pic.get4(p.pic.depth, p.i4(x0, y0 - 1)) as u32 > depth {
                inc += 1;
            }
            self.cabac.bin(&mut self.ctx.0[ctx::SPLIT_CU + inc]) == 1
        } else {
            log2 > p.sps.log2_min_cb
        };
        if log2 >= self.log2_min_qg {
            self.cu_qp_delta_coded = false;
            self.cu_qp_delta = 0;
            self.qpy_prev = self.last_qpy;
        }
        if split {
            let h = size / 2;
            self.quadtree(x0, y0, log2 - 1, depth + 1)?;
            if x0 + h < g.width {
                self.quadtree(x0 + h, y0, log2 - 1, depth + 1)?;
            }
            if y0 + h < g.height {
                self.quadtree(x0, y0 + h, log2 - 1, depth + 1)?;
            }
            if x0 + h < g.width && y0 + h < g.height {
                self.quadtree(x0 + h, y0 + h, log2 - 1, depth + 1)?;
            }
            Ok(())
        } else {
            self.coding_unit(x0, y0, log2, depth)
        }
    }

    /// 8.6.1: qPY_PRED for the quantization group holding the coding unit at (x, y).
    fn qp_pred(&self, x: usize, y: usize) -> i32 {
        let p = self.p;
        let mask = (1usize << self.log2_min_qg) - 1;
        let (xq, yq) = (x & !mask, y & !mask);
        let ctb_mask = p.geo.ctb - 1;
        let a = if xq & ctb_mask != 0 { p.pic.qp_at(p.i4(xq - 1, yq)) } else { self.qpy_prev };
        let b = if yq & ctb_mask != 0 { p.pic.qp_at(p.i4(xq, yq - 1)) } else { self.qpy_prev };
        (a + b + 1) >> 1
    }

    fn set_cu_qp(&mut self) {
        let qp_bd = 6 * (self.p.sps.bit_depth_y as i32 - 8);
        let pred = self.qp_pred(self.cu_x, self.cu_y);
        self.qpy = ((pred + self.cu_qp_delta + 52 + 2 * qp_bd) % (52 + qp_bd)) - qp_bd;
    }

    // ---- coding unit (7.3.8.5), intra only

    fn coding_unit(&mut self, x0: usize, y0: usize, log2: u32, depth: u32) -> Res<()> {
        let p = self.p;
        let sps = p.sps;
        let g = p.geo;
        self.cu_x = x0;
        self.cu_y = y0;
        self.cu_log2 = log2;
        self.cu_bypass = p.pps.transquant_bypass && self.cabac.bin(&mut self.ctx.0[ctx::TRANSQUANT_BYPASS]) == 1;
        let n = 1usize << log2;
        let nxn = log2 == sps.log2_min_cb && self.cabac.bin(&mut self.ctx.0[ctx::PART_MODE]) == 0;
        self.set_cu_qp();
        // CtDepth and (for now) the coding unit's QpY over its 4x4 blocks
        let (x4, y4) = (x0 >> 2, y0 >> 2);
        let n4 = (n >> 2).max(1);
        for j in 0..n4 {
            for i in 0..n4 {
                let k = (y4 + j) * g.w4 + x4 + i;
                p.pic.set4(p.pic.depth, k, depth as u8);
            }
        }
        let pcm = !nxn && sps.pcm && log2 >= sps.log2_min_pcm && log2 <= sps.log2_max_pcm && self.cabac.terminate() == 1;
        let mut keep = self.cu_bypass;
        if pcm {
            self.pcm_sample(x0, y0, log2)?;
            keep |= sps.pcm_loop_filter_disabled;
            for j in 0..n4 {
                for i in 0..n4 {
                    p.pic.set4(p.pic.mode, (y4 + j) * g.w4 + x4 + i, 1);
                }
            }
        } else {
            let parts = if nxn { 2 } else { 1 };
            let pb = n / parts;
            let mut prev = [false; 4];
            for f in prev.iter_mut().take(parts * parts) {
                *f = self.cabac.bin(&mut self.ctx.0[ctx::PREV_INTRA_LUMA]) == 1;
            }
            for (k, &from_mpm) in prev.iter().enumerate().take(parts * parts) {
                let xp = x0 + (k % 2) * pb;
                let yp = y0 + (k / 2) * pb;
                let mpm_or_rem = if from_mpm {
                    let mut idx = 0;
                    while idx < 2 && self.cabac.bypass() == 1 {
                        idx += 1;
                    }
                    (true, idx)
                } else {
                    (false, self.cabac.bypass_bits(5))
                };
                let mode = self.luma_mode(xp, yp, mpm_or_rem);
                let pb4 = (pb >> 2).max(1);
                for j in 0..pb4 {
                    for i in 0..pb4 {
                        p.pic.set4(p.pic.mode, ((yp >> 2) + j) * g.w4 + (xp >> 2) + i, mode as u8);
                    }
                }
            }
            if g.chroma {
                let icpm = if self.cabac.bin(&mut self.ctx.0[ctx::CHROMA_PRED]) == 0 { 4 } else { self.cabac.bypass_bits(2) };
                let luma = p.pic.get4(p.pic.mode, p.i4(x0, y0)) as u32;
                self.chroma_mode = match icpm {
                    4 => luma,
                    _ => {
                        let m = [0, 26, 10, 1][icpm as usize];
                        if m == luma { 34 } else { m }
                    }
                };
            }
            let max_depth = sps.max_th_depth_intra + nxn as u32;
            self.transform_tree(x0, y0, x0, y0, log2, 0, 0, max_depth, nxn, [true, true])?;
        }
        // the final QpY (after any cu_qp_delta) for the whole coding unit
        for j in 0..n4 {
            for i in 0..n4 {
                let k = (y4 + j) * g.w4 + x4 + i;
                p.pic.set_qp(k, self.qpy);
                if keep {
                    p.pic.set4(p.pic.flags, k, F_PCM_LF_OFF);
                }
            }
        }
        self.last_qpy = self.qpy;
        Ok(())
    }

    /// 8.4.2: IntraPredModeY of the prediction block at (xp, yp).
    fn luma_mode(&self, xp: usize, yp: usize, (mpm, v): (bool, u32)) -> u32 {
        let p = self.p;
        let cand = |xn: isize, yn: isize, is_b: bool| -> u32 {
            if !p.avail(xp, yp, xn, yn) {
                return 1;
            }
            if is_b && (yn as usize) < ((yp >> p.geo.log2_ctb) << p.geo.log2_ctb) {
                return 1;
            }
            p.pic.get4(p.pic.mode, p.i4(xn as usize, yn as usize)) as u32
        };
        let a = cand(xp as isize - 1, yp as isize, false);
        let b = cand(xp as isize, yp as isize - 1, true);
        let mut list = if a == b {
            if a < 2 {
                [0, 1, 26]
            } else {
                [a, 2 + ((a + 29) % 32), 2 + ((a - 2 + 1) % 32)]
            }
        } else {
            let c = if a != 0 && b != 0 {
                0
            } else if a != 1 && b != 1 {
                1
            } else {
                26
            };
            [a, b, c]
        };
        if mpm {
            return list[v as usize];
        }
        list.sort_unstable();
        let mut m = v;
        for &c in list.iter() {
            if m >= c {
                m += 1;
            }
        }
        m
    }

    fn pcm_sample(&mut self, x0: usize, y0: usize, log2: u32) -> Res<()> {
        let p = self.p;
        let sps = p.sps;
        let data = self.cabac.data();
        let start = self.cabac.aligned_position();
        let n = 1usize << log2;
        let mut bits = super::bits::Bits::new(data.get(start..).unwrap_or(&[]));
        let read_block = |bits: &mut super::bits::Bits, c: usize, x: usize, y: usize, size: usize, pcm_bd: u32, bd: u32| -> Res<()> {
            for j in 0..size {
                let row = p.pic.at(c, x, y + j, size).ok_or_else(|| bad("a PCM block lies outside its picture"))?;
                for i in 0..size {
                    let v = bits.u(pcm_bd)? << (bd - pcm_bd);
                    unsafe { *row.add(i) = v as u16 };
                }
            }
            Ok(())
        };
        read_block(&mut bits, 0, x0, y0, n, sps.pcm_bit_depth_y, sps.bit_depth_y)?;
        if p.geo.chroma {
            read_block(&mut bits, 1, x0 / 2, y0 / 2, n / 2, sps.pcm_bit_depth_c, sps.bit_depth_c)?;
            read_block(&mut bits, 2, x0 / 2, y0 / 2, n / 2, sps.pcm_bit_depth_c, sps.bit_depth_c)?;
        }
        // 9.3.2.6: the arithmetic decoder starts again after the samples
        let end = start + bits.pos().div_ceil(8);
        self.cabac = Cabac::new(data.get(end..).unwrap_or(&[]));
        // the coding unit's edges, as for any other block
        self.mark_edges(x0, y0, log2);
        Ok(())
    }

    // ---- transform tree (7.3.8.8) and unit (7.3.8.10)

    #[allow(clippy::too_many_arguments)]
    fn transform_tree(
        &mut self,
        x0: usize,
        y0: usize,
        xb: usize,
        yb: usize,
        log2: u32,
        depth: u32,
        blk: u32,
        max_depth: u32,
        intra_split: bool,
        parent_cbf: [bool; 2],
    ) -> Res<()> {
        let sps = self.p.sps;
        let chroma = self.p.geo.chroma;
        let split = if log2 <= sps.log2_max_tb && log2 > sps.log2_min_tb && depth < max_depth && !(intra_split && depth == 0) {
            self.cabac.bin(&mut self.ctx.0[ctx::SPLIT_TRANSFORM + 5 - log2 as usize]) == 1
        } else {
            log2 > sps.log2_max_tb || (intra_split && depth == 0)
        };
        let mut cbf_c = [false, false];
        if log2 > 2 && chroma {
            for (k, cb) in cbf_c.iter_mut().enumerate() {
                if depth == 0 || parent_cbf[k] {
                    *cb = self.cabac.bin(&mut self.ctx.0[ctx::CBF_CHROMA + depth as usize]) == 1;
                }
            }
        } else if log2 == 2 && chroma {
            cbf_c = parent_cbf; // 4x4 luma: chroma goes with the parent (cbfDepthC)
        }
        if split {
            let h = 1usize << (log2 - 1);
            self.transform_tree(x0, y0, x0, y0, log2 - 1, depth + 1, 0, max_depth, intra_split, cbf_c)?;
            self.transform_tree(x0 + h, y0, x0, y0, log2 - 1, depth + 1, 1, max_depth, intra_split, cbf_c)?;
            self.transform_tree(x0, y0 + h, x0, y0, log2 - 1, depth + 1, 2, max_depth, intra_split, cbf_c)?;
            self.transform_tree(x0 + h, y0 + h, x0, y0, log2 - 1, depth + 1, 3, max_depth, intra_split, cbf_c)?;
            return Ok(());
        }
        let cbf_luma = self.cabac.bin(&mut self.ctx.0[ctx::CBF_LUMA + (depth == 0) as usize]) == 1;
        self.transform_unit(x0, y0, xb, yb, log2, blk, cbf_luma, cbf_c)
    }

    #[allow(clippy::too_many_arguments)]
    fn transform_unit(&mut self, x0: usize, y0: usize, xb: usize, yb: usize, log2: u32, blk: u32, cbf_luma: bool, cbf_c: [bool; 2]) -> Res<()> {
        let p = self.p;
        let chroma = p.geo.chroma;
        if (cbf_luma || (chroma && (cbf_c[0] || cbf_c[1]))) && p.pps.cu_qp_delta && !self.cu_qp_delta_coded {
            // delta_qp() (7.3.8.14)
            let mut v = 0i32;
            while v < 5 && self.cabac.bin(&mut self.ctx.0[ctx::CU_QP_DELTA + (v > 0) as usize]) == 1 {
                v += 1;
            }
            if v == 5 {
                let mut k = 0;
                while self.cabac.bypass() == 1 {
                    k += 1;
                    if k > 16 {
                        return Err(bad("an HEVC slice is damaged (cu_qp_delta_abs)"));
                    }
                }
                v += ((1 << k) - 1) + self.cabac.bypass_bits(k) as i32;
            }
            if v != 0 && self.cabac.bypass() == 1 {
                v = -v;
            }
            let qp_bd = 6 * (p.sps.bit_depth_y as i32 - 8);
            if v < -(26 + qp_bd / 2) || v > 25 + qp_bd / 2 {
                return Err(bad("an HEVC slice is damaged (cu_qp_delta out of range)"));
            }
            self.cu_qp_delta_coded = true;
            self.cu_qp_delta = v;
            self.set_cu_qp();
        }
        // luma: prediction, then the residual
        let n = 1usize << log2;
        let mode_y = p.pic.get4(p.pic.mode, p.i4(x0, y0)) as u32;
        self.predict(0, x0, y0, log2, mode_y)?;
        if cbf_luma {
            self.residual(0, x0, y0, log2, mode_y)?;
        }
        self.mark_tu_edges(x0, y0, n);
        if chroma {
            let mode_c = self.chroma_mode;
            if log2 > 2 {
                let (xc, yc) = (x0 / 2, y0 / 2);
                for c in 1..3 {
                    self.predict(c, xc, yc, log2 - 1, mode_c)?;
                    if cbf_c[c - 1] {
                        self.residual(c, xc, yc, log2 - 1, mode_c)?;
                    }
                }
            } else if blk == 3 {
                let (xc, yc) = (xb / 2, yb / 2);
                for c in 1..3 {
                    self.predict(c, xc, yc, 2, mode_c)?;
                    if cbf_c[c - 1] {
                        self.residual(c, xc, yc, 2, mode_c)?;
                    }
                }
            }
        }
        Ok(())
    }

    // ---- deblocking edges (8.7.2.2, 8.7.2.3): every transform block edge on the 8x8 grid

    fn left_edge_filtered(&self, x: usize, y: usize) -> bool {
        let p = self.p;
        if x == 0 {
            return false;
        }
        let g = p.geo;
        let here = g.ctb_of(x, y);
        let there = g.ctb_of(x - 1, y);
        if here == there {
            return true;
        }
        if !p.pps.loop_filter_across_tiles && g.tile_id[here] != g.tile_id[there] {
            return false;
        }
        if !self.sh.loop_filter_across_slices {
            let s = p.pic.slice_of(there);
            if s == u32::MAX || p.segs[s as usize].slice_addr != self.sh.slice_addr {
                return false;
            }
        }
        true
    }

    fn top_edge_filtered(&self, x: usize, y: usize) -> bool {
        let p = self.p;
        if y == 0 {
            return false;
        }
        let g = p.geo;
        let here = g.ctb_of(x, y);
        let there = g.ctb_of(x, y - 1);
        if here == there {
            return true;
        }
        if !p.pps.loop_filter_across_tiles && g.tile_id[here] != g.tile_id[there] {
            return false;
        }
        if !self.sh.loop_filter_across_slices {
            let s = p.pic.slice_of(there);
            if s == u32::MAX || p.segs[s as usize].slice_addr != self.sh.slice_addr {
                return false;
            }
        }
        true
    }

    fn mark_tu_edges(&self, x0: usize, y0: usize, n: usize) {
        if self.sh.deblocking_disabled {
            return;
        }
        let p = self.p;
        let g = p.geo;
        let n4 = (n >> 2).max(1);
        if x0 & 7 == 0 && (x0 != self.cu_x || self.left_edge_filtered(x0, y0)) {
            for j in 0..n4 {
                let k = p.i4(x0, y0 + 4 * j);
                let v = p.pic.get4(p.pic.edges, k);
                p.pic.set4(p.pic.edges, k, v | E_VER);
            }
        }
        if y0 & 7 == 0 && (y0 != self.cu_y || self.top_edge_filtered(x0, y0)) {
            for i in 0..n4 {
                let k = p.i4(x0 + 4 * i, y0);
                let v = p.pic.get4(p.pic.edges, k);
                p.pic.set4(p.pic.edges, k, v | E_HOR);
            }
        }
        let _ = g;
    }

    fn mark_edges(&self, x0: usize, y0: usize, log2: u32) {
        self.mark_tu_edges(x0, y0, 1 << log2);
    }

    // ---- intra prediction of one block (8.4.4.2.1, 8.4.4.2.2)

    fn predict(&mut self, c: usize, x: usize, y: usize, log2: u32, mode: u32) -> Res<()> {
        if let Some(d) = self.defer.as_mut() {
            d.ops.push(Op::Predict { c: c as u8, x: x as u32, y: y as u32, log2: log2 as u8, mode: mode as u8 });
            return Ok(());
        }
        predict_block(self.p, &mut self.refs, c, x, y, log2, mode)
    }
}

/// Intra prediction of one block (8.4.4.2): its neighbours (substituted where they aren't
/// available) and the predicted samples written into the picture.
fn predict_block(p: &PicCtx, r: &mut [i32; 129], c: usize, x: usize, y: usize, log2: u32, mode: u32) -> Res<()> {
    {
        let n = 1usize << log2;
        let (sub, unit) = if c == 0 { (1usize, 4usize) } else { (2, 2) };
        let (xy, yy) = (x * sub, y * sub); // luma position of the block
        let bd = if c == 0 { p.sps.bit_depth_y } else { p.sps.bit_depth_c };
        let mut avail = [false; 129];
        let mut any = false;
        let mut all = true;
        // left column, bottom (y = 2N - 1) to top, in units sharing one availability
        let units = 2 * n / unit;
        for k in 0..units {
            let yk = y + 2 * n - unit * (k + 1); // top sample of the unit
            let ok = p.avail(xy, yy, xy as isize - 1, (yk * sub) as isize);
            if ok {
                let base = p.pic.at(c, x - 1, yk, 1).ok_or_else(|| bad("a block's neighbour lies outside its picture"))?;
                let s = p.pic.stride[c];
                for u in 0..unit {
                    // index of p[-1][yk + u] is 2N - 1 - (yk - y + u)
                    let idx = 2 * n - 1 - (yk - y + u);
                    r[idx] = unsafe { *base.add(u * s) } as i32;
                    avail[idx] = true;
                }
                any = true;
            } else {
                all = false;
            }
        }
        // corner
        if p.avail(xy, yy, xy as isize - 1, yy as isize - 1) {
            let ptr = p.pic.at(c, x - 1, y - 1, 1).ok_or_else(|| bad("a block's neighbour lies outside its picture"))?;
            r[2 * n] = unsafe { *ptr } as i32;
            avail[2 * n] = true;
            any = true;
        } else {
            all = false;
        }
        // top row, left to right
        for k in 0..units {
            let xk = x + unit * k;
            let ok = p.avail(xy, yy, (xk * sub) as isize, yy as isize - 1);
            if ok {
                let base = p.pic.at(c, xk, y - 1, unit).ok_or_else(|| bad("a block's neighbour lies outside its picture"))?;
                for u in 0..unit {
                    let idx = 2 * n + 1 + xk - x + u;
                    r[idx] = unsafe { *base.add(u) } as i32;
                    avail[idx] = true;
                }
                any = true;
            } else {
                all = false;
            }
        }
        let len = 4 * n + 1;
        if !any {
            let v = 1 << (bd - 1);
            r[..len].fill(v);
        } else if !all {
            if !avail[0] {
                let first = (1..len).find(|&i| avail[i]).unwrap_or(0);
                r[0] = r[first];
            }
            for i in 1..len {
                if !avail[i] {
                    r[i] = r[i - 1];
                }
            }
        }
        let dst = p.pic.at(c, x, y + n - 1, n).ok_or_else(|| bad("a block lies outside its picture"))?;
        let _ = dst;
        let dst = p.pic.at(c, x, y, n).ok_or_else(|| bad("a block lies outside its picture"))?;
        unsafe {
            intra::predict(r, n, mode, c == 0, bd, p.sps.strong_intra_smoothing, true, dst, p.pic.stride[c]);
        }
        Ok(())
    }
}

impl<'p, 'd> CtuDecoder<'p, 'd> {

    // ---- residual coding (7.3.8.11) and reconstruction

    fn residual(&mut self, c: usize, x0: usize, y0: usize, log2: u32, pred_mode: u32) -> Res<()> {
        let p = self.p;
        let n = 1usize << log2;
        let luma = c == 0;
        let ts = p.pps.transform_skip
            && !self.cu_bypass
            && log2 == 2
            && self.cabac.bin(&mut self.ctx.0[ctx::TRANSFORM_SKIP + (!luma) as usize]) == 1;
        // last significant coefficient
        let (off, shift) = if luma { (3 * (log2 - 2) + ((log2 - 1) >> 2), (log2 + 1) >> 2) } else { (15, log2 - 2) };
        let cmax = (log2 << 1) - 1;
        let mut px = 0;
        while px < cmax && self.cabac.bin(&mut self.ctx.0[ctx::LAST_X + (off + (px >> shift)) as usize]) == 1 {
            px += 1;
        }
        let mut py = 0;
        while py < cmax && self.cabac.bin(&mut self.ctx.0[ctx::LAST_Y + (off + (py >> shift)) as usize]) == 1 {
            py += 1;
        }
        let mut lx = px as usize;
        if px > 3 {
            let nb = (px >> 1) - 1;
            lx = ((1 << nb) * (2 + (px & 1)) + self.cabac.bypass_bits(nb)) as usize;
        }
        let mut ly = py as usize;
        if py > 3 {
            let nb = (py >> 1) - 1;
            ly = ((1 << nb) * (2 + (py & 1)) + self.cabac.bypass_bits(nb)) as usize;
        }
        let scan_idx = if log2 == 2 || (log2 == 3 && luma) {
            if (6..=14).contains(&pred_mode) {
                2
            } else if (22..=30).contains(&pred_mode) {
                1
            } else {
                0
            }
        } else {
            0
        };
        if scan_idx == 2 {
            std::mem::swap(&mut lx, &mut ly);
        }
        if lx >= n || ly >= n {
            return Err(bad("an HEVC slice is damaged (a coefficient outside its block)"));
        }
        let scans = p.scans;
        let log2sb = (log2 - 2) as usize;
        let sb_scan = &scans.pos[log2sb][scan_idx];
        let co_scan = &scans.pos[2][scan_idx];
        let nsb = 1usize << log2sb;
        let last_sb = sb_scan[..nsb * nsb].iter().position(|&(a, b)| a as usize == lx >> 2 && b as usize == ly >> 2).unwrap_or(0);
        let last_pos = co_scan[..16].iter().position(|&(a, b)| a as usize == lx & 3 && b as usize == ly & 3).unwrap_or(0);
        self.coeffs[..n * n].fill(0);
        let mut csbf = [0u8; 64]; // by yS * 8 + xS
        let mut max_x = 0usize;
        let mut max_y = 0usize;
        let mut prev_gt1_ctx: Option<bool> = None; // whether the last sub-block with greater1 flags ended at greater1Ctx 0
        let sdh = p.pps.sign_data_hiding && !self.cu_bypass;
        let cbase = if luma { 0 } else { 27 };
        for i in (0..=last_sb).rev() {
            let (xs, ys) = (sb_scan[i].0 as usize, sb_scan[i].1 as usize);
            let right = if xs + 1 < nsb { csbf[ys * 8 + xs + 1] } else { 0 };
            let below = if ys + 1 < nsb { csbf[(ys + 1) * 8 + xs] } else { 0 };
            let mut infer_dc = false;
            let coded = if i < last_sb && i > 0 {
                let inc = (right | below).min(1) as usize + if luma { 0 } else { 2 };
                let f = self.cabac.bin(&mut self.ctx.0[ctx::CSBF + inc]);
                infer_dc = true;
                f == 1
            } else {
                true
            };
            csbf[ys * 8 + xs] = coded as u8;
            if !coded {
                continue;
            }
            // significance flags, n from high to low
            let mut sig = [false; 16];
            let mut nsig = 0;
            let start = if i == last_sb {
                sig[last_pos] = true;
                nsig = 1;
                last_pos as isize - 1
            } else {
                15
            };
            let prev_csbf = right | (below << 1);
            let mut k = start;
            while k >= 0 {
                let kk = k as usize;
                let (xp, yp) = (co_scan[kk].0 as usize, co_scan[kk].1 as usize);
                if kk > 0 || !infer_dc {
                    let (xc, yc) = ((xs << 2) + xp, (ys << 2) + yp);
                    let sig_ctx = if log2 == 2 {
                        CTX_IDX_MAP[(yc << 2) + xc] as usize
                    } else if xc + yc == 0 {
                        0
                    } else {
                        let mut s = match prev_csbf {
                            0 => {
                                if xp + yp == 0 {
                                    2
                                } else if xp + yp < 3 {
                                    1
                                } else {
                                    0
                                }
                            }
                            1 => {
                                if yp == 0 {
                                    2
                                } else if yp == 1 {
                                    1
                                } else {
                                    0
                                }
                            }
                            2 => {
                                if xp == 0 {
                                    2
                                } else if xp == 1 {
                                    1
                                } else {
                                    0
                                }
                            }
                            _ => 2,
                        };
                        if luma {
                            if xs + ys > 0 {
                                s += 3;
                            }
                            s += if log2 == 3 { if scan_idx == 0 { 9 } else { 15 } } else { 21 };
                        } else {
                            s += if log2 == 3 { 9 } else { 12 };
                        }
                        s
                    };
                    let f = self.cabac.bin(&mut self.ctx.0[ctx::SIG + cbase + sig_ctx]) == 1;
                    if f {
                        sig[kk] = true;
                        nsig += 1;
                        infer_dc = false;
                    }
                } else {
                    // inferred DC of a coded sub-block whose other flags were all zero
                    sig[0] = true;
                    nsig += 1;
                }
                k -= 1;
            }
            if nsig == 0 {
                continue;
            }
            // greater1 / greater2 flags
            let mut ctx_set = if i == 0 || !luma { 0 } else { 2 };
            if let Some(ended_zero) = prev_gt1_ctx {
                if ended_zero {
                    ctx_set += 1;
                }
            }
            let mut g1ctx = 1usize;
            let mut gt1 = [false; 16];
            let mut gt2 = [false; 16];
            let mut num_g1 = 0;
            let mut last_g1_pos: isize = -1;
            let mut first_sig: isize = 16;
            let mut last_sig: isize = -1;
            for k in (0..16).rev() {
                if !sig[k] {
                    continue;
                }
                if num_g1 < 8 {
                    let inc = ctx_set * 4 + g1ctx.min(3) + if luma { 0 } else { 16 };
                    let f = self.cabac.bin(&mut self.ctx.0[ctx::GT1 + inc]) == 1;
                    gt1[k] = f;
                    num_g1 += 1;
                    if f {
                        g1ctx = 0;
                        if last_g1_pos == -1 {
                            last_g1_pos = k as isize;
                        }
                    } else if g1ctx > 0 {
                        g1ctx += 1;
                    }
                }
                if last_sig == -1 {
                    last_sig = k as isize;
                }
                first_sig = k as isize;
            }
            prev_gt1_ctx = Some(g1ctx == 0);
            let sign_hidden = sdh && last_sig - first_sig > 3;
            if last_g1_pos != -1 {
                let inc = ctx_set + if luma { 0 } else { 4 };
                gt2[last_g1_pos as usize] = self.cabac.bin(&mut self.ctx.0[ctx::GT2 + inc]) == 1;
            }
            // the sign bins, read at once (first in scan order is the most significant bit)
            let mut signs = [false; 16];
            let nsigns = nsig as u32 - sign_hidden as u32;
            let mut bits = self.cabac.bypass_bits(nsigns) << (32 - nsigns.max(1));
            if nsigns == 0 {
                bits = 0;
            }
            for k in (0..16).rev() {
                if sig[k] && (!sign_hidden || k as isize != first_sig) {
                    signs[k] = bits >> 31 == 1;
                    bits <<= 1;
                }
            }
            // remaining absolute levels
            let mut num_sig = 0;
            let mut sum_abs = 0i64;
            let mut rice = 0u32;
            for k in (0..16).rev() {
                if !sig[k] {
                    continue;
                }
                let base = 1 + gt1[k] as i64 + gt2[k] as i64;
                let thresh = if num_sig < 8 { if k as isize == last_g1_pos { 3 } else { 2 } } else { 1 };
                let mut abs = base;
                if base == thresh {
                    let rem = self.coeff_remaining(rice)?;
                    abs = base + rem;
                    if abs > 3 * (1i64 << rice) {
                        rice = (rice + 1).min(4);
                    }
                }
                let mut v = if signs[k] { -abs } else { abs };
                if sign_hidden {
                    sum_abs += abs;
                    if k as isize == first_sig && sum_abs & 1 == 1 {
                        v = -v;
                    }
                }
                let (xp, yp) = (co_scan[k].0 as usize, co_scan[k].1 as usize);
                let (xc, yc) = ((xs << 2) + xp, (ys << 2) + yp);
                self.coeffs[yc * n + xc] = v.clamp(-32768, 32767) as i32;
                max_x = max_x.max(xc);
                max_y = max_y.max(yc);
                num_sig += 1;
            }
        }
        // scaling, then reconstruction now or later
        let bd = if luma { p.sps.bit_depth_y } else { p.sps.bit_depth_c };
        let kind = if self.cu_bypass {
            3
        } else {
            let qp = self.qp_for(c);
            let m = if p.sps.scaling_list_enabled && !(ts && n > 4) { p.scaling.map(|s| &s.factor[log2 as usize - 2][c][..]) } else { None };
            transform::dequant(&mut self.coeffs, n, qp, bd, m, max_x, max_y);
            if ts {
                2
            } else {
                (luma && log2 == 2) as u8
            }
        };
        if let Some(d) = self.defer.as_mut() {
            let at = d.coeffs.len() as u32;
            for row in 0..=max_y {
                d.coeffs.extend_from_slice(&self.coeffs[row * n..row * n + max_x + 1]);
            }
            d.ops.push(Op::Residual { c: c as u8, x: x0 as u32, y: y0 as u32, log2: log2 as u8, kind, max_x: max_x as u8, max_y: max_y as u8, at });
            return Ok(());
        }
        reconstruct(p, &self.coeffs, c, x0, y0, log2, kind, max_x, max_y)
    }

    /// qP for component c (8.6.1, 8.6.2).
    fn qp_for(&self, c: usize) -> i32 {
        let sps = self.p.sps;
        let qp_bd_y = 6 * (sps.bit_depth_y as i32 - 8);
        if c == 0 {
            return self.qpy + qp_bd_y;
        }
        let qp_bd_c = 6 * (sps.bit_depth_c as i32 - 8);
        let off = if c == 1 { self.p.pps.cb_qp_offset + self.sh.cb_qp_offset } else { self.p.pps.cr_qp_offset + self.sh.cr_qp_offset };
        let qpi = (self.qpy + off).clamp(-qp_bd_c, 57);
        qpc_420(qpi) + qp_bd_c
    }

    /// coeff_abs_level_remaining (9.3.3.11) with Rice parameter `rice`: from one look at the
    /// next 16 bypass bins when prefix and suffix fit in them (nearly always), else bin by bin.
    #[inline(always)]
    fn coeff_remaining(&mut self, rice: u32) -> Res<i64> {
        let peek = self.cabac.bypass_peek16();
        let ones = (!(peek << 16)).leading_zeros(); // the prefix: ones before the first zero
        if ones < 4 {
            let total = ones + 1 + rice;
            self.cabac.bypass_skip(peek, total);
            let suffix = (peek >> (16 - total)) & ((1 << rice) - 1);
            return Ok(((ones << rice) + suffix) as i64);
        }
        if ones < 16 {
            let q = ones - 4;
            let k = rice + 1 + q;
            let total = ones + 1 + k;
            if total <= 16 {
                self.cabac.bypass_skip(peek, total);
                let suffix = ((peek >> (16 - total)) & ((1 << k) - 1)) as i64;
                return Ok((4i64 << rice) + ((((1i64 << q) - 1) << (rice + 1)) + suffix));
            }
        }
        self.coeff_remaining_slow(rice)
    }

    fn coeff_remaining_slow(&mut self, rice: u32) -> Res<i64> {
        let mut prefix = 0u32;
        while self.cabac.bypass() == 1 {
            prefix += 1;
            if prefix > 32 {
                return Err(bad("an HEVC slice is damaged (a coefficient level is too long)"));
            }
        }
        if prefix < 4 {
            Ok(((prefix << rice) + self.cabac.bypass_bits(rice)) as i64)
        } else {
            let q = prefix - 4;
            let k = rice + 1 + q;
            if k > 31 {
                return Err(bad("an HEVC slice is damaged (a coefficient level is too large)"));
            }
            let mut suffix = 0i64;
            let mut left = k;
            while left > 0 {
                let take = left.min(16);
                suffix = (suffix << take) | self.cabac.bypass_bits(take) as i64;
                left -= take;
            }
            Ok((4i64 << rice) + ((((1i64 << q) - 1) << (rice + 1)) + suffix))
        }
    }
}
