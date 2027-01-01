//! A picture being decoded: its sample planes (padded to whole CTBs) and what the filters and later
//! blocks need to know about each 4x4 block and each CTB. The CTU decoders of several threads write
//! disjoint parts of it at once, so it is reached through `Shared`, a view of raw pointers whose
//! users keep to the order the decoder schedules (each CTB written by one thread, read by others
//! only after that thread has published it).

use super::params::{Pps, Sps};
use super::slice::SliceHeader;
use super::Res;

pub const F_PCM_LF_OFF: u8 = 1; // PCM with pcm_loop_filter_disabled_flag, or cu_transquant_bypass: filters keep it
pub const E_VER: u8 = 1; // a vertical edge to filter at the left of this 4x4 block (bS 2)
pub const E_HOR: u8 = 2; // a horizontal edge to filter at its top

#[derive(Clone, Copy, Default)]
pub struct SaoComp {
    pub kind: u8, // SaoTypeIdx: 0 off, 1 band, 2 edge
    pub class: u8, // band position or edge class
    pub offsets: [i8; 5],
}

/// Owning storage, allocated once per picture.
pub struct PicBuffers {
    pub planes: [Vec<u16>; 3],
    pub stride: [usize; 3],
    pub rows: [usize; 3],
    pub qp: Vec<i8>,
    pub mode: Vec<u8>,
    pub depth: Vec<u8>,
    pub flags: Vec<u8>,
    pub edges: Vec<u8>,
    pub ctb_slice: Vec<u32>, // index into `slices`, u32::MAX until the CTB is decoded
    pub sao: Vec<[SaoComp; 3]>,
}

pub struct Geometry {
    pub width: usize,
    pub height: usize,
    pub chroma: bool,
    pub log2_ctb: u32,
    pub ctb: usize,
    pub wctb: usize,
    pub hctb: usize,
    pub w4: usize, // 4x4 units per row (padded)
    pub h4: usize,
    pub log2_min_tb: u32,
    pub rs2ts: Vec<u32>,
    pub ts2rs: Vec<u32>,
    pub tile_id: Vec<u16>, // by raster address
    pub col_bd: Vec<u32>,
    pub row_bd: Vec<u32>,
}

impl Geometry {
    pub fn new(sps: &Sps, pps: &Pps) -> Res<Geometry> {
        let wctb = sps.width_ctbs as usize;
        let hctb = sps.height_ctbs as usize;
        let (col_bd, row_bd) = pps.tile_bounds(sps.width_ctbs, sps.height_ctbs)?;
        let n = wctb * hctb;
        let mut rs2ts = vec![0u32; n];
        let mut tile_id = vec![0u16; n];
        let mut ts = 0u32;
        let mut tid = 0u16;
        for j in 0..row_bd.len() - 1 {
            for i in 0..col_bd.len() - 1 {
                for y in row_bd[j]..row_bd[j + 1] {
                    for x in col_bd[i]..col_bd[i + 1] {
                        let rs = y as usize * wctb + x as usize;
                        rs2ts[rs] = ts;
                        tile_id[rs] = tid;
                        ts += 1;
                    }
                }
                tid += 1;
            }
        }
        let mut ts2rs = vec![0u32; n];
        for (rs, &t) in rs2ts.iter().enumerate() {
            ts2rs[t as usize] = rs as u32;
        }
        let ctb = 1usize << sps.log2_ctb;
        Ok(Geometry {
            width: sps.width as usize,
            height: sps.height as usize,
            chroma: sps.chroma_format_idc != 0,
            log2_ctb: sps.log2_ctb,
            ctb,
            wctb,
            hctb,
            w4: wctb * ctb / 4,
            h4: hctb * ctb / 4,
            log2_min_tb: sps.log2_min_tb,
            rs2ts,
            ts2rs,
            tile_id,
            col_bd,
            row_bd,
        })
    }

    pub fn buffers(&self) -> PicBuffers {
        let lw = self.wctb * self.ctb;
        let lh = self.hctb * self.ctb;
        let (cw, ch) = if self.chroma { (lw / 2, lh / 2) } else { (0, 0) };
        let n4 = self.w4 * self.h4;
        let nctb = self.wctb * self.hctb;
        PicBuffers {
            planes: [vec![0u16; lw * lh], vec![0u16; cw * ch], vec![0u16; cw * ch]],
            stride: [lw, cw, cw],
            rows: [lh, ch, ch],
            qp: vec![0; n4],
            mode: vec![1; n4],
            depth: vec![0; n4],
            flags: vec![0; n4],
            edges: vec![0; n4],
            ctb_slice: vec![u32::MAX; nctb],
            sao: vec![[SaoComp::default(); 3]; nctb],
        }
    }

    /// The z-scan address of the minimum transform block covering (x, y) within its CTB (6.5.2).
    #[inline(always)]
    pub fn zscan_in_ctb(&self, x: usize, y: usize) -> u32 {
        let mask = self.ctb - 1;
        let xs = ((x & mask) >> self.log2_min_tb) as u32;
        let ys = ((y & mask) >> self.log2_min_tb) as u32;
        spread(xs) | (spread(ys) << 1)
    }

    #[inline(always)]
    pub fn ctb_of(&self, x: usize, y: usize) -> usize {
        (y >> self.log2_ctb) * self.wctb + (x >> self.log2_ctb)
    }
}

#[inline(always)]
fn spread(v: u32) -> u32 {
    // interleave zeros between the low 4 bits (a 64-sample CTB has 16 minimum blocks a side)
    let mut v = v & 0xf;
    v = (v | (v << 2)) & 0x33;
    (v | (v << 1)) & 0x55
}

/// Raw view of a picture's buffers for the decoding threads. See the module notes.
#[derive(Clone, Copy)]
pub struct Shared {
    pub planes: [*mut u16; 3],
    pub plane_len: [usize; 3],
    pub stride: [usize; 3],
    pub qp: *mut i8,
    pub mode: *mut u8,
    pub depth: *mut u8,
    pub flags: *mut u8,
    pub edges: *mut u8,
    pub n4: usize,
    pub ctb_slice: *mut u32,
    pub sao: *mut [SaoComp; 3],
    pub nctb: usize,
}

unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    pub fn new(b: &mut PicBuffers) -> Shared {
        Shared {
            planes: [b.planes[0].as_mut_ptr(), b.planes[1].as_mut_ptr(), b.planes[2].as_mut_ptr()],
            plane_len: [b.planes[0].len(), b.planes[1].len(), b.planes[2].len()],
            stride: b.stride,
            qp: b.qp.as_mut_ptr(),
            mode: b.mode.as_mut_ptr(),
            depth: b.depth.as_mut_ptr(),
            flags: b.flags.as_mut_ptr(),
            edges: b.edges.as_mut_ptr(),
            n4: b.qp.len(),
            ctb_slice: b.ctb_slice.as_mut_ptr(),
            sao: b.sao.as_mut_ptr(),
            nctb: b.ctb_slice.len(),
        }
    }

    // Per-4x4 metadata. Indices come from block positions inside the padded picture; the checks
    // turn a logic error into a no-op instead of a stray write. `arr` is always one of this view's
    // own per-4x4 arrays (mode, depth, flags, edges), each n4 long.
    #[inline(always)]
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn get4(&self, arr: *mut u8, i: usize) -> u8 {
        if i < self.n4 { unsafe { *arr.add(i) } } else { 0 }
    }

    #[inline(always)]
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn set4(&self, arr: *mut u8, i: usize, v: u8) {
        if i < self.n4 {
            unsafe { *arr.add(i) = v }
        }
    }

    #[inline(always)]
    pub fn qp_at(&self, i: usize) -> i32 {
        if i < self.n4 { unsafe { *self.qp.add(i) as i32 } } else { 0 }
    }

    #[inline(always)]
    pub fn set_qp(&self, i: usize, v: i32) {
        if i < self.n4 {
            unsafe { *self.qp.add(i) = v as i8 }
        }
    }

    #[inline(always)]
    pub fn slice_of(&self, ctb: usize) -> u32 {
        if ctb < self.nctb { unsafe { *self.ctb_slice.add(ctb) } } else { u32::MAX }
    }

    #[inline(always)]
    pub fn set_slice_of(&self, ctb: usize, v: u32) {
        if ctb < self.nctb {
            unsafe { *self.ctb_slice.add(ctb) = v }
        }
    }

    #[inline(always)]
    pub fn sao_at(&self, ctb: usize) -> [SaoComp; 3] {
        if ctb < self.nctb { unsafe { *self.sao.add(ctb) } } else { [SaoComp::default(); 3] }
    }

    #[inline(always)]
    pub fn set_sao(&self, ctb: usize, v: [SaoComp; 3]) {
        if ctb < self.nctb {
            unsafe { *self.sao.add(ctb) = v }
        }
    }

    /// A pointer to sample (x, y) of plane c, valid for `len` samples on that row, or None.
    #[inline(always)]
    pub fn at(&self, c: usize, x: usize, y: usize, len: usize) -> Option<*mut u16> {
        let s = self.stride[c];
        if x + len <= s && (y * s + x + len) <= self.plane_len[c] {
            Some(unsafe { self.planes[c].add(y * s + x) })
        } else {
            None
        }
    }
}

/// What a picture's slices said, kept for the filters (by slice segment index).
pub struct SliceInfo {
    pub hdr: SliceHeader,
}
