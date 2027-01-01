//! From NAL units to decoded intra pictures: parameter sets, slice segments of one picture, the CTUs
//! of each segment (in parallel where tiles, wavefronts or several pictures allow), the in-loop
//! filters, picture order counts and picture hash checks.

use super::bits::unescape;
use super::cabac::Contexts;
use super::ctu::{run_deferred, CtuDecoder, Deferred, PicCtx};
use super::filter;
use super::params::{Pps, Sps};
use super::picture::{Geometry, Shared};
use super::sei::{self, Hash};
use super::slice::{self, SliceHeader};
use super::tables::Scans;
use super::{bad, Res};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::{Condvar, Mutex};

/// A decoded picture: full planes of pic_width x pic_height (the conformance window is in `crop`).
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub chroma: bool,
    pub bit_depth_y: u32,
    pub bit_depth_c: u32,
    pub planes: [Vec<u16>; 3],
    pub stride: [usize; 3],
    pub crop: [u32; 4],
    pub poc: i32,
    pub nal_type: u32,
    pub output: bool,
    /// None: no hash in the stream (or not checked); Some(true / false): it matched or not
    pub hash_ok: Option<bool>,
    pub full_range: Option<bool>,
    pub matrix: u8,
}

impl Picture {
    /// The size inside the conformance window.
    pub fn visible(&self) -> (usize, usize) {
        (self.width - (self.crop[0] + self.crop[1]) as usize, self.height - (self.crop[2] + self.crop[3]) as usize)
    }

    /// Plane c cropped to the conformance window, as rows of samples.
    pub fn cropped(&self, c: usize) -> (Vec<u16>, usize, usize) {
        let sub = if c == 0 { 1 } else { 2 };
        let (l, r, t, b) = (self.crop[0] as usize / sub, self.crop[1] as usize / sub, self.crop[2] as usize / sub, self.crop[3] as usize / sub);
        let w = self.width / sub - l - r;
        let h = self.height / sub - t - b;
        let mut out = Vec::with_capacity(w * h);
        for y in 0..h {
            let s = (y + t) * self.stride[c] + l;
            out.extend_from_slice(&self.planes[c][s..s + w]);
        }
        (out, w, h)
    }
}

struct Segment {
    hdr: SliceHeader,
    rbsp: Vec<u8>,
    /// where emulation prevention bytes were taken out of the NAL unit's payload
    removed: Vec<usize>,
}

pub struct Options {
    pub max_pixels: u64,
    pub threads: usize,
    pub check_hash: bool,
    /// skip pictures with P or B slices instead of failing (conformance streams)
    pub skip_inter: bool,
}

#[derive(Default)]
struct PocState {
    prev_lsb: u32,
    prev_msb: i32,
    first: bool,
}

/// One picture of the stream, decoded or not, in decoding order.
#[derive(Clone, Copy, Debug)]
pub struct PicLog {
    pub poc: i32,
    /// coded video sequence number (a new one at each IRAP that starts one)
    pub cvs: u32,
    pub nal_type: u32,
    pub output: bool,
    /// index into `out` when decoded; None for inter pictures skipped
    pub decoded: Option<usize>,
}

pub struct Decoder {
    sps: Vec<Option<Sps>>,
    pps: Vec<Option<Pps>>,
    opts: Options,
    segs: Vec<Segment>,
    cur: Option<Current>,
    pending_hash: Option<Hash>,
    poc: PocState,
    after_eos: bool,
    rasl_skip: bool,
    cvs: u32,
    pub out: Vec<Picture>,
    pub log: Vec<PicLog>,
}

struct Current {
    sps: Sps,
    pps: Pps,
    nal: u32,
    tid: u32,
    poc_lsb: u32,
    output: bool,
    inter: bool,
}

impl Decoder {
    pub fn new(opts: Options) -> Decoder {
        Decoder {
            sps: vec![None; 16],
            pps: vec![None; 64],
            opts,
            segs: Vec::new(),
            cur: None,
            pending_hash: None,
            poc: PocState { first: true, ..Default::default() },
            after_eos: true,
            rasl_skip: false,
            cvs: 0,
            out: Vec::new(),
            log: Vec::new(),
        }
    }

    /// Feeds one NAL unit (header included, start code or length removed).
    pub fn nal(&mut self, nal: &[u8]) -> Res<()> {
        if nal.len() < 2 {
            return Ok(());
        }
        if nal[0] & 0x80 != 0 {
            return Err(bad("an HEVC NAL unit is damaged (forbidden bit set)"));
        }
        let kind = (nal[0] >> 1) as u32 & 63;
        let layer = (((nal[0] & 1) as u32) << 5) | (nal[1] >> 3) as u32;
        let tid = (nal[1] & 7) as u32;
        if tid == 0 {
            return Err(bad("an HEVC NAL unit is damaged (temporal id)"));
        }
        if layer != 0 {
            return Ok(()); // only the base layer is decoded
        }
        let (rbsp, removed) = unescape(&nal[2..]);
        match kind {
            33 => {
                self.finish()?;
                let s = Sps::parse(&rbsp, self.opts.max_pixels)?;
                let id = s.id as usize;
                self.sps[id] = Some(s);
            }
            34 => {
                self.finish()?;
                let p = Pps::parse(&rbsp)?;
                let id = p.id as usize;
                self.pps[id] = Some(p);
            }
            36 | 37 => {
                self.finish()?;
                self.after_eos = true;
            }
            35 | 32 => self.finish()?,
            40 => {
                if self.opts.check_hash && self.cur.is_some() {
                    let comps = if self.cur.as_ref().is_some_and(|c| c.sps.chroma_format_idc == 0) { 1 } else { 3 };
                    if let Some(h) = sei::picture_hash(&rbsp, comps) {
                        self.pending_hash = Some(h);
                    }
                }
            }
            0..=9 | 16..=21 => self.slice(kind, tid - 1, rbsp, removed)?,
            _ => {}
        }
        Ok(())
    }

    fn slice(&mut self, kind: u32, tid: u32, rbsp: Vec<u8>, removed: Vec<usize>) -> Res<()> {
        let first = rbsp.first().is_some_and(|b| b & 0x80 != 0);
        if first {
            self.finish()?;
        } else if self.cur.is_none() {
            return Ok(()); // a segment of a picture whose first segment is missing
        }
        if !first && self.cur.as_ref().is_some_and(|c| c.inter) {
            return Ok(());
        }
        let sps_list = &self.sps;
        let pps_list = &self.pps;
        let lookup = |id: u32| -> Option<(Sps, Pps)> {
            let p = pps_list.get(id as usize)?.as_ref()?;
            let s = sps_list.get(p.sps_id as usize)?.as_ref()?;
            Some((s.clone(), p.clone()))
        };
        let prev = self.segs.iter().rev().find(|s| !s.hdr.dependent).map(|s| &s.hdr);
        let (hdr, sps, pps) = slice::parse(&rbsp, kind, &lookup, prev)?;
        if first {
            self.cur = Some(Current { sps, pps, nal: kind, tid, poc_lsb: hdr.poc_lsb, output: hdr.pic_output, inter: hdr.inter });
        }
        if hdr.inter {
            if let Some(c) = self.cur.as_mut() {
                c.inter = true;
            }
            self.segs.clear();
            return Ok(());
        }
        self.segs.push(Segment { hdr, rbsp, removed });
        Ok(())
    }

    /// Decodes the picture whose segments have been collected.
    pub fn finish(&mut self) -> Res<()> {
        let Some(cur) = self.cur.take() else {
            self.segs.clear();
            return Ok(());
        };
        let segs = std::mem::take(&mut self.segs);
        let hash = self.pending_hash.take();
        // picture order count (8.3.1)
        let kind = cur.nal;
        let irap = (16..=23).contains(&kind);
        let no_rasl_output = irap && (kind <= 20 || self.after_eos || self.poc.first);
        if irap && no_rasl_output && !self.poc.first {
            self.cvs += 1;
        }
        let lsb = cur.poc_lsb;
        let max = 1i64 << cur.sps.log2_max_poc_lsb;
        let msb = if irap && no_rasl_output {
            0
        } else {
            let (pl, pm) = (self.poc.prev_lsb as i64, self.poc.prev_msb as i64);
            let l = lsb as i64;
            if l < pl && pl - l >= max / 2 {
                pm + max
            } else if l > pl && l - pl > max / 2 {
                pm - max
            } else {
                pm
            }
        } as i32;
        let poc = msb + lsb as i32;
        let sub_layer_non_ref = kind <= 14 && kind % 2 == 0;
        if cur.tid == 0 && !(6..=9).contains(&kind) && !sub_layer_non_ref {
            self.poc.prev_lsb = lsb;
            self.poc.prev_msb = msb;
        }
        self.poc.first = false;
        self.after_eos = false;
        if irap {
            self.rasl_skip = no_rasl_output;
        }
        // a RASL picture after a CRA that starts a sequence isn't output (it refers to pictures before it)
        let rasl_dropped = (8..=9).contains(&kind) && self.rasl_skip;
        let mut entry = PicLog { poc, cvs: self.cvs, nal_type: kind, output: cur.output && !rasl_dropped, decoded: None };
        if cur.inter || rasl_dropped || segs.is_empty() {
            if cur.inter && !self.opts.skip_inter {
                return Err(super::unsupported("HEVC P and B slices (only intra pictures are read)"));
            }
            self.log.push(entry);
            return Ok(());
        }
        let mut pic = decode_picture(&cur.sps, &cur.pps, &segs, self.opts.threads)?;
        pic.poc = poc;
        pic.nal_type = kind;
        pic.output = entry.output;
        if let Some(h) = hash {
            let comps = if pic.chroma { 3 } else { 1 };
            let mut ok = true;
            for c in 0..comps {
                let sub = if c == 0 { 1 } else { 2 };
                let deep = (if c == 0 { pic.bit_depth_y } else { pic.bit_depth_c }) > 8;
                let mine = sei::plane_hash(&h, &pic.planes[c], pic.stride[c], pic.width / sub, pic.height / sub, deep);
                ok &= sei::matches(&h, c, &mine);
            }
            pic.hash_ok = Some(ok);
        }
        entry.decoded = Some(self.out.len());
        self.log.push(entry);
        self.out.push(pic);
        Ok(())
    }
}

// 9.3.2.1: the contexts a substream starting at CTB `rs` begins with.
fn start_contexts(p: &PicCtx, sh: &SliceHeader, rs: usize, at_segment_start: bool, wpp: &Option<Contexts>, ds: &Option<(Contexts, i32)>) -> (Contexts, bool) {
    let g = p.geo;
    let ts = g.rs2ts[rs] as usize;
    let first_in_tile = ts == 0 || g.tile_id[g.ts2rs[ts - 1] as usize] != g.tile_id[rs];
    if first_in_tile {
        return (Contexts::init(sh.qp), true);
    }
    let x = rs % g.wctb;
    let row_start = p.pps.entropy_sync && (x == 0 || g.tile_id[rs - 1] != g.tile_id[rs]);
    if row_start {
        let (x0, y0) = (x << g.log2_ctb, (rs / g.wctb) << g.log2_ctb);
        let t = p.avail(x0, y0, (x0 + g.ctb) as isize, y0 as isize - g.ctb as isize);
        if t {
            if let Some(c) = wpp {
                return (c.clone(), true);
            }
        }
        return (Contexts::init(sh.qp), true);
    }
    if at_segment_start && sh.dependent {
        if let Some((c, _)) = ds {
            return (c.clone(), false);
        }
    }
    (Contexts::init(sh.qp), !sh.dependent)
}

/// Decodes the CTUs of one slice segment in order (substreams one after another).
fn decode_segment(p: &PicCtx, seg: usize, data: &[u8], wpp: &mut Option<Contexts>, ds: &mut Option<(Contexts, i32)>, sink: Option<&SyncSender<Deferred>>) -> Res<()> {
    let g = p.geo;
    let sh = &p.segs[seg];
    let nctb = g.wctb * g.hctb;
    let mut ts = g.rs2ts[sh.segment_address as usize] as usize;
    let mut rs = g.ts2rs[ts] as usize;
    // the availability checks in start_contexts need the CTB's slice
    p.pic.set_slice_of(rs, seg as u32);
    let (ctx, fresh_qp) = start_contexts(p, sh, rs, true, wpp, ds);
    let qp = if fresh_qp { sh.qp } else { ds.as_ref().map_or(sh.qp, |d| d.1) };
    let mut dec = CtuDecoder::new(p, seg as u32, data, ctx, qp);
    if sink.is_some() {
        dec.defer = Some(Deferred::default());
    }
    loop {
        let end = dec.ctu(rs)?;
        if let (Some(tx), Some(d)) = (sink, dec.defer.as_mut()) {
            if tx.send(std::mem::take(d)).is_err() {
                return Err(bad("an HEVC picture's reconstruction stopped"));
            }
        }
        // 9.3.1: after the second CTB of a row of a tile, its contexts are kept for the next row
        if p.pps.entropy_sync && (rs % g.wctb == 1 || (rs > 1 && g.tile_id[rs] != g.tile_id[rs - 2])) {
            *wpp = Some(dec.ctx.clone());
        }
        ts += 1;
        if end {
            if p.pps.dependent_slices {
                *ds = Some((dec.ctx.clone(), dec.last_qpy));
            }
            return Ok(());
        }
        if ts >= nctb {
            return Err(bad("an HEVC slice runs past the end of its picture"));
        }
        let next = g.ts2rs[ts] as usize;
        let new_tile = p.pps.tiles && g.tile_id[next] != g.tile_id[rs];
        let new_row = p.pps.entropy_sync && (next.is_multiple_of(g.wctb) || g.tile_id[next - 1] != g.tile_id[next]);
        rs = next;
        if new_tile || new_row {
            let rest = dec.end_of_subset()?;
            dec.restart(rest);
            p.pic.set_slice_of(rs, seg as u32);
            let (ctx, _) = start_contexts(p, sh, rs, false, wpp, ds);
            dec.ctx = ctx;
            dec.reset_qp();
        }
    }
}

fn decode_picture(sps: &Sps, pps: &Pps, segs: &[Segment], threads: usize) -> Res<Picture> {
    let geo = Geometry::new(sps, pps)?;
    let mut bufs = geo.buffers();
    let shared = Shared::new(&mut bufs);
    let scans = Scans::new();
    let hdrs: Vec<SliceHeader> = segs.iter().map(|s| s.hdr.clone()).collect();
    let scaling = if sps.scaling_list_enabled { pps.scaling_list.as_ref().or(sps.scaling_list.as_ref()) } else { None };
    let pc = PicCtx { sps, pps, geo: &geo, pic: shared, scans: &scans, scaling, segs: &hdrs };
    if !decode_parallel(&pc, segs, threads)? {
        // in order; with a second thread, that one reconstructs what this one has parsed
        let parse = |sink: Option<&SyncSender<Deferred>>| -> Res<()> {
            let mut wpp = None;
            let mut ds = None;
            for (i, s) in segs.iter().enumerate() {
                let data = s.rbsp.get(s.hdr.data_offset..).unwrap_or(&[]);
                decode_segment(&pc, i, data, &mut wpp, &mut ds, sink)?;
            }
            Ok(())
        };
        if threads < 2 {
            parse(None)?;
        } else {
            let (tx, rx) = sync_channel::<Deferred>(256);
            let pcr = &pc;
            let (parsed, built) = std::thread::scope(|sc| {
                let h = sc.spawn(move || -> Res<()> {
                    let mut refs = [0i32; 129];
                    let mut buf = [0i32; 32 * 32];
                    for d in rx {
                        run_deferred(pcr, &d, &mut refs, &mut buf)?;
                    }
                    Ok(())
                });
                let parsed = parse(Some(&tx));
                drop(tx);
                (parsed, h.join().unwrap_or_else(|_| Err(bad("an HEVC picture's reconstruction failed"))))
            });
            built?;
            parsed?;
        }
    }
    // in-loop filters
    let any_deblock = hdrs.iter().any(|h| !h.deblocking_disabled);
    if any_deblock {
        // all vertical edges, then all horizontal ones; bands of CTB rows don't touch each other's
        // samples within a direction (8.7.2)
        let ctb = geo.ctb;
        in_bands(&geo, threads, &|a, b| filter::deblock(&pc, true, a * ctb, b * ctb));
        in_bands(&geo, threads, &|a, b| filter::deblock(&pc, false, a * ctb, b * ctb));
    }
    let any_sao = sps.sao && hdrs.iter().any(|h| h.sao_luma || h.sao_chroma);
    let mut planes = std::mem::take(&mut bufs.planes);
    if any_sao {
        let src = planes.clone();
        let sp = [src[0].as_ptr(), src[1].as_ptr(), src[2].as_ptr()];
        let dp = [planes[0].as_mut_ptr(), planes[1].as_mut_ptr(), planes[2].as_mut_ptr()];
        let (sp, dp) = (Planes(sp.map(|q| q as *mut u16)), Planes(dp));
        // each band reads the copy and writes only its own CTB rows
        in_bands(&geo, threads, &|a, b| unsafe { filter::sao(&pc, sp.get().map(|q| q as *const u16), dp.get(), a, b) });
    }
    Ok(Picture {
        width: geo.width,
        height: geo.height,
        chroma: geo.chroma,
        bit_depth_y: sps.bit_depth_y,
        bit_depth_c: sps.bit_depth_c,
        planes,
        stride: bufs.stride,
        crop: sps.conf_win,
        poc: 0,
        nal_type: 0,
        output: true,
        hash_ok: None,
        full_range: sps.vui.full_range,
        matrix: sps.vui.matrix,
    })
}

/// The substreams of a slice segment (its entry points, 7.4.7.1) as byte ranges of its RBSP.
/// Entry point offsets count the NAL unit's bytes with emulation prevention bytes in them;
/// `removed` lists where those were. None when the offsets don't fit the data.
fn substreams(s: &Segment) -> Option<Vec<(usize, usize)>> {
    let removed = &s.removed;
    let mut esc = s.hdr.data_offset;
    for &r in removed {
        if r <= esc {
            esc += 1;
        } else {
            break;
        }
    }
    let mut starts = vec![s.hdr.data_offset];
    for &off in &s.hdr.entry_points {
        esc = esc.checked_add(off as usize)?;
        if removed.binary_search(&esc).is_ok() {
            return None;
        }
        let u = esc - removed.partition_point(|&r| r < esc);
        if u <= *starts.last()? || u >= s.rbsp.len() {
            return None;
        }
        starts.push(u);
    }
    let mut out = Vec::with_capacity(starts.len());
    for (k, &a) in starts.iter().enumerate() {
        let b = starts.get(k + 1).copied().unwrap_or(s.rbsp.len());
        out.push((a, b));
    }
    Some(out)
}

/// Wavefront bookkeeping for the rows of one picture decoded on several threads: how many CTBs
/// of each row are done, the contexts each row leaves after its second CTB, and a stop flag.
struct Wavefront {
    done: Vec<AtomicUsize>,
    saved: Vec<Mutex<Option<Contexts>>>,
    lock: Mutex<()>,
    cv: Condvar,
    stop: AtomicBool,
    error: Mutex<Option<super::Error>>,
}

impl Wavefront {
    fn new(rows: usize) -> Wavefront {
        Wavefront {
            done: (0..rows).map(|_| AtomicUsize::new(0)).collect(),
            saved: (0..rows).map(|_| Mutex::new(None)).collect(),
            lock: Mutex::new(()),
            cv: Condvar::new(),
            stop: AtomicBool::new(false),
            error: Mutex::new(None),
        }
    }

    /// Waits until `need` CTBs of `row` are done; false when decoding stopped.
    fn wait(&self, row: usize, need: usize) -> bool {
        if self.done[row].load(Ordering::Acquire) >= need {
            return true;
        }
        let mut g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        while self.done[row].load(Ordering::Acquire) < need {
            if self.stop.load(Ordering::Acquire) {
                return false;
            }
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        true
    }

    fn advance(&self, row: usize, n: usize) {
        self.done[row].store(n, Ordering::Release);
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.cv.notify_all();
    }

    fn fail(&self, e: super::Error) {
        let mut slot = self.error.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(e);
        }
        drop(slot);
        self.stop.store(true, Ordering::Release);
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.cv.notify_all();
    }
}

/// The end of a substream: the last one ends the slice segment, the others end with
/// end_of_subset_one_bit (9.3.2.5) and must not end the segment.
fn end_of_substream(dec: &mut CtuDecoder, end: bool, last: bool) -> Res<()> {
    if last {
        if !end {
            return Err(bad("an HEVC slice runs past the end of its picture"));
        }
        return Ok(());
    }
    if end {
        return Err(bad("an HEVC slice ends before its picture does"));
    }
    dec.end_of_subset().map(|_| ())
}

/// One CTB row of a single-segment wavefront picture, waiting on the row above as 9.3.1 and
/// 6.4.1 need: its contexts after its second CTB, and each CTB above and to the right decoded.
fn wpp_row(p: &PicCtx, data: &[u8], row: usize, wf: &Wavefront) -> Res<()> {
    let g = p.geo;
    let sh = &p.segs[0];
    let w = g.wctb;
    let ctx = if row == 0 || w == 1 {
        Contexts::init(sh.qp)
    } else {
        if !wf.wait(row - 1, 2) {
            return Ok(());
        }
        let saved = wf.saved[row - 1].lock().unwrap_or_else(|e| e.into_inner()).clone();
        saved.unwrap_or_else(|| Contexts::init(sh.qp))
    };
    let mut dec = CtuDecoder::new(p, 0, data, ctx, sh.qp);
    for x in 0..w {
        if row > 0 && !wf.wait(row - 1, (x + 2).min(w)) {
            return Ok(());
        }
        let rs = row * w + x;
        p.pic.set_slice_of(rs, 0);
        let end = dec.ctu(rs)?;
        if x == 1 {
            *wf.saved[row].lock().unwrap_or_else(|e| e.into_inner()) = Some(dec.ctx.clone());
        }
        if x + 1 == w {
            end_of_substream(&mut dec, end, row + 1 == g.hctb)?;
        } else if end {
            return Err(bad("an HEVC slice ends before its picture does"));
        }
        wf.advance(row, x + 1);
    }
    Ok(())
}

/// One tile of a single-segment picture with tiles (and no wavefronts): tiles don't depend on
/// each other until the in-loop filters.
fn tile_substream(p: &PicCtx, data: &[u8], ts0: usize, ts1: usize, last: bool) -> Res<()> {
    let g = p.geo;
    let sh = &p.segs[0];
    let mut dec = CtuDecoder::new(p, 0, data, Contexts::init(sh.qp), sh.qp);
    for ts in ts0..ts1 {
        let rs = g.ts2rs[ts] as usize;
        p.pic.set_slice_of(rs, 0);
        let end = dec.ctu(rs)?;
        if ts + 1 == ts1 {
            end_of_substream(&mut dec, end, last)?;
        } else if end {
            return Err(bad("an HEVC slice ends before its picture does"));
        }
    }
    Ok(())
}

/// Decodes a picture made of one slice segment whose substreams can go to several threads (CTB
/// rows of a wavefront picture, or tiles). False when the picture isn't of that kind (or its
/// entry points don't fit), so the caller decodes it in order instead.
fn decode_parallel(p: &PicCtx, segs: &[Segment], threads: usize) -> Res<bool> {
    let g = p.geo;
    if threads < 2 || segs.len() != 1 || segs[0].hdr.segment_address != 0 || p.pps.tiles == p.pps.entropy_sync {
        return Ok(false);
    }
    let Some(ranges) = substreams(&segs[0]) else { return Ok(false) };
    let data = &segs[0].rbsp;
    if p.pps.entropy_sync {
        if ranges.len() != g.hctb || g.hctb < 2 {
            return Ok(false);
        }
        let wf = Wavefront::new(g.hctb);
        let next = AtomicUsize::new(0);
        std::thread::scope(|sc| {
            for _ in 0..threads.min(g.hctb) {
                sc.spawn(|| loop {
                    let row = next.fetch_add(1, Ordering::Relaxed);
                    if row >= g.hctb || wf.stop.load(Ordering::Acquire) {
                        break;
                    }
                    let (a, b) = ranges[row];
                    if let Err(e) = wpp_row(p, &data[a..b], row, &wf) {
                        wf.fail(e);
                        break;
                    }
                });
            }
        });
        if let Some(e) = wf.error.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(e);
        }
        return Ok(true);
    }
    // tiles: their first CTBs in tile scan order
    let nctb = g.wctb * g.hctb;
    let mut firsts = vec![0usize];
    for ts in 1..nctb {
        if g.tile_id[g.ts2rs[ts] as usize] != g.tile_id[g.ts2rs[ts - 1] as usize] {
            firsts.push(ts);
        }
    }
    if ranges.len() != firsts.len() {
        return Ok(false);
    }
    firsts.push(nctb);
    let ntiles = ranges.len();
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let error: Mutex<Option<super::Error>> = Mutex::new(None);
    std::thread::scope(|sc| {
        for _ in 0..threads.min(ntiles) {
            sc.spawn(|| loop {
                let t = next.fetch_add(1, Ordering::Relaxed);
                if t >= ntiles || stop.load(Ordering::Acquire) {
                    break;
                }
                let (a, b) = ranges[t];
                if let Err(e) = tile_substream(p, &data[a..b], firsts[t], firsts[t + 1], t + 1 == ntiles) {
                    let mut slot = error.lock().unwrap_or_else(|e| e.into_inner());
                    if slot.is_none() {
                        *slot = Some(e);
                    }
                    stop.store(true, Ordering::Release);
                    break;
                }
            });
        }
    });
    if let Some(e) = error.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(e);
    }
    Ok(true)
}

/// Runs work(y0, y1) over bands of whole CTB rows on up to `threads` threads.
fn in_bands(g: &Geometry, threads: usize, work: &(dyn Fn(usize, usize) + Sync)) {
    let rows = g.hctb;
    let n = threads.min(rows).max(1);
    if n == 1 {
        work(0, rows);
        return;
    }
    let per = rows.div_ceil(n);
    std::thread::scope(|sc| {
        for k in 0..n {
            let (a, b) = (k * per, ((k + 1) * per).min(rows));
            if a < b {
                sc.spawn(move || work(a, b));
            }
        }
    });
}

/// Plane pointers handed to the filter threads (each writes rows no other one does).
#[derive(Clone, Copy)]
struct Planes([*mut u16; 3]);

unsafe impl Send for Planes {}
unsafe impl Sync for Planes {}

impl Planes {
    fn get(&self) -> [*mut u16; 3] {
        self.0
    }
}
