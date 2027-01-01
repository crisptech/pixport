//! Sequence and picture parameter sets (H.265 7.3.2.2, 7.3.2.3, 7.3.3, 7.3.4, E.2), with the
//! variables 7.4.3 derives from them. Only what an intra picture needs is kept; the rest is parsed
//! past. Tools outside Main, Main 10 and Main Still Picture (4:2:2, 4:4:4, range and screen content
//! extensions in use) are refused as unsupported.

use super::bits::Bits;
use super::{bad, unsupported, Res};

pub const MAX_WIDTH: u32 = 16888; // level 6.2's sqrt(8 * MaxLumaPs), the largest side H.265 allows

#[derive(Clone, Debug)]
pub struct ScalingList {
    /// ScalingFactor[sizeId][matrixId] as row-major (y * n + x) arrays; 32x32 uses matrixId 0 and 3.
    pub factor: [[Vec<u8>; 6]; 4],
}

impl ScalingList {
    fn default_list(size_id: usize, matrix_id: usize) -> Vec<u8> {
        const INTRA: [u8; 64] = [
            16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 16, 17, 16, 17, 18, 17, 18, 18, 17, 18, 21, 19, 20, 21, 20, 19, 21, 24,
            22, 22, 24, 24, 22, 22, 24, 25, 25, 27, 30, 27, 25, 25, 29, 31, 35, 35, 31, 29, 36, 41, 44, 41, 36, 47, 54, 54, 47,
            65, 70, 65, 88, 88, 115,
        ];
        const INTER: [u8; 64] = [
            16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 20, 20, 20, 20, 20, 20, 20, 24,
            24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 28, 28, 28, 28, 28, 28, 33, 33, 33, 33, 33, 41, 41, 41, 41,
            54, 54, 54, 71, 71, 91,
        ];
        if size_id == 0 {
            vec![16; 16]
        } else if matrix_id < 3 {
            INTRA.to_vec()
        } else {
            INTER.to_vec()
        }
    }

    /// Builds ScalingFactor from ScalingList values (in up-right diagonal order) and DC values (7.4.5).
    fn build(lists: &[[Vec<u8>; 6]; 4], dc: &[[u8; 6]; 2]) -> ScalingList {
        let mut factor: [[Vec<u8>; 6]; 4] = Default::default();
        for size_id in 0..4 {
            let n = 4usize << size_id;
            let coef = if size_id == 0 { 4 } else { 8 };
            let scan = super::tables::diag_scan(coef);
            let rep = n / coef;
            for m in 0..6 {
                let src = &lists[size_id][m];
                let mut f = vec![0u8; n * n];
                if src.is_empty() {
                    factor[size_id][m] = f;
                    continue;
                }
                for (i, &(x, y)) in scan.iter().enumerate() {
                    for j in 0..rep {
                        for k in 0..rep {
                            f[(y as usize * rep + j) * n + x as usize * rep + k] = src[i];
                        }
                    }
                }
                if size_id >= 2 {
                    f[0] = dc[size_id - 2][m];
                }
                factor[size_id][m] = f;
            }
        }
        ScalingList { factor }
    }

    pub fn defaults() -> ScalingList {
        let mut lists: [[Vec<u8>; 6]; 4] = Default::default();
        for (s, row) in lists.iter_mut().enumerate() {
            for (m, l) in row.iter_mut().enumerate() {
                *l = Self::default_list(s, m);
            }
        }
        Self::build(&lists, &[[16; 6]; 2])
    }

    /// scaling_list_data() (7.3.4).
    pub fn parse(b: &mut Bits) -> Res<ScalingList> {
        let mut lists: [[Vec<u8>; 6]; 4] = Default::default();
        let mut dc = [[16u8; 6]; 2];
        for size_id in 0..4 {
            let step = if size_id == 3 { 3 } else { 1 };
            let mut m = 0;
            while m < 6 {
                let coef_num = 64.min(1 << (4 + (size_id << 1)));
                if !b.flag()? {
                    let delta = b.ue()? as usize * step;
                    if delta > m {
                        return Err(bad("a scaling list refers to one that doesn't exist"));
                    }
                    if delta == 0 {
                        lists[size_id][m] = Self::default_list(size_id, m);
                        if size_id > 1 {
                            dc[size_id - 2][m] = 16;
                        }
                    } else {
                        let r = m - delta;
                        lists[size_id][m] = lists[size_id][r].clone();
                        if size_id > 1 {
                            dc[size_id - 2][m] = dc[size_id - 2][r];
                        }
                    }
                } else {
                    let mut next: i32 = 8;
                    if size_id > 1 {
                        let d = b.se_range(-7, 247, "scaling_list_dc_coef_minus8")?;
                        next = d + 8;
                        dc[size_id - 2][m] = next as u8;
                    }
                    let mut l = vec![0u8; coef_num];
                    for v in l.iter_mut() {
                        let delta = b.se_range(-128, 127, "scaling_list_delta_coef")?;
                        next = (next + delta + 256) % 256;
                        if next == 0 {
                            return Err(bad("a scaling list holds a zero"));
                        }
                        *v = next as u8;
                    }
                    lists[size_id][m] = l;
                }
                m += step;
            }
        }
        // 32x32 chroma lists (only used for 4:4:4) aren't coded; keep them from 16x16 for completeness
        for m in [1, 2, 4, 5] {
            lists[3][m] = lists[2][m].clone();
            dc[1][m] = dc[0][m];
        }
        Ok(Self::build(&lists, &dc))
    }
}

/// profile_tier_level() (7.3.3): the general profile is returned, sub-layers are skipped.
fn profile_tier_level(b: &mut Bits, max_sub_layers_minus1: u32) -> Res<(u32, u32)> {
    b.skip(2)?; // general_profile_space
    b.skip(1)?; // general_tier_flag
    let profile = b.u(5)?;
    let compat = b.u(32)?;
    b.skip(4 + 43 + 1)?;
    let level = b.u(8)?;
    let mut sub_profile = [false; 8];
    let mut sub_level = [false; 8];
    for i in 0..max_sub_layers_minus1 as usize {
        sub_profile[i] = b.flag()?;
        sub_level[i] = b.flag()?;
    }
    if max_sub_layers_minus1 > 0 {
        b.skip(2 * (8 - max_sub_layers_minus1 as usize))?;
    }
    for i in 0..max_sub_layers_minus1 as usize {
        if sub_profile[i] {
            b.skip(88)?;
        }
        if sub_level[i] {
            b.skip(8)?;
        }
    }
    let _ = compat;
    Ok((profile, level))
}

fn sub_layer_hrd(b: &mut Bits, cpb_cnt: u32, sub_pic: bool) -> Res<()> {
    for _ in 0..cpb_cnt {
        b.ue()?;
        b.ue()?;
        if sub_pic {
            b.ue()?;
            b.ue()?;
        }
        b.skip(1)?;
    }
    Ok(())
}

/// hrd_parameters() (E.2.2), parsed past.
pub fn hrd_parameters(b: &mut Bits, common: bool, max_sub_layers_minus1: u32) -> Res<()> {
    let mut nal = false;
    let mut vcl = false;
    let mut sub_pic = false;
    if common {
        nal = b.flag()?;
        vcl = b.flag()?;
        if nal || vcl {
            sub_pic = b.flag()?;
            if sub_pic {
                b.skip(8 + 5 + 1 + 5)?;
            }
            b.skip(4 + 4)?;
            if sub_pic {
                b.skip(4)?;
            }
            b.skip(5 + 5 + 5)?;
        }
    }
    for _ in 0..=max_sub_layers_minus1 {
        let fixed_general = b.flag()?;
        let fixed_cvs = if !fixed_general { b.flag()? } else { true };
        let mut low_delay = false;
        if fixed_cvs {
            b.ue()?;
        } else {
            low_delay = b.flag()?;
        }
        let cpb_cnt = if !low_delay { b.ue_max(31, "cpb_cnt_minus1")? + 1 } else { 1 };
        if nal {
            sub_layer_hrd(b, cpb_cnt, sub_pic)?;
        }
        if vcl {
            sub_layer_hrd(b, cpb_cnt, sub_pic)?;
        }
    }
    Ok(())
}

#[derive(Clone, Debug, Default)]
pub struct Vui {
    pub full_range: Option<bool>,
    pub colour_primaries: u8,
    pub transfer: u8,
    pub matrix: u8,
}

fn vui_parameters(b: &mut Bits, max_sub_layers_minus1: u32) -> Res<Vui> {
    let mut v = Vui { full_range: None, colour_primaries: 2, transfer: 2, matrix: 2 };
    if b.flag()? {
        let idc = b.u(8)?;
        if idc == 255 {
            b.skip(32)?;
        }
    }
    if b.flag()? {
        b.skip(1)?;
    }
    if b.flag()? {
        b.skip(3)?;
        v.full_range = Some(b.flag()?);
        if b.flag()? {
            v.colour_primaries = b.u(8)? as u8;
            v.transfer = b.u(8)? as u8;
            v.matrix = b.u(8)? as u8;
        }
    }
    if b.flag()? {
        b.ue()?;
        b.ue()?;
    }
    b.skip(3)?; // neutral_chroma_indication_flag, field_seq_flag, frame_field_info_present_flag
    if b.flag()? {
        for _ in 0..4 {
            b.ue()?;
        }
    }
    if b.flag()? {
        b.skip(64)?;
        if b.flag()? {
            b.ue()?;
        }
        if b.flag()? {
            hrd_parameters(b, true, max_sub_layers_minus1)?;
        }
    }
    if b.flag()? {
        b.skip(3)?;
        for _ in 0..5 {
            b.ue()?;
        }
    }
    Ok(v)
}

#[derive(Clone, Debug, Default)]
pub struct StRps {
    pub neg: Vec<(i32, bool)>,
    pub pos: Vec<(i32, bool)>,
}

impl StRps {
    pub fn num_delta_pocs(&self) -> usize {
        self.neg.len() + self.pos.len()
    }
}

/// st_ref_pic_set( idx ) (7.3.7, 7.4.8). `sets` holds the SPS's candidates decoded so far.
pub fn st_ref_pic_set(b: &mut Bits, idx: usize, num_in_sps: usize, sets: &[StRps]) -> Res<StRps> {
    let inter = idx != 0 && b.flag()?;
    if inter {
        let delta_idx = if idx == num_in_sps { b.ue()? as usize + 1 } else { 1 };
        if delta_idx > idx {
            return Err(bad("a reference picture set refers to one that doesn't exist"));
        }
        let r = &sets[idx - delta_idx];
        let sign = b.flag()?;
        let abs = b.ue_max(1 << 15, "abs_delta_rps_minus1")? as i32 + 1;
        let delta_rps = if sign { -abs } else { abs };
        let n = r.num_delta_pocs();
        let mut used = vec![false; n + 1];
        let mut use_delta = vec![true; n + 1];
        for j in 0..=n {
            used[j] = b.flag()?;
            if !used[j] {
                use_delta[j] = b.flag()?;
            }
        }
        let nneg = r.neg.len();
        let mut out = StRps::default();
        for j in (0..r.pos.len()).rev() {
            let d = r.pos[j].0 + delta_rps;
            if d < 0 && use_delta[nneg + j] {
                out.neg.push((d, used[nneg + j]));
            }
        }
        if delta_rps < 0 && use_delta[n] {
            out.neg.push((delta_rps, used[n]));
        }
        for j in 0..nneg {
            let d = r.neg[j].0 + delta_rps;
            if d < 0 && use_delta[j] {
                out.neg.push((d, used[j]));
            }
        }
        for j in (0..nneg).rev() {
            let d = r.neg[j].0 + delta_rps;
            if d > 0 && use_delta[j] {
                out.pos.push((d, used[j]));
            }
        }
        if delta_rps > 0 && use_delta[n] {
            out.pos.push((delta_rps, used[n]));
        }
        for j in 0..r.pos.len() {
            let d = r.pos[j].0 + delta_rps;
            if d > 0 && use_delta[nneg + j] {
                out.pos.push((d, used[nneg + j]));
            }
        }
        if out.neg.len() > 16 || out.pos.len() > 16 {
            return Err(bad("a reference picture set is too large"));
        }
        Ok(out)
    } else {
        let nneg = b.ue_max(16, "num_negative_pics")? as usize;
        let npos = b.ue_max(16, "num_positive_pics")? as usize;
        let mut out = StRps::default();
        let mut poc = 0i32;
        for _ in 0..nneg {
            poc -= b.ue_max(1 << 15, "delta_poc_s0_minus1")? as i32 + 1;
            out.neg.push((poc, b.flag()?));
        }
        poc = 0;
        for _ in 0..npos {
            poc += b.ue_max(1 << 15, "delta_poc_s1_minus1")? as i32 + 1;
            out.pos.push((poc, b.flag()?));
        }
        Ok(out)
    }
}

#[derive(Clone, Debug)]
pub struct Sps {
    pub id: u32,
    pub profile: u32,
    pub level: u32,
    pub chroma_format_idc: u32,
    pub width: u32,
    pub height: u32,
    pub conf_win: [u32; 4], // left, right, top, bottom in luma samples
    pub bit_depth_y: u32,
    pub bit_depth_c: u32,
    pub log2_max_poc_lsb: u32,
    pub log2_min_cb: u32,
    pub log2_ctb: u32,
    pub log2_min_tb: u32,
    pub log2_max_tb: u32,
    pub max_th_depth_intra: u32,
    pub scaling_list_enabled: bool,
    pub scaling_list: Option<ScalingList>, // SPS list (defaults when enabled and not coded)
    pub amp: bool,
    pub sao: bool,
    pub pcm: bool,
    pub pcm_bit_depth_y: u32,
    pub pcm_bit_depth_c: u32,
    pub log2_min_pcm: u32,
    pub log2_max_pcm: u32,
    pub pcm_loop_filter_disabled: bool,
    pub st_rps: Vec<StRps>,
    pub long_term_refs_present: bool,
    pub num_long_term_ref_pics_sps: u32,
    pub temporal_mvp: bool,
    pub strong_intra_smoothing: bool,
    pub vui: Vui,
    // derived
    pub ctb_size: u32,
    pub width_ctbs: u32,
    pub height_ctbs: u32,
}

impl Sps {
    pub fn parse(rbsp: &[u8], max_pixels: u64) -> Res<Sps> {
        let mut b = Bits::new(rbsp);
        b.skip(4)?; // sps_video_parameter_set_id
        let max_sub_layers_minus1 = b.u(3)?;
        if max_sub_layers_minus1 > 6 {
            return Err(bad("an SPS claims too many sub-layers"));
        }
        b.skip(1)?;
        let (profile, level) = profile_tier_level(&mut b, max_sub_layers_minus1)?;
        let id = b.ue_max(15, "sps_seq_parameter_set_id")?;
        let chroma_format_idc = b.ue_max(3, "chroma_format_idc")?;
        if chroma_format_idc == 3 {
            b.skip(1)?; // separate_colour_plane_flag
        }
        if chroma_format_idc > 1 {
            return Err(unsupported(&format!(
                "HEVC with {} chroma (only 4:2:0 and monochrome are read)",
                if chroma_format_idc == 2 { "4:2:2" } else { "4:4:4" }
            )));
        }
        let width = b.ue()?;
        let height = b.ue()?;
        if width == 0 || height == 0 || width > MAX_WIDTH || height > MAX_WIDTH {
            return Err(bad(&format!("an HEVC picture claims an impossible size ({width} x {height})")));
        }
        if width as u64 * height as u64 > max_pixels {
            return Err(super::too_large(width, height, max_pixels));
        }
        let (sub_w, sub_h) = if chroma_format_idc == 1 { (2, 2) } else { (1, 1) };
        let mut conf_win = [0u32; 4];
        if b.flag()? {
            for v in conf_win.iter_mut() {
                *v = b.ue_max(MAX_WIDTH, "conf_win offset")?;
            }
            conf_win[0] *= sub_w;
            conf_win[1] *= sub_w;
            conf_win[2] *= sub_h;
            conf_win[3] *= sub_h;
            if conf_win[0] + conf_win[1] >= width || conf_win[2] + conf_win[3] >= height {
                return Err(bad("an HEVC conformance window leaves no picture"));
            }
        }
        let bit_depth_y = b.ue_max(8, "bit_depth_luma_minus8")? + 8;
        let bit_depth_c = b.ue_max(8, "bit_depth_chroma_minus8")? + 8;
        if bit_depth_y > 10 || bit_depth_c > 10 {
            return Err(unsupported(&format!("HEVC with {} bits (8 and 10 are read)", bit_depth_y.max(bit_depth_c))));
        }
        let log2_max_poc_lsb = b.ue_max(12, "log2_max_pic_order_cnt_lsb_minus4")? + 4;
        let ordering = b.flag()?;
        let first = if ordering { 0 } else { max_sub_layers_minus1 };
        for _ in first..=max_sub_layers_minus1 {
            b.ue()?;
            b.ue()?;
            b.ue()?;
        }
        let log2_min_cb = b.ue_max(3, "log2_min_luma_coding_block_size_minus3")? + 3;
        let log2_ctb = log2_min_cb + b.ue_max(3, "log2_diff_max_min_luma_coding_block_size")?;
        let log2_min_tb = b.ue_max(3, "log2_min_luma_transform_block_size_minus2")? + 2;
        let log2_max_tb = log2_min_tb + b.ue_max(3, "log2_diff_max_min_luma_transform_block_size")?;
        if !(4..=6).contains(&log2_ctb) || log2_min_tb >= log2_min_cb || log2_max_tb > 5 || log2_max_tb > log2_ctb {
            return Err(bad("an SPS has impossible block sizes"));
        }
        b.ue_max(4, "max_transform_hierarchy_depth_inter")?;
        let max_th_depth_intra = b.ue_max(log2_ctb - log2_min_tb, "max_transform_hierarchy_depth_intra")?;
        let scaling_list_enabled = b.flag()?;
        let mut scaling_list = None;
        if scaling_list_enabled {
            scaling_list = Some(if b.flag()? { ScalingList::parse(&mut b)? } else { ScalingList::defaults() });
        }
        let amp = b.flag()?;
        let sao = b.flag()?;
        let pcm = b.flag()?;
        let (mut pcm_bit_depth_y, mut pcm_bit_depth_c, mut log2_min_pcm, mut log2_max_pcm, mut pcm_lf) = (8, 8, 3, 3, false);
        if pcm {
            pcm_bit_depth_y = b.u(4)? + 1;
            pcm_bit_depth_c = b.u(4)? + 1;
            log2_min_pcm = b.ue_max(2, "log2_min_pcm_luma_coding_block_size_minus3")? + 3;
            log2_max_pcm = log2_min_pcm + b.ue_max(2, "log2_diff_max_min_pcm_luma_coding_block_size")?;
            pcm_lf = b.flag()?;
            if pcm_bit_depth_y > bit_depth_y || pcm_bit_depth_c > bit_depth_c || log2_max_pcm > 5.min(log2_ctb) {
                return Err(bad("an SPS has impossible PCM settings"));
            }
        }
        let n_rps = b.ue_max(64, "num_short_term_ref_pic_sets")? as usize;
        let mut st_rps = Vec::with_capacity(n_rps);
        for i in 0..n_rps {
            let r = st_ref_pic_set(&mut b, i, n_rps, &st_rps)?;
            st_rps.push(r);
        }
        let long_term_refs_present = b.flag()?;
        let mut num_long_term_ref_pics_sps = 0;
        if long_term_refs_present {
            num_long_term_ref_pics_sps = b.ue_max(32, "num_long_term_ref_pics_sps")?;
            for _ in 0..num_long_term_ref_pics_sps {
                b.skip(log2_max_poc_lsb as usize + 1)?;
            }
        }
        let temporal_mvp = b.flag()?;
        let strong_intra_smoothing = b.flag()?;
        let vui = if b.flag()? { vui_parameters(&mut b, max_sub_layers_minus1)? } else { Vui { full_range: None, colour_primaries: 2, transfer: 2, matrix: 2 } };
        // Main, Main 10 and Main Still Picture streams made to the first edition may carry any bits
        // here (sps_extension_data_flag), which decoders ignore; other profiles are read as today's
        // edition lays the extensions out
        if b.flag()? && !(1..=3).contains(&profile) {
            let range = b.flag()?;
            let multilayer = b.flag()?;
            let ext3d = b.flag()?;
            let scc = b.flag()?;
            let _ext4 = b.u(4)?;
            if scc {
                return Err(unsupported("HEVC screen content tools"));
            }
            if range {
                // sps_range_extension(): accepted only when every tool in it is off
                if b.u(9)? != 0 {
                    return Err(unsupported("HEVC range extension tools (only Main, Main 10 and Main Still Picture are read)"));
                }
            }
            // the multilayer and 3D extensions (and any later ones) only change other layers than
            // the base layer this decoder reads: what follows is left unread
            let _ = (multilayer, ext3d);
        }
        let ctb_size = 1 << log2_ctb;
        Ok(Sps {
            id,
            profile,
            level,
            chroma_format_idc,
            width,
            height,
            conf_win,
            bit_depth_y,
            bit_depth_c,
            log2_max_poc_lsb,
            log2_min_cb,
            log2_ctb,
            log2_min_tb,
            log2_max_tb,
            max_th_depth_intra,
            scaling_list_enabled,
            scaling_list,
            amp,
            sao,
            pcm,
            pcm_bit_depth_y,
            pcm_bit_depth_c,
            log2_min_pcm,
            log2_max_pcm,
            pcm_loop_filter_disabled: pcm_lf,
            st_rps,
            long_term_refs_present,
            num_long_term_ref_pics_sps,
            temporal_mvp,
            strong_intra_smoothing,
            vui,
            ctb_size,
            width_ctbs: width.div_ceil(ctb_size),
            height_ctbs: height.div_ceil(ctb_size),
        })
    }

    pub fn width_c(&self) -> u32 {
        if self.chroma_format_idc == 1 { self.width / 2 } else { self.width }
    }

    pub fn height_c(&self) -> u32 {
        if self.chroma_format_idc == 1 { self.height / 2 } else { self.height }
    }
}

#[derive(Clone, Debug)]
pub struct Pps {
    pub id: u32,
    pub sps_id: u32,
    pub dependent_slices: bool,
    pub output_flag_present: bool,
    pub num_extra_slice_header_bits: u32,
    pub sign_data_hiding: bool,
    pub cabac_init_present: bool,
    pub init_qp: i32,
    pub constrained_intra_pred: bool,
    pub transform_skip: bool,
    pub cu_qp_delta: bool,
    pub diff_cu_qp_delta_depth: u32,
    pub cb_qp_offset: i32,
    pub cr_qp_offset: i32,
    pub slice_chroma_qp_offsets_present: bool,
    pub weighted_pred: bool,
    pub weighted_bipred: bool,
    pub transquant_bypass: bool,
    pub tiles: bool,
    pub entropy_sync: bool,
    pub col_bd: Vec<u32>, // tile column boundaries in CTBs (len = columns + 1), set by `tile_layout`
    pub row_bd: Vec<u32>,
    pub uniform_spacing: bool,
    pub col_widths: Vec<u32>, // as coded (minus1 + 1), when not uniform
    pub row_heights: Vec<u32>,
    pub num_tile_cols: u32,
    pub num_tile_rows: u32,
    pub loop_filter_across_tiles: bool,
    pub loop_filter_across_slices: bool,
    pub deblocking_override_enabled: bool,
    pub deblocking_disabled: bool,
    pub beta_offset_div2: i32,
    pub tc_offset_div2: i32,
    pub scaling_list: Option<ScalingList>,
    pub lists_modification_present: bool,
    pub log2_parallel_merge_level: u32,
    pub slice_header_extension_present: bool,
}

impl Pps {
    pub fn parse(rbsp: &[u8]) -> Res<Pps> {
        let mut b = Bits::new(rbsp);
        let id = b.ue_max(63, "pps_pic_parameter_set_id")?;
        let sps_id = b.ue_max(15, "pps_seq_parameter_set_id")?;
        let dependent_slices = b.flag()?;
        let output_flag_present = b.flag()?;
        let num_extra_slice_header_bits = b.u(3)?;
        let sign_data_hiding = b.flag()?;
        let cabac_init_present = b.flag()?;
        b.ue_max(14, "num_ref_idx_l0_default_active_minus1")?;
        b.ue_max(14, "num_ref_idx_l1_default_active_minus1")?;
        let init_qp = 26 + b.se_range(-(26 + 6 * 8), 25, "init_qp_minus26")?;
        let constrained_intra_pred = b.flag()?;
        let transform_skip = b.flag()?;
        let cu_qp_delta = b.flag()?;
        let diff_cu_qp_delta_depth = if cu_qp_delta { b.ue_max(3, "diff_cu_qp_delta_depth")? } else { 0 };
        let cb_qp_offset = b.se_range(-12, 12, "pps_cb_qp_offset")?;
        let cr_qp_offset = b.se_range(-12, 12, "pps_cr_qp_offset")?;
        let slice_chroma_qp_offsets_present = b.flag()?;
        let weighted_pred = b.flag()?;
        let weighted_bipred = b.flag()?;
        let transquant_bypass = b.flag()?;
        let tiles = b.flag()?;
        let entropy_sync = b.flag()?;
        let (mut num_tile_cols, mut num_tile_rows, mut uniform_spacing) = (1, 1, true);
        let mut col_widths = Vec::new();
        let mut row_heights = Vec::new();
        let mut loop_filter_across_tiles = true;
        if tiles {
            num_tile_cols = b.ue_max(19, "num_tile_columns_minus1")? + 1;
            num_tile_rows = b.ue_max(21, "num_tile_rows_minus1")? + 1;
            uniform_spacing = b.flag()?;
            if !uniform_spacing {
                for _ in 0..num_tile_cols - 1 {
                    col_widths.push(b.ue_max(1 << 10, "column_width_minus1")? + 1);
                }
                for _ in 0..num_tile_rows - 1 {
                    row_heights.push(b.ue_max(1 << 10, "row_height_minus1")? + 1);
                }
            }
            loop_filter_across_tiles = b.flag()?;
        }
        let loop_filter_across_slices = b.flag()?;
        let (mut deblocking_override_enabled, mut deblocking_disabled, mut beta_offset_div2, mut tc_offset_div2) = (false, false, 0, 0);
        if b.flag()? {
            deblocking_override_enabled = b.flag()?;
            deblocking_disabled = b.flag()?;
            if !deblocking_disabled {
                beta_offset_div2 = b.se_range(-6, 6, "pps_beta_offset_div2")?;
                tc_offset_div2 = b.se_range(-6, 6, "pps_tc_offset_div2")?;
            }
        }
        let scaling_list = if b.flag()? { Some(ScalingList::parse(&mut b)?) } else { None };
        let lists_modification_present = b.flag()?;
        let log2_parallel_merge_level = b.ue_max(4, "log2_parallel_merge_level_minus2")? + 2;
        let slice_header_extension_present = b.flag()?;
        if b.flag()? {
            let range = b.flag()?;
            let multilayer = b.flag()?;
            let ext3d = b.flag()?;
            let scc = b.flag()?;
            let ext4 = b.u(4)?;
            if scc {
                return Err(unsupported("HEVC screen content tools"));
            }
            if range {
                // pps_range_extension(): accepted only with every tool at its default
                let ts = if transform_skip { b.ue()? } else { 0 };
                let ccp = b.flag()?;
                let list = b.flag()?;
                if ts != 0 || ccp || list || b.ue()? != 0 || b.ue()? != 0 {
                    return Err(unsupported("HEVC range extension tools (only Main, Main 10 and Main Still Picture are read)"));
                }
            }
            // as in the SPS: multilayer and 3D picture parameters only matter to other layers
            let _ = (multilayer, ext3d, ext4);
        }
        Ok(Pps {
            id,
            sps_id,
            dependent_slices,
            output_flag_present,
            num_extra_slice_header_bits,
            sign_data_hiding,
            cabac_init_present,
            init_qp,
            constrained_intra_pred,
            transform_skip,
            cu_qp_delta,
            diff_cu_qp_delta_depth,
            cb_qp_offset,
            cr_qp_offset,
            slice_chroma_qp_offsets_present,
            weighted_pred,
            weighted_bipred,
            transquant_bypass,
            tiles,
            entropy_sync,
            col_bd: Vec::new(),
            row_bd: Vec::new(),
            uniform_spacing,
            col_widths,
            row_heights,
            num_tile_cols,
            num_tile_rows,
            loop_filter_across_tiles,
            loop_filter_across_slices,
            deblocking_override_enabled,
            deblocking_disabled,
            beta_offset_div2,
            tc_offset_div2,
            scaling_list,
            lists_modification_present,
            log2_parallel_merge_level,
            slice_header_extension_present,
        })
    }

    /// Tile column and row boundaries for a picture of the given size in CTBs (6.5.1).
    pub fn tile_bounds(&self, w: u32, h: u32) -> Res<(Vec<u32>, Vec<u32>)> {
        fn bounds(n: u32, total: u32, uniform: bool, sizes: &[u32]) -> Res<Vec<u32>> {
            if n > total {
                return Err(bad("a picture has more tile columns or rows than CTBs"));
            }
            let mut bd = vec![0u32];
            if uniform {
                for i in 0..n {
                    bd.push(((i + 1) * total) / n);
                }
            } else {
                let mut acc = 0u32;
                for &s in sizes {
                    acc += s;
                    if acc >= total {
                        return Err(bad("tile sizes don't fit the picture"));
                    }
                    bd.push(acc);
                }
                bd.push(total);
            }
            Ok(bd)
        }
        Ok((
            bounds(self.num_tile_cols, w, self.uniform_spacing, &self.col_widths)?,
            bounds(self.num_tile_rows, h, self.uniform_spacing, &self.row_heights)?,
        ))
    }
}
