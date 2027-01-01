//! Slice segment headers (H.265 7.3.6, 7.4.7). P and B slices are refused: this decoder reads intra
//! pictures only.

use super::bits::Bits;
use super::params::{st_ref_pic_set, Pps, Sps};
use super::{bad, Res};

pub const SLICE_I: u32 = 2;

#[derive(Clone, Debug, Default)]
pub struct SliceHeader {
    pub first_in_pic: bool,
    pub pps_id: u32,
    pub dependent: bool,
    pub segment_address: u32,
    pub slice_type: u32,
    pub pic_output: bool,
    pub poc_lsb: u32,
    pub sao_luma: bool,
    pub sao_chroma: bool,
    pub qp: i32, // SliceQpY
    pub cb_qp_offset: i32,
    pub cr_qp_offset: i32,
    pub deblocking_disabled: bool,
    pub beta_offset_div2: i32,
    pub tc_offset_div2: i32,
    pub loop_filter_across_slices: bool,
    /// entry_point_offset_minus1 + 1 for each entry point, in bytes of the escaped NAL payload
    pub entry_points: Vec<u32>,
    /// where slice_segment_data() starts, in bytes of the RBSP
    pub data_offset: usize,
    /// SliceAddrRs: the address of the independent segment this one belongs to
    pub slice_addr: u32,
    /// a P or B slice: only the fields up to slice_pic_order_cnt_lsb are read
    pub inter: bool,
}

fn ceil_log2(v: u32) -> u32 {
    if v <= 1 { 0 } else { 32 - (v - 1).leading_zeros() }
}

/// Parses a slice segment header. `prev` is the header of the preceding independent segment of the
/// same picture (a dependent segment copies its fields).
pub fn parse(
    rbsp: &[u8],
    nal_type: u32,
    sps_of: &dyn Fn(u32) -> Option<(Sps, Pps)>,
    prev: Option<&SliceHeader>,
) -> Res<(SliceHeader, Sps, Pps)> {
    let mut b = Bits::new(rbsp);
    let first_in_pic = b.flag()?;
    if (16..=23).contains(&nal_type) {
        b.skip(1)?; // no_output_of_prior_pics_flag
    }
    let pps_id = b.ue_max(63, "slice_pic_parameter_set_id")?;
    let (sps, pps) = sps_of(pps_id).ok_or_else(|| bad("a slice refers to a parameter set that isn't there"))?;
    let pic_ctbs = sps.width_ctbs * sps.height_ctbs;
    let mut dependent = false;
    let mut segment_address = 0;
    if !first_in_pic {
        if pps.dependent_slices {
            dependent = b.flag()?;
        }
        segment_address = b.u(ceil_log2(pic_ctbs))?;
        if segment_address >= pic_ctbs {
            return Err(bad("a slice starts outside its picture"));
        }
    }
    let mut h = if dependent {
        let p = prev.ok_or_else(|| bad("a dependent slice segment has no slice before it"))?;
        let mut h = p.clone();
        h.first_in_pic = false;
        h.dependent = true;
        h.segment_address = segment_address;
        h.entry_points.clear();
        h
    } else {
        let mut h = SliceHeader { first_in_pic, pps_id, segment_address, slice_addr: segment_address, pic_output: true, ..Default::default() };
        b.skip(pps.num_extra_slice_header_bits as usize)?;
        h.slice_type = b.ue_max(2, "slice_type")?;
        if pps.output_flag_present {
            h.pic_output = b.flag()?;
        }
        if h.slice_type != SLICE_I {
            // P and B slices aren't decoded; their picture order count still matters to the caller
            h.inter = true;
            if nal_type != 19 && nal_type != 20 {
                h.poc_lsb = b.u(sps.log2_max_poc_lsb)?;
            }
            return Ok((h, sps, pps));
        }
        if nal_type != 19 && nal_type != 20 {
            h.poc_lsb = b.u(sps.log2_max_poc_lsb)?;
            let sps_flag = b.flag()?;
            if !sps_flag {
                let n = sps.st_rps.len();
                st_ref_pic_set(&mut b, n, n, &sps.st_rps)?;
            } else if sps.st_rps.len() > 1 {
                let idx = b.u(ceil_log2(sps.st_rps.len() as u32))?;
                if idx as usize >= sps.st_rps.len() {
                    return Err(bad("a slice refers to a reference picture set that isn't there"));
                }
            } else if sps.st_rps.is_empty() {
                return Err(bad("a slice uses a reference picture set the SPS doesn't have"));
            }
            if sps.long_term_refs_present {
                let num_lt_sps = if sps.num_long_term_ref_pics_sps > 0 { b.ue_max(sps.num_long_term_ref_pics_sps, "num_long_term_sps")? } else { 0 };
                let num_lt_pics = b.ue_max(32, "num_long_term_pics")?;
                for i in 0..num_lt_sps + num_lt_pics {
                    if i < num_lt_sps {
                        if sps.num_long_term_ref_pics_sps > 1 {
                            b.skip(ceil_log2(sps.num_long_term_ref_pics_sps) as usize)?;
                        }
                    } else {
                        b.skip(sps.log2_max_poc_lsb as usize + 1)?;
                    }
                    if b.flag()? {
                        b.ue()?;
                    }
                }
            }
            if sps.temporal_mvp {
                b.skip(1)?;
            }
        }
        if sps.sao {
            h.sao_luma = b.flag()?;
            if sps.chroma_format_idc != 0 {
                h.sao_chroma = b.flag()?;
            }
        }
        let qp_bd = 6 * (sps.bit_depth_y as i32 - 8);
        h.qp = pps.init_qp + b.se_range(-128, 128, "slice_qp_delta")?;
        if h.qp < -qp_bd || h.qp > 51 {
            return Err(bad("a slice has an impossible QP"));
        }
        if pps.slice_chroma_qp_offsets_present {
            h.cb_qp_offset = b.se_range(-12, 12, "slice_cb_qp_offset")?;
            h.cr_qp_offset = b.se_range(-12, 12, "slice_cr_qp_offset")?;
        }
        let mut override_flag = false;
        if pps.deblocking_override_enabled {
            override_flag = b.flag()?;
        }
        h.deblocking_disabled = pps.deblocking_disabled;
        h.beta_offset_div2 = pps.beta_offset_div2;
        h.tc_offset_div2 = pps.tc_offset_div2;
        if override_flag {
            h.deblocking_disabled = b.flag()?;
            if !h.deblocking_disabled {
                h.beta_offset_div2 = b.se_range(-6, 6, "slice_beta_offset_div2")?;
                h.tc_offset_div2 = b.se_range(-6, 6, "slice_tc_offset_div2")?;
            }
        }
        h.loop_filter_across_slices = pps.loop_filter_across_slices;
        if pps.loop_filter_across_slices && (h.sao_luma || h.sao_chroma || !h.deblocking_disabled) {
            h.loop_filter_across_slices = b.flag()?;
        }
        h
    };
    if pps.tiles || pps.entropy_sync {
        let n = b.ue_max(pic_ctbs, "num_entry_point_offsets")?;
        if n > 0 {
            let len = b.ue_max(31, "offset_len_minus1")? + 1;
            for _ in 0..n {
                h.entry_points.push(b.u(len)? + 1);
            }
        }
    }
    if pps.slice_header_extension_present {
        let len = b.ue_max(256, "slice_segment_header_extension_length")?;
        b.skip(8 * len as usize)?;
    }
    // byte_alignment(): a one bit, then zeros
    if b.u(1)? != 1 {
        return Err(bad("a slice header is damaged (no alignment bit)"));
    }
    while !b.byte_aligned() {
        b.skip(1)?;
    }
    h.data_offset = b.byte_pos();
    Ok((h, sps, pps))
}
