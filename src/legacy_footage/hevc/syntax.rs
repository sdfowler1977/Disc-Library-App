//! ITU-T H.265 parameter set, short-term RPS, scaling list, and slice header parsing.

#![allow(dead_code)]

use super::tables::{
    DEFAULT_SCALING_LIST_INTER, DEFAULT_SCALING_LIST_INTRA, DIAG_SCAN_4X4_X, DIAG_SCAN_4X4_Y,
    DIAG_SCAN_8X8_X, DIAG_SCAN_8X8_Y,
};

pub(super) type R<T> = Result<T, String>;

/// Slice type constants matching ITU-T H.265 Table 7-7.
pub(crate) const SLICE_B: u8 = 0;
pub(crate) const SLICE_P: u8 = 1;
pub(crate) const SLICE_I: u8 = 2;

/// Bit-level reader over emulation-prevention-removed RBSP bytes.
pub(super) struct RbspReader<'a> {
    pub(super) data: &'a [u8],
    pub(super) bit_pos: usize,
}

impl<'a> RbspReader<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    #[inline]
    pub(super) fn bit(&mut self) -> R<bool> {
        let byte_idx = self.bit_pos >> 3;
        let b = *self
            .data
            .get(byte_idx)
            .ok_or_else(|| "HEVC syntax truncated inside bit field".to_owned())?;
        let shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Ok(((b >> shift) & 1) != 0)
    }

    pub(super) fn bits(&mut self, n: usize) -> R<u32> {
        if n == 0 {
            return Ok(0);
        }
        if n > 32 {
            return Err(format!("HEVC bit read width {n} exceeds 32"));
        }
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | u32::from(self.bit()?);
        }
        Ok(v)
    }

    pub(super) fn skip(&mut self, n: usize) -> R<()> {
        let end = self
            .bit_pos
            .checked_add(n)
            .ok_or_else(|| "HEVC bit skip overflow".to_owned())?;
        if end > self.data.len() * 8 {
            return Err("HEVC syntax truncated while skipping bits".to_owned());
        }
        self.bit_pos = end;
        Ok(())
    }

    pub(super) fn ue(&mut self) -> R<u32> {
        let mut zeros = 0usize;
        while !self.bit()? {
            zeros += 1;
            if zeros > 31 {
                return Err("HEVC ue(v) exceeds 32-bit range".to_owned());
            }
        }
        if zeros == 0 {
            return Ok(0);
        }
        let suf = self.bits(zeros)?;
        Ok(((1u32 << zeros) - 1).wrapping_add(suf))
    }

    pub(super) fn se(&mut self) -> R<i32> {
        let code = self.ue()?;
        let mag = ((code + 1) >> 1) as i32;
        Ok(if (code & 1) != 0 { mag } else { -mag })
    }

    /// Consume `byte_alignment()` (leading 1 bit + zero padding to byte boundary)
    /// and return the resulting byte offset into `data`.
    pub(super) fn byte_alignment(&mut self) -> R<usize> {
        if !self.bit()? {
            return Err("HEVC byte_alignment missing leading 1 bit".to_owned());
        }
        while (self.bit_pos & 7) != 0 {
            let _ = self.bit()?;
        }
        Ok(self.bit_pos >> 3)
    }
}

#[derive(Clone)]
pub(crate) struct ScalingListData {
    /// `[size_id 0..4][matrix_id 0..6]`: 16 entries for 4x4, 64 entries for 8x8/16x16/32x32 (raster).
    pub(crate) sl: [[[u8; 64]; 6]; 4],
    /// DC coefficients for 16x16 (`[0]`) and 32x32 (`[1]`).
    pub(crate) sl_dc: [[u8; 6]; 2],
}

impl ScalingListData {
    pub(super) fn flat_16() -> Self {
        Self {
            sl: [[[16u8; 64]; 6]; 4],
            sl_dc: [[16u8; 6]; 2],
        }
    }

    pub(crate) fn default_lists() -> Self {
        let mut s = Self::flat_16();
        for size_id in 1..4 {
            for m in 0..3 {
                s.sl[size_id][m] = DEFAULT_SCALING_LIST_INTRA;
            }
            for m in 3..6 {
                s.sl[size_id][m] = DEFAULT_SCALING_LIST_INTER;
            }
        }
        s
    }

    pub(super) fn parse(r: &mut RbspReader<'_>) -> R<Self> {
        let mut s = Self::default_lists();
        for size_id in 0..4usize {
            let step = if size_id == 3 { 3 } else { 1 };
            let mut matrix_id = 0usize;
            while matrix_id < 6 {
                let pred_mode = r.bit()?;
                if !pred_mode {
                    let delta = r.ue()? as usize;
                    if delta != 0 {
                        let ref_delta = delta * step;
                        if ref_delta > matrix_id {
                            return Err("HEVC scaling list delta exceeds matrix_id".to_owned());
                        }
                        let src = matrix_id - ref_delta;
                        s.sl[size_id][matrix_id] = s.sl[size_id][src];
                        if size_id >= 2 {
                            s.sl_dc[size_id - 2][matrix_id] = s.sl_dc[size_id - 2][src];
                        }
                    }
                } else {
                    let mut next_coef: i32 = 8;
                    let coef_num = (1usize << (4 + (size_id << 1))).min(64);
                    if size_id >= 2 {
                        let dc = (r.se()? + 8).rem_euclid(256);
                        s.sl_dc[size_id - 2][matrix_id] = dc as u8;
                        next_coef = dc;
                    }
                    for i in 0..coef_num {
                        let delta = r.se()?;
                        next_coef = (next_coef + delta).rem_euclid(256);
                        let (x, y) = if size_id == 0 {
                            (
                                usize::from(DIAG_SCAN_4X4_X[i]),
                                usize::from(DIAG_SCAN_4X4_Y[i]),
                            )
                        } else {
                            (
                                usize::from(DIAG_SCAN_8X8_X[i]),
                                usize::from(DIAG_SCAN_8X8_Y[i]),
                            )
                        };
                        let stride = if size_id == 0 { 4 } else { 8 };
                        s.sl[size_id][matrix_id][y * stride + x] = next_coef as u8;
                    }
                }
                matrix_id += step;
            }
        }
        Ok(s)
    }
}

#[derive(Clone, Default)]
pub(crate) struct ShortTermRps {
    pub(crate) delta_poc_s0: Vec<i32>,
    pub(crate) used_s0: Vec<bool>,
    pub(crate) delta_poc_s1: Vec<i32>,
    pub(crate) used_s1: Vec<bool>,
    /// Number of delta POCs in the referenced SPS RPS entry when inter-RPS
    /// prediction was used (`ucNumDeltaPocsOfRefRpsIdx` in DXVA HEVC).
    pub(crate) ref_rps_num_delta_pocs: u8,
}

impl ShortTermRps {
    pub(super) fn parse(
        r: &mut RbspReader<'_>,
        st_rps_idx: usize,
        num_st_rps: usize,
        prev_sets: &[ShortTermRps],
    ) -> R<Self> {
        let inter_pred = if st_rps_idx != 0 { r.bit()? } else { false };
        if inter_pred {
            let delta_idx_minus1 = if st_rps_idx == num_st_rps {
                r.ue()? as usize
            } else {
                0
            };
            if delta_idx_minus1 + 1 > st_rps_idx {
                return Err("HEVC inter-RPS delta_idx out of range".to_owned());
            }
            let ref_idx = st_rps_idx - (delta_idx_minus1 + 1);
            let ref_rps = prev_sets
                .get(ref_idx)
                .ok_or_else(|| "HEVC inter-RPS references missing set".to_owned())?;
            let sign = r.bit()?;
            let abs_delta_minus1 = r.ue()? as i32;
            let delta_rps = if sign {
                -(abs_delta_minus1 + 1)
            } else {
                abs_delta_minus1 + 1
            };
            let ref_n0 = ref_rps.delta_poc_s0.len();
            let ref_n1 = ref_rps.delta_poc_s1.len();
            let ref_total = ref_n0 + ref_n1;

            let mut used = Vec::with_capacity(ref_total + 1);
            let mut use_delta = Vec::with_capacity(ref_total + 1);
            for _ in 0..=ref_total {
                let u = r.bit()?;
                let ud = if !u { r.bit()? } else { true };
                used.push(u);
                use_delta.push(ud);
            }

            let mut s0_dp = Vec::new();
            let mut s0_u = Vec::new();
            // Negative delta POCs in descending order (closest to 0 first)
            for j in (0..ref_n1).rev() {
                let idx = ref_n0 + j;
                let dp = ref_rps.delta_poc_s1[j] + delta_rps;
                if dp < 0 && use_delta[idx] {
                    s0_dp.push(dp);
                    s0_u.push(used[idx]);
                }
            }
            if delta_rps < 0 && use_delta[ref_total] {
                s0_dp.push(delta_rps);
                s0_u.push(used[ref_total]);
            }
            for j in 0..ref_n0 {
                let dp = ref_rps.delta_poc_s0[j] + delta_rps;
                if dp < 0 && use_delta[j] {
                    s0_dp.push(dp);
                    s0_u.push(used[j]);
                }
            }

            let mut s1_dp = Vec::new();
            let mut s1_u = Vec::new();
            // Positive delta POCs in ascending order (closest to 0 first)
            for j in (0..ref_n0).rev() {
                let dp = ref_rps.delta_poc_s0[j] + delta_rps;
                if dp > 0 && use_delta[j] {
                    s1_dp.push(dp);
                    s1_u.push(used[j]);
                }
            }
            if delta_rps > 0 && use_delta[ref_total] {
                s1_dp.push(delta_rps);
                s1_u.push(used[ref_total]);
            }
            for j in 0..ref_n1 {
                let idx = ref_n0 + j;
                let dp = ref_rps.delta_poc_s1[j] + delta_rps;
                if dp > 0 && use_delta[idx] {
                    s1_dp.push(dp);
                    s1_u.push(used[idx]);
                }
            }

            Ok(Self {
                delta_poc_s0: s0_dp,
                used_s0: s0_u,
                delta_poc_s1: s1_dp,
                used_s1: s1_u,
                ref_rps_num_delta_pocs: ref_total.min(255) as u8,
            })
        } else {
            let num_neg = r.ue()? as usize;
            let num_pos = r.ue()? as usize;
            if num_neg > 16 || num_pos > 16 {
                return Err("HEVC short-term RPS picture count exceeds 16".to_owned());
            }
            let mut s0_dp = Vec::with_capacity(num_neg);
            let mut s0_u = Vec::with_capacity(num_neg);
            let mut acc = 0i32;
            for _ in 0..num_neg {
                let d = r.ue()? as i32 + 1;
                acc -= d;
                s0_dp.push(acc);
                s0_u.push(r.bit()?);
            }
            let mut s1_dp = Vec::with_capacity(num_pos);
            let mut s1_u = Vec::with_capacity(num_pos);
            let mut acc_p = 0i32;
            for _ in 0..num_pos {
                let d = r.ue()? as i32 + 1;
                acc_p += d;
                s1_dp.push(acc_p);
                s1_u.push(r.bit()?);
            }
            Ok(Self {
                delta_poc_s0: s0_dp,
                used_s0: s0_u,
                delta_poc_s1: s1_dp,
                used_s1: s1_u,
                ref_rps_num_delta_pocs: 0,
            })
        }
    }
}

#[derive(Clone)]
pub(crate) struct HevcSps {
    pub(crate) sps_id: u32,
    pub(crate) chroma_format_idc: u8,
    pub(crate) bit_depth_luma_minus8: u8,
    pub(crate) bit_depth_chroma_minus8: u8,
    pub(crate) sps_max_dec_pic_buffering_minus1: u8,
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) bit_depth: u8,
    pub(crate) color: (Option<u16>, Option<u16>, Option<u16>, Option<bool>),
    pub(crate) crop_left: usize,
    pub(crate) crop_right: usize,
    pub(crate) crop_top: usize,
    pub(crate) crop_bottom: usize,
    pub(crate) log2_max_poc_lsb: u8,
    pub(crate) max_num_reorder_pics: usize,
    pub(crate) log2_min_cb_size: u8,
    pub(crate) log2_ctb_size: u8,
    pub(crate) log2_min_tb_size: u8,
    pub(crate) log2_max_tb_size: u8,
    pub(crate) max_tb_depth_inter: u8,
    pub(crate) max_tb_depth_intra: u8,
    pub(crate) scaling_list_enabled: bool,
    pub(crate) scaling_list: ScalingListData,
    pub(crate) amp_enabled: bool,
    pub(crate) sao_enabled: bool,
    pub(crate) pcm_enabled: bool,
    pub(crate) pcm_bit_depth_luma: u8,
    pub(crate) pcm_bit_depth_chroma: u8,
    pub(crate) log2_min_pcm_cb_size: u8,
    pub(crate) log2_max_pcm_cb_size: u8,
    pub(crate) pcm_loop_filter_disabled: bool,
    pub(crate) st_rps: Vec<ShortTermRps>,
    pub(crate) lt_ref_pics_present: bool,
    pub(crate) lt_ref_pic_poc_lsb_sps: Vec<u32>,
    pub(crate) used_by_curr_pic_lt_sps: Vec<bool>,
    pub(crate) temporal_mvp_enabled: bool,
    pub(crate) strong_intra_smoothing_enabled: bool,
    pub(crate) frame_rate: Option<(u32, u32)>,
    pub(crate) ctb_width: usize,
    pub(crate) ctb_height: usize,
    pub(crate) min_cb_width: usize,
    pub(crate) min_cb_height: usize,
}

#[derive(Clone)]
pub(crate) struct HevcPps {
    pub(crate) pps_id: u32,
    pub(crate) sps_id: u32,
    pub(crate) dependent_slices_enabled: bool,
    pub(crate) output_flag_present: bool,
    pub(crate) num_extra_slice_header_bits: u8,
    pub(crate) sign_data_hiding_enabled: bool,
    pub(crate) cabac_init_present: bool,
    pub(crate) num_ref_idx_l0_default_active: usize,
    pub(crate) num_ref_idx_l1_default_active: usize,
    pub(crate) init_qp_minus26: i32,
    pub(crate) constrained_intra_pred: bool,
    pub(crate) transform_skip_enabled: bool,
    pub(crate) cu_qp_delta_enabled: bool,
    pub(crate) diff_cu_qp_delta_depth: u8,
    pub(crate) cb_qp_offset: i32,
    pub(crate) cr_qp_offset: i32,
    pub(crate) slice_chroma_qp_offsets_present: bool,
    pub(crate) weighted_pred: bool,
    pub(crate) weighted_bipred: bool,
    pub(crate) transquant_bypass_enabled: bool,
    pub(crate) tiles_enabled: bool,
    pub(crate) entropy_coding_sync_enabled: bool,
    pub(crate) uniform_spacing_flag: bool,
    pub(crate) tile_col_widths: Vec<u16>,
    pub(crate) tile_row_heights: Vec<u16>,
    pub(crate) tile_col_bd: Vec<usize>,
    pub(crate) tile_row_bd: Vec<usize>,
    pub(crate) loop_filter_across_tiles_enabled: bool,
    pub(crate) loop_filter_across_slices_enabled: bool,
    pub(crate) deblocking_override_enabled: bool,
    pub(crate) deblocking_disabled: bool,
    pub(crate) beta_offset_div2: i32,
    pub(crate) tc_offset_div2: i32,
    pub(crate) scaling_list_present: bool,
    pub(crate) scaling_list: ScalingListData,
    pub(crate) lists_modification_present: bool,
    pub(crate) log2_parallel_merge_level: u8,
    pub(crate) slice_header_extension_present: bool,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct WeightParam {
    pub(super) weighted: bool,
    pub(super) weight: i32,
    pub(super) offset: i32,
}

#[derive(Clone, Default)]
pub(crate) struct PredWeightTable {
    pub(super) luma_log2_denom: u8,
    pub(super) chroma_log2_denom: u8,
    pub(super) luma: [[WeightParam; 16]; 2],
    pub(super) chroma: [[[WeightParam; 2]; 16]; 2],
}

#[derive(Clone)]
pub(crate) struct SliceHeader {
    pub(crate) nal_unit_type: u8,
    pub(crate) temporal_id: u8,
    pub(crate) first_slice_in_pic: bool,
    pub(crate) dependent_slice: bool,
    pub(crate) pps_id: u32,
    pub(crate) slice_segment_addr: usize,
    pub(crate) slice_addr: usize,
    pub(crate) slice_type: u8,
    pub(crate) pic_output_flag: bool,
    pub(crate) poc_lsb: u32,
    pub(crate) st_rps: ShortTermRps,
    pub(crate) st_rps_bits_in_slice: u16,
    pub(crate) lt_pocs: Vec<(u32, bool, Option<u32>)>, // (lsb, used_by_curr, delta_msb_cycle)
    pub(crate) temporal_mvp_enabled: bool,
    pub(crate) sao_luma_flag: bool,
    pub(crate) sao_chroma_flag: bool,
    pub(crate) num_ref_idx_l0_active: usize,
    pub(crate) num_ref_idx_l1_active: usize,
    pub(crate) list_mod_l0: Option<Vec<usize>>,
    pub(crate) list_mod_l1: Option<Vec<usize>>,
    pub(crate) mvd_l1_zero_flag: bool,
    pub(crate) cabac_init_flag: bool,
    pub(crate) collocated_from_l0: bool,
    pub(crate) collocated_ref_idx: usize,
    pub(crate) pred_weight: PredWeightTable,
    pub(crate) max_num_merge_cand: usize,
    pub(crate) slice_qp_y: i32,
    pub(crate) slice_cb_qp_offset: i32,
    pub(crate) slice_cr_qp_offset: i32,
    pub(crate) deblocking_disabled: bool,
    pub(crate) beta_offset_div2: i32,
    pub(crate) tc_offset_div2: i32,
    pub(crate) loop_filter_across_slices: bool,
    pub(crate) entry_point_offsets: Vec<usize>,
    pub(crate) payload_byte_offset: usize,
}

fn skip_ptl(r: &mut RbspReader<'_>, max_sub_layers_minus1: u8) -> R<u8> {
    let _profile_space = r.bits(2)?;
    let _tier_flag = r.bit()?;
    let profile_idc = r.bits(5)? as u8;
    r.skip(32 + 48 + 8)?;
    let n = usize::from(max_sub_layers_minus1);
    let mut prof_present = [false; 8];
    let mut lvl_present = [false; 8];
    for i in 0..n {
        prof_present[i] = r.bit()?;
        lvl_present[i] = r.bit()?;
    }
    if n > 0 {
        for _ in n..8 {
            r.skip(2)?;
        }
    }
    for i in 0..n {
        if prof_present[i] {
            r.skip(2 + 1 + 5 + 32 + 48)?;
        }
        if lvl_present[i] {
            r.skip(8)?;
        }
    }
    Ok(profile_idc)
}

fn reduce_ratio(num: u64, den: u64) -> Option<(u32, u32)> {
    if num == 0 || den == 0 {
        return None;
    }
    let mut a = num;
    let mut b = den;
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    Some((u32::try_from(num / a).ok()?, u32::try_from(den / a).ok()?))
}

fn parse_vui_frame_rate(
    r: &mut RbspReader<'_>,
) -> R<(
    Option<(u32, u32)>,
    (Option<u16>, Option<u16>, Option<u16>, Option<bool>),
)> {
    if r.bit()? {
        let aspect_idc = r.bits(8)?;
        if aspect_idc == 255 {
            r.skip(32)?;
        }
    }
    if r.bit()? {
        r.skip(1)?;
    }
    let mut color = (None, None, None, None);
    if r.bit()? {
        r.skip(3)?;
        color.3 = Some(r.bit()?);
        if r.bit()? {
            color.0 = Some(r.bits(8)? as u16);
            color.1 = Some(r.bits(8)? as u16);
            color.2 = Some(r.bits(8)? as u16);
        }
    }
    if r.bit()? {
        let _ = r.ue()?;
        let _ = r.ue()?;
    }
    r.skip(3)?; // neutral_chroma, field_seq, frame_field_info
    if r.bit()? {
        for _ in 0..4 {
            let _ = r.ue()?;
        }
    }
    let timing_present = r.bit()?;
    if timing_present {
        let num_units = u64::from(r.bits(32)?);
        let time_scale = u64::from(r.bits(32)?);
        let poc_prop = r.bit()?;
        let ticks_per_pic = if poc_prop { u64::from(r.ue()?) + 1 } else { 1 };
        let units = num_units.saturating_mul(ticks_per_pic);
        return Ok((reduce_ratio(time_scale, units), color));
    }
    Ok((None, color))
}

pub(super) fn parse_sps(rbsp: &[u8]) -> R<HevcSps> {
    parse_sps_with_max_depth(rbsp, 12)
}

/// Parse an HEVC SPS supporting 8-bit Main, 10-bit Main 10, and 12-bit 4:2:0 profiles.
pub(crate) fn parse_sps_any_depth(rbsp: &[u8]) -> R<HevcSps> {
    parse_sps_with_max_depth(rbsp, 12)
}

fn parse_sps_with_max_depth(rbsp: &[u8], max_bit_depth: u8) -> R<HevcSps> {
    let mut r = RbspReader::new(rbsp);
    let _vps_id = r.bits(4)?;
    let max_sub_layers_minus1 = r.bits(3)? as u8;
    let _temporal_id_nesting = r.bit()?;
    let _profile_idc = skip_ptl(&mut r, max_sub_layers_minus1)?;
    let sps_id = r.ue()?;
    if sps_id > 15 {
        return Err(format!("HEVC SPS id {sps_id} out of range"));
    }
    let chroma_format_idc = r.ue()?;
    if chroma_format_idc != 1 {
        return Err(format!(
            "HEVC decoder supports 4:2:0 (chroma_format_idc=1), got {chroma_format_idc}"
        ));
    }
    let width = r.ue()? as usize;
    let height = r.ue()? as usize;
    if width == 0 || height == 0 || width.checked_mul(height).is_none() {
        return Err(format!(
            "HEVC SPS dimensions {width}x{height} out of bounds"
        ));
    }
    let (crop_left, crop_right, crop_top, crop_bottom) = if r.bit()? {
        let l = (r.ue()? as usize) * 2;
        let ri = (r.ue()? as usize) * 2;
        let t = (r.ue()? as usize) * 2;
        let b = (r.ue()? as usize) * 2;
        if l + ri >= width || t + b >= height {
            return Err("HEVC SPS conformance crop window exceeds picture size".to_owned());
        }
        (l, ri, t, b)
    } else {
        (0, 0, 0, 0)
    };
    let bit_depth_luma_minus8 = r.ue()?;
    let bit_depth_chroma_minus8 = r.ue()?;
    let luma_bits = bit_depth_luma_minus8 + 8;
    let chroma_bits = bit_depth_chroma_minus8 + 8;
    if bit_depth_luma_minus8 > 4
        || bit_depth_chroma_minus8 != bit_depth_luma_minus8
        || luma_bits > u32::from(max_bit_depth)
    {
        return Err(format!(
            "HEVC decoder (max {max_bit_depth}-bit) does not support bit depth {luma_bits}/{chroma_bits}"
        ));
    }
    let log2_max_poc_lsb = (r.ue()? + 4) as u8;
    if !(4..=16).contains(&log2_max_poc_lsb) {
        return Err("HEVC log2_max_pic_order_cnt_lsb out of range".to_owned());
    }
    let sub_layer_ordering = r.bit()?;
    let start_layer = if sub_layer_ordering {
        0
    } else {
        usize::from(max_sub_layers_minus1)
    };
    let mut sps_max_dec_pic_buffering_minus1 = 0u8;
    let mut max_num_reorder_pics = 0usize;
    for _ in start_layer..=usize::from(max_sub_layers_minus1) {
        sps_max_dec_pic_buffering_minus1 = r.ue()?.min(15) as u8;
        max_num_reorder_pics = r.ue()? as usize;
        let _max_latency = r.ue()?;
    }
    let log2_min_cb_size = (r.ue()? + 3) as u8;
    let log2_diff_cb = r.ue()? as u8;
    let log2_ctb_size = log2_min_cb_size + log2_diff_cb;
    if !(3..=6).contains(&log2_min_cb_size) || !(3..=6).contains(&log2_ctb_size) {
        return Err("HEVC coding block size out of spec range".to_owned());
    }
    let log2_min_tb_size = (r.ue()? + 2) as u8;
    let log2_diff_tb = r.ue()? as u8;
    let log2_max_tb_size = log2_min_tb_size + log2_diff_tb;
    if !(2..=5).contains(&log2_min_tb_size) || !(2..=5).contains(&log2_max_tb_size) {
        return Err("HEVC transform block size out of spec range".to_owned());
    }
    let max_tb_depth_inter = r.ue()? as u8;
    let max_tb_depth_intra = r.ue()? as u8;
    let scaling_list_enabled = r.bit()?;
    let scaling_list = if scaling_list_enabled {
        if r.bit()? {
            ScalingListData::parse(&mut r)?
        } else {
            ScalingListData::default_lists()
        }
    } else {
        ScalingListData::flat_16()
    };
    let amp_enabled = r.bit()?;
    let sao_enabled = r.bit()?;
    let pcm_enabled = r.bit()?;
    let (
        pcm_bit_depth_luma,
        pcm_bit_depth_chroma,
        log2_min_pcm_cb_size,
        log2_max_pcm_cb_size,
        pcm_loop_filter_disabled,
    ) = if pcm_enabled {
        let bd_y = r.bits(4)? as u8 + 1;
        let bd_c = r.bits(4)? as u8 + 1;
        if bd_y > (8 + bit_depth_luma_minus8) as u8 || bd_c > (8 + bit_depth_chroma_minus8) as u8 {
            return Err("HEVC PCM bit depth exceeds sequence bit depth".into());
        }
        let min_p = r.ue()? as u8 + 3;
        let diff_p = r.ue()? as u8;
        let lf_dis = r.bit()?;
        (bd_y, bd_c, min_p, min_p + diff_p, lf_dis)
    } else {
        (8, 8, 3, 3, false)
    };
    let num_st_rps = r.ue()? as usize;
    if num_st_rps > 64 {
        return Err("HEVC num_short_term_ref_pic_sets exceeds 64".to_owned());
    }
    let mut st_rps = Vec::with_capacity(num_st_rps);
    for i in 0..num_st_rps {
        let set = ShortTermRps::parse(&mut r, i, num_st_rps, &st_rps)?;
        st_rps.push(set);
    }
    let lt_ref_pics_present = r.bit()?;
    let mut lt_ref_pic_poc_lsb_sps = Vec::new();
    let mut used_by_curr_pic_lt_sps = Vec::new();
    if lt_ref_pics_present {
        let num_lt = r.ue()? as usize;
        for _ in 0..num_lt {
            lt_ref_pic_poc_lsb_sps.push(r.bits(usize::from(log2_max_poc_lsb))?);
            used_by_curr_pic_lt_sps.push(r.bit()?);
        }
    }
    let temporal_mvp_enabled = r.bit()?;
    let strong_intra_smoothing_enabled = r.bit()?;
    let (frame_rate, color) = if r.bit()? {
        parse_vui_frame_rate(&mut r)?
    } else {
        (None, (None, None, None, None))
    };

    let ctb_size = 1usize << log2_ctb_size;
    let min_cb_size = 1usize << log2_min_cb_size;
    if width % min_cb_size != 0 || height % min_cb_size != 0 {
        return Err("HEVC picture dimensions must be multiples of MinCbSizeY".to_owned());
    }

    Ok(HevcSps {
        sps_id,
        chroma_format_idc: chroma_format_idc as u8,
        bit_depth_luma_minus8: bit_depth_luma_minus8 as u8,
        bit_depth_chroma_minus8: bit_depth_chroma_minus8 as u8,
        sps_max_dec_pic_buffering_minus1,
        width,
        height,
        bit_depth: (8 + bit_depth_luma_minus8) as u8,
        color,
        crop_left,
        crop_right,
        crop_top,
        crop_bottom,
        log2_max_poc_lsb,
        max_num_reorder_pics,
        log2_min_cb_size,
        log2_ctb_size,
        log2_min_tb_size,
        log2_max_tb_size,
        max_tb_depth_inter,
        max_tb_depth_intra,
        scaling_list_enabled,
        scaling_list,
        amp_enabled,
        sao_enabled,
        pcm_enabled,
        pcm_bit_depth_luma,
        pcm_bit_depth_chroma,
        log2_min_pcm_cb_size,
        log2_max_pcm_cb_size,
        pcm_loop_filter_disabled,
        st_rps,
        lt_ref_pics_present,
        lt_ref_pic_poc_lsb_sps,
        used_by_curr_pic_lt_sps,
        temporal_mvp_enabled,
        strong_intra_smoothing_enabled,
        frame_rate,
        ctb_width: width.div_ceil(ctb_size),
        ctb_height: height.div_ceil(ctb_size),
        min_cb_width: width / min_cb_size,
        min_cb_height: height / min_cb_size,
    })
}

pub(crate) fn parse_pps(rbsp: &[u8], sps_map: &[Option<HevcSps>]) -> R<HevcPps> {
    let mut r = RbspReader::new(rbsp);
    let pps_id = r.ue()?;
    let sps_id = r.ue()?;
    if pps_id > 63 || sps_id > 15 {
        return Err("HEVC PPS/SPS id out of range".to_owned());
    }
    let sps = sps_map
        .get(sps_id as usize)
        .and_then(|s| s.as_ref())
        .ok_or_else(|| format!("HEVC PPS {pps_id} references unknown SPS {sps_id}"))?;
    let dependent_slices_enabled = r.bit()?;
    let output_flag_present = r.bit()?;
    let num_extra_slice_header_bits = r.bits(3)? as u8;
    let sign_data_hiding_enabled = r.bit()?;
    let cabac_init_present = r.bit()?;
    let num_ref_idx_l0_default_active = (r.ue()? as usize + 1).min(15);
    let num_ref_idx_l1_default_active = (r.ue()? as usize + 1).min(15);
    let init_qp_minus26 = r.se()?;
    let constrained_intra_pred = r.bit()?;
    let transform_skip_enabled = r.bit()?;
    let cu_qp_delta_enabled = r.bit()?;
    let diff_cu_qp_delta_depth = if cu_qp_delta_enabled {
        r.ue()? as u8
    } else {
        0
    };
    let cb_qp_offset = r.se()?;
    let cr_qp_offset = r.se()?;
    let slice_chroma_qp_offsets_present = r.bit()?;
    let weighted_pred = r.bit()?;
    let weighted_bipred = r.bit()?;
    let transquant_bypass_enabled = r.bit()?;
    let tiles_enabled = r.bit()?;
    let entropy_coding_sync_enabled = r.bit()?;

    let (
        uniform_spacing_flag,
        tile_col_widths,
        tile_row_heights,
        tile_col_bd,
        tile_row_bd,
        loop_filter_across_tiles_enabled,
    ) = if tiles_enabled {
        let num_cols = r.ue()? as usize + 1;
        let num_rows = r.ue()? as usize + 1;
        let uniform = r.bit()?;
        let mut col_w = vec![0usize; num_cols];
        let mut row_h = vec![0usize; num_rows];
        if uniform {
            for i in 0..num_cols {
                col_w[i] = ((i + 1) * sps.ctb_width) / num_cols - (i * sps.ctb_width) / num_cols;
            }
            for i in 0..num_rows {
                row_h[i] = ((i + 1) * sps.ctb_height) / num_rows - (i * sps.ctb_height) / num_rows;
            }
        } else {
            let mut sum = 0usize;
            for item in col_w.iter_mut().take(num_cols - 1) {
                let w = r.ue()? as usize + 1;
                *item = w;
                sum += w;
            }
            col_w[num_cols - 1] = sps.ctb_width.saturating_sub(sum);
            let mut sum_r = 0usize;
            for item in row_h.iter_mut().take(num_rows - 1) {
                let h = r.ue()? as usize + 1;
                *item = h;
                sum_r += h;
            }
            row_h[num_rows - 1] = sps.ctb_height.saturating_sub(sum_r);
        }
        let col_w_u16: Vec<u16> = col_w
            .iter()
            .map(|&w| w.min(u16::MAX as usize) as u16)
            .collect();
        let row_h_u16: Vec<u16> = row_h
            .iter()
            .map(|&h| h.min(u16::MAX as usize) as u16)
            .collect();
        let mut cbd = Vec::with_capacity(num_cols + 1);
        cbd.push(0);
        for w in col_w {
            cbd.push(cbd.last().copied().unwrap_or(0) + w);
        }
        let mut rbd = Vec::with_capacity(num_rows + 1);
        rbd.push(0);
        for h in row_h {
            rbd.push(rbd.last().copied().unwrap_or(0) + h);
        }
        let lf_tiles = r.bit()?;
        (uniform, col_w_u16, row_h_u16, cbd, rbd, lf_tiles)
    } else {
        (
            true,
            vec![sps.ctb_width.min(u16::MAX as usize) as u16],
            vec![sps.ctb_height.min(u16::MAX as usize) as u16],
            vec![0, sps.ctb_width],
            vec![0, sps.ctb_height],
            true,
        )
    };

    let loop_filter_across_slices_enabled = r.bit()?;
    let (deblocking_override_enabled, deblocking_disabled, beta_offset_div2, tc_offset_div2) =
        if r.bit()? {
            let ovr = r.bit()?;
            let dis = r.bit()?;
            if !dis {
                (ovr, dis, r.se()?, r.se()?)
            } else {
                (ovr, dis, 0, 0)
            }
        } else {
            (false, false, 0, 0)
        };
    let scaling_list_present = r.bit()?;
    let scaling_list = if scaling_list_present {
        ScalingListData::parse(&mut r)?
    } else {
        sps.scaling_list.clone()
    };
    let lists_modification_present = r.bit()?;
    let log2_parallel_merge_level = r.ue()? as u8 + 2;
    let slice_header_extension_present = r.bit()?;

    Ok(HevcPps {
        pps_id,
        sps_id,
        dependent_slices_enabled,
        output_flag_present,
        num_extra_slice_header_bits,
        sign_data_hiding_enabled,
        cabac_init_present,
        num_ref_idx_l0_default_active,
        num_ref_idx_l1_default_active,
        init_qp_minus26,
        constrained_intra_pred,
        transform_skip_enabled,
        cu_qp_delta_enabled,
        diff_cu_qp_delta_depth,
        cb_qp_offset,
        cr_qp_offset,
        slice_chroma_qp_offsets_present,
        weighted_pred,
        weighted_bipred,
        transquant_bypass_enabled,
        tiles_enabled,
        entropy_coding_sync_enabled,
        uniform_spacing_flag,
        tile_col_widths,
        tile_row_heights,
        tile_col_bd,
        tile_row_bd,
        loop_filter_across_tiles_enabled,
        loop_filter_across_slices_enabled,
        deblocking_override_enabled,
        deblocking_disabled,
        beta_offset_div2,
        tc_offset_div2,
        scaling_list_present,
        scaling_list,
        lists_modification_present,
        log2_parallel_merge_level,
        slice_header_extension_present,
    })
}

fn ceil_log2(v: usize) -> usize {
    if v <= 1 {
        0
    } else {
        (usize::BITS - (v - 1).leading_zeros()) as usize
    }
}

fn parse_pred_weight_table(
    r: &mut RbspReader<'_>,
    slice_type: u8,
    num_l0: usize,
    num_l1: usize,
) -> R<PredWeightTable> {
    let luma_denom = r.ue()? as u8;
    let delta_chroma_denom = r.se()?;
    let chroma_denom = (i32::from(luma_denom) + delta_chroma_denom).clamp(0, 7) as u8;
    let mut t = PredWeightTable {
        luma_log2_denom: luma_denom,
        chroma_log2_denom: chroma_denom,
        ..PredWeightTable::default()
    };
    let num_lists = if slice_type == SLICE_B { 2 } else { 1 };
    let counts = [num_l0, num_l1];
    for list in 0..num_lists {
        let n = counts[list].min(16);
        let mut luma_flags = [false; 16];
        let mut chroma_flags = [false; 16];
        for flag in luma_flags.iter_mut().take(n) {
            *flag = r.bit()?;
        }
        for flag in chroma_flags.iter_mut().take(n) {
            *flag = r.bit()?;
        }
        for i in 0..n {
            if luma_flags[i] {
                let dw = r.se()?;
                let off = r.se()?;
                t.luma[list][i] = WeightParam {
                    weighted: true,
                    weight: (1 << luma_denom) + dw,
                    offset: off,
                };
            } else {
                t.luma[list][i] = WeightParam {
                    weighted: false,
                    weight: 1 << luma_denom,
                    offset: 0,
                };
            }
            if chroma_flags[i] {
                for c in 0..2 {
                    let dw = r.se()?;
                    let doff = r.se()?;
                    let w = (1 << chroma_denom) + dw;
                    let off = (128 + doff - ((128 * w) >> chroma_denom)).clamp(-128, 127);
                    t.chroma[list][i][c] = WeightParam {
                        weighted: true,
                        weight: w,
                        offset: off,
                    };
                }
            } else {
                for c in 0..2 {
                    t.chroma[list][i][c] = WeightParam {
                        weighted: false,
                        weight: 1 << chroma_denom,
                        offset: 0,
                    };
                }
            }
        }
    }
    Ok(t)
}

pub(crate) fn parse_slice_header(
    rbsp: &[u8],
    nal_unit_type: u8,
    temporal_id: u8,
    sps_map: &[Option<HevcSps>],
    pps_map: &[Option<HevcPps>],
    prev_indep: Option<&SliceHeader>,
) -> R<SliceHeader> {
    let mut r = RbspReader::new(rbsp);
    let first_slice_in_pic = r.bit()?;
    let is_irap = (16..=23).contains(&nal_unit_type);
    if is_irap {
        let _no_output_of_prior = r.bit()?;
    }
    let pps_id = r.ue()?;
    let pps = pps_map
        .get(pps_id as usize)
        .and_then(|p| p.as_ref())
        .ok_or_else(|| format!("HEVC slice references unknown PPS {pps_id}"))?;
    let sps = sps_map
        .get(pps.sps_id as usize)
        .and_then(|s| s.as_ref())
        .ok_or_else(|| format!("HEVC PPS references unknown SPS {}", pps.sps_id))?;

    let mut dependent_slice = false;
    let slice_segment_addr = if !first_slice_in_pic {
        if pps.dependent_slices_enabled {
            dependent_slice = r.bit()?;
        }
        let pic_ctbs = sps.ctb_width * sps.ctb_height;
        r.bits(ceil_log2(pic_ctbs))? as usize
    } else {
        0
    };

    let mut hdr = if dependent_slice {
        let mut prev = prev_indep
            .ok_or_else(|| "HEVC dependent slice has no preceding independent slice".to_owned())?
            .clone();
        prev.nal_unit_type = nal_unit_type;
        prev.temporal_id = temporal_id;
        prev.first_slice_in_pic = first_slice_in_pic;
        prev.dependent_slice = true;
        prev.slice_segment_addr = slice_segment_addr;
        prev.entry_point_offsets.clear();
        prev
    } else {
        if pps.num_extra_slice_header_bits > 0 {
            r.skip(usize::from(pps.num_extra_slice_header_bits))?;
        }
        let slice_type = r.ue()? as u8;
        if slice_type > 2 {
            return Err(format!("Invalid HEVC slice_type {slice_type}"));
        }
        let pic_output_flag = if pps.output_flag_present {
            r.bit()?
        } else {
            true
        };
        let is_idr = nal_unit_type == 19 || nal_unit_type == 20;
        let mut poc_lsb = 0u32;
        let mut st_rps = ShortTermRps::default();
        let mut st_rps_bits_in_slice = 0u16;
        let mut lt_pocs = Vec::new();
        let mut temporal_mvp_enabled = false;
        if !is_idr {
            poc_lsb = r.bits(usize::from(sps.log2_max_poc_lsb))?;
            let st_rps_sps_flag = r.bit()?;
            st_rps = if !st_rps_sps_flag {
                let rps_start = r.bit_pos;
                let parsed =
                    ShortTermRps::parse(&mut r, sps.st_rps.len(), sps.st_rps.len(), &sps.st_rps)?;
                st_rps_bits_in_slice =
                    (r.bit_pos.saturating_sub(rps_start)).min(u16::MAX as usize) as u16;
                parsed
            } else {
                let idx = if sps.st_rps.len() > 1 {
                    r.bits(ceil_log2(sps.st_rps.len()))? as usize
                } else {
                    0
                };
                sps.st_rps
                    .get(idx)
                    .ok_or_else(|| format!("HEVC slice RPS index {idx} out of range"))?
                    .clone()
            };
            if sps.lt_ref_pics_present {
                let num_lt_sps = if !sps.lt_ref_pic_poc_lsb_sps.is_empty() {
                    r.ue()? as usize
                } else {
                    0
                };
                let num_lt_pics = r.ue()? as usize;
                let total_lt = num_lt_sps + num_lt_pics;
                for i in 0..total_lt {
                    let (lsb, used) = if i < num_lt_sps {
                        let idx = if sps.lt_ref_pic_poc_lsb_sps.len() > 1 {
                            r.bits(ceil_log2(sps.lt_ref_pic_poc_lsb_sps.len()))? as usize
                        } else {
                            0
                        };
                        (
                            sps.lt_ref_pic_poc_lsb_sps.get(idx).copied().unwrap_or(0),
                            sps.used_by_curr_pic_lt_sps
                                .get(idx)
                                .copied()
                                .unwrap_or(false),
                        )
                    } else {
                        let lsb = r.bits(usize::from(sps.log2_max_poc_lsb))?;
                        let used = r.bit()?;
                        (lsb, used)
                    };
                    let msb_cycle = if r.bit()? { Some(r.ue()?) } else { None };
                    lt_pocs.push((lsb, used, msb_cycle));
                }
            }
            if sps.temporal_mvp_enabled {
                temporal_mvp_enabled = r.bit()?;
            }
        }
        let (sao_luma_flag, sao_chroma_flag) = if sps.sao_enabled {
            (r.bit()?, r.bit()?)
        } else {
            (false, false)
        };
        let mut num_ref_idx_l0_active = pps.num_ref_idx_l0_default_active;
        let mut num_ref_idx_l1_active = pps.num_ref_idx_l1_default_active;
        let mut list_mod_l0 = None;
        let mut list_mod_l1 = None;
        let mut mvd_l1_zero_flag = false;
        let mut cabac_init_flag = false;
        let mut collocated_from_l0 = true;
        let mut collocated_ref_idx = 0usize;
        let mut pred_weight = PredWeightTable::default();
        let mut max_num_merge_cand = 5usize;

        if slice_type == SLICE_P || slice_type == SLICE_B {
            if r.bit()? {
                num_ref_idx_l0_active = (r.ue()? as usize + 1).min(15);
                if slice_type == SLICE_B {
                    num_ref_idx_l1_active = (r.ue()? as usize + 1).min(15);
                }
            }
            let num_pic_total_curr = st_rps.used_s0.iter().filter(|&&u| u).count()
                + st_rps.used_s1.iter().filter(|&&u| u).count()
                + lt_pocs.iter().filter(|&&(_, u, _)| u).count();
            if pps.lists_modification_present && num_pic_total_curr > 1 {
                let entry_bits = ceil_log2(num_pic_total_curr);
                if r.bit()? {
                    let mut m = Vec::with_capacity(num_ref_idx_l0_active);
                    for _ in 0..num_ref_idx_l0_active {
                        m.push(r.bits(entry_bits)? as usize);
                    }
                    list_mod_l0 = Some(m);
                }
                if slice_type == SLICE_B && r.bit()? {
                    let mut m = Vec::with_capacity(num_ref_idx_l1_active);
                    for _ in 0..num_ref_idx_l1_active {
                        m.push(r.bits(entry_bits)? as usize);
                    }
                    list_mod_l1 = Some(m);
                }
            }
            if slice_type == SLICE_B {
                mvd_l1_zero_flag = r.bit()?;
            }
            if pps.cabac_init_present {
                cabac_init_flag = r.bit()?;
            }
            if temporal_mvp_enabled {
                if slice_type == SLICE_B {
                    collocated_from_l0 = r.bit()?;
                }
                if (collocated_from_l0 && num_ref_idx_l0_active > 1)
                    || (!collocated_from_l0 && num_ref_idx_l1_active > 1)
                {
                    collocated_ref_idx = r.ue()? as usize;
                }
            }
            if (pps.weighted_pred && slice_type == SLICE_P)
                || (pps.weighted_bipred && slice_type == SLICE_B)
            {
                pred_weight = parse_pred_weight_table(
                    &mut r,
                    slice_type,
                    num_ref_idx_l0_active,
                    num_ref_idx_l1_active,
                )?;
            }
            let five_minus = r.ue()? as usize;
            max_num_merge_cand = 5usize.saturating_sub(five_minus).clamp(1, 5);
        }

        let slice_qp_delta = r.se()?;
        let slice_qp_y = 26 + pps.init_qp_minus26 + slice_qp_delta;
        let (slice_cb_qp_offset, slice_cr_qp_offset) = if pps.slice_chroma_qp_offsets_present {
            (r.se()?, r.se()?)
        } else {
            (0, 0)
        };
        let mut deblocking_disabled = pps.deblocking_disabled;
        let mut beta_offset_div2 = pps.beta_offset_div2;
        let mut tc_offset_div2 = pps.tc_offset_div2;
        if pps.deblocking_override_enabled && r.bit()? {
            deblocking_disabled = r.bit()?;
            if !deblocking_disabled {
                beta_offset_div2 = r.se()?;
                tc_offset_div2 = r.se()?;
            }
        }
        let loop_filter_across_slices = if pps.loop_filter_across_slices_enabled
            && (sao_luma_flag || sao_chroma_flag || !deblocking_disabled)
        {
            r.bit()?
        } else {
            pps.loop_filter_across_slices_enabled
        };

        SliceHeader {
            nal_unit_type,
            temporal_id,
            first_slice_in_pic,
            dependent_slice: false,
            pps_id,
            slice_segment_addr,
            slice_addr: slice_segment_addr,
            slice_type,
            pic_output_flag,
            poc_lsb,
            st_rps,
            st_rps_bits_in_slice,
            lt_pocs,
            temporal_mvp_enabled,
            sao_luma_flag,
            sao_chroma_flag,
            num_ref_idx_l0_active,
            num_ref_idx_l1_active,
            list_mod_l0,
            list_mod_l1,
            mvd_l1_zero_flag,
            cabac_init_flag,
            collocated_from_l0,
            collocated_ref_idx,
            pred_weight,
            max_num_merge_cand,
            slice_qp_y,
            slice_cb_qp_offset,
            slice_cr_qp_offset,
            deblocking_disabled,
            beta_offset_div2,
            tc_offset_div2,
            loop_filter_across_slices,
            entry_point_offsets: Vec::new(),
            payload_byte_offset: 0,
        }
    };

    if pps.tiles_enabled || pps.entropy_coding_sync_enabled {
        let num_ep = r.ue()? as usize;
        if num_ep > 0 {
            let offset_len = r.ue()? as usize + 1;
            if offset_len > 32 {
                return Err("HEVC entry_point_offset bit length exceeds 32".to_owned());
            }
            hdr.entry_point_offsets.reserve(num_ep);
            for _ in 0..num_ep {
                hdr.entry_point_offsets
                    .push(r.bits(offset_len)? as usize + 1);
            }
        }
    }
    if pps.slice_header_extension_present {
        let ext_len = r.ue()? as usize;
        r.skip(ext_len * 8)?;
    }
    hdr.payload_byte_offset = r.byte_alignment()?;
    Ok(hdr)
}
