//! Full ITU-T H.264 Baseline, Main, and High Profile decoder for 8-bit 4:2:0
//! progressive and interlaced (MBAFF and PAFF) bitstreams.
//!
//! Pure Rust, zero unsafe, zero external processes. Handles CABAC and CAVLC,
//! I/P/B slices (including B-pyramid, spatial/temporal direct, all sub-MB
//! partitions, I_PCM), explicit and implicit weighted prediction, custom
//! scaling matrices, RPLM, MMCO adaptive reference marking, multi-slice
//! pictures, MBAFF macroblock pairs, and PAFF field pictures.

use super::super::h264_cabac::{init_cabac_contexts, CabacCtx, CabacDecoder, CabacSliceType};
use super::{
    dequantize_chroma_dc_2x2, dequantize_luma_dc_4x4, ebsp_to_rbsp, inv_hadamard_4x4,
    inverse_dct_4x4, inverse_dct_8x8, pos_class, pos_class_8x8, read_cavlc_block, BitReader,
    DecodedYuvFrame, INTER_CODENUM_TO_CBP, INTRA_CODENUM_TO_CBP, LUMA_4X4_ZORDER, QPC_TABLE,
    V8X8, V_TABLE, ZIGZAG_4X4, ZIGZAG_8X8,
};
use std::collections::BTreeMap;

/// ITU-T H.264 Table 8-13: 4x4 field scan order (row-major index `y*4 + x`).
const FIELD_SCAN_4X4: [usize; 16] = [0, 4, 1, 8, 12, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];

/// ITU-T H.264 Table 8-14: 8x8 field scan order (row-major index `y*8 + x`).
const FIELD_SCAN_8X8: [usize; 64] = [
    0, 8, 16, 1, 9, 24, 32, 17,
    2, 40, 48, 56, 25, 33, 10, 18,
    3, 41, 49, 57, 26, 11, 4, 19,
    34, 42, 50, 58, 27, 12, 5, 20,
    35, 43, 51, 59, 28, 13, 6, 21,
    36, 44, 52, 60, 29, 14, 22, 37,
    45, 53, 61, 30, 7, 15, 38, 46,
    54, 62, 23, 31, 39, 47, 55, 63,
];

/// ITU-T H.264 Table 7-3 default 4x4 intra scaling matrix (row-major).
const DEFAULT_4X4_INTRA: [u8; 16] = [
    6, 13, 20, 28,
    13, 20, 28, 32,
    20, 28, 32, 37,
    28, 32, 37, 42,
];

/// ITU-T H.264 Table 7-3 default 4x4 inter scaling matrix (row-major).
const DEFAULT_4X4_INTER: [u8; 16] = [
    10, 14, 20, 24,
    14, 20, 24, 27,
    20, 24, 27, 30,
    24, 27, 30, 34,
];

/// ITU-T H.264 Table 7-4 default 8x8 intra scaling matrix (row-major).
const DEFAULT_8X8_INTRA: [u8; 64] = [
    6, 10, 13, 16, 18, 23, 25, 27,
    10, 11, 16, 18, 23, 25, 27, 29,
    13, 16, 18, 23, 25, 27, 29, 31,
    16, 18, 23, 25, 27, 29, 31, 33,
    18, 23, 25, 27, 29, 31, 33, 36,
    23, 25, 27, 29, 31, 33, 36, 38,
    25, 27, 29, 31, 33, 36, 38, 40,
    27, 29, 31, 33, 36, 38, 40, 42,
];

/// ITU-T H.264 Table 7-4 default 8x8 inter scaling matrix (row-major).
const DEFAULT_8X8_INTER: [u8; 64] = [
    9, 13, 15, 17, 19, 21, 22, 24,
    13, 13, 17, 19, 21, 22, 24, 25,
    15, 17, 19, 21, 22, 24, 25, 27,
    17, 19, 21, 22, 24, 25, 27, 28,
    19, 21, 22, 24, 25, 27, 28, 30,
    21, 22, 24, 25, 27, 28, 30, 32,
    22, 24, 25, 27, 28, 30, 32, 33,
    24, 25, 27, 28, 30, 32, 33, 35,
];

const FLAT_4X4: [u8; 16] = [16; 16];
const FLAT_8X8: [u8; 64] = [16; 64];

#[derive(Clone, Debug)]
struct ScalingLists {
    list4: [[u8; 16]; 6],
    list8: [[u8; 64]; 2],
    custom: bool,
}

impl Default for ScalingLists {
    fn default() -> Self {
        Self {
            list4: [FLAT_4X4; 6],
            list8: [FLAT_8X8; 2],
            custom: false,
        }
    }
}

fn parse_scaling_list_4x4(br: &mut BitReader<'_>) -> Result<Option<[u8; 16]>, String> {
    let mut last_scale = 8i32;
    let mut next_scale = 8i32;
    let mut out = [16u8; 16];
    for j in 0..16 {
        if next_scale != 0 {
            let delta = br.read_se()?;
            next_scale = (last_scale + delta + 256) & 255;
            if j == 0 && next_scale == 0 {
                return Ok(None);
            }
        }
        let val = if next_scale == 0 { last_scale } else { next_scale };
        out[ZIGZAG_4X4[j]] = val as u8;
        last_scale = val;
    }
    Ok(Some(out))
}

fn parse_scaling_list_8x8(br: &mut BitReader<'_>) -> Result<Option<[u8; 64]>, String> {
    let mut last_scale = 8i32;
    let mut next_scale = 8i32;
    let mut out = [16u8; 64];
    for j in 0..64 {
        if next_scale != 0 {
            let delta = br.read_se()?;
            next_scale = (last_scale + delta + 256) & 255;
            if j == 0 && next_scale == 0 {
                return Ok(None);
            }
        }
        let val = if next_scale == 0 { last_scale } else { next_scale };
        out[ZIGZAG_8X8[j]] = val as u8;
        last_scale = val;
    }
    Ok(Some(out))
}

fn more_rbsp_data(rbsp: &[u8], bit_pos: usize) -> bool {
    let total_bits = rbsp.len() * 8;
    if bit_pos >= total_bits {
        return false;
    }
    // Find the last '1' bit in rbsp (the rbsp_stop_one_bit).
    let mut stop_bit = None;
    for byte_idx in (0..rbsp.len()).rev() {
        if rbsp[byte_idx] != 0 {
            let tz = rbsp[byte_idx].trailing_zeros() as usize;
            stop_bit = Some(byte_idx * 8 + (7 - tz));
            break;
        }
    }
    match stop_bit {
        Some(pos) => bit_pos < pos,
        None => false,
    }
}

#[derive(Clone, Debug)]
struct Sps {
    sps_id: u32,
    frame_num_bits: u32,
    poc_type: u32,
    poc_lsb_bits: u32,
    delta_pic_order_always_zero: bool,
    offset_for_non_ref_pic: i32,
    offset_for_top_to_bottom_field: i32,
    offset_for_ref_frame: Vec<i32>,
    max_num_ref_frames: usize,
    mb_w: usize,
    mb_h: usize,
    frame_mbs_only: bool,
    mb_adaptive_frame_field: bool,
    direct_8x8_inference: bool,
    crop_left: usize,
    crop_top: usize,
    width: usize,
    height: usize,
    scaling: ScalingLists,
}

#[derive(Clone, Debug)]
struct Pps {
    pps_id: u32,
    sps_id: u32,
    entropy_coding_mode_flag: bool,
    bottom_field_pic_order_in_frame_present: bool,
    num_ref_l0_default_minus1: u32,
    num_ref_l1_default_minus1: u32,
    weighted_pred_flag: bool,
    weighted_bipred_idc: u32,
    pic_init_qp_minus26: i32,
    chroma_qp_index_offset: i32,
    second_chroma_qp_index_offset: i32,
    deblocking_filter_control_present: bool,
    constrained_intra_pred: bool,
    redundant_pic_cnt_present: bool,
    transform_8x8_mode_flag: bool,
    pic_scaling_present: bool,
    scaling: ScalingLists,
}

fn parse_sps(nal: &[u8]) -> Result<Sps, String> {
    let rbsp = ebsp_to_rbsp(nal);
    let mut br = BitReader::new(&rbsp);
    let profile = br.read_bits(8)?;
    let _constraint = br.read_bits(8)?;
    let _level = br.read_bits(8)?;
    let sps_id = br.read_ue()?;
    let mut chroma_format_idc = 1u32;
    let mut scaling = ScalingLists::default();
    if matches!(
        profile,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
    ) {
        chroma_format_idc = br.read_ue()?;
        if chroma_format_idc == 3 {
            let separate = br.read_bit()?;
            if separate != 0 {
                return Err("separate colour plane AVC streams are not supported".into());
            }
        }
        let bit_depth_luma = br.read_ue()?;
        let bit_depth_chroma = br.read_ue()?;
        if bit_depth_luma != 0 || bit_depth_chroma != 0 {
            return Err("high bit depth AVC streams are not supported".into());
        }
        let _qpprime_y_zero = br.read_bit()?;
        let seq_scale = br.read_bit()?;
        if seq_scale != 0 {
            scaling.custom = true;
            let count = if chroma_format_idc != 3 { 8 } else { 12 };
            for i in 0..count {
                let present = br.read_bit()?;
                if i < 6 {
                    if present != 0 {
                        match parse_scaling_list_4x4(&mut br)? {
                            Some(list) => scaling.list4[i] = list,
                            None => {
                                scaling.list4[i] = if i < 3 {
                                    DEFAULT_4X4_INTRA
                                } else {
                                    DEFAULT_4X4_INTER
                                };
                            }
                        }
                    } else {
                        scaling.list4[i] = match i {
                            0 => DEFAULT_4X4_INTRA,
                            3 => DEFAULT_4X4_INTER,
                            _ => scaling.list4[i - 1],
                        };
                    }
                } else if i < 8 {
                    let idx8 = i - 6;
                    if present != 0 {
                        match parse_scaling_list_8x8(&mut br)? {
                            Some(list) => scaling.list8[idx8] = list,
                            None => {
                                scaling.list8[idx8] = if idx8 == 0 {
                                    DEFAULT_8X8_INTRA
                                } else {
                                    DEFAULT_8X8_INTER
                                };
                            }
                        }
                    } else {
                        scaling.list8[idx8] = if idx8 == 0 {
                            DEFAULT_8X8_INTRA
                        } else {
                            DEFAULT_8X8_INTER
                        };
                    }
                } else if present != 0 {
                    let _ = parse_scaling_list_8x8(&mut br)?;
                }
            }
        }
    }
    if chroma_format_idc != 1 {
        return Err(format!(
            "unsupported AVC chroma format {chroma_format_idc} (expected 4:2:0)"
        ));
    }
    let frame_num_bits = br.read_ue()? + 4;
    let poc_type = br.read_ue()?;
    let mut poc_lsb_bits = 0u32;
    let mut delta_pic_order_always_zero = false;
    let mut offset_for_non_ref_pic = 0i32;
    let mut offset_for_top_to_bottom_field = 0i32;
    let mut offset_for_ref_frame = Vec::new();
    if poc_type == 0 {
        poc_lsb_bits = br.read_ue()? + 4;
    } else if poc_type == 1 {
        delta_pic_order_always_zero = br.read_bit()? != 0;
        offset_for_non_ref_pic = br.read_se()?;
        offset_for_top_to_bottom_field = br.read_se()?;
        let cycle_len = br.read_ue()? as usize;
        if cycle_len > 256 {
            return Err("invalid AVC POC cycle length".into());
        }
        offset_for_ref_frame.reserve(cycle_len);
        for _ in 0..cycle_len {
            offset_for_ref_frame.push(br.read_se()?);
        }
    } else if poc_type > 2 {
        return Err(format!("invalid AVC pic_order_cnt_type {poc_type}"));
    }
    if frame_num_bits > 16 || poc_lsb_bits > 16 {
        return Err("unsupported AVC picture number width".into());
    }
    let max_num_ref_frames = (br.read_ue()? as usize).min(16);
    let _gaps = br.read_bit()?;
    let mb_w = (br.read_ue()? + 1) as usize;
    let pic_height_in_map_units = (br.read_ue()? + 1) as usize;
    let frame_mbs_only = br.read_bit()? != 0;
    let mb_adaptive_frame_field = if !frame_mbs_only {
        br.read_bit()? != 0
    } else {
        false
    };
    let mb_h = if frame_mbs_only {
        pic_height_in_map_units
    } else {
        pic_height_in_map_units
            .checked_mul(2)
            .ok_or("AVC picture height overflow")?
    };
    if mb_w == 0 || mb_h == 0 || mb_w > 1024 || mb_h > 1024 {
        return Err(format!("invalid AVC picture macroblock grid {mb_w}x{mb_h}"));
    }
    let direct_8x8_inference = br.read_bit()? != 0;
    let crop_flag = br.read_bit()?;
    let (crop_l, crop_r, crop_t, crop_b) = if crop_flag != 0 {
        let cl = br.read_ue()? as usize;
        let cr = br.read_ue()? as usize;
        let ct = br.read_ue()? as usize;
        let cb = br.read_ue()? as usize;
        (cl, cr, ct, cb)
    } else {
        (0, 0, 0, 0)
    };
    let crop_unit_x = 2usize;
    let crop_unit_y = if frame_mbs_only { 2usize } else { 4usize };
    let coded_w = mb_w * 16;
    let coded_h = mb_h * 16;
    let crop_left = crop_l.checked_mul(crop_unit_x).ok_or("invalid AVC horizontal crop")?;
    let crop_right = crop_r.checked_mul(crop_unit_x).ok_or("invalid AVC horizontal crop")?;
    let crop_top = crop_t.checked_mul(crop_unit_y).ok_or("invalid AVC vertical crop")?;
    let crop_bottom = crop_b.checked_mul(crop_unit_y).ok_or("invalid AVC vertical crop")?;
    let width = coded_w
        .checked_sub(crop_left.saturating_add(crop_right))
        .filter(|&w| w >= 2)
        .ok_or("invalid AVC frame crop width")?;
    let height = coded_h
        .checked_sub(crop_top.saturating_add(crop_bottom))
        .filter(|&h| h >= 2)
        .ok_or("invalid AVC frame crop height")?;

    Ok(Sps {
        sps_id,
        frame_num_bits,
        poc_type,
        poc_lsb_bits,
        delta_pic_order_always_zero,
        offset_for_non_ref_pic,
        offset_for_top_to_bottom_field,
        offset_for_ref_frame,
        max_num_ref_frames,
        mb_w,
        mb_h,
        frame_mbs_only,
        mb_adaptive_frame_field,
        direct_8x8_inference,
        crop_left,
        crop_top,
        width,
        height,
        scaling,
    })
}

fn parse_pps(nal: &[u8], sps_map: &BTreeMap<u32, Sps>) -> Result<Pps, String> {
    let rbsp = ebsp_to_rbsp(nal);
    let mut br = BitReader::new(&rbsp);
    let pps_id = br.read_ue()?;
    let sps_id = br.read_ue()?;
    let entropy_coding_mode_flag = br.read_bit()? != 0;
    let bottom_field_pic_order_in_frame_present = br.read_bit()? != 0;
    let num_slice_groups_minus1 = br.read_ue()?;
    if num_slice_groups_minus1 != 0 {
        return Err("AVC slice groups (FMO) are not supported".into());
    }
    let num_ref_l0_default_minus1 = br.read_ue()?.min(31);
    let num_ref_l1_default_minus1 = br.read_ue()?.min(31);
    let weighted_pred_flag = br.read_bit()? != 0;
    let weighted_bipred_idc = br.read_bits(2)?;
    let pic_init_qp_minus26 = br.read_se()?;
    let _pic_init_qs_minus26 = br.read_se()?;
    let chroma_qp_index_offset = br.read_se()?;
    let deblocking_filter_control_present = br.read_bit()? != 0;
    let constrained_intra_pred = br.read_bit()? != 0;
    let redundant_pic_cnt_present = br.read_bit()? != 0;

    let mut transform_8x8_mode_flag = false;
    let mut pic_scaling_present = false;
    let mut second_chroma_qp_index_offset = chroma_qp_index_offset;
    let mut scaling = sps_map
        .get(&sps_id)
        .map(|s| s.scaling.clone())
        .unwrap_or_default();

    if more_rbsp_data(&rbsp, br.bit_pos) {
        transform_8x8_mode_flag = br.read_bit()? != 0;
        let pic_scale = br.read_bit()? != 0;
        if pic_scale {
            pic_scaling_present = true;
            scaling.custom = true;
            let sps_has_scale = sps_map.get(&sps_id).is_some_and(|s| s.scaling.custom);
            let count = 6 + if transform_8x8_mode_flag { 2 } else { 0 };
            for i in 0..count {
                let present = br.read_bit()?;
                if i < 6 {
                    if present != 0 {
                        match parse_scaling_list_4x4(&mut br)? {
                            Some(list) => scaling.list4[i] = list,
                            None => {
                                scaling.list4[i] = if i < 3 {
                                    DEFAULT_4X4_INTRA
                                } else {
                                    DEFAULT_4X4_INTER
                                };
                            }
                        }
                    } else if !sps_has_scale {
                        scaling.list4[i] = match i {
                            0 => DEFAULT_4X4_INTRA,
                            3 => DEFAULT_4X4_INTER,
                            _ => scaling.list4[i - 1],
                        };
                    }
                } else {
                    let idx8 = i - 6;
                    if present != 0 {
                        match parse_scaling_list_8x8(&mut br)? {
                            Some(list) => scaling.list8[idx8] = list,
                            None => {
                                scaling.list8[idx8] = if idx8 == 0 {
                                    DEFAULT_8X8_INTRA
                                } else {
                                    DEFAULT_8X8_INTER
                                };
                            }
                        }
                    } else if !sps_has_scale {
                        scaling.list8[idx8] = if idx8 == 0 {
                            DEFAULT_8X8_INTRA
                        } else {
                            DEFAULT_8X8_INTER
                        };
                    }
                }
            }
        }
        if more_rbsp_data(&rbsp, br.bit_pos) {
            second_chroma_qp_index_offset = br.read_se()?;
        }
    }

    Ok(Pps {
        pps_id,
        sps_id,
        entropy_coding_mode_flag,
        bottom_field_pic_order_in_frame_present,
        num_ref_l0_default_minus1,
        num_ref_l1_default_minus1,
        weighted_pred_flag,
        weighted_bipred_idc,
        pic_init_qp_minus26,
        chroma_qp_index_offset,
        second_chroma_qp_index_offset,
        deblocking_filter_control_present,
        constrained_intra_pred,
        redundant_pic_cnt_present,
        transform_8x8_mode_flag,
        pic_scaling_present,
        scaling,
    })
}

/// Dequantize 4x4 block with optional custom scaling matrix (ITU-T H.264 §8.5.12.1).
fn dequantize_4x4_scaled(q: &[i32; 16], qp: u8, scale: &[u8; 16], custom: bool) -> [i32; 16] {
    let qp_c = usize::from(qp.min(51));
    let qper = qp_c / 6;
    let v_row = &V_TABLE[qp_c % 6];
    let mut dq = [0i32; 16];
    if !custom {
        for i in 0..16 {
            dq[i] = (q[i] * v_row[pos_class(i)]) << qper;
        }
    } else if qper >= 4 {
        let shift = qper - 4;
        for i in 0..16 {
            dq[i] = (q[i] * v_row[pos_class(i)] * i32::from(scale[i])) << shift;
        }
    } else {
        let shift = 4 - qper;
        let round = 1 << (shift - 1);
        for i in 0..16 {
            dq[i] = (q[i] * v_row[pos_class(i)] * i32::from(scale[i]) + round) >> shift;
        }
    }
    dq
}

fn dequantize_luma_dc_scaled(dc_q: &[i32; 16], qp: u8, scale0: u8, custom: bool) -> [i32; 16] {
    if !custom {
        return dequantize_luma_dc_4x4(dc_q, qp);
    }
    let qp_c = usize::from(qp.min(51));
    let v = V_TABLE[qp_c % 6][0] * i32::from(scale0);
    let qp_div6 = qp_c / 6;
    let inv = inv_hadamard_4x4(dc_q);
    let mut out = [0i32; 16];
    for i in 0..16 {
        out[i] = if qp_div6 >= 6 {
            (inv[i] * v) << (qp_div6 - 6)
        } else {
            let shift = 6 - qp_div6;
            (inv[i] * v + (1 << (shift - 1))) >> shift
        };
    }
    out
}

fn dequantize_chroma_dc_scaled(cdc_q: &[i32; 4], qpc: u8, scale0: u8, custom: bool) -> [i32; 4] {
    if !custom {
        return dequantize_chroma_dc_2x2(cdc_q, qpc);
    }
    let ih = [
        cdc_q[0] + cdc_q[1] + cdc_q[2] + cdc_q[3],
        cdc_q[0] - cdc_q[1] + cdc_q[2] - cdc_q[3],
        cdc_q[0] + cdc_q[1] - cdc_q[2] - cdc_q[3],
        cdc_q[0] - cdc_q[1] - cdc_q[2] + cdc_q[3],
    ];
    let qp_c = usize::from(qpc.min(51));
    let v = V_TABLE[qp_c % 6][0] * i32::from(scale0);
    let qper = qp_c / 6;
    let mut out = [0i32; 4];
    for i in 0..4 {
        out[i] = if qper >= 5 {
            (ih[i] * v) << (qper - 5)
        } else {
            (ih[i] * v) >> (5 - qper)
        };
    }
    out
}

fn dequantize_8x8_scaled(q: &[i32; 64], qp: u8, scale: &[u8; 64]) -> [i32; 64] {
    let qper = (qp.min(51) / 6) as i32;
    let qrem = (qp.min(51) % 6) as usize;
    let mut out = [0i32; 64];
    for i in 0..64 {
        let pc = pos_class_8x8(i / 8, i % 8);
        let scaled = q[i] * V8X8[qrem][pc] * i32::from(scale[i]);
        out[i] = if qper >= 6 {
            scaled << (qper - 6)
        } else {
            (scaled + (1 << (5 - qper))) >> (6 - qper)
        };
    }
    out
}

/// A strided view onto a luma or chroma plane (frame = step 1, field = step 2).
#[derive(Clone, Copy)]
struct PlaneView<'a> {
    data: &'a [u8],
    width: usize,
    view_h: usize,
    start_row: usize,
    row_step: usize,
}

impl<'a> PlaneView<'a> {
    #[inline]
    fn get_clamped(&self, x: i32, y: i32) -> u8 {
        let cx = x.clamp(0, self.width.saturating_sub(1) as i32) as usize;
        let cy = y.clamp(0, self.view_h.saturating_sub(1) as i32) as usize;
        let row = self.start_row + cy * self.row_step;
        self.data[row * self.width + cx]
    }
}

#[inline]
fn hpel_h_view(v: &PlaneView<'_>, x: i32, y: i32) -> i32 {
    i32::from(v.get_clamped(x - 2, y))
        - 5 * i32::from(v.get_clamped(x - 1, y))
        + 20 * i32::from(v.get_clamped(x, y))
        + 20 * i32::from(v.get_clamped(x + 1, y))
        - 5 * i32::from(v.get_clamped(x + 2, y))
        + i32::from(v.get_clamped(x + 3, y))
}

#[inline]
fn hpel_v_view(v: &PlaneView<'_>, x: i32, y: i32) -> i32 {
    i32::from(v.get_clamped(x, y - 2))
        - 5 * i32::from(v.get_clamped(x, y - 1))
        + 20 * i32::from(v.get_clamped(x, y))
        + 20 * i32::from(v.get_clamped(x, y + 1))
        - 5 * i32::from(v.get_clamped(x, y + 2))
        + i32::from(v.get_clamped(x, y + 3))
}

fn sample_luma_qpel_view(v: &PlaneView<'_>, x: i32, y: i32, qmvx: i32, qmvy: i32) -> u8 {
    let ix = x + (qmvx >> 2);
    let iy = y + (qmvy >> 2);
    let fx = qmvx & 3;
    let fy = qmvy & 3;
    match (fx, fy) {
        (0, 0) => v.get_clamped(ix, iy),
        (2, 0) => ((hpel_h_view(v, ix, iy) + 16) >> 5).clamp(0, 255) as u8,
        (0, 2) => ((hpel_v_view(v, ix, iy) + 16) >> 5).clamp(0, 255) as u8,
        (1, 0) => {
            let g = i32::from(v.get_clamped(ix, iy));
            let b = ((hpel_h_view(v, ix, iy) + 16) >> 5).clamp(0, 255);
            ((g + b + 1) >> 1) as u8
        }
        (3, 0) => {
            let g = i32::from(v.get_clamped(ix + 1, iy));
            let b = ((hpel_h_view(v, ix, iy) + 16) >> 5).clamp(0, 255);
            ((g + b + 1) >> 1) as u8
        }
        (0, 1) => {
            let g = i32::from(v.get_clamped(ix, iy));
            let h1 = ((hpel_v_view(v, ix, iy) + 16) >> 5).clamp(0, 255);
            ((g + h1 + 1) >> 1) as u8
        }
        (0, 3) => {
            let g = i32::from(v.get_clamped(ix, iy + 1));
            let h1 = ((hpel_v_view(v, ix, iy) + 16) >> 5).clamp(0, 255);
            ((g + h1 + 1) >> 1) as u8
        }
        (2, 2) => {
            let j1 = hpel_h_view(v, ix, iy - 2)
                - 5 * hpel_h_view(v, ix, iy - 1)
                + 20 * hpel_h_view(v, ix, iy)
                + 20 * hpel_h_view(v, ix, iy + 1)
                - 5 * hpel_h_view(v, ix, iy + 2)
                + hpel_h_view(v, ix, iy + 3);
            ((j1 + 512) >> 10).clamp(0, 255) as u8
        }
        (1, 2) => {
            let h1 = ((hpel_v_view(v, ix, iy) + 16) >> 5).clamp(0, 255);
            let j = i32::from(sample_luma_qpel_view(v, ix, iy, 2, 2));
            ((h1 + j + 1) >> 1) as u8
        }
        (3, 2) => {
            let h1 = ((hpel_v_view(v, ix + 1, iy) + 16) >> 5).clamp(0, 255);
            let j = i32::from(sample_luma_qpel_view(v, ix, iy, 2, 2));
            ((h1 + j + 1) >> 1) as u8
        }
        (2, 1) => {
            let b = ((hpel_h_view(v, ix, iy) + 16) >> 5).clamp(0, 255);
            let j = i32::from(sample_luma_qpel_view(v, ix, iy, 2, 2));
            ((b + j + 1) >> 1) as u8
        }
        (2, 3) => {
            let b = ((hpel_h_view(v, ix, iy + 1) + 16) >> 5).clamp(0, 255);
            let j = i32::from(sample_luma_qpel_view(v, ix, iy, 2, 2));
            ((b + j + 1) >> 1) as u8
        }
        (1, 1) => {
            let b = ((hpel_h_view(v, ix, iy) + 16) >> 5).clamp(0, 255);
            let h1 = ((hpel_v_view(v, ix, iy) + 16) >> 5).clamp(0, 255);
            ((b + h1 + 1) >> 1) as u8
        }
        (3, 1) => {
            let b = ((hpel_h_view(v, ix, iy) + 16) >> 5).clamp(0, 255);
            let h1 = ((hpel_v_view(v, ix + 1, iy) + 16) >> 5).clamp(0, 255);
            ((b + h1 + 1) >> 1) as u8
        }
        (1, 3) => {
            let b = ((hpel_h_view(v, ix, iy + 1) + 16) >> 5).clamp(0, 255);
            let h1 = ((hpel_v_view(v, ix, iy) + 16) >> 5).clamp(0, 255);
            ((b + h1 + 1) >> 1) as u8
        }
        _ => {
            let b = ((hpel_h_view(v, ix, iy + 1) + 16) >> 5).clamp(0, 255);
            let h1 = ((hpel_v_view(v, ix + 1, iy) + 16) >> 5).clamp(0, 255);
            ((b + h1 + 1) >> 1) as u8
        }
    }
}

fn sample_chroma_mc_view(v: &PlaneView<'_>, cx: i32, cy: i32, mvx_8: i32, mvy_8: i32) -> u8 {
    let ix = cx + (mvx_8 >> 3);
    let iy = cy + (mvy_8 >> 3);
    let fx = mvx_8 & 7;
    let fy = mvy_8 & 7;
    if fx == 0 && fy == 0 {
        return v.get_clamped(ix, iy);
    }
    let a = i32::from(v.get_clamped(ix, iy));
    let b = i32::from(v.get_clamped(ix + 1, iy));
    let c = i32::from(v.get_clamped(ix, iy + 1));
    let d = i32::from(v.get_clamped(ix + 1, iy + 1));
    (((8 - fx) * (8 - fy) * a + fx * (8 - fy) * b + (8 - fx) * fy * c + fx * fy * d + 32) >> 6)
        .clamp(0, 255) as u8
}

/// Safe Intra_4x4 prediction over a PlaneView (never underflows on borders).
fn intra4_pred_view(
    v: &PlaneView<'_>,
    bx: usize,
    by: usize,
    mode: u8,
    top_avail: bool,
    left_avail: bool,
    top_right_avail: bool,
    top_left_avail: bool,
) -> [u8; 16] {
    let mut t = [128i32; 8];
    let mut l = [128i32; 8];
    if top_avail && by > 0 {
        let tr = top_right_avail && bx + 4 < v.width;
        for i in 0..8 {
            let sx = bx + if i >= 4 && !tr { 3 } else { i };
            t[i] = i32::from(v.get_clamped(sx as i32, (by - 1) as i32));
        }
    }
    if left_avail && bx > 0 {
        for i in 0..8 {
            l[i] = i32::from(v.get_clamped((bx - 1) as i32, (by + i.min(3)) as i32));
        }
    }
    let tl = if top_left_avail && bx > 0 && by > 0 {
        i32::from(v.get_clamped((bx - 1) as i32, (by - 1) as i32))
    } else if top_avail && by > 0 {
        t[0]
    } else if left_avail && bx > 0 {
        l[0]
    } else {
        128
    };
    let avg2 = |a: i32, b: i32| (a + b + 1) >> 1;
    let avg3 = |a: i32, b: i32, c: i32| (a + 2 * b + c + 2) >> 2;
    let mut p = [128u8; 16];
    for y in 0..4usize {
        for x in 0..4usize {
            let val = match mode {
                0 => t[x],
                1 => l[y],
                2 => match (top_avail && by > 0, left_avail && bx > 0) {
                    (true, true) => (t[..4].iter().sum::<i32>() + l[..4].iter().sum::<i32>() + 4) >> 3,
                    (true, false) => (t[..4].iter().sum::<i32>() + 2) >> 2,
                    (false, true) => (l[..4].iter().sum::<i32>() + 2) >> 2,
                    (false, false) => 128,
                },
                3 => {
                    let k = x + y;
                    if x == 3 && y == 3 {
                        avg3(t[6], t[7], t[7])
                    } else {
                        avg3(t[k], t[k + 1], t[(k + 2).min(7)])
                    }
                }
                4 => {
                    let k = x as i32 - y as i32 - 1;
                    let at = |n: i32| {
                        if n == -1 {
                            tl
                        } else if n < -1 {
                            l[(-n - 2).clamp(0, 7) as usize]
                        } else {
                            t[n.clamp(0, 7) as usize]
                        }
                    };
                    avg3(at(k - 1), at(k), at(k + 1))
                }
                5 => {
                    let z = 2 * x as i32 - y as i32;
                    if z >= 0 {
                        let k = (z / 2) as usize;
                        if z & 1 == 0 {
                            avg2(if k == 0 { tl } else { t[k - 1] }, t[k])
                        } else {
                            avg3(if k == 0 { tl } else { t[k - 1] }, t[k], t[k + 1])
                        }
                    } else if z == -1 {
                        avg3(l[0], tl, t[0])
                    } else {
                        let k = ((-z - 2) / 2) as usize;
                        if (-z) & 1 == 0 {
                            avg3(if k == 0 { tl } else { l[k - 1] }, l[k], l[k + 1])
                        } else {
                            avg3(l[k], l[k + 1], l[k + 2])
                        }
                    }
                }
                6 => {
                    let z = 2 * y as i32 - x as i32;
                    if z >= 0 {
                        let k = (z / 2) as usize;
                        if z & 1 == 0 {
                            avg2(if k == 0 { tl } else { l[k - 1] }, l[k])
                        } else {
                            avg3(if k == 0 { tl } else { l[k - 1] }, l[k], l[k + 1])
                        }
                    } else if z == -1 {
                        avg3(t[0], tl, l[0])
                    } else {
                        let k = ((-z - 2) / 2) as usize;
                        if (-z) & 1 == 0 {
                            avg3(if k == 0 { tl } else { t[k - 1] }, t[k], t[k + 1])
                        } else {
                            avg3(t[k], t[k + 1], t[k + 2])
                        }
                    }
                }
                7 => {
                    let k = x + y / 2;
                    if y & 1 == 0 {
                        avg2(t[k], t[k + 1])
                    } else {
                        avg3(t[k], t[k + 1], t[k + 2])
                    }
                }
                8 => {
                    let z = x + 2 * y;
                    match z {
                        0 => avg2(l[0], l[1]),
                        1 => avg3(l[0], l[1], l[2]),
                        2 => avg2(l[1], l[2]),
                        3 => avg3(l[1], l[2], l[3]),
                        4 => avg2(l[2], l[3]),
                        5 => avg3(l[2], l[3], l[3]),
                        _ => l[3],
                    }
                }
                _ => 128,
            };
            p[y * 4 + x] = val.clamp(0, 255) as u8;
        }
    }
    p
}

/// Safe Intra_8x8 prediction over a PlaneView (ITU-T H.264 §8.3.2.2).
fn intra8_pred_view(
    v: &PlaneView<'_>,
    bx: usize,
    by: usize,
    mode: u8,
    top_avail: bool,
    left_avail: bool,
    top_right_avail: bool,
    top_left_avail: bool,
) -> [u8; 64] {
    let ta = top_avail && by > 0;
    let la = left_avail && bx > 0;
    let tla = top_left_avail && bx > 0 && by > 0;
    let mut t = [128i32; 16];
    let mut l = [128i32; 8];
    if ta {
        let tr = top_right_avail && bx + 8 < v.width;
        for i in 0..16 {
            let sx = bx + if i >= 8 && !tr { 7 } else { i };
            t[i] = i32::from(v.get_clamped(sx as i32, (by - 1) as i32));
        }
    }
    if la {
        for i in 0..8 {
            l[i] = i32::from(v.get_clamped((bx - 1) as i32, (by + i) as i32));
        }
    }
    let corner = if tla {
        i32::from(v.get_clamped((bx - 1) as i32, (by - 1) as i32))
    } else {
        128
    };
    let mut ft = [128i32; 16];
    let mut fl = [128i32; 8];
    if ta {
        ft[0] = if tla {
            (corner + 2 * t[0] + t[1] + 2) >> 2
        } else {
            (3 * t[0] + t[1] + 2) >> 2
        };
        for i in 1..15 {
            ft[i] = (t[i - 1] + 2 * t[i] + t[i + 1] + 2) >> 2;
        }
        ft[15] = (t[14] + 3 * t[15] + 2) >> 2;
    }
    if la {
        fl[0] = if tla {
            (corner + 2 * l[0] + l[1] + 2) >> 2
        } else {
            (3 * l[0] + l[1] + 2) >> 2
        };
        for i in 1..7 {
            fl[i] = (l[i - 1] + 2 * l[i] + l[i + 1] + 2) >> 2;
        }
        fl[7] = (l[6] + 3 * l[7] + 2) >> 2;
    }
    let fc = if tla {
        match (ta, la) {
            (true, true) => (l[0] + 2 * corner + t[0] + 2) >> 2,
            (true, false) => (3 * corner + t[0] + 2) >> 2,
            (false, true) => (3 * corner + l[0] + 2) >> 2,
            (false, false) => corner,
        }
    } else {
        128
    };
    let a2 = |a: i32, b: i32| (a + b + 1) >> 1;
    let a3 = |a: i32, b: i32, c: i32| (a + 2 * b + c + 2) >> 2;
    let mut out = [128u8; 64];
    for y in 0..8usize {
        for x in 0..8usize {
            let val = match mode {
                0 => ft[x],
                1 => fl[y],
                2 => match (ta, la) {
                    (true, true) => {
                        (ft[..8].iter().sum::<i32>() + fl.iter().sum::<i32>() + 8) >> 4
                    }
                    (true, false) => (ft[..8].iter().sum::<i32>() + 4) >> 3,
                    (false, true) => (fl.iter().sum::<i32>() + 4) >> 3,
                    (false, false) => 128,
                },
                3 => {
                    let k = x + y;
                    if x == 7 && y == 7 {
                        a3(ft[14], ft[15], ft[15])
                    } else {
                        a3(ft[k], ft[k + 1], ft[(k + 2).min(15)])
                    }
                }
                4 => {
                    let k = x as i32 - y as i32 - 1;
                    let at = |n: i32| {
                        if n == -1 {
                            fc
                        } else if n < -1 {
                            fl[(-n - 2).clamp(0, 7) as usize]
                        } else {
                            ft[n.clamp(0, 15) as usize]
                        }
                    };
                    a3(at(k - 1), at(k), at(k + 1))
                }
                5 => {
                    let z = 2 * x as i32 - y as i32;
                    if z >= 0 {
                        let k = (z / 2) as usize;
                        if z & 1 == 0 {
                            a2(if k == 0 { fc } else { ft[k - 1] }, ft[k])
                        } else {
                            a3(if k == 0 { fc } else { ft[k - 1] }, ft[k], ft[k + 1])
                        }
                    } else if z == -1 {
                        a3(fl[0], fc, ft[0])
                    } else {
                        let k = (-z - 2) as usize;
                        a3(
                            if k == 0 { fc } else { fl[k - 1] },
                            fl[k.min(7)],
                            fl[(k + 1).min(7)],
                        )
                    }
                }
                6 => {
                    let z = 2 * y as i32 - x as i32;
                    if z >= 0 {
                        let k = (z / 2) as usize;
                        if z & 1 == 0 {
                            a2(if k == 0 { fc } else { fl[k - 1] }, fl[k])
                        } else {
                            a3(if k == 0 { fc } else { fl[k - 1] }, fl[k], fl[(k + 1).min(7)])
                        }
                    } else if z == -1 {
                        a3(ft[0], fc, fl[0])
                    } else {
                        let k = (-z - 2) as usize;
                        a3(
                            if k == 0 { fc } else { ft[k - 1] },
                            ft[k.min(15)],
                            ft[(k + 1).min(15)],
                        )
                    }
                }
                7 => {
                    let k = x + y / 2;
                    if y & 1 == 0 {
                        a2(ft[k], ft[k + 1])
                    } else {
                        a3(ft[k], ft[k + 1], ft[k + 2])
                    }
                }
                8 => {
                    let z = x + 2 * y;
                    if z < 13 {
                        let k = z / 2;
                        if z & 1 == 0 {
                            a2(fl[k], fl[k + 1])
                        } else {
                            a3(fl[k], fl[k + 1], fl[k + 2])
                        }
                    } else if z == 13 {
                        a3(fl[6], fl[7], fl[7])
                    } else {
                        fl[7]
                    }
                }
                _ => 128,
            };
            out[y * 8 + x] = val.clamp(0, 255) as u8;
        }
    }
    out
}

/// Safe Intra_16x16 prediction over a PlaneView (never panics on border MBs).
fn intra16_pred_view(
    v: &PlaneView<'_>,
    bx: usize,
    by: usize,
    mode: u32,
    top_avail: bool,
    left_avail: bool,
) -> [u8; 256] {
    let ta = top_avail && by > 0;
    let la = left_avail && bx > 0;
    let mut pred = [128u8; 256];
    match mode {
        0 if ta => {
            for dy in 0..16 {
                for dx in 0..16 {
                    pred[dy * 16 + dx] = v.get_clamped((bx + dx) as i32, (by - 1) as i32);
                }
            }
        }
        1 if la => {
            for dy in 0..16 {
                let lv = v.get_clamped((bx - 1) as i32, (by + dy) as i32);
                for dx in 0..16 {
                    pred[dy * 16 + dx] = lv;
                }
            }
        }
        3 if ta && la => {
            let mut hh = 0i32;
            let mut vv = 0i32;
            for x in 0..8i32 {
                hh += (x + 1)
                    * (i32::from(v.get_clamped(bx as i32 + 8 + x, by as i32 - 1))
                        - i32::from(v.get_clamped(bx as i32 + 6 - x, by as i32 - 1)));
            }
            for y in 0..8i32 {
                vv += (y + 1)
                    * (i32::from(v.get_clamped(bx as i32 - 1, by as i32 + 8 + y))
                        - i32::from(v.get_clamped(bx as i32 - 1, by as i32 + 6 - y)));
            }
            let a = 16
                * (i32::from(v.get_clamped(bx as i32 - 1, by as i32 + 15))
                    + i32::from(v.get_clamped(bx as i32 + 15, by as i32 - 1)));
            let b = (5 * hh + 32) >> 6;
            let c = (5 * vv + 32) >> 6;
            for dy in 0..16i32 {
                for dx in 0..16i32 {
                    pred[(dy * 16 + dx) as usize] =
                        ((a + b * (dx - 7) + c * (dy - 7) + 16) >> 5).clamp(0, 255) as u8;
                }
            }
        }
        _ => {
            let mut sum = 0u32;
            let mut cnt = 0u32;
            if ta {
                for dx in 0..16 {
                    sum += u32::from(v.get_clamped((bx + dx) as i32, (by - 1) as i32));
                    cnt += 1;
                }
            }
            if la {
                for dy in 0..16 {
                    sum += u32::from(v.get_clamped((bx - 1) as i32, (by + dy) as i32));
                    cnt += 1;
                }
            }
            let dc = if cnt > 0 { ((sum + cnt / 2) / cnt) as u8 } else { 128 };
            pred.fill(dc);
        }
    }
    pred
}

/// Safe Intra Chroma 8x8 prediction over a PlaneView (ITU-T H.264 §8.3.4).
fn intra_chroma_pred_view(
    v: &PlaneView<'_>,
    bx: usize,
    by: usize,
    mode: u32,
    top_avail: bool,
    left_avail: bool,
) -> [u8; 64] {
    let ta = top_avail && by > 0;
    let la = left_avail && bx > 0;
    let mut pred = [128u8; 64];
    match mode {
        1 if la => {
            for y in 0..8 {
                let lv = v.get_clamped((bx - 1) as i32, (by + y) as i32);
                for x in 0..8 {
                    pred[y * 8 + x] = lv;
                }
            }
        }
        2 if ta => {
            for y in 0..8 {
                for x in 0..8 {
                    pred[y * 8 + x] = v.get_clamped((bx + x) as i32, (by - 1) as i32);
                }
            }
        }
        3 if ta && la => {
            let mut hh = 0i32;
            let mut vv = 0i32;
            for i in 0..4i32 {
                hh += (i + 1)
                    * (i32::from(v.get_clamped(bx as i32 + 4 + i, by as i32 - 1))
                        - i32::from(v.get_clamped(bx as i32 + 2 - i, by as i32 - 1)));
                vv += (i + 1)
                    * (i32::from(v.get_clamped(bx as i32 - 1, by as i32 + 4 + i))
                        - i32::from(v.get_clamped(bx as i32 - 1, by as i32 + 2 - i)));
            }
            let a = 16
                * (i32::from(v.get_clamped(bx as i32 - 1, by as i32 + 7))
                    + i32::from(v.get_clamped(bx as i32 + 7, by as i32 - 1)));
            let b = (17 * hh + 16) >> 5;
            let c = (17 * vv + 16) >> 5;
            for y in 0..8i32 {
                for x in 0..8i32 {
                    pred[(y * 8 + x) as usize] =
                        ((a + b * (x - 3) + c * (y - 3) + 16) >> 5).clamp(0, 255) as u8;
                }
            }
        }
        _ => {
            let mut top0 = 0u32;
            let mut top1 = 0u32;
            if ta {
                for dx in 0..4 {
                    top0 += u32::from(v.get_clamped((bx + dx) as i32, (by - 1) as i32));
                    top1 += u32::from(v.get_clamped((bx + 4 + dx) as i32, (by - 1) as i32));
                }
            }
            let mut left0 = 0u32;
            let mut left1 = 0u32;
            if la {
                for dy in 0..4 {
                    left0 += u32::from(v.get_clamped((bx - 1) as i32, (by + dy) as i32));
                    left1 += u32::from(v.get_clamped((bx - 1) as i32, (by + 4 + dy) as i32));
                }
            }
            let dc00 = match (ta, la) {
                (true, true) => ((top0 + left0 + 4) >> 3) as u8,
                (true, false) => ((top0 + 2) >> 2) as u8,
                (false, true) => ((left0 + 2) >> 2) as u8,
                (false, false) => 128,
            };
            let dc10 = if ta {
                ((top1 + 2) >> 2) as u8
            } else if la {
                ((left0 + 2) >> 2) as u8
            } else {
                128
            };
            let dc01 = if la {
                ((left1 + 2) >> 2) as u8
            } else if ta {
                ((top0 + 2) >> 2) as u8
            } else {
                128
            };
            let dc11 = match (ta, la) {
                (true, true) => ((top1 + left1 + 4) >> 3) as u8,
                (true, false) => ((top1 + 2) >> 2) as u8,
                (false, true) => ((left1 + 2) >> 2) as u8,
                (false, false) => 128,
            };
            for y in 0..4 {
                for x in 0..4 {
                    pred[y * 8 + x] = dc00;
                    pred[y * 8 + x + 4] = dc10;
                    pred[(y + 4) * 8 + x] = dc01;
                    pred[(y + 4) * 8 + x + 4] = dc11;
                }
            }
        }
    }
    pred
}

/// Per-4x4-block colocated motion metadata stored in DPB entries for B_Direct/B_Skip.
#[derive(Clone, Copy, Default)]
struct ColBlock {
    ref_poc_l0: i32,
    ref_idx_l0: i8,
    mv_l0: (i16, i16),
    ref_idx_l1: i8,
    mv_l1: (i16, i16),
    is_field: bool,
}

#[derive(Clone)]
struct DpbFrame {
    coded_w: usize,
    coded_h: usize,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    frame_num: u32,
    long_term_frame_idx: Option<u32>,
    top_poc: i32,
    bottom_poc: i32,
    poc: i32,
    is_ref: bool,
    ref_top: bool,
    ref_bottom: bool,
    /// Per-4x4-block colocated info in frame raster order `(coded_h/4) * (coded_w/4)`.
    col_blocks: Vec<ColBlock>,
    /// Whether this frame was coded with interlaced field syntax.
    interlaced: bool,
}

#[derive(Clone, Copy)]
struct RefPic {
    dpb_idx: usize,
    /// None for frame reference, Some(0) for top field, Some(1) for bottom field.
    field_parity: Option<u8>,
    poc: i32,
    is_long_term: bool,
}

#[derive(Clone, Copy, Default)]
struct WeightEntry {
    luma_w: i32,
    luma_o: i32,
    cb_w: i32,
    cb_o: i32,
    cr_w: i32,
    cr_o: i32,
}

#[derive(Clone, Default)]
struct WeightTable {
    explicit: bool,
    luma_denom: u32,
    chroma_denom: u32,
    l0: Vec<WeightEntry>,
    l1: Vec<WeightEntry>,
}

/// Per-MB state stored in coding order (linear index `mb_addr = 0..mb_w*mb_h`).
#[derive(Clone)]
struct MbState {
    decoded: bool,
    slice_id: u32,
    is_field: bool,
    is_intra: bool,
    is_i4x4: bool,
    is_pcm: bool,
    is_skip: bool,
    is_direct: bool,
    sub_direct_mask: u8,
    transform_8x8: bool,
    qp: u8,
    chroma_pred_mode: u8,
    cbp_luma: u8,
    cbp_chroma: u8,
    cbf_luma_dc: u8,
    cbf_chroma_dc_u: u8,
    cbf_chroma_dc_v: u8,
    cbf_luma_4x4: [u8; 16],
    cbf_chroma_ac_u: [u8; 4],
    cbf_chroma_ac_v: [u8; 4],
    nz_luma: [u8; 16],
    nz_u: [u8; 4],
    nz_v: [u8; 4],
    intra4_modes: [u8; 16],
    /// Per-4x4-block ref index (-1 = unused) and MV for L0 and L1.
    ref_l0: [i8; 16],
    ref_l1: [i8; 16],
    mv_l0: [(i32, i32); 16],
    mv_l1: [(i32, i32); 16],
    mvd_l0: [(i32, i32); 16],
    mvd_l1: [(i32, i32); 16],
}

impl Default for MbState {
    fn default() -> Self {
        Self {
            decoded: false,
            slice_id: 0,
            is_field: false,
            is_intra: false,
            is_i4x4: false,
            is_pcm: false,
            is_skip: false,
            is_direct: false,
            sub_direct_mask: 0,
            transform_8x8: false,
            qp: 26,
            chroma_pred_mode: 0,
            cbp_luma: 0,
            cbp_chroma: 0,
            cbf_luma_dc: 0,
            cbf_chroma_dc_u: 0,
            cbf_chroma_dc_v: 0,
            cbf_luma_4x4: [0; 16],
            cbf_chroma_ac_u: [0; 4],
            cbf_chroma_ac_v: [0; 4],
            nz_luma: [0; 16],
            nz_u: [0; 4],
            nz_v: [0; 4],
            intra4_modes: [2; 16],
            ref_l0: [-1; 16],
            ref_l1: [-1; 16],
            mv_l0: [(0, 0); 16],
            mv_l1: [(0, 0); 16],
            mvd_l0: [(0, 0); 16],
            mvd_l1: [(0, 0); 16],
        }
    }
}

#[derive(Clone, Copy)]
enum PredDir {
    L0,
    L1,
    Bi,
}

/// B-slice 16x8 and 8x16 partition table (ITU-T H.264 Table 7-14, mb_type 4..=21).
/// Each entry: `(is_16x8, part0_dir, part1_dir)`.
const B_PART_TABLE: [(bool, PredDir, PredDir); 18] = [
    (true, PredDir::L0, PredDir::L0),  // 4:  B_L0_L0_16x8
    (false, PredDir::L0, PredDir::L0), // 5:  B_L0_L0_8x16
    (true, PredDir::L1, PredDir::L1),  // 6:  B_L1_L1_16x8
    (false, PredDir::L1, PredDir::L1), // 7:  B_L1_L1_8x16
    (true, PredDir::L0, PredDir::L1),  // 8:  B_L0_L1_16x8
    (false, PredDir::L0, PredDir::L1), // 9:  B_L0_L1_8x16
    (true, PredDir::L1, PredDir::L0),  // 10: B_L1_L0_16x8
    (false, PredDir::L1, PredDir::L0), // 11: B_L1_L0_8x16
    (true, PredDir::L0, PredDir::Bi),  // 12: B_L0_Bi_16x8
    (false, PredDir::L0, PredDir::Bi), // 13: B_L0_Bi_8x16
    (true, PredDir::L1, PredDir::Bi),  // 14: B_L1_Bi_16x8
    (false, PredDir::L1, PredDir::Bi), // 15: B_L1_Bi_8x16
    (true, PredDir::Bi, PredDir::L0),  // 16: B_Bi_L0_16x8
    (false, PredDir::Bi, PredDir::L0), // 17: B_Bi_L0_8x16
    (true, PredDir::Bi, PredDir::L1),  // 18: B_Bi_L1_16x8
    (false, PredDir::Bi, PredDir::L1), // 19: B_Bi_L1_8x16
    (true, PredDir::Bi, PredDir::Bi),  // 20: B_Bi_Bi_16x8
    (false, PredDir::Bi, PredDir::Bi), // 21: B_Bi_Bi_8x16
];

/// Neighbor helper for frame, PAFF field, and MBAFF pictures (ITU-T H.264 §6.4.11).
struct GridNav {
    mb_w: usize,
    mb_h: usize,
    mbaff: bool,
    field_pic: bool,
}

impl GridNav {
    /// Coordinate `(mbx, mby)` in grid space for linear coding address `addr`.
    #[inline]
    fn mb_xy(&self, addr: usize) -> (usize, usize) {
        if self.mbaff {
            let pair = addr >> 1;
            let mbx = pair % self.mb_w;
            let pair_y = pair / self.mb_w;
            (mbx, (pair_y << 1) | (addr & 1))
        } else {
            (addr % self.mb_w, addr / self.mb_w)
        }
    }

    /// Frame pixel origin and PlaneView parameters `(start_row, row_step, bx, by)` for MB `addr`.
    #[inline]
    fn luma_origin(&self, addr: usize, is_field_mb: bool, bottom_field: bool) -> (usize, usize, usize, usize) {
        if self.field_pic {
            let (mbx, mby) = self.mb_xy(addr);
            (usize::from(bottom_field), 2, mbx * 16, mby * 16)
        } else if self.mbaff {
            let pair = addr >> 1;
            let mbx = pair % self.mb_w;
            let pair_y = pair / self.mb_w;
            let bot = addr & 1;
            if is_field_mb {
                (bot, 2, mbx * 16, pair_y * 16)
            } else {
                (0, 1, mbx * 16, pair_y * 32 + bot * 16)
            }
        } else {
            let (mbx, mby) = self.mb_xy(addr);
            (0, 1, mbx * 16, mby * 16)
        }
    }

    #[inline]
    fn chroma_origin(&self, addr: usize, is_field_mb: bool, bottom_field: bool) -> (usize, usize, usize, usize) {
        let (sr, step, bx, by) = self.luma_origin(addr, is_field_mb, bottom_field);
        (sr, step, bx / 2, by / 2)
    }

    /// MB-level left neighbor (same slice, decoded).
    fn left_mb(&self, addr: usize, mbs: &[MbState]) -> Option<usize> {
        let slice_id = mbs[addr].slice_id;
        let cand = if self.mbaff {
            let pair = addr >> 1;
            let mbx = pair % self.mb_w;
            if mbx == 0 {
                return None;
            }
            let left_top = (pair - 1) << 1;
            let cur_field = mbs[addr].is_field;
            let left_field = mbs[left_top].is_field;
            if cur_field == left_field {
                left_top + (addr & 1)
            } else {
                left_top
            }
        } else {
            let mbx = addr % self.mb_w;
            if mbx == 0 {
                return None;
            }
            addr - 1
        };
        if cand < mbs.len() && mbs[cand].decoded && mbs[cand].slice_id == slice_id {
            Some(cand)
        } else {
            None
        }
    }

    /// MB-level top neighbor (same slice, decoded).
    fn top_mb(&self, addr: usize, mbs: &[MbState]) -> Option<usize> {
        let slice_id = mbs[addr].slice_id;
        let cand = if self.mbaff {
            let pair = addr >> 1;
            let pair_y = pair / self.mb_w;
            let bot = addr & 1;
            let cur_field = mbs[addr].is_field;
            if !cur_field && bot == 1 {
                addr - 1
            } else if pair_y == 0 {
                return None;
            } else {
                let above_top = (pair - self.mb_w) << 1;
                if cur_field && mbs[above_top].is_field {
                    above_top + bot
                } else {
                    above_top + 1
                }
            }
        } else {
            if addr < self.mb_w {
                return None;
            }
            addr - self.mb_w
        };
        if cand < mbs.len() && mbs[cand].decoded && mbs[cand].slice_id == slice_id {
            Some(cand)
        } else {
            None
        }
    }

    /// Left/Top MB pair addresses for `mb_field_decoding_flag` (MBAFF only).
    fn mbaff_pair_neighbors(&self, pair: usize, slice_id: u32, mbs: &[MbState]) -> (Option<usize>, Option<usize>) {
        let mbx = pair % self.mb_w;
        let pair_y = pair / self.mb_w;
        let left = if mbx > 0 {
            let a = (pair - 1) << 1;
            (mbs[a].decoded && mbs[a].slice_id == slice_id).then_some(a)
        } else {
            None
        };
        let top = if pair_y > 0 {
            let b = (pair - self.mb_w) << 1;
            (mbs[b].decoded && mbs[b].slice_id == slice_id).then_some(b)
        } else {
            None
        };
        (left, top)
    }

    /// 4x4 block neighbor lookup: `(dx, dy)` in `{-1, 0, +pw}` x `{-1, 0}` relative to `(bx4, by4)` in MB `addr`.
    /// Returns `Some((neighbor_mb_addr, nb_bx4, nb_by4))` if in same slice and already decoded.
    fn block_neighbor(
        &self,
        addr: usize,
        bx4: usize,
        by4: usize,
        dx: i32,
        dy: i32,
        mbs: &[MbState],
    ) -> Option<(usize, usize, usize)> {
        let nx = bx4 as i32 + dx;
        let ny = by4 as i32 + dy;
        let slice_id = mbs[addr].slice_id;

        // Inside current MB
        if (0..4).contains(&nx) && (0..4).contains(&ny) {
            return Some((addr, nx as usize, ny as usize));
        }

        if !self.mbaff {
            let (mbx, mby) = self.mb_xy(addr);
            let nmbx = mbx as i32 + nx.div_euclid(4);
            let nmby = mby as i32 + ny.div_euclid(4);
            if nmbx < 0 || nmby < 0 || nmbx >= self.mb_w as i32 || nmby >= self.mb_h as i32 {
                return None;
            }
            let naddr = (nmby as usize) * self.mb_w + (nmbx as usize);
            if naddr < mbs.len() && mbs[naddr].decoded && mbs[naddr].slice_id == slice_id {
                Some((naddr, nx.rem_euclid(4) as usize, ny.rem_euclid(4) as usize))
            } else {
                None
            }
        } else {
            let pair = addr >> 1;
            let mbx = pair % self.mb_w;
            let pair_y = pair / self.mb_w;
            let bot = addr & 1;
            let cur_field = mbs[addr].is_field;

            // Resolve horizontal pair step (-1, 0, +1) and vertical offset.
            let dpair_x = nx.div_euclid(4);
            let nbx4 = nx.rem_euclid(4) as usize;
            let nmbx = mbx as i32 + dpair_x;
            if nmbx < 0 || nmbx >= self.mb_w as i32 {
                return None;
            }

            let (naddr, nby4) = if ny >= 0 && ny < 4 {
                // Strictly left (or right, which won't be decoded) in same pair row
                let npair = pair_y * self.mb_w + nmbx as usize;
                let left_top = npair << 1;
                if left_top >= mbs.len() || !mbs[left_top].decoded {
                    return None;
                }
                let left_field = mbs[left_top].is_field;
                if cur_field == left_field {
                    (left_top + bot, ny as usize)
                } else if !cur_field && left_field {
                    // cur = frame, left = field -> top field MB, row = (bot*4 + ny)/2
                    (left_top, (bot * 4 + ny as usize) / 2)
                } else {
                    // cur = field, left = frame -> row within pair = ny*2 + bot
                    let pr = (ny as usize) * 2 + bot;
                    if pr < 4 {
                        (left_top, pr)
                    } else {
                        (left_top + 1, pr - 4)
                    }
                }
            } else if ny < 0 {
                // Above (B, C, or D)
                if !cur_field && bot == 1 && dpair_x == 0 {
                    // Bottom frame MB -> top frame MB of same pair
                    (addr - 1, 3)
                } else if !cur_field && bot == 1 && dpair_x < 0 {
                    // Top-left D of bottom frame MB -> left pair row 15 (bottom of top half)
                    let npair = pair_y * self.mb_w + nmbx as usize;
                    let left_top = npair << 1;
                    if left_top >= mbs.len() || !mbs[left_top].decoded {
                        return None;
                    }
                    if mbs[left_top].is_field {
                        (left_top + 1, 1)
                    } else {
                        (left_top, 3)
                    }
                } else if !cur_field && bot == 1 && dpair_x > 0 {
                    // Top-right C of bottom frame MB is in right pair (not yet decoded)
                    return None;
                } else {
                    if pair_y == 0 {
                        return None;
                    }
                    let npair = (pair_y - 1) * self.mb_w + nmbx as usize;
                    let above_top = npair << 1;
                    if above_top >= mbs.len() || !mbs[above_top].decoded {
                        return None;
                    }
                    if cur_field && mbs[above_top].is_field {
                        (above_top + bot, 3)
                    } else {
                        (above_top + 1, 3)
                    }
                }
            } else {
                return None;
            };

            if naddr < mbs.len() && mbs[naddr].decoded && mbs[naddr].slice_id == slice_id {
                Some((naddr, nbx4, nby4))
            } else {
                None
            }
        }
    }

    /// 2x2 chroma block neighbor (for 4:2:0 chroma AC cbf/nc).
    fn chroma_block_neighbor(
        &self,
        addr: usize,
        bx2: usize,
        by2: usize,
        dx: i32,
        dy: i32,
        mbs: &[MbState],
    ) -> Option<(usize, usize, usize)> {
        self.block_neighbor(addr, bx2 * 2, by2 * 2, dx * 2, dy * 2, mbs)
            .map(|(na, nx, ny)| (na, nx / 2, ny / 2))
    }
}

/// Complete ITU-T H.264 decoder supporting Baseline, Main, and High profiles,
/// progressive and interlaced (MBAFF / PAFF).
pub struct FullH264Decoder {
    sps_map: BTreeMap<u32, Sps>,
    pps_map: BTreeMap<u32, Pps>,
    active_sps_id: u32,
    nal_length_size: usize,
    dpb: Vec<DpbFrame>,
    prev_poc_msb: i32,
    prev_poc_lsb: u32,
    prev_frame_num: u32,
    frame_num_offset: i32,
    last_decoded_poc: i32,
    last_interlaced: bool,
    last_top_first: Option<bool>,
    /// Pending first field when a PAFF stream delivers one field per AVCC sample.
    pending_field: Option<PendingField>,
}

struct PendingField {
    coded_w: usize,
    coded_h: usize,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    col_blocks: Vec<ColBlock>,
    frame_num: u32,
    first_poc: i32,
    first_is_bottom: bool,
    first_is_ref: bool,
}

impl FullH264Decoder {
    /// Create a decoder initialized for Annex-B streams whose SPS/PPS arrive in-band.
    pub fn new_annexb() -> Self {
        Self {
            sps_map: BTreeMap::new(),
            pps_map: BTreeMap::new(),
            active_sps_id: 0,
            nal_length_size: 4,
            dpb: Vec::new(),
            prev_poc_msb: 0,
            prev_poc_lsb: 0,
            prev_frame_num: 0,
            frame_num_offset: 0,
            last_decoded_poc: 0,
            last_interlaced: false,
            last_top_first: None,
            pending_field: None,
        }
    }

    /// Decode an entire Annex-B elementary stream into display-ordered YUV 4:2:0 frames.
    pub fn decode_annexb_stream(&mut self, data: &[u8]) -> Result<Vec<DecodedYuvFrame>, String> {
        let nals = split_annexb_nals(data);
        let mut au: Vec<&[u8]> = Vec::new();
        let mut seen_vcl = false;
        let mut decoded: Vec<(i32, usize, DecodedYuvFrame)> = Vec::new();
        let mut order_idx = 0usize;
        let mut poc_epoch = 0i32;

        let flush_au = |dec: &mut Self,
                        au_nals: &mut Vec<&[u8]>,
                        out: &mut Vec<(i32, usize, DecodedYuvFrame)>,
                        idx: &mut usize,
                        epoch: &mut i32|
         -> Result<(), String> {
            if au_nals.is_empty() {
                return Ok(());
            }
            let has_idr = au_nals.iter().any(|n| !n.is_empty() && (n[0] & 0x1F) == 5);
            if has_idr && !out.is_empty() {
                *epoch += 1_000_000;
            }
            let frame = dec.decode_nal_units(au_nals)?;
            let sort_key = *epoch + dec.last_poc();
            out.push((sort_key, *idx, frame));
            *idx += 1;
            au_nals.clear();
            Ok(())
        };

        for nal in nals {
            if nal.is_empty() {
                continue;
            }
            let nt = nal[0] & 0x1F;
            let is_vcl = nt == 1 || nt == 5;
            let starts_new_au = if seen_vcl {
                if nt == 9 || nt == 7 || nt == 8 || nt == 6 {
                    true
                } else if is_vcl {
                    // Check if first_mb_in_slice == 0 (first bit of slice RBSP is 1 in exp-Golomb ue(0)).
                    let rbsp = ebsp_to_rbsp(nal);
                    rbsp.first().is_some_and(|&b| (b & 0x80) != 0)
                } else {
                    false
                }
            } else {
                false
            };
            if starts_new_au {
                flush_au(self, &mut au, &mut decoded, &mut order_idx, &mut poc_epoch)?;
                seen_vcl = false;
            }
            if is_vcl {
                seen_vcl = true;
            }
            if matches!(nt, 1 | 5 | 7 | 8) {
                au.push(nal);
            }
        }
        if seen_vcl {
            flush_au(self, &mut au, &mut decoded, &mut order_idx, &mut poc_epoch)?;
        }
        decoded.sort_by_key(|(k, i, _)| (*k, *i));
        Ok(decoded.into_iter().map(|(_, _, f)| f).collect())
    }

    pub fn from_avcc(avcc: &[u8]) -> Result<Self, String> {
        if avcc.len() < 7 {
            return Err("avcc too short".into());
        }
        let nal_length_size = ((avcc[4] & 0x03) as usize) + 1;
        let num_sps = (avcc[5] & 0x1F) as usize;
        let mut pos = 6usize;
        let mut sps_map = BTreeMap::new();
        let mut first_sps_id = None;
        for _ in 0..num_sps {
            if pos + 2 > avcc.len() {
                return Err("avcc sps truncated".into());
            }
            let len = u16::from_be_bytes([avcc[pos], avcc[pos + 1]]) as usize;
            pos += 2;
            if pos + len > avcc.len() {
                return Err("avcc sps truncated".into());
            }
            let sps = parse_sps(&avcc[pos..pos + len])?;
            if first_sps_id.is_none() {
                first_sps_id = Some(sps.sps_id);
            }
            sps_map.insert(sps.sps_id, sps);
            pos += len;
        }
        let active_sps_id = first_sps_id.ok_or("avcc contains no SPS")?;
        let mut pps_map = BTreeMap::new();
        if pos < avcc.len() {
            let num_pps = avcc[pos] as usize;
            pos += 1;
            for _ in 0..num_pps {
                if pos + 2 > avcc.len() {
                    break;
                }
                let len = u16::from_be_bytes([avcc[pos], avcc[pos + 1]]) as usize;
                pos += 2;
                if pos + len > avcc.len() {
                    break;
                }
                if let Ok(pps) = parse_pps(&avcc[pos..pos + len], &sps_map) {
                    pps_map.insert(pps.pps_id, pps);
                }
                pos += len;
            }
        }
        Ok(Self {
            sps_map,
            pps_map,
            active_sps_id,
            nal_length_size,
            dpb: Vec::new(),
            prev_poc_msb: 0,
            prev_poc_lsb: 0,
            prev_frame_num: 0,
            frame_num_offset: 0,
            last_decoded_poc: 0,
            last_interlaced: false,
            last_top_first: None,
            pending_field: None,
        })
    }

    pub fn last_poc(&self) -> i32 {
        self.last_decoded_poc
    }

    pub fn is_interlaced(&self) -> bool {
        self.last_interlaced
            || self
                .sps_map
                .get(&self.active_sps_id)
                .is_some_and(|s| !s.frame_mbs_only)
    }

    pub fn top_field_first(&self) -> Option<bool> {
        self.last_top_first
    }

    /// Extract length-prefixed NAL units from an AVCC sample.
    fn extract_avcc_nals<'a>(&self, sample: &'a [u8]) -> Result<Vec<&'a [u8]>, String> {
        let mut nals = Vec::new();
        let mut pos = 0usize;
        let ls = self.nal_length_size;
        while pos + ls <= sample.len() {
            let mut nlen = 0usize;
            for b in &sample[pos..pos + ls] {
                nlen = (nlen << 8) | usize::from(*b);
            }
            pos += ls;
            if pos + nlen > sample.len() {
                return Err("avcc sample truncated".into());
            }
            if nlen > 0 {
                nals.push(&sample[pos..pos + nlen]);
            }
            pos += nlen;
        }
        Ok(nals)
    }

    /// Decode a length-prefixed AVCC sample into a YUV 4:2:0 frame.
    pub fn decode_avcc_sample(&mut self, sample: &[u8]) -> Result<DecodedYuvFrame, String> {
        let nals = self.extract_avcc_nals(sample)?;
        self.decode_nal_units(&nals)
    }

    /// Decode an Annex-B byte stream access unit into a YUV 4:2:0 frame.
    pub fn decode_annexb_access_unit(&mut self, data: &[u8]) -> Result<DecodedYuvFrame, String> {
        let nals = split_annexb_nals(data);
        self.decode_nal_units(&nals)
    }

    /// Decode a list of NAL units representing one access unit (one frame or field pair).
    pub fn decode_nal_units(&mut self, nals: &[&[u8]]) -> Result<DecodedYuvFrame, String> {
        let mut slice_nals: Vec<&[u8]> = Vec::new();
        for &nal in nals {
            if nal.is_empty() {
                continue;
            }
            let nt = nal[0] & 0x1F;
            match nt {
                7 => {
                    let sps = parse_sps(nal)?;
                    self.active_sps_id = sps.sps_id;
                    self.sps_map.insert(sps.sps_id, sps);
                }
                8 => {
                    let pps = parse_pps(nal, &self.sps_map)?;
                    self.pps_map.insert(pps.pps_id, pps);
                }
                1 | 5 => slice_nals.push(nal),
                _ => {}
            }
        }
        if slice_nals.is_empty() {
            return Err("no slice NAL in avcc sample".into());
        }

        // Peek first slice header to determine active SPS/PPS and picture structure.
        let first_hdr = self.peek_slice_basics(slice_nals[0])?;
        let pps = self
            .pps_map
            .get(&first_hdr.pps_id)
            .cloned()
            .ok_or_else(|| format!("missing PPS {}", first_hdr.pps_id))?;
        let sps = self
            .sps_map
            .get(&pps.sps_id)
            .cloned()
            .ok_or_else(|| format!("missing SPS {}", pps.sps_id))?;
        self.active_sps_id = sps.sps_id;

        let coded_w = sps.mb_w * 16;
        let coded_h = sps.mb_h * 16;
        let coded_cw = coded_w / 2;
        let coded_ch = coded_h / 2;
        let mut out_y = vec![128u8; coded_w * coded_h];
        let mut out_u = vec![128u8; coded_cw * coded_ch];
        let mut out_v = vec![128u8; coded_cw * coded_ch];
        let mut col_blocks = vec![ColBlock::default(); (coded_w / 4) * (coded_h / 4)];

        if !first_hdr.field_pic_flag {
            // Frame (progressive or MBAFF)
            let mut mbs = vec![MbState::default(); sps.mb_w * sps.mb_h];
            let mut last_meta: Option<SliceMeta> = None;
            for (sidx, &nal) in slice_nals.iter().enumerate() {
                let meta = self.decode_slice_into(
                    nal,
                    (sidx + 1) as u32,
                    &mut mbs,
                    &mut out_y,
                    &mut out_u,
                    &mut out_v,
                )?;
                last_meta = Some(meta);
            }
            let meta = last_meta.ok_or("no slice decoded")?;
            if meta.deblock_idc != 1 {
                deblock_coded_picture(
                    &mut out_y,
                    &mut out_u,
                    &mut out_v,
                    &mbs,
                    &GridNav {
                        mb_w: sps.mb_w,
                        mb_h: sps.mb_h,
                        mbaff: !sps.frame_mbs_only && sps.mb_adaptive_frame_field,
                        field_pic: false,
                    },
                    false,
                    coded_w,
                    coded_h,
                    meta.alpha_off,
                    meta.beta_off,
                    meta.deblock_idc,
                    pps.chroma_qp_index_offset,
                    pps.second_chroma_qp_index_offset,
                );
            }
            self.fill_col_blocks(
                &mbs,
                &meta.ref_l0,
                &GridNav {
                    mb_w: sps.mb_w,
                    mb_h: sps.mb_h,
                    mbaff: !sps.frame_mbs_only && sps.mb_adaptive_frame_field,
                    field_pic: false,
                },
                false,
                coded_w / 4,
                &mut col_blocks,
            );
            let poc = meta.top_poc.min(meta.bottom_poc);
            self.last_decoded_poc = poc;
            if !sps.frame_mbs_only {
                self.last_interlaced = true;
                if meta.top_poc != meta.bottom_poc {
                    self.last_top_first = Some(meta.top_poc < meta.bottom_poc);
                }
            }
            if meta.nal_ref_idc != 0 {
                let entry = DpbFrame {
                    coded_w,
                    coded_h,
                    y: out_y.clone(),
                    u: out_u.clone(),
                    v: out_v.clone(),
                    frame_num: meta.frame_num,
                    long_term_frame_idx: if meta.is_idr && meta.idr_long_term {
                        Some(0)
                    } else {
                        None
                    },
                    top_poc: meta.top_poc,
                    bottom_poc: meta.bottom_poc,
                    poc,
                    is_ref: true,
                    ref_top: true,
                    ref_bottom: true,
                    col_blocks,
                    interlaced: !sps.frame_mbs_only,
                };
                self.update_dpb(entry, &sps, &meta);
            }
            Ok(crop_frame(&sps, &out_y, &out_u, &out_v))
        } else {
            // PAFF field picture(s): group consecutive slices by bottom_field_flag.
            self.last_interlaced = true;
            let mut groups: Vec<(bool, Vec<&[u8]>)> = Vec::new();
            for &nal in &slice_nals {
                let b = self.peek_slice_basics(nal)?;
                if let Some((last_bot, list)) = groups.last_mut() {
                    if *last_bot == b.bottom_field_flag {
                        list.push(nal);
                        continue;
                    }
                }
                groups.push((b.bottom_field_flag, vec![nal]));
            }
            // If we have a pending field from a previous single-field sample and only one field here, merge.
            let mut restored_pending = false;
            let mut first_poc = 0i32;
            let mut first_bot = false;
            let mut first_ref = false;
            if groups.len() == 1 {
                if let Some(pending) = self.pending_field.take() {
                    if pending.coded_w == coded_w
                        && pending.coded_h == coded_h
                        && pending.first_is_bottom != groups[0].0
                    {
                        out_y = pending.y;
                        out_u = pending.u;
                        out_v = pending.v;
                        col_blocks = pending.col_blocks;
                        first_poc = pending.first_poc;
                        first_bot = pending.first_is_bottom;
                        first_ref = pending.first_is_ref;
                        restored_pending = true;
                    }
                }
            } else {
                self.pending_field = None;
            }

            let field_mb_h = (sps.mb_h / 2).max(1);
            let mut last_meta: Option<SliceMeta> = None;
            let mut top_poc = 0i32;
            let mut bottom_poc = 0i32;
            if restored_pending {
                if first_bot {
                    bottom_poc = first_poc;
                } else {
                    top_poc = first_poc;
                }
            }
            for (gidx, (is_bot, gnals)) in groups.iter().enumerate() {
                let mut mbs = vec![MbState::default(); sps.mb_w * field_mb_h];
                let mut fmeta: Option<SliceMeta> = None;
                for (sidx, &nal) in gnals.iter().enumerate() {
                    let meta = self.decode_slice_into(
                        nal,
                        (sidx + 1) as u32,
                        &mut mbs,
                        &mut out_y,
                        &mut out_u,
                        &mut out_v,
                    )?;
                    fmeta = Some(meta);
                }
                let meta = fmeta.ok_or("no field slice decoded")?;
                let nav = GridNav {
                    mb_w: sps.mb_w,
                    mb_h: field_mb_h,
                    mbaff: false,
                    field_pic: true,
                };
                if meta.deblock_idc != 1 {
                    deblock_coded_picture(
                        &mut out_y,
                        &mut out_u,
                        &mut out_v,
                        &mbs,
                        &nav,
                        *is_bot,
                        coded_w,
                        coded_h,
                        meta.alpha_off,
                        meta.beta_off,
                        meta.deblock_idc,
                        pps.chroma_qp_index_offset,
                        pps.second_chroma_qp_index_offset,
                    );
                }
                self.fill_col_blocks(&mbs, &meta.ref_l0, &nav, *is_bot, coded_w / 4, &mut col_blocks);
                if *is_bot {
                    bottom_poc = meta.bottom_poc;
                } else {
                    top_poc = meta.top_poc;
                }
                // If first field of a two-field sample is a ref, put provisional entry in DPB so second field can reference it.
                if gidx == 0 && groups.len() == 2 && meta.nal_ref_idc != 0 {
                    let entry = DpbFrame {
                        coded_w,
                        coded_h,
                        y: out_y.clone(),
                        u: out_u.clone(),
                        v: out_v.clone(),
                        frame_num: meta.frame_num,
                        long_term_frame_idx: if meta.is_idr && meta.idr_long_term {
                            Some(0)
                        } else {
                            None
                        },
                        top_poc: if *is_bot { meta.bottom_poc } else { meta.top_poc },
                        bottom_poc: if *is_bot { meta.bottom_poc } else { meta.top_poc },
                        poc: if *is_bot { meta.bottom_poc } else { meta.top_poc },
                        is_ref: true,
                        ref_top: !*is_bot,
                        ref_bottom: *is_bot,
                        col_blocks: col_blocks.clone(),
                        interlaced: true,
                    };
                    self.update_dpb(entry, &sps, &meta);
                }
                last_meta = Some(meta);
            }
            let meta = last_meta.ok_or("no field decoded")?;
            if groups.len() == 1 && !restored_pending {
                // Single-field sample: duplicate field lines to yield a valid frame immediately AND save pending for partner.
                let is_bot = groups[0].0;
                self.pending_field = Some(PendingField {
                    coded_w,
                    coded_h,
                    y: out_y.clone(),
                    u: out_u.clone(),
                    v: out_v.clone(),
                    col_blocks: col_blocks.clone(),
                    frame_num: meta.frame_num,
                    first_poc: if is_bot { bottom_poc } else { top_poc },
                    first_is_bottom: is_bot,
                    first_is_ref: meta.nal_ref_idc != 0,
                });
                if meta.nal_ref_idc != 0 {
                    let entry = DpbFrame {
                        coded_w,
                        coded_h,
                        y: out_y.clone(),
                        u: out_u.clone(),
                        v: out_v.clone(),
                        frame_num: meta.frame_num,
                        long_term_frame_idx: None,
                        top_poc,
                        bottom_poc,
                        poc: if is_bot { bottom_poc } else { top_poc },
                        is_ref: true,
                        ref_top: !is_bot,
                        ref_bottom: is_bot,
                        col_blocks,
                        interlaced: true,
                    };
                    self.update_dpb(entry, &sps, &meta);
                }
                // Copy decoded field into opposite lines so the preview frame isn't half grey.
                let src_par = usize::from(is_bot);
                let dst_par = 1 - src_par;
                for r in 0..coded_h / 2 {
                    let s = (2 * r + src_par) * coded_w;
                    let d = (2 * r + dst_par) * coded_w;
                    out_y.copy_within(s..s + coded_w, d);
                }
                for r in 0..coded_ch / 2 {
                    let s = (2 * r + src_par) * coded_cw;
                    let d = (2 * r + dst_par) * coded_cw;
                    out_u.copy_within(s..s + coded_cw, d);
                    out_v.copy_within(s..s + coded_cw, d);
                }
                self.last_decoded_poc = if is_bot { bottom_poc } else { top_poc };
                return Ok(crop_frame(&sps, &out_y, &out_u, &out_v));
            }

            if top_poc != bottom_poc {
                self.last_top_first = Some(top_poc < bottom_poc);
            }
            let poc = top_poc.min(bottom_poc);
            self.last_decoded_poc = poc;
            if meta.nal_ref_idc != 0 || first_ref {
                // Replace the provisional single-field DPB entry if present.
                if let Some(existing) = self
                    .dpb
                    .iter_mut()
                    .rev()
                    .find(|f| f.frame_num == meta.frame_num && (f.ref_top ^ f.ref_bottom))
                {
                    existing.y = out_y.clone();
                    existing.u = out_u.clone();
                    existing.v = out_v.clone();
                    existing.top_poc = top_poc;
                    existing.bottom_poc = bottom_poc;
                    existing.poc = poc;
                    existing.ref_top = true;
                    existing.ref_bottom = true;
                    existing.col_blocks = col_blocks;
                } else {
                    let entry = DpbFrame {
                        coded_w,
                        coded_h,
                        y: out_y.clone(),
                        u: out_u.clone(),
                        v: out_v.clone(),
                        frame_num: meta.frame_num,
                        long_term_frame_idx: if meta.is_idr && meta.idr_long_term {
                            Some(0)
                        } else {
                            None
                        },
                        top_poc,
                        bottom_poc,
                        poc,
                        is_ref: true,
                        ref_top: true,
                        ref_bottom: true,
                        col_blocks,
                        interlaced: true,
                    };
                    self.update_dpb(entry, &sps, &meta);
                }
            }
            Ok(crop_frame(&sps, &out_y, &out_u, &out_v))
        }
    }

    fn peek_slice_basics(&self, nal: &[u8]) -> Result<SliceBasics, String> {
        let rbsp = ebsp_to_rbsp(nal);
        let mut br = BitReader::new(&rbsp);
        let _first_mb = br.read_ue()?;
        let _slice_type = br.read_ue()?;
        let pps_id = br.read_ue()?;
        let pps = self
            .pps_map
            .get(&pps_id)
            .ok_or_else(|| format!("missing PPS {pps_id}"))?;
        let sps = self
            .sps_map
            .get(&pps.sps_id)
            .ok_or_else(|| format!("missing SPS {}", pps.sps_id))?;
        let _frame_num = br.read_bits(sps.frame_num_bits as u8)?;
        let mut field_pic_flag = false;
        let mut bottom_field_flag = false;
        if !sps.frame_mbs_only {
            field_pic_flag = br.read_bit()? != 0;
            if field_pic_flag {
                bottom_field_flag = br.read_bit()? != 0;
            }
        }
        Ok(SliceBasics {
            pps_id,
            field_pic_flag,
            bottom_field_flag,
        })
    }

    fn compute_poc(
        &mut self,
        sps: &Sps,
        is_idr: bool,
        nal_ref_idc: u8,
        frame_num: u32,
        field_pic: bool,
        bottom_field: bool,
        poc_lsb: u32,
        delta_poc_bottom: i32,
        delta_poc: [i32; 2],
    ) -> (i32, i32) {
        match sps.poc_type {
            0 => {
                let max_lsb = 1i32 << sps.poc_lsb_bits;
                let (prev_msb, prev_lsb) = if is_idr {
                    (0, 0)
                } else {
                    (self.prev_poc_msb, self.prev_poc_lsb as i32)
                };
                let lsb = poc_lsb as i32;
                let msb = if lsb < prev_lsb && (prev_lsb - lsb) >= (max_lsb / 2) {
                    prev_msb + max_lsb
                } else if lsb > prev_lsb && (lsb - prev_lsb) > (max_lsb / 2) {
                    prev_msb - max_lsb
                } else {
                    prev_msb
                };
                let top_poc = msb + lsb;
                let bottom_poc = if !field_pic {
                    top_poc + delta_poc_bottom
                } else {
                    top_poc
                };
                if nal_ref_idc != 0 {
                    self.prev_poc_msb = msb;
                    self.prev_poc_lsb = poc_lsb;
                }
                (top_poc, bottom_poc)
            }
            1 => {
                let max_fn = 1i32 << sps.frame_num_bits;
                let offset = if is_idr {
                    0
                } else if frame_num < self.prev_frame_num {
                    self.frame_num_offset + max_fn
                } else {
                    self.frame_num_offset
                };
                let abs_frame_num = if !sps.offset_for_ref_frame.is_empty() {
                    let mut a = offset + frame_num as i32;
                    if nal_ref_idc == 0 && a > 0 {
                        a -= 1;
                    }
                    a
                } else {
                    0
                };
                let mut expected = 0i32;
                if abs_frame_num > 0 && !sps.offset_for_ref_frame.is_empty() {
                    let cycle = sps.offset_for_ref_frame.len() as i32;
                    let cycle_sum: i32 = sps.offset_for_ref_frame.iter().sum();
                    let idx = (abs_frame_num - 1) / cycle;
                    let in_cycle = ((abs_frame_num - 1) % cycle) as usize;
                    expected = idx * cycle_sum;
                    for &off in &sps.offset_for_ref_frame[..=in_cycle] {
                        expected += off;
                    }
                }
                if nal_ref_idc == 0 {
                    expected += sps.offset_for_non_ref_pic;
                }
                let (top_poc, bottom_poc) = if !field_pic {
                    let top = expected + delta_poc[0];
                    (top, top + sps.offset_for_top_to_bottom_field + delta_poc[1])
                } else if !bottom_field {
                    (expected + delta_poc[0], expected + delta_poc[0])
                } else {
                    let b = expected + sps.offset_for_top_to_bottom_field + delta_poc[0];
                    (b, b)
                };
                self.frame_num_offset = offset;
                self.prev_frame_num = frame_num;
                (top_poc, bottom_poc)
            }
            _ => {
                let max_fn = 1i32 << sps.frame_num_bits;
                let offset = if is_idr {
                    0
                } else if frame_num < self.prev_frame_num {
                    self.frame_num_offset + max_fn
                } else {
                    self.frame_num_offset
                };
                let temp = if is_idr {
                    0
                } else if nal_ref_idc == 0 {
                    2 * (offset + frame_num as i32) - 1
                } else {
                    2 * (offset + frame_num as i32)
                };
                self.frame_num_offset = offset;
                self.prev_frame_num = frame_num;
                (temp, temp)
            }
        }
    }

    fn build_ref_lists(
        &self,
        sps: &Sps,
        slice_type: u32,
        cur_frame_num: u32,
        cur_poc: i32,
        field_pic: bool,
        bottom_field: bool,
        rplm_l0: &[(u32, u32)],
        rplm_l1: &[(u32, u32)],
        num_l0: usize,
        num_l1: usize,
    ) -> (Vec<RefPic>, Vec<RefPic>) {
        if slice_type == 2 || slice_type == 4 {
            return (Vec::new(), Vec::new());
        }
        let max_fn = 1i32 << sps.frame_num_bits;
        let frame_num_wrap = |f: &DpbFrame| -> i32 {
            let fn_i = f.frame_num as i32;
            if fn_i > cur_frame_num as i32 {
                fn_i - max_fn
            } else {
                fn_i
            }
        };

        // Collect short-term and long-term frame references.
        let mut st_frames: Vec<(usize, i32, i32)> = Vec::new();
        let mut lt_frames: Vec<(usize, u32, i32)> = Vec::new();
        for (i, f) in self.dpb.iter().enumerate() {
            if !f.is_ref {
                continue;
            }
            if let Some(lt) = f.long_term_frame_idx {
                lt_frames.push((i, lt, f.poc));
            } else {
                st_frames.push((i, frame_num_wrap(f), f.poc));
            }
        }
        lt_frames.sort_by_key(|&(_, lt, _)| lt);

        let build_field_list = |ordered_frames: &[(usize, bool)]| -> Vec<RefPic> {
            let cur_par = u8::from(bottom_field);
            let mut same_par = Vec::new();
            let mut opp_par = Vec::new();
            for &(idx, is_lt) in ordered_frames {
                let f = &self.dpb[idx];
                if cur_par == 0 {
                    if f.ref_top {
                        same_par.push(RefPic { dpb_idx: idx, field_parity: Some(0), poc: f.top_poc, is_long_term: is_lt });
                    }
                    if f.ref_bottom {
                        opp_par.push(RefPic { dpb_idx: idx, field_parity: Some(1), poc: f.bottom_poc, is_long_term: is_lt });
                    }
                } else {
                    if f.ref_bottom {
                        same_par.push(RefPic { dpb_idx: idx, field_parity: Some(1), poc: f.bottom_poc, is_long_term: is_lt });
                    }
                    if f.ref_top {
                        opp_par.push(RefPic { dpb_idx: idx, field_parity: Some(0), poc: f.top_poc, is_long_term: is_lt });
                    }
                }
            }
            // ITU-T H.264 §8.2.4.2.5: alternate same-parity and opposite-parity fields.
            let mut out = Vec::with_capacity(same_par.len() + opp_par.len());
            let mut si = 0;
            let mut oi = 0;
            while si < same_par.len() || oi < opp_par.len() {
                if si < same_par.len() {
                    out.push(same_par[si]);
                    si += 1;
                }
                if oi < opp_par.len() {
                    out.push(opp_par[oi]);
                    oi += 1;
                }
            }
            out
        };

        let mut list0: Vec<RefPic> = Vec::new();
        let mut list1: Vec<RefPic> = Vec::new();

        if slice_type == 0 {
            // P-slice: descending PicNum / FrameNumWrap, then ascending LongTermFrameIdx.
            st_frames.sort_by(|a, b| b.1.cmp(&a.1));
            if !field_pic {
                for &(idx, _, poc) in &st_frames {
                    list0.push(RefPic { dpb_idx: idx, field_parity: None, poc, is_long_term: false });
                }
                for &(idx, _, poc) in &lt_frames {
                    list0.push(RefPic { dpb_idx: idx, field_parity: None, poc, is_long_term: true });
                }
            } else {
                let st_ord: Vec<(usize, bool)> = st_frames.iter().map(|&(i, _, _)| (i, false)).collect();
                let lt_ord: Vec<(usize, bool)> = lt_frames.iter().map(|&(i, _, _)| (i, true)).collect();
                list0.extend(build_field_list(&st_ord));
                list0.extend(build_field_list(&lt_ord));
            }
        } else {
            // B-slice: L0 = past (poc < cur) desc, then future (poc >= cur) asc, then LT asc.
            let mut past: Vec<(usize, i32)> = st_frames
                .iter()
                .filter(|&&(_, _, poc)| poc < cur_poc)
                .map(|&(i, _, poc)| (i, poc))
                .collect();
            let mut future: Vec<(usize, i32)> = st_frames
                .iter()
                .filter(|&&(_, _, poc)| poc >= cur_poc)
                .map(|&(i, _, poc)| (i, poc))
                .collect();
            past.sort_by(|a, b| b.1.cmp(&a.1));
            future.sort_by(|a, b| a.1.cmp(&b.1));
            if !field_pic {
                for &(idx, poc) in past.iter().chain(future.iter()) {
                    list0.push(RefPic { dpb_idx: idx, field_parity: None, poc, is_long_term: false });
                }
                for &(idx, _, poc) in &lt_frames {
                    list0.push(RefPic { dpb_idx: idx, field_parity: None, poc, is_long_term: true });
                }
                for &(idx, poc) in future.iter().chain(past.iter()) {
                    list1.push(RefPic { dpb_idx: idx, field_parity: None, poc, is_long_term: false });
                }
                for &(idx, _, poc) in &lt_frames {
                    list1.push(RefPic { dpb_idx: idx, field_parity: None, poc, is_long_term: true });
                }
            } else {
                let l0_st: Vec<(usize, bool)> = past.iter().chain(future.iter()).map(|&(i, _)| (i, false)).collect();
                let l1_st: Vec<(usize, bool)> = future.iter().chain(past.iter()).map(|&(i, _)| (i, false)).collect();
                let lt_ord: Vec<(usize, bool)> = lt_frames.iter().map(|&(i, _, _)| (i, true)).collect();
                list0.extend(build_field_list(&l0_st));
                list0.extend(build_field_list(&lt_ord));
                list1.extend(build_field_list(&l1_st));
                list1.extend(build_field_list(&lt_ord));
            }
            if list1.len() > 1
                && list1.len() == list0.len()
                && list0
                    .iter()
                    .zip(list1.iter())
                    .all(|(a, b)| a.dpb_idx == b.dpb_idx && a.field_parity == b.field_parity)
            {
                list1.swap(0, 1);
            }
        }

        // Apply RPLM (ITU-T H.264 §8.2.4.3).
        let apply_rplm = |list: &mut Vec<RefPic>, ops: &[(u32, u32)], target_len: usize| {
            if ops.is_empty() {
                return;
            }
            let max_pic_num = if field_pic { max_fn * 2 } else { max_fn };
            let mut pic_num_pred = if field_pic {
                2 * cur_frame_num as i32 + 1
            } else {
                cur_frame_num as i32
            };
            let mut ref_idx_lx = 0usize;
            for &(idc, val) in ops {
                let found: Option<RefPic> = match idc {
                    0 | 1 => {
                        let diff = val as i32 + 1;
                        let pn = if idc == 0 {
                            let mut t = pic_num_pred - diff;
                            if t < 0 {
                                t += max_pic_num;
                            }
                            t
                        } else {
                            let mut t = pic_num_pred + diff;
                            if t >= max_pic_num {
                                t -= max_pic_num;
                            }
                            t
                        };
                        pic_num_pred = pn;
                        let target_pn = if pn > if field_pic { 2 * cur_frame_num as i32 + 1 } else { cur_frame_num as i32 } {
                            pn - max_pic_num
                        } else {
                            pn
                        };
                        if !field_pic {
                            self.dpb
                                .iter()
                                .enumerate()
                                .find(|(_, f)| {
                                    f.is_ref
                                        && f.long_term_frame_idx.is_none()
                                        && frame_num_wrap(f) == target_pn
                                })
                                .map(|(i, f)| RefPic {
                                    dpb_idx: i,
                                    field_parity: None,
                                    poc: f.poc,
                                    is_long_term: false,
                                })
                        } else {
                            let same_par = (target_pn & 1) != 0;
                            let fn_wrap = target_pn >> 1;
                            let par = if same_par {
                                u8::from(bottom_field)
                            } else {
                                1 - u8::from(bottom_field)
                            };
                            self.dpb
                                .iter()
                                .enumerate()
                                .find(|(_, f)| {
                                    f.is_ref
                                        && f.long_term_frame_idx.is_none()
                                        && frame_num_wrap(f) == fn_wrap
                                })
                                .map(|(i, f)| RefPic {
                                    dpb_idx: i,
                                    field_parity: Some(par),
                                    poc: if par == 0 { f.top_poc } else { f.bottom_poc },
                                    is_long_term: false,
                                })
                        }
                    }
                    2 => {
                        if !field_pic {
                            self.dpb
                                .iter()
                                .enumerate()
                                .find(|(_, f)| f.is_ref && f.long_term_frame_idx == Some(val))
                                .map(|(i, f)| RefPic {
                                    dpb_idx: i,
                                    field_parity: None,
                                    poc: f.poc,
                                    is_long_term: true,
                                })
                        } else {
                            let same_par = (val & 1) != 0;
                            let lt_idx = val >> 1;
                            let par = if same_par {
                                u8::from(bottom_field)
                            } else {
                                1 - u8::from(bottom_field)
                            };
                            self.dpb
                                .iter()
                                .enumerate()
                                .find(|(_, f)| f.is_ref && f.long_term_frame_idx == Some(lt_idx))
                                .map(|(i, f)| RefPic {
                                    dpb_idx: i,
                                    field_parity: Some(par),
                                    poc: if par == 0 { f.top_poc } else { f.bottom_poc },
                                    is_long_term: true,
                                })
                        }
                    }
                    _ => None,
                };
                if let Some(rp) = found {
                    if let Some(existing) = list
                        .iter()
                        .skip(ref_idx_lx)
                        .position(|e| e.dpb_idx == rp.dpb_idx && e.field_parity == rp.field_parity)
                    {
                        list.remove(ref_idx_lx + existing);
                    }
                    let pos = ref_idx_lx.min(list.len());
                    list.insert(pos, rp);
                    ref_idx_lx += 1;
                }
            }
            if list.len() > target_len && target_len > 0 {
                list.truncate(target_len);
            }
        };

        apply_rplm(&mut list0, rplm_l0, num_l0);
        apply_rplm(&mut list1, rplm_l1, num_l1);

        if list0.len() > num_l0 && num_l0 > 0 {
            list0.truncate(num_l0);
        }
        if list1.len() > num_l1 && num_l1 > 0 {
            list1.truncate(num_l1);
        }
        (list0, list1)
    }

    fn update_dpb(&mut self, mut entry: DpbFrame, sps: &Sps, meta: &SliceMeta) {
        if meta.is_idr {
            self.dpb.clear();
            self.dpb.push(entry);
            return;
        }
        let max_fn = 1i32 << sps.frame_num_bits;
        if !meta.mmco.is_empty() {
            for op in &meta.mmco {
                match *op {
                    MmcoOp::UnmarkShortTerm(diff) => {
                        let target = (meta.frame_num as i32 - diff as i32 - 1).rem_euclid(max_fn) as u32;
                        for f in &mut self.dpb {
                            if f.long_term_frame_idx.is_none() && f.frame_num == target {
                                f.is_ref = false;
                            }
                        }
                    }
                    MmcoOp::UnmarkLongTerm(lt_pn) => {
                        for f in &mut self.dpb {
                            if f.long_term_frame_idx == Some(lt_pn) {
                                f.is_ref = false;
                            }
                        }
                    }
                    MmcoOp::AssignLongTerm(diff, lt_idx) => {
                        let target = (meta.frame_num as i32 - diff as i32 - 1).rem_euclid(max_fn) as u32;
                        for f in &mut self.dpb {
                            if f.long_term_frame_idx == Some(lt_idx) {
                                f.is_ref = false;
                            }
                        }
                        for f in &mut self.dpb {
                            if f.long_term_frame_idx.is_none() && f.frame_num == target {
                                f.long_term_frame_idx = Some(lt_idx);
                            }
                        }
                    }
                    MmcoOp::MaxLongTerm(max_plus1) => {
                        for f in &mut self.dpb {
                            if let Some(lt) = f.long_term_frame_idx {
                                if max_plus1 == 0 || lt >= max_plus1 {
                                    f.is_ref = false;
                                }
                            }
                        }
                    }
                    MmcoOp::UnmarkAll => {
                        for f in &mut self.dpb {
                            f.is_ref = false;
                        }
                    }
                    MmcoOp::MarkCurrentLongTerm(lt_idx) => {
                        for f in &mut self.dpb {
                            if f.long_term_frame_idx == Some(lt_idx) {
                                f.is_ref = false;
                            }
                        }
                        entry.long_term_frame_idx = Some(lt_idx);
                    }
                }
            }
            self.dpb.retain(|f| f.is_ref);
        }
        // Sliding window eviction if full
        let limit = sps.max_num_ref_frames.max(1);
        while self.dpb.len() >= limit {
            if let Some(pos) = self.dpb.iter().position(|f| f.long_term_frame_idx.is_none()) {
                self.dpb.remove(pos);
            } else {
                self.dpb.remove(0);
            }
        }
        self.dpb.push(entry);
    }

    fn fill_col_blocks(
        &self,
        mbs: &[MbState],
        ref_l0: &[RefPic],
        nav: &GridNav,
        bottom_field: bool,
        w4: usize,
        col_blocks: &mut [ColBlock],
    ) {
        let total = mbs.len();
        for addr in 0..total {
            let mb = &mbs[addr];
            if !mb.decoded {
                continue;
            }
            let (sr, step, bx, by) = nav.luma_origin(addr, mb.is_field, bottom_field);
            let bx4_base = bx / 4;
            for blk_y in 0..4 {
                for blk_x in 0..4 {
                    let b = blk_y * 4 + blk_x;
                    let r0 = mb.ref_l0[b];
                    let poc0 = if r0 >= 0 {
                        let ri = if mb.is_field && !nav.field_pic {
                            (r0 as usize) / 2
                        } else {
                            r0 as usize
                        };
                        ref_l0.get(ri).map(|r| r.poc).unwrap_or(0)
                    } else {
                        0
                    };
                    let cb = ColBlock {
                        ref_poc_l0: poc0,
                        ref_idx_l0: r0,
                        mv_l0: (
                            mb.mv_l0[b].0.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                            mb.mv_l0[b].1.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                        ),
                        ref_idx_l1: mb.ref_l1[b],
                        mv_l1: (
                            mb.mv_l1[b].0.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                            mb.mv_l1[b].1.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                        ),
                        is_field: mb.is_field,
                    };
                    if step == 1 {
                        let gy = by / 4 + blk_y;
                        let gx = bx4_base + blk_x;
                        if let Some(slot) = col_blocks.get_mut(gy * w4 + gx) {
                            *slot = cb;
                        }
                    } else {
                        // Field MB occupies 2 vertical 4x4 rows in frame coordinates.
                        let fy = sr + (by + blk_y * 4) * 2;
                        let gy = fy / 4;
                        let gx = bx4_base + blk_x;
                        if let Some(slot) = col_blocks.get_mut(gy * w4 + gx) {
                            *slot = cb;
                        }
                        if let Some(slot) = col_blocks.get_mut((gy + 1) * w4 + gx) {
                            *slot = cb;
                        }
                    }
                }
            }
        }
    }

    fn decode_slice_into(
        &mut self,
        nal: &[u8],
        slice_id: u32,
        mbs: &mut [MbState],
        out_y: &mut [u8],
        out_u: &mut [u8],
        out_v: &mut [u8],
    ) -> Result<SliceMeta, String> {
        let is_idr = (nal[0] & 0x1F) == 5;
        let nal_ref_idc = nal[0] >> 5;
        let rbsp = ebsp_to_rbsp(nal);
        let mut br = BitReader::new(&rbsp);

        let first_mb_in_slice = br.read_ue()? as usize;
        let slice_type = br.read_ue()? % 5;
        let pps_id = br.read_ue()?;
        let pps = self
            .pps_map
            .get(&pps_id)
            .cloned()
            .ok_or_else(|| format!("missing PPS {pps_id}"))?;
        let sps = self
            .sps_map
            .get(&pps.sps_id)
            .cloned()
            .ok_or_else(|| format!("missing SPS {}", pps.sps_id))?;

        let frame_num = br.read_bits(sps.frame_num_bits as u8)?;
        let mut field_pic_flag = false;
        let mut bottom_field_flag = false;
        if !sps.frame_mbs_only {
            field_pic_flag = br.read_bit()? != 0;
            if field_pic_flag {
                bottom_field_flag = br.read_bit()? != 0;
            }
        }
        if is_idr {
            let _idr_pic_id = br.read_ue()?;
        }
        let mut poc_lsb = 0u32;
        let mut delta_poc_bottom = 0i32;
        let mut delta_poc = [0i32; 2];
        if sps.poc_type == 0 {
            poc_lsb = br.read_bits(sps.poc_lsb_bits as u8)?;
            if pps.bottom_field_pic_order_in_frame_present && !field_pic_flag {
                delta_poc_bottom = br.read_se()?;
            }
        } else if sps.poc_type == 1 && !sps.delta_pic_order_always_zero {
            delta_poc[0] = br.read_se()?;
            if pps.bottom_field_pic_order_in_frame_present && !field_pic_flag {
                delta_poc[1] = br.read_se()?;
            }
        }
        if pps.redundant_pic_cnt_present {
            let _redundant_pic_cnt = br.read_ue()?;
        }
        let mut direct_spatial = true;
        if slice_type == 1 {
            direct_spatial = br.read_bit()? != 0;
        }
        let mut num_ref_l0_minus1 = pps.num_ref_l0_default_minus1;
        let mut num_ref_l1_minus1 = pps.num_ref_l1_default_minus1;
        if slice_type == 0 || slice_type == 1 || slice_type == 3 {
            let override_flag = br.read_bit()?;
            if override_flag != 0 {
                num_ref_l0_minus1 = br.read_ue()?.min(31);
                if slice_type == 1 {
                    num_ref_l1_minus1 = br.read_ue()?.min(31);
                }
            }
        }

        // ref_pic_list_modification()
        let mut rplm_l0 = Vec::new();
        let mut rplm_l1 = Vec::new();
        if slice_type != 2 && slice_type != 4 {
            if br.read_bit()? != 0 {
                loop {
                    let idc = br.read_ue()?;
                    if idc == 3 {
                        break;
                    }
                    let val = br.read_ue()?;
                    rplm_l0.push((idc, val));
                    if rplm_l0.len() > 64 {
                        return Err("malformed AVC RPLM L0".into());
                    }
                }
            }
            if slice_type == 1 && br.read_bit()? != 0 {
                loop {
                    let idc = br.read_ue()?;
                    if idc == 3 {
                        break;
                    }
                    let val = br.read_ue()?;
                    rplm_l1.push((idc, val));
                    if rplm_l1.len() > 64 {
                        return Err("malformed AVC RPLM L1".into());
                    }
                }
            }
        }

        // pred_weight_table()
        let mut weights = WeightTable::default();
        if (pps.weighted_pred_flag && (slice_type == 0 || slice_type == 3))
            || (pps.weighted_bipred_idc == 1 && slice_type == 1)
        {
            weights.explicit = true;
            weights.luma_denom = br.read_ue()?.min(7);
            weights.chroma_denom = br.read_ue()?.min(7);
            let def_lw = 1i32 << weights.luma_denom;
            let def_cw = 1i32 << weights.chroma_denom;
            let mut read_list = |count: usize| -> Result<Vec<WeightEntry>, String> {
                let mut list = Vec::with_capacity(count);
                for _ in 0..count {
                    let mut e = WeightEntry {
                        luma_w: def_lw,
                        luma_o: 0,
                        cb_w: def_cw,
                        cb_o: 0,
                        cr_w: def_cw,
                        cr_o: 0,
                    };
                    if br.read_bit()? != 0 {
                        e.luma_w = br.read_se()?;
                        e.luma_o = br.read_se()?;
                    }
                    if br.read_bit()? != 0 {
                        e.cb_w = br.read_se()?;
                        e.cb_o = br.read_se()?;
                        e.cr_w = br.read_se()?;
                        e.cr_o = br.read_se()?;
                    }
                    list.push(e);
                }
                Ok(list)
            };
            weights.l0 = read_list(num_ref_l0_minus1 as usize + 1)?;
            if slice_type == 1 {
                weights.l1 = read_list(num_ref_l1_minus1 as usize + 1)?;
            }
        }

        // dec_ref_pic_marking()
        let mut idr_long_term = false;
        let mut mmco = Vec::new();
        if nal_ref_idc != 0 {
            if is_idr {
                let _no_out = br.read_bit()?;
                idr_long_term = br.read_bit()? != 0;
            } else if br.read_bit()? != 0 {
                loop {
                    let op = br.read_ue()?;
                    match op {
                        0 => break,
                        1 => mmco.push(MmcoOp::UnmarkShortTerm(br.read_ue()?)),
                        2 => mmco.push(MmcoOp::UnmarkLongTerm(br.read_ue()?)),
                        3 => {
                            let d = br.read_ue()?;
                            let l = br.read_ue()?;
                            mmco.push(MmcoOp::AssignLongTerm(d, l));
                        }
                        4 => mmco.push(MmcoOp::MaxLongTerm(br.read_ue()?)),
                        5 => mmco.push(MmcoOp::UnmarkAll),
                        6 => mmco.push(MmcoOp::MarkCurrentLongTerm(br.read_ue()?)),
                        _ => return Err(format!("invalid AVC MMCO op {op}")),
                    }
                    if mmco.len() > 64 {
                        return Err("malformed AVC MMCO".into());
                    }
                }
            }
        }

        if pps.entropy_coding_mode_flag && slice_type != 2 && slice_type != 4 {
            let _cabac_init_idc = br.read_ue()?;
        }
        let slice_qp = (26 + pps.pic_init_qp_minus26 + br.read_se()?).rem_euclid(52) as u8;
        if slice_type == 3 || slice_type == 4 {
            if slice_type == 3 {
                let _sp_for_switch = br.read_bit()?;
            }
            let _slice_qs_delta = br.read_se()?;
        }
        let (deblock_idc, alpha_off, beta_off) = if pps.deblocking_filter_control_present {
            let idc = br.read_ue()?;
            if idc != 1 {
                (idc, br.read_se()? * 2, br.read_se()? * 2)
            } else {
                (idc, 0, 0)
            }
        } else {
            (0, 0, 0)
        };

        let (top_poc, bottom_poc) = self.compute_poc(
            &sps,
            is_idr,
            nal_ref_idc,
            frame_num,
            field_pic_flag,
            bottom_field_flag,
            poc_lsb,
            delta_poc_bottom,
            delta_poc,
        );
        let cur_poc = if field_pic_flag && bottom_field_flag {
            bottom_poc
        } else if field_pic_flag {
            top_poc
        } else {
            top_poc.min(bottom_poc)
        };

        let (ref_l0, ref_l1) = self.build_ref_lists(
            &sps,
            slice_type,
            frame_num,
            cur_poc,
            field_pic_flag,
            bottom_field_flag,
            &rplm_l0,
            &rplm_l1,
            num_ref_l0_minus1 as usize + 1,
            num_ref_l1_minus1 as usize + 1,
        );

        let mbaff = !sps.frame_mbs_only && sps.mb_adaptive_frame_field && !field_pic_flag;
        let nav = GridNav {
            mb_w: sps.mb_w,
            mb_h: if field_pic_flag { sps.mb_h / 2 } else { sps.mb_h },
            mbaff,
            field_pic: field_pic_flag,
        };
        let scaling = if pps.pic_scaling_present {
            pps.scaling.clone()
        } else {
            sps.scaling.clone()
        };

        let mut sctx = SliceCtx {
            sps: &sps,
            pps: &pps,
            scaling: &scaling,
            nav: &nav,
            dpb: &self.dpb,
            ref_l0: &ref_l0,
            ref_l1: &ref_l1,
            weights: &weights,
            slice_type,
            slice_id,
            cur_poc,
            top_poc,
            bottom_poc,
            direct_spatial,
            bottom_field_flag,
            num_ref_l0_minus1,
            num_ref_l1_minus1,
            coded_w: sps.mb_w * 16,
            coded_h: sps.mb_h * 16,
            cur_qp: slice_qp,
            prev_qp_delta_nz: false,
            mbs,
            out_y,
            out_u,
            out_v,
        };

        let start_addr = if mbaff {
            first_mb_in_slice * 2
        } else {
            first_mb_in_slice
        };
        if start_addr >= sctx.mbs.len() {
            return Err("first_mb_in_slice out of bounds".into());
        }

        if pps.entropy_coding_mode_flag {
            let byte_pos = (br.bit_pos + 7) / 8;
            let cabac_bytes = rbsp.get(byte_pos..).unwrap_or(&[]);
            let mut cabac = CabacDecoder::new(cabac_bytes);
            let stype = match slice_type {
                2 => CabacSliceType::I,
                1 => CabacSliceType::B,
                _ => CabacSliceType::P,
            };
            let mut ctx = init_cabac_contexts(stype, slice_qp);
            sctx.decode_slice_cabac(&mut cabac, &mut ctx, start_addr)?;
        } else {
            sctx.decode_slice_cavlc(&mut br, start_addr)?;
        }

        Ok(SliceMeta {
            is_idr,
            nal_ref_idc,
            frame_num,
            top_poc,
            bottom_poc,
            deblock_idc,
            alpha_off,
            beta_off,
            idr_long_term,
            mmco,
            ref_l0,
        })
    }
}

struct SliceBasics {
    pps_id: u32,
    field_pic_flag: bool,
    bottom_field_flag: bool,
}

#[derive(Clone, Copy)]
enum MmcoOp {
    UnmarkShortTerm(u32),
    UnmarkLongTerm(u32),
    AssignLongTerm(u32, u32),
    MaxLongTerm(u32),
    UnmarkAll,
    MarkCurrentLongTerm(u32),
}

struct SliceMeta {
    is_idr: bool,
    nal_ref_idc: u8,
    frame_num: u32,
    top_poc: i32,
    bottom_poc: i32,
    deblock_idc: u32,
    alpha_off: i32,
    beta_off: i32,
    idr_long_term: bool,
    mmco: Vec<MmcoOp>,
    ref_l0: Vec<RefPic>,
}

struct SliceCtx<'a> {
    sps: &'a Sps,
    pps: &'a Pps,
    scaling: &'a ScalingLists,
    nav: &'a GridNav,
    dpb: &'a [DpbFrame],
    ref_l0: &'a [RefPic],
    ref_l1: &'a [RefPic],
    weights: &'a WeightTable,
    slice_type: u32,
    slice_id: u32,
    cur_poc: i32,
    top_poc: i32,
    bottom_poc: i32,
    direct_spatial: bool,
    bottom_field_flag: bool,
    num_ref_l0_minus1: u32,
    num_ref_l1_minus1: u32,
    coded_w: usize,
    coded_h: usize,
    cur_qp: u8,
    prev_qp_delta_nz: bool,
    mbs: &'a mut [MbState],
    out_y: &'a mut [u8],
    out_u: &'a mut [u8],
    out_v: &'a mut [u8],
}

impl<'a> SliceCtx<'a> {
    #[inline]
    fn active_ref_max(&self, is_field_mb: bool, list: usize) -> u32 {
        let base = if list == 0 {
            self.num_ref_l0_minus1
        } else {
            self.num_ref_l1_minus1
        };
        if self.nav.mbaff && is_field_mb {
            2 * (base + 1) - 1
        } else {
            base
        }
    }

    fn resolve_ref_pic(&self, list: usize, ref_idx: u8, is_field_mb: bool, cur_bot: bool) -> Option<RefPic> {
        let refs = if list == 0 { self.ref_l0 } else { self.ref_l1 };
        if refs.is_empty() {
            return None;
        }
        if self.nav.mbaff && is_field_mb {
            let fidx = (ref_idx as usize) >> 1;
            let same_par = (ref_idx & 1) == 0;
            let par = if same_par { u8::from(cur_bot) } else { 1 - u8::from(cur_bot) };
            let base = *refs.get(fidx).or_else(|| refs.last())?;
            let f = self.dpb.get(base.dpb_idx)?;
            Some(RefPic {
                dpb_idx: base.dpb_idx,
                field_parity: Some(par),
                poc: if par == 0 { f.top_poc } else { f.bottom_poc },
                is_long_term: base.is_long_term,
            })
        } else {
            refs.get(ref_idx as usize).or_else(|| refs.last()).copied()
        }
    }

    fn mb_poc(&self, addr: usize) -> i32 {
        if self.nav.mbaff && self.mbs[addr].is_field {
            if (addr & 1) == 0 { self.top_poc } else { self.bottom_poc }
        } else {
            self.cur_poc
        }
    }

    fn mb_cur_parity(&self, addr: usize) -> Option<u8> {
        if self.nav.field_pic {
            Some(u8::from(self.bottom_field_flag))
        } else if self.nav.mbaff && self.mbs[addr].is_field {
            Some((addr & 1) as u8)
        } else {
            None
        }
    }

    /// Scale neighbor ref_idx and MV vertical component across frame/field boundary in MBAFF (§8.4.1.3.1).
    fn scale_neighbor_mv(
        &self,
        cur_field: bool,
        nb_field: bool,
        nb_ref: i8,
        nb_mv: (i32, i32),
    ) -> (i8, (i32, i32)) {
        if !self.nav.mbaff || cur_field == nb_field || nb_ref < 0 {
            (nb_ref, nb_mv)
        } else if cur_field && !nb_field {
            (nb_ref.saturating_mul(2), (nb_mv.0, nb_mv.1 / 2))
        } else {
            (nb_ref >> 1, (nb_mv.0, nb_mv.1.saturating_mul(2)))
        }
    }

    /// ITU-T H.264 §8.4.1.3.1: motion vector prediction for partition `(bx4, by4, pw, ph)`.
    fn predict_mv(
        &self,
        addr: usize,
        bx4: usize,
        by4: usize,
        pw: usize,
        ph: usize,
        list: usize,
        target_ref: i8,
        is_p_skip: bool,
    ) -> (i32, i32) {
        let cur_field = self.mbs[addr].is_field;
        let query = |dx: i32, dy: i32| -> Option<(i8, (i32, i32))> {
            let (na, nx, ny) = self.nav.block_neighbor(addr, bx4, by4, dx, dy, self.mbs)?;
            let nb = &self.mbs[na];
            if nb.is_intra {
                return Some((-1, (0, 0)));
            }
            let b = ny * 4 + nx;
            let (r, mv) = if list == 0 {
                (nb.ref_l0[b], nb.mv_l0[b])
            } else {
                (nb.ref_l1[b], nb.mv_l1[b])
            };
            // Inside the same MB, check if this block hasn't been filled yet (top-right in Z-order).
            if na == addr && (ny > by4 || (ny == by4 && nx >= bx4)) {
                return None;
            }
            // Also check Z-order within MB: sub-MB (2,0) is decoded before (0,2), and (1,0) before (0,1).
            if na == addr {
                let cur_z = ((by4 & 2) << 1) | (bx4 & 2) | ((by4 & 1) << 1) | (bx4 & 1);
                let nb_z = ((ny & 2) << 1) | (nx & 2) | ((ny & 1) << 1) | (nx & 1);
                // Recompute exact 4x4 Z-order index:
                let z = |x: usize, y: usize| ((y >> 1) * 2 + (x >> 1)) * 4 + (y & 1) * 2 + (x & 1);
                if z(nx, ny) >= z(bx4, by4) {
                    let _ = (cur_z, nb_z);
                    return None;
                }
            }
            Some(self.scale_neighbor_mv(cur_field, nb.is_field, r, mv))
        };

        let a = query(-1, 0);
        let b = query(0, -1);
        let c = query(pw as i32, -1).or_else(|| query(-1, -1));

        if is_p_skip {
            let zero_a = match a {
                None => true,
                Some((r, mv)) => r == 0 && mv == (0, 0),
            };
            let zero_b = match b {
                None => true,
                Some((r, mv)) => r == 0 && mv == (0, 0),
            };
            if zero_a || zero_b {
                return (0, 0);
            }
        }

        // Directional shortcuts for 16x8 and 8x16 (not P_Skip).
        if !is_p_skip {
            if pw == 4 && ph == 2 {
                if by4 == 0 {
                    if let Some((r, mv)) = b {
                        if r == target_ref {
                            return mv;
                        }
                    }
                } else if let Some((r, mv)) = a {
                    if r == target_ref {
                        return mv;
                    }
                }
            } else if pw == 2 && ph == 4 {
                if bx4 == 0 {
                    if let Some((r, mv)) = a {
                        if r == target_ref {
                            return mv;
                        }
                    }
                } else if let Some((r, mv)) = c {
                    if r == target_ref {
                        return mv;
                    }
                }
            }
        }

        if b.is_none() && c.is_none() {
            if let Some((_, mv)) = a {
                return mv;
            }
            return (0, 0);
        }

        let ma = a.is_some_and(|(r, _)| r == target_ref);
        let mb_m = b.is_some_and(|(r, _)| r == target_ref);
        let mc = c.is_some_and(|(r, _)| r == target_ref);
        if usize::from(ma) + usize::from(mb_m) + usize::from(mc) == 1 {
            if ma {
                return a.unwrap().1;
            }
            if mb_m {
                return b.unwrap().1;
            }
            return c.unwrap().1;
        }
        let va = a.map(|(_, m)| m).unwrap_or((0, 0));
        let vb = b.map(|(_, m)| m).unwrap_or((0, 0));
        let vc = c.map(|(_, m)| m).unwrap_or((0, 0));
        (median3(va.0, vb.0, vc.0), median3(va.1, vb.1, vc.1))
    }

    /// Derive B_Direct / B_Skip motion vectors for one 8x8 sub-MB (or all 4 for 16x16).
    fn derive_direct_sub_mb(&mut self, addr: usize, sub: usize) {
        let sx = (sub % 2) * 2;
        let sy = (sub / 2) * 2;
        let cur_field = self.mbs[addr].is_field;
        let col_frame = self.ref_l1.first().and_then(|r| self.dpb.get(r.dpb_idx));

        let read_col = |bx4: usize, by4: usize| -> ColBlock {
            let Some(cf) = col_frame else {
                return ColBlock::default();
            };
            let w4 = cf.coded_w / 4;
            let h4 = cf.coded_h / 4;
            let (sr, step, bx, by) = self.nav.luma_origin(addr, cur_field, self.bottom_field_flag);
            let gx = (bx / 4 + bx4).min(w4.saturating_sub(1));
            let gy = if step == 1 {
                by / 4 + by4
            } else {
                (sr + (by + by4 * 4) * 2) / 4
            }
            .min(h4.saturating_sub(1));
            cf.col_blocks.get(gy * w4 + gx).copied().unwrap_or_default()
        };

        if self.direct_spatial {
            // ITU-T H.264 §8.4.1.2.2 Spatial direct mode.
            let query_mb = |dx: i32, dy: i32| -> Option<(i8, i8)> {
                let (na, nx, ny) = self.nav.block_neighbor(addr, 0, 0, dx, dy, self.mbs)?;
                let nb = &self.mbs[na];
                if nb.is_intra {
                    return Some((-1, -1));
                }
                let b = ny * 4 + nx;
                let (r0, _) = self.scale_neighbor_mv(cur_field, nb.is_field, nb.ref_l0[b], (0, 0));
                let (r1, _) = self.scale_neighbor_mv(cur_field, nb.is_field, nb.ref_l1[b], (0, 0));
                Some((r0, r1))
            };
            let a = query_mb(-1, 0);
            let b = query_mb(0, -1);
            let c = query_mb(4, -1).or_else(|| query_mb(-1, -1));
            let min_pos = |vals: [Option<i8>; 3]| -> i8 {
                let mut best = i8::MAX;
                for v in vals.into_iter().flatten() {
                    if v >= 0 && v < best {
                        best = v;
                    }
                }
                if best == i8::MAX { -1 } else { best }
            };
            let mut r0 = min_pos([a.map(|x| x.0), b.map(|x| x.0), c.map(|x| x.0)]);
            let mut r1 = min_pos([a.map(|x| x.1), b.map(|x| x.1), c.map(|x| x.1)]);
            let direct_zero = r0 < 0 && r1 < 0;
            if direct_zero {
                r0 = 0;
                r1 = 0;
            }
            let mv0_base = if !direct_zero && r0 >= 0 {
                self.predict_mv(addr, 0, 0, 4, 4, 0, r0, false)
            } else {
                (0, 0)
            };
            let mv1_base = if !direct_zero && r1 >= 0 {
                self.predict_mv(addr, 0, 0, 4, 4, 1, r1, false)
            } else {
                (0, 0)
            };
            let l1_short_term = self.ref_l1.first().is_some_and(|r| !r.is_long_term);
            let corner_x = (sub % 2) * 3;
            let corner_y = (sub / 2) * 3;
            for oy in 0..2 {
                for ox in 0..2 {
                    let (cx, cy) = if self.sps.direct_8x8_inference {
                        (corner_x, corner_y)
                    } else {
                        (sx + ox, sy + oy)
                    };
                    let col = read_col(cx, cy);
                    let col_zero = l1_short_term
                        && if col.ref_idx_l0 >= 0 {
                            col.ref_idx_l0 == 0
                                && col.mv_l0.0.abs() <= 1
                                && col.mv_l0.1.abs() <= 1
                        } else if col.ref_idx_l1 >= 0 {
                            col.ref_idx_l1 == 0
                                && col.mv_l1.0.abs() <= 1
                                && col.mv_l1.1.abs() <= 1
                        } else {
                            false
                        };
                    let mut m0 = mv0_base;
                    let mut m1 = mv1_base;
                    if direct_zero || (col_zero && r0 == 0) {
                        m0 = (0, 0);
                    }
                    if direct_zero || (col_zero && r1 == 0) {
                        m1 = (0, 0);
                    }
                    let idx = (sy + oy) * 4 + (sx + ox);
                    self.mbs[addr].ref_l0[idx] = r0;
                    self.mbs[addr].ref_l1[idx] = r1;
                    self.mbs[addr].mv_l0[idx] = m0;
                    self.mbs[addr].mv_l1[idx] = m1;
                }
            }
        } else {
            // ITU-T H.264 §8.4.1.2.3 Temporal direct mode.
            let cur_poc = self.mb_poc(addr);
            let poc_l1 = self.ref_l1.first().map(|r| r.poc).unwrap_or(cur_poc);
            let corner_x = (sub % 2) * 3;
            let corner_y = (sub / 2) * 3;
            for oy in 0..2 {
                for ox in 0..2 {
                    let (cx, cy) = if self.sps.direct_8x8_inference {
                        (corner_x, corner_y)
                    } else {
                        (sx + ox, sy + oy)
                    };
                    let col = read_col(cx, cy);
                    let (r0, mv_col) = if col.ref_idx_l0 >= 0 {
                        let mapped = self
                            .ref_l0
                            .iter()
                            .position(|r| r.poc == col.ref_poc_l0)
                            .unwrap_or(0) as i8;
                        (mapped, (i32::from(col.mv_l0.0), i32::from(col.mv_l0.1)))
                    } else if col.ref_idx_l1 >= 0 {
                        (0i8, (i32::from(col.mv_l1.0), i32::from(col.mv_l1.1)))
                    } else {
                        (0i8, (0, 0))
                    };
                    let poc_l0 = self.ref_l0.get(r0 as usize).map(|r| r.poc).unwrap_or(cur_poc);
                    let td = (poc_l1 - poc_l0).clamp(-128, 127);
                    let (m0, m1) = if td == 0 {
                        (mv_col, (0, 0))
                    } else {
                        let tb = (cur_poc - poc_l0).clamp(-128, 127);
                        let tx = (16384 + (td.abs() >> 1)) / td;
                        let dsf = ((tb * tx + 32) >> 6).clamp(-1024, 1023);
                        let m0x = (dsf * mv_col.0 + 128) >> 8;
                        let m0y = (dsf * mv_col.1 + 128) >> 8;
                        ((m0x, m0y), (m0x - mv_col.0, m0y - mv_col.1))
                    };
                    let idx = (sy + oy) * 4 + (sx + ox);
                    self.mbs[addr].ref_l0[idx] = r0;
                    self.mbs[addr].ref_l1[idx] = 0;
                    self.mbs[addr].mv_l0[idx] = m0;
                    self.mbs[addr].mv_l1[idx] = m1;
                }
            }
        }
    }

    /// Compute motion-compensated prediction for an entire 16x16 MB (luma + chroma)
    /// supporting L0, L1, Bi, explicit weighted prediction, and implicit weighted bipred.
    fn predict_inter_mb(&self, addr: usize) -> ([u8; 256], [u8; 64], [u8; 64]) {
        let mb = &self.mbs[addr];
        let cur_field = mb.is_field;
        let cur_bot = if self.nav.field_pic {
            self.bottom_field_flag
        } else {
            (addr & 1) == 1
        };
        let cur_par = self.mb_cur_parity(addr);
        let cur_poc = self.mb_poc(addr);
        let (_sr, _step, bx, by) = self.nav.luma_origin(addr, cur_field, self.bottom_field_flag);
        let (_csr, _cstep, cbx, cby) = self.nav.chroma_origin(addr, cur_field, self.bottom_field_flag);
        let cw = self.coded_w / 2;
        let ch = self.coded_h / 2;

        let make_luma_view = |rp: RefPic| -> Option<PlaneView<'_>> {
            let f = self.dpb.get(rp.dpb_idx)?;
            let (sr, step, vh) = match rp.field_parity {
                Some(p) => (usize::from(p), 2, f.coded_h / 2),
                None => (0, 1, f.coded_h),
            };
            Some(PlaneView { data: &f.y, width: f.coded_w, view_h: vh, start_row: sr, row_step: step })
        };
        let make_chroma_views = |rp: RefPic| -> Option<(PlaneView<'_>, PlaneView<'_>)> {
            let f = self.dpb.get(rp.dpb_idx)?;
            let (sr, step, vh) = match rp.field_parity {
                Some(p) => (usize::from(p), 2, ch / 2),
                None => (0, 1, ch),
            };
            Some((
                PlaneView { data: &f.u, width: cw, view_h: vh, start_row: sr, row_step: step },
                PlaneView { data: &f.v, width: cw, view_h: vh, start_row: sr, row_step: step },
            ))
        };

        let implicit_weights = |rp0: RefPic, rp1: RefPic| -> (i32, i32) {
            if rp0.is_long_term || rp1.is_long_term || rp0.poc == rp1.poc {
                return (32, 32);
            }
            let td = (rp1.poc - rp0.poc).clamp(-128, 127);
            if td == 0 {
                return (32, 32);
            }
            let tb = (cur_poc - rp0.poc).clamp(-128, 127);
            let tx = (16384 + (td.abs() >> 1)) / td;
            let dsf = ((tb * tx + 32) >> 6).clamp(-1024, 1023);
            let w1 = dsf >> 2;
            if (-64..=128).contains(&w1) {
                (64 - w1, w1)
            } else {
                (32, 32)
            }
        };

        let apply_uni_weight = |p: u8, w: i32, o: i32, denom: u32| -> u8 {
            let v = if denom == 0 {
                i32::from(p) * w + o
            } else {
                ((i32::from(p) * w + (1 << (denom - 1))) >> denom) + o
            };
            v.clamp(0, 255) as u8
        };
        let apply_bi_weight = |p0: u8, p1: u8, w0: i32, o0: i32, w1: i32, o1: i32, denom: u32| -> u8 {
            let v = ((i32::from(p0) * w0 + i32::from(p1) * w1 + (1 << denom)) >> (denom + 1))
                + ((o0 + o1 + 1) >> 1);
            v.clamp(0, 255) as u8
        };

        let mut pred_y = [128u8; 256];
        let mut pred_u = [128u8; 64];
        let mut pred_v = [128u8; 64];

        for blk_y in 0..4 {
            for blk_x in 0..4 {
                let b = blk_y * 4 + blk_x;
                let r0 = mb.ref_l0[b];
                let r1 = mb.ref_l1[b];
                let mv0 = mb.mv_l0[b];
                let mv1 = mb.mv_l1[b];
                let rp0 = if r0 >= 0 { self.resolve_ref_pic(0, r0 as u8, cur_field, cur_bot) } else { None };
                let rp1 = if r1 >= 0 { self.resolve_ref_pic(1, r1 as u8, cur_field, cur_bot) } else { None };
                let v0 = rp0.and_then(make_luma_view);
                let v1 = rp1.and_then(make_luma_view);

                let we0 = if self.weights.explicit && r0 >= 0 {
                    let wi = if self.nav.mbaff && cur_field { (r0 as usize) >> 1 } else { r0 as usize };
                    self.weights.l0.get(wi).copied()
                } else {
                    None
                };
                let we1 = if self.weights.explicit && r1 >= 0 {
                    let wi = if self.nav.mbaff && cur_field { (r1 as usize) >> 1 } else { r1 as usize };
                    self.weights.l1.get(wi).copied()
                } else {
                    None
                };
                let use_implicit = self.pps.weighted_bipred_idc == 2 && self.slice_type == 1;

                for dy in 0..4 {
                    for dx in 0..4 {
                        let px = (bx + blk_x * 4 + dx) as i32;
                        let py = (by + blk_y * 4 + dy) as i32;
                        let val = match (&v0, &v1) {
                            (Some(lv0), Some(lv1)) => {
                                let p0 = sample_luma_qpel_view(lv0, px, py, mv0.0, mv0.1);
                                let p1 = sample_luma_qpel_view(lv1, px, py, mv1.0, mv1.1);
                                if let (Some(w0), Some(w1)) = (we0, we1) {
                                    apply_bi_weight(p0, p1, w0.luma_w, w0.luma_o, w1.luma_w, w1.luma_o, self.weights.luma_denom)
                                } else if use_implicit {
                                    let (w0, w1) = implicit_weights(rp0.unwrap(), rp1.unwrap());
                                    ((i32::from(p0) * w0 + i32::from(p1) * w1 + 32) >> 6).clamp(0, 255) as u8
                                } else {
                                    ((i32::from(p0) + i32::from(p1) + 1) >> 1) as u8
                                }
                            }
                            (Some(lv0), None) => {
                                let p0 = sample_luma_qpel_view(lv0, px, py, mv0.0, mv0.1);
                                if let Some(w0) = we0 {
                                    apply_uni_weight(p0, w0.luma_w, w0.luma_o, self.weights.luma_denom)
                                } else {
                                    p0
                                }
                            }
                            (None, Some(lv1)) => {
                                let p1 = sample_luma_qpel_view(lv1, px, py, mv1.0, mv1.1);
                                if let Some(w1) = we1 {
                                    apply_uni_weight(p1, w1.luma_w, w1.luma_o, self.weights.luma_denom)
                                } else {
                                    p1
                                }
                            }
                            (None, None) => 128,
                        };
                        pred_y[(blk_y * 4 + dy) * 16 + (blk_x * 4 + dx)] = val;
                    }
                }

                // Corresponding 2x2 chroma samples for this 4x4 luma block
                let cv0 = rp0.and_then(make_chroma_views);
                let cv1 = rp1.and_then(make_chroma_views);
                let field_chroma_dy = |rp: RefPic| -> i32 {
                    match (cur_par, rp.field_parity) {
                        (Some(0), Some(1)) => 2,
                        (Some(1), Some(0)) => -2,
                        _ => 0,
                    }
                };
                let cdy0 = rp0.map(field_chroma_dy).unwrap_or(0);
                let cdy1 = rp1.map(field_chroma_dy).unwrap_or(0);

                for dy in 0..2 {
                    for dx in 0..2 {
                        let cx = (cbx + blk_x * 2 + dx) as i32;
                        let cy = (cby + blk_y * 2 + dy) as i32;
                        let (uval, vval) = match (&cv0, &cv1) {
                            (Some((u0, vv0)), Some((u1, vv1))) => {
                                let pu0 = sample_chroma_mc_view(u0, cx, cy, mv0.0, mv0.1 + cdy0);
                                let pu1 = sample_chroma_mc_view(u1, cx, cy, mv1.0, mv1.1 + cdy1);
                                let pv0 = sample_chroma_mc_view(vv0, cx, cy, mv0.0, mv0.1 + cdy0);
                                let pv1 = sample_chroma_mc_view(vv1, cx, cy, mv1.0, mv1.1 + cdy1);
                                if let (Some(w0), Some(w1)) = (we0, we1) {
                                    (
                                        apply_bi_weight(pu0, pu1, w0.cb_w, w0.cb_o, w1.cb_w, w1.cb_o, self.weights.chroma_denom),
                                        apply_bi_weight(pv0, pv1, w0.cr_w, w0.cr_o, w1.cr_w, w1.cr_o, self.weights.chroma_denom),
                                    )
                                } else if use_implicit {
                                    let (w0, w1) = implicit_weights(rp0.unwrap(), rp1.unwrap());
                                    (
                                        ((i32::from(pu0) * w0 + i32::from(pu1) * w1 + 32) >> 6).clamp(0, 255) as u8,
                                        ((i32::from(pv0) * w0 + i32::from(pv1) * w1 + 32) >> 6).clamp(0, 255) as u8,
                                    )
                                } else {
                                    (
                                        ((i32::from(pu0) + i32::from(pu1) + 1) >> 1) as u8,
                                        ((i32::from(pv0) + i32::from(pv1) + 1) >> 1) as u8,
                                    )
                                }
                            }
                            (Some((u0, vv0)), None) => {
                                let pu0 = sample_chroma_mc_view(u0, cx, cy, mv0.0, mv0.1 + cdy0);
                                let pv0 = sample_chroma_mc_view(vv0, cx, cy, mv0.0, mv0.1 + cdy0);
                                if let Some(w0) = we0 {
                                    (
                                        apply_uni_weight(pu0, w0.cb_w, w0.cb_o, self.weights.chroma_denom),
                                        apply_uni_weight(pv0, w0.cr_w, w0.cr_o, self.weights.chroma_denom),
                                    )
                                } else {
                                    (pu0, pv0)
                                }
                            }
                            (None, Some((u1, vv1))) => {
                                let pu1 = sample_chroma_mc_view(u1, cx, cy, mv1.0, mv1.1 + cdy1);
                                let pv1 = sample_chroma_mc_view(vv1, cx, cy, mv1.0, mv1.1 + cdy1);
                                if let Some(w1) = we1 {
                                    (
                                        apply_uni_weight(pu1, w1.cb_w, w1.cb_o, self.weights.chroma_denom),
                                        apply_uni_weight(pv1, w1.cr_w, w1.cr_o, self.weights.chroma_denom),
                                    )
                                } else {
                                    (pu1, pv1)
                                }
                            }
                            (None, None) => (128, 128),
                        };
                        let ci = (blk_y * 2 + dy) * 8 + (blk_x * 2 + dx);
                        pred_u[ci] = uval;
                        pred_v[ci] = vval;
                    }
                }
            }
        }
        (pred_y, pred_u, pred_v)
    }

    fn write_mb_luma(&mut self, addr: usize, pixels: &[u8; 256]) {
        let (sr, step, bx, by) = self.nav.luma_origin(addr, self.mbs[addr].is_field, self.bottom_field_flag);
        for dy in 0..16 {
            let row = (sr + (by + dy) * step) * self.coded_w;
            self.out_y[row + bx..row + bx + 16].copy_from_slice(&pixels[dy * 16..dy * 16 + 16]);
        }
    }

    fn write_mb_chroma(&mut self, addr: usize, pu: &[u8; 64], pv: &[u8; 64]) {
        let (sr, step, cbx, cby) = self.nav.chroma_origin(addr, self.mbs[addr].is_field, self.bottom_field_flag);
        let cw = self.coded_w / 2;
        for dy in 0..8 {
            let row = (sr + (cby + dy) * step) * cw;
            self.out_u[row + cbx..row + cbx + 8].copy_from_slice(&pu[dy * 8..dy * 8 + 8]);
            self.out_v[row + cbx..row + cbx + 8].copy_from_slice(&pv[dy * 8..dy * 8 + 8]);
        }
    }

    fn write_block_4x4(&mut self, addr: usize, ox: usize, oy: usize, pred: &[u8; 16], res: &[i32; 16]) {
        let (sr, step, bx, by) = self.nav.luma_origin(addr, self.mbs[addr].is_field, self.bottom_field_flag);
        for dy in 0..4 {
            let row = (sr + (by + oy + dy) * step) * self.coded_w;
            for dx in 0..4 {
                self.out_y[row + bx + ox + dx] =
                    (i32::from(pred[dy * 4 + dx]) + res[dy * 4 + dx]).clamp(0, 255) as u8;
            }
        }
    }

    fn write_block_8x8(&mut self, addr: usize, ox: usize, oy: usize, pred: &[u8; 64], res: &[i32; 64]) {
        let (sr, step, bx, by) = self.nav.luma_origin(addr, self.mbs[addr].is_field, self.bottom_field_flag);
        for dy in 0..8 {
            let row = (sr + (by + oy + dy) * step) * self.coded_w;
            for dx in 0..8 {
                self.out_y[row + bx + ox + dx] =
                    (i32::from(pred[dy * 8 + dx]) + res[dy * 8 + dx]).clamp(0, 255) as u8;
            }
        }
    }

    fn luma_view(&self, addr: usize) -> PlaneView<'_> {
        let (sr, step, _, _) = self.nav.luma_origin(addr, self.mbs[addr].is_field, self.bottom_field_flag);
        PlaneView {
            data: self.out_y,
            width: self.coded_w,
            view_h: self.coded_h / step,
            start_row: sr,
            row_step: step,
        }
    }

    fn chroma_views(&self, addr: usize) -> (PlaneView<'_>, PlaneView<'_>) {
        let (sr, step, _, _) = self.nav.chroma_origin(addr, self.mbs[addr].is_field, self.bottom_field_flag);
        let cw = self.coded_w / 2;
        let ch = self.coded_h / 2;
        (
            PlaneView { data: self.out_u, width: cw, view_h: ch / step, start_row: sr, row_step: step },
            PlaneView { data: self.out_v, width: cw, view_h: ch / step, start_row: sr, row_step: step },
        )
    }

    fn apply_skip_mb(&mut self, addr: usize) {
        self.mbs[addr].slice_id = self.slice_id;
        self.mbs[addr].is_skip = true;
        self.mbs[addr].is_direct = self.slice_type == 1;
        self.mbs[addr].is_intra = false;
        self.mbs[addr].qp = self.cur_qp;
        self.prev_qp_delta_nz = false;
        if self.slice_type == 0 {
            let mv = self.predict_mv(addr, 0, 0, 4, 4, 0, 0, true);
            self.mbs[addr].ref_l0 = [0; 16];
            self.mbs[addr].ref_l1 = [-1; 16];
            self.mbs[addr].mv_l0 = [mv; 16];
            self.mbs[addr].mv_l1 = [(0, 0); 16];
        } else {
            for sub in 0..4 {
                self.derive_direct_sub_mb(addr, sub);
            }
        }
        let (py, pu, pv) = self.predict_inter_mb(addr);
        self.write_mb_luma(addr, &py);
        self.write_mb_chroma(addr, &pu, &pv);
        self.mbs[addr].decoded = true;
    }

    // --------------------------------------------------- CABAC slice decoding

    fn cabac_cbp_luma_cond(&self, addr: usize, sub8: usize, cur_cbp_luma: u8) -> (u8, u8) {
        let bx4 = (sub8 % 2) * 2;
        let by4 = (sub8 / 2) * 2;
        let ca = if bx4 > 0 {
            u8::from(((cur_cbp_luma >> (sub8 - 1)) & 1) == 0)
        } else {
            match self.nav.block_neighbor(addr, 0, by4, -1, 0, self.mbs) {
                Some((na, nx, ny)) => {
                    let nb = &self.mbs[na];
                    if nb.is_pcm {
                        0
                    } else if nb.is_skip {
                        1
                    } else {
                        let s = (ny / 2) * 2 + (nx / 2);
                        u8::from(((nb.cbp_luma >> s) & 1) == 0)
                    }
                }
                None => 0,
            }
        };
        let cb = if by4 > 0 {
            u8::from(((cur_cbp_luma >> (sub8 - 2)) & 1) == 0)
        } else {
            match self.nav.block_neighbor(addr, bx4, 0, 0, -1, self.mbs) {
                Some((na, nx, ny)) => {
                    let nb = &self.mbs[na];
                    if nb.is_pcm {
                        0
                    } else if nb.is_skip {
                        1
                    } else {
                        let s = (ny / 2) * 2 + (nx / 2);
                        u8::from(((nb.cbp_luma >> s) & 1) == 0)
                    }
                }
                None => 0,
            }
        };
        (ca, cb)
    }

    fn cabac_cbp_chroma_cond(&self, addr: usize) -> (u8, u8) {
        let get = |nb_opt: Option<usize>| -> u8 {
            match nb_opt {
                Some(na) => {
                    let nb = &self.mbs[na];
                    if nb.is_pcm { 2 } else { nb.cbp_chroma }
                }
                None => 0,
            }
        };
        (
            get(self.nav.left_mb(addr, self.mbs)),
            get(self.nav.top_mb(addr, self.mbs)),
        )
    }

    fn cabac_cbf_mb_cond(&self, addr: usize, cat: usize, is_intra: bool) -> (u8, u8) {
        let read_nb = |nb_opt: Option<usize>| -> u8 {
            match nb_opt {
                None => u8::from(is_intra),
                Some(na) => {
                    let nb = &self.mbs[na];
                    if nb.is_pcm {
                        1
                    } else if nb.is_skip {
                        0
                    } else if cat == 0 {
                        if nb.is_intra && !nb.is_i4x4 { nb.cbf_luma_dc } else { 0 }
                    } else if cat == 30 {
                        nb.cbf_chroma_dc_u
                    } else {
                        nb.cbf_chroma_dc_v
                    }
                }
            }
        };
        (
            read_nb(self.nav.left_mb(addr, self.mbs)),
            read_nb(self.nav.top_mb(addr, self.mbs)),
        )
    }

    fn cabac_cbf_4x4_cond(&self, addr: usize, bx4: usize, by4: usize, is_intra: bool) -> (u8, u8) {
        let read_nb = |dx: i32, dy: i32| -> u8 {
            match self.nav.block_neighbor(addr, bx4, by4, dx, dy, self.mbs) {
                None => u8::from(is_intra),
                Some((na, nx, ny)) => {
                    let nb = &self.mbs[na];
                    if nb.is_pcm {
                        1
                    } else if nb.is_skip {
                        0
                    } else {
                        nb.cbf_luma_4x4[ny * 4 + nx]
                    }
                }
            }
        };
        (read_nb(-1, 0), read_nb(0, -1))
    }

    fn cabac_cbf_chroma_ac_cond(
        &self,
        addr: usize,
        bx2: usize,
        by2: usize,
        plane: usize,
        is_intra: bool,
    ) -> (u8, u8) {
        let read_nb = |dx: i32, dy: i32| -> u8 {
            match self.nav.chroma_block_neighbor(addr, bx2, by2, dx, dy, self.mbs) {
                None => u8::from(is_intra),
                Some((na, nx, ny)) => {
                    let nb = &self.mbs[na];
                    if nb.is_pcm {
                        1
                    } else if nb.is_skip {
                        0
                    } else if plane == 0 {
                        nb.cbf_chroma_ac_u[ny * 2 + nx]
                    } else {
                        nb.cbf_chroma_ac_v[ny * 2 + nx]
                    }
                }
            }
        };
        (read_nb(-1, 0), read_nb(0, -1))
    }

    fn cabac_ref_nz(&self, addr: usize, bx4: usize, by4: usize, list: usize) -> (bool, bool) {
        let cur_field = self.mbs[addr].is_field;
        let check = |dx: i32, dy: i32| -> bool {
            let Some((na, nx, ny)) = self.nav.block_neighbor(addr, bx4, by4, dx, dy, self.mbs) else {
                return false;
            };
            let nb = &self.mbs[na];
            if nb.is_intra || nb.is_skip || nb.is_direct {
                return false;
            }
            let sub = (ny / 2) * 2 + (nx / 2);
            if (nb.sub_direct_mask & (1 << sub)) != 0 {
                return false;
            }
            let r = if list == 0 {
                nb.ref_l0[ny * 4 + nx]
            } else {
                nb.ref_l1[ny * 4 + nx]
            };
            if self.nav.mbaff && !cur_field && nb.is_field {
                r >= 2
            } else {
                r > 0
            }
        };
        (check(-1, 0), check(0, -1))
    }

    fn cabac_amvd(&self, addr: usize, bx4: usize, by4: usize, list: usize, comp: usize) -> u32 {
        let cur_field = self.mbs[addr].is_field;
        let get = |dx: i32, dy: i32| -> u32 {
            let Some((na, nx, ny)) = self.nav.block_neighbor(addr, bx4, by4, dx, dy, self.mbs) else {
                return 0;
            };
            let nb = &self.mbs[na];
            if nb.is_intra || nb.is_skip || nb.is_direct {
                return 0;
            }
            let b = ny * 4 + nx;
            let (r, mvd) = if list == 0 {
                (nb.ref_l0[b], nb.mvd_l0[b])
            } else {
                (nb.ref_l1[b], nb.mvd_l1[b])
            };
            if r < 0 {
                return 0;
            }
            let raw = if comp == 0 { mvd.0 } else { mvd.1 };
            let scaled = if comp == 1 && self.nav.mbaff && cur_field != nb.is_field {
                if cur_field { raw / 2 } else { raw * 2 }
            } else {
                raw
            };
            scaled.unsigned_abs()
        };
        get(-1, 0) + get(0, -1)
    }

    fn decode_slice_cabac(
        &mut self,
        cabac: &mut CabacDecoder<'_>,
        ctx: &mut [CabacCtx; 460],
        start_addr: usize,
    ) -> Result<(), String> {
        let total = self.mbs.len();
        let is_p = self.slice_type == 0;
        let is_b = self.slice_type == 1;
        let stype = if is_p {
            CabacSliceType::P
        } else if is_b {
            CabacSliceType::B
        } else {
            CabacSliceType::I
        };

        let mut addr = start_addr;
        while addr < total {
            if self.nav.mbaff {
                let pair = addr >> 1;
                let top_addr = pair << 1;
                let bot_addr = top_addr + 1;
                self.mbs[top_addr].slice_id = self.slice_id;
                self.mbs[bot_addr].slice_id = self.slice_id;
                let (lp, tp) = self.nav.mbaff_pair_neighbors(pair, self.slice_id, self.mbs);
                let left_field = lp.is_some_and(|a| self.mbs[a].is_field);
                let top_field = tp.is_some_and(|a| self.mbs[a].is_field);

                let top_skip = if is_p || is_b {
                    let la = self.nav.left_mb(top_addr, self.mbs).is_some_and(|a| !self.mbs[a].is_skip);
                    let ta = self.nav.top_mb(top_addr, self.mbs).is_some_and(|a| !self.mbs[a].is_skip);
                    cabac.decode_mb_skip_flag(ctx, stype, la, ta)
                } else {
                    false
                };

                if !top_skip {
                    let f = cabac.decode_mb_field_decoding_flag(ctx, left_field, top_field);
                    self.mbs[top_addr].is_field = f;
                    self.mbs[bot_addr].is_field = f;
                    self.decode_cabac_mb(cabac, ctx, top_addr)?;
                    // Note: in MBAFF, end_of_slice_flag is ONLY coded after the BOTTOM MB of a pair!
                    let bot_skip = if is_p || is_b {
                        let la = self.nav.left_mb(bot_addr, self.mbs).is_some_and(|a| !self.mbs[a].is_skip);
                        let ta = self.nav.top_mb(bot_addr, self.mbs).is_some_and(|a| !self.mbs[a].is_skip);
                        cabac.decode_mb_skip_flag(ctx, stype, la, ta)
                    } else {
                        false
                    };
                    if bot_skip {
                        self.apply_skip_mb(bot_addr);
                    } else {
                        self.decode_cabac_mb(cabac, ctx, bot_addr)?;
                    }
                } else {
                    // Top MB skipped: check bottom MB skip flag BEFORE decoding mb_field_decoding_flag!
                    // Per ITU-T H.264 §9.3.3.1.1.1, while top MB's field flag isn't known yet,
                    // infer left/top pair field flag for bottom MB's skip neighbor lookup.
                    let inferred = if lp.is_some() { left_field } else { top_field };
                    self.mbs[top_addr].is_field = inferred;
                    self.mbs[bot_addr].is_field = inferred;
                    self.mbs[top_addr].is_skip = true;
                    self.mbs[top_addr].decoded = true;
                    let la = self.nav.left_mb(bot_addr, self.mbs).is_some_and(|a| !self.mbs[a].is_skip);
                    let ta = self.nav.top_mb(bot_addr, self.mbs).is_some_and(|a| !self.mbs[a].is_skip);
                    let bot_skip = cabac.decode_mb_skip_flag(ctx, stype, la, ta);
                    self.mbs[top_addr].decoded = false;
                    let f = if !bot_skip {
                        cabac.decode_mb_field_decoding_flag(ctx, left_field, top_field)
                    } else {
                        inferred
                    };
                    self.mbs[top_addr].is_field = f;
                    self.mbs[bot_addr].is_field = f;
                    self.apply_skip_mb(top_addr);
                    if bot_skip {
                        self.apply_skip_mb(bot_addr);
                    } else {
                        self.decode_cabac_mb(cabac, ctx, bot_addr)?;
                    }
                }
                let eos = cabac.decode_terminate();
                addr += 2;
                if eos != 0 {
                    break;
                }
            } else {
                self.mbs[addr].slice_id = self.slice_id;
                self.mbs[addr].is_field = self.nav.field_pic;
                let skip = if is_p || is_b {
                    let la = self.nav.left_mb(addr, self.mbs).is_some_and(|a| !self.mbs[a].is_skip);
                    let ta = self.nav.top_mb(addr, self.mbs).is_some_and(|a| !self.mbs[a].is_skip);
                    cabac.decode_mb_skip_flag(ctx, stype, la, ta)
                } else {
                    false
                };
                if skip {
                    self.apply_skip_mb(addr);
                } else {
                    self.decode_cabac_mb(cabac, ctx, addr)?;
                }
                let eos = cabac.decode_terminate();
                addr += 1;
                if eos != 0 {
                    break;
                }
            }
        }
        Ok(())
    }

    fn decode_cabac_mb(
        &mut self,
        cabac: &mut CabacDecoder<'_>,
        ctx: &mut [CabacCtx; 460],
        addr: usize,
    ) -> Result<(), String> {
        let is_p = self.slice_type == 0;
        let is_b = self.slice_type == 1;
        let mb_type = if is_p {
            cabac.decode_mb_type_p(ctx)?
        } else if is_b {
            let la = self
                .nav
                .left_mb(addr, self.mbs)
                .is_some_and(|a| !self.mbs[a].is_skip && !self.mbs[a].is_direct);
            let ta = self
                .nav
                .top_mb(addr, self.mbs)
                .is_some_and(|a| !self.mbs[a].is_skip && !self.mbs[a].is_direct);
            cabac.decode_mb_type_b_full(ctx, usize::from(la) + usize::from(ta))
        } else {
            let la = self.nav.left_mb(addr, self.mbs).is_some_and(|a| !self.mbs[a].is_i4x4);
            let ta = self.nav.top_mb(addr, self.mbs).is_some_and(|a| !self.mbs[a].is_i4x4);
            cabac.decode_mb_type_i(ctx, la, ta)
        };

        // Normalize intra mb_type across I (0..=25), P (5..=30), and B (23..=48) slices.
        let intra_type = if !is_p && !is_b {
            Some(mb_type)
        } else if is_p && mb_type >= 5 {
            Some(mb_type - 5)
        } else if is_b && mb_type >= 23 {
            Some(mb_type - 23)
        } else {
            None
        };

        if let Some(it) = intra_type {
            return self.decode_cabac_intra_mb(cabac, ctx, addr, it);
        }

        // Inter macroblock (P: 0..=3, B: 0..=22)
        self.mbs[addr].is_intra = false;
        self.mbs[addr].is_i4x4 = false;
        self.mbs[addr].is_skip = false;
        self.mbs[addr].is_direct = is_b && mb_type == 0;
        let is_field = self.mbs[addr].is_field;
        let mut allow_8x8 = self.pps.transform_8x8_mode_flag;

        if is_p {
            let max_r0 = self.active_ref_max(is_field, 0);
            match mb_type {
                0 => {
                    let r0 = if max_r0 > 0 {
                        let (lnz, tnz) = self.cabac_ref_nz(addr, 0, 0, 0);
                        cabac.decode_ref_idx_unary(ctx, lnz, tnz, max_r0)
                    } else {
                        0
                    };
                    let (mx, my) = self.predict_mv(addr, 0, 0, 4, 4, 0, r0 as i8, false);
                    let dx = cabac.decode_mvd(ctx, 0, self.cabac_amvd(addr, 0, 0, 0, 0));
                    let dy = cabac.decode_mvd(ctx, 1, self.cabac_amvd(addr, 0, 0, 0, 1));
                    self.fill_part(addr, 0, 0, 4, 4, 0, r0 as i8, (mx + dx, my + dy), (dx, dy));
                }
                1 | 2 => {
                    let parts: [(usize, usize, usize, usize); 2] = if mb_type == 1 {
                        [(0, 0, 4, 2), (0, 2, 4, 2)]
                    } else {
                        [(0, 0, 2, 4), (2, 0, 2, 4)]
                    };
                    let mut refs = [0u8; 2];
                    if max_r0 > 0 {
                        for (pi, &(px, py, pw, ph)) in parts.iter().enumerate() {
                            let (lnz, tnz) = self.cabac_ref_nz(addr, px, py, 0);
                            refs[pi] = cabac.decode_ref_idx_unary(ctx, lnz, tnz, max_r0);
                            self.fill_ref_only(addr, px, py, pw, ph, 0, refs[pi] as i8);
                        }
                    }
                    for (pi, &(px, py, pw, ph)) in parts.iter().enumerate() {
                        let r0 = refs[pi] as i8;
                        let (mx, my) = self.predict_mv(addr, px, py, pw, ph, 0, r0, false);
                        let dx = cabac.decode_mvd(ctx, 0, self.cabac_amvd(addr, px, py, 0, 0));
                        let dy = cabac.decode_mvd(ctx, 1, self.cabac_amvd(addr, px, py, 0, 1));
                        self.fill_part(addr, px, py, pw, ph, 0, r0, (mx + dx, my + dy), (dx, dy));
                    }
                }
                3 => {
                    let mut sub_types = [0u8; 4];
                    for st in &mut sub_types {
                        *st = cabac.decode_sub_mb_type_p(ctx);
                        if *st != 0 {
                            allow_8x8 = false;
                        }
                    }
                    let mut sub_refs = [0u8; 4];
                    if max_r0 > 0 {
                        for sub in 0..4 {
                            let sx = (sub % 2) * 2;
                            let sy = (sub / 2) * 2;
                            let (lnz, tnz) = self.cabac_ref_nz(addr, sx, sy, 0);
                            sub_refs[sub] = cabac.decode_ref_idx_unary(ctx, lnz, tnz, max_r0);
                            self.fill_ref_only(addr, sx, sy, 2, 2, 0, sub_refs[sub] as i8);
                        }
                    }
                    for (sub, &st) in sub_types.iter().enumerate() {
                        let sx = (sub % 2) * 2;
                        let sy = (sub / 2) * 2;
                        let r0 = sub_refs[sub] as i8;
                        let subs: &[(usize, usize, usize, usize)] = match st {
                            0 => &[(0, 0, 2, 2)],
                            1 => &[(0, 0, 2, 1), (0, 1, 2, 1)],
                            2 => &[(0, 0, 1, 2), (1, 0, 1, 2)],
                            _ => &[(0, 0, 1, 1), (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 1, 1)],
                        };
                        for &(ox, oy, pw, ph) in subs {
                            let (px, py) = (sx + ox, sy + oy);
                            let (mx, my) = self.predict_mv(addr, px, py, pw, ph, 0, r0, false);
                            let dx = cabac.decode_mvd(ctx, 0, self.cabac_amvd(addr, px, py, 0, 0));
                            let dy = cabac.decode_mvd(ctx, 1, self.cabac_amvd(addr, px, py, 0, 1));
                            self.fill_part(addr, px, py, pw, ph, 0, r0, (mx + dx, my + dy), (dx, dy));
                        }
                    }
                }
                _ => return Err(format!("invalid P mb_type {mb_type}")),
            }
        } else {
            // B-slice inter macroblocks (0..=22)
            let max_r0 = self.active_ref_max(is_field, 0);
            let max_r1 = self.active_ref_max(is_field, 1);
            match mb_type {
                0 => {
                    // B_Direct_16x16
                    if !self.sps.direct_8x8_inference {
                        allow_8x8 = false;
                    }
                    for sub in 0..4 {
                        self.derive_direct_sub_mb(addr, sub);
                    }
                }
                1..=3 => {
                    let dir = match mb_type {
                        1 => PredDir::L0,
                        2 => PredDir::L1,
                        _ => PredDir::Bi,
                    };
                    let mut r0 = -1i8;
                    let mut r1 = -1i8;
                    if matches!(dir, PredDir::L0 | PredDir::Bi) {
                        r0 = if max_r0 > 0 {
                            let (lnz, tnz) = self.cabac_ref_nz(addr, 0, 0, 0);
                            cabac.decode_ref_idx_unary(ctx, lnz, tnz, max_r0) as i8
                        } else {
                            0
                        };
                    }
                    if matches!(dir, PredDir::L1 | PredDir::Bi) {
                        r1 = if max_r1 > 0 {
                            let (lnz, tnz) = self.cabac_ref_nz(addr, 0, 0, 1);
                            cabac.decode_ref_idx_unary(ctx, lnz, tnz, max_r1) as i8
                        } else {
                            0
                        };
                    }
                    if r0 >= 0 {
                        let (mx, my) = self.predict_mv(addr, 0, 0, 4, 4, 0, r0, false);
                        let dx = cabac.decode_mvd(ctx, 0, self.cabac_amvd(addr, 0, 0, 0, 0));
                        let dy = cabac.decode_mvd(ctx, 1, self.cabac_amvd(addr, 0, 0, 0, 1));
                        self.fill_part(addr, 0, 0, 4, 4, 0, r0, (mx + dx, my + dy), (dx, dy));
                    }
                    if r1 >= 0 {
                        let (mx, my) = self.predict_mv(addr, 0, 0, 4, 4, 1, r1, false);
                        let dx = cabac.decode_mvd(ctx, 0, self.cabac_amvd(addr, 0, 0, 1, 0));
                        let dy = cabac.decode_mvd(ctx, 1, self.cabac_amvd(addr, 0, 0, 1, 1));
                        self.fill_part(addr, 0, 0, 4, 4, 1, r1, (mx + dx, my + dy), (dx, dy));
                    }
                }
                4..=21 => {
                    let (is_16x8, d0, d1) = B_PART_TABLE[(mb_type - 4) as usize];
                    let parts: [(usize, usize, usize, usize, PredDir); 2] = if is_16x8 {
                        [(0, 0, 4, 2, d0), (0, 2, 4, 2, d1)]
                    } else {
                        [(0, 0, 2, 4, d0), (2, 0, 2, 4, d1)]
                    };
                    let mut r0s = [-1i8; 2];
                    let mut r1s = [-1i8; 2];
                    for (pi, &(px, py, pw, ph, dir)) in parts.iter().enumerate() {
                        if matches!(dir, PredDir::L0 | PredDir::Bi) {
                            r0s[pi] = if max_r0 > 0 {
                                let (lnz, tnz) = self.cabac_ref_nz(addr, px, py, 0);
                                cabac.decode_ref_idx_unary(ctx, lnz, tnz, max_r0) as i8
                            } else {
                                0
                            };
                            self.fill_ref_only(addr, px, py, pw, ph, 0, r0s[pi]);
                        }
                    }
                    for (pi, &(px, py, pw, ph, dir)) in parts.iter().enumerate() {
                        if matches!(dir, PredDir::L1 | PredDir::Bi) {
                            r1s[pi] = if max_r1 > 0 {
                                let (lnz, tnz) = self.cabac_ref_nz(addr, px, py, 1);
                                cabac.decode_ref_idx_unary(ctx, lnz, tnz, max_r1) as i8
                            } else {
                                0
                            };
                            self.fill_ref_only(addr, px, py, pw, ph, 1, r1s[pi]);
                        }
                    }
                    for (pi, &(px, py, pw, ph, _)) in parts.iter().enumerate() {
                        if r0s[pi] >= 0 {
                            let (mx, my) = self.predict_mv(addr, px, py, pw, ph, 0, r0s[pi], false);
                            let dx = cabac.decode_mvd(ctx, 0, self.cabac_amvd(addr, px, py, 0, 0));
                            let dy = cabac.decode_mvd(ctx, 1, self.cabac_amvd(addr, px, py, 0, 1));
                            self.fill_part(addr, px, py, pw, ph, 0, r0s[pi], (mx + dx, my + dy), (dx, dy));
                        }
                    }
                    for (pi, &(px, py, pw, ph, _)) in parts.iter().enumerate() {
                        if r1s[pi] >= 0 {
                            let (mx, my) = self.predict_mv(addr, px, py, pw, ph, 1, r1s[pi], false);
                            let dx = cabac.decode_mvd(ctx, 0, self.cabac_amvd(addr, px, py, 1, 0));
                            let dy = cabac.decode_mvd(ctx, 1, self.cabac_amvd(addr, px, py, 1, 1));
                            self.fill_part(addr, px, py, pw, ph, 1, r1s[pi], (mx + dx, my + dy), (dx, dy));
                        }
                    }
                }
                22 => {
                    // B_8x8
                    let mut sub_types = [0u8; 4];
                    for st in &mut sub_types {
                        *st = cabac.decode_sub_mb_type_b(ctx);
                        if *st > 3 || (*st == 0 && !self.sps.direct_8x8_inference) {
                            allow_8x8 = false;
                        }
                    }
                    let mut r0s = [-1i8; 4];
                    let mut r1s = [-1i8; 4];
                    for (sub, &st) in sub_types.iter().enumerate() {
                        let sx = (sub % 2) * 2;
                        let sy = (sub / 2) * 2;
                        if b_sub_uses_l0(st) {
                            r0s[sub] = if max_r0 > 0 {
                                let (lnz, tnz) = self.cabac_ref_nz(addr, sx, sy, 0);
                                cabac.decode_ref_idx_unary(ctx, lnz, tnz, max_r0) as i8
                            } else {
                                0
                            };
                            self.fill_ref_only(addr, sx, sy, 2, 2, 0, r0s[sub]);
                        }
                    }
                    for (sub, &st) in sub_types.iter().enumerate() {
                        let sx = (sub % 2) * 2;
                        let sy = (sub / 2) * 2;
                        if b_sub_uses_l1(st) {
                            r1s[sub] = if max_r1 > 0 {
                                let (lnz, tnz) = self.cabac_ref_nz(addr, sx, sy, 1);
                                cabac.decode_ref_idx_unary(ctx, lnz, tnz, max_r1) as i8
                            } else {
                                0
                            };
                            self.fill_ref_only(addr, sx, sy, 2, 2, 1, r1s[sub]);
                        }
                    }
                    for (sub, &st) in sub_types.iter().enumerate() {
                        if st == 0 {
                            self.mbs[addr].sub_direct_mask |= 1 << sub;
                            self.derive_direct_sub_mb(addr, sub);
                            continue;
                        }
                        if b_sub_uses_l0(st) {
                            let sx = (sub % 2) * 2;
                            let sy = (sub / 2) * 2;
                            for &(ox, oy, pw, ph) in b_sub_parts(st) {
                                let (px, py) = (sx + ox, sy + oy);
                                let (mx, my) = self.predict_mv(addr, px, py, pw, ph, 0, r0s[sub], false);
                                let dx = cabac.decode_mvd(ctx, 0, self.cabac_amvd(addr, px, py, 0, 0));
                                let dy = cabac.decode_mvd(ctx, 1, self.cabac_amvd(addr, px, py, 0, 1));
                                self.fill_part(addr, px, py, pw, ph, 0, r0s[sub], (mx + dx, my + dy), (dx, dy));
                            }
                        }
                    }
                    for (sub, &st) in sub_types.iter().enumerate() {
                        if b_sub_uses_l1(st) {
                            let sx = (sub % 2) * 2;
                            let sy = (sub / 2) * 2;
                            for &(ox, oy, pw, ph) in b_sub_parts(st) {
                                let (px, py) = (sx + ox, sy + oy);
                                let (mx, my) = self.predict_mv(addr, px, py, pw, ph, 1, r1s[sub], false);
                                let dx = cabac.decode_mvd(ctx, 0, self.cabac_amvd(addr, px, py, 1, 0));
                                let dy = cabac.decode_mvd(ctx, 1, self.cabac_amvd(addr, px, py, 1, 1));
                                self.fill_part(addr, px, py, pw, ph, 1, r1s[sub], (mx + dx, my + dy), (dx, dy));
                            }
                        }
                    }
                }
                _ => return Err(format!("invalid B mb_type {mb_type}")),
            }
        }

        // CBP, optional transform_size_8x8_flag, mb_qp_delta, and residual
        let (cc_a, cc_b) = self.cabac_cbp_chroma_cond(addr);
        let (cbp_luma, cbp_chroma) = cabac.decode_cbp(
            ctx,
            |i, cur| self.cabac_cbp_luma_cond(addr, i, cur),
            cc_a,
            cc_b,
        );
        let use_8x8 = if cbp_luma != 0 && allow_8x8 {
            let l8 = self.nav.left_mb(addr, self.mbs).is_some_and(|a| self.mbs[a].transform_8x8);
            let t8 = self.nav.top_mb(addr, self.mbs).is_some_and(|a| self.mbs[a].transform_8x8);
            cabac.decode_transform_size_8x8_flag(ctx, l8, t8)
        } else {
            false
        };
        self.mbs[addr].cbp_luma = cbp_luma;
        self.mbs[addr].cbp_chroma = cbp_chroma;
        self.mbs[addr].transform_8x8 = use_8x8;

        let (mut py, mut pu, mut pv) = self.predict_inter_mb(addr);
        if cbp_luma != 0 || cbp_chroma != 0 {
            let dq = cabac.decode_mb_qp_delta(ctx, self.prev_qp_delta_nz);
            self.prev_qp_delta_nz = dq != 0;
            self.cur_qp = (i32::from(self.cur_qp) + dq).rem_euclid(52) as u8;
            self.mbs[addr].qp = self.cur_qp;

            let scan4 = if is_field { &FIELD_SCAN_4X4 } else { &ZIGZAG_4X4 };
            let scan8 = if is_field { &FIELD_SCAN_8X8 } else { &ZIGZAG_8X8 };
            if use_8x8 {
                for sub in 0..4 {
                    let has = (cbp_luma & (1 << sub)) != 0;
                    let sy4 = (sub / 2) * 2;
                    let sx4 = (sub % 2) * 2;
                    if has {
                        let mut zz = [0i32; 64];
                        cabac.decode_residual_block_8x8_scan(ctx, &mut zz, is_field);
                        let mut q = [0i32; 64];
                        for z in 0..64 {
                            q[scan8[z]] = zz[z];
                        }
                        let res = inverse_dct_8x8(&dequantize_8x8_scaled(
                            &q,
                            self.cur_qp,
                            &self.scaling.list8[1],
                        ));
                        let sy = sy4 * 4;
                        let sx = sx4 * 4;
                        for dy in 0..8 {
                            for dx in 0..8 {
                                let idx = (sy + dy) * 16 + sx + dx;
                                py[idx] = (i32::from(py[idx]) + res[dy * 8 + dx]).clamp(0, 255) as u8;
                            }
                        }
                    }
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let b = (sy4 + dy) * 4 + (sx4 + dx);
                            self.mbs[addr].cbf_luma_4x4[b] = u8::from(has);
                            self.mbs[addr].nz_luma[b] = u8::from(has);
                        }
                    }
                }
            } else {
                for (z_idx, &(bx4, by4)) in LUMA_4X4_ZORDER.iter().enumerate() {
                    let sub = z_idx / 4;
                    let b = by4 * 4 + bx4;
                    if (cbp_luma & (1 << sub)) != 0 {
                        let (ca, cb) = self.cabac_cbf_4x4_cond(addr, bx4, by4, false);
                        let mut zz = [0i32; 16];
                        let cbf = cabac.decode_residual_block_scan(ctx, 2, &mut zz, ca, cb, is_field);
                        self.mbs[addr].cbf_luma_4x4[b] = u8::from(cbf);
                        self.mbs[addr].nz_luma[b] = u8::from(cbf);
                        if cbf {
                            let mut q = [0i32; 16];
                            for z in 0..16 {
                                q[scan4[z]] = zz[z];
                            }
                            let res = inverse_dct_4x4(&dequantize_4x4_scaled(
                                &q,
                                self.cur_qp,
                                &self.scaling.list4[3],
                                self.scaling.custom,
                            ));
                            for dy in 0..4 {
                                for dx in 0..4 {
                                    let idx = (by4 * 4 + dy) * 16 + bx4 * 4 + dx;
                                    py[idx] =
                                        (i32::from(py[idx]) + res[dy * 4 + dx]).clamp(0, 255) as u8;
                                }
                            }
                        }
                    }
                }
            }
            self.decode_cabac_chroma_residual(
                cabac, ctx, addr, cbp_chroma, false, is_field, &mut pu, &mut pv,
            );
        } else {
            self.prev_qp_delta_nz = false;
            self.mbs[addr].qp = self.cur_qp;
        }
        self.write_mb_luma(addr, &py);
        self.write_mb_chroma(addr, &pu, &pv);
        self.mbs[addr].decoded = true;
        Ok(())
    }

    fn decode_cabac_intra_mb(
        &mut self,
        cabac: &mut CabacDecoder<'_>,
        ctx: &mut [CabacCtx; 460],
        addr: usize,
        it: u32,
    ) -> Result<(), String> {
        let is_field = self.mbs[addr].is_field;
        self.mbs[addr].is_intra = true;
        self.mbs[addr].is_skip = false;
        self.mbs[addr].is_direct = false;
        self.mbs[addr].ref_l0 = [-1; 16];
        self.mbs[addr].ref_l1 = [-1; 16];

        // I_PCM
        if it == 25 {
            let mut pcm = [0u8; 384];
            cabac.read_pcm_bytes(&mut pcm)?;
            let mut py = [0u8; 256];
            let mut pu = [0u8; 64];
            let mut pv = [0u8; 64];
            py.copy_from_slice(&pcm[..256]);
            pu.copy_from_slice(&pcm[256..320]);
            pv.copy_from_slice(&pcm[320..384]);
            self.write_mb_luma(addr, &py);
            self.write_mb_chroma(addr, &pu, &pv);
            self.mbs[addr].is_pcm = true;
            self.mbs[addr].qp = 0;
            self.mbs[addr].cbp_luma = 0x0F;
            self.mbs[addr].cbp_chroma = 2;
            self.mbs[addr].cbf_luma_dc = 1;
            self.mbs[addr].cbf_chroma_dc_u = 1;
            self.mbs[addr].cbf_chroma_dc_v = 1;
            self.mbs[addr].cbf_luma_4x4 = [1; 16];
            self.mbs[addr].cbf_chroma_ac_u = [1; 4];
            self.mbs[addr].cbf_chroma_ac_v = [1; 4];
            self.mbs[addr].nz_luma = [16; 16];
            self.mbs[addr].nz_u = [16; 4];
            self.mbs[addr].nz_v = [16; 4];
            self.prev_qp_delta_nz = false;
            self.mbs[addr].decoded = true;
            return Ok(());
        }

        let scan4 = if is_field { &FIELD_SCAN_4X4 } else { &ZIGZAG_4X4 };
        let scan8 = if is_field { &FIELD_SCAN_8X8 } else { &ZIGZAG_8X8 };
        let (left_chroma_nz, top_chroma_nz) = (
            self.nav
                .left_mb(addr, self.mbs)
                .is_some_and(|a| self.mbs[a].is_intra && !self.mbs[a].is_pcm && self.mbs[a].chroma_pred_mode != 0),
            self.nav
                .top_mb(addr, self.mbs)
                .is_some_and(|a| self.mbs[a].is_intra && !self.mbs[a].is_pcm && self.mbs[a].chroma_pred_mode != 0),
        );
        let (_, _, bx, by) = self.nav.luma_origin(addr, is_field, self.bottom_field_flag);
        let (_, _, cbx, cby) = self.nav.chroma_origin(addr, is_field, self.bottom_field_flag);
        let top_mb_avail = self.nav.top_mb(addr, self.mbs).is_some_and(|a| {
            !self.pps.constrained_intra_pred || self.mbs[a].is_intra
        });
        let left_mb_avail = self.nav.left_mb(addr, self.mbs).is_some_and(|a| {
            !self.pps.constrained_intra_pred || self.mbs[a].is_intra
        });

        if it == 0 {
            // I_4x4 or I_8x8
            let use_8x8 = if self.pps.transform_8x8_mode_flag {
                let l8 = self.nav.left_mb(addr, self.mbs).is_some_and(|a| self.mbs[a].transform_8x8);
                let t8 = self.nav.top_mb(addr, self.mbs).is_some_and(|a| self.mbs[a].transform_8x8);
                cabac.decode_transform_size_8x8_flag(ctx, l8, t8)
            } else {
                false
            };
            self.mbs[addr].is_i4x4 = true;
            self.mbs[addr].transform_8x8 = use_8x8;

            let mode_positions: &[(usize, usize)] = if use_8x8 {
                &[(0, 0), (2, 0), (0, 2), (2, 2)]
            } else {
                &LUMA_4X4_ZORDER
            };
            for &(dx, dy) in mode_positions {
                let pred_mode = self.intra4_predicted_mode(addr, dx, dy);
                let mode = cabac.decode_intra4x4_pred_mode(ctx, pred_mode);
                let span = if use_8x8 { 2 } else { 1 };
                for yy in 0..span {
                    for xx in 0..span {
                        self.mbs[addr].intra4_modes[(dy + yy) * 4 + (dx + xx)] = mode;
                    }
                }
            }
            let chroma_mode = cabac.decode_intra_chroma_pred_mode(ctx, left_chroma_nz, top_chroma_nz);
            self.mbs[addr].chroma_pred_mode = chroma_mode;

            let (cc_a, cc_b) = self.cabac_cbp_chroma_cond(addr);
            let (cbp_luma, cbp_chroma) = cabac.decode_cbp(
                ctx,
                |i, cur| self.cabac_cbp_luma_cond(addr, i, cur),
                cc_a,
                cc_b,
            );
            self.mbs[addr].cbp_luma = cbp_luma;
            self.mbs[addr].cbp_chroma = cbp_chroma;

            if cbp_luma != 0 || cbp_chroma != 0 {
                let dq = cabac.decode_mb_qp_delta(ctx, self.prev_qp_delta_nz);
                self.prev_qp_delta_nz = dq != 0;
                self.cur_qp = (i32::from(self.cur_qp) + dq).rem_euclid(52) as u8;
            } else {
                self.prev_qp_delta_nz = false;
            }
            self.mbs[addr].qp = self.cur_qp;

            if use_8x8 {
                for (sub, &(dx, dy)) in [(0usize, 0usize), (2, 0), (0, 2), (2, 2)].iter().enumerate() {
                    let has = (cbp_luma & (1 << sub)) != 0;
                    let mut q = [0i32; 64];
                    if has {
                        let mut zz = [0i32; 64];
                        cabac.decode_residual_block_8x8_scan(ctx, &mut zz, is_field);
                        for z in 0..64 {
                            q[scan8[z]] = zz[z];
                        }
                    }
                    let res = inverse_dct_8x8(&dequantize_8x8_scaled(
                        &q,
                        self.cur_qp,
                        &self.scaling.list8[0],
                    ));
                    let (ta, la, tra, tla) = self.intra_block_avail(addr, dx, dy, 2);
                    let pred = {
                        let view = self.luma_view(addr);
                        intra8_pred_view(
                            &view,
                            bx + dx * 4,
                            by + dy * 4,
                            self.mbs[addr].intra4_modes[dy * 4 + dx],
                            ta,
                            la,
                            tra,
                            tla,
                        )
                    };
                    self.write_block_8x8(addr, dx * 4, dy * 4, &pred, &res);
                    for yy in 0..2 {
                        for xx in 0..2 {
                            let b = (dy + yy) * 4 + (dx + xx);
                            self.mbs[addr].cbf_luma_4x4[b] = u8::from(has);
                            self.mbs[addr].nz_luma[b] = u8::from(has);
                        }
                    }
                }
            } else {
                for (z_idx, &(dx, dy)) in LUMA_4X4_ZORDER.iter().enumerate() {
                    let sub = z_idx / 4;
                    let b = dy * 4 + dx;
                    let mut q = [0i32; 16];
                    if (cbp_luma & (1 << sub)) != 0 {
                        let (ca, cb) = self.cabac_cbf_4x4_cond(addr, dx, dy, true);
                        let mut zz = [0i32; 16];
                        let cbf = cabac.decode_residual_block_scan(ctx, 2, &mut zz, ca, cb, is_field);
                        self.mbs[addr].cbf_luma_4x4[b] = u8::from(cbf);
                        self.mbs[addr].nz_luma[b] = u8::from(cbf);
                        if cbf {
                            for z in 0..16 {
                                q[scan4[z]] = zz[z];
                            }
                        }
                    }
                    let res = inverse_dct_4x4(&dequantize_4x4_scaled(
                        &q,
                        self.cur_qp,
                        &self.scaling.list4[0],
                        self.scaling.custom,
                    ));
                    let (ta, la, tra, tla) = self.intra_block_avail(addr, dx, dy, 1);
                    let pred = {
                        let view = self.luma_view(addr);
                        intra4_pred_view(
                            &view,
                            bx + dx * 4,
                            by + dy * 4,
                            self.mbs[addr].intra4_modes[b],
                            ta,
                            la,
                            tra,
                            tla,
                        )
                    };
                    self.write_block_4x4(addr, dx * 4, dy * 4, &pred, &res);
                }
            }

            let (mut pu, mut pv) = {
                let (vu, vv) = self.chroma_views(addr);
                (
                    intra_chroma_pred_view(&vu, cbx, cby, u32::from(chroma_mode), top_mb_avail, left_mb_avail),
                    intra_chroma_pred_view(&vv, cbx, cby, u32::from(chroma_mode), top_mb_avail, left_mb_avail),
                )
            };
            self.decode_cabac_chroma_residual(
                cabac, ctx, addr, cbp_chroma, true, is_field, &mut pu, &mut pv,
            );
            self.write_mb_chroma(addr, &pu, &pv);
            self.mbs[addr].decoded = true;
            return Ok(());
        }

        // I_16x16 (it in 1..=24)
        let t = it - 1;
        let pred_mode = t % 4;
        let cbp_chroma = ((t / 4) % 3) as u8;
        let has_luma_ac = t >= 12;
        let chroma_mode = cabac.decode_intra_chroma_pred_mode(ctx, left_chroma_nz, top_chroma_nz);
        let dq = cabac.decode_mb_qp_delta(ctx, self.prev_qp_delta_nz);
        self.prev_qp_delta_nz = dq != 0;
        self.cur_qp = (i32::from(self.cur_qp) + dq).rem_euclid(52) as u8;
        self.mbs[addr].qp = self.cur_qp;
        self.mbs[addr].chroma_pred_mode = chroma_mode;
        self.mbs[addr].cbp_luma = if has_luma_ac { 0x0F } else { 0 };
        self.mbs[addr].cbp_chroma = cbp_chroma;

        let (ca, cb) = self.cabac_cbf_mb_cond(addr, 0, true);
        let mut dc_zz = [0i32; 16];
        let dc_cbf = cabac.decode_residual_block_scan(ctx, 0, &mut dc_zz, ca, cb, is_field);
        self.mbs[addr].cbf_luma_dc = u8::from(dc_cbf);
        let mut dc_q = [0i32; 16];
        for z in 0..16 {
            dc_q[scan4[z]] = dc_zz[z];
        }
        let dq_dc = dequantize_luma_dc_scaled(
            &dc_q,
            self.cur_qp,
            self.scaling.list4[0][0],
            self.scaling.custom,
        );

        let mut ac_dq = [[0i32; 16]; 16];
        if has_luma_ac {
            for &(dx, dy) in &LUMA_4X4_ZORDER {
                let b = dy * 4 + dx;
                let (ca, cb) = self.cabac_cbf_4x4_cond(addr, dx, dy, true);
                let mut ac_zz = [0i32; 15];
                let cbf = cabac.decode_residual_block_scan(ctx, 1, &mut ac_zz, ca, cb, is_field);
                self.mbs[addr].cbf_luma_4x4[b] = u8::from(cbf);
                self.mbs[addr].nz_luma[b] = u8::from(cbf);
                if cbf {
                    let mut q = [0i32; 16];
                    for z in 1..16 {
                        q[scan4[z]] = ac_zz[z - 1];
                    }
                    ac_dq[b] = dequantize_4x4_scaled(
                        &q,
                        self.cur_qp,
                        &self.scaling.list4[0],
                        self.scaling.custom,
                    );
                }
            }
        }

        let mut py = {
            let view = self.luma_view(addr);
            intra16_pred_view(&view, bx, by, pred_mode, top_mb_avail, left_mb_avail)
        };
        for blk_y in 0..4 {
            for blk_x in 0..4 {
                let b = blk_y * 4 + blk_x;
                let mut dq_blk = ac_dq[b];
                dq_blk[0] = dq_dc[b];
                let idct = inverse_dct_4x4(&dq_blk);
                for dy in 0..4 {
                    for dx in 0..4 {
                        let idx = (blk_y * 4 + dy) * 16 + blk_x * 4 + dx;
                        py[idx] = (i32::from(py[idx]) + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                    }
                }
            }
        }
        self.write_mb_luma(addr, &py);

        let (mut pu, mut pv) = {
            let (vu, vv) = self.chroma_views(addr);
            (
                intra_chroma_pred_view(&vu, cbx, cby, u32::from(chroma_mode), top_mb_avail, left_mb_avail),
                intra_chroma_pred_view(&vv, cbx, cby, u32::from(chroma_mode), top_mb_avail, left_mb_avail),
            )
        };
        self.decode_cabac_chroma_residual(
            cabac, ctx, addr, cbp_chroma, true, is_field, &mut pu, &mut pv,
        );
        self.write_mb_chroma(addr, &pu, &pv);
        self.mbs[addr].decoded = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_cabac_chroma_residual(
        &mut self,
        cabac: &mut CabacDecoder<'_>,
        ctx: &mut [CabacCtx; 460],
        addr: usize,
        cbp_chroma: u8,
        is_intra: bool,
        is_field: bool,
        pu: &mut [u8; 64],
        pv: &mut [u8; 64],
    ) {
        if cbp_chroma == 0 {
            return;
        }
        let qpc_u = QPC_TABLE[(i32::from(self.cur_qp) + self.pps.chroma_qp_index_offset).clamp(0, 51) as usize];
        let qpc_v = QPC_TABLE[(i32::from(self.cur_qp) + self.pps.second_chroma_qp_index_offset).clamp(0, 51) as usize];
        let scale_u = if is_intra { &self.scaling.list4[1] } else { &self.scaling.list4[4] };
        let scale_v = if is_intra { &self.scaling.list4[2] } else { &self.scaling.list4[5] };
        let scan4 = if is_field { &FIELD_SCAN_4X4 } else { &ZIGZAG_4X4 };

        let mut u_dc = [0i32; 4];
        let mut v_dc = [0i32; 4];
        let (cau, cbu) = self.cabac_cbf_mb_cond(addr, 30, is_intra);
        let u_dc_nz = cabac.decode_residual_block_scan(ctx, 3, &mut u_dc, cau, cbu, is_field);
        self.mbs[addr].cbf_chroma_dc_u = u8::from(u_dc_nz);
        let (cav, cbv) = self.cabac_cbf_mb_cond(addr, 31, is_intra);
        let v_dc_nz = cabac.decode_residual_block_scan(ctx, 3, &mut v_dc, cav, cbv, is_field);
        self.mbs[addr].cbf_chroma_dc_v = u8::from(v_dc_nz);

        let u_dc_dq = dequantize_chroma_dc_scaled(&u_dc, qpc_u, scale_u[0], self.scaling.custom);
        let v_dc_dq = dequantize_chroma_dc_scaled(&v_dc, qpc_v, scale_v[0], self.scaling.custom);

        let mut u_ac_dq = [[0i32; 16]; 4];
        let mut v_ac_dq = [[0i32; 16]; 4];
        if cbp_chroma == 2 {
            for by2 in 0..2 {
                for bx2 in 0..2 {
                    let b = by2 * 2 + bx2;
                    let (ca, cb) = self.cabac_cbf_chroma_ac_cond(addr, bx2, by2, 0, is_intra);
                    let mut zz = [0i32; 15];
                    let cbf = cabac.decode_residual_block_scan(ctx, 4, &mut zz, ca, cb, is_field);
                    self.mbs[addr].cbf_chroma_ac_u[b] = u8::from(cbf);
                    self.mbs[addr].nz_u[b] = u8::from(cbf);
                    if cbf {
                        let mut q = [0i32; 16];
                        for z in 1..16 {
                            q[scan4[z]] = zz[z - 1];
                        }
                        u_ac_dq[b] = dequantize_4x4_scaled(&q, qpc_u, scale_u, self.scaling.custom);
                    }
                }
            }
            for by2 in 0..2 {
                for bx2 in 0..2 {
                    let b = by2 * 2 + bx2;
                    let (ca, cb) = self.cabac_cbf_chroma_ac_cond(addr, bx2, by2, 1, is_intra);
                    let mut zz = [0i32; 15];
                    let cbf = cabac.decode_residual_block_scan(ctx, 4, &mut zz, ca, cb, is_field);
                    self.mbs[addr].cbf_chroma_ac_v[b] = u8::from(cbf);
                    self.mbs[addr].nz_v[b] = u8::from(cbf);
                    if cbf {
                        let mut q = [0i32; 16];
                        for z in 1..16 {
                            q[scan4[z]] = zz[z - 1];
                        }
                        v_ac_dq[b] = dequantize_4x4_scaled(&q, qpc_v, scale_v, self.scaling.custom);
                    }
                }
            }
        }
        for by2 in 0..2 {
            for bx2 in 0..2 {
                let b = by2 * 2 + bx2;
                let mut du = u_ac_dq[b];
                du[0] = u_dc_dq[b];
                let mut dv = v_ac_dq[b];
                dv[0] = v_dc_dq[b];
                let iu = inverse_dct_4x4(&du);
                let iv = inverse_dct_4x4(&dv);
                for dy in 0..4 {
                    for dx in 0..4 {
                        let idx = (by2 * 4 + dy) * 8 + bx2 * 4 + dx;
                        pu[idx] = (i32::from(pu[idx]) + iu[dy * 4 + dx]).clamp(0, 255) as u8;
                        pv[idx] = (i32::from(pv[idx]) + iv[dy * 4 + dx]).clamp(0, 255) as u8;
                    }
                }
            }
        }
    }

    // --------------------------------------------------- CAVLC slice decoding

    fn cavlc_nc_luma(&self, addr: usize, bx4: usize, by4: usize) -> i32 {
        let a = self
            .nav
            .block_neighbor(addr, bx4, by4, -1, 0, self.mbs)
            .map(|(na, nx, ny)| i32::from(self.mbs[na].nz_luma[ny * 4 + nx]));
        let b = self
            .nav
            .block_neighbor(addr, bx4, by4, 0, -1, self.mbs)
            .map(|(na, nx, ny)| i32::from(self.mbs[na].nz_luma[ny * 4 + nx]));
        match (a, b) {
            (Some(x), Some(y)) => (x + y + 1) >> 1,
            (Some(x), None) | (None, Some(x)) => x,
            (None, None) => 0,
        }
    }

    fn cavlc_nc_chroma(&self, addr: usize, bx2: usize, by2: usize, plane: usize) -> i32 {
        let get = |dx: i32, dy: i32| {
            self.nav
                .chroma_block_neighbor(addr, bx2, by2, dx, dy, self.mbs)
                .map(|(na, nx, ny)| {
                    if plane == 0 {
                        i32::from(self.mbs[na].nz_u[ny * 2 + nx])
                    } else {
                        i32::from(self.mbs[na].nz_v[ny * 2 + nx])
                    }
                })
        };
        match (get(-1, 0), get(0, -1)) {
            (Some(x), Some(y)) => (x + y + 1) >> 1,
            (Some(x), None) | (None, Some(x)) => x,
            (None, None) => 0,
        }
    }

    fn decode_slice_cavlc(&mut self, br: &mut BitReader<'_>, start_addr: usize) -> Result<(), String> {
        let total = self.mbs.len();
        let is_p = self.slice_type == 0;
        let is_b = self.slice_type == 1;
        let mut addr = start_addr;

        while addr < total {
            if is_p || is_b {
                let skip_run = br.read_ue()? as usize;
                for _ in 0..skip_run {
                    if addr >= total {
                        return Err("h264 skip_run exceeds frame MB count".into());
                    }
                    self.mbs[addr].slice_id = self.slice_id;
                    if self.nav.mbaff {
                        if (addr & 1) == 0 {
                            let (lp, tp) =
                                self.nav.mbaff_pair_neighbors(addr >> 1, self.slice_id, self.mbs);
                            let f = lp
                                .or(tp)
                                .is_some_and(|a| self.mbs[a].is_field);
                            self.mbs[addr].is_field = f;
                            if addr + 1 < total {
                                self.mbs[addr + 1].is_field = f;
                            }
                        }
                    } else {
                        self.mbs[addr].is_field = self.nav.field_pic;
                    }
                    self.apply_skip_mb(addr);
                    addr += 1;
                }
                if addr >= total {
                    break;
                }
                // Check if slice ended cleanly after trailing skip_run
                if !more_rbsp_data(br.data, br.bit_pos) {
                    break;
                }
            }
            self.mbs[addr].slice_id = self.slice_id;
            if self.nav.mbaff {
                if (addr & 1) == 0 || self.mbs[addr - 1].is_skip {
                    let f = br.read_bit()? != 0;
                    let top = addr & !1;
                    self.mbs[top].is_field = f;
                    if top + 1 < total {
                        self.mbs[top + 1].is_field = f;
                    }
                }
            } else {
                self.mbs[addr].is_field = self.nav.field_pic;
            }
            self.decode_cavlc_mb(br, addr)?;
            addr += 1;
            if !more_rbsp_data(br.data, br.bit_pos) {
                break;
            }
        }
        Ok(())
    }

    fn decode_cavlc_mb(&mut self, br: &mut BitReader<'_>, addr: usize) -> Result<(), String> {
        let is_p = self.slice_type == 0;
        let is_b = self.slice_type == 1;
        let mb_type = br.read_ue()?;
        let intra_type = if !is_p && !is_b {
            Some(mb_type)
        } else if is_p && mb_type >= 5 {
            Some(mb_type - 5)
        } else if is_b && mb_type >= 23 {
            Some(mb_type - 23)
        } else {
            None
        };
        if let Some(it) = intra_type {
            return self.decode_cavlc_intra_mb(br, addr, it);
        }

        // Inter CAVLC
        self.mbs[addr].is_intra = false;
        self.mbs[addr].is_skip = false;
        self.mbs[addr].is_direct = is_b && mb_type == 0;
        let is_field = self.mbs[addr].is_field;
        let mut allow_8x8 = self.pps.transform_8x8_mode_flag;

        if is_p {
            let max_r0 = self.active_ref_max(is_field, 0);
            match mb_type {
                0 => {
                    let r0 = read_te(br, max_r0)? as i8;
                    let (mx, my) = self.predict_mv(addr, 0, 0, 4, 4, 0, r0, false);
                    let dx = br.read_se()?;
                    let dy = br.read_se()?;
                    self.fill_part(addr, 0, 0, 4, 4, 0, r0, (mx + dx, my + dy), (dx, dy));
                }
                1 | 2 => {
                    let parts: [(usize, usize, usize, usize); 2] = if mb_type == 1 {
                        [(0, 0, 4, 2), (0, 2, 4, 2)]
                    } else {
                        [(0, 0, 2, 4), (2, 0, 2, 4)]
                    };
                    let mut refs = [0i8; 2];
                    for (pi, &(px, py, pw, ph)) in parts.iter().enumerate() {
                        refs[pi] = read_te(br, max_r0)? as i8;
                        self.fill_ref_only(addr, px, py, pw, ph, 0, refs[pi]);
                    }
                    for (pi, &(px, py, pw, ph)) in parts.iter().enumerate() {
                        let (mx, my) = self.predict_mv(addr, px, py, pw, ph, 0, refs[pi], false);
                        let dx = br.read_se()?;
                        let dy = br.read_se()?;
                        self.fill_part(addr, px, py, pw, ph, 0, refs[pi], (mx + dx, my + dy), (dx, dy));
                    }
                }
                3 | 4 => {
                    let mut sub_types = [0u32; 4];
                    for st in &mut sub_types {
                        *st = br.read_ue()?;
                        if *st > 3 {
                            return Err("invalid P sub_mb_type".into());
                        }
                        if *st != 0 {
                            allow_8x8 = false;
                        }
                    }
                    let mut sub_refs = [0i8; 4];
                    if mb_type == 3 {
                        for sub in 0..4 {
                            let sx = (sub % 2) * 2;
                            let sy = (sub / 2) * 2;
                            sub_refs[sub] = read_te(br, max_r0)? as i8;
                            self.fill_ref_only(addr, sx, sy, 2, 2, 0, sub_refs[sub]);
                        }
                    }
                    for (sub, &st) in sub_types.iter().enumerate() {
                        let sx = (sub % 2) * 2;
                        let sy = (sub / 2) * 2;
                        let subs: &[(usize, usize, usize, usize)] = match st {
                            0 => &[(0, 0, 2, 2)],
                            1 => &[(0, 0, 2, 1), (0, 1, 2, 1)],
                            2 => &[(0, 0, 1, 2), (1, 0, 1, 2)],
                            _ => &[(0, 0, 1, 1), (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 1, 1)],
                        };
                        for &(ox, oy, pw, ph) in subs {
                            let (px, py) = (sx + ox, sy + oy);
                            let (mx, my) = self.predict_mv(addr, px, py, pw, ph, 0, sub_refs[sub], false);
                            let dx = br.read_se()?;
                            let dy = br.read_se()?;
                            self.fill_part(addr, px, py, pw, ph, 0, sub_refs[sub], (mx + dx, my + dy), (dx, dy));
                        }
                    }
                }
                _ => return Err(format!("unsupported P mb_type {mb_type}")),
            }
        } else {
            let max_r0 = self.active_ref_max(is_field, 0);
            let max_r1 = self.active_ref_max(is_field, 1);
            match mb_type {
                0 => {
                    if !self.sps.direct_8x8_inference {
                        allow_8x8 = false;
                    }
                    for sub in 0..4 {
                        self.derive_direct_sub_mb(addr, sub);
                    }
                }
                1..=3 => {
                    let dir = match mb_type {
                        1 => PredDir::L0,
                        2 => PredDir::L1,
                        _ => PredDir::Bi,
                    };
                    let r0 = if matches!(dir, PredDir::L0 | PredDir::Bi) {
                        read_te(br, max_r0)? as i8
                    } else {
                        -1
                    };
                    let r1 = if matches!(dir, PredDir::L1 | PredDir::Bi) {
                        read_te(br, max_r1)? as i8
                    } else {
                        -1
                    };
                    if r0 >= 0 {
                        let (mx, my) = self.predict_mv(addr, 0, 0, 4, 4, 0, r0, false);
                        let dx = br.read_se()?;
                        let dy = br.read_se()?;
                        self.fill_part(addr, 0, 0, 4, 4, 0, r0, (mx + dx, my + dy), (dx, dy));
                    }
                    if r1 >= 0 {
                        let (mx, my) = self.predict_mv(addr, 0, 0, 4, 4, 1, r1, false);
                        let dx = br.read_se()?;
                        let dy = br.read_se()?;
                        self.fill_part(addr, 0, 0, 4, 4, 1, r1, (mx + dx, my + dy), (dx, dy));
                    }
                }
                4..=21 => {
                    let (is_16x8, d0, d1) = B_PART_TABLE[(mb_type - 4) as usize];
                    let parts: [(usize, usize, usize, usize, PredDir); 2] = if is_16x8 {
                        [(0, 0, 4, 2, d0), (0, 2, 4, 2, d1)]
                    } else {
                        [(0, 0, 2, 4, d0), (2, 0, 2, 4, d1)]
                    };
                    let mut r0s = [-1i8; 2];
                    let mut r1s = [-1i8; 2];
                    for (pi, &(px, py, pw, ph, dir)) in parts.iter().enumerate() {
                        if matches!(dir, PredDir::L0 | PredDir::Bi) {
                            r0s[pi] = read_te(br, max_r0)? as i8;
                            self.fill_ref_only(addr, px, py, pw, ph, 0, r0s[pi]);
                        }
                    }
                    for (pi, &(px, py, pw, ph, dir)) in parts.iter().enumerate() {
                        if matches!(dir, PredDir::L1 | PredDir::Bi) {
                            r1s[pi] = read_te(br, max_r1)? as i8;
                            self.fill_ref_only(addr, px, py, pw, ph, 1, r1s[pi]);
                        }
                    }
                    for (pi, &(px, py, pw, ph, _)) in parts.iter().enumerate() {
                        if r0s[pi] >= 0 {
                            let (mx, my) = self.predict_mv(addr, px, py, pw, ph, 0, r0s[pi], false);
                            let dx = br.read_se()?;
                            let dy = br.read_se()?;
                            self.fill_part(addr, px, py, pw, ph, 0, r0s[pi], (mx + dx, my + dy), (dx, dy));
                        }
                    }
                    for (pi, &(px, py, pw, ph, _)) in parts.iter().enumerate() {
                        if r1s[pi] >= 0 {
                            let (mx, my) = self.predict_mv(addr, px, py, pw, ph, 1, r1s[pi], false);
                            let dx = br.read_se()?;
                            let dy = br.read_se()?;
                            self.fill_part(addr, px, py, pw, ph, 1, r1s[pi], (mx + dx, my + dy), (dx, dy));
                        }
                    }
                }
                22 => {
                    let mut sub_types = [0u8; 4];
                    for st in &mut sub_types {
                        let v = br.read_ue()?;
                        if v > 12 {
                            return Err("invalid B sub_mb_type".into());
                        }
                        *st = v as u8;
                        if *st > 3 || (*st == 0 && !self.sps.direct_8x8_inference) {
                            allow_8x8 = false;
                        }
                    }
                    let mut r0s = [-1i8; 4];
                    let mut r1s = [-1i8; 4];
                    for (sub, &st) in sub_types.iter().enumerate() {
                        if b_sub_uses_l0(st) {
                            let sx = (sub % 2) * 2;
                            let sy = (sub / 2) * 2;
                            r0s[sub] = read_te(br, max_r0)? as i8;
                            self.fill_ref_only(addr, sx, sy, 2, 2, 0, r0s[sub]);
                        }
                    }
                    for (sub, &st) in sub_types.iter().enumerate() {
                        if b_sub_uses_l1(st) {
                            let sx = (sub % 2) * 2;
                            let sy = (sub / 2) * 2;
                            r1s[sub] = read_te(br, max_r1)? as i8;
                            self.fill_ref_only(addr, sx, sy, 2, 2, 1, r1s[sub]);
                        }
                    }
                    for (sub, &st) in sub_types.iter().enumerate() {
                        if st == 0 {
                            self.mbs[addr].sub_direct_mask |= 1 << sub;
                            self.derive_direct_sub_mb(addr, sub);
                            continue;
                        }
                        if b_sub_uses_l0(st) {
                            let sx = (sub % 2) * 2;
                            let sy = (sub / 2) * 2;
                            for &(ox, oy, pw, ph) in b_sub_parts(st) {
                                let (px, py) = (sx + ox, sy + oy);
                                let (mx, my) = self.predict_mv(addr, px, py, pw, ph, 0, r0s[sub], false);
                                let dx = br.read_se()?;
                                let dy = br.read_se()?;
                                self.fill_part(addr, px, py, pw, ph, 0, r0s[sub], (mx + dx, my + dy), (dx, dy));
                            }
                        }
                    }
                    for (sub, &st) in sub_types.iter().enumerate() {
                        if b_sub_uses_l1(st) {
                            let sx = (sub % 2) * 2;
                            let sy = (sub / 2) * 2;
                            for &(ox, oy, pw, ph) in b_sub_parts(st) {
                                let (px, py) = (sx + ox, sy + oy);
                                let (mx, my) = self.predict_mv(addr, px, py, pw, ph, 1, r1s[sub], false);
                                let dx = br.read_se()?;
                                let dy = br.read_se()?;
                                self.fill_part(addr, px, py, pw, ph, 1, r1s[sub], (mx + dx, my + dy), (dx, dy));
                            }
                        }
                    }
                }
                _ => return Err(format!("unsupported B mb_type {mb_type}")),
            }
        }

        let cbp_code = br.read_ue()? as usize;
        let cbp = *INTER_CODENUM_TO_CBP
            .get(cbp_code)
            .ok_or_else(|| format!("invalid inter CBP codeNum {cbp_code}"))?;
        let cbp_luma = cbp & 0x0F;
        let cbp_chroma = cbp >> 4;
        let use_8x8 = if cbp_luma != 0 && allow_8x8 {
            br.read_bit()? != 0
        } else {
            false
        };
        self.mbs[addr].cbp_luma = cbp_luma;
        self.mbs[addr].cbp_chroma = cbp_chroma;
        self.mbs[addr].transform_8x8 = use_8x8;

        let (mut py, mut pu, mut pv) = self.predict_inter_mb(addr);
        if cbp != 0 {
            self.cur_qp = (i32::from(self.cur_qp) + br.read_se()?).rem_euclid(52) as u8;
            self.mbs[addr].qp = self.cur_qp;
            let scan4 = if is_field { &FIELD_SCAN_4X4 } else { &ZIGZAG_4X4 };
            let scan8 = if is_field { &FIELD_SCAN_8X8 } else { &ZIGZAG_8X8 };
            if use_8x8 {
                for sub in 0..4 {
                    if (cbp_luma & (1 << sub)) == 0 {
                        continue;
                    }
                    let mut q = [0i32; 64];
                    let sy4 = (sub / 2) * 2;
                    let sx4 = (sub % 2) * 2;
                    for i4 in 0..4 {
                        let bx4 = sx4 + (i4 & 1);
                        let by4 = sy4 + (i4 >> 1);
                        let nc = self.cavlc_nc_luma(addr, bx4, by4);
                        let mut zz = [0i32; 16];
                        let tc = read_cavlc_block(br, nc, &mut zz)?;
                        self.mbs[addr].nz_luma[by4 * 4 + bx4] = tc as u8;
                        for z in 0..16 {
                            q[scan8[4 * z + i4]] = zz[z];
                        }
                    }
                    let res = inverse_dct_8x8(&dequantize_8x8_scaled(
                        &q,
                        self.cur_qp,
                        &self.scaling.list8[1],
                    ));
                    for dy in 0..8 {
                        for dx in 0..8 {
                            let idx = (sy4 * 4 + dy) * 16 + sx4 * 4 + dx;
                            py[idx] = (i32::from(py[idx]) + res[dy * 8 + dx]).clamp(0, 255) as u8;
                        }
                    }
                }
            } else {
                for (z_idx, &(bx4, by4)) in LUMA_4X4_ZORDER.iter().enumerate() {
                    let sub = z_idx / 4;
                    if (cbp_luma & (1 << sub)) == 0 {
                        continue;
                    }
                    let nc = self.cavlc_nc_luma(addr, bx4, by4);
                    let mut zz = [0i32; 16];
                    let tc = read_cavlc_block(br, nc, &mut zz)?;
                    self.mbs[addr].nz_luma[by4 * 4 + bx4] = tc as u8;
                    if tc > 0 {
                        let mut q = [0i32; 16];
                        for z in 0..16 {
                            q[scan4[z]] = zz[z];
                        }
                        let res = inverse_dct_4x4(&dequantize_4x4_scaled(
                            &q,
                            self.cur_qp,
                            &self.scaling.list4[3],
                            self.scaling.custom,
                        ));
                        for dy in 0..4 {
                            for dx in 0..4 {
                                let idx = (by4 * 4 + dy) * 16 + bx4 * 4 + dx;
                                py[idx] =
                                    (i32::from(py[idx]) + res[dy * 4 + dx]).clamp(0, 255) as u8;
                            }
                        }
                    }
                }
            }
            self.decode_cavlc_chroma_residual(br, addr, cbp_chroma, false, is_field, &mut pu, &mut pv)?;
        } else {
            self.mbs[addr].qp = self.cur_qp;
        }
        self.write_mb_luma(addr, &py);
        self.write_mb_chroma(addr, &pu, &pv);
        self.mbs[addr].decoded = true;
        Ok(())
    }

    fn decode_cavlc_intra_mb(
        &mut self,
        br: &mut BitReader<'_>,
        addr: usize,
        it: u32,
    ) -> Result<(), String> {
        let is_field = self.mbs[addr].is_field;
        self.mbs[addr].is_intra = true;
        self.mbs[addr].ref_l0 = [-1; 16];
        self.mbs[addr].ref_l1 = [-1; 16];

        if it == 25 {
            // I_PCM in CAVLC
            while br.bit_pos % 8 != 0 {
                let _ = br.read_bit()?;
            }
            let mut py = [0u8; 256];
            let mut pu = [0u8; 64];
            let mut pv = [0u8; 64];
            for b in &mut py {
                *b = br.read_bits(8)? as u8;
            }
            for b in &mut pu {
                *b = br.read_bits(8)? as u8;
            }
            for b in &mut pv {
                *b = br.read_bits(8)? as u8;
            }
            self.write_mb_luma(addr, &py);
            self.write_mb_chroma(addr, &pu, &pv);
            self.mbs[addr].is_pcm = true;
            self.mbs[addr].qp = 0;
            self.mbs[addr].nz_luma = [16; 16];
            self.mbs[addr].nz_u = [16; 4];
            self.mbs[addr].nz_v = [16; 4];
            self.mbs[addr].decoded = true;
            return Ok(());
        }

        let scan4 = if is_field { &FIELD_SCAN_4X4 } else { &ZIGZAG_4X4 };
        let scan8 = if is_field { &FIELD_SCAN_8X8 } else { &ZIGZAG_8X8 };
        let (_, _, bx, by) = self.nav.luma_origin(addr, is_field, self.bottom_field_flag);
        let (_, _, cbx, cby) = self.nav.chroma_origin(addr, is_field, self.bottom_field_flag);
        let top_mb_avail = self.nav.top_mb(addr, self.mbs).is_some_and(|a| {
            !self.pps.constrained_intra_pred || self.mbs[a].is_intra
        });
        let left_mb_avail = self.nav.left_mb(addr, self.mbs).is_some_and(|a| {
            !self.pps.constrained_intra_pred || self.mbs[a].is_intra
        });

        if it == 0 {
            let use_8x8 = if self.pps.transform_8x8_mode_flag {
                br.read_bit()? != 0
            } else {
                false
            };
            self.mbs[addr].is_i4x4 = true;
            self.mbs[addr].transform_8x8 = use_8x8;
            let mode_positions: &[(usize, usize)] = if use_8x8 {
                &[(0, 0), (2, 0), (0, 2), (2, 2)]
            } else {
                &LUMA_4X4_ZORDER
            };
            for &(dx, dy) in mode_positions {
                let pred = self.intra4_predicted_mode(addr, dx, dy);
                let mode = if br.read_bit()? != 0 {
                    pred
                } else {
                    let rem = br.read_bits(3)? as u8;
                    rem + u8::from(rem >= pred)
                };
                let span = if use_8x8 { 2 } else { 1 };
                for yy in 0..span {
                    for xx in 0..span {
                        self.mbs[addr].intra4_modes[(dy + yy) * 4 + (dx + xx)] = mode;
                    }
                }
            }
            let chroma_mode = br.read_ue()?;
            self.mbs[addr].chroma_pred_mode = chroma_mode as u8;
            let cbp_code = br.read_ue()? as usize;
            let cbp = *INTRA_CODENUM_TO_CBP
                .get(cbp_code)
                .ok_or_else(|| format!("invalid intra CBP codeNum {cbp_code}"))?;
            let cbp_luma = cbp & 0x0F;
            let cbp_chroma = cbp >> 4;
            self.mbs[addr].cbp_luma = cbp_luma;
            self.mbs[addr].cbp_chroma = cbp_chroma;
            if cbp != 0 {
                self.cur_qp = (i32::from(self.cur_qp) + br.read_se()?).rem_euclid(52) as u8;
            }
            self.mbs[addr].qp = self.cur_qp;

            if use_8x8 {
                for (sub, &(dx, dy)) in [(0usize, 0usize), (2, 0), (0, 2), (2, 2)].iter().enumerate() {
                    let mut q = [0i32; 64];
                    if (cbp_luma & (1 << sub)) != 0 {
                        for i4 in 0..4 {
                            let bx4 = dx + (i4 & 1);
                            let by4 = dy + (i4 >> 1);
                            let nc = self.cavlc_nc_luma(addr, bx4, by4);
                            let mut zz = [0i32; 16];
                            let tc = read_cavlc_block(br, nc, &mut zz)?;
                            self.mbs[addr].nz_luma[by4 * 4 + bx4] = tc as u8;
                            for z in 0..16 {
                                q[scan8[4 * z + i4]] = zz[z];
                            }
                        }
                    }
                    let res = inverse_dct_8x8(&dequantize_8x8_scaled(
                        &q,
                        self.cur_qp,
                        &self.scaling.list8[0],
                    ));
                    let (ta, la, tra, tla) = self.intra_block_avail(addr, dx, dy, 2);
                    let pred = {
                        let view = self.luma_view(addr);
                        intra8_pred_view(
                            &view,
                            bx + dx * 4,
                            by + dy * 4,
                            self.mbs[addr].intra4_modes[dy * 4 + dx],
                            ta,
                            la,
                            tra,
                            tla,
                        )
                    };
                    self.write_block_8x8(addr, dx * 4, dy * 4, &pred, &res);
                }
            } else {
                for (z_idx, &(dx, dy)) in LUMA_4X4_ZORDER.iter().enumerate() {
                    let sub = z_idx / 4;
                    let b = dy * 4 + dx;
                    let mut q = [0i32; 16];
                    if (cbp_luma & (1 << sub)) != 0 {
                        let nc = self.cavlc_nc_luma(addr, dx, dy);
                        let mut zz = [0i32; 16];
                        let tc = read_cavlc_block(br, nc, &mut zz)?;
                        self.mbs[addr].nz_luma[b] = tc as u8;
                        for z in 0..16 {
                            q[scan4[z]] = zz[z];
                        }
                    }
                    let res = inverse_dct_4x4(&dequantize_4x4_scaled(
                        &q,
                        self.cur_qp,
                        &self.scaling.list4[0],
                        self.scaling.custom,
                    ));
                    let (ta, la, tra, tla) = self.intra_block_avail(addr, dx, dy, 1);
                    let pred = {
                        let view = self.luma_view(addr);
                        intra4_pred_view(
                            &view,
                            bx + dx * 4,
                            by + dy * 4,
                            self.mbs[addr].intra4_modes[b],
                            ta,
                            la,
                            tra,
                            tla,
                        )
                    };
                    self.write_block_4x4(addr, dx * 4, dy * 4, &pred, &res);
                }
            }

            let (mut pu, mut pv) = {
                let (vu, vv) = self.chroma_views(addr);
                (
                    intra_chroma_pred_view(&vu, cbx, cby, chroma_mode, top_mb_avail, left_mb_avail),
                    intra_chroma_pred_view(&vv, cbx, cby, chroma_mode, top_mb_avail, left_mb_avail),
                )
            };
            self.decode_cavlc_chroma_residual(br, addr, cbp_chroma, true, is_field, &mut pu, &mut pv)?;
            self.write_mb_chroma(addr, &pu, &pv);
            self.mbs[addr].decoded = true;
            return Ok(());
        }

        if it > 24 {
            return Err(format!("unsupported intra mb_type {it}"));
        }
        let t = it - 1;
        let pred_mode = t % 4;
        let cbp_chroma = ((t / 4) % 3) as u8;
        let has_luma_ac = t >= 12;
        let chroma_mode = br.read_ue()?;
        self.cur_qp = (i32::from(self.cur_qp) + br.read_se()?).rem_euclid(52) as u8;
        self.mbs[addr].qp = self.cur_qp;
        self.mbs[addr].chroma_pred_mode = chroma_mode as u8;
        self.mbs[addr].cbp_luma = if has_luma_ac { 0x0F } else { 0 };
        self.mbs[addr].cbp_chroma = cbp_chroma;

        let dc_nc = self.cavlc_nc_luma(addr, 0, 0);
        let mut dc_zz = [0i32; 16];
        read_cavlc_block(br, dc_nc, &mut dc_zz)?;
        let mut dc_q = [0i32; 16];
        for z in 0..16 {
            dc_q[scan4[z]] = dc_zz[z];
        }
        let dq_dc = dequantize_luma_dc_scaled(
            &dc_q,
            self.cur_qp,
            self.scaling.list4[0][0],
            self.scaling.custom,
        );

        let mut ac_dq = [[0i32; 16]; 16];
        if has_luma_ac {
            for &(dx, dy) in &LUMA_4X4_ZORDER {
                let b = dy * 4 + dx;
                let nc = self.cavlc_nc_luma(addr, dx, dy);
                let mut ac_zz = [0i32; 15];
                let tc = read_cavlc_block(br, nc, &mut ac_zz)?;
                self.mbs[addr].nz_luma[b] = tc as u8;
                if tc > 0 {
                    let mut q = [0i32; 16];
                    for z in 1..16 {
                        q[scan4[z]] = ac_zz[z - 1];
                    }
                    ac_dq[b] = dequantize_4x4_scaled(
                        &q,
                        self.cur_qp,
                        &self.scaling.list4[0],
                        self.scaling.custom,
                    );
                }
            }
        }
        let mut py = {
            let view = self.luma_view(addr);
            intra16_pred_view(&view, bx, by, pred_mode, top_mb_avail, left_mb_avail)
        };
        for blk_y in 0..4 {
            for blk_x in 0..4 {
                let b = blk_y * 4 + blk_x;
                let mut dq_blk = ac_dq[b];
                dq_blk[0] = dq_dc[b];
                let idct = inverse_dct_4x4(&dq_blk);
                for dy in 0..4 {
                    for dx in 0..4 {
                        let idx = (blk_y * 4 + dy) * 16 + blk_x * 4 + dx;
                        py[idx] = (i32::from(py[idx]) + idct[dy * 4 + dx]).clamp(0, 255) as u8;
                    }
                }
            }
        }
        self.write_mb_luma(addr, &py);

        let (mut pu, mut pv) = {
            let (vu, vv) = self.chroma_views(addr);
            (
                intra_chroma_pred_view(&vu, cbx, cby, chroma_mode, top_mb_avail, left_mb_avail),
                intra_chroma_pred_view(&vv, cbx, cby, chroma_mode, top_mb_avail, left_mb_avail),
            )
        };
        self.decode_cavlc_chroma_residual(br, addr, cbp_chroma, true, is_field, &mut pu, &mut pv)?;
        self.write_mb_chroma(addr, &pu, &pv);
        self.mbs[addr].decoded = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_cavlc_chroma_residual(
        &mut self,
        br: &mut BitReader<'_>,
        addr: usize,
        cbp_chroma: u8,
        is_intra: bool,
        is_field: bool,
        pu: &mut [u8; 64],
        pv: &mut [u8; 64],
    ) -> Result<(), String> {
        if cbp_chroma == 0 {
            return Ok(());
        }
        let qpc_u = QPC_TABLE[(i32::from(self.cur_qp) + self.pps.chroma_qp_index_offset).clamp(0, 51) as usize];
        let qpc_v = QPC_TABLE[(i32::from(self.cur_qp) + self.pps.second_chroma_qp_index_offset).clamp(0, 51) as usize];
        let scale_u = if is_intra { &self.scaling.list4[1] } else { &self.scaling.list4[4] };
        let scale_v = if is_intra { &self.scaling.list4[2] } else { &self.scaling.list4[5] };
        let scan4 = if is_field { &FIELD_SCAN_4X4 } else { &ZIGZAG_4X4 };

        let mut u_dc = [0i32; 4];
        let mut v_dc = [0i32; 4];
        read_cavlc_block(br, -1, &mut u_dc)?;
        read_cavlc_block(br, -1, &mut v_dc)?;
        let u_dc_dq = dequantize_chroma_dc_scaled(&u_dc, qpc_u, scale_u[0], self.scaling.custom);
        let v_dc_dq = dequantize_chroma_dc_scaled(&v_dc, qpc_v, scale_v[0], self.scaling.custom);

        let mut u_ac_dq = [[0i32; 16]; 4];
        let mut v_ac_dq = [[0i32; 16]; 4];
        if cbp_chroma == 2 {
            for by2 in 0..2 {
                for bx2 in 0..2 {
                    let b = by2 * 2 + bx2;
                    let nc = self.cavlc_nc_chroma(addr, bx2, by2, 0);
                    let mut zz = [0i32; 15];
                    let tc = read_cavlc_block(br, nc, &mut zz)?;
                    self.mbs[addr].nz_u[b] = tc as u8;
                    if tc > 0 {
                        let mut q = [0i32; 16];
                        for z in 1..16 {
                            q[scan4[z]] = zz[z - 1];
                        }
                        u_ac_dq[b] = dequantize_4x4_scaled(&q, qpc_u, scale_u, self.scaling.custom);
                    }
                }
            }
            for by2 in 0..2 {
                for bx2 in 0..2 {
                    let b = by2 * 2 + bx2;
                    let nc = self.cavlc_nc_chroma(addr, bx2, by2, 1);
                    let mut zz = [0i32; 15];
                    let tc = read_cavlc_block(br, nc, &mut zz)?;
                    self.mbs[addr].nz_v[b] = tc as u8;
                    if tc > 0 {
                        let mut q = [0i32; 16];
                        for z in 1..16 {
                            q[scan4[z]] = zz[z - 1];
                        }
                        v_ac_dq[b] = dequantize_4x4_scaled(&q, qpc_v, scale_v, self.scaling.custom);
                    }
                }
            }
        }
        for by2 in 0..2 {
            for bx2 in 0..2 {
                let b = by2 * 2 + bx2;
                let mut du = u_ac_dq[b];
                du[0] = u_dc_dq[b];
                let mut dv = v_ac_dq[b];
                dv[0] = v_dc_dq[b];
                let iu = inverse_dct_4x4(&du);
                let iv = inverse_dct_4x4(&dv);
                for dy in 0..4 {
                    for dx in 0..4 {
                        let idx = (by2 * 4 + dy) * 8 + bx2 * 4 + dx;
                        pu[idx] = (i32::from(pu[idx]) + iu[dy * 4 + dx]).clamp(0, 255) as u8;
                        pv[idx] = (i32::from(pv[idx]) + iv[dy * 4 + dx]).clamp(0, 255) as u8;
                    }
                }
            }
        }
        Ok(())
    }

    fn intra4_predicted_mode(&self, addr: usize, dx: usize, dy: usize) -> u8 {
        let get = |ox: i32, oy: i32| -> Option<u8> {
            let (na, nx, ny) = self.nav.block_neighbor(addr, dx, dy, ox, oy, self.mbs)?;
            let nb = &self.mbs[na];
            if !nb.is_intra && self.pps.constrained_intra_pred {
                return None;
            }
            if !nb.is_intra || !nb.is_i4x4 {
                Some(2)
            } else {
                Some(nb.intra4_modes[ny * 4 + nx])
            }
        };
        match (get(-1, 0), get(0, -1)) {
            (Some(a), Some(b)) => a.min(b),
            _ => 2,
        }
    }

    fn intra_block_avail(&self, addr: usize, dx: usize, dy: usize, span: usize) -> (bool, bool, bool, bool) {
        let ok = |ox: i32, oy: i32| -> bool {
            let Some((na, nx, ny)) = self.nav.block_neighbor(addr, dx, dy, ox, oy, self.mbs) else {
                return false;
            };
            if na == addr {
                let z = |x: usize, y: usize| ((y >> 1) * 2 + (x >> 1)) * 4 + (y & 1) * 2 + (x & 1);
                if z(nx, ny) >= z(dx, dy) {
                    return false;
                }
            }
            let nb = &self.mbs[na];
            !self.pps.constrained_intra_pred || nb.is_intra
        };
        let ta = ok(0, -1);
        let la = ok(-1, 0);
        let tra = ok(span as i32, -1);
        let tla = ok(-1, -1);
        (ta, la, tra, tla)
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_part(
        &mut self,
        addr: usize,
        px: usize,
        py: usize,
        pw: usize,
        ph: usize,
        list: usize,
        ref_idx: i8,
        mv: (i32, i32),
        mvd: (i32, i32),
    ) {
        for y in py..py + ph {
            for x in px..px + pw {
                let b = y * 4 + x;
                if list == 0 {
                    self.mbs[addr].ref_l0[b] = ref_idx;
                    self.mbs[addr].mv_l0[b] = mv;
                    self.mbs[addr].mvd_l0[b] = mvd;
                } else {
                    self.mbs[addr].ref_l1[b] = ref_idx;
                    self.mbs[addr].mv_l1[b] = mv;
                    self.mbs[addr].mvd_l1[b] = mvd;
                }
            }
        }
    }

    fn fill_ref_only(&mut self, addr: usize, px: usize, py: usize, pw: usize, ph: usize, list: usize, ref_idx: i8) {
        for y in py..py + ph {
            for x in px..px + pw {
                let b = y * 4 + x;
                if list == 0 {
                    self.mbs[addr].ref_l0[b] = ref_idx;
                } else {
                    self.mbs[addr].ref_l1[b] = ref_idx;
                }
            }
        }
    }
}

#[inline]
fn median3(a: i32, b: i32, c: i32) -> i32 {
    a.max(b).min(a.min(b).max(c))
}

fn read_te(br: &mut BitReader<'_>, max_val: u32) -> Result<u32, String> {
    if max_val == 0 {
        Ok(0)
    } else if max_val == 1 {
        Ok(1 - br.read_bit()?)
    } else {
        br.read_ue()
    }
}

fn b_sub_uses_l0(st: u8) -> bool {
    matches!(st, 1 | 3 | 4 | 5 | 8 | 9 | 10 | 12)
}

fn b_sub_uses_l1(st: u8) -> bool {
    matches!(st, 2 | 3 | 6 | 7 | 8 | 9 | 11 | 12)
}

fn b_sub_parts(st: u8) -> &'static [(usize, usize, usize, usize)] {
    match st {
        0..=3 => &[(0, 0, 2, 2)],
        4 | 6 | 8 => &[(0, 0, 2, 1), (0, 1, 2, 1)],
        5 | 7 | 9 => &[(0, 0, 1, 2), (1, 0, 1, 2)],
        _ => &[(0, 0, 1, 1), (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 1, 1)],
    }
}

/// Crop coded YUV 4:2:0 buffers to display dimensions specified by SPS crop window.
fn crop_frame(sps: &Sps, y: &[u8], u: &[u8], v: &[u8]) -> DecodedYuvFrame {
    let coded_w = sps.mb_w * 16;
    let coded_cw = coded_w / 2;
    let w = sps.width;
    let h = sps.height;
    let cw = w / 2;
    let ch = h / 2;
    if sps.crop_left == 0 && sps.crop_top == 0 && w == coded_w && h == sps.mb_h * 16 {
        return DecodedYuvFrame {
            width: w,
            height: h,
            y: y.to_vec(),
            u: u.to_vec(),
            v: v.to_vec(),
        };
    }
    let mut out_y = vec![0u8; w * h];
    let mut out_u = vec![0u8; cw * ch];
    let mut out_v = vec![0u8; cw * ch];
    for row in 0..h {
        let src = (sps.crop_top + row) * coded_w + sps.crop_left;
        out_y[row * w..row * w + w].copy_from_slice(&y[src..src + w]);
    }
    let ctop = sps.crop_top / 2;
    let cleft = sps.crop_left / 2;
    for row in 0..ch {
        let src = (ctop + row) * coded_cw + cleft;
        out_u[row * cw..row * cw + cw].copy_from_slice(&u[src..src + cw]);
        out_v[row * cw..row * cw + cw].copy_from_slice(&v[src..src + cw]);
    }
    DecodedYuvFrame {
        width: w,
        height: h,
        y: out_y,
        u: out_u,
        v: out_v,
    }
}

/// Split an Annex-B byte stream into raw NAL slices (without start codes).
pub fn split_annexb_nals(data: &[u8]) -> Vec<&[u8]> {
    let mut starts: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 {
            if data[i + 2] == 1 {
                starts.push((i, i + 3));
                i += 3;
                continue;
            } else if i + 4 <= data.len() && data[i + 2] == 0 && data[i + 3] == 1 {
                starts.push((i, i + 4));
                i += 4;
                continue;
            }
        }
        i += 1;
    }
    let mut nals = Vec::with_capacity(starts.len());
    for idx in 0..starts.len() {
        let payload_start = starts[idx].1;
        let payload_end = if idx + 1 < starts.len() {
            starts[idx + 1].0
        } else {
            data.len()
        };
        if payload_start < payload_end {
            nals.push(&data[payload_start..payload_end]);
        }
    }
    nals
}

/// ITU-T H.264 §8.7 in-loop deblocking filter supporting frame, PAFF field, and MBAFF pictures.
#[allow(clippy::too_many_arguments)]
fn deblock_coded_picture(
    y: &mut [u8],
    u: &mut [u8],
    v: &mut [u8],
    mbs: &[MbState],
    nav: &GridNav,
    bottom_field: bool,
    coded_w: usize,
    coded_h: usize,
    alpha_off: i32,
    beta_off: i32,
    deblock_idc: u32,
    chroma_qp_off_u: i32,
    chroma_qp_off_v: i32,
) {
    const ALPHA: [i32; 52] = [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        4, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 17, 20, 22, 25, 28,
        32, 36, 40, 45, 50, 56, 63, 71, 80, 90, 101, 113, 127, 144, 162, 182,
        203, 226, 255, 255,
    ];
    const BETA: [i32; 52] = [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 6, 6, 7, 7, 8, 8,
        9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16,
        17, 17, 18, 18,
    ];
    const TC0: [[i32; 3]; 52] = [
        [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0],
        [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0],
        [0, 0, 0], [0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 1, 1], [0, 1, 1], [1, 1, 1],
        [1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 2], [1, 1, 2], [1, 1, 2], [1, 1, 2], [1, 2, 3],
        [1, 2, 3], [2, 2, 3], [2, 2, 4], [2, 3, 4], [2, 3, 4], [3, 3, 5], [3, 4, 6], [3, 4, 6],
        [4, 5, 7], [4, 5, 8], [4, 6, 9], [5, 7, 10], [6, 8, 11], [6, 8, 13], [7, 10, 14], [8, 11, 16],
        [9, 12, 18], [10, 13, 20], [11, 15, 23], [13, 17, 25],
    ];

    let filter_luma_sample = |plane: &mut [u8], p3i: usize, p2i: usize, p1i: usize, p0i: usize, q0i: usize, q1i: usize, q2i: usize, q3i: usize, bs: u8, qp_avg: i32| {
        if bs == 0 {
            return;
        }
        let idx_a = (qp_avg + alpha_off).clamp(0, 51) as usize;
        let idx_b = (qp_avg + beta_off).clamp(0, 51) as usize;
        let alpha = ALPHA[idx_a];
        let beta = BETA[idx_b];
        let p0 = i32::from(plane[p0i]);
        let p1 = i32::from(plane[p1i]);
        let p2 = i32::from(plane[p2i]);
        let q0 = i32::from(plane[q0i]);
        let q1 = i32::from(plane[q1i]);
        let q2 = i32::from(plane[q2i]);
        if (p0 - q0).abs() >= alpha || (p1 - p0).abs() >= beta || (q1 - q0).abs() >= beta {
            return;
        }
        let ap = (p2 - p0).abs() < beta;
        let aq = (q2 - q0).abs() < beta;
        if bs == 4 {
            let p3 = i32::from(plane[p3i]);
            let q3 = i32::from(plane[q3i]);
            let small_gap = (p0 - q0).abs() < (alpha >> 2) + 2;
            if ap && small_gap {
                plane[p0i] = ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3).clamp(0, 255) as u8;
                plane[p1i] = ((p2 + p1 + p0 + q0 + 2) >> 2).clamp(0, 255) as u8;
                plane[p2i] = ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3).clamp(0, 255) as u8;
            } else {
                plane[p0i] = ((2 * p1 + p0 + q1 + 2) >> 2).clamp(0, 255) as u8;
            }
            if aq && small_gap {
                plane[q0i] = ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3).clamp(0, 255) as u8;
                plane[q1i] = ((p0 + q0 + q1 + q2 + 2) >> 2).clamp(0, 255) as u8;
                plane[q2i] = ((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3).clamp(0, 255) as u8;
            } else {
                plane[q0i] = ((2 * q1 + q0 + p1 + 2) >> 2).clamp(0, 255) as u8;
            }
        } else {
            let tc0 = TC0[idx_a][(bs - 1).min(2) as usize];
            let tc = tc0 + i32::from(ap) + i32::from(aq);
            let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
            plane[p0i] = (p0 + delta).clamp(0, 255) as u8;
            plane[q0i] = (q0 - delta).clamp(0, 255) as u8;
            if ap && tc0 > 0 {
                let dp1 = ((p2 + ((p0 + q0 + 1) >> 1) - (p1 << 1)) >> 1).clamp(-tc0, tc0);
                plane[p1i] = (p1 + dp1).clamp(0, 255) as u8;
            }
            if aq && tc0 > 0 {
                let dq1 = ((q2 + ((p0 + q0 + 1) >> 1) - (q1 << 1)) >> 1).clamp(-tc0, tc0);
                plane[q1i] = (q1 + dq1).clamp(0, 255) as u8;
            }
        }
    };

    let filter_chroma_sample = |plane: &mut [u8], p1i: usize, p0i: usize, q0i: usize, q1i: usize, bs: u8, qpc_avg: i32| {
        if bs == 0 {
            return;
        }
        let idx_a = (qpc_avg + alpha_off).clamp(0, 51) as usize;
        let idx_b = (qpc_avg + beta_off).clamp(0, 51) as usize;
        let alpha = ALPHA[idx_a];
        let beta = BETA[idx_b];
        let p0 = i32::from(plane[p0i]);
        let p1 = i32::from(plane[p1i]);
        let q0 = i32::from(plane[q0i]);
        let q1 = i32::from(plane[q1i]);
        if (p0 - q0).abs() >= alpha || (p1 - p0).abs() >= beta || (q1 - q0).abs() >= beta {
            return;
        }
        if bs == 4 {
            plane[p0i] = ((2 * p1 + p0 + q1 + 2) >> 2).clamp(0, 255) as u8;
            plane[q0i] = ((2 * q1 + q0 + p1 + 2) >> 2).clamp(0, 255) as u8;
        } else {
            let tc = TC0[idx_a][(bs - 1).min(2) as usize] + 1;
            let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
            plane[p0i] = (p0 + delta).clamp(0, 255) as u8;
            plane[q0i] = (q0 - delta).clamp(0, 255) as u8;
        }
    };

    let compute_bs = |q_mb: &MbState, qb: usize, p_mb: &MbState, pb: usize, is_mb_edge: bool| -> u8 {
        if q_mb.is_intra || p_mb.is_intra {
            return if is_mb_edge { 4 } else { 3 };
        }
        if q_mb.nz_luma[qb] != 0 || p_mb.nz_luma[pb] != 0 {
            return 2;
        }
        let same_dir = q_mb.ref_l0[qb] == p_mb.ref_l0[pb]
            && q_mb.ref_l1[qb] == p_mb.ref_l1[pb]
            && (q_mb.ref_l0[qb] < 0
                || ((q_mb.mv_l0[qb].0 - p_mb.mv_l0[pb].0).abs() < 4
                    && (q_mb.mv_l0[qb].1 - p_mb.mv_l0[pb].1).abs() < 4))
            && (q_mb.ref_l1[qb] < 0
                || ((q_mb.mv_l1[qb].0 - p_mb.mv_l1[pb].0).abs() < 4
                    && (q_mb.mv_l1[qb].1 - p_mb.mv_l1[pb].1).abs() < 4));
        if same_dir { 0 } else { 1 }
    };

    let cw = coded_w / 2;
    let _ = coded_h;
    for addr in 0..mbs.len() {
        let mb = &mbs[addr];
        if !mb.decoded {
            continue;
        }
        let (sr, step, bx, by) = nav.luma_origin(addr, mb.is_field, bottom_field);
        let (csr, cstep, cbx, cby) = nav.chroma_origin(addr, mb.is_field, bottom_field);

        // 1. Vertical edges (left boundary ex=0, then internal ex=4,8,12)
        for edge in 0..4usize {
            if edge > 0 && mb.transform_8x8 && (edge & 1) == 1 {
                continue;
            }
            let x = bx + edge * 4;
            if x < 4 || x + 3 >= coded_w {
                continue;
            }
            if edge == 0 && deblock_idc == 2 && nav.left_mb(addr, mbs).is_none() {
                continue;
            }
            let mut bs4 = [0u8; 4];
            for by4 in 0..4 {
                let qb = by4 * 4 + edge;
                if edge == 0 {
                    if let Some((na, nx, ny)) = nav.block_neighbor(addr, 0, by4, -1, 0, mbs) {
                        bs4[by4] = compute_bs(mb, qb, &mbs[na], ny * 4 + nx, true);
                    }
                } else {
                    bs4[by4] = compute_bs(mb, qb, mb, by4 * 4 + edge - 1, false);
                }
            }
            let qp_p = if edge == 0 {
                nav.left_mb(addr, mbs).map(|a| mbs[a].qp).unwrap_or(mb.qp)
            } else {
                mb.qp
            };
            let qp_avg = (i32::from(mb.qp) + i32::from(qp_p) + 1) >> 1;
            for by4 in 0..4 {
                let bs = bs4[by4];
                if bs == 0 {
                    continue;
                }
                for dy in 0..4 {
                    let row = (sr + (by + by4 * 4 + dy) * step) * coded_w;
                    filter_luma_sample(
                        y,
                        row + x - 4,
                        row + x - 3,
                        row + x - 2,
                        row + x - 1,
                        row + x,
                        row + x + 1,
                        row + x + 2,
                        row + x + 3,
                        bs,
                        qp_avg,
                    );
                }
            }
            // Chroma vertical edges at edge 0 and edge 2
            if edge == 0 || edge == 2 {
                let cx = cbx + (edge / 2) * 4;
                if cx >= 2 && cx + 1 < cw {
                    let qpc_u = (i32::from(QPC_TABLE[(i32::from(mb.qp) + chroma_qp_off_u).clamp(0, 51) as usize])
                        + i32::from(QPC_TABLE[(i32::from(qp_p) + chroma_qp_off_u).clamp(0, 51) as usize])
                        + 1) >> 1;
                    let qpc_v = (i32::from(QPC_TABLE[(i32::from(mb.qp) + chroma_qp_off_v).clamp(0, 51) as usize])
                        + i32::from(QPC_TABLE[(i32::from(qp_p) + chroma_qp_off_v).clamp(0, 51) as usize])
                        + 1) >> 1;
                    for by4 in 0..4 {
                        let bs = bs4[by4];
                        if bs == 0 {
                            continue;
                        }
                        for dy in 0..2 {
                            let crow = (csr + (cby + by4 * 2 + dy) * cstep) * cw;
                            filter_chroma_sample(u, crow + cx - 2, crow + cx - 1, crow + cx, crow + cx + 1, bs, qpc_u);
                            filter_chroma_sample(v, crow + cx - 2, crow + cx - 1, crow + cx, crow + cx + 1, bs, qpc_v);
                        }
                    }
                }
            }
        }

        // 2. Horizontal edges (top boundary ey=0, then internal ey=4,8,12)
        for edge in 0..4usize {
            if edge > 0 && mb.transform_8x8 && (edge & 1) == 1 {
                continue;
            }
            let vy = by + edge * 4;
            if vy < 4 || (sr + (vy + 3) * step) * coded_w + bx + 15 >= y.len() {
                continue;
            }
            if edge == 0 && deblock_idc == 2 && nav.top_mb(addr, mbs).is_none() {
                continue;
            }
            let mut bs4 = [0u8; 4];
            for bx4 in 0..4 {
                let qb = edge * 4 + bx4;
                if edge == 0 {
                    if let Some((na, nx, ny)) = nav.block_neighbor(addr, bx4, 0, 0, -1, mbs) {
                        bs4[bx4] = compute_bs(mb, qb, &mbs[na], ny * 4 + nx, true);
                    }
                } else {
                    bs4[bx4] = compute_bs(mb, qb, mb, (edge - 1) * 4 + bx4, false);
                }
            }
            let qp_p = if edge == 0 {
                nav.top_mb(addr, mbs).map(|a| mbs[a].qp).unwrap_or(mb.qp)
            } else {
                mb.qp
            };
            let qp_avg = (i32::from(mb.qp) + i32::from(qp_p) + 1) >> 1;
            let r = |off: i32| ((sr as i32 + (vy as i32 + off) * step as i32) as usize) * coded_w;
            for bx4 in 0..4 {
                let bs = bs4[bx4];
                if bs == 0 {
                    continue;
                }
                for dx in 0..4 {
                    let x = bx + bx4 * 4 + dx;
                    filter_luma_sample(
                        y,
                        r(-4) + x,
                        r(-3) + x,
                        r(-2) + x,
                        r(-1) + x,
                        r(0) + x,
                        r(1) + x,
                        r(2) + x,
                        r(3) + x,
                        bs,
                        qp_avg,
                    );
                }
            }
            if edge == 0 || edge == 2 {
                let cvy = cby + (edge / 2) * 4;
                if cvy >= 2 && (csr + (cvy + 1) * cstep) * cw + cbx + 7 < u.len() {
                    let cr = |off: i32| ((csr as i32 + (cvy as i32 + off) * cstep as i32) as usize) * cw;
                    let qpc_u = (i32::from(QPC_TABLE[(i32::from(mb.qp) + chroma_qp_off_u).clamp(0, 51) as usize])
                        + i32::from(QPC_TABLE[(i32::from(qp_p) + chroma_qp_off_u).clamp(0, 51) as usize])
                        + 1) >> 1;
                    let qpc_v = (i32::from(QPC_TABLE[(i32::from(mb.qp) + chroma_qp_off_v).clamp(0, 51) as usize])
                        + i32::from(QPC_TABLE[(i32::from(qp_p) + chroma_qp_off_v).clamp(0, 51) as usize])
                        + 1) >> 1;
                    for bx4 in 0..4 {
                        let bs = bs4[bx4];
                        if bs == 0 {
                            continue;
                        }
                        for dx in 0..2 {
                            let cx = cbx + bx4 * 2 + dx;
                            filter_chroma_sample(u, cr(-2) + cx, cr(-1) + cx, cr(0) + cx, cr(1) + cx, bs, qpc_u);
                            filter_chroma_sample(v, cr(-2) + cx, cr(-1) + cx, cr(0) + cx, cr(1) + cx, bs, qpc_v);
                        }
                    }
                }
            }
        }
    }
}
