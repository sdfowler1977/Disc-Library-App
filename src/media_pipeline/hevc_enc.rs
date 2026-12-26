//! Pure-Rust ITU-T H.265 / ISO/IEC 23008-2 HEVC Encoder (Main 8-bit & Main 10 10-bit).
//!
//! Supports genuine inter-frame GOP encoding (IDR I-slices, P-slices with integer-pel
//! motion estimation & skip/AMVP coding, and bi-predictive B-slices with POC reordering
//! and `ctts` composition offsets), true all-IDR intraframe mezzanine encoding, 8x8 luma
//! and 4x4 chroma DCT transform/quantization, full CABAC entropy coding, lossless PCM
//! 8-bit/10-bit coding, VUI colourimetry and timing signalling, and real VBR 1-pass,
//! VBR 2-pass (complexity-weighted global allocation + VBV ceiling), CBR, CQP, and CRF
//! rate control.

use crate::hevc_root::hevc::tables::{
    ctx, map_chroma_qp_420, CABAC_INIT_VALUES, CHROMA_EPEL_FILTER, DIAG_SCAN_2X2_X,
    DIAG_SCAN_2X2_Y, DIAG_SCAN_4X4_X, DIAG_SCAN_4X4_Y, HEVC_CONTEXT_COUNT, HORIZ_SCAN_2X2_X,
    HORIZ_SCAN_2X2_Y, HORIZ_SCAN_4X4_X, HORIZ_SCAN_4X4_Y, IDCT_MATRIX_32, LEVEL_SCALE,
    RANGE_TAB_LPS, SIG_CTX_MAP, TRANS_IDX_LPS, TRANS_IDX_MPS,
};
pub use crate::media_pipeline::h264::RateControlMode as HevcRateControlMode;
use crate::media_pipeline::h264::{RateControlMode, RateController};

type R<T> = Result<T, String>;

pub const SLICE_B: u8 = 0;
pub const SLICE_P: u8 = 1;
pub const SLICE_I: u8 = 2;

const QUANT_SCALE: [i32; 6] = [26214, 23302, 20560, 18396, 16384, 14564];

/// One planar YUV 4:2:0 frame in 8-bit (`[0..=255]`) or 10-bit (`[0..=1023]`) samples.
#[derive(Clone, Debug)]
pub struct HevcFramePlanes {
    pub y: Vec<u16>,
    pub u: Vec<u16>,
    pub v: Vec<u16>,
}

impl HevcFramePlanes {
    pub fn from_u8(y: &[u8], u: &[u8], v: &[u8]) -> Self {
        Self {
            y: y.iter().map(|&s| u16::from(s)).collect(),
            u: u.iter().map(|&s| u16::from(s)).collect(),
            v: v.iter().map(|&s| u16::from(s)).collect(),
        }
    }
}

/// Complete configuration for the owned HEVC encoder.
#[derive(Clone, Debug)]
pub struct HevcEncoderConfig {
    pub width: usize,
    pub height: usize,
    /// `8` (Main, `profile_idc = 1`) or `10` (Main 10, `profile_idc = 2`).
    pub bit_depth: u8,
    pub fps_num: u32,
    pub fps_den: u32,
    pub fixed_frame_rate: bool,
    pub rate_control: RateControlMode,
    /// True when emitting bit-exact lossless PCM IDR pictures.
    pub lossless: bool,
    pub bitrate_kbps: u32,
    pub max_bitrate_kbps: Option<u32>,
    /// Keyframe (IDR) interval in frames; `1` produces true all-intra IDR output.
    pub keyframe_interval: u32,
    /// Consecutive B-frames between reference anchors (`0..=3`, forced `0` when all-intra).
    pub b_frames: u8,
    pub qp_min: u8,
    pub qp_max: u8,
    pub color_primaries: Option<u8>,
    pub transfer_characteristics: Option<u8>,
    pub matrix_coefficients: Option<u8>,
    pub full_range: bool,
}

impl HevcEncoderConfig {
    pub fn rounded_fps(&self) -> u32 {
        let den = self.fps_den.max(1);
        ((u64::from(self.fps_num.max(1)) + u64::from(den) / 2) / u64::from(den))
            .clamp(1, 240) as u32
    }

    pub fn effective_b_frames(&self) -> u8 {
        if self.lossless || self.keyframe_interval <= 1 {
            0
        } else {
            self.b_frames.min(3)
        }
    }

    fn color_nclx(&self) -> Option<(u8, u8, u8, bool)> {
        Some((
            self.color_primaries?,
            self.transfer_characteristics?,
            self.matrix_coefficients?,
            self.full_range,
        ))
    }
}

/// One encoded HEVC picture in `hvc1` 4-byte-length-prefixed NAL framing.
#[derive(Clone, Debug)]
pub struct HevcEncodedFrame {
    pub hvcc_sample: Vec<u8>,
    pub keyframe: bool,
    pub slice_type: u8,
    pub qp_used: u8,
    pub poc: i32,
    pub composition_offset_frames: i32,
    pub intra_ctus: usize,
    pub inter_ctus: usize,
    pub skip_ctus: usize,
}

/// Measured summary returned by the HEVC encoder.
#[derive(Clone, Debug)]
pub struct HevcEncodeReport {
    pub pass1_analyzed_frames: usize,
    pub i_frames: usize,
    pub p_frames: usize,
    pub b_frames: usize,
    pub avg_bitrate_kbps: u32,
    pub peak_bitrate_kbps: u32,
}

// ---------------------------------------------------------------------------
// RBSP Bit Writer & Parameter Set Builders (VPS / SPS / PPS / hvcC)
// ---------------------------------------------------------------------------

struct HevcBitWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
}

impl HevcBitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            bit_pos: 0,
        }
    }

    fn bit(&mut self, one: bool) {
        let byte_idx = self.bit_pos / 8;
        if byte_idx == self.bytes.len() {
            self.bytes.push(0);
        }
        if one {
            self.bytes[byte_idx] |= 1 << (7 - (self.bit_pos % 8));
        }
        self.bit_pos += 1;
    }

    fn bits(&mut self, count: usize, value: u64) {
        for shift in (0..count).rev() {
            self.bit(((value >> shift) & 1) != 0);
        }
    }

    fn zeroes(&mut self, count: usize) {
        for _ in 0..count {
            self.bit(false);
        }
    }

    fn ue(&mut self, value: u32) {
        let code = u64::from(value) + 1;
        let width = (64 - code.leading_zeros()) as usize;
        self.zeroes(width - 1);
        self.bits(width, code);
    }

    fn se(&mut self, value: i32) {
        let code = if value <= 0 {
            ((-i64::from(value)) as u32) * 2
        } else {
            (value as u32) * 2 - 1
        };
        self.ue(code);
    }

    fn byte_align_one(&mut self) {
        self.bit(true);
        while self.bit_pos % 8 != 0 {
            self.bit(false);
        }
    }

    fn finish_rbsp(mut self) -> Vec<u8> {
        self.byte_align_one();
        self.bytes
    }
}

fn wrap_nal(unit_type: u8, rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + rbsp.len() + rbsp.len() / 64);
    out.push(unit_type << 1);
    out.push(1); // nuh_layer_id = 0, nuh_temporal_id_plus1 = 1
    out.extend_from_slice(&crate::hevc_av1::insert_emulation_prevention(rbsp));
    out
}

fn wrap_hvcc_sample(nals: &[Vec<u8>]) -> Vec<u8> {
    let total: usize = nals.iter().map(|n| 4 + n.len()).sum();
    let mut out = Vec::with_capacity(total);
    for nal in nals {
        out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        out.extend_from_slice(nal);
    }
    out
}

fn build_filler_nal(payload_bytes: usize) -> Vec<u8> {
    let mut rbsp = Vec::with_capacity(payload_bytes + 1);
    rbsp.resize(payload_bytes, 0xFF);
    rbsp.push(0x80);
    wrap_nal(38, &rbsp) // FD_NUT (ITU-T H.265 Table 7-1)
}

fn build_vps(profile_idc: u8, compat_flags: u32, level_idc: u8, reorder_pics: u32) -> Vec<u8> {
    let mut b = HevcBitWriter::new();
    b.bits(4, 0); // vps_video_parameter_set_id
    b.bit(true); // vps_base_layer_internal_flag
    b.bit(true); // vps_base_layer_available_flag
    b.bits(6, 0); // vps_max_layers_minus1
    b.bits(3, 0); // vps_max_sub_layers_minus1
    b.bit(true); // vps_temporal_id_nesting_flag
    b.bits(16, 0xffff); // vps_reserved_0xffff_16bits
    b.zeroes(3); // general_profile_space(2) + general_tier_flag(1)
    b.bits(5, u64::from(profile_idc));
    b.bits(32, u64::from(compat_flags));
    b.bits(48, 0xB000_0000_0000);
    b.bits(8, u64::from(level_idc));
    b.bit(true); // vps_sub_layer_ordering_info_present_flag
    b.ue(3); // vps_max_dec_pic_buffering_minus1[0]
    b.ue(reorder_pics); // vps_max_num_reorder_pics[0]
    b.ue(0); // vps_max_latency_increase_plus1[0]
    b.bits(6, 0); // vps_max_layer_id
    b.ue(0); // vps_num_layer_sets_minus1
    b.bit(false); // vps_timing_info_present_flag
    b.bit(false); // vps_extension_flag
    wrap_nal(crate::hevc_av1::VIDEO_PARAMETER_SET, &b.finish_rbsp())
}

#[allow(clippy::too_many_arguments)]
fn build_sps(
    coded_w: usize,
    coded_h: usize,
    display_w: usize,
    display_h: usize,
    fps: (u32, u32),
    bit_depth: u8,
    profile_idc: u8,
    compat_flags: u32,
    level_idc: u8,
    reorder_pics: u32,
    pcm_mode: bool,
    color_nclx: Option<(u8, u8, u8, bool)>,
) -> Vec<u8> {
    let depth_minus8 = u32::from(bit_depth.saturating_sub(8));
    let pcm_depth_minus1 = u64::from(bit_depth.saturating_sub(1));
    let mut b = HevcBitWriter::new();
    b.bits(4, 0); // sps_video_parameter_set_id
    b.bits(3, 0); // sps_max_sub_layers_minus1
    b.bit(true); // sps_temporal_id_nesting_flag
    b.zeroes(3);
    b.bits(5, u64::from(profile_idc));
    b.bits(32, u64::from(compat_flags));
    b.bits(48, 0xB000_0000_0000);
    b.bits(8, u64::from(level_idc));
    b.ue(0); // sps_seq_parameter_set_id
    b.ue(1); // chroma_format_idc = 4:2:0
    b.ue(coded_w as u32);
    b.ue(coded_h as u32);
    let need_crop = coded_w != display_w || coded_h != display_h;
    b.bit(need_crop);
    if need_crop {
        b.ue(0);
        b.ue(((coded_w - display_w) / 2) as u32);
        b.ue(0);
        b.ue(((coded_h - display_h) / 2) as u32);
    }
    b.ue(depth_minus8); // bit_depth_luma_minus8
    b.ue(depth_minus8); // bit_depth_chroma_minus8
    b.ue(4); // log2_max_pic_order_cnt_lsb_minus4 = 4 (8-bit POC LSB)
    b.bit(true); // sps_sub_layer_ordering_info_present_flag
    b.ue(3); // sps_max_dec_pic_buffering_minus1[0]
    b.ue(reorder_pics); // sps_max_num_reorder_pics[0]
    b.ue(0); // sps_max_latency_increase_plus1[0]
    b.ue(1); // log2_min_luma_coding_block_size_minus3 = 1 (16x16)
    b.ue(0); // log2_diff_max_min_luma_coding_block_size = 0 (CTB = 16x16)
    if pcm_mode {
        b.ue(0); // min TB = 4x4
        b.ue(2); // max TB = 16x16
        b.ue(0); // max_transform_hierarchy_depth_inter
        b.ue(0); // max_transform_hierarchy_depth_intra
    } else {
        b.ue(1); // log2_min_luma_transform_block_size_minus2 = 1 (8x8 luma, 4x4 chroma)
        b.ue(0); // log2_diff_max_min_luma_transform_block_size = 0 (8x8 max TB)
        b.ue(1); // max_transform_hierarchy_depth_inter = 1
        b.ue(1); // max_transform_hierarchy_depth_intra = 1
    }
    b.bit(false); // scaling_list_enabled_flag
    b.bit(false); // amp_enabled_flag
    b.bit(false); // sample_adaptive_offset_enabled_flag
    b.bit(pcm_mode); // pcm_enabled_flag
    if pcm_mode {
        b.bits(4, pcm_depth_minus1);
        b.bits(4, pcm_depth_minus1);
        b.ue(1); // 16x16 min PCM
        b.ue(0); // 16x16 max PCM
        b.bit(true); // pcm_loop_filter_disabled_flag
    }
    b.ue(0); // num_short_term_ref_pic_sets (RPS signalled inline per non-IDR slice)
    b.bit(false); // long_term_ref_pics_present_flag
    b.bit(false); // sps_temporal_mvp_enabled_flag
    b.bit(false); // strong_intra_smoothing_enabled_flag
    b.bit(true); // vui_parameters_present_flag
    b.bit(false); // aspect_ratio_info_present_flag
    b.bit(false); // overscan_info_present_flag
    if let Some((primaries, transfer, matrix, full_range)) = color_nclx {
        b.bit(true); // video_signal_type_present_flag
        b.bits(3, 5); // video_format = unspecified
        b.bit(full_range); // video_full_range_flag
        b.bit(true); // colour_description_present_flag
        b.bits(8, u64::from(primaries));
        b.bits(8, u64::from(transfer));
        b.bits(8, u64::from(matrix));
    } else {
        b.bit(false);
    }
    b.bit(false); // chroma_loc_info_present_flag
    b.bit(false); // neutral_chroma_indication_flag
    b.bit(false); // field_seq_flag
    b.bit(false); // frame_field_info_present_flag
    b.bit(false); // default_display_window_flag
    b.bit(true); // vui_timing_info_present_flag
    b.bits(32, u64::from(fps.1.max(1)));
    b.bits(32, u64::from(fps.0.max(1)));
    b.bit(false); // vui_poc_proportional_to_timing_flag
    b.bit(false); // vui_hrd_parameters_present_flag
    b.bit(false); // bitstream_restriction_flag
    b.bit(false); // sps_extension_present_flag
    wrap_nal(crate::hevc_av1::SEQUENCE_PARAMETER_SET, &b.finish_rbsp())
}

fn build_pps() -> Vec<u8> {
    let mut b = HevcBitWriter::new();
    b.ue(0); // pps_pic_parameter_set_id
    b.ue(0); // pps_seq_parameter_set_id
    b.bit(false); // dependent_slice_segments_enabled_flag
    b.bit(false); // output_flag_present_flag
    b.bits(3, 0); // num_extra_slice_header_bits
    b.bit(false); // sign_data_hiding_enabled_flag
    b.bit(false); // cabac_init_present_flag
    b.ue(0); // num_ref_idx_l0_default_active_minus1 (1 active)
    b.ue(0); // num_ref_idx_l1_default_active_minus1 (1 active)
    b.se(0); // init_qp_minus26
    b.bit(false); // constrained_intra_pred_flag
    b.bit(false); // transform_skip_enabled_flag
    b.bit(false); // cu_qp_delta_enabled_flag
    b.se(0); // pps_cb_qp_offset
    b.se(0); // pps_cr_qp_offset
    b.bit(false); // pps_slice_chroma_qp_offsets_present_flag
    b.bit(false); // weighted_pred_flag
    b.bit(false); // weighted_bipred_flag
    b.bit(false); // transquant_bypass_enabled_flag
    b.bit(false); // tiles_enabled_flag
    b.bit(false); // entropy_coding_sync_enabled_flag
    b.bit(false); // pps_loop_filter_across_slices_enabled_flag
    b.bit(true); // deblocking_filter_control_present_flag
    b.bit(false); // deblocking_filter_override_enabled_flag
    b.bit(true); // pps_deblocking_filter_disabled_flag (zero encoder/decoder DPB drift)
    b.bit(false); // pps_scaling_list_data_present_flag
    b.bit(false); // lists_modification_present_flag
    b.ue(0); // log2_parallel_merge_level_minus2
    b.bit(false); // slice_segment_header_extension_present_flag
    b.bit(false); // pps_extension_present_flag
    wrap_nal(crate::hevc_av1::PICTURE_PARAMETER_SET, &b.finish_rbsp())
}

fn build_hvcc_record(
    cfg: &HevcEncoderConfig,
    vps: Vec<u8>,
    sps: Vec<u8>,
    pps: Vec<u8>,
    profile_idc: u8,
    compat_flags: u32,
    level_idc: u8,
) -> Vec<u8> {
    let avg_fr = if cfg.fixed_frame_rate {
        ((u64::from(cfg.fps_num.max(1)) * 256) / u64::from(cfg.fps_den.max(1))).min(65_535) as u16
    } else {
        0
    };
    crate::hevc_av1::build_hvcc(&crate::hevc_av1::HevcConfiguration {
        profile_tier_level: crate::hevc_av1::ProfileTierLevel {
            profile_idc,
            compatibility_flags: compat_flags,
            constraint_flags: 0xB000_0000_0000,
            level_idc,
            ..crate::hevc_av1::ProfileTierLevel::default()
        },
        min_spatial_segmentation_idc: 0,
        parallelism_type: 0,
        chroma_format: 1,
        bit_depth_luma: cfg.bit_depth,
        bit_depth_chroma: cfg.bit_depth,
        average_frame_rate: avg_fr,
        constant_frame_rate: if cfg.fixed_frame_rate { 1 } else { 2 },
        temporal_layers: 1,
        temporal_id_nested: true,
        nal_length_size: 4,
        arrays: vec![
            crate::hevc_av1::NalArray {
                unit_type: crate::hevc_av1::VIDEO_PARAMETER_SET,
                complete: true,
                units: vec![vps],
            },
            crate::hevc_av1::NalArray {
                unit_type: crate::hevc_av1::SEQUENCE_PARAMETER_SET,
                complete: true,
                units: vec![sps],
            },
            crate::hevc_av1::NalArray {
                unit_type: crate::hevc_av1::PICTURE_PARAMETER_SET,
                complete: true,
                units: vec![pps],
            },
        ],
    })
}

// ---------------------------------------------------------------------------
// ITU-T H.265 CABAC Arithmetic Encoder (Clause 9.3.4.3)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct CabacCtx {
    state: u8,
    mps: u8,
}

impl CabacCtx {
    fn from_init(init_val: u8, slice_qp_y: i32) -> Self {
        let qp = slice_qp_y.clamp(0, 51);
        let slope = i32::from(init_val >> 4) * 5 - 45;
        let offset = (i32::from(init_val & 15) << 3) - 16;
        let pre = (((slope * qp) >> 4) + offset).clamp(1, 126);
        if pre <= 63 {
            Self {
                state: (63 - pre) as u8,
                mps: 0,
            }
        } else {
            Self {
                state: (pre - 64) as u8,
                mps: 1,
            }
        }
    }
}

struct CabacEncoder {
    out: Vec<u8>,
    bit_buf: u8,
    bit_cnt: u8,
    low: u32,
    range: u32,
    first_bit_flag: bool,
    bits_outstanding: u32,
    ctxs: [CabacCtx; HEVC_CONTEXT_COUNT],
}

impl CabacEncoder {
    fn new(init_type: usize, slice_qp_y: i32) -> Self {
        let table = &CABAC_INIT_VALUES[init_type.min(2)];
        let mut ctxs = [CabacCtx { state: 0, mps: 0 }; HEVC_CONTEXT_COUNT];
        for i in 0..HEVC_CONTEXT_COUNT {
            ctxs[i] = CabacCtx::from_init(table[i], slice_qp_y);
        }
        Self {
            out: Vec::with_capacity(4096),
            bit_buf: 0,
            bit_cnt: 0,
            low: 0,
            range: 510,
            first_bit_flag: true,
            bits_outstanding: 0,
            ctxs,
        }
    }

    #[inline]
    fn write_raw_bit(&mut self, b: u8) {
        self.bit_buf = (self.bit_buf << 1) | (b & 1);
        self.bit_cnt += 1;
        if self.bit_cnt == 8 {
            self.out.push(self.bit_buf);
            self.bit_buf = 0;
            self.bit_cnt = 0;
        }
    }

    #[inline]
    fn put_bit(&mut self, b: u8) {
        if self.first_bit_flag {
            self.first_bit_flag = false;
        } else {
            self.write_raw_bit(b);
        }
        while self.bits_outstanding > 0 {
            self.write_raw_bit(1 - b);
            self.bits_outstanding -= 1;
        }
    }

    #[inline]
    fn renorm(&mut self) {
        while self.range < 256 {
            if self.low < 256 {
                self.put_bit(0);
            } else if self.low >= 512 {
                self.low -= 512;
                self.put_bit(1);
            } else {
                self.low -= 256;
                self.bits_outstanding += 1;
            }
            self.range <<= 1;
            self.low <<= 1;
        }
    }

    #[inline]
    fn encode_bin(&mut self, ctx_idx: usize, bin: u8) {
        let q = usize::from(((self.range >> 6) & 3) as u8);
        let c = &mut self.ctxs[ctx_idx];
        let r_lps = u32::from(RANGE_TAB_LPS[usize::from(c.state)][q]);
        self.range -= r_lps;
        if bin != c.mps {
            self.low += self.range;
            self.range = r_lps;
            if c.state == 0 {
                c.mps ^= 1;
            }
            c.state = TRANS_IDX_LPS[usize::from(c.state)];
        } else {
            c.state = TRANS_IDX_MPS[usize::from(c.state)];
        }
        self.renorm();
    }

    #[inline]
    fn encode_bypass(&mut self, bin: u8) {
        self.low <<= 1;
        if bin != 0 {
            self.low += self.range;
        }
        if self.low >= 1024 {
            self.put_bit(1);
            self.low -= 1024;
        } else if self.low < 512 {
            self.put_bit(0);
        } else {
            self.low -= 512;
            self.bits_outstanding += 1;
        }
    }

    #[inline]
    fn encode_bypass_bits(&mut self, value: u32, n: usize) {
        for shift in (0..n).rev() {
            self.encode_bypass(((value >> shift) & 1) as u8);
        }
    }

    #[inline]
    fn encode_terminate(&mut self, bin: u8) {
        self.range -= 2;
        if bin != 0 {
            self.low += self.range;
            self.range = 2;
            self.renorm();
            self.put_bit(((self.low >> 9) & 1) as u8);
            self.write_raw_bit(((self.low >> 8) & 1) as u8);
            self.write_raw_bit(1); // rbsp_stop_one_bit
            while self.bit_cnt != 0 {
                self.write_raw_bit(0);
            }
        } else {
            self.renorm();
        }
    }

    fn encode_tu_bypass(&mut self, val: usize, max_val: usize) {
        for _ in 0..val {
            self.encode_bypass(1);
        }
        if val < max_val {
            self.encode_bypass(0);
        }
    }

    fn encode_eg0_bypass(&mut self, val: u32, k: usize) {
        let mut prefix = 0usize;
        let mut v = val;
        loop {
            let group = 1u32 << (prefix + k);
            if v < group {
                break;
            }
            v -= group;
            self.encode_bypass(1);
            prefix += 1;
        }
        self.encode_bypass(0);
        self.encode_bypass_bits(v, prefix + k);
    }

    fn encode_mvd(&mut self, dx: i16, dy: i16) {
        let ax = i32::from(dx).abs();
        let ay = i32::from(dy).abs();
        let gx = ax > 0;
        let gy = ay > 0;
        self.encode_bin(ctx::ABS_MVD_GREATER0_FLAG, u8::from(gx));
        self.encode_bin(ctx::ABS_MVD_GREATER0_FLAG, u8::from(gy));
        let g1x = ax > 1;
        let g1y = ay > 1;
        if gx {
            self.encode_bin(ctx::ABS_MVD_GREATER1_FLAG + 1, u8::from(g1x));
        }
        if gy {
            self.encode_bin(ctx::ABS_MVD_GREATER1_FLAG + 1, u8::from(g1y));
        }
        if gx {
            if g1x {
                self.encode_eg0_bypass((ax - 2) as u32, 1);
            }
            self.encode_bypass(u8::from(dx < 0));
        }
        if gy {
            if g1y {
                self.encode_eg0_bypass((ay - 2) as u32, 1);
            }
            self.encode_bypass(u8::from(dy < 0));
        }
    }

    fn encode_coeff_abs_level_remaining(&mut self, rem: i32, rice_param: usize) {
        let thresh = 3i32 << rice_param;
        if rem < thresh {
            let prefix = (rem >> rice_param) as usize;
            for _ in 0..prefix {
                self.encode_bypass(1);
            }
            self.encode_bypass(0);
            if rice_param > 0 {
                let mask = (1u32 << rice_param) - 1;
                self.encode_bypass_bits((rem as u32) & mask, rice_param);
            }
        } else {
            let mut pm3 = 0usize;
            while pm3 < 20 && rem >= (((1i32 << (pm3 + 1)) + 2) << rice_param) {
                pm3 += 1;
            }
            for _ in 0..(3 + pm3) {
                self.encode_bypass(1);
            }
            self.encode_bypass(0);
            let base = ((1i32 << pm3) + 2) << rice_param;
            let suf = (rem - base) as u32;
            self.encode_bypass_bits(suf, pm3 + rice_param);
        }
    }

    fn finish(self) -> Vec<u8> {
        self.out
    }
}

// ---------------------------------------------------------------------------
// 2D Forward & Inverse DCT, Quantization & Dequantization (8-bit & 10-bit)
// ---------------------------------------------------------------------------

fn dct_1d_forward(src: &[i32], dst: &mut [i32], n: usize, shift: i32) {
    let step = 32 / n;
    let add = 1 << (shift - 1);
    for k in 0..n {
        let row = &IDCT_MATRIX_32[k * step];
        let mut sum = 0i32;
        for x in 0..n {
            sum += row[x] * src[x];
        }
        dst[k] = (sum + add) >> shift;
    }
}

fn idct_1d_inverse(src: &[i32], dst: &mut [i16], n: usize, shift: i32) {
    let step = 32 / n;
    let add = 1 << (shift - 1);
    let half = n / 2;
    let mut even = [0i32; 8];
    let mut odd = [0i32; 8];
    for i in 0..half {
        let mut e = 0i32;
        let mut o = 0i32;
        for k in (0..n).step_by(2) {
            e += IDCT_MATRIX_32[k * step][i] * src[k];
        }
        for k in (1..n).step_by(2) {
            o += IDCT_MATRIX_32[k * step][i] * src[k];
        }
        even[i] = e;
        odd[i] = o;
    }
    for i in 0..half {
        dst[i] = ((even[i] + odd[i] + add) >> shift).clamp(-32768, 32767) as i16;
        dst[n - 1 - i] = ((even[i] - odd[i] + add) >> shift).clamp(-32768, 32767) as i16;
    }
}

/// Forward 2D DCT + quantization + inverse dequantization + inverse 2D DCT.
/// Returns `(quantized_levels, reconstructed_residual, has_nonzero)`.
fn transform_quant_reconstruct(
    residual: &[i32],
    log2_tb: usize,
    qp_y: i32,
    c_idx: usize,
    is_intra: bool,
    bit_depth: u8,
) -> (Vec<i16>, Vec<i16>, bool) {
    let n = 1usize << log2_tb;
    let bd = i32::from(bit_depth);
    let s1 = (log2_tb as i32) + bd - 9;
    let s2 = (log2_tb as i32) + 6;

    // 1. Forward 2D DCT (horizontal then vertical)
    let mut tmp = [0i32; 64];
    let mut coeff = [0i32; 64];
    let mut col_in = [0i32; 8];
    let mut col_out = [0i32; 8];
    for y in 0..n {
        dct_1d_forward(&residual[y * n..y * n + n], &mut tmp[y * n..y * n + n], n, s1);
    }
    for x in 0..n {
        for y in 0..n {
            col_in[y] = tmp[y * n + x];
        }
        dct_1d_forward(&col_in[..n], &mut col_out[..n], n, s2);
        for y in 0..n {
            coeff[y * n + x] = col_out[y];
        }
    }

    // 2. Quantization (exact inverse of ITU-T H.265 Clause 8.6.2 dequant)
    let qp_slice = if c_idx == 0 {
        qp_y.clamp(0, 51)
    } else {
        map_chroma_qp_420(qp_y)
    };
    let qp_bd_offset = 6 * (bd - 8);
    let qp_prime = qp_slice + qp_bd_offset;
    let qp_div6 = (qp_prime / 6) as u32;
    let qp_rem6 = (qp_prime % 6) as usize;
    let q_scale = i64::from(QUANT_SCALE[qp_rem6]);
    let q_bits = (29 + qp_div6 as i32 - log2_tb as i32 - bd) as u32;
    let dz_offset = if is_intra {
        (1i64 << q_bits) / 3
    } else {
        (1i64 << q_bits) / 6
    };

    let mut levels = vec![0i16; n * n];
    let mut has_nz = false;
    for i in 0..(n * n) {
        let c = i64::from(coeff[i]);
        let mag = c.abs();
        let lvl = ((mag * q_scale + dz_offset) >> q_bits).min(32767) as i16;
        if lvl != 0 {
            has_nz = true;
            levels[i] = if c < 0 { -lvl } else { lvl };
        }
    }

    if !has_nz {
        return (levels, vec![0i16; n * n], false);
    }

    // 3. Exact spec dequantization + inverse 2D DCT for drift-free reconstruction
    let scale_m = i64::from(LEVEL_SCALE[qp_rem6]);
    let bd_shift = (log2_tb as i32 + bd - 5) as u32;
    let bd_add = 1i64 << (bd_shift - 1);
    let mut deq = vec![0i16; n * n];
    for i in 0..(n * n) {
        if levels[i] != 0 {
            let scaled = (((i64::from(levels[i]) * 16 * scale_m) << qp_div6) + bd_add) >> bd_shift;
            deq[i] = scaled.clamp(-32768, 32767) as i16;
        }
    }

    let mut itmp = [0i16; 64];
    let mut line_in = [0i32; 8];
    let mut line_out = [0i16; 8];
    for x in 0..n {
        for y in 0..n {
            line_in[y] = i32::from(deq[y * n + x]);
        }
        idct_1d_inverse(&line_in[..n], &mut line_out[..n], n, 7);
        for y in 0..n {
            itmp[y * n + x] = line_out[y];
        }
    }
    let horiz_shift = 20 - bd;
    let mut recon = vec![0i16; n * n];
    for y in 0..n {
        for x in 0..n {
            line_in[x] = i32::from(itmp[y * n + x]);
        }
        idct_1d_inverse(&line_in[..n], &mut recon[y * n..y * n + n], n, horiz_shift);
    }
    (levels, recon, true)
}

// ---------------------------------------------------------------------------
// Intra Prediction (Modes 0=Planar, 1=DC, 10=Horiz, 26=Vert) for 8 & 10-bit
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn intra_predict_block_u16(
    plane: &[u16],
    stride: usize,
    pic_w: usize,
    pic_h: usize,
    x0: usize,
    y0: usize,
    log2_size: usize,
    mode: u8,
    is_luma: bool,
    bit_depth: u8,
    is_avail: &dyn Fn(i32, i32) -> bool,
    dst: &mut [u16],
) {
    let n = 1usize << log2_size;
    let max_val = (1i32 << bit_depth) - 1;
    let mid = (1u16 << (bit_depth - 1)) as u16;
    let total_ref = 4 * n + 1;
    let mut ring_val = [mid; 4 * 16 + 1];
    let mut ring_avail = [false; 4 * 16 + 1];
    let ix0 = x0 as i32;
    let iy0 = y0 as i32;

    let mut first_avail: Option<usize> = None;
    for i in 0..(2 * n) {
        let y = (2 * n - 1 - i) as i32;
        let px = ix0 - 1;
        let py = iy0 + y;
        if px >= 0 && py >= 0 && (px as usize) < pic_w && (py as usize) < pic_h && is_avail(px, py)
        {
            ring_val[i] = plane[py as usize * stride + px as usize];
            ring_avail[i] = true;
            if first_avail.is_none() {
                first_avail = Some(i);
            }
        }
    }
    {
        let px = ix0 - 1;
        let py = iy0 - 1;
        if px >= 0 && py >= 0 && (px as usize) < pic_w && (py as usize) < pic_h && is_avail(px, py)
        {
            ring_val[2 * n] = plane[py as usize * stride + px as usize];
            ring_avail[2 * n] = true;
            if first_avail.is_none() {
                first_avail = Some(2 * n);
            }
        }
    }
    for x in 0..(2 * n) {
        let px = ix0 + x as i32;
        let py = iy0 - 1;
        let idx = 2 * n + 1 + x;
        if px >= 0 && py >= 0 && (px as usize) < pic_w && (py as usize) < pic_h && is_avail(px, py)
        {
            ring_val[idx] = plane[py as usize * stride + px as usize];
            ring_avail[idx] = true;
            if first_avail.is_none() {
                first_avail = Some(idx);
            }
        }
    }
    if let Some(first) = first_avail {
        let seed = ring_val[first];
        for i in 0..first {
            ring_val[i] = seed;
        }
        for i in (first + 1)..total_ref {
            if !ring_avail[i] {
                ring_val[i] = ring_val[i - 1];
            }
        }
    }

    let mut top = [mid; 33];
    let mut left = [mid; 33];
    top[0] = ring_val[2 * n];
    left[0] = ring_val[2 * n];
    for i in 0..(2 * n) {
        left[1 + i] = ring_val[2 * n - 1 - i];
        top[1 + i] = ring_val[2 * n + 1 + i];
    }

    // Reference sample smoothing (Clause 8.4.4.2.3): among modes {0, 1, 10, 26},
    // for n=8 luma ONLY mode 0 (Planar) triggers smoothing!
    if is_luma && n >= 8 && mode == 0 {
        let orig_top = top;
        let orig_left = left;
        let corner = ((i32::from(orig_left[1])
            + 2 * i32::from(orig_top[0])
            + i32::from(orig_top[1])
            + 2)
            >> 2) as u16;
        top[0] = corner;
        left[0] = corner;
        for i in 1..(2 * n) {
            left[i] = ((i32::from(orig_left[i - 1])
                + 2 * i32::from(orig_left[i])
                + i32::from(orig_left[i + 1])
                + 2)
                >> 2) as u16;
            top[i] = ((i32::from(orig_top[i - 1])
                + 2 * i32::from(orig_top[i])
                + i32::from(orig_top[i + 1])
                + 2)
                >> 2) as u16;
        }
    }

    match mode {
        0 => {
            // Planar
            let tr = i32::from(top[n + 1]);
            let bl = i32::from(left[n + 1]);
            let shift = log2_size + 1;
            let ni = n as i32;
            for y in 0..n {
                let ly = i32::from(left[1 + y]);
                for x in 0..n {
                    let h = (ni - 1 - x as i32) * ly + (x as i32 + 1) * tr;
                    let v = (ni - 1 - y as i32) * i32::from(top[1 + x]) + (y as i32 + 1) * bl;
                    dst[y * n + x] = ((h + v + ni) >> shift) as u16;
                }
            }
        }
        1 => {
            // DC
            let mut sum = n as i32;
            for i in 0..n {
                sum += i32::from(top[1 + i]) + i32::from(left[1 + i]);
            }
            let dc = sum >> (log2_size + 1);
            dst[..n * n].fill(dc as u16);
            if is_luma && n < 32 {
                dst[0] = ((i32::from(left[1]) + 2 * dc + i32::from(top[1]) + 2) >> 2) as u16;
                for x in 1..n {
                    dst[x] = ((i32::from(top[1 + x]) + 3 * dc + 2) >> 2) as u16;
                }
                for y in 1..n {
                    dst[y * n] = ((i32::from(left[1 + y]) + 3 * dc + 2) >> 2) as u16;
                }
            }
        }
        10 => {
            // Horizontal (angle = 0)
            for y in 0..n {
                let v = left[1 + y];
                dst[y * n..y * n + n].fill(v);
            }
            if is_luma && n < 32 {
                let l0 = i32::from(left[1]);
                let tl = i32::from(top[0]);
                for x in 0..n {
                    dst[x] = (l0 + ((i32::from(top[1 + x]) - tl) >> 1)).clamp(0, max_val) as u16;
                }
            }
        }
        26 => {
            // Vertical (angle = 0)
            for y in 0..n {
                for x in 0..n {
                    dst[y * n + x] = top[1 + x];
                }
            }
            if is_luma && n < 32 {
                let t0 = i32::from(top[1]);
                let tl = i32::from(left[0]);
                for y in 0..n {
                    dst[y * n] =
                        (t0 + ((i32::from(left[1 + y]) - tl) >> 1)).clamp(0, max_val) as u16;
                }
            }
        }
        _ => unreachable!("encoder selects from modes 0, 1, 10, 26"),
    }
}

// ---------------------------------------------------------------------------
// Inter Motion Compensation (Exact ITU-T H.265 Integer/Chroma Filters, 8 & 10-bit)
// ---------------------------------------------------------------------------

#[inline]
fn fetch_clamped_u16(plane: &[u16], w: usize, h: usize, x: i32, y: i32) -> i32 {
    let cx = x.clamp(0, w as i32 - 1) as usize;
    let cy = y.clamp(0, h as i32 - 1) as usize;
    i32::from(plane[cy * w + cx])
}

/// Interpolate a 16x16 luma block at integer-pel MV `(mv_x, mv_y)` (multiple of 4 in qpel)
/// into 14-bit intermediate buffer (scale `1 << (14 - bit_depth)`).
#[allow(clippy::too_many_arguments)]
fn mc_luma_int_u16(
    ref_y: &[u16],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    mv_x: i16,
    mv_y: i16,
    bit_depth: u8,
    dst: &mut [i32; 256],
) {
    debug_assert_eq!(mv_x & 3, 0);
    debug_assert_eq!(mv_y & 3, 0);
    let shift = 14 - usize::from(bit_depth);
    let ix = x0 as i32 + (i32::from(mv_x) >> 2);
    let iy = y0 as i32 + (i32::from(mv_y) >> 2);
    for y in 0..16 {
        let cy = (iy + y as i32).clamp(0, h as i32 - 1) as usize;
        let row = &ref_y[cy * w..];
        for x in 0..16 {
            let cx = (ix + x as i32).clamp(0, w as i32 - 1) as usize;
            dst[y * 16 + x] = i32::from(row[cx]) << shift;
        }
    }
}

/// Interpolate an 8x8 chroma block at eighth-pel MV `(mv_x, mv_y)` into 14-bit intermediate buffer.
#[allow(clippy::too_many_arguments)]
fn mc_chroma_u16(
    ref_c: &[u16],
    cw: usize,
    ch: usize,
    cx0: usize,
    cy0: usize,
    mv_x: i16,
    mv_y: i16,
    bit_depth: u8,
    dst: &mut [i32; 64],
) {
    let shift1 = 14 - usize::from(bit_depth); // 6 for 8-bit, 4 for 10-bit
    let shift2 = usize::from(bit_depth) - 8; // 0 for 8-bit, 2 for 10-bit
    let int_x = cx0 as i32 + (i32::from(mv_x) >> 3);
    let int_y = cy0 as i32 + (i32::from(mv_y) >> 3);
    let frac_x = (mv_x & 7) as usize;
    let frac_y = (mv_y & 7) as usize;

    if frac_x == 0 && frac_y == 0 {
        for y in 0..8 {
            for x in 0..8 {
                dst[y * 8 + x] =
                    fetch_clamped_u16(ref_c, cw, ch, int_x + x as i32, int_y + y as i32) << shift1;
            }
        }
        return;
    }
    if frac_y == 0 {
        let f = &CHROMA_EPEL_FILTER[frac_x];
        for y in 0..8 {
            let py = int_y + y as i32;
            for x in 0..8 {
                let bx = int_x + x as i32;
                let mut s = 0i32;
                for k in 0..4 {
                    s += fetch_clamped_u16(ref_c, cw, ch, bx + k as i32 - 1, py) * f[k];
                }
                dst[y * 8 + x] = s >> shift2;
            }
        }
        return;
    }
    if frac_x == 0 {
        let f = &CHROMA_EPEL_FILTER[frac_y];
        for y in 0..8 {
            let by = int_y + y as i32;
            for x in 0..8 {
                let px = int_x + x as i32;
                let mut s = 0i32;
                for k in 0..4 {
                    s += fetch_clamped_u16(ref_c, cw, ch, px, by + k as i32 - 1) * f[k];
                }
                dst[y * 8 + x] = s >> shift2;
            }
        }
        return;
    }
    let fh = &CHROMA_EPEL_FILTER[frac_x];
    let fv = &CHROMA_EPEL_FILTER[frac_y];
    let mut tmp = [0i32; 8 * 11];
    for y in 0..11 {
        let py = int_y + y as i32 - 1;
        for x in 0..8 {
            let bx = int_x + x as i32;
            let mut s = 0i32;
            for k in 0..4 {
                s += fetch_clamped_u16(ref_c, cw, ch, bx + k as i32 - 1, py) * fh[k];
            }
            tmp[y * 8 + x] = s >> shift2;
        }
    }
    for y in 0..8 {
        for x in 0..8 {
            let mut s = 0i32;
            for k in 0..4 {
                s += tmp[(y + k) * 8 + x] * fv[k];
            }
            dst[y * 8 + x] = s >> 6;
        }
    }
}

fn finalize_uni_pred(pred: &[i32], bit_depth: u8, out: &mut [u16]) {
    let shift = 14 - usize::from(bit_depth);
    let off = 1i32 << (shift - 1);
    let max_val = (1i32 << bit_depth) - 1;
    for (p, dst) in pred.iter().zip(out.iter_mut()) {
        *dst = ((*p + off) >> shift).clamp(0, max_val) as u16;
    }
}

fn finalize_bi_pred(p0: &[i32], p1: &[i32], bit_depth: u8, out: &mut [u16]) {
    let shift = 15 - usize::from(bit_depth);
    let off = 1i32 << (shift - 1);
    let max_val = (1i32 << bit_depth) - 1;
    for ((&a, &b), dst) in p0.iter().zip(p1.iter()).zip(out.iter_mut()) {
        *dst = ((a + b + off) >> shift).clamp(0, max_val) as u16;
    }
}

// ---------------------------------------------------------------------------
// Residual Block CABAC Encoder (Exact inverse of dec.rs::decode_residual_block)
// ---------------------------------------------------------------------------

fn select_scan_idx(is_intra: bool, log2_tb: usize, c_idx: usize, mode: u8) -> usize {
    if is_intra && (log2_tb == 2 || (log2_tb == 3 && c_idx == 0)) {
        if (6..=14).contains(&mode) {
            2 // SCAN_VERT
        } else if (22..=30).contains(&mode) {
            1 // SCAN_HORIZ
        } else {
            0 // SCAN_DIAG
        }
    } else {
        0
    }
}

fn scan_cg_pos(scan_idx: usize, log2_tb: usize, cg_idx: usize) -> (usize, usize) {
    match scan_idx {
        0 => match log2_tb {
            2 => (0, 0),
            3 => (usize::from(DIAG_SCAN_2X2_X[cg_idx]), usize::from(DIAG_SCAN_2X2_Y[cg_idx])),
            _ => (usize::from(DIAG_SCAN_4X4_X[cg_idx]), usize::from(DIAG_SCAN_4X4_Y[cg_idx])),
        },
        1 => (usize::from(HORIZ_SCAN_2X2_X[cg_idx]), usize::from(HORIZ_SCAN_2X2_Y[cg_idx])),
        _ => (usize::from(HORIZ_SCAN_2X2_Y[cg_idx]), usize::from(HORIZ_SCAN_2X2_X[cg_idx])),
    }
}

fn scan_in_cg(scan_idx: usize, pos: usize) -> (usize, usize) {
    match scan_idx {
        0 => (usize::from(DIAG_SCAN_4X4_X[pos]), usize::from(DIAG_SCAN_4X4_Y[pos])),
        1 => (usize::from(HORIZ_SCAN_4X4_X[pos]), usize::from(HORIZ_SCAN_4X4_Y[pos])),
        _ => (usize::from(HORIZ_SCAN_4X4_Y[pos]), usize::from(HORIZ_SCAN_4X4_X[pos])),
    }
}

fn last_sig_prefix_suffix(pos: usize) -> (usize, Option<(u32, usize)>) {
    match pos {
        0..=3 => (pos, None),
        4..=5 => (4, Some(((pos - 4) as u32, 1))),
        6..=7 => (5, Some(((pos - 6) as u32, 1))),
        8..=11 => (6, Some(((pos - 8) as u32, 2))),
        12..=15 => (7, Some(((pos - 12) as u32, 2))),
        _ => (7, Some((3, 2))),
    }
}

fn encode_last_sig_prefix(
    cabac: &mut CabacEncoder,
    base_ctx: usize,
    c_idx: usize,
    log2_tb: usize,
    prefix: usize,
) {
    let max_prefix = (log2_tb << 1) - 1;
    let (ctx_off, ctx_shift) = if c_idx == 0 {
        (3 * (log2_tb - 2) + ((log2_tb - 1) >> 2), (log2_tb + 1) >> 2)
    } else {
        (15, log2_tb - 2)
    };
    for p in 0..prefix {
        let inc = ctx_off + (p >> ctx_shift);
        cabac.encode_bin(base_ctx + inc, 1);
    }
    if prefix < max_prefix {
        let inc = ctx_off + (prefix >> ctx_shift);
        cabac.encode_bin(base_ctx + inc, 0);
    }
}

fn encode_residual_block(
    cabac: &mut CabacEncoder,
    levels: &[i16],
    log2_tb: usize,
    c_idx: usize,
    scan_idx: usize,
) {
    let n = 1usize << log2_tb;
    let cg_dim = n >> 2;
    let num_cgs = cg_dim * cg_dim;

    // Locate last significant coefficient in scan order.
    let mut last_sub_block = 0usize;
    let mut last_scan_in_cg = 0usize;
    let mut last_x = 0usize;
    let mut last_y = 0usize;
    let mut found = false;
    for sub_idx in (0..num_cgs).rev() {
        let (x_cg, y_cg) = scan_cg_pos(scan_idx, log2_tb, sub_idx);
        for p in (0..16usize).rev() {
            let (dx, dy) = scan_in_cg(scan_idx, p);
            let xc = (x_cg << 2) + dx;
            let yc = (y_cg << 2) + dy;
            if levels[yc * n + xc] != 0 {
                last_sub_block = sub_idx;
                last_scan_in_cg = p;
                last_x = xc;
                last_y = yc;
                found = true;
                break;
            }
        }
        if found {
            break;
        }
    }
    debug_assert!(found, "encode_residual_block called on all-zero block");

    let (enc_x, enc_y) = if scan_idx == 2 {
        (last_y, last_x)
    } else {
        (last_x, last_y)
    };
    let (pre_x, suf_x) = last_sig_prefix_suffix(enc_x);
    let (pre_y, suf_y) = last_sig_prefix_suffix(enc_y);
    encode_last_sig_prefix(cabac, ctx::LAST_SIG_COEFF_X_PREFIX, c_idx, log2_tb, pre_x);
    encode_last_sig_prefix(cabac, ctx::LAST_SIG_COEFF_Y_PREFIX, c_idx, log2_tb, pre_y);
    if let Some((v, bits)) = suf_x {
        cabac.encode_bypass_bits(v, bits);
    }
    if let Some((v, bits)) = suf_y {
        cabac.encode_bypass_bits(v, bits);
    }

    let mut csbf = [[0u8; 4]; 4];
    let mut last_greater1_ctx = 1usize;

    for sub_idx in (0..=last_sub_block).rev() {
        let (x_cg, y_cg) = scan_cg_pos(scan_idx, log2_tb, sub_idx);
        let mut sub_has_nz = false;
        for p in 0..16 {
            let (dx, dy) = scan_in_cg(scan_idx, p);
            if levels[((y_cg << 2) + dy) * n + ((x_cg << 2) + dx)] != 0 {
                sub_has_nz = true;
                break;
            }
        }

        let mut infer_sb_dc = false;
        if sub_idx == last_sub_block || sub_idx == 0 {
            csbf[x_cg][y_cg] = 1;
        } else {
            let right = if x_cg + 1 < cg_dim { csbf[x_cg + 1][y_cg] } else { 0 };
            let below = if y_cg + 1 < cg_dim { csbf[x_cg][y_cg + 1] } else { 0 };
            let ctx_inc = usize::from((right | below) != 0) + if c_idx > 0 { 2 } else { 0 };
            let flag = u8::from(sub_has_nz);
            cabac.encode_bin(ctx::CODED_SUB_BLOCK_FLAG + ctx_inc, flag);
            csbf[x_cg][y_cg] = flag;
            infer_sb_dc = true;
        }
        if csbf[x_cg][y_cg] == 0 {
            continue;
        }

        let mut sig_positions = [0usize; 16];
        let mut num_sig = 0usize;
        let n_end = if sub_idx == last_sub_block {
            sig_positions[0] = last_scan_in_cg;
            num_sig = 1;
            last_scan_in_cg as i32 - 1
        } else {
            15i32
        };

        if n_end >= 0 {
            let right = if x_cg + 1 < cg_dim {
                usize::from(csbf[x_cg + 1][y_cg] != 0)
            } else {
                0
            };
            let below = if y_cg + 1 < cg_dim {
                usize::from(csbf[x_cg][y_cg + 1] != 0)
            } else {
                0
            };
            let prev_sig = right + (below << 1);
            let map_row = if log2_tb == 2 { 0 } else { (prev_sig + 1) * 16 };
            let mut scf_offset = if c_idx != 0 { 27 } else { 0 };
            if log2_tb > 2 {
                if c_idx == 0 {
                    if x_cg > 0 || y_cg > 0 {
                        scf_offset += 3;
                    }
                    if log2_tb == 3 {
                        scf_offset += if scan_idx == 0 { 9 } else { 15 };
                    } else {
                        scf_offset += 21;
                    }
                } else if log2_tb == 3 {
                    scf_offset += 9;
                } else {
                    scf_offset += 12;
                }
            }

            let sig_before = num_sig;
            let mut p = n_end;
            while p > 0 {
                let (dx, dy) = scan_in_cg(scan_idx, p as usize);
                let nz = levels[((y_cg << 2) + dy) * n + ((x_cg << 2) + dx)] != 0;
                let inc = usize::from(SIG_CTX_MAP[scan_idx][map_row + p as usize]) + scf_offset;
                cabac.encode_bin(ctx::SIG_COEFF_FLAG + inc, u8::from(nz));
                if nz {
                    sig_positions[num_sig] = p as usize;
                    num_sig += 1;
                }
                p -= 1;
            }
            if num_sig != sig_before {
                infer_sb_dc = false;
            }
            if infer_sb_dc {
                sig_positions[num_sig] = 0;
                num_sig += 1;
            } else {
                let (dx, dy) = scan_in_cg(scan_idx, 0);
                let nz = levels[((y_cg << 2) + dy) * n + ((x_cg << 2) + dx)] != 0;
                let dc_ctx = if sub_idx == 0 {
                    if c_idx == 0 { 0 } else { 27 }
                } else {
                    scf_offset + 2
                };
                cabac.encode_bin(ctx::SIG_COEFF_FLAG + dc_ctx, u8::from(nz));
                if nz {
                    sig_positions[num_sig] = 0;
                    num_sig += 1;
                }
            }
        }

        if num_sig == 0 {
            continue;
        }

        let mut abs_levels = [0i32; 16];
        let mut signs = [0u8; 16];
        for k in 0..num_sig {
            let (dx, dy) = scan_in_cg(scan_idx, sig_positions[k]);
            let v = i32::from(levels[((y_cg << 2) + dy) * n + ((x_cg << 2) + dx)]);
            abs_levels[k] = v.abs();
            signs[k] = u8::from(v < 0);
        }

        let mut ctx_set = if sub_idx == 0 || c_idx > 0 { 0usize } else { 2usize };
        if sub_idx != last_sub_block && last_greater1_ctx == 0 {
            ctx_set += 1;
        }
        let mut greater1_ctx = 1usize;
        let mut gt1_flags = [false; 16];
        let mut first_gt1_idx: Option<usize> = None;
        let gt1_count = num_sig.min(8);
        let gt1_base = if c_idx > 0 { 16 } else { 0 } + ctx_set * 4;
        for k in 0..gt1_count {
            let gt1 = abs_levels[k] > 1;
            cabac.encode_bin(
                ctx::COEFF_ABS_LEVEL_GREATER1_FLAG + gt1_base + greater1_ctx,
                u8::from(gt1),
            );
            gt1_flags[k] = gt1;
            if gt1 {
                if first_gt1_idx.is_none() {
                    first_gt1_idx = Some(k);
                }
                greater1_ctx = 0;
            } else if greater1_ctx > 0 && greater1_ctx < 3 {
                greater1_ctx += 1;
            }
        }
        last_greater1_ctx = greater1_ctx;

        let mut first_gt2 = false;
        if let Some(fidx) = first_gt1_idx {
            first_gt2 = abs_levels[fidx] > 2;
            let gt2_ctx = (if c_idx > 0 { 4 } else { 0 }) + ctx_set;
            cabac.encode_bin(ctx::COEFF_ABS_LEVEL_GREATER2_FLAG + gt2_ctx, u8::from(first_gt2));
        }

        for k in 0..num_sig {
            cabac.encode_bypass(signs[k]);
        }

        let mut rice_param = 0usize;
        for k in 0..num_sig {
            let base_level = 1
                + i32::from(k < 8 && gt1_flags[k])
                + i32::from(first_gt1_idx == Some(k) && first_gt2);
            let need_rem =
                (k >= 8) || (gt1_flags[k] && (first_gt1_idx != Some(k) || first_gt2));
            if need_rem {
                let rem = abs_levels[k] - base_level;
                debug_assert!(rem >= 0);
                cabac.encode_coeff_abs_level_remaining(rem, rice_param);
                if abs_levels[k] > (3 << rice_param) {
                    rice_param = (rice_param + 1).min(4);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Picture Reconstruction Buffer, Merge/AMVP Context, & Slice Encoder
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct CuMv {
    pred_l0: bool,
    pred_l1: bool,
    poc_l0: i32,
    poc_l1: i32,
    mv_l0: [i16; 2],
    mv_l1: [i16; 2],
}

#[derive(Clone)]
struct ReconPic {
    poc: i32,
    coded_w: usize,
    coded_h: usize,
    y: Vec<u16>,
    u: Vec<u16>,
    v: Vec<u16>,
}

fn pad_frame_to_coded(src: &HevcFramePlanes, w: usize, h: usize, cw_pic: usize, ch_pic: usize) -> ReconPic {
    let mut y = vec![0u16; cw_pic * ch_pic];
    for row in 0..ch_pic {
        let sy = row.min(h - 1);
        for col in 0..cw_pic {
            let sx = col.min(w - 1);
            y[row * cw_pic + col] = src.y[sy * w + sx];
        }
    }
    let src_cw = w / 2;
    let src_ch = h / 2;
    let dst_cw = cw_pic / 2;
    let dst_ch = ch_pic / 2;
    let mut u = vec![0u16; dst_cw * dst_ch];
    let mut v = vec![0u16; dst_cw * dst_ch];
    for row in 0..dst_ch {
        let sy = row.min(src_ch - 1);
        for col in 0..dst_cw {
            let sx = col.min(src_cw - 1);
            u[row * dst_cw + col] = src.u[sy * src_cw + sx];
            v[row * dst_cw + col] = src.v[sy * src_cw + sx];
        }
    }
    ReconPic {
        poc: 0,
        coded_w: cw_pic,
        coded_h: ch_pic,
        y,
        u,
        v,
    }
}

fn scale_mv_poc(mv: [i16; 2], cur_poc: i32, cur_ref_poc: i32, src_poc: i32, src_ref_poc: i32) -> [i16; 2] {
    let td = (src_poc - src_ref_poc).clamp(-128, 127);
    let tb = (cur_poc - cur_ref_poc).clamp(-128, 127);
    if td == 0 || td == tb {
        return mv;
    }
    let tx = (16384 + (td.abs() >> 1)) / td;
    let dist_scale = ((tb * tx + 32) >> 6).clamp(-4096, 4095);
    let sx = {
        let p = dist_scale * i32::from(mv[0]);
        ((p + 127 + i32::from(p < 0)) >> 8).clamp(-32768, 32767) as i16
    };
    let sy = {
        let p = dist_scale * i32::from(mv[1]);
        ((p + 127 + i32::from(p < 0)) >> 8).clamp(-32768, 32767) as i16
    };
    [sx, sy]
}

struct SliceCtx {
    ctu_cols: usize,
    ctu_rows: usize,
    coded_w: usize,
    coded_h: usize,
    bit_depth: u8,
    poc: i32,
    slice_type: u8,
    ref_poc_l0: i32,
    ref_poc_l1: i32,
    is_intra_ctu: Vec<bool>,
    is_skip_ctu: Vec<bool>,
    intra_mode_ctu: Vec<u8>,
    mv_ctu: Vec<CuMv>,
    decoded_ctu: Vec<bool>,
    rec_y: Vec<u16>,
    rec_u: Vec<u16>,
    rec_v: Vec<u16>,
}

impl SliceCtx {
    fn new(
        coded_w: usize,
        coded_h: usize,
        bit_depth: u8,
        poc: i32,
        slice_type: u8,
        ref_poc_l0: i32,
        ref_poc_l1: i32,
    ) -> Self {
        let ctu_cols = coded_w / 16;
        let ctu_rows = coded_h / 16;
        let n = ctu_cols * ctu_rows;
        let mid = 1u16 << (bit_depth - 1);
        Self {
            ctu_cols,
            ctu_rows,
            coded_w,
            coded_h,
            bit_depth,
            poc,
            slice_type,
            ref_poc_l0,
            ref_poc_l1,
            is_intra_ctu: vec![false; n],
            is_skip_ctu: vec![false; n],
            intra_mode_ctu: vec![1; n],
            mv_ctu: vec![CuMv::default(); n],
            decoded_ctu: vec![false; n],
            rec_y: vec![mid; coded_w * coded_h],
            rec_u: vec![mid; (coded_w / 2) * (coded_h / 2)],
            rec_v: vec![mid; (coded_w / 2) * (coded_h / 2)],
        }
    }

    fn ctu_avail_inter(&self, nx: i32, ny: i32) -> Option<CuMv> {
        if nx < 0 || ny < 0 {
            return None;
        }
        let ux = nx as usize;
        let uy = ny as usize;
        if ux >= self.coded_w || uy >= self.coded_h {
            return None;
        }
        let ci = (uy >> 4) * self.ctu_cols + (ux >> 4);
        if !self.decoded_ctu[ci] || self.is_intra_ctu[ci] {
            return None;
        }
        let f = self.mv_ctu[ci];
        if f.pred_l0 || f.pred_l1 { Some(f) } else { None }
    }

    /// Exact match to `dec.rs::derive_intra_luma_mpm` for 16x16 CTU (`y0 & 15 == 0`, so cand_b is always DC=1!).
    fn derive_intra_mpm(&self, cx: usize, cy: usize) -> [u8; 3] {
        let cand_a = if cx > 0 {
            let left = cy * self.ctu_cols + (cx - 1);
            if self.is_intra_ctu[left] { self.intra_mode_ctu[left] } else { 1 }
        } else {
            1
        };
        // Because CtbLog2SizeY == 4 and every CU is a whole CTU, (y0 & ctb_mask) == 0,
        // so ITU-T H.265 Clause 8.4.2 specifies cand_b = INTRA_DC (1).
        let cand_b = 1u8;
        if cand_a == cand_b {
            [0, 1, 26]
        } else {
            let c2 = if cand_a != 0 { 0 } else { 26 };
            [cand_a, cand_b, c2]
        }
    }

    /// Exact match to `dec.rs::derive_merge_mv(..., merge_idx = 0)` with `max_num_merge_cand = 1`, `temporal_mvp = false`.
    fn derive_merge_cand0(&self, x0: usize, y0: usize) -> CuMv {
        // Order: A1 (x0-1, y0+15), B1 (x0+15, y0-1), B0 (x0+16, y0-1), A0 (x0-1, y0+16), B2 (x0-1, y0-1), then zero-MV.
        let probes = [
            (x0 as i32 - 1, y0 as i32 + 15),
            (x0 as i32 + 15, y0 as i32 - 1),
            (x0 as i32 + 16, y0 as i32 - 1),
            (x0 as i32 - 1, y0 as i32 + 16),
            (x0 as i32 - 1, y0 as i32 - 1),
        ];
        for (px, py) in probes {
            if let Some(f) = self.ctu_avail_inter(px, py) {
                return f;
            }
        }
        CuMv {
            pred_l0: true,
            pred_l1: self.slice_type == SLICE_B,
            poc_l0: self.ref_poc_l0,
            poc_l1: if self.slice_type == SLICE_B { self.ref_poc_l1 } else { 0 },
            mv_l0: [0, 0],
            mv_l1: [0, 0],
        }
    }

    /// Exact match to `dec.rs::derive_amvp` (`list = 0 or 1`, `ref_idx = 0`, `temporal_mvp = false`).
    fn derive_amvp(&self, x0: usize, y0: usize, list: usize) -> [[i16; 2]; 2] {
        let target_poc = if list == 0 { self.ref_poc_l0 } else { self.ref_poc_l1 };
        let check_unscaled = |nx: i32, ny: i32| -> Option<[i16; 2]> {
            let f = self.ctu_avail_inter(nx, ny)?;
            if list == 0 {
                if f.pred_l0 && f.poc_l0 == target_poc {
                    return Some(f.mv_l0);
                }
                if f.pred_l1 && f.poc_l1 == target_poc {
                    return Some(f.mv_l1);
                }
            } else {
                if f.pred_l1 && f.poc_l1 == target_poc {
                    return Some(f.mv_l1);
                }
                if f.pred_l0 && f.poc_l0 == target_poc {
                    return Some(f.mv_l0);
                }
            }
            None
        };
        let check_scaled = |nx: i32, ny: i32| -> Option<[i16; 2]> {
            let f = self.ctu_avail_inter(nx, ny)?;
            if list == 0 {
                if f.pred_l0 {
                    return Some(scale_mv_poc(f.mv_l0, self.poc, target_poc, self.poc, f.poc_l0));
                }
                if f.pred_l1 {
                    return Some(scale_mv_poc(f.mv_l1, self.poc, target_poc, self.poc, f.poc_l1));
                }
            } else {
                if f.pred_l1 {
                    return Some(scale_mv_poc(f.mv_l1, self.poc, target_poc, self.poc, f.poc_l1));
                }
                if f.pred_l0 {
                    return Some(scale_mv_poc(f.mv_l0, self.poc, target_poc, self.poc, f.poc_l0));
                }
            }
            None
        };

        let a_coords = [
            (x0 as i32 - 1, y0 as i32 + 16),
            (x0 as i32 - 1, y0 as i32 + 15),
        ];
        let b_coords = [
            (x0 as i32 + 16, y0 as i32 - 1),
            (x0 as i32 + 15, y0 as i32 - 1),
            (x0 as i32 - 1, y0 as i32 - 1),
        ];
        let is_scaled_a = self.ctu_avail_inter(a_coords[0].0, a_coords[0].1).is_some()
            || self.ctu_avail_inter(a_coords[1].0, a_coords[1].1).is_some();

        let mut mv_a = a_coords.iter().find_map(|&(x, y)| check_unscaled(x, y));
        if mv_a.is_none() {
            mv_a = a_coords.iter().find_map(|&(x, y)| check_scaled(x, y));
        }
        let mut mv_b = b_coords.iter().find_map(|&(x, y)| check_unscaled(x, y));
        if !is_scaled_a {
            if let Some(ub) = mv_b {
                mv_a = Some(ub);
            }
            mv_b = b_coords.iter().find_map(|&(x, y)| check_scaled(x, y));
        }
        let mut cands = Vec::with_capacity(2);
        if let Some(a) = mv_a {
            cands.push(a);
        }
        if let Some(b) = mv_b {
            if mv_a != Some(b) {
                cands.push(b);
            }
        }
        while cands.len() < 2 {
            cands.push([0, 0]);
        }
        [cands[0], cands[1]]
    }
}

fn sad_16x16_luma(
    src_y: &[u16],
    ref_y: &[u16],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    dx_pel: i32,
    dy_pel: i32,
) -> u64 {
    let mut sum = 0u64;
    let rx0 = x0 as i32 + dx_pel;
    let ry0 = y0 as i32 + dy_pel;
    for y in 0..16 {
        let sy = (y0 + y) * w + x0;
        let cy = (ry0 + y as i32).clamp(0, h as i32 - 1) as usize;
        let rrow = &ref_y[cy * w..];
        for x in 0..16 {
            let cx = (rx0 + x as i32).clamp(0, w as i32 - 1) as usize;
            sum += (i32::from(src_y[sy + x]) - i32::from(rrow[cx])).unsigned_abs() as u64;
        }
    }
    sum
}

/// Fast coarse-to-fine integer-pel motion search returning quarter-pel MV `[dx*4, dy*4]`.
fn search_motion_int(
    src_y: &[u16],
    ref_y: &[u16],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    mvp: [i16; 2],
) -> ([i16; 2], u64) {
    let mut best_dx = 0i32;
    let mut best_dy = 0i32;
    let mut best_cost = sad_16x16_luma(src_y, ref_y, w, h, x0, y0, 0, 0);

    // Also test predictor rounded to integer-pel
    let px = (i32::from(mvp[0]) >> 2).clamp(-16, 16);
    let py = (i32::from(mvp[1]) >> 2).clamp(-16, 16);
    if px != 0 || py != 0 {
        let c = sad_16x16_luma(src_y, ref_y, w, h, x0, y0, px, py);
        if c < best_cost {
            best_cost = c;
            best_dx = px;
            best_dy = py;
        }
    }

    // Coarse step=2 over [-8..=8] + fine step=1 around best
    if best_cost > 0 {
        let (cx, cy) = (best_dx, best_dy);
        for dy in (-8..=8).step_by(2) {
            for dx in (-8..=8).step_by(2) {
                let tx = (cx + dx).clamp(-16, 16);
                let ty = (cy + dy).clamp(-16, 16);
                let penalty = ((tx - px).abs() + (ty - py).abs()) as u64 * 4;
                let c = sad_16x16_luma(src_y, ref_y, w, h, x0, y0, tx, ty) + penalty;
                if c < best_cost {
                    best_cost = c;
                    best_dx = tx;
                    best_dy = ty;
                }
            }
        }
        let (cx2, cy2) = (best_dx, best_dy);
        for dy in -1..=1 {
            for dx in -1..=1 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let tx = (cx2 + dx).clamp(-16, 16);
                let ty = (cy2 + dy).clamp(-16, 16);
                let penalty = ((tx - px).abs() + (ty - py).abs()) as u64 * 4;
                let c = sad_16x16_luma(src_y, ref_y, w, h, x0, y0, tx, ty) + penalty;
                if c < best_cost {
                    best_cost = c;
                    best_dx = tx;
                    best_dy = ty;
                }
            }
        }
    }
    let true_sad = sad_16x16_luma(src_y, ref_y, w, h, x0, y0, best_dx, best_dy);
    ([(best_dx * 4) as i16, (best_dy * 4) as i16], true_sad)
}

#[allow(clippy::too_many_arguments)]
fn predict_inter_ctu(
    mv: CuMv,
    ref0: &ReconPic,
    ref1: Option<&ReconPic>,
    x0: usize,
    y0: usize,
    bit_depth: u8,
) -> ([u16; 256], [u16; 64], [u16; 64]) {
    let w = ref0.coded_w;
    let h = ref0.coded_h;
    let cw = w / 2;
    let ch = h / 2;
    let cx0 = x0 / 2;
    let cy0 = y0 / 2;
    let mut py = [0u16; 256];
    let mut pu = [0u16; 64];
    let mut pv = [0u16; 64];

    if mv.pred_l0 && mv.pred_l1 {
        let r1 = ref1.unwrap_or(ref0);
        let mut y0p = [0i32; 256];
        let mut y1p = [0i32; 256];
        mc_luma_int_u16(&ref0.y, w, h, x0, y0, mv.mv_l0[0], mv.mv_l0[1], bit_depth, &mut y0p);
        mc_luma_int_u16(&r1.y, w, h, x0, y0, mv.mv_l1[0], mv.mv_l1[1], bit_depth, &mut y1p);
        finalize_bi_pred(&y0p, &y1p, bit_depth, &mut py);

        let mut c0 = [0i32; 64];
        let mut c1 = [0i32; 64];
        mc_chroma_u16(&ref0.u, cw, ch, cx0, cy0, mv.mv_l0[0], mv.mv_l0[1], bit_depth, &mut c0);
        mc_chroma_u16(&r1.u, cw, ch, cx0, cy0, mv.mv_l1[0], mv.mv_l1[1], bit_depth, &mut c1);
        finalize_bi_pred(&c0, &c1, bit_depth, &mut pu);

        mc_chroma_u16(&ref0.v, cw, ch, cx0, cy0, mv.mv_l0[0], mv.mv_l0[1], bit_depth, &mut c0);
        mc_chroma_u16(&r1.v, cw, ch, cx0, cy0, mv.mv_l1[0], mv.mv_l1[1], bit_depth, &mut c1);
        finalize_bi_pred(&c0, &c1, bit_depth, &mut pv);
    } else {
        let (rpic, mvec) = if mv.pred_l0 {
            (ref0, mv.mv_l0)
        } else {
            (ref1.unwrap_or(ref0), mv.mv_l1)
        };
        let mut yp = [0i32; 256];
        mc_luma_int_u16(&rpic.y, w, h, x0, y0, mvec[0], mvec[1], bit_depth, &mut yp);
        finalize_uni_pred(&yp, bit_depth, &mut py);

        let mut cp = [0i32; 64];
        mc_chroma_u16(&rpic.u, cw, ch, cx0, cy0, mvec[0], mvec[1], bit_depth, &mut cp);
        finalize_uni_pred(&cp, bit_depth, &mut pu);

        mc_chroma_u16(&rpic.v, cw, ch, cx0, cy0, mvec[0], mvec[1], bit_depth, &mut cp);
        finalize_uni_pred(&cp, bit_depth, &mut pv);
    }
    (py, pu, pv)
}

struct CuTuLevels {
    cbf_luma: [bool; 4],
    cbf_cb: [bool; 4],
    cbf_cr: [bool; 4],
    luma_levels: [[i16; 64]; 4],
    cb_levels: [[i16; 16]; 4],
    cr_levels: [[i16; 16]; 4],
    rec_y: [u16; 256],
    rec_u: [u16; 64],
    rec_v: [u16; 64],
    any_nz: bool,
    sse: u64,
}

/// Evaluate an Intra 16x16 CU at one of `{0, 1, 10, 26}` with exact sequential 4x(8x8 luma + 4x4 chroma)
/// TU reconstruction (matching `HevcMainDecoder` bit-for-bit!).
#[allow(clippy::too_many_arguments)]
fn evaluate_intra_ctu(
    sctx: &SliceCtx,
    src: &ReconPic,
    x0: usize,
    y0: usize,
    mode: u8,
    qp_y: i32,
) -> CuTuLevels {
    let w = sctx.coded_w;
    let h = sctx.coded_h;
    let cw = w / 2;
    let ch = h / 2;
    let max_val = (1i32 << sctx.bit_depth) - 1;

    // Copy small local border + block into temporary scratch slices? Even simpler:
    // keep a 16x16 work patch overlaid on `sctx.rec_*` via closure!
    let mut rec_y = [0u16; 256];
    let mut rec_u = [0u16; 64];
    let mut rec_v = [0u16; 64];
    let mut sub_done = [false; 4];

    let mut out = CuTuLevels {
        cbf_luma: [false; 4],
        cbf_cb: [false; 4],
        cbf_cr: [false; 4],
        luma_levels: [[0; 64]; 4],
        cb_levels: [[0; 16]; 4],
        cr_levels: [[0; 16]; 4],
        rec_y: [0; 256],
        rec_u: [0; 64],
        rec_v: [0; 64],
        any_nz: false,
        sse: 0,
    };

    // We need intra_predict_block_u16 to see BOTH already-decoded neighbor CTUs in `sctx.rec_*`
    // AND earlier sub-TUs (`sub_idx < cur`) inside the current 16x16 CTU!
    // Construct a tiny patched read plane? Even faster: copy just the needed 33x33 neighborhood
    // or use a lightweight read helper! Since `coded_w` can be up to 4K, copying the whole picture
    // would be slow, so let's read through an inline 33x33 local window centered at (x0-1, y0-1)!
    let mut win_y = [0u16; 33 * 33];
    let mut win_u = [0u16; 17 * 17];
    let mut win_v = [0u16; 17 * 17];
    let ox = x0.saturating_sub(1);
    let oy = y0.saturating_sub(1);
    let lx_base = x0 - ox; // 0 if x0==0 else 1
    let ly_base = y0 - oy; // 0 if y0==0 else 1
    for dy in 0..33 {
        let py = oy + dy;
        if py >= h {
            break;
        }
        for dx in 0..33 {
            let px = ox + dx;
            if px >= w {
                break;
            }
            win_y[dy * 33 + dx] = sctx.rec_y[py * w + px];
        }
    }
    let cox = (x0 / 2).saturating_sub(1);
    let coy = (y0 / 2).saturating_sub(1);
    let clx_base = (x0 / 2) - cox;
    let cly_base = (y0 / 2) - coy;
    for dy in 0..17 {
        let py = coy + dy;
        if py >= ch {
            break;
        }
        for dx in 0..17 {
            let px = cox + dx;
            if px >= cw {
                break;
            }
            win_u[dy * 17 + dx] = sctx.rec_u[py * cw + px];
            win_v[dy * 17 + dx] = sctx.rec_v[py * cw + px];
        }
    }

    let mut pred_y = [0u16; 64];
    let mut pred_c = [0u16; 16];
    let mut resid_y = [0i32; 64];
    let mut resid_c = [0i32; 16];

    for sub_idx in 0..4usize {
        let sx_off = (sub_idx & 1) * 8;
        let sy_off = (sub_idx >> 1) * 8;
        let lx = lx_base + sx_off;
        let ly = ly_base + sy_off;
        let avail_y = |px: i32, py: i32| -> bool {
            let gx = ox as i32 + px;
            let gy = oy as i32 + py;
            if gx < 0 || gy < 0 || gx as usize >= w || gy as usize >= h {
                return false;
            }
            let ugx = gx as usize;
            let ugy = gy as usize;
            if ugx >= x0 && ugx < x0 + 16 && ugy >= y0 && ugy < y0 + 16 {
                let b = ((ugy - y0) / 8) * 2 + ((ugx - x0) / 8);
                sub_done[b]
            } else {
                let ci = (ugy >> 4) * sctx.ctu_cols + (ugx >> 4);
                sctx.decoded_ctu[ci]
            }
        };
        intra_predict_block_u16(
            &win_y,
            33,
            (w - ox).min(33),
            (h - oy).min(33),
            lx,
            ly,
            3,
            mode,
            true,
            sctx.bit_depth,
            &avail_y,
            &mut pred_y,
        );
        for dy in 0..8 {
            for dx in 0..8 {
                let s = i32::from(src.y[(y0 + sy_off + dy) * w + (x0 + sx_off + dx)]);
                resid_y[dy * 8 + dx] = s - i32::from(pred_y[dy * 8 + dx]);
            }
        }
        let (lvls, rrec, nz) =
            transform_quant_reconstruct(&resid_y, 3, qp_y, 0, true, sctx.bit_depth);
        out.cbf_luma[sub_idx] = nz;
        out.luma_levels[sub_idx].copy_from_slice(&lvls);
        if nz {
            out.any_nz = true;
        }
        for dy in 0..8 {
            for dx in 0..8 {
                let r = (i32::from(pred_y[dy * 8 + dx]) + i32::from(rrec[dy * 8 + dx]))
                    .clamp(0, max_val) as u16;
                let s = i32::from(src.y[(y0 + sy_off + dy) * w + (x0 + sx_off + dx)]);
                let d = i64::from(s - i32::from(r));
                out.sse += (d * d) as u64;
                rec_y[(sy_off + dy) * 16 + (sx_off + dx)] = r;
                win_y[(ly + dy) * 33 + (lx + dx)] = r;
            }
        }

        // Chroma 4x4 Cb & Cr (with same sub-TU availability excluding current 4x4)
        let csx_off = (sub_idx & 1) * 4;
        let csy_off = (sub_idx >> 1) * 4;
        let clx = clx_base + csx_off;
        let cly = cly_base + csy_off;
        let avail_c = |px: i32, py: i32| -> bool {
            let gx = (cox as i32 + px) * 2;
            let gy = (coy as i32 + py) * 2;
            if gx < 0 || gy < 0 || gx as usize >= w || gy as usize >= h {
                return false;
            }
            let ugx = gx as usize;
            let ugy = gy as usize;
            if ugx >= x0 && ugx < x0 + 16 && ugy >= y0 && ugy < y0 + 16 {
                let b = ((ugy - y0) / 8) * 2 + ((ugx - x0) / 8);
                sub_done[b]
            } else {
                let ci = (ugy >> 4) * sctx.ctu_cols + (ugx >> 4);
                sctx.decoded_ctu[ci]
            }
        };

        // Cb
        intra_predict_block_u16(
            &win_u,
            17,
            (cw - cox).min(17),
            (ch - coy).min(17),
            clx,
            cly,
            2,
            mode,
            false,
            sctx.bit_depth,
            &avail_c,
            &mut pred_c,
        );
        for dy in 0..4 {
            for dx in 0..4 {
                let s = i32::from(src.u[(y0 / 2 + csy_off + dy) * cw + (x0 / 2 + csx_off + dx)]);
                resid_c[dy * 4 + dx] = s - i32::from(pred_c[dy * 4 + dx]);
            }
        }
        let (lvls_u, rrec_u, nz_u) =
            transform_quant_reconstruct(&resid_c, 2, qp_y, 1, true, sctx.bit_depth);
        out.cbf_cb[sub_idx] = nz_u;
        out.cb_levels[sub_idx].copy_from_slice(&lvls_u);
        if nz_u {
            out.any_nz = true;
        }
        for dy in 0..4 {
            for dx in 0..4 {
                let r = (i32::from(pred_c[dy * 4 + dx]) + i32::from(rrec_u[dy * 4 + dx]))
                    .clamp(0, max_val) as u16;
                let s = i32::from(src.u[(y0 / 2 + csy_off + dy) * cw + (x0 / 2 + csx_off + dx)]);
                let d = i64::from(s - i32::from(r));
                out.sse += (d * d) as u64;
                rec_u[(csy_off + dy) * 8 + (csx_off + dx)] = r;
                win_u[(cly + dy) * 17 + (clx + dx)] = r;
            }
        }

        // Cr
        intra_predict_block_u16(
            &win_v,
            17,
            (cw - cox).min(17),
            (ch - coy).min(17),
            clx,
            cly,
            2,
            mode,
            false,
            sctx.bit_depth,
            &avail_c,
            &mut pred_c,
        );
        for dy in 0..4 {
            for dx in 0..4 {
                let s = i32::from(src.v[(y0 / 2 + csy_off + dy) * cw + (x0 / 2 + csx_off + dx)]);
                resid_c[dy * 4 + dx] = s - i32::from(pred_c[dy * 4 + dx]);
            }
        }
        let (lvls_v, rrec_v, nz_v) =
            transform_quant_reconstruct(&resid_c, 2, qp_y, 2, true, sctx.bit_depth);
        out.cbf_cr[sub_idx] = nz_v;
        out.cr_levels[sub_idx].copy_from_slice(&lvls_v);
        if nz_v {
            out.any_nz = true;
        }
        for dy in 0..4 {
            for dx in 0..4 {
                let r = (i32::from(pred_c[dy * 4 + dx]) + i32::from(rrec_v[dy * 4 + dx]))
                    .clamp(0, max_val) as u16;
                let s = i32::from(src.v[(y0 / 2 + csy_off + dy) * cw + (x0 / 2 + csx_off + dx)]);
                let d = i64::from(s - i32::from(r));
                out.sse += (d * d) as u64;
                rec_v[(csy_off + dy) * 8 + (csx_off + dx)] = r;
                win_v[(cly + dy) * 17 + (clx + dx)] = r;
            }
        }

        sub_done[sub_idx] = true;
    }

    out.rec_y = rec_y;
    out.rec_u = rec_u;
    out.rec_v = rec_v;
    out
}

/// Evaluate Inter 16x16 CU given motion-compensated predictors `(py, pu, pv)`.
#[allow(clippy::too_many_arguments)]
fn evaluate_inter_ctu(
    src: &ReconPic,
    x0: usize,
    y0: usize,
    py: &[u16; 256],
    pu: &[u16; 64],
    pv: &[u16; 64],
    qp_y: i32,
    bit_depth: u8,
) -> CuTuLevels {
    let w = src.coded_w;
    let cw = w / 2;
    let max_val = (1i32 << bit_depth) - 1;
    let mut out = CuTuLevels {
        cbf_luma: [false; 4],
        cbf_cb: [false; 4],
        cbf_cr: [false; 4],
        luma_levels: [[0; 64]; 4],
        cb_levels: [[0; 16]; 4],
        cr_levels: [[0; 16]; 4],
        rec_y: [0; 256],
        rec_u: [0; 64],
        rec_v: [0; 64],
        any_nz: false,
        sse: 0,
    };
    let mut resid_y = [0i32; 64];
    let mut resid_c = [0i32; 16];
    for sub_idx in 0..4usize {
        let sx = (sub_idx & 1) * 8;
        let sy = (sub_idx >> 1) * 8;
        for dy in 0..8 {
            for dx in 0..8 {
                let s = i32::from(src.y[(y0 + sy + dy) * w + (x0 + sx + dx)]);
                resid_y[dy * 8 + dx] = s - i32::from(py[(sy + dy) * 16 + (sx + dx)]);
            }
        }
        let (lvls, rrec, nz) = transform_quant_reconstruct(&resid_y, 3, qp_y, 0, false, bit_depth);
        out.cbf_luma[sub_idx] = nz;
        out.luma_levels[sub_idx].copy_from_slice(&lvls);
        if nz {
            out.any_nz = true;
        }
        for dy in 0..8 {
            for dx in 0..8 {
                let r = (i32::from(py[(sy + dy) * 16 + (sx + dx)]) + i32::from(rrec[dy * 8 + dx]))
                    .clamp(0, max_val) as u16;
                let s = i32::from(src.y[(y0 + sy + dy) * w + (x0 + sx + dx)]);
                let d = i64::from(s - i32::from(r));
                out.sse += (d * d) as u64;
                out.rec_y[(sy + dy) * 16 + (sx + dx)] = r;
            }
        }

        let csx = (sub_idx & 1) * 4;
        let csy = (sub_idx >> 1) * 4;
        for dy in 0..4 {
            for dx in 0..4 {
                let s = i32::from(src.u[(y0 / 2 + csy + dy) * cw + (x0 / 2 + csx + dx)]);
                resid_c[dy * 4 + dx] = s - i32::from(pu[(csy + dy) * 8 + (csx + dx)]);
            }
        }
        let (lvls_u, rrec_u, nz_u) =
            transform_quant_reconstruct(&resid_c, 2, qp_y, 1, false, bit_depth);
        out.cbf_cb[sub_idx] = nz_u;
        out.cb_levels[sub_idx].copy_from_slice(&lvls_u);
        if nz_u {
            out.any_nz = true;
        }
        for dy in 0..4 {
            for dx in 0..4 {
                let r = (i32::from(pu[(csy + dy) * 8 + (csx + dx)]) + i32::from(rrec_u[dy * 4 + dx]))
                    .clamp(0, max_val) as u16;
                let s = i32::from(src.u[(y0 / 2 + csy + dy) * cw + (x0 / 2 + csx + dx)]);
                let d = i64::from(s - i32::from(r));
                out.sse += (d * d) as u64;
                out.rec_u[(csy + dy) * 8 + (csx + dx)] = r;
            }
        }

        for dy in 0..4 {
            for dx in 0..4 {
                let s = i32::from(src.v[(y0 / 2 + csy + dy) * cw + (x0 / 2 + csx + dx)]);
                resid_c[dy * 4 + dx] = s - i32::from(pv[(csy + dy) * 8 + (csx + dx)]);
            }
        }
        let (lvls_v, rrec_v, nz_v) =
            transform_quant_reconstruct(&resid_c, 2, qp_y, 2, false, bit_depth);
        out.cbf_cr[sub_idx] = nz_v;
        out.cr_levels[sub_idx].copy_from_slice(&lvls_v);
        if nz_v {
            out.any_nz = true;
        }
        for dy in 0..4 {
            for dx in 0..4 {
                let r = (i32::from(pv[(csy + dy) * 8 + (csx + dx)]) + i32::from(rrec_v[dy * 4 + dx]))
                    .clamp(0, max_val) as u16;
                let s = i32::from(src.v[(y0 / 2 + csy + dy) * cw + (x0 / 2 + csx + dx)]);
                let d = i64::from(s - i32::from(r));
                out.sse += (d * d) as u64;
                out.rec_v[(csy + dy) * 8 + (csx + dx)] = r;
            }
        }
    }
    out
}

fn pred_sse(
    src: &ReconPic,
    x0: usize,
    y0: usize,
    py: &[u16; 256],
    pu: &[u16; 64],
    pv: &[u16; 64],
) -> u64 {
    let w = src.coded_w;
    let cw = w / 2;
    let mut sse = 0u64;
    for y in 0..16 {
        let row = (y0 + y) * w + x0;
        for x in 0..16 {
            let d = i64::from(src.y[row + x]) - i64::from(py[y * 16 + x]);
            sse += (d * d) as u64;
        }
    }
    for y in 0..8 {
        let row = (y0 / 2 + y) * cw + (x0 / 2);
        for x in 0..8 {
            let du = i64::from(src.u[row + x]) - i64::from(pu[y * 8 + x]);
            let dv = i64::from(src.v[row + x]) - i64::from(pv[y * 8 + x]);
            sse += (du * du + dv * dv) as u64;
        }
    }
    sse
}

fn write_transform_tree(
    cabac: &mut CabacEncoder,
    tu: &CuTuLevels,
    is_intra: bool,
    intra_mode: u8,
) {
    // trafo_depth = 0, log2_tb = 4 -> implicitly splits into 4x (8x8 luma + 4x4 chroma).
    let root_cb = tu.cbf_cb.iter().any(|&f| f);
    let root_cr = tu.cbf_cr.iter().any(|&f| f);
    cabac.encode_bin(ctx::CBF_CB_CR, u8::from(root_cb));
    cabac.encode_bin(ctx::CBF_CB_CR, u8::from(root_cr));

    let scan_y = select_scan_idx(is_intra, 3, 0, intra_mode);
    let scan_c = select_scan_idx(is_intra, 2, 1, intra_mode);
    for sub_idx in 0..4usize {
        if root_cb {
            cabac.encode_bin(ctx::CBF_CB_CR + 1, u8::from(tu.cbf_cb[sub_idx]));
        }
        if root_cr {
            cabac.encode_bin(ctx::CBF_CB_CR + 1, u8::from(tu.cbf_cr[sub_idx]));
        }
        cabac.encode_bin(ctx::CBF_LUMA, u8::from(tu.cbf_luma[sub_idx]));
        if tu.cbf_luma[sub_idx] {
            encode_residual_block(cabac, &tu.luma_levels[sub_idx], 3, 0, scan_y);
        }
        if tu.cbf_cb[sub_idx] {
            encode_residual_block(cabac, &tu.cb_levels[sub_idx], 2, 1, scan_c);
        }
        if tu.cbf_cr[sub_idx] {
            encode_residual_block(cabac, &tu.cr_levels[sub_idx], 2, 2, scan_c);
        }
    }
}

fn commit_ctu_pixels(
    sctx: &mut SliceCtx,
    x0: usize,
    y0: usize,
    rec_y: &[u16; 256],
    rec_u: &[u16; 64],
    rec_v: &[u16; 64],
) {
    let w = sctx.coded_w;
    let cw = w / 2;
    for y in 0..16 {
        sctx.rec_y[(y0 + y) * w + x0..(y0 + y) * w + x0 + 16]
            .copy_from_slice(&rec_y[y * 16..y * 16 + 16]);
    }
    for y in 0..8 {
        sctx.rec_u[(y0 / 2 + y) * cw + (x0 / 2)..(y0 / 2 + y) * cw + (x0 / 2) + 8]
            .copy_from_slice(&rec_u[y * 8..y * 8 + 8]);
        sctx.rec_v[(y0 / 2 + y) * cw + (x0 / 2)..(y0 / 2 + y) * cw + (x0 / 2) + 8]
            .copy_from_slice(&rec_v[y * 8..y * 8 + 8]);
    }
}

/// Encode one complete slice (IDR I, P, or B) into a single HEVC NAL unit plus
/// exact reconstructed DPB picture and CTU mode counts.
#[allow(clippy::too_many_arguments)]
fn encode_compressed_slice(
    src: &ReconPic,
    bit_depth: u8,
    nal_type: u8,
    slice_type: u8,
    poc: i32,
    qp_y: u8,
    ref0: Option<&ReconPic>,
    ref1: Option<&ReconPic>,
) -> (Vec<u8>, ReconPic, usize, usize, usize) {
    let is_idr = nal_type == 19 || nal_type == 20;
    let qp_i = i32::from(qp_y.min(51));
    let ref_poc_l0 = ref0.map_or(0, |r| r.poc);
    let ref_poc_l1 = ref1.map_or(0, |r| r.poc);

    // 1. Slice header (exact match with syntax.rs::parse_slice_header)
    let mut hdr = HevcBitWriter::new();
    hdr.bit(true); // first_slice_segment_in_pic_flag
    if is_idr {
        hdr.bit(false); // no_output_of_prior_pics_flag
    }
    hdr.ue(0); // slice_pic_parameter_set_id
    hdr.ue(u32::from(slice_type));
    if !is_idr {
        hdr.bits(8, u64::from((poc as u32) & 0xFF)); // slice_pic_order_cnt_lsb (8 bits)
        hdr.bit(false); // short_term_ref_pic_set_sps_flag (inline RPS)
        if slice_type == SLICE_P {
            let delta_s0 = (poc - ref_poc_l0).max(1) as u32;
            hdr.ue(1); // num_negative_pics
            hdr.ue(0); // num_positive_pics
            hdr.ue(delta_s0 - 1);
            hdr.bit(true); // used_by_curr_pic_s0_flag
        } else {
            let delta_s0 = (poc - ref_poc_l0).max(1) as u32;
            let delta_s1 = (ref_poc_l1 - poc).max(1) as u32;
            hdr.ue(1); // num_negative_pics
            hdr.ue(1); // num_positive_pics
            hdr.ue(delta_s0 - 1);
            hdr.bit(true);
            hdr.ue(delta_s1 - 1);
            hdr.bit(true);
        }
    }
    if slice_type == SLICE_P || slice_type == SLICE_B {
        hdr.bit(false); // num_ref_idx_active_override_flag
        if slice_type == SLICE_B {
            hdr.bit(false); // mvd_l1_zero_flag
        }
        hdr.ue(4); // five_minus_max_num_merge_cand = 4 -> max_num_merge_cand = 1
    }
    hdr.se(qp_i - 26); // slice_qp_delta
    hdr.byte_align_one();

    // 2. CABAC coding of every 16x16 CTU
    let init_type = match slice_type {
        SLICE_I => 0usize,
        SLICE_P => 1usize,
        _ => 2usize,
    };
    let mut cabac = CabacEncoder::new(init_type, qp_i);
    let mut sctx = SliceCtx::new(
        src.coded_w,
        src.coded_h,
        bit_depth,
        poc,
        slice_type,
        ref_poc_l0,
        ref_poc_l1,
    );

    let total_ctus = sctx.ctu_cols * sctx.ctu_rows;
    let bd_scale = if bit_depth == 10 { 16.0f64 } else { 1.0f64 };
    let lambda = (0.85 * 2.0f64.powf((f64::from(qp_i) - 12.0) / 3.0) * bd_scale).max(1.0);
    let mut intra_ctus = 0usize;
    let mut inter_ctus = 0usize;
    let mut skip_ctus = 0usize;

    for idx in 0..total_ctus {
        let cx = idx % sctx.ctu_cols;
        let cy = idx / sctx.ctu_cols;
        let x0 = cx * 16;
        let y0 = cy * 16;

        if slice_type == SLICE_I {
            let mut best_mode = 0u8;
            let mut best_tu = evaluate_intra_ctu(&sctx, src, x0, y0, 0, qp_i);
            let mut best_cost = best_tu.sse as f64;
            for &m in &[1u8, 10, 26] {
                let cand = evaluate_intra_ctu(&sctx, src, x0, y0, m, qp_i);
                let cost = cand.sse as f64;
                if cost < best_cost {
                    best_cost = cost;
                    best_mode = m;
                    best_tu = cand;
                }
            }
            // Write Intra CU syntax
            cabac.encode_bin(ctx::PART_MODE, 1); // Part2Nx2N
            let mpm = sctx.derive_intra_mpm(cx, cy);
            if let Some(mpm_idx) = mpm.iter().position(|&m| m == best_mode) {
                cabac.encode_bin(ctx::PREV_INTRA_LUMA_PRED_FLAG, 1);
                cabac.encode_tu_bypass(mpm_idx, 2);
            } else {
                cabac.encode_bin(ctx::PREV_INTRA_LUMA_PRED_FLAG, 0);
                let mut sorted = mpm;
                sorted.sort_unstable();
                let mut rem = best_mode;
                for m in sorted.into_iter().rev() {
                    if rem > m {
                        rem -= 1;
                    }
                }
                cabac.encode_bypass_bits(u32::from(rem), 5);
            }
            cabac.encode_bin(ctx::INTRA_CHROMA_PRED_MODE, 0); // Derived mode
            write_transform_tree(&mut cabac, &best_tu, true, best_mode);

            commit_ctu_pixels(&mut sctx, x0, y0, &best_tu.rec_y, &best_tu.rec_u, &best_tu.rec_v);
            sctx.is_intra_ctu[idx] = true;
            sctx.is_skip_ctu[idx] = false;
            sctx.intra_mode_ctu[idx] = best_mode;
            sctx.decoded_ctu[idx] = true;
            intra_ctus += 1;
        } else {
            let r0 = ref0.expect("P/B slice requires ref0");
            // Candidate 1: CU Skip (merge cand 0, zero residual)
            let skip_mv = sctx.derive_merge_cand0(x0, y0);
            let (skip_y, skip_u, skip_v) = predict_inter_ctu(skip_mv, r0, ref1, x0, y0, bit_depth);
            let skip_sse = pred_sse(src, x0, y0, &skip_y, &skip_u, &skip_v);
            let skip_cost = skip_sse as f64 + lambda * 2.0;

            // Candidate 2: Inter 2Nx2N (AMVP motion search)
            let amvp0 = sctx.derive_amvp(x0, y0, 0);
            let (mv_l0, sad0) = search_motion_int(
                &src.y,
                &r0.y,
                sctx.coded_w,
                sctx.coded_h,
                x0,
                y0,
                amvp0[0],
            );
            let mut best_inter_mv = CuMv {
                pred_l0: true,
                pred_l1: false,
                poc_l0: ref_poc_l0,
                poc_l1: 0,
                mv_l0,
                mv_l1: [0, 0],
            };
            let mut best_idc = 0u8; // 0=L0, 1=L1, 2=BI
            let mut best_pred = predict_inter_ctu(best_inter_mv, r0, ref1, x0, y0, bit_depth);
            let mut best_pred_sse = pred_sse(src, x0, y0, &best_pred.0, &best_pred.1, &best_pred.2);

            if slice_type == SLICE_B {
                if let Some(r1) = ref1 {
                    let amvp1 = sctx.derive_amvp(x0, y0, 1);
                    let (mv_l1, sad1) = search_motion_int(
                        &src.y,
                        &r1.y,
                        sctx.coded_w,
                        sctx.coded_h,
                        x0,
                        y0,
                        amvp1[0],
                    );
                    if sad1 < sad0 {
                        let cand_l1 = CuMv {
                            pred_l0: false,
                            pred_l1: true,
                            poc_l0: 0,
                            poc_l1: ref_poc_l1,
                            mv_l0: [0, 0],
                            mv_l1,
                        };
                        let p = predict_inter_ctu(cand_l1, r0, ref1, x0, y0, bit_depth);
                        let s = pred_sse(src, x0, y0, &p.0, &p.1, &p.2);
                        if s < best_pred_sse {
                            best_pred_sse = s;
                            best_inter_mv = cand_l1;
                            best_idc = 1;
                            best_pred = p;
                        }
                    }
                    let cand_bi = CuMv {
                        pred_l0: true,
                        pred_l1: true,
                        poc_l0: ref_poc_l0,
                        poc_l1: ref_poc_l1,
                        mv_l0,
                        mv_l1,
                    };
                    let p_bi = predict_inter_ctu(cand_bi, r0, ref1, x0, y0, bit_depth);
                    let s_bi = pred_sse(src, x0, y0, &p_bi.0, &p_bi.1, &p_bi.2);
                    if s_bi < best_pred_sse {
                        best_inter_mv = cand_bi;
                        best_idc = 2;
                        best_pred = p_bi;
                    }
                }
            }

            let inter_tu = evaluate_inter_ctu(
                src,
                x0,
                y0,
                &best_pred.0,
                &best_pred.1,
                &best_pred.2,
                qp_i,
                bit_depth,
            );
            let nz_coeffs: usize = inter_tu
                .luma_levels
                .iter()
                .flat_map(|b| b.iter())
                .chain(inter_tu.cb_levels.iter().flat_map(|b| b.iter()))
                .chain(inter_tu.cr_levels.iter().flat_map(|b| b.iter()))
                .filter(|&&c| c != 0)
                .count();
            let inter_bits = 12.0 + (nz_coeffs as f64) * 5.0;
            let inter_cost = inter_tu.sse as f64 + lambda * inter_bits;

            // Candidate 3: Intra fallback when inter error is large (scene cuts / transitions)
            let mut choose_intra: Option<(u8, CuTuLevels)> = None;
            let best_non_intra = skip_cost.min(inter_cost);
            if best_non_intra > lambda * 40.0 {
                let mut best_m = 0u8;
                let mut best_itu = evaluate_intra_ctu(&sctx, src, x0, y0, 0, qp_i);
                for &m in &[1u8, 10, 26] {
                    let cand = evaluate_intra_ctu(&sctx, src, x0, y0, m, qp_i);
                    if cand.sse < best_itu.sse {
                        best_m = m;
                        best_itu = cand;
                    }
                }
                let intra_nz: usize = best_itu
                    .luma_levels
                    .iter()
                    .flat_map(|b| b.iter())
                    .chain(best_itu.cb_levels.iter().flat_map(|b| b.iter()))
                    .chain(best_itu.cr_levels.iter().flat_map(|b| b.iter()))
                    .filter(|&&c| c != 0)
                    .count();
                let intra_cost = best_itu.sse as f64 + lambda * (18.0 + intra_nz as f64 * 5.0);
                if intra_cost < best_non_intra {
                    choose_intra = Some((best_m, best_itu));
                }
            }

            let mut skip_inc = 0usize;
            if cx > 0 && sctx.is_skip_ctu[idx - 1] {
                skip_inc += 1;
            }
            if cy > 0 && sctx.is_skip_ctu[idx - sctx.ctu_cols] {
                skip_inc += 1;
            }

            if let Some((best_mode, best_itu)) = choose_intra {
                cabac.encode_bin(ctx::CU_SKIP_FLAG + skip_inc, 0);
                cabac.encode_bin(ctx::PRED_MODE_FLAG, 1); // Intra
                cabac.encode_bin(ctx::PART_MODE, 1); // Part2Nx2N
                let mpm = sctx.derive_intra_mpm(cx, cy);
                if let Some(mpm_idx) = mpm.iter().position(|&m| m == best_mode) {
                    cabac.encode_bin(ctx::PREV_INTRA_LUMA_PRED_FLAG, 1);
                    cabac.encode_tu_bypass(mpm_idx, 2);
                } else {
                    cabac.encode_bin(ctx::PREV_INTRA_LUMA_PRED_FLAG, 0);
                    let mut sorted = mpm;
                    sorted.sort_unstable();
                    let mut rem = best_mode;
                    for m in sorted.into_iter().rev() {
                        if rem > m {
                            rem -= 1;
                        }
                    }
                    cabac.encode_bypass_bits(u32::from(rem), 5);
                }
                cabac.encode_bin(ctx::INTRA_CHROMA_PRED_MODE, 0);
                write_transform_tree(&mut cabac, &best_itu, true, best_mode);

                commit_ctu_pixels(&mut sctx, x0, y0, &best_itu.rec_y, &best_itu.rec_u, &best_itu.rec_v);
                sctx.is_intra_ctu[idx] = true;
                sctx.is_skip_ctu[idx] = false;
                sctx.intra_mode_ctu[idx] = best_mode;
                sctx.decoded_ctu[idx] = true;
                intra_ctus += 1;
            } else if skip_cost <= inter_cost {
                cabac.encode_bin(ctx::CU_SKIP_FLAG + skip_inc, 1);
                // max_num_merge_cand == 1 -> merge_idx is omitted!
                commit_ctu_pixels(&mut sctx, x0, y0, &skip_y, &skip_u, &skip_v);
                sctx.is_intra_ctu[idx] = false;
                sctx.is_skip_ctu[idx] = true;
                sctx.mv_ctu[idx] = skip_mv;
                sctx.decoded_ctu[idx] = true;
                skip_ctus += 1;
            } else {
                cabac.encode_bin(ctx::CU_SKIP_FLAG + skip_inc, 0);
                cabac.encode_bin(ctx::PRED_MODE_FLAG, 0); // Inter
                cabac.encode_bin(ctx::PART_MODE, 1); // Part2Nx2N
                cabac.encode_bin(ctx::MERGE_FLAG, 0); // AMVP

                if slice_type == SLICE_B {
                    if best_idc == 2 {
                        cabac.encode_bin(ctx::INTER_PRED_IDC, 1);
                    } else {
                        cabac.encode_bin(ctx::INTER_PRED_IDC, 0);
                        cabac.encode_bin(ctx::INTER_PRED_IDC + 4, best_idc);
                    }
                }
                if best_idc != 1 {
                    let amvp0 = sctx.derive_amvp(x0, y0, 0);
                    let mvd0 = [
                        best_inter_mv.mv_l0[0].wrapping_sub(amvp0[0][0]),
                        best_inter_mv.mv_l0[1].wrapping_sub(amvp0[0][1]),
                    ];
                    cabac.encode_mvd(mvd0[0], mvd0[1]);
                    cabac.encode_bin(ctx::MVP_LX_FLAG, 0);
                }
                if best_idc != 0 {
                    let amvp1 = sctx.derive_amvp(x0, y0, 1);
                    let mvd1 = [
                        best_inter_mv.mv_l1[0].wrapping_sub(amvp1[0][0]),
                        best_inter_mv.mv_l1[1].wrapping_sub(amvp1[0][1]),
                    ];
                    cabac.encode_mvd(mvd1[0], mvd1[1]);
                    cabac.encode_bin(ctx::MVP_LX_FLAG, 0);
                }

                cabac.encode_bin(ctx::RQT_ROOT_CBF, u8::from(inter_tu.any_nz));
                if inter_tu.any_nz {
                    write_transform_tree(&mut cabac, &inter_tu, false, 1);
                }

                commit_ctu_pixels(&mut sctx, x0, y0, &inter_tu.rec_y, &inter_tu.rec_u, &inter_tu.rec_v);
                sctx.is_intra_ctu[idx] = false;
                sctx.is_skip_ctu[idx] = false;
                sctx.mv_ctu[idx] = best_inter_mv;
                sctx.decoded_ctu[idx] = true;
                inter_ctus += 1;
            }
        }

        let is_last = idx + 1 == total_ctus;
        cabac.encode_terminate(u8::from(is_last));
    }

    let mut rbsp = hdr.bytes;
    rbsp.extend_from_slice(&cabac.finish());
    let nal = wrap_nal(nal_type, &rbsp);
    let recon = ReconPic {
        poc,
        coded_w: sctx.coded_w,
        coded_h: sctx.coded_h,
        y: sctx.rec_y,
        u: sctx.rec_u,
        v: sctx.rec_v,
    };
    (nal, recon, intra_ctus, inter_ctus, skip_ctus)
}

/// Lossless PCM IDR slice encoder (8-bit Main or 10-bit Main 10).
fn encode_pcm_idr_nal(src: &ReconPic, bit_depth: u8) -> Vec<u8> {
    let mut b = HevcBitWriter::new();
    b.bit(true); // first_slice_segment_in_pic_flag
    b.bit(false); // no_output_of_prior_pics_flag
    b.ue(0); // slice_pic_parameter_set_id
    b.ue(2); // slice_type = I
    b.se(0); // slice_qp_delta
    b.byte_align_one();

    let w = src.coded_w;
    let cw = w / 2;
    let ctu_cols = w / 16;
    let ctu_rows = src.coded_h / 16;
    let total_ctus = ctu_cols * ctu_rows;
    for idx in 0..total_ctus {
        let cy = idx / ctu_cols;
        let cx = idx % ctu_cols;
        let prefix = if idx == 0 { [0xFE, 0x80] } else { [0xFD, 0x80] };
        b.bytes.extend_from_slice(&prefix);
        b.bit_pos += 16;
        if bit_depth == 10 {
            for dy in 0..16 {
                let py = cy * 16 + dy;
                for dx in 0..16 {
                    let px = cx * 16 + dx;
                    b.bits(10, u64::from(src.y[py * w + px] & 0x3FF));
                }
            }
            for dy in 0..8 {
                let py = cy * 8 + dy;
                for dx in 0..8 {
                    let px = cx * 8 + dx;
                    b.bits(10, u64::from(src.u[py * cw + px] & 0x3FF));
                }
            }
            for dy in 0..8 {
                let py = cy * 8 + dy;
                for dx in 0..8 {
                    let px = cx * 8 + dx;
                    b.bits(10, u64::from(src.v[py * cw + px] & 0x3FF));
                }
            }
        } else {
            for dy in 0..16 {
                let py = cy * 16 + dy;
                for dx in 0..16 {
                    let px = cx * 16 + dx;
                    b.bytes.push((src.y[py * w + px] & 0xFF) as u8);
                    b.bit_pos += 8;
                }
            }
            for dy in 0..8 {
                let py = cy * 8 + dy;
                for dx in 0..8 {
                    let px = cx * 8 + dx;
                    b.bytes.push((src.u[py * cw + px] & 0xFF) as u8);
                    b.bit_pos += 8;
                }
            }
            for dy in 0..8 {
                let py = cy * 8 + dy;
                for dx in 0..8 {
                    let px = cx * 8 + dx;
                    b.bytes.push((src.v[py * cw + px] & 0xFF) as u8);
                    b.bit_pos += 8;
                }
            }
        }
    }
    b.bytes.extend_from_slice(&[0xFE, 0x80]);
    b.bit_pos += 16;
    wrap_nal(19, &b.bytes)
}

// ---------------------------------------------------------------------------
// GOP Scheduling, Complexity Analysis, 1-Pass & 2-Pass Rate Control
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct GopJob {
    display_idx: usize,
    poc: i32,
    nal_type: u8,
    slice_type: u8,
    ref0_display_idx: Option<usize>,
    ref1_display_idx: Option<usize>,
}

fn plan_gop_decode_order(frame_count: usize, kf_interval: u32, b_frames: u8) -> Vec<GopJob> {
    let kf = (kf_interval.max(1)) as usize;
    let b_max = if kf <= 1 { 0 } else { usize::from(b_frames.min(3)) };
    let mut jobs = Vec::with_capacity(frame_count);

    let mut gop_start = 0usize;
    while gop_start < frame_count {
        let gop_end = (gop_start + kf).min(frame_count);
        // Frame 0 of GOP is IDR
        jobs.push(GopJob {
            display_idx: gop_start,
            poc: 0,
            nal_type: 19, // IDR_W_RADL
            slice_type: SLICE_I,
            ref0_display_idx: None,
            ref1_display_idx: None,
        });
        let mut prev_anchor = gop_start;
        while prev_anchor + 1 < gop_end {
            let next_anchor = (prev_anchor + 1 + b_max).min(gop_end - 1);
            // Emit P anchor first
            jobs.push(GopJob {
                display_idx: next_anchor,
                poc: (next_anchor - gop_start) as i32,
                nal_type: 1, // TRAIL_R
                slice_type: SLICE_P,
                ref0_display_idx: Some(prev_anchor),
                ref1_display_idx: None,
            });
            // Then emit any intervening B frames referencing prev_anchor (L0) & next_anchor (L1)
            for b_idx in (prev_anchor + 1)..next_anchor {
                jobs.push(GopJob {
                    display_idx: b_idx,
                    poc: (b_idx - gop_start) as i32,
                    nal_type: 0, // TRAIL_N (non-ref, preserves prev_poc_lsb)
                    slice_type: SLICE_B,
                    ref0_display_idx: Some(prev_anchor),
                    ref1_display_idx: Some(next_anchor),
                });
            }
            prev_anchor = next_anchor;
        }
        gop_start = gop_end;
    }
    jobs
}

fn frame_spatial_complexity(pic: &ReconPic, bit_depth: u8) -> f64 {
    let shift = f64::from(1u32 << (bit_depth.saturating_sub(8)));
    let w = pic.coded_w;
    let h = pic.coded_h;
    if w < 2 || h < 2 {
        return 8.0;
    }
    let mut acc = 0.0f64;
    let mut cnt = 0usize;
    for y in (0..h - 1).step_by(2) {
        for x in (0..w - 1).step_by(2) {
            let c = f64::from(pic.y[y * w + x]);
            let r = f64::from(pic.y[y * w + x + 1]);
            let d = f64::from(pic.y[(y + 1) * w + x]);
            acc += ((c - r).abs() + (c - d).abs()) * 0.5 / shift;
            cnt += 1;
        }
    }
    if cnt == 0 { 8.0 } else { acc / cnt as f64 }
}

fn frame_temporal_mad(cur: &ReconPic, prev: Option<&ReconPic>, bit_depth: u8) -> f64 {
    let Some(p) = prev else {
        return 0.0;
    };
    let shift = f64::from(1u32 << (bit_depth.saturating_sub(8)));
    let mut acc = 0.0f64;
    let step = 4usize;
    let mut cnt = 0usize;
    let mut i = 0usize;
    while i < cur.y.len().min(p.y.len()) {
        acc += (f64::from(cur.y[i]) - f64::from(p.y[i])).abs() / shift;
        cnt += 1;
        i += step;
    }
    if cnt == 0 { 0.0 } else { acc / cnt as f64 }
}

fn encode_sequence_internal(
    cfg: &HevcEncoderConfig,
    padded: &[ReconPic],
    planned_qps: Option<&[u8]>,
    check: &dyn Fn() -> R<()>,
) -> R<(Vec<u8>, Vec<HevcEncodedFrame>, HevcEncodeReport)> {
    if padded.is_empty() {
        return Err("HEVC encoder requires at least one frame".into());
    }
    if !matches!(cfg.bit_depth, 8 | 10) {
        return Err(format!("HEVC encoder supports 8-bit or 10-bit, got {}", cfg.bit_depth));
    }
    let coded_w = padded[0].coded_w;
    let coded_h = padded[0].coded_h;
    let profile_idc: u8 = if cfg.bit_depth == 10 { 2 } else { 1 };
    let compat_flags: u32 = if cfg.bit_depth == 10 {
        0x2000_0000
    } else {
        0x6000_0000
    };
    let level_idc: u8 = if coded_w * coded_h > 2_228_224 { 153 } else { 120 };
    let eff_b = cfg.effective_b_frames();
    let reorder_pics: u32 = if eff_b > 0 { 1 } else { 0 };
    let vps = build_vps(profile_idc, compat_flags, level_idc, reorder_pics);
    let sps = build_sps(
        coded_w,
        coded_h,
        cfg.width,
        cfg.height,
        (cfg.fps_num, cfg.fps_den),
        cfg.bit_depth,
        profile_idc,
        compat_flags,
        level_idc,
        reorder_pics,
        cfg.lossless,
        cfg.color_nclx(),
    );
    let pps = build_pps();
    let hvcc = build_hvcc_record(cfg, vps, sps, pps, profile_idc, compat_flags, level_idc);

    // Lossless PCM all-IDR path
    if cfg.lossless {
        let mut out = Vec::with_capacity(padded.len());
        let mut total_bits = 0u64;
        let mut peak_kbps = 0u32;
        let fps = cfg.rounded_fps();
        for (idx, pic) in padded.iter().enumerate() {
            check()?;
            let nal = encode_pcm_idr_nal(pic, cfg.bit_depth);
            let sample = wrap_hvcc_sample(&[nal]);
            let bits = (sample.len() as u64) * 8;
            total_bits = total_bits.saturating_add(bits);
            peak_kbps = peak_kbps.max((bits.saturating_mul(u64::from(fps)) / 1000) as u32);
            out.push(HevcEncodedFrame {
                hvcc_sample: sample,
                keyframe: true,
                slice_type: SLICE_I,
                qp_used: 0,
                poc: 0,
                composition_offset_frames: 0,
                intra_ctus: (coded_w / 16) * (coded_h / 16),
                inter_ctus: 0,
                skip_ctus: 0,
            });
            let _ = idx;
        }
        let avg_kbps = ((total_bits.saturating_mul(u64::from(fps)))
            / (padded.len() as u64 * 1000).max(1)) as u32;
        return Ok((
            hvcc,
            out,
            HevcEncodeReport {
                pass1_analyzed_frames: 0,
                i_frames: padded.len(),
                p_frames: 0,
                b_frames: 0,
                avg_bitrate_kbps: avg_kbps,
                peak_bitrate_kbps: peak_kbps,
            },
        ));
    }

    let fps = cfg.rounded_fps();
    let mut rc = RateController::with_mode(
        cfg.bitrate_kbps.max(1),
        cfg.max_bitrate_kbps,
        fps,
        cfg.rate_control,
        cfg.qp_min,
        cfg.qp_max,
    );

    let jobs = plan_gop_decode_order(padded.len(), cfg.keyframe_interval, eff_b);
    let mut recon_by_display: Vec<Option<ReconPic>> = vec![None; padded.len()];
    let mut encoded = Vec::with_capacity(jobs.len());
    let mut i_frames = 0usize;
    let mut p_frames = 0usize;
    let mut b_frames = 0usize;

    for (decode_idx, job) in jobs.iter().enumerate() {
        check()?;
        let src = &padded[job.display_idx];
        let prev_orig = job.display_idx.checked_sub(1).map(|i| &padded[i]);
        let spatial = frame_spatial_complexity(src, cfg.bit_depth);
        let temporal = frame_temporal_mad(src, prev_orig, cfg.bit_depth);

        if let Some(plan) = planned_qps {
            rc.set_planned_qp(plan.get(job.display_idx).copied());
        } else {
            rc.set_planned_qp(None);
        }

        let is_idr = job.slice_type == SLICE_I;
        let mut qp = rc.select_qp_with_complexity(is_idr, spatial, temporal);
        if job.slice_type == SLICE_B && planned_qps.is_none() {
            qp = (i32::from(qp) + 2).clamp(i32::from(cfg.qp_min), i32::from(cfg.qp_max)) as u8;
        }

        let ref0 = job
            .ref0_display_idx
            .and_then(|i| recon_by_display[i].as_ref());
        let ref1 = job
            .ref1_display_idx
            .and_then(|i| recon_by_display[i].as_ref());

        let (mut nal, mut recon, mut intra_c, mut inter_c, mut skip_c) = encode_compressed_slice(
            src,
            cfg.bit_depth,
            job.nal_type,
            job.slice_type,
            job.poc,
            qp,
            ref0,
            ref1,
        );

        // Closed-loop max-bitrate / CBR re-encode guard: if a frame blows past the
        // per-frame max ceiling while QP headroom remains, step QP up and re-encode.
        if let Some(max_kbps) = rc.max_bitrate_kbps.filter(|&m| m > 0) {
            let max_frame_bytes = ((u64::from(max_kbps) * 1000) / (u64::from(fps) * 8))
                .saturating_mul(if cfg.rate_control == RateControlMode::Cbr { 115 } else { 150 })
                / 100;
            let mut retries = 0u8;
            while (nal.len() + 4) as u64 > max_frame_bytes.max(64) && qp < cfg.qp_max && retries < 4
            {
                let step = if (nal.len() + 4) as u64 > max_frame_bytes.saturating_mul(2) {
                    6
                } else {
                    3
                };
                qp = (qp.saturating_add(step)).min(cfg.qp_max);
                let res = encode_compressed_slice(
                    src,
                    cfg.bit_depth,
                    job.nal_type,
                    job.slice_type,
                    job.poc,
                    qp,
                    ref0,
                    ref1,
                );
                nal = res.0;
                recon = res.1;
                intra_c = res.2;
                inter_c = res.3;
                skip_c = res.4;
                retries += 1;
            }
        }

        // Standard ITU-T H.265 CBR Filler Data (FD_NUT = 38) when CBR underflows target frame size.
        let mut sample_nals = vec![nal];
        if cfg.rate_control == RateControlMode::Cbr && cfg.bitrate_kbps > 0 {
            let target_bytes =
                ((u64::from(cfg.bitrate_kbps) * 1000) / (u64::from(fps) * 8)) as usize;
            let cur_bytes = 4 + sample_nals[0].len();
            if cur_bytes + 8 < target_bytes {
                let pad_payload = (target_bytes - cur_bytes).saturating_sub(7);
                if pad_payload > 0 {
                    sample_nals.push(build_filler_nal(pad_payload));
                }
            }
        }

        let sample = wrap_hvcc_sample(&sample_nals);
        rc.update_after_frame((sample.len() as u64) * 8);

        if job.slice_type != SLICE_B {
            recon_by_display[job.display_idx] = Some(recon);
        }
        match job.slice_type {
            SLICE_I => i_frames += 1,
            SLICE_P => p_frames += 1,
            _ => b_frames += 1,
        }

        let ctts_frames = if eff_b > 0 {
            job.display_idx as i32 - decode_idx as i32
        } else {
            0
        };
        encoded.push(HevcEncodedFrame {
            hvcc_sample: sample,
            keyframe: is_idr,
            slice_type: job.slice_type,
            qp_used: qp,
            poc: job.poc,
            composition_offset_frames: ctts_frames,
            intra_ctus: intra_c,
            inter_ctus: inter_c,
            skip_ctus: skip_c,
        });
    }

    Ok((
        hvcc,
        encoded,
        HevcEncodeReport {
            pass1_analyzed_frames: 0,
            i_frames,
            p_frames,
            b_frames,
            avg_bitrate_kbps: rc.average_bitrate_kbps(),
            peak_bitrate_kbps: rc.peak_bitrate_kbps(),
        },
    ))
}

/// Encode a sequence of planar 8-bit or 10-bit YUV 4:2:0 frames in 1-pass HEVC.
pub fn encode_hevc_1pass(
    config: HevcEncoderConfig,
    frames: &[HevcFramePlanes],
    check: &dyn Fn() -> R<()>,
) -> R<(Vec<u8>, Vec<HevcEncodedFrame>, HevcEncodeReport)> {
    if frames.is_empty() {
        return Err("HEVC 1-pass encoder requires at least one frame".into());
    }
    let coded_w = config.width.div_ceil(16) * 16;
    let coded_h = config.height.div_ceil(16) * 16;
    let mut padded = Vec::with_capacity(frames.len());
    for f in frames {
        check()?;
        padded.push(pad_frame_to_coded(f, config.width, config.height, coded_w, coded_h));
    }
    encode_sequence_internal(&config, &padded, None, check)
}

/// Run a genuine 2-pass VBR/CBR HEVC encode:
/// - **Pass 1** encodes every frame to measure real spatial/temporal complexity and bit cost.
/// - **Global allocation** distributes the target bit budget proportionally to `bits^0.60`,
///   enforces the 1-second sliding `max_bitrate_kbps` ceiling, and maps each frame's budget to
///   its Pass-2 target QP via the HEVC R-D curve.
/// - **Pass 2** encodes the final configured I/P/B sequence using the planned per-frame QPs
///   plus closed-loop VBV max-bitrate enforcement.
pub fn encode_hevc_2pass(
    config: HevcEncoderConfig,
    frames: &[HevcFramePlanes],
    check: &dyn Fn() -> R<()>,
) -> R<(Vec<u8>, Vec<HevcEncodedFrame>, HevcEncodeReport)> {
    if frames.is_empty() {
        return Err("HEVC 2-pass encoder requires at least one frame".into());
    }
    if config.lossless {
        return Err("Two-pass encoding is not applicable to lossless PCM mode".into());
    }
    let coded_w = config.width.div_ceil(16) * 16;
    let coded_h = config.height.div_ceil(16) * 16;
    let mut padded = Vec::with_capacity(frames.len());
    for f in frames {
        check()?;
        padded.push(pad_frame_to_coded(f, config.width, config.height, coded_w, coded_h));
    }

    let fps = config.rounded_fps();
    let target_kbps = config.bitrate_kbps.max(1);
    let max_kbps = match config.rate_control {
        RateControlMode::Cbr => target_kbps,
        _ => config
            .max_bitrate_kbps
            .unwrap_or_else(|| target_kbps.saturating_add(target_kbps / 2))
            .max(target_kbps),
    };
    let qp_min = config.qp_min.min(51);
    let qp_max = config.qp_max.clamp(qp_min, 51);

    // ---- Pass 1: complexity & rate-cost measurement (IPPP, no B-reordering) ----
    let mut p1_cfg = config.clone();
    p1_cfg.b_frames = 0;
    p1_cfg.max_bitrate_kbps = Some(max_kbps);
    let (_, p1_frames, _) = encode_sequence_internal(&p1_cfg, &padded, None, check)?;

    let total_target_bits =
        (f64::from(target_kbps) * 1000.0 * padded.len() as f64) / f64::from(fps);
    let max_window_bits = f64::from(max_kbps) * 1000.0;
    let weights: Vec<f64> = p1_frames
        .iter()
        .map(|f| {
            let bits = ((f.hvcc_sample.len() as u64) * 8).max(128) as f64;
            let base = bits.powf(0.60);
            if f.keyframe { base * 1.35 } else { base }
        })
        .collect();
    let weight_sum: f64 = weights.iter().sum::<f64>().max(1.0);
    let mut alloc: Vec<f64> = weights
        .iter()
        .map(|w| total_target_bits * (w / weight_sum))
        .collect();

    let win = (fps as usize).clamp(1, padded.len());
    let per_frame_cap = (f64::from(max_kbps) * 1000.0 / f64::from(fps)) * 1.5;
    for _ in 0..4 {
        let mut excess = 0.0;
        for a in &mut alloc {
            if *a > per_frame_cap {
                excess += *a - per_frame_cap;
                *a = per_frame_cap;
            }
        }
        if win < padded.len() {
            for start in 0..=padded.len() - win {
                let win_sum: f64 = alloc[start..start + win].iter().sum();
                if win_sum > max_window_bits {
                    let scale = max_window_bits / win_sum;
                    for slot in &mut alloc[start..start + win] {
                        let next = *slot * scale;
                        excess += *slot - next;
                        *slot = next;
                    }
                }
            }
        }
        if excess <= 1.0 {
            break;
        }
        let slack_indices: Vec<usize> = alloc
            .iter()
            .enumerate()
            .filter_map(|(i, &a)| (a < per_frame_cap * 0.95).then_some(i))
            .collect();
        if slack_indices.is_empty() {
            break;
        }
        let slack_w: f64 = slack_indices.iter().map(|&i| weights[i]).sum::<f64>().max(1.0);
        for i in slack_indices {
            alloc[i] = (alloc[i] + excess * (weights[i] / slack_w)).min(per_frame_cap);
        }
    }

    let planned_qps: Vec<u8> = p1_frames
        .iter()
        .zip(alloc.iter())
        .map(|(f, &target_bits)| {
            let p1_bits = ((f.hvcc_sample.len() as u64) * 8).max(64) as f64;
            let ratio = p1_bits / target_bits.max(64.0);
            let qp = f64::from(f.qp_used) + 6.0 * ratio.log2();
            qp.round().clamp(f64::from(qp_min), f64::from(qp_max)) as u8
        })
        .collect();

    // ---- Pass 2: final configured I/P/B encode with planned QPs ----
    let mut p2_cfg = config;
    p2_cfg.max_bitrate_kbps = Some(max_kbps);
    let (hvcc, encoded, mut report) =
        encode_sequence_internal(&p2_cfg, &padded, Some(&planned_qps), check)?;
    report.pass1_analyzed_frames = p1_frames.len();
    Ok((hvcc, encoded, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hevc_root::hevc::dec::decode_hvcc_samples_yuv420p;

    fn synthetic_moving_frames(w: usize, h: usize, n: usize, bit_depth: u8) -> Vec<HevcFramePlanes> {
        let scale: u16 = if bit_depth == 10 { 4 } else { 1 };
        let cw = w / 2;
        let ch = h / 2;
        (0..n)
            .map(|f| {
                let mut y = vec![0u16; w * h];
                let mut u = vec![0u16; cw * ch];
                let mut v = vec![0u16; cw * ch];
                let shift_x = f * 3;
                let shift_y = f * 2;
                for row in 0..h {
                    for col in 0..w {
                        let gx = (col + shift_x) % w;
                        let gy = (row + shift_y) % h;
                        let grad = ((gx * 3 + gy * 2) % 180 + 30) as u16;
                        let box_hit = gx >= 12 && gx < 36 && gy >= 10 && gy < 34;
                        let luma8 = if box_hit { 220u16 } else { grad };
                        y[row * w + col] = (luma8 * scale).min((1 << bit_depth) - 1);
                    }
                }
                for row in 0..ch {
                    for col in 0..cw {
                        u[row * cw + col] = ((90 + ((col + f * 4) % 80)) as u16 * scale)
                            .min((1 << bit_depth) - 1);
                        v[row * cw + col] = ((150 + ((row + f * 3) % 60)) as u16 * scale)
                            .min((1 << bit_depth) - 1);
                    }
                }
                HevcFramePlanes { y, u, v }
            })
            .collect()
    }

    fn psnr_u8(orig: &[u16], dec: &[u8]) -> f64 {
        let mut mse = 0.0f64;
        for (&a, &b) in orig.iter().zip(dec.iter()) {
            let d = f64::from(a) - f64::from(b);
            mse += d * d;
        }
        mse /= orig.len().max(1) as f64;
        if mse <= 1e-9 {
            99.0
        } else {
            10.0 * (255.0 * 255.0 / mse).log10()
        }
    }

    #[test]
    fn hevc_8bit_ipb_roundtrips_through_owned_decoder_with_high_psnr() {
        let w = 64;
        let h = 64;
        let frames = synthetic_moving_frames(w, h, 7, 8);
        let cfg = HevcEncoderConfig {
            width: w,
            height: h,
            bit_depth: 8,
            fps_num: 30,
            fps_den: 1,
            fixed_frame_rate: true,
            rate_control: RateControlMode::Cqp { qp: 18 },
            lossless: false,
            bitrate_kbps: 2000,
            max_bitrate_kbps: None,
            keyframe_interval: 30,
            b_frames: 2,
            qp_min: 4,
            qp_max: 51,
            color_primaries: Some(1),
            transfer_characteristics: Some(1),
            matrix_coefficients: Some(1),
            full_range: false,
        };
        let (hvcc, encoded, report) = encode_hevc_1pass(cfg, &frames, &|| Ok(())).unwrap();
        assert_eq!(encoded.len(), 7);
        assert_eq!(report.i_frames, 1);
        assert_eq!(report.p_frames, 2);
        assert_eq!(report.b_frames, 4);
        assert!(encoded.iter().any(|f| f.composition_offset_frames != 0));

        let samples: Vec<Vec<u8>> = encoded.iter().map(|f| f.hvcc_sample.clone()).collect();
        let (dw, dh, decoded) = decode_hvcc_samples_yuv420p(&hvcc, &samples).unwrap();
        assert_eq!((dw, dh), (w, h));
        assert_eq!(decoded.len(), 7);
        for (idx, (orig, dec)) in frames.iter().zip(decoded.iter()).enumerate() {
            let y_psnr = psnr_u8(&orig.y, &dec.y);
            assert!(
                y_psnr >= 34.0,
                "HEVC I/P/B frame {idx} PSNR too low: {y_psnr:.2} dB"
            );
        }
    }

    #[test]
    fn hevc_cqp_crf_vbr2_cbr_and_10bit_main10_honor_rate_controls() {
        let w = 64;
        let h = 64;
        let frames8 = synthetic_moving_frames(w, h, 8, 8);
        let base_cfg = HevcEncoderConfig {
            width: w,
            height: h,
            bit_depth: 8,
            fps_num: 30,
            fps_den: 1,
            fixed_frame_rate: true,
            rate_control: RateControlMode::Cqp { qp: 14 },
            lossless: false,
            bitrate_kbps: 1500,
            max_bitrate_kbps: None,
            keyframe_interval: 30,
            b_frames: 0,
            qp_min: 4,
            qp_max: 51,
            color_primaries: Some(1),
            transfer_characteristics: Some(1),
            matrix_coefficients: Some(1),
            full_range: false,
        };

        // CQP monotonic size: QP 14 > QP 28 > QP 42
        let (_, f14, _) = encode_hevc_1pass(base_cfg.clone(), &frames8, &|| Ok(())).unwrap();
        let mut c28 = base_cfg.clone();
        c28.rate_control = RateControlMode::Cqp { qp: 28 };
        let (_, f28, _) = encode_hevc_1pass(c28, &frames8, &|| Ok(())).unwrap();
        let mut c42 = base_cfg.clone();
        c42.rate_control = RateControlMode::Cqp { qp: 42 };
        let (_, f42, _) = encode_hevc_1pass(c42, &frames8, &|| Ok(())).unwrap();
        let sz = |fs: &[HevcEncodedFrame]| -> usize { fs.iter().map(|f| f.hvcc_sample.len()).sum() };
        assert!(sz(&f14) > sz(&f28) && sz(&f28) > sz(&f42));

        // 2-pass VBR runs real pass 1 + pass 2 and decodes cleanly
        let mut vbr2 = base_cfg.clone();
        vbr2.rate_control = RateControlMode::Vbr;
        vbr2.bitrate_kbps = 800;
        vbr2.max_bitrate_kbps = Some(1200);
        vbr2.b_frames = 1;
        let (hvcc_vbr, f_vbr, rep_vbr) = encode_hevc_2pass(vbr2, &frames8, &|| Ok(())).unwrap();
        assert_eq!(rep_vbr.pass1_analyzed_frames, 8);
        assert!(rep_vbr.b_frames > 0);
        let samples: Vec<Vec<u8>> = f_vbr.iter().map(|f| f.hvcc_sample.clone()).collect();
        let (_, _, dec_vbr) = decode_hvcc_samples_yuv420p(&hvcc_vbr, &samples).unwrap();
        assert_eq!(dec_vbr.len(), 8);

        // CBR stays tightly near requested bitrate and decodes cleanly
        let mut cbr = base_cfg.clone();
        cbr.rate_control = RateControlMode::Cbr;
        cbr.bitrate_kbps = 600;
        cbr.max_bitrate_kbps = Some(600);
        let (hvcc_cbr, f_cbr, rep_cbr) = encode_hevc_1pass(cbr, &frames8, &|| Ok(())).unwrap();
        assert!(
            (rep_cbr.avg_bitrate_kbps as i32 - 600).abs() <= 150,
            "CBR avg bitrate {} too far from 600 kbps",
            rep_cbr.avg_bitrate_kbps
        );
        let samples_cbr: Vec<Vec<u8>> = f_cbr.iter().map(|f| f.hvcc_sample.clone()).collect();
        let (_, _, dec_cbr) = decode_hvcc_samples_yuv420p(&hvcc_cbr, &samples_cbr).unwrap();
        assert_eq!(dec_cbr.len(), 8);

        // 10-bit Main 10 compressed VBR produces valid Main 10 hvcC (profile_idc = 2, bit_depth = 10)
        let frames10 = synthetic_moving_frames(w, h, 4, 10);
        let mut main10 = base_cfg;
        main10.bit_depth = 10;
        main10.rate_control = RateControlMode::Crf { crf: 20 };
        main10.b_frames = 1;
        let (hvcc10, f10, rep10) = encode_hevc_1pass(main10, &frames10, &|| Ok(())).unwrap();
        let parsed = crate::hevc_av1::parse_hvcc(&hvcc10).unwrap();
        assert_eq!(parsed.profile_tier_level.profile_idc, 2);
        assert_eq!(parsed.bit_depth_luma, 10);
        assert_eq!(parsed.bit_depth_chroma, 10);
        assert_eq!(f10.len(), 4);
        assert!(rep10.b_frames > 0);
    }
}
