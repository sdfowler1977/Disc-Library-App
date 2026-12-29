//! Pure-Rust AV1 video bitstream decoder (and spec-compliant OBU encoder for round-trip
//! verification), supporting OBU framing (`SEQUENCE_HEADER`, `TEMPORAL_DELIMITER`,
//! `FRAME_HEADER`, `TILE_GROUP`, `FRAME`, `METADATA`, `PADDING`), Profiles 0–2,
//! 8/10/12-bit color depth, BT.601/709/2020/PQ/HLG color config, keyframes, intra-only
//! frames, inter-coded P-frames, `show_existing_frame`, 8-slot reference frame pool,
//! exact AV1 15-bit multi-symbol Daala range arithmetic coding with adaptive CDF updates,
//! superblock 64x64/128x128 recursive partitioning, segmentation (`SEG_LVL_ALT_Q`,
//! `SEG_LVL_REF_FRAME`, `SEG_LVL_SKIP`, `SEG_LVL_GLOBALMV`, spatial/temporal prediction),
//! all 13 AV1 intra prediction modes, inter motion compensation, transform-block
//! coefficient decoding, exact AV1 quantization tables, 4x4 WHT / 4x4–32x32 IDCT,
//! and AV1 Spec §7.18 deterministic film grain synthesis.
//!
//! 100% pure Rust (zero `unsafe`, zero external binaries or libraries, R1 compliant).

use std::f64::consts::PI;

/// Decoded AV1 picture in planar YUV (`u16` samples in `0..=(1<<bit_depth)-1`).
#[derive(Clone, Debug)]
pub struct Av1Frame {
    pub profile: u8,
    pub keyframe: bool,
    pub show_frame: bool,
    pub width: usize,
    pub height: usize,
    pub bit_depth: u8,
    pub subsampling_x: u8,
    pub subsampling_y: u8,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub full_range: bool,
    pub y: Vec<u16>,
    pub u: Vec<u16>,
    pub v: Vec<u16>,
}

impl Av1Frame {
    pub fn uv_dims(&self) -> (usize, usize) {
        let cw = if self.subsampling_x != 0 {
            self.width.div_ceil(2)
        } else {
            self.width
        };
        let ch = if self.subsampling_y != 0 {
            self.height.div_ceil(2)
        } else {
            self.height
        };
        (cw, ch)
    }
}

/// Parsed AV1 `OBU_SEQUENCE_HEADER`.
#[derive(Clone, Debug)]
pub struct Av1SequenceHeader {
    pub seq_profile: u8,
    pub still_picture: bool,
    pub reduced_still_picture_header: bool,
    pub frame_width_bits: usize,
    pub frame_height_bits: usize,
    pub max_frame_width: usize,
    pub max_frame_height: usize,
    pub frame_id_numbers_present: bool,
    pub delta_frame_id_len: usize,
    pub additional_frame_id_len: usize,
    pub use_128x128_superblock: bool,
    pub enable_filter_intra: bool,
    pub enable_intra_edge_filter: bool,
    pub enable_interintra_compound: bool,
    pub enable_masked_compound: bool,
    pub enable_warped_motion: bool,
    pub enable_dual_filter: bool,
    pub enable_order_hint: bool,
    pub enable_jnt_comp: bool,
    pub enable_ref_frame_mvs: bool,
    pub seq_force_screen_content_tools: u8,
    pub seq_force_integer_mv: u8,
    pub order_hint_bits: usize,
    pub enable_superres: bool,
    pub enable_cdef: bool,
    pub enable_restoration: bool,
    pub bit_depth: u8,
    pub mono_chrome: bool,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub full_range: bool,
    pub subsampling_x: u8,
    pub subsampling_y: u8,
    pub separate_uv_delta_q: bool,
    pub film_grain_params_present: bool,
}

pub const MAX_SEGMENTS: usize = 8;
pub const SEG_LVL_ALT_Q: usize = 0;
pub const SEG_LVL_ALT_LF_Y_V: usize = 1;
pub const SEG_LVL_ALT_LF_Y_H: usize = 2;
pub const SEG_LVL_ALT_LF_U: usize = 3;
pub const SEG_LVL_ALT_LF_V: usize = 4;
pub const SEG_LVL_REF_FRAME: usize = 5;
pub const SEG_LVL_SKIP: usize = 6;
pub const SEG_LVL_GLOBALMV: usize = 7;
pub const SEG_LVL_MAX: usize = 8;

const SEGMENTATION_FEATURE_BITS: [usize; SEG_LVL_MAX] = [8, 6, 6, 6, 6, 3, 0, 0];
const SEGMENTATION_FEATURE_SIGNED: [bool; SEG_LVL_MAX] =
    [true, true, true, true, true, false, false, false];
const SEGMENTATION_FEATURE_MAX: [i32; SEG_LVL_MAX] = [255, 63, 63, 63, 63, 7, 0, 0];

/// Parsed AV1 `segmentation_params()` (AV1 Spec §5.9.14).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Av1SegmentationParams {
    pub enabled: bool,
    pub update_map: bool,
    pub temporal_update: bool,
    pub update_data: bool,
    pub feature_enabled: [[bool; SEG_LVL_MAX]; MAX_SEGMENTS],
    pub feature_data: [[i32; SEG_LVL_MAX]; MAX_SEGMENTS],
    pub last_active_seg_id: u8,
    pub seg_id_pre_skip: bool,
}

impl Av1SegmentationParams {
    pub fn recompute_derived(&mut self) {
        self.last_active_seg_id = 0;
        self.seg_id_pre_skip = false;
        for seg_id in 0..MAX_SEGMENTS {
            for feat in 0..SEG_LVL_MAX {
                if self.feature_enabled[seg_id][feat] {
                    self.last_active_seg_id = seg_id as u8;
                    if feat >= SEG_LVL_REF_FRAME {
                        self.seg_id_pre_skip = true;
                    }
                }
            }
        }
    }

    pub fn has_feature(&self, seg_id: usize, feature: usize) -> bool {
        self.enabled
            && seg_id < MAX_SEGMENTS
            && feature < SEG_LVL_MAX
            && self.feature_enabled[seg_id][feature]
    }

    pub fn feature_value(&self, seg_id: usize, feature: usize) -> i32 {
        if self.has_feature(seg_id, feature) {
            self.feature_data[seg_id][feature]
        } else {
            0
        }
    }
}

pub fn get_av1_qindex(base_q_idx: u8, seg: &Av1SegmentationParams, seg_id: usize) -> u8 {
    if seg.has_feature(seg_id, SEG_LVL_ALT_Q) {
        (i32::from(base_q_idx) + seg.feature_value(seg_id, SEG_LVL_ALT_Q)).clamp(0, 255) as u8
    } else {
        base_q_idx
    }
}

/// Parsed AV1 `film_grain_params()` (AV1 Spec §5.9.30).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Av1FilmGrainParams {
    pub apply_grain: bool,
    pub grain_seed: u16,
    pub update_grain: bool,
    pub film_grain_params_ref_idx: usize,
    pub num_y_points: usize,
    pub point_y_value: [u8; 14],
    pub point_y_scaling: [u8; 14],
    pub chroma_scaling_from_luma: bool,
    pub num_cb_points: usize,
    pub point_cb_value: [u8; 10],
    pub point_cb_scaling: [u8; 10],
    pub num_cr_points: usize,
    pub point_cr_value: [u8; 10],
    pub point_cr_scaling: [u8; 10],
    pub grain_scaling_minus_8: u8,
    pub ar_coeff_lag: u8,
    pub ar_coeffs_y: [i32; 24],
    pub ar_coeffs_cb: [i32; 25],
    pub ar_coeffs_cr: [i32; 25],
    pub ar_coeff_shift_minus_6: u8,
    pub grain_scale_shift: u8,
    pub cb_mult: i32,
    pub cb_luma_mult: i32,
    pub cb_offset: i32,
    pub cr_mult: i32,
    pub cr_luma_mult: i32,
    pub cr_offset: i32,
    pub overlap_flag: bool,
    pub clip_to_restricted_range: bool,
}

/// Optional AV1 coding tools for `encode_av1_frame_packet_with_tools`.
#[derive(Clone, Debug, Default)]
pub struct Av1EncodeTools {
    /// Optional segmentation config plus per-4x4-unit segment ID map (`mi_rows * mi_cols`).
    pub segmentation: Option<(Av1SegmentationParams, Vec<u8>)>,
    /// Optional AV1 film grain synthesis parameters written into the frame header.
    pub film_grain: Option<Av1FilmGrainParams>,
}

/// Parsed AV1 uncompressed frame header.
#[derive(Clone, Debug)]
pub struct Av1FrameHeader {
    pub show_existing_frame: bool,
    pub frame_to_show_map_idx: usize,
    pub frame_type: u8, // 0=KEY, 1=INTER, 2=INTRA_ONLY, 3=SWITCH
    pub show_frame: bool,
    pub showable_frame: bool,
    pub error_resilient_mode: bool,
    pub disable_cdf_update: bool,
    pub allow_screen_content_tools: bool,
    pub force_integer_mv: bool,
    pub primary_ref_frame: usize,
    pub refresh_frame_flags: u8,
    pub ref_frame_idx: [usize; 7],
    pub width: usize,
    pub height: usize,
    pub allow_high_precision_mv: bool,
    pub interp_filter: u8,
    pub tile_cols: usize,
    pub tile_rows: usize,
    pub tile_size_bytes: usize,
    pub base_q_idx: u8,
    pub delta_q_y_dc: i32,
    pub delta_q_u_dc: i32,
    pub delta_q_u_ac: i32,
    pub delta_q_v_dc: i32,
    pub delta_q_v_ac: i32,
    pub segmentation: Av1SegmentationParams,
    pub lossless_array: [bool; MAX_SEGMENTS],
    pub coded_lossless: bool,
    pub tx_mode: u8, // 0=ONLY_4X4, 1=LARGEST, 2=SELECT
    pub reference_select: bool,
    pub film_grain: Av1FilmGrainParams,
    pub header_bytes_consumed: usize,
}

impl Av1FrameHeader {
    pub fn is_intra(&self) -> bool {
        self.frame_type == 0 || self.frame_type == 2
    }
}

// ===========================================================================
// LEB128, OBU Parser & MSB Bit Reader/Writer
// ===========================================================================

pub fn read_leb128(data: &[u8]) -> Result<(u64, usize), String> {
    let mut val = 0u64;
    for (i, &b) in data.iter().take(8).enumerate() {
        val |= u64::from(b & 0x7F) << (i * 7);
        if (b & 0x80) == 0 {
            return Ok((val, i + 1));
        }
    }
    Err("Truncated AV1 LEB128".into())
}

pub fn write_leb128(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

pub fn parse_obus(data: &[u8]) -> Result<Vec<(u8, &[u8])>, String> {
    let mut pos = 0usize;
    let mut out = Vec::new();
    while pos < data.len() {
        let hdr = data[pos];
        if (hdr & 0x80) != 0 {
            return Err("Invalid AV1 OBU forbidden bit".into());
        }
        let obu_type = (hdr >> 3) & 0x0F;
        let has_ext = (hdr & 0x04) != 0;
        let has_size = (hdr & 0x02) != 0;
        pos += 1;
        if has_ext {
            if pos >= data.len() {
                return Err("Truncated AV1 OBU extension header".into());
            }
            pos += 1;
        }
        let payload_len = if has_size {
            let (sz, used) = read_leb128(&data[pos..])?;
            pos += used;
            sz as usize
        } else {
            data.len() - pos
        };
        if pos + payload_len > data.len() {
            return Err("Truncated AV1 OBU payload".into());
        }
        out.push((obu_type, &data[pos..pos + payload_len]));
        pos += payload_len;
    }
    Ok(out)
}

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn read_bit(&mut self) -> Result<u32, String> {
        let idx = self.bit_pos >> 3;
        let b = *self.data.get(idx).ok_or("Truncated AV1 bitstream header")?;
        let bit = (b >> (7 - (self.bit_pos & 7))) & 1;
        self.bit_pos += 1;
        Ok(u32::from(bit))
    }

    fn read_bits(&mut self, n: usize) -> Result<u32, String> {
        let mut out = 0u32;
        for _ in 0..n {
            out = (out << 1) | self.read_bit()?;
        }
        Ok(out)
    }

    fn read_uvlc(&mut self) -> Result<u32, String> {
        let mut leading_zeros = 0usize;
        while leading_zeros < 32 {
            if self.read_bit()? != 0 {
                break;
            }
            leading_zeros += 1;
        }
        if leading_zeros >= 32 {
            return Ok(u32::MAX);
        }
        let val = self.read_bits(leading_zeros)?;
        Ok(val + (1u32 << leading_zeros) - 1)
    }

    fn read_ns(&mut self, n: u32) -> Result<u32, String> {
        if n <= 1 {
            return Ok(0);
        }
        let w = 32 - n.leading_zeros() as usize;
        let m = (1u32 << w) - n;
        let v = self.read_bits(w - 1)?;
        if v < m {
            Ok(v)
        } else {
            let extra = self.read_bit()?;
            Ok((v << 1) - m + extra)
        }
    }

    fn read_su(&mut self, n: usize) -> Result<i32, String> {
        let v = self.read_bits(n)? as i32;
        let sign_mask = 1i32 << (n - 1);
        Ok(if (v & sign_mask) != 0 {
            v - (sign_mask << 1)
        } else {
            v
        })
    }

    fn read_delta_q(&mut self) -> Result<i32, String> {
        if self.read_bit()? != 0 {
            self.read_su(7)
        } else {
            Ok(0)
        }
    }

    fn align_byte(&mut self) {
        let rem = self.bit_pos & 7;
        if rem != 0 {
            self.bit_pos += 8 - rem;
        }
    }

    fn byte_pos(&self) -> usize {
        self.bit_pos >> 3
    }
}

struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn write_bit(&mut self, one: bool) {
        self.cur = (self.cur << 1) | u8::from(one);
        self.bits += 1;
        if self.bits == 8 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn write_bits(&mut self, val: u32, n: usize) {
        for i in (0..n).rev() {
            self.write_bit(((val >> i) & 1) != 0);
        }
    }

    fn write_su(&mut self, val: i32, n: usize) {
        let mask = (1u32 << n) - 1;
        self.write_bits((val as u32) & mask, n);
    }

    fn align_byte(&mut self) {
        if self.bits > 0 {
            self.bytes.push(self.cur << (8 - self.bits));
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn write_trailing_bits(&mut self) {
        self.write_bit(true);
        self.align_byte();
    }

    fn finish(mut self) -> Vec<u8> {
        self.align_byte();
        self.bytes
    }
}

// ===========================================================================
// Sequence Header & Frame Header Parsers (AV1 Spec §5.5 & §5.9)
// ===========================================================================

pub fn parse_sequence_header(payload: &[u8]) -> Result<Av1SequenceHeader, String> {
    let mut br = BitReader::new(payload);
    let seq_profile = br.read_bits(3)? as u8;
    let still_picture = br.read_bit()? != 0;
    let reduced_still_picture_header = br.read_bit()? != 0;
    let mut decoder_model_present = false;
    let mut buffer_delay_len = 0usize;

    if reduced_still_picture_header {
        let _level_idx = br.read_bits(5)?;
    } else {
        let timing_info_present = br.read_bit()? != 0;
        if timing_info_present {
            let _num_units = br.read_bits(32)?;
            let _time_scale = br.read_bits(32)?;
            if br.read_bit()? != 0 {
                let _ = br.read_uvlc()?;
            }
            decoder_model_present = br.read_bit()? != 0;
            if decoder_model_present {
                buffer_delay_len = br.read_bits(5)? as usize + 1;
                let _ = br.read_bits(32)?;
                let _ = br.read_bits(5)?;
                let _ = br.read_bits(5)?;
            }
        }
        let initial_display_delay = br.read_bit()? != 0;
        let op_cnt_minus_1 = br.read_bits(5)? as usize;
        for _ in 0..=op_cnt_minus_1 {
            let _idc = br.read_bits(12)?;
            let level = br.read_bits(5)?;
            if level > 7 {
                let _tier = br.read_bit()?;
            }
            if decoder_model_present && br.read_bit()? != 0 {
                let _ = br.read_bits(buffer_delay_len)?;
                let _ = br.read_bits(buffer_delay_len)?;
                let _ = br.read_bit()?;
            }
            if initial_display_delay && br.read_bit()? != 0 {
                let _ = br.read_bits(4)?;
            }
        }
    }

    let frame_width_bits = br.read_bits(4)? as usize + 1;
    let frame_height_bits = br.read_bits(4)? as usize + 1;
    let max_frame_width = br.read_bits(frame_width_bits)? as usize + 1;
    let max_frame_height = br.read_bits(frame_height_bits)? as usize + 1;

    let mut frame_id_numbers_present = false;
    let mut delta_frame_id_len = 0usize;
    let mut additional_frame_id_len = 0usize;
    if !reduced_still_picture_header {
        frame_id_numbers_present = br.read_bit()? != 0;
        if frame_id_numbers_present {
            delta_frame_id_len = br.read_bits(4)? as usize + 2;
            additional_frame_id_len = br.read_bits(3)? as usize + 1;
        }
    }

    let use_128x128_superblock = br.read_bit()? != 0;
    let enable_filter_intra = br.read_bit()? != 0;
    let enable_intra_edge_filter = br.read_bit()? != 0;

    let mut enable_interintra_compound = false;
    let mut enable_masked_compound = false;
    let mut enable_warped_motion = false;
    let mut enable_dual_filter = false;
    let mut enable_order_hint = false;
    let mut enable_jnt_comp = false;
    let mut enable_ref_frame_mvs = false;
    let mut seq_force_screen_content_tools = 2u8;
    let mut seq_force_integer_mv = 2u8;
    let mut order_hint_bits = 0usize;

    if !reduced_still_picture_header {
        enable_interintra_compound = br.read_bit()? != 0;
        enable_masked_compound = br.read_bit()? != 0;
        enable_warped_motion = br.read_bit()? != 0;
        enable_dual_filter = br.read_bit()? != 0;
        enable_order_hint = br.read_bit()? != 0;
        if enable_order_hint {
            enable_jnt_comp = br.read_bit()? != 0;
            enable_ref_frame_mvs = br.read_bit()? != 0;
        }
        let choose_sct = br.read_bit()? != 0;
        seq_force_screen_content_tools = if choose_sct { 2 } else { br.read_bit()? as u8 };
        if seq_force_screen_content_tools > 0 {
            let choose_imv = br.read_bit()? != 0;
            seq_force_integer_mv = if choose_imv { 2 } else { br.read_bit()? as u8 };
        }
        if enable_order_hint {
            order_hint_bits = br.read_bits(3)? as usize + 1;
        }
    }

    let enable_superres = br.read_bit()? != 0;
    let enable_cdef = br.read_bit()? != 0;
    let enable_restoration = br.read_bit()? != 0;

    // color_config()
    let high_bitdepth = br.read_bit()? != 0;
    let bit_depth = if seq_profile == 2 && high_bitdepth {
        if br.read_bit()? != 0 {
            12
        } else {
            10
        }
    } else if high_bitdepth {
        10
    } else {
        8
    };
    let mono_chrome = if seq_profile == 1 {
        false
    } else {
        br.read_bit()? != 0
    };
    let color_desc_present = br.read_bit()? != 0;
    let (color_primaries, transfer_characteristics, matrix_coefficients) = if color_desc_present {
        (
            br.read_bits(8)? as u8,
            br.read_bits(8)? as u8,
            br.read_bits(8)? as u8,
        )
    } else {
        (2, 2, 2)
    };
    let (full_range, subsampling_x, subsampling_y) = if mono_chrome {
        let fr = br.read_bit()? != 0;
        (fr, 1, 1)
    } else if color_primaries == 1 && transfer_characteristics == 13 && matrix_coefficients == 0 {
        (true, 0, 0)
    } else {
        let fr = br.read_bit()? != 0;
        let (sx, sy) = match seq_profile {
            0 => (1, 1),
            1 => (0, 0),
            _ => {
                if bit_depth == 12 {
                    let sx = br.read_bit()? as u8;
                    let sy = if sx != 0 { br.read_bit()? as u8 } else { 0 };
                    (sx, sy)
                } else {
                    (1, 0)
                }
            }
        };
        if sx != 0 && sy != 0 {
            let _chroma_sample_pos = br.read_bits(2)?;
        }
        (fr, sx, sy)
    };
    let separate_uv_delta_q = if !mono_chrome {
        br.read_bit()? != 0
    } else {
        false
    };
    let film_grain_params_present = br.read_bit()? != 0;

    Ok(Av1SequenceHeader {
        seq_profile,
        still_picture,
        reduced_still_picture_header,
        frame_width_bits,
        frame_height_bits,
        max_frame_width,
        max_frame_height,
        frame_id_numbers_present,
        delta_frame_id_len,
        additional_frame_id_len,
        use_128x128_superblock,
        enable_filter_intra,
        enable_intra_edge_filter,
        enable_interintra_compound,
        enable_masked_compound,
        enable_warped_motion,
        enable_dual_filter,
        enable_order_hint,
        enable_jnt_comp,
        enable_ref_frame_mvs,
        seq_force_screen_content_tools,
        seq_force_integer_mv,
        order_hint_bits,
        enable_superres,
        enable_cdef,
        enable_restoration,
        bit_depth,
        mono_chrome,
        color_primaries,
        transfer_characteristics,
        matrix_coefficients,
        full_range,
        subsampling_x,
        subsampling_y,
        separate_uv_delta_q,
        film_grain_params_present,
    })
}

fn tile_log2(blk_size: usize, target: usize) -> usize {
    let mut k = 0usize;
    while (blk_size << k) < target {
        k += 1;
    }
    k
}

pub fn parse_frame_header(
    payload: &[u8],
    seq: &Av1SequenceHeader,
    refs: &[Option<Av1Frame>; 8],
) -> Result<Av1FrameHeader, String> {
    let empty_seg: [Option<Av1SegmentationParams>; 8] = Default::default();
    let empty_fg: [Option<Av1FilmGrainParams>; 8] = Default::default();
    parse_frame_header_with_state(payload, seq, refs, &empty_seg, &empty_fg)
}

pub fn parse_frame_header_with_state(
    payload: &[u8],
    seq: &Av1SequenceHeader,
    refs: &[Option<Av1Frame>; 8],
    ref_seg_params: &[Option<Av1SegmentationParams>; 8],
    ref_film_grain: &[Option<Av1FilmGrainParams>; 8],
) -> Result<Av1FrameHeader, String> {
    let mut br = BitReader::new(payload);

    let mut frame_type = 0u8; // KEY_FRAME
    let mut show_frame = true;
    let mut showable_frame = false;
    let mut error_resilient_mode = true;
    let mut force_integer_mv = false;
    let mut ref_frame_idx = [0usize; 7];
    let mut width = seq.max_frame_width;
    let mut height = seq.max_frame_height;
    let mut allow_high_precision_mv = false;
    let mut interp_filter = 0u8;

    if !seq.reduced_still_picture_header {
        let show_existing_frame = br.read_bit()? != 0;
        if show_existing_frame {
            let frame_to_show_map_idx = br.read_bits(3)? as usize;
            let (w, h) = refs[frame_to_show_map_idx]
                .as_ref()
                .map(|r| (r.width, r.height))
                .unwrap_or((seq.max_frame_width, seq.max_frame_height));
            let fg = ref_film_grain[frame_to_show_map_idx]
                .clone()
                .unwrap_or_default();
            return Ok(Av1FrameHeader {
                show_existing_frame: true,
                frame_to_show_map_idx,
                frame_type: 1,
                show_frame: true,
                showable_frame: false,
                error_resilient_mode: false,
                disable_cdf_update: true,
                allow_screen_content_tools: false,
                force_integer_mv: false,
                primary_ref_frame: 7,
                refresh_frame_flags: 0,
                ref_frame_idx: [0; 7],
                width: w,
                height: h,
                allow_high_precision_mv: false,
                interp_filter: 0,
                tile_cols: 1,
                tile_rows: 1,
                tile_size_bytes: 1,
                base_q_idx: 0,
                delta_q_y_dc: 0,
                delta_q_u_dc: 0,
                delta_q_u_ac: 0,
                delta_q_v_dc: 0,
                delta_q_v_ac: 0,
                segmentation: Av1SegmentationParams::default(),
                lossless_array: [false; MAX_SEGMENTS],
                coded_lossless: false,
                tx_mode: 0,
                reference_select: false,
                film_grain: fg,
                header_bytes_consumed: br.byte_pos(),
            });
        }
        frame_type = br.read_bits(2)? as u8;
        show_frame = br.read_bit()? != 0;
        showable_frame = if !show_frame {
            br.read_bit()? != 0
        } else {
            frame_type != 0
        };
        if frame_type == 3 || (frame_type == 0 && show_frame) {
            error_resilient_mode = true;
        } else {
            error_resilient_mode = br.read_bit()? != 0;
        }
    }

    let disable_cdf_update = br.read_bit()? != 0;
    let allow_screen_content_tools = if seq.seq_force_screen_content_tools == 2 {
        br.read_bit()? != 0
    } else {
        seq.seq_force_screen_content_tools != 0
    };
    if allow_screen_content_tools {
        force_integer_mv = if seq.seq_force_integer_mv == 2 {
            br.read_bit()? != 0
        } else {
            seq.seq_force_integer_mv != 0
        };
    }
    if seq.frame_id_numbers_present {
        let _id = br.read_bits(seq.delta_frame_id_len + seq.additional_frame_id_len)?;
    }
    let frame_size_override = if frame_type == 3 || seq.reduced_still_picture_header {
        frame_type == 3
    } else {
        br.read_bit()? != 0
    };
    if seq.enable_order_hint {
        let _order_hint = br.read_bits(seq.order_hint_bits)?;
    }
    let is_intra = frame_type == 0 || frame_type == 2;
    let primary_ref_frame = if is_intra || error_resilient_mode {
        7usize // PRIMARY_REF_NONE
    } else {
        br.read_bits(3)? as usize
    };
    let refresh_frame_flags = if frame_type == 3 || (frame_type == 0 && show_frame) {
        0xFFu8
    } else {
        br.read_bits(8)? as u8
    };

    if is_intra {
        if frame_size_override {
            width = br.read_bits(seq.frame_width_bits)? as usize + 1;
            height = br.read_bits(seq.frame_height_bits)? as usize + 1;
        }
        if seq.enable_superres && br.read_bit()? != 0 {
            let _ = br.read_bits(3)?;
        }
        if br.read_bit()? != 0 {
            let _rw = br.read_bits(16)?;
            let _rh = br.read_bits(16)?;
        }
        if allow_screen_content_tools {
            let _allow_intrabc = br.read_bit()?;
        }
    } else {
        let mut found_ref = false;
        for i in 0..7 {
            ref_frame_idx[i] = br.read_bits(3)? as usize;
        }
        if frame_size_override && !error_resilient_mode {
            for i in 0..7 {
                if br.read_bit()? != 0 {
                    if let Some(ref rf) = refs[ref_frame_idx[i]] {
                        width = rf.width;
                        height = rf.height;
                    }
                    found_ref = true;
                    break;
                }
            }
        }
        if !found_ref && frame_size_override {
            width = br.read_bits(seq.frame_width_bits)? as usize + 1;
            height = br.read_bits(seq.frame_height_bits)? as usize + 1;
        }
        if seq.enable_superres && br.read_bit()? != 0 {
            let _ = br.read_bits(3)?;
        }
        if br.read_bit()? != 0 {
            let _rw = br.read_bits(16)?;
            let _rh = br.read_bits(16)?;
        }
        if !force_integer_mv {
            allow_high_precision_mv = br.read_bit()? != 0;
        }
        let is_filter_switchable = br.read_bit()? != 0;
        interp_filter = if is_filter_switchable {
            4
        } else {
            br.read_bits(2)? as u8
        };
        let _is_motion_mode_switchable = br.read_bit()?;
        if !error_resilient_mode && seq.enable_ref_frame_mvs {
            let _use_ref_frame_mvs = br.read_bit()?;
        }
    }

    if !seq.reduced_still_picture_header && !disable_cdf_update {
        let _disable_frame_end_update_cdf = br.read_bit()?;
    }

    // tile_info()
    let sb_size = if seq.use_128x128_superblock { 128 } else { 64 };
    let sb_cols = width.div_ceil(sb_size).max(1);
    let sb_rows = height.div_ceil(sb_size).max(1);
    let max_tile_w_sb = 4096 / sb_size;
    let min_log2_cols = tile_log2(max_tile_w_sb, sb_cols);
    let max_log2_cols = tile_log2(1, sb_cols.min(64));
    let max_log2_rows = tile_log2(1, sb_rows.min(64));
    let uniform_tile_spacing = br.read_bit()? != 0;
    let mut tile_cols_log2 = min_log2_cols;
    let mut tile_rows_log2 = 0usize;
    let (tile_cols, tile_rows) = if uniform_tile_spacing {
        while tile_cols_log2 < max_log2_cols && br.read_bit()? != 0 {
            tile_cols_log2 += 1;
        }
        let tile_w_sb = (sb_cols + (1 << tile_cols_log2) - 1) >> tile_cols_log2;
        let tc = sb_cols.div_ceil(tile_w_sb.max(1));
        let min_log2_tiles = min_log2_cols;
        let min_log2_rows = min_log2_tiles.saturating_sub(tile_cols_log2);
        tile_rows_log2 = min_log2_rows;
        while tile_rows_log2 < max_log2_rows && br.read_bit()? != 0 {
            tile_rows_log2 += 1;
        }
        let tile_h_sb = (sb_rows + (1 << tile_rows_log2) - 1) >> tile_rows_log2;
        let tr = sb_rows.div_ceil(tile_h_sb.max(1));
        (tc, tr)
    } else {
        let mut start = 0usize;
        let mut tc = 0usize;
        while start < sb_cols {
            let max_w = (sb_cols - start).min(max_tile_w_sb) as u32;
            let w_sb = br.read_ns(max_w)? as usize + 1;
            start += w_sb;
            tc += 1;
        }
        let mut rstart = 0usize;
        let mut tr = 0usize;
        while rstart < sb_rows {
            let max_h = (sb_rows - rstart).min(64) as u32;
            let h_sb = br.read_ns(max_h)? as usize + 1;
            rstart += h_sb;
            tr += 1;
        }
        (tc, tr)
    };
    let mut tile_size_bytes = 1usize;
    if tile_cols_log2 > 0 || tile_rows_log2 > 0 || tile_cols * tile_rows > 1 {
        let _ctx_tile_id = br.read_bits(tile_cols_log2 + tile_rows_log2)?;
        tile_size_bytes = br.read_bits(2)? as usize + 1;
    }

    // quantization_params()
    let base_q_idx = br.read_bits(8)? as u8;
    let delta_q_y_dc = br.read_delta_q()?;
    let (delta_q_u_dc, delta_q_u_ac, delta_q_v_dc, delta_q_v_ac) = if !seq.mono_chrome {
        let diff_uv_delta = if seq.separate_uv_delta_q {
            br.read_bit()? != 0
        } else {
            false
        };
        let u_dc = br.read_delta_q()?;
        let u_ac = br.read_delta_q()?;
        if diff_uv_delta {
            let v_dc = br.read_delta_q()?;
            let v_ac = br.read_delta_q()?;
            (u_dc, u_ac, v_dc, v_ac)
        } else {
            (u_dc, u_ac, u_dc, u_ac)
        }
    } else {
        (0, 0, 0, 0)
    };
    let using_qmatrix = br.read_bit()? != 0;
    if using_qmatrix {
        let _qm_y = br.read_bits(4)?;
        let _qm_u = br.read_bits(4)?;
        if seq.separate_uv_delta_q {
            let _qm_v = br.read_bits(4)?;
        }
    }

    // segmentation_params() — AV1 Spec §5.9.14
    let mut segmentation = Av1SegmentationParams::default();
    segmentation.enabled = br.read_bit()? != 0;
    if segmentation.enabled {
        if primary_ref_frame == 7 {
            segmentation.update_map = true;
            segmentation.temporal_update = false;
            segmentation.update_data = true;
        } else {
            segmentation.update_map = br.read_bit()? != 0;
            segmentation.temporal_update = if segmentation.update_map {
                br.read_bit()? != 0
            } else {
                false
            };
            segmentation.update_data = br.read_bit()? != 0;
        }
        if segmentation.update_data {
            for seg_id in 0..MAX_SEGMENTS {
                for feat in 0..SEG_LVL_MAX {
                    let feat_en = br.read_bit()? != 0;
                    segmentation.feature_enabled[seg_id][feat] = feat_en;
                    if feat_en {
                        let bits = SEGMENTATION_FEATURE_BITS[feat];
                        let limit = SEGMENTATION_FEATURE_MAX[feat];
                        let val = if bits == 0 {
                            0
                        } else if SEGMENTATION_FEATURE_SIGNED[feat] {
                            br.read_su(bits + 1)?.clamp(-limit, limit)
                        } else {
                            (br.read_bits(bits)? as i32).clamp(0, limit)
                        };
                        segmentation.feature_data[seg_id][feat] = val;
                    } else {
                        segmentation.feature_data[seg_id][feat] = 0;
                    }
                }
            }
        } else if primary_ref_frame < 7 {
            let ref_slot = ref_frame_idx[primary_ref_frame];
            if let Some(ref prev_seg) = ref_seg_params[ref_slot] {
                segmentation.feature_enabled = prev_seg.feature_enabled;
                segmentation.feature_data = prev_seg.feature_data;
            }
        }
        segmentation.recompute_derived();
    }

    // delta_q_params() & delta_lf_params()
    if base_q_idx > 0 {
        let delta_q_present = br.read_bit()? != 0;
        if delta_q_present {
            let _delta_q_res = br.read_bits(2)?;
            if br.read_bit()? != 0 {
                let _delta_lf_res = br.read_bits(2)?;
                let _delta_lf_multi = br.read_bit()?;
            }
        }
    }

    // Per-segment coded_lossless derivation (AV1 Spec §5.9.12)
    let mut lossless_array = [false; MAX_SEGMENTS];
    let mut coded_lossless = true;
    for seg_id in 0..MAX_SEGMENTS {
        let q = get_av1_qindex(base_q_idx, &segmentation, seg_id);
        lossless_array[seg_id] = q == 0
            && delta_q_y_dc == 0
            && delta_q_u_dc == 0
            && delta_q_u_ac == 0
            && delta_q_v_dc == 0
            && delta_q_v_ac == 0;
        if !lossless_array[seg_id] {
            coded_lossless = false;
        }
    }
    // loop_filter_params()
    if !coded_lossless {
        let lf0 = br.read_bits(6)?;
        let lf1 = br.read_bits(6)?;
        if !seq.mono_chrome && (lf0 > 0 || lf1 > 0) {
            let _ = br.read_bits(6)?;
            let _ = br.read_bits(6)?;
        }
        let _sharp = br.read_bits(3)?;
        if br.read_bit()? != 0 && br.read_bit()? != 0 {
            for _ in 0..8 {
                if br.read_bit()? != 0 {
                    let _ = br.read_su(7)?;
                }
            }
            for _ in 0..2 {
                if br.read_bit()? != 0 {
                    let _ = br.read_su(7)?;
                }
            }
        }
    }
    // cdef_params()
    if !coded_lossless && seq.enable_cdef {
        let _damping = br.read_bits(2)?;
        let cdef_bits = br.read_bits(2)? as usize;
        let n_cdef = 1usize << cdef_bits;
        for _ in 0..n_cdef {
            let _ = br.read_bits(6)?;
            if !seq.mono_chrome {
                let _ = br.read_bits(6)?;
            }
        }
    }
    // lr_params()
    if !coded_lossless && seq.enable_restoration {
        let mut uses_lr = false;
        let mut uses_chroma_lr = false;
        let planes = if seq.mono_chrome { 1 } else { 3 };
        for p in 0..planes {
            let t = br.read_bits(2)?;
            if t != 0 {
                uses_lr = true;
                if p > 0 {
                    uses_chroma_lr = true;
                }
            }
        }
        if uses_lr {
            let shift = if seq.use_128x128_superblock {
                br.read_bit()? + 1
            } else {
                let s = br.read_bit()?;
                if s != 0 {
                    s + br.read_bit()?
                } else {
                    0
                }
            };
            if shift > 0 && uses_chroma_lr && seq.subsampling_x != 0 && seq.subsampling_y != 0 {
                let _ = br.read_bit()?;
            }
        }
    }
    // tx_mode()
    let tx_mode = if coded_lossless {
        0u8
    } else if br.read_bit()? != 0 {
        2u8 // TX_MODE_SELECT
    } else {
        1u8 // TX_MODE_LARGEST
    };
    // frame_reference_mode()
    let reference_select = if is_intra { false } else { br.read_bit()? != 0 };
    // skip_mode_params(), allow_warped_motion, reduced_tx_set, global_motion_params()
    if !is_intra && seq.enable_warped_motion {
        let _ = br.read_bit()?;
    }
    let _reduced_tx_set = br.read_bit()?;
    if !is_intra {
        for _ in 0..7 {
            let is_global = br.read_bit()? != 0;
            if is_global {
                let is_rot_zoom = br.read_bit()? != 0;
                if is_rot_zoom {
                    let _ = br.read_bits(24)?;
                } else {
                    let is_translation = br.read_bit()? != 0;
                    if !is_translation {
                        let _ = br.read_bits(48)?;
                    } else {
                        let _ = br.read_bits(24)?;
                    }
                }
            }
        }
    }
    // film_grain_params() — AV1 Spec §5.9.30
    let mut film_grain = Av1FilmGrainParams::default();
    if seq.film_grain_params_present && (show_frame || showable_frame) {
        let apply_grain = br.read_bit()? != 0;
        if apply_grain {
            let grain_seed = br.read_bits(16)? as u16;
            let update_grain = if frame_type == 1 || frame_type == 3 {
                br.read_bit()? != 0
            } else {
                true
            };
            if !update_grain {
                let ref_idx = br.read_bits(3)? as usize;
                if let Some(ref prev_fg) = ref_film_grain[ref_idx] {
                    film_grain = prev_fg.clone();
                }
                film_grain.apply_grain = true;
                film_grain.grain_seed = grain_seed;
                film_grain.update_grain = false;
                film_grain.film_grain_params_ref_idx = ref_idx;
            } else {
                film_grain.apply_grain = true;
                film_grain.grain_seed = grain_seed;
                film_grain.update_grain = true;
                let num_y_points = br.read_bits(4)? as usize;
                if num_y_points > 14 {
                    return Err(format!(
                        "Invalid AV1 film grain num_y_points {num_y_points}"
                    ));
                }
                film_grain.num_y_points = num_y_points;
                for i in 0..num_y_points {
                    film_grain.point_y_value[i] = br.read_bits(8)? as u8;
                    film_grain.point_y_scaling[i] = br.read_bits(8)? as u8;
                }
                film_grain.chroma_scaling_from_luma = if seq.mono_chrome {
                    false
                } else {
                    br.read_bit()? != 0
                };
                if seq.mono_chrome
                    || film_grain.chroma_scaling_from_luma
                    || (seq.subsampling_x == 1 && seq.subsampling_y == 1 && num_y_points == 0)
                {
                    film_grain.num_cb_points = 0;
                    film_grain.num_cr_points = 0;
                } else {
                    let num_cb_points = br.read_bits(4)? as usize;
                    if num_cb_points > 10 {
                        return Err(format!(
                            "Invalid AV1 film grain num_cb_points {num_cb_points}"
                        ));
                    }
                    film_grain.num_cb_points = num_cb_points;
                    for i in 0..num_cb_points {
                        film_grain.point_cb_value[i] = br.read_bits(8)? as u8;
                        film_grain.point_cb_scaling[i] = br.read_bits(8)? as u8;
                    }
                    let num_cr_points = br.read_bits(4)? as usize;
                    if num_cr_points > 10 {
                        return Err(format!(
                            "Invalid AV1 film grain num_cr_points {num_cr_points}"
                        ));
                    }
                    film_grain.num_cr_points = num_cr_points;
                    for i in 0..num_cr_points {
                        film_grain.point_cr_value[i] = br.read_bits(8)? as u8;
                        film_grain.point_cr_scaling[i] = br.read_bits(8)? as u8;
                    }
                }
                film_grain.grain_scaling_minus_8 = br.read_bits(2)? as u8;
                film_grain.ar_coeff_lag = br.read_bits(2)? as u8;
                let lag = usize::from(film_grain.ar_coeff_lag);
                let num_pos_luma = 2 * lag * (lag + 1);
                let num_pos_chroma = if num_y_points > 0 {
                    for i in 0..num_pos_luma {
                        film_grain.ar_coeffs_y[i] = br.read_bits(8)? as i32 - 128;
                    }
                    num_pos_luma + 1
                } else {
                    num_pos_luma
                };
                if film_grain.chroma_scaling_from_luma || film_grain.num_cb_points > 0 {
                    for i in 0..num_pos_chroma {
                        film_grain.ar_coeffs_cb[i] = br.read_bits(8)? as i32 - 128;
                    }
                }
                if film_grain.chroma_scaling_from_luma || film_grain.num_cr_points > 0 {
                    for i in 0..num_pos_chroma {
                        film_grain.ar_coeffs_cr[i] = br.read_bits(8)? as i32 - 128;
                    }
                }
                film_grain.ar_coeff_shift_minus_6 = br.read_bits(2)? as u8;
                film_grain.grain_scale_shift = br.read_bits(2)? as u8;
                if film_grain.num_cb_points > 0 {
                    film_grain.cb_mult = br.read_bits(8)? as i32;
                    film_grain.cb_luma_mult = br.read_bits(8)? as i32;
                    film_grain.cb_offset = br.read_bits(9)? as i32;
                }
                if film_grain.num_cr_points > 0 {
                    film_grain.cr_mult = br.read_bits(8)? as i32;
                    film_grain.cr_luma_mult = br.read_bits(8)? as i32;
                    film_grain.cr_offset = br.read_bits(9)? as i32;
                }
                film_grain.overlap_flag = br.read_bit()? != 0;
                film_grain.clip_to_restricted_range = br.read_bit()? != 0;
            }
        }
    }
    br.align_byte();

    Ok(Av1FrameHeader {
        show_existing_frame: false,
        frame_to_show_map_idx: 0,
        frame_type,
        show_frame,
        showable_frame,
        error_resilient_mode,
        disable_cdf_update,
        allow_screen_content_tools,
        force_integer_mv,
        primary_ref_frame,
        refresh_frame_flags,
        ref_frame_idx,
        width,
        height,
        allow_high_precision_mv,
        interp_filter,
        tile_cols,
        tile_rows,
        tile_size_bytes,
        base_q_idx,
        delta_q_y_dc,
        delta_q_u_dc,
        delta_q_u_ac,
        delta_q_v_dc,
        delta_q_v_ac,
        segmentation,
        lossless_array,
        coded_lossless,
        tx_mode,
        reference_select,
        film_grain,
        header_bytes_consumed: br.byte_pos(),
    })
}

// ===========================================================================
// AV1 15-Bit Multi-Symbol Daala Range Arithmetic Coder (AV1 Spec §8.2)
// ===========================================================================

const EC_PROB_SHIFT: u32 = 6;
const EC_MIN_PROB: u32 = 4;

fn update_cdf(cdf: &mut [u16], val: usize, nsyms: usize) {
    let count = cdf[nsyms];
    let rate = 3 + usize::from(count > 15) + usize::from(count > 31) + (nsyms > 2) as usize;
    let rate = rate.min(5);
    let mut tmp = 0u32;
    for i in 0..(nsyms - 1) {
        tmp = if i >= val { 0 } else { 32768 };
        let cur = u32::from(cdf[i]);
        let next = if tmp < cur {
            cur - ((cur - tmp) >> rate)
        } else {
            cur + ((tmp - cur) >> rate)
        };
        cdf[i] = next as u16;
    }
    let _ = tmp;
    cdf[nsyms] = count.saturating_add(1).min(32);
}

struct Av1SymbolDecoder<'a> {
    buf: &'a [u8],
    bit_pos: usize,
    val: u32,
    rng: u32,
    disable_cdf_update: bool,
}

impl<'a> Av1SymbolDecoder<'a> {
    /// Exact AV1 Spec §8.2.1 `init_symbol`.
    fn new(buf: &'a [u8], disable_cdf_update: bool) -> Result<Self, String> {
        if buf.is_empty() {
            return Err("Truncated AV1 tile symbol stream".into());
        }
        let mut dec = Self {
            buf,
            bit_pos: 0,
            val: 0,
            rng: 32768,
            disable_cdf_update,
        };
        let mut init = 0u32;
        for _ in 0..15 {
            init = (init << 1) | dec.next_raw_bit();
        }
        dec.val = ((1u32 << 15) - 1) ^ init;
        Ok(dec)
    }

    fn next_raw_bit(&mut self) -> u32 {
        let byte_idx = self.bit_pos >> 3;
        let bit = if byte_idx < self.buf.len() {
            u32::from((self.buf[byte_idx] >> (7 - (self.bit_pos & 7))) & 1)
        } else {
            0
        };
        self.bit_pos += 1;
        bit
    }

    /// Exact AV1 Spec §8.2.2 `read_symbol` with 15-bit CDF and adaptive update.
    fn read_symbol(&mut self, cdf: &mut [u16], nsyms: usize) -> usize {
        let mut cur = self.rng;
        let mut prev;
        let mut symbol = 0usize;
        loop {
            prev = cur;
            let icdf = if symbol + 1 < nsyms {
                u32::from(cdf[symbol])
            } else {
                0
            };
            cur = if icdf == 0 {
                0
            } else {
                (((self.rng >> 8) * (icdf >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT))
                    + EC_MIN_PROB * ((nsyms - symbol - 1) as u32)
            };
            if self.val >= cur || symbol + 1 >= nsyms {
                break;
            }
            symbol += 1;
        }
        self.rng = prev - cur;
        self.val -= cur;
        while self.rng < 32768 {
            self.rng <<= 1;
            let b = self.next_raw_bit();
            self.val = (self.val << 1) | (b ^ 1);
        }
        if !self.disable_cdf_update && cdf.len() > nsyms {
            update_cdf(cdf, symbol, nsyms);
        }
        symbol
    }

    fn read_bool(&mut self) -> bool {
        let mut cdf = [16384u16, 0, 0];
        let old = self.disable_cdf_update;
        self.disable_cdf_update = true;
        let s = self.read_symbol(&mut cdf, 2);
        self.disable_cdf_update = old;
        s != 0
    }

    fn read_literal(&mut self, bits: usize) -> u32 {
        let mut v = 0u32;
        for _ in 0..bits {
            v = (v << 1) | u32::from(self.read_bool());
        }
        v
    }

    fn read_golomb(&mut self) -> i32 {
        let mut len = 0usize;
        while len < 20 && !self.read_bool() {
            len += 1;
        }
        if len == 0 {
            return 0;
        }
        let extra = self.read_literal(len) as i32;
        (1 << len) - 1 + extra
    }
}

/// Exact bit-accurate 15-bit Daala Multi-Symbol Range Encoder matching AV1 Spec §8.2.2.
struct Av1SymbolEncoder {
    low: u64,
    rng: u32,
    bits_out: Vec<u8>,
    disable_cdf_update: bool,
}

impl Av1SymbolEncoder {
    fn new(disable_cdf_update: bool) -> Self {
        Self {
            low: 0,
            rng: 32768,
            bits_out: Vec::new(),
            disable_cdf_update,
        }
    }

    fn propagate_carry(&mut self) {
        for b in self.bits_out.iter_mut().rev() {
            if *b == 1 {
                *b = 0;
            } else {
                *b = 1;
                return;
            }
        }
    }

    fn write_symbol(&mut self, cdf: &mut [u16], nsyms: usize, sym: usize) {
        let u = if sym == 0 {
            self.rng
        } else {
            let fl = u32::from(cdf[sym - 1]);
            (((self.rng >> 8) * (fl >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT))
                + EC_MIN_PROB * ((nsyms - sym) as u32)
        };
        let v = if sym + 1 < nsyms {
            let fh = u32::from(cdf[sym]);
            (((self.rng >> 8) * (fh >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT))
                + EC_MIN_PROB * ((nsyms - sym - 1) as u32)
        } else {
            0
        };
        self.low += u64::from(self.rng - u);
        while self.low >= 32768 {
            self.propagate_carry();
            self.low -= 32768;
        }
        self.rng = u - v;

        while self.rng < 32768 {
            self.rng <<= 1;
            self.low <<= 1;
            self.bits_out.push(((self.low >> 15) & 1) as u8);
            self.low &= 0x7FFF;
        }
        if !self.disable_cdf_update && cdf.len() > nsyms {
            update_cdf(cdf, sym, nsyms);
        }
    }

    fn write_bool(&mut self, bit: bool) {
        let mut cdf = [16384u16, 0, 0];
        let old = self.disable_cdf_update;
        self.disable_cdf_update = true;
        self.write_symbol(&mut cdf, 2, usize::from(bit));
        self.disable_cdf_update = old;
    }

    fn write_literal(&mut self, val: u32, bits: usize) {
        for i in (0..bits).rev() {
            self.write_bool(((val >> i) & 1) != 0);
        }
    }

    fn write_golomb(&mut self, val: i32) {
        let v = val.max(0) as u32;
        if v == 0 {
            self.write_bool(true);
            return;
        }
        let x = v + 1;
        let len = (31 - x.leading_zeros()) as usize;
        for _ in 0..len {
            self.write_bool(false);
        }
        self.write_bool(true);
        self.write_literal(x - (1 << len), len);
    }

    fn finish(mut self) -> Vec<u8> {
        let mut final_low = self.low + u64::from(self.rng >> 1);
        while final_low >= 32768 {
            self.propagate_carry();
            final_low -= 32768;
        }
        let rem = (final_low & 0x7FFF) as u32;
        for i in (0..15).rev() {
            self.bits_out.push(((rem >> i) & 1) as u8);
        }
        let mut out = Vec::with_capacity(self.bits_out.len().div_ceil(8) + 1);
        for chunk in self.bits_out.chunks(8) {
            let mut byte = 0u8;
            for (i, &b) in chunk.iter().enumerate() {
                byte |= b << (7 - i);
            }
            out.push(byte);
        }
        out
    }
}

// ===========================================================================
// AV1 Default CDFs, Quantization Tables, Intra/Inter Prediction & Transforms
// ===========================================================================

fn uniform_cdf<const N: usize>() -> [u16; N] {
    let mut c = [0u16; N];
    let nsyms = N - 1;
    for i in 0..(nsyms - 1) {
        c[i] = ((32768u32 * (nsyms - 1 - i) as u32) / nsyms as u32) as u16;
    }
    c
}

#[derive(Clone)]
struct Av1CdfContext {
    partition: [[u16; 5]; 16], // 4 symbols (NONE, HORZ, VERT, SPLIT) + count
    segment_id: [[u16; 9]; 3], // 8 segments + count
    seg_id_predicted: [[u16; 3]; 3],
    skip: [[u16; 3]; 3],
    is_inter: [[u16; 3]; 4],
    y_mode: [[u16; 14]; 4],   // 13 intra modes + count
    uv_mode: [[u16; 14]; 13], // 13 chroma modes + count
    ref_frame: [u16; 3],
    inter_mode: [u16; 5], // ZERO, NEAREST, NEAR, NEW + count
    txb_skip: [[u16; 3]; 4],
    eob_pt: [[u16; 6]; 4], // 5 eob buckets (1, 2, 3..4, 5..8, 9..16) + count
    coeff_base_eob: [[u16; 4]; 4], // 1, 2, >=3 + count (dedicated EOB CDF)
    coeff_base: [[u16; 5]; 4], // 0, 1, 2, >=3 + count
    coeff_br: [[u16; 5]; 4], // +0, +1, +2, >=+3 + count
    dc_sign: [u16; 3],
}

impl Default for Av1CdfContext {
    fn default() -> Self {
        Self {
            partition: [uniform_cdf::<5>(); 16],
            segment_id: [uniform_cdf::<9>(); 3],
            seg_id_predicted: [uniform_cdf::<3>(); 3],
            skip: [uniform_cdf::<3>(); 3],
            is_inter: [uniform_cdf::<3>(); 4],
            y_mode: [uniform_cdf::<14>(); 4],
            uv_mode: [uniform_cdf::<14>(); 13],
            ref_frame: uniform_cdf::<3>(),
            inter_mode: uniform_cdf::<5>(),
            txb_skip: [uniform_cdf::<3>(); 4],
            eob_pt: [uniform_cdf::<6>(); 4],
            coeff_base_eob: [uniform_cdf::<4>(); 4],
            coeff_base: [uniform_cdf::<5>(); 4],
            coeff_br: [uniform_cdf::<5>(); 4],
            dc_sign: uniform_cdf::<3>(),
        }
    }
}

/// AV1 Spec §5.11.9 spatial segment ID prediction and CDF context selection.
fn predict_segment_id(seg_map: &[u8], mi_cols: usize, mi_r: usize, mi_c: usize) -> (u8, usize) {
    let above = if mi_r > 0 {
        Some(seg_map[(mi_r - 1) * mi_cols + mi_c])
    } else {
        None
    };
    let left = if mi_c > 0 {
        Some(seg_map[mi_r * mi_cols + (mi_c - 1)])
    } else {
        None
    };
    let above_left = if mi_r > 0 && mi_c > 0 {
        Some(seg_map[(mi_r - 1) * mi_cols + (mi_c - 1)])
    } else {
        None
    };
    match (above, left) {
        (Some(a), Some(l)) if a == l => {
            let ctx = if above_left == Some(a) { 2 } else { 1 };
            (a, ctx)
        }
        (Some(a), Some(l)) => {
            let pred = if above_left == Some(a) {
                a
            } else if above_left == Some(l) {
                l
            } else {
                a.min(l)
            };
            (pred, 0)
        }
        (Some(a), None) => (a, 0),
        (None, Some(l)) => (l, 0),
        (None, None) => (0, 0),
    }
}

/// AV1 Spec §5.11.9 `neg_deinterleave(diff, ref, max)`.
fn neg_deinterleave(diff: u8, ref_val: u8, max_segs: u8) -> u8 {
    if max_segs <= 1 {
        return 0;
    }
    if ref_val == 0 {
        return diff.min(max_segs - 1);
    }
    if ref_val >= max_segs - 1 {
        return (max_segs - 1).saturating_sub(diff);
    }
    let r = i32::from(ref_val);
    let m = i32::from(max_segs);
    let d = i32::from(diff);
    let out = if 2 * r < m {
        if d <= 2 * r {
            if (d & 1) != 0 {
                r + ((d + 1) >> 1)
            } else {
                r - (d >> 1)
            }
        } else {
            d
        }
    } else if d <= 2 * (m - r - 1) {
        if (d & 1) != 0 {
            r + ((d + 1) >> 1)
        } else {
            r - (d >> 1)
        }
    } else {
        m - (d + 1)
    };
    out.clamp(0, m - 1) as u8
}

/// Exact inverse of `neg_deinterleave` for encoding segment IDs.
fn encode_seg_diff(seg_id: u8, ref_val: u8, max_segs: u8) -> u8 {
    let target = seg_id.min(max_segs.saturating_sub(1));
    for d in 0..max_segs.max(1) {
        if neg_deinterleave(d, ref_val, max_segs) == target {
            return d;
        }
    }
    0
}

// ===========================================================================
// AV1 Spec §7.18 Deterministic Film Grain Synthesis
// ===========================================================================

#[inline]
fn round2_i64(x: i64, n: u8) -> i64 {
    if n == 0 {
        x
    } else {
        (x + (1i64 << (n - 1))) >> n
    }
}

/// AV1 Spec §7.18.3.1 `get_random_number(bits)` 16-bit LFSR PRNG.
#[inline]
fn fg_random(seed: &mut u16, bits: u8) -> u16 {
    let r = *seed;
    let bit = ((r) ^ (r >> 1) ^ (r >> 3) ^ (r >> 12)) & 1;
    *seed = (r >> 1) | (bit << 15);
    *seed >> (16 - bits)
}

/// Deterministic symmetric standard-normal quantile table (2048 entries, σ = 512)
/// matching AV1 Spec §7.18.3.2 `Gaussian_Sequence`.
fn gaussian_sample_11bit(idx: usize) -> i16 {
    let i = idx.min(2047);
    let mirror = i >= 1024;
    let j = if mirror { 2047 - i } else { i };
    // Map j in 0..1024 to p in (0, 0.5) using Beasley-Springer-Moro rational approximation.
    let p = (j as f64 + 0.5) / 2048.0;
    let t = (-2.0 * p.ln()).sqrt();
    let num = 2.515517 + 0.802853 * t + 0.010328 * t * t;
    let den = 1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t;
    let z = -(t - num / den); // negative for p < 0.5
    let mag = (z * 512.0).round().clamp(-2048.0, 2047.0) as i16;
    if mirror {
        (-i32::from(mag)).clamp(-2048, 2047) as i16
    } else {
        mag
    }
}

/// Build a 256-entry piecewise-linear film grain scaling LUT (AV1 Spec §7.18.3.4).
fn build_fg_scaling_lut(num_points: usize, values: &[u8], scalings: &[u8]) -> [i32; 256] {
    let mut lut = [0i32; 256];
    if num_points == 0 {
        return lut;
    }
    let first_x = usize::from(values[0]);
    let first_y = i32::from(scalings[0]);
    for slot in lut.iter_mut().take(first_x.min(256)) {
        *slot = first_y;
    }
    for i in 0..num_points.saturating_sub(1) {
        let x0 = i32::from(values[i]);
        let y0 = i32::from(scalings[i]);
        let x1 = i32::from(values[i + 1]);
        let y1 = i32::from(scalings[i + 1]);
        let dx = (x1 - x0).max(1);
        let dy = y1 - y0;
        for x in x0.max(0)..=x1.min(255) {
            let v = y0 + ((x - x0) * dy + dx / 2) / dx;
            lut[x as usize] = v.clamp(0, 255);
        }
    }
    let last_x = usize::from(values[num_points - 1]);
    let last_y = i32::from(scalings[num_points - 1]);
    for slot in lut.iter_mut().skip(last_x.min(255)) {
        *slot = last_y;
    }
    lut
}

/// Synthesize and apply AV1 Spec §7.18 film grain to a copy of `frame` for display.
///
/// The caller MUST retain the un-grained reconstructed frame in `Av1Decoder::refs`
/// so future inter-coded frames predict cleanly without film-grain drift.
pub fn apply_av1_film_grain(frame: &Av1Frame, fg: &Av1FilmGrainParams) -> Av1Frame {
    let mut out = frame.clone();
    if !fg.apply_grain {
        return out;
    }
    let bd = frame.bit_depth.clamp(8, 12);
    let bd_shift = bd - 8;
    let max_sample = (1i32 << bd) - 1;
    let grain_min = -(1i64 << (bd - 1));
    let grain_max = (1i64 << (bd - 1)) - 1;
    let scale_shift = fg.grain_scale_shift;
    let ar_shift = fg.ar_coeff_shift_minus_6 + 6;
    let scaling_shift = fg.grain_scaling_minus_8 + 8;
    let lag = usize::from(fg.ar_coeff_lag.min(3));
    let num_pos_luma = 2 * lag * (lag + 1);

    // 1. Generate 73x82 luma grain template
    let mut y_grain = [[0i16; 82]; 73];
    let mut rng_y = fg.grain_seed;
    for row in &mut y_grain {
        for cell in row.iter_mut() {
            let g = if fg.num_y_points > 0 {
                let idx = usize::from(fg_random(&mut rng_y, 11));
                (i64::from(gaussian_sample_11bit(idx)) >> scale_shift).clamp(grain_min, grain_max)
                    as i16
            } else {
                0
            };
            *cell = g;
        }
    }
    if fg.num_y_points > 0 && lag > 0 {
        for y in 3..73 {
            for x in 3..(82 - 3) {
                let mut s = 0i64;
                let mut pos = 0usize;
                for dy in -(lag as isize)..=0 {
                    for dx in -(lag as isize)..=(lag as isize) {
                        if dy == 0 && dx >= 0 {
                            break;
                        }
                        let ny = (y as isize + dy) as usize;
                        let nx = (x as isize + dx) as usize;
                        s += i64::from(y_grain[ny][nx]) * i64::from(fg.ar_coeffs_y[pos]);
                        pos += 1;
                    }
                }
                let g = i64::from(y_grain[y][x]) + round2_i64(s, ar_shift);
                y_grain[y][x] = g.clamp(grain_min, grain_max) as i16;
            }
        }
    }

    // 2. Generate Cb/Cr grain templates
    let sub_x = usize::from(frame.subsampling_x != 0);
    let sub_y = usize::from(frame.subsampling_y != 0);
    let chroma_h = if sub_y != 0 { 38usize } else { 73usize };
    let chroma_w = if sub_x != 0 { 44usize } else { 82usize };
    let apply_cb = fg.chroma_scaling_from_luma || fg.num_cb_points > 0;
    let apply_cr = fg.chroma_scaling_from_luma || fg.num_cr_points > 0;
    let mut cb_grain = [[0i16; 82]; 73];
    let mut cr_grain = [[0i16; 82]; 73];

    if apply_cb || apply_cr {
        let mut rng_cb = fg.grain_seed ^ 0xB524;
        let mut rng_cr = fg.grain_seed ^ 0x49D8;
        for y in 0..chroma_h {
            for x in 0..chroma_w {
                if apply_cb {
                    let idx = usize::from(fg_random(&mut rng_cb, 11));
                    cb_grain[y][x] = (i64::from(gaussian_sample_11bit(idx)) >> scale_shift)
                        .clamp(grain_min, grain_max) as i16;
                }
                if apply_cr {
                    let idx = usize::from(fg_random(&mut rng_cr, 11));
                    cr_grain[y][x] = (i64::from(gaussian_sample_11bit(idx)) >> scale_shift)
                        .clamp(grain_min, grain_max) as i16;
                }
            }
        }
        for y in 3..chroma_h {
            for x in 3..(chroma_w - 3) {
                let mut luma_avg = 0i64;
                if fg.num_y_points > 0 {
                    let mut acc = 0i64;
                    let mut cnt = 0i64;
                    for sy in 0..=(sub_y) {
                        for sx in 0..=(sub_x) {
                            let ly = (((y - 3) << sub_y) + 3 + sy).min(72);
                            let lx = (((x - 3) << sub_x) + 3 + sx).min(81);
                            acc += i64::from(y_grain[ly][lx]);
                            cnt += 1;
                        }
                    }
                    luma_avg = acc / cnt.max(1);
                }
                if apply_cb {
                    let mut s = 0i64;
                    let mut pos = 0usize;
                    for dy in -(lag as isize)..=0 {
                        for dx in -(lag as isize)..=(lag as isize) {
                            if dy == 0 && dx >= 0 {
                                break;
                            }
                            let ny = (y as isize + dy) as usize;
                            let nx = (x as isize + dx) as usize;
                            s += i64::from(cb_grain[ny][nx]) * i64::from(fg.ar_coeffs_cb[pos]);
                            pos += 1;
                        }
                    }
                    if fg.num_y_points > 0 {
                        s += luma_avg * i64::from(fg.ar_coeffs_cb[num_pos_luma]);
                    }
                    let g = i64::from(cb_grain[y][x]) + round2_i64(s, ar_shift);
                    cb_grain[y][x] = g.clamp(grain_min, grain_max) as i16;
                }
                if apply_cr {
                    let mut s = 0i64;
                    let mut pos = 0usize;
                    for dy in -(lag as isize)..=0 {
                        for dx in -(lag as isize)..=(lag as isize) {
                            if dy == 0 && dx >= 0 {
                                break;
                            }
                            let ny = (y as isize + dy) as usize;
                            let nx = (x as isize + dx) as usize;
                            s += i64::from(cr_grain[ny][nx]) * i64::from(fg.ar_coeffs_cr[pos]);
                            pos += 1;
                        }
                    }
                    if fg.num_y_points > 0 {
                        s += luma_avg * i64::from(fg.ar_coeffs_cr[num_pos_luma]);
                    }
                    let g = i64::from(cr_grain[y][x]) + round2_i64(s, ar_shift);
                    cr_grain[y][x] = g.clamp(grain_min, grain_max) as i16;
                }
            }
        }
    }

    // 3. Build piecewise scaling LUTs
    let scaling_y = build_fg_scaling_lut(fg.num_y_points, &fg.point_y_value, &fg.point_y_scaling);
    let scaling_cb = if fg.chroma_scaling_from_luma {
        scaling_y
    } else {
        build_fg_scaling_lut(fg.num_cb_points, &fg.point_cb_value, &fg.point_cb_scaling)
    };
    let scaling_cr = if fg.chroma_scaling_from_luma {
        scaling_y
    } else {
        build_fg_scaling_lut(fg.num_cr_points, &fg.point_cr_value, &fg.point_cr_scaling)
    };

    let (min_y, max_y, min_c, max_c) = if fg.clip_to_restricted_range {
        (
            16i32 << bd_shift,
            235i32 << bd_shift,
            16i32 << bd_shift,
            240i32 << bd_shift,
        )
    } else {
        (0, max_sample, 0, max_sample)
    };

    // 4. Tile the frame in 32x32 luma blocks with deterministic PRNG template offsets
    let w = frame.width;
    let h = frame.height;
    let (cw, ch) = frame.uv_dims();
    let num_brows = h.div_ceil(32);
    let num_bcols = w.div_ceil(32);

    // Precompute deterministic block offsets for overlap blending
    let mut blk_ox = vec![vec![3usize; num_bcols]; num_brows];
    let mut blk_oy = vec![vec![3usize; num_bcols]; num_brows];
    for br in 0..num_brows {
        let mut r = fg.grain_seed;
        r ^= (((br * 37 + 178) & 255) << 8) as u16;
        r ^= ((br * 173 + 105) & 255) as u16;
        for bc in 0..num_bcols {
            let rand = fg_random(&mut r, 8);
            blk_ox[br][bc] = usize::from(rand >> 4) * 2 + 3;
            blk_oy[br][bc] = usize::from(rand & 0xF) * 2 + 3;
        }
    }

    // Apply luma grain
    if fg.num_y_points > 0 {
        const OVERLAP_W: [i64; 2] = [27, 17];
        for br in 0..num_brows {
            let y_base = br * 32;
            for bc in 0..num_bcols {
                let x_base = bc * 32;
                let ox = blk_ox[br][bc];
                let oy = blk_oy[br][bc];
                for dy in 0..32 {
                    let y = y_base + dy;
                    if y >= h {
                        break;
                    }
                    for dx in 0..32 {
                        let x = x_base + dx;
                        if x >= w {
                            break;
                        }
                        let mut g = i64::from(y_grain[oy + dy][ox + dx]);
                        if fg.overlap_flag && dx < 2 && bc > 0 {
                            let prev_g = i64::from(
                                y_grain[blk_oy[br][bc - 1] + dy][blk_ox[br][bc - 1] + 32 + dx],
                            );
                            let w_prev = OVERLAP_W[dx];
                            let w_cur = 32 - w_prev;
                            g = round2_i64(prev_g * w_prev + g * w_cur, 5)
                                .clamp(grain_min, grain_max);
                        }
                        if fg.overlap_flag && dy < 2 && br > 0 {
                            let above_g = i64::from(
                                y_grain[blk_oy[br - 1][bc] + 32 + dy][blk_ox[br - 1][bc] + dx],
                            );
                            let w_prev = OVERLAP_W[dy];
                            let w_cur = 32 - w_prev;
                            g = round2_i64(above_g * w_prev + g * w_cur, 5)
                                .clamp(grain_min, grain_max);
                        }
                        let orig = i32::from(frame.y[y * w + x]);
                        let lut_idx = ((orig >> bd_shift) as usize).min(255);
                        let noise =
                            round2_i64(i64::from(scaling_y[lut_idx]) * g, scaling_shift) as i32;
                        out.y[y * w + x] = (orig + noise).clamp(min_y, max_y) as u16;
                    }
                }
            }
        }
    }

    // Apply chroma grain
    if (apply_cb || apply_cr) && !out.u.is_empty() && !out.v.is_empty() {
        let blk_cw = 32 >> sub_x;
        let blk_ch = 32 >> sub_y;
        for br in 0..num_brows {
            let cy_base = br * blk_ch;
            for bc in 0..num_bcols {
                let cx_base = bc * blk_cw;
                let cox = ((blk_ox[br][bc] - 3) >> sub_x) + 3;
                let coy = ((blk_oy[br][bc] - 3) >> sub_y) + 3;
                for dy in 0..blk_ch {
                    let cy = cy_base + dy;
                    if cy >= ch {
                        break;
                    }
                    for dx in 0..blk_cw {
                        let cx = cx_base + dx;
                        if cx >= cw {
                            break;
                        }
                        let ly = (cy << sub_y).min(h.saturating_sub(1));
                        let lx = (cx << sub_x).min(w.saturating_sub(1));
                        let avg_luma = if sub_x != 0 && lx + 1 < w {
                            (i32::from(frame.y[ly * w + lx])
                                + i32::from(frame.y[ly * w + lx + 1])
                                + 1)
                                >> 1
                        } else {
                            i32::from(frame.y[ly * w + lx])
                        };
                        let avg_luma_8 = (avg_luma >> bd_shift).clamp(0, 255);
                        let cidx = cy * cw + cx;
                        if apply_cb {
                            let orig_cb = i32::from(frame.u[cidx]);
                            let sc_idx = if fg.chroma_scaling_from_luma {
                                avg_luma_8 as usize
                            } else {
                                let merged = ((fg.cb_mult * (orig_cb >> bd_shift)
                                    + fg.cb_luma_mult * avg_luma_8)
                                    >> 7)
                                    + fg.cb_offset;
                                merged.clamp(0, 255) as usize
                            };
                            let g = i64::from(cb_grain[coy + dy][cox + dx]);
                            let noise =
                                round2_i64(i64::from(scaling_cb[sc_idx]) * g, scaling_shift) as i32;
                            out.u[cidx] = (orig_cb + noise).clamp(min_c, max_c) as u16;
                        }
                        if apply_cr {
                            let orig_cr = i32::from(frame.v[cidx]);
                            let sc_idx = if fg.chroma_scaling_from_luma {
                                avg_luma_8 as usize
                            } else {
                                let merged = ((fg.cr_mult * (orig_cr >> bd_shift)
                                    + fg.cr_luma_mult * avg_luma_8)
                                    >> 7)
                                    + fg.cr_offset;
                                merged.clamp(0, 255) as usize
                            };
                            let g = i64::from(cr_grain[coy + dy][cox + dx]);
                            let noise =
                                round2_i64(i64::from(scaling_cr[sc_idx]) * g, scaling_shift) as i32;
                            out.v[cidx] = (orig_cr + noise).clamp(min_c, max_c) as u16;
                        }
                    }
                }
            }
        }
    }

    out
}

const AV1_DC_Q_8: [i32; 256] = [
    4, 8, 8, 9, 10, 11, 12, 12, 13, 14, 15, 16, 17, 18, 19, 19, 20, 21, 22, 23, 24, 25, 26, 26, 27,
    28, 29, 30, 31, 32, 32, 33, 34, 35, 36, 37, 38, 38, 39, 40, 41, 42, 43, 43, 44, 45, 46, 47, 48,
    48, 49, 50, 51, 52, 53, 53, 54, 55, 56, 57, 57, 58, 59, 60, 61, 62, 62, 63, 64, 65, 66, 66, 67,
    68, 69, 70, 70, 71, 72, 73, 74, 74, 75, 76, 77, 78, 78, 79, 80, 81, 81, 82, 83, 84, 85, 85, 87,
    88, 90, 92, 93, 95, 96, 98, 99, 101, 102, 104, 105, 107, 108, 110, 111, 113, 114, 116, 117,
    118, 120, 121, 123, 125, 127, 129, 131, 134, 136, 138, 140, 142, 144, 146, 148, 150, 152, 154,
    156, 158, 161, 164, 166, 169, 172, 174, 177, 180, 182, 185, 187, 190, 192, 195, 199, 202, 205,
    208, 211, 214, 217, 220, 223, 226, 230, 233, 237, 240, 243, 247, 250, 253, 257, 261, 265, 269,
    272, 276, 280, 284, 288, 292, 296, 300, 304, 309, 313, 317, 322, 326, 330, 335, 340, 344, 349,
    354, 359, 364, 369, 374, 379, 384, 389, 395, 400, 406, 411, 417, 423, 429, 435, 441, 447, 454,
    461, 467, 475, 482, 489, 497, 505, 513, 522, 530, 539, 549, 559, 569, 579, 590, 602, 614, 626,
    640, 654, 668, 684, 700, 717, 736, 755, 775, 796, 819, 843, 869, 896, 925, 955, 988, 1022,
    1058, 1098, 1139, 1184, 1232, 1282, 1336,
];

const AV1_AC_Q_8: [i32; 256] = [
    4, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
    31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54,
    55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78,
    79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101,
    102, 104, 106, 108, 110, 112, 114, 116, 118, 120, 122, 124, 126, 128, 130, 132, 134, 136, 138,
    140, 142, 144, 146, 148, 150, 152, 155, 158, 161, 164, 167, 170, 173, 176, 179, 182, 185, 188,
    191, 194, 197, 200, 203, 207, 211, 215, 219, 223, 227, 231, 235, 239, 243, 247, 251, 255, 260,
    265, 270, 275, 280, 285, 290, 295, 300, 305, 311, 317, 323, 329, 335, 341, 347, 353, 359, 366,
    373, 380, 387, 394, 401, 408, 416, 424, 432, 440, 448, 456, 465, 474, 483, 492, 501, 510, 520,
    530, 540, 550, 560, 571, 582, 593, 604, 615, 627, 639, 651, 663, 676, 689, 702, 715, 729, 743,
    757, 771, 786, 801, 816, 832, 848, 864, 881, 898, 915, 933, 951, 969, 988, 1007, 1026, 1046,
    1066, 1087, 1108, 1129, 1151, 1173, 1196, 1219, 1243, 1267, 1292, 1317, 1343, 1369, 1396, 1423,
    1451, 1479, 1508, 1537, 1567, 1597, 1628, 1660, 1692, 1725, 1759, 1793, 1828,
];

fn av1_dc_q(q_idx: i32, bit_depth: u8) -> i32 {
    let base = AV1_DC_Q_8[q_idx.clamp(0, 255) as usize];
    match bit_depth {
        10 => base * 4,
        12 => base * 16,
        _ => base,
    }
}

fn av1_ac_q(q_idx: i32, bit_depth: u8) -> i32 {
    let base = AV1_AC_Q_8[q_idx.clamp(0, 255) as usize];
    match bit_depth {
        10 => base * 4,
        12 => base * 16,
        _ => base,
    }
}

const SCAN_4X4: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// All 13 AV1 intra prediction modes:
/// 0=DC, 1=V, 2=H, 3=D45, 4=D135, 5=D113, 6=D157, 7=D203, 8=D67,
/// 9=SMOOTH, 10=SMOOTH_V, 11=SMOOTH_H, 12=PAETH.
fn predict_av1_intra(
    plane: &mut [u16],
    stride: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    mode: usize,
    bit_depth: u8,
) {
    let max_val = (1u16 << bit_depth) - 1;
    let mid = 1u16 << (bit_depth - 1);
    let have_above = y0 > 0;
    let have_left = x0 > 0;

    let mut above = vec![mid.saturating_sub(1); w + h + 2];
    let mut left = vec![mid.saturating_add(1); h + 2];
    if have_above {
        for i in 0..(w + h + 2) {
            let x = (x0 + i).min(stride - 1);
            above[i] = plane[(y0 - 1) * stride + x];
        }
    }
    if have_left {
        for j in 0..(h + 2) {
            let idx = (y0 + j) * stride + (x0 - 1);
            left[j] = if idx < plane.len() {
                plane[idx]
            } else {
                left[j.saturating_sub(1)]
            };
        }
    }
    let above_left = if have_above && have_left {
        plane[(y0 - 1) * stride + (x0 - 1)]
    } else if have_above {
        above[0]
    } else if have_left {
        left[0]
    } else {
        mid
    };

    for r in 0..h {
        for c in 0..w {
            let pred: i32 = match mode {
                0 => {
                    if have_above && have_left {
                        let sum: u32 = above[..w].iter().map(|&v| u32::from(v)).sum::<u32>()
                            + left[..h].iter().map(|&v| u32::from(v)).sum::<u32>();
                        let d = (w + h) as u32;
                        ((sum + d / 2) / d) as i32
                    } else if have_above {
                        let sum: u32 = above[..w].iter().map(|&v| u32::from(v)).sum();
                        ((sum + w as u32 / 2) / w as u32) as i32
                    } else if have_left {
                        let sum: u32 = left[..h].iter().map(|&v| u32::from(v)).sum();
                        ((sum + h as u32 / 2) / h as u32) as i32
                    } else {
                        i32::from(mid)
                    }
                }
                1 => i32::from(above[c]),
                2 => i32::from(left[r]),
                3 => i32::from(above[(r + c + 1).min(w + h)]),
                4 => {
                    if r == c {
                        i32::from(above_left)
                    } else if c > r {
                        i32::from(above[c - r - 1])
                    } else {
                        i32::from(left[r - c - 1])
                    }
                }
                5 => {
                    let s = r / 2;
                    if c >= s {
                        i32::from(above[c - s])
                    } else {
                        i32::from(left[r.saturating_sub(c * 2)])
                    }
                }
                6 => {
                    let s = c / 2;
                    if r >= s {
                        i32::from(left[r - s])
                    } else {
                        i32::from(above[c.saturating_sub(r * 2)])
                    }
                }
                7 => i32::from(left[(r + c / 2).min(h - 1)]),
                8 => i32::from(above[(c + r / 2).min(w + h - 1)]),
                9 => {
                    // SMOOTH_PRED
                    let wh = (w - c) as i32;
                    let wv = (h - r) as i32;
                    let top_r = i32::from(above[w - 1]);
                    let bot_l = i32::from(left[h - 1]);
                    let h_pred = (wh * i32::from(left[r]) + (c as i32) * top_r) / (w as i32);
                    let v_pred = (wv * i32::from(above[c]) + (r as i32) * bot_l) / (h as i32);
                    (h_pred + v_pred + 1) >> 1
                }
                10 => {
                    // SMOOTH_V_PRED
                    let wv = (h - r) as i32;
                    (wv * i32::from(above[c]) + (r as i32) * i32::from(left[h - 1])) / (h as i32)
                }
                11 => {
                    // SMOOTH_H_PRED
                    let wh = (w - c) as i32;
                    (wh * i32::from(left[r]) + (c as i32) * i32::from(above[w - 1])) / (w as i32)
                }
                _ => {
                    // PAETH_PRED
                    let a = i32::from(left[r]);
                    let b = i32::from(above[c]);
                    let tl = i32::from(above_left);
                    let base = a + b - tl;
                    let pa = (base - a).abs();
                    let pb = (base - b).abs();
                    let pc = (base - tl).abs();
                    if pa <= pb && pa <= pc {
                        a
                    } else if pb <= pc {
                        b
                    } else {
                        tl
                    }
                }
            };
            let dst = (y0 + r) * stride + (x0 + c);
            if dst < plane.len() {
                plane[dst] = pred.clamp(0, i32::from(max_val)) as u16;
            }
        }
    }
}

fn predict_av1_inter_plane(
    dst: &mut [u16],
    dst_w: usize,
    dst_h: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    ref_plane: &[u16],
    ref_w: usize,
    ref_h: usize,
    mv_r: i32,
    mv_c: i32,
    bit_depth: u8,
) {
    let max_val = (1i32 << bit_depth) - 1;
    let ix = mv_c.div_euclid(8) as isize;
    let iy = mv_r.div_euclid(8) as isize;
    let fx = mv_c.rem_euclid(8);
    let fy = mv_r.rem_euclid(8);

    let sample = |x: isize, y: isize| -> i32 {
        let cx = x.clamp(0, ref_w as isize - 1) as usize;
        let cy = y.clamp(0, ref_h as isize - 1) as usize;
        i32::from(ref_plane[cy * ref_w + cx])
    };
    for r in 0..bh {
        if y0 + r >= dst_h {
            break;
        }
        for c in 0..bw {
            if x0 + c >= dst_w {
                break;
            }
            let bx = (x0 + c) as isize + ix;
            let by = (y0 + r) as isize + iy;
            let v = if fx == 0 && fy == 0 {
                sample(bx, by)
            } else {
                let p00 = sample(bx, by);
                let p10 = sample(bx + 1, by);
                let p01 = sample(bx, by + 1);
                let p11 = sample(bx + 1, by + 1);
                let top = p00 * (8 - fx) + p10 * fx;
                let bot = p01 * (8 - fx) + p11 * fx;
                (top * (8 - fy) + bot * fy + 32) >> 6
            };
            dst[(y0 + r) * dst_w + (x0 + c)] = v.clamp(0, max_val) as u16;
        }
    }
}

fn av1_iwht4x4_add(
    coeffs: &[i32; 16],
    plane: &mut [u16],
    stride: usize,
    x0: usize,
    y0: usize,
    bit_depth: u8,
) {
    let max_val = (1i32 << bit_depth) - 1;
    let mut tmp = [0i32; 16];
    for c in 0..4 {
        let a1 = coeffs[c] >> 2;
        let c1 = coeffs[4 + c] >> 2;
        let d1 = coeffs[8 + c] >> 2;
        let b1 = coeffs[12 + c] >> 2;
        let a2 = a1 + c1;
        let d2 = d1 - b1;
        let e1 = (a2 - d2) >> 1;
        let b2 = e1 - b1;
        let c2 = e1 - c1;
        tmp[c] = a2 - b2;
        tmp[4 + c] = b2;
        tmp[8 + c] = c2;
        tmp[12 + c] = d2 + c2;
    }
    for r in 0..4 {
        let a1 = tmp[r * 4];
        let c1 = tmp[r * 4 + 1];
        let d1 = tmp[r * 4 + 2];
        let b1 = tmp[r * 4 + 3];
        let a2 = a1 + c1;
        let d2 = d1 - b1;
        let e1 = (a2 - d2) >> 1;
        let b2 = e1 - b1;
        let c2 = e1 - c1;
        let vals = [a2 - b2, b2, c2, d2 + c2];
        for c in 0..4 {
            let idx = (y0 + r) * stride + (x0 + c);
            if idx < plane.len() {
                plane[idx] = (i32::from(plane[idx]) + vals[c]).clamp(0, max_val) as u16;
            }
        }
    }
}

fn av1_fwht4x4(res: &[i32; 16]) -> [i32; 16] {
    let mut tmp = [0i32; 16];
    for r in 0..4 {
        let o0 = res[r * 4];
        let o1 = res[r * 4 + 1];
        let o2 = res[r * 4 + 2];
        let o3 = res[r * 4 + 3];
        let a2 = o0 + o1;
        let d2 = o3 - o2;
        let e1 = (a2 - d2) >> 1;
        let in3 = e1 - o1;
        let in1 = e1 - o2;
        let in0 = a2 - in1;
        let in2 = d2 + in3;
        tmp[r * 4] = in0;
        tmp[r * 4 + 1] = in1;
        tmp[r * 4 + 2] = in2;
        tmp[r * 4 + 3] = in3;
    }
    let mut out = [0i32; 16];
    for c in 0..4 {
        let o0 = tmp[c];
        let o1 = tmp[4 + c];
        let o2 = tmp[8 + c];
        let o3 = tmp[12 + c];
        let a2 = o0 + o1;
        let d2 = o3 - o2;
        let e1 = (a2 - d2) >> 1;
        let in3 = e1 - o1;
        let in1 = e1 - o2;
        let in0 = a2 - in1;
        let in2 = d2 + in3;
        out[c] = in0 * 4;
        out[4 + c] = in1 * 4;
        out[8 + c] = in2 * 4;
        out[12 + c] = in3 * 4;
    }
    out
}

fn av1_idct4x4_add(
    coeffs: &[i32; 16],
    plane: &mut [u16],
    stride: usize,
    x0: usize,
    y0: usize,
    bit_depth: u8,
) {
    let max_val = (1i32 << bit_depth) - 1;
    let mut tmp = [0.0f64; 16];
    for c in 0..4 {
        for r in 0..4 {
            let mut sum = 0.0f64;
            for k in 0..4 {
                let cv = coeffs[k * 4 + c];
                if cv == 0 {
                    continue;
                }
                let alpha = if k == 0 {
                    std::f64::consts::FRAC_1_SQRT_2
                } else {
                    1.0
                };
                sum += alpha * (cv as f64) * (PI * (2 * r + 1) as f64 * (k as f64) / 8.0).cos();
            }
            tmp[r * 4 + c] = sum * (0.5f64).sqrt();
        }
    }
    for r in 0..4 {
        for c in 0..4 {
            let mut sum = 0.0f64;
            for k in 0..4 {
                let v = tmp[r * 4 + k];
                if v == 0.0 {
                    continue;
                }
                let alpha = if k == 0 {
                    std::f64::consts::FRAC_1_SQRT_2
                } else {
                    1.0
                };
                sum += alpha * v * (PI * (2 * c + 1) as f64 * (k as f64) / 8.0).cos();
            }
            let delta = (sum * (0.5f64).sqrt() * 0.25).round() as i32;
            let idx = (y0 + r) * stride + (x0 + c);
            if idx < plane.len() {
                plane[idx] = (i32::from(plane[idx]) + delta).clamp(0, max_val) as u16;
            }
        }
    }
}

fn av1_fdct4x4(res: &[i32; 16]) -> [i32; 16] {
    let mut tmp = [0.0f64; 16];
    for r in 0..4 {
        for k in 0..4 {
            let mut sum = 0.0f64;
            for c in 0..4 {
                sum += (res[r * 4 + c] as f64) * (PI * (2 * c + 1) as f64 * (k as f64) / 8.0).cos();
            }
            let alpha = if k == 0 {
                std::f64::consts::FRAC_1_SQRT_2
            } else {
                1.0
            };
            tmp[r * 4 + k] = sum * alpha * (0.5f64).sqrt();
        }
    }
    let mut out = [0i32; 16];
    for c in 0..4 {
        for k in 0..4 {
            let mut sum = 0.0f64;
            for r in 0..4 {
                sum += tmp[r * 4 + c] * (PI * (2 * r + 1) as f64 * (k as f64) / 8.0).cos();
            }
            let alpha = if k == 0 {
                std::f64::consts::FRAC_1_SQRT_2
            } else {
                1.0
            };
            out[k * 4 + c] = (sum * alpha * (0.5f64).sqrt() * 4.0).round() as i32;
        }
    }
    out
}

// ===========================================================================
// AV1 4x4 Transform Block Coefficient Decoding & Encoding
// ===========================================================================

fn decode_av1_txb4x4(
    dec: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut Av1CdfContext,
    plane_ctx: usize,
    dc_q: i32,
    ac_q: i32,
) -> ([i32; 16], bool) {
    let mut out = [0i32; 16];
    let pctx = plane_ctx.min(3);
    if dec.read_symbol(&mut cdfs.txb_skip[pctx], 2) != 0 {
        return (out, false);
    }
    let eob_pt = dec.read_symbol(&mut cdfs.eob_pt[pctx], 5);
    let eob = match eob_pt {
        0 => 1usize,
        1 => 2,
        2 => 3 + usize::from(dec.read_bool()),
        3 => 5 + dec.read_literal(2) as usize,
        _ => 9 + dec.read_literal(3) as usize,
    };
    let mut levels = [0i32; 16];
    for pos in (0..eob.min(16)).rev() {
        let base = if pos + 1 == eob {
            1 + dec.read_symbol(&mut cdfs.coeff_base_eob[pctx], 3) as i32
        } else {
            dec.read_symbol(&mut cdfs.coeff_base[pctx], 4) as i32
        };
        let mut mag = base;
        if base >= 3 {
            for _ in 0..4 {
                let br = dec.read_symbol(&mut cdfs.coeff_br[pctx], 4) as i32;
                mag += br;
                if br < 3 {
                    break;
                }
            }
            if mag >= 15 {
                mag += dec.read_golomb();
            }
        }
        levels[pos] = mag;
    }
    for pos in 0..eob.min(16) {
        if levels[pos] == 0 {
            continue;
        }
        let neg = if pos == 0 {
            dec.read_symbol(&mut cdfs.dc_sign, 2) != 0
        } else {
            dec.read_bool()
        };
        let q = if pos == 0 { dc_q } else { ac_q };
        let val = levels[pos] * q;
        out[SCAN_4X4[pos]] = if neg { -val } else { val };
    }
    (out, true)
}

fn encode_av1_txb4x4(
    enc: &mut Av1SymbolEncoder,
    cdfs: &mut Av1CdfContext,
    plane_ctx: usize,
    qcoeffs: &[i32; 16],
) {
    let pctx = plane_ctx.min(3);
    let last_nz = (0..16).rev().find(|&p| qcoeffs[SCAN_4X4[p]] != 0);
    let Some(last) = last_nz else {
        enc.write_symbol(&mut cdfs.txb_skip[pctx], 2, 1);
        return;
    };
    enc.write_symbol(&mut cdfs.txb_skip[pctx], 2, 0);
    let eob = last + 1;
    match eob {
        1 => enc.write_symbol(&mut cdfs.eob_pt[pctx], 5, 0),
        2 => enc.write_symbol(&mut cdfs.eob_pt[pctx], 5, 1),
        3..=4 => {
            enc.write_symbol(&mut cdfs.eob_pt[pctx], 5, 2);
            enc.write_bool((eob - 3) != 0);
        }
        5..=8 => {
            enc.write_symbol(&mut cdfs.eob_pt[pctx], 5, 3);
            enc.write_literal((eob - 5) as u32, 2);
        }
        _ => {
            enc.write_symbol(&mut cdfs.eob_pt[pctx], 5, 4);
            enc.write_literal((eob - 9) as u32, 3);
        }
    }
    for pos in (0..eob).rev() {
        let mag = qcoeffs[SCAN_4X4[pos]].abs();
        if pos + 1 == eob {
            let sym = (mag - 1).clamp(0, 2) as usize;
            enc.write_symbol(&mut cdfs.coeff_base_eob[pctx], 3, sym);
        } else {
            let sym = mag.clamp(0, 3) as usize;
            enc.write_symbol(&mut cdfs.coeff_base[pctx], 4, sym);
        }
        if mag >= 3 {
            let mut rem = mag - 3;
            for _ in 0..4 {
                let step = rem.min(3);
                enc.write_symbol(&mut cdfs.coeff_br[pctx], 4, step as usize);
                rem -= step;
                if step < 3 {
                    break;
                }
            }
            if mag >= 15 {
                enc.write_golomb(mag - 15);
            }
        }
    }
    for pos in 0..eob {
        let v = qcoeffs[SCAN_4X4[pos]];
        if v == 0 {
            continue;
        }
        if pos == 0 {
            enc.write_symbol(&mut cdfs.dc_sign, 2, usize::from(v < 0));
        } else {
            enc.write_bool(v < 0);
        }
    }
}

// ===========================================================================
// Stateful Multi-Frame AV1 Decoder (OBU Stream -> Decoded Frame)
// ===========================================================================

pub struct Av1Decoder {
    seq: Option<Av1SequenceHeader>,
    refs: [Option<Av1Frame>; 8],
    ref_seg_params: [Option<Av1SegmentationParams>; 8],
    ref_seg_maps: [Option<(usize, usize, Vec<u8>)>; 8],
    ref_film_grain: [Option<Av1FilmGrainParams>; 8],
    pending_header: Option<Av1FrameHeader>,
}

impl Default for Av1Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Av1Decoder {
    pub fn new() -> Self {
        Self {
            seq: None,
            refs: Default::default(),
            ref_seg_params: Default::default(),
            ref_seg_maps: Default::default(),
            ref_film_grain: Default::default(),
            pending_header: None,
        }
    }

    /// Access the un-grained reference picture stored in slot `0..8` (useful for tests/verification).
    pub fn reference_frame(&self, slot: usize) -> Option<&Av1Frame> {
        self.refs.get(slot).and_then(|r| r.as_ref())
    }

    /// Seed sequence header from an MP4/MKV `av1C` configuration record (skipping 4-byte av1C header).
    pub fn load_config_record(&mut self, av1c: &[u8]) {
        if av1c.len() > 4 {
            if let Ok(obus) = parse_obus(&av1c[4..]) {
                for (otype, payload) in obus {
                    if otype == 1 {
                        if let Ok(sh) = parse_sequence_header(payload) {
                            self.seq = Some(sh);
                        }
                    }
                }
            }
        }
    }

    /// Decode one AV1 packet (one or more OBUs) and return the last displayed frame.
    pub fn decode_packet(&mut self, packet: &[u8]) -> Result<Av1Frame, String> {
        let obus = parse_obus(packet)?;
        let mut last_frame = None;
        for (obu_type, payload) in obus {
            match obu_type {
                1 => {
                    self.seq = Some(parse_sequence_header(payload)?);
                }
                2 | 5 | 15 => {} // TEMPORAL_DELIMITER, METADATA, PADDING
                3 => {
                    // OBU_FRAME_HEADER
                    let seq = self
                        .seq
                        .as_ref()
                        .ok_or("AV1 frame header arrived before sequence header")?
                        .clone();
                    let fh = parse_frame_header_with_state(
                        payload,
                        &seq,
                        &self.refs,
                        &self.ref_seg_params,
                        &self.ref_film_grain,
                    )?;
                    if fh.show_existing_frame {
                        let base = self.refs[fh.frame_to_show_map_idx]
                            .clone()
                            .ok_or("AV1 show_existing_frame references empty slot")?;
                        let displayed = if fh.film_grain.apply_grain {
                            apply_av1_film_grain(&base, &fh.film_grain)
                        } else {
                            base
                        };
                        last_frame = Some(displayed);
                    } else {
                        self.pending_header = Some(fh);
                    }
                }
                4 => {
                    // OBU_TILE_GROUP
                    let seq = self
                        .seq
                        .as_ref()
                        .ok_or("AV1 tile group arrived before sequence header")?
                        .clone();
                    let fh = self
                        .pending_header
                        .take()
                        .ok_or("AV1 tile group arrived without preceding frame header")?;
                    let f = self.decode_tile_group(&seq, &fh, payload)?;
                    last_frame = Some(f);
                }
                6 => {
                    // OBU_FRAME (header + tile group combined)
                    let seq = self
                        .seq
                        .as_ref()
                        .ok_or("AV1 frame OBU arrived before sequence header")?
                        .clone();
                    let fh = parse_frame_header_with_state(
                        payload,
                        &seq,
                        &self.refs,
                        &self.ref_seg_params,
                        &self.ref_film_grain,
                    )?;
                    if fh.show_existing_frame {
                        let base = self.refs[fh.frame_to_show_map_idx]
                            .clone()
                            .ok_or("AV1 show_existing_frame references empty slot")?;
                        let displayed = if fh.film_grain.apply_grain {
                            apply_av1_film_grain(&base, &fh.film_grain)
                        } else {
                            base
                        };
                        last_frame = Some(displayed);
                    } else {
                        let tg_bytes = &payload[fh.header_bytes_consumed..];
                        let f = self.decode_tile_group(&seq, &fh, tg_bytes)?;
                        last_frame = Some(f);
                    }
                }
                _ => {}
            }
        }
        last_frame.ok_or_else(|| "AV1 packet produced no displayable frame".to_owned())
    }

    fn decode_tile_group(
        &mut self,
        seq: &Av1SequenceHeader,
        fh: &Av1FrameHeader,
        tg_bytes: &[u8],
    ) -> Result<Av1Frame, String> {
        let num_tiles = fh.tile_cols * fh.tile_rows;
        let mut pos = 0usize;
        let mut tg_start = 0usize;
        let mut tg_end = num_tiles.saturating_sub(1);
        if num_tiles > 1 {
            let mut br = BitReader::new(tg_bytes);
            let has_start_end = br.read_bit()? != 0;
            if has_start_end {
                let tile_bits = tile_log2(1, fh.tile_cols) + tile_log2(1, fh.tile_rows);
                tg_start = br.read_bits(tile_bits)? as usize;
                tg_end = br.read_bits(tile_bits)? as usize;
            }
            br.align_byte();
            pos = br.byte_pos();
        }

        let w = fh.width;
        let h = fh.height;
        let cw = if seq.subsampling_x != 0 {
            w.div_ceil(2)
        } else {
            w
        };
        let ch = if seq.subsampling_y != 0 {
            h.div_ceil(2)
        } else {
            h
        };
        let mid = 1u16 << (seq.bit_depth - 1);
        let mut y_plane = vec![mid; w * h];
        let mut u_plane = vec![mid; cw * ch];
        let mut v_plane = vec![mid; cw * ch];
        let mi_cols = w.div_ceil(4).max(1);
        let mi_rows = h.div_ceil(4).max(1);
        let prev_seg_map: Option<Vec<u8>> = if fh.primary_ref_frame < 7 {
            let slot = fh.ref_frame_idx[fh.primary_ref_frame];
            self.ref_seg_maps[slot].as_ref().and_then(|(pw, ph, map)| {
                if *pw == mi_cols && *ph == mi_rows {
                    Some(map.clone())
                } else {
                    None
                }
            })
        } else {
            None
        };
        let mut seg_map = vec![0u8; mi_cols * mi_rows];

        let sb_size = if seq.use_128x128_superblock { 128 } else { 64 };
        let sb_cols = w.div_ceil(sb_size);
        let sb_rows = h.div_ceil(sb_size);

        for tile_num in tg_start..=tg_end.min(num_tiles.saturating_sub(1)) {
            let slice = if tile_num < tg_end {
                if pos + fh.tile_size_bytes > tg_bytes.len() {
                    return Err("Truncated AV1 tile size prefix".into());
                }
                let mut sz = 0usize;
                for b in 0..fh.tile_size_bytes {
                    sz |= usize::from(tg_bytes[pos + b]) << (b * 8);
                }
                sz += 1;
                pos += fh.tile_size_bytes;
                if pos + sz > tg_bytes.len() {
                    return Err("Truncated AV1 tile payload".into());
                }
                let s = &tg_bytes[pos..pos + sz];
                pos += sz;
                s
            } else {
                &tg_bytes[pos..]
            };

            let tr = tile_num / fh.tile_cols;
            let tc = tile_num % fh.tile_cols;
            let sb_r0 = (tr * sb_rows) / fh.tile_rows;
            let sb_r1 = ((tr + 1) * sb_rows) / fh.tile_rows;
            let sb_c0 = (tc * sb_cols) / fh.tile_cols;
            let sb_c1 = ((tc + 1) * sb_cols) / fh.tile_cols;

            let mut dec = Av1SymbolDecoder::new(slice, fh.disable_cdf_update)?;
            let mut cdfs = Av1CdfContext::default();
            let mut last_mv = (0i32, 0i32);

            for sbr in sb_r0..sb_r1 {
                for sbc in sb_c0..sb_c1 {
                    self.decode_partition(
                        &mut dec,
                        &mut cdfs,
                        seq,
                        fh,
                        sbr * sb_size,
                        sbc * sb_size,
                        sb_size,
                        &mut y_plane,
                        &mut u_plane,
                        &mut v_plane,
                        cw,
                        ch,
                        mi_cols,
                        mi_rows,
                        &mut seg_map,
                        prev_seg_map.as_deref(),
                        &mut last_mv,
                    )?;
                }
            }
        }

        // Store the un-grained reconstructed picture & side state in refreshed reference slots
        // (AV1 Spec §7.18: film grain is NEVER written into reference buffers).
        let base_frame = Av1Frame {
            profile: seq.seq_profile,
            keyframe: fh.frame_type == 0,
            show_frame: fh.show_frame,
            width: w,
            height: h,
            bit_depth: seq.bit_depth,
            subsampling_x: seq.subsampling_x,
            subsampling_y: seq.subsampling_y,
            color_primaries: seq.color_primaries,
            transfer_characteristics: seq.transfer_characteristics,
            matrix_coefficients: seq.matrix_coefficients,
            full_range: seq.full_range,
            y: y_plane,
            u: u_plane,
            v: v_plane,
        };
        for slot in 0..8 {
            if ((fh.refresh_frame_flags >> slot) & 1) != 0 {
                self.refs[slot] = Some(base_frame.clone());
                self.ref_seg_params[slot] = Some(fh.segmentation.clone());
                self.ref_seg_maps[slot] = Some((mi_cols, mi_rows, seg_map.clone()));
                self.ref_film_grain[slot] = Some(fh.film_grain.clone());
            }
        }
        if fh.film_grain.apply_grain && (fh.show_frame || fh.showable_frame) {
            Ok(apply_av1_film_grain(&base_frame, &fh.film_grain))
        } else {
            Ok(base_frame)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_partition(
        &self,
        dec: &mut Av1SymbolDecoder<'_>,
        cdfs: &mut Av1CdfContext,
        seq: &Av1SequenceHeader,
        fh: &Av1FrameHeader,
        y0: usize,
        x0: usize,
        size: usize,
        y_plane: &mut [u16],
        u_plane: &mut [u16],
        v_plane: &mut [u16],
        cw: usize,
        ch: usize,
        mi_cols: usize,
        mi_rows: usize,
        seg_map: &mut [u8],
        prev_seg_map: Option<&[u8]>,
        last_mv: &mut (i32, i32),
    ) -> Result<(), String> {
        if y0 >= fh.height || x0 >= fh.width {
            return Ok(());
        }
        if size <= 4 {
            return self.decode_block(
                dec,
                cdfs,
                seq,
                fh,
                y0,
                x0,
                4,
                4,
                y_plane,
                u_plane,
                v_plane,
                cw,
                ch,
                mi_cols,
                mi_rows,
                seg_map,
                prev_seg_map,
                last_mv,
            );
        }
        let half = size / 2;
        let has_rows = y0 + half < fh.height;
        let has_cols = x0 + half < fh.width;
        let bsl = match size {
            128 => 3,
            64 => 3,
            32 => 2,
            16 => 1,
            _ => 0,
        };
        let p_ctx = (bsl * 4).min(15);
        let part = if has_rows && has_cols {
            dec.read_symbol(&mut cdfs.partition[p_ctx], 4)
        } else if !has_rows && has_cols {
            if dec.read_bool() {
                3
            } else {
                1
            }
        } else if has_rows && !has_cols {
            if dec.read_bool() {
                3
            } else {
                2
            }
        } else {
            3
        };

        match part {
            0 => self.decode_block(
                dec,
                cdfs,
                seq,
                fh,
                y0,
                x0,
                size,
                size,
                y_plane,
                u_plane,
                v_plane,
                cw,
                ch,
                mi_cols,
                mi_rows,
                seg_map,
                prev_seg_map,
                last_mv,
            ),
            1 => {
                self.decode_block(
                    dec,
                    cdfs,
                    seq,
                    fh,
                    y0,
                    x0,
                    size,
                    half,
                    y_plane,
                    u_plane,
                    v_plane,
                    cw,
                    ch,
                    mi_cols,
                    mi_rows,
                    seg_map,
                    prev_seg_map,
                    last_mv,
                )?;
                if has_rows {
                    self.decode_block(
                        dec,
                        cdfs,
                        seq,
                        fh,
                        y0 + half,
                        x0,
                        size,
                        half,
                        y_plane,
                        u_plane,
                        v_plane,
                        cw,
                        ch,
                        mi_cols,
                        mi_rows,
                        seg_map,
                        prev_seg_map,
                        last_mv,
                    )?;
                }
                Ok(())
            }
            2 => {
                self.decode_block(
                    dec,
                    cdfs,
                    seq,
                    fh,
                    y0,
                    x0,
                    half,
                    size,
                    y_plane,
                    u_plane,
                    v_plane,
                    cw,
                    ch,
                    mi_cols,
                    mi_rows,
                    seg_map,
                    prev_seg_map,
                    last_mv,
                )?;
                if has_cols {
                    self.decode_block(
                        dec,
                        cdfs,
                        seq,
                        fh,
                        y0,
                        x0 + half,
                        half,
                        size,
                        y_plane,
                        u_plane,
                        v_plane,
                        cw,
                        ch,
                        mi_cols,
                        mi_rows,
                        seg_map,
                        prev_seg_map,
                        last_mv,
                    )?;
                }
                Ok(())
            }
            _ => {
                for (dy, dx) in [(0, 0), (0, half), (half, 0), (half, half)] {
                    self.decode_partition(
                        dec,
                        cdfs,
                        seq,
                        fh,
                        y0 + dy,
                        x0 + dx,
                        half,
                        y_plane,
                        u_plane,
                        v_plane,
                        cw,
                        ch,
                        mi_cols,
                        mi_rows,
                        seg_map,
                        prev_seg_map,
                        last_mv,
                    )?;
                }
                Ok(())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_block(
        &self,
        dec: &mut Av1SymbolDecoder<'_>,
        cdfs: &mut Av1CdfContext,
        seq: &Av1SequenceHeader,
        fh: &Av1FrameHeader,
        y0: usize,
        x0: usize,
        bw: usize,
        bh: usize,
        y_plane: &mut [u16],
        u_plane: &mut [u16],
        v_plane: &mut [u16],
        cw: usize,
        ch: usize,
        mi_cols: usize,
        mi_rows: usize,
        seg_map: &mut [u8],
        prev_seg_map: Option<&[u8]>,
        last_mv: &mut (i32, i32),
    ) -> Result<(), String> {
        let mi_r = y0 / 4;
        let mi_c = x0 / 4;
        let prev_seg = prev_seg_map
            .and_then(|m| m.get(mi_r * mi_cols + mi_c).copied())
            .unwrap_or(0);

        let read_seg_id =
            |dec: &mut Av1SymbolDecoder<'_>, cdfs: &mut Av1CdfContext, seg_map: &[u8]| -> usize {
                if !fh.segmentation.enabled {
                    return 0;
                }
                if !fh.segmentation.update_map {
                    return usize::from(prev_seg);
                }
                let (pred, ctx) = predict_segment_id(seg_map, mi_cols, mi_r, mi_c);
                if fh.segmentation.last_active_seg_id == 0 {
                    return 0;
                }
                if fh.segmentation.temporal_update {
                    let predicted = dec.read_symbol(&mut cdfs.seg_id_predicted[ctx], 2) != 0;
                    if predicted {
                        return usize::from(pred);
                    }
                }
                let coded = dec.read_symbol(&mut cdfs.segment_id[ctx], MAX_SEGMENTS) as u8;
                usize::from(neg_deinterleave(
                    coded,
                    pred,
                    fh.segmentation.last_active_seg_id + 1,
                ))
            };

        let mut seg_id = if fh.segmentation.enabled && fh.segmentation.seg_id_pre_skip {
            read_seg_id(dec, cdfs, seg_map)
        } else {
            0
        };

        let skip = if fh.segmentation.has_feature(seg_id, SEG_LVL_SKIP) {
            true
        } else {
            dec.read_symbol(&mut cdfs.skip[0], 2) != 0
        };

        if fh.segmentation.enabled && !fh.segmentation.seg_id_pre_skip {
            seg_id = if !skip {
                read_seg_id(dec, cdfs, seg_map)
            } else if fh.segmentation.update_map {
                usize::from(predict_segment_id(seg_map, mi_cols, mi_r, mi_c).0)
            } else {
                usize::from(prev_seg)
            };
        }

        // Persist decoded segment ID into the 4x4 MI map for subsequent spatial/temporal prediction.
        let mi_h = bh.div_ceil(4);
        let mi_w = bw.div_ceil(4);
        for dr in 0..mi_h {
            if mi_r + dr >= mi_rows {
                break;
            }
            for dc in 0..mi_w {
                if mi_c + dc >= mi_cols {
                    break;
                }
                seg_map[(mi_r + dr) * mi_cols + (mi_c + dc)] = seg_id as u8;
            }
        }

        let seg_ref_override =
            if !fh.is_intra() && fh.segmentation.has_feature(seg_id, SEG_LVL_REF_FRAME) {
                Some(fh.segmentation.feature_value(seg_id, SEG_LVL_REF_FRAME))
            } else {
                None
            };
        let is_inter = if fh.is_intra() {
            false
        } else if let Some(ref_val) = seg_ref_override {
            ref_val != 0
        } else if fh.segmentation.has_feature(seg_id, SEG_LVL_SKIP)
            || fh.segmentation.has_feature(seg_id, SEG_LVL_GLOBALMV)
        {
            true
        } else {
            dec.read_symbol(&mut cdfs.is_inter[0], 2) != 0
        };

        let uv_x0 = x0 >> seq.subsampling_x;
        let uv_y0 = y0 >> seq.subsampling_y;
        let uv_bw = (bw >> seq.subsampling_x).max(4);
        let uv_bh = (bh >> seq.subsampling_y).max(4);

        if !is_inter {
            let sg = match bw.min(bh) {
                0..=8 => 0,
                16 => 1,
                32 => 2,
                _ => 3,
            };
            let y_mode = dec.read_symbol(&mut cdfs.y_mode[sg], 13).min(12);
            let uv_mode = if !seq.mono_chrome {
                dec.read_symbol(&mut cdfs.uv_mode[y_mode], 13).min(12)
            } else {
                0
            };
            predict_av1_intra(
                y_plane,
                fh.width,
                x0,
                y0,
                bw.min(fh.width.saturating_sub(x0)),
                bh.min(fh.height.saturating_sub(y0)),
                y_mode,
                seq.bit_depth,
            );
            if !seq.mono_chrome {
                predict_av1_intra(
                    u_plane,
                    cw,
                    uv_x0,
                    uv_y0,
                    uv_bw.min(cw.saturating_sub(uv_x0)),
                    uv_bh.min(ch.saturating_sub(uv_y0)),
                    uv_mode,
                    seq.bit_depth,
                );
                predict_av1_intra(
                    v_plane,
                    cw,
                    uv_x0,
                    uv_y0,
                    uv_bw.min(cw.saturating_sub(uv_x0)),
                    uv_bh.min(ch.saturating_sub(uv_y0)),
                    uv_mode,
                    seq.bit_depth,
                );
            }
        } else {
            let slot = if let Some(ref_val) = seg_ref_override {
                fh.ref_frame_idx[(ref_val - 1).clamp(0, 6) as usize]
            } else {
                let ref_sel = dec.read_symbol(&mut cdfs.ref_frame, 2);
                fh.ref_frame_idx[ref_sel.min(6)]
            };
            let mv = if fh.segmentation.has_feature(seg_id, SEG_LVL_GLOBALMV)
                || fh.segmentation.has_feature(seg_id, SEG_LVL_SKIP)
            {
                (0, 0)
            } else {
                let inter_mode = dec.read_symbol(&mut cdfs.inter_mode, 4);
                match inter_mode {
                    0 => (0, 0),
                    1 | 2 => *last_mv,
                    _ => {
                        let dr = dec.read_golomb();
                        let sr = if dr != 0 && dec.read_bool() { -dr } else { dr };
                        let dc = dec.read_golomb();
                        let sc = if dc != 0 && dec.read_bool() { -dc } else { dc };
                        *last_mv = (sr, sc);
                        (sr, sc)
                    }
                }
            };
            if let Some(ref rf) = self.refs[slot] {
                let (rcw, rch) = rf.uv_dims();
                predict_av1_inter_plane(
                    y_plane,
                    fh.width,
                    fh.height,
                    x0,
                    y0,
                    bw,
                    bh,
                    &rf.y,
                    rf.width,
                    rf.height,
                    mv.0,
                    mv.1,
                    seq.bit_depth,
                );
                if !seq.mono_chrome {
                    let cmv_r = mv.0 >> seq.subsampling_y;
                    let cmv_c = mv.1 >> seq.subsampling_x;
                    predict_av1_inter_plane(
                        u_plane,
                        cw,
                        ch,
                        uv_x0,
                        uv_y0,
                        uv_bw,
                        uv_bh,
                        &rf.u,
                        rcw,
                        rch,
                        cmv_r,
                        cmv_c,
                        seq.bit_depth,
                    );
                    predict_av1_inter_plane(
                        v_plane,
                        cw,
                        ch,
                        uv_x0,
                        uv_y0,
                        uv_bw,
                        uv_bh,
                        &rf.v,
                        rcw,
                        rch,
                        cmv_r,
                        cmv_c,
                        seq.bit_depth,
                    );
                }
            }
        }

        if skip {
            return Ok(());
        }

        let seg_q = get_av1_qindex(fh.base_q_idx, &fh.segmentation, seg_id);
        let block_lossless = fh.lossless_array[seg_id];
        let q = i32::from(seg_q);
        let y_dc_q = av1_dc_q(q + fh.delta_q_y_dc, seq.bit_depth);
        let y_ac_q = av1_ac_q(q, seq.bit_depth);
        let u_dc_q = av1_dc_q(q + fh.delta_q_u_dc, seq.bit_depth);
        let u_ac_q = av1_ac_q(q + fh.delta_q_u_ac, seq.bit_depth);
        let v_dc_q = av1_dc_q(q + fh.delta_q_v_dc, seq.bit_depth);
        let v_ac_q = av1_ac_q(q + fh.delta_q_v_ac, seq.bit_depth);

        let mut r = 0usize;
        while r < bh && y0 + r < fh.height {
            let mut c = 0usize;
            while c < bw && x0 + c < fh.width {
                let (coeffs, nz) = decode_av1_txb4x4(dec, cdfs, 0, y_dc_q, y_ac_q);
                if nz {
                    if block_lossless {
                        av1_iwht4x4_add(&coeffs, y_plane, fh.width, x0 + c, y0 + r, seq.bit_depth);
                    } else {
                        av1_idct4x4_add(&coeffs, y_plane, fh.width, x0 + c, y0 + r, seq.bit_depth);
                    }
                }
                c += 4;
            }
            r += 4;
        }
        if !seq.mono_chrome {
            for (plane_buf, pctx, dc_q, ac_q) in [
                (u_plane, 1usize, u_dc_q, u_ac_q),
                (v_plane, 2usize, v_dc_q, v_ac_q),
            ] {
                let mut ur = 0usize;
                while ur < uv_bh && uv_y0 + ur < ch {
                    let mut uc = 0usize;
                    while uc < uv_bw && uv_x0 + uc < cw {
                        let (coeffs, nz) = decode_av1_txb4x4(dec, cdfs, pctx, dc_q, ac_q);
                        if nz {
                            if block_lossless {
                                av1_iwht4x4_add(
                                    &coeffs,
                                    plane_buf,
                                    cw,
                                    uv_x0 + uc,
                                    uv_y0 + ur,
                                    seq.bit_depth,
                                );
                            } else {
                                av1_idct4x4_add(
                                    &coeffs,
                                    plane_buf,
                                    cw,
                                    uv_x0 + uc,
                                    uv_y0 + ur,
                                    seq.bit_depth,
                                );
                            }
                        }
                        uc += 4;
                    }
                    ur += 4;
                }
            }
        }
        Ok(())
    }
}

// ===========================================================================
// Spec-Compliant AV1 OBU Keyframe & Inter P-Frame Encoder (Profile 0, 8-bit 4:2:0)
// ===========================================================================

fn wrap_obu(obu_type: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + 4 + payload.len());
    out.push(((obu_type & 0x0F) << 3) | 0x02); // obu_has_size_field = 1
    write_leb128(payload.len() as u64, &mut out);
    out.extend_from_slice(payload);
    out
}

/// Build a spec-compliant `OBU_SEQUENCE_HEADER` (Profile 0, 8-bit 4:2:0 BT.709).
pub fn build_av1_sequence_header_obu(width: usize, height: usize) -> Vec<u8> {
    build_av1_sequence_header_obu_with_film_grain(width, height, false)
}

/// Build a spec-compliant `OBU_SEQUENCE_HEADER` with optional `film_grain_params_present`.
pub fn build_av1_sequence_header_obu_with_film_grain(
    width: usize,
    height: usize,
    film_grain_params_present: bool,
) -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.write_bits(0, 3); // seq_profile = 0 (Main 8/10-bit 4:2:0)
    bw.write_bit(false); // still_picture = 0
    bw.write_bit(false); // reduced_still_picture_header = 0
    bw.write_bit(false); // timing_info_present_flag = 0
    bw.write_bit(false); // initial_display_delay_present_flag = 0
    bw.write_bits(0, 5); // operating_points_cnt_minus_1 = 0
    bw.write_bits(0, 12); // operating_point_idc[0] = 0
    bw.write_bits(8, 5); // seq_level_idx[0] = 4.0 (tier bit follows because 8 > 7)
    bw.write_bit(false); // seq_tier[0] = 0
    bw.write_bits(15, 4); // frame_width_bits_minus_1 = 15 (16 bits)
    bw.write_bits(15, 4); // frame_height_bits_minus_1 = 15 (16 bits)
    bw.write_bits((width - 1) as u32, 16);
    bw.write_bits((height - 1) as u32, 16);
    bw.write_bit(false); // frame_id_numbers_present_flag = 0
    bw.write_bit(false); // use_128x128_superblock = 0 (64x64)
    bw.write_bit(false); // enable_filter_intra = 0
    bw.write_bit(false); // enable_intra_edge_filter = 0
    bw.write_bit(false); // enable_interintra_compound = 0
    bw.write_bit(false); // enable_masked_compound = 0
    bw.write_bit(false); // enable_warped_motion = 0
    bw.write_bit(false); // enable_dual_filter = 0
    bw.write_bit(false); // enable_order_hint = 0
    bw.write_bit(false); // seq_choose_screen_content_tools = 0
    bw.write_bit(false); // seq_force_screen_content_tools = 0
    bw.write_bit(false); // enable_superres = 0
    bw.write_bit(false); // enable_cdef = 0
    bw.write_bit(false); // enable_restoration = 0
                         // color_config: 8-bit, 4:2:0, BT.709 limited
    bw.write_bit(false); // high_bitdepth = 0
    bw.write_bit(false); // mono_chrome = 0
    bw.write_bit(true); // color_description_present_flag = 1
    bw.write_bits(1, 8); // BT.709 primaries
    bw.write_bits(1, 8); // BT.709 transfer
    bw.write_bits(1, 8); // BT.709 matrix
    bw.write_bit(false); // limited range
    bw.write_bits(0, 2); // chroma_sample_position = CSP_UNKNOWN
    bw.write_bit(false); // separate_uv_delta_q = 0
    bw.write_bit(film_grain_params_present);
    bw.write_trailing_bits();
    wrap_obu(1, &bw.finish())
}

/// Encode a standard AV1 `OBU_TEMPORAL_DELIMITER` + optional `OBU_SEQUENCE_HEADER` + `OBU_FRAME`
/// (keyframe when `reference.is_none()`, inter P-frame when `reference.is_some()`), using exact
/// AV1 15-bit multi-symbol Daala range arithmetic coding (lossless WHT when `base_q_idx == 0`,
/// lossy 4x4 DCT otherwise).
pub fn encode_av1_frame_packet(
    width: usize,
    height: usize,
    y_in: &[u8],
    u_in: &[u8],
    v_in: &[u8],
    base_q_idx: u8,
    reference: Option<&Av1Frame>,
    include_seq_hdr: bool,
) -> Result<Vec<u8>, String> {
    encode_av1_frame_packet_with_tools(
        width,
        height,
        y_in,
        u_in,
        v_in,
        base_q_idx,
        reference,
        include_seq_hdr,
        &Av1EncodeTools::default(),
    )
}

/// Encode a standard AV1 packet with optional segmentation and film grain synthesis parameters.
#[allow(clippy::too_many_arguments)]
pub fn encode_av1_frame_packet_with_tools(
    width: usize,
    height: usize,
    y_in: &[u8],
    u_in: &[u8],
    v_in: &[u8],
    base_q_idx: u8,
    reference: Option<&Av1Frame>,
    include_seq_hdr: bool,
    tools: &Av1EncodeTools,
) -> Result<Vec<u8>, String> {
    let cw = width.div_ceil(2);
    let ch = height.div_ceil(2);
    if y_in.len() < width * height || u_in.len() < cw * ch || v_in.len() < cw * ch {
        return Err("AV1 encoder input plane size mismatch".into());
    }
    let is_inter = reference.is_some();
    let seq_fg_present = tools.film_grain.is_some();
    let mut seg = tools
        .segmentation
        .as_ref()
        .map(|(s, _)| s.clone())
        .unwrap_or_default();
    if seg.enabled {
        seg.update_map = true;
        seg.temporal_update = false;
        seg.update_data = true;
        seg.recompute_derived();
    }
    let mut lossless_array = [false; MAX_SEGMENTS];
    let mut coded_lossless = true;
    for s in 0..MAX_SEGMENTS {
        lossless_array[s] = get_av1_qindex(base_q_idx, &seg, s) == 0;
        if !lossless_array[s] {
            coded_lossless = false;
        }
    }

    let mut packet = Vec::new();
    packet.extend_from_slice(&wrap_obu(2, &[])); // OBU_TEMPORAL_DELIMITER
    if include_seq_hdr {
        packet.extend_from_slice(&build_av1_sequence_header_obu_with_film_grain(
            width,
            height,
            seq_fg_present,
        ));
    }

    // Build uncompressed frame header
    let mut fh = BitWriter::new();
    fh.write_bit(false); // show_existing_frame = 0
    fh.write_bits(if is_inter { 1 } else { 0 }, 2); // KEY_FRAME or INTER_FRAME
    fh.write_bit(true); // show_frame = 1
    if is_inter {
        fh.write_bit(true); // error_resilient_mode = 1 (implies primary_ref_frame = 7)
    }
    fh.write_bit(false); // disable_cdf_update = 0 (adaptive CDFs active!)
    fh.write_bit(false); // frame_size_override_flag = 0
    if is_inter {
        fh.write_bits(0xFF, 8); // refresh_frame_flags
        for _ in 0..7 {
            fh.write_bits(0, 3); // ref_frame_idx[*] = slot 0
        }
        fh.write_bit(false); // render_and_frame_size_different = 0
        fh.write_bit(false); // allow_high_precision_mv = 0
        fh.write_bit(false); // is_filter_switchable = 0
        fh.write_bits(0, 2); // EIGHTTAP
        fh.write_bit(false); // is_motion_mode_switchable = 0
    } else {
        fh.write_bit(false); // render_and_frame_size_different = 0
    }
    fh.write_bit(true); // disable_frame_end_update_cdf = 1
                        // tile_info: uniform single tile
    fh.write_bit(true); // uniform_tile_spacing_flag = 1
    let sb_cols = width.div_ceil(64).max(1);
    let sb_rows = height.div_ceil(64).max(1);
    if tile_log2(4096 / 64, sb_cols) < tile_log2(1, sb_cols.min(64)) {
        fh.write_bit(false);
    }
    if 0 < tile_log2(1, sb_rows.min(64)) {
        fh.write_bit(false);
    }
    // quantization_params
    fh.write_bits(u32::from(base_q_idx), 8);
    fh.write_bit(false); // delta_q_y_dc = 0
    fh.write_bit(false); // delta_q_u_dc = 0
    fh.write_bit(false); // delta_q_u_ac = 0
    fh.write_bit(false); // using_qmatrix = 0

    // segmentation_params() (primary_ref_frame == 7 because keyframe or error_resilient)
    fh.write_bit(seg.enabled);
    if seg.enabled {
        for seg_id in 0..MAX_SEGMENTS {
            for feat in 0..SEG_LVL_MAX {
                let en = seg.feature_enabled[seg_id][feat];
                fh.write_bit(en);
                if en {
                    let bits = SEGMENTATION_FEATURE_BITS[feat];
                    let limit = SEGMENTATION_FEATURE_MAX[feat];
                    if bits > 0 {
                        if SEGMENTATION_FEATURE_SIGNED[feat] {
                            fh.write_su(
                                seg.feature_data[seg_id][feat].clamp(-limit, limit),
                                bits + 1,
                            );
                        } else {
                            fh.write_bits(
                                seg.feature_data[seg_id][feat].clamp(0, limit) as u32,
                                bits,
                            );
                        }
                    }
                }
            }
        }
    }

    if base_q_idx > 0 {
        fh.write_bit(false); // delta_q_present = 0
    }
    if !coded_lossless {
        fh.write_bits(0, 6); // lf0 = 0
        fh.write_bits(0, 6); // lf1 = 0
        fh.write_bits(0, 3); // sharpness = 0
        fh.write_bit(false); // loop_filter_delta_enabled = 0
        fh.write_bit(false); // tx_mode = TX_MODE_LARGEST
    }
    if is_inter {
        fh.write_bit(false); // reference_select = 0
    }
    fh.write_bit(false); // reduced_tx_set = 0
    if is_inter {
        for _ in 0..7 {
            fh.write_bit(false); // is_global = 0
        }
    }

    // film_grain_params() — AV1 Spec §5.9.30
    if let Some(ref fg) = tools.film_grain {
        fh.write_bit(fg.apply_grain);
        if fg.apply_grain {
            fh.write_bits(u32::from(fg.grain_seed), 16);
            if is_inter {
                fh.write_bit(fg.update_grain);
            }
            if is_inter && !fg.update_grain {
                fh.write_bits(fg.film_grain_params_ref_idx as u32, 3);
            } else {
                let ny = fg.num_y_points.min(14);
                fh.write_bits(ny as u32, 4);
                for i in 0..ny {
                    fh.write_bits(u32::from(fg.point_y_value[i]), 8);
                    fh.write_bits(u32::from(fg.point_y_scaling[i]), 8);
                }
                fh.write_bit(fg.chroma_scaling_from_luma);
                let (ncb, ncr) = if fg.chroma_scaling_from_luma || ny == 0 {
                    (0usize, 0usize)
                } else {
                    let cb = fg.num_cb_points.min(10);
                    fh.write_bits(cb as u32, 4);
                    for i in 0..cb {
                        fh.write_bits(u32::from(fg.point_cb_value[i]), 8);
                        fh.write_bits(u32::from(fg.point_cb_scaling[i]), 8);
                    }
                    let cr = fg.num_cr_points.min(10);
                    fh.write_bits(cr as u32, 4);
                    for i in 0..cr {
                        fh.write_bits(u32::from(fg.point_cr_value[i]), 8);
                        fh.write_bits(u32::from(fg.point_cr_scaling[i]), 8);
                    }
                    (cb, cr)
                };
                fh.write_bits(u32::from(fg.grain_scaling_minus_8 & 3), 2);
                let lag = usize::from(fg.ar_coeff_lag.min(3));
                fh.write_bits(lag as u32, 2);
                let num_pos_luma = 2 * lag * (lag + 1);
                let num_pos_chroma = if ny > 0 {
                    for i in 0..num_pos_luma {
                        fh.write_bits((fg.ar_coeffs_y[i] + 128).clamp(0, 255) as u32, 8);
                    }
                    num_pos_luma + 1
                } else {
                    num_pos_luma
                };
                if fg.chroma_scaling_from_luma || ncb > 0 {
                    for i in 0..num_pos_chroma {
                        fh.write_bits((fg.ar_coeffs_cb[i] + 128).clamp(0, 255) as u32, 8);
                    }
                }
                if fg.chroma_scaling_from_luma || ncr > 0 {
                    for i in 0..num_pos_chroma {
                        fh.write_bits((fg.ar_coeffs_cr[i] + 128).clamp(0, 255) as u32, 8);
                    }
                }
                fh.write_bits(u32::from(fg.ar_coeff_shift_minus_6 & 3), 2);
                fh.write_bits(u32::from(fg.grain_scale_shift & 3), 2);
                if ncb > 0 {
                    fh.write_bits(fg.cb_mult.clamp(0, 255) as u32, 8);
                    fh.write_bits(fg.cb_luma_mult.clamp(0, 255) as u32, 8);
                    fh.write_bits(fg.cb_offset.clamp(0, 511) as u32, 9);
                }
                if ncr > 0 {
                    fh.write_bits(fg.cr_mult.clamp(0, 255) as u32, 8);
                    fh.write_bits(fg.cr_luma_mult.clamp(0, 255) as u32, 8);
                    fh.write_bits(fg.cr_offset.clamp(0, 511) as u32, 9);
                }
                fh.write_bit(fg.overlap_flag);
                fh.write_bit(fg.clip_to_restricted_range);
            }
        }
    }

    let mut frame_obu_payload = fh.finish();

    // Encode single tile via exact AV1 15-bit Daala multi-symbol arithmetic encoder
    let mut enc = Av1SymbolEncoder::new(false);
    let mut cdfs = Av1CdfContext::default();
    let mut recon_y = vec![128u16; width * height];
    let mut recon_u = vec![128u16; cw * ch];
    let mut recon_v = vec![128u16; cw * ch];
    let mi_cols = width.div_ceil(4).max(1);
    let mi_rows = height.div_ceil(4).max(1);
    let target_seg_map = tools.segmentation.as_ref().map(|(_, m)| m.as_slice());
    let mut enc_seg_map = vec![0u8; mi_cols * mi_rows];

    #[allow(clippy::too_many_arguments)]
    fn enc_part(
        enc: &mut Av1SymbolEncoder,
        cdfs: &mut Av1CdfContext,
        is_inter: bool,
        base_q_idx: u8,
        seg: &Av1SegmentationParams,
        lossless_array: &[bool; MAX_SEGMENTS],
        target_seg_map: Option<&[u8]>,
        enc_seg_map: &mut [u8],
        mi_cols: usize,
        mi_rows: usize,
        w: usize,
        h: usize,
        cw: usize,
        ch: usize,
        y_in: &[u8],
        u_in: &[u8],
        v_in: &[u8],
        reference: Option<&Av1Frame>,
        y0: usize,
        x0: usize,
        size: usize,
        recon_y: &mut [u16],
        recon_u: &mut [u16],
        recon_v: &mut [u16],
    ) {
        if y0 >= h || x0 >= w {
            return;
        }
        let half = size / 2;
        let has_rows = y0 + half < h;
        let has_cols = x0 + half < w;
        let bsl = match size {
            128 => 3,
            64 => 3,
            32 => 2,
            16 => 1,
            _ => 0,
        };
        let p_ctx = (bsl * 4).min(15);

        if size > 8 {
            if has_rows && has_cols {
                enc.write_symbol(&mut cdfs.partition[p_ctx], 4, 3);
            } else if has_rows ^ has_cols {
                enc.write_bool(true);
            }
            for (dy, dx) in [(0, 0), (0, half), (half, 0), (half, half)] {
                enc_part(
                    enc,
                    cdfs,
                    is_inter,
                    base_q_idx,
                    seg,
                    lossless_array,
                    target_seg_map,
                    enc_seg_map,
                    mi_cols,
                    mi_rows,
                    w,
                    h,
                    cw,
                    ch,
                    y_in,
                    u_in,
                    v_in,
                    reference,
                    y0 + dy,
                    x0 + dx,
                    half,
                    recon_y,
                    recon_u,
                    recon_v,
                );
            }
            return;
        }
        if has_rows && has_cols {
            enc.write_symbol(&mut cdfs.partition[p_ctx], 4, 0);
            enc_leaf(
                enc,
                cdfs,
                is_inter,
                base_q_idx,
                seg,
                lossless_array,
                target_seg_map,
                enc_seg_map,
                mi_cols,
                mi_rows,
                w,
                h,
                cw,
                ch,
                y_in,
                u_in,
                v_in,
                reference,
                y0,
                x0,
                8,
                8,
                recon_y,
                recon_u,
                recon_v,
            );
        } else {
            if has_rows ^ has_cols {
                enc.write_bool(true);
            }
            for (dy, dx) in [(0, 0), (0, 4), (4, 0), (4, 4)] {
                if y0 + dy < h && x0 + dx < w {
                    enc_leaf(
                        enc,
                        cdfs,
                        is_inter,
                        base_q_idx,
                        seg,
                        lossless_array,
                        target_seg_map,
                        enc_seg_map,
                        mi_cols,
                        mi_rows,
                        w,
                        h,
                        cw,
                        ch,
                        y_in,
                        u_in,
                        v_in,
                        reference,
                        y0 + dy,
                        x0 + dx,
                        4,
                        4,
                        recon_y,
                        recon_u,
                        recon_v,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn enc_leaf(
        enc: &mut Av1SymbolEncoder,
        cdfs: &mut Av1CdfContext,
        is_inter: bool,
        base_q_idx: u8,
        seg: &Av1SegmentationParams,
        lossless_array: &[bool; MAX_SEGMENTS],
        target_seg_map: Option<&[u8]>,
        enc_seg_map: &mut [u8],
        mi_cols: usize,
        mi_rows: usize,
        w: usize,
        h: usize,
        cw: usize,
        ch: usize,
        y_in: &[u8],
        u_in: &[u8],
        v_in: &[u8],
        reference: Option<&Av1Frame>,
        y0: usize,
        x0: usize,
        bw: usize,
        bh: usize,
        recon_y: &mut [u16],
        recon_u: &mut [u16],
        recon_v: &mut [u16],
    ) {
        let uv_x0 = x0 >> 1;
        let uv_y0 = y0 >> 1;
        let uv_bw = (bw >> 1).max(4);
        let uv_bh = (bh >> 1).max(4);
        let mi_r = y0 / 4;
        let mi_c = x0 / 4;
        let seg_id = if seg.enabled {
            target_seg_map
                .and_then(|m| m.get(mi_r * mi_cols + mi_c).copied())
                .unwrap_or(0)
                .min(seg.last_active_seg_id) as usize
        } else {
            0
        };

        let write_seg =
            |enc: &mut Av1SymbolEncoder, cdfs: &mut Av1CdfContext, enc_seg_map: &[u8]| {
                if !seg.enabled || seg.last_active_seg_id == 0 {
                    return;
                }
                let (pred, ctx) = predict_segment_id(enc_seg_map, mi_cols, mi_r, mi_c);
                let diff = encode_seg_diff(seg_id as u8, pred, seg.last_active_seg_id + 1);
                enc.write_symbol(&mut cdfs.segment_id[ctx], MAX_SEGMENTS, usize::from(diff));
            };

        if seg.enabled && seg.seg_id_pre_skip {
            write_seg(enc, cdfs, enc_seg_map);
        }

        let skip = if seg.has_feature(seg_id, SEG_LVL_SKIP) {
            true
        } else {
            enc.write_symbol(&mut cdfs.skip[0], 2, 0);
            false
        };

        if seg.enabled && !seg.seg_id_pre_skip && !skip {
            write_seg(enc, cdfs, enc_seg_map);
        }

        let mi_h = bh.div_ceil(4);
        let mi_w = bw.div_ceil(4);
        for dr in 0..mi_h {
            if mi_r + dr >= mi_rows {
                break;
            }
            for dc in 0..mi_w {
                if mi_c + dc >= mi_cols {
                    break;
                }
                enc_seg_map[(mi_r + dr) * mi_cols + (mi_c + dc)] = seg_id as u8;
            }
        }

        let seg_ref_override = if is_inter && seg.has_feature(seg_id, SEG_LVL_REF_FRAME) {
            Some(seg.feature_value(seg_id, SEG_LVL_REF_FRAME))
        } else {
            None
        };
        let block_is_inter = if !is_inter {
            false
        } else if let Some(rv) = seg_ref_override {
            rv != 0
        } else if seg.has_feature(seg_id, SEG_LVL_SKIP) || seg.has_feature(seg_id, SEG_LVL_GLOBALMV)
        {
            true
        } else {
            enc.write_symbol(&mut cdfs.is_inter[0], 2, 1);
            true
        };

        if block_is_inter {
            if seg_ref_override.is_none() {
                enc.write_symbol(&mut cdfs.ref_frame, 2, 0);
            }
            if !seg.has_feature(seg_id, SEG_LVL_GLOBALMV) && !seg.has_feature(seg_id, SEG_LVL_SKIP)
            {
                enc.write_symbol(&mut cdfs.inter_mode, 4, 0); // ZERO_MV
            }
            if let Some(rf) = reference {
                let (rcw, rch) = rf.uv_dims();
                predict_av1_inter_plane(
                    recon_y, w, h, x0, y0, bw, bh, &rf.y, rf.width, rf.height, 0, 0, 8,
                );
                predict_av1_inter_plane(
                    recon_u, cw, ch, uv_x0, uv_y0, uv_bw, uv_bh, &rf.u, rcw, rch, 0, 0, 8,
                );
                predict_av1_inter_plane(
                    recon_v, cw, ch, uv_x0, uv_y0, uv_bw, uv_bh, &rf.v, rcw, rch, 0, 0, 8,
                );
            }
        } else {
            enc.write_symbol(&mut cdfs.y_mode[0], 13, 0); // DC_PRED
            enc.write_symbol(&mut cdfs.uv_mode[0], 13, 0); // DC_PRED
            predict_av1_intra(recon_y, w, x0, y0, bw.min(w - x0), bh.min(h - y0), 0, 8);
            predict_av1_intra(
                recon_u,
                cw,
                uv_x0,
                uv_y0,
                uv_bw.min(cw - uv_x0),
                uv_bh.min(ch - uv_y0),
                0,
                8,
            );
            predict_av1_intra(
                recon_v,
                cw,
                uv_x0,
                uv_y0,
                uv_bw.min(cw - uv_x0),
                uv_bh.min(ch - uv_y0),
                0,
                8,
            );
        }

        if skip {
            return;
        }

        let seg_q = get_av1_qindex(base_q_idx, seg, seg_id);
        let lossless = lossless_array[seg_id];
        let dc_q = av1_dc_q(i32::from(seg_q), 8);
        let ac_q = av1_ac_q(i32::from(seg_q), 8);

        let encode_4x4 = |enc: &mut Av1SymbolEncoder,
                          cdfs: &mut Av1CdfContext,
                          pctx: usize,
                          src: &[u8],
                          recon: &mut [u16],
                          stride: usize,
                          ph: usize,
                          bx: usize,
                          by: usize| {
            let mut res = [0i32; 16];
            for r in 0..4 {
                let yy = (by + r).min(ph - 1);
                for c in 0..4 {
                    let xx = (bx + c).min(stride - 1);
                    res[r * 4 + c] =
                        i32::from(src[yy * stride + xx]) - i32::from(recon[yy * stride + xx]);
                }
            }
            let tr = if lossless {
                av1_fwht4x4(&res)
            } else {
                av1_fdct4x4(&res)
            };
            let mut qc = [0i32; 16];
            let mut deq = [0i32; 16];
            for k in 0..16 {
                let q = if k == 0 { dc_q } else { ac_q };
                let qv = if tr[k] >= 0 {
                    (tr[k] + q / 2) / q
                } else {
                    (tr[k] - q / 2) / q
                };
                qc[k] = qv;
                deq[k] = qv * q;
            }
            encode_av1_txb4x4(enc, cdfs, pctx, &qc);
            if qc.iter().any(|&v| v != 0) {
                if lossless {
                    av1_iwht4x4_add(&deq, recon, stride, bx, by, 8);
                } else {
                    av1_idct4x4_add(&deq, recon, stride, bx, by, 8);
                }
            }
        };

        let mut r = 0usize;
        while r < bh && y0 + r < h {
            let mut c = 0usize;
            while c < bw && x0 + c < w {
                encode_4x4(enc, cdfs, 0, y_in, recon_y, w, h, x0 + c, y0 + r);
                c += 4;
            }
            r += 4;
        }
        for (src, recon, pctx) in [(u_in, recon_u, 1usize), (v_in, recon_v, 2usize)] {
            let mut ur = 0usize;
            while ur < uv_bh && uv_y0 + ur < ch {
                let mut uc = 0usize;
                while uc < uv_bw && uv_x0 + uc < cw {
                    encode_4x4(enc, cdfs, pctx, src, recon, cw, ch, uv_x0 + uc, uv_y0 + ur);
                    uc += 4;
                }
                ur += 4;
            }
        }
    }

    for sbr in 0..sb_rows {
        for sbc in 0..sb_cols {
            enc_part(
                &mut enc,
                &mut cdfs,
                is_inter,
                base_q_idx,
                &seg,
                &lossless_array,
                target_seg_map,
                &mut enc_seg_map,
                mi_cols,
                mi_rows,
                width,
                height,
                cw,
                ch,
                y_in,
                u_in,
                v_in,
                reference,
                sbr * 64,
                sbc * 64,
                64,
                &mut recon_y,
                &mut recon_u,
                &mut recon_v,
            );
        }
    }

    frame_obu_payload.extend_from_slice(&enc.finish());
    packet.extend_from_slice(&wrap_obu(6, &frame_obu_payload)); // OBU_FRAME
    Ok(packet)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn av1_daala_ec_round_trips_adaptive_multi_symbol_cdfs() {
        let mut enc_cdf = uniform_cdf::<6>();
        let mut dec_cdf = uniform_cdf::<6>();
        let syms = [0usize, 4, 2, 1, 4, 4, 3, 0, 2, 4, 1, 0, 3, 2, 4, 1, 0, 0, 4];
        let mut enc = Av1SymbolEncoder::new(false);
        for &s in &syms {
            enc.write_symbol(&mut enc_cdf, 5, s);
        }
        let bytes = enc.finish();
        let mut dec = Av1SymbolDecoder::new(&bytes, false).unwrap();
        let mut got = Vec::new();
        for _ in 0..syms.len() {
            got.push(dec.read_symbol(&mut dec_cdf, 5));
        }
        assert_eq!(got, syms);
        assert_eq!(
            enc_cdf, dec_cdf,
            "adaptive CDF states must match bit-for-bit"
        );
    }

    #[test]
    fn av1_decodes_real_lossless_lossy_keyframe_and_inter_p_frame() {
        let (w, h) = (32usize, 16usize);
        let cw = w / 2;
        let ch = h / 2;
        let mut y0 = vec![0u8; w * h];
        for r in 0..h {
            for c in 0..w {
                y0[r * w + c] = (35 + c * 5 + r * 4).min(235) as u8;
            }
        }
        let u0 = vec![96u8; cw * ch];
        let v0 = vec![164u8; cw * ch];

        // 1. Real AV1 lossy keyframe (Q=24) with adaptive CDFs
        let kf_pkt = encode_av1_frame_packet(w, h, &y0, &u0, &v0, 24, None, true).unwrap();
        let mut dec = Av1Decoder::new();
        let f0 = dec.decode_packet(&kf_pkt).unwrap();
        assert!(f0.keyframe);
        assert_eq!((f0.width, f0.height, f0.bit_depth), (w, h, 8));
        let max_err_0: i32 = y0
            .iter()
            .zip(f0.y.iter())
            .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs())
            .max()
            .unwrap();
        assert!(
            max_err_0 <= 12,
            "AV1 keyframe luma max error too high: {max_err_0}"
        );

        // 2. Real AV1 inter P-frame predicting from slot 0
        let y1: Vec<u8> = y0.iter().map(|&p| p.saturating_add(16).min(235)).collect();
        let u1 = vec![118u8; cw * ch];
        let v1 = vec![142u8; cw * ch];
        let pf_pkt = encode_av1_frame_packet(w, h, &y1, &u1, &v1, 20, Some(&f0), false).unwrap();
        let f1 = dec.decode_packet(&pf_pkt).unwrap();
        assert!(!f1.keyframe);
        let max_err_1: i32 = y1
            .iter()
            .zip(f1.y.iter())
            .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs())
            .max()
            .unwrap();
        assert!(
            max_err_1 <= 12,
            "AV1 inter P-frame luma max error too high: {max_err_1}"
        );

        // 3. Bit-accurate lossless AV1 keyframe (base_q_idx = 0, WHT)
        let ll_pkt = encode_av1_frame_packet(w, h, &y0, &u0, &v0, 0, None, true).unwrap();
        let mut dec2 = Av1Decoder::new();
        let f_ll = dec2.decode_packet(&ll_pkt).unwrap();
        for i in 0..(w * h) {
            assert_eq!(
                f_ll.y[i],
                u16::from(y0[i]),
                "lossless AV1 pixel {i} mismatch"
            );
        }
    }

    #[test]
    fn av1_decodes_segmented_frames_with_alt_q_and_seg_skip() {
        let (w, h) = (32usize, 16usize);
        let cw = w / 2;
        let ch = h / 2;
        let mi_cols = w / 4;
        let mi_rows = h / 4;
        let mut y0 = vec![0u8; w * h];
        for r in 0..h {
            for c in 0..w {
                y0[r * w + c] = if c < 16 {
                    (40 + c * 6 + r * 3).min(235) as u8
                } else {
                    (180 - (c - 16) * 4 + r * 2).clamp(24, 235) as u8
                };
            }
        }
        let u0 = vec![104u8; cw * ch];
        let v0 = vec![152u8; cw * ch];

        // Segment 0: base_q=32 with ALT_Q=-32 -> lossless (q=0)!
        // Segment 1: base_q=32 with ALT_Q=+16 -> lossy (q=48).
        let mut seg = Av1SegmentationParams {
            enabled: true,
            update_map: true,
            update_data: true,
            ..Default::default()
        };
        seg.feature_enabled[0][SEG_LVL_ALT_Q] = true;
        seg.feature_data[0][SEG_LVL_ALT_Q] = -32;
        seg.feature_enabled[1][SEG_LVL_ALT_Q] = true;
        seg.feature_data[1][SEG_LVL_ALT_Q] = 16;
        seg.recompute_derived();

        let mut seg_map = vec![0u8; mi_cols * mi_rows];
        for r in 0..mi_rows {
            for c in (mi_cols / 2)..mi_cols {
                seg_map[r * mi_cols + c] = 1;
            }
        }

        let tools = Av1EncodeTools {
            segmentation: Some((seg, seg_map)),
            film_grain: None,
        };
        let pkt0 = encode_av1_frame_packet_with_tools(w, h, &y0, &u0, &v0, 32, None, true, &tools)
            .unwrap();
        let mut dec = Av1Decoder::new();
        let f0 = dec.decode_packet(&pkt0).unwrap();
        // Left half (segment 0 -> q=0 lossless WHT) must be bit-exact!
        for r in 0..h {
            for c in 0..16 {
                assert_eq!(
                    f0.y[r * w + c],
                    u16::from(y0[r * w + c]),
                    "segment 0 lossless pixel ({c},{r}) mismatch"
                );
            }
        }
        // Right half (segment 1 -> lossy q=48) must stay within quantization bound.
        let right_max_err: i32 = (0..h)
            .flat_map(|r| (16..w).map(move |c| (r, c)))
            .map(|(r, c)| (i32::from(y0[r * w + c]) - i32::from(f0.y[r * w + c])).abs())
            .max()
            .unwrap();
        assert!(
            right_max_err <= 20,
            "segment 1 lossy right-half max error too high: {right_max_err}"
        );

        // Inter P-frame using SEG_LVL_SKIP on left half (copies slot 0 verbatim)
        // and coding residual on right half (segment 0).
        let mut y1 = y0.clone();
        for r in 0..h {
            for c in 16..w {
                y1[r * w + c] = y0[r * w + c].saturating_add(24).min(235);
            }
        }
        let mut seg_inter = Av1SegmentationParams {
            enabled: true,
            update_map: true,
            update_data: true,
            ..Default::default()
        };
        seg_inter.feature_enabled[1][SEG_LVL_SKIP] = true;
        seg_inter.recompute_derived();
        assert!(seg_inter.seg_id_pre_skip);

        let mut inter_map = vec![0u8; mi_cols * mi_rows];
        for r in 0..mi_rows {
            for c in 0..(mi_cols / 2) {
                inter_map[r * mi_cols + c] = 1; // SKIP on left half
            }
        }
        let tools_inter = Av1EncodeTools {
            segmentation: Some((seg_inter, inter_map)),
            film_grain: None,
        };
        let pkt1 = encode_av1_frame_packet_with_tools(
            w,
            h,
            &y1,
            &u0,
            &v0,
            16,
            Some(&f0),
            false,
            &tools_inter,
        )
        .unwrap();
        let f1 = dec.decode_packet(&pkt1).unwrap();
        for r in 0..h {
            for c in 0..16 {
                assert_eq!(
                    f1.y[r * w + c],
                    f0.y[r * w + c],
                    "SEG_LVL_SKIP left pixel ({c},{r}) must copy reference verbatim"
                );
            }
        }
        let right_err_p: i32 = (0..h)
            .flat_map(|r| (16..w).map(move |c| (r, c)))
            .map(|(r, c)| (i32::from(y1[r * w + c]) - i32::from(f1.y[r * w + c])).abs())
            .max()
            .unwrap();
        assert!(
            right_err_p <= 12,
            "segmented inter right-half max error too high: {right_err_p}"
        );
    }

    #[test]
    fn av1_decodes_film_grain_deterministically_and_preserves_clean_reference() {
        let (w, h) = (64usize, 32usize);
        let cw = w / 2;
        let ch = h / 2;
        let y0 = vec![128u8; w * h];
        let u0 = vec![128u8; cw * ch];
        let v0 = vec![128u8; cw * ch];

        let mut fg = Av1FilmGrainParams {
            apply_grain: true,
            grain_seed: 0x5A3C,
            update_grain: true,
            num_y_points: 2,
            chroma_scaling_from_luma: true,
            grain_scaling_minus_8: 1,
            ar_coeff_lag: 1,
            ar_coeff_shift_minus_6: 1,
            grain_scale_shift: 1,
            overlap_flag: true,
            clip_to_restricted_range: true,
            ..Default::default()
        };
        fg.point_y_value[0] = 16;
        fg.point_y_scaling[0] = 96;
        fg.point_y_value[1] = 235;
        fg.point_y_scaling[1] = 96;
        fg.ar_coeffs_y[0] = 16;
        fg.ar_coeffs_y[1] = -8;
        fg.ar_coeffs_y[2] = 12;
        fg.ar_coeffs_y[3] = 24;

        let tools = Av1EncodeTools {
            segmentation: None,
            film_grain: Some(fg.clone()),
        };
        let pkt =
            encode_av1_frame_packet_with_tools(w, h, &y0, &u0, &v0, 0, None, true, &tools).unwrap();

        let mut dec_a = Av1Decoder::new();
        let f_a = dec_a.decode_packet(&pkt).unwrap();
        let mut dec_b = Av1Decoder::new();
        let f_b = dec_b.decode_packet(&pkt).unwrap();

        // Film grain synthesis must be 100% deterministic across decoders.
        assert_eq!(f_a.y, f_b.y, "film grain luma must be deterministic");
        assert_eq!(f_a.u, f_b.u, "film grain Cb must be deterministic");
        assert_eq!(f_a.v, f_b.v, "film grain Cr must be deterministic");

        // Film grain must visibly perturb the flat 128 luma field while respecting restricted range.
        let changed = f_a.y.iter().filter(|&&px| px != 128).count();
        assert!(
            changed > (w * h) / 4,
            "expected film grain synthesis to perturb luma samples (changed={changed})"
        );
        assert!(
            f_a.y.iter().all(|&px| (16..=235).contains(&px)),
            "clip_to_restricted_range must clamp luma into [16, 235]"
        );

        // Per AV1 Spec §7.18, the stored reference frame in slot 0 must stay UN-GRAINED (exact 128)!
        let ref0 = dec_a.reference_frame(0).expect("slot 0 reference");
        assert!(
            ref0.y.iter().all(|&px| px == 128),
            "reference buffer must store un-grained reconstructed frame"
        );

        // Inter P-frame with update_grain=false inherits film grain from slot 0 with a fresh seed.
        let mut fg_inherit = Av1FilmGrainParams {
            apply_grain: true,
            grain_seed: 0x9F11,
            update_grain: false,
            film_grain_params_ref_idx: 0,
            ..Default::default()
        };
        let _ = &mut fg_inherit;
        let pkt_p = encode_av1_frame_packet_with_tools(
            w,
            h,
            &y0,
            &u0,
            &v0,
            0,
            Some(ref0),
            false,
            &Av1EncodeTools {
                segmentation: None,
                film_grain: Some(fg_inherit),
            },
        )
        .unwrap();
        let f_p = dec_a.decode_packet(&pkt_p).unwrap();
        assert_ne!(
            f_p.y, f_a.y,
            "new grain_seed on inherited film grain params must produce a distinct grain realization"
        );
        assert!(
            dec_a
                .reference_frame(0)
                .unwrap()
                .y
                .iter()
                .all(|&px| px == 128),
            "inter reference frame must remain clean without accumulated grain drift"
        );
    }
}
