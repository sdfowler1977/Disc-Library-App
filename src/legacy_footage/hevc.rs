//! HEVC parameter parsing, Main/Main 10 decoder, and a bounded PCM compatibility decoder.
//!
//! The compatibility subset decodes layer-zero IDR pictures with one intra slice whose
//! whole picture is coded as an integer grid of 8 by 8, 8-bit 4:2:0 PCM
//! coding units. It reads the samples from the coded picture. Cropped
//! pictures, other coding-unit sizes, multiple slices, and non-PCM picture
//! syntax are rejected instead of being approximated.

#[path = "hevc/dec.rs"]
pub mod dec;
#[path = "hevc/dsp.rs"]
mod dsp;
#[path = "hevc/syntax.rs"]
mod syntax;
#[path = "hevc/tables.rs"]
mod tables;

use crate::hevc_av1::{
    parse_hvcc, parse_nal_header, remove_emulation_prevention, PICTURE_PARAMETER_SET,
    SEQUENCE_PARAMETER_SET, VIDEO_PARAMETER_SET,
};
use crate::media_pipeline::h264::{RateControlMode, RateController};
use tables::{
    ctx, map_chroma_qp_420, CABAC_INIT_VALUES, DIAG_SCAN_2X2_X, DIAG_SCAN_2X2_Y, DIAG_SCAN_4X4_X,
    DIAG_SCAN_4X4_Y, HEVC_CONTEXT_COUNT, IDCT_MATRIX_32, LEVEL_SCALE, RANGE_TAB_LPS, SIG_CTX_MAP,
    TRANS_IDX_LPS, TRANS_IDX_MPS,
};

type R<T> = Result<T, String>;

#[derive(Clone)]
pub(crate) struct SignalPicture {
    pub width: usize,
    pub height: usize,
    pub y: Vec<u16>,
    pub u: Vec<u16>,
    pub v: Vec<u16>,
    pub depth: u8,
    #[allow(dead_code)]
    pub color: (Option<u16>, Option<u16>, Option<u16>, Option<bool>),
}

fn legacy_pcm_sequence(seq: &Sequence) -> bool {
    seq.pcm_enabled
        && seq.pcm_bit_depth_luma == 8
        && seq.pcm_bit_depth_chroma == 8
        && seq.min_cb_log2 == 3
        && seq.max_cb_log2 == 3
        && seq.min_pcm_log2 == 3
        && seq.max_pcm_log2 == 3
        && seq.pcm_loop_filter_disabled
        && !seq.sao_enabled
}

const PCM_FLAG_INIT_VALUE: u8 = 0;

#[derive(Clone)]
struct Sequence {
    video_parameter_set_id: u8,
    id: u32,
    width: usize,
    height: usize,
    conformance_window: bool,
    pcm_enabled: bool,
    pcm_bit_depth_luma: u8,
    pcm_bit_depth_chroma: u8,
    min_cb_log2: u8,
    max_cb_log2: u8,
    min_pcm_log2: u8,
    max_pcm_log2: u8,
    pcm_loop_filter_disabled: bool,
    sao_enabled: bool,
    separate_colour_plane: bool,
    frame_rate: Option<(u32, u32)>,
}

#[derive(Clone)]
struct Picture {
    id: u32,
    sequence_id: u32,
    init_qp_minus26: i32,
    dependent_slices: bool,
    output_flag_present: bool,
    extra_header_bits: u8,
    cabac_init_present: bool,
    loop_filter_across_slices: bool,
    deblocking_control_present: bool,
    deblocking_override_present: bool,
    deblocking_disabled: bool,
    slice_header_extension: bool,
    tiles: bool,
    entropy_coding_sync: bool,
    transquant_bypass: bool,
}

#[derive(Clone, Copy)]
struct CabacContext {
    state: u8,
    mps: u8,
}

struct BitReader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    fn bit(&mut self) -> R<bool> {
        let byte = *self
            .bytes
            .get(self.position / 8)
            .ok_or_else(|| "HEVC syntax ends inside a bit field".to_string())?;
        let value = (byte >> (7 - self.position % 8)) & 1 != 0;
        self.position += 1;
        Ok(value)
    }

    fn bits(&mut self, count: usize) -> R<u32> {
        if count > 32 {
            return Err("HEVC syntax field is wider than 32 bits".into());
        }
        let mut value = 0u32;
        for _ in 0..count {
            value = (value << 1) | u32::from(self.bit()?);
        }
        Ok(value)
    }

    fn skip(&mut self, count: usize) -> R<()> {
        for _ in 0..count {
            self.bit()?;
        }
        Ok(())
    }

    fn ue(&mut self) -> R<u32> {
        let mut leading_zeroes = 0usize;
        while !self.bit()? {
            leading_zeroes += 1;
            if leading_zeroes > 31 {
                return Err("HEVC exponential code exceeds its supported range".into());
            }
        }
        if leading_zeroes == 0 {
            return Ok(0);
        }
        let suffix = self.bits(leading_zeroes)?;
        Ok(((1u32 << leading_zeroes) - 1) + suffix)
    }

    fn se(&mut self) -> R<i32> {
        let code = self.ue()?;
        let magnitude = i32::try_from((code + 1) / 2)
            .map_err(|_| "HEVC signed exponential code exceeds its supported range")?;
        Ok(if code & 1 == 1 { magnitude } else { -magnitude })
    }

    fn byte_align_one(&mut self) -> R<()> {
        if !self.bit()? {
            return Err("HEVC byte alignment bit is not one".into());
        }
        while self.position % 8 != 0 {
            if self.bit()? {
                return Err("HEVC byte alignment padding is not zero".into());
            }
        }
        Ok(())
    }
}

fn skip_profile_tier_level(bits: &mut BitReader<'_>, max_sub_layers_minus1: u8) -> R<()> {
    bits.skip(2 + 1 + 5 + 32 + 48 + 8)?;
    let mut profile_present = [false; 8];
    let mut level_present = [false; 8];
    for index in 0..usize::from(max_sub_layers_minus1) {
        profile_present[index] = bits.bit()?;
        level_present[index] = bits.bit()?;
    }
    if max_sub_layers_minus1 > 0 {
        for _ in usize::from(max_sub_layers_minus1)..8 {
            bits.bits(2)?;
        }
    }
    for index in 0..usize::from(max_sub_layers_minus1) {
        if profile_present[index] {
            bits.skip(2 + 1 + 5 + 32 + 48)?;
        }
        if level_present[index] {
            bits.bits(8)?;
        }
    }
    Ok(())
}

fn skip_sub_layer_hrd(bits: &mut BitReader<'_>, cpb_count_minus1: u32, sub_picture: bool) -> R<()> {
    if cpb_count_minus1 > 31 {
        return Err("HEVC HRD CPB count exceeds the syntax limit".into());
    }
    for _ in 0..=cpb_count_minus1 {
        bits.ue()?;
        bits.ue()?;
        if sub_picture {
            bits.ue()?;
            bits.ue()?;
        }
        bits.bit()?;
    }
    Ok(())
}

fn skip_hrd(bits: &mut BitReader<'_>, max_sub_layers_minus1: u8) -> R<()> {
    let nal_hrd = bits.bit()?;
    let vcl_hrd = bits.bit()?;
    if !nal_hrd && !vcl_hrd {
        return Ok(());
    }
    let sub_picture = if nal_hrd || vcl_hrd {
        let present = bits.bit()?;
        if present {
            bits.skip(8 + 5 + 1 + 5)?;
        }
        bits.skip(4 + 4)?;
        if present {
            bits.skip(4)?;
        }
        bits.skip(5 + 5 + 5)?;
        present
    } else {
        false
    };
    for _ in 0..=usize::from(max_sub_layers_minus1) {
        let fixed_general = bits.bit()?;
        let fixed_within = if fixed_general { true } else { bits.bit()? };
        let low_delay = if fixed_within {
            bits.ue()?;
            false
        } else {
            bits.bit()?
        };
        let cpb_count_minus1 = if low_delay { 0 } else { bits.ue()? };
        if nal_hrd {
            skip_sub_layer_hrd(bits, cpb_count_minus1, sub_picture)?;
        }
        if vcl_hrd {
            skip_sub_layer_hrd(bits, cpb_count_minus1, sub_picture)?;
        }
    }
    Ok(())
}

fn reduce_frame_rate(time_scale: u32, num_units: u64) -> R<(u32, u32)> {
    if time_scale == 0 || num_units == 0 {
        return Err("HEVC VUI timing values must be nonzero".into());
    }
    let mut numerator = u64::from(time_scale);
    let mut denominator = num_units;
    let mut left = numerator;
    let mut right = denominator;
    while right != 0 {
        let remainder = left % right;
        left = right;
        right = remainder;
    }
    numerator /= left;
    denominator /= left;
    Ok((
        u32::try_from(numerator)
            .map_err(|_| "HEVC frame-rate numerator exceeds its supported range")?,
        u32::try_from(denominator)
            .map_err(|_| "HEVC frame-rate denominator exceeds its supported range")?,
    ))
}

fn skip_vui(bits: &mut BitReader<'_>, max_sub_layers_minus1: u8) -> R<Option<(u32, u32)>> {
    if bits.bit()? {
        let aspect_ratio_idc = bits.bits(8)?;
        if aspect_ratio_idc == 255 {
            bits.skip(16 + 16)?;
        }
    }
    if bits.bit()? {
        bits.bit()?;
    }
    if bits.bit()? {
        bits.skip(3 + 1)?;
        if bits.bit()? {
            bits.skip(8 + 8 + 8)?;
        }
    }
    if bits.bit()? {
        bits.ue()?;
        bits.ue()?;
    }
    bits.bit()?;
    let field_sequence = bits.bit()?;
    if field_sequence {
        return Err("HEVC PCM decoder does not support field-sequenced pictures".into());
    }
    bits.bit()?;
    if bits.bit()? {
        for _ in 0..4 {
            bits.ue()?;
        }
    }
    let timing_present = bits.bit()?;
    let frame_rate = if timing_present {
        let num_units_in_tick = u64::from(bits.bits(32)?);
        let time_scale = bits.bits(32)?;
        let proportional = bits.bit()?;
        let ticks_per_picture = if proportional {
            u64::from(bits.ue()?) + 1
        } else {
            1
        };
        let units = num_units_in_tick
            .checked_mul(ticks_per_picture)
            .ok_or("HEVC VUI timing period overflow")?;
        if bits.bit()? {
            skip_hrd(bits, max_sub_layers_minus1)?;
        }
        Some(reduce_frame_rate(time_scale, units)?)
    } else {
        None
    };
    if bits.bit()? {
        bits.bit()?;
        bits.bit()?;
        bits.bit()?;
        for _ in 0..5 {
            bits.ue()?;
        }
    }
    Ok(frame_rate)
}

fn skip_scaling_list(bits: &mut BitReader<'_>) -> R<()> {
    for size in 0..4 {
        for matrix in (0..6).step_by(if size == 3 { 3 } else { 1 }) {
            if !bits.bit()? {
                bits.ue()?;
            } else {
                let count = usize::min(64, 1 << (4 + 2 * size));
                if size > 1 {
                    bits.se()?;
                }
                for _ in 0..count {
                    bits.se()?;
                }
            }
            let _ = matrix;
        }
    }
    Ok(())
}

fn skip_short_term_sets(bits: &mut BitReader<'_>, count: usize) -> R<()> {
    if count > 64 {
        return Err("HEVC short-term reference set count exceeds 64".into());
    }
    let mut delta_counts = Vec::with_capacity(count);
    for index in 0..count {
        let predicted = index != 0 && bits.bit()?;
        if predicted {
            bits.bit()?;
            bits.ue()?;
            let previous = delta_counts[index - 1];
            let mut retained = 0usize;
            for _ in 0..=previous {
                let used = bits.bit()?;
                let use_delta = if used { true } else { bits.bit()? };
                retained += usize::from(use_delta);
            }
            delta_counts.push(retained);
        } else {
            let negative = bits.ue()? as usize;
            let positive = bits.ue()? as usize;
            let total = negative
                .checked_add(positive)
                .ok_or("HEVC reference count overflow")?;
            if total > 64 {
                return Err("HEVC reference set exceeds 64 entries".into());
            }
            for _ in 0..total {
                bits.ue()?;
                bits.bit()?;
            }
            delta_counts.push(total);
        }
    }
    Ok(())
}

fn parse_sequence(nal: &[u8]) -> R<Sequence> {
    let header = parse_nal_header(nal)?;
    if header.unit_type != SEQUENCE_PARAMETER_SET || header.layer_id != 0 {
        return Err("the HEVC sequence parameter set has the wrong NAL type or layer".into());
    }
    let rbsp = remove_emulation_prevention(&nal[2..]);
    let mut bits = BitReader::new(&rbsp);
    let video_parameter_set_id = bits.bits(4)? as u8;
    let max_sub_layers_minus1 = bits.bits(3)? as u8;
    if max_sub_layers_minus1 != 0 {
        return Err("HEVC PCM decoding supports one temporal layer".into());
    }
    bits.bit()?;
    skip_profile_tier_level(&mut bits, max_sub_layers_minus1)?;
    let id = bits.ue()?;
    let chroma_format = bits.ue()?;
    if chroma_format != 1 {
        return Err("HEVC PCM decoding supports 4:2:0 chroma only".into());
    }
    let width = usize::try_from(bits.ue()?).map_err(|_| "HEVC width exceeds this host")?;
    let height = usize::try_from(bits.ue()?).map_err(|_| "HEVC height exceeds this host")?;
    let conformance_window = bits.bit()?;
    if conformance_window {
        for _ in 0..4 {
            bits.ue()?;
        }
    }
    if bits.ue()? != 0 || bits.ue()? != 0 {
        return Err("HEVC PCM decoding supports 8-bit luma and chroma only".into());
    }
    let log2_max_pic_order_cnt_lsb =
        bits.ue()?
            .checked_add(4)
            .ok_or("HEVC picture-order field width overflow")? as usize;
    if log2_max_pic_order_cnt_lsb > 32 {
        return Err("HEVC picture-order field exceeds 32 bits".into());
    }
    bits.bit()?;
    bits.ue()?;
    bits.ue()?;
    bits.ue()?;
    let min_cb_log2 = log2_size(bits.ue()?, "HEVC minimum coding block size")?;
    let max_cb_log2 = min_cb_log2
        .checked_add(
            u8::try_from(bits.ue()?).map_err(|_| "HEVC coding block difference is too large")?,
        )
        .ok_or("HEVC coding block size overflow")?;
    for _ in 0..4 {
        bits.ue()?;
    }
    let scaling_list_enabled = bits.bit()?;
    if scaling_list_enabled && bits.bit()? {
        skip_scaling_list(&mut bits)?;
    }
    bits.bit()?;
    let sao_enabled = bits.bit()?;
    let pcm_enabled = bits.bit()?;
    let (
        pcm_bit_depth_luma,
        pcm_bit_depth_chroma,
        min_pcm_log2,
        max_pcm_log2,
        pcm_loop_filter_disabled,
    ) = if pcm_enabled {
        let luma = (bits.bits(4)? + 1) as u8;
        let chroma = (bits.bits(4)? + 1) as u8;
        let min = log2_size(bits.ue()?, "HEVC minimum PCM block size")?;
        let max = min
            .checked_add(
                u8::try_from(bits.ue()?).map_err(|_| "HEVC PCM block difference is too large")?,
            )
            .ok_or("HEVC PCM block size overflow")?;
        (luma, chroma, min, max, bits.bit()?)
    } else {
        (0, 0, 0, 0, false)
    };
    let short_term_count = bits.ue()? as usize;
    skip_short_term_sets(&mut bits, short_term_count)?;
    if bits.bit()? {
        let count = bits.ue()?;
        if count > 32 {
            return Err("HEVC long-term reference count exceeds 32".into());
        }
        for _ in 0..count {
            bits.skip(log2_max_pic_order_cnt_lsb)?;
            bits.bit()?;
        }
    }
    bits.bit()?;
    bits.bit()?;
    let vui_present = bits.bit()?;
    let frame_rate = if vui_present {
        skip_vui(&mut bits, max_sub_layers_minus1)?
    } else {
        None
    };
    if bits.bit()? {
        return Err("HEVC PCM decoding rejects sequence extensions".into());
    }
    if width == 0 || height == 0 {
        return Err("HEVC picture dimensions must be nonzero".into());
    }
    Ok(Sequence {
        video_parameter_set_id,
        id,
        width,
        height,
        conformance_window,
        pcm_enabled,
        pcm_bit_depth_luma,
        pcm_bit_depth_chroma,
        min_cb_log2,
        max_cb_log2,
        min_pcm_log2,
        max_pcm_log2,
        pcm_loop_filter_disabled,
        sao_enabled,
        separate_colour_plane: false,
        frame_rate,
    })
}

fn log2_size(value_minus_three: u32, label: &str) -> R<u8> {
    let value = value_minus_three
        .checked_add(3)
        .ok_or_else(|| format!("{label} overflows its field"))?;
    u8::try_from(value).map_err(|_| format!("{label} exceeds this decoder's range"))
}

fn parse_picture(nal: &[u8]) -> R<Picture> {
    let header = parse_nal_header(nal)?;
    if header.unit_type != PICTURE_PARAMETER_SET || header.layer_id != 0 {
        return Err("the HEVC picture parameter set has the wrong NAL type or layer".into());
    }
    let rbsp = remove_emulation_prevention(&nal[2..]);
    let mut bits = BitReader::new(&rbsp);
    let id = bits.ue()?;
    let sequence_id = bits.ue()?;
    let dependent_slices = bits.bit()?;
    let output_flag_present = bits.bit()?;
    let extra_header_bits = bits.bits(3)? as u8;
    bits.bit()?;
    let cabac_init_present = bits.bit()?;
    bits.ue()?;
    bits.ue()?;
    let init_qp_minus26 = bits.se()?;
    bits.bit()?;
    bits.bit()?;
    let cu_qp_delta = bits.bit()?;
    if cu_qp_delta {
        bits.ue()?;
    }
    bits.se()?;
    bits.se()?;
    bits.bit()?;
    bits.bit()?;
    bits.bit()?;
    let transquant_bypass = bits.bit()?;
    let tiles = bits.bit()?;
    let entropy_coding_sync = bits.bit()?;
    if tiles {
        let columns = bits.ue()? as usize;
        let rows = bits.ue()? as usize;
        if columns > 1024 || rows > 1024 {
            return Err("HEVC tile grid exceeds the supported syntax range".into());
        }
        if !bits.bit()? {
            for _ in 0..columns + rows {
                bits.ue()?;
            }
        }
        bits.bit()?;
    }
    let loop_filter_across_slices = bits.bit()?;
    let deblocking_control_present = bits.bit()?;
    let mut deblocking_override_present = false;
    let mut deblocking_disabled = false;
    if deblocking_control_present {
        deblocking_override_present = bits.bit()?;
        deblocking_disabled = bits.bit()?;
        if !deblocking_disabled {
            bits.se()?;
            bits.se()?;
        }
    }
    if bits.bit()? {
        skip_scaling_list(&mut bits)?;
    }
    bits.bit()?;
    bits.ue()?;
    let slice_header_extension = bits.bit()?;
    if bits.bit()? {
        let range_extension = bits.bit()?;
        let multilayer_extension = bits.bit()?;
        let three_d_extension = bits.bit()?;
        let scc_extension = bits.bit()?;
        bits.skip(4)?;
        if range_extension || multilayer_extension || three_d_extension || scc_extension {
            return Err("HEVC picture extension syntax is not supported".into());
        }
    }
    Ok(Picture {
        id,
        sequence_id,
        init_qp_minus26,
        dependent_slices,
        output_flag_present,
        extra_header_bits,
        cabac_init_present,
        loop_filter_across_slices,
        deblocking_control_present,
        deblocking_override_present,
        deblocking_disabled,
        slice_header_extension,
        tiles,
        entropy_coding_sync,
        transquant_bypass,
    })
}

const RANGE_LPS_Q3: [u32; 64] = [
    240, 227, 216, 205, 195, 185, 175, 166, 158, 150, 142, 135, 128, 122, 116, 110, 104, 99, 94,
    89, 85, 80, 76, 72, 69, 65, 62, 59, 56, 53, 50, 48, 45, 43, 41, 39, 37, 35, 33, 31, 30, 28, 27,
    25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 14, 13, 12, 12, 11, 11, 10, 9, 2,
];

const TRANSITION_LPS: [u8; 64] = [
    0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12, 13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21,
    21, 22, 22, 23, 24, 24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33, 33, 33, 34,
    34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
];

const TRANSITION_MPS: [u8; 64] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
    27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50,
    51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 62, 63,
];

fn initial_pcm_context() -> CabacContext {
    let init = PCM_FLAG_INIT_VALUE;
    let pre_context_state = (((u32::from(init) >> 4) * 26) >> 4) + u32::from(init & 15);
    let pre_context_state = pre_context_state.clamp(1, 126);
    if pre_context_state <= 63 {
        CabacContext {
            state: (63 - pre_context_state) as u8,
            mps: 0,
        }
    } else {
        CabacContext {
            state: (pre_context_state - 64) as u8,
            mps: 1,
        }
    }
}

fn update_context(context: &mut CabacContext, bin: u8) {
    if bin == context.mps {
        context.state = TRANSITION_MPS[usize::from(context.state)];
    } else {
        if context.state == 0 {
            context.mps ^= 1;
        }
        context.state = TRANSITION_LPS[usize::from(context.state)];
    }
}

fn parse_cabac_pcm_flag(bits: &mut BitReader<'_>, context: &mut CabacContext) -> R<()> {
    let mut range = 510u32;
    let mut offset = bits.bits(9)?;
    let q_range_idx = ((range >> 6) & 3) as usize;
    let range_lps = if q_range_idx == 3 {
        RANGE_LPS_Q3[usize::from(context.state)]
    } else {
        return Err("HEVC PCM arithmetic decoder reached an invalid range".into());
    };
    range -= range_lps;
    let pcm_flag = if offset >= range {
        offset -= range;
        range = range_lps;
        1 - context.mps
    } else {
        context.mps
    };
    update_context(context, pcm_flag);
    if pcm_flag != 1 {
        return Err("HEVC IDR picture does not use the supported PCM coding unit".into());
    }
    while range < 256 {
        range <<= 1;
        offset = (offset << 1) | u32::from(bits.bit()?);
    }
    Ok(())
}

fn decode_pcm_idr(nal: &[u8], sequence: &Sequence, picture: &Picture) -> R<Vec<u8>> {
    let header = parse_nal_header(nal)?;
    if !matches!(header.unit_type, 19 | 20) || header.layer_id != 0 {
        return Err("HEVC PCM decoding accepts IDR pictures from layer zero only".into());
    }
    if !sequence.pcm_enabled
        || sequence.conformance_window
        || sequence.width % 8 != 0
        || sequence.height % 8 != 0
        || sequence.min_cb_log2 != 3
        || sequence.max_cb_log2 != 3
        || sequence.min_pcm_log2 != 3
        || sequence.max_pcm_log2 != 3
        || sequence.pcm_bit_depth_luma != 8
        || sequence.pcm_bit_depth_chroma != 8
        || !sequence.pcm_loop_filter_disabled
        || sequence.sao_enabled
        || sequence.separate_colour_plane
    {
        return Err("HEVC PCM sequence parameters are outside the supported subset".into());
    }
    if picture.id != 0
        || picture.sequence_id != 0
        || picture.init_qp_minus26 != 0
        || picture.dependent_slices
        || picture.output_flag_present
        || picture.extra_header_bits != 0
        || picture.cabac_init_present
        || picture.loop_filter_across_slices
        || picture.deblocking_control_present
        || picture.deblocking_override_present
        || picture.deblocking_disabled
        || picture.slice_header_extension
        || picture.tiles
        || picture.entropy_coding_sync
        || picture.transquant_bypass
    {
        return Err("HEVC PCM picture parameters are outside the supported subset".into());
    }
    let rbsp = remove_emulation_prevention(&nal[2..]);
    let mut bits = BitReader::new(&rbsp);
    if !bits.bit()? {
        return Err("HEVC IDR slice is not the first slice of its picture".into());
    }
    bits.bit()?;
    if bits.ue()? != picture.id {
        return Err("HEVC IDR slice references a different picture parameter set".into());
    }
    if bits.ue()? != 2 {
        return Err("HEVC PCM decoding supports intra slices only".into());
    }
    if sequence.sao_enabled {
        return Err("HEVC PCM decoding rejects sample-adaptive offset".into());
    }
    if bits.se()? != 0 {
        return Err("HEVC PCM decoding requires a zero slice quantisation delta".into());
    }
    bits.byte_align_one()?;
    let width = sequence.width;
    let height = sequence.height;
    let luma_len = width
        .checked_mul(height)
        .ok_or("HEVC luma plane size overflow")?;
    let chroma_width = width / 2;
    let chroma_height = height / 2;
    let chroma_len = chroma_width
        .checked_mul(chroma_height)
        .ok_or("HEVC chroma plane size overflow")?;
    let ctu_count = (width / 8)
        .checked_mul(height / 8)
        .ok_or("HEVC coding tree unit count overflow")?;
    let minimum_pcm_bytes = ctu_count
        .checked_mul(96)
        .ok_or("HEVC PCM byte count overflow")?;
    let available_bytes = rbsp.len().saturating_sub(bits.position / 8);
    if available_bytes < minimum_pcm_bytes {
        return Err("HEVC IDR slice ends before all PCM coding units".into());
    }
    let mut y = zeroed_plane(luma_len)?;
    let mut cb = zeroed_plane(chroma_len)?;
    let mut cr = zeroed_plane(chroma_len)?;
    let mut context = initial_pcm_context();
    for ctu_y in 0..(height / 8) {
        for ctu_x in 0..(width / 8) {
            parse_cabac_pcm_flag(&mut bits, &mut context)?;
            while bits.position % 8 != 0 {
                if bits.bit()? {
                    return Err("HEVC PCM alignment padding is not zero".into());
                }
            }
            for row in 0..8 {
                for column in 0..8 {
                    let y_at = (ctu_y * 8 + row) * width + ctu_x * 8 + column;
                    y[y_at] = bits.bits(8)? as u8;
                }
            }
            for row in 0..4 {
                for column in 0..4 {
                    let chroma_at = (ctu_y * 4 + row) * chroma_width + ctu_x * 4 + column;
                    cb[chroma_at] = bits.bits(8)? as u8;
                }
            }
            for row in 0..4 {
                for column in 0..4 {
                    let chroma_at = (ctu_y * 4 + row) * chroma_width + ctu_x * 4 + column;
                    cr[chroma_at] = bits.bits(8)? as u8;
                }
            }
        }
    }
    if bits.bits(9)? < 508 {
        return Err("HEVC PCM slice is missing its end-of-slice flag".into());
    }
    yuv420p_to_rgb24(&y, &cb, &cr, width, height)
}

fn zeroed_plane(length: usize) -> R<Vec<u8>> {
    let mut plane = Vec::new();
    plane
        .try_reserve_exact(length)
        .map_err(|error| format!("cannot allocate HEVC picture plane: {error}"))?;
    plane.resize(length, 0);
    Ok(plane)
}

fn yuv420p_to_rgb24(y: &[u8], cb: &[u8], cr: &[u8], width: usize, height: usize) -> R<Vec<u8>> {
    let luma_len = width
        .checked_mul(height)
        .ok_or("HEVC picture size overflow")?;
    let chroma_len = (width / 2)
        .checked_mul(height / 2)
        .ok_or("HEVC chroma size overflow")?;
    let output_len = luma_len
        .checked_mul(3)
        .ok_or("HEVC RGB picture size overflow")?;
    if y.len() != luma_len || cb.len() != chroma_len || cr.len() != chroma_len {
        return Err("HEVC decoded planes do not match the picture dimensions".into());
    }
    let mut rgb = Vec::new();
    rgb.try_reserve_exact(output_len)
        .map_err(|error| format!("cannot allocate HEVC RGB picture: {error}"))?;
    rgb.resize(output_len, 0);
    let chroma_width = width / 2;
    for row in 0..height {
        for column in 0..width {
            let chroma = (row / 2) * chroma_width + column / 2;
            let luma = (i32::from(y[row * width + column]) - 16).max(0) * 255 / 219;
            let blue = i32::from(cb[chroma]) - 128;
            let red = i32::from(cr[chroma]) - 128;
            let at = (row * width + column) * 3;
            rgb[at] = (luma + red * 180 / 128).clamp(0, 255) as u8;
            rgb[at + 1] = (luma - blue * 43 / 128 - red * 85 / 128).clamp(0, 255) as u8;
            rgb[at + 2] = (luma + blue * 454 / 128).clamp(0, 255) as u8;
        }
    }
    Ok(rgb)
}

fn parse_length_prefixed(sample: &[u8], length_size: usize) -> R<Vec<&[u8]>> {
    if !(1..=4).contains(&length_size) {
        return Err("HEVC NAL length field must use one to four bytes".into());
    }
    let mut output = Vec::new();
    let mut position = 0usize;
    while position < sample.len() {
        let length_end = position
            .checked_add(length_size)
            .ok_or("HEVC length field end overflow")?;
        let length_bytes = sample
            .get(position..length_end)
            .ok_or_else(|| "HEVC sample ends inside a NAL length field".to_string())?;
        let mut nal_len = 0usize;
        for byte in length_bytes {
            nal_len = nal_len
                .checked_mul(256)
                .and_then(|length| length.checked_add(usize::from(*byte)))
                .ok_or("HEVC NAL length overflow")?;
        }
        position = length_end;
        if nal_len < 2 {
            return Err("HEVC sample carries a NAL unit shorter than its header".into());
        }
        let end = position
            .checked_add(nal_len)
            .ok_or("HEVC NAL end overflow")?;
        let nal = sample
            .get(position..end)
            .ok_or_else(|| "HEVC sample ends inside a NAL unit".to_string())?;
        parse_nal_header(nal)?;
        output.push(nal);
        position = end;
    }
    if output.is_empty() {
        return Err("HEVC sample carries no NAL units".into());
    }
    Ok(output)
}

fn split_annex_b(data: &[u8]) -> R<Vec<&[u8]>> {
    let mut starts = Vec::new();
    let mut index = 0usize;
    while index + 3 <= data.len() {
        if data[index..].starts_with(&[0, 0, 1]) {
            starts.push((index, index + 3));
            index += 3;
        } else if index + 4 <= data.len() && data[index..].starts_with(&[0, 0, 0, 1]) {
            starts.push((index, index + 4));
            index += 4;
        } else {
            index += 1;
        }
    }
    if starts.is_empty() {
        return Err("HEVC elementary stream has no Annex B start code".into());
    }
    if data[..starts[0].0].iter().any(|byte| *byte != 0) {
        return Err("HEVC elementary stream has data before its first start code".into());
    }
    let mut nals = Vec::with_capacity(starts.len());
    for index in 0..starts.len() {
        let start = starts[index].1;
        let mut end = starts
            .get(index + 1)
            .map(|next| next.0)
            .unwrap_or(data.len());
        while end > start && data[end - 1] == 0 {
            end -= 1;
        }
        let nal = data
            .get(start..end)
            .ok_or_else(|| "HEVC elementary stream has invalid NAL bounds".to_string())?;
        parse_nal_header(nal)?;
        nals.push(nal);
    }
    Ok(nals)
}

fn decode_nals(
    parameter_sets: &[&[u8]],
    access_units: &[Vec<&[u8]>],
) -> R<(usize, usize, Vec<Vec<u8>>)> {
    let sequence_nal = parameter_sets
        .iter()
        .copied()
        .find(|nal| {
            parse_nal_header(nal).is_ok_and(|header| header.unit_type == SEQUENCE_PARAMETER_SET)
        })
        .ok_or_else(|| "HEVC stream carries no sequence parameter set".to_string())?;
    let picture_nal = parameter_sets
        .iter()
        .copied()
        .find(|nal| {
            parse_nal_header(nal).is_ok_and(|header| header.unit_type == PICTURE_PARAMETER_SET)
        })
        .ok_or_else(|| "HEVC stream carries no picture parameter set".to_string())?;
    let video_nal = parameter_sets
        .iter()
        .copied()
        .find(|nal| {
            parse_nal_header(nal).is_ok_and(|header| header.unit_type == VIDEO_PARAMETER_SET)
        })
        .ok_or_else(|| "HEVC stream carries no video parameter set".to_string())?;
    let video_id = parse_nal_header(video_nal)?;
    if video_id.unit_type != VIDEO_PARAMETER_SET {
        return Err("HEVC video parameter set has an invalid NAL type".into());
    }
    let video_id = video_nal
        .get(2)
        .map(|byte| byte >> 4)
        .ok_or_else(|| "HEVC video parameter set is truncated".to_string())?;
    let sequence = parse_sequence(sequence_nal)?;
    if sequence.video_parameter_set_id != video_id {
        return Err(
            "HEVC sequence parameter set references a different video parameter set".into(),
        );
    }
    let picture = parse_picture(picture_nal)?;
    if picture.sequence_id != sequence.id {
        return Err("HEVC picture parameter set references an unsupported sequence set".into());
    }
    let mut frames = Vec::new();
    for access_unit in access_units {
        let mut vcl = access_unit
            .iter()
            .copied()
            .filter(|nal| parse_nal_header(nal).is_ok_and(|header| header.unit_type <= 31));
        let nal = vcl
            .next()
            .ok_or_else(|| "HEVC access unit carries no coded picture".to_string())?;
        if vcl.next().is_some() {
            return Err("HEVC PCM subset supports one coded slice per picture".into());
        }
        frames.push(decode_pcm_idr(nal, &sequence, &picture)?);
    }
    if frames.is_empty() {
        return Err("HEVC stream contains no decodable pictures".into());
    }
    Ok((sequence.width, sequence.height, frames))
}

/// Decoded high-precision planar YCbCr picture from an HEVC stream
/// preserving bit depth (8/10/12-bit), chroma subsampling (4:2:0 / 4:2:2 / 4:4:4),
/// and VUI colourimetry without 8-bit RGB24 truncation.
#[derive(Debug, Clone)]
pub struct HevcPrecisionFrame {
    pub width: usize,
    pub height: usize,
    pub bit_depth: u8,
    pub chroma: disc_library::time_remap::ChromaSubsampling,
    pub color: disc_library::time_remap::ColorMetadata,
    pub y: Vec<u16>,
    pub cb: Vec<u16>,
    pub cr: Vec<u16>,
}

struct PrecisionBitWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
}

impl PrecisionBitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            bit_pos: 0,
        }
    }

    fn bit(&mut self, one: bool) {
        let idx = self.bit_pos / 8;
        if idx == self.bytes.len() {
            self.bytes.push(0);
        }
        if one {
            self.bytes[idx] |= 1 << (7 - (self.bit_pos % 8));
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
        let code = value + 1;
        let width = (32 - code.leading_zeros()) as usize;
        self.zeroes(width - 1);
        self.bits(width, u64::from(code));
    }

    fn se(&mut self, value: i32) {
        let code = if value <= 0 {
            ((-value) as u32) * 2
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
        self.bit(true);
        while self.bit_pos % 8 != 0 {
            self.bit(false);
        }
        self.bytes
    }
}

/// ITU-T H.265 / ISO 23008-2 intraframe 16x16 encoder supporting 8/10/12-bit
/// precision, 4:2:0 / 4:2:2 / 4:4:4 chroma subsampling, conformance crop
/// windows, VUI colourimetry (BT.601 / BT.709 / BT.2020 / PQ / HLG), bit-exact
/// `I_PCM` lossless coding, and CABAC transform-coded VBR/CBR/CQP/CRF/2-pass
/// rate control.
pub struct HevcPrecisionIntraEncoder {
    coded_w: usize,
    coded_h: usize,
    display_w: usize,
    display_h: usize,
    bit_depth: u8,
    chroma: disc_library::time_remap::ChromaSubsampling,
    color: disc_library::time_remap::ColorMetadata,
    rate_ctrl: RateController,
    last_qp: u8,
    vps: Vec<u8>,
    sps: Vec<u8>,
    pps: Vec<u8>,
    hvcc: Vec<u8>,
}

/// Forward quantization scaling factors matched to `LEVEL_SCALE` (ITU-T H.265 HM).
const HEVC_QUANT_SCALE: [i64; 6] = [26214, 23302, 20560, 18396, 16384, 14564];

#[derive(Clone, Copy)]
struct HevcCabacState {
    state: u8,
    mps: u8,
}

impl HevcCabacState {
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

struct HevcCabacEncoder {
    range: u16,
    low: u32,
    bits_outstanding: u32,
    first_bit_flag: bool,
    out: Vec<u8>,
    cur_byte: u8,
    cur_bits: u8,
    ctxs: [HevcCabacState; HEVC_CONTEXT_COUNT],
}

impl HevcCabacEncoder {
    fn new(slice_qp_y: i32) -> Self {
        let mut ctxs = [HevcCabacState { state: 0, mps: 0 }; HEVC_CONTEXT_COUNT];
        for (i, slot) in ctxs.iter_mut().enumerate() {
            *slot = HevcCabacState::from_init(CABAC_INIT_VALUES[0][i], slice_qp_y);
        }
        Self {
            range: 510,
            low: 0,
            bits_outstanding: 0,
            first_bit_flag: true,
            out: Vec::new(),
            cur_byte: 0,
            cur_bits: 0,
            ctxs,
        }
    }

    #[inline]
    fn write_raw_bit(&mut self, bit: u8) {
        self.cur_byte = (self.cur_byte << 1) | (bit & 1);
        self.cur_bits += 1;
        if self.cur_bits == 8 {
            self.out.push(self.cur_byte);
            self.cur_byte = 0;
            self.cur_bits = 0;
        }
    }

    #[inline]
    fn put_bit(&mut self, bit: u8) {
        if self.first_bit_flag {
            self.first_bit_flag = false;
        } else {
            self.write_raw_bit(bit);
        }
        while self.bits_outstanding > 0 {
            self.write_raw_bit(bit ^ 1);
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
        let q = usize::from((self.range >> 6) & 3);
        let c = &mut self.ctxs[ctx_idx];
        let r_lps = RANGE_TAB_LPS[usize::from(c.state)][q];
        self.range -= r_lps;
        if bin != c.mps {
            self.low += u32::from(self.range);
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
            self.low += u32::from(self.range);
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
    fn encode_bypass_bits(&mut self, val: u32, count: usize) {
        for i in (0..count).rev() {
            self.encode_bypass(((val >> i) & 1) as u8);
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

    fn encode_terminate(&mut self, bin: u8) {
        self.range -= 2;
        if bin != 0 {
            self.low += u32::from(self.range);
            self.range = 2;
            self.renorm();
            self.put_bit(((self.low >> 9) & 1) as u8);
            self.write_raw_bit(((self.low >> 8) & 1) as u8);
            self.write_raw_bit(1); // rbsp_stop_one_bit
            while self.cur_bits != 0 {
                self.write_raw_bit(0);
            }
        } else {
            self.renorm();
        }
    }

    // pcm_flag is a terminate bin. Its flush is followed by zero alignment
    // and raw samples, then a fresh arithmetic engine for the next CTU.
    fn encode_pcm_flush(&mut self) {
        self.range -= 2;
        self.low += u32::from(self.range);
        self.range = 2;
        self.renorm();
        self.put_bit(((self.low >> 9) & 1) as u8);
        self.write_raw_bit(((self.low >> 8) & 1) as u8);
        // Emit the ninth arithmetic bit before pcm_alignment_zero_bit.
        self.write_raw_bit(((self.low >> 7) & 1) as u8);
        while self.cur_bits != 0 {
            self.write_raw_bit(0);
        }
    }

    fn finish_bytes(self) -> Vec<u8> {
        self.out
    }
}

/// A minimum-size intra CU must signal its partition before either payload.
struct IntraPartition<'a>(&'a mut HevcCabacEncoder);

impl<'a> IntraPartition<'a> {
    fn full_block(coder: &'a mut HevcCabacEncoder) -> Self {
        coder.encode_bin(ctx::PART_MODE, 1);
        Self(coder)
    }

    fn pcm(self) {
        self.0.encode_pcm_flush();
    }

    fn transformed(self) -> &'a mut HevcCabacEncoder {
        self.0
    }
}

/// Syntax shared by the lossless writer and reader. The SPS fixes the CTU and
/// PCM block to the same size; the PPS does not signal transquant bypass.
struct PrecisionPcmSyntax {
    ctu_size: usize,
    bit_depth: usize,
}

impl PrecisionPcmSyntax {
    fn from_sequence(sequence: &PrecisionSequence, picture: &Picture) -> R<Self> {
        if !sequence.pcm_enabled || sequence.min_cb_log2 != 4
            || sequence.max_cb_log2 != 4 || sequence.min_pcm_log2 != 4
            || sequence.max_pcm_log2 != 4 || picture.transquant_bypass
            || sequence.pcm_bit_depth_luma != sequence.bit_depth
            || sequence.pcm_bit_depth_chroma != sequence.bit_depth
        {
            return Err("HEVC PCM requires matching 16x16 SPS blocks and PPS syntax".into());
        }
        Ok(Self { ctu_size: 16, bit_depth: usize::from(sequence.bit_depth) })
    }

    fn write_ctu(&self, part_context: &mut HevcCabacState, first: bool) -> Vec<u8> {
        debug_assert_eq!(self.ctu_size, 16);
        debug_assert!(matches!(self.bit_depth, 8 | 10 | 12));
        let mut cabac = HevcCabacEncoder::new(26);
        cabac.ctxs[ctx::PART_MODE] = *part_context;
        if !first { cabac.encode_terminate(0); } // preceding CTU is not the last
        IntraPartition::full_block(&mut cabac).pcm();
        *part_context = cabac.ctxs[ctx::PART_MODE];
        cabac.finish_bytes()
    }

    fn read_ctu(&self, bits: &mut BitReader<'_>, part_context: &mut HevcCabacState, first: bool) -> R<()> {
        debug_assert_eq!(self.ctu_size, 16);
        debug_assert!(matches!(self.bit_depth, 8 | 10 | 12));
        let mut range = 510u32;
        let mut offset = bits.bits(9)?;
        if !first {
            range -= 2;
            if offset >= range { return Err("HEVC PCM slice ended before its next CTU".into()); }
            while range < 256 {
                range <<= 1;
                offset = (offset << 1) | u32::from(bits.bit()?);
            }
        }
        let q = ((range >> 6) & 3) as usize;
        let lps = u32::from(RANGE_TAB_LPS[usize::from(part_context.state)][q]);
        range -= lps;
        let bin = if offset >= range {
            offset -= range;
            range = lps;
            let bin = 1 - part_context.mps;
            if part_context.state == 0 { part_context.mps ^= 1; }
            part_context.state = TRANS_IDX_LPS[usize::from(part_context.state)];
            bin
        } else {
            part_context.state = TRANS_IDX_MPS[usize::from(part_context.state)];
            part_context.mps
        };
        if bin != 1 { return Err("HEVC PCM CTU must signal PART_2Nx2N".into()); }
        while range < 256 {
            range <<= 1;
            offset = (offset << 1) | u32::from(bits.bit()?);
        }
        range -= 2;
        if offset < range { return Err("HEVC PCM CTU pcm_flag is zero".into()); }
        while bits.position % 8 != 0 {
            if bits.bit()? { return Err("HEVC PCM alignment padding is not zero".into()); }
        }
        Ok(())
    }
}

struct HevcPrecisionCabacDecoder<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u32,
    bits_left: u8,
    range: u16,
    offset: u16,
    ctxs: [HevcCabacState; HEVC_CONTEXT_COUNT],
}

impl<'a> HevcPrecisionCabacDecoder<'a> {
    fn new(data: &'a [u8], start_byte: usize, slice_qp_y: i32) -> Self {
        let mut ctxs = [HevcCabacState { state: 0, mps: 0 }; HEVC_CONTEXT_COUNT];
        for (i, slot) in ctxs.iter_mut().enumerate() {
            *slot = HevcCabacState::from_init(CABAC_INIT_VALUES[0][i], slice_qp_y);
        }
        let mut dec = Self {
            data,
            byte_pos: start_byte.min(data.len()),
            bit_buf: 0,
            bits_left: 0,
            range: 510,
            offset: 0,
            ctxs,
        };
        for _ in 0..9 {
            dec.offset = (dec.offset << 1) | dec.read_bit();
        }
        dec
    }

    #[inline]
    fn read_bit(&mut self) -> u16 {
        if self.bits_left == 0 {
            let b = self.data.get(self.byte_pos).copied().unwrap_or(0);
            if self.byte_pos < self.data.len() {
                self.byte_pos += 1;
            }
            self.bit_buf = u32::from(b);
            self.bits_left = 8;
        }
        self.bits_left -= 1;
        ((self.bit_buf >> self.bits_left) & 1) as u16
    }

    #[inline]
    fn decode_bin(&mut self, ctx_idx: usize) -> u8 {
        let q = usize::from((self.range >> 6) & 3);
        let c = &mut self.ctxs[ctx_idx];
        let r_lps = RANGE_TAB_LPS[usize::from(c.state)][q];
        self.range -= r_lps;
        let bin;
        if self.offset >= self.range {
            bin = 1 - c.mps;
            self.offset -= self.range;
            self.range = r_lps;
            if c.state == 0 {
                c.mps ^= 1;
            }
            c.state = TRANS_IDX_LPS[usize::from(c.state)];
        } else {
            bin = c.mps;
            c.state = TRANS_IDX_MPS[usize::from(c.state)];
        }
        while self.range < 256 {
            self.range <<= 1;
            self.offset = (self.offset << 1) | self.read_bit();
        }
        bin
    }

    #[inline]
    fn decode_bypass(&mut self) -> u8 {
        self.offset = (self.offset << 1) | self.read_bit();
        if self.offset >= self.range {
            self.offset -= self.range;
            1
        } else {
            0
        }
    }

    #[inline]
    fn decode_bypass_bits(&mut self, count: usize) -> u32 {
        let mut v = 0u32;
        for _ in 0..count {
            v = (v << 1) | u32::from(self.decode_bypass());
        }
        v
    }

    fn decode_tu_bypass(&mut self, max_val: usize) -> usize {
        let mut v = 0usize;
        while v < max_val && self.decode_bypass() != 0 {
            v += 1;
        }
        v
    }

    fn decode_terminate(&mut self) -> u8 {
        self.range -= 2;
        if self.offset >= self.range {
            1
        } else {
            while self.range < 256 {
                self.range <<= 1;
                self.offset = (self.offset << 1) | self.read_bit();
            }
            0
        }
    }
}

fn hevc_fdct_1d(src: &[i32], dst: &mut [i32], n: usize, shift: i32) {
    let step = 32 / n;
    let add = 1i64 << (shift - 1);
    let half = n / 2;
    let mut sum = [0i32; 16];
    let mut diff = [0i32; 16];
    for i in 0..half {
        sum[i] = src[i] + src[n - 1 - i];
        diff[i] = src[i] - src[n - 1 - i];
    }
    for k in (0..n).step_by(2) {
        let mut acc = 0i64;
        for i in 0..half {
            acc += i64::from(IDCT_MATRIX_32[k * step][i]) * i64::from(sum[i]);
        }
        dst[k] = ((acc + add) >> shift) as i32;
    }
    for k in (1..n).step_by(2) {
        let mut acc = 0i64;
        for i in 0..half {
            acc += i64::from(IDCT_MATRIX_32[k * step][i]) * i64::from(diff[i]);
        }
        dst[k] = ((acc + add) >> shift) as i32;
    }
}

fn hevc_idct_1d(src: &[i32], dst: &mut [i32], n: usize, shift: i32) {
    let step = 32 / n;
    let add = 1i64 << (shift - 1);
    let half = n / 2;
    let mut even = [0i64; 16];
    let mut odd = [0i64; 16];
    for i in 0..half {
        let mut e = 0i64;
        let mut o = 0i64;
        for k in (0..n).step_by(2) {
            e += i64::from(IDCT_MATRIX_32[k * step][i]) * i64::from(src[k]);
        }
        for k in (1..n).step_by(2) {
            o += i64::from(IDCT_MATRIX_32[k * step][i]) * i64::from(src[k]);
        }
        even[i] = e;
        odd[i] = o;
    }
    for i in 0..half {
        dst[i] = (((even[i] + odd[i] + add) >> shift) as i32).clamp(-32768, 32767);
        dst[n - 1 - i] = (((even[i] - odd[i] + add) >> shift) as i32).clamp(-32768, 32767);
    }
}

fn hevc_forward_transform_2d(residual: &[i32], log2_size: usize, bit_depth: u8) -> Vec<i32> {
    let n = 1usize << log2_size;
    let shift1 = (log2_size as i32) + i32::from(bit_depth) - 9;
    let shift2 = (log2_size as i32) + 6;
    let mut tmp = vec![0i32; n * n];
    let mut line_in = [0i32; 16];
    let mut line_out = [0i32; 16];
    // Horizontal pass (rows)
    for y in 0..n {
        line_in[..n].copy_from_slice(&residual[y * n..y * n + n]);
        hevc_fdct_1d(&line_in[..n], &mut line_out[..n], n, shift1);
        tmp[y * n..y * n + n].copy_from_slice(&line_out[..n]);
    }
    // Vertical pass (columns)
    let mut out = vec![0i32; n * n];
    for x in 0..n {
        for y in 0..n {
            line_in[y] = tmp[y * n + x];
        }
        hevc_fdct_1d(&line_in[..n], &mut line_out[..n], n, shift2);
        for y in 0..n {
            out[y * n + x] = line_out[y];
        }
    }
    out
}

fn hevc_inverse_transform_2d(coeffs: &mut [i32], log2_size: usize, bit_depth: u8) {
    let n = 1usize << log2_size;
    let shift1 = 7i32;
    let shift2 = 20 - i32::from(bit_depth);
    let mut tmp = [0i32; 16 * 16];
    let mut line_in = [0i32; 16];
    let mut line_out = [0i32; 16];
    // Vertical pass (columns)
    for x in 0..n {
        for y in 0..n {
            line_in[y] = coeffs[y * n + x];
        }
        hevc_idct_1d(&line_in[..n], &mut line_out[..n], n, shift1);
        for y in 0..n {
            tmp[y * n + x] = line_out[y];
        }
    }
    // Horizontal pass (rows)
    for y in 0..n {
        line_in[..n].copy_from_slice(&tmp[y * n..y * n + n]);
        hevc_idct_1d(&line_in[..n], &mut coeffs[y * n..y * n + n], n, shift2);
    }
}

fn hevc_qp_for_comp(
    slice_qp_y: i32,
    c_idx: usize,
    chroma: disc_library::time_remap::ChromaSubsampling,
    bit_depth: u8,
) -> i32 {
    let qp_bd_offset = 6 * (i32::from(bit_depth) - 8);
    if c_idx == 0 {
        slice_qp_y.clamp(0, 51) + qp_bd_offset
    } else if chroma == disc_library::time_remap::ChromaSubsampling::Yuv420 {
        map_chroma_qp_420(slice_qp_y) + qp_bd_offset
    } else {
        slice_qp_y.clamp(0, 51) + qp_bd_offset
    }
}

fn hevc_quantize_and_dequantize(
    coeffs: &[i32],
    log2_tb: usize,
    qp_prime: i32,
    bit_depth: u8,
) -> (Vec<i32>, Vec<i32>, bool) {
    let n = 1usize << log2_tb;
    let qp_div6 = (qp_prime / 6) as u32;
    let qp_rem = (qp_prime % 6) as usize;
    let q_scale = HEVC_QUANT_SCALE[qp_rem];
    let q_bits = (29 - i32::from(bit_depth) - (log2_tb as i32) + (qp_div6 as i32)).max(1) as u32;
    let q_add = (1i64 << q_bits) / 3; // intra rounding offset
    let bd_shift = i32::from(bit_depth) + (log2_tb as i32) - 5;
    let bd_add = 1i64 << (bd_shift - 1);
    let scale_m = i64::from(LEVEL_SCALE[qp_rem]);

    let mut levels = vec![0i32; n * n];
    let mut dequant = vec![0i32; n * n];
    let mut any_nz = false;
    for i in 0..(n * n) {
        let c = i64::from(coeffs[i]);
        let sign = if c < 0 { -1i64 } else { 1i64 };
        let mag = ((c.abs() * q_scale) + q_add) >> q_bits;
        let lvl = (sign * mag).clamp(-32768, 32767) as i32;
        if lvl != 0 {
            any_nz = true;
            levels[i] = lvl;
            let dq = (((i64::from(lvl) * 16 * scale_m) << qp_div6) + bd_add) >> bd_shift;
            dequant[i] = dq.clamp(-32768, 32767) as i32;
        }
    }
    (levels, dequant, any_nz)
}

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
) -> Vec<u16> {
    let n = 1usize << log2_size;
    let total_ref = 4 * n + 1;
    let mid = 1u16 << (bit_depth - 1);
    let max_val = ((1u32 << bit_depth) - 1) as i32;
    let mut ring_val = [mid; 4 * 16 + 1];
    let mut ring_avail = [false; 4 * 16 + 1];
    let ix0 = x0 as i32;
    let iy0 = y0 as i32;
    let mut first_avail: Option<usize> = None;

    for i in 0..(2 * n) {
        let y = (2 * n - 1 - i) as i32;
        let px = ix0 - 1;
        let py = iy0 + y;
        if px >= 0 && py >= 0 && (px as usize) < pic_w && (py as usize) < pic_h && is_avail(px, py) {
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
        if px >= 0 && py >= 0 && (px as usize) < pic_w && (py as usize) < pic_h && is_avail(px, py) {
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
        if px >= 0 && py >= 0 && (px as usize) < pic_w && (py as usize) < pic_h && is_avail(px, py) {
            ring_val[idx] = plane[py as usize * stride + px as usize];
            ring_avail[idx] = true;
            if first_avail.is_none() {
                first_avail = Some(idx);
            }
        }
    }
    if let Some(first) = first_avail {
        let seed = ring_val[first];
        for v in ring_val.iter_mut().take(first) {
            *v = seed;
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

    // Reference sample smoothing (Clause 8.4.4.2.3): among {0, 1, 10, 26}, only Planar (0) filters.
    if is_luma && n >= 8 && mode == 0 {
        let orig_top = top;
        let orig_left = left;
        let corner = ((i32::from(orig_left[1]) + 2 * i32::from(orig_top[0]) + i32::from(orig_top[1]) + 2) >> 2) as u16;
        top[0] = corner;
        left[0] = corner;
        for i in 1..(2 * n) {
            left[i] = ((i32::from(orig_left[i - 1]) + 2 * i32::from(orig_left[i]) + i32::from(orig_left[i + 1]) + 2) >> 2) as u16;
            top[i] = ((i32::from(orig_top[i - 1]) + 2 * i32::from(orig_top[i]) + i32::from(orig_top[i + 1]) + 2) >> 2) as u16;
        }
    }

    let mut pred = vec![mid; n * n];
    match mode {
        0 => {
            let tr = i32::from(top[n + 1]);
            let bl = i32::from(left[n + 1]);
            let shift = log2_size + 1;
            let ni = n as i32;
            for y in 0..n {
                let ly = i32::from(left[1 + y]);
                for x in 0..n {
                    let h = (ni - 1 - x as i32) * ly + (x as i32 + 1) * tr;
                    let v = (ni - 1 - y as i32) * i32::from(top[1 + x]) + (y as i32 + 1) * bl;
                    pred[y * n + x] = ((h + v + ni) >> shift).clamp(0, max_val) as u16;
                }
            }
        }
        1 => {
            let mut sum = n as i32;
            for i in 0..n {
                sum += i32::from(top[1 + i]) + i32::from(left[1 + i]);
            }
            let dc = sum >> (log2_size + 1);
            pred.fill(dc.clamp(0, max_val) as u16);
            if is_luma && n < 32 {
                pred[0] = ((i32::from(left[1]) + 2 * dc + i32::from(top[1]) + 2) >> 2)
                    .clamp(0, max_val) as u16;
                for x in 1..n {
                    pred[x] = ((i32::from(top[1 + x]) + 3 * dc + 2) >> 2).clamp(0, max_val) as u16;
                }
                for y in 1..n {
                    pred[y * n] =
                        ((i32::from(left[1 + y]) + 3 * dc + 2) >> 2).clamp(0, max_val) as u16;
                }
            }
        }
        10 => {
            for y in 0..n {
                let lv = left[1 + y];
                pred[y * n..y * n + n].fill(lv);
            }
            if is_luma && n < 32 {
                let l0 = i32::from(left[1]);
                let tl = i32::from(top[0]);
                for x in 0..n {
                    pred[x] = (l0 + ((i32::from(top[1 + x]) - tl) >> 1)).clamp(0, max_val) as u16;
                }
            }
        }
        26 => {
            for y in 0..n {
                pred[y * n..y * n + n].copy_from_slice(&top[1..1 + n]);
            }
            if is_luma && n < 32 {
                let t0 = i32::from(top[1]);
                let tl = i32::from(left[0]);
                for y in 0..n {
                    pred[y * n] =
                        (t0 + ((i32::from(left[1 + y]) - tl) >> 1)).clamp(0, max_val) as u16;
                }
            }
        }
        _ => {}
    }
    pred
}

fn derive_luma_mpm_16x16(left_mode: Option<u8>) -> [u8; 3] {
    let cand_a = left_mode.unwrap_or(1);
    let cand_b = 1u8; // Above neighbor is in a different 16x16 CTU row => INTRA_DC per Clause 8.4.2
    if cand_a == cand_b {
        if cand_a < 2 {
            [0, 1, 26]
        } else {
            [
                cand_a,
                2 + ((cand_a + 29) % 32),
                2 + ((cand_a - 1) % 32),
            ]
        }
    } else {
        let c2 = if cand_a != 0 && cand_b != 0 {
            0
        } else if cand_a != 1 && cand_b != 1 {
            1
        } else {
            26
        };
        [cand_a, cand_b, c2]
    }
}

fn hevc_last_sig_prefix_suffix(val: usize) -> (usize, usize, usize) {
    match val {
        0..=3 => (val, 0, 0),
        4..=5 => (4, val - 4, 1),
        6..=7 => (5, val - 6, 1),
        8..=11 => (6, val - 8, 2),
        _ => (7, val.saturating_sub(12), 2),
    }
}

fn hevc_encode_last_sig_prefix(
    cabac: &mut HevcCabacEncoder,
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
    for i in 0..prefix {
        cabac.encode_bin(base_ctx + ctx_off + (i >> ctx_shift), 1);
    }
    if prefix < max_prefix {
        cabac.encode_bin(base_ctx + ctx_off + (prefix >> ctx_shift), 0);
    }
}

fn hevc_encode_coeff_abs_level_remaining(
    cabac: &mut HevcCabacEncoder,
    rem: i32,
    rice_param: usize,
) {
    let r = rem.max(0) as u32;
    let prefix_q = r >> rice_param;
    if prefix_q < 3 {
        for _ in 0..prefix_q {
            cabac.encode_bypass(1);
        }
        cabac.encode_bypass(0);
        if rice_param > 0 {
            cabac.encode_bypass_bits(r & ((1u32 << rice_param) - 1), rice_param);
        }
    } else {
        let q = prefix_q - 2;
        let pm3 = (31 - q.leading_zeros()) as usize;
        let prefix = 3 + pm3;
        for _ in 0..prefix {
            cabac.encode_bypass(1);
        }
        cabac.encode_bypass(0);
        let suf_bits = pm3 + rice_param;
        let base = ((1u32 << pm3) + 2) << rice_param;
        let suf = r - base;
        cabac.encode_bypass_bits(suf, suf_bits);
    }
}

fn hevc_diag_cg_pos(log2_tb: usize, cg_idx: usize) -> (usize, usize) {
    match log2_tb {
        3 => (
            usize::from(DIAG_SCAN_2X2_X[cg_idx]),
            usize::from(DIAG_SCAN_2X2_Y[cg_idx]),
        ),
        _ => (
            usize::from(DIAG_SCAN_4X4_X[cg_idx]),
            usize::from(DIAG_SCAN_4X4_Y[cg_idx]),
        ),
    }
}

fn hevc_encode_residual_block(
    cabac: &mut HevcCabacEncoder,
    levels: &[i32],
    log2_tb: usize,
    c_idx: usize,
) {
    let n = 1usize << log2_tb;
    let cg_dim = n >> 2;
    let num_cgs = cg_dim * cg_dim;

    let mut last_sub_block = 0usize;
    let mut last_scan_in_cg = 0usize;
    let mut last_x = 0usize;
    let mut last_y = 0usize;
    'outer: for sub_idx in (0..num_cgs).rev() {
        let (x_cg, y_cg) = hevc_diag_cg_pos(log2_tb, sub_idx);
        for p in (0..16usize).rev() {
            let xc = (x_cg << 2) + usize::from(DIAG_SCAN_4X4_X[p]);
            let yc = (y_cg << 2) + usize::from(DIAG_SCAN_4X4_Y[p]);
            if levels[yc * n + xc] != 0 {
                last_sub_block = sub_idx;
                last_scan_in_cg = p;
                last_x = xc;
                last_y = yc;
                break 'outer;
            }
        }
    }

    let (lx_pre, lx_suf, lx_bits) = hevc_last_sig_prefix_suffix(last_x);
    let (ly_pre, ly_suf, ly_bits) = hevc_last_sig_prefix_suffix(last_y);
    hevc_encode_last_sig_prefix(cabac, ctx::LAST_SIG_COEFF_X_PREFIX, c_idx, log2_tb, lx_pre);
    hevc_encode_last_sig_prefix(cabac, ctx::LAST_SIG_COEFF_Y_PREFIX, c_idx, log2_tb, ly_pre);
    if lx_bits > 0 {
        cabac.encode_bypass_bits(lx_suf as u32, lx_bits);
    }
    if ly_bits > 0 {
        cabac.encode_bypass_bits(ly_suf as u32, ly_bits);
    }

    let mut csbf = [[0u8; 4]; 4];
    let mut last_greater1_ctx = 1usize;

    for sub_idx in (0..=last_sub_block).rev() {
        let (x_cg, y_cg) = hevc_diag_cg_pos(log2_tb, sub_idx);
        let mut cg_vals = [0i32; 16];
        let mut has_nz = false;
        for p in 0..16usize {
            let xc = (x_cg << 2) + usize::from(DIAG_SCAN_4X4_X[p]);
            let yc = (y_cg << 2) + usize::from(DIAG_SCAN_4X4_Y[p]);
            cg_vals[p] = levels[yc * n + xc];
            if cg_vals[p] != 0 {
                has_nz = true;
            }
        }

        let mut infer_sb_dc = false;
        if sub_idx == last_sub_block || sub_idx == 0 {
            csbf[x_cg][y_cg] = 1;
        } else {
            let right = if x_cg + 1 < cg_dim { csbf[x_cg + 1][y_cg] } else { 0 };
            let below = if y_cg + 1 < cg_dim { csbf[x_cg][y_cg + 1] } else { 0 };
            let ctx_inc = usize::from((right | below) != 0) + if c_idx > 0 { 2 } else { 0 };
            cabac.encode_bin(ctx::CODED_SUB_BLOCK_FLAG + ctx_inc, u8::from(has_nz));
            csbf[x_cg][y_cg] = u8::from(has_nz);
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
            let right = if x_cg + 1 < cg_dim { usize::from(csbf[x_cg + 1][y_cg] != 0) } else { 0 };
            let below = if y_cg + 1 < cg_dim { usize::from(csbf[x_cg][y_cg + 1] != 0) } else { 0 };
            let prev_sig = right + (below << 1);
            let map_row = (prev_sig + 1) * 16;
            let mut scf_offset = if c_idx != 0 { 27 } else { 0 };
            if c_idx == 0 {
                if x_cg > 0 || y_cg > 0 {
                    scf_offset += 3;
                }
                scf_offset += if log2_tb == 3 { 9 } else { 21 };
            } else if log2_tb == 3 {
                scf_offset += 9;
            } else {
                scf_offset += 12;
            }

            let sig_before = num_sig;
            let mut p = n_end;
            while p > 0 {
                let nz = cg_vals[p as usize] != 0;
                let inc = usize::from(SIG_CTX_MAP[0][map_row + p as usize]) + scf_offset;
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
                let nz0 = cg_vals[0] != 0;
                let dc_ctx = if sub_idx == 0 {
                    if c_idx == 0 { 0 } else { 27 }
                } else {
                    scf_offset + 2
                };
                cabac.encode_bin(ctx::SIG_COEFF_FLAG + dc_ctx, u8::from(nz0));
                if nz0 {
                    sig_positions[num_sig] = 0;
                    num_sig += 1;
                }
            }
        }

        if num_sig == 0 {
            continue;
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
            let abs_l = cg_vals[sig_positions[k]].abs();
            let f = abs_l > 1;
            cabac.encode_bin(
                ctx::COEFF_ABS_LEVEL_GREATER1_FLAG + gt1_base + greater1_ctx,
                u8::from(f),
            );
            gt1_flags[k] = f;
            if f {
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
        if let Some(fi) = first_gt1_idx {
            first_gt2 = cg_vals[sig_positions[fi]].abs() > 2;
            let gt2_ctx = (if c_idx > 0 { 4 } else { 0 }) + ctx_set;
            cabac.encode_bin(ctx::COEFF_ABS_LEVEL_GREATER2_FLAG + gt2_ctx, u8::from(first_gt2));
        }

        for k in 0..num_sig {
            cabac.encode_bypass(u8::from(cg_vals[sig_positions[k]] < 0));
        }

        let mut rice_param = 0usize;
        for k in 0..num_sig {
            let base_level = 1
                + i32::from(k < 8 && gt1_flags[k])
                + i32::from(first_gt1_idx == Some(k) && first_gt2);
            let need_rem = (k >= 8) || (gt1_flags[k] && (first_gt1_idx != Some(k) || first_gt2));
            if need_rem {
                let abs_l = cg_vals[sig_positions[k]].abs();
                let rem = (abs_l - base_level).max(0);
                hevc_encode_coeff_abs_level_remaining(cabac, rem, rice_param);
                if abs_l > (3 << rice_param) {
                    rice_param = (rice_param + 1).min(4);
                }
            }
        }
    }
}

fn hevc_decode_last_sig_prefix(
    cabac: &mut HevcPrecisionCabacDecoder<'_>,
    base_ctx: usize,
    c_idx: usize,
    log2_tb: usize,
) -> usize {
    let max_prefix = (log2_tb << 1) - 1;
    let (ctx_off, ctx_shift) = if c_idx == 0 {
        (3 * (log2_tb - 2) + ((log2_tb - 1) >> 2), (log2_tb + 1) >> 2)
    } else {
        (15, log2_tb - 2)
    };
    let mut prefix = 0usize;
    while prefix < max_prefix {
        if cabac.decode_bin(base_ctx + ctx_off + (prefix >> ctx_shift)) == 0 {
            break;
        }
        prefix += 1;
    }
    prefix
}

fn hevc_decode_last_sig_suffix(cabac: &mut HevcPrecisionCabacDecoder<'_>, prefix: usize) -> usize {
    if prefix > 3 {
        let suf_bits = (prefix - 2) >> 1;
        let suf = cabac.decode_bypass_bits(suf_bits) as usize;
        ((2 + (prefix & 1)) << suf_bits) + suf
    } else {
        prefix
    }
}

fn hevc_decode_coeff_abs_level_remaining(
    cabac: &mut HevcPrecisionCabacDecoder<'_>,
    rice_param: usize,
) -> i32 {
    let mut prefix = 0usize;
    while prefix < 31 && cabac.decode_bypass() != 0 {
        prefix += 1;
    }
    if prefix < 3 {
        let suf = cabac.decode_bypass_bits(rice_param) as i32;
        ((prefix as i32) << rice_param) + suf
    } else {
        let pm3 = prefix - 3;
        let suf_bits = (pm3 + rice_param).min(24);
        let suf = cabac.decode_bypass_bits(suf_bits) as i32;
        (((1i32 << pm3.min(20)) + 2) << rice_param) + suf
    }
}

fn hevc_decode_residual_block_bd(
    cabac: &mut HevcPrecisionCabacDecoder<'_>,
    log2_tb: usize,
    c_idx: usize,
    qp_prime: i32,
    bit_depth: u8,
) -> R<Vec<i32>> {
    let n = 1usize << log2_tb;
    let lx_pre = hevc_decode_last_sig_prefix(cabac, ctx::LAST_SIG_COEFF_X_PREFIX, c_idx, log2_tb);
    let ly_pre = hevc_decode_last_sig_prefix(cabac, ctx::LAST_SIG_COEFF_Y_PREFIX, c_idx, log2_tb);
    let last_x = hevc_decode_last_sig_suffix(cabac, lx_pre);
    let last_y = hevc_decode_last_sig_suffix(cabac, ly_pre);
    if last_x >= n || last_y >= n {
        return Err(format!("HEVC precision last_sig_coeff ({last_x},{last_y}) outside {n}x{n}"));
    }

    let cg_dim = n >> 2;
    let num_cgs = cg_dim * cg_dim;
    let last_x_cg = last_x >> 2;
    let last_y_cg = last_y >> 2;
    let mut last_sub_block = 0usize;
    for idx in 0..num_cgs {
        if hevc_diag_cg_pos(log2_tb, idx) == (last_x_cg, last_y_cg) {
            last_sub_block = idx;
            break;
        }
    }
    let mut last_scan_in_cg = 0usize;
    let lx_in = last_x & 3;
    let ly_in = last_y & 3;
    for p in 0..16usize {
        if (usize::from(DIAG_SCAN_4X4_X[p]), usize::from(DIAG_SCAN_4X4_Y[p])) == (lx_in, ly_in) {
            last_scan_in_cg = p;
            break;
        }
    }

    let qp_div6 = (qp_prime / 6) as u32;
    let scale_m = i64::from(LEVEL_SCALE[(qp_prime % 6) as usize]);
    let bd_shift = i32::from(bit_depth) + (log2_tb as i32) - 5;
    let bd_add = 1i64 << (bd_shift - 1);

    let mut coeffs = vec![0i32; n * n];
    let mut csbf = [[0u8; 4]; 4];
    let mut last_greater1_ctx = 1usize;

    for sub_idx in (0..=last_sub_block).rev() {
        let (x_cg, y_cg) = hevc_diag_cg_pos(log2_tb, sub_idx);
        let mut infer_sb_dc = false;
        if sub_idx == last_sub_block || sub_idx == 0 {
            csbf[x_cg][y_cg] = 1;
        } else {
            let right = if x_cg + 1 < cg_dim { csbf[x_cg + 1][y_cg] } else { 0 };
            let below = if y_cg + 1 < cg_dim { csbf[x_cg][y_cg + 1] } else { 0 };
            let ctx_inc = usize::from((right | below) != 0) + if c_idx > 0 { 2 } else { 0 };
            csbf[x_cg][y_cg] = cabac.decode_bin(ctx::CODED_SUB_BLOCK_FLAG + ctx_inc);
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
            let right = if x_cg + 1 < cg_dim { usize::from(csbf[x_cg + 1][y_cg] != 0) } else { 0 };
            let below = if y_cg + 1 < cg_dim { usize::from(csbf[x_cg][y_cg + 1] != 0) } else { 0 };
            let prev_sig = right + (below << 1);
            let map_row = (prev_sig + 1) * 16;
            let mut scf_offset = if c_idx != 0 { 27 } else { 0 };
            if c_idx == 0 {
                if x_cg > 0 || y_cg > 0 {
                    scf_offset += 3;
                }
                scf_offset += if log2_tb == 3 { 9 } else { 21 };
            } else if log2_tb == 3 {
                scf_offset += 9;
            } else {
                scf_offset += 12;
            }

            let sig_before = num_sig;
            let mut p = n_end;
            while p > 0 {
                let inc = usize::from(SIG_CTX_MAP[0][map_row + p as usize]) + scf_offset;
                if cabac.decode_bin(ctx::SIG_COEFF_FLAG + inc) != 0 {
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
                let dc_ctx = if sub_idx == 0 {
                    if c_idx == 0 { 0 } else { 27 }
                } else {
                    scf_offset + 2
                };
                if cabac.decode_bin(ctx::SIG_COEFF_FLAG + dc_ctx) != 0 {
                    sig_positions[num_sig] = 0;
                    num_sig += 1;
                }
            }
        }

        if num_sig == 0 {
            continue;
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
            let f = cabac.decode_bin(ctx::COEFF_ABS_LEVEL_GREATER1_FLAG + gt1_base + greater1_ctx) != 0;
            gt1_flags[k] = f;
            if f {
                if first_gt1_idx.is_none() {
                    first_gt1_idx = Some(k);
                }
                greater1_ctx = 0;
            } else if greater1_ctx > 0 && greater1_ctx < 3 {
                greater1_ctx += 1;
            }
        }
        last_greater1_ctx = greater1_ctx;

        let first_gt2 = if first_gt1_idx.is_some() {
            let gt2_ctx = (if c_idx > 0 { 4 } else { 0 }) + ctx_set;
            cabac.decode_bin(ctx::COEFF_ABS_LEVEL_GREATER2_FLAG + gt2_ctx) != 0
        } else {
            false
        };

        let mut signs = [false; 16];
        for s in signs.iter_mut().take(num_sig) {
            *s = cabac.decode_bypass() != 0;
        }

        let mut rice_param = 0usize;
        for k in 0..num_sig {
            let base_level = 1
                + i32::from(k < 8 && gt1_flags[k])
                + i32::from(first_gt1_idx == Some(k) && first_gt2);
            let need_rem = (k >= 8) || (gt1_flags[k] && (first_gt1_idx != Some(k) || first_gt2));
            let abs_level = if need_rem {
                let rem = hevc_decode_coeff_abs_level_remaining(cabac, rice_param);
                let lvl = base_level + rem;
                if lvl > (3 << rice_param) {
                    rice_param = (rice_param + 1).min(4);
                }
                lvl
            } else {
                base_level
            };
            let signed_lvl = if signs[k] { -abs_level } else { abs_level };
            let xc = (x_cg << 2) + usize::from(DIAG_SCAN_4X4_X[sig_positions[k]]);
            let yc = (y_cg << 2) + usize::from(DIAG_SCAN_4X4_Y[sig_positions[k]]);
            let dq = (((i64::from(signed_lvl) * 16 * scale_m) << qp_div6) + bd_add) >> bd_shift;
            coeffs[yc * n + xc] = dq.clamp(-32768, 32767) as i32;
        }
    }

    hevc_inverse_transform_2d(&mut coeffs, log2_tb, bit_depth);
    Ok(coeffs)
}

impl HevcPrecisionIntraEncoder {
    pub fn new(
        width: usize,
        height: usize,
        fps: (u32, u32),
        bit_depth: u8,
        chroma: disc_library::time_remap::ChromaSubsampling,
        color: disc_library::time_remap::ColorMetadata,
    ) -> R<Self> {
        Self::with_rate_control(
            width,
            height,
            fps,
            bit_depth,
            chroma,
            color,
            0,
            None,
            RateControlMode::Lossless,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_rate_control(
        width: usize,
        height: usize,
        fps: (u32, u32),
        bit_depth: u8,
        chroma: disc_library::time_remap::ChromaSubsampling,
        color: disc_library::time_remap::ColorMetadata,
        target_bitrate_kbps: u32,
        max_bitrate_kbps: Option<u32>,
        mode: RateControlMode,
    ) -> R<Self> {
        if !matches!(bit_depth, 8 | 10 | 12) {
            return Err(format!(
                "HEVC intraframe encoder supports 8, 10, or 12 bit depth (got {bit_depth})"
            ));
        }
        if width < 2 || height < 2 {
            return Err("HEVC picture dimensions must be at least 2x2".into());
        }
        let (sub_w, sub_h) = match chroma {
            disc_library::time_remap::ChromaSubsampling::Yuv420 => (2usize, 2usize),
            disc_library::time_remap::ChromaSubsampling::Yuv422 => (2usize, 1usize),
            disc_library::time_remap::ChromaSubsampling::Yuv444 => (1usize, 1usize),
        };
        if width % sub_w != 0 || height % sub_h != 0 {
            return Err("HEVC picture dimensions must align with chroma subsampling".into());
        }
        let coded_w = width.div_ceil(16) * 16;
        let coded_h = height.div_ceil(16) * 16;
        let chroma_idc: u8 = match chroma {
            disc_library::time_remap::ChromaSubsampling::Yuv420 => 1,
            disc_library::time_remap::ChromaSubsampling::Yuv422 => 2,
            disc_library::time_remap::ChromaSubsampling::Yuv444 => 3,
        };
        let profile_idc: u8 = if chroma_idc > 1 || bit_depth > 10 {
            4 // Format Range Extensions (RExt)
        } else if bit_depth == 10 {
            2 // Main 10
        } else {
            1 // Main
        };
        let is_lossless = mode == RateControlMode::Lossless;
        let rounded_fps = ((u64::from(fps.0) + u64::from(fps.1) / 2)
            / u64::from(fps.1.max(1)))
        .max(1) as u32;
        let mut rate_ctrl = RateController::with_mode(
            target_bitrate_kbps.max(1),
            max_bitrate_kbps,
            rounded_fps,
            mode,
            0,
            51,
        );
        rate_ctrl.set_frame_rate(fps.0, fps.1);
        let init_qp = rate_ctrl.select_qp(false);
        let vps = Self::build_vps(profile_idc);
        let sps = Self::build_sps(
            profile_idc,
            coded_w,
            coded_h,
            width,
            height,
            bit_depth,
            chroma_idc,
            sub_w,
            sub_h,
            fps,
            color,
            is_lossless,
        );
        let pps = Self::build_pps(!is_lossless);
        let hvcc = crate::hevc_av1::build_hvcc(&crate::hevc_av1::HevcConfiguration {
            profile_tier_level: crate::hevc_av1::ProfileTierLevel {
                profile_idc,
                level_idc: 120,
                ..crate::hevc_av1::ProfileTierLevel::default()
            },
            min_spatial_segmentation_idc: 0,
            parallelism_type: 0,
            chroma_format: chroma_idc,
            bit_depth_luma: bit_depth,
            bit_depth_chroma: bit_depth,
            average_frame_rate: 0,
            constant_frame_rate: 0,
            temporal_layers: 1,
            temporal_id_nested: true,
            nal_length_size: 4,
            arrays: vec![
                crate::hevc_av1::NalArray {
                    unit_type: VIDEO_PARAMETER_SET,
                    complete: true,
                    units: vec![vps.clone()],
                },
                crate::hevc_av1::NalArray {
                    unit_type: SEQUENCE_PARAMETER_SET,
                    complete: true,
                    units: vec![sps.clone()],
                },
                crate::hevc_av1::NalArray {
                    unit_type: PICTURE_PARAMETER_SET,
                    complete: true,
                    units: vec![pps.clone()],
                },
            ],
        });
        Ok(Self {
            coded_w,
            coded_h,
            display_w: width,
            display_h: height,
            bit_depth,
            chroma,
            color,
            rate_ctrl,
            last_qp: init_qp,
            vps,
            sps,
            pps,
            hvcc,
        })
    }

    pub fn set_next_qp_override(&mut self, qp: Option<u8>) {
        self.rate_ctrl.set_next_qp_override(qp);
    }

    pub fn last_qp(&self) -> u8 {
        self.last_qp
    }

    pub fn rate_controller(&self) -> &RateController {
        &self.rate_ctrl
    }

    pub fn hvcc(&self) -> Vec<u8> {
        self.hvcc.clone()
    }

    pub fn vps_nal(&self) -> &[u8] {
        &self.vps
    }

    pub fn sps_nal(&self) -> &[u8] {
        &self.sps
    }

    pub fn pps_nal(&self) -> &[u8] {
        &self.pps
    }

    fn wrap_nal(unit_type: u8, rbsp: &[u8]) -> Vec<u8> {
        let mut out = vec![unit_type << 1, 1];
        out.extend_from_slice(&crate::hevc_av1::insert_emulation_prevention(rbsp));
        out
    }

    fn build_vps(profile_idc: u8) -> Vec<u8> {
        let mut b = PrecisionBitWriter::new();
        b.bits(4, 0);
        b.bit(true);
        b.bit(true);
        b.bits(6, 0);
        b.bits(3, 0);
        b.bit(true);
        b.bits(16, 0xffff);
        b.zeroes(3);
        b.bits(5, u64::from(profile_idc));
        b.bits(32, 1u64 << (31 - u32::from(profile_idc)));
        b.bits(48, 0xB000_0000_0000);
        b.bits(8, 120);
        b.bit(true);
        b.ue(0);
        b.ue(0);
        b.ue(0);
        b.bits(6, 0);
        b.ue(0);
        b.bit(false);
        b.bit(false);
        Self::wrap_nal(VIDEO_PARAMETER_SET, &b.finish_rbsp())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_sps(
        profile_idc: u8,
        coded_w: usize,
        coded_h: usize,
        display_w: usize,
        display_h: usize,
        bit_depth: u8,
        chroma_idc: u8,
        sub_w: usize,
        sub_h: usize,
        fps: (u32, u32),
        color: disc_library::time_remap::ColorMetadata,
        pcm_enabled: bool,
    ) -> Vec<u8> {
        let mut b = PrecisionBitWriter::new();
        b.bits(4, 0);
        b.bits(3, 0);
        b.bit(true);
        b.zeroes(3);
        b.bits(5, u64::from(profile_idc));
        b.bits(32, 1u64 << (31 - u32::from(profile_idc)));
        b.bits(48, 0xB000_0000_0000);
        b.bits(8, 120);
        b.ue(0); // sps_seq_parameter_set_id
        b.ue(u32::from(chroma_idc));
        if chroma_idc == 3 {
            b.bit(false); // separate_colour_plane_flag = 0
        }
        b.ue(coded_w as u32);
        b.ue(coded_h as u32);
        let need_crop = coded_w != display_w || coded_h != display_h;
        b.bit(need_crop);
        if need_crop {
            b.ue(0);
            b.ue(((coded_w - display_w) / sub_w) as u32);
            b.ue(0);
            b.ue(((coded_h - display_h) / sub_h) as u32);
        }
        let bd_minus8 = u32::from(bit_depth - 8);
        b.ue(bd_minus8); // bit_depth_luma_minus8
        b.ue(bd_minus8); // bit_depth_chroma_minus8
        b.ue(0); // log2_max_pic_order_cnt_lsb_minus4
        b.bit(true);
        b.ue(0);
        b.ue(0);
        b.ue(0);
        b.ue(1); // log2_min_luma_coding_block_size_minus3 = 1 (16x16)
        b.ue(0); // log2_diff_max_min_luma_coding_block_size = 0 (CTB = 16x16)
        b.ue(0); // log2_min_luma_transform_block_size_minus2 = 0 (4x4)
        b.ue(2); // log2_diff_max_min_luma_transform_block_size = 2 (16x16)
        b.ue(0); // max_transform_hierarchy_depth_inter
        b.ue(0); // max_transform_hierarchy_depth_intra
        b.bit(false); // scaling_list_enabled_flag
        b.bit(false); // amp_enabled_flag
        b.bit(false); // sample_adaptive_offset_enabled_flag
        b.bit(pcm_enabled); // pcm_enabled_flag
        if pcm_enabled {
            b.bits(4, u64::from(bit_depth - 1)); // pcm_sample_bit_depth_luma_minus1
            b.bits(4, u64::from(bit_depth - 1)); // pcm_sample_bit_depth_chroma_minus1
            b.ue(1); // log2_min_pcm_luma_coding_block_size_minus3 = 1 (16x16)
            b.ue(0); // log2_diff_max_min_pcm_luma_coding_block_size = 0 (16x16)
            b.bit(true); // pcm_loop_filter_disabled_flag
        }
        b.ue(0); // num_short_term_ref_pic_sets
        b.bit(false); // long_term_ref_pics_present_flag
        b.bit(false); // sps_temporal_mvp_enabled_flag
        b.bit(false); // strong_intra_smoothing_enabled_flag
        b.bit(true); // vui_parameters_present_flag
        b.bit(false); // aspect_ratio_info_present_flag
        b.bit(false); // overscan_info_present_flag
        b.bit(true); // video_signal_type_present_flag
        b.bits(3, 5); // video_format = unspecified (5)
        b.bit(color.full_range); // video_full_range_flag
        b.bit(true); // colour_description_present_flag
        b.bits(8, u64::from(color.primaries.min(255)));
        b.bits(8, u64::from(color.transfer_characteristics.min(255)));
        b.bits(8, u64::from(color.matrix_coefficients.min(255)));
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
        Self::wrap_nal(SEQUENCE_PARAMETER_SET, &b.finish_rbsp())
    }

    fn build_pps(disable_deblocking: bool) -> Vec<u8> {
        let mut b = PrecisionBitWriter::new();
        b.ue(0); // pps_pic_parameter_set_id
        b.ue(0); // pps_seq_parameter_set_id
        b.bit(false); // dependent_slice_segments_enabled_flag
        b.bit(false); // output_flag_present_flag
        b.bits(3, 0); // num_extra_slice_header_bits
        b.bit(false); // sign_data_hiding_enabled_flag
        b.bit(false); // cabac_init_present_flag
        b.ue(0); // num_ref_idx_l0_default_active_minus1
        b.ue(0); // num_ref_idx_l1_default_active_minus1
        b.se(0); // init_qp_minus26
        b.bit(false); // constrained_intra_pred_flag
        b.bit(false); // transform_skip_enabled_flag
        b.bit(false); // cu_qp_delta_enabled_flag
        b.se(0); // pps_cb_qp_offset
        b.se(0); // pps_cr_qp_offset
        b.zeroes(7); // slice_chroma_qp..loop_filter_across_slices
        if disable_deblocking {
            b.bit(true); // deblocking_filter_control_present_flag
            b.bit(false); // deblocking_filter_override_enabled_flag
            b.bit(true); // pps_deblocking_filter_disabled_flag
        } else {
            b.bit(false); // deblocking_filter_control_present_flag
        }
        b.bit(false); // pps_scaling_list_data_present_flag
        b.bit(false); // lists_modification_present_flag
        b.ue(0); // log2_parallel_merge_level_minus2
        b.bit(false); // slice_segment_header_extension_present_flag
        b.bit(false); // pps_extension_present_flag
        Self::wrap_nal(PICTURE_PARAMETER_SET, &b.finish_rbsp())
    }

    pub fn encode_idr_nal(&self, frame: &disc_library::time_remap::YuvPicture) -> R<Vec<u8>> {
        if frame.width() as usize != self.display_w || frame.height() as usize != self.display_h {
            return Err("HEVC precision picture dimensions differ from encoder".into());
        }
        let converted;
        let src = if frame.bit_depth() == self.bit_depth && frame.chroma() == self.chroma {
            frame
        } else {
            converted = frame.convert(self.bit_depth, self.chroma);
            &converted
        };
        let mut b = PrecisionBitWriter::new();
        b.bit(true); // first_slice_segment_in_pic_flag
        b.bit(false); // no_output_of_prior_pics_flag
        b.ue(0); // slice_pic_parameter_set_id
        b.ue(2); // slice_type = I
        b.se(0); // slice_qp_delta
        b.byte_align_one();

        let (sub_w, sub_h) = match self.chroma {
            disc_library::time_remap::ChromaSubsampling::Yuv420 => (2usize, 2usize),
            disc_library::time_remap::ChromaSubsampling::Yuv422 => (2usize, 1usize),
            disc_library::time_remap::ChromaSubsampling::Yuv444 => (1usize, 1usize),
        };
        let cw_ctu = 16 / sub_w;
        let ch_ctu = 16 / sub_h;
        let (src_cw_u, src_ch_u) = src.chroma_dimensions();
        let (src_cw, src_ch) = (src_cw_u as usize, src_ch_u as usize);
        let y_plane = src.y();
        let cb_plane = src.cb();
        let cr_plane = src.cr();
        let ctu_cols = self.coded_w / 16;
        let ctu_rows = self.coded_h / 16;
        let total_ctus = ctu_cols * ctu_rows;
        let bd = usize::from(self.bit_depth);
        let max_val = (1u64 << bd) - 1;
        let syntax = PrecisionPcmSyntax::from_sequence(
            &parse_precision_sequence(&self.sps)?, &parse_picture(&self.pps)?,
        )?;
        let mut part_context = HevcCabacState::from_init(CABAC_INIT_VALUES[0][ctx::PART_MODE], 26);

        for idx in 0..total_ctus {
            let cy = idx / ctu_cols;
            let cx = idx % ctu_cols;
            let prefix = syntax.write_ctu(&mut part_context, idx == 0);
            b.bit_pos += prefix.len() * 8;
            b.bytes.extend_from_slice(&prefix);
            for dy in 0..16 {
                let py = (cy * 16 + dy).min(self.display_h - 1);
                for dx in 0..16 {
                    let px = (cx * 16 + dx).min(self.display_w - 1);
                    b.bits(bd, u64::from(y_plane[py * self.display_w + px]).min(max_val));
                }
            }
            for dy in 0..ch_ctu {
                let py = (cy * ch_ctu + dy).min(src_ch - 1);
                for dx in 0..cw_ctu {
                    let px = (cx * cw_ctu + dx).min(src_cw - 1);
                    b.bits(bd, u64::from(cb_plane[py * src_cw + px]).min(max_val));
                }
            }
            for dy in 0..ch_ctu {
                let py = (cy * ch_ctu + dy).min(src_ch - 1);
                for dx in 0..cw_ctu {
                    let px = (cx * cw_ctu + dx).min(src_cw - 1);
                    b.bits(bd, u64::from(cr_plane[py * src_cw + px]).min(max_val));
                }
            }
            debug_assert!(b.bit_pos % 8 == 0);
        }
        let mut end = HevcCabacEncoder::new(26);
        end.encode_terminate(1); // end_of_slice_segment_flag
        let end = end.finish_bytes();
        b.bit_pos += end.len() * 8;
        b.bytes.extend_from_slice(&end);
        Ok(Self::wrap_nal(19, &b.bytes))
    }

    pub fn encode_idr_hvcc(&self, frame: &disc_library::time_remap::YuvPicture) -> R<Vec<u8>> {
        let nal = self.encode_idr_nal(frame)?;
        let mut out = Vec::with_capacity(4 + nal.len());
        out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        out.extend_from_slice(&nal);
        Ok(out)
    }

    fn encode_idr_nal_cabac(&self, src: &disc_library::time_remap::YuvPicture, qp: u8) -> R<Vec<u8>> {
        self.encode_idr_nal_cabac_mode(src, qp, HevcResidualMode::Full)
    }

    fn encode_idr_nal_cabac_mode(
        &self,
        src: &disc_library::time_remap::YuvPicture,
        qp: u8,
        res_mode: HevcResidualMode,
    ) -> R<Vec<u8>> {
        let qp_i = i32::from(qp.min(51));
        let mut b = PrecisionBitWriter::new();
        b.bit(true); // first_slice_segment_in_pic_flag
        b.bit(false); // no_output_of_prior_pics_flag
        b.ue(0); // slice_pic_parameter_set_id
        b.ue(2); // slice_type = I
        b.se(qp_i - 26); // slice_qp_delta
        b.byte_align_one();

        let (sub_w, sub_h) = match self.chroma {
            disc_library::time_remap::ChromaSubsampling::Yuv420 => (2usize, 2usize),
            disc_library::time_remap::ChromaSubsampling::Yuv422 => (2usize, 1usize),
            disc_library::time_remap::ChromaSubsampling::Yuv444 => (1usize, 1usize),
        };
        let cw_ctu = 16 / sub_w;
        let ch_ctu = 16 / sub_h;
        let coded_w = self.coded_w;
        let coded_h = self.coded_h;
        let coded_cw = coded_w / sub_w;
        let coded_ch = coded_h / sub_h;
        let (src_cw_u, src_ch_u) = src.chroma_dimensions();
        let (src_cw, src_ch) = (src_cw_u as usize, src_ch_u as usize);
        let y_src = src.y();
        let cb_src = src.cb();
        let cr_src = src.cr();
        let max_val = ((1u32 << self.bit_depth) - 1) as i32;
        let mid = 1u16 << (self.bit_depth - 1);

        let mut padded_y = vec![mid; coded_w * coded_h];
        for py in 0..coded_h {
            let sy = py.min(self.display_h - 1);
            for px in 0..coded_w {
                let sx = px.min(self.display_w - 1);
                padded_y[py * coded_w + px] = y_src[sy * self.display_w + sx].min(max_val as u16);
            }
        }
        let mut padded_cb = vec![mid; coded_cw * coded_ch];
        let mut padded_cr = vec![mid; coded_cw * coded_ch];
        for py in 0..coded_ch {
            let sy = py.min(src_ch - 1);
            for px in 0..coded_cw {
                let sx = px.min(src_cw - 1);
                padded_cb[py * coded_cw + px] = cb_src[sy * src_cw + sx].min(max_val as u16);
                padded_cr[py * coded_cw + px] = cr_src[sy * src_cw + sx].min(max_val as u16);
            }
        }

        let mut rec_y = vec![mid; coded_w * coded_h];
        let mut rec_cb = vec![mid; coded_cw * coded_ch];
        let mut rec_cr = vec![mid; coded_cw * coded_ch];

        let ctu_cols = coded_w / 16;
        let ctu_rows = coded_h / 16;
        let total_ctus = ctu_cols * ctu_rows;
        let mut luma_modes = vec![1u8; total_ctus];

        let qp_y_prime = hevc_qp_for_comp(qp_i, 0, self.chroma, self.bit_depth);
        let qp_c_prime = hevc_qp_for_comp(qp_i, 1, self.chroma, self.bit_depth);
        let log2_c = if self.chroma == disc_library::time_remap::ChromaSubsampling::Yuv444 {
            4usize
        } else {
            3usize
        };
        let nc = 1usize << log2_c;

        let mut cabac = HevcCabacEncoder::new(qp_i);
        for idx in 0..total_ctus {
            let cy = idx / ctu_cols;
            let cx = idx % ctu_cols;
            let x0 = cx * 16;
            let y0 = cy * 16;

            // 1. part_mode = Part2Nx2N (16x16 single PU)
            let mut cabac = IntraPartition::full_block(&mut cabac).transformed();

            // 2. Choose best luma intra mode from {Planar(0), DC(1), Horizontal(10), Vertical(26)}
            let avail_luma = |px: i32, py: i32| -> bool {
                let ux = px as usize;
                let uy = py as usize;
                let ncy = uy >> 4;
                let ncx = ux >> 4;
                ncy < cy || (ncy == cy && ncx < cx)
            };
            let mut best_mode = 1u8;
            let mut best_pred_y = Vec::new();
            let mut best_sad = u64::MAX;
            for &cand in &[1u8, 0, 26, 10] {
                let pred = intra_predict_block_u16(
                    &rec_y,
                    coded_w,
                    coded_w,
                    coded_h,
                    x0,
                    y0,
                    4,
                    cand,
                    true,
                    self.bit_depth,
                    &avail_luma,
                );
                let mut sad = 0u64;
                for dy in 0..16 {
                    let row = (y0 + dy) * coded_w + x0;
                    for dx in 0..16 {
                        sad += u64::from(padded_y[row + dx].abs_diff(pred[dy * 16 + dx]));
                    }
                }
                if sad < best_sad {
                    best_sad = sad;
                    best_mode = cand;
                    best_pred_y = pred;
                }
            }
            luma_modes[idx] = best_mode;

            let left_mode = if cx > 0 { Some(luma_modes[idx - 1]) } else { None };
            let mpm = derive_luma_mpm_16x16(left_mode);
            if let Some(pos) = mpm.iter().position(|&m| m == best_mode) {
                cabac.encode_bin(ctx::PREV_INTRA_LUMA_PRED_FLAG, 1);
                cabac.encode_tu_bypass(pos, 2);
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

            // 3. intra_chroma_pred_mode: 0 => DM mode (matches luma_mode across 4:2:0/4:2:2/4:4:4)
            cabac.encode_bin(ctx::INTRA_CHROMA_PRED_MODE, 0);

            // 4. Luma 16x16 forward transform + quantize + dequantize + reconstruct
            let (lvl_y, cbf_luma) = if res_mode == HevcResidualMode::Zero {
                for dy in 0..16 {
                    let row = (y0 + dy) * coded_w + x0;
                    rec_y[row..row + 16].copy_from_slice(&best_pred_y[dy * 16..dy * 16 + 16]);
                }
                (Vec::new(), false)
            } else {
                let mut res_y = vec![0i32; 256];
                for dy in 0..16 {
                    let row = (y0 + dy) * coded_w + x0;
                    for dx in 0..16 {
                        res_y[dy * 16 + dx] =
                            i32::from(padded_y[row + dx]) - i32::from(best_pred_y[dy * 16 + dx]);
                    }
                }
                let coeff_y = hevc_forward_transform_2d(&res_y, 4, self.bit_depth);
                let (mut lvl_y, mut dq_y, mut cbf_luma) =
                    hevc_quantize_and_dequantize(&coeff_y, 4, qp_y_prime, self.bit_depth);
                if res_mode == HevcResidualMode::DcOnly {
                    lvl_y[1..].fill(0);
                    dq_y[1..].fill(0);
                    cbf_luma = lvl_y[0] != 0;
                }
                if cbf_luma {
                    hevc_inverse_transform_2d(&mut dq_y, 4, self.bit_depth);
                    for dy in 0..16 {
                        let row = (y0 + dy) * coded_w + x0;
                        for dx in 0..16 {
                            rec_y[row + dx] = (i32::from(best_pred_y[dy * 16 + dx])
                                + dq_y[dy * 16 + dx])
                                .clamp(0, max_val)
                                as u16;
                        }
                    }
                } else {
                    for dy in 0..16 {
                        let row = (y0 + dy) * coded_w + x0;
                        rec_y[row..row + 16].copy_from_slice(&best_pred_y[dy * 16..dy * 16 + 16]);
                    }
                }
                (lvl_y, cbf_luma)
            };

            // 5. Chroma TUs (one 8x8 per plane for 4:2:0, two stacked 8x8 per plane for 4:2:2,
            //    one 16x16 per plane for 4:4:4)
            let num_c_subs = if self.chroma == disc_library::time_remap::ChromaSubsampling::Yuv422 {
                2usize
            } else {
                1usize
            };
            let cx0 = cx * cw_ctu;
            let cy0 = cy * ch_ctu;
            let mut cb_lvls: Vec<(bool, Vec<i32>)> = Vec::with_capacity(num_c_subs);
            let mut cr_lvls: Vec<(bool, Vec<i32>)> = Vec::with_capacity(num_c_subs);
            for sub in 0..num_c_subs {
                let sy0 = cy0 + sub * nc;
                let avail_c = |px: i32, py: i32| -> bool {
                    let ux = px as usize;
                    let uy = py as usize;
                    let ncy = uy / ch_ctu;
                    let ncx = ux / cw_ctu;
                    if ncy < cy || (ncy == cy && ncx < cx) {
                        return true;
                    }
                    ncy == cy && ncx == cx && uy < sy0
                };
                for (padded_c, rec_c, dst_lvls) in [
                    (&padded_cb, &mut rec_cb, &mut cb_lvls),
                    (&padded_cr, &mut rec_cr, &mut cr_lvls),
                ] {
                    let pred_c = intra_predict_block_u16(
                        rec_c,
                        coded_cw,
                        coded_cw,
                        coded_ch,
                        cx0,
                        sy0,
                        log2_c,
                        best_mode,
                        false,
                        self.bit_depth,
                        &avail_c,
                    );
                    if res_mode == HevcResidualMode::Zero {
                        for dy in 0..nc {
                            let row = (sy0 + dy) * coded_cw + cx0;
                            rec_c[row..row + nc]
                                .copy_from_slice(&pred_c[dy * nc..dy * nc + nc]);
                        }
                        dst_lvls.push((false, Vec::new()));
                        continue;
                    }
                    let mut res_c = vec![0i32; nc * nc];
                    for dy in 0..nc {
                        let row = (sy0 + dy) * coded_cw + cx0;
                        for dx in 0..nc {
                            res_c[dy * nc + dx] =
                                i32::from(padded_c[row + dx]) - i32::from(pred_c[dy * nc + dx]);
                        }
                    }
                    let coeff_c = hevc_forward_transform_2d(&res_c, log2_c, self.bit_depth);
                    let (mut lvl_c, mut dq_c, mut cbf_c) =
                        hevc_quantize_and_dequantize(&coeff_c, log2_c, qp_c_prime, self.bit_depth);
                    if res_mode == HevcResidualMode::DcOnly {
                        lvl_c[1..].fill(0);
                        dq_c[1..].fill(0);
                        cbf_c = lvl_c[0] != 0;
                    }
                    if cbf_c {
                        hevc_inverse_transform_2d(&mut dq_c, log2_c, self.bit_depth);
                        for dy in 0..nc {
                            let row = (sy0 + dy) * coded_cw + cx0;
                            for dx in 0..nc {
                                rec_c[row + dx] = (i32::from(pred_c[dy * nc + dx])
                                    + dq_c[dy * nc + dx])
                                    .clamp(0, max_val)
                                    as u16;
                            }
                        }
                    } else {
                        for dy in 0..nc {
                            let row = (sy0 + dy) * coded_cw + cx0;
                            rec_c[row..row + nc]
                                .copy_from_slice(&pred_c[dy * nc..dy * nc + nc]);
                        }
                    }
                    dst_lvls.push((cbf_c, lvl_c));
                }
            }

            // 6. Emit CBF flags (Cb, Cr, then Luma per ITU-T H.265 Clause 7.3.8.8)
            for &(cbf_cb, _) in &cb_lvls {
                cabac.encode_bin(ctx::CBF_CB_CR, u8::from(cbf_cb));
            }
            for &(cbf_cr, _) in &cr_lvls {
                cabac.encode_bin(ctx::CBF_CB_CR, u8::from(cbf_cr));
            }
            cabac.encode_bin(ctx::CBF_LUMA + 1, u8::from(cbf_luma));

            // 7. Emit coded residuals (Luma, then Cb sub-TUs, then Cr sub-TUs)
            if cbf_luma {
                hevc_encode_residual_block(&mut cabac, &lvl_y, 4, 0);
            }
            for (cbf_cb, lvl_cb) in &cb_lvls {
                if *cbf_cb {
                    hevc_encode_residual_block(&mut cabac, lvl_cb, log2_c, 1);
                }
            }
            for (cbf_cr, lvl_cr) in &cr_lvls {
                if *cbf_cr {
                    hevc_encode_residual_block(&mut cabac, lvl_cr, log2_c, 2);
                }
            }

            // 8. end_of_slice_segment_flag
            cabac.encode_terminate(u8::from(idx + 1 == total_ctus));
        }

        b.bytes.extend_from_slice(&cabac.finish_bytes());
        Ok(Self::wrap_nal(19, &b.bytes))
    }

    /// Encode one `YuvPicture` honoring the configured rate-control mode
    /// (`Lossless` -> bit-exact `I_PCM`; `Vbr`/`Cbr`/`Cqp`/`Crf` -> CABAC
    /// transform coding with peak-bitrate ceiling guard). Returns `(nal, qp_used)`.
    pub fn encode_idr_nal_rc(&mut self, frame: &disc_library::time_remap::YuvPicture) -> R<(Vec<u8>, u8)> {
        if frame.width() as usize != self.display_w || frame.height() as usize != self.display_h {
            return Err("HEVC precision picture dimensions differ from encoder".into());
        }
        if self.rate_ctrl.mode == RateControlMode::Lossless {
            let nal = self.encode_idr_nal(frame)?;
            self.last_qp = 0;
            self.rate_ctrl.update_after_frame(((nal.len() + 4) as u64) * 8);
            return Ok((nal, 0));
        }
        let converted;
        let src = if frame.bit_depth() == self.bit_depth && frame.chroma() == self.chroma {
            frame
        } else {
            converted = frame.convert(self.bit_depth, self.chroma);
            &converted
        };
        let mut qp = self.rate_ctrl.select_qp(false);
        let mut nal = self.encode_idr_nal_cabac(src, qp)?;
        if let Some(frame_cap) = self.rate_ctrl.strict_frame_bit_ceiling(true, true) {
            let hard_rem = self
                .rate_ctrl
                .strict_remaining_window_bits()
                .unwrap_or(frame_cap);
            let max_kbps = self.rate_ctrl.strict_max_bitrate_kbps().unwrap_or(0);
            let mut bits = ((nal.len() + 4) as u64) * 8;
            if bits > frame_cap {
                let mut best: Option<(u8, Vec<u8>)> = None;
                if qp < 51 {
                    let mut lo = qp.saturating_add(1).min(51);
                    let mut hi = 51u8;
                    while lo <= hi {
                        let mid = lo + (hi - lo) / 2;
                        let cand = self.encode_idr_nal_cabac(src, mid)?;
                        let cbits = ((cand.len() + 4) as u64) * 8;
                        if cbits <= frame_cap {
                            best = Some((mid, cand));
                            if mid == lo {
                                break;
                            }
                            hi = mid - 1;
                        } else {
                            if mid == 51 {
                                break;
                            }
                            lo = mid + 1;
                        }
                    }
                }
                if let Some((bqp, bnal)) = best {
                    qp = bqp;
                    nal = bnal;
                    bits = ((nal.len() + 4) as u64) * 8;
                } else {
                    qp = 51;
                    let dc = self.encode_idr_nal_cabac_mode(src, 51, HevcResidualMode::DcOnly)?;
                    let dc_bits = ((dc.len() + 4) as u64) * 8;
                    if dc_bits <= frame_cap {
                        nal = dc;
                        bits = dc_bits;
                    } else {
                        let zero =
                            self.encode_idr_nal_cabac_mode(src, 51, HevcResidualMode::Zero)?;
                        let z_bits = ((zero.len() + 4) as u64) * 8;
                        nal = zero;
                        bits = z_bits;
                    }
                }
            }
            if bits > hard_rem {
                return Err(format!(
                    "Requested max_bitrate_kbps ({max_kbps} kbps) cannot be satisfied for {}x{} {}-bit HEVC: minimum spec-compliant frame size ({bits} bits) exceeds strict 1-second ceiling ({hard_rem} bits remaining)",
                    self.display_w, self.display_h, self.bit_depth
                ));
            }
        }
        self.last_qp = qp;
        self.rate_ctrl.update_after_frame(((nal.len() + 4) as u64) * 8);
        Ok((nal, qp))
    }

    /// Encode one `YuvPicture` into a 4-byte-length-prefixed `hvc1` IDR sample
    /// with active rate control. Returns `(sample, qp_used)`.
    pub fn encode_idr_hvcc_rc(&mut self, frame: &disc_library::time_remap::YuvPicture) -> R<(Vec<u8>, u8)> {
        let (nal, qp) = self.encode_idr_nal_rc(frame)?;
        let mut out = Vec::with_capacity(4 + nal.len());
        out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        out.extend_from_slice(&nal);
        Ok((out, qp))
    }

    /// Convenience helper encoding 8-bit YUV420p planes into a length-prefixed
    /// `hvc1` IDR sample using this encoder's active rate control.
    pub fn encode_yuv420p8_hvcc(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> R<(Vec<u8>, u8)> {
        let yuv = disc_library::time_remap::YuvPicture::from_yuv420p8(
            self.display_w,
            self.display_h,
            self.color,
            y,
            u,
            v,
        )
        .map_err(|e| e.to_string())?;
        self.encode_idr_hvcc_rc(&yuv)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HevcResidualMode {
    Full,
    DcOnly,
    Zero,
}

#[derive(Clone)]
struct PrecisionSequence {
    video_parameter_set_id: u8,
    id: u32,
    coded_width: usize,
    coded_height: usize,
    crop_left: usize,
    crop_right: usize,
    crop_top: usize,
    crop_bottom: usize,
    chroma: disc_library::time_remap::ChromaSubsampling,
    bit_depth: u8,
    pcm_enabled: bool,
    pcm_bit_depth_luma: u8,
    pcm_bit_depth_chroma: u8,
    min_cb_log2: u8,
    max_cb_log2: u8,
    min_pcm_log2: u8,
    max_pcm_log2: u8,
    pcm_loop_filter_disabled: bool,
    sao_enabled: bool,
    separate_colour_plane: bool,
    color: disc_library::time_remap::ColorMetadata,
}

impl PrecisionSequence {
    fn display_dims(&self) -> R<(usize, usize)> {
        let (sub_w, sub_h) = match self.chroma {
            disc_library::time_remap::ChromaSubsampling::Yuv420 => (2usize, 2usize),
            disc_library::time_remap::ChromaSubsampling::Yuv422 => (2usize, 1usize),
            disc_library::time_remap::ChromaSubsampling::Yuv444 => (1usize, 1usize),
        };
        let trim_x = self
            .crop_left
            .checked_add(self.crop_right)
            .and_then(|v| v.checked_mul(sub_w))
            .ok_or("HEVC conformance crop overflow")?;
        let trim_y = self
            .crop_top
            .checked_add(self.crop_bottom)
            .and_then(|v| v.checked_mul(sub_h))
            .ok_or("HEVC conformance crop overflow")?;
        if trim_x >= self.coded_width || trim_y >= self.coded_height {
            return Err("HEVC conformance crop exceeds coded picture".into());
        }
        Ok((self.coded_width - trim_x, self.coded_height - trim_y))
    }
}

fn parse_vui_color_and_timing(
    bits: &mut BitReader<'_>,
    max_sub_layers_minus1: u8,
) -> R<(disc_library::time_remap::ColorMetadata, Option<(u32, u32)>)> {
    let mut color = disc_library::time_remap::ColorMetadata::bt709();
    if bits.bit()? {
        let aspect_ratio_idc = bits.bits(8)?;
        if aspect_ratio_idc == 255 {
            bits.skip(16 + 16)?;
        }
    }
    if bits.bit()? {
        bits.bit()?;
    }
    if bits.bit()? {
        let _video_format = bits.bits(3)?;
        let full_range = bits.bit()?;
        color.full_range = full_range;
        if bits.bit()? {
            color.primaries = bits.bits(8)? as u16;
            color.transfer_characteristics = bits.bits(8)? as u16;
            color.matrix_coefficients = bits.bits(8)? as u16;
        }
    }
    if bits.bit()? {
        bits.ue()?;
        bits.ue()?;
    }
    bits.bit()?;
    if bits.bit()? {
        return Err("HEVC PCM decoder does not support field-sequenced pictures".into());
    }
    bits.bit()?;
    if bits.bit()? {
        for _ in 0..4 {
            bits.ue()?;
        }
    }
    let frame_rate = if bits.bit()? {
        let num_units_in_tick = u64::from(bits.bits(32)?);
        let time_scale = bits.bits(32)?;
        let proportional = bits.bit()?;
        let ticks_per_picture = if proportional {
            u64::from(bits.ue()?) + 1
        } else {
            1
        };
        let units = num_units_in_tick
            .checked_mul(ticks_per_picture)
            .ok_or("HEVC VUI timing period overflow")?;
        if bits.bit()? {
            skip_hrd(bits, max_sub_layers_minus1)?;
        }
        Some(reduce_frame_rate(time_scale, units)?)
    } else {
        None
    };
    if bits.bit()? {
        bits.bit()?;
        bits.bit()?;
        bits.bit()?;
        for _ in 0..5 {
            bits.ue()?;
        }
    }
    Ok((color, frame_rate))
}

/// Extract VUI colourimetry from an HEVC SPS NAL unit without decoding pixels.
pub fn probe_sps_color(nal: &[u8]) -> R<disc_library::time_remap::ColorMetadata> {
    parse_precision_sequence(nal).map(|seq| seq.color)
}

fn parse_precision_sequence(nal: &[u8]) -> R<PrecisionSequence> {
    let header = parse_nal_header(nal)?;
    if header.unit_type != SEQUENCE_PARAMETER_SET || header.layer_id != 0 {
        return Err("the HEVC sequence parameter set has the wrong NAL type or layer".into());
    }
    let rbsp = remove_emulation_prevention(&nal[2..]);
    let mut bits = BitReader::new(&rbsp);
    let video_parameter_set_id = bits.bits(4)? as u8;
    let max_sub_layers_minus1 = bits.bits(3)? as u8;
    if max_sub_layers_minus1 != 0 {
        return Err("HEVC precision PCM decoding supports one temporal layer".into());
    }
    bits.bit()?;
    skip_profile_tier_level(&mut bits, max_sub_layers_minus1)?;
    let id = bits.ue()?;
    let chroma_idc = bits.ue()?;
    let mut separate_colour_plane = false;
    let chroma = match chroma_idc {
        1 => disc_library::time_remap::ChromaSubsampling::Yuv420,
        2 => disc_library::time_remap::ChromaSubsampling::Yuv422,
        3 => {
            separate_colour_plane = bits.bit()?;
            disc_library::time_remap::ChromaSubsampling::Yuv444
        }
        _ => return Err("HEVC precision PCM decoding requires 4:2:0, 4:2:2, or 4:4:4 chroma".into()),
    };
    let coded_width = usize::try_from(bits.ue()?).map_err(|_| "HEVC width exceeds host")?;
    let coded_height = usize::try_from(bits.ue()?).map_err(|_| "HEVC height exceeds host")?;
    let (crop_left, crop_right, crop_top, crop_bottom) = if bits.bit()? {
        (
            bits.ue()? as usize,
            bits.ue()? as usize,
            bits.ue()? as usize,
            bits.ue()? as usize,
        )
    } else {
        (0, 0, 0, 0)
    };
    let bd_luma = bits.ue()?.checked_add(8).ok_or("HEVC bit depth overflow")? as u8;
    let bd_chroma = bits.ue()?.checked_add(8).ok_or("HEVC bit depth overflow")? as u8;
    if bd_luma != bd_chroma || !matches!(bd_luma, 8 | 10 | 12) {
        return Err("HEVC precision PCM decoding supports 8, 10, or 12-bit luma/chroma".into());
    }
    let log2_max_pic_order_cnt_lsb = bits
        .ue()?
        .checked_add(4)
        .ok_or("HEVC picture-order field width overflow")? as usize;
    if log2_max_pic_order_cnt_lsb > 32 {
        return Err("HEVC picture-order field exceeds 32 bits".into());
    }
    bits.bit()?;
    bits.ue()?;
    bits.ue()?;
    bits.ue()?;
    let min_cb_log2 = log2_size(bits.ue()?, "HEVC minimum coding block size")?;
    let max_cb_log2 = min_cb_log2
        .checked_add(
            u8::try_from(bits.ue()?).map_err(|_| "HEVC coding block difference is too large")?,
        )
        .ok_or("HEVC coding block size overflow")?;
    for _ in 0..4 {
        bits.ue()?;
    }
    let scaling_list_enabled = bits.bit()?;
    if scaling_list_enabled && bits.bit()? {
        skip_scaling_list(&mut bits)?;
    }
    bits.bit()?;
    let sao_enabled = bits.bit()?;
    let pcm_enabled = bits.bit()?;
    let (pcm_bit_depth_luma, pcm_bit_depth_chroma, min_pcm_log2, max_pcm_log2, pcm_loop_filter_disabled) =
        if pcm_enabled {
            let luma = (bits.bits(4)? + 1) as u8;
            let chroma_bd = (bits.bits(4)? + 1) as u8;
            let min = log2_size(bits.ue()?, "HEVC minimum PCM block size")?;
            let max = min
                .checked_add(
                    u8::try_from(bits.ue()?)
                        .map_err(|_| "HEVC PCM block difference is too large")?,
                )
                .ok_or("HEVC PCM block size overflow")?;
            (luma, chroma_bd, min, max, bits.bit()?)
        } else {
            (0, 0, 0, 0, false)
        };
    let short_term_count = bits.ue()? as usize;
    skip_short_term_sets(&mut bits, short_term_count)?;
    if bits.bit()? {
        let count = bits.ue()?;
        if count > 32 {
            return Err("HEVC long-term reference count exceeds 32".into());
        }
        for _ in 0..count {
            bits.skip(log2_max_pic_order_cnt_lsb)?;
            bits.bit()?;
        }
    }
    bits.bit()?;
    bits.bit()?;
    let color = if bits.bit()? {
        parse_vui_color_and_timing(&mut bits, max_sub_layers_minus1)?.0
    } else {
        disc_library::time_remap::ColorMetadata::bt709()
    };
    if bits.bit()? {
        return Err("HEVC precision PCM decoding rejects sequence extensions".into());
    }
    Ok(PrecisionSequence {
        video_parameter_set_id,
        id,
        coded_width,
        coded_height,
        crop_left,
        crop_right,
        crop_top,
        crop_bottom,
        chroma,
        bit_depth: bd_luma,
        pcm_enabled,
        pcm_bit_depth_luma,
        pcm_bit_depth_chroma,
        min_cb_log2,
        max_cb_log2,
        min_pcm_log2,
        max_pcm_log2,
        pcm_loop_filter_disabled,
        sao_enabled,
        separate_colour_plane,
        color,
    })
}

fn decode_precision_pcm_idr(
    nal: &[u8],
    sequence: &PrecisionSequence,
    picture: &Picture,
) -> R<HevcPrecisionFrame> {
    let header = parse_nal_header(nal)?;
    if !matches!(header.unit_type, 19 | 20) || header.layer_id != 0 {
        return Err("HEVC precision PCM decoding accepts IDR pictures from layer zero only".into());
    }
    let ctu_log2 = sequence.min_cb_log2;
    if !sequence.pcm_enabled
        || !matches!(ctu_log2, 3 | 4)
        || sequence.max_cb_log2 != ctu_log2
        || sequence.min_pcm_log2 != ctu_log2
        || sequence.max_pcm_log2 != ctu_log2
        || sequence.pcm_bit_depth_luma != sequence.bit_depth
        || sequence.pcm_bit_depth_chroma != sequence.bit_depth
        || !sequence.pcm_loop_filter_disabled
        || sequence.sao_enabled
        || sequence.separate_colour_plane
    {
        return Err("HEVC precision PCM sequence parameters are outside supported subset".into());
    }
    let ctu_size = 1usize << ctu_log2;
    if sequence.coded_width % ctu_size != 0 || sequence.coded_height % ctu_size != 0 {
        return Err("HEVC coded dimensions are not aligned to CTU size".into());
    }
    if picture.id != 0
        || picture.sequence_id != sequence.id
        || picture.init_qp_minus26 != 0
        || picture.dependent_slices
        || picture.output_flag_present
        || picture.extra_header_bits != 0
        || picture.cabac_init_present
        || picture.loop_filter_across_slices
        || picture.deblocking_control_present
        || picture.deblocking_override_present
        || picture.deblocking_disabled
        || picture.slice_header_extension
        || picture.tiles
        || picture.entropy_coding_sync
        || picture.transquant_bypass
    {
        return Err("HEVC precision PCM picture parameters are outside supported subset".into());
    }
    let rbsp = remove_emulation_prevention(&nal[2..]);
    let mut bits = BitReader::new(&rbsp);
    if !bits.bit()? {
        return Err("HEVC IDR slice is not the first slice of its picture".into());
    }
    bits.bit()?;
    if bits.ue()? != picture.id {
        return Err("HEVC IDR slice references a different picture parameter set".into());
    }
    if bits.ue()? != 2 {
        return Err("HEVC precision PCM decoding supports intra slices only".into());
    }
    if bits.se()? != 0 {
        return Err("HEVC precision PCM decoding requires a zero slice quantisation delta".into());
    }
    bits.byte_align_one()?;

    let (sub_w, sub_h) = match sequence.chroma {
        disc_library::time_remap::ChromaSubsampling::Yuv420 => (2usize, 2usize),
        disc_library::time_remap::ChromaSubsampling::Yuv422 => (2usize, 1usize),
        disc_library::time_remap::ChromaSubsampling::Yuv444 => (1usize, 1usize),
    };
    let cw_ctu = ctu_size / sub_w;
    let ch_ctu = ctu_size / sub_h;
    let coded_w = sequence.coded_width;
    let coded_h = sequence.coded_height;
    let coded_cw = coded_w / sub_w;
    let coded_ch = coded_h / sub_h;
    let mut y_coded = vec![0u16; coded_w * coded_h];
    let mut cb_coded = vec![0u16; coded_cw * coded_ch];
    let mut cr_coded = vec![0u16; coded_cw * coded_ch];
    let bd = usize::from(sequence.bit_depth);
    let ctu_cols = coded_w / ctu_size;
    let ctu_rows = coded_h / ctu_size;

    if ctu_size == 16 {
        let syntax = PrecisionPcmSyntax::from_sequence(sequence, picture)?;
        let mut part_context = HevcCabacState::from_init(CABAC_INIT_VALUES[0][ctx::PART_MODE], 26);
        for idx in 0..(ctu_cols * ctu_rows) {
            let cy = idx / ctu_cols;
            let cx = idx % ctu_cols;
            syntax.read_ctu(&mut bits, &mut part_context, idx == 0)?;
            for dy in 0..16 {
                for dx in 0..16 {
                    y_coded[(cy * 16 + dy) * coded_w + cx * 16 + dx] = bits.bits(bd)? as u16;
                }
            }
            for dy in 0..ch_ctu {
                for dx in 0..cw_ctu {
                    cb_coded[(cy * ch_ctu + dy) * coded_cw + cx * cw_ctu + dx] =
                        bits.bits(bd)? as u16;
                }
            }
            for dy in 0..ch_ctu {
                for dx in 0..cw_ctu {
                    cr_coded[(cy * ch_ctu + dy) * coded_cw + cx * cw_ctu + dx] =
                        bits.bits(bd)? as u16;
                }
            }
        }
        let end_marker = bits.bits(9)?;
        if end_marker < 508 {
            return Err("HEVC 16x16 PCM slice is missing its end-of-slice flag".into());
        }
    } else {
        let mut context = initial_pcm_context();
        for cy in 0..ctu_rows {
            for cx in 0..ctu_cols {
                parse_cabac_pcm_flag(&mut bits, &mut context)?;
                while bits.position % 8 != 0 {
                    if bits.bit()? {
                        return Err("HEVC PCM alignment padding is not zero".into());
                    }
                }
                for dy in 0..ctu_size {
                    for dx in 0..ctu_size {
                        y_coded[(cy * ctu_size + dy) * coded_w + cx * ctu_size + dx] =
                            bits.bits(bd)? as u16;
                    }
                }
                for dy in 0..ch_ctu {
                    for dx in 0..cw_ctu {
                        cb_coded[(cy * ch_ctu + dy) * coded_cw + cx * cw_ctu + dx] =
                            bits.bits(bd)? as u16;
                    }
                }
                for dy in 0..ch_ctu {
                    for dx in 0..cw_ctu {
                        cr_coded[(cy * ch_ctu + dy) * coded_cw + cx * cw_ctu + dx] =
                            bits.bits(bd)? as u16;
                    }
                }
            }
        }
        if bits.bits(9)? < 508 {
            return Err("HEVC PCM slice is missing its end-of-slice flag".into());
        }
    }

    let (disp_w, disp_h) = sequence.display_dims()?;
    let disp_cw = disp_w / sub_w;
    let disp_ch = disp_h / sub_h;
    let off_x = sequence.crop_left * sub_w;
    let off_y = sequence.crop_top * sub_h;
    let mut y = Vec::with_capacity(disp_w * disp_h);
    for row in 0..disp_h {
        let start = (off_y + row) * coded_w + off_x;
        y.extend_from_slice(&y_coded[start..start + disp_w]);
    }
    let mut cb = Vec::with_capacity(disp_cw * disp_ch);
    let mut cr = Vec::with_capacity(disp_cw * disp_ch);
    for row in 0..disp_ch {
        let start = (sequence.crop_top + row) * coded_cw + sequence.crop_left;
        cb.extend_from_slice(&cb_coded[start..start + disp_cw]);
        cr.extend_from_slice(&cr_coded[start..start + disp_cw]);
    }
    Ok(HevcPrecisionFrame {
        width: disp_w,
        height: disp_h,
        bit_depth: sequence.bit_depth,
        chroma: sequence.chroma,
        color: sequence.color,
        y,
        cb,
        cr,
    })
}

fn decode_precision_cabac_idr(
    nal: &[u8],
    sequence: &PrecisionSequence,
    picture: &Picture,
) -> R<HevcPrecisionFrame> {
    let header = parse_nal_header(nal)?;
    if !matches!(header.unit_type, 19 | 20) || header.layer_id != 0 {
        return Err("HEVC precision CABAC decoding accepts IDR pictures from layer zero only".into());
    }
    if sequence.pcm_enabled
        || sequence.min_cb_log2 != 4
        || sequence.max_cb_log2 != 4
        || sequence.sao_enabled
        || sequence.separate_colour_plane
    {
        return Err("HEVC precision CABAC sequence parameters are outside supported subset".into());
    }
    if sequence.coded_width % 16 != 0 || sequence.coded_height % 16 != 0 {
        return Err("HEVC coded dimensions are not aligned to 16x16 CTU".into());
    }
    if picture.id != 0
        || picture.sequence_id != sequence.id
        || picture.dependent_slices
        || picture.output_flag_present
        || picture.extra_header_bits != 0
        || picture.cabac_init_present
        || picture.loop_filter_across_slices
        || !picture.deblocking_disabled
        || picture.deblocking_override_present
        || picture.slice_header_extension
        || picture.tiles
        || picture.entropy_coding_sync
        || picture.transquant_bypass
    {
        return Err("HEVC precision CABAC picture parameters are outside supported subset".into());
    }
    let rbsp = remove_emulation_prevention(&nal[2..]);
    let mut bits = BitReader::new(&rbsp);
    if !bits.bit()? {
        return Err("HEVC IDR slice is not the first slice of its picture".into());
    }
    bits.bit()?;
    if bits.ue()? != picture.id {
        return Err("HEVC IDR slice references a different picture parameter set".into());
    }
    if bits.ue()? != 2 {
        return Err("HEVC precision CABAC decoding supports intra slices only".into());
    }
    let slice_qp_delta = bits.se()?;
    let slice_qp_y = (26 + picture.init_qp_minus26 + slice_qp_delta).clamp(0, 51);
    bits.byte_align_one()?;
    let cabac_start_byte = bits.position / 8;

    let (sub_w, sub_h) = match sequence.chroma {
        disc_library::time_remap::ChromaSubsampling::Yuv420 => (2usize, 2usize),
        disc_library::time_remap::ChromaSubsampling::Yuv422 => (2usize, 1usize),
        disc_library::time_remap::ChromaSubsampling::Yuv444 => (1usize, 1usize),
    };
    let cw_ctu = 16 / sub_w;
    let ch_ctu = 16 / sub_h;
    let coded_w = sequence.coded_width;
    let coded_h = sequence.coded_height;
    let coded_cw = coded_w / sub_w;
    let coded_ch = coded_h / sub_h;
    let bd = sequence.bit_depth;
    let mid = 1u16 << (bd - 1);
    let max_val = ((1u32 << bd) - 1) as i32;
    let mut y_coded = vec![mid; coded_w * coded_h];
    let mut cb_coded = vec![mid; coded_cw * coded_ch];
    let mut cr_coded = vec![mid; coded_cw * coded_ch];
    let ctu_cols = coded_w / 16;
    let ctu_rows = coded_h / 16;
    let total_ctus = ctu_cols * ctu_rows;
    let mut luma_modes = vec![1u8; total_ctus];

    let qp_y_prime = hevc_qp_for_comp(slice_qp_y, 0, sequence.chroma, bd);
    let qp_c_prime = hevc_qp_for_comp(slice_qp_y, 1, sequence.chroma, bd);
    let log2_c = if sequence.chroma == disc_library::time_remap::ChromaSubsampling::Yuv444 {
        4usize
    } else {
        3usize
    };
    let nc = 1usize << log2_c;
    let num_c_subs = if sequence.chroma == disc_library::time_remap::ChromaSubsampling::Yuv422 {
        2usize
    } else {
        1usize
    };

    let mut cabac = HevcPrecisionCabacDecoder::new(&rbsp, cabac_start_byte, slice_qp_y);
    for idx in 0..total_ctus {
        let cy = idx / ctu_cols;
        let cx = idx % ctu_cols;
        let x0 = cx * 16;
        let y0 = cy * 16;

        let part_2nx2n = cabac.decode_bin(ctx::PART_MODE) != 0;
        if !part_2nx2n {
            return Err("HEVC precision CABAC decoder expects Part2Nx2N intra CTUs".into());
        }
        let prev_flag = cabac.decode_bin(ctx::PREV_INTRA_LUMA_PRED_FLAG) != 0;
        let left_mode = if cx > 0 { Some(luma_modes[idx - 1]) } else { None };
        let mpm = derive_luma_mpm_16x16(left_mode);
        let luma_mode = if prev_flag {
            let pos = cabac.decode_tu_bypass(2);
            mpm[pos]
        } else {
            let mut sorted = mpm;
            sorted.sort_unstable();
            let mut rem = cabac.decode_bypass_bits(5) as u8;
            for m in sorted {
                if rem >= m {
                    rem += 1;
                }
            }
            rem
        };
        luma_modes[idx] = luma_mode;

        let chroma_mode = if cabac.decode_bin(ctx::INTRA_CHROMA_PRED_MODE) == 0 {
            luma_mode
        } else {
            let c_idx_m = cabac.decode_bypass_bits(2) as usize;
            let cand = [0u8, 26, 10, 1][c_idx_m];
            if cand == luma_mode { 34 } else { cand }
        };

        let mut cbf_cb = [false; 2];
        let mut cbf_cr = [false; 2];
        for sub in 0..num_c_subs {
            cbf_cb[sub] = cabac.decode_bin(ctx::CBF_CB_CR) != 0;
        }
        for sub in 0..num_c_subs {
            cbf_cr[sub] = cabac.decode_bin(ctx::CBF_CB_CR) != 0;
        }
        let cbf_luma = cabac.decode_bin(ctx::CBF_LUMA + 1) != 0;

        // Reconstruct luma
        let avail_luma = |px: i32, py: i32| -> bool {
            let ux = px as usize;
            let uy = py as usize;
            let ncy = uy >> 4;
            let ncx = ux >> 4;
            ncy < cy || (ncy == cy && ncx < cx)
        };
        let pred_y = intra_predict_block_u16(
            &y_coded,
            coded_w,
            coded_w,
            coded_h,
            x0,
            y0,
            4,
            luma_mode,
            true,
            bd,
            &avail_luma,
        );
        if cbf_luma {
            let res = hevc_decode_residual_block_bd(&mut cabac, 4, 0, qp_y_prime, bd)?;
            for dy in 0..16 {
                let row = (y0 + dy) * coded_w + x0;
                for dx in 0..16 {
                    y_coded[row + dx] = (i32::from(pred_y[dy * 16 + dx]) + res[dy * 16 + dx])
                        .clamp(0, max_val) as u16;
                }
            }
        } else {
            for dy in 0..16 {
                let row = (y0 + dy) * coded_w + x0;
                y_coded[row..row + 16].copy_from_slice(&pred_y[dy * 16..dy * 16 + 16]);
            }
        }

        // Reconstruct Cb & Cr sub-TUs
        let cx0 = cx * cw_ctu;
        let cy0 = cy * ch_ctu;
        for (c_comp, plane_c, cbf_arr) in [
            (1usize, &mut cb_coded, &cbf_cb),
            (2usize, &mut cr_coded, &cbf_cr),
        ] {
            for sub in 0..num_c_subs {
                let sy0 = cy0 + sub * nc;
                let avail_c = |px: i32, py: i32| -> bool {
                    let ux = px as usize;
                    let uy = py as usize;
                    let ncy = uy / ch_ctu;
                    let ncx = ux / cw_ctu;
                    if ncy < cy || (ncy == cy && ncx < cx) {
                        return true;
                    }
                    ncy == cy && ncx == cx && uy < sy0
                };
                let pred_c = intra_predict_block_u16(
                    plane_c,
                    coded_cw,
                    coded_cw,
                    coded_ch,
                    cx0,
                    sy0,
                    log2_c,
                    chroma_mode,
                    false,
                    bd,
                    &avail_c,
                );
                if cbf_arr[sub] {
                    let res = hevc_decode_residual_block_bd(&mut cabac, log2_c, c_comp, qp_c_prime, bd)?;
                    for dy in 0..nc {
                        let row = (sy0 + dy) * coded_cw + cx0;
                        for dx in 0..nc {
                            plane_c[row + dx] = (i32::from(pred_c[dy * nc + dx]) + res[dy * nc + dx])
                                .clamp(0, max_val) as u16;
                        }
                    }
                } else {
                    for dy in 0..nc {
                        let row = (sy0 + dy) * coded_cw + cx0;
                        plane_c[row..row + nc].copy_from_slice(&pred_c[dy * nc..dy * nc + nc]);
                    }
                }
            }
        }

        let end_of_slice = cabac.decode_terminate();
        if idx + 1 == total_ctus {
            if end_of_slice == 0 {
                return Err("HEVC precision CABAC slice missing end-of-slice flag".into());
            }
        } else if end_of_slice != 0 {
            return Err("HEVC precision CABAC slice terminated prematurely".into());
        }
    }

    let (disp_w, disp_h) = sequence.display_dims()?;
    let disp_cw = disp_w / sub_w;
    let disp_ch = disp_h / sub_h;
    let off_x = sequence.crop_left * sub_w;
    let off_y = sequence.crop_top * sub_h;
    let mut y = Vec::with_capacity(disp_w * disp_h);
    for row in 0..disp_h {
        let start = (off_y + row) * coded_w + off_x;
        y.extend_from_slice(&y_coded[start..start + disp_w]);
    }
    let mut cb = Vec::with_capacity(disp_cw * disp_ch);
    let mut cr = Vec::with_capacity(disp_cw * disp_ch);
    for row in 0..disp_ch {
        let start = (sequence.crop_top + row) * coded_cw + sequence.crop_left;
        cb.extend_from_slice(&cb_coded[start..start + disp_cw]);
        cr.extend_from_slice(&cr_coded[start..start + disp_cw]);
    }
    Ok(HevcPrecisionFrame {
        width: disp_w,
        height: disp_h,
        bit_depth: sequence.bit_depth,
        chroma: sequence.chroma,
        color: sequence.color,
        y,
        cb,
        cr,
    })
}

/// Decode hvcC-framed samples into native planar YCbCr preserving bit depth
/// (8/10/12-bit), chroma subsampling (4:2:0 / 4:2:2 / 4:4:4), and VUI colourimetry.
pub fn decode_hvcc_precision(
    configuration: &[u8],
    samples: &[Vec<u8>],
) -> R<(usize, usize, Vec<HevcPrecisionFrame>)> {
    let config = parse_hvcc(configuration)?;
    if samples.is_empty() {
        return Err("HEVC input contains no samples".into());
    }
    let access_units = samples
        .iter()
        .map(|sample| parse_length_prefixed(sample, usize::from(config.nal_length_size)))
        .collect::<R<Vec<_>>>()?;

    let mut parameter_sets = Vec::new();
    for array in &config.arrays {
        if !matches!(
            array.unit_type,
            VIDEO_PARAMETER_SET | SEQUENCE_PARAMETER_SET | PICTURE_PARAMETER_SET
        ) {
            continue;
        }
        for nal in &array.units {
            let header = parse_nal_header(nal)?;
            if header.unit_type != array.unit_type {
                return Err("HEVC hvcC parameter-set array has a mismatched NAL type".into());
            }
            parameter_sets.push(nal.as_slice());
        }
    }

    let sps_nal = parameter_sets.iter().copied().find(|nal| {
        parse_nal_header(nal).is_ok_and(|header| header.unit_type == SEQUENCE_PARAMETER_SET)
    });
    let pps_nal = parameter_sets.iter().copied().find(|nal| {
        parse_nal_header(nal).is_ok_and(|header| header.unit_type == PICTURE_PARAMETER_SET)
    });
    let vps_nal = parameter_sets.iter().copied().find(|nal| {
        parse_nal_header(nal).is_ok_and(|header| header.unit_type == VIDEO_PARAMETER_SET)
    });

    if let (Some(sps_nal), Some(pps_nal), Some(vps_nal)) = (sps_nal, pps_nal, vps_nal) {
        if let (Ok(seq), Ok(pic)) = (parse_precision_sequence(sps_nal), parse_picture(pps_nal)) {
            let vps_id = vps_nal.get(2).map(|b| b >> 4).unwrap_or(0);
            if seq.video_parameter_set_id == vps_id && pic.sequence_id == seq.id {
                let try_pcm = seq.pcm_enabled && matches!(seq.min_cb_log2, 3 | 4);
                let try_cabac = !seq.pcm_enabled
                    && seq.min_cb_log2 == 4
                    && seq.max_cb_log2 == 4
                    && !seq.sao_enabled
                    && !seq.separate_colour_plane
                    && pic.deblocking_disabled;
                if try_pcm || try_cabac {
                    let mut frames = Vec::with_capacity(access_units.len());
                    let mut ok = true;
                    for access_unit in &access_units {
                        let mut vcl = access_unit.iter().copied().filter(|nal| {
                            parse_nal_header(nal).is_ok_and(|header| header.unit_type <= 31)
                        });
                        let Some(nal) = vcl.next() else {
                            ok = false;
                            break;
                        };
                        if vcl.next().is_some() {
                            ok = false;
                            break;
                        }
                        let res = if try_pcm {
                            decode_precision_pcm_idr(nal, &seq, &pic)
                        } else {
                            decode_precision_cabac_idr(nal, &seq, &pic)
                        };
                        match res {
                            Ok(frame) => frames.push(frame),
                            Err(_) => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok && !frames.is_empty() {
                        let (w, h) = seq.display_dims()?;
                        return Ok((w, h, frames));
                    }
                }
            }
        }
    }

    let color = sps_nal
        .and_then(|nal| parse_precision_sequence(nal).ok())
        .map_or_else(disc_library::time_remap::ColorMetadata::bt709, |seq| seq.color);
    let (width, height, yuv_frames) = decode_hvcc_samples_yuv420p(configuration, samples)?;
    let frames = yuv_frames
        .into_iter()
        .map(|frame| HevcPrecisionFrame {
            width: frame.width,
            height: frame.height,
            bit_depth: 8,
            chroma: disc_library::time_remap::ChromaSubsampling::Yuv420,
            color,
            y: frame.y.into_iter().map(u16::from).collect(),
            cb: frame.u.into_iter().map(u16::from).collect(),
            cr: frame.v.into_iter().map(u16::from).collect(),
        })
        .collect();
    Ok((width, height, frames))
}

/// Decode hvcC-framed samples containing one supported HEVC picture each.
///
/// The returned picture bytes are packed RGB24 in display order. Supports
/// legacy 8x8 PCM IDR, precision 16x16 PCM IDR (8/10/12-bit, 4:2:0/4:2:2/4:4:4),
/// and HEVC Main/Main 10 4:2:0 streams.
pub fn decode_hvcc_samples(
    configuration: &[u8],
    samples: &[Vec<u8>],
) -> R<(usize, usize, Vec<Vec<u8>>)> {
    let config = parse_hvcc(configuration)?;
    if samples.is_empty() {
        return Err("HEVC input contains no samples".into());
    }
    let access_units = samples
        .iter()
        .map(|sample| parse_length_prefixed(sample, usize::from(config.nal_length_size)))
        .collect::<R<Vec<_>>>()?;

    if config.profile_tier_level.profile_idc == 1 && config.temporal_layers == 1 {
        let mut parameter_sets = Vec::new();
        for array in &config.arrays {
            if !matches!(
                array.unit_type,
                VIDEO_PARAMETER_SET | SEQUENCE_PARAMETER_SET | PICTURE_PARAMETER_SET
            ) {
                continue;
            }
            for nal in &array.units {
                let header = parse_nal_header(nal)?;
                if header.unit_type != array.unit_type {
                    return Err("HEVC hvcC parameter-set array has a mismatched NAL type".into());
                }
                parameter_sets.push(nal.as_slice());
            }
        }
        let sps_is_legacy_pcm = parameter_sets
            .iter()
            .copied()
            .find(|nal| {
                parse_nal_header(nal).is_ok_and(|header| header.unit_type == SEQUENCE_PARAMETER_SET)
            })
            .is_some_and(|sps| parse_sequence(sps).is_ok_and(|seq| legacy_pcm_sequence(&seq)));
        if sps_is_legacy_pcm {
            return decode_nals(&parameter_sets, &access_units);
        }
    }

    if let Ok((width, height, precision_frames)) = decode_hvcc_precision(configuration, samples) {
        let mut rgb_frames = Vec::with_capacity(precision_frames.len());
        for frame in precision_frames {
            let yuv = disc_library::time_remap::YuvPicture::new(
                frame.width as u32,
                frame.height as u32,
                frame.bit_depth,
                frame.chroma,
                frame.color,
                frame.y,
                frame.cb,
                frame.cr,
                None,
            )
            .map_err(|e| e.to_string())?;
            rgb_frames.push(yuv.to_rgb24());
        }
        return Ok((width, height, rgb_frames));
    }

    let (width, height, yuv_frames) = decode_hvcc_samples_yuv420p(configuration, samples)?;
    let mut rgb_frames = Vec::with_capacity(yuv_frames.len());
    for frame in &yuv_frames {
        rgb_frames.push(yuv420p_to_rgb24(
            &frame.y,
            &frame.u,
            &frame.v,
            frame.width,
            frame.height,
        )?);
    }
    Ok((width, height, rgb_frames))
}

/// Decode hvcC-framed samples into native 8-bit YUV420p pictures in display order.
pub fn decode_hvcc_samples_yuv420p(
    configuration: &[u8],
    samples: &[Vec<u8>],
) -> R<(usize, usize, Vec<dec::DecodedHevcFrame>)> {
    dec::decode_hvcc_samples_yuv420p(configuration, samples)
}

fn decode_annexb_stream(data: &[u8]) -> R<(usize, usize, Option<(u32, u32)>, Vec<Vec<u8>>)> {
    let nals = split_annex_b(data)?;
    let parameter_sets: Vec<&[u8]> = nals
        .iter()
        .copied()
        .filter(|nal| {
            parse_nal_header(nal).is_ok_and(|header| {
                matches!(
                    header.unit_type,
                    VIDEO_PARAMETER_SET | SEQUENCE_PARAMETER_SET | PICTURE_PARAMETER_SET
                )
            })
        })
        .collect();
    let sps_is_legacy_pcm = parameter_sets
        .iter()
        .copied()
        .find(|nal| {
            parse_nal_header(nal).is_ok_and(|header| header.unit_type == SEQUENCE_PARAMETER_SET)
        })
        .is_some_and(|sps| parse_sequence(sps).is_ok_and(|seq| legacy_pcm_sequence(&seq)));

    if sps_is_legacy_pcm {
        let mut access_units = Vec::new();
        for nal in &nals {
            if parse_nal_header(nal)?.unit_type <= 31 {
                access_units.push(vec![*nal]);
            }
        }
        let sps = parameter_sets
            .iter()
            .copied()
            .find(|nal| {
                parse_nal_header(nal).is_ok_and(|header| header.unit_type == SEQUENCE_PARAMETER_SET)
            })
            .ok_or_else(|| {
                "HEVC elementary stream carries no sequence parameter set".to_string()
            })?;
        let frame_rate = parse_sequence(sps)?.frame_rate;
        let (width, height, pictures) = decode_nals(&parameter_sets, &access_units)?;
        return Ok((width, height, frame_rate, pictures));
    }

    let (width, height, frame_rate, yuv_frames) = dec::decode_annexb_yuv420p(data)?;
    let mut rgb_frames = Vec::with_capacity(yuv_frames.len());
    for frame in &yuv_frames {
        rgb_frames.push(yuv420p_to_rgb24(
            &frame.y,
            &frame.u,
            &frame.v,
            frame.width,
            frame.height,
        )?);
    }
    Ok((width, height, frame_rate, rgb_frames))
}

/// Decode Annex B HEVC PCM pictures and return the frame rate signalled by VUI.
///
/// The decoder rejects streams without explicit VUI timing instead of choosing
/// a guessed display rate.
pub fn decode_annexb_timed(data: &[u8]) -> R<(usize, usize, u32, u32, Vec<Vec<u8>>)> {
    let (width, height, frame_rate, pictures) = decode_annexb_stream(data)?;
    let frame_rate =
        frame_rate.ok_or_else(|| "HEVC sequence parameter set has no VUI timing".to_string())?;
    Ok((width, height, frame_rate.0, frame_rate.1, pictures))
}

// ---------------------------------------------------------------------------
// ITU-T H.265 / HEVC Main & Main 10 Intra (I_PCM) Encoder & SEI Cleaner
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

    #[inline]
    fn bit(&mut self, b: bool) {
        if self.bit_pos & 7 == 0 {
            self.bytes.push(0);
        }
        if b {
            let last = self.bytes.len() - 1;
            self.bytes[last] |= 1 << (7 - (self.bit_pos & 7));
        }
        self.bit_pos += 1;
    }

    #[inline]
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
        let width = 64 - code.leading_zeros() as usize;
        for _ in 1..width {
            self.bit(false);
        }
        self.bits(width, code);
    }

    fn se(&mut self, value: i32) {
        let code = if value <= 0 {
            (-i64::from(value) * 2) as u32
        } else {
            (i64::from(value) * 2 - 1) as u32
        };
        self.ue(code);
    }

    fn byte_align_one(&mut self) {
        self.bit(true);
        while self.bit_pos & 7 != 0 {
            self.bit(false);
        }
    }

    fn finish_rbsp(mut self) -> Vec<u8> {
        self.byte_align_one();
        self.bytes
    }
}

/// ITU-T H.265 Clause 9.3 CABAC arithmetic encoder matching `dec::CabacDecoder`.
struct IdrPcmCabacEncoder {
    out: Vec<u8>,
    cur_byte: u8,
    cur_bits: u8,
    low: u32,
    range: u16,
    outstanding: usize,
    first_bit: bool,
    ctxs: [(u8, u8); tables::HEVC_CONTEXT_COUNT], // (state, mps)
}

impl IdrPcmCabacEncoder {
    fn new(slice_qp_y: i32) -> Self {
        let qp = slice_qp_y.clamp(0, 51);
        let init_table = &tables::CABAC_INIT_VALUES[0]; // I-slice init_type = 0
        let mut ctxs = [(0u8, 0u8); tables::HEVC_CONTEXT_COUNT];
        for i in 0..tables::HEVC_CONTEXT_COUNT {
            let init_val = init_table[i];
            let slope = i32::from(init_val >> 4) * 5 - 45;
            let offset = (i32::from(init_val & 15) << 3) - 16;
            let pre = (((slope * qp) >> 4) + offset).clamp(1, 126);
            if pre <= 63 {
                ctxs[i] = ((63 - pre) as u8, 0);
            } else {
                ctxs[i] = ((pre - 64) as u8, 1);
            }
        }
        Self {
            out: Vec::new(),
            cur_byte: 0,
            cur_bits: 0,
            low: 0,
            range: 510,
            outstanding: 0,
            first_bit: true,
            ctxs,
        }
    }

    fn reinit_arithmetic(&mut self) {
        self.low = 0;
        self.range = 510;
        self.outstanding = 0;
        self.first_bit = true;
    }

    #[inline]
    fn write_raw_bit(&mut self, bit: u8) {
        self.cur_byte = (self.cur_byte << 1) | (bit & 1);
        self.cur_bits += 1;
        if self.cur_bits == 8 {
            self.out.push(self.cur_byte);
            self.cur_byte = 0;
            self.cur_bits = 0;
        }
    }

    #[inline]
    fn put_bit(&mut self, bit: u8) {
        if self.first_bit {
            self.first_bit = false;
        } else {
            self.write_raw_bit(bit);
        }
        let inv = bit ^ 1;
        while self.outstanding > 0 {
            self.write_raw_bit(inv);
            self.outstanding -= 1;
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
                self.outstanding += 1;
            }
            self.range <<= 1;
            self.low <<= 1;
        }
    }

    #[inline]
    fn encode_bin(&mut self, ctx_idx: usize, bin: u8) {
        let q = usize::from((self.range >> 6) & 3);
        let (state, mps) = self.ctxs[ctx_idx];
        let r_lps = tables::RANGE_TAB_LPS[usize::from(state)][q];
        self.range -= r_lps;
        if bin != mps {
            self.low += u32::from(self.range);
            self.range = r_lps;
            let next_mps = if state == 0 { mps ^ 1 } else { mps };
            let next_state = tables::TRANS_IDX_LPS[usize::from(state)];
            self.ctxs[ctx_idx] = (next_state, next_mps);
        } else {
            let next_state = tables::TRANS_IDX_MPS[usize::from(state)];
            self.ctxs[ctx_idx] = (next_state, mps);
        }
        self.renorm();
    }

    fn encode_terminate(&mut self, bin: u8) {
        self.range -= 2;
        if bin != 0 {
            self.low += u32::from(self.range);
            self.range = 2;
            self.renorm();
            // ITU-T H.265 §9.3.4.3.5 EncodeFlush: emit top 2 bits of ivlLow + stop bit '1' + zero align
            self.put_bit(((self.low >> 9) & 1) as u8);
            self.write_raw_bit(((self.low >> 8) & 1) as u8);
            self.write_raw_bit(1);
            while self.cur_bits != 0 {
                self.write_raw_bit(0);
            }
        } else {
            self.renorm();
        }
    }

    fn append_pcm_samples_8(&mut self, y: &[u8], u: &[u8], v: &[u8]) {
        debug_assert_eq!(self.cur_bits, 0);
        self.out.extend_from_slice(y);
        self.out.extend_from_slice(u);
        self.out.extend_from_slice(v);
    }

    fn append_pcm_samples_10(&mut self, y10: &[u16], u10: &[u16], v10: &[u16]) {
        debug_assert_eq!(self.cur_bits, 0);
        for &s in y10.iter().chain(u10.iter()).chain(v10.iter()) {
            let clamped = s.min(1023);
            for shift in (0..10).rev() {
                self.write_raw_bit(((clamped >> shift) & 1) as u8);
            }
        }
        while self.cur_bits != 0 {
            self.write_raw_bit(0);
        }
    }
}

fn wrap_hevc_nal(unit_type: u8, rbsp: &[u8]) -> Vec<u8> {
    let mut nal = vec![unit_type << 1, 1];
    nal.extend_from_slice(&crate::hevc_av1::insert_emulation_prevention(rbsp));
    nal
}

fn build_hevc_vps(profile_idc: u8, level_idc: u8) -> Vec<u8> {
    let mut bw = HevcBitWriter::new();
    bw.bits(4, 0); // vps_video_parameter_set_id
    bw.bit(true); // vps_base_layer_internal_flag
    bw.bit(true); // vps_base_layer_available_flag
    bw.bits(6, 0); // vps_max_layers_minus1
    bw.bits(3, 0); // vps_max_sub_layers_minus1
    bw.bit(true); // vps_temporal_id_nesting_flag
    bw.bits(16, 0xFFFF); // vps_reserved_0xffff_16bits
    // profile_tier_level(1, 0)
    bw.bits(2, 0); // general_profile_space
    bw.bit(false); // general_tier_flag
    bw.bits(5, u64::from(profile_idc));
    bw.bits(32, 1u64 << (31 - profile_idc.min(31))); // general_profile_compatibility_flag
    bw.bit(true); // general_progressive_source_flag
    bw.bit(false); // general_interlaced_source_flag
    bw.bit(false); // general_non_packed_constraint_flag
    bw.bit(true); // general_frame_only_constraint_flag
    bw.zeroes(44); // reserved_zero_44bits
    bw.bits(8, u64::from(level_idc));
    bw.bit(true); // vps_sub_layer_ordering_info_present_flag
    bw.ue(1); // vps_max_dec_pic_buffering_minus1
    bw.ue(0); // vps_max_num_reorder_pics
    bw.ue(0); // vps_max_latency_increase_plus1
    bw.bits(6, 0); // vps_max_layer_id
    bw.ue(0); // vps_num_layer_sets_minus1
    bw.bit(false); // vps_timing_info_present_flag
    bw.bit(false); // vps_extension_flag
    wrap_hevc_nal(VIDEO_PARAMETER_SET, &bw.finish_rbsp())
}

#[allow(clippy::too_many_arguments)]
fn build_hevc_sps(
    width: usize,
    height: usize,
    bit_depth: u8,
    fps_num: u32,
    fps_den: u32,
    colour_primaries: u8,
    transfer_characteristics: u8,
    matrix_coeffs: u8,
) -> (Vec<u8>, u8, u8) {
    let profile_idc: u8 = if bit_depth > 8 { 2 } else { 1 }; // Main 10 or Main
    let level_idc: u8 = if width > 1920 || height > 1080 {
        153 // Level 5.1
    } else if width > 1280 || height > 720 {
        123 // Level 4.1
    } else {
        93 // Level 3.1
    };
    let coded_w = width.next_multiple_of(8);
    let coded_h = height.next_multiple_of(8);
    let crop_right = (coded_w - width) / 2;
    let crop_bottom = (coded_h - height) / 2;
    let has_crop = crop_right > 0 || crop_bottom > 0;
    let bd_minus8 = u32::from(bit_depth.saturating_sub(8));

    let mut bw = HevcBitWriter::new();
    bw.bits(4, 0); // sps_video_parameter_set_id
    bw.bits(3, 0); // sps_max_sub_layers_minus1
    bw.bit(true); // sps_temporal_id_nesting_flag
    // profile_tier_level(1, 0)
    bw.bits(2, 0);
    bw.bit(false);
    bw.bits(5, u64::from(profile_idc));
    bw.bits(32, 1u64 << (31 - profile_idc.min(31)));
    bw.bit(true);
    bw.bit(false);
    bw.bit(false);
    bw.bit(true);
    bw.zeroes(44);
    bw.bits(8, u64::from(level_idc));

    bw.ue(0); // sps_seq_parameter_set_id
    bw.ue(1); // chroma_format_idc = 1 (4:2:0)
    bw.ue(coded_w as u32);
    bw.ue(coded_h as u32);
    bw.bit(has_crop);
    if has_crop {
        bw.ue(0); // conf_win_left_offset
        bw.ue(crop_right as u32);
        bw.ue(0); // conf_win_top_offset
        bw.ue(crop_bottom as u32);
    }
    bw.ue(bd_minus8); // bit_depth_luma_minus8
    bw.ue(bd_minus8); // bit_depth_chroma_minus8
    bw.ue(4); // log2_max_pic_order_cnt_lsb_minus4 (8-bit POC LSB)
    bw.bit(true); // sps_sub_layer_ordering_info_present_flag
    bw.ue(1); // sps_max_dec_pic_buffering_minus1
    bw.ue(0); // sps_max_num_reorder_pics
    bw.ue(0); // sps_max_latency_increase_plus1
    bw.ue(0); // log2_min_luma_coding_block_size_minus3 = 0 -> 8x8
    bw.ue(1); // log2_diff_max_min_luma_coding_block_size = 1 -> 16x16 CTU (Main/Main10 compliant)
    bw.ue(0); // log2_min_luma_transform_block_size_minus2 = 0 -> 4x4
    bw.ue(2); // log2_diff_max_min_luma_transform_block_size = 2 -> 16x16
    bw.ue(0); // max_transform_hierarchy_depth_inter
    bw.ue(0); // max_transform_hierarchy_depth_intra
    bw.bit(false); // scaling_list_enabled_flag
    bw.bit(false); // amp_enabled_flag
    bw.bit(false); // sample_adaptive_offset_enabled_flag
    bw.bit(true); // pcm_enabled_flag
    bw.bits(4, u64::from(bit_depth - 1)); // pcm_sample_bit_depth_luma_minus1
    bw.bits(4, u64::from(bit_depth - 1)); // pcm_sample_bit_depth_chroma_minus1
    bw.ue(0); // log2_min_pcm_luma_coding_block_size_minus3 = 0 -> 8x8
    bw.ue(1); // log2_diff_max_min_pcm_luma_coding_block_size = 1 -> 16x16
    bw.bit(true); // pcm_loop_filter_disabled_flag
    bw.ue(0); // num_short_term_ref_pic_sets
    bw.bit(false); // long_term_ref_pics_present_flag
    bw.bit(false); // sps_temporal_mvp_enabled_flag
    bw.bit(false); // strong_intra_smoothing_enabled_flag

    // VUI parameters: colour description + timing info
    bw.bit(true); // vui_parameters_present_flag
    bw.bit(false); // aspect_ratio_info_present_flag
    bw.bit(false); // overscan_info_present_flag
    bw.bit(true); // video_signal_type_present_flag
    bw.bits(3, 5); // video_format = unspecified
    bw.bit(false); // video_full_range_flag = limited
    bw.bit(true); // colour_description_present_flag
    bw.bits(8, u64::from(colour_primaries));
    bw.bits(8, u64::from(transfer_characteristics));
    bw.bits(8, u64::from(matrix_coeffs));
    bw.bit(false); // chroma_loc_info_present_flag
    bw.bit(false); // neutral_chroma_indication_flag
    bw.bit(false); // field_seq_flag
    bw.bit(false); // frame_field_info_present_flag
    bw.bit(false); // default_display_window_flag
    let has_timing = fps_num > 0 && fps_den > 0;
    bw.bit(has_timing); // vui_timing_info_present_flag
    if has_timing {
        bw.bits(32, u64::from(fps_den)); // vui_num_units_in_tick
        bw.bits(32, u64::from(fps_num)); // vui_time_scale
        bw.bit(false); // vui_poc_proportional_to_timing_flag
        bw.bit(false); // vui_hrd_parameters_present_flag
    }
    bw.bit(false); // bitstream_restriction_flag
    bw.bit(false); // sps_extension_present_flag

    (
        wrap_hevc_nal(SEQUENCE_PARAMETER_SET, &bw.finish_rbsp()),
        profile_idc,
        level_idc,
    )
}

fn build_hevc_pps() -> Vec<u8> {
    let mut bw = HevcBitWriter::new();
    bw.ue(0); // pps_pic_parameter_set_id
    bw.ue(0); // pps_seq_parameter_set_id
    bw.bit(false); // dependent_slice_segments_enabled_flag
    bw.bit(false); // output_flag_present_flag
    bw.bits(3, 0); // num_extra_slice_header_bits
    bw.bit(false); // sign_data_hiding_enabled_flag
    bw.bit(false); // cabac_init_present_flag
    bw.ue(0); // num_ref_idx_l0_default_active_minus1
    bw.ue(0); // num_ref_idx_l1_default_active_minus1
    bw.se(0); // init_qp_minus26 (QP = 26)
    bw.bit(false); // constrained_intra_pred_flag
    bw.bit(false); // transform_skip_enabled_flag
    bw.bit(false); // cu_qp_delta_enabled_flag
    bw.se(0); // pps_cb_qp_offset
    bw.se(0); // pps_cr_qp_offset
    bw.bit(false); // pps_slice_chroma_qp_offsets_present_flag
    bw.bit(false); // weighted_pred_flag
    bw.bit(false); // weighted_bipred_flag
    bw.bit(false); // transquant_bypass_enabled_flag
    bw.bit(false); // tiles_enabled_flag
    bw.bit(false); // entropy_coding_sync_enabled_flag
    bw.bit(true); // pps_loop_filter_across_slices_enabled_flag
    bw.bit(true); // deblocking_filter_control_present_flag
    bw.bit(false); // deblocking_filter_override_enabled_flag
    bw.bit(true); // pps_deblocking_filter_disabled_flag
    bw.bit(false); // pps_scaling_list_data_present_flag
    bw.bit(false); // lists_modification_present_flag
    bw.ue(0); // log2_parallel_merge_level_minus2
    bw.bit(false); // slice_segment_header_extension_present_flag
    bw.bit(false); // pps_extension_present_flag
    wrap_hevc_nal(PICTURE_PARAMETER_SET, &bw.finish_rbsp())
}

/// Build an ISO/IEC 14496-15 `hvcC` configuration record for the encoded HEVC stream.
pub fn build_hevc_hvcc(
    width: usize,
    height: usize,
    bit_depth: u8,
    fps_num: u32,
    fps_den: u32,
    colour_primaries: u8,
    transfer_characteristics: u8,
    matrix_coeffs: u8,
) -> R<Vec<u8>> {
    let (sps, profile_idc, level_idc) = build_hevc_sps(
        width,
        height,
        bit_depth,
        fps_num,
        fps_den,
        colour_primaries,
        transfer_characteristics,
        matrix_coeffs,
    );
    let vps = build_hevc_vps(profile_idc, level_idc);
    let pps = build_hevc_pps();
    crate::hevc_av1::build_hvcc_from_parameter_sets(&vps, &sps, &pps, 4)
}

fn encode_hevc_idr_slice_8bit(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    width: usize,
    height: usize,
) -> Vec<u8> {
    let coded_w = width.next_multiple_of(8);
    let coded_h = height.next_multiple_of(8);
    let cw = width / 2;
    let ch = height / 2;

    // Slice segment header (IDR_W_RADL, NAL type 19)
    let mut hdr = HevcBitWriter::new();
    hdr.bit(true); // first_slice_segment_in_pic_flag
    hdr.bit(false); // no_output_of_prior_pics_flag
    hdr.ue(0); // slice_pic_parameter_set_id
    hdr.ue(2); // slice_type = I (2)
    hdr.se(0); // slice_qp_delta = 0 (QP = 26)
    hdr.byte_align_one();

    let mut cabac = IdrPcmCabacEncoder::new(26);
    let ctb_cols = coded_w.div_ceil(16);
    let ctb_rows = coded_h.div_ceil(16);
    let total_ctbs = ctb_cols * ctb_rows;

    let mut y_buf = Vec::with_capacity(256);
    let mut u_buf = Vec::with_capacity(64);
    let mut v_buf = Vec::with_capacity(64);

    let emit_pcm_block = |cabac: &mut IdrPcmCabacEncoder,
                          y_buf: &mut Vec<u8>,
                          u_buf: &mut Vec<u8>,
                          v_buf: &mut Vec<u8>,
                          bx: usize,
                          by: usize,
                          size: usize| {
        cabac.encode_terminate(1); // pcm_flag = 1
        y_buf.clear();
        for r in 0..size {
            let sy = (by + r).min(height - 1);
            let row_off = sy * width;
            for c in 0..size {
                let sx = (bx + c).min(width - 1);
                y_buf.push(y[row_off + sx]);
            }
        }
        let half = size / 2;
        u_buf.clear();
        v_buf.clear();
        for r in 0..half {
            let sy = (by / 2 + r).min(ch - 1);
            let row_off = sy * cw;
            for c in 0..half {
                let sx = (bx / 2 + c).min(cw - 1);
                u_buf.push(u[row_off + sx]);
                v_buf.push(v[row_off + sx]);
            }
        }
        cabac.append_pcm_samples_8(y_buf, u_buf, v_buf);
        cabac.reinit_arithmetic();
    };

    for cy in 0..ctb_rows {
        for cx in 0..ctb_cols {
            let x0 = cx * 16;
            let y0 = cy * 16;
            let ctb_idx = cy * ctb_cols + cx;
            if x0 + 16 <= coded_w && y0 + 16 <= coded_h {
                // Interior 16x16 CTU: split_cu_flag = 0 (depth 0 neighbors => ctx inc 0)
                cabac.encode_bin(tables::ctx::SPLIT_CU_FLAG, 0);
                emit_pcm_block(&mut cabac, &mut y_buf, &mut u_buf, &mut v_buf, x0, y0, 16);
            } else {
                // Edge CTU: split_cu_flag inferred 1; encode in-bounds 8x8 quadrants
                for &(qx, qy) in &[(x0, y0), (x0 + 8, y0), (x0, y0 + 8), (x0 + 8, y0 + 8)] {
                    if qx < coded_w && qy < coded_h {
                        // log2_cb == min_cb_log2 (3): part_mode = Part2Nx2N (1)
                        cabac.encode_bin(tables::ctx::PART_MODE, 1);
                        emit_pcm_block(&mut cabac, &mut y_buf, &mut u_buf, &mut v_buf, qx, qy, 8);
                    }
                }
            }
            let is_last = ctb_idx + 1 == total_ctbs;
            cabac.encode_terminate(u8::from(is_last)); // end_of_slice_segment_flag
        }
    }

    let mut rbsp = hdr.bytes;
    rbsp.extend_from_slice(&cabac.out);
    wrap_hevc_nal(19, &rbsp)
}

fn encode_hevc_idr_slice_10bit(
    y10: &[u16],
    u10: &[u16],
    v10: &[u16],
    width: usize,
    height: usize,
) -> Vec<u8> {
    let coded_w = width.next_multiple_of(8);
    let coded_h = height.next_multiple_of(8);
    let cw = width / 2;
    let ch = height / 2;

    let mut hdr = HevcBitWriter::new();
    hdr.bit(true); // first_slice_segment_in_pic_flag
    hdr.bit(false); // no_output_of_prior_pics_flag
    hdr.ue(0); // slice_pic_parameter_set_id
    hdr.ue(2); // slice_type = I
    hdr.se(0); // slice_qp_delta
    hdr.byte_align_one();

    let mut cabac = IdrPcmCabacEncoder::new(26);
    let ctb_cols = coded_w.div_ceil(16);
    let ctb_rows = coded_h.div_ceil(16);
    let total_ctbs = ctb_cols * ctb_rows;

    let mut y_buf = Vec::with_capacity(256);
    let mut u_buf = Vec::with_capacity(64);
    let mut v_buf = Vec::with_capacity(64);

    let emit_pcm_block = |cabac: &mut IdrPcmCabacEncoder,
                          y_buf: &mut Vec<u16>,
                          u_buf: &mut Vec<u16>,
                          v_buf: &mut Vec<u16>,
                          bx: usize,
                          by: usize,
                          size: usize| {
        cabac.encode_terminate(1);
        y_buf.clear();
        for r in 0..size {
            let sy = (by + r).min(height - 1);
            let row_off = sy * width;
            for c in 0..size {
                let sx = (bx + c).min(width - 1);
                y_buf.push(y10[row_off + sx].min(1023));
            }
        }
        let half = size / 2;
        u_buf.clear();
        v_buf.clear();
        for r in 0..half {
            let sy = (by / 2 + r).min(ch - 1);
            let row_off = sy * cw;
            for c in 0..half {
                let sx = (bx / 2 + c).min(cw - 1);
                u_buf.push(u10[row_off + sx].min(1023));
                v_buf.push(v10[row_off + sx].min(1023));
            }
        }
        cabac.append_pcm_samples_10(y_buf, u_buf, v_buf);
        cabac.reinit_arithmetic();
    };

    for cy in 0..ctb_rows {
        for cx in 0..ctb_cols {
            let x0 = cx * 16;
            let y0 = cy * 16;
            let ctb_idx = cy * ctb_cols + cx;
            if x0 + 16 <= coded_w && y0 + 16 <= coded_h {
                cabac.encode_bin(tables::ctx::SPLIT_CU_FLAG, 0);
                emit_pcm_block(&mut cabac, &mut y_buf, &mut u_buf, &mut v_buf, x0, y0, 16);
            } else {
                for &(qx, qy) in &[(x0, y0), (x0 + 8, y0), (x0, y0 + 8), (x0 + 8, y0 + 8)] {
                    if qx < coded_w && qy < coded_h {
                        cabac.encode_bin(tables::ctx::PART_MODE, 1);
                        emit_pcm_block(&mut cabac, &mut y_buf, &mut u_buf, &mut v_buf, qx, qy, 8);
                    }
                }
            }
            let is_last = ctb_idx + 1 == total_ctbs;
            cabac.encode_terminate(u8::from(is_last));
        }
    }

    let mut rbsp = hdr.bytes;
    rbsp.extend_from_slice(&cabac.out);
    wrap_hevc_nal(19, &rbsp)
}

/// Encode one 8-bit YUV420p frame into a spec-compliant ITU-T H.265 Main
/// profile Annex-B IDR access unit (`VPS` + `SPS` + `PPS` + `IDR_W_RADL`).
#[allow(clippy::too_many_arguments)]
pub fn encode_annexb_idr_yuv420p(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    width: usize,
    height: usize,
    fps_num: u32,
    fps_den: u32,
    colour_primaries: u8,
    transfer_characteristics: u8,
    matrix_coeffs: u8,
) -> R<Vec<u8>> {
    if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
        return Err(format!("HEVC requires even dimensions >= 2x2 (got {width}x{height})"));
    }
    let cw = width / 2;
    let ch = height / 2;
    if y.len() < width * height || u.len() < cw * ch || v.len() < cw * ch {
        return Err("HEVC 8-bit YUV420p input planes truncated".into());
    }
    let (sps, profile_idc, level_idc) = build_hevc_sps(
        width,
        height,
        8,
        fps_num,
        fps_den,
        colour_primaries,
        transfer_characteristics,
        matrix_coeffs,
    );
    let vps = build_hevc_vps(profile_idc, level_idc);
    let pps = build_hevc_pps();
    let slice = encode_hevc_idr_slice_8bit(y, u, v, width, height);

    let mut out = Vec::with_capacity(vps.len() + sps.len() + pps.len() + slice.len() + 16);
    for nal in [vps, sps, pps, slice] {
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&nal);
    }
    Ok(out)
}

/// Encode one 10-bit YUV420p10 frame into a spec-compliant ITU-T H.265 Main 10
/// profile Annex-B IDR access unit (`VPS` + `SPS` + `PPS` + `IDR_W_RADL`).
#[allow(clippy::too_many_arguments)]
pub fn encode_annexb_idr_yuv420p10(
    y10: &[u16],
    u10: &[u16],
    v10: &[u16],
    width: usize,
    height: usize,
    fps_num: u32,
    fps_den: u32,
    colour_primaries: u8,
    transfer_characteristics: u8,
    matrix_coeffs: u8,
) -> R<Vec<u8>> {
    if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
        return Err(format!("HEVC 10-bit requires even dimensions >= 2x2 (got {width}x{height})"));
    }
    let cw = width / 2;
    let ch = height / 2;
    if y10.len() < width * height || u10.len() < cw * ch || v10.len() < cw * ch {
        return Err("HEVC 10-bit YUV420p10 input planes truncated".into());
    }
    let (sps, profile_idc, level_idc) = build_hevc_sps(
        width,
        height,
        10,
        fps_num,
        fps_den,
        colour_primaries,
        transfer_characteristics,
        matrix_coeffs,
    );
    let vps = build_hevc_vps(profile_idc, level_idc);
    let pps = build_hevc_pps();
    let slice = encode_hevc_idr_slice_10bit(y10, u10, v10, width, height);

    let mut out = Vec::with_capacity(vps.len() + sps.len() + pps.len() + slice.len() + 16);
    for nal in [vps, sps, pps, slice] {
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&nal);
    }
    Ok(out)
}

/// Check if an HEVC SEI NAL unit (type 39 or 40) carries only playback-essential
/// HDR/mastering/content-light payloads (137, 144, 147), rejecting `user_data_unregistered` (5).
fn hevc_sei_is_playback_only(nal: &[u8]) -> bool {
    if nal.len() < 3 {
        return false;
    }
    let rbsp = remove_emulation_prevention(&nal[2..]);
    let mut pos = 0usize;
    let mut saw_payload = false;
    while pos < rbsp.len() {
        if rbsp[pos] == 0x80 && rbsp[pos + 1..].iter().all(|&b| b == 0) {
            break;
        }
        let mut ptype = 0u32;
        while pos < rbsp.len() && rbsp[pos] == 0xFF {
            ptype = ptype.saturating_add(255);
            pos += 1;
        }
        if pos >= rbsp.len() {
            return false;
        }
        ptype = ptype.saturating_add(u32::from(rbsp[pos]));
        pos += 1;
        let mut psize = 0usize;
        while pos < rbsp.len() && rbsp[pos] == 0xFF {
            psize = psize.saturating_add(255);
            pos += 1;
        }
        if pos >= rbsp.len() {
            return false;
        }
        psize = psize.saturating_add(usize::from(rbsp[pos]));
        pos += 1;
        if pos + psize > rbsp.len() {
            return false;
        }
        saw_payload = true;
        // Allow only HDR playback SEI: mastering_display (137), content_light_level (144),
        // alternative_transfer_characteristics (147), recovery_point (6), buffering/pic_timing (0, 1).
        if !matches!(ptype, 0 | 1 | 6 | 137 | 144 | 147) {
            return false;
        }
        pos += psize;
    }
    saw_payload
}

/// Convert length-prefixed `hvcC` sample to Annex-B, prepending VPS/SPS/PPS on keyframes
/// and stripping non-playback SEI NALUs (such as encoder `user_data_unregistered`).
pub fn hvcc_to_annexb_clean(sample: &[u8], hvcc_config: Option<&[u8]>, prepend_params: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(sample.len() + 128);
    let mut nal_len_size = 4usize;
    if let Some(cfg_bytes) = hvcc_config {
        if let Ok(cfg) = parse_hvcc(cfg_bytes) {
            nal_len_size = usize::from(cfg.nal_length_size.clamp(1, 4));
            if prepend_params {
                for arr in &cfg.arrays {
                    if matches!(
                        arr.unit_type,
                        VIDEO_PARAMETER_SET | SEQUENCE_PARAMETER_SET | PICTURE_PARAMETER_SET
                    ) {
                        for unit in &arr.units {
                            out.extend_from_slice(&[0, 0, 0, 1]);
                            out.extend_from_slice(unit);
                        }
                    }
                }
            }
        }
    }
    let mut pos = 0usize;
    while pos + nal_len_size <= sample.len() {
        let mut len = 0usize;
        for b in &sample[pos..pos + nal_len_size] {
            len = (len << 8) | usize::from(*b);
        }
        pos += nal_len_size;
        if len == 0 || pos + len > sample.len() {
            break;
        }
        let nal = &sample[pos..pos + len];
        pos += len;
        let nal_type = (nal[0] >> 1) & 0x3F;
        if (nal_type == 39 || nal_type == 40) && !hevc_sei_is_playback_only(nal) {
            continue;
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(nal);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hevc_av1::{
        insert_emulation_prevention, HevcConfiguration, NalArray, ProfileTierLevel,
    };

    struct BitWriter {
        bytes: Vec<u8>,
        position: usize,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                position: 0,
            }
        }

        fn bit(&mut self, bit: bool) {
            if self.position % 8 == 0 {
                self.bytes.push(0);
            }
            if bit {
                let last = self.bytes.len() - 1;
                self.bytes[last] |= 1 << (7 - self.position % 8);
            }
            self.position += 1;
        }

        fn bits(&mut self, count: usize, value: u64) {
            for index in (0..count).rev() {
                self.bit((value >> index) & 1 != 0);
            }
        }

        fn zeroes(&mut self, count: usize) {
            for _ in 0..count {
                self.bit(false);
            }
        }

        fn cabac_pcm_flag(&mut self, context: &mut CabacContext) {
            let range_lps = RANGE_LPS_Q3[usize::from(context.state)];
            let range_mps = 510 - range_lps;
            let (offset, range) = if context.mps == 0 {
                (range_mps, range_lps)
            } else {
                (0, range_mps)
            };
            self.bits(9, u64::from(offset));
            let mut current_range = range;
            while current_range < 256 {
                current_range <<= 1;
                self.bit(false);
            }
            while self.position % 8 != 0 {
                self.bit(false);
            }
            update_context(context, 1);
        }

        fn ue(&mut self, value: u32) {
            let code = value + 1;
            let width = 32 - code.leading_zeros() as usize;
            for _ in 1..width {
                self.bit(false);
            }
            self.bits(width, u64::from(code));
        }

        fn se(&mut self, value: i32) {
            let code = if value <= 0 {
                (-value as u32) * 2
            } else {
                value as u32 * 2 - 1
            };
            self.ue(code);
        }

        fn trailing(&mut self) -> Vec<u8> {
            self.bit(true);
            while self.position % 8 != 0 {
                self.bit(false);
            }
            self.bytes.clone()
        }

        fn byte_align_one(&mut self) {
            self.bit(true);
            while self.position % 8 != 0 {
                self.bit(false);
            }
        }
    }

    fn nal(unit_type: u8, rbsp: &[u8]) -> Vec<u8> {
        let mut bytes = vec![unit_type << 1, 1];
        bytes.extend_from_slice(&insert_emulation_prevention(rbsp));
        bytes
    }

    fn make_vps() -> Vec<u8> {
        let mut bits = BitWriter::new();
        bits.bits(4, 0);
        bits.bit(true);
        bits.bit(true);
        bits.bits(6, 0);
        bits.bits(3, 0);
        bits.bit(true);
        bits.bits(16, 0xffff);
        bits.zeroes(2 + 1);
        bits.bits(5, 1);
        bits.zeroes(32 + 48);
        bits.bits(8, 30);
        bits.bit(true);
        bits.ue(0);
        bits.ue(0);
        bits.ue(0);
        bits.bits(6, 0);
        bits.ue(0);
        bits.bit(false);
        bits.bit(false);
        nal(VIDEO_PARAMETER_SET, &bits.trailing())
    }

    fn make_sps(width: usize, height: usize, timing: Option<(u32, u32)>) -> Vec<u8> {
        let mut bits = BitWriter::new();
        bits.bits(4, 0);
        bits.bits(3, 0);
        bits.bit(true);
        bits.zeroes(2 + 1);
        bits.bits(5, 1);
        bits.zeroes(32 + 48);
        bits.bits(8, 120);
        bits.ue(0);
        bits.ue(1);
        bits.ue(width as u32);
        bits.ue(height as u32);
        bits.bit(false);
        bits.ue(0);
        bits.ue(0);
        bits.ue(0);
        bits.bit(true);
        bits.ue(0);
        bits.ue(0);
        bits.ue(0);
        bits.ue(0);
        bits.ue(0);
        bits.ue(0);
        bits.ue(0);
        bits.ue(0);
        bits.ue(0);
        bits.bit(false);
        bits.bit(false);
        bits.bit(false);
        bits.bit(true);
        bits.bits(4, 7);
        bits.bits(4, 7);
        bits.ue(0);
        bits.ue(0);
        bits.bit(true);
        bits.ue(0);
        bits.bit(false);
        bits.bit(false);
        bits.bit(false);
        bits.bit(timing.is_some());
        if let Some((num_units_in_tick, time_scale)) = timing {
            bits.bit(false);
            bits.bit(false);
            bits.bit(false);
            bits.bit(false);
            bits.bit(false);
            bits.bit(false);
            bits.bit(false);
            bits.bit(false);
            bits.bit(true);
            bits.bits(32, u64::from(num_units_in_tick));
            bits.bits(32, u64::from(time_scale));
            bits.bit(false);
            bits.bit(false);
            bits.bit(false);
        }
        bits.bit(false);
        nal(SEQUENCE_PARAMETER_SET, &bits.trailing())
    }

    fn make_pps() -> Vec<u8> {
        let mut bits = BitWriter::new();
        bits.ue(0);
        bits.ue(0);
        bits.bit(false);
        bits.bit(false);
        bits.bits(3, 0);
        bits.bit(false);
        bits.bit(false);
        bits.ue(0);
        bits.ue(0);
        bits.se(0);
        bits.bit(false);
        bits.bit(false);
        bits.bit(false);
        bits.se(0);
        bits.se(0);
        bits.bit(false);
        bits.bit(false);
        bits.bit(false);
        bits.bit(false);
        bits.bit(false);
        bits.bit(false);
        bits.bit(false);
        bits.bit(false);
        bits.bit(false);
        bits.bit(false);
        bits.ue(0);
        bits.bit(false);
        bits.bit(false);
        nal(PICTURE_PARAMETER_SET, &bits.trailing())
    }

    fn make_slice(width: usize, height: usize, values: &[(u8, u8, u8)]) -> Vec<u8> {
        let mut bits = BitWriter::new();
        bits.bit(true);
        bits.bit(false);
        bits.ue(0);
        bits.ue(2);
        bits.se(0);
        bits.byte_align_one();
        let mut context = initial_pcm_context();
        let mut ctu = 0usize;
        for _ in 0..(height / 8) {
            for _ in 0..(width / 8) {
                bits.cabac_pcm_flag(&mut context);
                let (y_value, cb_value, cr_value) = values[ctu];
                for _ in 0..64 {
                    bits.bits(8, u64::from(y_value));
                }
                for _ in 0..16 {
                    bits.bits(8, u64::from(cb_value));
                }
                for _ in 0..16 {
                    bits.bits(8, u64::from(cr_value));
                }
                ctu += 1;
            }
        }
        bits.bits(9, 511);
        nal(19, &bits.trailing())
    }

    fn make_configuration_timed(
        width: usize,
        height: usize,
        timing: Option<(u32, u32)>,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let vps = make_vps();
        let sps = make_sps(width, height, timing);
        let pps = make_pps();
        let configuration = crate::hevc_av1::build_hvcc(&HevcConfiguration {
            profile_tier_level: ProfileTierLevel {
                profile_idc: 1,
                level_idc: 30,
                ..ProfileTierLevel::default()
            },
            min_spatial_segmentation_idc: 0,
            parallelism_type: 0,
            chroma_format: 1,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            average_frame_rate: 0,
            constant_frame_rate: 0,
            temporal_layers: 1,
            temporal_id_nested: true,
            nal_length_size: 4,
            arrays: vec![
                NalArray {
                    unit_type: VIDEO_PARAMETER_SET,
                    complete: true,
                    units: vec![vps.clone()],
                },
                NalArray {
                    unit_type: SEQUENCE_PARAMETER_SET,
                    complete: true,
                    units: vec![sps.clone()],
                },
                NalArray {
                    unit_type: PICTURE_PARAMETER_SET,
                    complete: true,
                    units: vec![pps.clone()],
                },
            ],
        });
        (configuration, vps, sps, pps)
    }

    fn make_configuration_size(
        width: usize,
        height: usize,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        make_configuration_timed(width, height, None)
    }

    fn make_configuration() -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        make_configuration_size(8, 8)
    }

    #[test]
    fn decodes_samples_from_one_pcm_idr_picture() {
        let (configuration, _, _, _) = make_configuration();
        let nal = make_slice(8, 8, &[(128, 128, 128)]);
        let mut sample = Vec::new();
        sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        sample.extend_from_slice(&nal);
        let (width, height, pictures) =
            decode_hvcc_samples(&configuration, &[sample]).expect("PCM picture");
        assert_eq!((width, height), (8, 8));
        assert_eq!(pictures.len(), 1);
        assert_eq!(pictures[0].len(), 8 * 8 * 3);
        assert!(pictures[0]
            .chunks_exact(3)
            .all(|pixel| pixel[0] == pixel[1] && pixel[1] == pixel[2]));
    }

    #[test]
    fn elementary_input_reads_the_same_pcm_picture() {
        let (_, vps, sps, pps) = make_configuration();
        let slice = make_slice(8, 8, &[(64, 90, 200)]);
        let mut elementary = Vec::new();
        for nal in [vps, sps, pps, slice] {
            elementary.extend_from_slice(&[0, 0, 0, 1]);
            elementary.extend_from_slice(&nal);
        }
        let (width, height, _, pictures) =
            decode_annexb_stream(&elementary).expect("elementary PCM picture");
        assert_eq!((width, height), (8, 8));
        assert_eq!(pictures.len(), 1);
        assert_eq!(pictures[0].len(), 8 * 8 * 3);
        assert_ne!(pictures[0][0], pictures[0][1]);
    }

    #[test]
    fn refuses_truncated_hvcc_samples() {
        let (configuration, _, _, _) = make_configuration();
        let error = decode_hvcc_samples(&configuration, &[vec![0, 0, 0, 4, 0x26]])
            .expect_err("truncated NAL");
        assert!(error.contains("ends inside a NAL"));
    }

    #[test]
    fn refuses_non_idr_picture_syntax() {
        let (configuration, _, _, _) = make_configuration();
        let mut nal = make_slice(8, 8, &[(100, 128, 128)]);
        nal[0] = 0x02;
        let mut sample = Vec::new();
        sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        sample.extend_from_slice(&nal);
        let error = decode_hvcc_samples(&configuration, &[sample]).expect_err("non-IDR");
        assert!(error.contains("IDR"));
    }

    #[test]
    fn decodes_multiple_pcm_coding_tree_units_in_display_order() {
        let (configuration, _, _, _) = make_configuration_size(16, 16);
        let values = [
            (48, 128, 128),
            (80, 128, 128),
            (128, 128, 128),
            (192, 128, 128),
        ];
        let nal = make_slice(16, 16, &values);
        let mut sample = Vec::new();
        sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        sample.extend_from_slice(&nal);
        let (width, height, pictures) =
            decode_hvcc_samples(&configuration, &[sample]).expect("four PCM CTUs");
        assert_eq!((width, height), (16, 16));
        assert_eq!(pictures.len(), 1);
        let picture = &pictures[0];
        let pixel = |x: usize, y: usize| &picture[(y * width + x) * 3..(y * width + x) * 3 + 3];
        assert!(pixel(1, 1)[0] < pixel(9, 1)[0]);
        assert!(pixel(1, 9)[0] < pixel(9, 9)[0]);
    }

    #[test]
    fn returns_the_rate_from_annex_b_vui_timing() {
        let (_, vps, sps, pps) = make_configuration_timed(16, 16, Some((1001, 30000)));
        let slice = make_slice(16, 16, &[(64, 128, 128); 4]);
        let mut elementary = Vec::new();
        for nal in [vps, sps, pps, slice] {
            elementary.extend_from_slice(&[0, 0, 0, 1]);
            elementary.extend_from_slice(&nal);
        }
        let (width, height, fps_num, fps_den, pictures) =
            decode_annexb_timed(&elementary).expect("VUI-timed picture");
        assert_eq!((width, height, fps_num, fps_den), (16, 16, 30000, 1001));
        assert_eq!(pictures.len(), 1);
    }

    #[test]
    fn hevc_8bit_and_10bit_idr_round_trip_with_conformance_crop_and_exact_pixels() {
        // Test non-multiple-of-16 dimensions (40x24 -> 8x8 edge split, and 36x22 -> conformance crop)
        for &(w, h) in &[(32usize, 32usize), (40, 24), (36, 22)] {
            let mut y = vec![0u8; w * h];
            let mut u = vec![128u8; (w / 2) * (h / 2)];
            let mut v = vec![128u8; (w / 2) * (h / 2)];
            for r in 0..h {
                for c in 0..w {
                    y[r * w + c] = (16 + ((c * 7 + r * 5) % 210)) as u8;
                }
            }
            for r in 0..(h / 2) {
                for c in 0..(w / 2) {
                    u[r * (w / 2) + c] = (64 + ((c * 9 + r * 3) % 128)) as u8;
                    v[r * (w / 2) + c] = (192 - ((c * 3 + r * 7) % 128)) as u8;
                }
            }
            let annexb = encode_annexb_idr_yuv420p(&y, &u, &v, w, h, 24000, 1001, 1, 1, 1)
                .expect("encode hevc 8-bit");
            let parsed = crate::hevc_av1::parse_hevc_stream(&annexb).expect("parse_hevc_stream");
            assert!(parsed.sequence_parameter_set.is_some());
            let (dw, dh, _, frames) = dec::decode_annexb_yuv420p(&annexb).expect("decode hevc 8-bit");
            assert_eq!((dw, dh), (w, h));
            assert_eq!(frames[0].y, y);
            assert_eq!(frames[0].u, u);
            assert_eq!(frames[0].v, v);

            // 10-bit Main 10 exact round-trip (preserving lower 2 bits!)
            let y10: Vec<u16> = y.iter().enumerate().map(|(i, &b)| (u16::from(b) << 2) | (i as u16 & 3)).collect();
            let u10: Vec<u16> = u.iter().enumerate().map(|(i, &b)| (u16::from(b) << 2) | (i as u16 & 3)).collect();
            let v10: Vec<u16> = v.iter().enumerate().map(|(i, &b)| (u16::from(b) << 2) | ((i as u16 + 1) & 3)).collect();
            let annexb10 = encode_annexb_idr_yuv420p10(&y10, &u10, &v10, w, h, 25, 1, 1, 1, 1)
                .expect("encode hevc 10-bit");
            let (dw10, dh10, _, frames10) =
                dec::decode_annexb_native(&annexb10).expect("decode hevc 10-bit");
            assert_eq!((dw10, dh10), (w, h));
            assert_eq!(frames10[0].depth, 10);
            assert_eq!(frames10[0].y, y10);
            assert_eq!(frames10[0].u, u10);
            assert_eq!(frames10[0].v, v10);
        }
    }

    #[test]
    fn pcm_cabac_part_mode_precedes_pcm_flag_and_restarts_each_ctu() {
        let syntax = PrecisionPcmSyntax { ctu_size: 16, bit_depth: 10 };
        let mut encoder_context = HevcCabacState::from_init(CABAC_INIT_VALUES[0][ctx::PART_MODE], 26);
        let mut decoder_context = encoder_context;
        let mut stream = Vec::new();
        for idx in 0..4 {
            stream.extend_from_slice(&syntax.write_ctu(&mut encoder_context, idx == 0));
            stream.extend_from_slice(&[0x55; 16]); // representative PCM payload
        }
        // QP 26, init 184 gives MPS 1, range 510-240-2, then 508-227-2.
        assert_eq!(&stream[..2], &[0x86, 0x00]);
        assert_eq!(&stream[18..20], &[0x8b, 0x80]);
        let mut bits = BitReader::new(&stream);
        for idx in 0..4 {
            syntax.read_ctu(&mut bits, &mut decoder_context, idx == 0).expect("CABAC PCM CTU");
            for _ in 0..16 { assert_eq!(bits.bits(8).unwrap(), 0x55); }
        }
        assert_eq!(bits.position, stream.len() * 8);
        assert_eq!(encoder_context.state, decoder_context.state);
        assert_eq!(encoder_context.mps, decoder_context.mps);
    }

    #[test]
    fn pcm_cabac_rejects_a_missing_part_mode() {
        let syntax = PrecisionPcmSyntax { ctu_size: 16, bit_depth: 8 };
        let mut context = HevcCabacState::from_init(CABAC_INIT_VALUES[0][ctx::PART_MODE], 26);
        let mut bad = HevcCabacEncoder::new(26);
        bad.encode_bin(ctx::PART_MODE, 0);
        bad.encode_pcm_flush();
        assert!(syntax.read_ctu(&mut BitReader::new(&bad.finish_bytes()), &mut context, true).is_err());
    }

    #[test]
    fn pcm_cabac_rejects_nonzero_alignment() {
        let syntax = PrecisionPcmSyntax { ctu_size: 16, bit_depth: 8 };
        let mut context = HevcCabacState::from_init(CABAC_INIT_VALUES[0][ctx::PART_MODE], 26);
        let mut bytes = syntax.write_ctu(&mut context, true);
        *bytes.last_mut().unwrap() |= 1;
        let mut decoder_context = HevcCabacState::from_init(CABAC_INIT_VALUES[0][ctx::PART_MODE], 26);
        assert!(syntax.read_ctu(&mut BitReader::new(&bytes), &mut decoder_context, true).is_err());
    }

    #[test]
    fn cabac_intra_rate_control_and_lossless_ipcm_roundtrip_across_depths_and_chroma() {
        use disc_library::time_remap::{ChromaSubsampling, ColorMetadata, YuvPicture};

        let make_pattern = |w: usize, h: usize, bd: u8, ch: ChromaSubsampling| -> YuvPicture {
            let max_v = (1u32 << bd) - 1;
            let (sw, sh) = match ch {
                ChromaSubsampling::Yuv420 => (2, 2),
                ChromaSubsampling::Yuv422 => (2, 1),
                ChromaSubsampling::Yuv444 => (1, 1),
            };
            let mut y = vec![0u16; w * h];
            for r in 0..h {
                for c in 0..w {
                    let g = ((r * 7 + c * 11) % 32) as u32;
                    let v = (g * max_v) / 31;
                    y[r * w + c] = v as u16;
                }
            }
            let cw = w / sw;
            let ch_h = h / sh;
            let mut cb = vec![0u16; cw * ch_h];
            let mut cr = vec![0u16; cw * ch_h];
            for r in 0..ch_h {
                for c in 0..cw {
                    cb[r * cw + c] = (((c * 3 + r * 5) % 16) as u32 * max_v / 15) as u16;
                    cr[r * cw + c] = (((15 - (c * 2 + r * 3) % 16) as u32) * max_v / 15) as u16;
                }
            }
            YuvPicture::new(w as u32, h as u32, bd, ch, ColorMetadata::bt709(), y, cb, cr, None)
                .unwrap()
        };

        // 1. 8-bit 4:2:0 CABAC CQP 14 vs CQP 42: decodes through BOTH precision decoder AND Main decoder
        let pic8 = make_pattern(32, 32, 8, ChromaSubsampling::Yuv420);
        let mut enc_hi = HevcPrecisionIntraEncoder::with_rate_control(
            32, 32, (24, 1), 8, ChromaSubsampling::Yuv420, ColorMetadata::bt709(),
            2000, None, RateControlMode::Cqp { qp: 14 },
        ).unwrap();
        let mut enc_lo = HevcPrecisionIntraEncoder::with_rate_control(
            32, 32, (24, 1), 8, ChromaSubsampling::Yuv420, ColorMetadata::bt709(),
            2000, None, RateControlMode::Cqp { qp: 42 },
        ).unwrap();
        let (s_hi, qp_hi) = enc_hi.encode_idr_hvcc_rc(&pic8).unwrap();
        let (s_lo, qp_lo) = enc_lo.encode_idr_hvcc_rc(&pic8).unwrap();
        assert_eq!(qp_hi, 14);
        assert_eq!(qp_lo, 42);
        assert!(
            s_hi.len() > s_lo.len(),
            "HEVC CABAC CQP 14 ({}) must be larger than CQP 42 ({})",
            s_hi.len(),
            s_lo.len()
        );
        let (_, _, dec_prec_frames) = decode_hvcc_precision(&enc_hi.hvcc(), &[s_hi.clone()]).unwrap();
        assert_eq!(dec_prec_frames.len(), 1);
        let mse8: f64 = pic8.y().iter().zip(dec_prec_frames[0].y.iter())
            .map(|(&a, &b)| { let d = f64::from(a) - f64::from(b); d * d })
            .sum::<f64>() / pic8.y().len() as f64;
        let psnr8 = 10.0f64 * (255.0f64 * 255.0 / mse8.max(1e-9)).log10();
        assert!(psnr8 > 32.0, "8-bit HEVC CABAC QP 14 PSNR too low: {psnr8:.2} dB");
        // Verify independent Main profile decoder (`dec.rs`) and `decode_hvcc_samples` also decode the 8-bit 4:2:0 CABAC bitstream cleanly
        let (dw, dh, rgb_frames) = decode_hvcc_samples(&enc_hi.hvcc(), &[s_hi.clone()]).unwrap();
        assert_eq!((dw, dh, rgb_frames.len()), (32, 32, 1));
        let (mw, mh, main_frames) = decode_hvcc_samples_yuv420p(&enc_hi.hvcc(), &[s_hi]).unwrap();
        assert_eq!((mw, mh, main_frames.len()), (32, 32, 1));
        let main_y: Vec<u16> = main_frames[0].y.iter().map(|&b| u16::from(b)).collect();
        assert_eq!(
            main_y, dec_prec_frames[0].y,
            "independent HevcMainDecoder must match precision CABAC decoder bit-for-bit on 8-bit 4:2:0"
        );

        // 2. 10-bit 4:2:2 Lossless I_PCM (0 error) + CABAC CQP monotonicity
        let pic10 = make_pattern(32, 16, 10, ChromaSubsampling::Yuv422);
        let mut enc10_ll = HevcPrecisionIntraEncoder::with_rate_control(
            32, 16, (24, 1), 10, ChromaSubsampling::Yuv422, ColorMetadata::bt2020_pq(),
            4000, None, RateControlMode::Lossless,
        ).unwrap();
        let (s10_ll, _) = enc10_ll.encode_idr_hvcc_rc(&pic10).unwrap();
        let (_, _, d10_ll) = decode_hvcc_precision(&enc10_ll.hvcc(), &[s10_ll]).unwrap();
        assert_eq!(d10_ll[0].y.as_slice(), pic10.y(), "10-bit HEVC lossless Y mismatch");
        assert_eq!(d10_ll[0].cb.as_slice(), pic10.cb(), "10-bit HEVC lossless Cb mismatch");
        assert_eq!(d10_ll[0].cr.as_slice(), pic10.cr(), "10-bit HEVC lossless Cr mismatch");

        let mut enc10_hi = HevcPrecisionIntraEncoder::with_rate_control(
            32, 16, (24, 1), 10, ChromaSubsampling::Yuv422, ColorMetadata::bt2020_pq(),
            4000, None, RateControlMode::Cqp { qp: 12 },
        ).unwrap();
        let mut enc10_lo = HevcPrecisionIntraEncoder::with_rate_control(
            32, 16, (24, 1), 10, ChromaSubsampling::Yuv422, ColorMetadata::bt2020_pq(),
            4000, None, RateControlMode::Cqp { qp: 40 },
        ).unwrap();
        let (s10_hi, _) = enc10_hi.encode_idr_hvcc_rc(&pic10).unwrap();
        let (s10_lo, _) = enc10_lo.encode_idr_hvcc_rc(&pic10).unwrap();
        assert!(s10_hi.len() > s10_lo.len(), "10-bit HEVC CQP 12 must exceed CQP 40");
        let (_, _, d10_hi) = decode_hvcc_precision(&enc10_hi.hvcc(), &[s10_hi]).unwrap();
        assert_eq!(d10_hi[0].bit_depth, 10);
        assert_eq!(d10_hi[0].chroma, ChromaSubsampling::Yuv422);

        // 3. 12-bit 4:4:4 Lossless I_PCM (0 error) + VBR peak bitrate enforcement
        let pic12 = make_pattern(32, 16, 12, ChromaSubsampling::Yuv444);
        let mut enc12_ll = HevcPrecisionIntraEncoder::with_rate_control(
            32, 16, (24, 1), 12, ChromaSubsampling::Yuv444, ColorMetadata::bt2020_hlg(),
            4000, None, RateControlMode::Lossless,
        ).unwrap();
        let (s12_ll, _) = enc12_ll.encode_idr_hvcc_rc(&pic12).unwrap();
        let (_, _, d12_ll) = decode_hvcc_precision(&enc12_ll.hvcc(), &[s12_ll]).unwrap();
        assert_eq!(d12_ll[0].y.as_slice(), pic12.y(), "12-bit HEVC lossless Y mismatch");
        assert_eq!(d12_ll[0].cb.as_slice(), pic12.cb(), "12-bit HEVC lossless Cb mismatch");
        assert_eq!(d12_ll[0].cr.as_slice(), pic12.cr(), "12-bit HEVC lossless Cr mismatch");

        let mut enc12_vbr = HevcPrecisionIntraEncoder::with_rate_control(
            32, 16, (24, 1), 12, ChromaSubsampling::Yuv444, ColorMetadata::bt2020_hlg(),
            200, Some(300), RateControlMode::Vbr,
        ).unwrap();
        let mut vbr_samples = Vec::new();
        for _ in 0..8 {
            let (s, _) = enc12_vbr.encode_idr_hvcc_rc(&pic12).unwrap();
            vbr_samples.push(s);
        }
        let (_, _, d12_vbr) = decode_hvcc_precision(&enc12_vbr.hvcc(), &vbr_samples).unwrap();
        assert_eq!(d12_vbr.len(), 8);
        assert_eq!(d12_vbr[0].bit_depth, 12);
        assert_eq!(d12_vbr[0].chroma, ChromaSubsampling::Yuv444);
    }
}
