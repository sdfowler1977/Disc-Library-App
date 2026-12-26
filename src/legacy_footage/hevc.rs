//! HEVC parameter parsing and a bounded PCM picture decoder.
//!
//! This subset decodes layer-zero IDR pictures with one intra slice whose
//! whole picture is coded as an integer grid of 8 by 8, 8-bit 4:2:0 PCM
//! coding units. It reads the samples from the coded picture. Cropped
//! pictures, other coding-unit sizes, multiple slices, and non-PCM picture
//! syntax are rejected instead of being approximated.

pub mod dec;
mod dsp;
mod syntax;
mod tables;

use crate::hevc_av1::{
    parse_hvcc, parse_nal_header, remove_emulation_prevention, PICTURE_PARAMETER_SET,
    SEQUENCE_PARAMETER_SET, VIDEO_PARAMETER_SET,
};

type R<T> = Result<T, String>;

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
            let total = negative.checked_add(positive).ok_or("HEVC reference count overflow")?;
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
    let log2_max_pic_order_cnt_lsb = bits.ue()?.checked_add(4)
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
            let chroma = (bits.bits(4)? + 1) as u8;
            let min = log2_size(bits.ue()?, "HEVC minimum PCM block size")?;
            let max = min.checked_add(u8::try_from(bits.ue()?).map_err(|_| "HEVC PCM block difference is too large")?)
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

/// ITU-T H.265 / ISO 23008-2 intraframe 16x16 PCM encoder supporting
/// 8/10/12-bit precision, 4:2:0 / 4:2:2 / 4:4:4 chroma subsampling,
/// conformance crop windows, and full VUI colourimetry (BT.601 / BT.709 /
/// BT.2020 / PQ / HLG).
pub struct HevcPrecisionIntraEncoder {
    coded_w: usize,
    coded_h: usize,
    display_w: usize,
    display_h: usize,
    bit_depth: u8,
    chroma: disc_library::time_remap::ChromaSubsampling,
    vps: Vec<u8>,
    sps: Vec<u8>,
    pps: Vec<u8>,
    hvcc: Vec<u8>,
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
        );
        let pps = Self::build_pps();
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
            vps,
            sps,
            pps,
            hvcc,
        })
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
        b.bit(true); // pcm_enabled_flag
        b.bits(4, u64::from(bit_depth - 1)); // pcm_sample_bit_depth_luma_minus1
        b.bits(4, u64::from(bit_depth - 1)); // pcm_sample_bit_depth_chroma_minus1
        b.ue(1); // log2_min_pcm_luma_coding_block_size_minus3 = 1 (16x16)
        b.ue(0); // log2_diff_max_min_pcm_luma_coding_block_size = 0 (16x16)
        b.bit(true); // pcm_loop_filter_disabled_flag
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

    fn build_pps() -> Vec<u8> {
        let mut b = PrecisionBitWriter::new();
        b.ue(0);
        b.ue(0);
        b.bit(false);
        b.bit(false);
        b.bits(3, 0);
        b.bit(false);
        b.bit(false);
        b.ue(0);
        b.ue(0);
        b.se(0);
        b.bit(false);
        b.bit(false);
        b.bit(false);
        b.se(0);
        b.se(0);
        b.zeroes(10);
        b.ue(0);
        b.bit(false);
        b.bit(false);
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

        for idx in 0..total_ctus {
            let cy = idx / ctu_cols;
            let cx = idx % ctu_cols;
            let prefix = if idx == 0 { [0xFE, 0x80] } else { [0xFD, 0x80] };
            b.bytes.extend_from_slice(&prefix);
            b.bit_pos += 16;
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
        b.bytes.extend_from_slice(&[0xFE, 0x80]);
        b.bit_pos += 16;
        Ok(Self::wrap_nal(19, &b.bytes))
    }

    pub fn encode_idr_hvcc(&self, frame: &disc_library::time_remap::YuvPicture) -> R<Vec<u8>> {
        let nal = self.encode_idr_nal(frame)?;
        let mut out = Vec::with_capacity(4 + nal.len());
        out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        out.extend_from_slice(&nal);
        Ok(out)
    }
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
        // 16x16 PCM CTU encoding uses ITU-T H.265 EncodeTerminate(1) (`[0xFE, 0x80]`
        // for CTU 0, `[0xFD, 0x80]` for CTU 1..N-1, `[0xFE, 0x80]` end-of-slice).
        for idx in 0..(ctu_cols * ctu_rows) {
            let cy = idx / ctu_cols;
            let cx = idx % ctu_cols;
            let marker = bits.bits(16)? as u16;
            let expected = if idx == 0 { 0xFE80 } else { 0xFD80 };
            if marker != expected {
                return Err(format!(
                    "HEVC 16x16 PCM CTU marker mismatch (expected 0x{expected:04X}, got 0x{marker:04X})"
                ));
            }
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
            if seq.pcm_enabled
                && seq.video_parameter_set_id == vps_id
                && pic.sequence_id == seq.id
                && matches!(seq.min_cb_log2, 3 | 4)
            {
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
                    match decode_precision_pcm_idr(nal, &seq, &pic) {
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
/// and full HEVC Main Profile 8-bit 4:2:0 streams.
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
            .is_some_and(|sps| parse_sequence(sps).is_ok());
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
        rgb_frames.push(yuv420p_to_rgb24(&frame.y, &frame.u, &frame.v, frame.width, frame.height)?);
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
        .is_some_and(|sps| parse_sequence(sps).is_ok());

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
            .ok_or_else(|| "HEVC elementary stream carries no sequence parameter set".to_string())?;
        let frame_rate = parse_sequence(sps)?.frame_rate;
        let (width, height, pictures) = decode_nals(&parameter_sets, &access_units)?;
        return Ok((width, height, frame_rate, pictures));
    }

    let (width, height, frame_rate, yuv_frames) = dec::decode_annexb_yuv420p(data)?;
    let mut rgb_frames = Vec::with_capacity(yuv_frames.len());
    for frame in &yuv_frames {
        rgb_frames.push(yuv420p_to_rgb24(&frame.y, &frame.u, &frame.v, frame.width, frame.height)?);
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
}
