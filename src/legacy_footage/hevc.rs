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
    bit_depth_luma: u8,
    bit_depth_chroma: u8,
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
    color_primaries: Option<u8>,
    transfer_characteristics: Option<u8>,
    matrix_coefficients: Option<u8>,
    full_range: bool,
}

impl Sequence {
    fn is_legacy_pcm_subset(&self) -> bool {
        self.pcm_enabled
            && !self.conformance_window
            && self.width % 8 == 0
            && self.height % 8 == 0
            && self.min_cb_log2 == 3
            && self.max_cb_log2 == 3
            && self.min_pcm_log2 == 3
            && self.max_pcm_log2 == 3
            && (8..=12).contains(&self.bit_depth_luma)
            && (8..=12).contains(&self.bit_depth_chroma)
            && self.pcm_bit_depth_luma == self.bit_depth_luma
            && self.pcm_bit_depth_chroma == self.bit_depth_chroma
            && self.pcm_loop_filter_disabled
            && !self.sao_enabled
            && !self.separate_colour_plane
    }
}

#[derive(Clone, Copy, Default)]
struct VuiInfo {
    frame_rate: Option<(u32, u32)>,
    color_primaries: Option<u8>,
    transfer_characteristics: Option<u8>,
    matrix_coefficients: Option<u8>,
    full_range: bool,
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

fn parse_vui_info(bits: &mut BitReader<'_>, max_sub_layers_minus1: u8) -> R<VuiInfo> {
    let mut info = VuiInfo::default();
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
        bits.skip(3)?;
        info.full_range = bits.bit()?;
        if bits.bit()? {
            info.color_primaries = Some(bits.bits(8)? as u8);
            info.transfer_characteristics = Some(bits.bits(8)? as u8);
            info.matrix_coefficients = Some(bits.bits(8)? as u8);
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
    info.frame_rate = if timing_present {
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
    Ok(info)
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
    let bit_depth_luma_minus8 = bits.ue()?;
    let bit_depth_chroma_minus8 = bits.ue()?;
    if bit_depth_luma_minus8 > 4 || bit_depth_chroma_minus8 > 4 {
        return Err("HEVC PCM decoding supports 8-bit to 12-bit luma and chroma only".into());
    }
    let bit_depth_luma = (bit_depth_luma_minus8 + 8) as u8;
    let bit_depth_chroma = (bit_depth_chroma_minus8 + 8) as u8;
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
    let vui = if vui_present {
        parse_vui_info(&mut bits, max_sub_layers_minus1)?
    } else {
        VuiInfo::default()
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
        bit_depth_luma,
        bit_depth_chroma,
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
        frame_rate: vui.frame_rate,
        color_primaries: vui.color_primaries,
        transfer_characteristics: vui.transfer_characteristics,
        matrix_coefficients: vui.matrix_coefficients,
        full_range: vui.full_range,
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

fn decode_pcm_idr_frame(nal: &[u8], sequence: &Sequence, picture: &Picture) -> R<dec::DecodedHevcFrame> {
    let header = parse_nal_header(nal)?;
    if !matches!(header.unit_type, 19 | 20) || header.layer_id != 0 {
        return Err("HEVC PCM decoding accepts IDR pictures from layer zero only".into());
    }
    if !sequence.is_legacy_pcm_subset() {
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
    let luma_bd = usize::from(sequence.pcm_bit_depth_luma);
    let chroma_bd = usize::from(sequence.pcm_bit_depth_chroma);
    let bits_per_ctu = 64usize
        .checked_mul(luma_bd)
        .and_then(|v| v.checked_add(32usize.checked_mul(chroma_bd)?))
        .ok_or("HEVC PCM bit count overflow")?;
    let minimum_pcm_bytes = ctu_count
        .checked_mul(bits_per_ctu)
        .map(|b| b / 8)
        .ok_or("HEVC PCM byte count overflow")?;
    let available_bytes = rbsp.len().saturating_sub(bits.position / 8);
    if available_bytes < minimum_pcm_bytes {
        return Err("HEVC IDR slice ends before all PCM coding units".into());
    }
    let high_bit_depth = sequence.bit_depth_luma > 8 || sequence.bit_depth_chroma > 8;
    let mut y8 = zeroed_plane(luma_len)?;
    let mut cb8 = zeroed_plane(chroma_len)?;
    let mut cr8 = zeroed_plane(chroma_len)?;
    let mut y16 = if high_bit_depth {
        Some(zeroed_plane_u16(luma_len)?)
    } else {
        None
    };
    let mut cb16 = if high_bit_depth {
        Some(zeroed_plane_u16(chroma_len)?)
    } else {
        None
    };
    let mut cr16 = if high_bit_depth {
        Some(zeroed_plane_u16(chroma_len)?)
    } else {
        None
    };
    let luma_shift = sequence.bit_depth_luma.saturating_sub(8);
    let chroma_shift = sequence.bit_depth_chroma.saturating_sub(8);
    let to_u8 = |sample: u16, shift: u8| -> u8 {
        if shift == 0 {
            sample as u8
        } else {
            (((u32::from(sample) + (1u32 << (shift - 1))) >> shift).min(255)) as u8
        }
    };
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
                    let sample = bits.bits(luma_bd)? as u16;
                    y8[y_at] = to_u8(sample, luma_shift);
                    if let Some(ref mut plane) = y16 {
                        plane[y_at] = sample;
                    }
                }
            }
            for row in 0..4 {
                for column in 0..4 {
                    let chroma_at = (ctu_y * 4 + row) * chroma_width + ctu_x * 4 + column;
                    let sample = bits.bits(chroma_bd)? as u16;
                    cb8[chroma_at] = to_u8(sample, chroma_shift);
                    if let Some(ref mut plane) = cb16 {
                        plane[chroma_at] = sample;
                    }
                }
            }
            for row in 0..4 {
                for column in 0..4 {
                    let chroma_at = (ctu_y * 4 + row) * chroma_width + ctu_x * 4 + column;
                    let sample = bits.bits(chroma_bd)? as u16;
                    cr8[chroma_at] = to_u8(sample, chroma_shift);
                    if let Some(ref mut plane) = cr16 {
                        plane[chroma_at] = sample;
                    }
                }
            }
        }
    }
    if bits.bits(9)? < 508 {
        return Err("HEVC PCM slice is missing its end-of-slice flag".into());
    }
    Ok(dec::DecodedHevcFrame {
        width,
        height,
        y: y8,
        u: cb8,
        v: cr8,
        bit_depth_luma: sequence.bit_depth_luma,
        bit_depth_chroma: sequence.bit_depth_chroma,
        y16,
        u16: cb16,
        v16: cr16,
        color_primaries: sequence.color_primaries,
        transfer_characteristics: sequence.transfer_characteristics,
        matrix_coefficients: sequence.matrix_coefficients,
        full_range: sequence.full_range,
    })
}

fn decode_pcm_idr(nal: &[u8], sequence: &Sequence, picture: &Picture) -> R<Vec<u8>> {
    let frame = decode_pcm_idr_frame(nal, sequence, picture)?;
    yuv_frame_to_rgb24(&frame)
}

fn zeroed_plane(length: usize) -> R<Vec<u8>> {
    let mut plane = Vec::new();
    plane
        .try_reserve_exact(length)
        .map_err(|error| format!("cannot allocate HEVC picture plane: {error}"))?;
    plane.resize(length, 0);
    Ok(plane)
}

fn zeroed_plane_u16(length: usize) -> R<Vec<u16>> {
    let mut plane = Vec::new();
    plane
        .try_reserve_exact(length)
        .map_err(|error| format!("cannot allocate HEVC 16-bit picture plane: {error}"))?;
    plane.resize(length, 0);
    Ok(plane)
}

fn hevc_matrix_kr_kb(matrix: Option<u8>, width: usize, height: usize) -> (f64, f64) {
    match matrix {
        Some(1) => (0.2126, 0.0722),        // BT.709
        Some(4) => (0.30, 0.11),            // FCC
        Some(5 | 6) => (0.299, 0.114),      // BT.601
        Some(7) => (0.212, 0.087),          // SMPTE 240M
        Some(9 | 10) => (0.2627, 0.0593),   // BT.2020
        _ => {
            if width >= 1280 || height >= 720 {
                (0.2126, 0.0722)
            } else {
                (0.299, 0.114)
            }
        }
    }
}

fn yuv_frame_to_rgb24(frame: &dec::DecodedHevcFrame) -> R<Vec<u8>> {
    let width = frame.width;
    let height = frame.height;
    let luma_len = width
        .checked_mul(height)
        .ok_or("HEVC picture size overflow")?;
    let chroma_width = (width + 1) / 2;
    let chroma_height = (height + 1) / 2;
    let chroma_len = chroma_width
        .checked_mul(chroma_height)
        .ok_or("HEVC chroma size overflow")?;
    let output_len = luma_len
        .checked_mul(3)
        .ok_or("HEVC RGB picture size overflow")?;
    let high_bit_depth = frame.y16.is_some() && frame.u16.is_some() && frame.v16.is_some();
    if high_bit_depth {
        if frame.y16.as_ref().unwrap().len() != luma_len
            || frame.u16.as_ref().unwrap().len() != chroma_len
            || frame.v16.as_ref().unwrap().len() != chroma_len
        {
            return Err("HEVC decoded 16-bit planes do not match the picture dimensions".into());
        }
    } else if frame.y.len() != luma_len || frame.u.len() != chroma_len || frame.v.len() != chroma_len
    {
        return Err("HEVC decoded planes do not match the picture dimensions".into());
    }
    let mut rgb = Vec::new();
    rgb.try_reserve_exact(output_len)
        .map_err(|error| format!("cannot allocate HEVC RGB picture: {error}"))?;
    rgb.resize(output_len, 0);
    let y_bd = frame.bit_depth_luma.clamp(8, 12);
    let c_bd = frame.bit_depth_chroma.clamp(8, 12);
    let y_scale = f64::from(1u32 << (y_bd - 8));
    let c_scale = f64::from(1u32 << (c_bd - 8));
    let y_max = f64::from((1u32 << y_bd) - 1);
    let c_max = f64::from((1u32 << c_bd) - 1);
    let c_mid = f64::from(1u32 << (c_bd - 1));
    let (kr, kb) = hevc_matrix_kr_kb(frame.matrix_coefficients, width, height);
    let kg = 1.0 - kr - kb;
    let r_v = 2.0 * (1.0 - kr);
    let b_u = 2.0 * (1.0 - kb);
    let g_u = -2.0 * kb * (1.0 - kb) / kg;
    let g_v = -2.0 * kr * (1.0 - kr) / kg;
    for row in 0..height {
        for column in 0..width {
            let y_idx = row * width + column;
            let c_idx = (row / 2) * chroma_width + column / 2;
            let (yv, uv, vv) = if high_bit_depth {
                (
                    f64::from(frame.y16.as_ref().unwrap()[y_idx]),
                    f64::from(frame.u16.as_ref().unwrap()[c_idx]),
                    f64::from(frame.v16.as_ref().unwrap()[c_idx]),
                )
            } else {
                (
                    f64::from(frame.y[y_idx]),
                    f64::from(frame.u[c_idx]),
                    f64::from(frame.v[c_idx]),
                )
            };
            let (r_n, g_n, b_n) = match frame.matrix_coefficients {
                Some(0) => {
                    // Identity GBR
                    (vv / c_max, yv / y_max, uv / c_max)
                }
                Some(8) => {
                    // YCgCo
                    let yn = if frame.full_range {
                        yv / y_max
                    } else {
                        (yv - 16.0 * y_scale) / (219.0 * y_scale)
                    };
                    let cg = if frame.full_range {
                        (uv - c_mid) / c_max
                    } else {
                        (uv - c_mid) / (224.0 * c_scale)
                    };
                    let co = if frame.full_range {
                        (vv - c_mid) / c_max
                    } else {
                        (vv - c_mid) / (224.0 * c_scale)
                    };
                    let tmp = yn - cg;
                    (tmp + co, yn + cg, tmp - co)
                }
                _ => {
                    let yn = if frame.full_range {
                        yv / y_max
                    } else {
                        (yv - 16.0 * y_scale) / (219.0 * y_scale)
                    };
                    let un = if frame.full_range {
                        (uv - c_mid) / c_max
                    } else {
                        (uv - c_mid) / (224.0 * c_scale)
                    };
                    let vn = if frame.full_range {
                        (vv - c_mid) / c_max
                    } else {
                        (vv - c_mid) / (224.0 * c_scale)
                    };
                    (
                        yn + r_v * vn,
                        yn + g_u * un + g_v * vn,
                        yn + b_u * un,
                    )
                }
            };
            let at = y_idx * 3;
            rgb[at] = (r_n.clamp(0.0, 1.0) * 255.0).round() as u8;
            rgb[at + 1] = (g_n.clamp(0.0, 1.0) * 255.0).round() as u8;
            rgb[at + 2] = (b_n.clamp(0.0, 1.0) * 255.0).round() as u8;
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

/// Incremental picture reader for both supported HEVC syntaxes. Process one
/// NAL at a time so an access unit cannot queue an arbitrary number of frames.
pub(crate) struct HevcPictures {
    main: dec::HevcMainDecoder,
    pcm: Option<Sequence>,
    picture: Option<Picture>,
    video_id: Option<u8>,
    length_size: usize,
    allow_pcm: bool,
}

impl HevcPictures {
    pub(crate) fn new() -> Self {
        Self {
            main: dec::HevcMainDecoder::new(),
            pcm: None,
            picture: None,
            video_id: None,
            length_size: 4,
            allow_pcm: true,
        }
    }

    pub(crate) fn configuration(&mut self, data: &[u8]) -> R<()> {
        // Walk the borrowed arrays. A truncated record must not turn a
        // declared unit count into an allocation before its length is known.
        if data.len() < 23 || data[0] != 1 {
            return Err("Invalid HEVC decoder configuration".into());
        }
        self.length_size = usize::from(data[21] & 3) + 1;
        self.allow_pcm = matches!(data[1] & 31, 1 | 2 | 4) && ((data[21] >> 3) & 7) <= 1;
        let mut rest = &data[23..];
        for _ in 0..data[22] {
            let header = rest.get(..3).ok_or("Truncated HEVC parameter array")?;
            let unit_type = header[0] & 63;
            let count = u16::from_be_bytes([header[1],header[2]]);
            rest = &rest[3..];
            for _ in 0..count {
                let size = rest.get(..2).ok_or("Truncated HEVC parameter length")?;
                let n = usize::from(u16::from_be_bytes([size[0],size[1]]));
                let nal = rest.get(2..2+n).ok_or("Truncated HEVC parameter set")?;
                let kind = parse_nal_header(nal)?.unit_type;
                if kind != unit_type || kind <= 31 {
                    return Err("Invalid HEVC configuration NAL type".into());
                }
                self.parameter(nal, kind)?;
                rest = &rest[2+n..];
            }
        }
        Ok(())
    }

    pub(crate) fn length_size(&self) -> usize { self.length_size }

    pub(crate) fn frame_rate(&self) -> Option<(u32, u32)> {
        self.pcm.as_ref().and_then(|s| s.frame_rate).or(self.main.frame_rate)
    }

    pub(crate) fn picture_bytes(&self) -> u64 {
        self.pcm.as_ref().map_or_else(|| self.main.picture_bytes(), |s| {
            let bpp = if s.bit_depth_luma > 8 || s.bit_depth_chroma > 8 { 14 } else { 5 };
            (s.width as u64).saturating_mul(s.height as u64).saturating_mul(bpp)
        })
    }

    fn parameter(&mut self, nal: &[u8], kind: u8) -> R<()> {
        if kind == VIDEO_PARAMETER_SET {
            self.video_id = nal.get(2).map(|v| v >> 4);
        }
        if kind == SEQUENCE_PARAMETER_SET && self.allow_pcm {
            self.pcm = parse_sequence(nal).ok().filter(|s| s.is_legacy_pcm_subset());
            if self.pcm.is_some() { return Ok(()); }
        }
        if kind == PICTURE_PARAMETER_SET && self.pcm.is_some() {
            self.picture = Some(parse_picture(nal)?);
            return Ok(());
        }
        self.main.feed_nal(nal)
    }

    pub(crate) fn nal_decoded(&mut self, nal: &[u8], mut emit: impl FnMut(dec::DecodedHevcFrame) -> R<()>) -> R<()> {
        let kind = parse_nal_header(nal)?.unit_type;
        if kind > 31 {
            return self.parameter(nal, kind);
        }
        if let Some(s) = &self.pcm {
            let pic = self.picture.as_ref().ok_or("Missing HEVC picture parameters")?;
            if self.video_id != Some(s.video_parameter_set_id) || pic.sequence_id != s.id {
                return Err("Inconsistent HEVC parameter sets".into());
            }
            return emit(decode_pcm_idr_frame(nal, s, pic)?);
        }
        self.main.feed_nal(nal)?;
        for frame in self.main.drain_ready() {
            emit(dec::signal_to_legacy(frame))?;
        }
        Ok(())
    }

    pub(crate) fn finish_decoded(&mut self, mut emit: impl FnMut(dec::DecodedHevcFrame) -> R<()>) -> R<()> {
        for frame in self.main.flush() {
            emit(dec::signal_to_legacy(frame))?;
        }
        Ok(())
    }

    pub(crate) fn nal(&mut self, nal: &[u8], mut emit: impl FnMut(usize, usize, &[u8]) -> R<()>) -> R<()> {
        self.nal_decoded(nal, |frame| emit(frame.width, frame.height, &yuv_frame_to_rgb24(&frame)?))
    }

    pub(crate) fn finish(&mut self, mut emit: impl FnMut(usize, usize, &[u8]) -> R<()>) -> R<()> {
        self.finish_decoded(|frame| emit(frame.width, frame.height, &yuv_frame_to_rgb24(&frame)?))
    }
}

/// Decode hvcC-framed samples containing one supported HEVC picture each.
///
/// The returned picture bytes are packed RGB24 in display order. Supports both
/// the legacy 8x8 PCM IDR subset and HEVC Main/Main 10 4:2:0 streams.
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

    if matches!(config.profile_tier_level.profile_idc, 1 | 2 | 4) && config.temporal_layers <= 1 {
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
            .is_some_and(|sps| parse_sequence(sps).is_ok_and(|s| s.is_legacy_pcm_subset()));
        if sps_is_legacy_pcm {
            return decode_nals(&parameter_sets, &access_units);
        }
    }

    let (width, height, yuv_frames) = decode_hvcc_samples_yuv420p(configuration, samples)?;
    let mut rgb_frames = Vec::with_capacity(yuv_frames.len());
    for frame in &yuv_frames {
        rgb_frames.push(yuv_frame_to_rgb24(frame)?);
    }
    Ok((width, height, rgb_frames))
}

/// Decode hvcC-framed samples into native 8/10/12-bit YUV420p pictures in display order.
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
        .is_some_and(|sps| parse_sequence(sps).is_ok_and(|s| s.is_legacy_pcm_subset()));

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
        rgb_frames.push(yuv_frame_to_rgb24(frame)?);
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

    #[test]
    fn decodes_10bit_and_12bit_pcm_idr_pictures_with_vui_color_metadata() {
        for (bd, profile_idc, primaries, transfer, matrix) in [
            (10u8, 2u8, 1u8, 1u8, 1u8),  // Main 10, BT.709
            (12u8, 4u8, 9u8, 14u8, 9u8), // Main 12 / RExt, BT.2020
        ] {
            let vps = make_vps();
            let mut sps_bits = BitWriter::new();
            sps_bits.bits(4, 0);
            sps_bits.bits(3, 0);
            sps_bits.bit(true);
            sps_bits.zeroes(2 + 1);
            sps_bits.bits(5, u64::from(profile_idc));
            sps_bits.zeroes(32 + 48);
            sps_bits.bits(8, 120);
            sps_bits.ue(0);
            sps_bits.ue(1);
            sps_bits.ue(8);
            sps_bits.ue(8);
            sps_bits.bit(false);
            sps_bits.ue(u32::from(bd - 8)); // bit_depth_luma_minus8
            sps_bits.ue(u32::from(bd - 8)); // bit_depth_chroma_minus8
            sps_bits.ue(0);
            sps_bits.bit(true);
            for _ in 0..9 {
                sps_bits.ue(0);
            }
            sps_bits.bit(false);
            sps_bits.bit(false);
            sps_bits.bit(false);
            sps_bits.bit(true); // pcm_enabled
            sps_bits.bits(4, u64::from(bd - 1));
            sps_bits.bits(4, u64::from(bd - 1));
            sps_bits.ue(0);
            sps_bits.ue(0);
            sps_bits.bit(true); // pcm_loop_filter_disabled
            sps_bits.ue(0);
            sps_bits.bit(false);
            sps_bits.bit(false);
            sps_bits.bit(false);
            sps_bits.bit(true); // vui_parameters_present_flag
            sps_bits.bit(false); // aspect_ratio_info_present_flag
            sps_bits.bit(false); // overscan_info_present_flag
            sps_bits.bit(true); // video_signal_type_present_flag
            sps_bits.bits(3, 5); // video_format
            sps_bits.bit(false); // video_full_range_flag
            sps_bits.bit(true); // colour_description_present_flag
            sps_bits.bits(8, u64::from(primaries));
            sps_bits.bits(8, u64::from(transfer));
            sps_bits.bits(8, u64::from(matrix));
            sps_bits.bit(false); // chroma_loc
            sps_bits.bit(false); // neutral_chroma
            sps_bits.bit(false); // field_seq
            sps_bits.bit(false); // frame_field_info
            sps_bits.bit(false); // default_display_window
            sps_bits.bit(true); // vui_timing_info_present_flag
            sps_bits.bits(32, 1);
            sps_bits.bits(32, 24);
            sps_bits.bit(false);
            sps_bits.bit(false);
            sps_bits.bit(false); // bitstream_restriction
            sps_bits.bit(false); // sps_extension_flag
            let sps = nal(SEQUENCE_PARAMETER_SET, &sps_bits.trailing());
            let pps = make_pps();

            // Sub-8-bit sample value (e.g. 513 in 10-bit or 2049 in 12-bit)
            let y_val = (1u16 << (bd - 1)) + 1;
            let c_mid = 1u16 << (bd - 1);
            let mut slice_bits = BitWriter::new();
            slice_bits.bit(true);
            slice_bits.bit(false);
            slice_bits.ue(0);
            slice_bits.ue(2);
            slice_bits.se(0);
            slice_bits.byte_align_one();
            let mut context = initial_pcm_context();
            slice_bits.cabac_pcm_flag(&mut context);
            for _ in 0..64 {
                slice_bits.bits(usize::from(bd), u64::from(y_val));
            }
            for _ in 0..16 {
                slice_bits.bits(usize::from(bd), u64::from(c_mid));
            }
            for _ in 0..16 {
                slice_bits.bits(usize::from(bd), u64::from(c_mid));
            }
            slice_bits.bits(9, 511);
            let slice = nal(19, &slice_bits.trailing());

            let hvcc = crate::hevc_av1::build_hvcc(&HevcConfiguration {
                profile_tier_level: ProfileTierLevel {
                    profile_idc,
                    level_idc: 30,
                    ..ProfileTierLevel::default()
                },
                min_spatial_segmentation_idc: 0,
                parallelism_type: 0,
                chroma_format: 1,
                bit_depth_luma: bd,
                bit_depth_chroma: bd,
                average_frame_rate: 0,
                constant_frame_rate: 0,
                temporal_layers: 1,
                temporal_id_nested: true,
                nal_length_size: 4,
                arrays: vec![
                    NalArray {
                        unit_type: VIDEO_PARAMETER_SET,
                        complete: true,
                        units: vec![vps],
                    },
                    NalArray {
                        unit_type: SEQUENCE_PARAMETER_SET,
                        complete: true,
                        units: vec![sps],
                    },
                    NalArray {
                        unit_type: PICTURE_PARAMETER_SET,
                        complete: true,
                        units: vec![pps],
                    },
                ],
            });

            let mut reader = HevcPictures::new();
            reader.configuration(&hvcc).expect("configure high-depth HEVC");
            let mut frames = Vec::new();
            reader
                .nal_decoded(&slice, |f| {
                    frames.push(f);
                    Ok(())
                })
                .expect("decode high-depth HEVC PCM frame");
            assert_eq!(frames.len(), 1);
            let f = &frames[0];
            assert_eq!((f.bit_depth_luma, f.bit_depth_chroma), (bd, bd));
            assert_eq!(f.color_primaries, Some(primaries));
            assert_eq!(f.transfer_characteristics, Some(transfer));
            assert_eq!(f.matrix_coefficients, Some(matrix));
            let y16 = f.y16.as_ref().expect("16-bit luma plane preserved");
            assert_eq!(y16[0], y_val, "{bd}-bit exact luma sample preserved");
        }
    }
}
