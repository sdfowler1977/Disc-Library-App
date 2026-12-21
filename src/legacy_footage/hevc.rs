//! HEVC parameter parsing and bounded Main picture reconstruction.
//!
//! Layer-zero pictures decode 8-bit 4:2:0 samples from coded data. Unsupported
//! coding tools return explicit errors before a picture is emitted.

use crate::hevc_av1::{
    parse_hvcc, parse_nal_header, remove_emulation_prevention, PICTURE_PARAMETER_SET,
    SEQUENCE_PARAMETER_SET, VIDEO_PARAMETER_SET,
};

#[path = "hevc_cabac.rs"]
mod cabac;
#[path = "hevc_coeff.rs"]
mod coeff;
#[path = "hevc_filter.rs"]
mod filter;
#[path = "hevc_intra.rs"]
mod intra;
#[path = "hevc_inter.rs"]
mod inter;
#[path = "hevc_motion.rs"]
mod motion;
#[path = "hevc_tree.rs"]
mod tree;

type R<T> = Result<T, String>;

const PCM_FLAG_INIT_VALUE: u8 = 0;

#[derive(Clone)]
struct Sequence {
    video_parameter_set_id: u8,
    id: u32,
    width: usize,
    height: usize,
    display: (usize, usize, usize, usize),
    pcm_enabled: bool,
    pcm_bit_depth_luma: u8,
    pcm_bit_depth_chroma: u8,
    min_cb_log2: u8,
    max_cb_log2: u8,
    poc_bits: usize,
    short_term_sets: usize,
    long_term_present: bool,
    temporal_mvp: bool,
    min_tb_log2: u8,
    max_tb_log2: u8,
    max_intra_transform_depth: u32,
    max_inter_transform_depth: u32,
    amp_enabled: bool,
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
    l0_defaults: usize,
    l1_defaults: usize,
    weighted_pred: bool,
    weighted_bipred: bool,
    list_modification: bool,
    loop_filter_across_slices: bool,
    deblocking_control_present: bool,
    deblocking_override_present: bool,
    deblocking_disabled: bool,
    beta_offset: i32,
    tc_offset: i32,
    slice_header_extension: bool,
    tiles: bool,
    entropy_coding_sync: bool,
    transquant_bypass: bool,
    cu_qp_delta: bool,
    diff_cu_qp_delta_depth: u32,
    slice_chroma_qp_offsets: bool,
    sign_data_hiding: bool,
    cb_qp_offset: i32,
    cr_qp_offset: i32,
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
        return Err("HEVC decoding supports one temporal layer".into());
    }
    bits.bit()?;
    skip_profile_tier_level(&mut bits, max_sub_layers_minus1)?;
    let id = bits.ue()?;
    let chroma_format = bits.ue()?;
    if chroma_format != 1 {
        return Err("HEVC decoding supports 4:2:0 chroma only".into());
    }
    let width = usize::try_from(bits.ue()?).map_err(|_| "HEVC width exceeds this host")?;
    let height = usize::try_from(bits.ue()?).map_err(|_| "HEVC height exceeds this host")?;
    // In a 4:2:0 sequence each window offset spans two luma samples.
    // Prediction uses the complete coded raster, including the hidden border.
    let mut offsets = [0usize; 4];
    if bits.bit()? {
        for offset in &mut offsets {
            *offset = (bits.ue()? as usize)
                .checked_mul(2)
                .ok_or("HEVC picture window overflow")?;
        }
    }
    let [left, right, top, bottom] = offsets;
    let extent = |length: usize, low: usize, high: usize| {
        length
            .checked_sub(low)
            .and_then(|n| n.checked_sub(high))
            .filter(|&n| n > 0)
            .ok_or("HEVC conformance window exceeds the picture")
    };
    let display = (
        left,
        top,
        extent(width, left, right)?,
        extent(height, top, bottom)?,
    );
    if bits.ue()? != 0 || bits.ue()? != 0 {
        return Err("HEVC decoding supports 8-bit luma and chroma only".into());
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
    let min_tb_log2 = u8::try_from(
        bits.ue()?
            .checked_add(2)
            .ok_or("HEVC transform size overflow")?,
    )
    .map_err(|_| "HEVC transform size exceeds host")?;
    let max_tb_log2 = min_tb_log2
        .checked_add(u8::try_from(bits.ue()?).map_err(|_| "HEVC transform range exceeds host")?)
        .ok_or("HEVC transform size overflow")?;
    let max_inter_transform_depth = bits.ue()?;
    let max_intra_transform_depth = bits.ue()?;
    let scaling_list_enabled = bits.bit()?;
    if scaling_list_enabled && bits.bit()? {
        skip_scaling_list(&mut bits)?;
    }
    let amp_enabled = bits.bit()?;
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
    let long_term_present = bits.bit()?;
    if long_term_present {
        let count = bits.ue()?;
        if count > 32 {
            return Err("HEVC long-term reference count exceeds 32".into());
        }
        for _ in 0..count {
            bits.skip(log2_max_pic_order_cnt_lsb)?;
            bits.bit()?;
        }
    }
    let temporal_mvp = bits.bit()?;
    bits.bit()?;
    let vui_present = bits.bit()?;
    let frame_rate = if vui_present {
        skip_vui(&mut bits, max_sub_layers_minus1)?
    } else {
        None
    };
    if bits.bit()? {
        return Err("HEVC decoding rejects sequence extensions".into());
    }
    if width == 0 || height == 0 {
        return Err("HEVC picture dimensions must be nonzero".into());
    }
    Ok(Sequence {
        video_parameter_set_id,
        id,
        width,
        height,
        display,
        pcm_enabled,
        pcm_bit_depth_luma,
        pcm_bit_depth_chroma,
        min_cb_log2,
        max_cb_log2,
        poc_bits: log2_max_pic_order_cnt_lsb,
        short_term_sets: short_term_count,
        long_term_present,
        temporal_mvp,
        min_tb_log2,
        max_tb_log2,
        max_intra_transform_depth,
        max_inter_transform_depth,
        amp_enabled,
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
    let sign_data_hiding = bits.bit()?;
    let cabac_init_present = bits.bit()?;
    let l0_defaults = bits.ue()? as usize + 1;
    let l1_defaults = bits.ue()? as usize + 1;
    let init_qp_minus26 = bits.se()?;
    bits.bit()?; // constrained intra prediction
    bits.bit()?; // transform skip
    let cu_qp_delta = bits.bit()?;
    let diff_cu_qp_delta_depth = if cu_qp_delta { bits.ue()? } else { 0 };
    let cb_qp_offset = bits.se()?;
    let cr_qp_offset = bits.se()?;
    let slice_chroma_qp_offsets = bits.bit()?;
    if !(-12..=12).contains(&cb_qp_offset) || !(-12..=12).contains(&cr_qp_offset) {
        return Err("Invalid HEVC chroma quantizer offset".into());
    }
    let weighted_pred = bits.bit()?;
    let weighted_bipred = bits.bit()?;
    let transquant_bypass = bits.bit()?;
    let tiles = bits.bit()?;
    let entropy_coding_sync = bits.bit()?;
    if tiles {
        let columns = bits.ue()? as usize;
        let rows = bits.ue()? as usize;
        if !bits.bit()? {
            for _ in 0..columns.checked_add(rows).ok_or("HEVC tile grid overflow")? {
                bits.ue()?;
            }
        }
        bits.bit()?;
    }
    let loop_filter_across_slices = bits.bit()?;
    let deblocking_control_present = bits.bit()?;
    let mut deblocking_override_present = false;
    let mut deblocking_disabled = false;
    let mut beta_offset = 0;
    let mut tc_offset = 0;
    if deblocking_control_present {
        deblocking_override_present = bits.bit()?;
        deblocking_disabled = bits.bit()?;
        if !deblocking_disabled {
            beta_offset = bits.se()?;
            tc_offset = bits.se()?;
            if !(-6..=6).contains(&beta_offset) || !(-6..=6).contains(&tc_offset) {
                return Err("Invalid HEVC deblocking offset".into());
            }
        }
    }
    if bits.bit()? {
        skip_scaling_list(&mut bits)?;
    }
    let list_modification = bits.bit()?;
    bits.ue()?; // parallel merge level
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
        l0_defaults,
        l1_defaults,
        weighted_pred,
        weighted_bipred,
        list_modification,
        loop_filter_across_slices,
        deblocking_control_present,
        deblocking_override_present,
        deblocking_disabled,
        beta_offset,
        tc_offset,
        slice_header_extension,
        tiles,
        entropy_coding_sync,
        transquant_bypass,
        cu_qp_delta,
        diff_cu_qp_delta_depth,
        slice_chroma_qp_offsets,
        sign_data_hiding,
        cb_qp_offset,
        cr_qp_offset,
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
        || picture.diff_cu_qp_delta_depth != 0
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

// Entry-point offsets count escaped bytes. Translate once to positions in the
// already unescaped slice, without treating a prevention byte as sample data.
fn row_starts(bits: &mut BitReader<'_>, escaped: &[u8], rows: usize) -> R<Vec<usize>> {
    let count = bits.ue()? as usize;
    if count + 1 != rows {
        return Err("HEVC row count disagrees with slice entry points".into());
    }
    let mut lengths = Vec::new();
    if count > 0 {
        let width = bits.ue()? as usize + 1;
        if width > 32 {
            return Err("Invalid HEVC entry point field width".into());
        }
        for _ in 0..count {
            lengths.push(bits.bits(width)? as usize + 1);
        }
    }
    bits.byte_align_one()?;
    let mut starts = vec![bits.position / 8];
    let mut raw = 0usize;
    let mut decoded = 0usize;
    let mut zeros = 0;
    for length in lengths {
        let mut end = None;
        loop {
            if Some(&decoded) == starts.last() && end.is_none() {
                end = Some(raw.checked_add(length).ok_or("HEVC entry point overflow")?);
            }
            if Some(raw) == end {
                break;
            }
            let byte = *escaped
                .get(raw)
                .ok_or("HEVC entry point exceeds the slice")?;
            raw += 1;
            if zeros >= 2 && byte == 3 {
                zeros = 0;
                continue;
            }
            zeros = if byte == 0 { zeros + 1 } else { 0 };
            decoded += 1;
        }
        starts.push(decoded);
    }
    Ok(starts)
}

struct InterHeader {
    poc: i32,
    slice_type: u32,
    list0: Vec<i32>,
    list1: Vec<i32>,
    qp: i32,
    sao: [bool; 2],
    max_merge: u8,
    mvd_l1_zero: bool,
    temporal_mvp: bool,
    collocated_from_l0: bool,
    collocated_ref_idx: usize,
    weights: Option<inter::PredictionWeights>,
    row_offsets: Vec<usize>,
}

fn parse_inter_header(nal: &[u8], sequence: &Sequence, picture: &Picture) -> R<InterHeader> {
    let header = parse_nal_header(nal)?;
    if header.unit_type > 9 || header.layer_id != 0 || sequence.short_term_sets != 0
        || sequence.long_term_present || picture.tiles
        || picture.dependent_slices || picture.output_flag_present || picture.extra_header_bits != 0
        || picture.slice_header_extension
    {
        return Err("Unsupported HEVC inter slice header tools".into());
    }
    let rbsp = remove_emulation_prevention(&nal[2..]);
    let mut bits = BitReader::new(&rbsp);
    if !bits.bit()? || bits.ue()? != picture.id {
        return Err("HEVC inter slice has unexpected picture set or segment address".into());
    }
    let slice_type = bits.ue()?;
    if slice_type > 1 { return Err("HEVC inter picture has invalid slice type".into()); }
    let poc = bits.bits(sequence.poc_bits)? as i32;
    if bits.bit()? { return Err("HEVC inter slice uses unavailable sequence reference set".into()); }
    let negative = bits.ue()? as usize;
    let positive = bits.ue()? as usize;
    if negative + positive > 32 { return Err("HEVC reference set exceeds decoder bounds".into()); }
    let mut previous = 0i32;
    let mut past = Vec::new();
    for _ in 0..negative {
        previous -= bits.ue()? as i32 + 1;
        if bits.bit()? { past.push(poc + previous); }
    }
    previous = 0;
    let mut future = Vec::new();
    for _ in 0..positive {
        previous += bits.ue()? as i32 + 1;
        if bits.bit()? { future.push(poc + previous); }
    }
    let temporal = sequence.temporal_mvp && bits.bit()?;
    let sao = if sequence.sao_enabled { [bits.bit()?, bits.bit()?] } else { [false; 2] };
    let override_count = bits.bit()?;
    let active_l0 = if override_count { bits.ue()? as usize + 1 } else { picture.l0_defaults };
    let active_l1 = if slice_type == 0 {
        if override_count { bits.ue()? as usize + 1 } else { picture.l1_defaults }
    } else { 0 };
    if active_l0 > 16 || active_l1 > 16 { return Err("HEVC active reference count exceeds bounds".into()); }
    let mut default_l0 = past.clone();
    default_l0.extend(&future);
    let mut default_l1 = future;
    default_l1.extend(&past);
    if default_l0.is_empty() { return Err("HEVC inter picture has no active reference".into()); }
    if default_l1.is_empty() { default_l1 = default_l0.clone(); }
    let list_bits = (usize::BITS - (default_l0.len() - 1).leading_zeros()) as usize;
    let mut l0_indices = None;
    let mut l1_indices = None;
    if picture.list_modification && default_l0.len() > 1 {
        if bits.bit()? { l0_indices = Some((0..active_l0).map(|_| bits.bits(list_bits).map(|v| v as usize)).collect::<R<Vec<_>>>()?); }
        if slice_type == 0 && bits.bit()? { l1_indices = Some((0..active_l1).map(|_| bits.bits(list_bits).map(|v| v as usize)).collect::<R<Vec<_>>>()?); }
    }
    let list = |base: &[i32], count: usize, indices: Option<Vec<usize>>| -> R<Vec<i32>> {
        (0..count).map(|i| base.get(indices.as_ref().map_or(i % base.len(), |v| v[i]))
            .copied().ok_or_else(|| "HEVC reference list index exceeds picture set".into())).collect()
    };
    let list0 = list(&default_l0, active_l0, l0_indices)?;
    let list1 = list(&default_l1, active_l1, l1_indices)?;
    let mvd_l1_zero = slice_type == 0 && bits.bit()?;
    if picture.cabac_init_present { bits.bit()?; }
    let mut collocated_from_l0 = true;
    let mut collocated_ref_idx = 0;
    if temporal {
        collocated_from_l0 = if slice_type == 0 { bits.bit()? } else { true };
        if (collocated_from_l0 && active_l0 > 1) || (!collocated_from_l0 && active_l1 > 1) {
            collocated_ref_idx = bits.ue()? as usize;
        }
    }
    let mut weights = None;
    if (slice_type == 1 && picture.weighted_pred) || (slice_type == 0 && picture.weighted_bipred) {
        let denom = bits.ue()? as i32;
        let chroma_denom = denom + bits.se()?;
        if !(0..=7).contains(&denom) || !(0..=7).contains(&chroma_denom) {
            return Err("Invalid HEVC prediction weight denominator".into());
        }
        let base_y = 1i32 << denom;
        let base_c = 1i32 << chroma_denom;
        let mut lists = [Vec::new(), Vec::new()];
        for (list_index, count) in [active_l0, active_l1].into_iter().enumerate() {
            if count == 0 { continue; }
            let luma = (0..count).map(|_| bits.bit()).collect::<R<Vec<_>>>()?;
            let chroma = (0..count).map(|_| bits.bit()).collect::<R<Vec<_>>>()?;
            for i in 0..count {
                let y = if luma[i] {
                    let weight = base_y.checked_add(bits.se()?).ok_or("HEVC luma weight overflow")?;
                    let offset = bits.se()?;
                    inter::ComponentWeight {
                        weight: i16::try_from(weight).map_err(|_| "HEVC luma weight exceeds range")?,
                        offset: i16::try_from(offset).map_err(|_| "HEVC luma offset exceeds range")?,
                    }
                } else { inter::ComponentWeight { weight: base_y as i16, offset: 0 } };
                let mut channels = [inter::ComponentWeight { weight: base_c as i16, offset: 0 }; 2];
                if chroma[i] {
                    for channel in &mut channels {
                        let weight = base_c.checked_add(bits.se()?).ok_or("HEVC chroma weight overflow")?;
                        let delta_offset = bits.se()?;
                        let offset = (128i32 + delta_offset - ((128 * weight) >> chroma_denom)).clamp(-128, 127);
                        *channel = inter::ComponentWeight {
                            weight: i16::try_from(weight).map_err(|_| "HEVC chroma weight exceeds range")?,
                            offset: offset as i16,
                        };
                    }
                }
                lists[list_index].push(inter::ReferenceWeights { y, cb: channels[0], cr: channels[1] });
            }
        }
        weights = Some(inter::PredictionWeights {
            luma_denom: denom as u8,
            chroma_denom: chroma_denom as u8,
            list0: std::mem::take(&mut lists[0]),
            list1: std::mem::take(&mut lists[1]),
        });
    }
    let max_merge = 5u32.checked_sub(bits.ue()?).filter(|&v| v > 0)
        .ok_or("Invalid HEVC merge candidate count")? as u8;
    let qp = 26 + picture.init_qp_minus26 + bits.se()?;
    if !(0..=51).contains(&qp) { return Err("Invalid HEVC inter quantizer".into()); }
    if picture.slice_chroma_qp_offsets { bits.se()?; bits.se()?; }
    if picture.deblocking_control_present && picture.deblocking_override_present {
        if bits.bit()? { return Err("HEVC inter slice deblocking override is unsupported".into()); }
    }
    if picture.loop_filter_across_slices && (sao[0] || sao[1] || !picture.deblocking_disabled) { bits.bit()?; }
    let row_offsets = if picture.entropy_coding_sync {
        row_starts(&mut bits, &nal[2..], sequence.height.div_ceil(1usize << sequence.max_cb_log2))?
    } else {
        bits.byte_align_one()?;
        vec![bits.position / 8]
    };
    Ok(InterHeader { poc, slice_type, list0, list1, qp, sao, max_merge,
        mvd_l1_zero, temporal_mvp: temporal, collocated_from_l0, collocated_ref_idx, weights,
        row_offsets })
}

// Reconstruct the coding-tree profile used by encoders with coding units
// larger than the original 16-sample intra path.
pub(super) struct PicturePlanes {
    pub(super) y: Vec<u8>,
    pub(super) cb: Vec<u8>,
    pub(super) cr: Vec<u8>,
}

struct DecodedReference {
    poc: i32,
    planes: PicturePlanes,
    motion: Option<inter::InterState>,
}

struct QuantizerGroups {
    size: usize,
    ctu_size: usize,
    stride: usize,
    values: Vec<i32>,
    previous: i32,
    current: Option<(usize, usize)>,
}

impl QuantizerGroups {
    fn new(width: usize, height: usize, size: usize, ctu_size: usize, qp: i32) -> R<Self> {
        let stride = width.div_ceil(size);
        let count = stride.checked_mul(height.div_ceil(size))
            .ok_or("HEVC quantizer group grid overflow")?;
        Ok(Self { size, ctu_size, stride, values: vec![qp; count], previous: qp, current: None })
    }

    fn row(&mut self, qp: i32) {
        self.previous = qp;
        self.current = None;
    }

    fn begin(&mut self, x: usize, y: usize, previous_qp: i32) -> Option<i32> {
        let qx = x / self.size;
        let qy = y / self.size;
        if self.current == Some((qx, qy)) {
            return None;
        }
        if let Some((px, py)) = self.current {
            self.values[py * self.stride + px] = previous_qp;
            self.previous = previous_qp;
        }
        let base_x = qx * self.size;
        let base_y = qy * self.size;
        let left = x % self.ctu_size != 0 && base_x % self.ctu_size != 0;
        let top = y % self.ctu_size != 0 && base_y % self.ctu_size != 0;
        let a = if left && qx > 0 { self.values[qy * self.stride + qx - 1] } else { self.previous };
        let b = if top && qy > 0 { self.values[(qy - 1) * self.stride + qx] } else { self.previous };
        self.current = Some((qx, qy));
        Some((a + b + 1) >> 1)
    }

    fn finish(&mut self, qp: i32) {
        if let Some((x, y)) = self.current {
            self.values[y * self.stride + x] = qp;
            self.previous = qp;
        }
    }
}

fn decode_tree_idr_planes(nal: &[u8], sequence: &Sequence, picture: &Picture) -> R<PicturePlanes> {
    let header = parse_nal_header(nal)?;
    if !matches!(header.unit_type, 19 | 20) || header.layer_id != 0 {
        return Err("HEVC coding-tree picture is not a layer-zero IDR".into());
    }
    if sequence.width % (1 << sequence.min_cb_log2) != 0
        || sequence.height % (1 << sequence.min_cb_log2) != 0
        || sequence.max_cb_log2 > 6
        || sequence.min_cb_log2 < 3
        || picture.diff_cu_qp_delta_depth > u32::from(sequence.max_cb_log2 - sequence.min_cb_log2)
        || picture.tiles
        || picture.dependent_slices
        || picture.output_flag_present
        || picture.extra_header_bits != 0
        || picture.transquant_bypass
        || picture.slice_header_extension
    {
        return Err("Unsupported HEVC coding-tree geometry or picture tools".into());
    }
    let rbsp = remove_emulation_prevention(&nal[2..]);
    let mut bits = BitReader::new(&rbsp);
    if !bits.bit()? { return Err("HEVC picture is not its first slice".into()); }
    bits.bit()?;
    if bits.ue()? != picture.id || bits.ue()? != 2 {
        return Err("HEVC IDR coding-tree slice has unexpected picture set or type".into());
    }
    let sao = if sequence.sao_enabled { [bits.bit()?, bits.bit()?] } else { [false; 2] };
    let delta_qp = bits.se()?;
    if picture.deblocking_control_present && picture.deblocking_override_present {
        return Err("HEVC coding-tree slice overrides deblocking".into());
    }
    if picture.loop_filter_across_slices && (sao[0] || sao[1] || !picture.deblocking_disabled) {
        bits.bit()?;
    }
    let ctu_size = 1usize << sequence.max_cb_log2;
    let columns = sequence.width.div_ceil(ctu_size);
    let rows = sequence.height.div_ceil(ctu_size);
    let mut starts = if picture.entropy_coding_sync {
        row_starts(&mut bits, &nal[2..], rows)?
    } else {
        bits.byte_align_one()?;
        vec![bits.position / 8]
    };
    starts.push(rbsp.len());
    let qp = (26 + picture.init_qp_minus26 + delta_qp).clamp(0, 51);
    let width = sequence.width;
    let height = sequence.height;
    let mut y = zeroed_plane(width * height)?;
    let mut cb = zeroed_plane((width / 2) * (height / 2))?;
    let mut cr = zeroed_plane(cb.len())?;
    let mut state = tree::IntraState::new(qp, width, height)?;
    state.set_ctu_size(ctu_size)?;
    let mut split_contexts = [139, 141, 157].map(|v| cabac::Context::new(v, qp));
    let mut offset_models = filter::Models::new(qp);
    let mut offsets = vec![[filter::Offset::default(); 3]; columns * rows];
    let depth_stride = width / (1 << sequence.min_cb_log2);
    let depths = std::cell::RefCell::new(vec![0u8; depth_stride * (height / (1 << sequence.min_cb_log2))]);
    let qg_size = 1usize << (sequence.max_cb_log2 - picture.diff_cu_qp_delta_depth as u8);
    let mut qgroups = QuantizerGroups::new(width, height, qg_size, ctu_size, qp)?;
    let mut row_contexts: Option<(tree::IntraState, [cabac::Context; 3], filter::Models)> = None;
    for (row, extent) in starts.windows(2).enumerate() {
        if row > 0 && picture.entropy_coding_sync {
            qgroups.finish(state.current_qp());
            qgroups.row(qp);
        }
        if row > 0 {
            let (previous, split, sao_models) = row_contexts.as_ref()
                .ok_or("HEVC wavefront context snapshot is absent")?;
            state.copy_cabac_from(previous);
            split_contexts = *split;
            offset_models = *sao_models;
        }
        let stream = rbsp.get(extent[0]..extent[1]).ok_or("Invalid HEVC row offset")?;
        let mut row_bits = BitReader::new(stream);
        let mut arithmetic = cabac::Decoder::new(&mut row_bits)?;
        let end = if picture.entropy_coding_sync { (row + 1) * columns } else { columns * rows };
        for index in row * columns..end {
            let cx = index % columns;
            let cy = index / columns;
            let x = cx * ctu_size;
            let y_at = cy * ctu_size;
            if sao[0] || sao[1] {
                offsets[index] = filter::parse(&mut arithmetic, &mut offset_models, sao,
                    if cx > 0 { Some(offsets[index - 1]) } else { None },
                    if cy > 0 { Some(offsets[index - columns]) } else { None })?;
            }
            let mut split_at = |bx: usize, by: usize, log: u8| {
                let depth = sequence.max_cb_log2 - log;
                let d = depths.borrow();
                let step = 1usize << sequence.min_cb_log2;
                let left = bx >= step && d[(by / step) * depth_stride + bx / step - 1] > depth;
                let top = by >= step && d[((by / step) - 1) * depth_stride + bx / step] > depth;
                usize::from(left) + usize::from(top)
            };
            let mut leaf = |decoder: &mut cabac::Decoder<'_, '_>, bx: usize, by: usize, log: u8| {
                if let Some(predicted) = qgroups.begin(bx, by, state.current_qp()) {
                    state.begin_qp_group_with_predictor(predicted)?;
                    state.record_qp_group((bx / qg_size) * qg_size, (by / qg_size) * qg_size, qg_size)?;
                }
                let step = 1usize << sequence.min_cb_log2;
                for yy in by / step..(by + (1usize << log)) / step {
                    for xx in bx / step..(bx + (1usize << log)) / step {
                        depths.borrow_mut()[yy * depth_stride + xx] = sequence.max_cb_log2 - log;
                    }
                }
                let mut planes = tree::Planes { y: &mut y, cb: &mut cb, cr: &mut cr, width };
                tree::decode_intra_leaf(decoder, &mut state, &mut planes, bx, by, log,
                    sequence.min_cb_log2, sequence.min_tb_log2, sequence.max_tb_log2,
                    sequence.max_intra_transform_depth as u8, qp, picture.cb_qp_offset,
                    picture.cr_qp_offset, picture.cu_qp_delta, picture.sign_data_hiding)
            };
            tree::coding_tree(&mut arithmetic, &mut split_contexts, x, y_at,
                sequence.max_cb_log2, sequence.min_cb_log2, width, height,
                &mut split_at, &mut leaf)?;
            let ended = arithmetic.terminate()?;
            if picture.entropy_coding_sync && cx == columns.saturating_sub(1).min(1) {
                row_contexts = Some((state.clone(), split_contexts, offset_models));
            }
            if ended != (index + 1 == columns * rows) {
                return Err(format!("HEVC coding-tree termination disagrees at unit {index}, ended={ended}, bit={}", arithmetic.bit_position()));
            }
        }
        if end != columns * rows && !arithmetic.terminate()? {
            return Err("Missing HEVC coding-tree row termination".into());
        }
    }
    qgroups.finish(state.current_qp());
    if !picture.deblocking_disabled {
        let (blocks, stride) = state.filter_blocks();
        if stride != width / 4 {
            return Err("HEVC intra deblocking grid width differs from picture".into());
        }
        filter::deblock_grid(&mut y, width, blocks, picture.beta_offset, picture.tc_offset, false, 0);
        filter::deblock_grid(&mut cb, width / 2, blocks, picture.beta_offset, picture.tc_offset, true, picture.cb_qp_offset);
        filter::deblock_grid(&mut cr, width / 2, blocks, picture.beta_offset, picture.tc_offset, true, picture.cr_qp_offset);
    }
    if sao[0] { filter::offsets(&mut y, width, ctu_size, &offsets, 0); }
    if sao[1] {
        filter::offsets(&mut cb, width / 2, ctu_size / 2, &offsets, 1);
        filter::offsets(&mut cr, width / 2, ctu_size / 2, &offsets, 2);
    }
    Ok(PicturePlanes { y, cb, cr })
}

fn decode_inter_planes(
    nal: &[u8], sequence: &Sequence, picture: &Picture,
    header: &InterHeader, references: &[DecodedReference],
) -> R<(PicturePlanes, inter::InterState)> {
    if picture.diff_cu_qp_delta_depth > u32::from(sequence.max_cb_log2 - sequence.min_cb_log2) {
        return Err("HEVC inter picture quantizer group exceeds coding tree".into());
    }
    let rbsp = remove_emulation_prevention(&nal[2..]);
    let mut row_offsets = header.row_offsets.clone();
    row_offsets.push(rbsp.len());
    let width = sequence.width;
    let height = sequence.height;
    let ctu_size = 1usize << sequence.max_cb_log2;
    let columns = width.div_ceil(ctu_size);
    let rows = height.div_ceil(ctu_size);
    let mut y = zeroed_plane(width * height)?;
    let mut cb = zeroed_plane((width / 2) * (height / 2))?;
    let mut cr = zeroed_plane(cb.len())?;
    let mut intra_state = tree::IntraState::for_slice(header.qp, width, height, header.slice_type)?;
    intra_state.set_ctu_size(ctu_size)?;
    let mut inter_state = inter::InterState::new(header.qp, width, height, header.slice_type == 0)?;
    inter_state.set_ctu_log2(sequence.max_cb_log2)?;
    inter_state.set_amp_enabled(sequence.amp_enabled);
    inter_state.set_sign_data_hiding(picture.sign_data_hiding);
    if let Some(weights) = &header.weights {
        inter_state.set_prediction_weights(weights.clone())?;
    }
    inter_state.set_picture_poc(header.poc);
    inter_state.set_quantization(picture.cu_qp_delta,
        picture.cb_qp_offset, picture.cr_qp_offset);
    inter_state.set_transform_limits(sequence.min_tb_log2, sequence.max_tb_log2,
        sequence.max_inter_transform_depth as u8)?;
    inter_state.set_reference_pocs(&header.list0, &header.list1);
    if header.temporal_mvp {
        let collocated_poc = if header.collocated_from_l0 {
            header.list0.get(header.collocated_ref_idx)
        } else {
            header.list1.get(header.collocated_ref_idx)
        };
        if let Some((reference, collocated_poc)) = collocated_poc.and_then(|&poc| {
            references.iter().find(|reference| reference.poc == poc)
                .map(|reference| (reference, poc))
        }) {
            if let Some(motion) = &reference.motion {
                inter_state.set_temporal(motion, header.poc, collocated_poc,
                    &header.list0, &header.list1)?;
            }
        }
    }
    let mut split_contexts = [107, 139, 126].map(|v| cabac::Context::new(v, header.qp));
    let mut offset_models = filter::Models::for_slice(header.qp, header.slice_type);
    let mut offsets = vec![[filter::Offset::default(); 3]; columns * rows];
    let step = 1usize << sequence.min_cb_log2;
    let depth_stride = width / step;
    let depths = std::cell::RefCell::new(vec![0u8; depth_stride * (height / step)]);
    let qg_size = 1usize << (sequence.max_cb_log2 - picture.diff_cu_qp_delta_depth as u8);
    let mut qgroups = QuantizerGroups::new(width, height, qg_size, ctu_size, header.qp)?;
    let l0 = header.list0.iter().map(|poc| references.iter()
        .find(|reference| reference.poc == *poc)
        .map(|reference| &reference.planes)
        .ok_or_else(|| format!("HEVC reference picture {poc} is absent")))
        .collect::<R<Vec<_>>>()?;
    let l1 = header.list1.iter().map(|poc| references.iter()
        .find(|reference| reference.poc == *poc)
        .map(|reference| &reference.planes)
        .ok_or_else(|| format!("HEVC reference picture {poc} is absent")))
        .collect::<R<Vec<_>>>()?;
    let mut row_contexts: Option<(tree::IntraState, inter::InterState, [cabac::Context; 3], filter::Models)> = None;
    for (row, extent) in row_offsets.windows(2).enumerate() {
        if row > 0 && picture.entropy_coding_sync {
            qgroups.finish(inter_state.current_qp());
            qgroups.row(header.qp);
        }
        if row > 0 {
            let (intra, inter, split, sao_models) = row_contexts.as_ref()
                .ok_or("HEVC inter wavefront context snapshot is absent")?;
            intra_state.copy_cabac_from(intra);
            inter_state.copy_cabac_from(inter);
            split_contexts = *split;
            offset_models = *sao_models;
        }
        let stream = rbsp.get(extent[0]..extent[1])
            .ok_or("HEVC inter row offset exceeds picture")?;
        let mut row_bits = BitReader::new(stream);
        let mut arithmetic = cabac::Decoder::new(&mut row_bits)?;
        let end = if picture.entropy_coding_sync { (row + 1) * columns } else { columns * rows };
    for index in row * columns..end {
        let cx = index % columns;
        let cy = index / columns;
        let x = cx * ctu_size;
        let y_at = cy * ctu_size;
        if header.sao[0] || header.sao[1] {
            offsets[index] = filter::parse(&mut arithmetic, &mut offset_models, header.sao,
                if cx > 0 { Some(offsets[index - 1]) } else { None },
                if cy > 0 { Some(offsets[index - columns]) } else { None })?;
        }
        let mut split_at = |bx: usize, by: usize, log: u8| {
            let depth = sequence.max_cb_log2 - log;
            let d = depths.borrow();
            let left = bx >= step && d[(by / step) * depth_stride + bx / step - 1] > depth;
            let top = by >= step && d[((by / step) - 1) * depth_stride + bx / step] > depth;
            usize::from(left) + usize::from(top)
        };
        let mut leaf = |decoder: &mut cabac::Decoder<'_, '_>, bx: usize, by: usize, log: u8| {
            if let Some(predicted) = qgroups.begin(bx, by, inter_state.current_qp()) {
                intra_state.begin_qp_group_with_predictor(predicted)?;
                intra_state.record_qp_group((bx / qg_size) * qg_size, (by / qg_size) * qg_size, qg_size)?;
                inter_state.begin_qp_group_with_predictor(predicted)?;
            }
            for yy in by / step..(by + (1usize << log)) / step {
                for xx in bx / step..(bx + (1usize << log)) / step {
                    depths.borrow_mut()[yy * depth_stride + xx] = sequence.max_cb_log2 - log;
                }
            }
            let mut planes = tree::Planes { y: &mut y, cb: &mut cb, cr: &mut cr, width };
            let skip = inter_state.skip_flag(decoder, bx, by)?;
            if !skip && inter_state.pred_mode_flag(decoder)? {
                inter_state.enter_intra(&mut intra_state);
                let result = tree::decode_intra_leaf(decoder, &mut intra_state, &mut planes, bx, by, log,
                    sequence.min_cb_log2, sequence.min_tb_log2, sequence.max_tb_log2,
                    sequence.max_intra_transform_depth as u8, header.qp, picture.cb_qp_offset,
                    picture.cr_qp_offset, picture.cu_qp_delta, picture.sign_data_hiding);
                inter_state.leave_intra(&intra_state);
                result?;
                inter_state.mark_intra(bx, by, 1usize << log, intra_state.current_qp())
            } else {
                inter_state.decode_leaf(decoder, &mut planes, &l0, &l1, bx, by, log,
                    sequence.min_cb_log2, header.max_merge, skip, header.mvd_l1_zero)?;
                intra_state.mark_inter_ready(width, bx, by, 1usize << log);
                Ok(())
            }
        };
        tree::coding_tree(&mut arithmetic, &mut split_contexts, x, y_at,
            sequence.max_cb_log2, sequence.min_cb_log2, width, height,
            &mut split_at, &mut leaf)?;
        if arithmetic.terminate()? != (index + 1 == columns * rows) {
            return Err(format!("HEVC inter slice termination disagrees at unit {index}"));
        }
        if picture.entropy_coding_sync && cx == columns.saturating_sub(1).min(1) {
            row_contexts = Some((intra_state.clone(), inter_state.clone(), split_contexts, offset_models));
        }
    }
        if end != columns * rows && !arithmetic.terminate()? {
            return Err("Missing HEVC inter wavefront row termination".into());
        }
    }
    qgroups.finish(inter_state.current_qp());
    if !picture.deblocking_disabled {
        let (intra_blocks, intra_stride) = intra_state.filter_blocks();
        if intra_stride != width / 4 {
            return Err("HEVC inter deblocking grid width differs from picture".into());
        }
        let mut blocks = Vec::with_capacity((width / 4) * (height / 4));
        for by in (0..height).step_by(4) {
            for bx in (0..width).step_by(4) {
                let meta = inter_state.block_metadata_at(bx, by)
                    .ok_or("HEVC inter deblocking metadata is absent")?;
                if meta.intra {
                    let mut block = intra_blocks[(by / 4) * intra_stride + bx / 4];
                    block.transform_id |= 1 << 31;
                    block.prediction_id |= 1 << 31;
                    blocks.push(block);
                } else {
                    let motion = inter_state.motion_at(bx, by);
                    let refs = [motion.and_then(|entry| entry.l0).and_then(|vector| {
                        inter_state.reference_poc(0, vector.reference).map(|poc| filter::Reference {
                            poc, mv_x: vector.x, mv_y: vector.y,
                        })
                    }), motion.and_then(|entry| entry.l1).and_then(|vector| {
                        inter_state.reference_poc(1, vector.reference).map(|poc| filter::Reference {
                            poc, mv_x: vector.x, mv_y: vector.y,
                        })
                    })];
                    blocks.push(filter::Block {
                        qp: meta.qp, intra: false, residual: meta.residual, refs,
                        transform_id: meta.transform_id, prediction_id: meta.prediction_id,
                    });
                }
            }
        }
        filter::deblock_grid(&mut y, width, &blocks, picture.beta_offset, picture.tc_offset, false, 0);
        filter::deblock_grid(&mut cb, width / 2, &blocks, picture.beta_offset, picture.tc_offset, true, picture.cb_qp_offset);
        filter::deblock_grid(&mut cr, width / 2, &blocks, picture.beta_offset, picture.tc_offset, true, picture.cr_qp_offset);
    }
    if header.sao[0] { filter::offsets(&mut y, width, ctu_size, &offsets, 0); }
    if header.sao[1] {
        filter::offsets(&mut cb, width / 2, ctu_size / 2, &offsets, 1);
        filter::offsets(&mut cr, width / 2, ctu_size / 2, &offsets, 2);
    }
    Ok((PicturePlanes { y, cb, cr }, inter_state))
}

// The compressed Main path decodes raster-ordered 16-sample intra coding units.
// Tools outside this syntax path return an error before any picture is emitted.
fn decode_intra_idr(nal: &[u8], sequence: &Sequence, picture: &Picture) -> R<Vec<u8>> {
    let header = parse_nal_header(nal)?;
    if !matches!(header.unit_type, 19 | 20) || header.layer_id != 0 {
        return Err("HEVC compressed decoder requires a layer-zero IDR intra picture".into());
    }
    if sequence.width % 16 != 0
        || sequence.height % 16 != 0
        || sequence.max_cb_log2 != 4
        || sequence.min_cb_log2 > 4
        || sequence.min_tb_log2 > 4
        || sequence.max_tb_log2 < 4
        || sequence.pcm_enabled
        || picture.dependent_slices
        || picture.output_flag_present
        || picture.extra_header_bits != 0
        || picture.cabac_init_present
        || picture.slice_chroma_qp_offsets
        || picture.tiles
        || picture.transquant_bypass
        || picture.slice_header_extension
        || picture.deblocking_override_present
    {
        return Err("Unsupported HEVC slice tools. Compressed input requires aligned intra pictures with 16-sample coding trees, with supported transform syntax".into());
    }
    let rbsp = remove_emulation_prevention(&nal[2..]);
    let mut bits = BitReader::new(&rbsp);
    if !bits.bit()? {
        return Err("HEVC compressed picture requires its first slice".into());
    }
    bits.bit()?; // no_output_of_prior_pics_flag
    if bits.ue()? != picture.id {
        return Err("HEVC compressed slice references another picture set".into());
    }
    if bits.ue()? != 2 {
        return Err("HEVC compressed slice is not intra coded".into());
    }
    let sao = if sequence.sao_enabled {
        [bits.bit()?, bits.bit()?]
    } else {
        [false; 2]
    };
    let delta_qp = bits.se()?;
    if picture.deblocking_control_present && picture.deblocking_override_present {
        return Err("HEVC compressed slice overrides deblocking".into());
    }
    if picture.loop_filter_across_slices && (sao[0] || sao[1] || !picture.deblocking_disabled) {
        bits.bit()?;
    }
    let mut starts = if picture.entropy_coding_sync {
        row_starts(&mut bits, &nal[2..], sequence.height / 16)?
    } else {
        bits.byte_align_one()?;
        vec![bits.position / 8]
    };
    starts.push(rbsp.len());
    let qp = 26i32
        .checked_add(picture.init_qp_minus26)
        .and_then(|base| base.checked_add(delta_qp))
        .filter(|q| (0..=51).contains(q))
        .ok_or("Invalid HEVC slice quantizer")?;
    let width = sequence.width;
    let height = sequence.height;
    let chroma_width = width / 2;
    let mut y = zeroed_plane(
        width
            .checked_mul(height)
            .ok_or("HEVC luma dimensions overflow")?,
    )?;
    let mut cb = zeroed_plane(
        chroma_width
            .checked_mul(height / 2)
            .ok_or("HEVC chroma dimensions overflow")?,
    )?;
    let mut cr = zeroed_plane(cb.len())?;
    let columns = width / 16;
    let rows = height / 16;
    let count = columns
        .checked_mul(rows)
        .ok_or("HEVC coding unit count overflow")?;
    let mut modes = vec![1u8; count * 4];
    let mut split_context = cabac::Context::new(139, qp);
    let mut part_context = cabac::Context::new(184, qp);
    let mut prev_context = cabac::Context::new(184, qp);
    let mut chroma_context = cabac::Context::new(63, qp);
    let mut transform_context = cabac::Context::new(138, qp);
    let mut chroma_cbf = [94, 138].map(|n| cabac::Context::new(n, qp));
    let mut luma_cbf = [141, 111].map(|n| cabac::Context::new(n, qp));
    let mut qp_delta_context = cabac::Context::new(154, qp);
    let mut coefficient_models = coeff::Models::new(qp);
    let mut offset_models = filter::Models::new(qp);
    let mut offsets = vec![[filter::Offset::default(); 3]; count];
    let mut splits = vec![false; count];
    let mut saved = None;
    for (row, extent) in starts.windows(2).enumerate() {
        let stream = rbsp
            .get(extent[0]..extent[1])
            .ok_or("Invalid HEVC row offset")?;
        let mut row_bits = BitReader::new(stream);
        let mut arithmetic = cabac::Decoder::new(&mut row_bits)?;
        if let Some(contexts) = saved.take() {
            (
                split_context,
                part_context,
                prev_context,
                chroma_context,
                transform_context,
                chroma_cbf,
                luma_cbf,
                qp_delta_context,
                coefficient_models,
                offset_models,
            ) = contexts;
        }
        let end = if picture.entropy_coding_sync {
            (row + 1) * columns
        } else {
            count
        };
        for index in row * columns..end {
            let cx = index % columns;
            let cy = index / columns;
            let x = cx * 16;
            let y_at = cy * 16;
            if sao[0] || sao[1] {
                offsets[index] = filter::parse(
                    &mut arithmetic,
                    &mut offset_models,
                    sao,
                    if cx > 0 {
                        Some(offsets[index - 1])
                    } else {
                        None
                    },
                    if cy > 0 {
                        Some(offsets[index - columns])
                    } else {
                        None
                    },
                )?;
            }
            if sequence.min_cb_log2 < 4 && arithmetic.bin(&mut split_context)? {
                return Err("Unsupported HEVC coding-unit subdivision".into());
            }

            let partitioned = sequence.min_cb_log2 == 4 && !arithmetic.bin(&mut part_context)?;
            let mut predicted = [false; 4];
            let partitions = if partitioned { 4 } else { 1 };
            for flag in &mut predicted[..partitions] {
                *flag = arithmetic.bin(&mut prev_context)?;
            }
            let origin = cy * columns * 4 + cx * 2;
            for (part, &in_list) in predicted[..partitions].iter().enumerate() {
                let at = origin + (part & 1) + (part >> 1) * columns * 2;
                let left = if cx == 0 && part & 1 == 0 {
                    1
                } else {
                    modes[at - 1]
                };
                let top = if part < 2 { 1 } else { modes[at - columns * 2] };
                let candidates = if left == top {
                    if left < 2 {
                        [0, 1, 26]
                    } else {
                        [left, 2 + ((left + 29) % 32), 2 + ((left + 31) % 32)]
                    }
                } else {
                    [
                        left,
                        top,
                        if left != 0 && top != 0 {
                            0
                        } else if left + top < 2 {
                            26
                        } else {
                            1
                        },
                    ]
                };
                let luma_mode = if in_list {
                    let selected = if !arithmetic.bypass()? {
                        0
                    } else if !arithmetic.bypass()? {
                        1
                    } else {
                        2
                    };
                    candidates[selected]
                } else {
                    let mut rem = 0u8;
                    for _ in 0..5 {
                        rem = (rem << 1) | u8::from(arithmetic.bypass()?);
                    }
                    let mut sorted = candidates;
                    sorted.sort_unstable();
                    let mut mode = rem;
                    for excluded in sorted {
                        if mode >= excluded {
                            mode += 1;
                        }
                    }
                    mode
                };
                modes[at] = luma_mode;
                if !partitioned {
                    modes[at + 1] = luma_mode;
                    modes[at + columns * 2] = luma_mode;
                    modes[at + columns * 2 + 1] = luma_mode;
                }
            }
            let luma_mode = modes[origin];
            let chroma_mode = if !arithmetic.bin(&mut chroma_context)? {
                luma_mode
            } else {
                let selected =
                    (u8::from(arithmetic.bypass()?) << 1) | u8::from(arithmetic.bypass()?);
                let selected = [0, 26, 10, 1][usize::from(selected)];
                if selected == luma_mode {
                    34
                } else {
                    selected
                }
            };

            let split = partitioned
                || (sequence.max_intra_transform_depth > 0
                    && sequence.min_tb_log2 < 4
                    && arithmetic.bin(&mut transform_context)?);
            splits[index] = split;
            let cb_root = arithmetic.bin(&mut chroma_cbf[0])?;
            let cr_root = arithmetic.bin(&mut chroma_cbf[0])?;
            let depth = usize::from(split);
            let log = 4 - depth as u8;
            let size = 1usize << log;
            let mut qp_pending = picture.cu_qp_delta;
            for block in 0..if split { 4 } else { 1 } {
                let bx = x + (block & 1) * size;
                let by = y_at + (block >> 1) * size;
                let luma_mode = modes[origin + (block & 1) + (block >> 1) * columns * 2];
                if split
                    && sequence.min_tb_log2 < 3
                    && sequence.max_intra_transform_depth > u32::from(!partitioned)
                {
                    return Err("HEVC four-sample luma transforms are unsupported".into());
                }
                let cbf_cb = cb_root && (!split || arithmetic.bin(&mut chroma_cbf[1])?);
                let cbf_cr = cr_root && (!split || arithmetic.bin(&mut chroma_cbf[1])?);
                let cbf_y = arithmetic.bin(&mut luma_cbf[depth])?;
                if qp_pending && (cbf_y || cbf_cb || cbf_cr) {
                    qp_pending = false;
                    if arithmetic.bin(&mut qp_delta_context)? {
                        return Err(
                            "HEVC nonzero coding-unit quantisation delta is unsupported".into()
                        );
                    }
                }
                for (channel, plane, mode, coded, q) in [
                    (0, &mut y, luma_mode, cbf_y, qp),
                    (
                        1,
                        &mut cb,
                        chroma_mode,
                        cbf_cb,
                        chroma_qp(qp + picture.cb_qp_offset),
                    ),
                    (
                        2,
                        &mut cr,
                        chroma_mode,
                        cbf_cr,
                        chroma_qp(qp + picture.cr_qp_offset),
                    ),
                ] {
                    let chroma = channel != 0;
                    let scale = u8::from(chroma);
                    let log_size = log - scale;
                    let stride = width >> scale;
                    let (px, py) = (bx >> scale, by >> scale);
                    intra::predict(plane, stride, px, py, 1 << log_size, mode, !chroma)?;
                    if !coded {
                        continue;
                    }
                    let scan = match (log_size + scale, mode) {
                        (..=3, 6..=14) => coeff::Scan::Vertical,
                        (..=3, 22..=30) => coeff::Scan::Horizontal,
                        _ => coeff::Scan::Diagonal,
                    };
                    let values = coeff::decode(
                        &mut arithmetic,
                        &mut coefficient_models,
                        log_size,
                        chroma,
                        q,
                        scan,
                        picture.sign_data_hiding,
                    )?;
                    match log_size {
                        2 => add_residual_block(
                            plane,
                            stride,
                            px,
                            py,
                            4,
                            &intra::inverse_transform_dct_4x4(
                                values
                                    .as_slice()
                                    .try_into()
                                    .map_err(|_| "Invalid HEVC chroma block")?,
                            ),
                        ),
                        3 => add_residual_block(
                            plane,
                            stride,
                            px,
                            py,
                            8,
                            &intra::inverse_transform_8x8(
                                values
                                    .as_slice()
                                    .try_into()
                                    .map_err(|_| "Invalid HEVC transform block")?,
                            ),
                        ),
                        4 => add_residual_block(
                            plane,
                            stride,
                            px,
                            py,
                            16,
                            &intra::inverse_transform_16x16(
                                values
                                    .as_slice()
                                    .try_into()
                                    .map_err(|_| "Invalid HEVC luma block")?,
                            ),
                        ),
                        _ => return Err("Invalid HEVC transform size".into()),
                    }
                }
            }
            if picture.entropy_coding_sync && cx == 1 && cy + 1 < rows {
                saved = Some((
                    split_context,
                    part_context,
                    prev_context,
                    chroma_context,
                    transform_context,
                    chroma_cbf,
                    luma_cbf,
                    qp_delta_context,
                    coefficient_models.clone(),
                    offset_models,
                ));
            }
            if arithmetic.terminate()? != (index + 1 == count) {
                return Err(format!("HEVC compressed slice termination disagrees with picture geometry at unit {index} of {count}, bit {}", arithmetic.bit_position()).into());
            }
        }
        if end != count && !arithmetic.terminate()? {
            return Err("Missing HEVC end of row".into());
        }
    }
    if !picture.deblocking_disabled {
        filter::deblock(
            &mut y,
            width,
            qp,
            picture.beta_offset,
            picture.tc_offset,
            &splits,
            false,
        );
        filter::deblock(
            &mut cb,
            chroma_width,
            chroma_qp(qp + picture.cb_qp_offset),
            picture.beta_offset,
            picture.tc_offset,
            &splits,
            true,
        );
        filter::deblock(
            &mut cr,
            chroma_width,
            chroma_qp(qp + picture.cr_qp_offset),
            picture.beta_offset,
            picture.tc_offset,
            &splits,
            true,
        );
    }
    if sao[0] {
        filter::offsets(&mut y, width, 16, &offsets, 0);
    }
    if sao[1] {
        filter::offsets(&mut cb, chroma_width, 8, &offsets, 1);
        filter::offsets(&mut cr, chroma_width, 8, &offsets, 2);
    }
    yuv420p_to_rgb24(&y, &cb, &cr, width, height)
}

fn chroma_qp(index: i32) -> i32 {
    const MAP: [i32; 14] = [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37];
    let index = index.clamp(0, 57);
    match index {
        0..=29 => index,
        30..=43 => MAP[(index - 30) as usize],
        _ => index - 6,
    }
}

fn add_residual_block(
    plane: &mut [u8],
    stride: usize,
    x: usize,
    y: usize,
    size: usize,
    residual: &[i16],
) {
    for row in 0..size {
        for column in 0..size {
            let sample = &mut plane[(y + row) * stride + x + column];
            *sample =
                (i32::from(*sample) + i32::from(residual[row * size + column])).clamp(0, 255) as u8;
        }
    }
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
    luma_len
        .checked_mul(3)
        .ok_or("HEVC RGB picture size overflow")?;
    if y.len() != luma_len || cb.len() != chroma_len || cr.len() != chroma_len {
        return Err("HEVC decoded planes do not match the picture dimensions".into());
    }
    crate::media_pipeline::color::yuv420p_to_rgb24(y, cb, cr, width, height)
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
    let mut reference_planes: Vec<DecodedReference> = Vec::new();
    let (left, top, width, height) = sequence.display;
    for (frame_index, access_unit) in access_units.iter().enumerate() {
        let mut vcl = access_unit
            .iter()
            .copied()
            .filter(|nal| parse_nal_header(nal).is_ok_and(|header| header.unit_type <= 31));
        let nal = vcl
            .next()
            .ok_or_else(|| "HEVC access unit carries no coded picture".to_string())?;
        if vcl.next().is_some() {
            return Err("HEVC picture decoder supports one coded slice per picture".into());
        }
        let unit_type = parse_nal_header(nal)?.unit_type;
        let mut rgb = (|| -> R<Vec<u8>> { Ok(if sequence.pcm_enabled {
            decode_pcm_idr(nal, &sequence, &picture)?
        } else if sequence.max_cb_log2 > 4 {
            let (poc, planes, motion) = if matches!(unit_type, 19 | 20) {
                reference_planes.clear();
                (0, decode_tree_idr_planes(nal, &sequence, &picture)?, None)
            } else {
                let header = parse_inter_header(nal, &sequence, &picture)?;
                let (planes, motion) = decode_inter_planes(nal, &sequence, &picture,
                    &header, &reference_planes)?;
                (header.poc, planes, Some(motion))
            };
            let rgb = yuv420p_to_rgb24(&planes.y, &planes.cb, &planes.cr,
                sequence.width, sequence.height)?;
            reference_planes.push(DecodedReference { poc, planes, motion });
            rgb
        } else {
            decode_intra_idr(nal, &sequence, &picture)?
        }) })().map_err(|error| format!("HEVC frame {frame_index}: {error}"))?;
        if width != sequence.width || height != sequence.height {
            for row in 0..height {
                let start = ((row + top) * sequence.width + left) * 3;
                rgb.copy_within(start..start + width * 3, row * width * 3);
            }
            rgb.truncate(width * height * 3);
        }
        frames.push(rgb);
    }
    if frames.is_empty() {
        return Err("HEVC stream contains no decodable pictures".into());
    }
    Ok((width, height, frames))
}

/// Decode hvcC-framed samples containing one supported HEVC picture each.
///
/// The returned picture bytes are packed RGB24 in sample order. The decoder
/// reports unsupported coding tools as errors; it never substitutes a blank
/// image or reuses a previous picture.
pub fn decode_hvcc_samples(
    configuration: &[u8],
    samples: &[Vec<u8>],
) -> R<(usize, usize, Vec<Vec<u8>>)> {
    let config = parse_hvcc(configuration)?;
    // Intra-only encoders can declare a range-extension profile while
    // emitting ordinary eight-bit 4:2:0 syntax. The parameter-set and slice
    // readers below check the actual coding tools before reconstruction.
    if !matches!(config.profile_tier_level.profile_idc, 1 | 3 | 4)
        || config.temporal_layers > 1
        || config.chroma_format != 1
        || config.bit_depth_luma != 8
        || config.bit_depth_chroma != 8
    {
        return Err("Unsupported HEVC profile, temporal layers or sample format".into());
    }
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
    if samples.is_empty() {
        return Err("HEVC input contains no samples".into());
    }
    let access_units = samples
        .iter()
        .map(|sample| parse_length_prefixed(sample, usize::from(config.nal_length_size)))
        .collect::<R<Vec<_>>>()?;
    decode_nals(&parameter_sets, &access_units)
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
    Ok((width, height, frame_rate, pictures))
}

/// Decode supported Annex B HEVC Main pictures and return VUI timing.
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
