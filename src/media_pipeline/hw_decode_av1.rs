//! Hardware AV1 (AOMedia Video 1) 8-bit and 10-bit video decoder.
//!
//! Parses AV1 Open Bitstream Units (`OBU_SEQUENCE_HEADER`, `OBU_FRAME_HEADER`,
//! `OBU_FRAME`, `OBU_TILE_GROUP`), maintains the 8-slot AV1 reference frame
//! pool and `show_existing_frame` output cache, packs exact 912-byte
//! `DXVA_PicParams_AV1` and 16-byte `DXVA_Tile_AV1` structures, reserves live
//! OS video-memory budgets via R16, and drives the operating system's hardware
//! video decoder.

use disc_os_ffi::video_decode::{
    self, BitDepth, BufferKind, CropRect, DecodeRequest, DecoderBuffer, PixelFormat, PlanarFrame,
    Planes, SurfaceFootprint, VideoCodec,
};

use crate::hevc_av1::{parse_av1c, split_obu};
use crate::media_pipeline::av1_cpu::{
    upscale_plane_superres, Av1FrameGeometry, Av1SoftwareEncoder,
};
use crate::media_pipeline::h264::DecodedYuvFrame;

use super::{
    active_accelerator_policy, plan_for_policy, reserve_surface_budget, select_adapter_for_policy,
    to_yuv_frame, update_surface_budget, BudgetReservation, DecoderChoice, Writer,
};

pub(crate) const OBU_SEQUENCE_HEADER: u8 = 1;
pub(crate) const OBU_FRAME_HEADER: u8 = 3;
pub(crate) const OBU_TILE_GROUP: u8 = 4;
pub(crate) const OBU_FRAME: u8 = 6;
pub(crate) const OBU_REDUNDANT_FRAME_HEADER: u8 = 7;

pub(crate) const FRAME_TYPE_KEY: u8 = 0;
pub(crate) const FRAME_TYPE_INTER: u8 = 1;
pub(crate) const FRAME_TYPE_INTRA_ONLY: u8 = 2;
pub(crate) const FRAME_TYPE_SWITCH: u8 = 3;

const PRIMARY_REF_NONE: u8 = 7;
const SUPERRES_NUM: u8 = 8;
const SUPERRES_DENOM_MIN: u8 = 9;
const MAX_TILE_COLS: usize = 64;
const MAX_TILE_ROWS: usize = 64;

const SEG_LVL_MAX: usize = 8;
const SEG_LVL_BITS: [u8; SEG_LVL_MAX] = [8, 6, 6, 6, 6, 3, 0, 0];
const SEG_LVL_SIGNED: [bool; SEG_LVL_MAX] = [true, true, true, true, true, false, false, false];

const GM_IDENTITY: u8 = 0;
const GM_TRANSLATION: u8 = 1;
const GM_ROTZOOM: u8 = 2;
const GM_AFFINE: u8 = 3;

const WARPEDMODEL_PREC_BITS: i32 = 16;
const GM_TRANS_PREC_BITS: i32 = 6;
const GM_ABS_TRANS_BITS: u32 = 12;
const GM_ABS_TRANS_ONLY_BITS: u32 = 9;
const GM_ALPHA_PREC_BITS: i32 = 15;
const GM_ABS_ALPHA_BITS: u32 = 12;

struct BitCursor<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn byte_align(&mut self) {
        let rem = self.bit_pos & 7;
        if rem != 0 {
            self.bit_pos = (self.bit_pos + (8 - rem)).min(self.data.len() * 8);
        }
    }

    fn byte_pos(&self) -> usize {
        self.bit_pos / 8
    }

    fn f(&mut self, n: usize) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        if n > 32 {
            return Err(format!("AV1 bit read {n} exceeds 32 bits"));
        }
        if self.bit_pos + n > self.data.len() * 8 {
            return Err("AV1 bitstream ended inside header field".into());
        }
        let mut v = 0u32;
        for _ in 0..n {
            let b = self.data[self.bit_pos >> 3];
            let bit = (b >> (7 - (self.bit_pos & 7))) & 1;
            v = (v << 1) | u32::from(bit);
            self.bit_pos += 1;
        }
        Ok(v)
    }

    fn bit(&mut self) -> Result<bool, String> {
        Ok(self.f(1)? != 0)
    }

    fn uvlc(&mut self) -> Result<u32, String> {
        let mut leading_zeros = 0usize;
        while !self.bit()? {
            leading_zeros += 1;
            if leading_zeros >= 32 {
                return Ok(u32::MAX);
            }
        }
        if leading_zeros == 0 {
            return Ok(0);
        }
        let val = self.f(leading_zeros)?;
        Ok(((1u32 << leading_zeros) - 1).wrapping_add(val))
    }

    fn ns(&mut self, n: u32) -> Result<u32, String> {
        if n <= 1 {
            return Ok(0);
        }
        let w = (32 - n.leading_zeros()) as usize;
        let m = (1u32 << w) - n;
        let v = self.f(w - 1)?;
        if v < m {
            Ok(v)
        } else {
            let extra = self.f(1)?;
            Ok((v << 1) - m + extra)
        }
    }

    fn su(&mut self, n: usize) -> Result<i32, String> {
        let mut value = self.f(n)? as i32;
        let sign_mask = 1i32 << (n - 1);
        if (value & sign_mask) != 0 {
            value -= 2 * sign_mask;
        }
        Ok(value)
    }

    fn decode_subexp(&mut self, num_syms: i32) -> Result<i32, String> {
        let mut i = 0i32;
        let mut mk = 0i32;
        let k = 3i32;
        loop {
            let b2 = if i != 0 { k + i - 1 } else { k };
            let a = 1i32 << b2;
            if num_syms <= mk + 3 * a {
                let subexp_final = self.ns((num_syms - mk) as u32)? as i32;
                return Ok(subexp_final + mk);
            }
            if self.bit()? {
                i += 1;
                mk += a;
            } else {
                let subexp_bits = self.f(b2 as usize)? as i32;
                return Ok(subexp_bits + mk);
            }
        }
    }

    fn decode_unsigned_subexp_with_ref(&mut self, mx: i32, r: i32) -> Result<i32, String> {
        let v = self.decode_subexp(mx)?;
        let inv_recenter = |r: i32, v: i32| -> i32 {
            if v > 2 * r {
                v
            } else if (v & 1) != 0 {
                r - ((v + 1) >> 1)
            } else {
                r + (v >> 1)
            }
        };
        if (r << 1) <= mx {
            Ok(inv_recenter(r, v))
        } else {
            Ok(mx - 1 - inv_recenter(mx - 1 - r, v))
        }
    }

    fn decode_signed_subexp_with_ref(
        &mut self,
        low: i32,
        high: i32,
        r: i32,
    ) -> Result<i32, String> {
        let x = self.decode_unsigned_subexp_with_ref(high - low, r - low)?;
        Ok(x + low)
    }
}

pub(crate) fn tile_log2(blk_size: usize, target: usize) -> usize {
    let mut k = 0usize;
    while (blk_size << k) < target {
        k += 1;
    }
    k
}

fn read_delta_q(r: &mut BitCursor<'_>) -> Result<i8, String> {
    if r.bit()? {
        Ok(r.su(7)? as i8)
    } else {
        Ok(0)
    }
}

/// Complete parsed AV1 Sequence Header parameters needed for DXVA AV1 decoding.
#[derive(Clone, Debug)]
pub(crate) struct Av1SeqHeader {
    pub seq_profile: u8,
    pub reduced_still_picture_header: bool,
    pub decoder_model_info_present: bool,
    pub buffer_removal_time_length: usize,
    pub frame_width_bits: usize,
    pub frame_height_bits: usize,
    pub max_frame_width: u32,
    pub max_frame_height: u32,
    pub frame_id_numbers_present: bool,
    pub delta_frame_id_length: usize,
    pub additional_frame_id_length: usize,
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
    pub order_hint_bits: u8,
    pub enable_superres: bool,
    pub enable_cdef: bool,
    pub enable_restoration: bool,
    pub bit_depth: u8,
    pub mono_chrome: bool,
    pub subsampling_x: bool,
    pub subsampling_y: bool,
    pub separate_uv_delta_q: bool,
    pub matrix_coefficients: u8,
    pub film_grain_params_present: bool,
    pub decoder_model_present_for_op0: bool,
}

pub(crate) fn parse_av1_seq_header_payload(payload: &[u8]) -> Result<Av1SeqHeader, String> {
    let mut r = BitCursor::new(payload);
    let seq_profile = r.f(3)? as u8;
    let _still_picture = r.bit()?;
    let reduced_still_picture_header = r.bit()?;

    let mut decoder_model_info_present = false;
    let mut buffer_removal_time_length = 0usize;
    let mut decoder_model_present_for_op0 = false;

    if reduced_still_picture_header {
        let _seq_level_idx = r.f(5)?;
    } else {
        let timing_info_present = r.bit()?;
        let mut buffer_delay_length = 0usize;
        if timing_info_present {
            let _num_units_in_display_tick = r.f(32)?;
            let _time_scale = r.f(32)?;
            if r.bit()? {
                let _ = r.uvlc()?;
            }
            decoder_model_info_present = r.bit()?;
            if decoder_model_info_present {
                buffer_delay_length = r.f(5)? as usize + 1;
                let _num_units_in_decoding_tick = r.f(32)?;
                buffer_removal_time_length = r.f(5)? as usize + 1;
                let _frame_presentation_time_length = r.f(5)? as usize + 1;
            }
        }
        let initial_display_delay_present = r.bit()?;
        let op_cnt_minus1 = r.f(5)?;
        for i in 0..=op_cnt_minus1 {
            let _idc = r.f(12)?;
            let level = r.f(5)?;
            if level > 7 {
                let _tier = r.bit()?;
            }
            if decoder_model_info_present {
                let present = r.bit()?;
                if i == 0 {
                    decoder_model_present_for_op0 = present;
                }
                if present {
                    let _ = r.f(buffer_delay_length)?;
                    let _ = r.f(buffer_delay_length)?;
                    let _ = r.bit()?;
                }
            }
            if initial_display_delay_present && r.bit()? {
                let _ = r.f(4)?;
            }
        }
    }

    let frame_width_bits = r.f(4)? as usize + 1;
    let frame_height_bits = r.f(4)? as usize + 1;
    let max_frame_width = r.f(frame_width_bits)? + 1;
    let max_frame_height = r.f(frame_height_bits)? + 1;

    let frame_id_numbers_present = if reduced_still_picture_header {
        false
    } else {
        r.bit()?
    };
    let (delta_frame_id_length, additional_frame_id_length) = if frame_id_numbers_present {
        (r.f(4)? as usize + 2, r.f(3)? as usize + 1)
    } else {
        (0, 0)
    };

    let use_128x128_superblock = r.bit()?;
    let enable_filter_intra = r.bit()?;
    let enable_intra_edge_filter = r.bit()?;

    let (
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
    ) = if reduced_still_picture_header {
        (false, false, false, false, false, false, false, 2, 2, 0)
    } else {
        let interintra = r.bit()?;
        let masked = r.bit()?;
        let warped = r.bit()?;
        let dual = r.bit()?;
        let order_hint = r.bit()?;
        let (jnt, ref_mvs) = if order_hint {
            (r.bit()?, r.bit()?)
        } else {
            (false, false)
        };
        let choose_sct = r.bit()?;
        let force_sct = if choose_sct { 2u8 } else { r.f(1)? as u8 };
        let force_int_mv = if force_sct > 0 {
            if r.bit()? {
                2u8
            } else {
                r.f(1)? as u8
            }
        } else {
            2u8
        };
        let oh_bits = if order_hint { (r.f(3)? as u8) + 1 } else { 0 };
        (
            interintra,
            masked,
            warped,
            dual,
            order_hint,
            jnt,
            ref_mvs,
            force_sct,
            force_int_mv,
            oh_bits,
        )
    };

    let enable_superres = r.bit()?;
    let enable_cdef = r.bit()?;
    let enable_restoration = r.bit()?;

    // color_config()
    let high_bitdepth = r.bit()?;
    let bit_depth = if seq_profile == 2 && high_bitdepth {
        if r.bit()? {
            12
        } else {
            10
        }
    } else if high_bitdepth {
        10
    } else {
        8
    };
    let mono_chrome = if seq_profile == 1 { false } else { r.bit()? };
    let (primaries, transfer, matrix_coefficients) = if r.bit()? {
        (r.f(8)? as u8, r.f(8)? as u8, r.f(8)? as u8)
    } else {
        (2, 2, 2)
    };
    let (subsampling_x, subsampling_y, separate_uv_delta_q) = if mono_chrome {
        let _color_range = r.bit()?;
        (true, true, false)
    } else if primaries == 1 && transfer == 13 && matrix_coefficients == 0 {
        let sep = r.bit()?;
        (false, false, sep)
    } else {
        let _color_range = r.bit()?;
        let (sx, sy) = if seq_profile == 0 {
            (true, true)
        } else if seq_profile == 1 {
            (false, false)
        } else if bit_depth == 12 {
            let sx = r.bit()?;
            let sy = if sx { r.bit()? } else { false };
            (sx, sy)
        } else {
            (true, false)
        };
        if sx && sy {
            let _chroma_sample_pos = r.f(2)?;
        }
        let sep = r.bit()?;
        (sx, sy, sep)
    };

    let film_grain_params_present = r.bit()?;

    Ok(Av1SeqHeader {
        seq_profile,
        reduced_still_picture_header,
        decoder_model_info_present,
        buffer_removal_time_length,
        frame_width_bits,
        frame_height_bits,
        max_frame_width,
        max_frame_height,
        frame_id_numbers_present,
        delta_frame_id_length,
        additional_frame_id_length,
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
        subsampling_x,
        subsampling_y,
        separate_uv_delta_q,
        matrix_coefficients,
        film_grain_params_present,
        decoder_model_present_for_op0,
    })
}

#[derive(Clone, Debug)]
struct Av1FilmGrain {
    apply_grain: bool,
    grain_seed: u16,
    num_y_points: u8,
    scaling_points_y: [[u8; 2]; 14],
    chroma_scaling_from_luma: bool,
    num_cb_points: u8,
    scaling_points_cb: [[u8; 2]; 10],
    num_cr_points: u8,
    scaling_points_cr: [[u8; 2]; 10],
    scaling_shift_minus8: u8,
    ar_coeff_lag: u8,
    ar_coeffs_y: [u8; 24],
    ar_coeffs_cb: [u8; 25],
    ar_coeffs_cr: [u8; 25],
    ar_coeff_shift_minus6: u8,
    grain_scale_shift: u8,
    cb_mult: u8,
    cb_luma_mult: u8,
    cb_offset: i16,
    cr_mult: u8,
    cr_luma_mult: u8,
    cr_offset: i16,
    overlap_flag: bool,
    clip_to_restricted_range: bool,
}

impl Default for Av1FilmGrain {
    fn default() -> Self {
        Self {
            apply_grain: false,
            grain_seed: 0,
            num_y_points: 0,
            scaling_points_y: [[0; 2]; 14],
            chroma_scaling_from_luma: false,
            num_cb_points: 0,
            scaling_points_cb: [[0; 2]; 10],
            num_cr_points: 0,
            scaling_points_cr: [[0; 2]; 10],
            scaling_shift_minus8: 0,
            ar_coeff_lag: 0,
            ar_coeffs_y: [128; 24],
            ar_coeffs_cb: [128; 25],
            ar_coeffs_cr: [128; 25],
            ar_coeff_shift_minus6: 0,
            grain_scale_shift: 0,
            cb_mult: 0,
            cb_luma_mult: 0,
            cb_offset: 0,
            cr_mult: 0,
            cr_luma_mult: 0,
            cr_offset: 0,
            overlap_flag: false,
            clip_to_restricted_range: false,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Av1RefSlot {
    pub surface: u8,
    /// Pre-superres coded frame width (`FrameWidth`), kept distinct from
    /// `upscaled_width` (`UpscaledWidth`) and `render_width` (`RenderWidth`).
    #[allow(dead_code)]
    pub coded_width: u32,
    pub upscaled_width: u32,
    pub height: u32,
    pub render_width: u32,
    pub render_height: u32,
    pub order_hint: u8,
    pub loop_filter_ref_deltas: [i8; 8],
    pub loop_filter_mode_deltas: [i8; 2],
    pub feature_enabled: [[bool; SEG_LVL_MAX]; 8],
    pub feature_data: [[i16; SEG_LVL_MAX]; 8],
    film_grain: Av1FilmGrain,
    pub cached_frame: Option<PlanarFrame>,
}

impl Av1RefSlot {
    pub(crate) fn from_frame_header(
        surface: u8,
        fh: &Av1FrameHeader,
        cached_frame: Option<PlanarFrame>,
    ) -> Self {
        Self {
            surface,
            coded_width: fh.frame_width,
            upscaled_width: fh.upscaled_width,
            height: fh.frame_height,
            render_width: fh.render_width,
            render_height: fh.render_height,
            order_hint: fh.order_hint,
            loop_filter_ref_deltas: fh.loop_filter_ref_deltas,
            loop_filter_mode_deltas: fh.loop_filter_mode_deltas,
            feature_enabled: fh.seg_feature_enabled,
            feature_data: fh.seg_feature_data,
            film_grain: fh.film_grain.clone(),
            cached_frame,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Av1FrameHeader {
    pub show_existing_frame: bool,
    pub frame_to_show_map_idx: usize,
    pub frame_type: u8,
    pub show_frame: bool,
    pub showable_frame: bool,
    pub disable_cdf_update: bool,
    pub allow_screen_content_tools: bool,
    pub force_integer_mv: bool,
    pub frame_width: u32,
    pub frame_height: u32,
    pub upscaled_width: u32,
    pub render_width: u32,
    pub render_height: u32,
    pub use_superres: bool,
    pub superres_denom: u8,
    pub allow_intrabc: bool,
    pub refresh_frame_flags: u8,
    pub ref_frame_idx: [u8; 7],
    pub primary_ref_frame: u8,
    pub order_hint: u8,
    pub allow_high_precision_mv: bool,
    pub interpolation_filter: u8,
    pub is_motion_mode_switchable: bool,
    pub use_ref_frame_mvs: bool,
    pub disable_frame_end_update_cdf: bool,
    pub tile_cols: u8,
    pub tile_rows: u8,
    pub context_update_tile_id: u16,
    pub tile_widths_sb: [u16; MAX_TILE_COLS],
    pub tile_heights_sb: [u16; MAX_TILE_ROWS],
    pub tile_size_bytes: usize,
    pub base_q_idx: u8,
    pub delta_q_y_dc: i8,
    pub delta_q_u_dc: i8,
    pub delta_q_u_ac: i8,
    pub delta_q_v_dc: i8,
    pub delta_q_v_ac: i8,
    pub using_qmatrix: bool,
    pub qm_y: u8,
    pub qm_u: u8,
    pub qm_v: u8,
    pub seg_enabled: bool,
    pub seg_update_map: bool,
    pub seg_temporal_update: bool,
    pub seg_update_data: bool,
    pub seg_feature_enabled: [[bool; SEG_LVL_MAX]; 8],
    pub seg_feature_data: [[i16; SEG_LVL_MAX]; 8],
    pub delta_q_present: bool,
    pub delta_q_res: u8,
    pub delta_lf_present: bool,
    pub delta_lf_res: u8,
    pub delta_lf_multi: bool,
    pub loop_filter_level: [u8; 4],
    pub loop_filter_sharpness: u8,
    pub loop_filter_delta_enabled: bool,
    pub loop_filter_delta_update: bool,
    pub loop_filter_ref_deltas: [i8; 8],
    pub loop_filter_mode_deltas: [i8; 2],
    pub cdef_damping_minus_3: u8,
    pub cdef_bits: u8,
    pub cdef_y_pri_strength: [u8; 8],
    pub cdef_y_sec_strength: [u8; 8],
    pub cdef_uv_pri_strength: [u8; 8],
    pub cdef_uv_sec_strength: [u8; 8],
    pub lr_type: [u8; 3],
    pub lr_unit_shift: u8,
    pub lr_uv_shift: u8,
    pub tx_mode: u8,
    pub reference_select: bool,
    pub skip_mode_present: bool,
    pub allow_warped_motion: bool,
    pub reduced_tx_set: bool,
    pub gm_type: [u8; 7],
    pub gm_invalid: [bool; 7],
    pub gm_params: [[i32; 6]; 7],
    film_grain: Av1FilmGrain,
    pub header_bytes_consumed: usize,
}

impl Default for Av1FrameHeader {
    fn default() -> Self {
        Self {
            show_existing_frame: false,
            frame_to_show_map_idx: 0,
            frame_type: FRAME_TYPE_KEY,
            show_frame: true,
            showable_frame: true,
            disable_cdf_update: false,
            allow_screen_content_tools: false,
            force_integer_mv: false,
            frame_width: 0,
            frame_height: 0,
            upscaled_width: 0,
            render_width: 0,
            render_height: 0,
            use_superres: false,
            superres_denom: SUPERRES_NUM,
            allow_intrabc: false,
            refresh_frame_flags: 0xFF,
            ref_frame_idx: [0; 7],
            primary_ref_frame: PRIMARY_REF_NONE,
            order_hint: 0,
            allow_high_precision_mv: false,
            interpolation_filter: 0,
            is_motion_mode_switchable: false,
            use_ref_frame_mvs: false,
            disable_frame_end_update_cdf: false,
            tile_cols: 1,
            tile_rows: 1,
            context_update_tile_id: 0,
            tile_widths_sb: [0; MAX_TILE_COLS],
            tile_heights_sb: [0; MAX_TILE_ROWS],
            tile_size_bytes: 1,
            base_q_idx: 0,
            delta_q_y_dc: 0,
            delta_q_u_dc: 0,
            delta_q_u_ac: 0,
            delta_q_v_dc: 0,
            delta_q_v_ac: 0,
            using_qmatrix: false,
            qm_y: 0xFF,
            qm_u: 0xFF,
            qm_v: 0xFF,
            seg_enabled: false,
            seg_update_map: false,
            seg_temporal_update: false,
            seg_update_data: false,
            seg_feature_enabled: [[false; SEG_LVL_MAX]; 8],
            seg_feature_data: [[0; SEG_LVL_MAX]; 8],
            delta_q_present: false,
            delta_q_res: 0,
            delta_lf_present: false,
            delta_lf_res: 0,
            delta_lf_multi: false,
            loop_filter_level: [0; 4],
            loop_filter_sharpness: 0,
            loop_filter_delta_enabled: true,
            loop_filter_delta_update: false,
            loop_filter_ref_deltas: [1, 0, 0, 0, -1, 0, -1, -1],
            loop_filter_mode_deltas: [0, 0],
            cdef_damping_minus_3: 0,
            cdef_bits: 0,
            cdef_y_pri_strength: [0; 8],
            cdef_y_sec_strength: [0; 8],
            cdef_uv_pri_strength: [0; 8],
            cdef_uv_sec_strength: [0; 8],
            lr_type: [0; 3],
            lr_unit_shift: 0,
            lr_uv_shift: 0,
            tx_mode: 0,
            reference_select: false,
            skip_mode_present: false,
            allow_warped_motion: false,
            reduced_tx_set: false,
            gm_type: [GM_IDENTITY; 7],
            gm_invalid: [false; 7],
            gm_params: [[0, 0, 1 << 16, 0, 0, 1 << 16]; 7],
            film_grain: Av1FilmGrain::default(),
            header_bytes_consumed: 0,
        }
    }
}

pub(crate) fn parse_av1_uncompressed_header(
    payload: &[u8],
    seq: &Av1SeqHeader,
    refs: &[Option<Av1RefSlot>; 8],
) -> Result<Av1FrameHeader, String> {
    let mut r = BitCursor::new(payload);
    let mut fh = Av1FrameHeader::default();
    let id_len = seq.additional_frame_id_length + seq.delta_frame_id_length;
    let all_frames = 0xFFu8;

    let mut error_resilient_mode = false;
    let frame_size_override;

    if seq.reduced_still_picture_header {
        fh.frame_type = FRAME_TYPE_KEY;
        fh.show_frame = true;
        fh.showable_frame = false;
        fh.refresh_frame_flags = all_frames;
        fh.allow_screen_content_tools = false;
    } else {
        fh.show_existing_frame = r.bit()?;
        if fh.show_existing_frame {
            fh.frame_to_show_map_idx = r.f(3)? as usize;
            if seq.decoder_model_info_present && !seq.reduced_still_picture_header {
                if seq.decoder_model_present_for_op0 {
                    let _ = r.f(seq.buffer_removal_time_length)?;
                }
            }
            if seq.frame_id_numbers_present {
                let _ = r.f(id_len)?;
            }
            r.byte_align();
            fh.header_bytes_consumed = r.byte_pos();
            return Ok(fh);
        }
        fh.frame_type = r.f(2)? as u8;
        fh.show_frame = r.bit()?;
        if fh.show_frame && seq.decoder_model_info_present && seq.decoder_model_present_for_op0 {
            let _ = r.f(seq.buffer_removal_time_length)?;
        }
        fh.showable_frame = if fh.show_frame {
            fh.frame_type != FRAME_TYPE_KEY
        } else {
            r.bit()?
        };
        error_resilient_mode = if fh.frame_type == FRAME_TYPE_SWITCH
            || (fh.frame_type == FRAME_TYPE_KEY && fh.show_frame)
        {
            true
        } else {
            r.bit()?
        };
    }

    let frame_is_intra = fh.frame_type == FRAME_TYPE_KEY || fh.frame_type == FRAME_TYPE_INTRA_ONLY;
    if fh.frame_type == FRAME_TYPE_KEY && fh.show_frame {
        fh.refresh_frame_flags = all_frames;
    }

    fh.disable_cdf_update = r.bit()?;
    fh.allow_screen_content_tools = if seq.seq_force_screen_content_tools == 2 {
        r.bit()?
    } else {
        seq.seq_force_screen_content_tools != 0
    };
    fh.force_integer_mv = if fh.allow_screen_content_tools {
        if seq.seq_force_integer_mv == 2 {
            r.bit()?
        } else {
            seq.seq_force_integer_mv != 0
        }
    } else {
        false
    };
    if frame_is_intra {
        fh.force_integer_mv = true;
    }
    if seq.frame_id_numbers_present {
        let _current_frame_id = r.f(id_len)?;
    }
    frame_size_override = if fh.frame_type == FRAME_TYPE_SWITCH {
        true
    } else if seq.reduced_still_picture_header {
        false
    } else {
        r.bit()?
    };
    fh.order_hint = if seq.enable_order_hint {
        r.f(usize::from(seq.order_hint_bits))? as u8
    } else {
        0
    };
    fh.primary_ref_frame = if frame_is_intra || error_resilient_mode {
        PRIMARY_REF_NONE
    } else {
        r.f(3)? as u8
    };
    if seq.decoder_model_info_present {
        if r.bit()? && seq.decoder_model_present_for_op0 {
            let _ = r.f(seq.buffer_removal_time_length)?;
        }
    }
    let mut allow_high_precision_mv = false;
    let mut use_ref_frame_mvs = false;
    let mut allow_intrabc = false;

    if fh.frame_type == FRAME_TYPE_SWITCH || (fh.frame_type == FRAME_TYPE_KEY && fh.show_frame) {
        fh.refresh_frame_flags = all_frames;
    } else {
        fh.refresh_frame_flags = r.f(8)? as u8;
    }
    if (!frame_is_intra || fh.refresh_frame_flags != all_frames)
        && error_resilient_mode
        && seq.enable_order_hint
    {
        for _ in 0..8 {
            let _ = r.f(usize::from(seq.order_hint_bits))?;
        }
    }

    if frame_is_intra {
        parse_frame_size(&mut r, seq, frame_size_override, &mut fh)?;
        parse_render_size(&mut r, &mut fh)?;
        if fh.allow_screen_content_tools && fh.upscaled_width == fh.frame_width {
            allow_intrabc = r.bit()?;
        }
    } else {
        let frame_refs_short_signaling = if !seq.enable_order_hint {
            false
        } else {
            r.bit()?
        };
        if frame_refs_short_signaling {
            let last_idx = r.f(3)? as u8;
            let gold_idx = r.f(3)? as u8;
            fh.ref_frame_idx = [
                last_idx, last_idx, last_idx, gold_idx, last_idx, last_idx, last_idx,
            ];
        } else {
            for slot in &mut fh.ref_frame_idx {
                *slot = r.f(3)? as u8;
                if seq.frame_id_numbers_present {
                    let _ = r.f(seq.delta_frame_id_length)?;
                }
            }
        }
        if frame_size_override && !error_resilient_mode {
            let mut found_ref = false;
            for &idx in &fh.ref_frame_idx {
                if r.bit()? {
                    if let Some(ref_slot) = refs[usize::from(idx & 7)].as_ref() {
                        fh.upscaled_width = ref_slot.upscaled_width;
                        fh.frame_height = ref_slot.height;
                        fh.render_width = ref_slot.render_width;
                        fh.render_height = ref_slot.render_height;
                    } else {
                        fh.upscaled_width = seq.max_frame_width;
                        fh.frame_height = seq.max_frame_height;
                        fh.render_width = seq.max_frame_width;
                        fh.render_height = seq.max_frame_height;
                    }
                    parse_superres_params(&mut r, seq, &mut fh)?;
                    found_ref = true;
                    break;
                }
            }
            if !found_ref {
                parse_frame_size(&mut r, seq, true, &mut fh)?;
                parse_render_size(&mut r, &mut fh)?;
            }
        } else {
            parse_frame_size(&mut r, seq, frame_size_override, &mut fh)?;
            parse_render_size(&mut r, &mut fh)?;
        }
        if !fh.force_integer_mv {
            allow_high_precision_mv = r.bit()?;
        }
        // read_interpolation_filter()
        fh.interpolation_filter = if r.bit()? { 4 } else { r.f(2)? as u8 };
        fh.is_motion_mode_switchable = r.bit()?;
        if !error_resilient_mode && seq.enable_ref_frame_mvs {
            use_ref_frame_mvs = r.bit()?;
        }
    }

    fh.allow_high_precision_mv = allow_high_precision_mv;
    fh.use_ref_frame_mvs = use_ref_frame_mvs;
    fh.allow_intrabc = allow_intrabc;

    fh.disable_frame_end_update_cdf = if seq.reduced_still_picture_header || fh.disable_cdf_update {
        true
    } else {
        r.bit()?
    };

    // tile_info()
    parse_tile_info(&mut r, seq, &mut fh)?;

    // quantization_params()
    fh.base_q_idx = r.f(8)? as u8;
    fh.delta_q_y_dc = read_delta_q(&mut r)?;
    if !seq.mono_chrome {
        let diff_uv_delta = if seq.separate_uv_delta_q {
            r.bit()?
        } else {
            false
        };
        fh.delta_q_u_dc = read_delta_q(&mut r)?;
        fh.delta_q_u_ac = read_delta_q(&mut r)?;
        if diff_uv_delta {
            fh.delta_q_v_dc = read_delta_q(&mut r)?;
            fh.delta_q_v_ac = read_delta_q(&mut r)?;
        } else {
            fh.delta_q_v_dc = fh.delta_q_u_dc;
            fh.delta_q_v_ac = fh.delta_q_u_ac;
        }
    }
    fh.using_qmatrix = r.bit()?;
    if fh.using_qmatrix {
        fh.qm_y = r.f(4)? as u8;
        fh.qm_u = r.f(4)? as u8;
        fh.qm_v = if seq.separate_uv_delta_q {
            r.f(4)? as u8
        } else {
            fh.qm_u
        };
    }

    // segmentation_params()
    if fh.primary_ref_frame != PRIMARY_REF_NONE {
        let ref_slot_idx =
            usize::from(fh.ref_frame_idx[usize::from(fh.primary_ref_frame.min(6))] & 7);
        if let Some(prev) = refs[ref_slot_idx].as_ref() {
            fh.seg_feature_enabled = prev.feature_enabled;
            fh.seg_feature_data = prev.feature_data;
            fh.loop_filter_ref_deltas = prev.loop_filter_ref_deltas;
            fh.loop_filter_mode_deltas = prev.loop_filter_mode_deltas;
        }
    }
    fh.seg_enabled = r.bit()?;
    if fh.seg_enabled {
        if fh.primary_ref_frame == PRIMARY_REF_NONE {
            fh.seg_update_map = true;
            fh.seg_temporal_update = false;
            fh.seg_update_data = true;
        } else {
            fh.seg_update_map = r.bit()?;
            if fh.seg_update_map {
                fh.seg_temporal_update = r.bit()?;
            }
            fh.seg_update_data = r.bit()?;
        }
        if fh.seg_update_data {
            fh.seg_feature_enabled = [[false; SEG_LVL_MAX]; 8];
            fh.seg_feature_data = [[0; SEG_LVL_MAX]; 8];
            for seg in 0..8 {
                for feat in 0..SEG_LVL_MAX {
                    let enabled = r.bit()?;
                    fh.seg_feature_enabled[seg][feat] = enabled;
                    if enabled {
                        let bits = usize::from(SEG_LVL_BITS[feat]);
                        let val = if SEG_LVL_SIGNED[feat] {
                            r.su(bits + 1)? as i16
                        } else if bits > 0 {
                            r.f(bits)? as i16
                        } else {
                            0
                        };
                        fh.seg_feature_data[seg][feat] = val;
                    }
                }
            }
        }
    }

    // delta_q_params()
    if fh.base_q_idx > 0 {
        fh.delta_q_present = r.bit()?;
    }
    if fh.delta_q_present {
        fh.delta_q_res = r.f(2)? as u8;
    }

    // delta_lf_params()
    if fh.delta_q_present && !fh.allow_intrabc {
        fh.delta_lf_present = r.bit()?;
        if fh.delta_lf_present {
            fh.delta_lf_res = r.f(2)? as u8;
            fh.delta_lf_multi = r.bit()?;
        }
    }

    let coded_lossless = fh.base_q_idx == 0
        && fh.delta_q_y_dc == 0
        && fh.delta_q_u_dc == 0
        && fh.delta_q_u_ac == 0
        && fh.delta_q_v_dc == 0
        && fh.delta_q_v_ac == 0
        && !fh.seg_enabled;
    let all_lossless = coded_lossless && (fh.frame_width == fh.upscaled_width);

    // loop_filter_params()
    if coded_lossless || fh.allow_intrabc {
        fh.loop_filter_level = [0; 4];
        fh.loop_filter_ref_deltas = [1, 0, 0, 0, -1, 0, -1, -1];
        fh.loop_filter_mode_deltas = [0, 0];
    } else {
        fh.loop_filter_level[0] = r.f(6)? as u8;
        fh.loop_filter_level[1] = r.f(6)? as u8;
        if !seq.mono_chrome && (fh.loop_filter_level[0] > 0 || fh.loop_filter_level[1] > 0) {
            fh.loop_filter_level[2] = r.f(6)? as u8;
            fh.loop_filter_level[3] = r.f(6)? as u8;
        }
        fh.loop_filter_sharpness = r.f(3)? as u8;
        fh.loop_filter_delta_enabled = r.bit()?;
        if fh.loop_filter_delta_enabled {
            fh.loop_filter_delta_update = r.bit()?;
            if fh.loop_filter_delta_update {
                for d in &mut fh.loop_filter_ref_deltas {
                    if r.bit()? {
                        *d = r.su(7)? as i8;
                    }
                }
                for d in &mut fh.loop_filter_mode_deltas {
                    if r.bit()? {
                        *d = r.su(7)? as i8;
                    }
                }
            }
        }
    }

    // cdef_params()
    if !coded_lossless && !fh.allow_intrabc && seq.enable_cdef {
        fh.cdef_damping_minus_3 = r.f(2)? as u8;
        fh.cdef_bits = r.f(2)? as u8;
        let count = 1usize << fh.cdef_bits;
        for i in 0..count {
            fh.cdef_y_pri_strength[i] = r.f(4)? as u8;
            fh.cdef_y_sec_strength[i] = r.f(2)? as u8;
            if !seq.mono_chrome {
                fh.cdef_uv_pri_strength[i] = r.f(4)? as u8;
                fh.cdef_uv_sec_strength[i] = r.f(2)? as u8;
            }
        }
    }

    // lr_params()
    if !all_lossless && !fh.allow_intrabc && seq.enable_restoration {
        let remap = [0u8, 3, 1, 2]; // NONE, SWITCHABLE, WIENER, SGRPROJ
        let mut uses_lr = false;
        let mut uses_chroma_lr = false;
        let num_planes = if seq.mono_chrome { 1 } else { 3 };
        for p in 0..num_planes {
            let lr_type = remap[r.f(2)? as usize];
            fh.lr_type[p] = lr_type;
            if lr_type != 0 {
                uses_lr = true;
                if p > 0 {
                    uses_chroma_lr = true;
                }
            }
        }
        if uses_lr {
            if seq.use_128x128_superblock {
                fh.lr_unit_shift = (r.f(1)? as u8) + 1;
            } else {
                let s = r.f(1)? as u8;
                fh.lr_unit_shift = if s != 0 { s + (r.f(1)? as u8) } else { 0 };
            }
            if seq.subsampling_x && seq.subsampling_y && uses_chroma_lr {
                fh.lr_uv_shift = r.f(1)? as u8;
            }
        }
    }

    // read_tx_mode()
    fh.tx_mode = if coded_lossless {
        0 // ONLY_4X4
    } else if r.bit()? {
        2 // TX_MODE_SELECT
    } else {
        1 // TX_MODE_LARGEST
    };

    // frame_reference_mode()
    if !frame_is_intra {
        fh.reference_select = r.bit()?;
    }

    // skip_mode_params()
    if !frame_is_intra && fh.reference_select && seq.enable_order_hint {
        // Check whether two distinct reference order hints qualify for skip mode.
        let mut has_forward = false;
        let mut has_backward = false;
        for &idx in &fh.ref_frame_idx {
            if let Some(ref_slot) = refs[usize::from(idx & 7)].as_ref() {
                let diff = get_relative_dist(
                    i32::from(ref_slot.order_hint),
                    i32::from(fh.order_hint),
                    seq.order_hint_bits,
                );
                if diff < 0 {
                    has_backward = true;
                } else if diff > 0 {
                    has_forward = true;
                }
            }
        }
        if has_forward && has_backward {
            fh.skip_mode_present = r.bit()?;
        }
    }

    // allow_warped_motion
    if !frame_is_intra && !error_resilient_mode && seq.enable_warped_motion {
        fh.allow_warped_motion = r.bit()?;
    }
    fh.reduced_tx_set = r.bit()?;

    // global_motion_params()
    if !frame_is_intra {
        for i in 0..7 {
            let mut gm_type = GM_IDENTITY;
            let mut params = [
                0,
                0,
                1 << WARPEDMODEL_PREC_BITS,
                0,
                0,
                1 << WARPEDMODEL_PREC_BITS,
            ];
            if r.bit()? {
                if r.bit()? {
                    gm_type = GM_ROTZOOM;
                } else if r.bit()? {
                    gm_type = GM_TRANSLATION;
                } else {
                    gm_type = GM_AFFINE;
                }
            }
            if gm_type >= GM_ROTZOOM {
                params[2] =
                    read_global_param(&mut r, gm_type, 2, fh.allow_high_precision_mv, params[2])?;
                params[3] =
                    read_global_param(&mut r, gm_type, 3, fh.allow_high_precision_mv, params[3])?;
                if gm_type == GM_AFFINE {
                    params[4] = read_global_param(
                        &mut r,
                        gm_type,
                        4,
                        fh.allow_high_precision_mv,
                        params[4],
                    )?;
                    params[5] = read_global_param(
                        &mut r,
                        gm_type,
                        5,
                        fh.allow_high_precision_mv,
                        params[5],
                    )?;
                } else {
                    params[4] = -params[3];
                    params[5] = params[2];
                }
            }
            if gm_type >= GM_TRANSLATION {
                params[0] =
                    read_global_param(&mut r, gm_type, 0, fh.allow_high_precision_mv, params[0])?;
                params[1] =
                    read_global_param(&mut r, gm_type, 1, fh.allow_high_precision_mv, params[1])?;
            }
            fh.gm_type[i] = gm_type;
            fh.gm_params[i] = params;
            fh.gm_invalid[i] = false;
        }
    }

    // film_grain_params()
    if seq.film_grain_params_present && (fh.show_frame || fh.showable_frame) {
        fh.film_grain = parse_film_grain(&mut r, seq, fh.frame_type, refs)?;
    }

    r.byte_align();
    fh.header_bytes_consumed = r.byte_pos();
    Ok(fh)
}

fn get_relative_dist(a: i32, b: i32, order_hint_bits: u8) -> i32 {
    if order_hint_bits == 0 {
        return 0;
    }
    let m = 1i32 << (order_hint_bits - 1);
    let mut diff = a - b;
    diff = (diff & (m - 1)) - (diff & m);
    diff
}

fn read_global_param(
    r: &mut BitCursor<'_>,
    gm_type: u8,
    idx: usize,
    allow_hp_mv: bool,
    prev: i32,
) -> Result<i32, String> {
    let mut abs_bits = GM_ABS_ALPHA_BITS;
    let mut prec_bits = GM_ALPHA_PREC_BITS;
    if idx < 2 {
        if gm_type == GM_TRANSLATION {
            abs_bits = GM_ABS_TRANS_ONLY_BITS - u32::from(!allow_hp_mv);
            prec_bits = GM_TRANS_PREC_BITS - i32::from(!allow_hp_mv);
        } else {
            abs_bits = GM_ABS_TRANS_BITS;
            prec_bits = GM_TRANS_PREC_BITS;
        }
    }
    let prec_diff = WARPEDMODEL_PREC_BITS - prec_bits;
    let round = if (idx % 3) == 2 {
        1i32 << WARPEDMODEL_PREC_BITS
    } else {
        0
    };
    let sub = if (idx % 3) == 2 { 1i32 << prec_bits } else { 0 };
    let mx = 1i32 << abs_bits;
    let prev_r = (prev >> prec_diff) - sub;
    let decoded = r.decode_signed_subexp_with_ref(-mx, mx + 1, prev_r)?;
    Ok((decoded << prec_diff) + round)
}

fn parse_frame_size(
    r: &mut BitCursor<'_>,
    seq: &Av1SeqHeader,
    frame_size_override: bool,
    fh: &mut Av1FrameHeader,
) -> Result<(), String> {
    if frame_size_override {
        fh.upscaled_width = r.f(seq.frame_width_bits)? + 1;
        fh.frame_height = r.f(seq.frame_height_bits)? + 1;
    } else {
        fh.upscaled_width = seq.max_frame_width;
        fh.frame_height = seq.max_frame_height;
    }
    parse_superres_params(r, seq, fh)
}

fn parse_superres_params(
    r: &mut BitCursor<'_>,
    seq: &Av1SeqHeader,
    fh: &mut Av1FrameHeader,
) -> Result<(), String> {
    fh.use_superres = if seq.enable_superres { r.bit()? } else { false };
    if fh.use_superres {
        let coded_denom = r.f(3)? as u8;
        fh.superres_denom = coded_denom + SUPERRES_DENOM_MIN;
        fh.frame_width = (fh.upscaled_width * u32::from(SUPERRES_NUM)
            + u32::from(fh.superres_denom / 2))
            / u32::from(fh.superres_denom);
    } else {
        fh.superres_denom = SUPERRES_NUM;
        fh.frame_width = fh.upscaled_width;
    }
    Ok(())
}

fn parse_render_size(r: &mut BitCursor<'_>, fh: &mut Av1FrameHeader) -> Result<(), String> {
    if r.bit()? {
        fh.render_width = r.f(16)? + 1;
        fh.render_height = r.f(16)? + 1;
    } else {
        fh.render_width = fh.upscaled_width;
        fh.render_height = fh.frame_height;
    }
    Ok(())
}

fn parse_tile_info(
    r: &mut BitCursor<'_>,
    seq: &Av1SeqHeader,
    fh: &mut Av1FrameHeader,
) -> Result<(), String> {
    let mi_cols = 2 * ((fh.frame_width as usize + 7) >> 3);
    let mi_rows = 2 * ((fh.frame_height as usize + 7) >> 3);
    let sb_cols = if seq.use_128x128_superblock {
        (mi_cols + 31) >> 5
    } else {
        (mi_cols + 15) >> 4
    };
    let sb_rows = if seq.use_128x128_superblock {
        (mi_rows + 31) >> 5
    } else {
        (mi_rows + 15) >> 4
    };
    let sb_shift = if seq.use_128x128_superblock { 5 } else { 4 };
    let sb_size = sb_shift + 2;
    let max_tile_width_sb = 4096 >> sb_size;
    let max_tile_area_sb = (4096 * 2304) >> (2 * sb_size);
    let min_log2_tile_cols = tile_log2(max_tile_width_sb, sb_cols);
    let max_log2_tile_cols = tile_log2(1, sb_cols.min(MAX_TILE_COLS));
    let max_log2_tile_rows = tile_log2(1, sb_rows.min(MAX_TILE_ROWS));
    let min_log2_tiles = min_log2_tile_cols.max(tile_log2(max_tile_area_sb, sb_rows * sb_cols));

    let uniform = r.bit()?;
    let mut tile_cols_log2 = min_log2_tile_cols;
    let tile_rows_log2: usize;

    if uniform {
        while tile_cols_log2 < max_log2_tile_cols && r.bit()? {
            tile_cols_log2 += 1;
        }
        let tile_width_sb = (sb_cols + (1 << tile_cols_log2) - 1) >> tile_cols_log2;
        let mut i = 0usize;
        let mut start = 0usize;
        while start < sb_cols && i < MAX_TILE_COLS {
            let w = tile_width_sb.min(sb_cols - start);
            fh.tile_widths_sb[i] = w as u16;
            start += tile_width_sb;
            i += 1;
        }
        fh.tile_cols = i as u8;

        let min_log2_tile_rows = min_log2_tiles.saturating_sub(tile_cols_log2);
        let mut rows_log2 = min_log2_tile_rows;
        while rows_log2 < max_log2_tile_rows && r.bit()? {
            rows_log2 += 1;
        }
        tile_rows_log2 = rows_log2;
        let tile_height_sb = (sb_rows + (1 << tile_rows_log2) - 1) >> tile_rows_log2;
        let mut j = 0usize;
        let mut rstart = 0usize;
        while rstart < sb_rows && j < MAX_TILE_ROWS {
            let h = tile_height_sb.min(sb_rows - rstart);
            fh.tile_heights_sb[j] = h as u16;
            rstart += tile_height_sb;
            j += 1;
        }
        fh.tile_rows = j as u8;
    } else {
        let mut widest = 0usize;
        let mut start = 0usize;
        let mut i = 0usize;
        while start < sb_cols && i < MAX_TILE_COLS {
            let max_w = (sb_cols - start).min(max_tile_width_sb);
            let w = r.ns(max_w as u32)? as usize + 1;
            fh.tile_widths_sb[i] = w as u16;
            widest = widest.max(w);
            start += w;
            i += 1;
        }
        fh.tile_cols = i as u8;
        tile_cols_log2 = tile_log2(1, i);

        let max_tile_height_sb = if min_log2_tiles > 0 {
            (max_tile_area_sb >> (min_log2_tiles + 1)).max(1)
        } else {
            max_tile_area_sb
        }
        .max(1)
        .min((max_tile_area_sb / widest.max(1)).max(1));

        let mut rstart = 0usize;
        let mut j = 0usize;
        while rstart < sb_rows && j < MAX_TILE_ROWS {
            let max_h = (sb_rows - rstart).min(max_tile_height_sb);
            let h = r.ns(max_h as u32)? as usize + 1;
            fh.tile_heights_sb[j] = h as u16;
            rstart += h;
            j += 1;
        }
        fh.tile_rows = j as u8;
        tile_rows_log2 = tile_log2(1, j);
    }

    if tile_cols_log2 > 0 || tile_rows_log2 > 0 {
        fh.context_update_tile_id = r.f(tile_cols_log2 + tile_rows_log2)? as u16;
        fh.tile_size_bytes = r.f(2)? as usize + 1;
    } else {
        fh.context_update_tile_id = 0;
        fh.tile_size_bytes = 1;
    }
    Ok(())
}

fn parse_film_grain(
    r: &mut BitCursor<'_>,
    seq: &Av1SeqHeader,
    frame_type: u8,
    refs: &[Option<Av1RefSlot>; 8],
) -> Result<Av1FilmGrain, String> {
    let mut fg = Av1FilmGrain::default();
    fg.apply_grain = r.bit()?;
    if !fg.apply_grain {
        return Ok(fg);
    }
    fg.grain_seed = r.f(16)? as u16;
    let update_grain = if frame_type == FRAME_TYPE_INTER {
        r.bit()?
    } else {
        true
    };
    if !update_grain {
        let ref_idx = r.f(3)? as usize;
        if let Some(prev) = refs[ref_idx & 7].as_ref() {
            let seed = fg.grain_seed;
            fg = prev.film_grain.clone();
            fg.grain_seed = seed;
            fg.apply_grain = true;
        }
        return Ok(fg);
    }
    fg.num_y_points = (r.f(4)? as u8).min(14);
    for i in 0..usize::from(fg.num_y_points) {
        fg.scaling_points_y[i][0] = r.f(8)? as u8;
        fg.scaling_points_y[i][1] = r.f(8)? as u8;
    }
    fg.chroma_scaling_from_luma = if seq.mono_chrome { false } else { r.bit()? };
    if seq.mono_chrome
        || fg.chroma_scaling_from_luma
        || (seq.subsampling_x && seq.subsampling_y && fg.num_y_points == 0)
    {
        fg.num_cb_points = 0;
        fg.num_cr_points = 0;
    } else {
        fg.num_cb_points = (r.f(4)? as u8).min(10);
        for i in 0..usize::from(fg.num_cb_points) {
            fg.scaling_points_cb[i][0] = r.f(8)? as u8;
            fg.scaling_points_cb[i][1] = r.f(8)? as u8;
        }
        fg.num_cr_points = (r.f(4)? as u8).min(10);
        for i in 0..usize::from(fg.num_cr_points) {
            fg.scaling_points_cr[i][0] = r.f(8)? as u8;
            fg.scaling_points_cr[i][1] = r.f(8)? as u8;
        }
    }
    fg.scaling_shift_minus8 = r.f(2)? as u8;
    fg.ar_coeff_lag = r.f(2)? as u8;
    let num_pos_luma =
        (2 * usize::from(fg.ar_coeff_lag) * (usize::from(fg.ar_coeff_lag) + 1)).min(24);
    let num_pos_chroma = if fg.num_y_points > 0 {
        (num_pos_luma + 1).min(25)
    } else {
        num_pos_luma.min(25)
    };
    for i in 0..num_pos_luma {
        fg.ar_coeffs_y[i] = r.f(8)? as u8;
    }
    if fg.chroma_scaling_from_luma || fg.num_cb_points > 0 {
        for i in 0..num_pos_chroma {
            fg.ar_coeffs_cb[i] = r.f(8)? as u8;
        }
    }
    if fg.chroma_scaling_from_luma || fg.num_cr_points > 0 {
        for i in 0..num_pos_chroma {
            fg.ar_coeffs_cr[i] = r.f(8)? as u8;
        }
    }
    fg.ar_coeff_shift_minus6 = r.f(2)? as u8;
    fg.grain_scale_shift = r.f(2)? as u8;
    if fg.num_cb_points > 0 {
        fg.cb_mult = r.f(8)? as u8;
        fg.cb_luma_mult = r.f(8)? as u8;
        fg.cb_offset = r.f(9)? as i16;
    }
    if fg.num_cr_points > 0 {
        fg.cr_mult = r.f(8)? as u8;
        fg.cr_luma_mult = r.f(8)? as u8;
        fg.cr_offset = r.f(9)? as i16;
    }
    fg.overlap_flag = r.bit()?;
    fg.clip_to_restricted_range = r.bit()?;
    Ok(fg)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Av1TileEntry {
    pub data_offset: u32,
    pub data_size: u32,
    pub row: u16,
    pub column: u16,
}

pub(crate) fn parse_tile_group_payload(
    payload: &[u8],
    fh: &Av1FrameHeader,
    bitstream: &mut Vec<u8>,
    tiles: &mut Vec<Av1TileEntry>,
) -> Result<(), String> {
    let num_tiles = usize::from(fh.tile_cols) * usize::from(fh.tile_rows);
    if num_tiles == 0 {
        return Err("AV1 frame declares zero tiles".into());
    }
    let mut r = BitCursor::new(payload);
    let mut tg_start = 0usize;
    let mut tg_end = num_tiles - 1;
    if num_tiles > 1 {
        if r.bit()? {
            let tile_bits =
                tile_log2(1, usize::from(fh.tile_cols)) + tile_log2(1, usize::from(fh.tile_rows));
            tg_start = r.f(tile_bits)? as usize;
            tg_end = r.f(tile_bits)? as usize;
        }
        r.byte_align();
    }
    if tg_start > tg_end || tg_end >= num_tiles {
        return Err("AV1 tile group range exceeds frame tile grid".into());
    }

    let mut pos = r.byte_pos();
    for tile_num in tg_start..=tg_end {
        let tile_size = if tile_num == tg_end {
            payload.len().saturating_sub(pos)
        } else {
            if pos + fh.tile_size_bytes > payload.len() {
                return Err("AV1 tile group ended inside tile_size_minus_1".into());
            }
            let mut sz_m1 = 0usize;
            for b in 0..fh.tile_size_bytes {
                sz_m1 |= usize::from(payload[pos + b]) << (b * 8);
            }
            pos += fh.tile_size_bytes;
            sz_m1 + 1
        };
        if pos + tile_size > payload.len() {
            return Err("AV1 tile payload exceeds OBU bounds".into());
        }
        let offset = bitstream.len() as u32;
        bitstream.extend_from_slice(&payload[pos..pos + tile_size]);
        tiles.push(Av1TileEntry {
            data_offset: offset,
            data_size: tile_size as u32,
            row: (tile_num / usize::from(fh.tile_cols)) as u16,
            column: (tile_num % usize::from(fh.tile_cols)) as u16,
        });
        pos += tile_size;
    }
    Ok(())
}

/// Measured per-session hardware AV1 super-resolution execution mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HardwareSuperresMode {
    /// Not yet measured on the active hardware session.
    Unprobed,
    /// Active driver executes DXVA AV1 in-loop super-resolution natively.
    Native,
    /// Active driver decodes coded planes at `FrameWidth` without in-loop
    /// super-resolution scaling; apply AV1 §7.16 horizontal upscaling on the
    /// hardware-decoded coded plane and write back the upscaled reference.
    CodedDecodeThenUpscale,
}

/// Hardware decoder for AV1 8-bit and 10-bit 4:2:0 streams.
pub struct HardwareAv1 {
    decoder: Option<video_decode::Decoder>,
    budget: Option<BudgetReservation>,
    surfaces: u32,
    next_surface_hint: u32,
    seq: Option<Av1SeqHeader>,
    refs: [Option<Av1RefSlot>; 8],
    superres_mode: HardwareSuperresMode,
    reserved_prime_surface: Option<u8>,
    feedback_number: u32,
    width: usize,
    height: usize,
    bit_depth: BitDepth,
    frames_decoded: u64,
    bytes_read_back: u64,
    host_transfers: u64,
}

impl HardwareAv1 {
    /// Start a hardware decoder for an AV1 stream.
    pub fn new() -> Self {
        Self {
            decoder: None,
            budget: None,
            surfaces: 0,
            next_surface_hint: 0,
            seq: None,
            refs: Default::default(),
            superres_mode: HardwareSuperresMode::Unprobed,
            reserved_prime_surface: None,
            feedback_number: 0,
            width: 0,
            height: 0,
            bit_depth: BitDepth::Eight,
            frames_decoded: 0,
            bytes_read_back: 0,
            host_transfers: 0,
        }
    }

    /// Start a hardware decoder and ingest sequence header OBUs from an `av1C` record.
    pub fn from_av1c(av1c: &[u8]) -> Result<Self, String> {
        let cfg = parse_av1c(av1c)?;
        let mut dec = Self::new();
        let mut pos = 0usize;
        while pos < cfg.config_obus.len() {
            let obu = split_obu(&cfg.config_obus[pos..])?;
            if obu.header.unit_type == OBU_SEQUENCE_HEADER {
                dec.ingest_sequence_header(obu.payload)?;
            }
            pos += obu.length;
        }
        Ok(dec)
    }

    pub fn is_open(&self) -> bool {
        self.decoder.is_some()
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn bit_depth(&self) -> BitDepth {
        self.bit_depth
    }

    pub fn adapter(&self) -> &str {
        self.decoder.as_ref().map_or("", |dec| dec.adapter())
    }

    pub fn adapter_luid(&self) -> &str {
        self.decoder.as_ref().map_or("", |dec| dec.adapter_luid())
    }

    pub fn unified_memory(&self) -> bool {
        self.decoder
            .as_ref()
            .is_some_and(|dec| dec.unified_memory())
    }

    pub fn frames_decoded(&self) -> u64 {
        self.frames_decoded
    }

    pub fn bytes_read_back(&self) -> u64 {
        self.bytes_read_back
    }

    pub fn host_transfers(&self) -> u64 {
        self.host_transfers
    }

    pub fn surface_footprint(&self) -> SurfaceFootprint {
        self.decoder
            .as_ref()
            .map_or_else(SurfaceFootprint::default, |dec| dec.surface_footprint())
    }

    pub fn surface_pool_bytes(&self) -> u64 {
        self.budget.as_ref().map_or(0, |b| b.surface_pool_bytes)
    }

    fn ingest_sequence_header(&mut self, payload: &[u8]) -> Result<(), String> {
        let seq = parse_av1_seq_header_payload(payload)?;
        self.width = seq.max_frame_width as usize;
        self.height = seq.max_frame_height as usize;
        self.bit_depth = if seq.bit_depth >= 10 {
            BitDepth::Ten
        } else {
            BitDepth::Eight
        };
        self.seq = Some(seq);
        Ok(())
    }

    /// Decode one AV1 OBU temporal unit / MP4 sample into an 8-bit `DecodedYuvFrame`.
    pub fn decode_obu_sample(&mut self, sample: &[u8]) -> Result<Option<DecodedYuvFrame>, String> {
        let Some(frame) = self.decode_obu_sample_planar(sample)? else {
            return Ok(None);
        };
        to_yuv_frame(&frame).map(Some)
    }

    /// Decode one AV1 OBU temporal unit / MP4 sample into full-precision 8-bit or
    /// 10-bit planar samples (`PlanarFrame`).
    pub fn decode_obu_sample_planar(
        &mut self,
        sample: &[u8],
    ) -> Result<Option<PlanarFrame>, String> {
        if sample.is_empty() {
            return Err("AV1 sample is empty".into());
        }
        let mut pos = 0usize;
        let mut current_fh: Option<Av1FrameHeader> = None;
        let mut bitstream = Vec::new();
        let mut tiles = Vec::new();
        let mut shown_frame: Option<PlanarFrame> = None;

        while pos < sample.len() {
            let obu = split_obu(&sample[pos..])?;
            pos += obu.length;
            match obu.header.unit_type {
                OBU_SEQUENCE_HEADER => {
                    self.ingest_sequence_header(obu.payload)?;
                }
                OBU_FRAME_HEADER | OBU_REDUNDANT_FRAME_HEADER => {
                    if obu.header.unit_type == OBU_REDUNDANT_FRAME_HEADER && current_fh.is_some() {
                        continue;
                    }
                    let seq = self
                        .seq
                        .as_ref()
                        .ok_or("AV1 frame header arrived before sequence header")?
                        .clone();
                    let fh = parse_av1_uncompressed_header(obu.payload, &seq, &self.refs)?;
                    if fh.show_existing_frame {
                        if let Some(slot) = self.refs[fh.frame_to_show_map_idx & 7].as_ref() {
                            if let Some(cached) = &slot.cached_frame {
                                self.width = cached.width as usize;
                                self.height = cached.height as usize;
                                shown_frame = Some(cached.clone());
                            }
                        }
                        current_fh = None;
                    } else {
                        current_fh = Some(fh);
                        bitstream.clear();
                        tiles.clear();
                    }
                }
                OBU_TILE_GROUP => {
                    let Some(ref fh) = current_fh else {
                        return Err("AV1 tile group arrived without an active frame header".into());
                    };
                    parse_tile_group_payload(obu.payload, fh, &mut bitstream, &mut tiles)?;
                    let total = usize::from(fh.tile_cols) * usize::from(fh.tile_rows);
                    if tiles.len() >= total {
                        let fh_owned = current_fh.take().unwrap();
                        let decoded = self.submit_frame(&fh_owned, &mut bitstream, &tiles)?;
                        if fh_owned.show_frame {
                            shown_frame = Some(decoded);
                        }
                        bitstream.clear();
                        tiles.clear();
                    }
                }
                OBU_FRAME => {
                    let seq = self
                        .seq
                        .as_ref()
                        .ok_or("AV1 frame OBU arrived before sequence header")?
                        .clone();
                    let fh = parse_av1_uncompressed_header(obu.payload, &seq, &self.refs)?;
                    if fh.show_existing_frame {
                        if let Some(slot) = self.refs[fh.frame_to_show_map_idx & 7].as_ref() {
                            if let Some(cached) = &slot.cached_frame {
                                self.width = cached.width as usize;
                                self.height = cached.height as usize;
                                shown_frame = Some(cached.clone());
                            }
                        }
                        continue;
                    }
                    let tg_payload = obu
                        .payload
                        .get(fh.header_bytes_consumed..)
                        .ok_or("AV1 OBU_FRAME truncated before tile group")?;
                    bitstream.clear();
                    tiles.clear();
                    parse_tile_group_payload(tg_payload, &fh, &mut bitstream, &mut tiles)?;
                    let decoded = self.submit_frame(&fh, &mut bitstream, &tiles)?;
                    if fh.show_frame {
                        shown_frame = Some(decoded);
                    }
                    bitstream.clear();
                    tiles.clear();
                }
                _ => {}
            }
        }
        Ok(shown_frame)
    }

    fn submit_frame(
        &mut self,
        fh: &Av1FrameHeader,
        bitstream: &mut Vec<u8>,
        tiles: &[Av1TileEntry],
    ) -> Result<PlanarFrame, String> {
        let seq = self
            .seq
            .as_ref()
            .ok_or("AV1 hardware decoder has no sequence header")?
            .clone();
        // Pad compressed bitstream to 128-byte boundary before session open so
        // driver bitstream buffer sizing covers the padded frame length.
        let padding = (128 - bitstream.len() % 128) % 128;
        if padding > 0 {
            bitstream.extend(std::iter::repeat(0u8).take(padding));
        }

        // Validate current frame's post-superres output geometry against the
        // sequence maximum before touching the GPU session or readback crop.
        let frame_crop = av1_frame_readback_crop(&seq, fh)?;

        // AV1 frame_type == 0 (KEY_FRAME) resets DPB references so reopening
        // for a larger compressed bitstream never discards active references.
        let is_keyframe = fh.frame_type == 0;
        self.open_session_for(&seq, bitstream.len(), is_keyframe)?;

        let is_superres = fh.use_superres && fh.upscaled_width > fh.frame_width;
        if self.reserved_prime_surface.is_none()
            && (fh.frame_width < seq.max_frame_width || fh.frame_height < seq.max_frame_height)
        {
            let surf0_in_use = self.refs.iter().flatten().any(|slot| slot.surface == 0);
            if !surf0_in_use {
                let _ = self.prime_session_max_dimensions(&seq, 0);
            }
            self.reserved_prime_surface = Some(0);
            if self.next_surface_hint == 0 && self.surfaces > 1 {
                self.next_surface_hint = 1;
            }
        }
        let place = self.next_surface()?;
        if is_superres && self.superres_mode == HardwareSuperresMode::Unprobed {
            let probe_surface = self.next_surface_excluding(place).unwrap_or(place);
            self.superres_mode = self.probe_native_superres_mode(&seq, probe_surface);
        }

        let next_feedback = self.feedback_number.wrapping_add(1).max(1);
        self.feedback_number = next_feedback;
        let mut tile_control = Vec::with_capacity(tiles.len() * 16);
        for tile in tiles {
            tile_control.extend_from_slice(&av1_tile_entry(*tile));
        }

        let (frame, ref_surface) = if is_superres
            && self.superres_mode == HardwareSuperresMode::CodedDecodeThenUpscale
        {
            if fh.lr_type.iter().any(|&t| t != 0) {
                return Err(
                    "active AV1 hardware decoder does not execute in-loop super-resolution before loop restoration"
                        .into(),
                );
            }
            let mut coded_fh = fh.clone();
            coded_fh.upscaled_width = fh.frame_width;
            coded_fh.use_superres = false;
            coded_fh.superres_denom = SUPERRES_NUM;
            let coded_crop = CropRect {
                left: 0,
                top: 0,
                width: fh.frame_width,
                height: fh.frame_height,
            };
            let params = av1_picture_parameters(&seq, &coded_fh, place, &self.refs, next_feedback);
            let Some(decoder) = self.decoder.as_mut() else {
                return Err("the AV1 hardware decoder is not open".into());
            };
            let buffers = [
                DecoderBuffer::new(BufferKind::PictureParameters, &params),
                DecoderBuffer::new(BufferKind::Bitstream, bitstream),
                DecoderBuffer::new(BufferKind::SliceControl, &tile_control),
            ];
            let coded_frame = decoder.decode_with_crop(u32::from(place), &buffers, coded_crop)?;
            let upscaled =
                upscale_planar_frame_superres(&coded_frame, fh.upscaled_width, seq.bit_depth)?;
            let target_ref_surface = if fh.refresh_frame_flags != 0 {
                let dst_surface = self.next_surface_excluding(place).unwrap_or(place);
                self.populate_hw_reference_surface(&seq, dst_surface, &upscaled)?;
                dst_surface
            } else {
                place
            };
            (upscaled, target_ref_surface)
        } else {
            let params = av1_picture_parameters(&seq, fh, place, &self.refs, next_feedback);
            let Some(decoder) = self.decoder.as_mut() else {
                return Err("the AV1 hardware decoder is not open".into());
            };
            let buffers = [
                DecoderBuffer::new(BufferKind::PictureParameters, &params),
                DecoderBuffer::new(BufferKind::Bitstream, bitstream),
                DecoderBuffer::new(BufferKind::SliceControl, &tile_control),
            ];
            (
                decoder.decode_with_crop(u32::from(place), &buffers, frame_crop)?,
                place,
            )
        };
        let Some(decoder) = self.decoder.as_ref() else {
            return Err("the AV1 hardware decoder is not open".into());
        };
        let footprint = decoder.surface_footprint();
        if let Some(ref mut reservation) = self.budget {
            if let Err(err) =
                update_surface_budget(reservation, footprint.effective_reserved_bytes())
            {
                self.release_session();
                return Err(err);
            }
        }

        if self.surfaces > 0 {
            self.next_surface_hint = (u32::from(ref_surface) + 1) % self.surfaces;
        }
        let cached_frame = if !fh.show_frame || fh.showable_frame {
            Some(frame.clone())
        } else {
            None
        };
        let slot_val = Av1RefSlot::from_frame_header(ref_surface, fh, cached_frame);
        for bit in 0..8 {
            if (fh.refresh_frame_flags & (1u8 << bit)) != 0 {
                self.refs[bit] = Some(slot_val.clone());
            }
        }
        self.width = frame.width as usize;
        self.height = frame.height as usize;
        self.frames_decoded = self.frames_decoded.saturating_add(1);
        self.bytes_read_back = self.bytes_read_back.saturating_add(frame.byte_len() as u64);
        self.host_transfers = self.host_transfers.saturating_add(1);
        Ok(frame)
    }

    fn release_session(&mut self) {
        self.decoder = None;
        self.budget = None;
        self.refs = Default::default();
        self.superres_mode = HardwareSuperresMode::Unprobed;
        self.reserved_prime_surface = None;
        self.surfaces = 0;
        self.next_surface_hint = 0;
    }

    /// Submit one tiny all-skip keyframe at `seq.max_frame_width x seq.max_frame_height`
    /// onto an unused surface before the first smaller dynamic-resolution frame.
    ///
    /// Some D3D11VA AV1 drivers latch internal inter-prediction reference fetch
    /// bounds from the first picture decoded on a session; priming at the
    /// sequence maximum ensures later dynamic frame-size increases (for example
    /// 160x96 -> 192x96) never clamp reference motion compensation to the
    /// smaller initial frame's width.
    fn prime_session_max_dimensions(
        &mut self,
        seq: &Av1SeqHeader,
        scratch_surface: u8,
    ) -> Result<(), String> {
        let w = seq.max_frame_width as usize;
        let h = seq.max_frame_height as usize;
        if w == 0 || h == 0 {
            return Ok(());
        }
        let mid = 1u16 << (seq.bit_depth - 1);
        let y = vec![mid; w * h];
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let u = vec![mid; cw * ch];
        let v = vec![mid; cw * ch];
        let mut enc = Av1SoftwareEncoder::new_with_superres(w, h, seq.bit_depth, 0, 1, 1, false)?;
        let (pkt, _) = enc.encode_yuv420p_u16_with_geometry(
            &y,
            &u,
            &v,
            true,
            Av1FrameGeometry::sequence_default(w, h),
        )?;
        let empty_refs: [Option<Av1RefSlot>; 8] = Default::default();
        let mut pos = 0usize;
        let mut pseq: Option<Av1SeqHeader> = None;
        let mut pfh: Option<Av1FrameHeader> = None;
        let mut pbs = Vec::new();
        let mut ptiles = Vec::new();
        while pos < pkt.len() {
            let obu = split_obu(&pkt[pos..])?;
            pos += obu.length;
            match obu.header.unit_type {
                OBU_SEQUENCE_HEADER => {
                    pseq = Some(parse_av1_seq_header_payload(obu.payload)?);
                }
                OBU_FRAME => {
                    let s = pseq.as_ref().ok_or("AV1 prime frame missing seq header")?;
                    let fh = parse_av1_uncompressed_header(obu.payload, s, &empty_refs)?;
                    let tg = obu
                        .payload
                        .get(fh.header_bytes_consumed..)
                        .ok_or("AV1 prime frame truncated")?;
                    parse_tile_group_payload(tg, &fh, &mut pbs, &mut ptiles)?;
                    pfh = Some(fh);
                }
                _ => {}
            }
        }
        let (Some(pseq), Some(pfh)) = (pseq, pfh) else {
            return Ok(());
        };
        let pad = (128 - pbs.len() % 128) % 128;
        if pad > 0 {
            pbs.extend(std::iter::repeat(0u8).take(pad));
        }
        let mut tc = Vec::with_capacity(ptiles.len() * 16);
        for t in &ptiles {
            tc.extend_from_slice(&av1_tile_entry(*t));
        }
        let next_fb = self.feedback_number.wrapping_add(1).max(1);
        self.feedback_number = next_fb;
        let params = av1_picture_parameters(&pseq, &pfh, scratch_surface, &empty_refs, next_fb);
        let Some(decoder) = self.decoder.as_mut() else {
            return Ok(());
        };
        let buffers = [
            DecoderBuffer::new(BufferKind::PictureParameters, &params),
            DecoderBuffer::new(BufferKind::Bitstream, &pbs),
            DecoderBuffer::new(BufferKind::SliceControl, &tc),
        ];
        decoder.decode_to_surface(u32::from(scratch_surface), &buffers)
    }

    /// Measure directly on the open hardware session (using an unused surface
    /// slice so active DPB references remain untouched) whether the driver
    /// executes DXVA AV1 in-loop super-resolution natively or requires coded-plane
    /// hardware decode followed by AV1 §7.16 horizontal upscaling and reference
    /// surface write-back.
    fn probe_native_superres_mode(
        &mut self,
        seq: &Av1SeqHeader,
        free_surface: u8,
    ) -> HardwareSuperresMode {
        let probe_uw = (seq.max_frame_width.min(192) & !1) as usize;
        let probe_h = (seq.max_frame_height.min(64) & !1) as usize;
        let probe_denom = 12u8;
        let probe_cw = (probe_uw * 8 + usize::from(probe_denom / 2)) / usize::from(probe_denom);
        if probe_uw <= probe_cw || probe_cw < 16 || probe_h < 16 {
            return HardwareSuperresMode::CodedDecodeThenUpscale;
        }
        let max_pix = (1u16 << seq.bit_depth) - 1;
        let dark = (max_pix / 6).max(16);
        let bright = (max_pix * 4 / 5).min(max_pix);
        let mid = 1u16 << (seq.bit_depth - 1);
        let mut y_in = vec![dark; probe_cw * probe_h];
        for r in 0..probe_h {
            for c in (probe_cw / 2)..probe_cw {
                y_in[r * probe_cw + c] = bright;
            }
        }
        let u_in = vec![mid; probe_cw.div_ceil(2) * probe_h.div_ceil(2)];
        let v_in = vec![mid; probe_cw.div_ceil(2) * probe_h.div_ceil(2)];

        let Ok(mut enc) = Av1SoftwareEncoder::new_with_superres(
            seq.max_frame_width as usize,
            seq.max_frame_height as usize,
            seq.bit_depth,
            0,
            1,
            1,
            true,
        ) else {
            return HardwareSuperresMode::CodedDecodeThenUpscale;
        };
        let geom = Av1FrameGeometry {
            frame_size_override: probe_uw != seq.max_frame_width as usize
                || probe_h != seq.max_frame_height as usize,
            inherit_ref_idx: None,
            upscaled_width: probe_uw,
            frame_height: probe_h,
            superres_denom: Some(probe_denom),
            render_size: None,
            refresh_frame_flags: 0,
            ref_frame_idx: [0; 7],
        };
        let Ok((pkt, _)) = enc.encode_yuv420p_u16_with_geometry(&y_in, &u_in, &v_in, true, geom)
        else {
            return HardwareSuperresMode::CodedDecodeThenUpscale;
        };

        let empty_refs: [Option<Av1RefSlot>; 8] = Default::default();
        let mut pos = 0usize;
        let mut probe_seq: Option<Av1SeqHeader> = None;
        let mut probe_fh: Option<Av1FrameHeader> = None;
        let mut probe_bs = Vec::new();
        let mut probe_tiles = Vec::new();
        while pos < pkt.len() {
            let Ok(obu) = split_obu(&pkt[pos..]) else {
                return HardwareSuperresMode::CodedDecodeThenUpscale;
            };
            pos += obu.length;
            match obu.header.unit_type {
                OBU_SEQUENCE_HEADER => {
                    probe_seq = parse_av1_seq_header_payload(obu.payload).ok();
                }
                OBU_FRAME => {
                    let Some(ref pseq) = probe_seq else {
                        return HardwareSuperresMode::CodedDecodeThenUpscale;
                    };
                    let Ok(fh) = parse_av1_uncompressed_header(obu.payload, pseq, &empty_refs)
                    else {
                        return HardwareSuperresMode::CodedDecodeThenUpscale;
                    };
                    let Some(tg) = obu.payload.get(fh.header_bytes_consumed..) else {
                        return HardwareSuperresMode::CodedDecodeThenUpscale;
                    };
                    if parse_tile_group_payload(tg, &fh, &mut probe_bs, &mut probe_tiles).is_err() {
                        return HardwareSuperresMode::CodedDecodeThenUpscale;
                    }
                    probe_fh = Some(fh);
                }
                _ => {}
            }
        }
        let (Some(pseq), Some(pfh)) = (probe_seq, probe_fh) else {
            return HardwareSuperresMode::CodedDecodeThenUpscale;
        };
        let pad = (128 - probe_bs.len() % 128) % 128;
        if pad > 0 {
            probe_bs.extend(std::iter::repeat(0u8).take(pad));
        }
        let mut tc = Vec::with_capacity(probe_tiles.len() * 16);
        for t in &probe_tiles {
            tc.extend_from_slice(&av1_tile_entry(*t));
        }
        let next_fb = self.feedback_number.wrapping_add(1).max(1);
        self.feedback_number = next_fb;
        let params = av1_picture_parameters(&pseq, &pfh, free_surface, &empty_refs, next_fb);
        let Some(decoder) = self.decoder.as_mut() else {
            return HardwareSuperresMode::CodedDecodeThenUpscale;
        };
        let buffers = [
            DecoderBuffer::new(BufferKind::PictureParameters, &params),
            DecoderBuffer::new(BufferKind::Bitstream, &probe_bs),
            DecoderBuffer::new(BufferKind::SliceControl, &tc),
        ];
        let crop = CropRect {
            left: 0,
            top: 0,
            width: probe_uw as u32,
            height: probe_h as u32,
        };
        let Ok(decoded) = decoder.decode_with_crop(u32::from(free_surface), &buffers, crop) else {
            return HardwareSuperresMode::CodedDecodeThenUpscale;
        };

        let expected_y =
            upscale_plane_superres(&y_in, probe_cw, probe_cw, probe_uw, probe_h, seq.bit_depth);
        let peak = f64::from(max_pix);
        let mse = match &decoded.planes {
            Planes::Eight { y, .. } if y.len() == expected_y.len() => {
                y.iter()
                    .zip(expected_y.iter())
                    .map(|(&a, &b)| {
                        let d = f64::from(a) - f64::from(b);
                        d * d
                    })
                    .sum::<f64>()
                    / expected_y.len().max(1) as f64
            }
            Planes::Ten { y, .. } if y.len() == expected_y.len() => {
                y.iter()
                    .zip(expected_y.iter())
                    .map(|(&a, &b)| {
                        let d = f64::from(a) - f64::from(b);
                        d * d
                    })
                    .sum::<f64>()
                    / expected_y.len().max(1) as f64
            }
            _ => return HardwareSuperresMode::CodedDecodeThenUpscale,
        };
        let psnr = if mse == 0.0 {
            99.9
        } else {
            10.0 * (peak * peak / mse).log10()
        };
        if psnr >= 40.0 {
            HardwareSuperresMode::Native
        } else {
            HardwareSuperresMode::CodedDecodeThenUpscale
        }
    }

    /// Populate GPU DPB surface `surface` with the post-superres `upscaled`
    /// picture through the hardware video decoder itself (a lossless intra
    /// AV1 picture at `upscaled.width x upscaled.height` without superres).
    ///
    /// Decoding directly into `surface` populates the VPU's native internal
    /// tiled/compressed reference storage so subsequent inter frames predict
    /// bit-exact from the upscaled reference. Falls back to staging upload if
    /// the lossless intra bitstream exceeds the open session's bitstream buffer.
    fn populate_hw_reference_surface(
        &mut self,
        seq: &Av1SeqHeader,
        surface: u8,
        upscaled: &PlanarFrame,
    ) -> Result<(), String> {
        let mut enc = Av1SoftwareEncoder::new_with_superres(
            seq.max_frame_width as usize,
            seq.max_frame_height as usize,
            seq.bit_depth,
            0,
            1,
            1,
            false,
        )?;
        let geom = Av1FrameGeometry {
            frame_size_override: upscaled.width != seq.max_frame_width
                || upscaled.height != seq.max_frame_height,
            inherit_ref_idx: None,
            upscaled_width: upscaled.width as usize,
            frame_height: upscaled.height as usize,
            superres_denom: None,
            render_size: None,
            refresh_frame_flags: 0,
            ref_frame_idx: [0; 7],
        };
        let (pkt, _) = match &upscaled.planes {
            Planes::Eight { y, u, v } => {
                enc.encode_yuv420p_8bit_with_geometry(y, u, v, true, geom)?
            }
            Planes::Ten { y, u, v } => enc.encode_yuv420p_u16_with_geometry(y, u, v, true, geom)?,
        };

        let empty_refs: [Option<Av1RefSlot>; 8] = Default::default();
        let mut pos = 0usize;
        let mut ref_seq: Option<Av1SeqHeader> = None;
        let mut ref_fh: Option<Av1FrameHeader> = None;
        let mut ref_bs = Vec::new();
        let mut ref_tiles = Vec::new();
        while pos < pkt.len() {
            let obu = split_obu(&pkt[pos..])?;
            pos += obu.length;
            match obu.header.unit_type {
                OBU_SEQUENCE_HEADER => {
                    ref_seq = Some(parse_av1_seq_header_payload(obu.payload)?);
                }
                OBU_FRAME => {
                    let rseq = ref_seq
                        .as_ref()
                        .ok_or("AV1 reference sync frame arrived before sequence header")?;
                    let rfh = parse_av1_uncompressed_header(obu.payload, rseq, &empty_refs)?;
                    let tg = obu
                        .payload
                        .get(rfh.header_bytes_consumed..)
                        .ok_or("AV1 reference sync frame truncated before tile group")?;
                    parse_tile_group_payload(tg, &rfh, &mut ref_bs, &mut ref_tiles)?;
                    ref_fh = Some(rfh);
                }
                _ => {}
            }
        }
        let (Some(rseq), Some(rfh)) = (ref_seq, ref_fh) else {
            return Err("AV1 reference sync frame missing header".into());
        };
        let pad = (128 - ref_bs.len() % 128) % 128;
        if pad > 0 {
            ref_bs.extend(std::iter::repeat(0u8).take(pad));
        }
        let mut tc = Vec::with_capacity(ref_tiles.len() * 16);
        for t in &ref_tiles {
            tc.extend_from_slice(&av1_tile_entry(*t));
        }
        let next_fb = self.feedback_number.wrapping_add(1).max(1);
        self.feedback_number = next_fb;
        let params = av1_picture_parameters(&rseq, &rfh, surface, &empty_refs, next_fb);
        let Some(decoder) = self.decoder.as_mut() else {
            return Err("the AV1 hardware decoder is not open".into());
        };
        let buffers = [
            DecoderBuffer::new(BufferKind::PictureParameters, &params),
            DecoderBuffer::new(BufferKind::Bitstream, &ref_bs),
            DecoderBuffer::new(BufferKind::SliceControl, &tc),
        ];
        if decoder
            .decode_to_surface(u32::from(surface), &buffers)
            .is_ok()
        {
            return Ok(());
        }
        decoder.write_surface(u32::from(surface), upscaled)
    }

    fn open_session_for(
        &mut self,
        seq: &Av1SeqHeader,
        min_bitstream_bytes: usize,
        allow_bitstream_reopen: bool,
    ) -> Result<(), String> {
        if seq.mono_chrome || !seq.subsampling_x || !seq.subsampling_y {
            return Err("AV1 hardware decoder requires 4:2:0 chroma subsampling".into());
        }
        let bit_depth = match seq.bit_depth {
            8 => BitDepth::Eight,
            10 => BitDepth::Ten,
            other => {
                return Err(format!(
                    "AV1 hardware decoder supports 8-bit and 10-bit 4:2:0 streams (got {other}-bit)"
                ))
            }
        };
        let pixel_format = match bit_depth {
            BitDepth::Eight => PixelFormat::Nv12,
            BitDepth::Ten => PixelFormat::P010,
        };

        let policy = active_accelerator_policy();
        let dec_plan = plan_for_policy(VideoCodec::Av1, bit_depth, &policy);
        if dec_plan.choice != DecoderChoice::Hardware {
            return Err(dec_plan.reason);
        }

        // AV1 holds up to 8 reference frames plus current output, superres
        // scratch/repopulate slots, and optional max-dimension anchor surface (13 surfaces).
        let needed_surfaces = 13u32;
        let coded_width = (seq.max_frame_width + 1) & !1;
        let coded_height = (seq.max_frame_height + 1) & !1;
        let crop = CropRect {
            left: 0,
            top: 0,
            width: coded_width,
            height: coded_height,
        };

        if let Some(existing) = &self.decoder {
            let req = existing.request();
            let (surf_w, surf_h) = existing.surface_dimensions();
            let surf_bs_cap = u64::from(surf_w)
                .saturating_mul(u64::from(surf_h))
                .saturating_mul(3)
                / 2;
            let bitstream_fits =
                !allow_bitstream_reopen || (min_bitstream_bytes as u64) <= surf_bs_cap;
            if req.bit_depth == bit_depth
                && req.coded_width == coded_width
                && req.coded_height == coded_height
                && self.surfaces >= needed_surfaces
                && bitstream_fits
            {
                return Ok(());
            }
            self.release_session();
        }

        let request = DecodeRequest {
            codec: VideoCodec::Av1,
            bit_depth,
            pixel_format,
            coded_width,
            coded_height,
            crop,
            surface_count: needed_surfaces,
        };
        request.validate()?;

        let selected_caps = select_adapter_for_policy(VideoCodec::Av1, bit_depth, &policy)
            .ok_or_else(|| "no compatible hardware adapter supports this AV1 profile".to_owned())?;
        let target_luid =
            (!selected_caps.adapter_luid.is_empty()).then_some(selected_caps.adapter_luid.as_str());
        let mut reservation = reserve_surface_budget(&request, &selected_caps)?;

        let decoder = video_decode::Decoder::open_on_adapter_with_options(
            &request,
            target_luid,
            min_bitstream_bytes,
            reservation.max_pool_bytes,
        )?;
        let actual_surfaces = decoder.surface_count();
        let footprint = decoder.surface_footprint();
        let effective_bytes = footprint.effective_reserved_bytes();
        if let Err(err) = update_surface_budget(&mut reservation, effective_bytes) {
            drop(decoder);
            drop(reservation);
            return Err(err);
        }

        self.surfaces = actual_surfaces;
        self.next_surface_hint = 0;
        self.bit_depth = bit_depth;
        self.decoder = Some(decoder);
        self.budget = Some(reservation);
        Ok(())
    }

    fn next_surface(&self) -> Result<u8, String> {
        // DXVA_PicParams_AV1::CurrPicTextureIndex uses 0..=254; 0xFF marks invalid.
        let addressable = self.surfaces.min(255);
        if addressable == 0 {
            return Err("the AV1 hardware decoder has no allocated surfaces".into());
        }
        let start = self.next_surface_hint % addressable;
        for offset in 0..addressable {
            let candidate = ((start + offset) % addressable) as u8;
            if self.reserved_prime_surface == Some(candidate) {
                continue;
            }
            let in_use = self
                .refs
                .iter()
                .flatten()
                .any(|slot| slot.surface == candidate);
            if !in_use {
                return Ok(candidate);
            }
        }
        Err("all AV1 hardware decoder surfaces are held as active references".into())
    }

    fn next_surface_excluding(&self, exclude: u8) -> Option<u8> {
        let addressable = self.surfaces.min(255);
        if addressable == 0 {
            return None;
        }
        let start = (u32::from(exclude) + 1) % addressable;
        for offset in 0..addressable {
            let candidate = ((start + offset) % addressable) as u8;
            if candidate == exclude || self.reserved_prime_surface == Some(candidate) {
                continue;
            }
            let in_use = self
                .refs
                .iter()
                .flatten()
                .any(|slot| slot.surface == candidate);
            if !in_use {
                return Some(candidate);
            }
        }
        None
    }
}

impl Default for HardwareAv1 {
    fn default() -> Self {
        Self::new()
    }
}

/// Apply exact AV1 Spec Section 7.16 horizontal super-resolution upscaling to a
/// hardware-decoded coded `PlanarFrame` (`FrameWidth x FrameHeight` ->
/// `UpscaledWidth x FrameHeight`) for both 8-bit and 10-bit 4:2:0 planes.
pub(crate) fn upscale_planar_frame_superres(
    coded: &PlanarFrame,
    upscaled_width: u32,
    bit_depth: u8,
) -> Result<PlanarFrame, String> {
    let coded_w = coded.width as usize;
    let frame_h = coded.height as usize;
    let disp_w = upscaled_width as usize;
    if coded_w == 0 || frame_h == 0 || disp_w < coded_w {
        return Err(format!(
            "invalid AV1 superres dimensions: coded {coded_w}x{frame_h} -> upscaled {disp_w}x{frame_h}"
        ));
    }
    if disp_w == coded_w {
        return Ok(coded.clone());
    }
    let coded_cw = coded_w.div_ceil(2);
    let disp_cw = disp_w.div_ceil(2);
    let disp_ch = frame_h.div_ceil(2);
    let planes = match &coded.planes {
        Planes::Eight { y, u, v } => {
            let y16: Vec<u16> = y.iter().map(|&s| u16::from(s)).collect();
            let u16v: Vec<u16> = u.iter().map(|&s| u16::from(s)).collect();
            let v16v: Vec<u16> = v.iter().map(|&s| u16::from(s)).collect();
            let up_y = upscale_plane_superres(&y16, coded_w, coded_w, disp_w, frame_h, 8);
            let up_u = upscale_plane_superres(&u16v, coded_cw, coded_cw, disp_cw, disp_ch, 8);
            let up_v = upscale_plane_superres(&v16v, coded_cw, coded_cw, disp_cw, disp_ch, 8);
            Planes::Eight {
                y: up_y.into_iter().map(|s| s.min(255) as u8).collect(),
                u: up_u.into_iter().map(|s| s.min(255) as u8).collect(),
                v: up_v.into_iter().map(|s| s.min(255) as u8).collect(),
            }
        }
        Planes::Ten { y, u, v } => {
            let bd = bit_depth.max(10);
            let up_y = upscale_plane_superres(y, coded_w, coded_w, disp_w, frame_h, bd);
            let up_u = upscale_plane_superres(u, coded_cw, coded_cw, disp_cw, disp_ch, bd);
            let up_v = upscale_plane_superres(v, coded_cw, coded_cw, disp_cw, disp_ch, bd);
            Planes::Ten {
                y: up_y,
                u: up_u,
                v: up_v,
            }
        }
    };
    Ok(PlanarFrame {
        width: upscaled_width,
        height: coded.height,
        planes,
    })
}

/// Compute the per-frame readback crop for an AV1 picture inside the sequence
/// maximum surface allocation.
///
/// Under AV1 super-resolution or `frame_size_override_flag`, the decoded output
/// surface contains `fh.upscaled_width` x `fh.frame_height` visible samples at
/// `(0, 0)` inside the sequence-maximum texture allocation.
pub(crate) fn av1_frame_readback_crop(
    seq: &Av1SeqHeader,
    fh: &Av1FrameHeader,
) -> Result<CropRect, String> {
    if fh.upscaled_width == 0 || fh.frame_height == 0 {
        return Err("AV1 frame header has zero decoded dimensions".into());
    }
    if fh.upscaled_width > seq.max_frame_width || fh.frame_height > seq.max_frame_height {
        return Err(format!(
            "AV1 frame dimensions {}x{} exceed sequence maximum {}x{}",
            fh.upscaled_width, fh.frame_height, seq.max_frame_width, seq.max_frame_height
        ));
    }
    Ok(CropRect {
        left: 0,
        top: 0,
        width: fh.upscaled_width,
        height: fh.frame_height,
    })
}

/// Build the exact 912-byte packed `DXVA_PicParams_AV1` structure (`#pragma pack(push, 1)`).
pub(crate) fn av1_picture_parameters(
    seq: &Av1SeqHeader,
    fh: &Av1FrameHeader,
    surface: u8,
    refs: &[Option<Av1RefSlot>; 8],
    status_report_feedback_number: u32,
) -> Vec<u8> {
    let mut w = Writer::default();
    // 0..16: width, height, max_width, max_height.
    // Per Microsoft's DXVA_PicParams_AV1 specification, `width` is the current
    // frame's derived post-scaled width (`UpscaledWidth` under superres).
    w.u32(fh.upscaled_width);
    w.u32(fh.frame_height);
    w.u32(seq.max_frame_width);
    w.u32(seq.max_frame_height);
    // 16..20: CurrPicTextureIndex, superres_denom, bitdepth, seq_profile
    w.u8(surface);
    w.u8(fh.superres_denom);
    w.u8(seq.bit_depth);
    w.u8(seq.seq_profile);

    // 20..280: tiles { cols, rows, context_update_id, widths[64], heights[64] }
    w.u8(fh.tile_cols);
    w.u8(fh.tile_rows);
    w.u16(fh.context_update_tile_id);
    for &tw in &fh.tile_widths_sb {
        w.u16(tw);
    }
    for &th in &fh.tile_heights_sb {
        w.u16(th);
    }

    // 280..284: coding.CodingParamToolFlags
    let mut coding = 0u32;
    coding |= u32::from(seq.use_128x128_superblock);
    coding |= u32::from(seq.enable_intra_edge_filter) << 1;
    coding |= u32::from(seq.enable_interintra_compound) << 2;
    coding |= u32::from(seq.enable_masked_compound) << 3;
    coding |= u32::from(fh.allow_warped_motion) << 4;
    coding |= u32::from(seq.enable_dual_filter) << 5;
    coding |= u32::from(seq.enable_jnt_comp) << 6;
    coding |= u32::from(fh.allow_screen_content_tools) << 7;
    coding |= u32::from(fh.force_integer_mv) << 8;
    coding |= u32::from(seq.enable_cdef) << 9;
    coding |= u32::from(seq.enable_restoration) << 10;
    coding |= u32::from(seq.film_grain_params_present) << 11;
    coding |= u32::from(fh.allow_intrabc) << 12;
    coding |= u32::from(fh.allow_high_precision_mv) << 13;
    coding |= u32::from(fh.is_motion_mode_switchable) << 14;
    coding |= u32::from(seq.enable_filter_intra) << 15;
    coding |= u32::from(fh.disable_frame_end_update_cdf) << 16;
    coding |= u32::from(fh.disable_cdf_update) << 17;
    coding |= u32::from(fh.reference_select) << 18;
    coding |= u32::from(fh.skip_mode_present) << 19;
    coding |= u32::from(fh.reduced_tx_set) << 20;
    coding |= u32::from(fh.use_superres) << 21;
    coding |= u32::from(fh.tx_mode & 3) << 22;
    coding |= u32::from(fh.use_ref_frame_mvs) << 24;
    coding |= u32::from(seq.enable_ref_frame_mvs) << 25;
    coding |= 1u32 << 26; // reference_frame_update = 1
    w.u32(coding);

    // 284..288: format, primary_ref_frame, order_hint, order_hint_bits
    let mut format_flags = 0u8;
    format_flags |= fh.frame_type & 3;
    format_flags |= u8::from(fh.show_frame) << 2;
    format_flags |= u8::from(fh.showable_frame) << 3;
    format_flags |= u8::from(seq.subsampling_x) << 4;
    format_flags |= u8::from(seq.subsampling_y) << 5;
    format_flags |= u8::from(seq.mono_chrome) << 6;
    w.u8(format_flags);
    w.u8(fh.primary_ref_frame);
    w.u8(fh.order_hint);
    w.u8(if seq.enable_order_hint {
        seq.order_hint_bits
    } else {
        0
    });

    // 288..540: frame_refs[7] (7 * 36 bytes = 252 bytes)
    for i in 0..7 {
        let slot_idx = fh.ref_frame_idx[i] & 7;
        let ref_slot = refs[usize::from(slot_idx)].as_ref();
        w.u32(ref_slot.map_or(0, |s| s.upscaled_width));
        w.u32(ref_slot.map_or(0, |s| s.height));
        for &m in &fh.gm_params[i] {
            w.i32(m);
        }
        let gm_flags = u8::from(fh.gm_invalid[i]) | ((fh.gm_type[i] & 3) << 1);
        w.u8(gm_flags);
        w.u8(if ref_slot.is_some() { slot_idx } else { 0xFF });
        w.u16(0); // Reserved16Bits
    }

    // 540..548: RefFrameMapTextureIndex[8]
    for slot in refs {
        w.u8(slot.as_ref().map_or(0xFF, |s| s.surface));
    }

    // 548..576: loop_filter (28 bytes)
    w.u8(fh.loop_filter_level[0]);
    w.u8(fh.loop_filter_level[1]);
    w.u8(fh.loop_filter_level[2]);
    w.u8(fh.loop_filter_level[3]);
    w.u8(fh.loop_filter_sharpness);
    let lf_flags = u8::from(fh.loop_filter_delta_enabled)
        | (u8::from(fh.loop_filter_delta_update) << 1)
        | (u8::from(fh.delta_lf_multi) << 2)
        | (u8::from(fh.delta_lf_present) << 3);
    w.u8(lf_flags);
    for &d in &fh.loop_filter_ref_deltas {
        w.i8(d);
    }
    for &d in &fh.loop_filter_mode_deltas {
        w.i8(d);
    }
    w.u8(fh.delta_lf_res);
    w.bytes(&fh.lr_type);
    let uses_lr = fh.lr_type.iter().any(|&t| t != 0);
    let lr_y = if uses_lr {
        6u16 + u16::from(fh.lr_unit_shift)
    } else {
        8u16
    };
    let lr_uv = if uses_lr {
        (6u16 + u16::from(fh.lr_unit_shift)).saturating_sub(u16::from(fh.lr_uv_shift))
    } else {
        8u16
    };
    w.u16(lr_y);
    w.u16(lr_uv);
    w.u16(lr_uv);
    w.u16(0); // Reserved16Bits

    // 576..588: quantization (12 bytes)
    let q_flags = u8::from(fh.delta_q_present) | ((fh.delta_q_res & 3) << 1);
    w.u8(q_flags);
    w.u8(fh.base_q_idx);
    w.i8(fh.delta_q_y_dc);
    w.i8(fh.delta_q_u_dc);
    w.i8(fh.delta_q_v_dc);
    w.i8(fh.delta_q_u_ac);
    w.i8(fh.delta_q_v_ac);
    w.u8(if fh.using_qmatrix { fh.qm_y } else { 0xFF });
    w.u8(if fh.using_qmatrix { fh.qm_u } else { 0xFF });
    w.u8(if fh.using_qmatrix { fh.qm_v } else { 0xFF });
    w.u16(0); // Reserved16Bits

    // 588..605: cdef (17 bytes)
    let cdef_flags = (fh.cdef_damping_minus_3 & 3) | ((fh.cdef_bits & 3) << 2);
    w.u8(cdef_flags);
    for i in 0..8 {
        let combined = (fh.cdef_y_pri_strength[i] & 0x3F) | ((fh.cdef_y_sec_strength[i] & 3) << 6);
        w.u8(combined);
    }
    for i in 0..8 {
        let combined =
            (fh.cdef_uv_pri_strength[i] & 0x3F) | ((fh.cdef_uv_sec_strength[i] & 3) << 6);
        w.u8(combined);
    }

    // 605: interp_filter
    w.u8(fh.interpolation_filter);

    // 606..746: segmentation (140 bytes)
    let seg_flags = u8::from(fh.seg_enabled)
        | (u8::from(fh.seg_update_map) << 1)
        | (u8::from(fh.seg_update_data) << 2)
        | (u8::from(fh.seg_temporal_update) << 3);
    w.u8(seg_flags);
    w.bytes(&[0u8; 3]); // Reserved24Bits
    for seg in 0..8 {
        let mut mask = 0u8;
        for feat in 0..SEG_LVL_MAX {
            mask |= u8::from(fh.seg_feature_enabled[seg][feat]) << feat;
        }
        w.u8(mask);
    }
    for seg in 0..8 {
        for feat in 0..SEG_LVL_MAX {
            w.u16(fh.seg_feature_data[seg][feat] as u16);
        }
    }

    // 746..904: film_grain (158 bytes)
    let fg = &fh.film_grain;
    if fg.apply_grain {
        let mut fg_flags = 1u16;
        fg_flags |= u16::from(fg.scaling_shift_minus8 & 3) << 1;
        fg_flags |= u16::from(fg.chroma_scaling_from_luma) << 3;
        fg_flags |= u16::from(fg.ar_coeff_lag & 3) << 4;
        fg_flags |= u16::from(fg.ar_coeff_shift_minus6 & 3) << 6;
        fg_flags |= u16::from(fg.grain_scale_shift & 3) << 8;
        fg_flags |= u16::from(fg.overlap_flag) << 10;
        fg_flags |= u16::from(fg.clip_to_restricted_range) << 11;
        fg_flags |= u16::from(seq.matrix_coefficients == 0) << 12;
        w.u16(fg_flags);
        w.u16(fg.grain_seed);
        for p in &fg.scaling_points_y {
            w.bytes(p);
        }
        w.u8(fg.num_y_points);
        for p in &fg.scaling_points_cb {
            w.bytes(p);
        }
        w.u8(fg.num_cb_points);
        for p in &fg.scaling_points_cr {
            w.bytes(p);
        }
        w.u8(fg.num_cr_points);
        w.bytes(&fg.ar_coeffs_y);
        w.bytes(&fg.ar_coeffs_cb);
        w.bytes(&fg.ar_coeffs_cr);
        w.u8(fg.cb_mult);
        w.u8(fg.cb_luma_mult);
        w.u8(fg.cr_mult);
        w.u8(fg.cr_luma_mult);
        w.u8(0); // Reserved8Bits
        w.u16(fg.cb_offset as u16);
        w.u16(fg.cr_offset as u16);
    } else {
        w.bytes(&[0u8; 158]);
    }

    // 904..908: Reserved32Bits
    w.u32(0);
    // 908..912: StatusReportFeedbackNumber
    w.u32(status_report_feedback_number.max(1));
    let out = w.finish();
    debug_assert_eq!(out.len(), 912);
    out
}

/// Exact 16-byte packed `DXVA_Tile_AV1` entry (`#pragma pack(push, 1)`).
pub(crate) fn av1_tile_entry(tile: Av1TileEntry) -> [u8; 16] {
    let mut entry = [0u8; 16];
    entry[0..4].copy_from_slice(&tile.data_offset.to_le_bytes());
    entry[4..8].copy_from_slice(&tile.data_size.to_le_bytes());
    entry[8..10].copy_from_slice(&tile.row.to_le_bytes());
    entry[10..12].copy_from_slice(&tile.column.to_le_bytes());
    // Reserved16Bits = 0 (12..14), anchor_frame = 255 (14), Reserved8Bits = 0 (15)
    entry[14] = 0xFF;
    entry
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn av1_pic_params_and_tile_control_match_exact_dxva_spec_layout() {
        // Real libaom-av1 128x96 8-bit 4:2:0 OBU sequence header.
        let libaom_seq_obu: &[u8] = &[
            0x0a, 0x0a, 0x00, 0x00, 0x00, 0x03, 0x37, 0xfb, 0xe7, 0xff, 0xcc, 0x02,
        ];
        let obu = split_obu(libaom_seq_obu).expect("split seq obu");
        let seq = parse_av1_seq_header_payload(obu.payload).expect("parse seq");
        assert_eq!(seq.seq_profile, 0);
        assert_eq!(seq.max_frame_width, 128);
        assert_eq!(seq.max_frame_height, 96);
        assert_eq!(seq.bit_depth, 8);
        assert!(seq.subsampling_x && seq.subsampling_y);

        let mut fh = Av1FrameHeader::default();
        fh.frame_width = 128;
        fh.frame_height = 96;
        fh.upscaled_width = 128;
        fh.tile_cols = 1;
        fh.tile_rows = 1;
        fh.tile_widths_sb[0] = 2;
        fh.tile_heights_sb[0] = 2;
        fh.base_q_idx = 64;

        let refs: [Option<Av1RefSlot>; 8] = Default::default();
        let params = av1_picture_parameters(&seq, &fh, 3, &refs, 9);
        assert_eq!(params.len(), 912);
        assert_eq!(&params[0..4], &128u32.to_le_bytes());
        assert_eq!(&params[4..8], &96u32.to_le_bytes());
        assert_eq!(&params[8..12], &128u32.to_le_bytes());
        assert_eq!(&params[12..16], &96u32.to_le_bytes());
        assert_eq!(params[16], 3); // CurrPicTextureIndex
        assert_eq!(params[17], 8); // superres_denom
        assert_eq!(params[18], 8); // bitdepth
        assert_eq!(params[19], 0); // seq_profile
        assert_eq!(params[20], 1); // tiles.cols
        assert_eq!(params[21], 1); // tiles.rows
        assert_eq!(&params[24..26], &2u16.to_le_bytes()); // tiles.widths[0]
        assert_eq!(&params[152..154], &2u16.to_le_bytes()); // tiles.heights[0]
                                                            // RefFrameMapTextureIndex[0..8] all unused (0xFF)
        assert_eq!(&params[540..548], &[0xFF; 8]);
        // quantization.base_qindex at 577, qm_y/u/v = 0xFF at 583..586
        assert_eq!(params[577], 64);
        assert_eq!(&params[583..586], &[0xFF, 0xFF, 0xFF]);
        // StatusReportFeedbackNumber at 908..912
        assert_eq!(&params[908..912], &9u32.to_le_bytes());

        let tile = av1_tile_entry(Av1TileEntry {
            data_offset: 32,
            data_size: 512,
            row: 1,
            column: 2,
        });
        assert_eq!(tile.len(), 16);
        assert_eq!(&tile[0..4], &32u32.to_le_bytes());
        assert_eq!(&tile[4..8], &512u32.to_le_bytes());
        assert_eq!(&tile[8..10], &1u16.to_le_bytes());
        assert_eq!(&tile[10..12], &2u16.to_le_bytes());
        assert_eq!(tile[14], 0xFF);
    }

    #[test]
    fn av1_dynamic_geometry_superres_render_size_and_inherited_refs_pack_exact_dxva_and_crop() {
        use crate::media_pipeline::av1_cpu::{Av1FrameGeometry, Av1SoftwareEncoder};

        // Sequence maximum: 256x144, enable_superres = true.
        let mut enc =
            Av1SoftwareEncoder::new_with_superres(256, 144, 8, 0, 1, 1, true).expect("av1 enc");
        let seq_obu = split_obu(enc.sequence_header_obu()).expect("split seq");
        let seq = parse_av1_seq_header_payload(seq_obu.payload).expect("parse seq");
        assert_eq!((seq.max_frame_width, seq.max_frame_height), (256, 144));
        assert!(seq.enable_superres);

        // Frame 1 (keyframe): frame_size_override = 1, upscaled = 192x96,
        // superres_denom = 12 (coded frame_width = (192*8 + 6)/12 = 128),
        // render_size = 160x90.
        let coded_w1 = (192 * 8 + 6) / 12;
        assert_eq!(coded_w1, 128);
        let y1 = vec![120u8; coded_w1 * 96];
        let u1 = vec![100u8; (coded_w1 / 2) * 48];
        let v1 = vec![150u8; (coded_w1 / 2) * 48];
        let (pkt1, is_key1) = enc
            .encode_yuv420p_8bit_with_geometry(
                &y1,
                &u1,
                &v1,
                true,
                Av1FrameGeometry {
                    frame_size_override: true,
                    inherit_ref_idx: None,
                    upscaled_width: 192,
                    frame_height: 96,
                    superres_denom: Some(12),
                    render_size: Some((160, 90)),
                    refresh_frame_flags: 0xFF,
                    ref_frame_idx: [0; 7],
                },
            )
            .expect("encode frame 1");
        assert!(is_key1);

        let mut refs: [Option<Av1RefSlot>; 8] = Default::default();
        let mut pos = 0usize;
        let mut fh1 = None;
        while pos < pkt1.len() {
            let obu = split_obu(&pkt1[pos..]).expect("split obu 1");
            pos += obu.length;
            if obu.header.unit_type == OBU_FRAME {
                fh1 = Some(parse_av1_uncompressed_header(obu.payload, &seq, &refs).expect("fh1"));
            }
        }
        let fh1 = fh1.expect("frame 1 header");
        assert_eq!(fh1.frame_width, 128, "coded width under superres 12/8");
        assert_eq!(fh1.upscaled_width, 192, "post-superres UpscaledWidth");
        assert_eq!(fh1.frame_height, 96);
        assert_eq!((fh1.render_width, fh1.render_height), (160, 90));
        assert!(fh1.use_superres);
        assert_eq!(fh1.superres_denom, 12);

        // Readback crop uses current post-superres frame dimensions (192x96),
        // not padded sequence maximum (256x144) and not pre-superres coded width (128).
        let crop1 = av1_frame_readback_crop(&seq, &fh1).expect("crop1");
        assert_eq!(
            crop1,
            CropRect {
                left: 0,
                top: 0,
                width: 192,
                height: 96,
            }
        );

        // DXVA_PicParams_AV1 writes UpscaledWidth (192) into width and keeps max_width=256.
        let pp1 = av1_picture_parameters(&seq, &fh1, 2, &refs, 1);
        assert_eq!(&pp1[0..4], &192u32.to_le_bytes());
        assert_eq!(&pp1[4..8], &96u32.to_le_bytes());
        assert_eq!(&pp1[8..12], &256u32.to_le_bytes());
        assert_eq!(&pp1[12..16], &144u32.to_le_bytes());
        assert_eq!(pp1[17], 12); // superres_denom
        let coding1 = u32::from_le_bytes([pp1[280], pp1[281], pp1[282], pp1[283]]);
        assert_ne!(coding1 & (1 << 21), 0, "use_superres bit 21 must be set");

        // Reference slot preserves coded (128), upscaled (192), and render (160x90) distinctly.
        let slot0 = Av1RefSlot::from_frame_header(2, &fh1, None);
        assert_eq!(slot0.coded_width, 128);
        assert_eq!(slot0.upscaled_width, 192);
        assert_eq!(slot0.height, 96);
        assert_eq!((slot0.render_width, slot0.render_height), (160, 90));
        refs[0] = Some(slot0);

        // Frame 2 (inter): frame_size_override = 1, inherits from ref slot 0 (found_ref = 1),
        // superres disabled -> must inherit upscaled_width=192 (NOT coded_width=128)
        // and render_size=160x90 without consuming extra render_size bits.
        let y2 = vec![140u8; 192 * 96];
        let u2 = vec![110u8; 96 * 48];
        let v2 = vec![145u8; 96 * 48];
        let (pkt2, is_key2) = enc
            .encode_yuv420p_8bit_with_geometry(
                &y2,
                &u2,
                &v2,
                false,
                Av1FrameGeometry {
                    frame_size_override: true,
                    inherit_ref_idx: Some(0),
                    upscaled_width: 192,
                    frame_height: 96,
                    superres_denom: None,
                    render_size: None,
                    refresh_frame_flags: 0x02,
                    ref_frame_idx: [0; 7],
                },
            )
            .expect("encode frame 2");
        assert!(!is_key2);

        let obu2 = split_obu(&pkt2).expect("split obu 2");
        let fh2 = parse_av1_uncompressed_header(obu2.payload, &seq, &refs).expect("fh2");
        assert_eq!(fh2.upscaled_width, 192);
        assert_eq!(fh2.frame_width, 192);
        assert_eq!(fh2.frame_height, 96);
        assert_eq!((fh2.render_width, fh2.render_height), (160, 90));
        assert!(!fh2.use_superres);
        assert_eq!(fh2.superres_denom, 8);

        let crop2 = av1_frame_readback_crop(&seq, &fh2).expect("crop2");
        assert_eq!((crop2.width, crop2.height), (192, 96));

        // DXVA_PicParams_AV1::frame_refs[0] carries ref_slot.upscaled_width (192) x 96.
        let pp2 = av1_picture_parameters(&seq, &fh2, 3, &refs, 2);
        assert_eq!(&pp2[0..4], &192u32.to_le_bytes());
        assert_eq!(&pp2[4..8], &96u32.to_le_bytes());
        assert_eq!(&pp2[288..292], &192u32.to_le_bytes());
        assert_eq!(&pp2[292..296], &96u32.to_le_bytes());
        assert_eq!(pp2[540], 2); // RefFrameMapTextureIndex[0] == surface 2
    }

    #[test]
    fn upscale_planar_frame_superres_matches_spec_clamping_for_unaligned_coded_widths() {
        // Coded width 154 (non-multiple of 8, padded stride 160 in CPU decoder)
        // upscaled to 192 (superres denom 10): tight readback stride (154) must
        // match padded CPU stride (160) bit-for-bit across both 8-bit and 10-bit.
        let (cw, uw, h) = (154usize, 192usize, 32usize);
        let padded_w = 160usize;
        let mut tight_y = vec![0u8; cw * h];
        let mut padded_y = vec![0u16; padded_w * h];
        for r in 0..h {
            for c in 0..cw {
                let v = ((r * 7 + c * 5 + 23) % 220 + 16) as u8;
                tight_y[r * cw + c] = v;
                padded_y[r * padded_w + c] = u16::from(v);
            }
            // Deliberately fill padding columns with an extreme value to catch
            // out-of-bounds clamping to src_stride instead of downscaled_w.
            for c in cw..padded_w {
                padded_y[r * padded_w + c] = 255;
            }
        }
        let u = vec![112u8; (cw / 2) * (h / 2)];
        let v = vec![148u8; (cw / 2) * (h / 2)];
        let frame8 = PlanarFrame {
            width: cw as u32,
            height: h as u32,
            planes: Planes::Eight { y: tight_y, u, v },
        };
        let up8 = upscale_planar_frame_superres(&frame8, uw as u32, 8).expect("8-bit upscale");
        let ref_y8: Vec<u8> = upscale_plane_superres(&padded_y, padded_w, cw, uw, h, 8)
            .into_iter()
            .map(|s| s.min(255) as u8)
            .collect();
        match &up8.planes {
            Planes::Eight { y, .. } => {
                assert_eq!(
                    y, &ref_y8,
                    "8-bit superres clamping diverged at padded boundary"
                );
            }
            other => panic!("expected 8-bit planes, got {other:?}"),
        }

        // 10-bit path
        let tight_y10: Vec<u16> = (0..cw * h).map(|i| 64 + ((i * 11) % 880) as u16).collect();
        let mut padded_y10 = vec![1023u16; padded_w * h];
        for r in 0..h {
            padded_y10[r * padded_w..r * padded_w + cw]
                .copy_from_slice(&tight_y10[r * cw..r * cw + cw]);
        }
        let frame10 = PlanarFrame {
            width: cw as u32,
            height: h as u32,
            planes: Planes::Ten {
                y: tight_y10,
                u: vec![512u16; (cw / 2) * (h / 2)],
                v: vec![512u16; (cw / 2) * (h / 2)],
            },
        };
        let up10 = upscale_planar_frame_superres(&frame10, uw as u32, 10).expect("10-bit upscale");
        let ref_y10 = upscale_plane_superres(&padded_y10, padded_w, cw, uw, h, 10);
        match &up10.planes {
            Planes::Ten { y, .. } => {
                assert_eq!(
                    y, &ref_y10,
                    "10-bit superres clamping diverged at padded boundary"
                );
            }
            other => panic!("expected 10-bit planes, got {other:?}"),
        }
    }
}
