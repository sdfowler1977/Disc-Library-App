//! Khronos `VK_KHR_video_decode_av1` binary ABI structures and AV1 §5.3/§5.5/§5.9/§5.11
//! bitstream parser producing Vulkan Video Std decode structures, tile spans,
//! and reference/DPB state.

use super::{
    Av1SequenceHeader, StdVideoAV1CDEF, StdVideoAV1ColorConfig, StdVideoAV1ColorConfigFlags,
    StdVideoAV1GlobalMotion, StdVideoAV1LoopFilter, StdVideoAV1LoopFilterFlags,
    StdVideoAV1LoopRestoration, StdVideoAV1Quantization, StdVideoAV1QuantizationFlags,
    StdVideoAV1Segmentation, StdVideoAV1SequenceHeader, StdVideoAV1SequenceHeaderFlags,
    StdVideoAV1TileInfo, StdVideoAV1TileInfoFlags, StdVideoAV1TimingInfo,
    StdVideoAV1TimingInfoFlags, StdVideoEncodeAV1OperatingPointInfo,
    StdVideoEncodeAV1OperatingPointInfoFlags, STD_VIDEO_AV1_COLOR_PRIMARIES_UNSPECIFIED,
    STD_VIDEO_AV1_FRAME_TYPE_INTER, STD_VIDEO_AV1_FRAME_TYPE_INTRA_ONLY,
    STD_VIDEO_AV1_FRAME_TYPE_KEY, STD_VIDEO_AV1_FRAME_TYPE_SWITCH,
    STD_VIDEO_AV1_GLOBAL_MOTION_PARAMS, STD_VIDEO_AV1_LOOP_FILTER_ADJUSTMENTS,
    STD_VIDEO_AV1_MATRIX_COEFFICIENTS_UNSPECIFIED, STD_VIDEO_AV1_MAX_CDEF_FILTER_STRENGTHS,
    STD_VIDEO_AV1_MAX_NUM_CB_POINTS, STD_VIDEO_AV1_MAX_NUM_CR_POINTS, STD_VIDEO_AV1_MAX_NUM_PLANES,
    STD_VIDEO_AV1_MAX_NUM_POS_CHROMA, STD_VIDEO_AV1_MAX_NUM_POS_LUMA,
    STD_VIDEO_AV1_MAX_NUM_Y_POINTS, STD_VIDEO_AV1_MAX_SEGMENTS, STD_VIDEO_AV1_MAX_TILE_COLS,
    STD_VIDEO_AV1_MAX_TILE_ROWS, STD_VIDEO_AV1_NUM_REF_FRAMES, STD_VIDEO_AV1_PRIMARY_REF_NONE,
    STD_VIDEO_AV1_PROFILE_HIGH, STD_VIDEO_AV1_PROFILE_MAIN, STD_VIDEO_AV1_PROFILE_PROFESSIONAL,
    STD_VIDEO_AV1_REFS_PER_FRAME, STD_VIDEO_AV1_SEG_LVL_MAX, STD_VIDEO_AV1_SELECT_INTEGER_MV,
    STD_VIDEO_AV1_SELECT_SCREEN_CONTENT_TOOLS, STD_VIDEO_AV1_SKIP_MODE_FRAMES,
    STD_VIDEO_AV1_TOTAL_REFS_PER_FRAME, STD_VIDEO_AV1_TRANSFER_CHARACTERISTICS_UNSPECIFIED,
    VK_MAX_VIDEO_AV1_REFERENCES_PER_FRAME,
};
use std::ffi::c_void;
use std::ptr::null;

// AV1 OBU types (AV1 Specification §6.2.2)
pub const OBU_SEQUENCE_HEADER: u8 = 1;
pub const OBU_TEMPORAL_DELIMITER: u8 = 2;
pub const OBU_FRAME_HEADER: u8 = 3;
pub const OBU_TILE_GROUP: u8 = 4;
pub const OBU_METADATA: u8 = 5;
pub const OBU_FRAME: u8 = 6;
pub const OBU_REDUNDANT_FRAME_HEADER: u8 = 7;
pub const OBU_TILE_LIST: u8 = 8;
pub const OBU_PADDING: u8 = 15;

// AV1 interpolation filters (StdVideoAV1InterpolationFilter)
pub const STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP: u32 = 0;
pub const STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP_SMOOTH: u32 = 1;
pub const STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP_SHARP: u32 = 2;
pub const STD_VIDEO_AV1_INTERPOLATION_FILTER_BILINEAR: u32 = 3;
pub const STD_VIDEO_AV1_INTERPOLATION_FILTER_SWITCHABLE: u32 = 4;

// AV1 transform modes (StdVideoAV1TxMode)
pub const STD_VIDEO_AV1_TX_MODE_ONLY_4X4: u32 = 0;
pub const STD_VIDEO_AV1_TX_MODE_LARGEST: u32 = 1;
pub const STD_VIDEO_AV1_TX_MODE_SELECT: u32 = 2;

// AV1 loop restoration types (StdVideoAV1FrameRestorationType)
pub const STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_NONE: u32 = 0;
pub const STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_WIENER: u32 = 1;
pub const STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_SGRPROJ: u32 = 2;
pub const STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_SWITCHABLE: u32 = 3;

// AV1 global motion types
pub const AV1_GM_IDENTITY: u8 = 0;
pub const AV1_GM_TRANSLATION: u8 = 1;
pub const AV1_GM_ROTZOOM: u8 = 2;
pub const AV1_GM_AFFINE: u8 = 3;

// ---------------------------------------------------------------------------
// Khronos Vulkan Video AV1 Decode ABI structs (`vulkan_video_codec_av1std.h`,
// `vulkan_video_codec_av1std_decode.h`, and `vulkan_core.h`)
// ---------------------------------------------------------------------------

/// Packed 32-bit flags for `StdVideoAV1FilmGrain` (`sizeof == 4`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoAV1FilmGrainFlags {
    pub bits: u32,
}

impl StdVideoAV1FilmGrainFlags {
    pub const CHROMA_SCALING_FROM_LUMA: u32 = 1 << 0;
    pub const OVERLAP_FLAG: u32 = 1 << 1;
    pub const CLIP_TO_RESTRICTED_RANGE: u32 = 1 << 2;
    pub const UPDATE_GRAIN: u32 = 1 << 3;

    pub fn set(&mut self, bit: u32, on: bool) {
        if on {
            self.bits |= bit;
        } else {
            self.bits &= !bit;
        }
    }

    pub fn get(&self, bit: u32) -> bool {
        self.bits & bit != 0
    }
}

/// Film grain synthesis parameters (`StdVideoAV1FilmGrain`, `sizeof == 164`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StdVideoAV1FilmGrain {
    pub flags: StdVideoAV1FilmGrainFlags,
    pub grain_scaling_minus_8: u8,
    pub ar_coeff_lag: u8,
    pub ar_coeff_shift_minus_6: u8,
    pub grain_scale_shift: u8,
    pub grain_seed: u16,
    pub film_grain_params_ref_idx: u8,
    pub num_y_points: u8,
    pub point_y_value: [u8; STD_VIDEO_AV1_MAX_NUM_Y_POINTS],
    pub point_y_scaling: [u8; STD_VIDEO_AV1_MAX_NUM_Y_POINTS],
    pub num_cb_points: u8,
    pub point_cb_value: [u8; STD_VIDEO_AV1_MAX_NUM_CB_POINTS],
    pub point_cb_scaling: [u8; STD_VIDEO_AV1_MAX_NUM_CB_POINTS],
    pub num_cr_points: u8,
    pub point_cr_value: [u8; STD_VIDEO_AV1_MAX_NUM_CR_POINTS],
    pub point_cr_scaling: [u8; STD_VIDEO_AV1_MAX_NUM_CR_POINTS],
    pub ar_coeffs_y_plus_128: [i8; STD_VIDEO_AV1_MAX_NUM_POS_LUMA],
    pub ar_coeffs_cb_plus_128: [i8; STD_VIDEO_AV1_MAX_NUM_POS_CHROMA],
    pub ar_coeffs_cr_plus_128: [i8; STD_VIDEO_AV1_MAX_NUM_POS_CHROMA],
    pub cb_mult: u8,
    pub cb_luma_mult: u8,
    pub cb_offset: u16,
    pub cr_mult: u8,
    pub cr_luma_mult: u8,
    pub cr_offset: u16,
}

impl Default for StdVideoAV1FilmGrain {
    fn default() -> Self {
        Self {
            flags: StdVideoAV1FilmGrainFlags::default(),
            grain_scaling_minus_8: 0,
            ar_coeff_lag: 0,
            ar_coeff_shift_minus_6: 0,
            grain_scale_shift: 0,
            grain_seed: 0,
            film_grain_params_ref_idx: 0,
            num_y_points: 0,
            point_y_value: [0; STD_VIDEO_AV1_MAX_NUM_Y_POINTS],
            point_y_scaling: [0; STD_VIDEO_AV1_MAX_NUM_Y_POINTS],
            num_cb_points: 0,
            point_cb_value: [0; STD_VIDEO_AV1_MAX_NUM_CB_POINTS],
            point_cb_scaling: [0; STD_VIDEO_AV1_MAX_NUM_CB_POINTS],
            num_cr_points: 0,
            point_cr_value: [0; STD_VIDEO_AV1_MAX_NUM_CR_POINTS],
            point_cr_scaling: [0; STD_VIDEO_AV1_MAX_NUM_CR_POINTS],
            ar_coeffs_y_plus_128: [0; STD_VIDEO_AV1_MAX_NUM_POS_LUMA],
            ar_coeffs_cb_plus_128: [0; STD_VIDEO_AV1_MAX_NUM_POS_CHROMA],
            ar_coeffs_cr_plus_128: [0; STD_VIDEO_AV1_MAX_NUM_POS_CHROMA],
            cb_mult: 0,
            cb_luma_mult: 0,
            cb_offset: 0,
            cr_mult: 0,
            cr_luma_mult: 0,
            cr_offset: 0,
        }
    }
}

/// Packed 32-bit flags for `StdVideoDecodeAV1PictureInfo` (`sizeof == 4`),
/// matching `vulkan_video_codec_av1std_decode.h` bit for bit.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoDecodeAV1PictureInfoFlags {
    pub bits: u32,
}

impl StdVideoDecodeAV1PictureInfoFlags {
    pub const ERROR_RESILIENT_MODE: u32 = 1 << 0;
    pub const DISABLE_CDF_UPDATE: u32 = 1 << 1;
    pub const USE_SUPERRES: u32 = 1 << 2;
    pub const RENDER_AND_FRAME_SIZE_DIFFERENT: u32 = 1 << 3;
    pub const ALLOW_SCREEN_CONTENT_TOOLS: u32 = 1 << 4;
    pub const IS_FILTER_SWITCHABLE: u32 = 1 << 5;
    pub const FORCE_INTEGER_MV: u32 = 1 << 6;
    pub const FRAME_SIZE_OVERRIDE_FLAG: u32 = 1 << 7;
    pub const BUFFER_REMOVAL_TIME_PRESENT_FLAG: u32 = 1 << 8;
    pub const ALLOW_INTRABC: u32 = 1 << 9;
    pub const FRAME_REFS_SHORT_SIGNALING: u32 = 1 << 10;
    pub const ALLOW_HIGH_PRECISION_MV: u32 = 1 << 11;
    pub const IS_MOTION_MODE_SWITCHABLE: u32 = 1 << 12;
    pub const USE_REF_FRAME_MVS: u32 = 1 << 13;
    pub const DISABLE_FRAME_END_UPDATE_CDF: u32 = 1 << 14;
    pub const ALLOW_WARPED_MOTION: u32 = 1 << 15;
    pub const REDUCED_TX_SET: u32 = 1 << 16;
    pub const REFERENCE_SELECT: u32 = 1 << 17;
    pub const SKIP_MODE_PRESENT: u32 = 1 << 18;
    pub const DELTA_Q_PRESENT: u32 = 1 << 19;
    pub const DELTA_LF_PRESENT: u32 = 1 << 20;
    pub const DELTA_LF_MULTI: u32 = 1 << 21;
    pub const SEGMENTATION_ENABLED: u32 = 1 << 22;
    pub const SEGMENTATION_UPDATE_MAP: u32 = 1 << 23;
    pub const SEGMENTATION_TEMPORAL_UPDATE: u32 = 1 << 24;
    pub const SEGMENTATION_UPDATE_DATA: u32 = 1 << 25;
    pub const USES_LR: u32 = 1 << 26;
    pub const USES_CHROMA_LR: u32 = 1 << 27;
    pub const APPLY_GRAIN: u32 = 1 << 28;

    pub fn set(&mut self, bit: u32, on: bool) {
        if on {
            self.bits |= bit;
        } else {
            self.bits &= !bit;
        }
    }

    pub fn get(&self, bit: u32) -> bool {
        self.bits & bit != 0
    }
}

/// Picture-level AV1 decode parameters (`StdVideoDecodeAV1PictureInfo`,
/// `sizeof == 136` on 64-bit).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StdVideoDecodeAV1PictureInfo {
    pub flags: StdVideoDecodeAV1PictureInfoFlags,
    pub frame_type: u32,
    pub current_frame_id: u32,
    pub order_hint: u8,
    pub primary_ref_frame: u8,
    pub refresh_frame_flags: u8,
    pub reserved1: u8,
    pub interpolation_filter: u32,
    pub tx_mode: u32,
    pub delta_q_res: u8,
    pub delta_lf_res: u8,
    pub skip_mode_frame: [u8; STD_VIDEO_AV1_SKIP_MODE_FRAMES],
    pub coded_denom: u8,
    pub reserved2: [u8; 3],
    pub order_hints: [u8; STD_VIDEO_AV1_NUM_REF_FRAMES],
    pub expected_frame_id: [u32; STD_VIDEO_AV1_NUM_REF_FRAMES],
    pub p_tile_info: *const StdVideoAV1TileInfo,
    pub p_quantization: *const StdVideoAV1Quantization,
    pub p_segmentation: *const StdVideoAV1Segmentation,
    pub p_loop_filter: *const StdVideoAV1LoopFilter,
    pub p_cdef: *const StdVideoAV1CDEF,
    pub p_loop_restoration: *const StdVideoAV1LoopRestoration,
    pub p_global_motion: *const StdVideoAV1GlobalMotion,
    pub p_film_grain: *const StdVideoAV1FilmGrain,
}

/// Packed 32-bit flags for `StdVideoDecodeAV1ReferenceInfo` (`sizeof == 4`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoDecodeAV1ReferenceInfoFlags {
    pub bits: u32,
}

impl StdVideoDecodeAV1ReferenceInfoFlags {
    pub const DISABLE_FRAME_END_UPDATE_CDF: u32 = 1 << 0;
    pub const SEGMENTATION_ENABLED: u32 = 1 << 1;

    pub fn set(&mut self, bit: u32, on: bool) {
        if on {
            self.bits |= bit;
        } else {
            self.bits &= !bit;
        }
    }

    pub fn get(&self, bit: u32) -> bool {
        self.bits & bit != 0
    }
}

/// Reference frame metadata for an AV1 DPB slot (`StdVideoDecodeAV1ReferenceInfo`,
/// `sizeof == 16`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoDecodeAV1ReferenceInfo {
    pub flags: StdVideoDecodeAV1ReferenceInfoFlags,
    pub frame_type: u8,
    pub ref_frame_sign_bias: u8,
    pub order_hint: u8,
    pub saved_order_hints: [u8; STD_VIDEO_AV1_NUM_REF_FRAMES],
}

/// AV1 decode profile chained onto `VkVideoProfileInfoKHR::p_next` (`sizeof == 24` on 64-bit).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoDecodeAV1ProfileInfoKHR {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub std_profile: u32,
    pub film_grain_support: u32,
}

/// AV1 decode capabilities chained onto `VkVideoCapabilitiesKHR::p_next` (`sizeof == 24` on 64-bit).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoDecodeAV1CapabilitiesKHR {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub max_level: u32,
}

/// AV1 decode session parameters chained onto `VkVideoSessionParametersCreateInfoKHR::p_next`
/// (`sizeof == 24` on 64-bit).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoDecodeAV1SessionParametersCreateInfoKHR {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub p_std_sequence_header: *const StdVideoAV1SequenceHeader,
}

/// AV1 decode picture info chained onto `VkVideoDecodeInfoKHR::p_next` (`sizeof == 80` on 64-bit).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoDecodeAV1PictureInfoKHR {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub p_std_picture_info: *const StdVideoDecodeAV1PictureInfo,
    pub reference_name_slot_indices: [i32; VK_MAX_VIDEO_AV1_REFERENCES_PER_FRAME],
    pub frame_header_offset: u32,
    pub tile_count: u32,
    pub p_tile_offsets: *const u32,
    pub p_tile_sizes: *const u32,
}

/// AV1 DPB slot info chained onto `VkVideoReferenceSlotInfoKHR::p_next` (`sizeof == 24` on 64-bit).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoDecodeAV1DpbSlotInfoKHR {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub p_std_reference_info: *const StdVideoDecodeAV1ReferenceInfo,
}

// ---------------------------------------------------------------------------
// Bitstream reader & OBU splitting (AV1 §4.10 & §5.3)
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn byte_position(&self) -> usize {
        self.bit_pos / 8
    }

    fn byte_align(&mut self) -> Result<(), String> {
        let rem = self.bit_pos & 7;
        if rem != 0 {
            let skip = 8 - rem;
            if self.bit_pos + skip > self.data.len() * 8 {
                return Err("Truncated AV1 bitstream at byte alignment".into());
            }
            self.bit_pos += skip;
        }
        Ok(())
    }

    fn read(&mut self, bits: usize) -> Result<u32, String> {
        if bits == 0 {
            return Ok(0);
        }
        if bits > 32 || self.bit_pos + bits > self.data.len() * 8 {
            return Err("Truncated AV1 bitstream".into());
        }
        let mut out = 0u32;
        for _ in 0..bits {
            let byte = self.data[self.bit_pos >> 3];
            let shift = 7 - (self.bit_pos & 7);
            out = (out << 1) | u32::from((byte >> shift) & 1);
            self.bit_pos += 1;
        }
        Ok(out)
    }

    fn read_bool(&mut self) -> Result<bool, String> {
        Ok(self.read(1)? != 0)
    }

    fn read_su(&mut self, bits: usize) -> Result<i32, String> {
        if bits == 0 || bits > 32 {
            return Err("Invalid AV1 su() bit width".into());
        }
        let value = self.read(bits)?;
        let sign_mask = 1u32 << (bits - 1);
        if (value & sign_mask) != 0 {
            Ok((value as i32) - ((sign_mask as i32) << 1))
        } else {
            Ok(value as i32)
        }
    }

    fn read_uvlc(&mut self) -> Result<u32, String> {
        let mut leading_zeros = 0usize;
        loop {
            if self.read_bool()? {
                break;
            }
            leading_zeros += 1;
            if leading_zeros > 32 {
                return Err("Invalid AV1 uvlc".into());
            }
        }
        if leading_zeros >= 32 {
            return Ok(u32::MAX);
        }
        let val = self.read(leading_zeros)?;
        Ok(val.wrapping_add((1u32 << leading_zeros) - 1))
    }

    fn read_ns(&mut self, n: u32) -> Result<u32, String> {
        if n <= 1 {
            return Ok(0);
        }
        let w = (32 - n.leading_zeros()) as usize;
        let m = (1u32 << w) - n;
        let v = self.read(w - 1)?;
        if v < m {
            return Ok(v);
        }
        let extra = self.read(1)?;
        Ok((v << 1) - m + extra)
    }

    fn read_subexp(&mut self, num_syms: u32) -> Result<u32, String> {
        let mut i = 0u32;
        let mut mk = 0u32;
        loop {
            let b2 = if i != 0 { 3 + i - 1 } else { 3 };
            let a = 1u32 << b2;
            if num_syms <= mk + 3 * a {
                return Ok(self.read_ns(num_syms - mk)? + mk);
            }
            if self.read_bool()? {
                i += 1;
                mk += a;
            } else {
                return Ok(self.read(b2 as usize)? + mk);
            }
        }
    }

    fn read_unsigned_subexp_with_ref(&mut self, mx: u32, r: u32) -> Result<u32, String> {
        let v = self.read_subexp(mx)?;
        if (r << 1) <= mx {
            Ok(inverse_recenter(r, v))
        } else {
            Ok(mx - 1 - inverse_recenter(mx - 1 - r, v))
        }
    }

    fn read_signed_subexp_with_ref(&mut self, low: i32, high: i32, r: i32) -> Result<i32, String> {
        let mx = (high - low) as u32;
        let ref_u = (r - low).clamp(0, mx.saturating_sub(1) as i32) as u32;
        let x = self.read_unsigned_subexp_with_ref(mx, ref_u)? as i32;
        Ok(x + low)
    }
}

fn inverse_recenter(r: u32, v: u32) -> u32 {
    if v > 2 * r {
        v
    } else if (v & 1) != 0 {
        r - ((v + 1) >> 1)
    } else {
        r + (v >> 1)
    }
}

/// One Open Bitstream Unit slice extracted from a temporal unit.
#[derive(Clone, Copy, Debug)]
pub struct ObuSlice<'a> {
    pub obu_type: u8,
    pub temporal_id: u8,
    pub spatial_id: u8,
    pub raw: &'a [u8],
    pub payload: &'a [u8],
    pub payload_offset_in_raw: usize,
}

/// Split an AV1 OBU byte stream into individual OBUs per AV1 §5.3.1.
pub fn split_av1_obus(data: &[u8]) -> Result<Vec<ObuSlice<'_>>, String> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < data.len() {
        let start = off;
        let hdr = data[off];
        if (hdr & 0x80) != 0 {
            return Err("AV1 OBU forbidden bit is set".into());
        }
        let obu_type = (hdr >> 3) & 0x0F;
        let has_ext = (hdr & 0x04) != 0;
        let has_size = (hdr & 0x02) != 0;
        off += 1;
        let (temporal_id, spatial_id) = if has_ext {
            if off >= data.len() {
                return Err("Truncated AV1 OBU extension header".into());
            }
            let ext = data[off];
            off += 1;
            ((ext >> 5) & 0x07, (ext >> 3) & 0x03)
        } else {
            (0, 0)
        };
        let payload_start = if has_size {
            let mut size = 0usize;
            let mut shift = 0usize;
            let mut done = false;
            while off < data.len() && shift < 56 {
                let b = data[off];
                off += 1;
                size |= ((b & 0x7F) as usize) << shift;
                if (b & 0x80) == 0 {
                    done = true;
                    break;
                }
                shift += 7;
            }
            if !done || off.checked_add(size).map_or(true, |end| end > data.len()) {
                return Err("Truncated AV1 OBU payload".into());
            }
            let payload_start = off;
            off += size;
            payload_start
        } else {
            let payload_start = off;
            off = data.len();
            payload_start
        };
        out.push(ObuSlice {
            obu_type,
            temporal_id,
            spatial_id,
            raw: &data[start..off],
            payload: &data[payload_start..off],
            payload_offset_in_raw: payload_start - start,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Sequence Header Parser -> StdVideoAV1SequenceHeader + Decoder Model Info
// ---------------------------------------------------------------------------

/// Fallibly copy a byte slice into a new `Vec<u8>`.
fn try_clone_slice(bytes: &[u8], label: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(bytes.len()).map_err(|_| {
        format!(
            "Memory allocation failed for {label} ({} bytes)",
            bytes.len()
        )
    })?;
    out.extend_from_slice(bytes);
    Ok(out)
}

/// Fallibly append a byte slice onto an existing `Vec<u8>`.
fn try_extend_slice(dst: &mut Vec<u8>, src: &[u8], label: &str) -> Result<(), String> {
    dst.try_reserve(src.len()).map_err(|_| {
        format!(
            "Memory allocation failed while extending {label} by {} bytes",
            src.len()
        )
    })?;
    dst.extend_from_slice(src);
    Ok(())
}

/// Compute the 4x4 mode-info grid dimensions `(mi_cols, mi_rows)` with
/// overflow checks per AV1 §5.9.5 (`mi_cols = 2 * ((w + 7) >> 3)`).
pub fn checked_av1_mi_grid(width: u32, height: u32) -> Result<(usize, usize), String> {
    if width == 0 || height == 0 {
        return Err(format!("Invalid AV1 dimensions: {width}x{height}"));
    }
    let mi_cols = u64::from(width)
        .checked_add(7)
        .map(|v| (v >> 3) * 2)
        .ok_or_else(|| "AV1 frame width overflow".to_string())?;
    let mi_rows = u64::from(height)
        .checked_add(7)
        .map(|v| (v >> 3) * 2)
        .ok_or_else(|| "AV1 frame height overflow".to_string())?;
    if mi_cols > u64::from(u16::MAX) || mi_rows > u64::from(u16::MAX) {
        return Err(format!(
            "AV1 mode-info grid {mi_cols}x{mi_rows} exceeds tile-start u16 range"
        ));
    }
    let cols = usize::try_from(mi_cols).map_err(|_| "AV1 mi_cols exceeds usize".to_string())?;
    let rows = usize::try_from(mi_rows).map_err(|_| "AV1 mi_rows exceeds usize".to_string())?;
    let _ = cols
        .checked_mul(rows)
        .ok_or_else(|| "AV1 mode-info cell count overflow".to_string())?;
    Ok((cols, rows))
}

/// Estimate the peak CPU decode working-set bytes for one AV1 coded frame
/// (planes + tile buffers + per-MI metadata + loop filter/CDEF buffers) using
/// checked arithmetic so untrusted large headers never overflow or abort.
pub fn estimate_av1_frame_working_bytes(
    width: u32,
    height: u32,
    mono_chrome: bool,
) -> Result<u64, String> {
    estimate_av1_frame_working_bytes_with_subsampling(width, height, mono_chrome, true, true)
}

/// Estimate the peak CPU decode working-set bytes for one AV1 coded frame
/// accounting for actual chroma subsampling (`4:0:0`, `4:2:0`, `4:2:2`, `4:4:4`).
pub fn estimate_av1_frame_working_bytes_with_subsampling(
    width: u32,
    height: u32,
    mono_chrome: bool,
    subsampling_x: bool,
    subsampling_y: bool,
) -> Result<u64, String> {
    let (mi_cols, mi_rows) = checked_av1_mi_grid(width, height)?;
    let mi_cells = (mi_cols as u64)
        .checked_mul(mi_rows as u64)
        .ok_or_else(|| "AV1 mode-info area overflow".to_string())?;
    let coded_w = (mi_cols as u64)
        .checked_mul(4)
        .ok_or_else(|| "AV1 coded width overflow".to_string())?;
    let coded_h = (mi_rows as u64)
        .checked_mul(4)
        .ok_or_else(|| "AV1 coded height overflow".to_string())?;
    let luma_samples = coded_w
        .checked_mul(coded_h)
        .ok_or_else(|| "AV1 luma sample count overflow".to_string())?;
    // Y plane (2 bytes/sample) + optional U/V planes (each 2 bytes/sample at chroma resolution).
    let chroma_samples = if mono_chrome {
        0u64
    } else {
        let cw = if subsampling_x { coded_w >> 1 } else { coded_w };
        let ch = if subsampling_y { coded_h >> 1 } else { coded_h };
        cw.checked_mul(ch)
            .ok_or_else(|| "AV1 chroma sample count overflow".to_string())?
    };
    let plane_bytes = luma_samples
        .checked_mul(2)
        .and_then(|y| {
            chroma_samples
                .checked_mul(4)
                .and_then(|uv| y.checked_add(uv))
        })
        .ok_or_else(|| "AV1 plane byte count overflow".to_string())?;
    let total_plane_working = plane_bytes
        .checked_mul(3)
        .ok_or_else(|| "AV1 working plane memory overflow".to_string())?;
    // Per-MI tile + frame metadata (modes, skips, refs, MVs, palette colors, delta_lf, tx sizes)
    // is ~128 bytes per 4x4 MI cell across tile + frame assembly.
    let meta_bytes = mi_cells
        .checked_mul(128)
        .ok_or_else(|| "AV1 metadata working memory overflow".to_string())?;
    total_plane_working
        .checked_add(meta_bytes)
        .ok_or_else(|| "AV1 total working memory overflow".to_string())
}

/// Complete parsed AV1 sequence header ready for both `VK_KHR_video_decode_av1`
/// session creation and frame header parsing.
#[derive(Clone, Debug)]
pub struct Av1DecodeSequence {
    pub header: Av1SequenceHeader,
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub mono_chrome: bool,
    pub subsampling_x: bool,
    pub subsampling_y: bool,
    pub order_hint_bits: u8,
    pub decoder_model_info_present: bool,
    pub equal_picture_interval: bool,
    pub buffer_removal_time_length_minus_1: u8,
    pub frame_presentation_time_length_minus_1: u8,
    pub operating_point_idc: Vec<u16>,
    pub operating_point_decoder_model_present: Vec<bool>,
}

impl Av1DecodeSequence {
    pub fn num_planes(&self) -> usize {
        if self.mono_chrome {
            1
        } else {
            3
        }
    }

    pub fn id_len(&self) -> usize {
        usize::from(
            self.header
                .sequence_header
                .additional_frame_id_length_minus_1,
        ) + usize::from(self.header.sequence_header.delta_frame_id_length_minus_2)
            + 3
    }

    pub fn use_128x128_superblock(&self) -> bool {
        self.header
            .sequence_header
            .flags
            .get(StdVideoAV1SequenceHeaderFlags::USE_128X128_SUPERBLOCK)
    }

    pub fn enable_order_hint(&self) -> bool {
        self.header
            .sequence_header
            .flags
            .get(StdVideoAV1SequenceHeaderFlags::ENABLE_ORDER_HINT)
    }

    pub fn reduced_still_picture_header(&self) -> bool {
        self.header
            .sequence_header
            .flags
            .get(StdVideoAV1SequenceHeaderFlags::REDUCED_STILL_PICTURE_HEADER)
    }

    pub fn frame_id_numbers_present(&self) -> bool {
        self.header
            .sequence_header
            .flags
            .get(StdVideoAV1SequenceHeaderFlags::FRAME_ID_NUMBERS_PRESENT_FLAG)
    }

    /// Checked estimate of peak CPU decode working-set bytes for one frame of
    /// this sequence.
    pub fn estimated_decode_working_bytes(&self) -> Result<u64, String> {
        estimate_av1_frame_working_bytes_with_subsampling(
            self.width,
            self.height,
            self.mono_chrome,
            self.subsampling_x,
            self.subsampling_y,
        )
    }
}

/// Extract and parse the `OBU_SEQUENCE_HEADER` from an ISO/IEC 14496-15 /
/// AV1-ISOBMFF `av1C` configuration record.
pub fn parse_av1c_sequence_header(av1c: &[u8]) -> Result<Av1DecodeSequence, String> {
    if av1c.len() <= 4 || (av1c[0] & 0x80) == 0 || (av1c[0] & 0x7F) != 1 {
        return Err("Invalid av1C configuration record header".into());
    }
    parse_av1_sequence_header_for_decode(&av1c[4..])
}

/// Find and parse the first `OBU_SEQUENCE_HEADER` inside an AV1 OBU stream into
/// [`Av1DecodeSequence`] (populating full `StdVideoAV1SequenceHeader`,
/// `StdVideoAV1ColorConfig`, and `StdVideoAV1TimingInfo`).
pub fn parse_av1_sequence_header_for_decode(stream: &[u8]) -> Result<Av1DecodeSequence, String> {
    let obus = split_av1_obus(stream)?;
    let seq_obu = obus
        .into_iter()
        .find(|o| o.obu_type == OBU_SEQUENCE_HEADER)
        .ok_or_else(|| "AV1 stream carries no OBU_SEQUENCE_HEADER".to_string())?;
    parse_av1_sequence_payload(seq_obu.payload, seq_obu.raw)
}

fn parse_av1_sequence_payload(payload: &[u8], raw_obu: &[u8]) -> Result<Av1DecodeSequence, String> {
    let mut br = BitReader::new(payload);
    let seq_profile = br.read(3)?;
    if seq_profile > STD_VIDEO_AV1_PROFILE_PROFESSIONAL {
        return Err(format!("Unsupported AV1 seq_profile {seq_profile}"));
    }
    let still_picture = br.read_bool()?;
    let reduced_still_picture_header = br.read_bool()?;

    let mut flags = StdVideoAV1SequenceHeaderFlags::default();
    flags.set(StdVideoAV1SequenceHeaderFlags::STILL_PICTURE, still_picture);
    flags.set(
        StdVideoAV1SequenceHeaderFlags::REDUCED_STILL_PICTURE_HEADER,
        reduced_still_picture_header,
    );

    let mut timing_info = StdVideoAV1TimingInfo::default();
    let mut decoder_model_info_present = false;
    let mut equal_picture_interval = false;
    let mut buffer_delay_len = 0usize;
    let mut buffer_removal_time_length_minus_1 = 0u8;
    let mut frame_presentation_time_length_minus_1 = 0u8;
    let mut operating_point = StdVideoEncodeAV1OperatingPointInfo::default();
    let mut operating_point_idc = Vec::new();
    let mut operating_point_decoder_model_present = Vec::new();

    if reduced_still_picture_header {
        operating_point.seq_level_idx = br.read(5)? as u8;
        operating_point_idc.push(0);
        operating_point_decoder_model_present.push(false);
    } else {
        let timing_present = br.read_bool()?;
        flags.set(
            StdVideoAV1SequenceHeaderFlags::TIMING_INFO_PRESENT_FLAG,
            timing_present,
        );
        if timing_present {
            timing_info.num_units_in_display_tick = br.read(32)?;
            timing_info.time_scale = br.read(32)?;
            equal_picture_interval = br.read_bool()?;
            timing_info.flags.set(
                StdVideoAV1TimingInfoFlags::EQUAL_PICTURE_INTERVAL,
                equal_picture_interval,
            );
            if equal_picture_interval {
                timing_info.num_ticks_per_picture_minus_1 = br.read_uvlc()?;
            }
            decoder_model_info_present = br.read_bool()?;
            if decoder_model_info_present {
                buffer_delay_len = br.read(5)? as usize + 1;
                let _num_units_in_decoding_tick = br.read(32)?;
                buffer_removal_time_length_minus_1 = br.read(5)? as u8;
                frame_presentation_time_length_minus_1 = br.read(5)? as u8;
            }
        }
        let init_delay_present = br.read_bool()?;
        flags.set(
            StdVideoAV1SequenceHeaderFlags::INITIAL_DISPLAY_DELAY_PRESENT_FLAG,
            init_delay_present,
        );
        let op_cnt_minus_1 = br.read(5)?;
        for i in 0..=op_cnt_minus_1 {
            let idc = br.read(12)? as u16;
            let lvl = br.read(5)? as u8;
            let tier = if lvl > 7 { br.read(1)? as u8 } else { 0 };
            let mut op_flags = StdVideoEncodeAV1OperatingPointInfoFlags::default();
            let mut dec_delay = 0u32;
            let mut enc_delay = 0u32;
            let mut dm_for_op = false;
            if decoder_model_info_present {
                dm_for_op = br.read_bool()?;
                op_flags.set(
                    StdVideoEncodeAV1OperatingPointInfoFlags::DECODER_MODEL_PRESENT_FOR_THIS_OP,
                    dm_for_op,
                );
                if dm_for_op {
                    dec_delay = br.read(buffer_delay_len)?;
                    enc_delay = br.read(buffer_delay_len)?;
                    let low_delay = br.read_bool()?;
                    op_flags.set(
                        StdVideoEncodeAV1OperatingPointInfoFlags::LOW_DELAY_MODE_FLAG,
                        low_delay,
                    );
                }
            }
            let mut init_disp = 0u8;
            if init_delay_present {
                let disp_for_op = br.read_bool()?;
                op_flags.set(
                    StdVideoEncodeAV1OperatingPointInfoFlags::INITIAL_DISPLAY_DELAY_PRESENT_FOR_THIS_OP,
                    disp_for_op,
                );
                if disp_for_op {
                    init_disp = br.read(4)? as u8;
                }
            }
            operating_point_idc.push(idc);
            operating_point_decoder_model_present.push(dm_for_op);
            if i == 0 {
                operating_point = StdVideoEncodeAV1OperatingPointInfo {
                    flags: op_flags,
                    operating_point_idc: idc,
                    seq_level_idx: lvl,
                    seq_tier: tier,
                    decoder_buffer_delay: dec_delay,
                    encoder_buffer_delay: enc_delay,
                    initial_display_delay_minus_1: init_disp,
                };
            }
        }
    }

    let frame_width_bits_minus_1 = br.read(4)? as u8;
    let frame_height_bits_minus_1 = br.read(4)? as u8;
    let max_frame_width_minus_1 = br.read(usize::from(frame_width_bits_minus_1) + 1)? as u16;
    let max_frame_height_minus_1 = br.read(usize::from(frame_height_bits_minus_1) + 1)? as u16;

    let mut delta_frame_id_length_minus_2 = 0u8;
    let mut additional_frame_id_length_minus_1 = 0u8;
    if !reduced_still_picture_header {
        let frame_id_present = br.read_bool()?;
        flags.set(
            StdVideoAV1SequenceHeaderFlags::FRAME_ID_NUMBERS_PRESENT_FLAG,
            frame_id_present,
        );
        if frame_id_present {
            delta_frame_id_length_minus_2 = br.read(4)? as u8;
            additional_frame_id_length_minus_1 = br.read(3)? as u8;
        }
    }

    flags.set(
        StdVideoAV1SequenceHeaderFlags::USE_128X128_SUPERBLOCK,
        br.read_bool()?,
    );
    flags.set(
        StdVideoAV1SequenceHeaderFlags::ENABLE_FILTER_INTRA,
        br.read_bool()?,
    );
    flags.set(
        StdVideoAV1SequenceHeaderFlags::ENABLE_INTRA_EDGE_FILTER,
        br.read_bool()?,
    );

    let mut enable_order_hint = false;
    let mut order_hint_bits_minus_1 = 0u8;
    let mut seq_force_screen_content_tools = STD_VIDEO_AV1_SELECT_SCREEN_CONTENT_TOOLS;
    let mut seq_force_integer_mv = STD_VIDEO_AV1_SELECT_INTEGER_MV;

    if !reduced_still_picture_header {
        flags.set(
            StdVideoAV1SequenceHeaderFlags::ENABLE_INTERINTRA_COMPOUND,
            br.read_bool()?,
        );
        flags.set(
            StdVideoAV1SequenceHeaderFlags::ENABLE_MASKED_COMPOUND,
            br.read_bool()?,
        );
        flags.set(
            StdVideoAV1SequenceHeaderFlags::ENABLE_WARPED_MOTION,
            br.read_bool()?,
        );
        flags.set(
            StdVideoAV1SequenceHeaderFlags::ENABLE_DUAL_FILTER,
            br.read_bool()?,
        );
        enable_order_hint = br.read_bool()?;
        flags.set(
            StdVideoAV1SequenceHeaderFlags::ENABLE_ORDER_HINT,
            enable_order_hint,
        );
        if enable_order_hint {
            flags.set(
                StdVideoAV1SequenceHeaderFlags::ENABLE_JNT_COMP,
                br.read_bool()?,
            );
            flags.set(
                StdVideoAV1SequenceHeaderFlags::ENABLE_REF_FRAME_MVS,
                br.read_bool()?,
            );
        }
        let seq_choose_sct = br.read_bool()?;
        seq_force_screen_content_tools = if seq_choose_sct {
            STD_VIDEO_AV1_SELECT_SCREEN_CONTENT_TOOLS
        } else {
            br.read(1)? as u8
        };
        if seq_force_screen_content_tools > 0 {
            let seq_choose_int_mv = br.read_bool()?;
            seq_force_integer_mv = if seq_choose_int_mv {
                STD_VIDEO_AV1_SELECT_INTEGER_MV
            } else {
                br.read(1)? as u8
            };
        } else {
            seq_force_integer_mv = STD_VIDEO_AV1_SELECT_INTEGER_MV;
        }
        if enable_order_hint {
            order_hint_bits_minus_1 = br.read(3)? as u8;
        }
    }

    flags.set(
        StdVideoAV1SequenceHeaderFlags::ENABLE_SUPERRES,
        br.read_bool()?,
    );
    flags.set(StdVideoAV1SequenceHeaderFlags::ENABLE_CDEF, br.read_bool()?);
    flags.set(
        StdVideoAV1SequenceHeaderFlags::ENABLE_RESTORATION,
        br.read_bool()?,
    );

    // color_config() — AV1 §5.5.2
    let high_bitdepth = br.read_bool()?;
    let bit_depth = if seq_profile == STD_VIDEO_AV1_PROFILE_PROFESSIONAL && high_bitdepth {
        if br.read_bool()? {
            12
        } else {
            10
        }
    } else if high_bitdepth {
        10
    } else {
        8
    };
    let mono_chrome = if seq_profile == STD_VIDEO_AV1_PROFILE_HIGH {
        false
    } else {
        br.read_bool()?
    };
    let color_desc_present = br.read_bool()?;
    let (color_primaries, transfer_characteristics, matrix_coefficients) = if color_desc_present {
        (br.read(8)?, br.read(8)?, br.read(8)?)
    } else {
        (
            STD_VIDEO_AV1_COLOR_PRIMARIES_UNSPECIFIED,
            STD_VIDEO_AV1_TRANSFER_CHARACTERISTICS_UNSPECIFIED,
            STD_VIDEO_AV1_MATRIX_COEFFICIENTS_UNSPECIFIED,
        )
    };
    let mut color_flags = StdVideoAV1ColorConfigFlags::default();
    color_flags.set(StdVideoAV1ColorConfigFlags::MONO_CHROME, mono_chrome);
    color_flags.set(
        StdVideoAV1ColorConfigFlags::COLOR_DESCRIPTION_PRESENT_FLAG,
        color_desc_present,
    );
    let (color_range, subsampling_x, subsampling_y, chroma_sample_position, separate_uv_delta_q) =
        if mono_chrome {
            let cr = br.read_bool()?;
            (cr, 1u8, 1u8, 0u32, false)
        } else if color_primaries == 1 && transfer_characteristics == 13 && matrix_coefficients == 0
        {
            let sep = br.read_bool()?;
            (true, 0u8, 0u8, 0u32, sep)
        } else {
            let cr = br.read_bool()?;
            let (sx, sy) = if seq_profile == STD_VIDEO_AV1_PROFILE_MAIN {
                (1u8, 1u8)
            } else if seq_profile == STD_VIDEO_AV1_PROFILE_HIGH {
                (0u8, 0u8)
            } else if bit_depth == 12 {
                let sx = br.read(1)? as u8;
                let sy = if sx != 0 { br.read(1)? as u8 } else { 0 };
                (sx, sy)
            } else {
                (1u8, 0u8)
            };
            let csp = if sx != 0 && sy != 0 { br.read(2)? } else { 0 };
            let sep = br.read_bool()?;
            (cr, sx, sy, csp, sep)
        };
    color_flags.set(StdVideoAV1ColorConfigFlags::COLOR_RANGE, color_range);
    color_flags.set(
        StdVideoAV1ColorConfigFlags::SEPARATE_UV_DELTA_Q,
        separate_uv_delta_q,
    );
    let film_grain_params_present = br.read_bool()?;
    flags.set(
        StdVideoAV1SequenceHeaderFlags::FILM_GRAIN_PARAMS_PRESENT,
        film_grain_params_present,
    );

    let color_config = StdVideoAV1ColorConfig {
        flags: color_flags,
        bit_depth,
        subsampling_x,
        subsampling_y,
        reserved1: 0,
        color_primaries,
        transfer_characteristics,
        matrix_coefficients,
        chroma_sample_position,
    };
    let sequence_header = StdVideoAV1SequenceHeader {
        flags,
        seq_profile,
        frame_width_bits_minus_1,
        frame_height_bits_minus_1,
        max_frame_width_minus_1,
        max_frame_height_minus_1,
        delta_frame_id_length_minus_2,
        additional_frame_id_length_minus_1,
        order_hint_bits_minus_1,
        seq_force_integer_mv,
        seq_force_screen_content_tools,
        reserved1: [0; 5],
        p_color_config: null(),
        p_timing_info: null(),
    };
    let width = u32::from(max_frame_width_minus_1) + 1;
    let height = u32::from(max_frame_height_minus_1) + 1;
    let _ = checked_av1_mi_grid(width, height)?;
    let order_hint_bits = if enable_order_hint {
        order_hint_bits_minus_1 + 1
    } else {
        0
    };

    Ok(Av1DecodeSequence {
        header: Av1SequenceHeader {
            sequence_header,
            color_config,
            timing_info,
            operating_point,
            obu: try_clone_slice(raw_obu, "AV1 sequence header OBU")?,
        },
        width,
        height,
        bit_depth,
        mono_chrome,
        subsampling_x: subsampling_x != 0,
        subsampling_y: subsampling_y != 0,
        order_hint_bits,
        decoder_model_info_present,
        equal_picture_interval,
        buffer_removal_time_length_minus_1,
        frame_presentation_time_length_minus_1,
        operating_point_idc,
        operating_point_decoder_model_present,
    })
}

// ---------------------------------------------------------------------------
// Frame Header + Tile Group Parser + Reference State (AV1 §5.9, §5.11, §7.20)
// ---------------------------------------------------------------------------

const DEFAULT_LOOP_FILTER_REF_DELTAS: [i8; STD_VIDEO_AV1_TOTAL_REFS_PER_FRAME] =
    [1, 0, 0, 0, -1, 0, -1, -1];
const DEFAULT_LOOP_FILTER_MODE_DELTAS: [i8; STD_VIDEO_AV1_LOOP_FILTER_ADJUSTMENTS] = [0, 0];
const SEGMENTATION_FEATURE_BITS: [usize; STD_VIDEO_AV1_SEG_LVL_MAX] = [8, 6, 6, 6, 6, 3, 0, 0];
const SEGMENTATION_FEATURE_SIGNED: [bool; STD_VIDEO_AV1_SEG_LVL_MAX] =
    [true, true, true, true, true, false, false, false];
const SEGMENTATION_FEATURE_MAX: [i16; STD_VIDEO_AV1_SEG_LVL_MAX] = [255, 63, 63, 63, 63, 7, 0, 0];
const REMAP_LR_TYPE: [u32; 4] = [
    STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_NONE,
    STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_SWITCHABLE,
    STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_WIENER,
    STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_SGRPROJ,
];
const WARPEDMODEL_PREC_BITS: u32 = 16;

fn default_gm_params() -> [[i32; STD_VIDEO_AV1_GLOBAL_MOTION_PARAMS]; STD_VIDEO_AV1_NUM_REF_FRAMES]
{
    let mut out = [[0i32; STD_VIDEO_AV1_GLOBAL_MOTION_PARAMS]; STD_VIDEO_AV1_NUM_REF_FRAMES];
    for row in &mut out {
        row[2] = 1 << WARPEDMODEL_PREC_BITS;
        row[5] = 1 << WARPEDMODEL_PREC_BITS;
    }
    out
}

/// AV1 §5.9.3 signed order-hint distance.
pub fn av1_relative_dist(a: i32, b: i32, enable_order_hint: bool, order_hint_bits: u8) -> i32 {
    if !enable_order_hint || order_hint_bits == 0 {
        return 0;
    }
    let mut diff = a - b;
    let m = 1i32 << (order_hint_bits - 1);
    diff = (diff & (m - 1)) - (diff & m);
    diff
}

fn tile_log2(blk_size: u32, target: u32) -> u32 {
    let mut k = 0u32;
    while (blk_size << k) < target {
        k += 1;
    }
    k
}

/// Owned per-frame tile layout arrays referenced by `StdVideoAV1TileInfo`.
#[derive(Clone, Debug)]
pub struct Av1OwnedTileInfo {
    pub flags: StdVideoAV1TileInfoFlags,
    pub tile_cols: u8,
    pub tile_rows: u8,
    pub tile_cols_log2: u8,
    pub tile_rows_log2: u8,
    pub context_update_tile_id: u16,
    pub tile_size_bytes_minus_1: u8,
    pub mi_col_starts: [u16; STD_VIDEO_AV1_MAX_TILE_COLS + 1],
    pub mi_row_starts: [u16; STD_VIDEO_AV1_MAX_TILE_ROWS + 1],
    pub width_in_sbs_minus_1: [u16; STD_VIDEO_AV1_MAX_TILE_COLS],
    pub height_in_sbs_minus_1: [u16; STD_VIDEO_AV1_MAX_TILE_ROWS],
}

impl Av1OwnedTileInfo {
    /// Build a `StdVideoAV1TileInfo` pointing into `&self` (must not outlive `&self`).
    pub fn as_std(&self) -> StdVideoAV1TileInfo {
        StdVideoAV1TileInfo {
            flags: self.flags,
            tile_cols: self.tile_cols,
            tile_rows: self.tile_rows,
            context_update_tile_id: self.context_update_tile_id,
            tile_size_bytes_minus_1: self.tile_size_bytes_minus_1,
            reserved1: [0; 7],
            p_mi_col_starts: self.mi_col_starts.as_ptr(),
            p_mi_row_starts: self.mi_row_starts.as_ptr(),
            p_width_in_sbs_minus1: self.width_in_sbs_minus_1.as_ptr(),
            p_height_in_sbs_minus1: self.height_in_sbs_minus_1.as_ptr(),
        }
    }
}

/// Parsed AV1 coded picture header, parameter structs, tile spans, and
/// bitstream buffer slice ready for Vulkan Video AV1 or CPU tile decoding.
#[derive(Clone, Debug)]
pub struct Av1CodedFrame {
    pub flags: StdVideoDecodeAV1PictureInfoFlags,
    pub frame_type: u32,
    pub show_frame: bool,
    pub showable_frame: bool,
    pub current_frame_id: u32,
    pub order_hint: u8,
    pub primary_ref_frame: u8,
    pub refresh_frame_flags: u8,
    pub interpolation_filter: u32,
    pub tx_mode: u32,
    pub delta_q_res: u8,
    pub delta_lf_res: u8,
    pub skip_mode_frame: [u8; STD_VIDEO_AV1_SKIP_MODE_FRAMES],
    pub coded_denom: u8,
    pub order_hints: [u8; STD_VIDEO_AV1_NUM_REF_FRAMES],
    pub expected_frame_id: [u32; STD_VIDEO_AV1_NUM_REF_FRAMES],
    pub ref_frame_idx: [u8; STD_VIDEO_AV1_REFS_PER_FRAME],
    pub ref_frame_sign_bias: u8,
    pub frame_width: u32,
    pub frame_height: u32,
    pub upscaled_width: u32,
    pub render_width: u32,
    pub render_height: u32,
    pub mi_cols: u32,
    pub mi_rows: u32,
    pub coded_lossless: bool,
    pub all_lossless: bool,
    pub tile_info: Av1OwnedTileInfo,
    pub quantization: StdVideoAV1Quantization,
    pub segmentation: StdVideoAV1Segmentation,
    pub loop_filter: StdVideoAV1LoopFilter,
    pub cdef: StdVideoAV1CDEF,
    pub loop_restoration: StdVideoAV1LoopRestoration,
    pub global_motion: StdVideoAV1GlobalMotion,
    pub film_grain: StdVideoAV1FilmGrain,
    pub bitstream: Vec<u8>,
    pub frame_header_offset: u32,
    pub tile_offsets: Vec<u32>,
    pub tile_sizes: Vec<u32>,
}

impl Av1CodedFrame {
    /// True if this frame is an intra frame (`KEY_FRAME` or `INTRA_ONLY_FRAME`).
    pub fn is_intra(&self) -> bool {
        self.frame_type == STD_VIDEO_AV1_FRAME_TYPE_KEY
            || self.frame_type == STD_VIDEO_AV1_FRAME_TYPE_INTRA_ONLY
    }

    /// True if this frame resets all 8 AV1 reference slots (`KEY_FRAME` with `refresh_frame_flags == 0xFF`).
    pub fn is_keyframe_anchor(&self) -> bool {
        self.frame_type == STD_VIDEO_AV1_FRAME_TYPE_KEY && self.refresh_frame_flags == 0xFF
    }

    /// Build the `StdVideoDecodeAV1ReferenceInfo` describing this frame as a DPB reference.
    pub fn reference_info(&self) -> StdVideoDecodeAV1ReferenceInfo {
        let mut flags = StdVideoDecodeAV1ReferenceInfoFlags::default();
        flags.set(
            StdVideoDecodeAV1ReferenceInfoFlags::DISABLE_FRAME_END_UPDATE_CDF,
            self.flags
                .get(StdVideoDecodeAV1PictureInfoFlags::DISABLE_FRAME_END_UPDATE_CDF),
        );
        flags.set(
            StdVideoDecodeAV1ReferenceInfoFlags::SEGMENTATION_ENABLED,
            self.flags
                .get(StdVideoDecodeAV1PictureInfoFlags::SEGMENTATION_ENABLED),
        );
        StdVideoDecodeAV1ReferenceInfo {
            flags,
            frame_type: self.frame_type as u8,
            ref_frame_sign_bias: self.ref_frame_sign_bias,
            order_hint: self.order_hint,
            saved_order_hints: self.order_hints,
        }
    }

    /// Populate a `StdVideoDecodeAV1PictureInfo` pointing into `&self` and `&std_tile`.
    /// Both `&self` and `std_tile` must outlive the returned struct.
    pub fn std_picture_info(&self, std_tile: &StdVideoAV1TileInfo) -> StdVideoDecodeAV1PictureInfo {
        let grain_ptr = if self
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::APPLY_GRAIN)
        {
            &self.film_grain as *const StdVideoAV1FilmGrain
        } else {
            null()
        };
        StdVideoDecodeAV1PictureInfo {
            flags: self.flags,
            frame_type: self.frame_type,
            current_frame_id: self.current_frame_id,
            order_hint: self.order_hint,
            primary_ref_frame: self.primary_ref_frame,
            refresh_frame_flags: self.refresh_frame_flags,
            reserved1: 0,
            interpolation_filter: self.interpolation_filter,
            tx_mode: self.tx_mode,
            delta_q_res: self.delta_q_res,
            delta_lf_res: self.delta_lf_res,
            skip_mode_frame: self.skip_mode_frame,
            coded_denom: self.coded_denom,
            reserved2: [0; 3],
            order_hints: self.order_hints,
            expected_frame_id: self.expected_frame_id,
            p_tile_info: std_tile as *const StdVideoAV1TileInfo,
            p_quantization: &self.quantization,
            p_segmentation: &self.segmentation,
            p_loop_filter: &self.loop_filter,
            p_cdef: &self.cdef,
            p_loop_restoration: &self.loop_restoration,
            p_global_motion: &self.global_motion,
            p_film_grain: grain_ptr,
        }
    }
}

/// One frame unit extracted from an AV1 temporal unit.
#[derive(Clone, Debug)]
pub enum Av1ParsedFrame {
    /// A `show_existing_frame = 1` display directive pointing at reference buffer `0..8`.
    ShowExisting {
        frame_to_show_map_idx: usize,
        refresh_key_frame: bool,
    },
    /// A coded frame with its full header, Vulkan Video Std parameters, and tile spans.
    Coded(Box<Av1CodedFrame>),
}

/// Saved state for each of the 8 AV1 logical reference frame buffers (AV1 §7.20).
#[derive(Clone, Debug)]
pub struct Av1RefSlotState {
    pub valid: bool,
    pub frame_type: u8,
    pub order_hint: u8,
    pub frame_id: u32,
    pub width: u32,
    pub height: u32,
    pub upscaled_width: u32,
    pub render_width: u32,
    pub render_height: u32,
    pub ref_frame_sign_bias: u8,
    pub saved_order_hints: [u8; STD_VIDEO_AV1_NUM_REF_FRAMES],
    pub disable_frame_end_update_cdf: bool,
    pub segmentation_enabled: bool,
    pub segmentation: StdVideoAV1Segmentation,
    pub loop_filter_ref_deltas: [i8; STD_VIDEO_AV1_TOTAL_REFS_PER_FRAME],
    pub loop_filter_mode_deltas: [i8; STD_VIDEO_AV1_LOOP_FILTER_ADJUSTMENTS],
    pub gm_params: [[i32; STD_VIDEO_AV1_GLOBAL_MOTION_PARAMS]; STD_VIDEO_AV1_NUM_REF_FRAMES],
    pub film_grain: StdVideoAV1FilmGrain,
}

impl Default for Av1RefSlotState {
    fn default() -> Self {
        Self {
            valid: false,
            frame_type: STD_VIDEO_AV1_FRAME_TYPE_KEY as u8,
            order_hint: 0,
            frame_id: 0,
            width: 0,
            height: 0,
            upscaled_width: 0,
            render_width: 0,
            render_height: 0,
            ref_frame_sign_bias: 0,
            saved_order_hints: [0; STD_VIDEO_AV1_NUM_REF_FRAMES],
            disable_frame_end_update_cdf: false,
            segmentation_enabled: false,
            segmentation: StdVideoAV1Segmentation {
                feature_enabled: [0; STD_VIDEO_AV1_MAX_SEGMENTS],
                feature_data: [[0; STD_VIDEO_AV1_SEG_LVL_MAX]; STD_VIDEO_AV1_MAX_SEGMENTS],
            },
            loop_filter_ref_deltas: DEFAULT_LOOP_FILTER_REF_DELTAS,
            loop_filter_mode_deltas: DEFAULT_LOOP_FILTER_MODE_DELTAS,
            gm_params: default_gm_params(),
            film_grain: StdVideoAV1FilmGrain::default(),
        }
    }
}

/// Stateful AV1 OBU / frame-header / tile-group parser shared by both
/// `VK_KHR_video_decode_av1` and the pure-Rust CPU fallback decoder.
#[derive(Clone, Debug)]
pub struct Av1DecodeParser {
    seq: Av1DecodeSequence,
    refs: [Av1RefSlotState; STD_VIDEO_AV1_NUM_REF_FRAMES],
    prev_frame_id: u32,
}

impl Av1DecodeParser {
    pub fn new(seq: Av1DecodeSequence) -> Self {
        Self {
            seq,
            refs: std::array::from_fn(|_| Av1RefSlotState::default()),
            prev_frame_id: 0,
        }
    }

    pub fn sequence(&self) -> &Av1DecodeSequence {
        &self.seq
    }

    pub fn ref_slot(&self, idx: usize) -> Option<&Av1RefSlotState> {
        self.refs.get(idx)
    }

    /// Reset all 8 reference buffer slots (e.g. on seek or re-initialization).
    pub fn reset(&mut self) {
        self.refs = std::array::from_fn(|_| Av1RefSlotState::default());
        self.prev_frame_id = 0;
    }

    /// Parse all frames inside one AV1 temporal unit (handling `OBU_SEQUENCE_HEADER`,
    /// `OBU_FRAME`, `OBU_FRAME_HEADER` + `OBU_TILE_GROUP`s, and `show_existing_frame`).
    ///
    /// Reference slot state is updated in decode order as each frame in the
    /// temporal unit is parsed, matching AV1 §7.20.
    pub fn parse_temporal_unit(&mut self, data: &[u8]) -> Result<Vec<Av1ParsedFrame>, String> {
        let obus = split_av1_obus(data)?;
        let mut frames: Vec<Av1ParsedFrame> = Vec::new();
        let mut pending: Option<PendingFrame> = None;

        for obu in obus {
            match obu.obu_type {
                OBU_TEMPORAL_DELIMITER
                | OBU_METADATA
                | OBU_PADDING
                | OBU_REDUNDANT_FRAME_HEADER => {
                    continue;
                }
                OBU_SEQUENCE_HEADER => {
                    self.seq = parse_av1_sequence_payload(obu.payload, obu.raw)?;
                }
                OBU_FRAME_HEADER => {
                    if let Some(prev) = pending.take() {
                        let coded = self.finalize_pending_frame(prev)?;
                        self.commit_coded_frame(&coded);
                        frames.push(Av1ParsedFrame::Coded(Box::new(coded)));
                    }
                    match self.parse_frame_header_bytes(obu.payload, obu.raw, false)? {
                        ParsedHeaderOutcome::ShowExisting(idx) => {
                            let refresh_key = self.apply_show_existing(idx)?;
                            frames.push(Av1ParsedFrame::ShowExisting {
                                frame_to_show_map_idx: idx,
                                refresh_key_frame: refresh_key,
                            });
                        }
                        ParsedHeaderOutcome::Coded(p) => {
                            pending = Some(p);
                        }
                    }
                }
                OBU_TILE_GROUP => {
                    let Some(p) = pending.as_mut() else {
                        return Err(
                            "AV1 OBU_TILE_GROUP appeared without a preceding frame header".into(),
                        );
                    };
                    let base = p.frame.bitstream.len();
                    try_extend_slice(&mut p.frame.bitstream, obu.raw, "AV1 tile group bitstream")?;
                    let payload_base = base + obu.payload_offset_in_raw;
                    parse_tile_group_into(obu.payload, payload_base, &mut p.frame)?;
                    let expected_tiles = usize::from(p.frame.tile_info.tile_cols)
                        * usize::from(p.frame.tile_info.tile_rows);
                    if p.frame.tile_offsets.len() >= expected_tiles {
                        let done = pending.take().unwrap();
                        let coded = self.finalize_pending_frame(done)?;
                        self.commit_coded_frame(&coded);
                        frames.push(Av1ParsedFrame::Coded(Box::new(coded)));
                    }
                }
                OBU_FRAME => {
                    if let Some(prev) = pending.take() {
                        let coded = self.finalize_pending_frame(prev)?;
                        self.commit_coded_frame(&coded);
                        frames.push(Av1ParsedFrame::Coded(Box::new(coded)));
                    }
                    match self.parse_frame_header_bytes(obu.payload, obu.raw, true)? {
                        ParsedHeaderOutcome::ShowExisting(idx) => {
                            let refresh_key = self.apply_show_existing(idx)?;
                            frames.push(Av1ParsedFrame::ShowExisting {
                                frame_to_show_map_idx: idx,
                                refresh_key_frame: refresh_key,
                            });
                        }
                        ParsedHeaderOutcome::Coded(p) => {
                            let coded = self.finalize_pending_frame(p)?;
                            self.commit_coded_frame(&coded);
                            frames.push(Av1ParsedFrame::Coded(Box::new(coded)));
                        }
                    }
                }
                _ => {}
            }
        }

        if let Some(prev) = pending.take() {
            let coded = self.finalize_pending_frame(prev)?;
            self.commit_coded_frame(&coded);
            frames.push(Av1ParsedFrame::Coded(Box::new(coded)));
        }

        if frames.is_empty() {
            return Err("AV1 temporal unit carried no frame or show_existing_frame OBU".into());
        }
        Ok(frames)
    }

    fn finalize_pending_frame(&self, pending: PendingFrame) -> Result<Av1CodedFrame, String> {
        let expected_tiles = usize::from(pending.frame.tile_info.tile_cols)
            * usize::from(pending.frame.tile_info.tile_rows);
        if pending.frame.tile_offsets.is_empty()
            || pending.frame.tile_offsets.len() != expected_tiles
        {
            return Err(format!(
                "AV1 frame tile count mismatch: parsed {} tiles, expected {expected_tiles}",
                pending.frame.tile_offsets.len()
            ));
        }
        Ok(pending.frame)
    }

    fn apply_show_existing(&mut self, idx: usize) -> Result<bool, String> {
        if idx >= STD_VIDEO_AV1_NUM_REF_FRAMES || !self.refs[idx].valid {
            return Err(format!(
                "AV1 show_existing_frame references uninitialized slot {idx}"
            ));
        }
        let is_key = self.refs[idx].frame_type == STD_VIDEO_AV1_FRAME_TYPE_KEY as u8;
        if is_key {
            // AV1 §5.9.2 / §7.20: when show_existing_frame displays a KEY_FRAME,
            // refresh_frame_flags = 0xFF and all eight reference slots are refreshed
            // from frame_to_show_map_idx.
            let key_slot = self.refs[idx].clone();
            self.prev_frame_id = key_slot.frame_id;
            for slot in &mut self.refs {
                *slot = key_slot.clone();
            }
        }
        Ok(is_key)
    }

    fn commit_coded_frame(&mut self, frame: &Av1CodedFrame) {
        self.prev_frame_id = frame.current_frame_id;
        if frame.refresh_frame_flags == 0 {
            return;
        }
        let slot_state = Av1RefSlotState {
            valid: true,
            frame_type: frame.frame_type as u8,
            order_hint: frame.order_hint,
            frame_id: frame.current_frame_id,
            width: frame.frame_width,
            height: frame.frame_height,
            upscaled_width: frame.upscaled_width,
            render_width: frame.render_width,
            render_height: frame.render_height,
            ref_frame_sign_bias: frame.ref_frame_sign_bias,
            saved_order_hints: frame.order_hints,
            disable_frame_end_update_cdf: frame
                .flags
                .get(StdVideoDecodeAV1PictureInfoFlags::DISABLE_FRAME_END_UPDATE_CDF),
            segmentation_enabled: frame
                .flags
                .get(StdVideoDecodeAV1PictureInfoFlags::SEGMENTATION_ENABLED),
            segmentation: frame.segmentation,
            loop_filter_ref_deltas: frame.loop_filter.loop_filter_ref_deltas,
            loop_filter_mode_deltas: frame.loop_filter.loop_filter_mode_deltas,
            gm_params: frame.global_motion.gm_params,
            film_grain: frame.film_grain,
        };
        for i in 0..STD_VIDEO_AV1_NUM_REF_FRAMES {
            if (frame.refresh_frame_flags & (1u8 << i)) != 0 {
                self.refs[i] = slot_state.clone();
            }
        }
    }

    fn parse_frame_header_bytes(
        &mut self,
        payload: &[u8],
        raw_obu: &[u8],
        includes_tile_group: bool,
    ) -> Result<ParsedHeaderOutcome, String> {
        let mut br = BitReader::new(payload);
        let seq = &self.seq;
        let std_seq = &seq.header.sequence_header;
        let reduced = seq.reduced_still_picture_header();
        let enable_order_hint = seq.enable_order_hint();
        let order_hint_bits = seq.order_hint_bits;
        let id_len = seq.id_len();

        let mut flags = StdVideoDecodeAV1PictureInfoFlags::default();
        let frame_type: u32;
        let show_frame: bool;
        let showable_frame: bool;
        let error_resilient_mode: bool;
        let disable_cdf_update: bool;
        let allow_screen_content_tools: u8;
        let mut force_integer_mv: u8;
        let mut current_frame_id = 0u32;
        let frame_size_override_flag: bool;
        let order_hint: u8;
        let primary_ref_frame: u8;
        let refresh_frame_flags: u8;
        let mut allow_intrabc = false;
        let mut ref_frame_idx = [0u8; STD_VIDEO_AV1_REFS_PER_FRAME];
        let mut expected_frame_id = [0u32; STD_VIDEO_AV1_NUM_REF_FRAMES];
        let mut order_hints = [0u8; STD_VIDEO_AV1_NUM_REF_FRAMES];
        let mut ref_frame_sign_bias = 0u8;
        let mut interpolation_filter = STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP;
        let mut frame_width = seq.width;
        let mut frame_height = seq.height;
        let mut upscaled_width = seq.width;
        let mut coded_denom = 0u8;
        let mut render_width = seq.width;
        let mut render_height = seq.height;

        if reduced {
            frame_type = STD_VIDEO_AV1_FRAME_TYPE_KEY;
            show_frame = true;
            showable_frame = false;
            error_resilient_mode = false;
            disable_cdf_update = false;
            allow_screen_content_tools = 0;
            force_integer_mv = 1;
            frame_size_override_flag = false;
            order_hint = 0;
            primary_ref_frame = STD_VIDEO_AV1_PRIMARY_REF_NONE;
            refresh_frame_flags = 0xFF;
            let (fw, fh, uw, cd, use_sr) = read_frame_size(&mut br, seq, false)?;
            frame_width = fw;
            frame_height = fh;
            upscaled_width = uw;
            coded_denom = cd;
            flags.set(StdVideoDecodeAV1PictureInfoFlags::USE_SUPERRES, use_sr);
            let (rw, rh, diff) = read_render_size(&mut br, upscaled_width, frame_height)?;
            render_width = rw;
            render_height = rh;
            flags.set(
                StdVideoDecodeAV1PictureInfoFlags::RENDER_AND_FRAME_SIZE_DIFFERENT,
                diff,
            );
        } else {
            let show_existing_frame = br.read_bool()?;
            if show_existing_frame {
                let idx = br.read(3)? as usize;
                if seq.decoder_model_info_present && !seq.equal_picture_interval {
                    let _ = br.read(usize::from(seq.frame_presentation_time_length_minus_1) + 1)?;
                }
                if seq.frame_id_numbers_present() {
                    let _ = br.read(id_len)?;
                }
                return Ok(ParsedHeaderOutcome::ShowExisting(idx));
            }
            frame_type = br.read(2)?;
            let frame_is_intra = frame_type == STD_VIDEO_AV1_FRAME_TYPE_KEY
                || frame_type == STD_VIDEO_AV1_FRAME_TYPE_INTRA_ONLY;
            show_frame = br.read_bool()?;
            if show_frame && seq.decoder_model_info_present && !seq.equal_picture_interval {
                let _ = br.read(usize::from(seq.frame_presentation_time_length_minus_1) + 1)?;
            }
            showable_frame = if show_frame {
                frame_type != STD_VIDEO_AV1_FRAME_TYPE_KEY
            } else {
                br.read_bool()?
            };
            error_resilient_mode = if frame_type == STD_VIDEO_AV1_FRAME_TYPE_SWITCH
                || (frame_type == STD_VIDEO_AV1_FRAME_TYPE_KEY && show_frame)
            {
                true
            } else {
                br.read_bool()?
            };
            disable_cdf_update = br.read_bool()?;
            allow_screen_content_tools = if std_seq.seq_force_screen_content_tools
                == STD_VIDEO_AV1_SELECT_SCREEN_CONTENT_TOOLS
            {
                br.read(1)? as u8
            } else {
                std_seq.seq_force_screen_content_tools
            };
            force_integer_mv = if allow_screen_content_tools != 0 {
                if std_seq.seq_force_integer_mv == STD_VIDEO_AV1_SELECT_INTEGER_MV {
                    br.read(1)? as u8
                } else {
                    std_seq.seq_force_integer_mv
                }
            } else {
                0
            };
            if frame_is_intra {
                force_integer_mv = 1;
            }
            if seq.frame_id_numbers_present() {
                current_frame_id = br.read(id_len)?;
            }
            frame_size_override_flag = if frame_type == STD_VIDEO_AV1_FRAME_TYPE_SWITCH {
                true
            } else {
                br.read_bool()?
            };
            order_hint = if enable_order_hint {
                br.read(usize::from(order_hint_bits))? as u8
            } else {
                0
            };
            primary_ref_frame = if frame_is_intra || error_resilient_mode {
                STD_VIDEO_AV1_PRIMARY_REF_NONE
            } else {
                br.read(3)? as u8
            };
            if seq.decoder_model_info_present {
                let buf_rem_present = br.read_bool()?;
                flags.set(
                    StdVideoDecodeAV1PictureInfoFlags::BUFFER_REMOVAL_TIME_PRESENT_FLAG,
                    buf_rem_present,
                );
                if buf_rem_present {
                    let nbits = usize::from(seq.buffer_removal_time_length_minus_1) + 1;
                    for op in 0..seq.operating_point_decoder_model_present.len() {
                        if seq.operating_point_decoder_model_present[op] {
                            let _ = br.read(nbits)?;
                        }
                    }
                }
            }
            refresh_frame_flags = if frame_type == STD_VIDEO_AV1_FRAME_TYPE_SWITCH
                || (frame_type == STD_VIDEO_AV1_FRAME_TYPE_KEY && show_frame)
            {
                0xFF
            } else {
                br.read(8)? as u8
            };
            if (!frame_is_intra || refresh_frame_flags != 0xFF)
                && error_resilient_mode
                && enable_order_hint
            {
                for i in 0..STD_VIDEO_AV1_NUM_REF_FRAMES {
                    let roh = br.read(usize::from(order_hint_bits))? as u8;
                    if roh != self.refs[i].order_hint {
                        self.refs[i].valid = false;
                    }
                }
            }
            if frame_is_intra {
                let (fw, fh, uw, cd, use_sr) =
                    read_frame_size(&mut br, seq, frame_size_override_flag)?;
                frame_width = fw;
                frame_height = fh;
                upscaled_width = uw;
                coded_denom = cd;
                flags.set(StdVideoDecodeAV1PictureInfoFlags::USE_SUPERRES, use_sr);
                let (rw, rh, diff) = read_render_size(&mut br, upscaled_width, frame_height)?;
                render_width = rw;
                render_height = rh;
                flags.set(
                    StdVideoDecodeAV1PictureInfoFlags::RENDER_AND_FRAME_SIZE_DIFFERENT,
                    diff,
                );
                if allow_screen_content_tools != 0 && upscaled_width == frame_width {
                    allow_intrabc = br.read_bool()?;
                }
            } else {
                let short_sig = if !enable_order_hint {
                    false
                } else {
                    br.read_bool()?
                };
                flags.set(
                    StdVideoDecodeAV1PictureInfoFlags::FRAME_REFS_SHORT_SIGNALING,
                    short_sig,
                );
                if short_sig {
                    let last_idx = br.read(3)? as usize;
                    let gold_idx = br.read(3)? as usize;
                    ref_frame_idx = set_frame_refs(
                        last_idx,
                        gold_idx,
                        order_hint,
                        enable_order_hint,
                        order_hint_bits,
                        &self.refs,
                    );
                } else {
                    for slot in &mut ref_frame_idx {
                        *slot = br.read(3)? as u8;
                    }
                    if seq.frame_id_numbers_present() {
                        let delta_len = usize::from(std_seq.delta_frame_id_length_minus_2) + 2;
                        let id_mod = 1u32 << id_len;
                        for i in 0..STD_VIDEO_AV1_REFS_PER_FRAME {
                            let delta_minus_1 = br.read(delta_len)?;
                            expected_frame_id[i + 1] = (current_frame_id
                                .wrapping_add(id_mod)
                                .wrapping_sub(delta_minus_1)
                                .wrapping_sub(1))
                                & (id_mod - 1);
                        }
                    }
                }
                if frame_size_override_flag && !error_resilient_mode {
                    let mut found = false;
                    for &ridx in &ref_frame_idx {
                        if br.read_bool()? {
                            let r = &self.refs[usize::from(ridx)];
                            upscaled_width = r.upscaled_width.max(16);
                            frame_height = r.height.max(16);
                            render_width = r.render_width.max(16);
                            render_height = r.render_height.max(16);
                            let (fw, cd, use_sr) =
                                read_superres_params(&mut br, seq, upscaled_width)?;
                            frame_width = fw;
                            coded_denom = cd;
                            flags.set(StdVideoDecodeAV1PictureInfoFlags::USE_SUPERRES, use_sr);
                            flags.set(
                                StdVideoDecodeAV1PictureInfoFlags::RENDER_AND_FRAME_SIZE_DIFFERENT,
                                render_width != upscaled_width || render_height != frame_height,
                            );
                            found = true;
                            break;
                        }
                    }
                    if !found {
                        let (fw, fh, uw, cd, use_sr) =
                            read_frame_size(&mut br, seq, frame_size_override_flag)?;
                        frame_width = fw;
                        frame_height = fh;
                        upscaled_width = uw;
                        coded_denom = cd;
                        flags.set(StdVideoDecodeAV1PictureInfoFlags::USE_SUPERRES, use_sr);
                        let (rw, rh, diff) =
                            read_render_size(&mut br, upscaled_width, frame_height)?;
                        render_width = rw;
                        render_height = rh;
                        flags.set(
                            StdVideoDecodeAV1PictureInfoFlags::RENDER_AND_FRAME_SIZE_DIFFERENT,
                            diff,
                        );
                    }
                } else {
                    let (fw, fh, uw, cd, use_sr) =
                        read_frame_size(&mut br, seq, frame_size_override_flag)?;
                    frame_width = fw;
                    frame_height = fh;
                    upscaled_width = uw;
                    coded_denom = cd;
                    flags.set(StdVideoDecodeAV1PictureInfoFlags::USE_SUPERRES, use_sr);
                    let (rw, rh, diff) = read_render_size(&mut br, upscaled_width, frame_height)?;
                    render_width = rw;
                    render_height = rh;
                    flags.set(
                        StdVideoDecodeAV1PictureInfoFlags::RENDER_AND_FRAME_SIZE_DIFFERENT,
                        diff,
                    );
                }
                let allow_hp_mv = if force_integer_mv != 0 {
                    false
                } else {
                    br.read_bool()?
                };
                flags.set(
                    StdVideoDecodeAV1PictureInfoFlags::ALLOW_HIGH_PRECISION_MV,
                    allow_hp_mv,
                );
                let is_filter_switchable = br.read_bool()?;
                flags.set(
                    StdVideoDecodeAV1PictureInfoFlags::IS_FILTER_SWITCHABLE,
                    is_filter_switchable,
                );
                interpolation_filter = if is_filter_switchable {
                    STD_VIDEO_AV1_INTERPOLATION_FILTER_SWITCHABLE
                } else {
                    br.read(2)?
                };
                flags.set(
                    StdVideoDecodeAV1PictureInfoFlags::IS_MOTION_MODE_SWITCHABLE,
                    br.read_bool()?,
                );
                let use_ref_mvs = if error_resilient_mode
                    || !std_seq
                        .flags
                        .get(StdVideoAV1SequenceHeaderFlags::ENABLE_REF_FRAME_MVS)
                {
                    false
                } else {
                    br.read_bool()?
                };
                flags.set(
                    StdVideoDecodeAV1PictureInfoFlags::USE_REF_FRAME_MVS,
                    use_ref_mvs,
                );
            }
        }

        let frame_is_intra = frame_type == STD_VIDEO_AV1_FRAME_TYPE_KEY
            || frame_type == STD_VIDEO_AV1_FRAME_TYPE_INTRA_ONLY;

        flags.set(
            StdVideoDecodeAV1PictureInfoFlags::ERROR_RESILIENT_MODE,
            error_resilient_mode,
        );
        flags.set(
            StdVideoDecodeAV1PictureInfoFlags::DISABLE_CDF_UPDATE,
            disable_cdf_update,
        );
        flags.set(
            StdVideoDecodeAV1PictureInfoFlags::ALLOW_SCREEN_CONTENT_TOOLS,
            allow_screen_content_tools != 0,
        );
        flags.set(
            StdVideoDecodeAV1PictureInfoFlags::FORCE_INTEGER_MV,
            force_integer_mv != 0,
        );
        flags.set(
            StdVideoDecodeAV1PictureInfoFlags::FRAME_SIZE_OVERRIDE_FLAG,
            frame_size_override_flag,
        );
        flags.set(
            StdVideoDecodeAV1PictureInfoFlags::ALLOW_INTRABC,
            allow_intrabc,
        );

        // Compute OrderHints[1..8] and RefFrameSignBias per AV1 §6.8.2.
        if !frame_is_intra {
            for i in 0..STD_VIDEO_AV1_REFS_PER_FRAME {
                let ref_name = i + 1;
                let slot = usize::from(ref_frame_idx[i]);
                let hint = self.refs[slot].order_hint;
                order_hints[ref_name] = hint;
                if enable_order_hint
                    && av1_relative_dist(
                        i32::from(hint),
                        i32::from(order_hint),
                        enable_order_hint,
                        order_hint_bits,
                    ) > 0
                {
                    ref_frame_sign_bias |= 1u8 << ref_name;
                }
            }
        }

        let disable_frame_end_update_cdf = if reduced || disable_cdf_update {
            true
        } else {
            br.read_bool()?
        };
        flags.set(
            StdVideoDecodeAV1PictureInfoFlags::DISABLE_FRAME_END_UPDATE_CDF,
            disable_frame_end_update_cdf,
        );

        let mi_cols = 2 * ((frame_width + 7) >> 3);
        let mi_rows = 2 * ((frame_height + 7) >> 3);

        // tile_info() — AV1 §5.9.15
        let tile_info = read_tile_info(&mut br, mi_cols, mi_rows, seq.use_128x128_superblock())?;

        // quantization_params() — AV1 §5.9.12
        let quantization = read_quantization_params(
            &mut br,
            seq.num_planes(),
            seq.header
                .color_config
                .flags
                .get(StdVideoAV1ColorConfigFlags::SEPARATE_UV_DELTA_Q),
        )?;

        // segmentation_params() — AV1 §5.9.14
        let primary_ref_slot = if primary_ref_frame == STD_VIDEO_AV1_PRIMARY_REF_NONE {
            None
        } else {
            Some(&self.refs[usize::from(ref_frame_idx[usize::from(primary_ref_frame)])])
        };
        let (segmentation, seg_en, seg_map, seg_tmp, seg_data) =
            read_segmentation_params(&mut br, primary_ref_frame, primary_ref_slot)?;
        flags.set(
            StdVideoDecodeAV1PictureInfoFlags::SEGMENTATION_ENABLED,
            seg_en,
        );
        flags.set(
            StdVideoDecodeAV1PictureInfoFlags::SEGMENTATION_UPDATE_MAP,
            seg_map,
        );
        flags.set(
            StdVideoDecodeAV1PictureInfoFlags::SEGMENTATION_TEMPORAL_UPDATE,
            seg_tmp,
        );
        flags.set(
            StdVideoDecodeAV1PictureInfoFlags::SEGMENTATION_UPDATE_DATA,
            seg_data,
        );

        // delta_q_params() — AV1 §5.9.17
        let mut delta_q_present = false;
        let mut delta_q_res = 0u8;
        if quantization.base_q_idx > 0 {
            delta_q_present = br.read_bool()?;
            if delta_q_present {
                delta_q_res = br.read(2)? as u8;
            }
        }
        flags.set(
            StdVideoDecodeAV1PictureInfoFlags::DELTA_Q_PRESENT,
            delta_q_present,
        );

        // delta_lf_params() — AV1 §5.9.18
        let mut delta_lf_present = false;
        let mut delta_lf_res = 0u8;
        let mut delta_lf_multi = false;
        if delta_q_present && !allow_intrabc {
            delta_lf_present = br.read_bool()?;
            if delta_lf_present {
                delta_lf_res = br.read(2)? as u8;
                delta_lf_multi = br.read_bool()?;
            }
        }
        flags.set(
            StdVideoDecodeAV1PictureInfoFlags::DELTA_LF_PRESENT,
            delta_lf_present,
        );
        flags.set(
            StdVideoDecodeAV1PictureInfoFlags::DELTA_LF_MULTI,
            delta_lf_multi,
        );

        // CodedLossless / AllLossless — AV1 §5.9.12
        let coded_lossless = compute_coded_lossless(&quantization, seg_en, &segmentation);
        let all_lossless = coded_lossless && (frame_width == upscaled_width);

        // loop_filter_params() — AV1 §5.9.11
        let loop_filter = read_loop_filter_params(
            &mut br,
            coded_lossless || allow_intrabc,
            seq.num_planes(),
            primary_ref_slot,
        )?;

        // cdef_params() — AV1 §5.9.19
        let cdef = read_cdef_params(
            &mut br,
            coded_lossless
                || allow_intrabc
                || !std_seq
                    .flags
                    .get(StdVideoAV1SequenceHeaderFlags::ENABLE_CDEF),
            seq.num_planes(),
        )?;

        // lr_params() — AV1 §5.9.20
        let (loop_restoration, uses_lr, uses_chroma_lr) = read_lr_params(
            &mut br,
            all_lossless
                || allow_intrabc
                || !std_seq
                    .flags
                    .get(StdVideoAV1SequenceHeaderFlags::ENABLE_RESTORATION),
            seq.num_planes(),
            seq.use_128x128_superblock(),
            seq.subsampling_x,
            seq.subsampling_y,
        )?;
        flags.set(StdVideoDecodeAV1PictureInfoFlags::USES_LR, uses_lr);
        flags.set(
            StdVideoDecodeAV1PictureInfoFlags::USES_CHROMA_LR,
            uses_chroma_lr,
        );

        // read_tx_mode() — AV1 §5.9.21
        let tx_mode = if coded_lossless {
            STD_VIDEO_AV1_TX_MODE_ONLY_4X4
        } else if br.read_bool()? {
            STD_VIDEO_AV1_TX_MODE_SELECT
        } else {
            STD_VIDEO_AV1_TX_MODE_LARGEST
        };

        // frame_reference_mode() — AV1 §5.9.23
        let reference_select = if frame_is_intra {
            false
        } else {
            br.read_bool()?
        };
        flags.set(
            StdVideoDecodeAV1PictureInfoFlags::REFERENCE_SELECT,
            reference_select,
        );

        // skip_mode_params() — AV1 §5.9.22
        let (skip_mode_present, skip_mode_frame) = read_skip_mode_params(
            &mut br,
            frame_is_intra,
            reference_select,
            enable_order_hint,
            order_hint,
            order_hint_bits,
            &ref_frame_idx,
            &self.refs,
        )?;
        flags.set(
            StdVideoDecodeAV1PictureInfoFlags::SKIP_MODE_PRESENT,
            skip_mode_present,
        );

        // allow_warped_motion — AV1 §5.9.2
        let allow_warped_motion = if frame_is_intra
            || error_resilient_mode
            || !std_seq
                .flags
                .get(StdVideoAV1SequenceHeaderFlags::ENABLE_WARPED_MOTION)
        {
            false
        } else {
            br.read_bool()?
        };
        flags.set(
            StdVideoDecodeAV1PictureInfoFlags::ALLOW_WARPED_MOTION,
            allow_warped_motion,
        );

        let reduced_tx_set = br.read_bool()?;
        flags.set(
            StdVideoDecodeAV1PictureInfoFlags::REDUCED_TX_SET,
            reduced_tx_set,
        );

        // global_motion_params() — AV1 §5.9.24
        let prev_gm = primary_ref_slot
            .map(|r| r.gm_params)
            .unwrap_or_else(default_gm_params);
        let global_motion = read_global_motion_params(
            &mut br,
            frame_is_intra,
            flags.get(StdVideoDecodeAV1PictureInfoFlags::ALLOW_HIGH_PRECISION_MV),
            &prev_gm,
        )?;

        // film_grain_params() — AV1 §5.9.30
        let (film_grain, apply_grain) = read_film_grain_params(
            &mut br,
            std_seq
                .flags
                .get(StdVideoAV1SequenceHeaderFlags::FILM_GRAIN_PARAMS_PRESENT),
            show_frame,
            showable_frame,
            frame_type,
            seq.mono_chrome,
            &self.refs,
        )?;
        flags.set(StdVideoDecodeAV1PictureInfoFlags::APPLY_GRAIN, apply_grain);

        let mut frame = Av1CodedFrame {
            flags,
            frame_type,
            show_frame,
            showable_frame,
            current_frame_id,
            order_hint,
            primary_ref_frame,
            refresh_frame_flags,
            interpolation_filter,
            tx_mode,
            delta_q_res,
            delta_lf_res,
            skip_mode_frame,
            coded_denom,
            order_hints,
            expected_frame_id,
            ref_frame_idx,
            ref_frame_sign_bias,
            frame_width,
            frame_height,
            upscaled_width,
            render_width,
            render_height,
            mi_cols,
            mi_rows,
            coded_lossless,
            all_lossless,
            tile_info,
            quantization,
            segmentation,
            loop_filter,
            cdef,
            loop_restoration,
            global_motion,
            film_grain,
            bitstream: try_clone_slice(raw_obu, "AV1 frame bitstream")?,
            frame_header_offset: 0,
            tile_offsets: Vec::new(),
            tile_sizes: Vec::new(),
        };

        if includes_tile_group {
            br.byte_align()?;
            let tg_rel = br.byte_position();
            if tg_rel > payload.len() {
                return Err("AV1 OBU_FRAME header overran payload".into());
            }
            let payload_header_len = raw_obu.len() - payload.len();
            parse_tile_group_into(&payload[tg_rel..], payload_header_len + tg_rel, &mut frame)?;
        }

        Ok(ParsedHeaderOutcome::Coded(PendingFrame { frame }))
    }
}

struct PendingFrame {
    frame: Av1CodedFrame,
}

enum ParsedHeaderOutcome {
    ShowExisting(usize),
    Coded(PendingFrame),
}

fn read_superres_params(
    br: &mut BitReader<'_>,
    seq: &Av1DecodeSequence,
    upscaled_width: u32,
) -> Result<(u32, u8, bool), String> {
    let use_superres = if seq
        .header
        .sequence_header
        .flags
        .get(StdVideoAV1SequenceHeaderFlags::ENABLE_SUPERRES)
    {
        br.read_bool()?
    } else {
        false
    };
    if use_superres {
        let coded_denom = br.read(3)? as u8;
        let denom = u32::from(coded_denom) + 9;
        let frame_width = (upscaled_width * 8 + (denom / 2)) / denom;
        Ok((frame_width, coded_denom, true))
    } else {
        Ok((upscaled_width, 0, false))
    }
}

fn read_frame_size(
    br: &mut BitReader<'_>,
    seq: &Av1DecodeSequence,
    frame_size_override_flag: bool,
) -> Result<(u32, u32, u32, u8, bool), String> {
    let (upscaled_width, frame_height) = if frame_size_override_flag {
        let w_bits = usize::from(seq.header.sequence_header.frame_width_bits_minus_1) + 1;
        let h_bits = usize::from(seq.header.sequence_header.frame_height_bits_minus_1) + 1;
        let uw = br.read(w_bits)? + 1;
        let fh = br.read(h_bits)? + 1;
        if uw > seq.width || fh > seq.height {
            return Err(format!(
                "AV1 frame dimensions {uw}x{fh} exceed sequence header maximum {}x{}",
                seq.width, seq.height
            ));
        }
        (uw, fh)
    } else {
        (seq.width, seq.height)
    };
    let (frame_width, coded_denom, use_superres) = read_superres_params(br, seq, upscaled_width)?;
    let _ = checked_av1_mi_grid(frame_width, frame_height)?;
    Ok((
        frame_width,
        frame_height,
        upscaled_width,
        coded_denom,
        use_superres,
    ))
}

fn read_render_size(
    br: &mut BitReader<'_>,
    upscaled_width: u32,
    frame_height: u32,
) -> Result<(u32, u32, bool), String> {
    let diff = br.read_bool()?;
    if diff {
        let rw = br.read(16)? + 1;
        let rh = br.read(16)? + 1;
        Ok((rw, rh, true))
    } else {
        Ok((upscaled_width, frame_height, false))
    }
}

fn set_frame_refs(
    last_frame_idx: usize,
    gold_frame_idx: usize,
    order_hint: u8,
    enable_order_hint: bool,
    order_hint_bits: u8,
    refs: &[Av1RefSlotState; STD_VIDEO_AV1_NUM_REF_FRAMES],
) -> [u8; STD_VIDEO_AV1_REFS_PER_FRAME] {
    let mut out = [-1i8; STD_VIDEO_AV1_REFS_PER_FRAME];
    out[0] = last_frame_idx as i8; // LAST_FRAME
    out[3] = gold_frame_idx as i8; // GOLDEN_FRAME
    let mut used = [false; STD_VIDEO_AV1_NUM_REF_FRAMES];
    used[last_frame_idx] = true;
    used[gold_frame_idx] = true;

    let cur_oh = i32::from(order_hint);
    let mut shifted = [0i32; STD_VIDEO_AV1_NUM_REF_FRAMES];
    for i in 0..STD_VIDEO_AV1_NUM_REF_FRAMES {
        shifted[i] = cur_oh
            + av1_relative_dist(
                i32::from(refs[i].order_hint),
                cur_oh,
                enable_order_hint,
                order_hint_bits,
            );
    }
    let last_oh = shifted[last_frame_idx];
    let gold_oh = shifted[gold_frame_idx];

    let find_latest_backward = |used: &[bool; 8]| -> Option<usize> {
        let mut best: Option<(usize, i32)> = None;
        for i in 0..8 {
            if !used[i] && shifted[i] >= cur_oh && best.map_or(true, |(_, h)| shifted[i] >= h) {
                best = Some((i, shifted[i]));
            }
        }
        best.map(|(idx, _)| idx)
    };
    let find_earliest_backward = |used: &[bool; 8]| -> Option<usize> {
        let mut best: Option<(usize, i32)> = None;
        for i in 0..8 {
            if !used[i] && shifted[i] >= cur_oh && best.map_or(true, |(_, h)| shifted[i] < h) {
                best = Some((i, shifted[i]));
            }
        }
        best.map(|(idx, _)| idx)
    };
    let find_latest_forward = |used: &[bool; 8], limit: i32| -> Option<usize> {
        let mut best: Option<(usize, i32)> = None;
        for i in 0..8 {
            if !used[i] && shifted[i] < limit && best.map_or(true, |(_, h)| shifted[i] >= h) {
                best = Some((i, shifted[i]));
            }
        }
        best.map(|(idx, _)| idx)
    };

    if let Some(r) = find_latest_backward(&used) {
        out[6] = r as i8; // ALTREF_FRAME
        used[r] = true;
    }
    if let Some(r) = find_earliest_backward(&used) {
        out[4] = r as i8; // BWDREF_FRAME
        used[r] = true;
    }
    if let Some(r) = find_earliest_backward(&used) {
        out[5] = r as i8; // ALTREF2_FRAME
        used[r] = true;
    }
    // Order: LAST2 (1), LAST3 (2), BWDREF (4), ALTREF2 (5), ALTREF (6)
    // AV1 §7.8: find_latest_forward compares against curFrameHint (`cur_oh`), not lastOrderHint.
    for &idx in &[1usize, 2, 4, 5, 6] {
        if out[idx] < 0 {
            if let Some(r) = find_latest_forward(&used, cur_oh) {
                out[idx] = r as i8;
                used[r] = true;
            }
        }
    }
    let _ = (last_oh, gold_oh);
    let mut earliest = 0usize;
    for i in 1..8 {
        if shifted[i] < shifted[earliest] {
            earliest = i;
        }
    }
    let _ = gold_oh;
    let mut result = [0u8; STD_VIDEO_AV1_REFS_PER_FRAME];
    for i in 0..STD_VIDEO_AV1_REFS_PER_FRAME {
        result[i] = if out[i] < 0 {
            earliest as u8
        } else {
            out[i] as u8
        };
    }
    result
}

fn read_tile_info(
    br: &mut BitReader<'_>,
    mi_cols: u32,
    mi_rows: u32,
    use_128x128: bool,
) -> Result<Av1OwnedTileInfo, String> {
    let sb_shift = if use_128x128 { 5u32 } else { 4u32 };
    let sb_cols = (mi_cols + ((1 << sb_shift) - 1)) >> sb_shift;
    let sb_rows = (mi_rows + ((1 << sb_shift) - 1)) >> sb_shift;
    let sb_mi_size = 1u32 << sb_shift;
    let max_tile_width_sb = 4096u32 >> (sb_shift + 2);
    let max_tile_area_sb = (4096u32 * 2304u32) >> (2 * (sb_shift + 2));
    let min_log2_tile_cols = tile_log2(max_tile_width_sb, sb_cols);
    let max_log2_tile_cols = tile_log2(1, sb_cols.min(STD_VIDEO_AV1_MAX_TILE_COLS as u32));
    let max_log2_tile_rows = tile_log2(1, sb_rows.min(STD_VIDEO_AV1_MAX_TILE_ROWS as u32));
    let min_log2_tiles = min_log2_tile_cols.max(tile_log2(max_tile_area_sb, sb_rows * sb_cols));

    let uniform = br.read_bool()?;
    let mut flags = StdVideoAV1TileInfoFlags::default();
    flags.set(StdVideoAV1TileInfoFlags::UNIFORM_TILE_SPACING_FLAG, uniform);

    let mut mi_col_starts = [0u16; STD_VIDEO_AV1_MAX_TILE_COLS + 1];
    let mut mi_row_starts = [0u16; STD_VIDEO_AV1_MAX_TILE_ROWS + 1];
    let mut width_in_sbs_minus_1 = [0u16; STD_VIDEO_AV1_MAX_TILE_COLS];
    let mut height_in_sbs_minus_1 = [0u16; STD_VIDEO_AV1_MAX_TILE_ROWS];

    let (tile_cols, tile_rows, tile_cols_log2, tile_rows_log2);
    if uniform {
        let mut cols_log2 = min_log2_tile_cols;
        while cols_log2 < max_log2_tile_cols {
            if br.read_bool()? {
                cols_log2 += 1;
            } else {
                break;
            }
        }
        let tile_width_sb = (sb_cols + (1 << cols_log2) - 1) >> cols_log2;
        let mut i = 0usize;
        let mut start_sb = 0u32;
        while start_sb < sb_cols {
            if i >= STD_VIDEO_AV1_MAX_TILE_COLS {
                return Err("AV1 tile column count exceeds 64".into());
            }
            mi_col_starts[i] = (start_sb * sb_mi_size) as u16;
            let w_sb = tile_width_sb.min(sb_cols - start_sb);
            width_in_sbs_minus_1[i] = (w_sb.saturating_sub(1)) as u16;
            start_sb += tile_width_sb;
            i += 1;
        }
        mi_col_starts[i] = mi_cols as u16;
        tile_cols = i;
        tile_cols_log2 = cols_log2;

        let min_log2_tile_rows = min_log2_tiles.saturating_sub(cols_log2);
        let mut rows_log2 = min_log2_tile_rows;
        while rows_log2 < max_log2_tile_rows {
            if br.read_bool()? {
                rows_log2 += 1;
            } else {
                break;
            }
        }
        let tile_height_sb = (sb_rows + (1 << rows_log2) - 1) >> rows_log2;
        let mut j = 0usize;
        let mut start_row = 0u32;
        while start_row < sb_rows {
            if j >= STD_VIDEO_AV1_MAX_TILE_ROWS {
                return Err("AV1 tile row count exceeds 64".into());
            }
            mi_row_starts[j] = (start_row * sb_mi_size) as u16;
            let h_sb = tile_height_sb.min(sb_rows - start_row);
            height_in_sbs_minus_1[j] = (h_sb.saturating_sub(1)) as u16;
            start_row += tile_height_sb;
            j += 1;
        }
        mi_row_starts[j] = mi_rows as u16;
        tile_rows = j;
        tile_rows_log2 = rows_log2;
    } else {
        let mut widest_tile_sb = 0u32;
        let mut start_sb = 0u32;
        let mut i = 0usize;
        while start_sb < sb_cols {
            if i >= STD_VIDEO_AV1_MAX_TILE_COLS {
                return Err("AV1 non-uniform tile columns exceed 64".into());
            }
            mi_col_starts[i] = (start_sb * sb_mi_size) as u16;
            let max_width = (sb_cols - start_sb).min(max_tile_width_sb);
            let width_sb = br.read_ns(max_width)? + 1;
            width_in_sbs_minus_1[i] = (width_sb - 1) as u16;
            widest_tile_sb = widest_tile_sb.max(width_sb);
            start_sb += width_sb;
            i += 1;
        }
        mi_col_starts[i] = mi_cols as u16;
        tile_cols = i;
        tile_cols_log2 = tile_log2(1, tile_cols as u32);

        let max_tile_height_sb = if min_log2_tiles > 0 {
            let max_area = (sb_rows * sb_cols) >> (min_log2_tiles + 1);
            (max_area / widest_tile_sb.max(1)).max(1)
        } else {
            max_tile_area_sb / widest_tile_sb.max(1)
        };
        let mut start_row = 0u32;
        let mut j = 0usize;
        while start_row < sb_rows {
            if j >= STD_VIDEO_AV1_MAX_TILE_ROWS {
                return Err("AV1 non-uniform tile rows exceed 64".into());
            }
            mi_row_starts[j] = (start_row * sb_mi_size) as u16;
            let max_height = (sb_rows - start_row).min(max_tile_height_sb.max(1));
            let height_sb = br.read_ns(max_height)? + 1;
            height_in_sbs_minus_1[j] = (height_sb - 1) as u16;
            start_row += height_sb;
            j += 1;
        }
        mi_row_starts[j] = mi_rows as u16;
        tile_rows = j;
        tile_rows_log2 = tile_log2(1, tile_rows as u32);
    }

    let (context_update_tile_id, tile_size_bytes_minus_1) =
        if tile_cols_log2 > 0 || tile_rows_log2 > 0 {
            let ctx_id = br.read((tile_cols_log2 + tile_rows_log2) as usize)? as u16;
            let tsb = br.read(2)? as u8;
            (ctx_id, tsb)
        } else {
            (0, 0)
        };

    Ok(Av1OwnedTileInfo {
        flags,
        tile_cols: tile_cols as u8,
        tile_rows: tile_rows as u8,
        tile_cols_log2: tile_cols_log2 as u8,
        tile_rows_log2: tile_rows_log2 as u8,
        context_update_tile_id,
        tile_size_bytes_minus_1,
        mi_col_starts,
        mi_row_starts,
        width_in_sbs_minus_1,
        height_in_sbs_minus_1,
    })
}

fn read_delta_q(br: &mut BitReader<'_>) -> Result<i8, String> {
    if br.read_bool()? {
        Ok(br.read_su(7)? as i8)
    } else {
        Ok(0)
    }
}

fn read_quantization_params(
    br: &mut BitReader<'_>,
    num_planes: usize,
    separate_uv_delta_q: bool,
) -> Result<StdVideoAV1Quantization, String> {
    let base_q_idx = br.read(8)? as u8;
    let delta_qy_dc = read_delta_q(br)?;
    let mut diff_uv_delta = false;
    let (delta_qu_dc, delta_qu_ac, delta_qv_dc, delta_qv_ac) = if num_planes > 1 {
        if separate_uv_delta_q {
            diff_uv_delta = br.read_bool()?;
        }
        let u_dc = read_delta_q(br)?;
        let u_ac = read_delta_q(br)?;
        if diff_uv_delta {
            (u_dc, u_ac, read_delta_q(br)?, read_delta_q(br)?)
        } else {
            (u_dc, u_ac, u_dc, u_ac)
        }
    } else {
        (0, 0, 0, 0)
    };
    let using_qmatrix = br.read_bool()?;
    let (qm_y, qm_u, qm_v) = if using_qmatrix {
        let y = br.read(4)? as u8;
        let u = br.read(4)? as u8;
        let v = if separate_uv_delta_q {
            br.read(4)? as u8
        } else {
            u
        };
        (y, u, v)
    } else {
        (0, 0, 0)
    };
    let mut flags = StdVideoAV1QuantizationFlags::default();
    flags.set(StdVideoAV1QuantizationFlags::USING_QMATRIX, using_qmatrix);
    flags.set(StdVideoAV1QuantizationFlags::DIFF_UV_DELTA, diff_uv_delta);
    Ok(StdVideoAV1Quantization {
        flags,
        base_q_idx,
        delta_qy_dc,
        delta_qu_dc,
        delta_qu_ac,
        delta_qv_dc,
        delta_qv_ac,
        qm_y,
        qm_u,
        qm_v,
    })
}

fn read_segmentation_params(
    br: &mut BitReader<'_>,
    primary_ref_frame: u8,
    primary_ref_slot: Option<&Av1RefSlotState>,
) -> Result<(StdVideoAV1Segmentation, bool, bool, bool, bool), String> {
    let mut seg = StdVideoAV1Segmentation {
        feature_enabled: [0; STD_VIDEO_AV1_MAX_SEGMENTS],
        feature_data: [[0; STD_VIDEO_AV1_SEG_LVL_MAX]; STD_VIDEO_AV1_MAX_SEGMENTS],
    };
    let enabled = br.read_bool()?;
    if !enabled {
        return Ok((seg, false, false, false, false));
    }
    let (update_map, temporal_update, update_data) =
        if primary_ref_frame == STD_VIDEO_AV1_PRIMARY_REF_NONE {
            (true, false, true)
        } else {
            let um = br.read_bool()?;
            let tu = if um { br.read_bool()? } else { false };
            let ud = br.read_bool()?;
            (um, tu, ud)
        };
    if update_data {
        for i in 0..STD_VIDEO_AV1_MAX_SEGMENTS {
            for j in 0..STD_VIDEO_AV1_SEG_LVL_MAX {
                if br.read_bool()? {
                    seg.feature_enabled[i] |= 1u8 << j;
                    let bits = SEGMENTATION_FEATURE_BITS[j];
                    let limit = SEGMENTATION_FEATURE_MAX[j];
                    let value = if SEGMENTATION_FEATURE_SIGNED[j] {
                        (br.read_su(1 + bits)? as i16).clamp(-limit, limit)
                    } else if bits > 0 {
                        (br.read(bits)? as i16).clamp(0, limit)
                    } else {
                        0
                    };
                    seg.feature_data[i][j] = value;
                }
            }
        }
    } else if let Some(prev) = primary_ref_slot {
        seg = prev.segmentation;
    }
    Ok((seg, true, update_map, temporal_update, update_data))
}

fn compute_coded_lossless(
    q: &StdVideoAV1Quantization,
    seg_enabled: bool,
    seg: &StdVideoAV1Segmentation,
) -> bool {
    for seg_id in 0..STD_VIDEO_AV1_MAX_SEGMENTS {
        let mut qindex = i32::from(q.base_q_idx);
        if seg_enabled && (seg.feature_enabled[seg_id] & 1) != 0 {
            qindex = (qindex + i32::from(seg.feature_data[seg_id][0])).clamp(0, 255);
        }
        let lossless = qindex == 0
            && q.delta_qy_dc == 0
            && q.delta_qu_ac == 0
            && q.delta_qu_dc == 0
            && q.delta_qv_ac == 0
            && q.delta_qv_dc == 0;
        if !lossless {
            return false;
        }
    }
    true
}

fn read_loop_filter_params(
    br: &mut BitReader<'_>,
    skip_lf: bool,
    num_planes: usize,
    primary_ref_slot: Option<&Av1RefSlotState>,
) -> Result<StdVideoAV1LoopFilter, String> {
    let mut lf = StdVideoAV1LoopFilter {
        flags: StdVideoAV1LoopFilterFlags::default(),
        loop_filter_level: [0; 4],
        loop_filter_sharpness: 0,
        update_ref_delta: 0,
        loop_filter_ref_deltas: primary_ref_slot
            .map(|r| r.loop_filter_ref_deltas)
            .unwrap_or(DEFAULT_LOOP_FILTER_REF_DELTAS),
        update_mode_delta: 0,
        loop_filter_mode_deltas: primary_ref_slot
            .map(|r| r.loop_filter_mode_deltas)
            .unwrap_or(DEFAULT_LOOP_FILTER_MODE_DELTAS),
    };
    if skip_lf {
        return Ok(lf);
    }
    lf.loop_filter_level[0] = br.read(6)? as u8;
    lf.loop_filter_level[1] = br.read(6)? as u8;
    if num_planes > 1 && (lf.loop_filter_level[0] != 0 || lf.loop_filter_level[1] != 0) {
        lf.loop_filter_level[2] = br.read(6)? as u8;
        lf.loop_filter_level[3] = br.read(6)? as u8;
    }
    lf.loop_filter_sharpness = br.read(3)? as u8;
    let delta_enabled = br.read_bool()?;
    lf.flags.set(
        StdVideoAV1LoopFilterFlags::LOOP_FILTER_DELTA_ENABLED,
        delta_enabled,
    );
    if delta_enabled {
        let delta_update = br.read_bool()?;
        lf.flags.set(
            StdVideoAV1LoopFilterFlags::LOOP_FILTER_DELTA_UPDATE,
            delta_update,
        );
        if delta_update {
            for i in 0..STD_VIDEO_AV1_TOTAL_REFS_PER_FRAME {
                if br.read_bool()? {
                    lf.update_ref_delta |= 1u8 << i;
                    lf.loop_filter_ref_deltas[i] = br.read_su(7)? as i8;
                }
            }
            for i in 0..STD_VIDEO_AV1_LOOP_FILTER_ADJUSTMENTS {
                if br.read_bool()? {
                    lf.update_mode_delta |= 1u8 << i;
                    lf.loop_filter_mode_deltas[i] = br.read_su(7)? as i8;
                }
            }
        }
    }
    Ok(lf)
}

fn read_cdef_params(
    br: &mut BitReader<'_>,
    skip_cdef: bool,
    num_planes: usize,
) -> Result<StdVideoAV1CDEF, String> {
    let mut cdef = StdVideoAV1CDEF::default();
    if skip_cdef {
        return Ok(cdef);
    }
    cdef.cdef_damping_minus_3 = br.read(2)? as u8;
    cdef.cdef_bits = br.read(2)? as u8;
    let count = (1usize << cdef.cdef_bits).min(STD_VIDEO_AV1_MAX_CDEF_FILTER_STRENGTHS);
    for i in 0..count {
        cdef.cdef_y_pri_strength[i] = br.read(4)? as u8;
        cdef.cdef_y_sec_strength[i] = br.read(2)? as u8;
        if num_planes > 1 {
            cdef.cdef_uv_pri_strength[i] = br.read(4)? as u8;
            cdef.cdef_uv_sec_strength[i] = br.read(2)? as u8;
        }
    }
    Ok(cdef)
}

fn read_lr_params(
    br: &mut BitReader<'_>,
    skip_lr: bool,
    num_planes: usize,
    use_128x128: bool,
    subsampling_x: bool,
    subsampling_y: bool,
) -> Result<(StdVideoAV1LoopRestoration, bool, bool), String> {
    let mut lr = StdVideoAV1LoopRestoration {
        frame_restoration_type: [STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_NONE;
            STD_VIDEO_AV1_MAX_NUM_PLANES],
        loop_restoration_size: [3; STD_VIDEO_AV1_MAX_NUM_PLANES],
    };
    if skip_lr {
        return Ok((lr, false, false));
    }
    let mut uses_lr = false;
    let mut uses_chroma_lr = false;
    for i in 0..num_planes.min(STD_VIDEO_AV1_MAX_NUM_PLANES) {
        let code = br.read(2)? as usize;
        let t = REMAP_LR_TYPE[code];
        lr.frame_restoration_type[i] = t;
        if t != STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_NONE {
            uses_lr = true;
            if i > 0 {
                uses_chroma_lr = true;
            }
        }
    }
    if uses_lr {
        let mut lr_unit_shift = if use_128x128 {
            br.read(1)? + 1
        } else {
            let s = br.read(1)?;
            if s != 0 {
                s + br.read(1)?
            } else {
                0
            }
        };
        // Per Vulkan `av1_decode.adoc`: LoopRestorationSize[plane] = log2(size) - 5.
        // AV1 §6.10.15 size = 1 << (6 + lr_unit_shift), so log2(size) - 5 = 1 + lr_unit_shift.
        lr_unit_shift = lr_unit_shift.min(2);
        let y_lr_size = (1 + lr_unit_shift) as u16;
        let lr_uv_shift = if subsampling_x && subsampling_y && uses_chroma_lr {
            br.read(1)? as u16
        } else {
            0
        };
        let uv_lr_size = y_lr_size.saturating_sub(lr_uv_shift);
        lr.loop_restoration_size[0] = y_lr_size;
        if num_planes > 1 {
            lr.loop_restoration_size[1] = uv_lr_size;
            lr.loop_restoration_size[2] = uv_lr_size;
        }
    }
    Ok((lr, uses_lr, uses_chroma_lr))
}

#[allow(clippy::too_many_arguments)]
fn read_skip_mode_params(
    br: &mut BitReader<'_>,
    frame_is_intra: bool,
    reference_select: bool,
    enable_order_hint: bool,
    order_hint: u8,
    order_hint_bits: u8,
    ref_frame_idx: &[u8; STD_VIDEO_AV1_REFS_PER_FRAME],
    refs: &[Av1RefSlotState; STD_VIDEO_AV1_NUM_REF_FRAMES],
) -> Result<(bool, [u8; STD_VIDEO_AV1_SKIP_MODE_FRAMES]), String> {
    if frame_is_intra || !reference_select || !enable_order_hint {
        return Ok((false, [0, 0]));
    }
    let cur = i32::from(order_hint);
    let mut forward_idx: Option<(usize, i32)> = None;
    let mut backward_idx: Option<(usize, i32)> = None;
    for i in 0..STD_VIDEO_AV1_REFS_PER_FRAME {
        let ref_hint = i32::from(refs[usize::from(ref_frame_idx[i])].order_hint);
        let d = av1_relative_dist(ref_hint, cur, enable_order_hint, order_hint_bits);
        if d < 0 {
            if forward_idx.map_or(true, |(_, bh)| {
                av1_relative_dist(ref_hint, bh, enable_order_hint, order_hint_bits) > 0
            }) {
                forward_idx = Some((i, ref_hint));
            }
        } else if d > 0 {
            if backward_idx.map_or(true, |(_, bh)| {
                av1_relative_dist(ref_hint, bh, enable_order_hint, order_hint_bits) < 0
            }) {
                backward_idx = Some((i, ref_hint));
            }
        }
    }
    let pair = match (forward_idx, backward_idx) {
        (Some((f, _)), Some((b, _))) => {
            let a = (f + 1) as u8;
            let c = (b + 1) as u8;
            Some([a.min(c), a.max(c)])
        }
        (Some((f1, h1)), None) => {
            let mut second: Option<(usize, i32)> = None;
            for i in 0..STD_VIDEO_AV1_REFS_PER_FRAME {
                let ref_hint = i32::from(refs[usize::from(ref_frame_idx[i])].order_hint);
                if av1_relative_dist(ref_hint, h1, enable_order_hint, order_hint_bits) < 0 {
                    if second.map_or(true, |(_, bh)| {
                        av1_relative_dist(ref_hint, bh, enable_order_hint, order_hint_bits) > 0
                    }) {
                        second = Some((i, ref_hint));
                    }
                }
            }
            second.map(|(f2, _)| {
                let a = (f1 + 1) as u8;
                let b = (f2 + 1) as u8;
                [a.min(b), a.max(b)]
            })
        }
        _ => None,
    };
    let Some(frames) = pair else {
        return Ok((false, [0, 0]));
    };
    let present = br.read_bool()?;
    Ok((present, if present { frames } else { [0, 0] }))
}

fn read_global_motion_params(
    br: &mut BitReader<'_>,
    frame_is_intra: bool,
    allow_high_precision_mv: bool,
    prev_gm_params: &[[i32; STD_VIDEO_AV1_GLOBAL_MOTION_PARAMS]; STD_VIDEO_AV1_NUM_REF_FRAMES],
) -> Result<StdVideoAV1GlobalMotion, String> {
    let mut gm = StdVideoAV1GlobalMotion {
        gm_type: [AV1_GM_IDENTITY; STD_VIDEO_AV1_NUM_REF_FRAMES],
        gm_params: default_gm_params(),
    };
    if frame_is_intra {
        return Ok(gm);
    }
    for ref_idx in 1..STD_VIDEO_AV1_NUM_REF_FRAMES {
        let gm_type = if !br.read_bool()? {
            AV1_GM_IDENTITY
        } else if br.read_bool()? {
            AV1_GM_ROTZOOM
        } else if br.read_bool()? {
            AV1_GM_TRANSLATION
        } else {
            AV1_GM_AFFINE
        };
        gm.gm_type[ref_idx] = gm_type;
        if gm_type >= AV1_GM_ROTZOOM {
            gm.gm_params[ref_idx][2] = read_global_param(
                br,
                gm_type,
                2,
                allow_high_precision_mv,
                prev_gm_params[ref_idx][2],
            )?;
            gm.gm_params[ref_idx][3] = read_global_param(
                br,
                gm_type,
                3,
                allow_high_precision_mv,
                prev_gm_params[ref_idx][3],
            )?;
            if gm_type == AV1_GM_AFFINE {
                gm.gm_params[ref_idx][4] = read_global_param(
                    br,
                    gm_type,
                    4,
                    allow_high_precision_mv,
                    prev_gm_params[ref_idx][4],
                )?;
                gm.gm_params[ref_idx][5] = read_global_param(
                    br,
                    gm_type,
                    5,
                    allow_high_precision_mv,
                    prev_gm_params[ref_idx][5],
                )?;
            } else {
                gm.gm_params[ref_idx][4] = -gm.gm_params[ref_idx][3];
                gm.gm_params[ref_idx][5] = gm.gm_params[ref_idx][2];
            }
        }
        if gm_type >= AV1_GM_TRANSLATION {
            gm.gm_params[ref_idx][0] = read_global_param(
                br,
                gm_type,
                0,
                allow_high_precision_mv,
                prev_gm_params[ref_idx][0],
            )?;
            gm.gm_params[ref_idx][1] = read_global_param(
                br,
                gm_type,
                1,
                allow_high_precision_mv,
                prev_gm_params[ref_idx][1],
            )?;
        }
    }
    Ok(gm)
}

fn read_global_param(
    br: &mut BitReader<'_>,
    gm_type: u8,
    idx: usize,
    allow_high_precision_mv: bool,
    prev: i32,
) -> Result<i32, String> {
    let (abs_bits, prec_bits) = if idx < 2 {
        if gm_type == AV1_GM_TRANSLATION {
            let hp = u32::from(!allow_high_precision_mv);
            (9 - hp, 3 - hp)
        } else {
            (12, 6)
        }
    } else {
        (12, 15)
    };
    let prec_diff = WARPEDMODEL_PREC_BITS - prec_bits;
    let round = if idx % 3 == 2 {
        1i32 << WARPEDMODEL_PREC_BITS
    } else {
        0
    };
    let sub = if idx % 3 == 2 { 1i32 << prec_bits } else { 0 };
    let mx = 1i32 << abs_bits;
    let r = (prev >> prec_diff) - sub;
    let decoded = br.read_signed_subexp_with_ref(-mx, mx + 1, r)?;
    Ok((decoded << prec_diff) + round)
}

fn read_film_grain_params(
    br: &mut BitReader<'_>,
    film_grain_params_present: bool,
    show_frame: bool,
    showable_frame: bool,
    frame_type: u32,
    mono_chrome: bool,
    refs: &[Av1RefSlotState; STD_VIDEO_AV1_NUM_REF_FRAMES],
) -> Result<(StdVideoAV1FilmGrain, bool), String> {
    if !film_grain_params_present || (!show_frame && !showable_frame) {
        return Ok((StdVideoAV1FilmGrain::default(), false));
    }
    let apply_grain = br.read_bool()?;
    if !apply_grain {
        return Ok((StdVideoAV1FilmGrain::default(), false));
    }
    let grain_seed = br.read(16)? as u16;
    let update_grain = if frame_type == STD_VIDEO_AV1_FRAME_TYPE_INTER {
        br.read_bool()?
    } else {
        true
    };
    if !update_grain {
        let ref_idx = br.read(3)? as usize;
        let mut fg = refs[ref_idx].film_grain;
        fg.grain_seed = grain_seed;
        fg.film_grain_params_ref_idx = ref_idx as u8;
        fg.flags.set(StdVideoAV1FilmGrainFlags::UPDATE_GRAIN, false);
        return Ok((fg, true));
    }
    let mut fg = StdVideoAV1FilmGrain {
        grain_seed,
        ..StdVideoAV1FilmGrain::default()
    };
    fg.flags.set(StdVideoAV1FilmGrainFlags::UPDATE_GRAIN, true);
    let num_y_points = br.read(4)? as usize;
    if num_y_points > STD_VIDEO_AV1_MAX_NUM_Y_POINTS {
        return Err(format!("AV1 film grain num_y_points {num_y_points} > 14"));
    }
    fg.num_y_points = num_y_points as u8;
    for i in 0..num_y_points {
        fg.point_y_value[i] = br.read(8)? as u8;
        fg.point_y_scaling[i] = br.read(8)? as u8;
    }
    let chroma_scaling_from_luma = if mono_chrome { false } else { br.read_bool()? };
    fg.flags.set(
        StdVideoAV1FilmGrainFlags::CHROMA_SCALING_FROM_LUMA,
        chroma_scaling_from_luma,
    );
    if !mono_chrome && !chroma_scaling_from_luma {
        let num_cb_points = br.read(4)? as usize;
        if num_cb_points > STD_VIDEO_AV1_MAX_NUM_CB_POINTS {
            return Err(format!("AV1 film grain num_cb_points {num_cb_points} > 10"));
        }
        fg.num_cb_points = num_cb_points as u8;
        for i in 0..num_cb_points {
            fg.point_cb_value[i] = br.read(8)? as u8;
            fg.point_cb_scaling[i] = br.read(8)? as u8;
        }
        let num_cr_points = br.read(4)? as usize;
        if num_cr_points > STD_VIDEO_AV1_MAX_NUM_CR_POINTS {
            return Err(format!("AV1 film grain num_cr_points {num_cr_points} > 10"));
        }
        fg.num_cr_points = num_cr_points as u8;
        for i in 0..num_cr_points {
            fg.point_cr_value[i] = br.read(8)? as u8;
            fg.point_cr_scaling[i] = br.read(8)? as u8;
        }
    }
    fg.grain_scaling_minus_8 = br.read(2)? as u8;
    fg.ar_coeff_lag = br.read(2)? as u8;
    let num_pos_luma = (2 * usize::from(fg.ar_coeff_lag) * (usize::from(fg.ar_coeff_lag) + 1))
        .min(STD_VIDEO_AV1_MAX_NUM_POS_LUMA);
    let num_pos_chroma = if num_y_points > 0 {
        (num_pos_luma + 1).min(STD_VIDEO_AV1_MAX_NUM_POS_CHROMA)
    } else {
        num_pos_luma
    };
    if num_y_points > 0 {
        for i in 0..num_pos_luma {
            fg.ar_coeffs_y_plus_128[i] = (br.read(8)? as u8) as i8;
        }
    }
    if chroma_scaling_from_luma || fg.num_cb_points > 0 {
        for i in 0..num_pos_chroma {
            fg.ar_coeffs_cb_plus_128[i] = (br.read(8)? as u8) as i8;
        }
    }
    if chroma_scaling_from_luma || fg.num_cr_points > 0 {
        for i in 0..num_pos_chroma {
            fg.ar_coeffs_cr_plus_128[i] = (br.read(8)? as u8) as i8;
        }
    }
    fg.ar_coeff_shift_minus_6 = br.read(2)? as u8;
    fg.grain_scale_shift = br.read(2)? as u8;
    if fg.num_cb_points > 0 {
        fg.cb_mult = br.read(8)? as u8;
        fg.cb_luma_mult = br.read(8)? as u8;
        fg.cb_offset = br.read(9)? as u16;
    }
    if fg.num_cr_points > 0 {
        fg.cr_mult = br.read(8)? as u8;
        fg.cr_luma_mult = br.read(8)? as u8;
        fg.cr_offset = br.read(9)? as u16;
    }
    fg.flags
        .set(StdVideoAV1FilmGrainFlags::OVERLAP_FLAG, br.read_bool()?);
    fg.flags.set(
        StdVideoAV1FilmGrainFlags::CLIP_TO_RESTRICTED_RANGE,
        br.read_bool()?,
    );
    Ok((fg, true))
}

/// Parse an AV1 §5.11.1 `tile_group_obu()` payload and append every tile's
/// `(offset, size)` within `frame.bitstream`.
fn parse_tile_group_into(
    tg_payload: &[u8],
    base_offset_in_bitstream: usize,
    frame: &mut Av1CodedFrame,
) -> Result<(), String> {
    let num_tiles = usize::from(frame.tile_info.tile_cols) * usize::from(frame.tile_info.tile_rows);
    if num_tiles == 0 {
        return Err("AV1 frame has zero tiles".into());
    }
    let mut br = BitReader::new(tg_payload);
    let tile_start_and_end_present = if num_tiles > 1 {
        br.read_bool()?
    } else {
        false
    };
    let (tg_start, tg_end) = if num_tiles == 1 || !tile_start_and_end_present {
        (0usize, num_tiles - 1)
    } else {
        let tile_bits =
            usize::from(frame.tile_info.tile_cols_log2 + frame.tile_info.tile_rows_log2);
        let s = br.read(tile_bits)? as usize;
        let e = br.read(tile_bits)? as usize;
        if s > e || e >= num_tiles {
            return Err(format!(
                "Invalid AV1 tile group range {s}..={e} (num_tiles={num_tiles})"
            ));
        }
        (s, e)
    };
    br.byte_align()?;
    let mut pos = br.byte_position();
    let size_bytes = usize::from(frame.tile_info.tile_size_bytes_minus_1) + 1;

    for tile_num in tg_start..=tg_end {
        let is_last = tile_num == tg_end;
        let tile_size = if is_last {
            if pos > tg_payload.len() {
                return Err("Truncated final AV1 tile".into());
            }
            tg_payload.len() - pos
        } else {
            if pos + size_bytes > tg_payload.len() {
                return Err("Truncated AV1 tile_size_minus_1 field".into());
            }
            let mut val = 0usize;
            for b in 0..size_bytes {
                val |= usize::from(tg_payload[pos + b]) << (b * 8);
            }
            pos += size_bytes;
            val + 1
        };
        if pos + tile_size > tg_payload.len() {
            return Err(format!(
                "AV1 tile {tile_num} size ({tile_size}) exceeds tile group payload"
            ));
        }
        let abs_offset = u32::try_from(base_offset_in_bitstream + pos)
            .map_err(|_| "AV1 tile offset exceeds u32".to_string())?;
        let size_u32 =
            u32::try_from(tile_size).map_err(|_| "AV1 tile size exceeds u32".to_string())?;
        frame.tile_offsets.push(abs_offset);
        frame.tile_sizes.push(size_u32);
        pos += tile_size;
    }
    Ok(())
}

/// Return true if an AV1 OBU temporal unit starts with a self-contained random
/// access keyframe (`KEY_FRAME` with `show_existing_frame == 0` and
/// `refresh_frame_flags == 0xFF`).
pub fn av1_sample_is_keyframe_anchor(sample: &[u8], seq: &Av1DecodeSequence) -> bool {
    let mut parser = Av1DecodeParser::new(seq.clone());
    let Ok(frames) = parser.parse_temporal_unit(sample) else {
        return false;
    };
    matches!(
        frames.first(),
        Some(Av1ParsedFrame::Coded(frame)) if frame.is_keyframe_anchor()
    )
}

/// Minimum Vulkan Video DPB slots required for lossless AV1 hardware decode:
/// all 8 AV1 logical reference buffers (`STD_VIDEO_AV1_NUM_REF_FRAMES`) plus
/// 1 distinct reconstruction setup slot so no active logical reference is ever
/// overwritten while decoding a new frame.
pub const AV1_MIN_REQUIRED_DPB_SLOTS: usize = STD_VIDEO_AV1_NUM_REF_FRAMES + 1;

/// Minimum simultaneous active reference pictures required for AV1 hardware
/// decode (`LAST_FRAME` through `ALTREF_FRAME`).
pub const AV1_MIN_REQUIRED_ACTIVE_REFS: usize = STD_VIDEO_AV1_REFS_PER_FRAME;

/// Validate that a Vulkan Video physical device advertises sufficient DPB slot
/// and active-reference capacity for AV1 hardware decode.
///
/// Returns `(max_dpb_slots, max_active_refs)` for `VkVideoSessionKHR`, or an
/// error so device selection skips undersized devices and falls back cleanly
/// to the CPU AV1 decoder instead of clamping below AV1's 8-reference pool.
pub fn validate_av1_decode_device_capacity(
    device_name: &str,
    device_max_dpb_slots: u32,
    device_max_active_refs: u32,
) -> Result<(usize, usize), String> {
    if (device_max_dpb_slots as usize) < AV1_MIN_REQUIRED_DPB_SLOTS
        || (device_max_active_refs as usize) < AV1_MIN_REQUIRED_ACTIVE_REFS
    {
        return Err(format!(
            "{device_name}: insufficient Vulkan Video AV1 decode capacity \
             (max_dpb_slots={device_max_dpb_slots}, max_active_reference_pictures={device_max_active_refs}; \
             requires at least {AV1_MIN_REQUIRED_DPB_SLOTS} DPB slots and {AV1_MIN_REQUIRED_ACTIVE_REFS} active references); \
             falling back to CPU decoder"
        ));
    }
    Ok((AV1_MIN_REQUIRED_DPB_SLOTS, AV1_MIN_REQUIRED_ACTIVE_REFS))
}

/// Resolved Vulkan Video DPB bindings for one coded AV1 frame prior to
/// submitting `vkCmdDecodeVideoKHR`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Av1PreparedFrameDpb {
    pub setup_slot_idx: usize,
    pub reference_name_slot_indices: [i32; VK_MAX_VIDEO_AV1_REFERENCES_PER_FRAME],
    pub unique_ref_slots: Vec<(usize, StdVideoDecodeAV1ReferenceInfo, (u32, u32))>,
}

/// Platform-independent AV1 Vulkan DPB slot allocator and logical-to-physical
/// reference map.
///
/// Enforces three safety invariants:
/// 1. `setup_slot_idx` never aliases any DPB slot read by the current frame
///    (`unique_ref_slots`) and never overwrites a DPB slot still needed by any
///    surviving logical AV1 reference (`0..8`).
/// 2. If the device/session DPB or active-reference capacity is insufficient to
///    satisfy a frame without aliasing or evicting a surviving reference,
///    `prepare_coded_frame` returns `Err` so the caller falls back cleanly to
///    the CPU decoder.
/// 3. Whenever a DPB slot is overwritten in `commit_coded_frame`, any stale
///    logical reference that previously pointed at that slot is detached (and
///    marked evicted if not refreshed by the current frame), and stale metadata
///    on unreferenced slots is cleared.
#[derive(Clone, Debug)]
pub struct Av1VulkanDpbTracker<P> {
    dpb_slot_count: usize,
    max_active_refs: usize,
    next_dpb_cursor: usize,
    ref_dpb_map: [Option<usize>; STD_VIDEO_AV1_NUM_REF_FRAMES],
    evicted_refs: [bool; STD_VIDEO_AV1_NUM_REF_FRAMES],
    slot_ref_info: Vec<Option<StdVideoDecodeAV1ReferenceInfo>>,
    slot_cached_pic: Vec<Option<P>>,
    slot_extent: Vec<(u32, u32)>,
}

impl<P> Av1VulkanDpbTracker<P> {
    /// Construct a fresh DPB tracker for a session with `dpb_slot_count` DPB
    /// slots and `max_active_refs` simultaneous active reference pictures.
    pub fn new(
        dpb_slot_count: usize,
        max_active_refs: usize,
        default_extent: (u32, u32),
    ) -> Result<Self, String> {
        if dpb_slot_count == 0 {
            return Err("AV1 Vulkan DPB tracker requires at least 1 DPB slot".into());
        }
        Ok(Self {
            dpb_slot_count,
            max_active_refs,
            next_dpb_cursor: 0,
            ref_dpb_map: [None; STD_VIDEO_AV1_NUM_REF_FRAMES],
            evicted_refs: [false; STD_VIDEO_AV1_NUM_REF_FRAMES],
            slot_ref_info: vec![None; dpb_slot_count],
            slot_cached_pic: (0..dpb_slot_count).map(|_| None).collect(),
            slot_extent: vec![default_extent; dpb_slot_count],
        })
    }

    /// Number of physical Vulkan DPB slots managed by this tracker.
    pub fn dpb_slot_count(&self) -> usize {
        self.dpb_slot_count
    }

    /// Active logical-to-physical reference map (`0..8` -> `Option<dpb_slot>`).
    pub fn ref_dpb_map(&self) -> &[Option<usize>; STD_VIDEO_AV1_NUM_REF_FRAMES] {
        &self.ref_dpb_map
    }

    /// Per-slot stored AV1 reference metadata, if live.
    pub fn slot_ref_info(&self, slot: usize) -> Option<&StdVideoDecodeAV1ReferenceInfo> {
        self.slot_ref_info.get(slot).and_then(|info| info.as_ref())
    }

    /// Per-slot cached decoded picture (DISTINCT mode), if live.
    pub fn slot_cached_pic(&self, slot: usize) -> Option<&P> {
        self.slot_cached_pic.get(slot).and_then(|pic| pic.as_ref())
    }

    /// Clear all logical references and per-slot metadata in lockstep with a
    /// Vulkan Video session reset (`VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR`).
    pub fn reset(&mut self) {
        self.next_dpb_cursor = 0;
        self.ref_dpb_map = [None; STD_VIDEO_AV1_NUM_REF_FRAMES];
        self.evicted_refs = [false; STD_VIDEO_AV1_NUM_REF_FRAMES];
        for info in &mut self.slot_ref_info {
            *info = None;
        }
        for pic in &mut self.slot_cached_pic {
            *pic = None;
        }
    }

    /// Pick a physical Vulkan DPB slot for the current frame that neither
    /// aliases any slot in `used_by_current` nor overwrites any surviving
    /// logical AV1 reference (a logical slot `r` whose bit in
    /// `refresh_frame_flags` is `0`).
    fn pick_setup_slot(
        &mut self,
        used_by_current: &[usize],
        refresh_frame_flags: u8,
    ) -> Result<usize, String> {
        let count = self.dpb_slot_count;
        // Pass 1: prefer a DPB slot unreferenced by all 8 AV1 logical slots
        // and not read by the current frame (guaranteed to exist when count >= 9).
        for offset in 0..count {
            let candidate = (self.next_dpb_cursor + offset) % count;
            if !self.ref_dpb_map.contains(&Some(candidate)) && !used_by_current.contains(&candidate)
            {
                self.next_dpb_cursor = (candidate + 1) % count;
                return Ok(candidate);
            }
        }
        // Pass 2: if all slots are mapped (only possible when count <= 8), a
        // slot may be reused ONLY if the current frame does not read it AND
        // every logical reference currently pointing at it is being refreshed
        // by this frame (so no surviving logical reference is overwritten).
        for offset in 0..count {
            let candidate = (self.next_dpb_cursor + offset) % count;
            if used_by_current.contains(&candidate) {
                continue;
            }
            let overwrites_surviving_ref =
                self.ref_dpb_map.iter().enumerate().any(|(r, mapped)| {
                    *mapped == Some(candidate) && (refresh_frame_flags & (1u8 << r)) == 0
                });
            if !overwrites_surviving_ref {
                self.next_dpb_cursor = (candidate + 1) % count;
                return Ok(candidate);
            }
        }
        Err(format!(
            "Insufficient free Vulkan AV1 DPB slots ({count} slots, all occupied by active or surviving logical references); falling back to CPU decoder"
        ))
    }

    /// Resolve active references and allocate a non-aliasing setup DPB slot
    /// for a coded AV1 frame.
    pub fn prepare_coded_frame(
        &mut self,
        frame: &Av1CodedFrame,
        quirk_av1_offset: bool,
    ) -> Result<Av1PreparedFrameDpb, String> {
        let mut reference_name_slot_indices = [-1i32; VK_MAX_VIDEO_AV1_REFERENCES_PER_FRAME];
        let mut unique_ref_slots: Vec<(usize, StdVideoDecodeAV1ReferenceInfo, (u32, u32))> =
            Vec::new();

        if !frame.is_intra() {
            for name_idx in 0..STD_VIDEO_AV1_REFS_PER_FRAME {
                let av1_ref_buf = usize::from(frame.ref_frame_idx[name_idx]);
                if av1_ref_buf >= STD_VIDEO_AV1_NUM_REF_FRAMES {
                    return Err(format!(
                        "AV1 inter frame ref_frame_idx[{name_idx}]={av1_ref_buf} out of range"
                    ));
                }
                if self.evicted_refs[av1_ref_buf] {
                    return Err(format!(
                        "AV1 inter frame references logical slot {av1_ref_buf} whose DPB slot was overwritten; falling back to CPU decoder"
                    ));
                }
                if let Some(dpb_slot) = self.ref_dpb_map[av1_ref_buf] {
                    let Some(mut rinfo) = self.slot_ref_info[dpb_slot] else {
                        return Err(format!(
                            "AV1 inter frame logical slot {av1_ref_buf} points to invalidated DPB slot {dpb_slot}; falling back to CPU decoder"
                        ));
                    };
                    reference_name_slot_indices[name_idx] = dpb_slot as i32;
                    if !unique_ref_slots.iter().any(|(s, _, _)| *s == dpb_slot) {
                        if quirk_av1_offset {
                            rinfo.saved_order_hints = super::super::shift_av1_order_hints_for_quirk(
                                rinfo.saved_order_hints,
                            );
                        }
                        unique_ref_slots.push((dpb_slot, rinfo, self.slot_extent[dpb_slot]));
                    }
                }
            }
            if unique_ref_slots.is_empty() {
                return Err(
                    "AV1 inter frame has no mapped reference DPB slots; falling back to CPU decoder"
                        .into(),
                );
            }
            if frame.primary_ref_frame < STD_VIDEO_AV1_PRIMARY_REF_NONE {
                let pidx = usize::from(frame.primary_ref_frame);
                if pidx < STD_VIDEO_AV1_REFS_PER_FRAME && reference_name_slot_indices[pidx] < 0 {
                    return Err(format!(
                        "AV1 inter frame primary_ref_frame {pidx} has no mapped DPB slot; falling back to CPU decoder"
                    ));
                }
            }
            if unique_ref_slots.len() > self.max_active_refs {
                return Err(format!(
                    "AV1 frame requires {} unique active reference pictures, exceeding Vulkan Video session capacity {}; falling back to CPU decoder",
                    unique_ref_slots.len(),
                    self.max_active_refs
                ));
            }
        }

        let used_dpb_slots: Vec<usize> = unique_ref_slots.iter().map(|(s, _, _)| *s).collect();
        let setup_slot_idx = self.pick_setup_slot(&used_dpb_slots, frame.refresh_frame_flags)?;
        debug_assert!(!used_dpb_slots.contains(&setup_slot_idx));

        Ok(Av1PreparedFrameDpb {
            setup_slot_idx,
            reference_name_slot_indices,
            unique_ref_slots,
        })
    }

    /// Commit DPB slot updates after a coded AV1 frame has been written to
    /// `setup_slot_idx` by `vkCmdDecodeVideoKHR`.
    ///
    /// Detaches any stale logical reference that previously pointed to
    /// `setup_slot_idx` before applying `refresh_frame_flags`, so no logical
    /// AV1 reference can ever point to an overwritten DPB slot (whether
    /// `refresh_frame_flags` is `0`, partial, or `0xFF`).
    pub fn commit_coded_frame(
        &mut self,
        setup_slot_idx: usize,
        refresh_frame_flags: u8,
        stored_ref_info: StdVideoDecodeAV1ReferenceInfo,
        extent: (u32, u32),
        cached_pic: Option<P>,
    ) {
        if setup_slot_idx >= self.dpb_slot_count {
            return;
        }
        for r in 0..STD_VIDEO_AV1_NUM_REF_FRAMES {
            if self.ref_dpb_map[r] == Some(setup_slot_idx) {
                self.ref_dpb_map[r] = None;
                if (refresh_frame_flags & (1u8 << r)) == 0 {
                    self.evicted_refs[r] = true;
                }
            }
        }
        self.slot_ref_info[setup_slot_idx] = None;
        self.slot_cached_pic[setup_slot_idx] = None;

        if refresh_frame_flags != 0 {
            self.slot_ref_info[setup_slot_idx] = Some(stored_ref_info);
            self.slot_extent[setup_slot_idx] = extent;
            self.slot_cached_pic[setup_slot_idx] = cached_pic;
            for r in 0..STD_VIDEO_AV1_NUM_REF_FRAMES {
                if (refresh_frame_flags & (1u8 << r)) != 0 {
                    self.ref_dpb_map[r] = Some(setup_slot_idx);
                    self.evicted_refs[r] = false;
                }
            }
        }

        for s in 0..self.dpb_slot_count {
            if !self.ref_dpb_map.contains(&Some(s)) {
                self.slot_ref_info[s] = None;
                self.slot_cached_pic[s] = None;
            }
        }
    }

    /// Resolve the Vulkan DPB slot, coded extent, and optional DISTINCT-mode
    /// cached picture for an AV1 `show_existing_frame` directive.
    pub fn resolve_show_existing(
        &self,
        frame_to_show_map_idx: usize,
    ) -> Result<(usize, u32, u32, Option<P>), String>
    where
        P: Clone,
    {
        if frame_to_show_map_idx >= STD_VIDEO_AV1_NUM_REF_FRAMES {
            return Err(format!(
                "AV1 show_existing_frame slot {frame_to_show_map_idx} out of range"
            ));
        }
        if self.evicted_refs[frame_to_show_map_idx] {
            return Err(format!(
                "AV1 show_existing_frame logical slot {frame_to_show_map_idx} points to an overwritten DPB slot"
            ));
        }
        let Some(slot) = self.ref_dpb_map[frame_to_show_map_idx] else {
            return Err(format!(
                "AV1 show_existing_frame references unmapped DPB slot {frame_to_show_map_idx}"
            ));
        };
        if self.slot_ref_info[slot].is_none() {
            return Err(format!(
                "AV1 show_existing_frame logical slot {frame_to_show_map_idx} points to invalidated DPB slot {slot}"
            ));
        }
        let (w, h) = self.slot_extent[slot];
        Ok((slot, w, h, self.slot_cached_pic[slot].clone()))
    }

    /// Apply AV1 §5.9.2 / §7.20 reference-buffer refresh after displaying a
    /// `show_existing_frame`: when `refresh_key_frame` is true, all eight AV1
    /// logical reference slots (`0..8`) map to `dpb_slot` and stale metadata on
    /// unreferenced DPB slots is cleared.
    pub fn commit_show_existing(&mut self, dpb_slot: usize, refresh_key_frame: bool) {
        if !refresh_key_frame || dpb_slot >= self.dpb_slot_count {
            return;
        }
        self.ref_dpb_map = [Some(dpb_slot); STD_VIDEO_AV1_NUM_REF_FRAMES];
        self.evicted_refs = [false; STD_VIDEO_AV1_NUM_REF_FRAMES];
        for s in 0..self.dpb_slot_count {
            if s != dpb_slot {
                self.slot_ref_info[s] = None;
                self.slot_cached_pic[s] = None;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h264_annexb::{finish_av1_obu_bits, write_obu_leb128, RbspWriter};
    use crate::vulkan_video::av1::av1_sequence_header;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn av1_decode_khronos_abi_struct_layouts_match_spec() {
        assert_eq!(size_of::<StdVideoAV1FilmGrainFlags>(), 4);
        assert_eq!(size_of::<StdVideoAV1FilmGrain>(), 164);
        assert_eq!(offset_of!(StdVideoAV1FilmGrain, grain_seed), 8);
        assert_eq!(offset_of!(StdVideoAV1FilmGrain, ar_coeffs_y_plus_128), 82);
        assert_eq!(offset_of!(StdVideoAV1FilmGrain, cb_offset), 158);
        assert_eq!(offset_of!(StdVideoAV1FilmGrain, cr_offset), 162);

        assert_eq!(size_of::<StdVideoDecodeAV1PictureInfoFlags>(), 4);
        assert_eq!(size_of::<StdVideoDecodeAV1ReferenceInfoFlags>(), 4);
        assert_eq!(size_of::<StdVideoDecodeAV1ReferenceInfo>(), 16);
        assert_eq!(offset_of!(StdVideoDecodeAV1ReferenceInfo, frame_type), 4);
        assert_eq!(
            offset_of!(StdVideoDecodeAV1ReferenceInfo, ref_frame_sign_bias),
            5
        );
        assert_eq!(offset_of!(StdVideoDecodeAV1ReferenceInfo, order_hint), 6);
        assert_eq!(
            offset_of!(StdVideoDecodeAV1ReferenceInfo, saved_order_hints),
            7
        );

        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(size_of::<StdVideoDecodeAV1PictureInfo>(), 136);
            assert_eq!(align_of::<StdVideoDecodeAV1PictureInfo>(), 8);
            assert_eq!(offset_of!(StdVideoDecodeAV1PictureInfo, frame_type), 4);
            assert_eq!(offset_of!(StdVideoDecodeAV1PictureInfo, order_hint), 12);
            assert_eq!(
                offset_of!(StdVideoDecodeAV1PictureInfo, interpolation_filter),
                16
            );
            assert_eq!(offset_of!(StdVideoDecodeAV1PictureInfo, tx_mode), 20);
            assert_eq!(
                offset_of!(StdVideoDecodeAV1PictureInfo, skip_mode_frame),
                26
            );
            assert_eq!(offset_of!(StdVideoDecodeAV1PictureInfo, order_hints), 32);
            assert_eq!(
                offset_of!(StdVideoDecodeAV1PictureInfo, expected_frame_id),
                40
            );
            assert_eq!(offset_of!(StdVideoDecodeAV1PictureInfo, p_tile_info), 72);
            assert_eq!(offset_of!(StdVideoDecodeAV1PictureInfo, p_film_grain), 128);

            assert_eq!(size_of::<VkVideoDecodeAV1ProfileInfoKHR>(), 24);
            assert_eq!(size_of::<VkVideoDecodeAV1CapabilitiesKHR>(), 24);
            assert_eq!(
                size_of::<VkVideoDecodeAV1SessionParametersCreateInfoKHR>(),
                24
            );
            assert_eq!(size_of::<VkVideoDecodeAV1PictureInfoKHR>(), 80);
            assert_eq!(
                offset_of!(VkVideoDecodeAV1PictureInfoKHR, reference_name_slot_indices),
                24
            );
            assert_eq!(
                offset_of!(VkVideoDecodeAV1PictureInfoKHR, frame_header_offset),
                52
            );
            assert_eq!(offset_of!(VkVideoDecodeAV1PictureInfoKHR, tile_count), 56);
            assert_eq!(
                offset_of!(VkVideoDecodeAV1PictureInfoKHR, p_tile_offsets),
                64
            );
            assert_eq!(offset_of!(VkVideoDecodeAV1PictureInfoKHR, p_tile_sizes), 72);
            assert_eq!(size_of::<VkVideoDecodeAV1DpbSlotInfoKHR>(), 24);
        }
    }

    fn build_obu(obu_type: u8, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(payload.len() + 4);
        out.push((obu_type << 3) | 0x02); // obu_has_size_field = 1
        write_obu_leb128(&mut out, payload.len());
        out.extend_from_slice(payload);
        out
    }

    fn build_minimal_av1_frame_obu(
        frame_type: u32,
        show_frame: bool,
        order_hint: u8,
        refresh_frame_flags: u8,
        tile_cols_log2: u8,
        tiles: &[&[u8]],
    ) -> Vec<u8> {
        let is_intra = frame_type == STD_VIDEO_AV1_FRAME_TYPE_KEY
            || frame_type == STD_VIDEO_AV1_FRAME_TYPE_INTRA_ONLY;
        let mut w = RbspWriter::new();
        w.write_bit(false); // show_existing_frame = 0
        w.write_bits(frame_type, 2);
        w.write_bit(show_frame);
        if !show_frame {
            w.write_bit(true); // showable_frame = 1
        }
        if !(frame_type == STD_VIDEO_AV1_FRAME_TYPE_KEY && show_frame) {
            w.write_bit(false); // error_resilient_mode = 0
        }
        w.write_bit(false); // disable_cdf_update = 0
        w.write_bit(false); // frame_size_override_flag = 0
        w.write_bits(u32::from(order_hint & 0x7F), 7);
        if !is_intra {
            w.write_bits(7, 3); // primary_ref_frame = NONE
        }
        if !(frame_type == STD_VIDEO_AV1_FRAME_TYPE_KEY && show_frame) {
            w.write_bits(u32::from(refresh_frame_flags), 8);
        }
        if is_intra {
            w.write_bit(false); // render_and_frame_size_different = 0
        } else {
            w.write_bit(false); // frame_refs_short_signaling = 0
            for _ in 0..7 {
                w.write_bits(0, 3); // ref_frame_idx[*] = 0
            }
            w.write_bit(false); // render_and_frame_size_different = 0
            w.write_bit(false); // allow_high_precision_mv = 0
            w.write_bit(false); // is_filter_switchable = 0
            w.write_bits(0, 2); // interpolation_filter = EIGHTTAP
            w.write_bit(false); // is_motion_mode_switchable = 0
        }
        w.write_bit(false); // disable_frame_end_update_cdf = 0
                            // tile_info(): uniform
        w.write_bit(true);
        for _ in 0..tile_cols_log2 {
            w.write_bit(true);
        }
        w.write_bit(false); // stop tile cols
        w.write_bit(false); // stop tile rows (1 row)
        if tile_cols_log2 > 0 {
            w.write_bits(0, tile_cols_log2); // context_update_tile_id
            w.write_bits(0, 2); // tile_size_bytes_minus_1 = 0 (1 byte)
        }
        // quantization_params()
        w.write_bits(40, 8); // base_q_idx = 40
        w.write_bit(false); // y_dc delta
        w.write_bit(false); // u_dc delta
        w.write_bit(false); // u_ac delta
        w.write_bit(false); // using_qmatrix = 0
                            // segmentation_params()
        w.write_bit(false);
        // delta_q_params()
        w.write_bit(false);
        // loop_filter_params()
        w.write_bits(0, 6);
        w.write_bits(0, 6);
        w.write_bits(0, 3);
        w.write_bit(false);
        // cdef_params() (enable_cdef = 1 in av1_sequence_header)
        w.write_bits(0, 2); // damping
        w.write_bits(0, 2); // cdef_bits = 0 (1 strength)
        w.write_bits(0, 4);
        w.write_bits(0, 2);
        w.write_bits(0, 4);
        w.write_bits(0, 2);
        // tx_mode
        w.write_bit(false); // TX_MODE_LARGEST
        if !is_intra {
            w.write_bit(false); // reference_select = 0
        }
        // reduced_tx_set
        w.write_bit(true);
        // global_motion_params
        if !is_intra {
            for _ in 0..7 {
                w.write_bit(false); // IDENTITY
            }
        }
        // Byte-align before tile_group_obu() (NO trailing one bit between frame_header and tile_group in OBU_FRAME!)
        let mut payload = w.finish_byte_aligned();
        if tiles.len() > 1 {
            // tile_start_and_end_present_flag = 0 (0x00 byte-aligned)
            payload.push(0x00);
        }
        for (i, tile) in tiles.iter().enumerate() {
            if i + 1 < tiles.len() {
                payload.push((tile.len() - 1) as u8);
            }
            payload.extend_from_slice(tile);
        }
        build_obu(OBU_FRAME, &payload)
    }

    #[test]
    fn av1_decode_parser_parses_keyframe_multitile_inter_and_show_existing_frame() {
        let seq_hdr = av1_sequence_header(256, 128, 30, false);
        let seq = parse_av1_sequence_header_for_decode(&seq_hdr.obu)
            .expect("sequence header parses for decode");
        assert_eq!((seq.width, seq.height, seq.bit_depth), (256, 128, 8));

        let mut parser = Av1DecodeParser::new(seq.clone());

        // Frame 0: 2-tile KEY_FRAME (refreshes all 8 slots)
        let kf_obu = build_minimal_av1_frame_obu(
            STD_VIDEO_AV1_FRAME_TYPE_KEY,
            true,
            0,
            0xFF,
            1,
            &[&[0x11, 0x22, 0x33], &[0x44, 0x55, 0x66, 0x77]],
        );
        assert!(av1_sample_is_keyframe_anchor(&kf_obu, &seq));
        let parsed0 = parser
            .parse_temporal_unit(&kf_obu)
            .expect("keyframe parses");
        assert_eq!(parsed0.len(), 1);
        let Av1ParsedFrame::Coded(f0) = &parsed0[0] else {
            panic!("expected coded keyframe");
        };
        assert_eq!(f0.frame_type, STD_VIDEO_AV1_FRAME_TYPE_KEY);
        assert_eq!(f0.tile_info.tile_cols, 2);
        assert_eq!(f0.tile_info.tile_rows, 1);
        assert_eq!(f0.tile_sizes, vec![3, 4]);
        let t0 = &f0.bitstream[f0.tile_offsets[0] as usize..f0.tile_offsets[0] as usize + 3];
        let t1 = &f0.bitstream[f0.tile_offsets[1] as usize..f0.tile_offsets[1] as usize + 4];
        assert_eq!(t0, &[0x11, 0x22, 0x33]);
        assert_eq!(t1, &[0x44, 0x55, 0x66, 0x77]);

        // Frame 1: hidden INTER_FRAME (show_frame = 0, refreshes slot 1)
        let hidden_obu = build_minimal_av1_frame_obu(
            STD_VIDEO_AV1_FRAME_TYPE_INTER,
            false,
            2,
            0x02,
            0,
            &[&[0xAA, 0xBB]],
        );
        assert!(!av1_sample_is_keyframe_anchor(&hidden_obu, &seq));

        // Frame 2: show_existing_frame referencing slot 1
        let mut sw = RbspWriter::new();
        sw.write_bit(true); // show_existing_frame = 1
        sw.write_bits(1, 3); // frame_to_show_map_idx = 1
        let show_obu = build_obu(OBU_FRAME_HEADER, &finish_av1_obu_bits(sw));

        // Combine hidden + show_existing into one temporal unit
        let mut tu = hidden_obu;
        tu.extend_from_slice(&show_obu);
        let parsed_tu = parser
            .parse_temporal_unit(&tu)
            .expect("hidden + show_existing TU parses");
        assert_eq!(parsed_tu.len(), 2);
        match &parsed_tu[0] {
            Av1ParsedFrame::Coded(f1) => {
                assert!(!f1.show_frame);
                assert_eq!(f1.refresh_frame_flags, 0x02);
                assert_eq!(f1.order_hint, 2);
            }
            _ => panic!("expected hidden coded frame first"),
        }
        assert!(matches!(
            parsed_tu[1],
            Av1ParsedFrame::ShowExisting {
                frame_to_show_map_idx: 1,
                refresh_key_frame: false,
            }
        ));
    }

    #[test]
    fn av1_decode_parser_show_existing_keyframe_refreshes_all_eight_slots() {
        let seq_hdr = av1_sequence_header(256, 128, 30, false);
        let seq = parse_av1_sequence_header_for_decode(&seq_hdr.obu)
            .expect("sequence header parses for decode");
        let mut parser = Av1DecodeParser::new(seq);

        // Frame 0: shown KEY_FRAME (order_hint = 0, refreshes all 8 slots)
        let kf0 = build_minimal_av1_frame_obu(
            STD_VIDEO_AV1_FRAME_TYPE_KEY,
            true,
            0,
            0xFF,
            0,
            &[&[0x11, 0x22]],
        );
        parser.parse_temporal_unit(&kf0).expect("kf0 parses");

        // Frame 1: hidden KEY_FRAME (show_frame = 0, order_hint = 12, refreshes only slot 3)
        let hidden_kf = build_minimal_av1_frame_obu(
            STD_VIDEO_AV1_FRAME_TYPE_KEY,
            false,
            12,
            1 << 3,
            0,
            &[&[0x33, 0x44]],
        );
        parser
            .parse_temporal_unit(&hidden_kf)
            .expect("hidden kf parses");
        assert_eq!(parser.ref_slot(0).unwrap().order_hint, 0);
        assert_eq!(parser.ref_slot(3).unwrap().order_hint, 12);

        // Frame 2: shown INTER_FRAME (order_hint = 5, refreshes slot 0)
        let inter1 = build_minimal_av1_frame_obu(
            STD_VIDEO_AV1_FRAME_TYPE_INTER,
            true,
            5,
            1 << 0,
            0,
            &[&[0x55, 0x66]],
        );
        parser.parse_temporal_unit(&inter1).expect("inter1 parses");
        assert_eq!(parser.ref_slot(0).unwrap().order_hint, 5);
        assert_eq!(
            parser.ref_slot(0).unwrap().frame_type,
            STD_VIDEO_AV1_FRAME_TYPE_INTER as u8
        );

        // Frame 3: show_existing_frame referencing slot 3 (the hidden KEY_FRAME)
        let mut sw = RbspWriter::new();
        sw.write_bit(true); // show_existing_frame = 1
        sw.write_bits(3, 3); // frame_to_show_map_idx = 3
        let show_key = build_obu(OBU_FRAME_HEADER, &finish_av1_obu_bits(sw));
        let parsed_show = parser
            .parse_temporal_unit(&show_key)
            .expect("show_existing keyframe parses");
        assert_eq!(parsed_show.len(), 1);
        assert!(matches!(
            parsed_show[0],
            Av1ParsedFrame::ShowExisting {
                frame_to_show_map_idx: 3,
                refresh_key_frame: true,
            }
        ));

        // All 8 slots must now reflect the displayed KEY_FRAME (order_hint = 12, KEY_FRAME).
        for idx in 0..STD_VIDEO_AV1_NUM_REF_FRAMES {
            let slot = parser.ref_slot(idx).expect("slot exists");
            assert!(slot.valid, "slot {idx} must be valid");
            assert_eq!(
                slot.frame_type, STD_VIDEO_AV1_FRAME_TYPE_KEY as u8,
                "slot {idx} must be KEY_FRAME"
            );
            assert_eq!(
                slot.order_hint, 12,
                "slot {idx} must carry order_hint=12 from displayed keyframe"
            );
        }

        // Subsequent INTER_FRAME referencing slot 0 must see order_hint = 12 (not stale 5).
        let inter2 = build_minimal_av1_frame_obu(
            STD_VIDEO_AV1_FRAME_TYPE_INTER,
            true,
            13,
            1 << 1,
            0,
            &[&[0x77, 0x88]],
        );
        let parsed_inter2 = parser
            .parse_temporal_unit(&inter2)
            .expect("inter2 after show_existing keyframe parses");
        let Av1ParsedFrame::Coded(f) = &parsed_inter2[0] else {
            panic!("expected coded inter frame");
        };
        for r in 1..STD_VIDEO_AV1_NUM_REF_FRAMES {
            assert_eq!(f.order_hints[r], 12);
        }
    }

    #[test]
    fn av1_decode_parser_updates_sequence_header_on_inband_svt_style_change() {
        // Simulate SVT-AV1: av1C carries minimal flags (enable_cdef=0, enable_intra_edge_filter=0),
        // while the first temporal unit carries an in-band OBU_SEQUENCE_HEADER with those flags enabled.
        let mut w_min = RbspWriter::new();
        w_min.write_bits(0, 3); // seq_profile = Main
        w_min.write_bit(false); // still_picture
        w_min.write_bit(false); // reduced_still_picture_header
        w_min.write_bit(false); // timing_info_present
        w_min.write_bit(false); // initial_display_delay_present
        w_min.write_bits(0, 5); // operating_points_cnt_minus_1
        w_min.write_bits(0, 12); // operating_point_idc[0]
        w_min.write_bits(0, 5); // seq_level_idx[0]
        w_min.write_bits(6, 4); // frame_width_bits_minus_1 = 6 (7 bits)
        w_min.write_bits(6, 4); // frame_height_bits_minus_1 = 6 (7 bits)
        w_min.write_bits(127, 7); // max_frame_width_minus_1 = 127 (128px)
        w_min.write_bits(127, 7); // max_frame_height_minus_1 = 127 (128px)
        w_min.write_bit(false); // frame_id_numbers_present
        w_min.write_bit(false); // use_128x128_superblock
        w_min.write_bit(false); // enable_filter_intra
        w_min.write_bit(false); // enable_intra_edge_filter = 0
        w_min.write_bit(false); // enable_interintra_compound = 0
        w_min.write_bit(false); // enable_masked_compound
        w_min.write_bit(false); // enable_warped_motion = 0
        w_min.write_bit(false); // enable_dual_filter
        w_min.write_bit(true); // enable_order_hint = 1
        w_min.write_bit(false); // enable_jnt_comp
        w_min.write_bit(true); // enable_ref_frame_mvs
        w_min.write_bit(true); // seq_choose_screen_content_tools
        w_min.write_bit(true); // seq_choose_integer_mv
        w_min.write_bits(6, 3); // order_hint_bits_minus_1
        w_min.write_bit(false); // enable_superres
        w_min.write_bit(false); // enable_cdef = 0
        w_min.write_bit(false); // enable_restoration
        w_min.write_bit(false); // high_bitdepth
        w_min.write_bit(false); // mono_chrome
        w_min.write_bit(false); // color_description_present
        w_min.write_bit(false); // color_range
        w_min.write_bits(0, 2); // chroma_sample_position
        w_min.write_bit(false); // separate_uv_delta_q
        w_min.write_bit(false); // film_grain_params_present
        let min_seq_obu = build_obu(OBU_SEQUENCE_HEADER, &finish_av1_obu_bits(w_min));
        let initial_seq =
            parse_av1_sequence_header_for_decode(&min_seq_obu).expect("minimal av1C seq parses");
        assert!(!initial_seq
            .header
            .sequence_header
            .flags
            .get(StdVideoAV1SequenceHeaderFlags::ENABLE_CDEF));
        assert!(!initial_seq
            .header
            .sequence_header
            .flags
            .get(StdVideoAV1SequenceHeaderFlags::ENABLE_INTRA_EDGE_FILTER));

        // Build an updated in-band sequence header with enable_cdef = 1
        let updated_hdr = av1_sequence_header(128, 128, 30, false);
        let mut tu = updated_hdr.obu.clone();
        tu.extend_from_slice(&build_minimal_av1_frame_obu(
            STD_VIDEO_AV1_FRAME_TYPE_KEY,
            true,
            0,
            0xFF,
            0,
            &[&[0xAA, 0xBB]],
        ));
        let mut parser = Av1DecodeParser::new(initial_seq);
        let frames = parser
            .parse_temporal_unit(&tu)
            .expect("in-band sequence header + keyframe TU parses");
        assert_eq!(frames.len(), 1);
        assert_eq!(parser.sequence().header.obu, updated_hdr.obu);
        assert!(parser
            .sequence()
            .header
            .sequence_header
            .flags
            .get(StdVideoAV1SequenceHeaderFlags::ENABLE_CDEF));
    }

    #[test]
    fn av1_untrusted_huge_dimensions_checked_estimate_without_panic() {
        // Craft a 65536x65536 (16-bit max) Main 4:2:0 sequence header.
        let mut w = RbspWriter::new();
        w.write_bits(0, 3); // seq_profile = Main
        w.write_bit(true); // still_picture
        w.write_bit(true); // reduced_still_picture_header
        w.write_bits(0, 5); // seq_level_idx[0]
        w.write_bits(15, 4); // frame_width_bits_minus_1 = 15 (16 bits)
        w.write_bits(15, 4); // frame_height_bits_minus_1 = 15 (16 bits)
        w.write_bits(65535, 16); // max_frame_width_minus_1 = 65535 (65536 px)
        w.write_bits(65535, 16); // max_frame_height_minus_1 = 65535 (65536 px)
        w.write_bit(false); // use_128x128_superblock
        w.write_bit(false); // enable_filter_intra
        w.write_bit(false); // enable_intra_edge_filter
        w.write_bit(false); // enable_superres
        w.write_bit(false); // enable_cdef
        w.write_bit(false); // enable_restoration
        w.write_bit(false); // high_bitdepth
        w.write_bit(false); // mono_chrome
        w.write_bit(false); // color_description_present
        w.write_bit(false); // color_range
        w.write_bits(0, 2); // chroma_sample_position
        w.write_bit(false); // separate_uv_delta_q
        w.write_bit(false); // film_grain_params_present
        let obu = build_obu(OBU_SEQUENCE_HEADER, &finish_av1_obu_bits(w));
        let seq = parse_av1_sequence_header_for_decode(&obu)
            .expect("parser handles 65536x65536 header without panicking");
        assert_eq!((seq.width, seq.height), (65536, 65536));
        let est = seq
            .estimated_decode_working_bytes()
            .expect("working-set estimate succeeds with checked u64 arithmetic");
        // 65536*65536 = 4 Gi pixels; 3*3 = 9 bytes/pixel + MI metadata > 36 GiB.
        assert!(
            est > 32 * 1024 * 1024 * 1024,
            "expected >32 GiB estimate, got {est}"
        );
    }

    #[test]
    fn av1_vulkan_device_capacity_rejects_undersized_dpb_or_active_refs_for_cpu_fallback() {
        for (slots, active) in [
            (0, 7),
            (1, 7),
            (4, 7),
            (8, 7),
            (9, 0),
            (9, 4),
            (9, 6),
            (8, 6),
        ] {
            let err = validate_av1_decode_device_capacity("TestGPU", slots, active)
                .expect_err("undersized Vulkan AV1 device must be rejected for CPU fallback");
            assert!(
                err.contains("insufficient Vulkan Video AV1 decode capacity")
                    && err.contains("CPU"),
                "unexpected capacity error for ({slots}, {active}): {err}"
            );
        }
        assert_eq!(
            validate_av1_decode_device_capacity("TestGPU", 9, 7).expect("exact minimum accepted"),
            (AV1_MIN_REQUIRED_DPB_SLOTS, AV1_MIN_REQUIRED_ACTIVE_REFS)
        );
        assert_eq!(
            validate_av1_decode_device_capacity("TestGPU", 17, 8)
                .expect("larger capacity accepted"),
            (AV1_MIN_REQUIRED_DPB_SLOTS, AV1_MIN_REQUIRED_ACTIVE_REFS)
        );
    }

    #[test]
    fn av1_vulkan_dpb_prevents_logical_refs_from_pointing_to_overwritten_slots() {
        let seq_hdr = av1_sequence_header(256, 128, 30, false);
        let seq =
            parse_av1_sequence_header_for_decode(&seq_hdr.obu).expect("sequence header parses");
        let mut parser = Av1DecodeParser::new(seq);

        // 1. Populate all 8 logical AV1 reference slots with 8 distinct frames
        //    (KEY frame + 7 INTER frames refreshing slots 1..=7) on a compliant 9-slot DPB.
        let mut dpb: Av1VulkanDpbTracker<u8> = Av1VulkanDpbTracker::new(
            AV1_MIN_REQUIRED_DPB_SLOTS,
            AV1_MIN_REQUIRED_ACTIVE_REFS,
            (256, 128),
        )
        .expect("9-slot tracker initializes");

        let mut decode_step = |obu: &[u8],
                               tag: u8,
                               tracker: &mut Av1VulkanDpbTracker<u8>|
         -> Result<Av1PreparedFrameDpb, String> {
            let parsed = parser.parse_temporal_unit(obu).expect("frame OBU parses");
            let Av1ParsedFrame::Coded(frame) = &parsed[0] else {
                panic!("expected coded frame");
            };
            let prep = tracker.prepare_coded_frame(frame, false)?;
            assert!(
                !prep
                    .unique_ref_slots
                    .iter()
                    .any(|(s, _, _)| *s == prep.setup_slot_idx),
                "setup slot {} must never alias active ref slots",
                prep.setup_slot_idx
            );
            tracker.commit_coded_frame(
                prep.setup_slot_idx,
                frame.refresh_frame_flags,
                frame.reference_info(),
                (frame.frame_width, frame.frame_height),
                if frame.refresh_frame_flags != 0 {
                    Some(tag)
                } else {
                    None
                },
            );
            Ok(prep)
        };

        let kf0 =
            build_minimal_av1_frame_obu(STD_VIDEO_AV1_FRAME_TYPE_KEY, true, 0, 0xFF, 0, &[&[0x10]]);
        let prep0 = decode_step(&kf0, 100, &mut dpb).expect("keyframe prepares");
        assert_eq!(prep0.setup_slot_idx, 0);

        for r in 1..STD_VIDEO_AV1_NUM_REF_FRAMES {
            let inter = build_minimal_av1_frame_obu(
                STD_VIDEO_AV1_FRAME_TYPE_INTER,
                true,
                r as u8,
                1u8 << r,
                0,
                &[&[0x20 + r as u8]],
            );
            let prep = decode_step(&inter, 100 + r as u8, &mut dpb).expect("inter prepares");
            assert_eq!(prep.setup_slot_idx, r);
        }

        // Verify all 8 logical slots map to 8 distinct DPB slots 0..8 with exact tags.
        for r in 0..STD_VIDEO_AV1_NUM_REF_FRAMES {
            let (slot, _, _, pic) = dpb.resolve_show_existing(r).expect("logical slot valid");
            assert_eq!(slot, r);
            assert_eq!(pic, Some(100 + r as u8));
        }

        // 2. Decode a non-reference inter frame (refresh_frame_flags == 0):
        //    must use the 9th unreferenced DPB slot (8), leaving all 8 logical refs untouched.
        let non_ref = build_minimal_av1_frame_obu(
            STD_VIDEO_AV1_FRAME_TYPE_INTER,
            true,
            20,
            0x00,
            0,
            &[&[0x30]],
        );
        let prep_nr = decode_step(&non_ref, 250, &mut dpb).expect("non-ref prepares on slot 8");
        assert_eq!(prep_nr.setup_slot_idx, 8);
        assert!(dpb.slot_ref_info(8).is_none());
        assert!(dpb.slot_cached_pic(8).is_none());
        for r in 0..STD_VIDEO_AV1_NUM_REF_FRAMES {
            let (slot, _, _, pic) = dpb.resolve_show_existing(r).expect("logical slot intact");
            assert_eq!(slot, r);
            assert_eq!(pic, Some(100 + r as u8));
            assert_eq!(dpb.slot_ref_info(r).unwrap().order_hint, r as u8);
        }

        // 3. Partial refresh (refresh_frame_flags == 1 << 3): writes into slot 8,
        //    updates only logical slot 3 -> 8, clears stale metadata on old slot 3.
        let partial = build_minimal_av1_frame_obu(
            STD_VIDEO_AV1_FRAME_TYPE_INTER,
            true,
            21,
            1 << 3,
            0,
            &[&[0x31]],
        );
        let prep_p = decode_step(&partial, 203, &mut dpb).expect("partial refresh prepares");
        assert_eq!(prep_p.setup_slot_idx, 8);
        assert!(
            dpb.slot_ref_info(3).is_none(),
            "evicted slot 3 metadata cleared"
        );
        assert!(
            dpb.slot_cached_pic(3).is_none(),
            "evicted slot 3 cache cleared"
        );
        assert_eq!(dpb.resolve_show_existing(3).unwrap().0, 8);
        assert_eq!(dpb.resolve_show_existing(3).unwrap().3, Some(203));
        for r in [0, 1, 2, 4, 5, 6, 7] {
            assert_eq!(dpb.resolve_show_existing(r).unwrap().0, r);
            assert_eq!(dpb.resolve_show_existing(r).unwrap().3, Some(100 + r as u8));
        }

        // 4. Constrained 8-slot DPB where all 8 slots hold 8 distinct surviving logical refs:
        //    must return Err (CPU fallback) instead of overwriting any surviving logical ref!
        let mut constrained: Av1VulkanDpbTracker<u8> =
            Av1VulkanDpbTracker::new(8, 7, (256, 128)).unwrap();
        let mut ref0 = StdVideoDecodeAV1ReferenceInfo::default();
        ref0.order_hint = 0;
        constrained.commit_coded_frame(0, 0xFF, ref0, (256, 128), Some(10));
        for r in 1..8usize {
            let mut ri = StdVideoDecodeAV1ReferenceInfo::default();
            ri.order_hint = r as u8;
            constrained.commit_coded_frame(r, 1u8 << r, ri, (256, 128), Some(10 + r as u8));
        }
        // Parse a non-ref inter frame (refresh_frame_flags = 0): no slot can be overwritten safely.
        let mut parsed_nr = parser.parse_temporal_unit(&non_ref).unwrap();
        let Av1ParsedFrame::Coded(nr_frame) = parsed_nr.remove(0) else {
            panic!("expected coded frame");
        };
        let err_nr = constrained
            .prepare_coded_frame(&nr_frame, false)
            .expect_err(
                "constrained 8-slot DPB must reject non-ref frame when all 8 slots hold live refs",
            );
        assert!(err_nr.contains("Insufficient free Vulkan AV1 DPB slots"));

        // Active-reference capacity check: frame referencing 3 unique slots on a 2-active-ref tracker.
        let mut low_refs: Av1VulkanDpbTracker<u8> =
            Av1VulkanDpbTracker::new(9, 2, (256, 128)).unwrap();
        low_refs.commit_coded_frame(0, 0xFF, ref0, (256, 128), Some(1));
        for r in 1..=3usize {
            let mut ri = StdVideoDecodeAV1ReferenceInfo::default();
            ri.order_hint = r as u8;
            low_refs.commit_coded_frame(r, 1u8 << r, ri, (256, 128), Some(1 + r as u8));
        }
        let mut multi_ref_frame = (*nr_frame).clone();
        multi_ref_frame.ref_frame_idx = [0, 1, 2, 3, 0, 0, 0];
        let err_refs = low_refs
            .prepare_coded_frame(&multi_ref_frame, false)
            .expect_err("must reject frame exceeding max_active_refs");
        assert!(err_refs.contains("exceeding Vulkan Video session capacity"));

        // 5. Defense-in-depth: if a DPB slot is ever overwritten directly, any unrefreshed
        //    logical slot that previously pointed to it is detached and rejected on reuse.
        let mut overwrite_info = StdVideoDecodeAV1ReferenceInfo::default();
        overwrite_info.order_hint = 99;
        constrained.commit_coded_frame(2, 0x00, overwrite_info, (256, 128), None);
        assert_eq!(constrained.ref_dpb_map()[2], None);
        assert!(
            constrained.resolve_show_existing(2).is_err(),
            "show_existing on overwritten DPB slot must fail cleanly"
        );
        let mut ref_evicted_frame = (*nr_frame).clone();
        ref_evicted_frame.ref_frame_idx = [2, 0, 0, 0, 0, 0, 0];
        let err_evicted = constrained
            .prepare_coded_frame(&ref_evicted_frame, false)
            .expect_err("inter frame referencing overwritten logical slot must fail cleanly");
        assert!(err_evicted.contains("overwritten"));

        // 6. Session reset clears all logical references so an inter frame cannot bind stale slots.
        dpb.reset();
        assert_eq!(*dpb.ref_dpb_map(), [None; STD_VIDEO_AV1_NUM_REF_FRAMES]);
        assert!(dpb.prepare_coded_frame(&nr_frame, false).is_err());
    }
}
