//! The AV1 binary interface the Vulkan Video codec operation carries.
//!
//! The structures here mirror the Khronos Video Std AV1 definitions
//! (`vk_video/vulkan_video_codec_av1std.h` and
//! `vk_video/vulkan_video_codec_av1std_encode.h`) that
//! `VK_KHR_video_encode_av1` passes to the driver. Every bitfield flags struct
//! is packed into a single `u32` word, pointer fields match the C ABI, and
//! every reserved padding width matches the Khronos registry byte for byte.

use crate::h264_annexb::{av1_level_idx, finish_av1_obu_bits, write_obu_leb128, RbspWriter};
use std::ptr::null;

/// Khronos `VK_KHR_video_decode_av1` ABI structures and bitstream parser.
#[path = "av1_decode.rs"]
pub mod decode;
pub use decode::*;

/// The number of reference names a frame carries.
pub const STD_VIDEO_AV1_REFS_PER_FRAME: usize = 7;
/// The number of reference frames the decoder keeps.
pub const STD_VIDEO_AV1_NUM_REF_FRAMES: usize = 8;
/// The number of references a frame may use for prediction.
pub const VK_MAX_VIDEO_AV1_REFERENCES_PER_FRAME: usize = 7;
/// The number of tiles a picture may be cut into across.
pub const STD_VIDEO_AV1_MAX_TILE_COLS: usize = 64;
/// The number of tiles a picture may be cut into down.
pub const STD_VIDEO_AV1_MAX_TILE_ROWS: usize = 64;
/// The number of segments a picture may carry.
pub const STD_VIDEO_AV1_MAX_SEGMENTS: usize = 8;
/// The number of feature levels a segment carries.
pub const STD_VIDEO_AV1_SEG_LVL_MAX: usize = 8;
/// The primary reference value indicating no primary reference frame.
pub const STD_VIDEO_AV1_PRIMARY_REF_NONE: u8 = 7;
/// Sentinel indicating integer motion vector mode is chosen per frame.
pub const STD_VIDEO_AV1_SELECT_INTEGER_MV: u8 = 2;
/// Sentinel indicating screen content tools are chosen per frame.
pub const STD_VIDEO_AV1_SELECT_SCREEN_CONTENT_TOOLS: u8 = 2;
/// The number of planes a picture carries.
pub const STD_VIDEO_AV1_MAX_NUM_PLANES: usize = 3;
/// The number of loop filter strengths a plane carries.
pub const STD_VIDEO_AV1_MAX_LOOP_FILTER_STRENGTHS: usize = 4;
/// The number of secondary loop filter strengths a plane carries.
pub const STD_VIDEO_AV1_LOOP_FILTER_ADJUSTMENTS: usize = 2;
/// The number of CDEF strengths a plane carries.
pub const STD_VIDEO_AV1_MAX_CDEF_FILTER_STRENGTHS: usize = 8;
/// The number of global motion parameters a reference carries.
pub const STD_VIDEO_AV1_GLOBAL_MOTION_PARAMS: usize = 6;
/// The number of loop filter deltas a frame carries.
pub const STD_VIDEO_AV1_TOTAL_REFS_PER_FRAME: usize = 8;
/// The number of points a luma grain curve carries.
pub const STD_VIDEO_AV1_MAX_NUM_Y_POINTS: usize = 14;
/// The number of points a chroma grain curve carries.
pub const STD_VIDEO_AV1_MAX_NUM_CB_POINTS: usize = 10;
/// The number of points a chroma grain curve carries.
pub const STD_VIDEO_AV1_MAX_NUM_CR_POINTS: usize = 10;
/// The number of luma grain positions a frame carries.
pub const STD_VIDEO_AV1_MAX_NUM_POS_LUMA: usize = 24;
/// The number of chroma grain positions a frame carries.
pub const STD_VIDEO_AV1_MAX_NUM_POS_CHROMA: usize = 25;
/// The number of frames a skip mode frame may refer to.
pub const STD_VIDEO_AV1_SKIP_MODE_FRAMES: usize = 2;

/// The Main AV1 profile.
pub const STD_VIDEO_AV1_PROFILE_MAIN: u32 = 0;
/// The High AV1 profile.
pub const STD_VIDEO_AV1_PROFILE_HIGH: u32 = 1;
/// The Professional AV1 profile.
pub const STD_VIDEO_AV1_PROFILE_PROFESSIONAL: u32 = 2;

/// A key frame.
pub const STD_VIDEO_AV1_FRAME_TYPE_KEY: u32 = 0;
/// An inter frame.
pub const STD_VIDEO_AV1_FRAME_TYPE_INTER: u32 = 1;
/// An intra-only frame.
pub const STD_VIDEO_AV1_FRAME_TYPE_INTRA_ONLY: u32 = 2;
/// A switch frame.
pub const STD_VIDEO_AV1_FRAME_TYPE_SWITCH: u32 = 3;

/// The colour primaries of a BT.709 picture.
pub const STD_VIDEO_AV1_COLOR_PRIMARIES_BT_709: u32 = 1;
/// Unspecified colour primaries.
pub const STD_VIDEO_AV1_COLOR_PRIMARIES_UNSPECIFIED: u32 = 2;
/// The transfer characteristics of a BT.709 picture.
pub const STD_VIDEO_AV1_TRANSFER_CHARACTERISTICS_BT_709: u32 = 1;
/// Unspecified transfer characteristics.
pub const STD_VIDEO_AV1_TRANSFER_CHARACTERISTICS_UNSPECIFIED: u32 = 2;
/// The matrix coefficients of a BT.709 picture.
pub const STD_VIDEO_AV1_MATRIX_COEFFICIENTS_BT_709: u32 = 1;
/// Unspecified matrix coefficients.
pub const STD_VIDEO_AV1_MATRIX_COEFFICIENTS_UNSPECIFIED: u32 = 2;
/// An unknown chroma sample position.
pub const STD_VIDEO_AV1_CHROMA_SAMPLE_POSITION_UNKNOWN: u32 = 0;

/// Packed 32-bit flags for `StdVideoAV1SequenceHeader` matching the Khronos
/// `uint32_t` bitfield definition (`sizeof == 4`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoAV1SequenceHeaderFlags {
    pub bits: u32,
}

impl StdVideoAV1SequenceHeaderFlags {
    pub const STILL_PICTURE: u32 = 1 << 0;
    pub const REDUCED_STILL_PICTURE_HEADER: u32 = 1 << 1;
    pub const USE_128X128_SUPERBLOCK: u32 = 1 << 2;
    pub const ENABLE_FILTER_INTRA: u32 = 1 << 3;
    pub const ENABLE_INTRA_EDGE_FILTER: u32 = 1 << 4;
    pub const ENABLE_INTERINTRA_COMPOUND: u32 = 1 << 5;
    pub const ENABLE_MASKED_COMPOUND: u32 = 1 << 6;
    pub const ENABLE_WARPED_MOTION: u32 = 1 << 7;
    pub const ENABLE_DUAL_FILTER: u32 = 1 << 8;
    pub const ENABLE_ORDER_HINT: u32 = 1 << 9;
    pub const ENABLE_JNT_COMP: u32 = 1 << 10;
    pub const ENABLE_REF_FRAME_MVS: u32 = 1 << 11;
    pub const FRAME_ID_NUMBERS_PRESENT_FLAG: u32 = 1 << 12;
    pub const ENABLE_SUPERRES: u32 = 1 << 13;
    pub const ENABLE_CDEF: u32 = 1 << 14;
    pub const ENABLE_RESTORATION: u32 = 1 << 15;
    pub const FILM_GRAIN_PARAMS_PRESENT: u32 = 1 << 16;
    pub const TIMING_INFO_PRESENT_FLAG: u32 = 1 << 17;
    pub const INITIAL_DISPLAY_DELAY_PRESENT_FLAG: u32 = 1 << 18;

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

/// Packed 32-bit flags for `StdVideoAV1ColorConfig` (`sizeof == 4`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoAV1ColorConfigFlags {
    pub bits: u32,
}

impl StdVideoAV1ColorConfigFlags {
    pub const MONO_CHROME: u32 = 1 << 0;
    pub const COLOR_RANGE: u32 = 1 << 1;
    pub const SEPARATE_UV_DELTA_Q: u32 = 1 << 2;
    pub const COLOR_DESCRIPTION_PRESENT_FLAG: u32 = 1 << 3;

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

/// The colour configuration of an AV1 picture (`sizeof == 24`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoAV1ColorConfig {
    /// The packed flags of the configuration.
    pub flags: StdVideoAV1ColorConfigFlags,
    /// The bit depth of the samples (`BitDepth`).
    pub bit_depth: u8,
    /// Whether the chroma samples are subsampled horizontally.
    pub subsampling_x: u8,
    /// Whether the chroma samples are subsampled vertically.
    pub subsampling_y: u8,
    /// Padding.
    pub reserved1: u8,
    /// The colour primaries of the picture.
    pub color_primaries: u32,
    /// The transfer characteristics of the picture.
    pub transfer_characteristics: u32,
    /// The matrix coefficients of the picture.
    pub matrix_coefficients: u32,
    /// The chroma sample position of the picture.
    pub chroma_sample_position: u32,
}

/// Packed 32-bit flags for `StdVideoAV1TimingInfo` (`sizeof == 4`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoAV1TimingInfoFlags {
    pub bits: u32,
}

impl StdVideoAV1TimingInfoFlags {
    pub const EQUAL_PICTURE_INTERVAL: u32 = 1 << 0;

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

/// The timing information of an AV1 sequence (`sizeof == 16`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoAV1TimingInfo {
    /// The packed flags of the block.
    pub flags: StdVideoAV1TimingInfoFlags,
    /// The number of units a display tick covers.
    pub num_units_in_display_tick: u32,
    /// The number of units a second covers.
    pub time_scale: u32,
    /// The number of ticks between pictures, less one.
    pub num_ticks_per_picture_minus_1: u32,
}

/// The sequence header of an AV1 picture stream (`sizeof == 40` on 64-bit).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StdVideoAV1SequenceHeader {
    /// The packed flags of the header.
    pub flags: StdVideoAV1SequenceHeaderFlags,
    /// The profile of the stream (`StdVideoAV1Profile`).
    pub seq_profile: u32,
    /// The number of bits a frame width carries, less one.
    pub frame_width_bits_minus_1: u8,
    /// The number of bits a frame height carries, less one.
    pub frame_height_bits_minus_1: u8,
    /// The largest frame width, less one.
    pub max_frame_width_minus_1: u16,
    /// The largest frame height, less one.
    pub max_frame_height_minus_1: u16,
    /// The number of bits a frame identifier delta carries, less two.
    pub delta_frame_id_length_minus_2: u8,
    /// The number of bits an added frame identifier carries, less one.
    pub additional_frame_id_length_minus_1: u8,
    /// The number of bits an order hint carries, less one.
    pub order_hint_bits_minus_1: u8,
    /// Whether the stream forces integer motion vectors.
    pub seq_force_integer_mv: u8,
    /// Whether the stream forces the screen content tools.
    pub seq_force_screen_content_tools: u8,
    /// Reserved padding matching `uint8_t reserved1[5]`.
    pub reserved1: [u8; 5],
    /// Pointer to the colour configuration of the stream.
    pub p_color_config: *const StdVideoAV1ColorConfig,
    /// Pointer to the timing information of the stream (or NULL when absent).
    pub p_timing_info: *const StdVideoAV1TimingInfo,
}

impl Default for StdVideoAV1SequenceHeader {
    fn default() -> Self {
        Self {
            flags: StdVideoAV1SequenceHeaderFlags::default(),
            seq_profile: STD_VIDEO_AV1_PROFILE_MAIN,
            frame_width_bits_minus_1: 0,
            frame_height_bits_minus_1: 0,
            max_frame_width_minus_1: 0,
            max_frame_height_minus_1: 0,
            delta_frame_id_length_minus_2: 0,
            additional_frame_id_length_minus_1: 0,
            order_hint_bits_minus_1: 0,
            seq_force_integer_mv: 0,
            seq_force_screen_content_tools: 0,
            reserved1: [0; 5],
            p_color_config: null(),
            p_timing_info: null(),
        }
    }
}

/// The decoder model information of an AV1 operating point (`sizeof == 8`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoEncodeAV1DecoderModelInfo {
    /// The number of bits a buffer delay carries, less one.
    pub buffer_delay_length_minus_1: u8,
    /// The number of bits a buffer removal time carries, less one.
    pub buffer_removal_time_length_minus_1: u8,
    /// The number of bits a presentation time carries, less one.
    pub frame_presentation_time_length_minus_1: u8,
    /// Padding.
    pub reserved1: u8,
    /// The number of units a decoding tick covers.
    pub num_units_in_decoding_tick: u32,
}

/// Packed 32-bit flags for `StdVideoEncodeAV1OperatingPointInfo` (`sizeof == 4`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoEncodeAV1OperatingPointInfoFlags {
    pub bits: u32,
}

impl StdVideoEncodeAV1OperatingPointInfoFlags {
    pub const DECODER_MODEL_PRESENT_FOR_THIS_OP: u32 = 1 << 0;
    pub const LOW_DELAY_MODE_FLAG: u32 = 1 << 1;
    pub const INITIAL_DISPLAY_DELAY_PRESENT_FOR_THIS_OP: u32 = 1 << 2;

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

/// One operating point of an AV1 sequence (`sizeof == 20`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoEncodeAV1OperatingPointInfo {
    /// The packed flags of the operating point.
    pub flags: StdVideoEncodeAV1OperatingPointInfoFlags,
    /// The identifier of the operating point.
    pub operating_point_idc: u16,
    /// The level the operating point runs at.
    pub seq_level_idx: u8,
    /// The tier the operating point runs at.
    pub seq_tier: u8,
    /// The decoder buffer delay of the operating point.
    pub decoder_buffer_delay: u32,
    /// The encoder buffer delay of the operating point.
    pub encoder_buffer_delay: u32,
    /// The initial display delay of the operating point, less one.
    pub initial_display_delay_minus_1: u8,
}

/// Packed 32-bit flags for `StdVideoEncodeAV1PictureInfo` (`sizeof == 4`),
/// matching `vulkan_video_codec_av1std_encode.h` bit for bit.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoEncodeAV1PictureInfoFlags {
    pub bits: u32,
}

impl StdVideoEncodeAV1PictureInfoFlags {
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
    pub const SKIP_MODE_PRESENT: u32 = 1 << 17;
    pub const DELTA_Q_PRESENT: u32 = 1 << 18;
    pub const DELTA_LF_PRESENT: u32 = 1 << 19;
    pub const DELTA_LF_MULTI: u32 = 1 << 20;
    pub const SEGMENTATION_ENABLED: u32 = 1 << 21;
    pub const SEGMENTATION_UPDATE_MAP: u32 = 1 << 22;
    pub const SEGMENTATION_TEMPORAL_UPDATE: u32 = 1 << 23;
    pub const SEGMENTATION_UPDATE_DATA: u32 = 1 << 24;
    pub const USES_LR: u32 = 1 << 25;
    pub const USES_CHROMA_LR: u32 = 1 << 26;
    pub const SHOW_FRAME: u32 = 1 << 27;
    pub const SHOWABLE_FRAME: u32 = 1 << 28;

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

/// The extension header of an AV1 reference (`sizeof == 2`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoEncodeAV1ExtensionHeader {
    /// The temporal layer of the reference.
    pub temporal_id: u8,
    /// The spatial layer of the reference.
    pub spatial_id: u8,
}

/// The information one encoded AV1 picture carries (`sizeof == 152` on 64-bit).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StdVideoEncodeAV1PictureInfo {
    /// The packed flags of the picture.
    pub flags: StdVideoEncodeAV1PictureInfoFlags,
    /// The frame type of the picture.
    pub frame_type: u32,
    /// The presentation time of the picture.
    pub frame_presentation_time: u32,
    /// The identifier of the picture.
    pub current_frame_id: u32,
    /// The order hint of the picture.
    pub order_hint: u8,
    /// The primary reference of the picture.
    pub primary_ref_frame: u8,
    /// Which references the picture refreshes.
    pub refresh_frame_flags: u8,
    /// The denominator of the picture rate.
    pub coded_denom: u8,
    /// The rendered width of the picture, less one.
    pub render_width_minus_1: u16,
    /// The rendered height of the picture, less one.
    pub render_height_minus_1: u16,
    /// The interpolation filter of the picture.
    pub interpolation_filter: u32,
    /// The transform set of the picture (`TxMode`).
    pub tx_mode: u32,
    /// The quantiser delta resolution of the picture.
    pub delta_q_res: u8,
    /// The loop filter delta resolution of the picture.
    pub delta_lf_res: u8,
    /// The order hints of the references of the picture.
    pub ref_order_hint: [u8; STD_VIDEO_AV1_NUM_REF_FRAMES],
    /// The reference slots of the references of the picture.
    pub ref_frame_idx: [i8; STD_VIDEO_AV1_REFS_PER_FRAME],
    /// Reserved padding matching `uint8_t reserved1[3]`.
    pub reserved1: [u8; 3],
    /// The frame identifier deltas of the references of the picture.
    pub delta_frame_id_minus_1: [u32; STD_VIDEO_AV1_REFS_PER_FRAME],
    /// The tile layout of the picture, or null when the driver chooses it.
    pub p_tile_info: *const StdVideoAV1TileInfo,
    /// The quantiser settings of the picture, or null when the driver chooses them.
    pub p_quantization: *const StdVideoAV1Quantization,
    /// The segment settings of the picture, or null.
    pub p_segmentation: *const StdVideoAV1Segmentation,
    /// The loop filter settings of the picture, or null.
    pub p_loop_filter: *const StdVideoAV1LoopFilter,
    /// The adaptive filter settings of the picture, or null.
    pub p_cdef: *const StdVideoAV1CDEF,
    /// The loop restoration settings of the picture, or null.
    pub p_loop_restoration: *const StdVideoAV1LoopRestoration,
    /// The global motion settings of the picture, or null.
    pub p_global_motion: *const StdVideoAV1GlobalMotion,
    /// The extension header of the picture, or null.
    pub p_extension_header: *const StdVideoEncodeAV1ExtensionHeader,
    /// The buffer removal times of the picture, or null.
    pub p_buffer_removal_times: *const u32,
}

/// Packed 32-bit flags for `StdVideoEncodeAV1ReferenceInfo` (`sizeof == 4`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoEncodeAV1ReferenceInfoFlags {
    pub bits: u32,
}

impl StdVideoEncodeAV1ReferenceInfoFlags {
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

/// The information one AV1 reference carries (`sizeof == 24` on 64-bit).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StdVideoEncodeAV1ReferenceInfo {
    /// The packed flags of the reference.
    pub flags: StdVideoEncodeAV1ReferenceInfoFlags,
    /// The identifier of the reference frame (`RefFrameId`).
    pub ref_frame_id: u32,
    /// The frame type of the reference.
    pub frame_type: u32,
    /// The order hint of the reference (`OrderHint`).
    pub order_hint: u8,
    /// Reserved padding matching `uint8_t reserved1[3]`.
    pub reserved1: [u8; 3],
    /// The extension header of the reference, or null.
    pub p_extension_header: *const StdVideoEncodeAV1ExtensionHeader,
}

/// Packed 32-bit flags for `StdVideoAV1TileInfo` (`sizeof == 4`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoAV1TileInfoFlags {
    pub bits: u32,
}

impl StdVideoAV1TileInfoFlags {
    pub const UNIFORM_TILE_SPACING_FLAG: u32 = 1 << 0;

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

/// The tile layout of an AV1 picture (`sizeof == 48` on 64-bit).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StdVideoAV1TileInfo {
    /// The packed flags of the layout.
    pub flags: StdVideoAV1TileInfoFlags,
    /// The number of tile columns (`TileCols`).
    pub tile_cols: u8,
    /// The number of tile rows (`TileRows`).
    pub tile_rows: u8,
    /// The tile the context update covers.
    pub context_update_tile_id: u16,
    /// The size of a tile in bytes, less one.
    pub tile_size_bytes_minus_1: u8,
    /// Reserved padding matching `uint8_t reserved1[7]`.
    pub reserved1: [u8; 7],
    /// Pointer to the starting superblock column of each tile column.
    pub p_mi_col_starts: *const u16,
    /// Pointer to the starting superblock row of each tile row.
    pub p_mi_row_starts: *const u16,
    /// Pointer to the width of each tile column in superblocks, less one.
    pub p_width_in_sbs_minus1: *const u16,
    /// Pointer to the height of each tile row in superblocks, less one.
    pub p_height_in_sbs_minus1: *const u16,
}

/// Packed 32-bit flags for `StdVideoAV1Quantization` (`sizeof == 4`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoAV1QuantizationFlags {
    pub bits: u32,
}

impl StdVideoAV1QuantizationFlags {
    pub const USING_QMATRIX: u32 = 1 << 0;
    pub const DIFF_UV_DELTA: u32 = 1 << 1;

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

/// The quantiser settings of an AV1 picture (`sizeof == 16`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoAV1Quantization {
    /// The packed flags of the settings.
    pub flags: StdVideoAV1QuantizationFlags,
    /// The base quantiser index.
    pub base_q_idx: u8,
    /// The luma direct quantiser delta.
    pub delta_qy_dc: i8,
    /// The chroma direct quantiser delta.
    pub delta_qu_dc: i8,
    /// The chroma alternating quantiser delta.
    pub delta_qu_ac: i8,
    /// The second chroma direct quantiser delta.
    pub delta_qv_dc: i8,
    /// The second chroma alternating quantiser delta.
    pub delta_qv_ac: i8,
    /// The luma quantiser matrix index.
    pub qm_y: u8,
    /// The chroma quantiser matrix index.
    pub qm_u: u8,
    /// The second chroma quantiser matrix index.
    pub qm_v: u8,
}

/// The segment settings of an AV1 picture (`sizeof == 136`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StdVideoAV1Segmentation {
    /// Which segment features are in use.
    pub feature_enabled: [u8; STD_VIDEO_AV1_MAX_SEGMENTS],
    /// The value of each segment feature.
    pub feature_data: [[i16; STD_VIDEO_AV1_SEG_LVL_MAX]; STD_VIDEO_AV1_MAX_SEGMENTS],
}

/// Packed 32-bit flags for `StdVideoAV1LoopFilter` (`sizeof == 4`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoAV1LoopFilterFlags {
    pub bits: u32,
}

impl StdVideoAV1LoopFilterFlags {
    pub const LOOP_FILTER_DELTA_ENABLED: u32 = 1 << 0;
    pub const LOOP_FILTER_DELTA_UPDATE: u32 = 1 << 1;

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

/// The loop filter settings of an AV1 picture (`sizeof == 24`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoAV1LoopFilter {
    /// The packed flags of the settings.
    pub flags: StdVideoAV1LoopFilterFlags,
    /// The loop filter strength of each level.
    pub loop_filter_level: [u8; STD_VIDEO_AV1_MAX_LOOP_FILTER_STRENGTHS],
    /// The sharpness of the loop filter.
    pub loop_filter_sharpness: u8,
    /// Which reference deltas are updated.
    pub update_ref_delta: u8,
    /// The delta of each reference.
    pub loop_filter_ref_deltas: [i8; STD_VIDEO_AV1_TOTAL_REFS_PER_FRAME],
    /// Which mode deltas are updated.
    pub update_mode_delta: u8,
    /// The delta of each mode.
    pub loop_filter_mode_deltas: [i8; STD_VIDEO_AV1_LOOP_FILTER_ADJUSTMENTS],
}

/// The adaptive filter settings of an AV1 picture (`sizeof == 34`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoAV1CDEF {
    /// The damping of the filter.
    pub cdef_damping_minus_3: u8,
    /// The number of filter strengths.
    pub cdef_bits: u8,
    /// The luma primary strengths.
    pub cdef_y_pri_strength: [u8; STD_VIDEO_AV1_MAX_CDEF_FILTER_STRENGTHS],
    /// The luma secondary strengths.
    pub cdef_y_sec_strength: [u8; STD_VIDEO_AV1_MAX_CDEF_FILTER_STRENGTHS],
    /// The chroma primary strengths.
    pub cdef_uv_pri_strength: [u8; STD_VIDEO_AV1_MAX_CDEF_FILTER_STRENGTHS],
    /// The chroma secondary strengths.
    pub cdef_uv_sec_strength: [u8; STD_VIDEO_AV1_MAX_CDEF_FILTER_STRENGTHS],
}

/// The loop restoration settings of an AV1 picture (`sizeof == 20`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoAV1LoopRestoration {
    /// The restoration type of each plane.
    pub frame_restoration_type: [u32; STD_VIDEO_AV1_MAX_NUM_PLANES],
    /// The restoration size of each plane.
    pub loop_restoration_size: [u16; STD_VIDEO_AV1_MAX_NUM_PLANES],
}

/// The global motion settings of an AV1 picture (`sizeof == 200`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoAV1GlobalMotion {
    /// The type of each reference's global motion.
    pub gm_type: [u8; STD_VIDEO_AV1_NUM_REF_FRAMES],
    /// The parameters of each reference's global motion.
    pub gm_params: [[i32; STD_VIDEO_AV1_GLOBAL_MOTION_PARAMS]; STD_VIDEO_AV1_NUM_REF_FRAMES],
}

/// The AV1 encode capabilities returned by `vkGetPhysicalDeviceVideoCapabilitiesKHR`
/// (`sizeof == 128` on 64-bit).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeAV1CapabilitiesKHR {
    pub s_type: u32,
    pub p_next: *mut std::ffi::c_void,
    pub flags: u32,
    pub max_level: u32,
    pub coded_picture_alignment: crate::vulkan_video::VkExtent2D,
    pub max_tiles: crate::vulkan_video::VkExtent2D,
    pub min_tile_size: crate::vulkan_video::VkExtent2D,
    pub max_tile_size: crate::vulkan_video::VkExtent2D,
    pub superblock_sizes: u32,
    pub max_single_reference_count: u32,
    pub single_reference_name_mask: u32,
    pub max_unidirectional_compound_reference_count: u32,
    pub max_unidirectional_compound_group1_reference_count: u32,
    pub unidirectional_compound_reference_name_mask: u32,
    pub max_bidirectional_compound_reference_count: u32,
    pub max_bidirectional_compound_group1_reference_count: u32,
    pub max_bidirectional_compound_group2_reference_count: u32,
    pub bidirectional_compound_reference_name_mask: u32,
    pub max_temporal_layer_count: u32,
    pub max_spatial_layer_count: u32,
    pub max_operating_points: u32,
    pub min_q_index: u32,
    pub max_q_index: u32,
    pub prefers_gop_remaining_frames: u32,
    pub requires_gop_remaining_frames: u32,
    pub std_syntax_flags: u32,
}

/// The AV1 profile the Vulkan Video codec operation carries.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeAV1ProfileInfoKHR {
    /// The structure type.
    pub s_type: u32,
    /// The next structure in the chain.
    pub p_next: *const std::ffi::c_void,
    /// The profile of the stream.
    pub std_profile: u32,
}

/// The picture information the AV1 encode operation carries.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeAV1PictureInfoKHR {
    /// The structure type.
    pub s_type: u32,
    /// The next structure in the chain.
    pub p_next: *const std::ffi::c_void,
    /// The prediction mode of the picture.
    pub prediction_mode: u32,
    /// The rate control group of the picture.
    pub rate_control_group: u32,
    /// The quantiser index of the picture when rate control is off.
    pub constant_q_index: u32,
    /// The picture information.
    pub p_std_picture_info: *const StdVideoEncodeAV1PictureInfo,
    /// The slot each reference name sits in.
    pub reference_name_slot_indices: [i32; VK_MAX_VIDEO_AV1_REFERENCES_PER_FRAME],
    /// Whether the primary reference is used for probability data only.
    pub primary_reference_cdf_only: u32,
    /// Whether extension headers are written into the bitstream.
    pub generate_obu_extension_header: u32,
}

/// The reference information one AV1 encode slot carries.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeAV1DpbSlotInfoKHR {
    /// The structure type.
    pub s_type: u32,
    /// The next structure in the chain.
    pub p_next: *const std::ffi::c_void,
    /// The reference information.
    pub p_std_reference_info: *const StdVideoEncodeAV1ReferenceInfo,
}

/// The quantiser bounds of an AV1 rate control layer.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VkVideoEncodeAV1QIndexKHR {
    /// The bound for intra frames.
    pub intra_q_index: u32,
    /// The bound for predictive frames.
    pub predictive_q_index: u32,
    /// The bound for bi-predictive frames.
    pub bipredictive_q_index: u32,
}

/// The frame size bounds of an AV1 rate control layer.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VkVideoEncodeAV1FrameSizeKHR {
    /// The bound for intra frames.
    pub intra_frame_size: u32,
    /// The bound for predictive frames.
    pub predictive_frame_size: u32,
    /// The bound for bi-predictive frames.
    pub bipredictive_frame_size: u32,
}

/// The rate control settings of an AV1 encode session.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeAV1RateControlInfoKHR {
    /// The structure type.
    pub s_type: u32,
    /// The next structure in the chain.
    pub p_next: *const std::ffi::c_void,
    /// The flags of the settings.
    pub flags: u32,
    /// The number of frames a group of pictures covers.
    pub gop_frame_count: u32,
    /// The number of frames between key frames.
    pub key_frame_period: u32,
    /// The number of bi-predictive frames in a row.
    pub consecutive_bipredictive_frame_count: u32,
    /// The number of temporal layers.
    pub temporal_layer_count: u32,
}

/// The layer settings of an AV1 rate control layer.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeAV1RateControlLayerInfoKHR {
    /// The structure type.
    pub s_type: u32,
    /// The next structure in the chain.
    pub p_next: *const std::ffi::c_void,
    /// Whether the lower quantiser bound is used.
    pub use_min_q_index: u32,
    /// The lower quantiser bound.
    pub min_q_index: VkVideoEncodeAV1QIndexKHR,
    /// Whether the upper quantiser bound is used.
    pub use_max_q_index: u32,
    /// The upper quantiser bound.
    pub max_q_index: VkVideoEncodeAV1QIndexKHR,
    /// Whether the frame size bound is used.
    pub use_max_frame_size: u32,
    /// The frame size bound.
    pub max_frame_size: VkVideoEncodeAV1FrameSizeKHR,
}

/// The session settings an AV1 encode session carries.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeAV1SessionCreateInfoKHR {
    /// The structure type.
    pub s_type: u32,
    /// The next structure in the chain.
    pub p_next: *const std::ffi::c_void,
    /// Whether the level bound is used.
    pub use_max_level: u32,
    /// The level bound.
    pub max_level: u32,
}

/// The parameter sets an AV1 encode session carries.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeAV1SessionParametersCreateInfoKHR {
    /// The structure type.
    pub s_type: u32,
    /// The next structure in the chain.
    pub p_next: *const std::ffi::c_void,
    /// The sequence header of the stream.
    pub p_std_sequence_header: *const StdVideoAV1SequenceHeader,
    /// The decoder model information of the stream, or null.
    pub p_std_decoder_model_info: *const StdVideoEncodeAV1DecoderModelInfo,
    /// The number of operating points.
    pub std_operating_point_count: u32,
    /// The operating points of the stream.
    pub p_std_operating_points: *const StdVideoEncodeAV1OperatingPointInfo,
}

/// Owned AV1 sequence header, colour config, timing info, operating point, and
/// serialized `OBU_SEQUENCE_HEADER` bytes.
///
/// Call [`Av1SequenceHeader::std_sequence_header`] when handing the header to
/// Vulkan so `p_color_config` and `p_timing_info` always point at live memory
/// belonging to `self` even after moves or clones.
#[derive(Clone, Debug)]
pub struct Av1SequenceHeader {
    /// The sequence header fields (`p_color_config` and `p_timing_info` are
    /// bound on demand by [`Self::std_sequence_header`]).
    pub sequence_header: StdVideoAV1SequenceHeader,
    /// Owned colour configuration referenced by `p_color_config`.
    pub color_config: StdVideoAV1ColorConfig,
    /// Owned timing information referenced by `p_timing_info`.
    pub timing_info: StdVideoAV1TimingInfo,
    /// The operating point the driver codes against.
    pub operating_point: StdVideoEncodeAV1OperatingPointInfo,
    /// The sequence header as a standards-compliant AV1 `OBU_SEQUENCE_HEADER`.
    pub obu: Vec<u8>,
}

impl Av1SequenceHeader {
    /// Build a `StdVideoAV1SequenceHeader` whose `p_color_config` and
    /// `p_timing_info` pointers point directly at `&self.color_config` and
    /// `&self.timing_info`.
    ///
    /// The returned struct must not outlive `&self`.
    pub fn std_sequence_header(&self) -> StdVideoAV1SequenceHeader {
        let mut header = self.sequence_header;
        header.p_color_config = &self.color_config;
        header.p_timing_info = if header
            .flags
            .get(StdVideoAV1SequenceHeaderFlags::TIMING_INFO_PRESENT_FLAG)
        {
            &self.timing_info
        } else {
            null()
        };
        header
    }
}

/// Build the sequence header of an AV1 stream with explicit profile (`0` Main,
/// `1` High, `2` Professional), bit depth (`8`, `10`, `12`), and chroma
/// subsampling (`4:0:0`, `4:2:0`, `4:2:2`, `4:4:4`) per AV1 §5.5.2.
#[allow(clippy::too_many_arguments)]
pub fn av1_sequence_header_with_profile(
    width: u32,
    height: u32,
    fps: u32,
    seq_profile: u32,
    bit_depth: u8,
    mono_chrome: bool,
    subsampling_x: bool,
    subsampling_y: bool,
) -> Result<Av1SequenceHeader, String> {
    if !matches!(bit_depth, 8 | 10 | 12) {
        return Err(format!("Unsupported AV1 bit depth {bit_depth}"));
    }
    match seq_profile {
        STD_VIDEO_AV1_PROFILE_MAIN => {
            if bit_depth == 12 || (!mono_chrome && (!subsampling_x || !subsampling_y)) {
                return Err("AV1 Main profile (0) supports 8/10-bit 4:2:0 or monochrome".into());
            }
        }
        STD_VIDEO_AV1_PROFILE_HIGH => {
            if bit_depth == 12 || mono_chrome || subsampling_x || subsampling_y {
                return Err("AV1 High profile (1) requires 8/10-bit 4:4:4".into());
            }
        }
        STD_VIDEO_AV1_PROFILE_PROFESSIONAL => {
            if !mono_chrome {
                if bit_depth != 12 && !(subsampling_x && !subsampling_y) {
                    return Err(
                        "AV1 Professional profile (2) at 8/10-bit requires 4:2:2 or monochrome"
                            .into(),
                    );
                }
                if !subsampling_x && subsampling_y {
                    return Err("AV1 does not define 4:4:0 chroma subsampling".into());
                }
            }
        }
        _ => return Err(format!("Unsupported AV1 seq_profile {seq_profile}")),
    }

    let w = width.max(16);
    let h = height.max(16);
    let rate = fps.max(1);
    let w_bits = (32 - (w - 1).leading_zeros()).clamp(1, 16);
    let h_bits = (32 - (h - 1).leading_zeros()).clamp(1, 16);
    let level = av1_level_idx(w, h, rate);

    let mut flags = StdVideoAV1SequenceHeaderFlags::default();
    flags.set(StdVideoAV1SequenceHeaderFlags::ENABLE_ORDER_HINT, true);
    flags.set(StdVideoAV1SequenceHeaderFlags::ENABLE_CDEF, true);
    flags.set(
        StdVideoAV1SequenceHeaderFlags::TIMING_INFO_PRESENT_FLAG,
        true,
    );

    let mut color_flags = StdVideoAV1ColorConfigFlags::default();
    color_flags.set(StdVideoAV1ColorConfigFlags::MONO_CHROME, mono_chrome);
    color_flags.set(
        StdVideoAV1ColorConfigFlags::COLOR_DESCRIPTION_PRESENT_FLAG,
        true,
    );
    let color_config = StdVideoAV1ColorConfig {
        flags: color_flags,
        bit_depth,
        subsampling_x: if mono_chrome {
            1
        } else {
            u8::from(subsampling_x)
        },
        subsampling_y: if mono_chrome {
            1
        } else {
            u8::from(subsampling_y)
        },
        reserved1: 0,
        color_primaries: STD_VIDEO_AV1_COLOR_PRIMARIES_BT_709,
        transfer_characteristics: STD_VIDEO_AV1_TRANSFER_CHARACTERISTICS_BT_709,
        matrix_coefficients: STD_VIDEO_AV1_MATRIX_COEFFICIENTS_BT_709,
        chroma_sample_position: STD_VIDEO_AV1_CHROMA_SAMPLE_POSITION_UNKNOWN,
    };

    let mut timing_flags = StdVideoAV1TimingInfoFlags::default();
    timing_flags.set(StdVideoAV1TimingInfoFlags::EQUAL_PICTURE_INTERVAL, true);
    let timing_info = StdVideoAV1TimingInfo {
        flags: timing_flags,
        num_units_in_display_tick: 1,
        time_scale: rate,
        num_ticks_per_picture_minus_1: 0,
    };

    let sequence_header = StdVideoAV1SequenceHeader {
        flags,
        seq_profile,
        frame_width_bits_minus_1: (w_bits - 1) as u8,
        frame_height_bits_minus_1: (h_bits - 1) as u8,
        max_frame_width_minus_1: (w - 1) as u16,
        max_frame_height_minus_1: (h - 1) as u16,
        delta_frame_id_length_minus_2: 0,
        additional_frame_id_length_minus_1: 0,
        order_hint_bits_minus_1: 6,
        seq_force_integer_mv: STD_VIDEO_AV1_SELECT_INTEGER_MV,
        seq_force_screen_content_tools: 0,
        reserved1: [0; 5],
        p_color_config: null(),
        p_timing_info: null(),
    };

    let operating_point = StdVideoEncodeAV1OperatingPointInfo {
        flags: StdVideoEncodeAV1OperatingPointInfoFlags::default(),
        operating_point_idc: 0,
        seq_level_idx: level as u8,
        seq_tier: 0,
        decoder_buffer_delay: 0,
        encoder_buffer_delay: 0,
        initial_display_delay_minus_1: 0,
    };

    let obu = av1_sequence_header_obu(
        &sequence_header,
        &color_config,
        &timing_info,
        &operating_point,
    );
    Ok(Av1SequenceHeader {
        sequence_header,
        color_config,
        timing_info,
        operating_point,
        obu,
    })
}

/// Build the sequence header of an AV1 live stream.
///
/// The header carries the picture size, the picture rate and the colour
/// description, and is written both as the Khronos Vulkan Video Std structures
/// the driver reads and as the AV1 §5.5.1 `OBU_SEQUENCE_HEADER` a player reads.
pub fn av1_sequence_header(width: u32, height: u32, fps: u32, ten_bit: bool) -> Av1SequenceHeader {
    av1_sequence_header_with_profile(
        width,
        height,
        fps,
        STD_VIDEO_AV1_PROFILE_MAIN,
        if ten_bit { 10 } else { 8 },
        false,
        true,
        true,
    )
    .expect("Main 4:2:0 8/10-bit sequence header is always valid")
}

/// Write an AV1 §4.10.3 `uvlc()` value into `w`.
fn write_av1_uvlc(w: &mut RbspWriter, val: u32) {
    // AV1 uvlc() for val < u32::MAX has the identical bit pattern as Exp-Golomb
    // ue(val): leading_zeros 0-bits, a single 1-bit, then `leading_zeros` value bits.
    if val == u32::MAX {
        for _ in 0..32 {
            w.write_bit(false);
        }
        w.write_bit(true);
    } else {
        w.write_ue(val);
    }
}

/// Write the sequence header of an AV1 live stream as an AV1 §5.5.1
/// `OBU_SEQUENCE_HEADER` open bitstream unit.
fn av1_sequence_header_obu(
    std: &StdVideoAV1SequenceHeader,
    color: &StdVideoAV1ColorConfig,
    timing: &StdVideoAV1TimingInfo,
    operating_point: &StdVideoEncodeAV1OperatingPointInfo,
) -> Vec<u8> {
    let mut w = RbspWriter::new();
    let still = std.flags.get(StdVideoAV1SequenceHeaderFlags::STILL_PICTURE);
    let reduced = std
        .flags
        .get(StdVideoAV1SequenceHeaderFlags::REDUCED_STILL_PICTURE_HEADER);
    let timing_present = std
        .flags
        .get(StdVideoAV1SequenceHeaderFlags::TIMING_INFO_PRESENT_FLAG);
    let init_delay_present = std
        .flags
        .get(StdVideoAV1SequenceHeaderFlags::INITIAL_DISPLAY_DELAY_PRESENT_FLAG);
    let decoder_model_present = false;

    w.write_bits(std.seq_profile, 3);
    w.write_bit(still);
    w.write_bit(reduced);
    if reduced {
        w.write_bits(u32::from(operating_point.seq_level_idx), 5);
    } else {
        w.write_bit(timing_present);
        if timing_present {
            // timing_info() — AV1 spec §5.5.3
            w.write_bits(timing.num_units_in_display_tick, 32);
            w.write_bits(timing.time_scale, 32);
            let equal_interval = timing
                .flags
                .get(StdVideoAV1TimingInfoFlags::EQUAL_PICTURE_INTERVAL);
            w.write_bit(equal_interval);
            if equal_interval {
                write_av1_uvlc(&mut w, timing.num_ticks_per_picture_minus_1);
            }
            w.write_bit(decoder_model_present); // decoder_model_info_present_flag
        }
        w.write_bit(init_delay_present);
        w.write_bits(0, 5); // operating_points_cnt_minus_1 = 0 (1 operating point)
        w.write_bits(u32::from(operating_point.operating_point_idc), 12);
        w.write_bits(u32::from(operating_point.seq_level_idx), 5);
        if operating_point.seq_level_idx > 7 {
            w.write_bit(operating_point.seq_tier != 0);
        }
        if decoder_model_present {
            w.write_bit(
                operating_point.flags.get(
                    StdVideoEncodeAV1OperatingPointInfoFlags::DECODER_MODEL_PRESENT_FOR_THIS_OP,
                ),
            );
        }
        if init_delay_present {
            let op_delay = operating_point.flags.get(
                StdVideoEncodeAV1OperatingPointInfoFlags::INITIAL_DISPLAY_DELAY_PRESENT_FOR_THIS_OP,
            );
            w.write_bit(op_delay);
            if op_delay {
                w.write_bits(u32::from(operating_point.initial_display_delay_minus_1), 4);
            }
        }
    }

    w.write_bits(u32::from(std.frame_width_bits_minus_1), 4);
    w.write_bits(u32::from(std.frame_height_bits_minus_1), 4);
    let w_bits = std.frame_width_bits_minus_1 + 1;
    let h_bits = std.frame_height_bits_minus_1 + 1;
    w.write_bits(u32::from(std.max_frame_width_minus_1), w_bits);
    w.write_bits(u32::from(std.max_frame_height_minus_1), h_bits);

    if !reduced {
        let frame_id_present = std
            .flags
            .get(StdVideoAV1SequenceHeaderFlags::FRAME_ID_NUMBERS_PRESENT_FLAG);
        w.write_bit(frame_id_present);
        if frame_id_present {
            w.write_bits(u32::from(std.delta_frame_id_length_minus_2), 4);
            w.write_bits(u32::from(std.additional_frame_id_length_minus_1), 3);
        }
    }

    w.write_bit(
        std.flags
            .get(StdVideoAV1SequenceHeaderFlags::USE_128X128_SUPERBLOCK),
    );
    w.write_bit(
        std.flags
            .get(StdVideoAV1SequenceHeaderFlags::ENABLE_FILTER_INTRA),
    );
    w.write_bit(
        std.flags
            .get(StdVideoAV1SequenceHeaderFlags::ENABLE_INTRA_EDGE_FILTER),
    );

    if !reduced {
        w.write_bit(
            std.flags
                .get(StdVideoAV1SequenceHeaderFlags::ENABLE_INTERINTRA_COMPOUND),
        );
        w.write_bit(
            std.flags
                .get(StdVideoAV1SequenceHeaderFlags::ENABLE_MASKED_COMPOUND),
        );
        w.write_bit(
            std.flags
                .get(StdVideoAV1SequenceHeaderFlags::ENABLE_WARPED_MOTION),
        );
        w.write_bit(
            std.flags
                .get(StdVideoAV1SequenceHeaderFlags::ENABLE_DUAL_FILTER),
        );
        let enable_order_hint = std
            .flags
            .get(StdVideoAV1SequenceHeaderFlags::ENABLE_ORDER_HINT);
        w.write_bit(enable_order_hint);
        if enable_order_hint {
            w.write_bit(
                std.flags
                    .get(StdVideoAV1SequenceHeaderFlags::ENABLE_JNT_COMP),
            );
            w.write_bit(
                std.flags
                    .get(StdVideoAV1SequenceHeaderFlags::ENABLE_REF_FRAME_MVS),
            );
        }
        // Screen content tools and integer MV — AV1 spec §5.5.1
        if std.seq_force_screen_content_tools == STD_VIDEO_AV1_SELECT_SCREEN_CONTENT_TOOLS {
            w.write_bit(true); // seq_choose_screen_content_tools = 1
        } else {
            w.write_bit(false); // seq_choose_screen_content_tools = 0
            w.write_bit(std.seq_force_screen_content_tools != 0); // seq_force_screen_content_tools
        }
        if std.seq_force_screen_content_tools > 0 {
            if std.seq_force_integer_mv == STD_VIDEO_AV1_SELECT_INTEGER_MV {
                w.write_bit(true); // seq_choose_integer_mv = 1
            } else {
                w.write_bit(false); // seq_choose_integer_mv = 0
                w.write_bit(std.seq_force_integer_mv != 0); // seq_force_integer_mv
            }
        }
        if enable_order_hint {
            w.write_bits(u32::from(std.order_hint_bits_minus_1), 3);
        }
    }

    w.write_bit(
        std.flags
            .get(StdVideoAV1SequenceHeaderFlags::ENABLE_SUPERRES),
    );
    w.write_bit(std.flags.get(StdVideoAV1SequenceHeaderFlags::ENABLE_CDEF));
    w.write_bit(
        std.flags
            .get(StdVideoAV1SequenceHeaderFlags::ENABLE_RESTORATION),
    );

    // color_config() — AV1 spec §5.5.2
    let high_bitdepth = color.bit_depth > 8;
    w.write_bit(high_bitdepth);
    if std.seq_profile == STD_VIDEO_AV1_PROFILE_PROFESSIONAL && high_bitdepth {
        w.write_bit(color.bit_depth >= 12); // twelve_bit
    }
    let mono_chrome = if std.seq_profile == STD_VIDEO_AV1_PROFILE_HIGH {
        false
    } else {
        let m = color.flags.get(StdVideoAV1ColorConfigFlags::MONO_CHROME);
        w.write_bit(m);
        m
    };
    let color_desc_present = color
        .flags
        .get(StdVideoAV1ColorConfigFlags::COLOR_DESCRIPTION_PRESENT_FLAG);
    w.write_bit(color_desc_present);
    let (cp, tc, mc) = if color_desc_present {
        w.write_bits(color.color_primaries, 8);
        w.write_bits(color.transfer_characteristics, 8);
        w.write_bits(color.matrix_coefficients, 8);
        (
            color.color_primaries,
            color.transfer_characteristics,
            color.matrix_coefficients,
        )
    } else {
        (
            STD_VIDEO_AV1_COLOR_PRIMARIES_UNSPECIFIED,
            STD_VIDEO_AV1_TRANSFER_CHARACTERISTICS_UNSPECIFIED,
            STD_VIDEO_AV1_MATRIX_COEFFICIENTS_UNSPECIFIED,
        )
    };
    if mono_chrome {
        w.write_bit(color.flags.get(StdVideoAV1ColorConfigFlags::COLOR_RANGE));
    } else if !(cp == 1 && tc == 13 && mc == 0) {
        w.write_bit(color.flags.get(StdVideoAV1ColorConfigFlags::COLOR_RANGE));
        let (sub_x, sub_y) = if std.seq_profile == STD_VIDEO_AV1_PROFILE_MAIN {
            (1u8, 1u8)
        } else if std.seq_profile == STD_VIDEO_AV1_PROFILE_HIGH {
            (0u8, 0u8)
        } else if color.bit_depth >= 12 {
            w.write_bit(color.subsampling_x != 0);
            if color.subsampling_x != 0 {
                w.write_bit(color.subsampling_y != 0);
                (1u8, u8::from(color.subsampling_y != 0))
            } else {
                (0u8, 0u8)
            }
        } else {
            (1u8, 0u8)
        };
        if sub_x != 0 && sub_y != 0 {
            w.write_bits(color.chroma_sample_position, 2);
        }
        w.write_bit(
            color
                .flags
                .get(StdVideoAV1ColorConfigFlags::SEPARATE_UV_DELTA_Q),
        );
    }

    w.write_bit(
        std.flags
            .get(StdVideoAV1SequenceHeaderFlags::FILM_GRAIN_PARAMS_PRESENT),
    );

    let payload = finish_av1_obu_bits(w);
    let mut out = Vec::with_capacity(payload.len() + 4);
    out.push(0x0A); // OBU_SEQUENCE_HEADER (type=1), obu_has_size_field=1
    write_obu_leb128(&mut out, payload.len());
    out.extend_from_slice(&payload);
    out
}

/// Decoded fields extracted from an AV1 `OBU_SEQUENCE_HEADER` per AV1 §5.5.1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedAv1SequenceHeader {
    pub seq_profile: u8,
    pub still_picture: bool,
    pub reduced_still_picture_header: bool,
    pub operating_point_idc: u16,
    pub seq_level_idx: u8,
    pub seq_tier: u8,
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub mono_chrome: bool,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub time_scale: Option<u32>,
    pub num_units_in_display_tick: Option<u32>,
    pub enable_order_hint: bool,
    pub enable_cdef: bool,
    pub film_grain_params_present: bool,
}

struct ObuBitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> ObuBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn read(&mut self, bits: usize) -> Result<u32, String> {
        if bits == 0 {
            return Ok(0);
        }
        if bits > 32 || self.bit_pos + bits > self.data.len() * 8 {
            return Err("Truncated AV1 sequence header OBU".into());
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

    fn read_uvlc(&mut self) -> Result<u32, String> {
        let mut leading_zeros = 0usize;
        loop {
            let done = self.read(1)?;
            if done != 0 {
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
}

/// Parse an AV1 `OBU_SEQUENCE_HEADER` per AV1 Bitstream Specification §5.5.1.
pub fn parse_av1_sequence_header_obu(obu: &[u8]) -> Result<ParsedAv1SequenceHeader, String> {
    if obu.is_empty() {
        return Err("Empty AV1 OBU".into());
    }
    let header = obu[0];
    if (header & 0x80) != 0 {
        return Err("AV1 OBU forbidden bit is set".into());
    }
    let obu_type = (header >> 3) & 0x0F;
    if obu_type != 1 {
        return Err(format!("Expected OBU_SEQUENCE_HEADER (1), got {obu_type}"));
    }
    let has_ext = (header & 0x04) != 0;
    let has_size = (header & 0x02) != 0;
    let mut off = 1usize;
    if has_ext {
        if off >= obu.len() {
            return Err("Truncated AV1 OBU extension header".into());
        }
        off += 1;
    }
    let payload = if has_size {
        let mut size = 0usize;
        let mut shift = 0usize;
        let mut done = false;
        while off < obu.len() && shift < 56 {
            let b = obu[off];
            off += 1;
            size |= ((b & 0x7F) as usize) << shift;
            if (b & 0x80) == 0 {
                done = true;
                break;
            }
            shift += 7;
        }
        if !done || off + size > obu.len() {
            return Err("Truncated AV1 OBU payload".into());
        }
        &obu[off..off + size]
    } else {
        &obu[off..]
    };

    let mut br = ObuBitReader::new(payload);
    let seq_profile = br.read(3)? as u8;
    let still_picture = br.read(1)? != 0;
    let reduced_still_picture_header = br.read(1)? != 0;

    let mut time_scale = None;
    let mut num_units_in_display_tick = None;
    let mut operating_point_idc = 0u16;
    let mut seq_level_idx = 0u8;
    let mut seq_tier = 0u8;

    if reduced_still_picture_header {
        seq_level_idx = br.read(5)? as u8;
    } else {
        let timing_present = br.read(1)? != 0;
        let mut decoder_model_present = false;
        let mut buffer_delay_len = 0usize;
        if timing_present {
            num_units_in_display_tick = Some(br.read(32)?);
            time_scale = Some(br.read(32)?);
            let equal_interval = br.read(1)? != 0;
            if equal_interval {
                let _ = br.read_uvlc()?;
            }
            decoder_model_present = br.read(1)? != 0;
            if decoder_model_present {
                buffer_delay_len = br.read(5)? as usize + 1;
                let _ = br.read(32)?;
                let _ = br.read(5)?;
                let _ = br.read(5)?;
            }
        }
        let init_delay_present = br.read(1)? != 0;
        let op_cnt_minus_1 = br.read(5)?;
        for i in 0..=op_cnt_minus_1 {
            let idc = br.read(12)? as u16;
            let lvl = br.read(5)? as u8;
            let tier = if lvl > 7 { br.read(1)? as u8 } else { 0 };
            if i == 0 {
                operating_point_idc = idc;
                seq_level_idx = lvl;
                seq_tier = tier;
            }
            if decoder_model_present && br.read(1)? != 0 {
                let _ = br.read(buffer_delay_len)?;
                let _ = br.read(buffer_delay_len)?;
                let _ = br.read(1)?;
            }
            if init_delay_present && br.read(1)? != 0 {
                let _ = br.read(4)?;
            }
        }
    }

    let w_bits = br.read(4)? as usize + 1;
    let h_bits = br.read(4)? as usize + 1;
    let width = br.read(w_bits)? + 1;
    let height = br.read(h_bits)? + 1;

    if !reduced_still_picture_header && br.read(1)? != 0 {
        let _ = br.read(4)?;
        let _ = br.read(3)?;
    }

    let _use_128x128 = br.read(1)?;
    let _enable_filter_intra = br.read(1)?;
    let _enable_intra_edge = br.read(1)?;

    let mut enable_order_hint = false;
    if !reduced_still_picture_header {
        let _ = br.read(4)?; // interintra, masked, warped, dual
        enable_order_hint = br.read(1)? != 0;
        if enable_order_hint {
            let _ = br.read(2)?; // jnt_comp, ref_frame_mvs
        }
        let choose_sct = br.read(1)? != 0;
        let force_sct = if choose_sct { 2 } else { br.read(1)? };
        if force_sct > 0 && br.read(1)? == 0 {
            let _ = br.read(1)?;
        }
        if enable_order_hint {
            let _ = br.read(3)?;
        }
    }

    let _enable_superres = br.read(1)?;
    let enable_cdef = br.read(1)? != 0;
    let _enable_restoration = br.read(1)?;

    // color_config()
    let high_bitdepth = br.read(1)? != 0;
    let bit_depth = if seq_profile == 2 && high_bitdepth {
        if br.read(1)? != 0 {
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
        br.read(1)? != 0
    };
    let color_desc_present = br.read(1)? != 0;
    let (color_primaries, transfer_characteristics, matrix_coefficients) = if color_desc_present {
        (br.read(8)? as u8, br.read(8)? as u8, br.read(8)? as u8)
    } else {
        (2, 2, 2)
    };
    if mono_chrome {
        let _ = br.read(1)?; // color_range
    } else if !(color_primaries == 1 && transfer_characteristics == 13 && matrix_coefficients == 0)
    {
        let _ = br.read(1)?; // color_range
        let (sub_x, sub_y) = if seq_profile == 0 {
            (1u8, 1u8)
        } else if seq_profile == 1 {
            (0u8, 0u8)
        } else if bit_depth == 12 {
            let sx = br.read(1)? as u8;
            let sy = if sx != 0 { br.read(1)? as u8 } else { 0 };
            (sx, sy)
        } else {
            (1u8, 0u8)
        };
        if sub_x != 0 && sub_y != 0 {
            let _ = br.read(2)?; // chroma_sample_position
        }
        let _ = br.read(1)?; // separate_uv_delta_q
    }
    let film_grain_params_present = br.read(1)? != 0;

    Ok(ParsedAv1SequenceHeader {
        seq_profile,
        still_picture,
        reduced_still_picture_header,
        operating_point_idc,
        seq_level_idx,
        seq_tier,
        width,
        height,
        bit_depth,
        mono_chrome,
        color_primaries,
        transfer_characteristics,
        matrix_coefficients,
        time_scale,
        num_units_in_display_tick,
        enable_order_hint,
        enable_cdef,
        film_grain_params_present,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn the_av1_video_standard_layouts_match_the_khronos_registry() {
        // Exact sizes from Khronos Vulkan-Headers `vulkan_video_codec_av1std.h`
        // and `vulkan_video_codec_av1std_encode.h` (verified against GCC C ABI).
        assert_eq!(size_of::<StdVideoAV1SequenceHeaderFlags>(), 4);
        assert_eq!(size_of::<StdVideoAV1ColorConfigFlags>(), 4);
        assert_eq!(size_of::<StdVideoAV1ColorConfig>(), 24);
        assert_eq!(size_of::<StdVideoAV1TimingInfoFlags>(), 4);
        assert_eq!(size_of::<StdVideoAV1TimingInfo>(), 16);
        assert_eq!(size_of::<StdVideoEncodeAV1DecoderModelInfo>(), 8);
        assert_eq!(size_of::<StdVideoEncodeAV1ExtensionHeader>(), 2);
        assert_eq!(size_of::<StdVideoEncodeAV1OperatingPointInfoFlags>(), 4);
        assert_eq!(size_of::<StdVideoEncodeAV1OperatingPointInfo>(), 20);
        assert_eq!(size_of::<StdVideoEncodeAV1PictureInfoFlags>(), 4);
        assert_eq!(size_of::<StdVideoEncodeAV1ReferenceInfoFlags>(), 4);
        assert_eq!(size_of::<StdVideoAV1TileInfoFlags>(), 4);
        assert_eq!(size_of::<StdVideoAV1QuantizationFlags>(), 4);
        assert_eq!(size_of::<StdVideoAV1Quantization>(), 16);
        assert_eq!(size_of::<StdVideoAV1Segmentation>(), 136);
        assert_eq!(size_of::<StdVideoAV1LoopFilterFlags>(), 4);
        assert_eq!(size_of::<StdVideoAV1LoopFilter>(), 24);
        assert_eq!(size_of::<StdVideoAV1CDEF>(), 34);
        assert_eq!(size_of::<StdVideoAV1LoopRestoration>(), 20);
        assert_eq!(size_of::<StdVideoAV1GlobalMotion>(), 200);
        assert_eq!(size_of::<VkVideoEncodeAV1QIndexKHR>(), 12);
        assert_eq!(size_of::<VkVideoEncodeAV1FrameSizeKHR>(), 12);

        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(size_of::<StdVideoAV1SequenceHeader>(), 40);
            assert_eq!(offset_of!(StdVideoAV1SequenceHeader, seq_profile), 4);
            assert_eq!(
                offset_of!(StdVideoAV1SequenceHeader, frame_width_bits_minus_1),
                8
            );
            assert_eq!(
                offset_of!(StdVideoAV1SequenceHeader, max_frame_width_minus_1),
                10
            );
            assert_eq!(offset_of!(StdVideoAV1SequenceHeader, reserved1), 19);
            assert_eq!(offset_of!(StdVideoAV1SequenceHeader, p_color_config), 24);
            assert_eq!(offset_of!(StdVideoAV1SequenceHeader, p_timing_info), 32);

            assert_eq!(size_of::<StdVideoEncodeAV1PictureInfo>(), 152);
            assert_eq!(align_of::<StdVideoEncodeAV1PictureInfo>(), 8);
            assert_eq!(offset_of!(StdVideoEncodeAV1PictureInfo, ref_order_hint), 34);
            assert_eq!(offset_of!(StdVideoEncodeAV1PictureInfo, ref_frame_idx), 42);
            assert_eq!(offset_of!(StdVideoEncodeAV1PictureInfo, reserved1), 49);
            assert_eq!(
                offset_of!(StdVideoEncodeAV1PictureInfo, delta_frame_id_minus_1),
                52
            );
            assert_eq!(offset_of!(StdVideoEncodeAV1PictureInfo, p_tile_info), 80);
            assert_eq!(
                offset_of!(StdVideoEncodeAV1PictureInfo, p_buffer_removal_times),
                144
            );

            assert_eq!(size_of::<StdVideoEncodeAV1ReferenceInfo>(), 24);
            assert_eq!(offset_of!(StdVideoEncodeAV1ReferenceInfo, order_hint), 12);
            assert_eq!(offset_of!(StdVideoEncodeAV1ReferenceInfo, reserved1), 13);
            assert_eq!(
                offset_of!(StdVideoEncodeAV1ReferenceInfo, p_extension_header),
                16
            );

            assert_eq!(size_of::<StdVideoAV1TileInfo>(), 48);
            assert_eq!(offset_of!(StdVideoAV1TileInfo, reserved1), 9);
            assert_eq!(offset_of!(StdVideoAV1TileInfo, p_mi_col_starts), 16);

            assert_eq!(size_of::<VkVideoEncodeAV1CapabilitiesKHR>(), 128);
            assert_eq!(size_of::<VkVideoEncodeAV1ProfileInfoKHR>(), 24);
        }
    }

    #[test]
    fn the_av1_sequence_header_obu_roundtrips_with_exact_geometry_and_colorimetry() {
        for &(w, h, fps, ten_bit, expected_level) in &[
            (1920u32, 1080u32, 60u32, false, 9u8),
            (3840, 2160, 30, true, 12),
            (3840, 2160, 60, false, 13),
            (3840, 2160, 120, false, 14),
            (7680, 4320, 30, true, 16),
            (7680, 4320, 60, false, 17),
            (7680, 4320, 120, false, 18),
            (1280, 720, 24, false, 8),
        ] {
            let header = av1_sequence_header(w, h, fps, ten_bit);
            let std_hdr = header.std_sequence_header();
            assert_eq!(std_hdr.max_frame_width_minus_1, (w - 1) as u16);
            assert_eq!(std_hdr.max_frame_height_minus_1, (h - 1) as u16);
            assert!(!std_hdr.p_color_config.is_null());
            assert!(!std_hdr.p_timing_info.is_null());
            assert_eq!(
                std_hdr.p_color_config,
                &header.color_config as *const StdVideoAV1ColorConfig
            );
            assert_eq!(
                std_hdr.p_timing_info,
                &header.timing_info as *const StdVideoAV1TimingInfo
            );

            let parsed = parse_av1_sequence_header_obu(&header.obu)
                .expect("serialized OBU must parse per AV1 §5.5.1");
            assert_eq!(parsed.seq_profile, 0);
            assert!(!parsed.still_picture);
            assert!(!parsed.reduced_still_picture_header);
            assert_eq!(parsed.operating_point_idc, 0);
            assert_eq!(parsed.seq_level_idx, expected_level);
            assert_eq!(parsed.seq_tier, 0);
            assert_eq!(parsed.width, w);
            assert_eq!(parsed.height, h);
            assert_eq!(parsed.bit_depth, if ten_bit { 10 } else { 8 });
            assert!(!parsed.mono_chrome);
            assert_eq!(parsed.color_primaries, 1);
            assert_eq!(parsed.transfer_characteristics, 1);
            assert_eq!(parsed.matrix_coefficients, 1);
            assert_eq!(parsed.time_scale, Some(fps));
            assert_eq!(parsed.num_units_in_display_tick, Some(1));
            assert!(parsed.enable_order_hint);
            assert!(parsed.enable_cdef);
            assert!(!parsed.film_grain_params_present);

            // Also verify Av1ObuPacker extracts matching av1C metadata from the OBU.
            let mut stream = header.obu.clone();
            stream.extend_from_slice(&[0x32, 0x04, 0x00, 0x11, 0x22, 0x33]); // OBU_FRAME keyframe
            let mut packer = crate::h264_annexb::Av1ObuPacker::new();
            let packed = packer
                .pack_obu_stream(&stream)
                .expect("Av1ObuPacker must pack generated AV1 sequence header");
            let av1c = packed.config_record.expect("av1C must be emitted");
            assert_eq!(av1c[0], 0x81);
            assert_eq!(av1c[1], expected_level);
            assert_eq!((av1c[2] & 0x40) != 0, ten_bit);
        }
    }
}
