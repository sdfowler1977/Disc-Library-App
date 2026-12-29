//! Pure-Rust dynamic Vulkan Video (`VK_KHR_video_encode_h264` &
//! `VK_KHR_video_encode_h265`) live hardware encoder for Linux NVIDIA, AMD
//! Mesa RADV, and Intel Mesa ANV GPUs.
//!
//! Zero external binaries, zero third-party Vulkan SDK crates: loads
//! `libvulkan.so.1` dynamically at runtime via `dlopen` / `vkGetInstanceProcAddr`
//! / `vkGetDeviceProcAddr`, drives the dedicated `VK_QUEUE_VIDEO_ENCODE_BIT_KHR`
//! queue family with exact Khronos Vulkan 1.3 + `VK_KHR_video_encode_queue`
//! binary ABI structures, queries the exact encoded bitstream length via
//! `VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR`, and packs driver-emitted Annex-B
//! VPS/SPS/PPS + slices through `LiveBitstreamPacker`.

// Exact Khronos Vulkan 1.3 + VK_KHR_video_encode_queue ABI constants (tested on all OSes).
pub const VK_API_VERSION_1_3: u32 = (1 << 22) | (3 << 12);
pub const VK_SUCCESS: i32 = 0;
pub const VK_QUEUE_VIDEO_ENCODE_BIT_KHR: u32 = 0x0000_0040;

pub const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
pub const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
pub const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
pub const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
pub const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
pub const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
pub const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
pub const VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO: u32 = 11;
pub const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
pub const VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO: u32 = 14;
pub const VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO: u32 = 15;
pub const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
pub const VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER: u32 = 45;

// VK_KHR_video_queue (extension 24)
pub const VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR: u32 = 1_000_023_000;
pub const VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR: u32 = 1_000_023_001;
pub const VK_STRUCTURE_TYPE_VIDEO_SESSION_CREATE_INFO_KHR: u32 = 1_000_023_004;
pub const VK_STRUCTURE_TYPE_VIDEO_SESSION_PARAMETERS_CREATE_INFO_KHR: u32 = 1_000_023_006;
pub const VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR: u32 = 1_000_023_008;
pub const VK_STRUCTURE_TYPE_VIDEO_END_CODING_INFO_KHR: u32 = 1_000_023_009;
pub const VK_STRUCTURE_TYPE_VIDEO_CODING_CONTROL_INFO_KHR: u32 = 1_000_023_010;
pub const VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR: u32 = 1_000_023_011;
pub const VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR: u32 = 1_000_023_013;
pub const VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR: u32 = 1_000_023_014;
pub const VK_STRUCTURE_TYPE_BIND_VIDEO_SESSION_MEMORY_INFO_KHR: u32 = 1_000_023_016;

// VK_KHR_video_encode_queue (extension 300)
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_INFO_KHR: u32 = 1_000_299_000;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_RATE_CONTROL_INFO_KHR: u32 = 1_000_299_001;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_RATE_CONTROL_LAYER_INFO_KHR: u32 = 1_000_299_002;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_USAGE_INFO_KHR: u32 = 1_000_299_004;
pub const VK_STRUCTURE_TYPE_QUERY_POOL_VIDEO_ENCODE_FEEDBACK_CREATE_INFO_KHR: u32 = 1_000_299_005;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_SESSION_PARAMETERS_GET_INFO_KHR: u32 = 1_000_299_007;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_SESSION_PARAMETERS_FEEDBACK_INFO_KHR: u32 = 1_000_299_008;

// VK_KHR_video_encode_h264 (extension 39)
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_ADD_INFO_KHR: u32 = 1_000_038_002;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_CREATE_INFO_KHR: u32 =
    1_000_038_003;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PICTURE_INFO_KHR: u32 = 1_000_038_004;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_DPB_SLOT_INFO_KHR: u32 = 1_000_038_005;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_NALU_SLICE_INFO_KHR: u32 = 1_000_038_006;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PROFILE_INFO_KHR: u32 = 1_000_038_008;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_SESSION_PARAMETERS_GET_INFO_KHR: u32 = 1_000_038_012;

// VK_KHR_video_encode_h265 (extension 40)
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_SESSION_PARAMETERS_ADD_INFO_KHR: u32 = 1_000_039_002;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_SESSION_PARAMETERS_CREATE_INFO_KHR: u32 =
    1_000_039_003;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_PICTURE_INFO_KHR: u32 = 1_000_039_004;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_DPB_SLOT_INFO_KHR: u32 = 1_000_039_005;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_NALU_SLICE_SEGMENT_INFO_KHR: u32 = 1_000_039_006;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_PROFILE_INFO_KHR: u32 = 1_000_039_008;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_SESSION_PARAMETERS_GET_INFO_KHR: u32 = 1_000_039_012;

pub const VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR: u32 = 0x0001_0000;
pub const VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR: u32 = 0x0002_0000;
pub const VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR: u32 = 0x0000_0002;
pub const VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR: u32 = 0x0000_0001;
pub const VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR: u32 = 0x0000_0004;

pub const VK_VIDEO_ENCODE_RATE_CONTROL_MODE_CBR_BIT_KHR: u32 = 0x0000_0002;
pub const VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR: u32 = 0x0000_0001;
pub const VK_VIDEO_CODING_CONTROL_ENCODE_RATE_CONTROL_BIT_KHR: u32 = 0x0000_0002;
pub const VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR: u32 = 1_000_299_000;
pub const VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BUFFER_OFFSET_BIT_KHR: u32 = 0x0000_0001;
pub const VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BYTES_WRITTEN_BIT_KHR: u32 = 0x0000_0002;

pub const VK_FORMAT_G8_B8R8_2PLANE_420_UNORM: u32 = 1_000_156_003;
pub const VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16: u32 = 1_000_156_016;

pub const VK_IMAGE_LAYOUT_UNDEFINED: u32 = 0;
pub const VK_IMAGE_LAYOUT_PREINITIALIZED: u32 = 8;
pub const VK_IMAGE_LAYOUT_VIDEO_ENCODE_SRC_KHR: u32 = 1_000_299_001;
pub const VK_IMAGE_LAYOUT_VIDEO_ENCODE_DPB_KHR: u32 = 1_000_299_002;

pub const VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR: u32 = 0x0000_4000;
pub const VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR: u32 = 0x0000_8000;
pub const VK_BUFFER_USAGE_VIDEO_ENCODE_DST_BIT_KHR: u32 = 0x0000_8000;
pub const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x0000_0002;
pub const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x0000_0004;

pub const VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR: u32 = 0x0004_0000;
pub const VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR: u32 = 0x0000_0004;

pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_CAPABILITIES_KHR: u32 = 1_000_513_000;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_SESSION_PARAMETERS_CREATE_INFO_KHR: u32 =
    1_000_513_001;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PICTURE_INFO_KHR: u32 = 1_000_513_002;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_DPB_SLOT_INFO_KHR: u32 = 1_000_513_003;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_ENCODE_AV1_FEATURES_KHR: u32 = 1_000_513_004;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PROFILE_INFO_KHR: u32 = 1_000_513_005;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_RATE_CONTROL_INFO_KHR: u32 = 1_000_513_006;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_RATE_CONTROL_LAYER_INFO_KHR: u32 = 1_000_513_007;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_QUALITY_LEVEL_PROPERTIES_KHR: u32 = 1_000_513_008;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_SESSION_CREATE_INFO_KHR: u32 = 1_000_513_009;
pub const VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_GOP_REMAINING_FRAME_INFO_KHR: u32 = 1_000_513_010;

pub const VK_VIDEO_ENCODE_AV1_PREDICTION_MODE_INTRA_ONLY_KHR: u32 = 0;
pub const VK_VIDEO_ENCODE_AV1_PREDICTION_MODE_SINGLE_REFERENCE_KHR: u32 = 1;
pub const VK_VIDEO_ENCODE_AV1_PREDICTION_MODE_UNIDIRECTIONAL_COMPOUND_KHR: u32 = 2;
pub const VK_VIDEO_ENCODE_AV1_PREDICTION_MODE_BIDIRECTIONAL_COMPOUND_KHR: u32 = 3;

pub const VK_VIDEO_ENCODE_AV1_RATE_CONTROL_GROUP_INTRA_KHR: u32 = 0;
pub const VK_VIDEO_ENCODE_AV1_RATE_CONTROL_GROUP_PREDICTIVE_KHR: u32 = 1;
pub const VK_VIDEO_ENCODE_AV1_RATE_CONTROL_GROUP_BIPREDICTIVE_KHR: u32 = 2;

/// The encoder lays the group of pictures out as a regular group.
pub const VK_VIDEO_ENCODE_AV1_RATE_CONTROL_REGULAR_GOP_BIT_KHR: u32 = 0x0000_0001;

/// The number of reference frames a picture may name.
pub const VK_MAX_VIDEO_AV1_REFERENCES_PER_FRAME_KHR: usize = 7;

/// The number of reference frames the decoder buffer holds.
pub const STD_VIDEO_AV1_NUM_REF_FRAMES: usize = 8;

/// The number of references a picture may name.
pub const STD_VIDEO_AV1_REFS_PER_FRAME: usize = 7;

/// The number of references the loop filter adjusts.
pub const STD_VIDEO_AV1_TOTAL_REFS_PER_FRAME: usize = 8;

/// The number of loop filter strengths.
pub const STD_VIDEO_AV1_MAX_LOOP_FILTER_STRENGTHS: usize = 4;

/// The number of loop filter mode adjustments.
pub const STD_VIDEO_AV1_LOOP_FILTER_ADJUSTMENTS: usize = 2;

/// The number of segments the segmentation map holds.
pub const STD_VIDEO_AV1_MAX_SEGMENTS: usize = 8;

/// The number of levels each segment holds.
pub const STD_VIDEO_AV1_SEG_LVL_MAX: usize = 8;

/// The number of planes the loop restoration covers.
pub const STD_VIDEO_AV1_MAX_NUM_PLANES: usize = 3;

/// The number of global motion parameters a reference carries.
pub const STD_VIDEO_AV1_GLOBAL_MOTION_PARAMS: usize = 6;

/// The number of compass filter strengths.
pub const STD_VIDEO_AV1_MAX_CDEF_FILTER_STRENGTHS: usize = 8;

/// The colour primaries the sequence header may declare.
pub const STD_VIDEO_AV1_COLOR_PRIMARIES_BT709: u32 = 1;
/// The transfer characteristics the sequence header may declare.
pub const STD_VIDEO_AV1_TRANSFER_CHARACTERISTICS_BT709: u32 = 1;
/// The matrix coefficients the sequence header may declare.
pub const STD_VIDEO_AV1_MATRIX_COEFFICIENTS_BT709: u32 = 1;

/// The chroma sample position the sequence header may declare.
pub const STD_VIDEO_AV1_CHROMA_SAMPLE_POSITION_UNKNOWN: u32 = 0;
/// The chroma sample position the sequence header may declare.
pub const STD_VIDEO_AV1_CHROMA_SAMPLE_POSITION_VERTICAL: u32 = 1;

/// The frame type a picture may carry.
pub const STD_VIDEO_AV1_FRAME_TYPE_KEY: u32 = 0;
/// The frame type a picture may carry.
pub const STD_VIDEO_AV1_FRAME_TYPE_INTER: u32 = 1;
/// The frame type a picture may carry.
pub const STD_VIDEO_AV1_FRAME_TYPE_INTRA_ONLY: u32 = 2;
/// The frame type a picture may carry.
pub const STD_VIDEO_AV1_FRAME_TYPE_SWITCH: u32 = 3;

/// The interpolation filter a picture may declare.
pub const STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP: u32 = 0;
/// The interpolation filter a picture may declare.
pub const STD_VIDEO_AV1_INTERPOLATION_FILTER_SWITCHABLE: u32 = 4;

/// The transform block size mode a picture may declare.
pub const STD_VIDEO_AV1_TX_MODE_LARGEST: u32 = 1;

/// The main sequence profile.
pub const STD_VIDEO_AV1_PROFILE_MAIN: u32 = 0;

// Minimal exact C ABI structs verified across all platforms.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkExtent2D {
    pub width: u32,
    pub height: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkExtent3D {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkOffset2D {
    pub x: i32,
    pub y: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkExtensionProperties {
    pub extension_name: [u8; 256],
    pub spec_version: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkQueueFamilyProperties {
    pub queue_flags: u32,
    pub queue_count: u32,
    pub timestamp_valid_bits: u32,
    pub min_image_transfer_granularity: VkExtent3D,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkMemoryRequirements {
    pub size: u64,
    pub alignment: u64,
    pub memory_type_bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoProfileInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub video_codec_operation: u32,
    pub chroma_subsampling: u32,
    pub luma_bit_depth: u32,
    pub chroma_bit_depth: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeH264ProfileInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub std_profile_idc: u32, // 77 = Main
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeH265ProfileInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub std_profile_idc: u32, // 1 = Main, 2 = Main 10
}

// ---------------------------------------------------------------------------
// AV1 encode (VK_KHR_video_encode_av1).
//
// The AV1 encoder needs the sequence header and the per picture coding
// tools spelled out, because the driver does not choose them. The bit field
// structures the interface declares are carried as plain words here, with
// the bit positions the interface defines.
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoAV1ColorConfig {
    pub flags: u32,
    pub bit_depth: u8,
    pub subsampling_x: u8,
    pub subsampling_y: u8,
    pub reserved1: u8,
    pub color_primaries: u32,
    pub transfer_characteristics: u32,
    pub matrix_coefficients: u32,
    pub chroma_sample_position: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoAV1SequenceHeader {
    pub flags: u32,
    pub seq_profile: u32,
    pub frame_width_bits_minus_1: u8,
    pub frame_height_bits_minus_1: u8,
    pub max_frame_width_minus_1: u16,
    pub max_frame_height_minus_1: u16,
    pub delta_frame_id_length_minus_2: u8,
    pub additional_frame_id_length_minus_1: u8,
    pub order_hint_bits_minus_1: u8,
    pub seq_force_integer_mv: u8,
    pub seq_force_screen_content_tools: u8,
    pub reserved1: [u8; 5],
    pub p_color_config: *const StdVideoAV1ColorConfig,
    pub p_timing_info: *const std::ffi::c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoEncodeAV1DecoderModelInfo {
    pub buffer_delay_length_minus_1: u8,
    pub buffer_removal_time_length_minus_1: u8,
    pub frame_presentation_time_length_minus_1: u8,
    pub reserved1: u8,
    pub num_units_in_decoding_tick: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoEncodeAV1OperatingPointInfo {
    pub flags: u32,
    pub operating_point_idc: u16,
    pub seq_level_idx: u8,
    pub seq_tier: u8,
    pub decoder_buffer_delay: u32,
    pub encoder_buffer_delay: u32,
    pub initial_display_delay_minus_1: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoAV1Quantization {
    pub flags: u32,
    pub base_q_idx: u8,
    pub delta_q_y_dc: i8,
    pub delta_q_u_dc: i8,
    pub delta_q_u_ac: i8,
    pub delta_q_v_dc: i8,
    pub delta_q_v_ac: i8,
    pub qm_y: u8,
    pub qm_u: u8,
    pub qm_v: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoAV1LoopFilter {
    pub flags: u32,
    pub loop_filter_level: [u8; STD_VIDEO_AV1_MAX_LOOP_FILTER_STRENGTHS],
    pub loop_filter_sharpness: u8,
    pub update_ref_delta: u8,
    pub loop_filter_ref_deltas: [i8; STD_VIDEO_AV1_TOTAL_REFS_PER_FRAME],
    pub update_mode_delta: u8,
    pub loop_filter_mode_deltas: [i8; STD_VIDEO_AV1_LOOP_FILTER_ADJUSTMENTS],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoAV1TileInfo {
    pub flags: u32,
    pub tile_cols: u8,
    pub tile_rows: u8,
    pub context_update_tile_id: u16,
    pub tile_size_bytes_minus_1: u8,
    pub reserved1: [u8; 7],
    pub p_mi_col_starts: *const u16,
    pub p_mi_row_starts: *const u16,
    pub p_width_in_sbs_minus_1: *const u16,
    pub p_height_in_sbs_minus_1: *const u16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoAV1Segmentation {
    pub feature_enabled: [u8; STD_VIDEO_AV1_MAX_SEGMENTS],
    pub feature_data: [[i16; STD_VIDEO_AV1_SEG_LVL_MAX]; STD_VIDEO_AV1_MAX_SEGMENTS],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoAV1Cdef {
    pub cdef_damping_minus_3: u8,
    pub cdef_bits: u8,
    pub cdef_y_pri_strength: [u8; STD_VIDEO_AV1_MAX_CDEF_FILTER_STRENGTHS],
    pub cdef_y_sec_strength: [u8; STD_VIDEO_AV1_MAX_CDEF_FILTER_STRENGTHS],
    pub cdef_uv_pri_strength: [u8; STD_VIDEO_AV1_MAX_CDEF_FILTER_STRENGTHS],
    pub cdef_uv_sec_strength: [u8; STD_VIDEO_AV1_MAX_CDEF_FILTER_STRENGTHS],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoAV1LoopRestoration {
    pub frame_restoration_type: [u32; STD_VIDEO_AV1_MAX_NUM_PLANES],
    pub loop_restoration_size: [u16; STD_VIDEO_AV1_MAX_NUM_PLANES],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoAV1GlobalMotion {
    pub gm_type: [u8; STD_VIDEO_AV1_NUM_REF_FRAMES],
    pub gm_params: [[i32; STD_VIDEO_AV1_GLOBAL_MOTION_PARAMS]; STD_VIDEO_AV1_NUM_REF_FRAMES],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoEncodeAV1PictureInfo {
    pub flags: u32,
    pub frame_type: u32,
    pub frame_presentation_time: u32,
    pub current_frame_id: u32,
    pub order_hint: u8,
    pub primary_ref_frame: u8,
    pub refresh_frame_flags: u8,
    pub coded_denom: u8,
    pub render_width_minus_1: u16,
    pub render_height_minus_1: u16,
    pub interpolation_filter: u32,
    pub tx_mode: u32,
    pub delta_q_res: u8,
    pub delta_lf_res: u8,
    pub ref_order_hint: [u8; STD_VIDEO_AV1_NUM_REF_FRAMES],
    pub ref_frame_idx: [i8; STD_VIDEO_AV1_REFS_PER_FRAME],
    pub reserved1: [u8; 3],
    pub delta_frame_id_minus_1: [u32; STD_VIDEO_AV1_REFS_PER_FRAME],
    pub p_tile_info: *const StdVideoAV1TileInfo,
    pub p_quantization: *const StdVideoAV1Quantization,
    pub p_segmentation: *const StdVideoAV1Segmentation,
    pub p_loop_filter: *const StdVideoAV1LoopFilter,
    pub p_cdef: *const StdVideoAV1Cdef,
    pub p_loop_restoration: *const StdVideoAV1LoopRestoration,
    pub p_global_motion: *const StdVideoAV1GlobalMotion,
    pub p_extension_header: *const std::ffi::c_void,
    pub p_buffer_removal_times: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoEncodeAV1ReferenceInfo {
    pub flags: u32,
    pub ref_frame_id: u32,
    pub frame_type: u32,
    pub order_hint: u8,
    pub reserved1: [u8; 3],
    pub p_extension_header: *const std::ffi::c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeAV1ProfileInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub std_profile: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeAV1CapabilitiesKHR {
    pub s_type: u32,
    pub p_next: *mut std::ffi::c_void,
    pub flags: u32,
    pub max_level: u32,
    pub coded_picture_alignment: VkExtent2D,
    pub max_tiles: VkExtent2D,
    pub min_tile_size: VkExtent2D,
    pub max_tile_size: VkExtent2D,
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

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeAV1SessionCreateInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub use_max_level: u32,
    pub max_level: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeAV1SessionParametersCreateInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub p_std_sequence_header: *const StdVideoAV1SequenceHeader,
    pub p_std_decoder_model_info: *const StdVideoEncodeAV1DecoderModelInfo,
    pub std_operating_point_count: u32,
    pub p_std_operating_points: *const StdVideoEncodeAV1OperatingPointInfo,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeAV1PictureInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub prediction_mode: u32,
    pub rate_control_group: u32,
    pub constant_q_index: u32,
    pub p_std_picture_info: *const StdVideoEncodeAV1PictureInfo,
    pub reference_name_slot_indices: [i32; VK_MAX_VIDEO_AV1_REFERENCES_PER_FRAME_KHR],
    pub primary_reference_cdf_only: u32,
    pub generate_obu_extension_header: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeAV1DpbSlotInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub p_std_reference_info: *const StdVideoEncodeAV1ReferenceInfo,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeAV1RateControlInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub flags: u32,
    pub gop_frame_count: u32,
    pub key_frame_period: u32,
    pub consecutive_bipredictive_frame_count: u32,
    pub temporal_layer_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VkVideoEncodeAV1QIndexKHR {
    pub intra_q_index: u32,
    pub predictive_q_index: u32,
    pub bipredictive_q_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VkVideoEncodeAV1FrameSizeKHR {
    pub intra_frame_size: u32,
    pub predictive_frame_size: u32,
    pub bipredictive_frame_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeAV1RateControlLayerInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub use_min_q_index: u32,
    pub min_q_index: VkVideoEncodeAV1QIndexKHR,
    pub use_max_q_index: u32,
    pub max_q_index: VkVideoEncodeAV1QIndexKHR,
    pub use_max_frame_size: u32,
    pub max_frame_size: VkVideoEncodeAV1FrameSizeKHR,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPhysicalDeviceVideoEncodeAV1FeaturesKHR {
    pub s_type: u32,
    pub p_next: *mut std::ffi::c_void,
    pub video_encode_av1: u32,
}

/// The picture an AV1 encoder produces.
///
/// The AV1 encoder needs the sequence spelled out before it starts, because
/// the driver does not choose it: the picture size, the frame rate and the
/// sample depth decide the sequence header, the colour configuration and the
/// operating point.
#[derive(Clone, Copy, Debug)]
pub struct Av1SequenceSpec {
    /// The coded picture width in pixels.
    pub width: u32,
    /// The coded picture height in pixels.
    pub height: u32,
    /// The frame rate in frames per second.
    pub fps: u32,
    /// The luma sample depth in bits.
    pub bit_depth: u8,
}

impl Av1SequenceSpec {
    /// The sequence an encoder produces for this picture.
    pub fn new(width: u32, height: u32, fps: u32, bit_depth: u8) -> Self {
        Av1SequenceSpec {
            width,
            height,
            fps: fps.max(1),
            bit_depth,
        }
    }
}

/// The sequence header, colour configuration and operating point an AV1
/// encoder hands to the driver.
///
/// The structure owns the smaller structures the sequence header points at,
/// so it is held on the heap and never copied once it is filled.
#[derive(Clone, Copy, Debug, Default)]
pub struct Av1SequenceHeaderSet {
    /// The colour configuration the sequence header names.
    pub color_config: StdVideoAV1ColorConfig,
    /// The sequence header itself.
    pub sequence_header: StdVideoAV1SequenceHeader,
    /// The decoder model the operating point names.
    pub decoder_model: StdVideoEncodeAV1DecoderModelInfo,
    /// The operating point the encoder produces.
    pub operating_point: StdVideoEncodeAV1OperatingPointInfo,
}

impl Av1SequenceHeaderSet {
    /// Fill the sequence for `spec`.
    ///
    /// The header this produces is the same header the application's own
    /// sequence header OBU describes: the same profile, the same level rule,
    /// the same tool set and the same colour description. The driver is told
    /// the header through the session parameters and the application prepends
    /// the matching OBU to the bitstream, so the two never disagree.
    pub fn fill(&mut self, spec: &Av1SequenceSpec) {
        let fps = u64::from(spec.fps.max(1));
        self.color_config = StdVideoAV1ColorConfig {
            flags: (1 << 3),
            bit_depth: spec.bit_depth.max(8),
            subsampling_x: 1,
            subsampling_y: 1,
            reserved1: 0,
            color_primaries: STD_VIDEO_AV1_COLOR_PRIMARIES_BT709,
            transfer_characteristics: STD_VIDEO_AV1_TRANSFER_CHARACTERISTICS_BT709,
            matrix_coefficients: STD_VIDEO_AV1_MATRIX_COEFFICIENTS_BT709,
            chroma_sample_position: STD_VIDEO_AV1_CHROMA_SAMPLE_POSITION_UNKNOWN,
        };
        let color_config = &self.color_config as *const StdVideoAV1ColorConfig;
        self.sequence_header = StdVideoAV1SequenceHeader {
            flags: (1 << 9) | (1 << 14),
            seq_profile: STD_VIDEO_AV1_PROFILE_MAIN,
            frame_width_bits_minus_1: av1_frame_bits(spec.width) - 1,
            frame_height_bits_minus_1: av1_frame_bits(spec.height) - 1,
            max_frame_width_minus_1: spec.width.max(16).saturating_sub(1) as u16,
            max_frame_height_minus_1: spec.height.max(16).saturating_sub(1) as u16,
            delta_frame_id_length_minus_2: 0,
            additional_frame_id_length_minus_1: 0,
            order_hint_bits_minus_1: 6,
            seq_force_integer_mv: 0,
            seq_force_screen_content_tools: 0,
            reserved1: [0; 5],
            p_color_config: color_config,
            p_timing_info: std::ptr::null(),
        };
        self.decoder_model = StdVideoEncodeAV1DecoderModelInfo {
            buffer_delay_length_minus_1: 3,
            buffer_removal_time_length_minus_1: 3,
            frame_presentation_time_length_minus_1: 3,
            reserved1: 0,
            num_units_in_decoding_tick: (fps * 1_000) as u32,
        };
        self.operating_point = StdVideoEncodeAV1OperatingPointInfo {
            flags: 0,
            operating_point_idc: 0,
            seq_level_idx: crate::h264_annexb::av1_level_idx(
                spec.width.max(16),
                spec.height.max(16),
                spec.fps.max(1),
            ) as u8,
            seq_tier: 0,
            decoder_buffer_delay: 0,
            encoder_buffer_delay: 0,
            initial_display_delay_minus_1: 0,
        };
    }
}

/// The number of bits an AV1 frame size field needs.
fn av1_frame_bits(size: u32) -> u8 {
    let value = size.max(16).saturating_sub(1);
    let bits = 32 - value.leading_zeros();
    bits.clamp(1, 16) as u8
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoPictureResourceInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub coded_offset: VkOffset2D,
    pub coded_extent: VkExtent2D,
    pub base_array_layer: u32,
    pub image_view_binding: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoReferenceSlotInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub slot_index: i32,
    pub p_picture_resource: *const VkVideoPictureResourceInfoKHR,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeRateControlLayerInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub average_bitrate: u64,
    pub max_bitrate: u64,
    pub frame_rate_numerator: u32,
    pub frame_rate_denominator: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeRateControlInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub flags: u32,
    pub rate_control_mode: u32,
    pub layer_count: u32,
    pub p_layers: *const VkVideoEncodeRateControlLayerInfoKHR,
    pub virtual_buffer_size_in_ms: u32,
    pub initial_virtual_buffer_size_in_ms: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEncodeInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub flags: u32,
    pub dst_buffer: u64,
    pub dst_buffer_offset: u64,
    pub dst_buffer_range: u64,
    pub src_picture_resource: VkVideoPictureResourceInfoKHR,
    pub p_setup_reference_slot: *const VkVideoReferenceSlotInfoKHR,
    pub reference_slot_count: u32,
    pub p_reference_slots: *const VkVideoReferenceSlotInfoKHR,
    pub preceding_externally_encoded_bytes: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoBeginCodingInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub flags: u32,
    pub video_session: u64,
    pub video_session_parameters: u64,
    pub reference_slot_count: u32,
    pub p_reference_slots: *const VkVideoReferenceSlotInfoKHR,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoEndCodingInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVideoCodingControlInfoKHR {
    pub s_type: u32,
    pub p_next: *const std::ffi::c_void,
    pub flags: u32,
}

/// Compute the Vulkan `VkFormat` and bytes-per-sample for a Vulkan Video live encoder.
pub fn vulkan_pixel_format_spec(ten_bit: bool) -> (u32, u32, usize) {
    if ten_bit {
        (
            VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
            VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR,
            2,
        )
    } else {
        (
            VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
            VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
            1,
        )
    }
}

#[cfg(target_os = "linux")]
mod linux_impl {
    use super::*;
    use crate::media_linux::{PixelFormat, VideoCodec};
    use std::ffi::{c_char, c_void, CString};
    use std::ptr::{null, null_mut};

    type P = *mut c_void;

    #[link(name = "dl")]
    extern "C" {
        fn dlopen(n: *const c_char, f: i32) -> P;
        fn dlsym(lib: P, n: *const u8) -> P;
    }

    fn vk_open() -> Option<P> {
        let name = CString::new("libvulkan.so.1").ok()?;
        let h = unsafe { dlopen(name.as_ptr(), 2) };
        (!h.is_null()).then_some(h)
    }

    fn vk_sym(lib: P, name: &str) -> Option<P> {
        let c = CString::new(name).ok()?;
        let p = unsafe { dlsym(lib, c.as_ptr().cast()) };
        (!p.is_null()).then_some(p)
    }

    #[repr(C)]
    struct VkApplicationInfo {
        s_type: u32,
        p_next: *const c_void,
        p_application_name: *const c_char,
        application_version: u32,
        p_engine_name: *const c_char,
        engine_version: u32,
        api_version: u32,
    }

    #[repr(C)]
    struct VkInstanceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        p_application_info: *const VkApplicationInfo,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const c_char,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const c_char,
    }

    #[repr(C)]
    struct VkDeviceQueueCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        queue_family_index: u32,
        queue_count: u32,
        p_queue_priorities: *const f32,
    }

    #[repr(C)]
    struct VkDeviceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        queue_create_info_count: u32,
        p_queue_create_infos: *const VkDeviceQueueCreateInfo,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const c_char,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const c_char,
        p_enabled_features: *const c_void,
    }

    #[repr(C)]
    struct VkPhysicalDeviceMemoryProperties {
        memory_type_count: u32,
        memory_types: [(u32, u32); 32],
        memory_heap_count: u32,
        memory_heaps: [(u64, u32); 16],
    }

    #[repr(C)]
    struct VkVideoCapabilitiesKHR {
        s_type: u32,
        p_next: *mut c_void,
        flags: u32,
        min_bitstream_buffer_offset_alignment: u64,
        min_bitstream_buffer_size_alignment: u64,
        picture_access_granularity: VkExtent2D,
        min_coded_extent: VkExtent2D,
        max_coded_extent: VkExtent2D,
        max_dpb_slots: u32,
        max_active_reference_pictures: u32,
        std_header_version: VkExtensionProperties,
    }

    #[repr(C)]
    struct VkVideoSessionCreateInfoKHR {
        s_type: u32,
        p_next: *const c_void,
        queue_family_index: u32,
        flags: u32,
        p_video_profile: *const VkVideoProfileInfoKHR,
        picture_format: u32,
        max_coded_extent: VkExtent2D,
        reference_picture_format: u32,
        max_dpb_slots: u32,
        max_active_reference_pictures: u32,
        p_std_header_version: *const VkExtensionProperties,
    }

    #[repr(C)]
    struct VkVideoSessionMemoryRequirementsKHR {
        s_type: u32,
        p_next: *mut c_void,
        memory_bind_index: u32,
        memory_requirements: VkMemoryRequirements,
    }

    #[repr(C)]
    struct VkBindVideoSessionMemoryInfoKHR {
        s_type: u32,
        p_next: *const c_void,
        memory_bind_index: u32,
        memory: u64,
        memory_offset: u64,
        memory_size: u64,
    }

    #[repr(C)]
    struct VkVideoSessionParametersCreateInfoKHR {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        video_session_parameters_template: u64,
        video_session: u64,
    }

    #[repr(C)]
    struct VkMemoryAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        allocation_size: u64,
        memory_type_index: u32,
    }

    #[repr(C)]
    struct VkBufferCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        size: u64,
        usage: u32,
        sharing_mode: u32,
        queue_family_index_count: u32,
        p_queue_family_indices: *const u32,
    }

    #[repr(C)]
    struct VkImageCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        image_type: u32,
        format: u32,
        extent: VkExtent3D,
        mip_levels: u32,
        array_layers: u32,
        samples: u32,
        tiling: u32,
        usage: u32,
        sharing_mode: u32,
        queue_family_index_count: u32,
        p_queue_family_indices: *const u32,
        initial_layout: u32,
    }

    #[repr(C)]
    struct VkImageSubresource {
        aspect_mask: u32,
        mip_level: u32,
        array_layer: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkSubresourceLayout {
        offset: u64,
        size: u64,
        row_pitch: u64,
        array_pitch: u64,
        depth_pitch: u64,
    }

    #[repr(C)]
    struct VkImageSubresourceRange {
        aspect_mask: u32,
        base_mip_level: u32,
        level_count: u32,
        base_array_layer: u32,
        layer_count: u32,
    }

    #[repr(C)]
    struct VkImageViewCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        image: u64,
        view_type: u32,
        format: u32,
        components: [u32; 4],
        subresource_range: VkImageSubresourceRange,
    }

    #[repr(C)]
    struct VkImageMemoryBarrier {
        s_type: u32,
        p_next: *const c_void,
        src_access_mask: u32,
        dst_access_mask: u32,
        old_layout: u32,
        new_layout: u32,
        src_queue_family_index: u32,
        dst_queue_family_index: u32,
        image: u64,
        subresource_range: VkImageSubresourceRange,
    }

    #[repr(C)]
    struct VkCommandPoolCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        queue_family_index: u32,
    }

    #[repr(C)]
    struct VkCommandBufferAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        command_pool: u64,
        level: u32,
        command_buffer_count: u32,
    }

    #[repr(C)]
    struct VkCommandBufferBeginInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        p_inheritance_info: *const c_void,
    }

    #[repr(C)]
    struct VkFenceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
    }

    #[repr(C)]
    struct VkSubmitInfo {
        s_type: u32,
        p_next: *const c_void,
        wait_semaphore_count: u32,
        p_wait_semaphores: *const u64,
        p_wait_dst_stage_mask: *const u32,
        command_buffer_count: u32,
        p_command_buffers: *const P,
        signal_semaphore_count: u32,
        p_signal_semaphores: *const u64,
    }

    #[repr(C)]
    struct VkQueryPoolVideoEncodeFeedbackCreateInfoKHR {
        s_type: u32,
        p_next: *const c_void,
        encode_feedback_flags: u32,
    }

    #[repr(C)]
    struct VkQueryPoolCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        query_type: u32,
        query_count: u32,
        pipeline_statistics: u32,
    }

    #[repr(C)]
    struct VkVideoProfileListInfoKHR {
        s_type: u32,
        p_next: *const c_void,
        profile_count: u32,
        p_profiles: *const VkVideoProfileInfoKHR,
    }

    type FnGetInstProc = unsafe extern "C" fn(P, *const c_char) -> P;
    type FnGetDevProc = unsafe extern "C" fn(P, *const c_char) -> P;
    type FnCreateInstance = unsafe extern "C" fn(*const VkInstanceCreateInfo, P, *mut P) -> i32;
    type FnDestroyInstance = unsafe extern "C" fn(P, P);
    type FnEnumPhysDevs = unsafe extern "C" fn(P, *mut u32, *mut P) -> i32;
    type FnEnumDevExts =
        unsafe extern "C" fn(P, *const c_char, *mut u32, *mut VkExtensionProperties) -> i32;
    type FnGetQueueFamilies =
        unsafe extern "C" fn(P, *mut u32, *mut VkQueueFamilyProperties);
    type FnGetMemProps = unsafe extern "C" fn(P, *mut VkPhysicalDeviceMemoryProperties);
    type FnGetVideoCaps =
        unsafe extern "C" fn(P, *const VkVideoProfileInfoKHR, *mut VkVideoCapabilitiesKHR) -> i32;
    type FnGetAv1Caps = unsafe extern "C" fn(
        P,
        *const VkVideoProfileInfoKHR,
        *mut VkVideoEncodeAV1CapabilitiesKHR,
    ) -> i32;
    type FnCreateDevice = unsafe extern "C" fn(P, *const VkDeviceCreateInfo, P, *mut P) -> i32;
    type FnDestroyDevice = unsafe extern "C" fn(P, P);
    type FnGetDeviceQueue = unsafe extern "C" fn(P, u32, u32, *mut P);
    type FnCreateCmdPool = unsafe extern "C" fn(P, *const VkCommandPoolCreateInfo, P, *mut u64) -> i32;
    type FnDestroyCmdPool = unsafe extern "C" fn(P, u64, P);
    type FnAllocCmdBufs = unsafe extern "C" fn(P, *const VkCommandBufferAllocateInfo, *mut P) -> i32;
    type FnResetCmdBuf = unsafe extern "C" fn(P, u32) -> i32;
    type FnBeginCmdBuf = unsafe extern "C" fn(P, *const VkCommandBufferBeginInfo) -> i32;
    type FnEndCmdBuf = unsafe extern "C" fn(P) -> i32;
    type FnCreateFence = unsafe extern "C" fn(P, *const VkFenceCreateInfo, P, *mut u64) -> i32;
    type FnDestroyFence = unsafe extern "C" fn(P, u64, P);
    type FnResetFences = unsafe extern "C" fn(P, u32, *const u64) -> i32;
    type FnWaitForFences = unsafe extern "C" fn(P, u32, *const u64, u32, u64) -> i32;
    type FnQueueSubmit = unsafe extern "C" fn(P, u32, *const VkSubmitInfo, u64) -> i32;
    type FnCreateBuffer = unsafe extern "C" fn(P, *const VkBufferCreateInfo, P, *mut u64) -> i32;
    type FnDestroyBuffer = unsafe extern "C" fn(P, u64, P);
    type FnGetBufMemReqs = unsafe extern "C" fn(P, u64, *mut VkMemoryRequirements);
    type FnBindBufMem = unsafe extern "C" fn(P, u64, u64, u64) -> i32;
    type FnCreateImage = unsafe extern "C" fn(P, *const VkImageCreateInfo, P, *mut u64) -> i32;
    type FnDestroyImage = unsafe extern "C" fn(P, u64, P);
    type FnGetImgMemReqs = unsafe extern "C" fn(P, u64, *mut VkMemoryRequirements);
    type FnBindImgMem = unsafe extern "C" fn(P, u64, u64, u64) -> i32;
    type FnGetImgSubresLayout =
        unsafe extern "C" fn(P, u64, *const VkImageSubresource, *mut VkSubresourceLayout);
    type FnCreateImageView =
        unsafe extern "C" fn(P, *const VkImageViewCreateInfo, P, *mut u64) -> i32;
    type FnDestroyImageView = unsafe extern "C" fn(P, u64, P);
    type FnAllocMem = unsafe extern "C" fn(P, *const VkMemoryAllocateInfo, P, *mut u64) -> i32;
    type FnFreeMem = unsafe extern "C" fn(P, u64, P);
    type FnMapMem = unsafe extern "C" fn(P, u64, u64, u64, u32, *mut P) -> i32;
    type FnUnmapMem = unsafe extern "C" fn(P, u64);
    type FnCreateQueryPool =
        unsafe extern "C" fn(P, *const VkQueryPoolCreateInfo, P, *mut u64) -> i32;
    type FnDestroyQueryPool = unsafe extern "C" fn(P, u64, P);
    type FnGetQueryResults =
        unsafe extern "C" fn(P, u64, u32, u32, usize, P, u64, u32) -> i32;
    type FnCmdResetQueryPool = unsafe extern "C" fn(P, u64, u32, u32);
    type FnCmdBeginQuery = unsafe extern "C" fn(P, u64, u32, u32);
    type FnCmdEndQuery = unsafe extern "C" fn(P, u64, u32);
    type FnCmdPipelineBarrier = unsafe extern "C" fn(
        P,
        u32,
        u32,
        u32,
        u32,
        *const c_void,
        u32,
        *const c_void,
        u32,
        *const VkImageMemoryBarrier,
    );
    type FnCreateVideoSession =
        unsafe extern "C" fn(P, *const VkVideoSessionCreateInfoKHR, P, *mut u64) -> i32;
    type FnDestroyVideoSession = unsafe extern "C" fn(P, u64, P);
    type FnGetVideoMemReqs =
        unsafe extern "C" fn(P, u64, *mut u32, *mut VkVideoSessionMemoryRequirementsKHR) -> i32;
    type FnBindVideoMem =
        unsafe extern "C" fn(P, u64, u32, *const VkBindVideoSessionMemoryInfoKHR) -> i32;
    type FnCreateVideoParams =
        unsafe extern "C" fn(P, *const VkVideoSessionParametersCreateInfoKHR, P, *mut u64) -> i32;
    type FnDestroyVideoParams = unsafe extern "C" fn(P, u64, P);
    type FnCmdBeginVideo = unsafe extern "C" fn(P, *const VkVideoBeginCodingInfoKHR);
    type FnCmdEndVideo = unsafe extern "C" fn(P, *const VkVideoEndCodingInfoKHR);
    type FnCmdControlVideo = unsafe extern "C" fn(P, *const VkVideoCodingControlInfoKHR);
    type FnCmdEncodeVideo = unsafe extern "C" fn(P, *const VkVideoEncodeInfoKHR);

    struct VkFns {
        destroy_instance: FnDestroyInstance,
        destroy_device: FnDestroyDevice,
        destroy_cmd_pool: FnDestroyCmdPool,
        reset_cmd_buf: FnResetCmdBuf,
        begin_cmd_buf: FnBeginCmdBuf,
        end_cmd_buf: FnEndCmdBuf,
        destroy_fence: FnDestroyFence,
        reset_fences: FnResetFences,
        wait_for_fences: FnWaitForFences,
        queue_submit: FnQueueSubmit,
        destroy_buffer: FnDestroyBuffer,
        destroy_image: FnDestroyImage,
        destroy_image_view: FnDestroyImageView,
        free_mem: FnFreeMem,
        map_mem: FnMapMem,
        unmap_mem: FnUnmapMem,
        destroy_query_pool: FnDestroyQueryPool,
        get_query_results: FnGetQueryResults,
        cmd_reset_query_pool: FnCmdResetQueryPool,
        cmd_begin_query: FnCmdBeginQuery,
        cmd_end_query: FnCmdEndQuery,
        cmd_pipeline_barrier: FnCmdPipelineBarrier,
        destroy_video_session: FnDestroyVideoSession,
        destroy_video_params: FnDestroyVideoParams,
        cmd_begin_video: FnCmdBeginVideo,
        cmd_end_video: FnCmdEndVideo,
        cmd_control_video: FnCmdControlVideo,
        cmd_encode_video: FnCmdEncodeVideo,
    }

    fn find_memory_type(
        props: &VkPhysicalDeviceMemoryProperties,
        type_bits: u32,
        required_flags: u32,
    ) -> Option<u32> {
        for i in 0..props.memory_type_count.min(32) {
            if (type_bits & (1u32 << i)) != 0
                && (props.memory_types[i as usize].0 & required_flags) == required_flags
            {
                return Some(i);
            }
        }
        None
    }

    /// Live cross-vendor Linux Vulkan Video (`VK_KHR_video_encode_h264` /
    /// `VK_KHR_video_encode_h265`) hardware encoder for NVIDIA, AMD Mesa RADV,
    /// and Intel Mesa ANV GPUs.
    pub struct VulkanVideoLiveEncoder {
        fns: VkFns,
        instance: P,
        device: P,
        queue: P,
        cmd_pool: u64,
        cmd_buf: P,
        fence: u64,
        query_pool: u64,
        session: u64,
        session_params: u64,
        session_mems: Vec<u64>,
        src_img: u64,
        src_mem: u64,
        src_view: u64,
        src_y_offset: usize,
        src_y_pitch: usize,
        src_uv_offset: usize,
        src_uv_pitch: usize,
        dpb_imgs: [u64; 2],
        dpb_mems: [u64; 2],
        dpb_views: [u64; 2],
        dst_buf: u64,
        dst_mem: u64,
        dst_size: u64,
        codec: VideoCodec,
        pixel_format: PixelFormat,
        width: u32,
        height: u32,
        fps: u32,
        bitrate_bps: u64,
        gop_frames: u32,
        frame_idx: u32,
        dpb_slot: usize,
        session_initialized: bool,
        bitrate_dirty: bool,
        src_layout_ready: bool,
        dpb_layout_ready: [bool; 2],
        av1_min_q_index: u32,
        av1_max_q_index: u32,
        av1_frame_counter: u32,
        av1_prev_frame_type: u32,
        av1_prev_order_hint: u8,
        packer: crate::h264_annexb::LiveBitstreamPacker,
    }

    // SAFETY: Vulkan Video session, command buffer, and mapped resources are exclusively owned by one encoder thread.
    unsafe impl Send for VulkanVideoLiveEncoder {}

    impl VulkanVideoLiveEncoder {
        pub fn open_codec(
            codec: VideoCodec,
            pixel_format: PixelFormat,
            width: u32,
            height: u32,
            fps: u32,
            bitrate_kbps: u32,
            gop_frames: u32,
        ) -> Result<Self, String> {
            if width < 16 || height < 16 || width % 2 != 0 || height % 2 != 0 {
                return Err(format!("Invalid Vulkan Video dimensions: {width}x{height}"));
            }
            let lib = vk_open().ok_or("libvulkan.so.1 not present")?;
            let get_inst_sym =
                vk_sym(lib, "vkGetInstanceProcAddr").ok_or("Missing vkGetInstanceProcAddr")?;
            let create_inst_sym =
                vk_sym(lib, "vkCreateInstance").ok_or("Missing vkCreateInstance")?;
            let get_inst: FnGetInstProc = unsafe { std::mem::transmute(get_inst_sym) };
            let create_inst: FnCreateInstance = unsafe { std::mem::transmute(create_inst_sym) };

            let app_name = CString::new("DiscLibrary").unwrap();
            let app_info = VkApplicationInfo {
                s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
                p_next: null(),
                p_application_name: app_name.as_ptr(),
                application_version: 1,
                p_engine_name: app_name.as_ptr(),
                engine_version: 1,
                api_version: VK_API_VERSION_1_3,
            };
            let inst_ci = VkInstanceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                p_next: null(),
                flags: 0,
                p_application_info: &app_info,
                enabled_layer_count: 0,
                pp_enabled_layer_names: null(),
                enabled_extension_count: 0,
                pp_enabled_extension_names: null(),
            };
            let mut instance = null_mut();
            if unsafe { create_inst(&inst_ci, null_mut(), &mut instance) } != VK_SUCCESS
                || instance.is_null()
            {
                return Err("vkCreateInstance(1.3) failed".into());
            }

            macro_rules! inst_fn {
                ($name:literal, $ty:ty) => {{
                    let cname = CString::new($name).unwrap();
                    let p = unsafe { get_inst(instance, cname.as_ptr()) };
                    if p.is_null() {
                        return Err(format!("Missing Vulkan instance symbol {}", $name));
                    }
                    unsafe { std::mem::transmute::<P, $ty>(p) }
                }};
            }
            let destroy_instance: FnDestroyInstance = inst_fn!("vkDestroyInstance", FnDestroyInstance);
            let enum_phys: FnEnumPhysDevs = inst_fn!("vkEnumeratePhysicalDevices", FnEnumPhysDevs);
            let enum_dev_exts: FnEnumDevExts =
                inst_fn!("vkEnumerateDeviceExtensionProperties", FnEnumDevExts);
            let get_qf: FnGetQueueFamilies =
                inst_fn!("vkGetPhysicalDeviceQueueFamilyProperties", FnGetQueueFamilies);
            let get_mem_props: FnGetMemProps =
                inst_fn!("vkGetPhysicalDeviceMemoryProperties", FnGetMemProps);
            let create_device: FnCreateDevice = inst_fn!("vkCreateDevice", FnCreateDevice);
            let get_dev_proc: FnGetDevProc = inst_fn!("vkGetDeviceProcAddr", FnGetDevProc);
            let get_video_caps_p =
                unsafe { get_inst(instance, c"vkGetPhysicalDeviceVideoCapabilitiesKHR".as_ptr()) };
            if get_video_caps_p.is_null() {
                unsafe { destroy_instance(instance, null_mut()) };
                return Err("Vulkan driver does not expose VK_KHR_video_queue".into());
            }
            let get_video_caps: FnGetVideoCaps = unsafe { std::mem::transmute(get_video_caps_p) };

            let required_codec_ext = match codec {
                VideoCodec::H264 => "VK_KHR_video_encode_h264",
                VideoCodec::Hevc => "VK_KHR_video_encode_h265",
                VideoCodec::Av1 => "VK_KHR_video_encode_av1",
            };
            let (vk_fmt, bit_depth, _) =
                vulkan_pixel_format_spec(pixel_format == PixelFormat::P010);
            let codec_op = match codec {
                VideoCodec::H264 => VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR,
                VideoCodec::Hevc => VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR,
                VideoCodec::Av1 => VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR,
            };
            let h264_prof = VkVideoEncodeH264ProfileInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PROFILE_INFO_KHR,
                p_next: null(),
                std_profile_idc: 77, // Main
            };
            let h265_prof = VkVideoEncodeH265ProfileInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_PROFILE_INFO_KHR,
                p_next: null(),
                std_profile_idc: if pixel_format == PixelFormat::P010 { 2 } else { 1 },
            };
            let av1_prof = VkVideoEncodeAV1ProfileInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PROFILE_INFO_KHR,
                p_next: null(),
                std_profile: STD_VIDEO_AV1_PROFILE_MAIN,
            };
            let profile = VkVideoProfileInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR,
                p_next: match codec {
                    VideoCodec::H264 => (&h264_prof as *const VkVideoEncodeH264ProfileInfoKHR).cast(),
                    VideoCodec::Hevc => (&h265_prof as *const VkVideoEncodeH265ProfileInfoKHR).cast(),
                    VideoCodec::Av1 => (&av1_prof as *const VkVideoEncodeAV1ProfileInfoKHR).cast(),
                },
                video_codec_operation: codec_op,
                chroma_subsampling: VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
                luma_bit_depth: bit_depth,
                chroma_bit_depth: bit_depth,
            };

            let mut dev_count = 0u32;
            let _ = unsafe { enum_phys(instance, &mut dev_count, null_mut()) };
            if dev_count == 0 {
                unsafe { destroy_instance(instance, null_mut()) };
                return Err("No Vulkan physical devices available".into());
            }
            let mut phys_devs = vec![null_mut(); dev_count as usize];
            if unsafe { enum_phys(instance, &mut dev_count, phys_devs.as_mut_ptr()) } != VK_SUCCESS {
                unsafe { destroy_instance(instance, null_mut()) };
                return Err("vkEnumeratePhysicalDevices failed".into());
            }

            let mut chosen: Option<(P, u32, VkVideoCapabilitiesKHR)> = None;
            for &pd in &phys_devs {
                let mut ext_count = 0u32;
                if unsafe { enum_dev_exts(pd, null(), &mut ext_count, null_mut()) } != VK_SUCCESS
                    || ext_count == 0
                {
                    continue;
                }
                let mut exts = vec![
                    VkExtensionProperties {
                        extension_name: [0; 256],
                        spec_version: 0,
                    };
                    ext_count as usize
                ];
                if unsafe { enum_dev_exts(pd, null(), &mut ext_count, exts.as_mut_ptr()) }
                    != VK_SUCCESS
                {
                    continue;
                }
                let has_ext = |want: &str| {
                    exts.iter().any(|e| {
                        let end = e.extension_name.iter().position(|&b| b == 0).unwrap_or(256);
                        std::str::from_utf8(&e.extension_name[..end]).ok() == Some(want)
                    })
                };
                if !has_ext("VK_KHR_video_queue")
                    || !has_ext("VK_KHR_video_encode_queue")
                    || !has_ext(required_codec_ext)
                {
                    continue;
                }

                let mut qf_count = 0u32;
                unsafe { get_qf(pd, &mut qf_count, null_mut()) };
                let mut qfs = vec![
                    VkQueueFamilyProperties {
                        queue_flags: 0,
                        queue_count: 0,
                        timestamp_valid_bits: 0,
                        min_image_transfer_granularity: VkExtent3D {
                            width: 0,
                            height: 0,
                            depth: 0,
                        },
                    };
                    qf_count as usize
                ];
                unsafe { get_qf(pd, &mut qf_count, qfs.as_mut_ptr()) };
                let Some(q_idx) = qfs
                    .iter()
                    .position(|q| (q.queue_flags & VK_QUEUE_VIDEO_ENCODE_BIT_KHR) != 0 && q.queue_count > 0)
                else {
                    continue;
                };

                let mut caps: VkVideoCapabilitiesKHR = unsafe { std::mem::zeroed() };
                caps.s_type = VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR;
                if unsafe { get_video_caps(pd, &profile, &mut caps) } != VK_SUCCESS {
                    continue;
                }
                if width < caps.min_coded_extent.width
                    || height < caps.min_coded_extent.height
                    || (caps.max_coded_extent.width > 0 && width > caps.max_coded_extent.width)
                    || (caps.max_coded_extent.height > 0 && height > caps.max_coded_extent.height)
                {
                    continue;
                }
                chosen = Some((pd, q_idx as u32, caps));
                break;
            }

            let Some((phys_dev, q_family, caps)) = chosen else {
                unsafe { destroy_instance(instance, null_mut()) };
                return Err(format!(
                    "No Vulkan physical device supports {required_codec_ext} ({pixel_format:?})"
                ));
            };

            let mut mem_props: VkPhysicalDeviceMemoryProperties = unsafe { std::mem::zeroed() };
            unsafe { get_mem_props(phys_dev, &mut mem_props) };

            // The AV1 encoder declares a quantiser index, so the driver's own
            // range for that index decides which value the encoder may use.
            let mut av1_min_q_index = 0u32;
            let mut av1_max_q_index = 255u32;
            if codec == VideoCodec::Av1 {
                let get_av1_caps_p = unsafe {
                    get_inst(
                        instance,
                        c"vkGetPhysicalDeviceVideoEncodeAV1CapabilitiesKHR".as_ptr(),
                    )
                };
                if get_av1_caps_p.is_null() {
                    unsafe { destroy_instance(instance, null_mut()) };
                    return Err(
                        "Vulkan driver does not expose VK_KHR_video_encode_av1 capabilities".into(),
                    );
                }
                let get_av1_caps: FnGetAv1Caps = unsafe { std::mem::transmute(get_av1_caps_p) };
                let mut av1_caps: VkVideoEncodeAV1CapabilitiesKHR = unsafe { std::mem::zeroed() };
                av1_caps.s_type = VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_CAPABILITIES_KHR;
                if unsafe { get_av1_caps(phys_dev, &profile, &mut av1_caps) } != VK_SUCCESS {
                    unsafe { destroy_instance(instance, null_mut()) };
                    return Err("vkGetPhysicalDeviceVideoEncodeAV1CapabilitiesKHR failed".into());
                }
                av1_min_q_index = av1_caps.min_q_index.min(255);
                av1_max_q_index = av1_caps.max_q_index.min(255);
                if av1_max_q_index < av1_min_q_index {
                    av1_max_q_index = av1_min_q_index;
                }
            }

            let q_prio = 1.0f32;
            let q_ci = VkDeviceQueueCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                p_next: null(),
                flags: 0,
                queue_family_index: q_family,
                queue_count: 1,
                p_queue_priorities: &q_prio,
            };
            let ext0 = CString::new("VK_KHR_video_queue").unwrap();
            let ext1 = CString::new("VK_KHR_video_encode_queue").unwrap();
            let ext2 = CString::new(required_codec_ext).unwrap();
            let dev_exts = [ext0.as_ptr(), ext1.as_ptr(), ext2.as_ptr()];
            let dev_ci = VkDeviceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                p_next: null(),
                flags: 0,
                queue_create_info_count: 1,
                p_queue_create_infos: &q_ci,
                enabled_layer_count: 0,
                pp_enabled_layer_names: null(),
                enabled_extension_count: dev_exts.len() as u32,
                pp_enabled_extension_names: dev_exts.as_ptr(),
                p_enabled_features: null(),
            };
            let mut device = null_mut();
            if unsafe { create_device(phys_dev, &dev_ci, null_mut(), &mut device) } != VK_SUCCESS
                || device.is_null()
            {
                unsafe { destroy_instance(instance, null_mut()) };
                return Err("vkCreateDevice for Vulkan Video failed".into());
            }

            macro_rules! dev_fn {
                ($name:literal, $ty:ty) => {{
                    let cname = CString::new($name).unwrap();
                    let p = unsafe { get_dev_proc(device, cname.as_ptr()) };
                    if p.is_null() {
                        unsafe {
                            let d: FnDestroyDevice =
                                std::mem::transmute(get_dev_proc(device, c"vkDestroyDevice".as_ptr()));
                            d(device, null_mut());
                            destroy_instance(instance, null_mut());
                        }
                        return Err(format!("Missing Vulkan device symbol {}", $name));
                    }
                    unsafe { std::mem::transmute::<P, $ty>(p) }
                }};
            }

            let get_queue: FnGetDeviceQueue = dev_fn!("vkGetDeviceQueue", FnGetDeviceQueue);
            let create_cmd_pool: FnCreateCmdPool = dev_fn!("vkCreateCommandPool", FnCreateCmdPool);
            let alloc_cmd_bufs: FnAllocCmdBufs =
                dev_fn!("vkAllocateCommandBuffers", FnAllocCmdBufs);
            let create_fence: FnCreateFence = dev_fn!("vkCreateFence", FnCreateFence);
            let create_buffer: FnCreateBuffer = dev_fn!("vkCreateBuffer", FnCreateBuffer);
            let get_buf_reqs: FnGetBufMemReqs =
                dev_fn!("vkGetBufferMemoryRequirements", FnGetBufMemReqs);
            let bind_buf_mem: FnBindBufMem = dev_fn!("vkBindBufferMemory", FnBindBufMem);
            let create_image: FnCreateImage = dev_fn!("vkCreateImage", FnCreateImage);
            let get_img_reqs: FnGetImgMemReqs =
                dev_fn!("vkGetImageMemoryRequirements", FnGetImgMemReqs);
            let bind_img_mem: FnBindImgMem = dev_fn!("vkBindImageMemory", FnBindImgMem);
            let get_subres: FnGetImgSubresLayout =
                dev_fn!("vkGetImageSubresourceLayout", FnGetImgSubresLayout);
            let create_view: FnCreateImageView = dev_fn!("vkCreateImageView", FnCreateImageView);
            let alloc_mem: FnAllocMem = dev_fn!("vkAllocateMemory", FnAllocMem);
            let create_qp: FnCreateQueryPool = dev_fn!("vkCreateQueryPool", FnCreateQueryPool);
            let create_vs: FnCreateVideoSession =
                dev_fn!("vkCreateVideoSessionKHR", FnCreateVideoSession);
            let get_vs_reqs: FnGetVideoMemReqs =
                dev_fn!("vkGetVideoSessionMemoryRequirementsKHR", FnGetVideoMemReqs);
            let bind_vs_mem: FnBindVideoMem =
                dev_fn!("vkBindVideoSessionMemoryKHR", FnBindVideoMem);
            let create_vsp: FnCreateVideoParams =
                dev_fn!("vkCreateVideoSessionParametersKHR", FnCreateVideoParams);

            let fns = VkFns {
                destroy_instance,
                destroy_device: dev_fn!("vkDestroyDevice", FnDestroyDevice),
                destroy_cmd_pool: dev_fn!("vkDestroyCommandPool", FnDestroyCmdPool),
                reset_cmd_buf: dev_fn!("vkResetCommandBuffer", FnResetCmdBuf),
                begin_cmd_buf: dev_fn!("vkBeginCommandBuffer", FnBeginCmdBuf),
                end_cmd_buf: dev_fn!("vkEndCommandBuffer", FnEndCmdBuf),
                destroy_fence: dev_fn!("vkDestroyFence", FnDestroyFence),
                reset_fences: dev_fn!("vkResetFences", FnResetFences),
                wait_for_fences: dev_fn!("vkWaitForFences", FnWaitForFences),
                queue_submit: dev_fn!("vkQueueSubmit", FnQueueSubmit),
                destroy_buffer: dev_fn!("vkDestroyBuffer", FnDestroyBuffer),
                destroy_image: dev_fn!("vkDestroyImage", FnDestroyImage),
                destroy_image_view: dev_fn!("vkDestroyImageView", FnDestroyImageView),
                free_mem: dev_fn!("vkFreeMemory", FnFreeMem),
                map_mem: dev_fn!("vkMapMemory", FnMapMem),
                unmap_mem: dev_fn!("vkUnmapMemory", FnUnmapMem),
                destroy_query_pool: dev_fn!("vkDestroyQueryPool", FnDestroyQueryPool),
                get_query_results: dev_fn!("vkGetQueryPoolResults", FnGetQueryResults),
                cmd_reset_query_pool: dev_fn!("vkCmdResetQueryPool", FnCmdResetQueryPool),
                cmd_begin_query: dev_fn!("vkCmdBeginQuery", FnCmdBeginQuery),
                cmd_end_query: dev_fn!("vkCmdEndQuery", FnCmdEndQuery),
                cmd_pipeline_barrier: dev_fn!("vkCmdPipelineBarrier", FnCmdPipelineBarrier),
                destroy_video_session: dev_fn!("vkDestroyVideoSessionKHR", FnDestroyVideoSession),
                destroy_video_params: dev_fn!(
                    "vkDestroyVideoSessionParametersKHR",
                    FnDestroyVideoParams
                ),
                cmd_begin_video: dev_fn!("vkCmdBeginVideoCodingKHR", FnCmdBeginVideo),
                cmd_end_video: dev_fn!("vkCmdEndVideoCodingKHR", FnCmdEndVideo),
                cmd_control_video: dev_fn!("vkCmdControlVideoCodingKHR", FnCmdControlVideo),
                cmd_encode_video: dev_fn!("vkCmdEncodeVideoKHR", FnCmdEncodeVideo),
            };

            let mut queue = null_mut();
            unsafe { get_queue(device, q_family, 0, &mut queue) };

            let mut enc = Self {
                fns,
                instance,
                device,
                queue,
                cmd_pool: 0,
                cmd_buf: null_mut(),
                fence: 0,
                query_pool: 0,
                session: 0,
                session_params: 0,
                session_mems: Vec::new(),
                src_img: 0,
                src_mem: 0,
                src_view: 0,
                src_y_offset: 0,
                src_y_pitch: width as usize,
                src_uv_offset: (width as usize) * (height as usize),
                src_uv_pitch: width as usize,
                dpb_imgs: [0; 2],
                dpb_mems: [0; 2],
                dpb_views: [0; 2],
                dst_buf: 0,
                dst_mem: 0,
                dst_size: (u64::from(width) * u64::from(height) * 2).max(524_288),
                codec,
                pixel_format,
                width,
                height,
                fps: fps.max(1),
                bitrate_bps: u64::from(bitrate_kbps.max(128)) * 1_000,
                gop_frames: gop_frames.max(1),
                frame_idx: 0,
                dpb_slot: 0,
                session_initialized: false,
                bitrate_dirty: true,
                src_layout_ready: false,
                dpb_layout_ready: [false; 2],
                av1_min_q_index,
                av1_max_q_index,
                av1_frame_counter: 0,
                av1_prev_frame_type: STD_VIDEO_AV1_FRAME_TYPE_KEY,
                av1_prev_order_hint: 0,
                packer: crate::h264_annexb::LiveBitstreamPacker::new(match codec {
                    VideoCodec::H264 => crate::h264_annexb::LiveVideoCodec::H264,
                    VideoCodec::Hevc => crate::h264_annexb::LiveVideoCodec::Hevc,
                    VideoCodec::Av1 => crate::h264_annexb::LiveVideoCodec::Av1,
                }),
            };

            // Create command pool, command buffer, fence, feedback query pool.
            let cp_ci = VkCommandPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                p_next: null(),
                flags: 0x02, // VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT
                queue_family_index: q_family,
            };
            if unsafe { create_cmd_pool(device, &cp_ci, null_mut(), &mut enc.cmd_pool) } != VK_SUCCESS {
                return Err("vkCreateCommandPool failed".into());
            }
            let cb_ai = VkCommandBufferAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                p_next: null(),
                command_pool: enc.cmd_pool,
                level: 0,
                command_buffer_count: 1,
            };
            if unsafe { alloc_cmd_bufs(device, &cb_ai, &mut enc.cmd_buf) } != VK_SUCCESS {
                return Err("vkAllocateCommandBuffers failed".into());
            }
            let f_ci = VkFenceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                p_next: null(),
                flags: 0,
            };
            if unsafe { create_fence(device, &f_ci, null_mut(), &mut enc.fence) } != VK_SUCCESS {
                return Err("vkCreateFence failed".into());
            }
            let fb_ci = VkQueryPoolVideoEncodeFeedbackCreateInfoKHR {
                s_type: VK_STRUCTURE_TYPE_QUERY_POOL_VIDEO_ENCODE_FEEDBACK_CREATE_INFO_KHR,
                p_next: (&profile as *const VkVideoProfileInfoKHR).cast(),
                encode_feedback_flags: VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BUFFER_OFFSET_BIT_KHR
                    | VK_VIDEO_ENCODE_FEEDBACK_BITSTREAM_BYTES_WRITTEN_BIT_KHR,
            };
            let qp_ci = VkQueryPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                p_next: (&fb_ci as *const VkQueryPoolVideoEncodeFeedbackCreateInfoKHR).cast(),
                flags: 0,
                query_type: VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR,
                query_count: 1,
                pipeline_statistics: 0,
            };
            if unsafe { create_qp(device, &qp_ci, null_mut(), &mut enc.query_pool) } != VK_SUCCESS {
                return Err("vkCreateQueryPool(VIDEO_ENCODE_FEEDBACK) failed".into());
            }

            // Create and bind VkVideoSessionKHR.
            let av1_session_ci = VkVideoEncodeAV1SessionCreateInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_SESSION_CREATE_INFO_KHR,
                p_next: null(),
                use_max_level: 0,
                max_level: 0,
            };
            let vs_ci = VkVideoSessionCreateInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_SESSION_CREATE_INFO_KHR,
                p_next: if codec == VideoCodec::Av1 {
                    (&av1_session_ci as *const VkVideoEncodeAV1SessionCreateInfoKHR).cast()
                } else {
                    null()
                },
                queue_family_index: q_family,
                flags: 0,
                p_video_profile: &profile,
                picture_format: vk_fmt,
                max_coded_extent: VkExtent2D { width, height },
                reference_picture_format: vk_fmt,
                max_dpb_slots: 2.min(caps.max_dpb_slots.max(1)),
                max_active_reference_pictures: 1.min(caps.max_active_reference_pictures.max(1)),
                p_std_header_version: &caps.std_header_version,
            };
            if unsafe { create_vs(device, &vs_ci, null_mut(), &mut enc.session) } != VK_SUCCESS {
                return Err("vkCreateVideoSessionKHR failed".into());
            }
            let mut req_count = 0u32;
            let _ = unsafe { get_vs_reqs(device, enc.session, &mut req_count, null_mut()) };
            if req_count > 0 {
                let mut reqs: Vec<VkVideoSessionMemoryRequirementsKHR> = (0..req_count)
                    .map(|_| VkVideoSessionMemoryRequirementsKHR {
                        s_type: 1_000_023_015, // VK_STRUCTURE_TYPE_VIDEO_SESSION_MEMORY_REQUIREMENTS_KHR
                        p_next: null_mut(),
                        memory_bind_index: 0,
                        memory_requirements: VkMemoryRequirements {
                            size: 0,
                            alignment: 0,
                            memory_type_bits: 0,
                        },
                    })
                    .collect();
                if unsafe { get_vs_reqs(device, enc.session, &mut req_count, reqs.as_mut_ptr()) }
                    != VK_SUCCESS
                {
                    return Err("vkGetVideoSessionMemoryRequirementsKHR failed".into());
                }
                let mut binds = Vec::with_capacity(reqs.len());
                for r in &reqs {
                    let mt = find_memory_type(&mem_props, r.memory_requirements.memory_type_bits, 0)
                        .ok_or("No matching Vulkan memory type for video session")?;
                    let ai = VkMemoryAllocateInfo {
                        s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                        p_next: null(),
                        allocation_size: r.memory_requirements.size,
                        memory_type_index: mt,
                    };
                    let mut mem = 0u64;
                    if unsafe { alloc_mem(device, &ai, null_mut(), &mut mem) } != VK_SUCCESS {
                        return Err("vkAllocateMemory(video session) failed".into());
                    }
                    enc.session_mems.push(mem);
                    binds.push(VkBindVideoSessionMemoryInfoKHR {
                        s_type: VK_STRUCTURE_TYPE_BIND_VIDEO_SESSION_MEMORY_INFO_KHR,
                        p_next: null(),
                        memory_bind_index: r.memory_bind_index,
                        memory: mem,
                        memory_offset: 0,
                        memory_size: r.memory_requirements.size,
                    });
                }
                if unsafe { bind_vs_mem(device, enc.session, binds.len() as u32, binds.as_ptr()) }
                    != VK_SUCCESS
                {
                    return Err("vkBindVideoSessionMemoryKHR failed".into());
                }
            }

            let mut av1_sequence = Box::new(Av1SequenceHeaderSet::default());
            if codec == VideoCodec::Av1 {
                av1_sequence.fill(&Av1SequenceSpec::new(
                    width,
                    height,
                    fps.max(1),
                    bit_depth as u8,
                ));
            }
            let av1_params_ci = VkVideoEncodeAV1SessionParametersCreateInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_SESSION_PARAMETERS_CREATE_INFO_KHR,
                p_next: null(),
                p_std_sequence_header: &av1_sequence.sequence_header,
                p_std_decoder_model_info: &av1_sequence.decoder_model,
                std_operating_point_count: 1,
                p_std_operating_points: &av1_sequence.operating_point,
            };
            let vsp_ci = VkVideoSessionParametersCreateInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_SESSION_PARAMETERS_CREATE_INFO_KHR,
                p_next: if codec == VideoCodec::Av1 {
                    (&av1_params_ci as *const VkVideoEncodeAV1SessionParametersCreateInfoKHR).cast()
                } else {
                    null()
                },
                flags: 0,
                video_session_parameters_template: 0,
                video_session: enc.session,
            };
            if unsafe { create_vsp(device, &vsp_ci, null_mut(), &mut enc.session_params) }
                != VK_SUCCESS
            {
                return Err("vkCreateVideoSessionParametersKHR failed".into());
            }

            // Allocate host-visible output bitstream buffer.
            let prof_list = VkVideoProfileListInfoKHR {
                s_type: VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR,
                p_next: null(),
                profile_count: 1,
                p_profiles: &profile,
            };
            let align = caps.min_bitstream_buffer_size_alignment.max(4096);
            enc.dst_size = (enc.dst_size + align - 1) & !(align - 1);
            let buf_ci = VkBufferCreateInfo {
                s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                p_next: (&prof_list as *const VkVideoProfileListInfoKHR).cast(),
                flags: 0,
                size: enc.dst_size,
                usage: VK_BUFFER_USAGE_VIDEO_ENCODE_DST_BIT_KHR,
                sharing_mode: 0,
                queue_family_index_count: 0,
                p_queue_family_indices: null(),
            };
            if unsafe { create_buffer(device, &buf_ci, null_mut(), &mut enc.dst_buf) } != VK_SUCCESS {
                return Err("vkCreateBuffer(VIDEO_ENCODE_DST) failed".into());
            }
            let mut breqs = VkMemoryRequirements {
                size: 0,
                alignment: 0,
                memory_type_bits: 0,
            };
            unsafe { get_buf_reqs(device, enc.dst_buf, &mut breqs) };
            let b_mt = find_memory_type(
                &mem_props,
                breqs.memory_type_bits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            )
            .ok_or("No host-visible Vulkan memory for encoded bitstream")?;
            let bai = VkMemoryAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                p_next: null(),
                allocation_size: breqs.size,
                memory_type_index: b_mt,
            };
            if unsafe { alloc_mem(device, &bai, null_mut(), &mut enc.dst_mem) } != VK_SUCCESS
                || unsafe { bind_buf_mem(device, enc.dst_buf, enc.dst_mem, 0) } != VK_SUCCESS
            {
                return Err("Allocate/bind Vulkan bitstream buffer memory failed".into());
            }

            // Allocate host-visible linear input YUV image + 2 optimal DPB reference images.
            let create_yuv_img = |linear: bool, usage: u32| -> Result<(u64, u64, u64), String> {
                let img_ci = VkImageCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                    p_next: (&prof_list as *const VkVideoProfileListInfoKHR).cast(),
                    flags: 0,
                    image_type: 1, // 2D
                    format: vk_fmt,
                    extent: VkExtent3D {
                        width,
                        height,
                        depth: 1,
                    },
                    mip_levels: 1,
                    array_layers: 1,
                    samples: 1,
                    tiling: if linear { 1 } else { 0 }, // 1=LINEAR, 0=OPTIMAL
                    usage,
                    sharing_mode: 0,
                    queue_family_index_count: 0,
                    p_queue_family_indices: null(),
                    initial_layout: if linear {
                        VK_IMAGE_LAYOUT_PREINITIALIZED
                    } else {
                        VK_IMAGE_LAYOUT_UNDEFINED
                    },
                };
                let mut img = 0u64;
                if unsafe { create_image(device, &img_ci, null_mut(), &mut img) } != VK_SUCCESS {
                    return Err("vkCreateImage(Vulkan Video YUV) failed".into());
                }
                let mut ireqs = VkMemoryRequirements {
                    size: 0,
                    alignment: 0,
                    memory_type_bits: 0,
                };
                unsafe { get_img_reqs(device, img, &mut ireqs) };
                let want = if linear {
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                } else {
                    0
                };
                let mt = find_memory_type(&mem_props, ireqs.memory_type_bits, want)
                    .ok_or("No matching Vulkan memory for YUV image")?;
                let iai = VkMemoryAllocateInfo {
                    s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                    p_next: null(),
                    allocation_size: ireqs.size,
                    memory_type_index: mt,
                };
                let mut mem = 0u64;
                if unsafe { alloc_mem(device, &iai, null_mut(), &mut mem) } != VK_SUCCESS
                    || unsafe { bind_img_mem(device, img, mem, 0) } != VK_SUCCESS
                {
                    return Err("Allocate/bind Vulkan YUV image memory failed".into());
                }
                let view_ci = VkImageViewCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                    p_next: null(),
                    flags: 0,
                    image: img,
                    view_type: 1, // 2D
                    format: vk_fmt,
                    components: [0; 4],
                    subresource_range: VkImageSubresourceRange {
                        aspect_mask: 0x01, // COLOR
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                };
                let mut view = 0u64;
                if unsafe { create_view(device, &view_ci, null_mut(), &mut view) } != VK_SUCCESS {
                    return Err("vkCreateImageView(Vulkan Video) failed".into());
                }
                Ok((img, mem, view))
            };

            let (si, sm, sv) = create_yuv_img(true, VK_IMAGE_USAGE_VIDEO_ENCODE_SRC_BIT_KHR)?;
            enc.src_img = si;
            enc.src_mem = sm;
            enc.src_view = sv;
            let mut y_lay = VkSubresourceLayout {
                offset: 0,
                size: 0,
                row_pitch: 0,
                array_pitch: 0,
                depth_pitch: 0,
            };
            let mut uv_lay = y_lay;
            unsafe {
                get_subres(
                    device,
                    enc.src_img,
                    &VkImageSubresource {
                        aspect_mask: 0x0000_0010, // PLANE_0
                        mip_level: 0,
                        array_layer: 0,
                    },
                    &mut y_lay,
                );
                get_subres(
                    device,
                    enc.src_img,
                    &VkImageSubresource {
                        aspect_mask: 0x0000_0020, // PLANE_1
                        mip_level: 0,
                        array_layer: 0,
                    },
                    &mut uv_lay,
                );
            }
            enc.src_y_offset = y_lay.offset as usize;
            enc.src_y_pitch = (y_lay.row_pitch as usize).max(width as usize);
            enc.src_uv_offset = uv_lay.offset as usize;
            enc.src_uv_pitch = (uv_lay.row_pitch as usize).max(width as usize);

            for slot in 0..2 {
                let (di, dm, dv) = create_yuv_img(false, VK_IMAGE_USAGE_VIDEO_ENCODE_DPB_BIT_KHR)?;
                enc.dpb_imgs[slot] = di;
                enc.dpb_mems[slot] = dm;
                enc.dpb_views[slot] = dv;
            }

            Ok(enc)
        }

        pub fn friendly_name(&self) -> &'static str {
            match (self.codec, self.pixel_format) {
                (VideoCodec::H264, _) => "Linux Vulkan Video H.264",
                (VideoCodec::Hevc, PixelFormat::P010) => "Linux Vulkan Video HEVC 10-bit",
                (VideoCodec::Hevc, PixelFormat::Nv12) => "Linux Vulkan Video HEVC",
                (VideoCodec::Av1, _) => "Linux Vulkan Video AV1",
            }
        }

        pub fn codec(&self) -> VideoCodec {
            self.codec
        }

        pub fn pixel_format(&self) -> PixelFormat {
            self.pixel_format
        }

        pub fn set_bitrate_kbps(&mut self, bitrate_kbps: u32) -> bool {
            self.bitrate_bps = u64::from(bitrate_kbps.max(128)) * 1_000;
            self.bitrate_dirty = true;
            true
        }

        pub fn encode_frame(
            &mut self,
            pixels: &[u8],
            _pts_us: u64,
            _dur_us: u64,
            force_keyframe: bool,
        ) -> Result<Vec<crate::h264_annexb::EncodedVideoFrame>, String> {
            let bps = match self.pixel_format {
                PixelFormat::Nv12 => 1usize,
                PixelFormat::P010 => 2usize,
            };
            let w = self.width as usize;
            let h = self.height as usize;
            let row_bytes = w * bps;
            let y_bytes = row_bytes * h;
            let expected = y_bytes + y_bytes / 2;
            if pixels.len() != expected {
                return Err(format!(
                    "Vulkan Video {:?} size mismatch: got {}, expected {expected}",
                    self.pixel_format,
                    pixels.len()
                ));
            }

            // Copy Y & UV planes into host-visible linear VkImage.
            let mut ptr = null_mut();
            if unsafe { (self.fns.map_mem)(self.device, self.src_mem, 0, u64::MAX, 0, &mut ptr) }
                != VK_SUCCESS
                || ptr.is_null()
            {
                return Err("vkMapMemory(src_mem) failed".into());
            }
            unsafe {
                let dst = ptr as *mut u8;
                for r in 0..h {
                    std::ptr::copy_nonoverlapping(
                        pixels.as_ptr().add(r * row_bytes),
                        dst.add(self.src_y_offset + r * self.src_y_pitch),
                        row_bytes,
                    );
                }
                for r in 0..(h / 2) {
                    std::ptr::copy_nonoverlapping(
                        pixels.as_ptr().add(y_bytes + r * row_bytes),
                        dst.add(self.src_uv_offset + r * self.src_uv_pitch),
                        row_bytes,
                    );
                }
                (self.fns.unmap_mem)(self.device, self.src_mem);
            }

            let is_idr = force_keyframe || !self.session_initialized || (self.frame_idx % self.gop_frames == 0);
            let cur_slot = self.dpb_slot;
            let prev_slot = 1 - cur_slot;
            let av1_order_hint = (self.av1_frame_counter & 0x7F) as u8;

            unsafe {
                let _ = (self.fns.reset_fences)(self.device, 1, &self.fence);
                let _ = (self.fns.reset_cmd_buf)(self.cmd_buf, 0);
                let beg = VkCommandBufferBeginInfo {
                    s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    p_next: null(),
                    flags: 0x01, // ONE_TIME_SUBMIT
                    p_inheritance_info: null(),
                };
                if (self.fns.begin_cmd_buf)(self.cmd_buf, &beg) != VK_SUCCESS {
                    return Err("vkBeginCommandBuffer failed".into());
                }

                // Transition source & DPB images into VIDEO_ENCODE_SRC/DPB layouts on first use.
                let mut barriers = Vec::new();
                if !self.src_layout_ready {
                    barriers.push(VkImageMemoryBarrier {
                        s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        p_next: null(),
                        src_access_mask: 0,
                        dst_access_mask: 0,
                        old_layout: VK_IMAGE_LAYOUT_PREINITIALIZED,
                        new_layout: VK_IMAGE_LAYOUT_VIDEO_ENCODE_SRC_KHR,
                        src_queue_family_index: u32::MAX,
                        dst_queue_family_index: u32::MAX,
                        image: self.src_img,
                        subresource_range: VkImageSubresourceRange {
                            aspect_mask: 0x01,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        },
                    });
                    self.src_layout_ready = true;
                }
                for slot in 0..2 {
                    if !self.dpb_layout_ready[slot] {
                        barriers.push(VkImageMemoryBarrier {
                            s_type: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                            p_next: null(),
                            src_access_mask: 0,
                            dst_access_mask: 0,
                            old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                            new_layout: VK_IMAGE_LAYOUT_VIDEO_ENCODE_DPB_KHR,
                            src_queue_family_index: u32::MAX,
                            dst_queue_family_index: u32::MAX,
                            image: self.dpb_imgs[slot],
                            subresource_range: VkImageSubresourceRange {
                                aspect_mask: 0x01,
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            },
                        });
                        self.dpb_layout_ready[slot] = true;
                    }
                }
                if !barriers.is_empty() {
                    (self.fns.cmd_pipeline_barrier)(
                        self.cmd_buf,
                        0x0001_0000, // TOP_OF_PIPE
                        0x0001_0000,
                        0,
                        0,
                        null(),
                        0,
                        null(),
                        barriers.len() as u32,
                        barriers.as_ptr(),
                    );
                }

                let src_res = VkVideoPictureResourceInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
                    p_next: null(),
                    coded_offset: VkOffset2D { x: 0, y: 0 },
                    coded_extent: VkExtent2D {
                        width: self.width,
                        height: self.height,
                    },
                    base_array_layer: 0,
                    image_view_binding: self.src_view,
                };
                let cur_dpb_res = VkVideoPictureResourceInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
                    p_next: null(),
                    coded_offset: VkOffset2D { x: 0, y: 0 },
                    coded_extent: VkExtent2D {
                        width: self.width,
                        height: self.height,
                    },
                    base_array_layer: 0,
                    image_view_binding: self.dpb_views[cur_slot],
                };
                let prev_dpb_res = VkVideoPictureResourceInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
                    p_next: null(),
                    coded_offset: VkOffset2D { x: 0, y: 0 },
                    coded_extent: VkExtent2D {
                        width: self.width,
                        height: self.height,
                    },
                    base_array_layer: 0,
                    image_view_binding: self.dpb_views[prev_slot],
                };
                let av1_reference_info = if self.codec == VideoCodec::Av1 {
                    Some(StdVideoEncodeAV1ReferenceInfo {
                        flags: 0,
                        ref_frame_id: 0,
                        frame_type: self.av1_prev_frame_type,
                        order_hint: self.av1_prev_order_hint,
                        reserved1: [0; 3],
                        p_extension_header: null(),
                    })
                } else {
                    None
                };
                let av1_dpb_slot_info = av1_reference_info.as_ref().map(|info| {
                    VkVideoEncodeAV1DpbSlotInfoKHR {
                        s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_DPB_SLOT_INFO_KHR,
                        p_next: null(),
                        p_std_reference_info: info as *const StdVideoEncodeAV1ReferenceInfo,
                    }
                });
                let setup_slot = VkVideoReferenceSlotInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
                    p_next: null(),
                    slot_index: cur_slot as i32,
                    p_picture_resource: &cur_dpb_res,
                };
                let ref_slot = VkVideoReferenceSlotInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR,
                    p_next: av1_dpb_slot_info
                        .as_ref()
                        .map(|slot| {
                            slot as *const VkVideoEncodeAV1DpbSlotInfoKHR as *const std::ffi::c_void
                        })
                        .unwrap_or(null()),
                    slot_index: prev_slot as i32,
                    p_picture_resource: &prev_dpb_res,
                };
                let mut bound_slots = Vec::with_capacity(2);
                bound_slots.push(VkVideoReferenceSlotInfoKHR {
                    slot_index: -1,
                    ..setup_slot
                });
                if !is_idr && self.session_initialized {
                    bound_slots.push(ref_slot);
                }

                (self.fns.cmd_reset_query_pool)(self.cmd_buf, self.query_pool, 0, 1);
                let begin_coding = VkVideoBeginCodingInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
                    p_next: null(),
                    flags: 0,
                    video_session: self.session,
                    video_session_parameters: self.session_params,
                    reference_slot_count: bound_slots.len() as u32,
                    p_reference_slots: bound_slots.as_ptr(),
                };
                (self.fns.cmd_begin_video)(self.cmd_buf, &begin_coding);

                if !self.session_initialized || self.bitrate_dirty {
                    let q_min = self.av1_min_q_index;
                    let q_max = self.av1_max_q_index.max(self.av1_min_q_index);
                    let av1_rc_layer = if self.codec == VideoCodec::Av1 {
                        Some(VkVideoEncodeAV1RateControlLayerInfoKHR {
                            s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_RATE_CONTROL_LAYER_INFO_KHR,
                            p_next: null(),
                            use_min_q_index: 1,
                            min_q_index: VkVideoEncodeAV1QIndexKHR {
                                intra_q_index: q_min,
                                predictive_q_index: q_min,
                                bipredictive_q_index: q_min,
                            },
                            use_max_q_index: 1,
                            max_q_index: VkVideoEncodeAV1QIndexKHR {
                                intra_q_index: q_max,
                                predictive_q_index: q_max,
                                bipredictive_q_index: q_max,
                            },
                            use_max_frame_size: 0,
                            max_frame_size: VkVideoEncodeAV1FrameSizeKHR {
                                intra_frame_size: 0,
                                predictive_frame_size: 0,
                                bipredictive_frame_size: 0,
                            },
                        })
                    } else {
                        None
                    };
                    let rc_layer = VkVideoEncodeRateControlLayerInfoKHR {
                        s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_RATE_CONTROL_LAYER_INFO_KHR,
                        p_next: av1_rc_layer
                            .as_ref()
                            .map(|layer| {
                                layer as *const VkVideoEncodeAV1RateControlLayerInfoKHR
                                    as *const std::ffi::c_void
                            })
                            .unwrap_or(null()),
                        average_bitrate: self.bitrate_bps,
                        max_bitrate: self.bitrate_bps,
                        frame_rate_numerator: self.fps,
                        frame_rate_denominator: 1,
                    };
                    let av1_rc_info = if self.codec == VideoCodec::Av1 {
                        Some(VkVideoEncodeAV1RateControlInfoKHR {
                            s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_RATE_CONTROL_INFO_KHR,
                            p_next: null(),
                            flags: VK_VIDEO_ENCODE_AV1_RATE_CONTROL_REGULAR_GOP_BIT_KHR,
                            gop_frame_count: self.gop_frames,
                            key_frame_period: self.gop_frames,
                            consecutive_bipredictive_frame_count: 0,
                            temporal_layer_count: 1,
                        })
                    } else {
                        None
                    };
                    let rc_info = VkVideoEncodeRateControlInfoKHR {
                        s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_RATE_CONTROL_INFO_KHR,
                        p_next: av1_rc_info
                            .as_ref()
                            .map(|info| {
                                info as *const VkVideoEncodeAV1RateControlInfoKHR
                                    as *const std::ffi::c_void
                            })
                            .unwrap_or(null()),
                        flags: 0,
                        rate_control_mode: VK_VIDEO_ENCODE_RATE_CONTROL_MODE_CBR_BIT_KHR,
                        layer_count: 1,
                        p_layers: &rc_layer,
                        virtual_buffer_size_in_ms: 1_000,
                        initial_virtual_buffer_size_in_ms: 500,
                    };
                    let ctrl = VkVideoCodingControlInfoKHR {
                        s_type: VK_STRUCTURE_TYPE_VIDEO_CODING_CONTROL_INFO_KHR,
                        p_next: (&rc_info as *const VkVideoEncodeRateControlInfoKHR).cast(),
                        flags: (if !self.session_initialized {
                            VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR
                        } else {
                            0
                        }) | VK_VIDEO_CODING_CONTROL_ENCODE_RATE_CONTROL_BIT_KHR,
                    };
                    (self.fns.cmd_control_video)(self.cmd_buf, &ctrl);
                    self.bitrate_dirty = false;
                }

                let av1_std_picture = if self.codec == VideoCodec::Av1 {
                    let mut ref_order_hint = [0u8; STD_VIDEO_AV1_NUM_REF_FRAMES];
                    let mut ref_frame_idx = [-1i8; STD_VIDEO_AV1_REFS_PER_FRAME];
                    if !is_idr && self.session_initialized {
                        ref_order_hint[0] = self.av1_prev_order_hint;
                        ref_frame_idx[0] = 0;
                    }
                    Some(StdVideoEncodeAV1PictureInfo {
                        flags: (1 << 27) | (1 << 28), // show_frame | showable_frame
                        frame_type: if is_idr {
                            STD_VIDEO_AV1_FRAME_TYPE_KEY
                        } else {
                            STD_VIDEO_AV1_FRAME_TYPE_INTER
                        },
                        frame_presentation_time: self.av1_frame_counter,
                        current_frame_id: 0,
                        order_hint: av1_order_hint,
                        primary_ref_frame: 0,
                        refresh_frame_flags: if is_idr { 0xFF } else { 0x01 },
                        coded_denom: 0,
                        render_width_minus_1: self.width.saturating_sub(1) as u16,
                        render_height_minus_1: self.height.saturating_sub(1) as u16,
                        interpolation_filter: STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP,
                        tx_mode: STD_VIDEO_AV1_TX_MODE_LARGEST,
                        delta_q_res: 0,
                        delta_lf_res: 0,
                        ref_order_hint,
                        ref_frame_idx,
                        reserved1: [0; 3],
                        delta_frame_id_minus_1: [0; STD_VIDEO_AV1_REFS_PER_FRAME],
                        p_tile_info: null(),
                        p_quantization: null(),
                        p_segmentation: null(),
                        p_loop_filter: null(),
                        p_cdef: null(),
                        p_loop_restoration: null(),
                        p_global_motion: null(),
                        p_extension_header: null(),
                        p_buffer_removal_times: null(),
                    })
                } else {
                    None
                };
                let av1_picture_info = av1_std_picture.as_ref().map(|picture| {
                    let mut reference_name_slot_indices =
                        [-1i32; VK_MAX_VIDEO_AV1_REFERENCES_PER_FRAME_KHR];
                    if !is_idr && self.session_initialized {
                        reference_name_slot_indices[0] = prev_slot as i32;
                    }
                    let q_min = self.av1_min_q_index;
                    let q_max = self.av1_max_q_index.max(self.av1_min_q_index);
                    VkVideoEncodeAV1PictureInfoKHR {
                        s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_AV1_PICTURE_INFO_KHR,
                        p_next: null(),
                        prediction_mode: if is_idr {
                            VK_VIDEO_ENCODE_AV1_PREDICTION_MODE_INTRA_ONLY_KHR
                        } else {
                            VK_VIDEO_ENCODE_AV1_PREDICTION_MODE_SINGLE_REFERENCE_KHR
                        },
                        rate_control_group: if is_idr {
                            VK_VIDEO_ENCODE_AV1_RATE_CONTROL_GROUP_INTRA_KHR
                        } else {
                            VK_VIDEO_ENCODE_AV1_RATE_CONTROL_GROUP_PREDICTIVE_KHR
                        },
                        constant_q_index: q_min + (q_max - q_min) / 2,
                        p_std_picture_info: picture as *const StdVideoEncodeAV1PictureInfo,
                        reference_name_slot_indices,
                        primary_reference_cdf_only: 0,
                        generate_obu_extension_header: 0,
                    }
                });
                let enc_info = VkVideoEncodeInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_ENCODE_INFO_KHR,
                    p_next: av1_picture_info
                        .as_ref()
                        .map(|info| {
                            info as *const VkVideoEncodeAV1PictureInfoKHR as *const std::ffi::c_void
                        })
                        .unwrap_or(null()),
                    flags: 0,
                    dst_buffer: self.dst_buf,
                    dst_buffer_offset: 0,
                    dst_buffer_range: self.dst_size,
                    src_picture_resource: src_res,
                    p_setup_reference_slot: &setup_slot,
                    reference_slot_count: if !is_idr && self.session_initialized { 1 } else { 0 },
                    p_reference_slots: if !is_idr && self.session_initialized {
                        &ref_slot
                    } else {
                        null()
                    },
                    preceding_externally_encoded_bytes: 0,
                };
                (self.fns.cmd_begin_query)(self.cmd_buf, self.query_pool, 0, 0);
                (self.fns.cmd_encode_video)(self.cmd_buf, &enc_info);
                (self.fns.cmd_end_query)(self.cmd_buf, self.query_pool, 0);

                let end_coding = VkVideoEndCodingInfoKHR {
                    s_type: VK_STRUCTURE_TYPE_VIDEO_END_CODING_INFO_KHR,
                    p_next: null(),
                    flags: 0,
                };
                (self.fns.cmd_end_video)(self.cmd_buf, &end_coding);
                if (self.fns.end_cmd_buf)(self.cmd_buf) != VK_SUCCESS {
                    return Err("vkEndCommandBuffer failed".into());
                }

                let submit = VkSubmitInfo {
                    s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    p_next: null(),
                    wait_semaphore_count: 0,
                    p_wait_semaphores: null(),
                    p_wait_dst_stage_mask: null(),
                    command_buffer_count: 1,
                    p_command_buffers: &self.cmd_buf,
                    signal_semaphore_count: 0,
                    p_signal_semaphores: null(),
                };
                if (self.fns.queue_submit)(self.queue, 1, &submit, self.fence) != VK_SUCCESS {
                    return Err("vkQueueSubmit(Vulkan Video) failed".into());
                }
                if (self.fns.wait_for_fences)(self.device, 1, &self.fence, 1, 2_000_000_000)
                    != VK_SUCCESS
                {
                    return Err("vkWaitForFences(Vulkan Video) timed out".into());
                }
            }

            // Read bitstream offset + bytes written from VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR.
            let mut query_out = [0u32; 3]; // [offset, bytes_written, status]
            if unsafe {
                (self.fns.get_query_results)(
                    self.device,
                    self.query_pool,
                    0,
                    1,
                    std::mem::size_of_val(&query_out),
                    query_out.as_mut_ptr().cast(),
                    std::mem::size_of_val(&query_out) as u64,
                    0x01 | 0x04, // WAIT | WITH_STATUS
                )
            } != VK_SUCCESS
            {
                return Err("vkGetQueryPoolResults(VIDEO_ENCODE_FEEDBACK) failed".into());
            }
            let bs_offset = query_out[0] as usize;
            let bs_len = query_out[1] as usize;
            if bs_len == 0 || (bs_offset + bs_len) as u64 > self.dst_size {
                return Err(format!(
                    "Vulkan Video returned empty/out-of-bounds bitstream (off={bs_offset}, len={bs_len})"
                ));
            }

            let mut bs_ptr = null_mut();
            if unsafe { (self.fns.map_mem)(self.device, self.dst_mem, 0, self.dst_size, 0, &mut bs_ptr) }
                != VK_SUCCESS
                || bs_ptr.is_null()
            {
                return Err("vkMapMemory(dst_mem) failed".into());
            }
            let mut annex_b = Vec::with_capacity(bs_len + 128);
            unsafe {
                let slice =
                    std::slice::from_raw_parts((bs_ptr as *const u8).add(bs_offset), bs_len);
                if self.codec == VideoCodec::Av1 {
                    if is_idr && !crate::h264_annexb::obu_stream_has_sequence_header(slice) {
                        let main10 = self.pixel_format == PixelFormat::P010;
                        annex_b.extend_from_slice(&crate::h264_annexb::build_av1_seq_header_obu(
                            main10,
                            self.width,
                            self.height,
                            self.fps,
                        ));
                    }
                } else if is_idr {
                    if self.codec == VideoCodec::H264 {
                        annex_b.extend_from_slice(&crate::h264_annexb::build_vaapi_h264_sps_annex_b(
                            self.width,
                            self.height,
                            self.fps,
                        ));
                        annex_b
                            .extend_from_slice(&crate::h264_annexb::build_vaapi_h264_pps_annex_b(26));
                    } else {
                        let main10 = self.pixel_format == PixelFormat::P010;
                        annex_b.extend_from_slice(&crate::h264_annexb::build_vaapi_hevc_vps_annex_b(
                            main10,
                            self.width,
                            self.height,
                            self.fps,
                        ));
                        annex_b.extend_from_slice(&crate::h264_annexb::build_vaapi_hevc_sps_annex_b(
                            main10,
                            self.width,
                            self.height,
                            self.fps,
                        ));
                        annex_b
                            .extend_from_slice(&crate::h264_annexb::build_vaapi_hevc_pps_annex_b(26));
                    }
                }
                annex_b.extend_from_slice(slice);
                (self.fns.unmap_mem)(self.device, self.dst_mem);
            }

            self.session_initialized = true;
            self.dpb_slot = prev_slot;
            self.frame_idx = if is_idr { 1 } else { self.frame_idx.wrapping_add(1) };
            if self.codec == VideoCodec::Av1 {
                self.av1_prev_frame_type = if is_idr {
                    STD_VIDEO_AV1_FRAME_TYPE_KEY
                } else {
                    STD_VIDEO_AV1_FRAME_TYPE_INTER
                };
                self.av1_prev_order_hint = av1_order_hint;
                self.av1_frame_counter = self.av1_frame_counter.wrapping_add(1);
            }

            Ok(self.packer.pack(&annex_b).into_iter().collect())
        }

        pub fn flush_frames(&mut self) -> Result<Vec<crate::h264_annexb::EncodedVideoFrame>, String> {
            Ok(Vec::new())
        }
    }

    impl Drop for VulkanVideoLiveEncoder {
        fn drop(&mut self) {
            unsafe {
                if self.dst_buf != 0 {
                    (self.fns.destroy_buffer)(self.device, self.dst_buf, null_mut());
                }
                if self.dst_mem != 0 {
                    (self.fns.free_mem)(self.device, self.dst_mem, null_mut());
                }
                for slot in 0..2 {
                    if self.dpb_views[slot] != 0 {
                        (self.fns.destroy_image_view)(self.device, self.dpb_views[slot], null_mut());
                    }
                    if self.dpb_imgs[slot] != 0 {
                        (self.fns.destroy_image)(self.device, self.dpb_imgs[slot], null_mut());
                    }
                    if self.dpb_mems[slot] != 0 {
                        (self.fns.free_mem)(self.device, self.dpb_mems[slot], null_mut());
                    }
                }
                if self.src_view != 0 {
                    (self.fns.destroy_image_view)(self.device, self.src_view, null_mut());
                }
                if self.src_img != 0 {
                    (self.fns.destroy_image)(self.device, self.src_img, null_mut());
                }
                if self.src_mem != 0 {
                    (self.fns.free_mem)(self.device, self.src_mem, null_mut());
                }
                if self.session_params != 0 {
                    (self.fns.destroy_video_params)(self.device, self.session_params, null_mut());
                }
                if self.session != 0 {
                    (self.fns.destroy_video_session)(self.device, self.session, null_mut());
                }
                for &mem in &self.session_mems {
                    if mem != 0 {
                        (self.fns.free_mem)(self.device, mem, null_mut());
                    }
                }
                if self.query_pool != 0 {
                    (self.fns.destroy_query_pool)(self.device, self.query_pool, null_mut());
                }
                if self.fence != 0 {
                    (self.fns.destroy_fence)(self.device, self.fence, null_mut());
                }
                if self.cmd_pool != 0 {
                    (self.fns.destroy_cmd_pool)(self.device, self.cmd_pool, null_mut());
                }
                if !self.device.is_null() {
                    (self.fns.destroy_device)(self.device, null_mut());
                }
                if !self.instance.is_null() {
                    (self.fns.destroy_instance)(self.instance, null_mut());
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
pub use linux_impl::VulkanVideoLiveEncoder;

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[test]
    fn vulkan_video_khronos_abi_constants_and_struct_layouts_match_spec() {
        assert_eq!(VK_QUEUE_VIDEO_ENCODE_BIT_KHR, 0x40);
        assert_eq!(VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR, 1_000_023_000);
        assert_eq!(VK_STRUCTURE_TYPE_VIDEO_ENCODE_INFO_KHR, 1_000_299_000);
        assert_eq!(VK_STRUCTURE_TYPE_VIDEO_ENCODE_H264_PROFILE_INFO_KHR, 1_000_038_008);
        assert_eq!(VK_STRUCTURE_TYPE_VIDEO_ENCODE_H265_PROFILE_INFO_KHR, 1_000_039_008);
        assert_eq!(VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR, 1_000_299_000);

        assert_eq!(size_of::<VkExtensionProperties>(), 260);
        assert_eq!(size_of::<VkMemoryRequirements>(), 24);
        assert_eq!(align_of::<VkVideoEncodeInfoKHR>(), 8);
        assert_eq!(align_of::<VkVideoEncodeRateControlInfoKHR>(), 8);

        let (fmt8, bd8, bps8) = vulkan_pixel_format_spec(false);
        assert_eq!(fmt8, VK_FORMAT_G8_B8R8_2PLANE_420_UNORM);
        assert_eq!(bd8, VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR);
        assert_eq!(bps8, 1);

        let (fmt10, bd10, bps10) = vulkan_pixel_format_spec(true);
        assert_eq!(fmt10, VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16);
        assert_eq!(bd10, VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR);
        assert_eq!(bps10, 2);
    }
}
