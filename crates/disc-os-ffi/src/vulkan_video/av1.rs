//! The AV1 binary interface the Vulkan Video codec operation carries.
//!
//! The structures here mirror the Khronos Video Std AV1 definitions that
//! `VK_KHR_video_encode_av1` and `VK_KHR_video_decode_av1` pass to the
//! driver. They are laid out exactly as the C definitions are, so a driver
//! reads the same bytes a C program would hand it.

use crate::h264_annexb::{av1_level_idx, finish_av1_obu_bits, write_obu_leb128, RbspWriter};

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
/// The transfer characteristics of a BT.709 picture.
pub const STD_VIDEO_AV1_TRANSFER_CHARACTERISTICS_BT_709: u32 = 1;
/// The matrix coefficients of a BT.709 picture.
pub const STD_VIDEO_AV1_MATRIX_COEFFICIENTS_BT_709: u32 = 1;
/// An unknown chroma sample position.
pub const STD_VIDEO_AV1_CHROMA_SAMPLE_POSITION_UNKNOWN: u32 = 0;

/// The flags of an AV1 sequence header.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoAV1SequenceHeaderFlags {
    /// Whether the picture is a still picture.
    pub still_picture: u32,
    /// Whether the sequence header is the reduced form.
    pub reduced_still_picture_header: u32,
    /// Whether the picture uses one hundred and twenty eight by one hundred
    /// and twenty eight superblocks.
    pub use_128x128_superblock: u32,
    /// Whether the filter intra tool is available.
    pub enable_filter_intra: u32,
    /// Whether the intra edge filter tool is available.
    pub enable_intra_edge_filter: u32,
    /// Whether the interintra compound tool is available.
    pub enable_interintra_compound: u32,
    /// Whether the masked compound tool is available.
    pub enable_masked_compound: u32,
    /// Whether the warped motion tool is available.
    pub enable_warped_motion: u32,
    /// Whether the dual filter tool is available.
    pub enable_dual_filter: u32,
    /// Whether the picture carries order hints.
    pub enable_order_hint: u32,
    /// Whether the joint compound tool is available.
    pub enable_jnt_comp: u32,
    /// Whether the reference frame motion vectors are carried.
    pub enable_ref_frame_mvs: u32,
    /// Whether the picture carries frame identifiers.
    pub frame_id_numbers_present_flag: u32,
    /// Whether the super resolution tool is available.
    pub enable_superres: u32,
    /// Whether the adaptive filter tool is available.
    pub enable_cdef: u32,
    /// Whether the loop restoration tool is available.
    pub enable_restoration: u32,
    /// Whether the picture carries film grain parameters.
    pub film_grain_params_present: u32,
    /// Whether the sequence header carries timing information.
    pub timing_info_present_flag: u32,
    /// Whether the sequence header carries initial display delays.
    pub initial_display_delay_present_flag: u32,
    /// Padding.
    pub reserved: u32,
}

/// The flags of an AV1 colour configuration.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoAV1ColorConfigFlags {
    /// Whether the picture has no colour planes.
    pub mono_chrome: u32,
    /// Whether the picture carries the full colour range.
    pub color_range: u32,
    /// Whether the chroma quantiser deltas differ.
    pub separate_uv_delta_q: u32,
    /// Whether the colour description is carried.
    pub color_description_present_flag: u32,
    /// Padding.
    pub reserved: u32,
}

/// The colour configuration of an AV1 picture.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoAV1ColorConfig {
    /// The flags of the configuration.
    pub flags: StdVideoAV1ColorConfigFlags,
    /// The bit depth of the samples.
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

/// The flags of an AV1 timing information block.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoAV1TimingInfoFlags {
    /// Whether every picture is shown for the same time.
    pub equal_picture_interval: u32,
    /// Padding.
    pub reserved: u32,
}

/// The timing information of an AV1 sequence.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoAV1TimingInfo {
    /// The flags of the block.
    pub flags: StdVideoAV1TimingInfoFlags,
    /// The number of units a display tick covers.
    pub num_units_in_display_tick: u32,
    /// The number of units a second covers.
    pub time_scale: u32,
    /// The number of ticks between pictures, less one.
    pub num_ticks_per_picture_minus_1: u32,
}

/// The sequence header of an AV1 picture stream.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoAV1SequenceHeader {
    /// The flags of the header.
    pub flags: StdVideoAV1SequenceHeaderFlags,
    /// The profile of the stream.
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
    /// Padding.
    pub reserved1: u8,
    /// The colour configuration of the stream.
    pub p_color_config: StdVideoAV1ColorConfig,
    /// The timing information of the stream.
    pub p_timing_info: StdVideoAV1TimingInfo,
}

/// The decoder model information of an AV1 operating point.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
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

/// The flags of an AV1 operating point.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoEncodeAV1OperatingPointInfoFlags {
    /// Whether the operating point carries a decoder model.
    pub decoder_model_present_for_this_op: u32,
    /// Whether the operating point runs without delay.
    pub low_delay_mode_flag: u32,
    /// Whether the operating point carries an initial display delay.
    pub initial_display_delay_present_for_this_op: u32,
    /// Padding.
    pub reserved: u32,
}

/// One operating point of an AV1 sequence.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoEncodeAV1OperatingPointInfo {
    /// The flags of the operating point.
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

/// The flags of an AV1 encoded picture.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoEncodeAV1PictureInfoFlags {
    /// Whether the picture survives a loss without a reference.
    pub error_resilient_mode: u32,
    /// Whether the adaptive probability updates are skipped.
    pub disable_cdf_update: u32,
    /// Whether the picture uses super resolution.
    pub use_superres: u32,
    /// Whether the picture is rendered at another size.
    pub render_and_frame_size_different: u32,
    /// Whether the screen content tools are available.
    pub allow_screen_content_tools: u32,
    /// Whether the interpolation filter may change.
    pub is_filter_switchable: u32,
    /// Whether the picture forces integer motion vectors.
    pub force_integer_mv: u32,
    /// Whether the picture carries its own size.
    pub frame_size_override_flag: u32,
    /// Whether the picture carries buffer removal times.
    pub buffer_removal_time_present_flag: u32,
    /// Whether the picture may carry an intra block copy.
    pub allow_intrabc: u32,
    /// Whether the picture signals its references briefly.
    pub frame_refs_short_signaling: u32,
    /// Whether the picture may carry precise motion vectors.
    pub allow_high_precision_mv: u32,
    /// Whether the motion mode may change.
    pub is_motion_mode_switchable: u32,
    /// Whether the picture uses reference frame motion vectors.
    pub use_ref_frame_mvs: u32,
    /// Whether the adaptive probability updates are skipped at the frame end.
    pub disable_frame_end_update_cdf: u32,
    /// Whether the warped motion tool is available.
    pub allow_warped_motion: u32,
    /// Whether the reduced transform set is used.
    pub reduced_tx_set: u32,
    /// Whether the picture selects its references.
    pub reference_select: u32,
    /// Whether the skip mode is present.
    pub skip_mode_present: u32,
    /// Whether the quantiser deltas are present.
    pub delta_q_present: u32,
    /// Whether the loop filter deltas are present.
    pub delta_lf_present: u32,
    /// Whether the loop filter carries several deltas.
    pub delta_lf_multi: u32,
    /// Whether the picture is segmented.
    pub segmentation_enabled: u32,
    /// Whether the segment map is updated.
    pub segmentation_update_map: u32,
    /// Whether the segment map is updated over time.
    pub segmentation_temporal_update: u32,
    /// Whether the segment data is updated.
    pub segmentation_update_data: u32,
    /// Whether the picture uses a large restoration window.
    pub uses_lr: u32,
    /// Whether the picture uses a large chroma restoration window.
    pub uses_chroma_lr: u32,
    /// Whether the picture is shown.
    pub show_frame: u32,
    /// Whether the picture may be shown.
    pub showable_frame: u32,
    /// Padding.
    pub reserved: u32,
}

/// The extension header of an AV1 reference.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoEncodeAV1ExtensionHeader {
    /// The temporal layer of the reference.
    pub temporal_id: u8,
    /// The spatial layer of the reference.
    pub spatial_id: u8,
}

/// The information one encoded AV1 picture carries.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StdVideoEncodeAV1PictureInfo {
    /// The flags of the picture.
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
    /// The transform set of the picture.
    pub tx_mode: u32,
    /// The quantiser delta resolution of the picture.
    pub delta_q_res: u8,
    /// The loop filter delta resolution of the picture.
    pub delta_lf_res: u8,
    /// The order hints of the references of the picture.
    pub ref_order_hint: [u8; STD_VIDEO_AV1_NUM_REF_FRAMES],
    /// The reference slots of the references of the picture.
    pub ref_frame_idx: [i8; STD_VIDEO_AV1_REFS_PER_FRAME],
    /// Padding.
    pub reserved1: u8,
    /// The frame identifier deltas of the references of the picture.
    pub delta_frame_id_minus_1: [u32; STD_VIDEO_AV1_REFS_PER_FRAME],
    /// The tile layout of the picture, or nothing when the driver chooses it.
    pub p_tile_info: *const crate::vulkan_video::av1::StdVideoAV1TileInfo,
    /// The quantiser settings of the picture, or nothing when the driver
    /// chooses them.
    pub p_quantization: *const StdVideoAV1Quantization,
    /// The segment settings of the picture, or nothing.
    pub p_segmentation: *const StdVideoAV1Segmentation,
    /// The loop filter settings of the picture, or nothing.
    pub p_loop_filter: *const StdVideoAV1LoopFilter,
    /// The adaptive filter settings of the picture, or nothing.
    pub p_cdef: *const StdVideoAV1CDEF,
    /// The loop restoration settings of the picture, or nothing.
    pub p_loop_restoration: *const StdVideoAV1LoopRestoration,
    /// The global motion settings of the picture, or nothing.
    pub p_global_motion: *const StdVideoAV1GlobalMotion,
    /// The extension header of the picture, or nothing.
    pub p_extension_header: *const StdVideoEncodeAV1ExtensionHeader,
    /// The buffer removal times of the picture, or nothing.
    pub p_buffer_removal_times: *const u32,
}

/// The flags of an AV1 encoded reference.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoEncodeAV1ReferenceInfoFlags {
    /// Whether the adaptive probability updates are skipped at the frame end.
    pub disable_frame_end_update_cdf: u32,
    /// Whether the reference is segmented.
    pub segmentation_enabled: u32,
    /// Padding.
    pub reserved: u32,
}

/// The information one AV1 reference carries.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StdVideoEncodeAV1ReferenceInfo {
    /// The flags of the reference.
    pub flags: StdVideoEncodeAV1ReferenceInfoFlags,
    /// The identifier of the reference frame.
    pub ref_frame_id: u32,
    /// The frame type of the reference.
    pub frame_type: u32,
    /// The order hint of the reference.
    pub order_hint: u8,
    /// Padding.
    pub reserved1: u8,
    /// The extension header of the reference, or nothing.
    pub p_extension_header: *const StdVideoEncodeAV1ExtensionHeader,
}

/// The flags of an AV1 tile layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoAV1TileInfoFlags {
    /// Whether the tiles are spaced evenly.
    pub uniform_tile_spacing_flag: u32,
    /// Padding.
    pub reserved: u32,
}

/// The tile layout of an AV1 picture.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StdVideoAV1TileInfo {
    /// The flags of the layout.
    pub flags: StdVideoAV1TileInfoFlags,
    /// The number of tile columns.
    pub tile_cols: u8,
    /// The number of tile rows.
    pub tile_rows: u8,
    /// The tile the context update covers.
    pub context_update_tile_id: u16,
    /// The size of a tile in bytes, less one.
    pub tile_size_bytes_minus_1: u8,
    /// Padding.
    pub reserved1: u8,
    /// The starting superblock column of each tile column.
    pub p_mi_col_starts: [u16; STD_VIDEO_AV1_MAX_TILE_COLS],
    /// The starting superblock row of each tile row.
    pub p_mi_row_starts: [u16; STD_VIDEO_AV1_MAX_TILE_ROWS],
    /// The width of each tile column in superblocks, less one.
    pub p_width_in_sbs_minus1: [u16; STD_VIDEO_AV1_MAX_TILE_COLS],
    /// The height of each tile row in superblocks, less one.
    pub p_height_in_sbs_minus1: [u16; STD_VIDEO_AV1_MAX_TILE_ROWS],
}

/// The flags of an AV1 quantiser setting.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoAV1QuantizationFlags {
    /// Whether a quantiser matrix is used.
    pub using_qmatrix: u32,
    /// Whether the chroma quantiser deltas differ.
    pub diff_uv_delta: u32,
    /// Padding.
    pub reserved: u32,
}

/// The quantiser settings of an AV1 picture.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoAV1Quantization {
    /// The flags of the settings.
    pub flags: StdVideoAV1QuantizationFlags,
    /// The base quantiser index.
    pub base_q_idx: u8,
    /// The luma direct quantiser delta.
    pub delta_qy_dc: i8,
    /// The chroma direct quantiser delta.
    pub delta_qu_dc: i8,
    /// The chroma direct quantiser delta.
    pub delta_qu_ac: i8,
    /// The luma quantiser delta.
    pub delta_qv_dc: i8,
    /// The luma quantiser delta.
    pub delta_qv_ac: i8,
    /// The luma quantiser matrix index.
    pub qm_y: u8,
    /// The chroma quantiser matrix index.
    pub qm_u: u8,
    /// The chroma quantiser matrix index.
    pub qm_v: u8,
}

/// The segment settings of an AV1 picture.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StdVideoAV1Segmentation {
    /// Which segment features are in use.
    pub feature_enabled: [u8; STD_VIDEO_AV1_MAX_SEGMENTS],
    /// The value of each segment feature.
    pub feature_data: [[i16; STD_VIDEO_AV1_SEG_LVL_MAX]; STD_VIDEO_AV1_MAX_SEGMENTS],
}

/// The flags of an AV1 loop filter setting.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoAV1LoopFilterFlags {
    /// Whether the loop filter carries deltas.
    pub loop_filter_delta_enabled: u32,
    /// Whether the loop filter deltas are updated.
    pub loop_filter_delta_update: u32,
    /// Padding.
    pub reserved: u32,
}

/// The loop filter settings of an AV1 picture.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoAV1LoopFilter {
    /// The flags of the settings.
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

/// The adaptive filter settings of an AV1 picture.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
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

/// The loop restoration settings of an AV1 picture.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoAV1LoopRestoration {
    /// The restoration type of each plane.
    pub frame_restoration_type: [u32; STD_VIDEO_AV1_MAX_NUM_PLANES],
    /// The restoration size of each plane.
    pub loop_restoration_size: [u16; STD_VIDEO_AV1_MAX_NUM_PLANES],
}

/// The global motion settings of an AV1 picture.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoAV1GlobalMotion {
    /// The type of each reference's global motion.
    pub gm_type: [u8; STD_VIDEO_AV1_NUM_REF_FRAMES],
    /// The parameters of each reference's global motion.
    pub gm_params: [[i32; STD_VIDEO_AV1_GLOBAL_MOTION_PARAMS]; STD_VIDEO_AV1_NUM_REF_FRAMES],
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
    /// The decoder model information of the stream, or nothing.
    pub p_std_decoder_model_info: *const StdVideoEncodeAV1DecoderModelInfo,
    /// The number of operating points.
    pub std_operating_point_count: u32,
    /// The operating points of the stream.
    pub p_std_operating_points: *const StdVideoEncodeAV1OperatingPointInfo,
}

/// The sequence header and the operating point of an AV1 live stream.
///
/// The header is the same information the driver is handed, so the picture
/// stream that leaves the machine and the header the driver codes against
/// always agree.
#[derive(Clone, Debug)]
pub struct Av1SequenceHeader {
    /// The header the driver codes against.
    pub std: StdVideoAV1SequenceHeader,
    /// The operating point the driver codes against.
    pub operating_point: StdVideoEncodeAV1OperatingPointInfo,
    /// The sequence header as an open bitstream unit.
    pub obu: Vec<u8>,
}

/// Build the sequence header of an AV1 live stream.
///
/// The header carries the picture size, the picture rate and the colour
/// description, and is written both as the structure the driver reads and as
/// the open bitstream unit a player reads.
pub fn av1_sequence_header(
    width: u32,
    height: u32,
    fps: u32,
    ten_bit: bool,
) -> Av1SequenceHeader {
    let w = width.max(16);
    let h = height.max(16);
    let rate = fps.max(1);
    let w_bits = (32 - (w - 1).leading_zeros()).clamp(1, 16);
    let h_bits = (32 - (h - 1).leading_zeros()).clamp(1, 16);
    let level = av1_level_idx(w, h, rate);

    let mut std = StdVideoAV1SequenceHeader::default();
    std.seq_profile = STD_VIDEO_AV1_PROFILE_MAIN;
    std.flags.enable_order_hint = 1;
    std.flags.enable_cdef = 1;
    std.flags.timing_info_present_flag = 1;
    std.frame_width_bits_minus_1 = (w_bits - 1) as u8;
    std.frame_height_bits_minus_1 = (h_bits - 1) as u8;
    std.max_frame_width_minus_1 = (w - 1) as u16;
    std.max_frame_height_minus_1 = (h - 1) as u16;
    std.order_hint_bits_minus_1 = 6;
    std.seq_force_integer_mv = 0;
    std.seq_force_screen_content_tools = 0;
    std.p_color_config.flags.color_description_present_flag = 1;
    std.p_color_config.bit_depth = if ten_bit { 10 } else { 8 };
    std.p_color_config.subsampling_x = 1;
    std.p_color_config.subsampling_y = 1;
    std.p_color_config.color_primaries = STD_VIDEO_AV1_COLOR_PRIMARIES_BT_709;
    std.p_color_config.transfer_characteristics = STD_VIDEO_AV1_TRANSFER_CHARACTERISTICS_BT_709;
    std.p_color_config.matrix_coefficients = STD_VIDEO_AV1_MATRIX_COEFFICIENTS_BT_709;
    std.p_color_config.chroma_sample_position = STD_VIDEO_AV1_CHROMA_SAMPLE_POSITION_UNKNOWN;
    std.p_timing_info.flags.equal_picture_interval = 1;
    std.p_timing_info.num_units_in_display_tick = 1;
    std.p_timing_info.time_scale = rate;
    std.p_timing_info.num_ticks_per_picture_minus_1 = 0;

    let mut operating_point = StdVideoEncodeAV1OperatingPointInfo::default();
    operating_point.operating_point_idc = 0x0101;
    operating_point.seq_level_idx = level as u8;
    operating_point.seq_tier = 0;
    operating_point.decoder_buffer_delay = 0;
    operating_point.encoder_buffer_delay = 0;
    operating_point.initial_display_delay_minus_1 = 0;

    let obu = av1_sequence_header_obu(&std, &operating_point);
    Av1SequenceHeader {
        std,
        operating_point,
        obu,
    }
}

/// Write the sequence header of an AV1 live stream as an open bitstream unit.
fn av1_sequence_header_obu(
    std: &StdVideoAV1SequenceHeader,
    operating_point: &StdVideoEncodeAV1OperatingPointInfo,
) -> Vec<u8> {
    let mut w = RbspWriter::new();
    w.write_bits(std.seq_profile, 3);
    w.write_bit(false); // still_picture
    w.write_bit(false); // reduced_still_picture_header
    w.write_bit(true); // timing_info_present_flag
    // timing_info()
    w.write_bits(std.p_timing_info.num_units_in_display_tick, 32);
    w.write_bits(std.p_timing_info.time_scale, 32);
    w.write_bit(std.p_timing_info.flags.equal_picture_interval != 0);
    if std.p_timing_info.flags.equal_picture_interval != 0 {
        w.write_bits(std.p_timing_info.num_ticks_per_picture_minus_1, 32);
    }
    w.write_bit(false); // decoder_model_info_present_flag
    w.write_bit(false); // initial_display_delay_present_flag
    w.write_bits(0, 5); // operating_points_cnt_minus_1
    w.write_bits(u32::from(operating_point.operating_point_idc), 12);
    w.write_bits(u32::from(operating_point.seq_level_idx), 5);
    if operating_point.seq_level_idx > 7 {
        w.write_bit(operating_point.seq_tier != 0);
    }
    w.write_bits(u32::from(std.frame_width_bits_minus_1), 4);
    w.write_bits(u32::from(std.frame_height_bits_minus_1), 4);
    let w_bits = std.frame_width_bits_minus_1 as u8 + 1;
    let h_bits = std.frame_height_bits_minus_1 as u8 + 1;
    w.write_bits(u32::from(std.max_frame_width_minus_1), w_bits);
    w.write_bits(u32::from(std.max_frame_height_minus_1), h_bits);
    w.write_bit(false); // frame_id_numbers_present_flag
    w.write_bit(std.flags.use_128x128_superblock != 0);
    w.write_bit(std.flags.enable_filter_intra != 0);
    w.write_bit(std.flags.enable_intra_edge_filter != 0);
    w.write_bit(std.flags.enable_interintra_compound != 0);
    w.write_bit(std.flags.enable_masked_compound != 0);
    w.write_bit(std.flags.enable_warped_motion != 0);
    w.write_bit(std.flags.enable_dual_filter != 0);
    w.write_bit(std.flags.enable_order_hint != 0);
    if std.flags.enable_order_hint != 0 {
        w.write_bit(std.flags.enable_jnt_comp != 0);
        w.write_bit(std.flags.enable_ref_frame_mvs != 0);
    }
    w.write_bit(false); // seq_choose_screen_content_tools
    if std.seq_force_screen_content_tools > 0 {
        w.write_bit(false); // seq_choose_integer_mv
        if std.seq_force_integer_mv > 0 {
            w.write_bit(std.seq_force_integer_mv != 0);
        }
    }
    if std.flags.enable_order_hint != 0 {
        w.write_bits(u32::from(std.order_hint_bits_minus_1), 3);
    }
    w.write_bit(std.flags.enable_superres != 0);
    w.write_bit(std.flags.enable_cdef != 0);
    w.write_bit(std.flags.enable_restoration != 0);
    // color_config()
    w.write_bit(std.p_color_config.bit_depth > 8);
    if std.seq_profile == 2 {
        w.write_bit(std.p_color_config.flags.mono_chrome != 0);
    }
    w.write_bit(std.p_color_config.flags.color_description_present_flag != 0);
    if std.p_color_config.flags.color_description_present_flag != 0 {
        w.write_bits(std.p_color_config.color_primaries, 8);
        w.write_bits(std.p_color_config.transfer_characteristics, 8);
        w.write_bits(std.p_color_config.matrix_coefficients, 8);
    } else {
        w.write_bits(STD_VIDEO_AV1_COLOR_PRIMARIES_BT_709, 8);
        w.write_bits(STD_VIDEO_AV1_TRANSFER_CHARACTERISTICS_BT_709, 8);
        w.write_bits(STD_VIDEO_AV1_MATRIX_COEFFICIENTS_BT_709, 8);
    }
    if std.p_color_config.flags.mono_chrome == 0 {
        w.write_bit(std.p_color_config.flags.color_range != 0);
        w.write_bits(std.p_color_config.chroma_sample_position, 2);
        w.write_bit(std.p_color_config.flags.separate_uv_delta_q != 0);
    }
    w.write_bit(std.flags.film_grain_params_present != 0);

    let payload = finish_av1_obu_bits(w);
    let mut out = Vec::with_capacity(payload.len() + 4);
    out.push(0x0A); // OBU_SEQUENCE_HEADER with a size field
    write_obu_leb128(&mut out, payload.len());
    out.extend_from_slice(&payload);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[test]
    fn the_av1_video_standard_layouts_match_the_specification() {
        assert_eq!(size_of::<StdVideoAV1SequenceHeaderFlags>(), 80);
        assert_eq!(size_of::<StdVideoAV1ColorConfig>(), 40);
        assert_eq!(size_of::<StdVideoAV1TimingInfo>(), 20);
        assert_eq!(size_of::<StdVideoAV1SequenceHeader>(), 156);
        assert_eq!(size_of::<StdVideoEncodeAV1DecoderModelInfo>(), 8);
        assert_eq!(size_of::<StdVideoEncodeAV1OperatingPointInfo>(), 32);
        assert_eq!(size_of::<StdVideoEncodeAV1ExtensionHeader>(), 2);
        assert_eq!(size_of::<VkVideoEncodeAV1ProfileInfoKHR>(), 24);
        assert_eq!(size_of::<VkVideoEncodeAV1QIndexKHR>(), 12);
        assert_eq!(size_of::<VkVideoEncodeAV1FrameSizeKHR>(), 12);
        assert_eq!(align_of::<StdVideoEncodeAV1PictureInfo>(), 8);
    }

    #[test]
    fn the_av1_sequence_header_carries_the_picture_size_and_rate() {
        let header = av1_sequence_header(1920, 1080, 60, false);
        assert_eq!(header.std.max_frame_width_minus_1, 1919);
        assert_eq!(header.std.max_frame_height_minus_1, 1079);
        assert_eq!(header.std.p_timing_info.time_scale, 60);
        assert_eq!(header.std.p_color_config.bit_depth, 8);
        assert_eq!(header.std.flags.enable_order_hint, 1);
        assert_eq!(header.std.flags.timing_info_present_flag, 1);
        assert_eq!(header.operating_point.operating_point_idc, 0x0101);
        // The unit starts with the sequence header type and carries a length.
        assert_eq!(header.obu[0] >> 3, 1);
        assert_eq!(header.obu[0] & 0x02, 0x02);
        assert!(header.obu.len() > 8);
    }

    #[test]
    fn the_av1_sequence_header_writes_the_width_in_the_bits_it_declares() {
        let header = av1_sequence_header(3840, 2160, 30, true);
        assert_eq!(header.std.frame_width_bits_minus_1, 11);
        assert_eq!(header.std.max_frame_width_minus_1, 3839);
        assert_eq!(header.std.p_color_config.bit_depth, 10);
        // The declared width covers the picture width.
        assert!(header.std.max_frame_width_minus_1 < (1 << (header.std.frame_width_bits_minus_1 + 1)));
    }
}
