//! Hardware video decoding through the NVIDIA video codec interface.
//!
//! The NVIDIA video codec interface (NVDEC) is the media engine an NVIDIA
//! graphics card publishes for decoding compressed video. It is opened at run
//! time through the operating system's own dynamic loader, so a machine that
//! does not have it still runs: the backend reports exactly what is missing
//! and the caller falls back to the software decoder for the affected stream
//! only.
//!
//! Nothing is linked at build time and no external program is started. The
//! two runtime libraries the driver publishes are opened by name when a
//! decoder is asked for, their entry points are looked up by name, and the
//! structures the driver expects are written byte for byte against the
//! headers NVIDIA publishes for them.
//!
//! What the machine offers is measured, never assumed. The driver is asked
//! which of the three codecs its video engine decodes into the eight bit four
//! two zero picture the caller expects, and only the codecs it confirmed are
//! reported.
//!
//! The decoded picture is read back from the graphics device, de-interleaved
//! into the luma plane and the two chroma planes the caller expects, and
//! handed over with the row pitch of the mapped surface honoured.

use crate::hw_decode::{
    lookup_symbol, open_library, DecodeBackendInfo, DecodeBackendKind, DecodeCodec, DecodedFrame,
    HardwareDecoder, P,
};
use std::ffi::c_void;

/// The driver's own `unsigned long`.
///
/// The driver publishes its structures with C's `unsigned long`, which is
/// sixty four bits on the unix systems the driver ships a shared library
/// for and thirty two bits on Windows. A mirror that used one width on every
/// platform would hand the driver a structure it does not expect.
#[cfg(all(unix, target_pointer_width = "64"))]
type DriverLong = u64;
#[cfg(not(all(unix, target_pointer_width = "64")))]
type DriverLong = u32;

/// The name of the video decode library the NVIDIA driver publishes.
#[cfg(unix)]
const NVCUVID_LIBRARY: &str = "libnvcuvid.so.1";
/// The name of the video decode library the NVIDIA driver publishes.
#[cfg(windows)]
const NVCUVID_LIBRARY: &str = "nvcuvid64.dll";
/// The name of the driver library the NVIDIA driver publishes.
#[cfg(unix)]
const CUDA_LIBRARY: &str = "libcuda.so.1";
/// The name of the driver library the NVIDIA driver publishes.
#[cfg(windows)]
const CUDA_LIBRARY: &str = "nvcuda.dll";

/// The `cudaVideoCodec` value of the baseline codec.
const CODEC_H264: i32 = 4;
/// The `cudaVideoCodec` value of the high efficiency codec.
const CODEC_HEVC: i32 = 8;
/// The `cudaVideoCodec` value of the newest codec.
const CODEC_AV1: i32 = 11;
/// The `cudaVideoChromaFormat` value of four two zero.
const CHROMA_FORMAT_420: i32 = 1;
/// The `cudaVideoSurfaceFormat` value of the semi planar eight bit picture.
const SURFACE_FORMAT_NV12: i32 = 0;
/// The `cudaVideoDeinterlaceMode` value that keeps progressive content whole.
const DEINTERLACE_MODE_WEAVE: i32 = 0;
/// The `cudaVideoCreateFlags` value that uses the dedicated video engines.
const CREATE_PREFER_CUVID: DriverLong = 4;

/// The CUDA result that means the call succeeded.
const CUDA_SUCCESS: i32 = 0;

/// The number of internal decode surfaces the decoder is opened with.
///
/// The pool has to hold every picture that can still be referenced by a later
/// picture of the same stream.
const NUM_DECODE_SURFACES: DriverLong = 8;
/// The number of output surfaces the decoder is opened with.
///
/// The decoder is asked to hold this many finished pictures at the same time;
/// one is mapped and read back at a time here, so the rest is headroom.
const NUM_OUTPUT_SURFACES: DriverLong = 4;
/// The `CUvideopacketflags` value that says the packet carries one picture.
///
/// The parser is told that every packet holds exactly one access unit, so
/// the picture it reports belongs to the access unit the caller handed over.
const PACKET_END_OF_PICTURE: DriverLong = 0x08;

/// The `cudaVideoCodec` value of a codec.
fn driver_codec(codec: DecodeCodec) -> i32 {
    match codec {
        DecodeCodec::H264 => CODEC_H264,
        DecodeCodec::Hevc => CODEC_HEVC,
        DecodeCodec::Av1 => CODEC_AV1,
    }
}

/// A rectangle in picture space, as the driver's structures carry it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CuvidRect {
    /// The left edge of the rectangle.
    left: i16,
    /// The top edge of the rectangle.
    top: i16,
    /// The right edge of the rectangle.
    right: i16,
    /// The bottom edge of the rectangle.
    bottom: i16,
}

/// The capabilities the driver reports for one codec and picture format.
///
/// The layout is the driver's own `CUVIDDECODECAPS`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct CuvidDecodeCaps {
    /// The codec that was asked about.
    e_codec_type: i32,
    /// The chroma format that was asked about.
    e_chroma_format: i32,
    /// The bit depth above eight bits that was asked about.
    n_bit_depth_minus8: u32,
    /// Reserved by the driver.
    reserved1: [u32; 3],
    /// Whether the video engine can decode the asked about combination.
    b_is_supported: u8,
    /// How many video engines can decode the asked about combination.
    n_num_nvdecs: u8,
    /// The output formats the asked about combination can be written in.
    n_output_format_mask: u16,
    /// The widest picture the asked about combination can decode.
    n_max_width: u32,
    /// The tallest picture the asked about combination can decode.
    n_max_height: u32,
    /// The largest macroblock count the asked about combination can decode.
    n_max_mb_count: u32,
    /// The narrowest picture the asked about combination can decode.
    n_min_width: u16,
    /// The shortest picture the asked about combination can decode.
    n_min_height: u16,
    /// Whether a histogram can be produced.
    b_is_histogram_supported: u8,
    /// The width of the histogram counters.
    n_counter_bit_depth: u8,
    /// The number of histogram bins.
    n_max_histogram_bins: u16,
    /// Reserved by the driver.
    reserved3: [u32; 10],
}

impl CuvidDecodeCaps {
    /// A capabilities structure with the asked about combination filled in.
    fn asking(codec: DecodeCodec) -> Self {
        Self {
            e_codec_type: driver_codec(codec),
            e_chroma_format: CHROMA_FORMAT_420,
            n_bit_depth_minus8: 0,
            reserved1: [0; 3],
            b_is_supported: 0,
            n_num_nvdecs: 0,
            n_output_format_mask: 0,
            n_max_width: 0,
            n_max_height: 0,
            n_max_mb_count: 0,
            n_min_width: 0,
            n_min_height: 0,
            b_is_histogram_supported: 0,
            n_counter_bit_depth: 0,
            n_max_histogram_bins: 0,
            reserved3: [0; 10],
        }
    }
}

/// The description of the decoder the driver is asked to create.
///
/// The layout is the driver's own `CUVIDDECODECREATEINFO`. The width of the
/// fields the driver declares as `unsigned long` follows the platform, so
/// they are held in the driver's own integer type.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct CuvidDecodeCreateInfo {
    /// The coded picture width.
    ul_width: DriverLong,
    /// The coded picture height.
    ul_height: DriverLong,
    /// The number of internal decode surfaces.
    ul_num_decode_surfaces: DriverLong,
    /// The codec to decode.
    codec_type: i32,
    /// The chroma format of the decoded picture.
    chroma_format: i32,
    /// The decoder creation flags.
    ul_creation_flags: DriverLong,
    /// The bit depth above eight bits.
    bit_depth_minus8: DriverLong,
    /// Whether every picture is an intra picture.
    ul_intra_decode_only: DriverLong,
    /// The widest picture the decoder may be reconfigured for.
    ul_max_width: DriverLong,
    /// The tallest picture the decoder may be reconfigured for.
    ul_max_height: DriverLong,
    /// Reserved by the driver.
    reserved1: DriverLong,
    /// The part of the coded picture that is displayed.
    display_area: CuvidRect,
    /// The format of the decoded picture.
    output_format: i32,
    /// The deinterlacing mode of the decoded picture.
    deinterlace_mode: i32,
    /// The width of the decoded picture.
    ul_target_width: DriverLong,
    /// The height of the decoded picture.
    ul_target_height: DriverLong,
    /// The number of output surfaces that may be mapped at the same time.
    ul_num_output_surfaces: DriverLong,
    /// The context lock, when the decoder needs one.
    vid_lock: P,
    /// The rectangle of the decoded picture that carries the picture.
    target_rect: CuvidRect,
    /// Whether a histogram is produced.
    enable_histogram: DriverLong,
    /// Reserved by the driver.
    reserved2: [DriverLong; 4],
}

impl CuvidDecodeCreateInfo {
    /// A description with every field zeroed.
    fn zeroed() -> Self {
        // SAFETY: every field of this structure is a plain old data type or a
        // null pointer, so the all zero bit pattern is a valid value for
        // each of them.
        unsafe { std::mem::zeroed() }
    }
}

/// One entry of the H.264 decoded picture buffer.
///
/// The layout is the driver's own `CUVIDH264DPBENTRY`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CuvidH264DpbEntry {
    /// The decode surface the picture was written to.
    pic_idx: i32,
    /// The frame number of a short term picture, or the long term index of a
    /// long term picture.
    frame_idx: i32,
    /// Whether the picture is a long term reference.
    is_long_term: i32,
    /// Whether the picture is expected but missing.
    not_existing: i32,
    /// Which fields of the picture are used for reference.
    used_for_reference: i32,
    /// The picture order counts of the two fields.
    field_order_cnt: [i32; 2],
}

/// The H.264 picture parameters the driver decodes one picture with.
///
/// The layout is the driver's own `CUVIDH264PICPARAMS`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct CuvidH264PicParams {
    /// The frame number width above the four the standard requires.
    log2_max_frame_num_minus4: i32,
    /// The picture order count derivation the sequence uses.
    pic_order_cnt_type: i32,
    /// The picture order count width above the four the standard requires.
    log2_max_pic_order_cnt_lsb_minus4: i32,
    /// Whether the picture order count is always zero for the picture.
    delta_pic_order_always_zero_flag: i32,
    /// Whether the sequence codes whole frames only.
    frame_mbs_only_flag: i32,
    /// Whether eight by eight motion vectors are inferred.
    direct_8x8_inference_flag: i32,
    /// The number of reference frames the sequence allows.
    num_ref_frames: i32,
    /// Whether the residual is colour transformed.
    residual_colour_transform_flag: u8,
    /// The bit depth above eight bits of the luma plane.
    bit_depth_luma_minus8: u8,
    /// The bit depth above eight bits of the chroma planes.
    bit_depth_chroma_minus8: u8,
    /// Whether the quantiser bypass transform is used.
    qpprime_y_zero_transform_bypass_flag: u8,
    /// Whether the picture uses the context adaptive coding mode.
    entropy_coding_mode_flag: i32,
    /// Whether the picture order count is in the slice header.
    pic_order_present_flag: i32,
    /// The number of active references in the first list, less one.
    num_ref_idx_l0_active_minus1: i32,
    /// The number of active references in the second list, less one.
    num_ref_idx_l1_active_minus1: i32,
    /// Whether the prediction is weighted.
    weighted_pred_flag: i32,
    /// How the bi prediction is weighted.
    weighted_bipred_idc: i32,
    /// The initial quantiser, less twenty six.
    pic_init_qp_minus26: i32,
    /// Whether the deblocking filter is controlled per slice.
    deblocking_filter_control_present_flag: i32,
    /// Whether the redundant picture count is in the slice header.
    redundant_pic_cnt_present_flag: i32,
    /// Whether eight by eight transforms are used.
    transform_8x8_mode_flag: i32,
    /// Whether the picture codes macroblock pairs.
    mbaff_frame_flag: i32,
    /// Whether only intra blocks may predict from intra blocks.
    constrained_intra_pred_flag: i32,
    /// The chroma quantiser offset of the first chroma plane.
    chroma_qp_index_offset: i32,
    /// The chroma quantiser offset of the second chroma plane.
    second_chroma_qp_index_offset: i32,
    /// Whether the picture is a reference picture.
    ref_pic_flag: i32,
    /// The frame number of the picture.
    frame_num: i32,
    /// The picture order counts of the two fields.
    curr_field_order_cnt: [i32; 2],
    /// The pictures the decoder may reference.
    dpb: [CuvidH264DpbEntry; 16],
    /// The four by four weighting matrices.
    weight_scale4x4: [[u8; 16]; 6],
    /// The eight by eight weighting matrices.
    weight_scale8x8: [[u8; 64]; 2],
    /// Whether flexible macroblock ordering is enabled.
    fmo_aso_enable: u8,
    /// The number of slice groups, less one.
    num_slice_groups_minus1: u8,
    /// How the slice groups are mapped.
    slice_group_map_type: u8,
    /// The initial quantiser for the slices, less twenty six.
    pic_init_qs_minus26: i8,
    /// The slice group change rate, less one.
    slice_group_change_rate_minus1: u32,
    /// The slice group map, as the driver stores it.
    fmo: u64,
    /// Reserved by the driver.
    reserved: [u32; 12],
    /// The scalable extension state, which this decoder never uses.
    svc_mvc: CuvidH264SvcMvc,
}

/// The scalable and multiview extension state of an H.264 picture.
///
/// The driver stores the two extensions in one place; this decoder never
/// uses either, so the space is reserved.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug)]
struct CuvidH264SvcMvc([u8; 144]);

/// The HEVC picture parameters the driver decodes one picture with.
///
/// The layout is the driver's own `CUVIDHEVCPICPARAMS`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct CuvidHevcPicParams {
    /// The width of the picture in luma samples.
    pic_width_in_luma_samples: i32,
    /// The height of the picture in luma samples.
    pic_height_in_luma_samples: i32,
    /// The coding block size below the largest, less three.
    log2_min_luma_coding_block_size_minus3: u8,
    /// The coding block size range.
    log2_diff_max_min_luma_coding_block_size: u8,
    /// The transform block size below the largest, less two.
    log2_min_transform_block_size_minus2: u8,
    /// The transform block size range.
    log2_diff_max_min_transform_block_size: u8,
    /// Whether pulse code modulation is used.
    pcm_enabled_flag: u8,
    /// The pulse code modulation block size, less three.
    log2_min_pcm_luma_coding_block_size_minus3: u8,
    /// The pulse code modulation block size range.
    log2_diff_max_min_pcm_luma_coding_block_size: u8,
    /// The pulse code modulation luma bit depth, less one.
    pcm_sample_bit_depth_luma_minus1: u8,
    /// The pulse code modulation chroma bit depth, less one.
    pcm_sample_bit_depth_chroma_minus1: u8,
    /// Whether the pulse code modulation loop filter is disabled.
    pcm_loop_filter_disabled_flag: u8,
    /// Whether strong intra smoothing is used.
    strong_intra_smoothing_enabled_flag: u8,
    /// The transform hierarchy depth of an intra picture.
    max_transform_hierarchy_depth_intra: u8,
    /// The transform hierarchy depth of an inter picture.
    max_transform_hierarchy_depth_inter: u8,
    /// Whether asymmetric partitions are used.
    amp_enabled_flag: u8,
    /// Whether the picture has separate colour planes.
    separate_colour_plane_flag: u8,
    /// The picture order count width above the four the standard requires.
    log2_max_pic_order_cnt_lsb_minus4: u8,
    /// The number of short term reference picture sets in the sequence.
    num_short_term_ref_pic_sets: u8,
    /// Whether the sequence has long term reference pictures.
    long_term_ref_pics_present_flag: u8,
    /// The number of long term reference pictures in the sequence.
    num_long_term_ref_pics_sps: u8,
    /// Whether temporal motion vectors are predicted.
    sps_temporal_mvp_enabled_flag: u8,
    /// Whether the sample adaptive offset is used.
    sample_adaptive_offset_enabled_flag: u8,
    /// Whether scaling lists are present.
    scaling_list_enable_flag: u8,
    /// Whether the picture is an intra refresh point.
    irap_pic_flag: u8,
    /// Whether the picture is an instantaneous decoder refresh.
    idr_pic_flag: u8,
    /// The bit depth above eight bits of the luma plane.
    bit_depth_luma_minus8: u8,
    /// The bit depth above eight bits of the chroma planes.
    bit_depth_chroma_minus8: u8,
    /// The transform skip block size, less two.
    log2_max_transform_skip_block_size_minus2: u8,
    /// The luma sample adaptive offset scale.
    log2_sao_offset_scale_luma: u8,
    /// The chroma sample adaptive offset scale.
    log2_sao_offset_scale_chroma: u8,
    /// Whether the offsets are high precision.
    high_precision_offsets_enabled_flag: u8,
    /// Reserved by the driver.
    reserved1: [u8; 10],
    /// Whether a slice depends on the previous slice.
    dependent_slice_segments_enabled_flag: u8,
    /// Whether the slice header carries the extension.
    slice_segment_header_extension_present_flag: u8,
    /// Whether the sign data is hidden.
    sign_data_hiding_enabled_flag: u8,
    /// Whether the coding unit quantiser is coded.
    cu_qp_delta_enabled_flag: u8,
    /// The depth the coding unit quantiser is coded at.
    diff_cu_qp_delta_depth: u8,
    /// The initial quantiser, less twenty six.
    init_qp_minus26: i8,
    /// The chroma quantiser offset of the first chroma plane.
    pps_cb_qp_offset: i8,
    /// The chroma quantiser offset of the second chroma plane.
    pps_cr_qp_offset: i8,
    /// Whether only intra blocks may predict from intra blocks.
    constrained_intra_pred_flag: u8,
    /// Whether the prediction is weighted.
    weighted_pred_flag: u8,
    /// Whether the bi prediction is weighted.
    weighted_bipred_flag: u8,
    /// Whether the transform skip is used.
    transform_skip_enabled_flag: u8,
    /// Whether the quantiser bypass is used.
    transquant_bypass_enabled_flag: u8,
    /// Whether the entropy coding is synchronised across tiles.
    entropy_coding_sync_enabled_flag: u8,
    /// The merge level, less two.
    log2_parallel_merge_level_minus2: u8,
    /// The number of extra slice header bits.
    num_extra_slice_header_bits: u8,
    /// Whether the loop filter runs across tiles.
    loop_filter_across_tiles_enabled_flag: u8,
    /// Whether the loop filter runs across slices.
    loop_filter_across_slices_enabled_flag: u8,
    /// Whether the picture output flag is coded.
    output_flag_present_flag: u8,
    /// The number of active references in the first list, less one.
    num_ref_idx_l0_default_active_minus1: u8,
    /// The number of active references in the second list, less one.
    num_ref_idx_l1_default_active_minus1: u8,
    /// Whether the reference lists may be modified.
    lists_modification_present_flag: u8,
    /// Whether the arithmetic initialisation is coded.
    cabac_init_present_flag: u8,
    /// Whether the slice chroma quantiser offsets are coded.
    pps_slice_chroma_qp_offsets_present_flag: u8,
    /// Whether the deblocking filter is overridden per slice.
    deblocking_filter_override_enabled_flag: u8,
    /// Whether the deblocking filter is disabled.
    pps_deblocking_filter_disabled_flag: u8,
    /// The deblocking filter beta offset, divided by two.
    pps_beta_offset_div2: i8,
    /// The deblocking filter temporal offset, divided by two.
    pps_tc_offset_div2: i8,
    /// Whether the picture is in tiles.
    tiles_enabled_flag: u8,
    /// Whether the tiles are spaced uniformly.
    uniform_spacing_flag: u8,
    /// The number of tile columns, less one.
    num_tile_columns_minus1: u8,
    /// The number of tile rows, less one.
    num_tile_rows_minus1: u8,
    /// The width of each tile column, less one.
    column_width_minus1: [u16; 21],
    /// The height of each tile row, less one.
    row_height_minus1: [u16; 21],
    /// Whether the sequence carries the range extension.
    sps_range_extension_flag: u8,
    /// Whether the transform skip may rotate.
    transform_skip_rotation_enabled_flag: u8,
    /// Whether the transform skip context is coded.
    transform_skip_context_enabled_flag: u8,
    /// Whether the implicit residual precision is used.
    implicit_rdpcm_enabled_flag: u8,
    /// Whether the explicit residual precision is used.
    explicit_rdpcm_enabled_flag: u8,
    /// Whether the extended precision processing is used.
    extended_precision_processing_flag: u8,
    /// Whether the intra smoothing is disabled.
    intra_smoothing_disabled_flag: u8,
    /// Whether the rice adaptation is persistent.
    persistent_rice_adaptation_enabled_flag: u8,
    /// Whether the arithmetic bypass is aligned.
    cabac_bypass_alignment_enabled_flag: u8,
    /// Whether the picture carries the range extension.
    pps_range_extension_flag: u8,
    /// Whether the prediction crosses components.
    cross_component_prediction_enabled_flag: u8,
    /// Whether the chroma quantiser offset list is coded.
    chroma_qp_offset_list_enabled_flag: u8,
    /// The depth the chroma quantiser offset is coded at.
    diff_cu_chroma_qp_offset_depth: u8,
    /// The length of the chroma quantiser offset list, less one.
    chroma_qp_offset_list_len_minus1: u8,
    /// The chroma quantiser offsets of the first chroma plane.
    cb_qp_offset_list: [i8; 6],
    /// The chroma quantiser offsets of the second chroma plane.
    cr_qp_offset_list: [i8; 6],
    /// Reserved by the driver.
    reserved2: [u8; 2],
    /// Reserved by the driver.
    reserved3: [u32; 8],
    /// The number of bits the short term reference picture set occupies.
    num_bits_for_short_term_rps_in_slice: i32,
    /// The index of the reference picture set the slice header set refers to.
    num_delta_pocs_of_ref_rps_idx: i32,
    /// The number of pictures the reference picture set holds.
    num_poc_total_curr: i32,
    /// The number of short term references before the current picture.
    num_poc_st_curr_before: i32,
    /// The number of short term references after the current picture.
    num_poc_st_curr_after: i32,
    /// The number of long term references.
    num_poc_lt_curr: i32,
    /// The picture order count of the current picture.
    curr_pic_order_cnt_val: i32,
    /// The decode surface of each reference picture.
    ref_pic_idx: [i32; 16],
    /// The picture order count of each reference picture.
    pic_order_cnt_val: [i32; 16],
    /// Whether each reference picture is a long term reference.
    is_long_term: [u8; 16],
    /// The short term references before the current picture.
    ref_pic_set_st_curr_before: [u8; 8],
    /// The short term references after the current picture.
    ref_pic_set_st_curr_after: [u8; 8],
    /// The long term references.
    ref_pic_set_lt_curr: [u8; 8],
    /// The inter layer references of the first layer.
    ref_pic_set_inter_layer0: [u8; 8],
    /// The inter layer references of the second layer.
    ref_pic_set_inter_layer1: [u8; 8],
    /// Reserved by the driver.
    reserved4: [u32; 12],
    /// The four by four scaling lists.
    scaling_list4x4: [[u8; 16]; 6],
    /// The eight by eight scaling lists.
    scaling_list8x8: [[u8; 64]; 6],
    /// The sixteen by sixteen scaling lists.
    scaling_list16x16: [[u8; 64]; 6],
    /// The thirty two by thirty two scaling lists.
    scaling_list32x32: [[u8; 64]; 2],
    /// The sixteen by sixteen direct current coefficients.
    scaling_list_dc_coeff16x16: [u8; 6],
    /// The thirty two by thirty two direct current coefficients.
    scaling_list_dc_coeff32x32: [u8; 2],
}

/// One reference frame of an AV1 picture.
///
/// The layout is the driver's own `ref_frame` member.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CuvidAv1RefFrame {
    /// The width of the reference picture.
    width: u32,
    /// The height of the reference picture.
    height: u32,
    /// The decode surface the reference picture was written to.
    index: u8,
    /// Reserved by the driver.
    reserved24_bits: [u8; 3],
}

/// The global motion state of one reference frame of an AV1 picture.
///
/// The layout is the driver's own `global_motion` member.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CuvidAv1GlobalMotion {
    /// The validity flag, the type, and the reserved bits in one byte.
    flags: u8,
    /// Reserved by the driver.
    reserved24_bits: [u8; 3],
    /// The global motion parameters.
    wmmat: [i32; 6],
}

/// The AV1 picture parameters the driver decodes one picture with.
///
/// The layout is the driver's own `CUVIDAV1PICPARAMS`. The bit fields of the
/// driver's structure are held here as the storage units the compiler gives
/// them, so the bytes handed to the driver are the bytes the driver expects.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct CuvidAv1PicParams {
    /// The width of the picture.
    width: u32,
    /// The height of the picture.
    height: u32,
    /// The order hint of the picture.
    frame_offset: u32,
    /// The decode surface the picture is written to.
    decode_pic_idx: i32,
    /// The sequence level tools, as the driver packs them.
    sequence_tools: u32,
    /// The frame level tools, as the driver packs them.
    frame_tools: u32,
    /// The tiling information, as the driver packs it.
    tiling: u32,
    /// The width of each tile column.
    tile_widths: [u16; 64],
    /// The height of each tile row.
    tile_heights: [u16; 64],
    /// The contrast enhancement filter strengths, as the driver packs them.
    cdef: u8,
    /// The luma contrast enhancement filter strengths.
    cdef_y_strength: [u8; 8],
    /// The chroma contrast enhancement filter strengths.
    cdef_uv_strength: [u8; 8],
    /// The skip mode frames, as the driver packs them.
    skip_mode: u8,
    /// The base quantiser of the picture.
    base_qindex: u8,
    /// The luma direct current quantiser offset.
    qp_y_dc_delta_q: i8,
    /// The first chroma direct current quantiser offset.
    qp_u_dc_delta_q: i8,
    /// The second chroma direct current quantiser offset.
    qp_v_dc_delta_q: i8,
    /// The first chroma alternating current quantiser offset.
    qp_u_ac_delta_q: i8,
    /// The second chroma alternating current quantiser offset.
    qp_v_ac_delta_q: i8,
    /// The luma quantiser matrix level.
    qm_y: u8,
    /// The first chroma quantiser matrix level.
    qm_u: u8,
    /// The second chroma quantiser matrix level.
    qm_v: u8,
    /// The segmentation tools, as the driver packs them.
    segmentation: u8,
    /// The segmentation feature data.
    segmentation_feature_data: [[i16; 8]; 8],
    /// The segmentation feature masks.
    segmentation_feature_mask: [u8; 8],
    /// The loop filter levels of the two luma directions.
    loop_filter_level: [u8; 2],
    /// The loop filter level of the first chroma plane.
    loop_filter_level_u: u8,
    /// The loop filter level of the second chroma plane.
    loop_filter_level_v: u8,
    /// The loop filter sharpness.
    loop_filter_sharpness: u8,
    /// The loop filter reference deltas.
    loop_filter_ref_deltas: [i8; 8],
    /// The loop filter mode deltas.
    loop_filter_mode_deltas: [i8; 2],
    /// The loop filter tools, as the driver packs them.
    loop_filter_tools: u8,
    /// The loop restoration unit sizes.
    lr_unit_size: [u8; 3],
    /// The loop restoration types.
    lr_type: [u8; 3],
    /// The reference frame that carries the arithmetic coder state.
    primary_ref_frame: u8,
    /// The decode surfaces that may be used as references.
    ref_frame_map: [u8; 8],
    /// The temporal and spatial layer identifiers, as the driver packs them.
    layer_ids: u8,
    /// Reserved by the driver.
    reserved5_32bits: [u8; 4],
    /// The reference frames of the picture.
    ref_frame: [CuvidAv1RefFrame; 7],
    /// The global motion state of the reference frames.
    global_motion: [CuvidAv1GlobalMotion; 7],
    /// The film grain tools, as the driver packs them.
    grain: u16,
    /// The number of luma grain points.
    num_y_points: u8,
    /// The luma grain points.
    scaling_points_y: [[u8; 2]; 14],
    /// The number of first chroma grain points.
    num_cb_points: u8,
    /// The first chroma grain points.
    scaling_points_cb: [[u8; 2]; 10],
    /// The number of second chroma grain points.
    num_cr_points: u8,
    /// The second chroma grain points.
    scaling_points_cr: [[u8; 2]; 10],
    /// Reserved by the driver.
    reserved7_8bits: u8,
    /// The film grain seed.
    random_seed: u16,
    /// The luma grain coefficients.
    ar_coeffs_y: [i16; 24],
    /// The first chroma grain coefficients.
    ar_coeffs_cb: [i16; 25],
    /// The second chroma grain coefficients.
    ar_coeffs_cr: [i16; 25],
    /// The first chroma grain multiplier.
    cb_mult: u8,
    /// The first chroma grain luma multiplier.
    cb_luma_mult: u8,
    /// The first chroma grain offset.
    cb_offset: i16,
    /// The second chroma grain multiplier.
    cr_mult: u8,
    /// The second chroma grain luma multiplier.
    cr_luma_mult: u8,
    /// The second chroma grain offset.
    cr_offset: i16,
    /// Reserved by the driver.
    reserved: [i32; 7],
}

/// The codec specific picture parameters the driver decodes one picture with.
///
/// The layout is the driver's own `CUVIDPICPARAMS` codec specific union.
#[repr(C)]
#[derive(Clone, Copy)]
union CodecSpecific {
    /// The H.264 picture parameters.
    h264: CuvidH264PicParams,
    /// The HEVC picture parameters.
    hevc: CuvidHevcPicParams,
    /// The AV1 picture parameters.
    av1: CuvidAv1PicParams,
    /// The reserved space of the driver's union.
    reserved: [u32; 1024],
}

/// The parameters the driver decodes one picture with.
///
/// The layout is the driver's own `CUVIDPICPARAMS`.
#[repr(C)]
#[derive(Clone, Copy)]
struct CuvidPicParams {
    /// The coded picture width in macroblocks.
    pic_width_in_mbs: i32,
    /// The coded picture height in macroblocks.
    frame_height_in_mbs: i32,
    /// The decode surface the picture is written to.
    curr_pic_idx: i32,
    /// Whether the picture is a field picture.
    field_pic_flag: i32,
    /// Whether the picture is the bottom field of a pair.
    bottom_field_flag: i32,
    /// Whether the picture is the second field of a pair.
    second_field: i32,
    /// The number of bytes of bitstream data.
    n_bitstream_data_len: u32,
    /// The bitstream data of the picture.
    p_bitstream_data: *const u8,
    /// The number of slices of the picture.
    n_num_slices: u32,
    /// The offset of every slice in the bitstream data.
    p_slice_data_offsets: *const u32,
    /// Whether the picture is a reference picture.
    ref_pic_flag: i32,
    /// Whether the picture is coded entirely inside itself.
    intra_pic_flag: i32,
    /// Reserved by the driver.
    reserved: [u32; 30],
    /// The codec specific picture parameters.
    codec_specific: CodecSpecific,
}

/// The parameters the driver post processes and maps one picture with.
///
/// The layout is the driver's own `CUVIDPROCPARAMS`.
#[repr(C)]
#[derive(Clone, Copy)]
struct CuvidProcParams {
    /// Whether the picture is progressive.
    progressive_frame: i32,
    /// Whether the second field is produced.
    second_field: i32,
    /// Whether the top field comes first.
    top_field_first: i32,
    /// Whether the picture has only one field.
    unpaired_field: i32,
    /// Reserved by the driver.
    reserved_flags: u32,
    /// Reserved by the driver.
    reserved_zero: u32,
    /// The device pointer of a raw input picture.
    raw_input_dptr: u64,
    /// The row pitch of a raw input picture.
    raw_input_pitch: u32,
    /// The format of a raw input picture.
    raw_input_format: u32,
    /// The device pointer of a raw output picture.
    raw_output_dptr: u64,
    /// The row pitch of a raw output picture.
    raw_output_pitch: u32,
    /// Reserved by the driver.
    reserved1: u32,
    /// The stream the mapping runs on.
    output_stream: P,
    /// Reserved by the driver.
    reserved: [u32; 46],
    /// The device pointer of the histogram output.
    histogram_dptr: *mut u64,
    /// Reserved by the driver.
    reserved2: [*mut c_void; 1],
}

impl CuvidProcParams {
    /// Post processing parameters with every field zeroed.
    fn zeroed() -> Self {
        // SAFETY: every field of this structure is a plain old data type or a
        // null pointer, so the all zero bit pattern is a valid value for
        // each of them.
        unsafe { std::mem::zeroed() }
    }
}

/// The part of the coded picture that is displayed.
///
/// The layout is the driver's own `display_area` member.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CuvidDisplayArea {
    /// The left edge of the area.
    left: i32,
    /// The top edge of the area.
    top: i32,
    /// The right edge of the area.
    right: i32,
    /// The bottom edge of the area.
    bottom: i32,
}

/// The video signal description of the pictures of a stream.
///
/// The layout is the driver's own `video_signal_description` member. The
/// video format, the full range flag and the reserved bits share the first
/// byte, the way the driver packs them.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CuvidVideoSignalDescription {
    /// The video format, the full range flag and the reserved bits.
    flags: u8,
    /// The colour primaries of the pictures.
    color_primaries: u8,
    /// The transfer characteristics of the pictures.
    transfer_characteristics: u8,
    /// The matrix coefficients of the pictures.
    matrix_coefficients: u8,
}

/// The format of the stream the driver reports when it changes.
///
/// The layout is the driver's own `CUVIDEOFORMAT`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CuvidVideoFormat {
    /// The codec of the stream.
    codec: i32,
    /// The numerator of the frame rate of the stream.
    frame_rate_numerator: u32,
    /// The denominator of the frame rate of the stream.
    frame_rate_denominator: u32,
    /// Whether the sequence is progressive.
    progressive_sequence: u8,
    /// The bit depth above eight bits of the luma plane.
    bit_depth_luma_minus8: u8,
    /// The bit depth above eight bits of the chroma planes.
    bit_depth_chroma_minus8: u8,
    /// The smallest number of decode surfaces the sequence needs.
    min_num_decode_surfaces: u8,
    /// The coded width of the pictures.
    coded_width: u32,
    /// The coded height of the pictures.
    coded_height: u32,
    /// The part of the coded picture that is displayed.
    display_area: CuvidDisplayArea,
    /// The chroma format of the pictures.
    chroma_format: i32,
    /// The bit rate of the stream, in bits per second.
    bitrate: u32,
    /// The horizontal part of the display aspect ratio.
    display_aspect_ratio_x: i32,
    /// The vertical part of the display aspect ratio.
    display_aspect_ratio_y: i32,
    /// The video signal description of the pictures.
    video_signal_description: CuvidVideoSignalDescription,
    /// The number of bytes of sequence header data that follow.
    seqhdr_data_length: u32,
}

/// The operating points a scalable stream carries.
///
/// The layout is the driver's own `av1` member of the operating point union.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct CuvidOperatingPoints {
    /// The number of operating points the stream carries.
    operating_points_count: u8,
    /// Reserved by the driver.
    reserved24_bits: [u8; 3],
    /// The identifiers of the operating points.
    operating_points_idc: [u16; 32],
    /// The space the driver's own union reserves.
    reserved: [u8; 956],
}

/// The operating points of a scalable stream.
///
/// The layout is the driver's own `CUVIDOPERATINGPOINTINFO`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct CuvidOperatingPointInfo {
    /// The codec of the stream.
    codec: i32,
    /// The operating points the stream carries.
    operating_points: CuvidOperatingPoints,
}

/// One SEI message the driver reports.
///
/// The layout is the driver's own `CUSEIMESSAGE`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CuvidSeiMessage {
    /// The type of the message.
    sei_message_type: u8,
    /// Reserved by the driver.
    reserved: [u8; 3],
    /// The size of the message, in bytes.
    sei_message_size: u32,
}

/// The SEI messages of one picture.
///
/// The layout is the driver's own `CUVIDSEIMESSAGEINFO`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CuvidSeiMessageInfo {
    /// The data of the messages.
    p_sei_data: *mut c_void,
    /// The messages themselves.
    p_sei_message: *mut CuvidSeiMessage,
    /// The number of messages the picture carries.
    sei_message_count: u32,
    /// The index of the picture the messages belong to.
    pic_idx: u32,
}

/// The information the driver reports when a picture is ready to be shown.
///
/// The layout is the driver's own `CUVIDPARSERDISPINFO`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CuvidParserDispInfo {
    /// The index of the picture in display order.
    picture_index: i32,
    /// Whether the picture is progressive.
    progressive_frame: i32,
    /// Whether the top field of the picture comes first.
    top_field_first: i32,
    /// How many additional fields the picture carries.
    repeat_first_field: i32,
    /// The presentation time stamp of the picture.
    timestamp: i64,
}

/// One packet of compressed data the driver parses.
///
/// The layout is the driver's own `CUVIDSOURCEDATAPACKET`. The flags and the
/// size of the payload are the driver's `unsigned long`, so they follow the
/// platform.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct CuvidSourceDataPacket {
    /// The flags that describe the packet.
    flags: DriverLong,
    /// The number of bytes of compressed data the packet carries.
    payload_size: DriverLong,
    /// The compressed data.
    payload: *const u8,
    /// The presentation time stamp of the packet.
    timestamp: i64,
}

/// Declare an entry point of the NVIDIA runtime.
///
/// The driver's entry points use the platform's own calling convention: the C
/// convention on the systems the driver ships a shared library for, and the
/// system convention on Windows.
macro_rules! cuda_entry_points {
    ($($doc:literal => $name:ident($($argument:ty),*) -> $result:ty;)*) => {
        $(
            #[doc = $doc]
            #[cfg(unix)]
            type $name = unsafe extern "C" fn($($argument),*) -> $result;
            #[doc = $doc]
            #[cfg(windows)]
            type $name = unsafe extern "system" fn($($argument),*) -> $result;
        )*
    };
}

cuda_entry_points! {
    "Initialises the driver library." => FnCuInit(u32) -> i32;
    "Counts the graphics devices the driver publishes." => FnCuDeviceGetCount(*mut i32) -> i32;
    "Names one graphics device." => FnCuDeviceGetName(*mut c_char, i32, i32) -> i32;
    "Selects one graphics device." => FnCuDeviceGet(*mut i32, i32) -> i32;
    "Keeps the primary context of a graphics device alive." => FnCuDevicePrimaryCtxRetain(*mut P, i32) -> i32;
    "Releases the primary context of a graphics device." => FnCuDevicePrimaryCtxRelease(i32) -> i32;
    "Makes a context the current one of the calling thread." => FnCuCtxSetCurrent(P) -> i32;
    "Copies device memory into host memory." => FnCuMemcpyDtoH(*mut c_void, u64, usize) -> i32;
    "Frees device memory." => FnCuMemFree(u64) -> i32;
    "Reports what the video engine can decode." => FnCuvidGetDecoderCaps(*mut CuvidDecodeCaps) -> i32;
    "Creates a decoder." => FnCuvidCreateDecoder(*mut P, *mut CuvidDecodeCreateInfo) -> i32;
    "Destroys a decoder." => FnCuvidDestroyDecoder(P) -> i32;
    "Decodes one picture." => FnCuvidDecodePicture(P, *mut CuvidPicParams) -> i32;
    "Maps a decoded picture into device memory." => FnCuvidMapVideoFrame64(P, i32, *mut u64, *mut u32, *mut CuvidProcParams) -> i32;
    "Unmaps a decoded picture." => FnCuvidUnmapVideoFrame64(P, u64) -> i32;
    "Creates a parser that reads a compressed stream." => FnCuvidCreateVideoParser(*mut P, *mut CuvidParserParams) -> i32;
    "Parses one packet of a compressed stream." => FnCuvidParseVideoData(P, *mut CuvidSourceDataPacket) -> i32;
    "Destroys a parser." => FnCuvidDestroyVideoParser(P) -> i32;
}

cuda_entry_points! {
    "Called when the format of the stream changes." => FnCuvidSequenceCallback(*mut c_void, *mut CuvidVideoFormat) -> i32;
    "Called when a picture is ready to be decoded." => FnCuvidDecodeCallback(*mut c_void, *mut CuvidPicParams) -> i32;
    "Called when a picture is ready to be displayed." => FnCuvidDisplayCallback(*mut c_void, *mut CuvidParserDispInfo) -> i32;
    "Called for the operating point of a scalable stream." => FnCuvidOperatingPointCallback(*mut c_void, *mut CuvidOperatingPointInfo) -> i32;
    "Called when the SEI messages of a picture are parsed." => FnCuvidSeiCallback(*mut c_void, *mut CuvidSeiMessageInfo) -> i32;
}

/// The parameters the parser is created with.
///
/// The layout is the driver's own `CUVIDPARSERPARAMS`. The annex B flag and
/// the reserved bits beside it share one word, the way the driver packs them.
#[repr(C)]
#[derive(Clone, Copy)]
struct CuvidParserParams {
    /// The codec the parser parses.
    codec_type: i32,
    /// The number of decode surfaces the parser cycles through.
    ul_max_num_decode_surfaces: u32,
    /// The clock rate of the time stamps, in hertz.
    ul_clock_rate: u32,
    /// The share of a picture that may be damaged before the parser gives up
    /// on it.
    ul_error_threshold: u32,
    /// The number of pictures the parser may hold back to hand them over in
    /// display order.
    ul_max_display_delay: u32,
    /// Whether the stream carries annex B start codes, and the reserved bits
    /// beside it.
    b_annexb: u32,
    /// Reserved by the driver.
    u_reserved1: [u32; 4],
    /// The state the callbacks are called back with.
    p_user_data: P,
    /// Called when the format of the stream changes.
    pfn_sequence_callback: Option<FnCuvidSequenceCallback>,
    /// Called when a picture is ready to be decoded.
    pfn_decode_picture: Option<FnCuvidDecodeCallback>,
    /// Called when a picture is ready to be displayed.
    pfn_display_picture: Option<FnCuvidDisplayCallback>,
    /// Called for the operating point of a scalable stream.
    pfn_get_operating_point: Option<FnCuvidOperatingPointCallback>,
    /// Called when the SEI messages of a picture are parsed.
    pfn_get_sei_msg: Option<FnCuvidSeiCallback>,
    /// Reserved by the driver.
    pv_reserved2: [*mut c_void; 5],
    /// The sequence header of the system layer, which this decoder does not
    /// use.
    p_ext_video_info: *mut c_void,
}

impl CuvidParserParams {
    /// Parser parameters with every field zeroed.
    fn zeroed() -> Self {
        // SAFETY: every field of this structure is a plain old data type, a
        // null pointer or an empty function pointer, so the all zero bit
        // pattern is a valid value for each of them.
        unsafe { std::mem::zeroed() }
    }
}

use std::ffi::c_char;

/// The entry points of the NVIDIA runtime, looked up by name.
///
/// The libraries stay open for as long as the entry points are used, so the
/// handles are kept beside them.
struct NvdecRuntime {
    /// The handle of the video decode library.
    _cuvid: P,
    /// The handle of the driver library.
    _cuda: P,
    /// Initialises the driver library.
    cu_init: FnCuInit,
    /// Counts the graphics devices the driver publishes.
    cu_device_get_count: FnCuDeviceGetCount,
    /// Names one graphics device.
    cu_device_get_name: Option<FnCuDeviceGetName>,
    /// Selects one graphics device.
    cu_device_get: FnCuDeviceGet,
    /// Keeps the primary context of a graphics device alive.
    cu_device_primary_ctx_retain: FnCuDevicePrimaryCtxRetain,
    /// Releases the primary context of a graphics device.
    cu_device_primary_ctx_release: FnCuDevicePrimaryCtxRelease,
    /// Makes a context the current one of the calling thread.
    cu_ctx_set_current: FnCuCtxSetCurrent,
    /// Copies device memory into host memory.
    cu_memcpy_dtoh: FnCuMemcpyDtoH,
    /// Frees device memory.
    cu_mem_free: FnCuMemFree,
    /// Reports what the video engine can decode.
    cuvid_get_decoder_caps: FnCuvidGetDecoderCaps,
    /// Creates a decoder.
    cuvid_create_decoder: FnCuvidCreateDecoder,
    /// Destroys a decoder.
    cuvid_destroy_decoder: FnCuvidDestroyDecoder,
    /// Decodes one picture.
    cuvid_decode_picture: FnCuvidDecodePicture,
    /// Maps a decoded picture into device memory.
    cuvid_map_video_frame64: FnCuvidMapVideoFrame64,
    /// Unmaps a decoded picture.
    cuvid_unmap_video_frame64: FnCuvidUnmapVideoFrame64,
    /// Creates a parser that reads a compressed stream.
    cuvid_create_video_parser: FnCuvidCreateVideoParser,
    /// Parses one packet of a compressed stream.
    cuvid_parse_video_data: FnCuvidParseVideoData,
    /// Destroys a parser.
    cuvid_destroy_video_parser: FnCuvidDestroyVideoParser,
}

/// Look an entry point up, naming what was missing when it is not there.
fn entry_point(handle: P, library: &str, name: &str) -> Result<P, String> {
    lookup_symbol(handle, name).ok_or_else(|| {
        format!("the NVIDIA runtime library {library} does not publish the entry point {name}")
    })
}

impl NvdecRuntime {
    /// Open the NVIDIA runtime and look every entry point up by name.
    ///
    /// The reason a machine cannot be used is named exactly: the library that
    /// is not installed, or the entry point the installed driver does not
    /// publish.
    fn load() -> Result<Self, String> {
        let cuvid = open_library(NVCUVID_LIBRARY).ok_or_else(|| {
            format!("the NVIDIA video decode library {NVCUVID_LIBRARY} is not installed")
        })?;
        let cuda = open_library(CUDA_LIBRARY).ok_or_else(|| {
            format!("the NVIDIA driver library {CUDA_LIBRARY} is not installed")
        })?;

        let cu_init = entry_point(cuda, CUDA_LIBRARY, "cuInit")?;
        let cu_device_get_count = entry_point(cuda, CUDA_LIBRARY, "cuDeviceGetCount")?;
        let cu_device_get = entry_point(cuda, CUDA_LIBRARY, "cuDeviceGet")?;
        let cu_device_primary_ctx_retain =
            entry_point(cuda, CUDA_LIBRARY, "cuDevicePrimaryCtxRetain")?;
        let cu_device_primary_ctx_release =
            entry_point(cuda, CUDA_LIBRARY, "cuDevicePrimaryCtxRelease")?;
        let cu_ctx_set_current = entry_point(cuda, CUDA_LIBRARY, "cuCtxSetCurrent")?;
        let cu_memcpy_dtoh = entry_point(cuda, CUDA_LIBRARY, "cuMemcpyDtoH")?;
        let cu_mem_free = entry_point(cuda, CUDA_LIBRARY, "cuMemFree")?;
        let cu_device_get_name = lookup_symbol(cuda, "cuDeviceGetName")
            .map(|symbol| unsafe { std::mem::transmute::<P, FnCuDeviceGetName>(symbol) });

        let cuvid_get_decoder_caps = entry_point(cuvid, NVCUVID_LIBRARY, "cuvidGetDecoderCaps")?;
        let cuvid_create_decoder = entry_point(cuvid, NVCUVID_LIBRARY, "cuvidCreateDecoder")?;
        let cuvid_destroy_decoder = entry_point(cuvid, NVCUVID_LIBRARY, "cuvidDestroyDecoder")?;
        let cuvid_decode_picture = entry_point(cuvid, NVCUVID_LIBRARY, "cuvidDecodePicture")?;
        let cuvid_map_video_frame64 =
            entry_point(cuvid, NVCUVID_LIBRARY, "cuvidMapVideoFrame64")?;
        let cuvid_unmap_video_frame64 =
            entry_point(cuvid, NVCUVID_LIBRARY, "cuvidUnmapVideoFrame64")?;
        let cuvid_create_video_parser =
            entry_point(cuvid, NVCUVID_LIBRARY, "cuvidCreateVideoParser")?;
        let cuvid_parse_video_data =
            entry_point(cuvid, NVCUVID_LIBRARY, "cuvidParseVideoData")?;
        let cuvid_destroy_video_parser =
            entry_point(cuvid, NVCUVID_LIBRARY, "cuvidDestroyVideoParser")?;

        Ok(Self {
            _cuvid: cuvid,
            _cuda: cuda,
            cu_init: unsafe { std::mem::transmute::<P, FnCuInit>(cu_init) },
            cu_device_get_count: unsafe {
                std::mem::transmute::<P, FnCuDeviceGetCount>(cu_device_get_count)
            },
            cu_device_get_name,
            cu_device_get: unsafe { std::mem::transmute::<P, FnCuDeviceGet>(cu_device_get) },
            cu_device_primary_ctx_retain: unsafe {
                std::mem::transmute::<P, FnCuDevicePrimaryCtxRetain>(cu_device_primary_ctx_retain)
            },
            cu_device_primary_ctx_release: unsafe {
                std::mem::transmute::<P, FnCuDevicePrimaryCtxRelease>(cu_device_primary_ctx_release)
            },
            cu_ctx_set_current: unsafe {
                std::mem::transmute::<P, FnCuCtxSetCurrent>(cu_ctx_set_current)
            },
            cu_memcpy_dtoh: unsafe {
                std::mem::transmute::<P, FnCuMemcpyDtoH>(cu_memcpy_dtoh)
            },
            cu_mem_free: unsafe { std::mem::transmute::<P, FnCuMemFree>(cu_mem_free) },
            cuvid_get_decoder_caps: unsafe {
                std::mem::transmute::<P, FnCuvidGetDecoderCaps>(cuvid_get_decoder_caps)
            },
            cuvid_create_decoder: unsafe {
                std::mem::transmute::<P, FnCuvidCreateDecoder>(cuvid_create_decoder)
            },
            cuvid_destroy_decoder: unsafe {
                std::mem::transmute::<P, FnCuvidDestroyDecoder>(cuvid_destroy_decoder)
            },
            cuvid_decode_picture: unsafe {
                std::mem::transmute::<P, FnCuvidDecodePicture>(cuvid_decode_picture)
            },
            cuvid_map_video_frame64: unsafe {
                std::mem::transmute::<P, FnCuvidMapVideoFrame64>(cuvid_map_video_frame64)
            },
            cuvid_unmap_video_frame64: unsafe {
                std::mem::transmute::<P, FnCuvidUnmapVideoFrame64>(cuvid_unmap_video_frame64)
            },
            cuvid_create_video_parser: unsafe {
                std::mem::transmute::<P, FnCuvidCreateVideoParser>(cuvid_create_video_parser)
            },
            cuvid_parse_video_data: unsafe {
                std::mem::transmute::<P, FnCuvidParseVideoData>(cuvid_parse_video_data)
            },
            cuvid_destroy_video_parser: unsafe {
                std::mem::transmute::<P, FnCuvidDestroyVideoParser>(cuvid_destroy_video_parser)
            },
        })
    }

    /// Initialise the driver and make the primary context of the first
    /// graphics device the current one.
    ///
    /// The context is kept alive by the primary context of the device, which
    /// the caller releases when it is done with the device.
    fn open_device(&self) -> Result<(i32, P), String> {
        // SAFETY: the driver library is open and the entry point was looked up
        // by name in it.
        let status = unsafe { (self.cu_init)(0) };
        if status != CUDA_SUCCESS {
            return Err(format!(
                "the NVIDIA driver refused to initialise ({})",
                cuda_error_text(status)
            ));
        }

        let mut count = 0i32;
        // SAFETY: the driver library is open and the entry point was looked up
        // by name in it; the pointer refers to a local integer.
        let status = unsafe { (self.cu_device_get_count)(&mut count) };
        if status != CUDA_SUCCESS {
            return Err(format!(
                "the NVIDIA driver could not count its graphics devices ({})",
                cuda_error_text(status)
            ));
        }
        if count <= 0 {
            return Err("the machine has no NVIDIA graphics device".to_string());
        }

        let mut device = 0i32;
        // SAFETY: the driver library is open and the entry point was looked up
        // by name in it; the pointer refers to a local integer.
        let status = unsafe { (self.cu_device_get)(&mut device, 0) };
        if status != CUDA_SUCCESS {
            return Err(format!(
                "the NVIDIA driver could not open its first graphics device ({})",
                cuda_error_text(status)
            ));
        }

        let mut context = std::ptr::null_mut();
        // SAFETY: the driver library is open and the entry point was looked up
        // by name in it; the pointer refers to a local handle.
        let status = unsafe { (self.cu_device_primary_ctx_retain)(&mut context, device) };
        if status != CUDA_SUCCESS {
            return Err(format!(
                "the NVIDIA driver could not open the primary context of its first graphics device ({})",
                cuda_error_text(status)
            ));
        }
        // SAFETY: the context was just created by the driver and is kept alive
        // by the primary context of the device.
        let status = unsafe { (self.cu_ctx_set_current)(context) };
        if status != CUDA_SUCCESS {
            // SAFETY: the context was created by the driver above.
            unsafe { (self.cu_device_primary_ctx_release)(device) };
            return Err(format!(
                "the NVIDIA driver could not make its primary context current ({})",
                cuda_error_text(status)
            ));
        }
        Ok((device, context))
    }

    /// Ask the video engine what it can decode.
    ///
    /// The answer is what the driver measured, never what the caller hoped
    /// for.
    fn decoder_caps(&self, codec: DecodeCodec) -> Result<CuvidDecodeCaps, String> {
        let mut caps = CuvidDecodeCaps::asking(codec);
        // SAFETY: the video decode library is open, the entry point was looked
        // up by name in it, and the pointer refers to a local structure filled
        // in with the combination being asked about.
        let status = unsafe { (self.cuvid_get_decoder_caps)(&mut caps) };
        if status != CUDA_SUCCESS {
            return Err(format!(
                "the NVIDIA video engine could not report what it decodes for {} ({})",
                codec.name(),
                cuda_error_text(status)
            ));
        }
        Ok(caps)
    }

    /// Ask the driver for a decoder.
    ///
    /// The decoder is opened for the picture size the caller asks for. The
    /// driver scales the pictures of the stream to that size, so the picture
    /// the caller receives is the size it asked for.
    fn create_decoder(&self, codec: DecodeCodec, width: u32, height: u32) -> Result<P, String> {
        let mut create = CuvidDecodeCreateInfo::zeroed();
        create.ul_width = width as DriverLong;
        create.ul_height = height as DriverLong;
        create.ul_num_decode_surfaces = NUM_DECODE_SURFACES;
        create.codec_type = driver_codec(codec);
        create.chroma_format = CHROMA_FORMAT_420;
        create.ul_creation_flags = CREATE_PREFER_CUVID;
        create.bit_depth_minus8 = 0;
        create.ul_intra_decode_only = 0;
        create.ul_max_width = width as DriverLong;
        create.ul_max_height = height as DriverLong;
        create.reserved1 = 0;
        create.display_area = CuvidRect {
            left: 0,
            top: 0,
            right: picture_edge(width),
            bottom: picture_edge(height),
        };
        create.output_format = SURFACE_FORMAT_NV12;
        create.deinterlace_mode = DEINTERLACE_MODE_WEAVE;
        create.ul_target_width = width as DriverLong;
        create.ul_target_height = height as DriverLong;
        create.ul_num_output_surfaces = NUM_OUTPUT_SURFACES;
        create.vid_lock = std::ptr::null_mut();
        create.target_rect = CuvidRect {
            left: 0,
            top: 0,
            right: picture_edge(width),
            bottom: picture_edge(height),
        };
        create.enable_histogram = 0;

        let mut decoder = std::ptr::null_mut();
        // SAFETY: the video decode library is open, the entry point was looked
        // up by name in it, and the pointer refers to a local handle that is
        // filled in with the description of the decoder being asked for.
        let status = unsafe { (self.cuvid_create_decoder)(&mut decoder, &mut create) };
        if status != CUDA_SUCCESS {
            return Err(format!(
                "the NVIDIA video engine could not create a {} decoder ({})",
                codec.name(),
                cuda_error_text(status)
            ));
        }
        Ok(decoder)
    }

    /// Ask the driver for a parser that reads the compressed stream.
    ///
    /// The parser is the driver's own reader of the bitstream. It reports the
    /// parameters of every picture it finds, so the compressed stream is
    /// never parsed here.
    fn create_parser(&self, codec: DecodeCodec, user_data: P) -> Result<P, String> {
        let mut params = CuvidParserParams::zeroed();
        params.codec_type = driver_codec(codec);
        params.ul_max_num_decode_surfaces = NUM_DECODE_SURFACES as u32;
        params.ul_clock_rate = 0;
        params.ul_error_threshold = 0;
        params.ul_max_display_delay = 0;
        // The caller hands over the stream the codec uses: an annex B stream
        // for H.264 and HEVC, an open bitstream unit stream for AV1.
        params.b_annexb = 0;
        params.p_user_data = user_data;
        params.pfn_sequence_callback = Some(on_sequence);
        params.pfn_decode_picture = Some(on_picture);
        params.pfn_display_picture = Some(on_display);
        params.pfn_get_operating_point = Some(on_operating_point);
        params.pfn_get_sei_msg = Some(on_sei);
        params.p_ext_video_info = std::ptr::null_mut();

        let mut parser = std::ptr::null_mut();
        // SAFETY: the video decode library is open, the entry point was looked
        // up by name in it, and the pointer refers to a local handle that is
        // filled in with the description of the parser being asked for.
        let status = unsafe { (self.cuvid_create_video_parser)(&mut parser, &mut params) };
        if status != CUDA_SUCCESS {
            return Err(format!(
                "the NVIDIA video engine could not create a parser for {} ({})",
                codec.name(),
                cuda_error_text(status)
            ));
        }
        Ok(parser)
    }
}

/// The edge of a picture, in the driver's own short integer.
fn picture_edge(value: u32) -> i16 {
    if value > i16::MAX as u32 {
        i16::MAX
    } else {
        value as i16
    }
}

/// The text of a CUDA error the driver reported.
fn cuda_error_text(status: i32) -> String {
    let reason = match status {
        1 => "an invalid value was passed",
        2 => "the memory allocation failed",
        3 => "the driver was not initialised",
        8 => "the graphics device is busy",
        35 => "the installed driver is older than the library",
        100 => "there is no NVIDIA graphics device",
        101 => "the graphics device is not valid",
        200 => "the driver was not initialised",
        201 => "the driver was shut down",
        209 => "the graphics device has no kernel image for the driver version",
        222 => "the operation is not supported on this device",
        802 => "the operating system is not ready for the driver",
        803 => "the installed driver does not match the operating system",
        999 => "the driver reported an unknown error",
        _ => "the driver reported an error",
    };
    format!("CUDA error {status}: {reason}")
}

/// The decode interface this machine offers, measured.
///
/// The interface is asked for every time. A machine that has it reports the
/// codecs its video engine confirmed it decodes into the eight bit four two
/// zero picture the caller expects; a machine that does not reports exactly
/// what is missing.
pub fn nvdec_backend_info() -> DecodeBackendInfo {
    match measure_backend() {
        Ok(info) => info,
        Err(reason) => DecodeBackendInfo {
            kind: DecodeBackendKind::NvidiaNvdec,
            available: false,
            engine: "nvidia-nvdec".to_string(),
            codecs: Vec::new(),
            detail: reason,
        },
    }
}

/// Ask the machine what the NVIDIA video decode interface offers.
fn measure_backend() -> Result<DecodeBackendInfo, String> {
    let runtime = NvdecRuntime::load()?;
    let (device, _context) = runtime.open_device()?;

    let mut codecs = Vec::new();
    let mut refused = Vec::new();
    let mut video_engines = 0u8;
    for codec in [DecodeCodec::H264, DecodeCodec::Hevc, DecodeCodec::Av1] {
        let caps = runtime.decoder_caps(codec)?;
        if caps.b_is_supported != 0 {
            codecs.push(codec);
            video_engines = video_engines.max(caps.n_num_nvdecs);
        } else {
            refused.push(codec.name());
        }
    }
    if codecs.is_empty() {
        return Err(
            "the NVIDIA video engine decodes none of h264, hevc and av1 into an eight bit four two zero picture"
                .to_string(),
        );
    }

    let engine = match runtime.device_name(device) {
        Some(name) => format!("nvidia-nvdec {name}"),
        None => format!("nvidia-nvdec device {device}"),
    };
    let engine = if video_engines > 0 {
        format!("{engine}, {video_engines} video engine(s)")
    } else {
        engine
    };

    let names = codecs
        .iter()
        .map(|codec| codec.name())
        .collect::<Vec<_>>()
        .join(", ");
    let mut detail =
        format!("the NVIDIA video engine confirmed {names} in an eight bit four two zero picture");
    if !refused.is_empty() {
        detail = format!("{detail}, and does not decode {}", refused.join(", "));
    }
    Ok(DecodeBackendInfo {
        kind: DecodeBackendKind::NvidiaNvdec,
        available: true,
        engine,
        codecs,
        detail,
    })
}

impl NvdecRuntime {
    /// The name the driver gives a graphics device.
    fn device_name(&self, device: i32) -> Option<String> {
        let get_name = self.cu_device_get_name?;
        let mut name = [0i8; 256];
        // SAFETY: the driver library is open, the entry point was looked up by
        // name in it, and the buffer is a local array of the size the driver
        // is told about.
        let status = unsafe { (get_name)(name.as_mut_ptr(), name.len() as i32, device) };
        if status != CUDA_SUCCESS {
            return None;
        }
        let bytes: Vec<u8> = name
            .iter()
            .take_while(|byte| **byte != 0)
            .map(|byte| *byte as u8)
            .collect();
        if bytes.is_empty() {
            None
        } else {
            String::from_utf8(bytes).ok()
        }
    }
}

/// The state the driver's parser calls back into.
///
/// The parser calls back while it parses, so the state the callbacks need
/// lives behind an address that does not move. The bridge also owns the
/// picture the last access unit produced, so the decoder hands that picture
/// over without copying it again.
struct ParserBridge {
    /// The decoder the pictures are decoded into.
    decoder: P,
    /// The entry point that decodes one picture.
    decode_picture: FnCuvidDecodePicture,
    /// The entry point that maps a decoded picture.
    map_video_frame: FnCuvidMapVideoFrame64,
    /// The entry point that unmaps a decoded picture.
    unmap_video_frame: FnCuvidUnmapVideoFrame64,
    /// The entry point that copies device memory into host memory.
    memcpy_dtoh: FnCuMemcpyDtoH,
    /// The width of the pictures.
    width: u32,
    /// The height of the pictures.
    height: u32,
    /// The picture the last access unit produced.
    frame: Option<DecodedFrame>,
    /// The reason the last access unit could not be decoded.
    failure: Option<String>,
    /// The number of pictures the last access unit produced.
    pictures: usize,
    /// The number of pictures the driver reported ready for display.
    displayed: usize,
    /// The format the driver reported for the stream.
    format: Option<CuvidVideoFormat>,
}

impl ParserBridge {
    /// A bridge for one decoder.
    fn new(runtime: &NvdecRuntime, decoder: P, width: u32, height: u32) -> Self {
        Self {
            decoder,
            decode_picture: runtime.cuvid_decode_picture,
            map_video_frame: runtime.cuvid_map_video_frame64,
            unmap_video_frame: runtime.cuvid_unmap_video_frame64,
            memcpy_dtoh: runtime.cu_memcpy_dtoh,
            width,
            height,
            frame: None,
            failure: None,
            pictures: 0,
            displayed: 0,
            format: None,
        }
    }

    /// Forget what the last access unit produced.
    fn begin(&mut self) {
        self.frame = None;
        self.failure = None;
        self.pictures = 0;
        self.displayed = 0;
    }

    /// Read one decoded picture back out of the graphics device.
    fn read_back(&mut self, picture: i32, progressive: bool) -> Result<DecodedFrame, String> {
        let mut device = 0u64;
        let mut pitch = 0u32;
        let mut params = CuvidProcParams::zeroed();
        params.progressive_frame = i32::from(progressive);
        // SAFETY: the decoder is alive, the picture is the one the driver
        // decoded into it, and the pointers refer to local variables the
        // driver fills in.
        let status = unsafe {
            (self.map_video_frame)(self.decoder, picture, &mut device, &mut pitch, &mut params)
        };
        if status != CUDA_SUCCESS {
            return Err(format!(
                "the decoded picture could not be mapped ({})",
                cuda_error_text(status)
            ));
        }
        let picture = read_picture(device, pitch, self.width, self.height, self.memcpy_dtoh);
        // SAFETY: the picture was mapped above and is not used afterwards.
        unsafe { (self.unmap_video_frame)(self.decoder, device) };
        picture
    }
}

/// Define the callbacks the driver's parser calls back into.
///
/// The driver calls them with its own calling convention: the C convention
/// on the systems the driver ships a shared library for, and the system
/// convention on Windows.
macro_rules! driver_callbacks {
    ($($(#[$attribute:meta])* fn $name:ident($($argument:ident: $argument_type:ty),*) -> $result:ty $body:block)*) => {
        $(
            $(#[$attribute])*
            #[cfg(unix)]
            unsafe extern "C" fn $name($($argument: $argument_type),*) -> $result $body

            $(#[$attribute])*
            #[cfg(windows)]
            unsafe extern "system" fn $name($($argument: $argument_type),*) -> $result $body
        )*
    };
}

driver_callbacks! {
    /// The driver reports the format of the stream before it decodes a
    /// picture of it.
    ///
    /// The format is what the driver measured in the stream, so it is kept
    /// for the decoder to check the stream against what it was opened for.
    fn on_sequence(user_data: *mut c_void, format: *mut CuvidVideoFormat) -> i32 {
        let bridge = unsafe { &mut *(user_data as *mut ParserBridge) };
        if !format.is_null() {
            // SAFETY: the driver filled in the format of the stream.
            bridge.format = Some(unsafe { *format });
        }
        1
    }

    /// The driver hands over the picture that is ready to be decoded.
    ///
    /// The picture is decoded and read back here, because the driver says
    /// which output surface the picture lands in together with the
    /// parameters of the picture, and the picture has to be read back before
    /// the driver is asked for another one.
    fn on_picture(user_data: *mut c_void, pic_params: *mut CuvidPicParams) -> i32 {
        let bridge = unsafe { &mut *(user_data as *mut ParserBridge) };
        bridge.pictures += 1;
        if pic_params.is_null() {
            bridge.failure =
                Some("the NVIDIA video engine offered a picture without parameters".to_string());
            return 0;
        }
        // SAFETY: the driver filled in the parameters of the picture.
        let picture = unsafe { (*pic_params).curr_pic_idx };
        let progressive = unsafe { (*pic_params).field_pic_flag == 0 };
        // SAFETY: the decoder is alive and the picture is the one the driver
        // just parsed.
        let status = unsafe { (bridge.decode_picture)(bridge.decoder, pic_params) };
        if status != CUDA_SUCCESS {
            bridge.failure = Some(format!(
                "the NVIDIA video engine could not decode the picture ({})",
                cuda_error_text(status)
            ));
            return 0;
        }
        match bridge.read_back(picture, progressive) {
            Ok(frame) => bridge.frame = Some(frame),
            Err(reason) => {
                bridge.failure = Some(reason);
                return 0;
            }
        }
        1
    }

    /// The driver reports that a picture is ready to be shown.
    ///
    /// The picture itself was read back when it was decoded, because that is
    /// the moment the driver says which surface it landed in. What the
    /// display callback adds is the driver's own account of the picture
    /// being ready, which is counted so a failed parse can say how far the
    /// driver got.
    fn on_display(user_data: *mut c_void, info: *mut CuvidParserDispInfo) -> i32 {
        let bridge = unsafe { &mut *(user_data as *mut ParserBridge) };
        if !info.is_null() {
            bridge.displayed += 1;
        }
        1
    }

    /// The driver asks which operating point of a scalable stream to decode.
    ///
    /// Reporting that no operating point could be chosen makes the driver
    /// decode the first one, which is what a stream that is not scalable
    /// needs.
    fn on_operating_point(_user_data: *mut c_void, _info: *mut CuvidOperatingPointInfo) -> i32 {
        -1
    }

    /// The driver reports the SEI messages of a picture.
    ///
    /// The pictures this decoder produces carry no SEI information, so the
    /// messages are accepted and not kept.
    fn on_sei(_user_data: *mut c_void, _info: *mut CuvidSeiMessageInfo) -> i32 {
        1
    }
}

/// Read the luma and the interleaved chroma out of a mapped picture.
///
/// The picture is a semi planar eight bit picture: the luma rows come first
/// and the interleaved chroma rows follow them, every row `pitch` bytes
/// apart. A chroma row holds the two chroma samples of a pixel one after
/// the other, so the two chroma planes are taken apart row by row.
fn read_picture(
    device: u64,
    pitch: u32,
    width: u32,
    height: u32,
    memcpy_dtoh: FnCuMemcpyDtoH,
) -> Result<DecodedFrame, String> {
    let pitch = pitch as usize;
    if pitch < width as usize {
        return Err("the mapped picture's row pitch is shorter than the picture".to_string());
    }
    let chroma_width = width as usize / 2;
    let chroma_height = height as usize / 2;
    let mut raw = vec![0u8; pitch * height as usize * 3 / 2];
    // SAFETY: the picture is mapped for reading, the buffer holds the whole
    // picture, and the copy is told how many bytes it may move.
    let status = unsafe { memcpy_dtoh(raw.as_mut_ptr().cast::<c_void>(), device, raw.len()) };
    if status != CUDA_SUCCESS {
        return Err(format!(
            "the decoded picture could not be read back ({})",
            cuda_error_text(status)
        ));
    }

    let mut y = vec![0u8; width as usize * height as usize];
    let mut u = vec![0u8; chroma_width * chroma_height];
    let mut v = vec![0u8; chroma_width * chroma_height];
    for row in 0..height as usize {
        let start = row * pitch;
        y[row * width as usize..(row + 1) * width as usize]
            .copy_from_slice(&raw[start..start + width as usize]);
    }
    for row in 0..chroma_height {
        let start = height as usize * pitch + row * pitch;
        for column in 0..chroma_width {
            u[row * chroma_width + column] = raw[start + column * 2];
            v[row * chroma_width + column] = raw[start + column * 2 + 1];
        }
    }
    Ok(DecodedFrame {
        width,
        height,
        y,
        u,
        v,
    })
}

/// A decoder that decodes one codec through the NVIDIA video engine.
///
/// The decoder owns the parser that reads the compressed stream, the decoder
/// the driver created for it and the primary context of the graphics device
/// it decodes on. Handing the decoder back releases all three.
pub struct NvdecDecoder {
    /// The runtime the driver is reached through.
    runtime: NvdecRuntime,
    /// The graphics device the decoder decodes on.
    device: i32,
    /// The primary context of that device.
    context: P,
    /// The decoder the driver created.
    decoder: P,
    /// The parser the driver created.
    parser: P,
    /// The state the parser calls back into.
    bridge: Box<ParserBridge>,
    /// The codec the decoder decodes.
    codec: DecodeCodec,
    /// The width of the pictures.
    width: u32,
    /// The height of the pictures.
    height: u32,
}

// SAFETY: the decoder owns the driver's parser, the driver's decoder and the
// primary context of the graphics device. The context is made current on the
// thread that decodes, so the decoder may be handed to another thread.
unsafe impl Send for NvdecDecoder {}

impl NvdecDecoder {
    /// Open a decoder for one codec.
    ///
    /// The video engine is asked what it can decode before anything is
    /// created, so a machine that cannot decode the codec is told why
    /// instead of failing later.
    pub fn open(codec: DecodeCodec, width: u32, height: u32) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err("the picture size a decoder is opened for must not be empty".to_string());
        }
        if width % 2 != 0 || height % 2 != 0 {
            return Err(
                "the picture size a decoder is opened for must be even in both directions".to_string(),
            );
        }

        let runtime = NvdecRuntime::load()?;
        let (device, context) = runtime.open_device()?;

        let caps = runtime.decoder_caps(codec)?;
        if caps.b_is_supported == 0 {
            return Err(format!(
                "the NVIDIA video engine does not decode {} into an eight bit four two zero picture",
                codec.name()
            ));
        }
        if width < u32::from(caps.n_min_width)
            || width > caps.n_max_width
            || height < u32::from(caps.n_min_height)
            || height > caps.n_max_height
        {
            return Err(format!(
                "the NVIDIA video engine decodes {} between {}x{} and {}x{}, not {}x{}",
                codec.name(),
                caps.n_min_width,
                caps.n_min_height,
                caps.n_max_width,
                caps.n_max_height,
                width,
                height
            ));
        }
        let macroblocks = u64::from(width) * u64::from(height) / 256;
        if macroblocks > u64::from(caps.n_max_mb_count) {
            return Err(format!(
                "the NVIDIA video engine decodes at most {} macroblocks of {}, not {}",
                caps.n_max_mb_count,
                codec.name(),
                macroblocks
            ));
        }

        let decoder = runtime.create_decoder(codec, width, height)?;
        let bridge = Box::new(ParserBridge::new(&runtime, decoder, width, height));
        let parser = match runtime.create_parser(codec, &mut *bridge as *mut ParserBridge as P) {
            Ok(parser) => parser,
            Err(reason) => {
                // SAFETY: the decoder was created by the driver above.
                unsafe { (runtime.cuvid_destroy_decoder)(decoder) };
                return Err(reason);
            }
        };

        Ok(Self {
            runtime,
            device,
            context,
            decoder,
            parser,
            bridge,
            codec,
            width,
            height,
        })
    }
}

impl Drop for NvdecDecoder {
    fn drop(&mut self) {
        // The parser is handed back before the state it calls back into is
        // released, and the decoder before the context it decodes on.
        // SAFETY: the parser and the decoder were created by the driver and
        // are destroyed once, and the primary context of the device is
        // released once.
        unsafe {
            (self.runtime.cuvid_destroy_video_parser)(self.parser);
            (self.runtime.cuvid_destroy_decoder)(self.decoder);
            (self.runtime.cu_device_primary_ctx_release)(self.device);
        }
    }
}

impl HardwareDecoder for NvdecDecoder {
    /// The codec this decoder decodes.
    fn codec(&self) -> DecodeCodec {
        self.codec
    }

    /// The interface this decoder was opened through.
    fn backend(&self) -> DecodeBackendKind {
        DecodeBackendKind::NvidiaNvdec
    }

    /// The picture size this decoder was opened for.
    fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Decode one access unit.
    ///
    /// The access unit is handed to the driver's own parser, which reports
    /// the parameters of the picture it holds. The driver decodes that
    /// picture and the finished picture is read back out of the graphics
    /// device.
    ///
    /// The keyframe flag is not needed here: the driver recognises the start
    /// of a coded sequence itself.
    fn decode(&mut self, data: &[u8], _keyframe: bool) -> Result<DecodedFrame, String> {
        if data.is_empty() {
            return Err("the access unit handed to the decoder is empty".to_string());
        }

        // The context of the device is made current on the thread that
        // decodes, so the decoder works on whichever thread the caller uses.
        // SAFETY: the context was created by the driver and is kept alive by
        // the primary context of the device.
        let status = unsafe { (self.runtime.cu_ctx_set_current)(self.context) };
        if status != CUDA_SUCCESS {
            return Err(format!(
                "the NVIDIA driver could not make its primary context current ({})",
                cuda_error_text(status)
            ));
        }

        // The packet carries exactly one access unit, which is what the
        // caller hands over.
        let mut packet = CuvidSourceDataPacket {
            flags: PACKET_END_OF_PICTURE,
            payload_size: data.len() as DriverLong,
            payload: data.as_ptr(),
            timestamp: 0,
        };
        self.bridge.begin();
        // SAFETY: the parser was created by the driver, the packet points at
        // the caller's data for the number of bytes the packet carries, and
        // the state the callbacks use is alive for as long as the parser is.
        let status = unsafe { (self.runtime.cuvid_parse_video_data)(self.parser, &mut packet) };
        if let Some(reason) = self.bridge.failure.take() {
            return Err(reason);
        }
        if status != CUDA_SUCCESS {
            return Err(format!(
                "the NVIDIA video engine could not parse the access unit ({}); it decoded {} picture(s) and reported {} ready for display",
                cuda_error_text(status),
                self.bridge.pictures,
                self.bridge.displayed
            ));
        }
        self.check_stream()?;
        self.bridge.frame.take().ok_or_else(|| {
            "the access unit carried no picture for the NVIDIA video engine to decode".to_string()
        })
    }
}

impl NvdecDecoder {
    /// Check the stream against what the decoder was opened for.
    ///
    /// The driver reports the format it measured in the stream. A stream
    /// that is not the eight bit four two zero picture the decoder was
    /// opened for would be decoded into a picture that does not hold it, so
    /// such a stream is refused instead of decoded into a wrong picture.
    fn check_stream(&self) -> Result<(), String> {
        let Some(format) = self.bridge.format else {
            return Ok(());
        };
        if format.bit_depth_luma_minus8 != 0 || format.bit_depth_chroma_minus8 != 0 {
            return Err(format!(
                "the stream is {} bit and the NVIDIA video engine was asked for an eight bit picture",
                format.bit_depth_luma_minus8 + 8
            ));
        }
        if format.chroma_format != CHROMA_FORMAT_420 {
            return Err(
                "the stream is not a four two zero picture and the NVIDIA video engine was asked for one"
                    .to_string(),
            );
        }
        Ok(())
    }
}

/// The sizes the driver's structures have on this platform.
///
/// The driver writes into these structures, so a mirror that does not have
/// the size the driver expects would be written over. The sizes are checked
/// when the code is compiled, so a mirror that drifts is refused before it
/// can be used.
const _: () = {
    use std::mem::size_of;
    assert!(size_of::<CuvidDecodeCaps>() == 88);
    assert!(size_of::<CuvidH264DpbEntry>() == 28);
    assert!(size_of::<CuvidH264PicParams>() == 984);
    assert!(size_of::<CuvidHevcPicParams>() == 1484);
    assert!(size_of::<CuvidAv1PicParams>() == 1024);
    assert!(size_of::<CodecSpecific>() == 4096);
    assert!(size_of::<CuvidPicParams>() == 4280);
    assert!(size_of::<CuvidProcParams>() == 264);
    assert!(size_of::<CuvidDisplayArea>() == 16);
    assert!(size_of::<CuvidVideoSignalDescription>() == 4);
    assert!(size_of::<CuvidVideoFormat>() == 64);
    assert!(size_of::<CuvidOperatingPointInfo>() == 1028);
    assert!(size_of::<CuvidSeiMessage>() == 8);
    assert!(size_of::<CuvidSeiMessageInfo>() == 24);
    assert!(size_of::<CuvidParserDispInfo>() == 24);
    assert!(size_of::<CuvidParserParams>() == 136);
    // The description of the decoder and the packet the parser reads hold
    // the driver's `unsigned long`, which is sixty four bits on the unix
    // systems the driver ships a shared library for and thirty two bits on
    // Windows.
    assert!(size_of::<CuvidDecodeCreateInfo>() == if cfg!(windows) { 120 } else { 176 });
    assert!(size_of::<CuvidSourceDataPacket>() == if cfg!(windows) { 24 } else { 32 });
};
