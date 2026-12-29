//! The H.264 binary interface the Vulkan Video decode operation carries.
//!
//! The decoder hands the driver the sequence and picture parameter sets of
//! the stream in the shape the Khronos Video Std defines, so the driver sees
//! exactly what it would see from a C program.

use crate::h264_annexb::unescape_rbsp;
use std::ptr::null;

/// The number of reference frames a picture parameter set may name.
pub const STD_VIDEO_H264_MAX_NUM_REF_FRAMES: usize = 16;
/// The number of scaling list entries a 4x4 list carries.
pub const STD_VIDEO_H264_SCALING_LIST_4X4_NUM_ELEMENTS: usize = 16;
/// The number of 4x4 scaling lists a sequence parameter set carries.
pub const STD_VIDEO_H264_SCALING_LIST_4X4_NUM_LISTS: usize = 6;
/// The number of 8x8 scaling lists a sequence parameter set carries.
pub const STD_VIDEO_H264_SCALING_LIST_8X8_NUM_LISTS: usize = 6;
/// The number of entries an 8x8 scaling list carries.
pub const STD_VIDEO_H264_SCALING_LIST_8X8_NUM_ELEMENTS: usize = 64;

/// Convert a raw H.264 bitstream `level_idc` (e.g. 40 for Level 4.0) to the
/// Khronos `StdVideoH264LevelIdc` enum value expected by Vulkan Video.
pub fn h264_level_idc_to_std(raw_level_idc: u8) -> u32 {
    match raw_level_idc {
        10 => 0,     // STD_VIDEO_H264_LEVEL_IDC_1_0
        9 | 11 => 1, // STD_VIDEO_H264_LEVEL_IDC_1_1 (incl. 1b)
        12 => 2,     // STD_VIDEO_H264_LEVEL_IDC_1_2
        13 => 3,     // STD_VIDEO_H264_LEVEL_IDC_1_3
        20 => 4,     // STD_VIDEO_H264_LEVEL_IDC_2_0
        21 => 5,     // STD_VIDEO_H264_LEVEL_IDC_2_1
        22 => 6,     // STD_VIDEO_H264_LEVEL_IDC_2_2
        30 => 7,     // STD_VIDEO_H264_LEVEL_IDC_3_0
        31 => 8,     // STD_VIDEO_H264_LEVEL_IDC_3_1
        32 => 9,     // STD_VIDEO_H264_LEVEL_IDC_3_2
        40 => 10,    // STD_VIDEO_H264_LEVEL_IDC_4_0
        41 => 11,    // STD_VIDEO_H264_LEVEL_IDC_4_1
        42 => 12,    // STD_VIDEO_H264_LEVEL_IDC_4_2
        50 => 13,    // STD_VIDEO_H264_LEVEL_IDC_5_0
        51 => 14,    // STD_VIDEO_H264_LEVEL_IDC_5_1
        52 => 15,    // STD_VIDEO_H264_LEVEL_IDC_5_2
        60 => 16,    // STD_VIDEO_H264_LEVEL_IDC_6_0
        61 => 17,    // STD_VIDEO_H264_LEVEL_IDC_6_1
        62 => 18,    // STD_VIDEO_H264_LEVEL_IDC_6_2
        _ => 10,     // Default Level 4.0 when stream carries an uncommon value
    }
}

/// The flags of an H.264 sequence parameter set.
///
/// The specification packs the flags of the sequence parameter set into one
/// word, so the record holds that word and names every bit of it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoH264SpsFlags {
    /// The packed flag bits.
    pub bits: u32,
}

impl StdVideoH264SpsFlags {
    /// The stream obeys the baseline constraint set.
    pub const CONSTRAINT_SET0: u32 = 1 << 0;
    /// The stream obeys the main constraint set.
    pub const CONSTRAINT_SET1: u32 = 1 << 1;
    /// The stream obeys the extended constraint set.
    pub const CONSTRAINT_SET2: u32 = 1 << 2;
    /// The stream obeys the high constraint set.
    pub const CONSTRAINT_SET3: u32 = 1 << 3;
    /// The stream obeys the reserved constraint set.
    pub const CONSTRAINT_SET4: u32 = 1 << 4;
    /// The stream obeys the second reserved constraint set.
    pub const CONSTRAINT_SET5: u32 = 1 << 5;
    /// The motion vectors may be inferred from neighbouring blocks.
    pub const DIRECT_8X8_INFERENCE: u32 = 1 << 6;
    /// The stream may mix field and frame macroblocks.
    pub const MB_ADAPTIVE_FRAME_FIELD: u32 = 1 << 7;
    /// Every macroblock of a picture is a frame macroblock.
    pub const FRAME_MBS_ONLY: u32 = 1 << 8;
    /// The picture order count difference is always zero.
    pub const DELTA_PIC_ORDER_ALWAYS_ZERO: u32 = 1 << 9;
    /// The colour planes are kept apart.
    pub const SEPARATE_COLOUR_PLANE: u32 = 1 << 10;
    /// The picture numbers may have gaps.
    pub const GAPS_IN_FRAME_NUM_VALUE_ALLOWED: u32 = 1 << 11;
    /// The transform bypass is allowed.
    pub const QPPRIME_Y_ZERO_TRANSFORM_BYPASS: u32 = 1 << 12;
    /// The picture is cropped.
    pub const FRAME_CROPPING: u32 = 1 << 13;
    /// The stream carries scaling lists.
    pub const SEQ_SCALING_MATRIX_PRESENT: u32 = 1 << 14;
    /// The stream carries video usability information.
    pub const VUI_PARAMETERS_PRESENT: u32 = 1 << 15;

    /// Set a flag.
    pub fn set(&mut self, bit: u32, on: bool) {
        if on {
            self.bits |= bit;
        } else {
            self.bits &= !bit;
        }
    }

    /// Whether a flag is set.
    pub fn get(&self, bit: u32) -> bool {
        self.bits & bit != 0
    }
}

/// The scaling lists an H.264 sequence or picture parameter set carries.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StdVideoH264ScalingLists {
    /// Which scaling lists the stream carries.
    pub scaling_list_present_mask: u16,
    /// Which scaling lists use the default values.
    pub use_default_scaling_matrix_mask: u16,
    /// The 4x4 scaling lists.
    pub scaling_list_4x4: [u8; STD_VIDEO_H264_SCALING_LIST_4X4_NUM_LISTS
        * STD_VIDEO_H264_SCALING_LIST_4X4_NUM_ELEMENTS],
    /// The 8x8 scaling lists.
    pub scaling_list_8x8: [u8; STD_VIDEO_H264_SCALING_LIST_8X8_NUM_LISTS
        * STD_VIDEO_H264_SCALING_LIST_8X8_NUM_ELEMENTS],
}

impl Default for StdVideoH264ScalingLists {
    fn default() -> Self {
        Self {
            scaling_list_present_mask: 0,
            use_default_scaling_matrix_mask: 0,
            scaling_list_4x4: [0; STD_VIDEO_H264_SCALING_LIST_4X4_NUM_LISTS
                * STD_VIDEO_H264_SCALING_LIST_4X4_NUM_ELEMENTS],
            scaling_list_8x8: [0; STD_VIDEO_H264_SCALING_LIST_8X8_NUM_LISTS
                * STD_VIDEO_H264_SCALING_LIST_8X8_NUM_ELEMENTS],
        }
    }
}

/// An H.264 sequence parameter set in the shape the driver reads.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StdVideoH264SequenceParameterSet {
    /// The flags of the set.
    pub flags: StdVideoH264SpsFlags,
    /// The profile of the stream.
    pub profile_idc: u32,
    /// The Khronos `StdVideoH264LevelIdc` enum value of the stream.
    pub level_idc: u32,
    /// The chroma format of the stream.
    pub chroma_format_idc: u32,
    /// The identifier of the set.
    pub seq_parameter_set_id: u8,
    /// The bit depth of the luma samples, less eight.
    pub bit_depth_luma_minus8: u8,
    /// The bit depth of the chroma samples, less eight.
    pub bit_depth_chroma_minus8: u8,
    /// The number of bits a picture number carries, less four.
    pub log2_max_frame_num_minus4: u8,
    /// The way the picture order count is derived.
    pub pic_order_cnt_type: u32,
    /// The picture order count offset of a picture that is not a reference.
    pub offset_for_non_ref_pic: i32,
    /// The picture order count offset between the fields of a picture.
    pub offset_for_top_to_bottom_field: i32,
    /// The number of bits a picture order count least significant part
    /// carries, less four.
    pub log2_max_pic_order_cnt_lsb_minus4: u8,
    /// The number of entries the picture order count cycle holds.
    pub num_ref_frames_in_pic_order_cnt_cycle: u8,
    /// The number of reference frames the stream keeps.
    pub max_num_ref_frames: u8,
    /// Padding.
    pub reserved1: u8,
    /// The width of the picture in macroblocks, less one.
    pub pic_width_in_mbs_minus1: u32,
    /// The height of the picture in map units, less one.
    pub pic_height_in_map_units_minus1: u32,
    /// The crop of the left edge.
    pub frame_crop_left_offset: u32,
    /// The crop of the right edge.
    pub frame_crop_right_offset: u32,
    /// The crop of the top edge.
    pub frame_crop_top_offset: u32,
    /// The crop of the bottom edge.
    pub frame_crop_bottom_offset: u32,
    /// Padding.
    pub reserved2: u32,
    /// The picture order count offsets of the cycle.
    pub p_offset_for_ref_frame: *const i32,
    /// The scaling lists of the stream, or nothing.
    pub p_scaling_lists: *const StdVideoH264ScalingLists,
    /// The video usability information of the stream, or nothing.
    pub p_sequence_parameter_set_vui: *const std::ffi::c_void,
}

impl Default for StdVideoH264SequenceParameterSet {
    fn default() -> Self {
        Self {
            flags: StdVideoH264SpsFlags::default(),
            profile_idc: 0,
            level_idc: 0,
            chroma_format_idc: 1,
            seq_parameter_set_id: 0,
            bit_depth_luma_minus8: 0,
            bit_depth_chroma_minus8: 0,
            log2_max_frame_num_minus4: 0,
            pic_order_cnt_type: 0,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            log2_max_pic_order_cnt_lsb_minus4: 0,
            num_ref_frames_in_pic_order_cnt_cycle: 0,
            max_num_ref_frames: 0,
            reserved1: 0,
            pic_width_in_mbs_minus1: 0,
            pic_height_in_map_units_minus1: 0,
            frame_crop_left_offset: 0,
            frame_crop_right_offset: 0,
            frame_crop_top_offset: 0,
            frame_crop_bottom_offset: 0,
            reserved2: 0,
            p_offset_for_ref_frame: null(),
            p_scaling_lists: null(),
            p_sequence_parameter_set_vui: null(),
        }
    }
}

/// The flags of an H.264 picture parameter set.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoH264PpsFlags {
    /// The packed flag bits.
    pub bits: u32,
}

impl StdVideoH264PpsFlags {
    /// The picture uses eight by eight transforms.
    pub const TRANSFORM_8X8_MODE: u32 = 1 << 0;
    /// The picture carries a redundant picture count.
    pub const REDUNDANT_PIC_CNT_PRESENT: u32 = 1 << 1;
    /// The picture is constrained to intra prediction.
    pub const CONSTRAINED_INTRA_PRED: u32 = 1 << 2;
    /// The picture carries deblocking control.
    pub const DEBLOCKING_FILTER_CONTROL_PRESENT: u32 = 1 << 3;
    /// The picture uses weighted prediction.
    pub const WEIGHTED_PRED: u32 = 1 << 4;
    /// The picture carries a bottom field order count.
    pub const BOTTOM_FIELD_PIC_ORDER_IN_FRAME_PRESENT: u32 = 1 << 5;
    /// The picture uses context coding.
    pub const ENTROPY_CODING_MODE: u32 = 1 << 6;
    /// The picture carries scaling lists.
    pub const PIC_SCALING_MATRIX_PRESENT: u32 = 1 << 7;

    /// Set a flag.
    pub fn set(&mut self, bit: u32, on: bool) {
        if on {
            self.bits |= bit;
        } else {
            self.bits &= !bit;
        }
    }

    /// Whether a flag is set.
    pub fn get(&self, bit: u32) -> bool {
        self.bits & bit != 0
    }
}

/// An H.264 picture parameter set in the shape the driver reads.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StdVideoH264PictureParameterSet {
    /// The flags of the set.
    pub flags: StdVideoH264PpsFlags,
    /// The identifier of the sequence parameter set the picture uses.
    pub seq_parameter_set_id: u8,
    /// The identifier of the set.
    pub pic_parameter_set_id: u8,
    /// The number of reference frames of the first list, less one.
    pub num_ref_idx_l0_default_active_minus1: u8,
    /// The number of reference frames of the second list, less one.
    pub num_ref_idx_l1_default_active_minus1: u8,
    /// The kind of bi-prediction the picture uses.
    pub weighted_bipred_idc: u32,
    /// The initial quantiser of the picture, less twenty six.
    pub pic_init_qp_minus26: i8,
    /// The initial quantiser of the picture, less twenty six.
    pub pic_init_qs_minus26: i8,
    /// The chroma quantiser offset of the picture.
    pub chroma_qp_index_offset: i8,
    /// The second chroma quantiser offset of the picture.
    pub second_chroma_qp_index_offset: i8,
    /// The scaling lists of the picture, or nothing.
    pub p_scaling_lists: *const StdVideoH264ScalingLists,
}

impl Default for StdVideoH264PictureParameterSet {
    fn default() -> Self {
        Self {
            flags: StdVideoH264PpsFlags::default(),
            seq_parameter_set_id: 0,
            pic_parameter_set_id: 0,
            num_ref_idx_l0_default_active_minus1: 0,
            num_ref_idx_l1_default_active_minus1: 0,
            weighted_bipred_idc: 0,
            pic_init_qp_minus26: 0,
            pic_init_qs_minus26: 0,
            chroma_qp_index_offset: 0,
            second_chroma_qp_index_offset: 0,
            p_scaling_lists: null(),
        }
    }
}

/// The flags of a decoded H.264 picture.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoDecodeH264PictureInfoFlags {
    /// The packed flag bits.
    pub bits: u32,
}

impl StdVideoDecodeH264PictureInfoFlags {
    /// The picture is a field picture.
    pub const FIELD_PIC_FLAG: u32 = 1 << 0;
    /// The picture is an intra picture.
    pub const IS_INTRA: u32 = 1 << 1;
    /// The picture is an instantaneous decoding refresh picture.
    pub const IDR_PIC_FLAG: u32 = 1 << 2;
    /// The picture is the bottom field.
    pub const BOTTOM_FIELD_FLAG: u32 = 1 << 3;
    /// The picture is a reference picture.
    pub const IS_REFERENCE: u32 = 1 << 4;
    /// The picture is the second field of a complementary pair.
    pub const COMPLEMENTARY_FIELD_PAIR: u32 = 1 << 5;

    /// Set a flag.
    pub fn set(&mut self, bit: u32, on: bool) {
        if on {
            self.bits |= bit;
        } else {
            self.bits &= !bit;
        }
    }

    /// Whether a flag is set.
    pub fn get(&self, bit: u32) -> bool {
        self.bits & bit != 0
    }
}

/// A decoded H.264 picture in the shape the driver reads.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoDecodeH264PictureInfo {
    /// The flags of the picture.
    pub flags: StdVideoDecodeH264PictureInfoFlags,
    /// The sequence parameter set the picture uses.
    pub seq_parameter_set_id: u8,
    /// The picture parameter set the picture uses.
    pub pic_parameter_set_id: u8,
    /// Padding.
    pub reserved1: u8,
    /// Padding.
    pub reserved2: u8,
    /// The number of the picture.
    pub frame_num: u16,
    /// The identifier of an instantaneous decoding refresh picture.
    pub idr_pic_id: u16,
    /// The picture order count of the top and the bottom field.
    pub pic_order_cnt: [i32; 2],
}

/// The flags of a decoded H.264 reference picture.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StdVideoDecodeH264ReferenceInfoFlags {
    /// The packed flag bits.
    pub bits: u32,
}

impl StdVideoDecodeH264ReferenceInfoFlags {
    /// The reference is the top field.
    pub const TOP_FIELD_FLAG: u32 = 1 << 0;
    /// The reference is the bottom field.
    pub const BOTTOM_FIELD_FLAG: u32 = 1 << 1;
    /// The reference is kept for a long time.
    pub const USED_FOR_LONG_TERM_REFERENCE: u32 = 1 << 2;
    /// The reference does not exist.
    pub const IS_NON_EXISTING: u32 = 1 << 3;

    /// Set a flag.
    pub fn set(&mut self, bit: u32, on: bool) {
        if on {
            self.bits |= bit;
        } else {
            self.bits &= !bit;
        }
    }

    /// Whether a flag is set.
    pub fn get(&self, bit: u32) -> bool {
        self.bits & bit != 0
    }
}

/// A decoded H.264 reference picture in the shape the driver reads.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoDecodeH264ReferenceInfo {
    /// The flags of the reference.
    pub flags: StdVideoDecodeH264ReferenceInfoFlags,
    /// The number of the reference picture.
    pub frame_num: u16,
    /// Padding.
    pub reserved: u16,
    /// The picture order count of the top and the bottom field.
    pub pic_order_cnt: [i32; 2],
}

/// A reader that walks the bits of a byte sequence payload.
struct BitReader<'a> {
    data: &'a [u8],
    position: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, position: 0 }
    }

    fn bit(&mut self) -> Result<u32, String> {
        let byte = self
            .data
            .get(self.position / 8)
            .ok_or_else(|| "Truncated H.264 bit stream".to_string())?;
        let shift = 7 - (self.position % 8);
        self.position += 1;
        Ok(u32::from((byte >> shift) & 1))
    }

    fn bits(&mut self, count: u32) -> Result<u32, String> {
        let mut value = 0u32;
        for _ in 0..count {
            value = (value << 1) | self.bit()?;
        }
        Ok(value)
    }

    fn flag(&mut self) -> Result<bool, String> {
        Ok(self.bit()? != 0)
    }

    /// Read an unsigned Exp-Golomb coded value.
    fn unsigned(&mut self) -> Result<u32, String> {
        let mut leading = 0u32;
        while self.bit()? == 0 {
            leading += 1;
            if leading > 32 {
                return Err("Invalid H.264 Exp-Golomb code".into());
            }
        }
        if leading == 0 {
            return Ok(0);
        }
        let rest = self.bits(leading)?;
        Ok((1u32 << leading) - 1 + rest)
    }

    /// Read a signed Exp-Golomb coded value.
    fn signed(&mut self) -> Result<i32, String> {
        let code = self.unsigned()?;
        let magnitude = (code + 1) / 2;
        Ok(if code % 2 == 1 {
            magnitude as i32
        } else {
            -(magnitude as i32)
        })
    }

    /// ITU-T H.264 `more_rbsp_data()`: true when bits remain before the RBSP
    /// trailing stop bit (`1` followed by zero padding bits).
    fn more_rbsp_data(&self) -> bool {
        let total_bits = self.data.len() * 8;
        if self.position >= total_bits {
            return false;
        }
        let mut stop_bit = total_bits;
        while stop_bit > 0 {
            stop_bit -= 1;
            if (self.data[stop_bit / 8] >> (7 - (stop_bit % 8))) & 1 != 0 {
                break;
            }
        }
        self.position < stop_bit
    }
}

/// The picture information an H.264 slice header carries.
#[derive(Clone, Copy, Debug, Default)]
pub struct H264SliceHeader {
    /// The identifier of the picture parameter set the slice uses.
    pub pic_parameter_set_id: u8,
    /// The identifier of the sequence parameter set referenced by the PPS.
    pub seq_parameter_set_id: u8,
    /// The number of the picture.
    pub frame_num: u16,
    /// The identifier of an instantaneous decoding refresh picture.
    pub idr_pic_id: u16,
    /// Whether the picture is a field picture.
    pub field_pic_flag: bool,
    /// Whether the picture is the bottom field.
    pub bottom_field_flag: bool,
    /// Whether the picture is an intra picture.
    pub is_intra: bool,
    /// Whether the picture is an instantaneous decoding refresh picture.
    pub idr_pic_flag: bool,
    /// Whether the picture is a reference picture.
    pub is_reference: bool,
    /// The picture order count of the top and the bottom field.
    pub pic_order_cnt: [i32; 2],
}

/// Running ITU-T H.264 §8.2.1 Picture Order Count derivation state across
/// pictures in a coded video sequence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct H264PocState {
    /// `prevPicOrderCntMsb` for `pic_order_cnt_type == 0`.
    pub prev_poc_msb: i32,
    /// `prevPicOrderCntLsb` for `pic_order_cnt_type == 0`.
    pub prev_poc_lsb: i32,
    /// `prevFrameNum` for `pic_order_cnt_type` 1 and 2.
    pub prev_frame_num: u32,
    /// `prevFrameNumOffset` for `pic_order_cnt_type` 1 and 2.
    pub prev_frame_num_offset: i32,
}

impl H264PocState {
    /// Reset POC derivation state (invoked at IDR boundaries).
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// The parameter sets of an H.264 stream.
#[derive(Debug, Default)]
pub struct H264ParameterSets {
    /// The sequence parameter sets of the stream.
    pub sequence: Vec<StdVideoH264SequenceParameterSet>,
    /// The picture parameter sets of the stream.
    pub picture: Vec<StdVideoH264PictureParameterSet>,
    /// Full `offset_for_ref_frame` cycles for each SPS, kept alive on the heap
    /// for as long as `sequence[i].p_offset_for_ref_frame` points into them.
    offsets: Vec<Box<[i32]>>,
}

impl Clone for H264ParameterSets {
    fn clone(&self) -> Self {
        let offsets: Vec<Box<[i32]>> = self.offsets.clone();
        let mut sequence = self.sequence.clone();
        for (index, set) in sequence.iter_mut().enumerate() {
            set.p_offset_for_ref_frame = offsets
                .get(index)
                .filter(|slice| !slice.is_empty())
                .map_or(null(), |slice| slice.as_ptr());
        }
        Self {
            sequence,
            picture: self.picture.clone(),
            offsets,
        }
    }
}

impl H264ParameterSets {
    /// The sequence parameter set with the given identifier.
    pub fn sequence(&self, id: u8) -> Option<&StdVideoH264SequenceParameterSet> {
        self.sequence.iter().find(|s| s.seq_parameter_set_id == id)
    }

    /// The `offset_for_ref_frame` cycle slice for the sequence parameter set
    /// with the given identifier.
    pub fn cycle_offsets(&self, sps_id: u8) -> &[i32] {
        self.sequence
            .iter()
            .position(|s| s.seq_parameter_set_id == sps_id)
            .and_then(|idx| self.offsets.get(idx))
            .map_or(&[], |boxed| boxed.as_ref())
    }

    /// The picture parameter set with the given identifier.
    pub fn picture(&self, id: u8) -> Option<&StdVideoH264PictureParameterSet> {
        self.picture.iter().find(|p| p.pic_parameter_set_id == id)
    }

    /// The coded size of the picture, in pixels.
    pub fn coded_size(&self) -> Option<(u32, u32)> {
        let set = self.sequence.first()?;
        let width = (set.pic_width_in_mbs_minus1 + 1) * 16;
        let map_units = (set.pic_height_in_map_units_minus1 + 1) * 16;
        let height = if set.flags.get(StdVideoH264SpsFlags::FRAME_MBS_ONLY) {
            map_units
        } else {
            map_units * 2
        };
        Some((width, height))
    }
}

/// Read the sequence parameter set of an H.264 stream.
///
/// Returns the Khronos `StdVideoH264SequenceParameterSet` together with the
/// complete `offset_for_ref_frame` cycle (`0..=255` entries without truncation).
pub fn parse_sequence_parameter_set(
    nal: &[u8],
) -> Result<(StdVideoH264SequenceParameterSet, Vec<i32>), String> {
    let rbsp = unescape_rbsp(nal);
    let mut reader = BitReader::new(&rbsp);
    let mut set = StdVideoH264SequenceParameterSet::default();
    let mut cycle_offsets = Vec::new();
    let profile_idc = reader.bits(8)? as u8;
    let constraints = reader.bits(8)?;
    set.profile_idc = u32::from(profile_idc);
    set.flags.set(
        StdVideoH264SpsFlags::CONSTRAINT_SET0,
        constraints & 0x80 != 0,
    );
    set.flags.set(
        StdVideoH264SpsFlags::CONSTRAINT_SET1,
        constraints & 0x40 != 0,
    );
    set.flags.set(
        StdVideoH264SpsFlags::CONSTRAINT_SET2,
        constraints & 0x20 != 0,
    );
    set.flags.set(
        StdVideoH264SpsFlags::CONSTRAINT_SET3,
        constraints & 0x10 != 0,
    );
    set.flags.set(
        StdVideoH264SpsFlags::CONSTRAINT_SET4,
        constraints & 0x08 != 0,
    );
    set.flags.set(
        StdVideoH264SpsFlags::CONSTRAINT_SET5,
        constraints & 0x04 != 0,
    );
    let raw_level_idc = reader.bits(8)? as u8;
    set.level_idc = h264_level_idc_to_std(raw_level_idc);
    set.seq_parameter_set_id = reader.unsigned()? as u8;

    let high_profile = matches!(
        profile_idc,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
    );
    if high_profile {
        set.chroma_format_idc = reader.unsigned()?;
        if set.chroma_format_idc == 3 {
            set.flags
                .set(StdVideoH264SpsFlags::SEPARATE_COLOUR_PLANE, reader.flag()?);
        }
        set.bit_depth_luma_minus8 = reader.unsigned()? as u8;
        set.bit_depth_chroma_minus8 = reader.unsigned()? as u8;
        set.flags.set(
            StdVideoH264SpsFlags::QPPRIME_Y_ZERO_TRANSFORM_BYPASS,
            reader.flag()?,
        );
        set.flags.set(
            StdVideoH264SpsFlags::SEQ_SCALING_MATRIX_PRESENT,
            reader.flag()?,
        );
        if set
            .flags
            .get(StdVideoH264SpsFlags::SEQ_SCALING_MATRIX_PRESENT)
        {
            skip_scaling_lists(&mut reader, set.chroma_format_idc)?;
        }
    } else {
        set.chroma_format_idc = 1;
    }

    set.log2_max_frame_num_minus4 = reader.unsigned()? as u8;
    set.pic_order_cnt_type = reader.unsigned()?;
    match set.pic_order_cnt_type {
        0 => {
            set.log2_max_pic_order_cnt_lsb_minus4 = reader.unsigned()? as u8;
        }
        1 => {
            set.flags.set(
                StdVideoH264SpsFlags::DELTA_PIC_ORDER_ALWAYS_ZERO,
                reader.flag()?,
            );
            set.offset_for_non_ref_pic = reader.signed()?;
            set.offset_for_top_to_bottom_field = reader.signed()?;
            let count = reader.unsigned()?;
            if count > 255 {
                return Err(format!(
                    "Invalid H.264 num_ref_frames_in_pic_order_cnt_cycle: {count} (max 255)"
                ));
            }
            set.num_ref_frames_in_pic_order_cnt_cycle = count as u8;
            cycle_offsets.reserve(count as usize);
            for _ in 0..count {
                cycle_offsets.push(reader.signed()?);
            }
        }
        2 => {}
        other => {
            return Err(format!("Invalid H.264 pic_order_cnt_type: {other}"));
        }
    }
    set.max_num_ref_frames = reader.unsigned()? as u8;
    set.flags.set(
        StdVideoH264SpsFlags::GAPS_IN_FRAME_NUM_VALUE_ALLOWED,
        reader.flag()?,
    );
    set.pic_width_in_mbs_minus1 = reader.unsigned()?;
    set.pic_height_in_map_units_minus1 = reader.unsigned()?;
    set.flags
        .set(StdVideoH264SpsFlags::FRAME_MBS_ONLY, reader.flag()?);
    if !set.flags.get(StdVideoH264SpsFlags::FRAME_MBS_ONLY) {
        set.flags.set(
            StdVideoH264SpsFlags::MB_ADAPTIVE_FRAME_FIELD,
            reader.flag()?,
        );
    }
    set.flags
        .set(StdVideoH264SpsFlags::DIRECT_8X8_INFERENCE, reader.flag()?);
    set.flags
        .set(StdVideoH264SpsFlags::FRAME_CROPPING, reader.flag()?);
    if set.flags.get(StdVideoH264SpsFlags::FRAME_CROPPING) {
        set.frame_crop_left_offset = reader.unsigned()?;
        set.frame_crop_right_offset = reader.unsigned()?;
        set.frame_crop_top_offset = reader.unsigned()?;
        set.frame_crop_bottom_offset = reader.unsigned()?;
    }
    set.flags
        .set(StdVideoH264SpsFlags::VUI_PARAMETERS_PRESENT, reader.flag()?);
    Ok((set, cycle_offsets))
}

/// Skip the scaling lists a high profile stream may carry.
fn skip_scaling_lists(reader: &mut BitReader<'_>, chroma_format_idc: u32) -> Result<(), String> {
    let count = if chroma_format_idc != 3 { 8 } else { 12 };
    for index in 0..count {
        if reader.flag()? {
            let size = if index < 6 { 16 } else { 64 };
            let mut last = 8i32;
            let mut next = 8i32;
            for _ in 0..size {
                if next != 0 {
                    let delta = reader.signed()?;
                    next = (last + delta + 256) % 256;
                }
                if next != 0 {
                    last = next;
                }
            }
        }
    }
    Ok(())
}

/// Read the picture parameter set of an H.264 stream.
pub fn parse_picture_parameter_set(
    nal: &[u8],
    sequence: &StdVideoH264SequenceParameterSet,
) -> Result<StdVideoH264PictureParameterSet, String> {
    let rbsp = unescape_rbsp(nal);
    let mut reader = BitReader::new(&rbsp);
    let mut set = StdVideoH264PictureParameterSet::default();
    set.pic_parameter_set_id = reader.unsigned()? as u8;
    set.seq_parameter_set_id = reader.unsigned()? as u8;
    set.flags
        .set(StdVideoH264PpsFlags::ENTROPY_CODING_MODE, reader.flag()?);
    set.flags.set(
        StdVideoH264PpsFlags::BOTTOM_FIELD_PIC_ORDER_IN_FRAME_PRESENT,
        reader.flag()?,
    );
    let slice_groups = reader.unsigned()?;
    if slice_groups > 0 {
        let map_type = reader.unsigned()?;
        match map_type {
            0 => {
                for _ in 0..=slice_groups {
                    let _run_length = reader.unsigned()?;
                }
            }
            2 => {
                for _ in 0..slice_groups {
                    let _top_left = reader.unsigned()?;
                    let _bottom_right = reader.unsigned()?;
                }
            }
            3 | 4 | 5 => {
                let _direction = reader.flag()?;
                let _rate = reader.unsigned()?;
            }
            6 => {
                let units = reader.unsigned()?;
                let group_bits = (32 - slice_groups.leading_zeros()).max(1);
                for _ in 0..=units {
                    let _group = reader.bits(group_bits)?;
                }
            }
            _ => return Err("Invalid H.264 slice group map type".into()),
        }
    }
    set.num_ref_idx_l0_default_active_minus1 = reader.unsigned()? as u8;
    set.num_ref_idx_l1_default_active_minus1 = reader.unsigned()? as u8;
    set.flags
        .set(StdVideoH264PpsFlags::WEIGHTED_PRED, reader.flag()?);
    set.weighted_bipred_idc = reader.bits(2)?;
    set.pic_init_qp_minus26 = reader.signed()? as i8;
    set.pic_init_qs_minus26 = reader.signed()? as i8;
    set.chroma_qp_index_offset = reader.signed()? as i8;
    set.second_chroma_qp_index_offset = set.chroma_qp_index_offset;
    set.flags.set(
        StdVideoH264PpsFlags::DEBLOCKING_FILTER_CONTROL_PRESENT,
        reader.flag()?,
    );
    set.flags
        .set(StdVideoH264PpsFlags::CONSTRAINED_INTRA_PRED, reader.flag()?);
    set.flags.set(
        StdVideoH264PpsFlags::REDUNDANT_PIC_CNT_PRESENT,
        reader.flag()?,
    );
    if reader.more_rbsp_data() {
        set.flags
            .set(StdVideoH264PpsFlags::TRANSFORM_8X8_MODE, reader.flag()?);
        set.flags.set(
            StdVideoH264PpsFlags::PIC_SCALING_MATRIX_PRESENT,
            reader.flag()?,
        );
        if set
            .flags
            .get(StdVideoH264PpsFlags::PIC_SCALING_MATRIX_PRESENT)
        {
            let extra = if set.flags.get(StdVideoH264PpsFlags::TRANSFORM_8X8_MODE) {
                if sequence.chroma_format_idc != 3 {
                    2
                } else {
                    6
                }
            } else {
                0
            };
            let count = 6 + extra;
            for index in 0..count {
                if reader.flag()? {
                    let size = if index < 6 { 16 } else { 64 };
                    let mut last = 8i32;
                    let mut next = 8i32;
                    for _ in 0..size {
                        if next != 0 {
                            let delta = reader.signed()?;
                            next = (last + delta + 256) % 256;
                        }
                        if next != 0 {
                            last = next;
                        }
                    }
                }
            }
        }
        if reader.more_rbsp_data() {
            set.second_chroma_qp_index_offset = reader.signed()? as i8;
        }
    }
    Ok(set)
}

/// Read the header of an H.264 slice and derive Picture Order Count per
/// ITU-T H.264 §8.2.1 (types 0, 1, and 2) using the running sequence state.
pub fn parse_slice_header_with_state(
    nal: &[u8],
    sets: &H264ParameterSets,
    poc_state: &mut H264PocState,
) -> Result<H264SliceHeader, String> {
    if nal.is_empty() {
        return Err("Empty H.264 slice".into());
    }
    let nal_ref_idc = (nal[0] >> 5) & 0x03;
    let nal_unit_type = nal[0] & 0x1F;
    let mut header = H264SliceHeader {
        is_reference: nal_ref_idc != 0,
        idr_pic_flag: nal_unit_type == 5,
        ..H264SliceHeader::default()
    };
    let rbsp = unescape_rbsp(&nal[1..]);
    let mut reader = BitReader::new(&rbsp);
    let _first_mb_in_slice = reader.unsigned()?;
    let slice_type = reader.unsigned()?;
    header.is_intra = slice_type % 5 == 2 || slice_type % 5 == 4;
    header.pic_parameter_set_id = reader.unsigned()? as u8;
    let picture = sets.picture(header.pic_parameter_set_id).ok_or_else(|| {
        format!(
            "H.264 slice references unknown picture parameter set {}",
            header.pic_parameter_set_id
        )
    })?;
    header.seq_parameter_set_id = picture.seq_parameter_set_id;
    let sequence = sets.sequence(picture.seq_parameter_set_id).ok_or_else(|| {
        format!(
            "H.264 picture parameter set {} references unknown sequence parameter set {}",
            picture.pic_parameter_set_id, picture.seq_parameter_set_id
        )
    })?;
    let cycle_offsets = sets.cycle_offsets(sequence.seq_parameter_set_id);

    if sequence
        .flags
        .get(StdVideoH264SpsFlags::SEPARATE_COLOUR_PLANE)
    {
        let _colour_plane_id = reader.bits(2)?;
    }

    let frame_num_bits = u32::from(sequence.log2_max_frame_num_minus4) + 4;
    if frame_num_bits > 16 {
        return Err(format!(
            "Invalid H.264 log2_max_frame_num_minus4: {}",
            sequence.log2_max_frame_num_minus4
        ));
    }
    let max_frame_num = 1i32 << frame_num_bits;
    header.frame_num = reader.bits(frame_num_bits)? as u16;
    if !sequence.flags.get(StdVideoH264SpsFlags::FRAME_MBS_ONLY) {
        header.field_pic_flag = reader.flag()?;
        if header.field_pic_flag {
            header.bottom_field_flag = reader.flag()?;
        }
    }
    if header.idr_pic_flag {
        header.idr_pic_id = reader.unsigned()? as u16;
        poc_state.reset();
    }

    let bottom_present = picture
        .flags
        .get(StdVideoH264PpsFlags::BOTTOM_FIELD_PIC_ORDER_IN_FRAME_PRESENT);

    match sequence.pic_order_cnt_type {
        0 => {
            // ITU-T H.264 §8.2.1.1 — Decoding process for picture order count type 0.
            let poc_lsb_bits = u32::from(sequence.log2_max_pic_order_cnt_lsb_minus4) + 4;
            if poc_lsb_bits > 16 {
                return Err(format!(
                    "Invalid H.264 log2_max_pic_order_cnt_lsb_minus4: {}",
                    sequence.log2_max_pic_order_cnt_lsb_minus4
                ));
            }
            let max_poc_lsb = 1i32 << poc_lsb_bits;
            let poc_lsb = reader.bits(poc_lsb_bits)? as i32;
            let delta_poc_bottom = if bottom_present && !header.field_pic_flag {
                reader.signed()?
            } else {
                0
            };
            let (prev_msb, prev_lsb) = if header.idr_pic_flag {
                (0, 0)
            } else {
                (poc_state.prev_poc_msb, poc_state.prev_poc_lsb)
            };
            let poc_msb = if poc_lsb < prev_lsb && (prev_lsb - poc_lsb) >= (max_poc_lsb / 2) {
                prev_msb.wrapping_add(max_poc_lsb)
            } else if poc_lsb > prev_lsb && (poc_lsb - prev_lsb) > (max_poc_lsb / 2) {
                prev_msb.wrapping_sub(max_poc_lsb)
            } else {
                prev_msb
            };
            let top = poc_msb.wrapping_add(poc_lsb);
            let bottom = if !header.field_pic_flag {
                top.wrapping_add(delta_poc_bottom)
            } else {
                top
            };
            header.pic_order_cnt = if header.field_pic_flag && header.bottom_field_flag {
                [bottom, bottom]
            } else {
                [top, bottom]
            };
            if header.is_reference {
                poc_state.prev_poc_msb = poc_msb;
                poc_state.prev_poc_lsb = poc_lsb;
            }
        }
        1 => {
            // ITU-T H.264 §8.2.1.2 — Decoding process for picture order count type 1.
            let cycle_len = usize::from(sequence.num_ref_frames_in_pic_order_cnt_cycle);
            if cycle_offsets.len() < cycle_len {
                return Err("H.264 SPS POC type 1 offset cycle is incomplete".into());
            }
            let mut delta = [0i32; 2];
            if !sequence
                .flags
                .get(StdVideoH264SpsFlags::DELTA_PIC_ORDER_ALWAYS_ZERO)
            {
                delta[0] = reader.signed()?;
                if bottom_present && !header.field_pic_flag {
                    delta[1] = reader.signed()?;
                }
            }
            let frame_num_u32 = u32::from(header.frame_num);
            let frame_num_offset = if header.idr_pic_flag {
                0
            } else if poc_state.prev_frame_num > frame_num_u32 {
                poc_state.prev_frame_num_offset.wrapping_add(max_frame_num)
            } else {
                poc_state.prev_frame_num_offset
            };
            let mut abs_frame_num = if cycle_len != 0 {
                frame_num_offset.wrapping_add(i32::from(header.frame_num))
            } else {
                0
            };
            if !header.is_reference && abs_frame_num > 0 {
                abs_frame_num -= 1;
            }
            let expected_delta_per_cycle: i32 = cycle_offsets[..cycle_len]
                .iter()
                .copied()
                .fold(0i32, i32::wrapping_add);
            let mut expected_poc = if abs_frame_num > 0 {
                let cycle_len_i32 = cycle_len as i32;
                let cycle_cnt = (abs_frame_num - 1) / cycle_len_i32;
                let frame_num_in_cycle = ((abs_frame_num - 1) % cycle_len_i32) as usize;
                let partial: i32 = cycle_offsets[..=frame_num_in_cycle]
                    .iter()
                    .copied()
                    .fold(0i32, i32::wrapping_add);
                cycle_cnt
                    .wrapping_mul(expected_delta_per_cycle)
                    .wrapping_add(partial)
            } else {
                0
            };
            if !header.is_reference {
                expected_poc = expected_poc.wrapping_add(sequence.offset_for_non_ref_pic);
            }
            let (top, bottom) = if !header.field_pic_flag {
                let top = expected_poc.wrapping_add(delta[0]);
                let bottom = top
                    .wrapping_add(sequence.offset_for_top_to_bottom_field)
                    .wrapping_add(delta[1]);
                (top, bottom)
            } else if !header.bottom_field_flag {
                let top = expected_poc.wrapping_add(delta[0]);
                (top, top)
            } else {
                let bottom = expected_poc
                    .wrapping_add(sequence.offset_for_top_to_bottom_field)
                    .wrapping_add(delta[0]);
                (bottom, bottom)
            };
            header.pic_order_cnt = [top, bottom];
            poc_state.prev_frame_num = frame_num_u32;
            poc_state.prev_frame_num_offset = frame_num_offset;
        }
        2 => {
            // ITU-T H.264 §8.2.1.3 — Decoding process for picture order count type 2.
            let frame_num_u32 = u32::from(header.frame_num);
            let frame_num_offset = if header.idr_pic_flag {
                0
            } else if poc_state.prev_frame_num > frame_num_u32 {
                poc_state.prev_frame_num_offset.wrapping_add(max_frame_num)
            } else {
                poc_state.prev_frame_num_offset
            };
            let temp_poc = if header.idr_pic_flag {
                0
            } else if !header.is_reference {
                2i32.wrapping_mul(frame_num_offset.wrapping_add(i32::from(header.frame_num)))
                    .wrapping_sub(1)
            } else {
                2i32.wrapping_mul(frame_num_offset.wrapping_add(i32::from(header.frame_num)))
            };
            header.pic_order_cnt = [temp_poc, temp_poc];
            poc_state.prev_frame_num = frame_num_u32;
            poc_state.prev_frame_num_offset = frame_num_offset;
        }
        other => {
            return Err(format!("Unsupported H.264 pic_order_cnt_type: {other}"));
        }
    }
    Ok(header)
}

/// Stateless convenience wrapper for reading a single H.264 slice header.
pub fn parse_slice_header(
    nal: &[u8],
    sequence: &StdVideoH264SequenceParameterSet,
    picture: &StdVideoH264PictureParameterSet,
) -> Result<H264SliceHeader, String> {
    let mut offsets = Vec::new();
    let count = usize::from(sequence.num_ref_frames_in_pic_order_cnt_cycle);
    if count > 0 && !sequence.p_offset_for_ref_frame.is_null() {
        let slice = unsafe { std::slice::from_raw_parts(sequence.p_offset_for_ref_frame, count) };
        offsets.extend_from_slice(slice);
    }
    let boxed = offsets.into_boxed_slice();
    let mut seq_copy = *sequence;
    seq_copy.p_offset_for_ref_frame = if boxed.is_empty() {
        null()
    } else {
        boxed.as_ptr()
    };
    let sets = H264ParameterSets {
        sequence: vec![seq_copy],
        picture: vec![*picture],
        offsets: vec![boxed],
    };
    let mut state = H264PocState::default();
    parse_slice_header_with_state(nal, &sets, &mut state)
}

/// Read the parameter sets of an H.264 access unit.
///
/// The units are the raw NAL payloads (leading NAL header byte + RBSP) of the
/// parameter sets, the sequence sets first and the picture sets after them.
pub fn parse_parameter_sets(units: &[&[u8]]) -> Result<H264ParameterSets, String> {
    let mut sets = H264ParameterSets::default();
    for unit in units {
        if unit.is_empty() {
            continue;
        }
        match unit[0] & 0x1F {
            7 => {
                let (set, offsets) = parse_sequence_parameter_set(&unit[1..])?;
                sets.offsets.push(offsets.into_boxed_slice());
                sets.sequence.push(set);
            }
            8 => {
                let sequence = sets.sequence.first().copied().unwrap_or_default();
                sets.picture
                    .push(parse_picture_parameter_set(&unit[1..], &sequence)?);
            }
            _ => {}
        }
    }
    for (index, set) in sets.sequence.iter_mut().enumerate() {
        set.p_offset_for_ref_frame = sets
            .offsets
            .get(index)
            .filter(|slice| !slice.is_empty())
            .map_or(null(), |slice| slice.as_ptr());
    }
    Ok(sets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h264_annexb::{
        build_vaapi_h264_pps_annex_b, build_vaapi_h264_sps_annex_b, RbspWriter,
    };
    use std::mem::{align_of, size_of};

    #[test]
    fn the_h264_video_standard_layouts_match_the_specification() {
        assert_eq!(size_of::<StdVideoH264SpsFlags>(), 4);
        assert_eq!(size_of::<StdVideoH264PpsFlags>(), 4);
        assert_eq!(size_of::<StdVideoH264ScalingLists>(), 484);
        assert_eq!(size_of::<StdVideoDecodeH264PictureInfo>(), 20);
        assert_eq!(size_of::<StdVideoDecodeH264ReferenceInfo>(), 16);
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(size_of::<StdVideoH264SequenceParameterSet>(), 88);
            assert_eq!(size_of::<StdVideoH264PictureParameterSet>(), 24);
            assert_eq!(align_of::<StdVideoH264SequenceParameterSet>(), 8);
        }
    }

    #[test]
    fn a_sequence_parameter_set_reports_the_picture_size_and_std_level() {
        let mut annex_b = build_vaapi_h264_sps_annex_b(1920, 1080, 25);
        annex_b.extend_from_slice(&build_vaapi_h264_pps_annex_b(26));
        let units = crate::h264_annexb::split_annex_b_nalus(&annex_b);
        let sets = parse_parameter_sets(&units).expect("The parameter sets parse");
        let sequence = sets
            .sequence(0)
            .expect("The sequence parameter set is found");
        assert_eq!(sequence.profile_idc, 77);
        assert_eq!(sequence.level_idc, 10); // Level 4.0 => STD_VIDEO_H264_LEVEL_IDC_4_0 (10)
        assert_eq!(sequence.chroma_format_idc, 1);
        assert_eq!(sequence.pic_width_in_mbs_minus1, 119);
        assert_eq!(sequence.pic_height_in_map_units_minus1, 67);
        assert!(sequence.flags.get(StdVideoH264SpsFlags::FRAME_MBS_ONLY));
        assert_eq!(sequence.pic_order_cnt_type, 2);
        assert_eq!(sequence.max_num_ref_frames, 1);
        let picture = sets.picture(0).expect("The picture parameter set is found");
        assert_eq!(picture.seq_parameter_set_id, 0);
        assert_eq!(picture.pic_parameter_set_id, 0);
        assert!(picture.flags.get(StdVideoH264PpsFlags::ENTROPY_CODING_MODE));
        assert!(!picture.flags.get(StdVideoH264PpsFlags::TRANSFORM_8X8_MODE));
        assert_eq!(picture.pic_init_qp_minus26, 0);
    }

    #[test]
    fn poc_type_2_derives_idr_and_wraparound_correctly() {
        let mut annex_b = build_vaapi_h264_sps_annex_b(640, 480, 25);
        annex_b.extend_from_slice(&build_vaapi_h264_pps_annex_b(26));
        let units = crate::h264_annexb::split_annex_b_nalus(&annex_b);
        let sets = parse_parameter_sets(&units).expect("The parameter sets parse");
        let mut state = H264PocState::default();

        // IDR slice (nal_type = 5, frame_num = 0) => POC = 0
        let mut w = RbspWriter::new();
        w.write_ue(0); // first_mb_in_slice
        w.write_ue(7); // I slice
        w.write_ue(0); // pps_id
        w.write_bits(0, 4); // frame_num = 0
        w.write_ue(0); // idr_pic_id
        let mut idr = vec![0x65u8];
        idr.extend_from_slice(&w.finish_rbsp());
        let h0 = parse_slice_header_with_state(&idr, &sets, &mut state).unwrap();
        assert!(h0.idr_pic_flag);
        assert_eq!(h0.pic_order_cnt, [0, 0]);

        // Reference P-frame with frame_num = 15 => POC = 30
        let mut w = RbspWriter::new();
        w.write_ue(0);
        w.write_ue(0); // P slice
        w.write_ue(0);
        w.write_bits(15, 4);
        let mut p15 = vec![0x41u8];
        p15.extend_from_slice(&w.finish_rbsp());
        let h1 = parse_slice_header_with_state(&p15, &sets, &mut state).unwrap();
        assert_eq!(h1.pic_order_cnt, [30, 30]);

        // Wrap-around: next reference P-frame has frame_num = 0 => frame_num_offset = 16, POC = 32
        let mut w = RbspWriter::new();
        w.write_ue(0);
        w.write_ue(0);
        w.write_ue(0);
        w.write_bits(0, 4);
        let mut p16 = vec![0x41u8];
        p16.extend_from_slice(&w.finish_rbsp());
        let h2 = parse_slice_header_with_state(&p16, &sets, &mut state).unwrap();
        assert_eq!(h2.pic_order_cnt, [32, 32]);
    }

    #[test]
    fn poc_type_1_keeps_full_offset_cycle_and_derives_exact_poc() {
        // Build an SPS with pic_order_cnt_type = 1 and a 4-entry cycle [2, 2, 4, 2]
        // (longer than the old 2-entry truncation bug).
        let mut sps_w = RbspWriter::new();
        sps_w.write_bits(77, 8); // Main profile
        sps_w.write_bits(0x40, 8);
        sps_w.write_bits(40, 8); // Level 4.0
        sps_w.write_ue(0); // sps_id
        sps_w.write_ue(0); // log2_max_frame_num_minus4 = 0 (MaxFrameNum = 16)
        sps_w.write_ue(1); // pic_order_cnt_type = 1
        sps_w.write_bit(false); // delta_pic_order_always_zero_flag = 0
        sps_w.write_se(-2); // offset_for_non_ref_pic
        sps_w.write_se(0); // offset_for_top_to_bottom_field
        sps_w.write_ue(4); // num_ref_frames_in_pic_order_cnt_cycle = 4
        for offset in [2, 2, 4, 2] {
            sps_w.write_se(offset);
        }
        sps_w.write_ue(2); // max_num_ref_frames
        sps_w.write_bit(false); // gaps_in_frame_num_value_allowed
        sps_w.write_ue(19); // 320px
        sps_w.write_ue(11); // 192px
        sps_w.write_bit(true); // frame_mbs_only
        sps_w.write_bit(true); // direct_8x8_inference
        sps_w.write_bit(false); // frame_cropping
        sps_w.write_bit(false); // vui
        let mut sps_nal = vec![0x67u8];
        sps_nal.extend_from_slice(&sps_w.finish_rbsp());

        let pps_annexb = build_vaapi_h264_pps_annex_b(26);
        let pps_nal = &pps_annexb[4..];

        let sets = parse_parameter_sets(&[&sps_nal, pps_nal]).expect("POC type 1 SPS parses");
        let sps = sets.sequence(0).unwrap();
        assert_eq!(sps.num_ref_frames_in_pic_order_cnt_cycle, 4);
        assert_eq!(sets.cycle_offsets(0), &[2, 2, 4, 2]);
        assert!(!sps.p_offset_for_ref_frame.is_null());
        // Verify cloned parameter sets rebind p_offset_for_ref_frame safely.
        let cloned = sets.clone();
        assert_ne!(
            cloned.sequence(0).unwrap().p_offset_for_ref_frame,
            sps.p_offset_for_ref_frame
        );
        let cloned_ptr_slice = unsafe {
            std::slice::from_raw_parts(cloned.sequence(0).unwrap().p_offset_for_ref_frame, 4)
        };
        assert_eq!(cloned_ptr_slice, &[2, 2, 4, 2]);

        let mut state = H264PocState::default();
        let make_slice = |nal_hdr: u8, slice_type: u32, frame_num: u32, idr: bool, delta0: i32| {
            let mut w = RbspWriter::new();
            w.write_ue(0);
            w.write_ue(slice_type);
            w.write_ue(0);
            w.write_bits(frame_num, 4);
            if idr {
                w.write_ue(0);
            }
            w.write_se(delta0);
            let mut out = vec![nal_hdr];
            out.extend_from_slice(&w.finish_rbsp());
            out
        };

        // Frame 0 (IDR): abs=0 => expected=0
        let f0 = make_slice(0x65, 2, 0, true, 0);
        assert_eq!(
            parse_slice_header_with_state(&f0, &sets, &mut state)
                .unwrap()
                .pic_order_cnt,
            [0, 0]
        );
        // Frame 1 (ref, frame_num=1): abs=1 => cycle 0, idx 0 => 2
        let f1 = make_slice(0x41, 0, 1, false, 0);
        assert_eq!(
            parse_slice_header_with_state(&f1, &sets, &mut state)
                .unwrap()
                .pic_order_cnt,
            [2, 2]
        );
        // Frame 3 (ref, frame_num=3): abs=3 => 2 + 2 + 4 = 8
        let f3 = make_slice(0x41, 0, 3, false, 0);
        assert_eq!(
            parse_slice_header_with_state(&f3, &sets, &mut state)
                .unwrap()
                .pic_order_cnt,
            [8, 8]
        );
        // Frame 5 (ref, frame_num=5): abs=5 => 1 full cycle (10) + idx 0 (2) = 12, plus delta0=+1 => 13
        let f5 = make_slice(0x41, 0, 5, false, 1);
        assert_eq!(
            parse_slice_header_with_state(&f5, &sets, &mut state)
                .unwrap()
                .pic_order_cnt,
            [13, 13]
        );
        // Wrap-around past MaxFrameNum=16: frame_num=1 after prev=5 => offset=16, abs=17 => 4 full cycles (40) + idx 0 (2) = 42
        let f_wrap = make_slice(0x41, 0, 1, false, 0);
        assert_eq!(
            parse_slice_header_with_state(&f_wrap, &sets, &mut state)
                .unwrap()
                .pic_order_cnt,
            [42, 42]
        );
    }

    #[test]
    fn poc_type_0_handles_lsb_wraparound() {
        let mut sps_w = RbspWriter::new();
        sps_w.write_bits(77, 8);
        sps_w.write_bits(0x40, 8);
        sps_w.write_bits(40, 8);
        sps_w.write_ue(0);
        sps_w.write_ue(0); // log2_max_frame_num_minus4 = 0
        sps_w.write_ue(0); // pic_order_cnt_type = 0
        sps_w.write_ue(0); // log2_max_pic_order_cnt_lsb_minus4 = 0 (MaxPicOrderCntLsb = 16)
        sps_w.write_ue(2);
        sps_w.write_bit(false);
        sps_w.write_ue(19);
        sps_w.write_ue(11);
        sps_w.write_bit(true);
        sps_w.write_bit(true);
        sps_w.write_bit(false);
        sps_w.write_bit(false);
        let mut sps_nal = vec![0x67u8];
        sps_nal.extend_from_slice(&sps_w.finish_rbsp());
        let pps_annexb = build_vaapi_h264_pps_annex_b(26);
        let sets = parse_parameter_sets(&[&sps_nal, &pps_annexb[4..]]).unwrap();
        let mut state = H264PocState::default();

        let make_slice = |nal_hdr: u8, frame_num: u32, idr: bool, lsb: u32| {
            let mut w = RbspWriter::new();
            w.write_ue(0);
            w.write_ue(if idr { 2 } else { 0 });
            w.write_ue(0);
            w.write_bits(frame_num, 4);
            if idr {
                w.write_ue(0);
            }
            w.write_bits(lsb, 4);
            let mut out = vec![nal_hdr];
            out.extend_from_slice(&w.finish_rbsp());
            out
        };

        assert_eq!(
            parse_slice_header_with_state(&make_slice(0x65, 0, true, 0), &sets, &mut state)
                .unwrap()
                .pic_order_cnt,
            [0, 0]
        );
        // Step forward within MaxPicOrderCntLsb/2 (= 8): 0 -> 6 -> 14
        assert_eq!(
            parse_slice_header_with_state(&make_slice(0x41, 1, false, 6), &sets, &mut state)
                .unwrap()
                .pic_order_cnt,
            [6, 6]
        );
        assert_eq!(
            parse_slice_header_with_state(&make_slice(0x41, 2, false, 14), &sets, &mut state)
                .unwrap()
                .pic_order_cnt,
            [14, 14]
        );
        // LSB wraps forward from 14 -> 2: prev_lsb - lsb = 12 >= 8 => msb += 16 => POC = 18
        assert_eq!(
            parse_slice_header_with_state(&make_slice(0x41, 3, false, 2), &sets, &mut state)
                .unwrap()
                .pic_order_cnt,
            [18, 18]
        );
        // Backward wrap (e.g., B-frame reordering): 2 -> 14: lsb - prev_lsb = 12 > 8 => msb -= 16 => POC = 14
        assert_eq!(
            parse_slice_header_with_state(&make_slice(0x01, 4, false, 14), &sets, &mut state)
                .unwrap()
                .pic_order_cnt,
            [14, 14]
        );
    }
}
