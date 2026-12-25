//! The H.264 binary interface the Vulkan Video decode operation carries.
//!
//! The decoder hands the driver the sequence and picture parameter sets of
//! the stream in the shape the Khronos Video Std defines, so the driver sees
//! exactly what it would see from a C program.

use crate::h264_annexb::unescape_rbsp;

/// The number of reference frames a picture parameter set may name.
pub const STD_VIDEO_H264_MAX_NUM_REF_FRAMES: usize = 16;
/// The number of scaling list entries a 4x4 list carries.
pub const STD_VIDEO_H264_SCALING_LIST_4X4_NUM_ELEMENTS: usize = 16;
/// The number of 4x4 scaling lists a sequence parameter set carries.
pub const STD_VIDEO_H264_SCALING_LIST_4X4_NUM_LISTS: usize = 6;
/// The number of 8x8 scaling lists a sequence parameter set carries.
pub const STD_VIDEO_H264_SCALING_LIST_8X8_NUM_LISTS: usize = 2;
/// The number of entries an 8x8 scaling list carries.
pub const STD_VIDEO_H264_SCALING_LIST_8X8_NUM_ELEMENTS: usize = 64;

/// The flags of an H.264 sequence parameter set.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoH264SpsFlags {
    /// Whether the stream obeys the baseline constraint set.
    pub constraint_set0_flag: u32,
    /// Whether the stream obeys the main constraint set.
    pub constraint_set1_flag: u32,
    /// Whether the stream obeys the extended constraint set.
    pub constraint_set2_flag: u32,
    /// Whether the stream obeys the high constraint set.
    pub constraint_set3_flag: u32,
    /// Whether the stream obeys the reserved constraint set.
    pub constraint_set4_flag: u32,
    /// Whether the stream obeys the second reserved constraint set.
    pub constraint_set5_flag: u32,
    /// Whether the motion vectors may be inferred from neighbouring blocks.
    pub direct_8x8_inference_flag: u32,
    /// Whether the stream may mix field and frame macroblocks.
    pub mb_adaptive_frame_field_flag: u32,
    /// Whether every macroblock of a picture is a frame macroblock.
    pub frame_mbs_only_flag: u32,
    /// Whether the picture order count difference is always zero.
    pub delta_pic_order_always_zero_flag: u32,
    /// Whether the colour planes are kept apart.
    pub separate_colour_plane_flag: u32,
    /// Whether the picture numbers may have gaps.
    pub gaps_in_frame_num_value_allowed_flag: u32,
    /// Whether the transform bypass is allowed.
    pub qpprime_y_zero_transform_bypass_flag: u32,
    /// Whether the picture is cropped.
    pub frame_cropping_flag: u32,
    /// Whether the stream carries scaling lists.
    pub seq_scaling_matrix_present_flag: u32,
    /// Whether the stream carries video usability information.
    pub vui_parameters_present_flag: u32,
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
    pub profile_idc: u8,
    /// The level of the stream.
    pub level_idc: u8,
    /// The chroma format of the stream.
    pub chroma_format_idc: u8,
    /// The identifier of the set.
    pub seq_parameter_set_id: u8,
    /// The bit depth of the luma samples, less eight.
    pub bit_depth_luma_minus8: u8,
    /// The bit depth of the chroma samples, less eight.
    pub bit_depth_chroma_minus8: u8,
    /// The number of bits a picture number carries, less four.
    pub log2_max_frame_num_minus4: u8,
    /// The way the picture order count is derived.
    pub pic_order_cnt_type: u8,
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
    pub p_offset_for_ref_frame: [i32; 2],
    /// The scaling lists of the stream, or nothing.
    pub p_scaling_lists: *const StdVideoH264ScalingLists,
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
            p_offset_for_ref_frame: [0; 2],
            p_scaling_lists: std::ptr::null(),
        }
    }
}

/// The flags of an H.264 picture parameter set.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoH264PpsFlags {    /// Whether the picture uses eight by eight transforms.
    pub transform_8x8_mode_flag: u32,
    /// Whether the picture carries a redundant picture count.
    pub redundant_pic_cnt_present_flag: u32,
    /// Whether the picture is constrained to intra prediction.
    pub constrained_intra_pred_flag: u32,
    /// Whether the picture carries deblocking control.
    pub deblocking_filter_control_present_flag: u32,
    /// Whether the picture uses weighted prediction.
    pub weighted_pred_flag: u32,
    /// Whether the picture carries a bottom field order count.
    pub bottom_field_pic_order_in_frame_present_flag: u32,
    /// Whether the picture uses context coding.
    pub entropy_coding_mode_flag: u32,
    /// Whether the picture carries scaling lists.
    pub pic_scaling_matrix_present_flag: u32,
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
    pub weighted_bipred_idc: u8,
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
            p_scaling_lists: std::ptr::null(),
        }
    }
}

/// The flags of a decoded H.264 picture.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoDecodeH264PictureInfoFlags {
    /// Whether the picture is a field picture.
    pub field_pic_flag: u32,
    /// Whether the picture is an intra picture.
    pub is_intra: u32,
    /// Whether the picture is an instantaneous decoding refresh picture.
    pub idr_pic_flag: u32,
    /// Whether the picture is the bottom field.
    pub bottom_field_flag: u32,
    /// Whether the picture is a reference picture.
    pub is_reference: u32,
    /// Whether the picture is the second field of a complementary pair.
    pub complementary_field_pair: u32,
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
#[derive(Clone, Copy, Debug, Default)]
pub struct StdVideoDecodeH264ReferenceInfoFlags {
    /// Whether the reference is the top field.
    pub top_field_flag: u32,
    /// Whether the reference is the bottom field.
    pub bottom_field_flag: u32,
    /// Whether the reference is kept for a long time.
    pub used_for_long_term_reference: u32,
    /// Whether the reference does not exist.
    pub is_non_existing: u32,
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

    /// Whether the stream still holds bits.
    fn more(&self) -> bool {
        self.position < self.data.len() * 8
    }
}

/// The picture information an H.264 slice header carries.
#[derive(Clone, Copy, Debug, Default)]
pub struct H264SliceHeader {
    /// The identifier of the picture parameter set the slice uses.
    pub pic_parameter_set_id: u8,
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

/// The parameter sets of an H.264 stream.
#[derive(Clone, Debug, Default)]
pub struct H264ParameterSets {
    /// The sequence parameter sets of the stream.
    pub sequence: Vec<StdVideoH264SequenceParameterSet>,
    /// The picture parameter sets of the stream.
    pub picture: Vec<StdVideoH264PictureParameterSet>,
}

impl H264ParameterSets {
    /// The sequence parameter set with the given identifier.
    pub fn sequence(&self, id: u8) -> Option<&StdVideoH264SequenceParameterSet> {
        self.sequence.iter().find(|s| s.seq_parameter_set_id == id)
    }

    /// The picture parameter set with the given identifier.
    pub fn picture(&self, id: u8) -> Option<&StdVideoH264PictureParameterSet> {
        self.picture.iter().find(|p| p.pic_parameter_set_id == id)
    }
}

/// Read the sequence parameter set of an H.264 stream.
///
/// The unit is the raw byte sequence payload of the parameter set, without
/// its start code and without emulation prevention bytes.
pub fn parse_sequence_parameter_set(
    nal: &[u8],
) -> Result<StdVideoH264SequenceParameterSet, String> {
    let rbsp = unescape_rbsp(nal);
    let mut reader = BitReader::new(&rbsp);
    let mut set = StdVideoH264SequenceParameterSet::default();
    let profile_idc = reader.bits(8)? as u8;
    let constraints = reader.bits(8)?;
    set.profile_idc = profile_idc;
    set.flags.constraint_set0_flag = u32::from(constraints & 0x80 != 0);
    set.flags.constraint_set1_flag = u32::from(constraints & 0x40 != 0);
    set.flags.constraint_set2_flag = u32::from(constraints & 0x20 != 0);
    set.flags.constraint_set3_flag = u32::from(constraints & 0x10 != 0);
    set.flags.constraint_set4_flag = u32::from(constraints & 0x08 != 0);
    set.flags.constraint_set5_flag = u32::from(constraints & 0x04 != 0);
    set.level_idc = reader.bits(8)? as u8;
    set.seq_parameter_set_id = reader.unsigned()? as u8;

    let high_profile = matches!(
        profile_idc,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
    );
    if high_profile {
        set.chroma_format_idc = reader.unsigned()? as u8;
        if set.chroma_format_idc == 3 {
            set.flags.separate_colour_plane_flag = u32::from(reader.flag()?);
        } else {
            set.flags.separate_colour_plane_flag = 0;
        }
        set.bit_depth_luma_minus8 = reader.unsigned()? as u8;
        set.bit_depth_chroma_minus8 = reader.unsigned()? as u8;
        set.flags.qpprime_y_zero_transform_bypass_flag = u32::from(reader.flag()?);
        set.flags.seq_scaling_matrix_present_flag = u32::from(reader.flag()?);
        if set.flags.seq_scaling_matrix_present_flag != 0 {
            skip_scaling_lists(&mut reader, set.chroma_format_idc)?;
        }
    } else {
        set.chroma_format_idc = 1;
    }

    set.log2_max_frame_num_minus4 = reader.unsigned()? as u8;
    set.pic_order_cnt_type = reader.unsigned()? as u8;
    match set.pic_order_cnt_type {
        0 => {
            set.log2_max_pic_order_cnt_lsb_minus4 = reader.unsigned()? as u8;
        }
        1 => {
            set.flags.delta_pic_order_always_zero_flag = u32::from(reader.flag()?);
            set.offset_for_non_ref_pic = reader.signed()?;
            set.offset_for_top_to_bottom_field = reader.signed()?;
            let count = reader.unsigned()?;
            set.num_ref_frames_in_pic_order_cnt_cycle = count as u8;
            for index in 0..count {
                let offset = reader.signed()?;
                if (index as usize) < set.p_offset_for_ref_frame.len() {
                    set.p_offset_for_ref_frame[index as usize] = offset;
                }
            }
        }
        _ => {}
    }
    set.max_num_ref_frames = reader.unsigned()? as u8;
    set.flags.gaps_in_frame_num_value_allowed_flag = u32::from(reader.flag()?);
    set.pic_width_in_mbs_minus1 = reader.unsigned()?;
    set.pic_height_in_map_units_minus1 = reader.unsigned()?;
    set.flags.frame_mbs_only_flag = u32::from(reader.flag()?);
    if set.flags.frame_mbs_only_flag == 0 {
        set.flags.mb_adaptive_frame_field_flag = u32::from(reader.flag()?);
    }
    set.flags.direct_8x8_inference_flag = u32::from(reader.flag()?);
    set.flags.frame_cropping_flag = u32::from(reader.flag()?);
    if set.flags.frame_cropping_flag != 0 {
        set.frame_crop_left_offset = reader.unsigned()?;
        set.frame_crop_right_offset = reader.unsigned()?;
        set.frame_crop_top_offset = reader.unsigned()?;
        set.frame_crop_bottom_offset = reader.unsigned()?;
    }
    set.flags.vui_parameters_present_flag = u32::from(reader.flag()?);
    Ok(set)
}

/// Skip the scaling lists a high profile stream may carry.
fn skip_scaling_lists(reader: &mut BitReader<'_>, chroma_format_idc: u8) -> Result<(), String> {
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
    set.flags.entropy_coding_mode_flag = u32::from(reader.flag()?);
    set.flags.bottom_field_pic_order_in_frame_present_flag = u32::from(reader.flag()?);
    let slice_groups = reader.unsigned()?;
    if slice_groups > 0 {
        let map_type = reader.unsigned()?;
        match map_type {
            0 => {
                for _ in 0..slice_groups {
                    let _run_length = reader.unsigned()?;
                }
            }
            2 => {
                let _top_left = reader.unsigned()?;
                let _bottom_right = reader.unsigned()?;
            }
            3 | 4 | 5 => {
                let _direction = reader.flag()?;
                let _rate = reader.unsigned()?;
            }
            6 => {
                let units = reader.unsigned()?;
                for _ in 0..(units + 1) {
                    let _group = reader.unsigned()?;
                }
            }
            _ => return Err("Invalid H.264 slice group map type".into()),
        }
    }
    set.num_ref_idx_l0_default_active_minus1 = reader.unsigned()? as u8;
    set.num_ref_idx_l1_default_active_minus1 = reader.unsigned()? as u8;
    set.flags.weighted_pred_flag = u32::from(reader.flag()?);
    set.weighted_bipred_idc = reader.bits(2)? as u8;
    set.pic_init_qp_minus26 = reader.signed()? as i8;
    set.pic_init_qs_minus26 = reader.signed()? as i8;
    set.chroma_qp_index_offset = reader.signed()? as i8;
    set.second_chroma_qp_index_offset = set.chroma_qp_index_offset;
    set.flags.deblocking_filter_control_present_flag = u32::from(reader.flag()?);
    set.flags.constrained_intra_pred_flag = u32::from(reader.flag()?);
    set.flags.redundant_pic_cnt_present_flag = u32::from(reader.flag()?);
    if reader.more() {
        set.flags.transform_8x8_mode_flag = u32::from(reader.flag()?);
        set.flags.pic_scaling_matrix_present_flag = u32::from(reader.flag()?);
        if set.flags.pic_scaling_matrix_present_flag != 0 {
            let count = if sequence.chroma_format_idc != 3 { 6 } else { 12 };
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
    }
    Ok(set)
}

/// Read the header of an H.264 slice.
pub fn parse_slice_header(
    nal: &[u8],
    sequence: &StdVideoH264SequenceParameterSet,
    picture: &StdVideoH264PictureParameterSet,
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
    if header.pic_parameter_set_id != picture.pic_parameter_set_id {
        return Err("H.264 slice uses another picture parameter set".into());
    }
    header.frame_num = reader.bits(u32::from(sequence.log2_max_frame_num_minus4) + 4)? as u16;
    if sequence.flags.frame_mbs_only_flag == 0 {
        header.field_pic_flag = reader.flag()?;
        if header.field_pic_flag {
            header.bottom_field_flag = reader.flag()?;
        }
    }
    if header.idr_pic_flag {
        header.idr_pic_id = reader.unsigned()? as u16;
    }
    match sequence.pic_order_cnt_type {
        0 => {
            let lsb = reader.bits(u32::from(sequence.log2_max_pic_order_cnt_lsb_minus4) + 4)? as i32;
            let top = 2 * i32::from(header.frame_num) + lsb;
            header.pic_order_cnt = [top, top + 1];
        }
        1 => {
            let mut delta = [0i32; 2];
            if sequence.flags.delta_pic_order_always_zero_flag == 0 {
                delta[0] = reader.signed()?;
                delta[1] = reader.signed()?;
            }
            let top = 2 * i32::from(header.frame_num) + delta[0];
            header.pic_order_cnt = [top, top + delta[1]];
        }
        _ => {
            let top = 2 * i32::from(header.frame_num);
            header.pic_order_cnt = [top, top + 1];
        }
    }
    Ok(header)
}

/// Read the parameter sets of an H.264 access unit.
///
/// The units are the raw byte sequence payloads of the parameter sets, the
/// sequence sets first and the picture sets after them.
pub fn parse_parameter_sets(units: &[&[u8]]) -> Result<H264ParameterSets, String> {
    let mut sets = H264ParameterSets::default();
    for unit in units {
        if unit.is_empty() {
            continue;
        }
        match unit[0] & 0x1F {
            7 => sets
                .sequence
                .push(parse_sequence_parameter_set(&unit[1..])?),
            8 => {
                let sequence = sets
                    .sequence
                    .first()
                    .copied()
                    .unwrap_or_default();
                sets
                    .picture
                    .push(parse_picture_parameter_set(&unit[1..], &sequence)?);
            }
            _ => {}
        }
    }
    Ok(sets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h264_annexb::build_vaapi_h264_sps_annex_b;
    use std::mem::{align_of, size_of};

    #[test]
    fn the_h264_video_standard_layouts_match_the_specification() {
        assert_eq!(size_of::<StdVideoH264SpsFlags>(), 64);
        assert_eq!(size_of::<StdVideoH264PpsFlags>(), 32);
        assert_eq!(size_of::<StdVideoDecodeH264PictureInfo>(), 40);
        assert_eq!(size_of::<StdVideoDecodeH264ReferenceInfo>(), 28);
        assert_eq!(align_of::<StdVideoH264SequenceParameterSet>(), 8);
    }

    #[test]
    fn a_sequence_parameter_set_reports_the_picture_size_and_rate() {
        let mut annex_b = build_vaapi_h264_sps_annex_b(1920, 1080, 25);
        annex_b.extend_from_slice(&crate::h264_annexb::build_vaapi_h264_pps_annex_b(26));
        let units = crate::h264_annexb::split_annex_b_nalus(&annex_b);
        let sets = parse_parameter_sets(&units).expect("The parameter sets parse");
        let sequence = sets.sequence(0).expect("The sequence parameter set is found");
        assert_eq!(sequence.profile_idc, 77);
        assert_eq!(sequence.chroma_format_idc, 1);
        assert_eq!(sequence.pic_width_in_mbs_minus1, 119);
        assert_eq!(sequence.pic_height_in_map_units_minus1, 67);
        assert_eq!(sequence.flags.frame_mbs_only_flag, 1);
        assert_eq!(sequence.pic_order_cnt_type, 2);
        assert_eq!(sequence.max_num_ref_frames, 1);
        let picture = sets.picture(0).expect("The picture parameter set is found");
        assert_eq!(picture.seq_parameter_set_id, 0);
        assert_eq!(picture.pic_parameter_set_id, 0);
        assert_eq!(picture.flags.entropy_coding_mode_flag, 1);
        assert_eq!(picture.pic_init_qp_minus26, 0);
    }

    #[test]
    fn the_picture_order_count_of_a_slice_follows_its_number() {
        let mut annex_b = build_vaapi_h264_sps_annex_b(640, 480, 25);
        annex_b.extend_from_slice(&crate::h264_annexb::build_vaapi_h264_pps_annex_b(26));
        let units = crate::h264_annexb::split_annex_b_nalus(&annex_b);
        let sets = parse_parameter_sets(&units).expect("The parameter sets parse");
        let sequence = sets.sequence(0).expect("The sequence parameter set is found");
        let picture = sets.picture(0).expect("The picture parameter set is found");
        let mut writer = crate::h264_annexb::RbspWriter::new();
        writer.write_ue(0); // first_mb_in_slice
        writer.write_ue(7); // slice_type, every slice of the picture is intra
        writer.write_ue(0); // pic_parameter_set_id
        writer.write_bits(3, 4); // frame_num
        writer.write_ue(0); // idr_pic_id
        let mut slice = vec![0x65u8];
        slice.extend_from_slice(&writer.finish_rbsp());
        let header = parse_slice_header(&slice, sequence, picture).expect("The slice header parses");
        assert!(header.is_intra);
        assert!(header.idr_pic_flag);
        assert!(header.is_reference);
        assert_eq!(header.frame_num, 3);
        assert_eq!(header.pic_order_cnt[0], 6);
        assert_eq!(header.pic_order_cnt[1], 7);
    }
}
