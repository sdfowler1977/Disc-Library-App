//! HEVC and AV1 bitstream headers: parameter sets, configuration records and
//! colour signalling.
//!
//! Two families of picture coder are described here, both read from bytes held
//! in memory:
//!
//! - HEVC, whose parameter sets travel as network abstraction layer units and
//!   are framed for a container by a decoder configuration record;
//! - AV1, whose parameter set travels as an open bitstream unit and is framed
//!   for a container by a codec configuration record.
//!
//! The module also checks an encoded stream against the picture settings it was
//! asked for, which is what an encoder's output needs before it is kept.
//!
//! On top of the headers it carries the two picture coders themselves: an
//! intra-only HEVC encoder and decoder and an intra-only AV1 encoder and
//! decoder, sharing the CABAC engine of the H.264 pipeline, one intra
//! prediction core and one transform core.

use std::fmt;

use crate::media_pipeline::h264_cabac::{CabacCtx, CabacDecoder, CabacEncoder};

// ---------------------------------------------------------------------------
// Reading bit packed fields
// ---------------------------------------------------------------------------

/// A cursor over the bit packed fields of a header.
struct Bits<'a> {
    data: &'a [u8],
    position: usize,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Bits { data, position: 0 }
    }

    /// Read `count` bits, most significant first.
    fn u(&mut self, count: usize) -> Result<u32, String> {
        if count > 32 {
            return Err(format!("a field of {count} bits is too wide to read"));
        }
        let mut value = 0u32;
        for _ in 0..count {
            let byte = *self
                .data
                .get(self.position / 8)
                .ok_or_else(|| "the header ends inside a field".to_string())?;
            let bit = (byte >> (7 - self.position % 8)) & 1;
            value = (value << 1) | u32::from(bit);
            self.position += 1;
        }
        Ok(value)
    }

    /// Read `count` bits into a wide field, most significant first.
    fn wide(&mut self, count: usize) -> Result<u64, String> {
        if count > 64 {
            return Err(format!("a field of {count} bits is too wide to read"));
        }
        let mut value = 0u64;
        for _ in 0..count {
            let byte = *self
                .data
                .get(self.position / 8)
                .ok_or_else(|| "the header ends inside a field".to_string())?;
            let bit = (byte >> (7 - self.position % 8)) & 1;
            value = (value << 1) | u64::from(bit);
            self.position += 1;
        }
        Ok(value)
    }

    /// Read an exponential code.
    fn ue(&mut self) -> Result<u32, String> {        let mut zeros = 0usize;
        loop {
            if self.u(1)? == 1 {
                break;
            }
            zeros += 1;
            if zeros >= 32 {
                return Err("the exponential code is longer than its field allows".to_string());
            }
        }
        if zeros == 0 {
            return Ok(0);
        }
        let rest = self.u(zeros)?;
        Ok((1u32 << zeros) - 1 + rest)
    }

    /// Read a signed exponential code.
    fn se(&mut self) -> Result<i32, String> {
        let code = self.ue()?;
        let magnitude = ((code + 1) / 2) as i32;
        if code % 2 == 1 {
            Ok(magnitude)
        } else {
            Ok(-magnitude)
        }
    }

    /// Whether any payload bit follows the current position.
    fn more_rbsp_data(&self) -> bool {
        let last = self.data.len() * 8;
        if self.position >= last {
            return false;
        }
        let mut end = last;
        while end > 0 {
            end -= 1;
            if (self.data[end / 8] >> (7 - end % 8)) & 1 == 1 {
                break;
            }
        }
        self.position < end
    }
}

// ---------------------------------------------------------------------------
// Payload framing
// ---------------------------------------------------------------------------

/// Remove the bytes that keep a start code from appearing inside a payload.
pub fn remove_emulation_prevention(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut zeros = 0usize;
    for &byte in data {
        if zeros >= 2 && byte == 0x03 {
            zeros = 0;
            continue;
        }
        if byte == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
        out.push(byte);
    }
    out
}

/// Insert the bytes that keep a start code from appearing inside a payload.
pub fn insert_emulation_prevention(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + data.len() / 32 + 3);
    let mut zeros = 0usize;
    for &byte in data {
        if zeros >= 2 && byte <= 0x03 {
            out.push(0x03);
            zeros = 0;
        }
        if byte == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
        out.push(byte);
    }
    out
}

/// The number of payload bytes that precede the trailing bits of a payload.
fn rbsp_payload_length(data: &[u8]) -> usize {
    for index in (0..data.len()).rev() {
        if data[index] != 0 {
            let lowest = data[index].trailing_zeros() as usize;
            return (index * 8 + 14 - lowest) / 8;
        }
    }
    data.len()
}

/// Read a variable length unsigned number.
fn read_leb128(data: &[u8]) -> Result<(u64, usize), String> {
    let mut value = 0u64;
    let mut shift = 0u32;
    for (index, &byte) in data.iter().enumerate() {
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok((value, index + 1));
        }
        shift += 7;
        if shift > 63 {
            return Err("the size field is longer than its field allows".to_string());
        }
    }
    Err("the size field ends without a value".to_string())
}

// ---------------------------------------------------------------------------
// HEVC
// ---------------------------------------------------------------------------

/// The unit type of a video parameter set.
pub const VIDEO_PARAMETER_SET: u8 = 32;
/// The unit type of a sequence parameter set.
pub const SEQUENCE_PARAMETER_SET: u8 = 33;
/// The unit type of a picture parameter set.
pub const PICTURE_PARAMETER_SET: u8 = 34;
/// The unit type of a unit that carries supplemental information before a picture.
pub const PREFIX_SUPPLEMENTAL_INFORMATION: u8 = 39;
/// The unit type of a unit that carries supplemental information after a picture.
pub const SUFFIX_SUPPLEMENTAL_INFORMATION: u8 = 40;

/// The payload type that carries the mastering display colour volume.
pub const PAYLOAD_MASTERING_DISPLAY: u8 = 137;
/// The payload type that carries the content light level.
pub const PAYLOAD_CONTENT_LIGHT_LEVEL: u8 = 144;

/// The header that opens every HEVC network abstraction layer unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NalHeader {
    /// The type of the unit.
    pub unit_type: u8,
    /// The layer the unit belongs to.
    pub layer_id: u8,
    /// The temporal identifier of the unit.
    pub temporal_id: u8,
}

/// Read the header of a network abstraction layer unit.
pub fn parse_nal_header(bytes: &[u8]) -> Result<NalHeader, String> {
    if bytes.len() < 2 {
        return Err("a unit header needs two bytes".to_string());
    }
    if bytes[0] & 0x80 != 0 {
        return Err("the forbidden bit of the unit header is set".to_string());
    }
    let unit_type = (bytes[0] >> 1) & 0x3f;
    let layer_id = ((bytes[0] & 0x01) << 5) | (bytes[1] >> 3);
    let temporal_id = (bytes[1] & 0x07)
        .checked_sub(1)
        .ok_or_else(|| "the temporal identifier of the unit is zero".to_string())?;
    Ok(NalHeader { unit_type, layer_id, temporal_id })
}

/// The profile, tier and level a parameter set carries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProfileTierLevel {
    /// The space the profile is defined in.
    pub profile_space: u8,
    /// The tier of the level.
    pub tier_flag: u8,
    /// The identifier of the profile.
    pub profile_idc: u8,
    /// The profiles the picture is compatible with.
    pub compatibility_flags: u32,
    /// The constraints the profile imposes.
    pub constraint_flags: u64,
    /// The identifier of the level.
    pub level_idc: u8,
}

impl ProfileTierLevel {
    /// The name of the profile.
    pub fn profile_name(&self) -> &'static str {
        match self.profile_idc {
            1 => "main",
            2 => "main-10",
            3 => "main-still-picture",
            4 => "range-extensions",
            5 => "high-throughput-screen-picture",
            6 => "multiview",
            7 => "scalable",
            8 => "three-dimensional",
            _ => "unregistered",
        }
    }

    /// The name of the level, such as "5.1".
    pub fn level_name(&self) -> String {
        let major = self.level_idc / 30;
        let minor = (self.level_idc % 30) / 3;
        format!("{major}.{minor}")
    }
}

/// The colour description a picture carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColourDescription {
    /// The colour primaries of the picture.
    pub primaries: u8,
    /// The transfer characteristics of the picture.
    pub transfer_characteristics: u8,
    /// The matrix coefficients of the picture.
    pub matrix_coefficients: u8,
    /// Whether the picture covers the full range of its signal.
    pub full_range: bool,
}

impl Default for ColourDescription {
    /// A picture that says nothing about its colour carries the values the
    /// standards set aside for an unspecified description.
    fn default() -> Self {
        ColourDescription {
            primaries: 2,
            transfer_characteristics: 2,
            matrix_coefficients: 2,
            full_range: false,
        }
    }
}

impl ColourDescription {
    /// The name of the primaries.
    pub fn primaries_name(&self) -> &'static str {
        match self.primaries {
            1 => "bt709",
            4 => "bt470m",
            5 => "bt470bg",
            6 => "bt601",
            9 => "bt2020",
            10 => "bt2020-constant",
            11 => "smpte-431",
            12 => "smpte-432",
            22 => "jedec-p22",
            _ => "unspecified",
        }
    }

    /// The name of the transfer characteristics.
    pub fn transfer_name(&self) -> &'static str {
        match self.transfer_characteristics {
            1 => "bt709",
            8 => "linear",
            13 => "srgb",
            14 => "bt2020-10",
            15 => "bt2020-12",
            16 => "st2084",
            17 => "st428",
            18 => "hlg",
            19 => "bt2100-pq",
            20 => "bt2100-hlg",
            21 => "bt2100-linear",
            _ => "unspecified",
        }
    }

    /// The name of the matrix coefficients.
    pub fn matrix_name(&self) -> &'static str {
        match self.matrix_coefficients {
            0 => "identity",
            1 => "bt709",
            5 => "bt601",
            6 => "bt601",
            8 => "ycgco",
            9 => "bt2020",
            10 => "bt2020-constant",
            _ => "unspecified",
        }
    }

    /// Whether the picture is described in the wide colour space.
    pub fn is_bt2020(&self) -> bool {
        self.primaries == 9 || self.matrix_coefficients == 9 || self.matrix_coefficients == 10
    }

    /// Whether the picture is described with a high dynamic range transfer.
    pub fn is_high_dynamic_range(&self) -> bool {
        matches!(self.transfer_characteristics, 16 | 18 | 19 | 20)
    }
}

/// The window a sequence parameter set crops from its picture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConformanceWindow {
    /// The columns removed from the left of the picture.
    pub left: u32,
    /// The columns removed from the right of the picture.
    pub right: u32,
    /// The rows removed from the top of the picture.
    pub top: u32,
    /// The rows removed from the bottom of the picture.
    pub bottom: u32,
}

impl ConformanceWindow {
    /// The size of the picture once the window is applied.
    pub fn cropped_size(&self, width: u32, height: u32) -> (u32, u32) {
        let horizontal = self.left.saturating_add(self.right);
        let vertical = self.top.saturating_add(self.bottom);
        (width.saturating_sub(horizontal), height.saturating_sub(vertical))
    }
}

/// The fields of a video parameter set that describe a layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoParameterSet {
    /// The identifier of the set.
    pub id: u32,
    /// The number of layers the picture has.
    pub max_layers: u32,
    /// The number of temporal layers the picture has.
    pub max_sub_layers: u32,
    /// Whether the temporal identifiers of the layers are nested.
    pub temporal_id_nesting: bool,
    /// The profile, tier and level of the picture.
    pub profile_tier_level: ProfileTierLevel,
    /// The highest layer identifier the picture uses.
    pub max_layer_id: u32,
    /// The number of layer sets the picture describes.
    pub layer_sets: u32,
}

/// The fields of a sequence parameter set that describe the picture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SequenceParameterSet {
    /// The identifier of the set.
    pub id: u32,
    /// The profile, tier and level of the picture.
    pub profile_tier_level: ProfileTierLevel,
    /// The chroma format of the picture: 0 for monochrome, 1 for 4:2:0, 2 for
    /// 4:2:2 and 3 for 4:4:4.
    pub chroma_format_idc: u32,
    /// Whether the picture keeps its colour planes apart.
    pub separate_colour_plane: bool,
    /// The width of the picture in luma samples.
    pub width: u32,
    /// The height of the picture in luma samples.
    pub height: u32,
    /// The window cropped from the picture.
    pub conformance_window: Option<ConformanceWindow>,
    /// The bit depth of the luma samples.
    pub bit_depth_luma: u32,
    /// The bit depth of the chroma samples.
    pub bit_depth_chroma: u32,
    /// The colour description of the picture.
    pub colour: Option<ColourDescription>,
}

impl SequenceParameterSet {
    /// The size of the picture once the conformance window is applied.
    pub fn display_size(&self) -> (u32, u32) {
        match &self.conformance_window {
            Some(window) => window.cropped_size(self.width, self.height),
            None => (self.width, self.height),
        }
    }

    /// Whether the picture is a high dynamic range picture in the wide colour
    /// space.
    pub fn is_high_dynamic_range(&self) -> bool {
        self.bit_depth_luma >= 10
            && self.colour.map(|colour| colour.is_high_dynamic_range()).unwrap_or(false)
    }
}

/// The fields of a picture parameter set that describe a picture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PictureParameterSet {
    /// The identifier of the set.
    pub id: u32,
    /// The identifier of the sequence parameter set the picture uses.
    pub sequence_parameter_set_id: u32,
    /// Whether the picture depends on the segment of the picture before it.
    pub dependent_slice_segments_enabled: bool,
    /// Whether the picture output flag is present in its slice headers.
    pub output_flag_present: bool,
    /// The number of extra bits its slice headers carry.
    pub extra_slice_header_bits: u32,
    /// Whether the sign of the residual samples is hidden.
    pub sign_data_hiding_enabled: bool,
    /// Whether the picture carries the initialisation values of its contexts.
    pub cabac_init_present: bool,
    /// The number of reference pictures of the first list that are used by default.
    pub num_ref_idx_l0_default_active_minus1: u32,
    /// The number of reference pictures of the second list that are used by default.
    pub num_ref_idx_l1_default_active_minus1: u32,
    /// The initial quantisation offset of the picture.
    pub init_qp_minus26: i32,
    /// Whether the picture is constrained to intra prediction.
    pub constrained_intra_pred: bool,
    /// Whether the transform skip mode is available.
    pub transform_skip_enabled: bool,
    /// Whether the quantisation offset of a coding unit may vary.
    pub cu_qp_delta_enabled: bool,
    /// The depth the quantisation offset of a coding unit varies at.
    pub diff_cu_qp_delta_depth: u32,
    /// The offset applied to the quantisation offset of the blue chroma samples.
    pub cb_qp_offset: i32,
    /// The offset applied to the quantisation offset of the red chroma samples.
    pub cr_qp_offset: i32,
}

/// The mastering display and light levels of a high dynamic range picture.
///
/// The display coordinates and the luminances are counted in units of one ten
/// thousandth, as the carrying payload sets out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HdrMetadata {
    /// The display primaries of the mastering display, as (x, y) pairs.
    pub display_primaries: [(u16, u16); 3],
    /// The white point of the mastering display.
    pub white_point: (u16, u16),
    /// The highest luminance the mastering display reaches.
    pub max_display_mastering_luminance: u32,
    /// The lowest luminance the mastering display reaches.
    pub min_display_mastering_luminance: u32,
    /// The highest content light level of the picture.
    pub max_content_light_level: u32,
    /// The highest average content light level of the picture.
    pub max_frame_average_light_level: u32,
}

impl HdrMetadata {
    /// The highest content light level of the picture, in the units the
    /// carrying payload counts them in.
    pub fn max_content_light_level_in_nits(&self) -> u32 {
        self.max_content_light_level / 10_000
    }
}

/// Read the profile, tier and level of a parameter set.
fn parse_profile_tier_level(
    bits: &mut Bits,
    max_sub_layers_minus1: u8,
    profile_present: bool,
) -> Result<ProfileTierLevel, String> {
    let mut profile_tier_level = ProfileTierLevel::default();
    if profile_present {
        profile_tier_level.profile_space = bits.u(2)? as u8;
        profile_tier_level.tier_flag = bits.u(1)? as u8;
        profile_tier_level.profile_idc = bits.u(5)? as u8;
        profile_tier_level.compatibility_flags = bits.u(32)?;
        profile_tier_level.constraint_flags = bits.wide(48)?;
    }
    profile_tier_level.level_idc = bits.u(8)? as u8;

    let mut sub_layer_profile_present = [false; 8];
    let mut sub_layer_level_present = [false; 8];
    for index in 0..max_sub_layers_minus1 as usize {
        sub_layer_profile_present[index] = bits.u(1)? == 1;
        sub_layer_level_present[index] = bits.u(1)? == 1;
    }
    if max_sub_layers_minus1 > 0 {
        for _ in 0..(8 - max_sub_layers_minus1 as usize) {
            bits.u(2)?;
        }
    }
    for index in 0..max_sub_layers_minus1 as usize {
        if sub_layer_profile_present[index] {
            bits.u(8)?;
            bits.u(32)?;
            bits.u(48)?;
        }
        if sub_layer_level_present[index] {
            bits.u(8)?;
        }
    }
    Ok(profile_tier_level)
}

/// Read the scaling list data of a sequence parameter set.
fn skip_scaling_list_data(bits: &mut Bits) -> Result<(), String> {
    for size_id in 0..4usize {
        let step = if size_id == 3 { 3 } else { 1 };
        let mut matrix_id = 0usize;
        while matrix_id < 6 {
            if bits.u(1)? == 0 {
                bits.ue()?;
            } else {
                if size_id > 1 {
                    bits.se()?;
                }
                let count = std::cmp::min(64usize, 1usize << (4 + (size_id << 1)));
                for _ in 0..count {
                    bits.se()?;
                }
            }
            matrix_id += step;
        }
    }
    Ok(())
}

/// Read the short term reference picture sets of a sequence parameter set.
fn skip_short_term_reference_sets(bits: &mut Bits, count: u32) -> Result<(), String> {
    let mut negative_counts: Vec<u32> = Vec::new();
    let mut positive_counts: Vec<u32> = Vec::new();
    for index in 0..count {
        let predicted = index != 0 && bits.u(1)? == 1;
        if predicted {
            let reference = (index - 1) as usize;
            let total = match negative_counts.get(reference) {
                Some(negative) => negative + positive_counts[reference],
                None => return Err("the predicted reference set is not known".to_string()),
            };
            bits.u(1)?;
            bits.ue()?;
            for _ in 0..=total {
                if bits.u(1)? == 0 {
                    bits.u(1)?;
                }
            }
            negative_counts.push(0);
            positive_counts.push(0);
        } else {
            let negative = bits.ue()?;
            let positive = bits.ue()?;
            for _ in 0..negative {
                bits.ue()?;
                bits.u(1)?;
            }
            for _ in 0..positive {
                bits.ue()?;
                bits.u(1)?;
            }
            negative_counts.push(negative);
            positive_counts.push(positive);
        }
    }
    Ok(())
}

/// Read the video information of a sequence parameter set.
fn parse_video_information(bits: &mut Bits) -> Result<Option<ColourDescription>, String> {
    let aspect_ratio_present = bits.u(1)? == 1;
    if aspect_ratio_present {
        let aspect_ratio_idc = bits.u(8)?;
        if aspect_ratio_idc == 255 {
            bits.u(16)?;
            bits.u(16)?;
        }
    }
    if bits.u(1)? == 1 {
        bits.u(1)?;
    }
    if bits.u(1)? == 1 {
        bits.u(3)?;
        let full_range = bits.u(1)? == 1;
        if bits.u(1)? == 1 {
            let primaries = bits.u(8)? as u8;
            let transfer_characteristics = bits.u(8)? as u8;
            let matrix_coefficients = bits.u(8)? as u8;
            return Ok(Some(ColourDescription {
                primaries,
                transfer_characteristics,
                matrix_coefficients,
                full_range,
            }));
        }
    }
    Ok(None)
}

/// Read a video parameter set, up to the layer sets it describes.
pub fn parse_video_parameter_set(nal: &[u8]) -> Result<VideoParameterSet, String> {
    let header = parse_nal_header(nal)?;
    if header.unit_type != VIDEO_PARAMETER_SET {
        return Err("the unit is not a video parameter set".to_string());
    }
    let rbsp = remove_emulation_prevention(&nal[2..]);
    let mut bits = Bits::new(&rbsp);

    let id = bits.u(4)?;
    let _base_layer_internal = bits.u(1)?;
    let _base_layer_available = bits.u(1)?;
    let max_layers = bits.u(6)? + 1;
    let max_sub_layers = bits.u(3)? + 1;
    let temporal_id_nesting = bits.u(1)? == 1;
    bits.u(16)?;
    let profile_tier_level =
        parse_profile_tier_level(&mut bits, (max_sub_layers - 1) as u8, true)?;

    let ordering_present = bits.u(1)? == 1;
    let start = if ordering_present { 0 } else { max_sub_layers - 1 };
    for _ in start..max_sub_layers {
        bits.ue()?;
        bits.ue()?;
        bits.ue()?;
    }
    let max_layer_id = bits.u(6)?;
    let layer_sets = bits.ue()? + 1;
    for _ in 1..layer_sets {
        bits.u(1)?;
        for _ in 0..=max_layer_id {
            bits.u(1)?;
        }
    }

    Ok(VideoParameterSet {
        id,
        max_layers,
        max_sub_layers,
        temporal_id_nesting,
        profile_tier_level,
        max_layer_id,
        layer_sets,
    })
}

/// Read a sequence parameter set.
pub fn parse_sequence_parameter_set(nal: &[u8]) -> Result<SequenceParameterSet, String> {
    let header = parse_nal_header(nal)?;
    if header.unit_type != SEQUENCE_PARAMETER_SET {
        return Err("the unit is not a sequence parameter set".to_string());
    }
    let rbsp = remove_emulation_prevention(&nal[2..]);
    let mut bits = Bits::new(&rbsp);

    let _video_parameter_set_id = bits.u(4)?;
    let max_sub_layers_minus1 = bits.u(3)? as u8;
    let _temporal_id_nesting = bits.u(1)?;
    let profile_tier_level = parse_profile_tier_level(&mut bits, max_sub_layers_minus1, true)?;

    let id = bits.ue()?;
    let chroma_format_idc = bits.ue()?;
    let separate_colour_plane = if chroma_format_idc == 3 { bits.u(1)? == 1 } else { false };
    let width = bits.ue()?;
    let height = bits.ue()?;
    let conformance_window = if bits.u(1)? == 1 {
        Some(ConformanceWindow {
            left: bits.ue()?,
            right: bits.ue()?,
            top: bits.ue()?,
            bottom: bits.ue()?,
        })
    } else {
        None
    };
    let bit_depth_luma = bits.ue()? + 8;
    let bit_depth_chroma = bits.ue()? + 8;

    let log2_max_pic_order_cnt_lsb = bits.ue()? + 4;
    let ordering_present = bits.u(1)? == 1;
    let start = if ordering_present { 0 } else { max_sub_layers_minus1 };
    for _ in start..=max_sub_layers_minus1 {
        bits.ue()?;
        bits.ue()?;
        bits.ue()?;
    }

    bits.ue()?;
    bits.ue()?;
    bits.ue()?;
    bits.ue()?;
    bits.ue()?;
    bits.ue()?;

    if bits.u(1)? == 1 && bits.u(1)? == 1 {
        skip_scaling_list_data(&mut bits)?;
    }
    let _asymmetric_motion = bits.u(1)?;
    let _sample_adaptive_offset = bits.u(1)?;
    if bits.u(1)? == 1 {
        bits.u(4)?;
        bits.u(4)?;
        bits.ue()?;
        bits.ue()?;
        bits.u(1)?;
    }
    let short_term_sets = bits.ue()?;
    skip_short_term_reference_sets(&mut bits, short_term_sets)?;

    if bits.u(1)? == 1 {
        let long_term_pictures = bits.ue()?;
        for _ in 0..long_term_pictures {
            bits.u(log2_max_pic_order_cnt_lsb as usize)?;
            bits.u(1)?;
        }
    }
    let _temporal_mvp = bits.u(1)?;
    let _strong_intra_smoothing = bits.u(1)?;
    let colour = if bits.more_rbsp_data() && bits.u(1)? == 1 {
        parse_video_information(&mut bits)?
    } else {
        None
    };

    Ok(SequenceParameterSet {
        id,
        profile_tier_level,
        chroma_format_idc,
        separate_colour_plane,
        width,
        height,
        conformance_window,
        bit_depth_luma,
        bit_depth_chroma,
        colour,
    })
}

/// Read the header of a picture parameter set, up to the quantisation offsets
/// it carries.
pub fn parse_picture_parameter_set(nal: &[u8]) -> Result<PictureParameterSet, String> {
    let header = parse_nal_header(nal)?;
    if header.unit_type != PICTURE_PARAMETER_SET {
        return Err("the unit is not a picture parameter set".to_string());
    }
    let rbsp = remove_emulation_prevention(&nal[2..]);
    let mut bits = Bits::new(&rbsp);

    let id = bits.ue()?;
    let sequence_parameter_set_id = bits.ue()?;
    let dependent_slice_segments_enabled = bits.u(1)? == 1;
    let output_flag_present = bits.u(1)? == 1;
    let extra_slice_header_bits = bits.u(3)?;
    let sign_data_hiding_enabled = bits.u(1)? == 1;
    let cabac_init_present = bits.u(1)? == 1;
    let num_ref_idx_l0_default_active_minus1 = bits.ue()?;
    let num_ref_idx_l1_default_active_minus1 = bits.ue()?;
    let init_qp_minus26 = bits.se()?;
    let constrained_intra_pred = bits.u(1)? == 1;
    let transform_skip_enabled = bits.u(1)? == 1;
    let cu_qp_delta_enabled = bits.u(1)? == 1;
    let diff_cu_qp_delta_depth = if cu_qp_delta_enabled { bits.ue()? } else { 0 };
    let cb_qp_offset = bits.se()?;
    let cr_qp_offset = bits.se()?;

    Ok(PictureParameterSet {
        id,
        sequence_parameter_set_id,
        dependent_slice_segments_enabled,
        output_flag_present,
        extra_slice_header_bits,
        sign_data_hiding_enabled,
        cabac_init_present,
        num_ref_idx_l0_default_active_minus1,
        num_ref_idx_l1_default_active_minus1,
        init_qp_minus26,
        constrained_intra_pred,
        transform_skip_enabled,
        cu_qp_delta_enabled,
        diff_cu_qp_delta_depth,
        cb_qp_offset,
        cr_qp_offset,
    })
}

fn parse_itu_h265_sei_messages(rbsp: &[u8]) -> Result<(HdrMetadata, bool), String> {
    let mut metadata = HdrMetadata::default();
    let mut found = false;
    let mut offset = 0usize;
    while offset < rbsp.len() {
        let mut payload_type = 0u32;
        while offset < rbsp.len() && rbsp[offset] == 0xff {
            payload_type = payload_type.saturating_add(255);
            offset += 1;
        }
        if offset >= rbsp.len() {
            return Err("the supplemental unit ends inside a payload type".to_string());
        }
        payload_type = payload_type.saturating_add(u32::from(rbsp[offset]));
        offset += 1;

        let mut payload_size = 0usize;
        while offset < rbsp.len() && rbsp[offset] == 0xff {
            payload_size = payload_size.saturating_add(255);
            offset += 1;
        }
        if offset >= rbsp.len() {
            return Err("the supplemental unit ends inside a payload size".to_string());
        }
        payload_size = payload_size.saturating_add(usize::from(rbsp[offset]));
        offset += 1;

        if offset + payload_size > rbsp.len() {
            return Err("the supplemental unit ends inside a payload".to_string());
        }
        let payload = &rbsp[offset..offset + payload_size];
        offset += payload_size;

        if payload_type == u32::from(PAYLOAD_MASTERING_DISPLAY) {
            if payload.len() != 24 {
                return Err("the mastering display payload is not 24 bytes".to_string());
            }
            for index in 0..3 {
                let x = u16::from_be_bytes([payload[index * 4], payload[index * 4 + 1]]);
                let y = u16::from_be_bytes([payload[index * 4 + 2], payload[index * 4 + 3]]);
                metadata.display_primaries[index] = (x, y);
            }
            metadata.white_point = (
                u16::from_be_bytes([payload[12], payload[13]]),
                u16::from_be_bytes([payload[14], payload[15]]),
            );
            metadata.max_display_mastering_luminance =
                u32::from_be_bytes([payload[16], payload[17], payload[18], payload[19]]);
            metadata.min_display_mastering_luminance =
                u32::from_be_bytes([payload[20], payload[21], payload[22], payload[23]]);
            found = true;
        } else if payload_type == u32::from(PAYLOAD_CONTENT_LIGHT_LEVEL) {
            if payload.len() != 4 {
                return Err("the content light level payload is not 4 bytes".to_string());
            }
            let max_cll = u16::from_be_bytes([payload[0], payload[1]]);
            let max_fall = u16::from_be_bytes([payload[2], payload[3]]);
            metadata.max_content_light_level = u32::from(max_cll).saturating_mul(10_000);
            metadata.max_frame_average_light_level = u32::from(max_fall).saturating_mul(10_000);
            found = true;
        }
    }
    Ok((metadata, found))
}

/// Read the high dynamic range information a supplemental unit carries.
pub fn parse_supplemental_information(nal: &[u8]) -> Result<HdrMetadata, String> {
    let header = parse_nal_header(nal)?;
    if header.unit_type != PREFIX_SUPPLEMENTAL_INFORMATION
        && header.unit_type != SUFFIX_SUPPLEMENTAL_INFORMATION
    {
        return Err("the unit does not carry supplemental information".to_string());
    }
    let rbsp = remove_emulation_prevention(&nal[2..]);
    let payload_area = rbsp_payload_length(&rbsp);
    if payload_area == 0 {
        return Err("the supplemental unit carries no high dynamic range information".to_string());
    }
    if let Ok((metadata, true)) = parse_itu_h265_sei_messages(&rbsp[..payload_area]) {
        return Ok(metadata);
    }

    let mut metadata = HdrMetadata::default();
    let mut found = false;
    let mut offset = 0usize;
    while offset < payload_area {
        let payload_type = rbsp[offset];
        offset += 1;
        let payload_size = if payload_type == 0 {
            0
        } else if payload_type < 128 {
            if offset + 2 > payload_area {
                return Err("the supplemental unit ends inside a payload size".to_string());
            }
            let size = u16::from_be_bytes([rbsp[offset], rbsp[offset + 1]]) as usize;
            offset += 2;
            size
        } else {
            if offset + 4 > payload_area {
                return Err("the supplemental unit ends inside a payload size".to_string());
            }
            let size = u32::from_be_bytes([
                rbsp[offset],
                rbsp[offset + 1],
                rbsp[offset + 2],
                rbsp[offset + 3],
            ]) as usize;
            offset += 4;
            size
        };
        if offset + payload_size > payload_area {
            return Err("the supplemental unit ends inside a payload".to_string());
        }
        let payload = &rbsp[offset..offset + payload_size];
        offset += payload_size;

        match payload_type {
            PAYLOAD_MASTERING_DISPLAY => {
                if payload.len() < 24 {
                    return Err("the mastering display payload is too short".to_string());
                }
                for index in 0..3 {
                    let x = u16::from_be_bytes([payload[index * 4], payload[index * 4 + 1]]);
                    let y = u16::from_be_bytes([payload[index * 4 + 2], payload[index * 4 + 3]]);
                    metadata.display_primaries[index] = (x, y);
                }
                metadata.white_point = (
                    u16::from_be_bytes([payload[12], payload[13]]),
                    u16::from_be_bytes([payload[14], payload[15]]),
                );
                metadata.max_display_mastering_luminance = u32::from_be_bytes([
                    payload[16],
                    payload[17],
                    payload[18],
                    payload[19],
                ]);
                metadata.min_display_mastering_luminance = u32::from_be_bytes([
                    payload[20],
                    payload[21],
                    payload[22],
                    payload[23],
                ]);
                found = true;
            }
            PAYLOAD_CONTENT_LIGHT_LEVEL => {
                if payload.len() < 8 {
                    return Err("the content light level payload is too short".to_string());
                }
                metadata.max_content_light_level =
                    u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                metadata.max_frame_average_light_level =
                    u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
                found = true;
            }
            _ => {}
        }
    }
    if !found {
        return Err("the supplemental unit carries no high dynamic range information".to_string());
    }
    Ok(metadata)
}

// ---------------------------------------------------------------------------
// HEVC configuration records
// ---------------------------------------------------------------------------

/// One array of parameter sets inside a decoder configuration record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NalArray {
    /// The type of the units the array holds.
    pub unit_type: u8,
    /// Whether the array holds every unit of that type.
    pub complete: bool,
    /// The units themselves.
    pub units: Vec<Vec<u8>>,
}

/// A decoder configuration record for an HEVC stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HevcConfiguration {
    /// The profile, tier and level of the picture.
    pub profile_tier_level: ProfileTierLevel,
    /// The smallest number of spatial segments a picture is split into.
    pub min_spatial_segmentation_idc: u16,
    /// The parallelism the picture was coded with.
    pub parallelism_type: u8,
    /// The chroma format of the picture.
    pub chroma_format: u8,
    /// The bit depth of the luma samples.
    pub bit_depth_luma: u8,
    /// The bit depth of the chroma samples.
    pub bit_depth_chroma: u8,
    /// The average frame rate of the picture.
    pub average_frame_rate: u16,
    /// Whether the frame rate of the picture is constant.
    pub constant_frame_rate: u8,
    /// The number of temporal layers of the picture.
    pub temporal_layers: u8,
    /// Whether the temporal identifiers of the layers are nested.
    pub temporal_id_nested: bool,
    /// The size of the length field in front of each unit, in bytes.
    pub nal_length_size: u8,
    /// The parameter sets the record carries.
    pub arrays: Vec<NalArray>,
}

/// A writer over the bit packed fields of a record.
struct RecordBits {
    bytes: Vec<u8>,
    position: usize,
}

impl RecordBits {
    fn new() -> Self {
        RecordBits { bytes: Vec::new(), position: 0 }
    }

    fn u(&mut self, count: usize, value: u64) {
        for index in (0..count).rev() {
            let bit = ((value >> index) & 1) as u8;
            if self.position % 8 == 0 {
                self.bytes.push(0);
            }
            let last = self.bytes.len() - 1;
            self.bytes[last] |= bit << (7 - self.position % 8);
            self.position += 1;
        }
    }

    fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

/// Build the bytes of a decoder configuration record.
pub fn build_hvcc(configuration: &HevcConfiguration) -> Vec<u8> {
    let mut bits = RecordBits::new();
    bits.u(8, 1);
    bits.u(2, u64::from(configuration.profile_tier_level.profile_space));
    bits.u(1, u64::from(configuration.profile_tier_level.tier_flag));
    bits.u(5, u64::from(configuration.profile_tier_level.profile_idc));
    bits.u(32, u64::from(configuration.profile_tier_level.compatibility_flags));
    bits.u(48, configuration.profile_tier_level.constraint_flags);
    bits.u(8, u64::from(configuration.profile_tier_level.level_idc));
    bits.u(4, 0b1111);
    bits.u(12, u64::from(configuration.min_spatial_segmentation_idc));
    bits.u(6, 0b111111);
    bits.u(2, u64::from(configuration.parallelism_type));
    bits.u(6, 0b111111);
    bits.u(2, u64::from(configuration.chroma_format));
    bits.u(5, 0b11111);
    bits.u(3, u64::from(configuration.bit_depth_luma.saturating_sub(8)));
    bits.u(5, 0b11111);
    bits.u(3, u64::from(configuration.bit_depth_chroma.saturating_sub(8)));
    bits.u(16, u64::from(configuration.average_frame_rate));
    bits.u(2, u64::from(configuration.constant_frame_rate));
    bits.u(3, u64::from(configuration.temporal_layers));
    bits.u(1, u64::from(configuration.temporal_id_nested));
    bits.u(2, u64::from(configuration.nal_length_size.saturating_sub(1)));
    bits.u(8, configuration.arrays.len() as u64);

    let mut bytes = bits.finish();
    for array in &configuration.arrays {
        let mut header = RecordBits::new();
        header.u(1, u64::from(array.complete));
        header.u(1, 0);
        header.u(6, u64::from(array.unit_type));
        header.u(16, array.units.len() as u64);
        bytes.extend_from_slice(&header.finish());
        for unit in &array.units {
            let mut length = RecordBits::new();
            length.u(16, unit.len() as u64);
            bytes.extend_from_slice(&length.finish());
            bytes.extend_from_slice(unit);
        }
    }
    bytes
}

/// Read a decoder configuration record.
pub fn parse_hvcc(bytes: &[u8]) -> Result<HevcConfiguration, String> {
    if bytes.len() < 24 {
        return Err("the decoder configuration record is too short".to_string());
    }
    let mut bits = Bits::new(bytes);
    let version = bits.u(8)?;
    if version != 1 {
        return Err(format!("the decoder configuration record has version {version}"));
    }
    let profile_space = bits.u(2)? as u8;
    let tier_flag = bits.u(1)? as u8;
    let profile_idc = bits.u(5)? as u8;
    let compatibility_flags = bits.u(32)?;
    let constraint_flags = bits.wide(48)?;
    let level_idc = bits.u(8)? as u8;
    bits.u(4)?;
    let min_spatial_segmentation_idc = bits.u(12)? as u16;
    bits.u(6)?;
    let parallelism_type = bits.u(2)? as u8;
    bits.u(6)?;
    let chroma_format = bits.u(2)? as u8;
    bits.u(5)?;
    let bit_depth_luma = bits.u(3)? as u8 + 8;
    bits.u(5)?;
    let bit_depth_chroma = bits.u(3)? as u8 + 8;
    let average_frame_rate = bits.u(16)? as u16;
    let constant_frame_rate = bits.u(2)? as u8;
    let temporal_layers = bits.u(3)? as u8;
    let temporal_id_nested = bits.u(1)? == 1;
    let nal_length_size = bits.u(2)? as u8 + 1;
    let array_count = bits.u(8)? as usize;

    let mut arrays = Vec::with_capacity(array_count);
    for _ in 0..array_count {
        let complete = bits.u(1)? == 1;
        bits.u(1)?;
        let unit_type = bits.u(6)? as u8;
        let unit_count = bits.u(16)? as usize;
        let mut units = Vec::with_capacity(unit_count);
        for _ in 0..unit_count {
            let length = bits.u(16)? as usize;
            let mut unit = vec![0u8; length];
            for byte in unit.iter_mut() {
                *byte = bits.u(8)? as u8;
            }
            units.push(unit);
        }
        arrays.push(NalArray { unit_type, complete, units });
    }

    Ok(HevcConfiguration {
        profile_tier_level: ProfileTierLevel {
            profile_space,
            tier_flag,
            profile_idc,
            compatibility_flags,
            constraint_flags,
            level_idc,
        },
        min_spatial_segmentation_idc,
        parallelism_type,
        chroma_format,
        bit_depth_luma,
        bit_depth_chroma,
        average_frame_rate,
        constant_frame_rate,
        temporal_layers,
        temporal_id_nested,
        nal_length_size,
        arrays,
    })
}

/// Build a decoder configuration record from the parameter sets of a picture.
pub fn build_hvcc_from_parameter_sets(
    video_parameter_set: &[u8],
    sequence_parameter_set: &[u8],
    picture_parameter_set: &[u8],
    nal_length_size: u8,
) -> Result<Vec<u8>, String> {
    let sequence = parse_sequence_parameter_set(sequence_parameter_set)?;
    let video = parse_video_parameter_set(video_parameter_set)?;
    let mut arrays = Vec::new();
    for (unit_type, unit) in [
        (VIDEO_PARAMETER_SET, video_parameter_set),
        (SEQUENCE_PARAMETER_SET, sequence_parameter_set),
        (PICTURE_PARAMETER_SET, picture_parameter_set),
    ] {
        if unit.is_empty() {
            continue;
        }
        arrays.push(NalArray { unit_type, complete: true, units: vec![unit.to_vec()] });
    }
    let configuration = HevcConfiguration {
        profile_tier_level: sequence.profile_tier_level,
        min_spatial_segmentation_idc: 0,
        parallelism_type: 0,
        chroma_format: sequence.chroma_format_idc as u8,
        bit_depth_luma: sequence.bit_depth_luma as u8,
        bit_depth_chroma: sequence.bit_depth_chroma as u8,
        average_frame_rate: 0,
        constant_frame_rate: 0,
        temporal_layers: video.max_sub_layers as u8,
        temporal_id_nested: video.temporal_id_nesting,
        nal_length_size: nal_length_size.clamp(1, 4),
        arrays,
    };
    Ok(build_hvcc(&configuration))
}

// ---------------------------------------------------------------------------
// AV1
// ---------------------------------------------------------------------------

/// The type of a sequence header unit.
pub const OBU_SEQUENCE_HEADER: u8 = 1;
/// The type of a unit that carries metadata.
pub const OBU_METADATA: u8 = 5;

/// The metadata type that carries the content light level.
pub const METADATA_TYPE_CONTENT_LIGHT_LEVEL: u64 = 1;
/// The metadata type that carries the mastering display colour volume.
pub const METADATA_TYPE_MASTERING_DISPLAY: u64 = 2;

/// The header that opens every AV1 open bitstream unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObuHeader {
    /// The type of the unit.
    pub unit_type: u8,
    /// Whether the unit carries an extension header.
    pub extension: bool,
    /// Whether the unit carries a size field.
    pub has_size_field: bool,
}

/// Read the header of an open bitstream unit.
pub fn parse_obu_header(bytes: &[u8]) -> Result<ObuHeader, String> {
    if bytes.is_empty() {
        return Err("an open bitstream unit needs a header byte".to_string());
    }
    let byte = bytes[0];
    if byte & 0x80 != 0 {
        return Err("the forbidden bit of the unit header is set".to_string());
    }
    if byte & 0x01 != 0 {
        return Err("the reserved bit of the unit header is set".to_string());
    }
    let unit_type = (byte >> 3) & 0x0f;
    if unit_type == 0 || (9..=14).contains(&unit_type) {
        return Err(format!("reserved open bitstream unit type {unit_type}"));
    }
    Ok(ObuHeader {
        unit_type,
        extension: byte & 0x04 != 0,
        has_size_field: byte & 0x02 != 0,
    })
}

/// The parts of an open bitstream unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Obu<'a> {
    /// The header of the unit.
    pub header: ObuHeader,
    /// The payload of the unit.
    pub payload: &'a [u8],
    /// The number of bytes the unit occupies.
    pub length: usize,
}

/// Split an open bitstream unit into its header and its payload.
pub fn split_obu(bytes: &[u8]) -> Result<Obu<'_>, String> {
    let header = parse_obu_header(bytes)?;
    let mut offset = 1usize;
    if header.extension {
        offset += 1;
        if offset > bytes.len() {
            return Err("the open bitstream unit ends inside its extension header".to_string());
        }
    }
    if header.has_size_field {
        let (size, used) = read_leb128(&bytes[offset..])?;
        offset += used;
        let size = usize::try_from(size).map_err(|_| "the unit size does not fit".to_string())?;
        let end = offset
            .checked_add(size)
            .ok_or_else(|| "the unit size does not fit".to_string())?;
        if end > bytes.len() {
            return Err("the unit is shorter than its size field says".to_string());
        }
        return Ok(Obu { header, payload: &bytes[offset..end], length: end });
    }
    Ok(Obu { header, payload: &bytes[offset..], length: bytes.len() })
}

/// The fields of an AV1 sequence header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SequenceHeader {
    /// The profile of the picture: 0 for main, 1 for high and 2 for professional.
    pub profile: u8,
    /// The level index of the picture.
    pub level_index: u8,
    /// The tier of the level.
    pub tier: u8,
    /// The bit depth of the picture.
    pub bit_depth: u8,
    /// Whether the picture has no colour channels beyond luma.
    pub monochrome: bool,
    /// Whether the chroma samples are subsampled horizontally.
    pub chroma_subsampling_x: bool,
    /// Whether the chroma samples are subsampled vertically.
    pub chroma_subsampling_y: bool,
    /// The position of the chroma samples.
    pub chroma_sample_position: u8,
    /// The colour description of the picture.
    pub colour: Option<ColourDescription>,
    /// The width of the picture in pixels.
    pub width: u32,
    /// The height of the picture in pixels.
    pub height: u32,
    /// The frame rate of the picture, when the unit carries timing information.
    pub frame_rate: Option<(u32, u32)>,
    /// Whether the picture carries film grain parameters.
    pub film_grain_params_present: bool,
}

impl SequenceHeader {
    /// The name of the profile.
    pub fn profile_name(&self) -> &'static str {
        match self.profile {
            0 => "main",
            1 => "high",
            2 => "professional",
            _ => "unregistered",
        }
    }

    /// The name of the level, such as "5.1" or "max" for level index 31.
    pub fn level_name(&self) -> String {
        if self.level_index == 31 {
            return "max".to_string();
        }
        let major = self.level_index / 4 + 2;
        let minor = self.level_index % 4;
        format!("{major}.{minor}")
    }

    /// Whether the picture is a high dynamic range picture in the wide colour
    /// space.
    pub fn is_high_dynamic_range(&self) -> bool {
        self.bit_depth >= 10
            && self.colour.map(|colour| colour.is_high_dynamic_range()).unwrap_or(false)
    }
}

/// Read a variable length unsigned number of bits (AV1 spec 4.10.3 `uvlc()`).
fn read_uvlc(bits: &mut Bits) -> Result<u64, String> {
    let mut zeros = 0usize;
    loop {
        if bits.u(1)? == 1 {
            break;
        }
        zeros += 1;
        if zeros > 64 {
            return Err("the number is longer than its field allows".to_string());
        }
    }
    if zeros >= 32 {
        return Ok((1u64 << 32) - 1);
    }
    if zeros == 0 {
        return Ok(0);
    }
    let rest = bits.u(zeros)?;
    Ok((1u64 << zeros) - 1 + u64::from(rest))
}

/// Read the colour configuration of an AV1 sequence header.
fn parse_colour_config(bits: &mut Bits, profile: u8) -> Result<(ColourDescription, u8, bool, bool, bool, u8), String> {
    let high_bitdepth = bits.u(1)? == 1;
    let bit_depth = if profile == 2 && high_bitdepth {
        if bits.u(1)? == 1 {
            12
        } else {
            10
        }
    } else if profile <= 2 {
        if high_bitdepth {
            10
        } else {
            8
        }
    } else {
        8
    };

    let monochrome = if profile == 1 { false } else { bits.u(1)? == 1 };
    let description_present = bits.u(1)? == 1;
    let (primaries, transfer_characteristics, matrix_coefficients) = if description_present {
        (bits.u(8)? as u8, bits.u(8)? as u8, bits.u(8)? as u8)
    } else {
        (2, 2, 2)
    };

    let (full_range, subsampling_x, subsampling_y, chroma_sample_position) = if monochrome {
        // The monochrome branch leaves the picture before the delta flag is read.
        let full_range = bits.u(1)? == 1;
        (full_range, true, true, 0u8)
    } else if primaries == 1 && transfer_characteristics == 13 && matrix_coefficients == 0 {
        let _separate_uv_delta_q = bits.u(1)?;
        (true, false, false, 0u8)
    } else {
        let full_range = bits.u(1)? == 1;
        let (subsampling_x, subsampling_y) = if profile == 0 {
            (true, true)
        } else if profile == 1 {
            (false, false)
        } else if bit_depth == 12 {
            let subsampling_x = bits.u(1)? == 1;
            let subsampling_y = if subsampling_x { bits.u(1)? == 1 } else { false };
            (subsampling_x, subsampling_y)
        } else {
            (true, false)
        };
        let chroma_sample_position = if subsampling_x && subsampling_y {
            bits.u(2)? as u8
        } else {
            0u8
        };
        let _separate_uv_delta_q = bits.u(1)?;
        (full_range, subsampling_x, subsampling_y, chroma_sample_position)
    };

    let colour = ColourDescription {
        primaries,
        transfer_characteristics,
        matrix_coefficients,
        full_range,
    };
    Ok((
        colour,
        bit_depth,
        monochrome,
        subsampling_x,
        subsampling_y,
        chroma_sample_position,
    ))
}

/// Read an AV1 sequence header.
pub fn parse_sequence_header(obu: &[u8]) -> Result<SequenceHeader, String> {
    let unit = split_obu(obu)?;
    if unit.header.unit_type != OBU_SEQUENCE_HEADER {
        return Err("the unit is not a sequence header".to_string());
    }
    let mut bits = Bits::new(unit.payload);

    let profile = bits.u(3)? as u8;
    let _still_picture = bits.u(1)?;
    let reduced_still_picture_header = bits.u(1)? == 1;

    let mut frame_rate = None;
    let mut level_index = 0u8;
    let mut tier = 0u8;
    if reduced_still_picture_header {
        level_index = bits.u(5)? as u8;
    } else {
        let timing_present = bits.u(1)? == 1;
        let mut decoder_model_present = false;
        let mut buffer_delay_length = 0usize;
        if timing_present {
            let num_units_in_display_tick = bits.u(32)?;
            let time_scale = bits.u(32)?;
            let equal_picture_interval = bits.u(1)? == 1;
            let ticks_per_picture = if equal_picture_interval {
                read_uvlc(&mut bits)?.saturating_add(1)
            } else {
                1
            };
            if time_scale > 0 && num_units_in_display_tick > 0 {
                if let Some(denominator) = u64::from(num_units_in_display_tick)
                    .checked_mul(ticks_per_picture)
                    .and_then(|v| u32::try_from(v).ok())
                {
                    frame_rate = Some((time_scale, denominator));
                }
            }
            // Per AV1 spec 5.5.1, `decoder_model_info_present_flag` is only
            // present when `timing_info_present_flag` is set.
            decoder_model_present = bits.u(1)? == 1;
            if decoder_model_present {
                // `decoder_model_info()` (AV1 spec 5.5.4):
                // buffer_delay_length_minus_1 (5), num_units_in_decoding_tick (32),
                // buffer_removal_time_length_minus_1 (5), frame_presentation_time_length_minus_1 (5).
                buffer_delay_length = bits.u(5)? as usize + 1;
                bits.u(32)?;
                bits.u(5)?;
                bits.u(5)?;
            }
        }
        let initial_display_delay_present = bits.u(1)? == 1;
        let operating_points = bits.u(5)?;
        for index in 0..=operating_points {
            bits.u(12)?;
            let seq_level_idx = bits.u(5)? as u8;
            if index == 0 {
                level_index = seq_level_idx;
            }
            if seq_level_idx > 7 {
                let seq_tier = bits.u(1)? as u8;
                if index == 0 {
                    tier = seq_tier;
                }
            }
            if decoder_model_present && bits.u(1)? == 1 {
                // `operating_parameters_info(op)` (AV1 spec 5.5.5) uses
                // `n = buffer_delay_length_minus_1 + 1`.
                bits.u(buffer_delay_length)?;
                bits.u(buffer_delay_length)?;
                bits.u(1)?;
            }
            if initial_display_delay_present && bits.u(1)? == 1 {
                bits.u(4)?;
            }
        }
    }

    let frame_width_bits = bits.u(4)? as usize + 1;
    let frame_height_bits = bits.u(4)? as usize + 1;
    let width = bits.u(frame_width_bits)? + 1;
    let height = bits.u(frame_height_bits)? + 1;

    let frame_id_numbers_present = if reduced_still_picture_header {
        false
    } else {
        bits.u(1)? == 1
    };
    if frame_id_numbers_present {
        bits.u(4)?;
        bits.u(3)?;
    }

    bits.u(1)?;
    bits.u(1)?;
    bits.u(1)?;

    if !reduced_still_picture_header {
        bits.u(1)?;
        bits.u(1)?;
        bits.u(1)?;
        bits.u(1)?;
        let enable_order_hint = bits.u(1)? == 1;
        if enable_order_hint {
            bits.u(1)?;
            bits.u(1)?;
        }
        let choose_screen_content_tools = bits.u(1)? == 1;
        let force_screen_content_tools = if choose_screen_content_tools {
            2
        } else {
            bits.u(1)? as u8
        };
        if force_screen_content_tools > 0 {
            if bits.u(1)? == 0 {
                bits.u(1)?;
            }
        }
        if enable_order_hint {
            bits.u(3)?;
        }
    }

    bits.u(1)?;
    bits.u(1)?;
    bits.u(1)?;

    let (colour, bit_depth, monochrome, subsampling_x, subsampling_y, chroma_sample_position) =
        parse_colour_config(&mut bits, profile)?;
    let film_grain_params_present = bits.u(1)? == 1;

    Ok(SequenceHeader {
        profile,
        level_index,
        tier,
        bit_depth,
        monochrome,
        chroma_subsampling_x: subsampling_x,
        chroma_subsampling_y: subsampling_y,
        chroma_sample_position,
        colour: Some(colour),
        width,
        height,
        frame_rate,
        film_grain_params_present,
    })
}

/// A codec configuration record for an AV1 stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Av1Configuration {
    /// The profile of the picture.
    pub profile: u8,
    /// The level index of the picture.
    pub level_index: u8,
    /// The tier of the level.
    pub tier: u8,
    /// The bit depth of the picture.
    pub bit_depth: u8,
    /// Whether the picture has no colour channels beyond luma.
    pub monochrome: bool,
    /// Whether the chroma samples are subsampled horizontally.
    pub chroma_subsampling_x: bool,
    /// Whether the chroma samples are subsampled vertically.
    pub chroma_subsampling_y: bool,
    /// The position of the chroma samples.
    pub chroma_sample_position: u8,
    /// The delay before the first picture is shown, in units of the display tick.
    pub initial_presentation_delay: Option<u32>,
    /// The units the record carries.
    pub config_obus: Vec<u8>,
}

/// Build the bytes of a codec configuration record.
pub fn build_av1c(configuration: &Av1Configuration) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(4 + configuration.config_obus.len());
    bytes.push(0x81);
    bytes.push((configuration.profile & 0x07) << 5 | (configuration.level_index & 0x1f));
    let mut third = 0u8;
    third |= (configuration.tier & 0x01) << 7;
    third |= u8::from(configuration.bit_depth >= 10) << 6;
    third |= u8::from(configuration.bit_depth >= 12) << 5;
    third |= u8::from(configuration.monochrome) << 4;
    third |= u8::from(configuration.chroma_subsampling_x) << 3;
    third |= u8::from(configuration.chroma_subsampling_y) << 2;
    third |= configuration.chroma_sample_position & 0x03;
    bytes.push(third);
    let mut fourth = 0u8;
    if let Some(delay) = configuration.initial_presentation_delay {
        fourth |= 0x10;
        fourth |= (delay.saturating_sub(1).min(15)) as u8;
    }
    bytes.push(fourth);
    bytes.extend_from_slice(&configuration.config_obus);
    bytes
}

/// Read a codec configuration record.
pub fn parse_av1c(bytes: &[u8]) -> Result<Av1Configuration, String> {
    if bytes.len() < 4 {
        return Err("the codec configuration record is too short".to_string());
    }
    if bytes[0] & 0x80 == 0 || bytes[0] & 0x7f != 1 {
        return Err("the codec configuration record does not carry its marker".to_string());
    }
    let profile = bytes[1] >> 5;
    let level_index = bytes[1] & 0x1f;
    let tier = bytes[2] >> 7;
    let high_bitdepth = (bytes[2] >> 6) & 0x01;
    let twelve_bit = (bytes[2] >> 5) & 0x01;
    let monochrome = (bytes[2] >> 4) & 0x01;
    let chroma_subsampling_x = (bytes[2] >> 3) & 0x01;
    let chroma_subsampling_y = (bytes[2] >> 2) & 0x01;
    let chroma_sample_position = bytes[2] & 0x03;
    let initial_presentation_delay_present = (bytes[3] >> 4) & 0x01;
    let initial_presentation_delay = if initial_presentation_delay_present == 1 {
        Some(u32::from(bytes[3] & 0x0f) + 1)
    } else {
        None
    };
    let bit_depth = if twelve_bit == 1 {
        12
    } else if high_bitdepth == 1 {
        10
    } else {
        8
    };

    Ok(Av1Configuration {
        profile,
        level_index,
        tier,
        bit_depth,
        monochrome: monochrome != 0,
        chroma_subsampling_x: chroma_subsampling_x != 0,
        chroma_subsampling_y: chroma_subsampling_y != 0,
        chroma_sample_position,
        initial_presentation_delay,
        config_obus: bytes[4..].to_vec(),
    })
}

/// Build a codec configuration record from a sequence header unit.
pub fn build_av1c_from_sequence_header(obu: &[u8]) -> Result<Vec<u8>, String> {
    let header = parse_sequence_header(obu)?;
    let configuration = Av1Configuration {
        profile: header.profile,
        level_index: header.level_index,
        tier: header.tier,
        bit_depth: header.bit_depth,
        monochrome: header.monochrome,
        chroma_subsampling_x: header.chroma_subsampling_x,
        chroma_subsampling_y: header.chroma_subsampling_y,
        chroma_sample_position: header.chroma_sample_position,
        initial_presentation_delay: None,
        config_obus: obu.to_vec(),
    };
    Ok(build_av1c(&configuration))
}

// ---------------------------------------------------------------------------
// Streams
// ---------------------------------------------------------------------------

/// One unit of an HEVC stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NalUnit {
    /// The type of the unit.
    pub unit_type: u8,
    /// The bytes of the unit.
    pub bytes: Vec<u8>,
}

/// What an HEVC stream carries.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HevcStream {
    /// The units the stream holds, in the order they appear.
    pub units: Vec<NalUnit>,
    /// The video parameter set of the stream.
    pub video_parameter_set: Option<VideoParameterSet>,
    /// The sequence parameter set of the stream.
    pub sequence_parameter_set: Option<SequenceParameterSet>,
    /// The picture parameter set of the stream.
    pub picture_parameter_set: Option<PictureParameterSet>,
    /// The high dynamic range information of the stream.
    pub hdr: Option<HdrMetadata>,
}

/// Split a stream that carries its units behind start codes.
fn split_start_code_stream(data: &[u8]) -> Vec<Vec<u8>> {
    let mut starts = Vec::new();
    let mut index = 0usize;
    while index + 2 < data.len() {
        if data[index] == 0 && data[index + 1] == 0 && data[index + 2] == 1 {
            let one = index + 2;
            let mut begin = one;
            while begin > 0 && data[begin - 1] == 0 {
                begin -= 1;
            }
            starts.push((one, begin));
            index += 3;
        } else {
            index += 1;
        }
    }

    let mut units = Vec::with_capacity(starts.len());
    for (position, &(one, _begin)) in starts.iter().enumerate() {
        let end = match starts.get(position + 1) {
            Some(&(_, next_begin)) => next_begin,
            None => data.len(),
        };
        let mut unit = &data[one + 1..end.max(one + 1)];
        while unit.last() == Some(&0) {
            unit = &unit[..unit.len() - 1];
        }
        units.push(unit.to_vec());
    }
    units
}

fn push_hevc_nal_unit(stream: &mut HevcStream, bytes: Vec<u8>) -> Result<(), String> {
    if bytes.len() < 2 {
        return Ok(());
    }
    let header = parse_nal_header(&bytes)?;
    stream.units.push(NalUnit {
        unit_type: header.unit_type,
        bytes: bytes.clone(),
    });
    match header.unit_type {
        VIDEO_PARAMETER_SET => {
            if stream.video_parameter_set.is_none() {
                stream.video_parameter_set = Some(parse_video_parameter_set(&bytes)?);
            }
        }
        SEQUENCE_PARAMETER_SET => {
            if stream.sequence_parameter_set.is_none() {
                stream.sequence_parameter_set = Some(parse_sequence_parameter_set(&bytes)?);
            }
        }
        PICTURE_PARAMETER_SET => {
            if stream.picture_parameter_set.is_none() {
                stream.picture_parameter_set = Some(parse_picture_parameter_set(&bytes)?);
            }
        }
        PREFIX_SUPPLEMENTAL_INFORMATION | SUFFIX_SUPPLEMENTAL_INFORMATION => {
            if let Ok(metadata) = parse_supplemental_information(&bytes) {
                merge_hdr_metadata(&mut stream.hdr, metadata);
            }
        }
        _ => {}
    }
    Ok(())
}

/// Reject known unsupported containers upfront with a clear container error
/// instead of letting raw bitstream bit-readers fail mid-header.
fn reject_unsupported_container(data: &[u8]) -> Result<(), String> {
    if data.is_empty() {
        return Err("the file carries no picture data".to_string());
    }
    if data.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
        return Err(
            "unsupported Matroska/WebM (.mkv/.webm) container; supply a raw HEVC/AV1 bitstream, AV1 IVF, or ISO-BMFF (.mp4)"
                .to_string(),
        );
    }
    if data.starts_with(b"RIFF") {
        return Err("unsupported RIFF/AVI/WAV container; supply an HEVC or AV1 stream".to_string());
    }
    if data.starts_with(b"OggS") {
        return Err("unsupported Ogg container; supply an HEVC or AV1 stream".to_string());
    }
    if data.starts_with(b"FLV\x01") {
        return Err("unsupported FLV container; supply an HEVC or AV1 stream".to_string());
    }
    if data.starts_with(&[0x30, 0x26, 0xB2, 0x75, 0x8E, 0x66, 0xCF, 0x11]) {
        return Err("unsupported ASF/WMV container; supply an HEVC or AV1 stream".to_string());
    }
    if data.len() >= 376 && data[0] == 0x47 && data[188] == 0x47 {
        return Err(
            "unsupported MPEG-TS transport stream container; supply an elementary HEVC/AV1 stream or ISO-BMFF (.mp4)"
                .to_string(),
        );
    }
    Ok(())
}

/// Whether `data` begins with an ISO-BMFF (`.mp4` / `.mov` / `.m4v`) box header.
fn is_iso_bmff_container(data: &[u8]) -> bool {
    if data.len() < 8 {
        return false;
    }
    let kind = &data[4..8];
    if !matches!(
        kind,
        b"ftyp" | b"styp" | b"moov" | b"moof" | b"mdat" | b"free" | b"skip" | b"wide"
    ) {
        return false;
    }
    let size = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
    size == 0 || size == 1 || size >= 8
}

/// Iterate consecutive ISO-BMFF boxes inside `buf`.
fn iter_iso_bmff_boxes(buf: &[u8]) -> Result<Vec<([u8; 4], &[u8])>, String> {
    let mut boxes = Vec::new();
    let mut offset = 0usize;
    while offset < buf.len() {
        if offset + 8 > buf.len() {
            return Err("the ISO-BMFF (.mp4) container has a truncated box header".to_string());
        }
        let raw_size = u32::from_be_bytes([
            buf[offset],
            buf[offset + 1],
            buf[offset + 2],
            buf[offset + 3],
        ]);
        let kind = [
            buf[offset + 4],
            buf[offset + 5],
            buf[offset + 6],
            buf[offset + 7],
        ];
        let (header_len, total_len) = if raw_size == 1 {
            if offset + 16 > buf.len() {
                return Err(
                    "the ISO-BMFF (.mp4) container has a truncated 64-bit box header".to_string(),
                );
            }
            let large = u64::from_be_bytes([
                buf[offset + 8],
                buf[offset + 9],
                buf[offset + 10],
                buf[offset + 11],
                buf[offset + 12],
                buf[offset + 13],
                buf[offset + 14],
                buf[offset + 15],
            ]);
            let len = usize::try_from(large)
                .map_err(|_| "the ISO-BMFF (.mp4) box size overflows usize".to_string())?;
            if len < 16 {
                return Err("the ISO-BMFF (.mp4) 64-bit box size is smaller than 16".to_string());
            }
            (16usize, len)
        } else if raw_size == 0 {
            (8usize, buf.len() - offset)
        } else {
            let len = raw_size as usize;
            if len < 8 {
                return Err("the ISO-BMFF (.mp4) box size is smaller than 8".to_string());
            }
            (8usize, len)
        };
        let end = offset
            .checked_add(total_len)
            .filter(|end| *end <= buf.len())
            .ok_or_else(|| "the ISO-BMFF (.mp4) box extends past the end of the file".to_string())?;
        boxes.push((kind, &buf[offset + header_len..end]));
        offset = end;
    }
    Ok(boxes)
}

/// Extract up to `max_samples` sample slices from an ISO-BMFF `stbl` using
/// `stsz` and `stco`/`co64`.
fn extract_stbl_leading_samples<'a>(
    file_data: &'a [u8],
    stbl_boxes: &[([u8; 4], &'a [u8])],
    max_samples: usize,
) -> Vec<&'a [u8]> {
    let first_chunk_offset = stbl_boxes
        .iter()
        .find_map(|(kind, payload)| {
            if kind == b"stco" && payload.len() >= 12 {
                let count = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
                if count >= 1 {
                    return Some(u64::from(u32::from_be_bytes([
                        payload[8],
                        payload[9],
                        payload[10],
                        payload[11],
                    ])));
                }
            } else if kind == b"co64" && payload.len() >= 16 {
                let count = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
                if count >= 1 {
                    return Some(u64::from_be_bytes([
                        payload[8],
                        payload[9],
                        payload[10],
                        payload[11],
                        payload[12],
                        payload[13],
                        payload[14],
                        payload[15],
                    ]));
                }
            }
            None
        })
        .and_then(|off| usize::try_from(off).ok());

    let Some(mut cursor) = first_chunk_offset else {
        return Vec::new();
    };
    let Some((_, stsz)) = stbl_boxes.iter().find(|(kind, _)| kind == b"stsz") else {
        return Vec::new();
    };
    if stsz.len() < 12 {
        return Vec::new();
    }
    let fixed_size = u32::from_be_bytes([stsz[4], stsz[5], stsz[6], stsz[7]]) as usize;
    let sample_count = u32::from_be_bytes([stsz[8], stsz[9], stsz[10], stsz[11]]) as usize;
    let first_chunk_samples = stbl_boxes
        .iter()
        .find(|(kind, _)| kind == b"stsc")
        .and_then(|(_, stsc)| {
            if stsc.len() >= 20 {
                let entry_count = u32::from_be_bytes([stsc[4], stsc[5], stsc[6], stsc[7]]);
                if entry_count >= 1 {
                    return Some(
                        u32::from_be_bytes([stsc[12], stsc[13], stsc[14], stsc[15]]) as usize,
                    );
                }
            }
            None
        })
        .unwrap_or(1);

    let limit = sample_count.min(first_chunk_samples).min(max_samples);
    let mut out = Vec::new();
    for idx in 0..limit {
        let size = if fixed_size != 0 {
            fixed_size
        } else {
            let pos = 12 + idx * 4;
            if pos + 4 > stsz.len() {
                break;
            }
            u32::from_be_bytes([stsz[pos], stsz[pos + 1], stsz[pos + 2], stsz[pos + 3]]) as usize
        };
        let Some(end) = cursor.checked_add(size) else {
            break;
        };
        if size == 0 || end > file_data.len() {
            break;
        }
        out.push(&file_data[cursor..end]);
        cursor = end;
    }
    out
}

/// Collect every `stbl` box list inside an ISO-BMFF `moov` hierarchy.
fn collect_iso_bmff_stbls(data: &[u8]) -> Result<Vec<Vec<([u8; 4], &[u8])>>, String> {
    let top = iter_iso_bmff_boxes(data)?;
    let mut stbls = Vec::new();
    for (kind, moov_payload) in top {
        if &kind != b"moov" {
            continue;
        }
        for (tk_kind, trak_payload) in iter_iso_bmff_boxes(moov_payload)? {
            if &tk_kind != b"trak" {
                continue;
            }
            for (md_kind, mdia_payload) in iter_iso_bmff_boxes(trak_payload)? {
                if &md_kind != b"mdia" {
                    continue;
                }
                for (mi_kind, minf_payload) in iter_iso_bmff_boxes(mdia_payload)? {
                    if &mi_kind != b"minf" {
                        continue;
                    }
                    for (st_kind, stbl_payload) in iter_iso_bmff_boxes(minf_payload)? {
                        if &st_kind == b"stbl" {
                            stbls.push(iter_iso_bmff_boxes(stbl_payload)?);
                        }
                    }
                }
            }
        }
    }
    Ok(stbls)
}

/// Extract ISO/IEC 14496-12 `clli` and `mdcv` HDR metadata boxes when present on a sample entry.
fn extract_iso_bmff_hdr_boxes(children: &[([u8; 4], &[u8])], slot: &mut Option<HdrMetadata>) {
    if let Some((_, clli)) = children.iter().find(|(k, _)| k == b"clli") {
        if clli.len() >= 4 {
            let max_cll = u16::from_be_bytes([clli[0], clli[1]]);
            let max_fall = u16::from_be_bytes([clli[2], clli[3]]);
            let mut incoming = HdrMetadata::default();
            incoming.max_content_light_level = u32::from(max_cll).saturating_mul(10_000);
            incoming.max_frame_average_light_level = u32::from(max_fall).saturating_mul(10_000);
            merge_hdr_metadata(slot, incoming);
        }
    }
    if let Some((_, mdcv)) = children.iter().find(|(k, _)| k == b"mdcv") {
        if mdcv.len() >= 24 {
            let mut incoming = HdrMetadata::default();
            for index in 0..3 {
                let x = u16::from_be_bytes([mdcv[index * 4], mdcv[index * 4 + 1]]);
                let y = u16::from_be_bytes([mdcv[index * 4 + 2], mdcv[index * 4 + 3]]);
                incoming.display_primaries[index] = (x, y);
            }
            incoming.white_point = (
                u16::from_be_bytes([mdcv[12], mdcv[13]]),
                u16::from_be_bytes([mdcv[14], mdcv[15]]),
            );
            incoming.max_display_mastering_luminance =
                u32::from_be_bytes([mdcv[16], mdcv[17], mdcv[18], mdcv[19]]);
            incoming.min_display_mastering_luminance =
                u32::from_be_bytes([mdcv[20], mdcv[21], mdcv[22], mdcv[23]]);
            merge_hdr_metadata(slot, incoming);
        }
    }
}

/// Parse an AV1 track (`av01` + `av1C` + leading video samples) from an ISO-BMFF container.
fn extract_iso_bmff_av1(data: &[u8]) -> Result<Option<Av1Stream>, String> {
    let stbls = collect_iso_bmff_stbls(data)?;
    for stbl_boxes in &stbls {
        let Some((_, stsd)) = stbl_boxes.iter().find(|(k, _)| k == b"stsd") else {
            continue;
        };
        if stsd.len() < 8 {
            continue;
        }
        for (entry_kind, entry_payload) in iter_iso_bmff_boxes(&stsd[8..])? {
            if &entry_kind != b"av01" || entry_payload.len() < 78 {
                continue;
            }
            let children = iter_iso_bmff_boxes(&entry_payload[78..])?;
            let mut stream = Av1Stream::default();
            extract_iso_bmff_hdr_boxes(&children, &mut stream.hdr);
            if let Some((_, av1c_bytes)) = children.iter().find(|(k, _)| k == b"av1C") {
                let av1c = parse_av1c(av1c_bytes)?;
                if !av1c.config_obus.is_empty() {
                    parse_av1_obus_into(&av1c.config_obus, &mut stream, false)?;
                }
            }
            for sample in extract_stbl_leading_samples(data, stbl_boxes, 4) {
                let _ = parse_av1_obus_into(sample, &mut stream, false);
            }
            if stream.sequence_header.is_none() {
                return Err(
                    "the ISO-BMFF (.mp4) AV1 track carries no valid sequence header".to_string(),
                );
            }
            return Ok(Some(stream));
        }
    }
    Ok(None)
}

/// Parse an HEVC track (`hvc1` / `hev1` + `hvcC` + leading video samples) from an ISO-BMFF container.
fn extract_iso_bmff_hevc(data: &[u8]) -> Result<Option<HevcStream>, String> {
    let stbls = collect_iso_bmff_stbls(data)?;
    for stbl_boxes in &stbls {
        let Some((_, stsd)) = stbl_boxes.iter().find(|(k, _)| k == b"stsd") else {
            continue;
        };
        if stsd.len() < 8 {
            continue;
        }
        for (entry_kind, entry_payload) in iter_iso_bmff_boxes(&stsd[8..])? {
            if (&entry_kind != b"hvc1" && &entry_kind != b"hev1") || entry_payload.len() < 78 {
                continue;
            }
            let children = iter_iso_bmff_boxes(&entry_payload[78..])?;
            let Some((_, hvcc_bytes)) = children.iter().find(|(k, _)| k == b"hvcC") else {
                return Err(
                    "the ISO-BMFF (.mp4) HEVC track carries no hvcC configuration box".to_string(),
                );
            };
            let hvcc = parse_hvcc(hvcc_bytes)?;
            let mut stream = HevcStream::default();
            extract_iso_bmff_hdr_boxes(&children, &mut stream.hdr);
            for array in &hvcc.arrays {
                for unit in &array.units {
                    push_hevc_nal_unit(&mut stream, unit.clone())?;
                }
            }
            let len_size = usize::from(hvcc.nal_length_size);
            if (1..=4).contains(&len_size) {
                for sample in extract_stbl_leading_samples(data, stbl_boxes, 4) {
                    let mut pos = 0usize;
                    while pos + len_size <= sample.len() {
                        let mut n = 0usize;
                        for b in &sample[pos..pos + len_size] {
                            n = (n << 8) | usize::from(*b);
                        }
                        pos += len_size;
                        let Some(end) = pos.checked_add(n) else {
                            break;
                        };
                        if n == 0 || end > sample.len() {
                            break;
                        }
                        let _ = push_hevc_nal_unit(&mut stream, sample[pos..end].to_vec());
                        pos = end;
                    }
                }
            }
            if stream.sequence_parameter_set.is_none() {
                return Err(
                    "the ISO-BMFF (.mp4) HEVC track carries no sequence parameter set".to_string(),
                );
            }
            return Ok(Some(stream));
        }
    }
    Ok(None)
}

/// Whether `data` begins with an Annex-B start code (`00..00 01`).
fn leads_with_annex_b_start_code(data: &[u8]) -> bool {
    for index in 0..data.len().saturating_sub(2) {
        if data[index] == 0 && data[index + 1] == 0 && data[index + 2] == 1 {
            return data[..index].iter().all(|byte| *byte == 0);
        }
    }
    false
}

/// Read an HEVC stream that carries its units behind start codes or an ISO-BMFF container.
pub fn parse_hevc_stream(data: &[u8]) -> Result<HevcStream, String> {
    reject_unsupported_container(data)?;
    if is_iso_bmff_container(data) {
        return extract_iso_bmff_hevc(data)?.ok_or_else(|| {
            "the ISO-BMFF (.mp4) container carries no HEVC video track".to_string()
        });
    }
    let mut stream = HevcStream::default();
    for bytes in split_start_code_stream(data) {
        push_hevc_nal_unit(&mut stream, bytes)?;
    }
    if stream.sequence_parameter_set.is_none() {
        return Err("the stream carries no HEVC sequence parameter set".to_string());
    }
    Ok(stream)
}

/// One unit of an AV1 stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObuUnit {
    /// The type of the unit.
    pub unit_type: u8,
    /// The bytes of the unit.
    pub bytes: Vec<u8>,
}

/// What an AV1 stream carries.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Av1Stream {
    /// The units the stream holds, in the order they appear.
    pub units: Vec<ObuUnit>,
    /// The sequence header of the stream.
    pub sequence_header: Option<SequenceHeader>,
    /// The high dynamic range information of the stream.
    pub hdr: Option<HdrMetadata>,
}

/// The four-byte signature that opens every IVF container file.
const IVF_SIGNATURE: &[u8; 4] = b"DKIF";
/// The FourCC that marks an AV1 stream inside an IVF container.
const IVF_AV1_FOURCC: &[u8; 4] = b"AV01";
/// The minimum size of an IVF file header, in bytes.
const IVF_HEADER_MIN_LEN: usize = 32;
/// The size of an IVF per-frame header (4-byte size + 8-byte PTS), in bytes.
const IVF_FRAME_HEADER_LEN: usize = 12;

/// Whether the bytes open with an IVF container header (`DKIF`).
fn is_ivf_container(data: &[u8]) -> bool {
    data.len() >= IVF_SIGNATURE.len() && &data[..IVF_SIGNATURE.len()] == IVF_SIGNATURE
}

/// Extract the frame payloads from an AV1 IVF container.
fn extract_ivf_frames(data: &[u8]) -> Result<Vec<&[u8]>, String> {
    if data.len() < IVF_HEADER_MIN_LEN {
        return Err("the IVF header is too short".to_string());
    }
    if &data[..IVF_SIGNATURE.len()] != IVF_SIGNATURE {
        return Err("the buffer does not carry an IVF signature".to_string());
    }
    let version = u16::from_le_bytes([data[4], data[5]]);
    if version != 0 {
        return Err(format!("the IVF container has unsupported version {version}"));
    }
    let header_len = usize::from(u16::from_le_bytes([data[6], data[7]]));
    if header_len < IVF_HEADER_MIN_LEN || header_len > data.len() {
        return Err("the IVF header length is outside the file".to_string());
    }
    let fourcc = &data[8..12];
    if fourcc != IVF_AV1_FOURCC {
        let codec = String::from_utf8_lossy(fourcc);
        return Err(format!("the IVF container carries codec {codec:?}, not AV1"));
    }

    let mut frames = Vec::new();
    let mut offset = header_len;
    while offset < data.len() {
        if offset + IVF_FRAME_HEADER_LEN > data.len() {
            return Err("the IVF frame header is truncated".to_string());
        }
        let frame_size = u32::from_le_bytes([
            data[offset],
            data[offset + 1],
            data[offset + 2],
            data[offset + 3],
        ]) as usize;
        offset += IVF_FRAME_HEADER_LEN;
        let end = offset
            .checked_add(frame_size)
            .ok_or_else(|| "the IVF frame size does not fit".to_string())?;
        if end > data.len() {
            return Err("the IVF frame payload is truncated".to_string());
        }
        frames.push(&data[offset..end]);
        offset = end;
    }
    if frames.is_empty() || frames.iter().all(|frame| frame.is_empty()) {
        return Err("the IVF container carries no AV1 frames".to_string());
    }
    Ok(frames)
}

/// Merge newly parsed AV1 HDR metadata (CLL or MDCV) into an existing slot.
fn merge_hdr_metadata(slot: &mut Option<HdrMetadata>, incoming: HdrMetadata) {
    match slot {
        None => *slot = Some(incoming),
        Some(existing) => {
            if incoming.max_content_light_level != 0 || incoming.max_frame_average_light_level != 0 {
                existing.max_content_light_level = incoming.max_content_light_level;
                existing.max_frame_average_light_level = incoming.max_frame_average_light_level;
            }
            if incoming.max_display_mastering_luminance != 0
                || incoming.min_display_mastering_luminance != 0
                || incoming.white_point != (0, 0)
                || incoming.display_primaries != [(0, 0); 3]
            {
                existing.display_primaries = incoming.display_primaries;
                existing.white_point = incoming.white_point;
                existing.max_display_mastering_luminance = incoming.max_display_mastering_luminance;
                existing.min_display_mastering_luminance = incoming.min_display_mastering_luminance;
            }
        }
    }
}

/// Parse one contiguous slice of AV1 open bitstream units into `stream`.
fn parse_av1_obus_into(
    data: &[u8],
    stream: &mut Av1Stream,
    require_size_field: bool,
) -> Result<(), String> {
    let mut offset = 0usize;
    while offset < data.len() {
        let unit = split_obu(&data[offset..])?;
        if require_size_field && !unit.header.has_size_field {
            return Err(
                "raw AV1 low-overhead bitstream requires explicit OBU size fields".to_string(),
            );
        }
        let unit_type = unit.header.unit_type;
        let bytes = data[offset..offset + unit.length].to_vec();
        stream.units.push(ObuUnit { unit_type, bytes: bytes.clone() });
        match unit_type {
            OBU_SEQUENCE_HEADER => {
                if stream.sequence_header.is_none() {
                    stream.sequence_header = Some(parse_sequence_header(&bytes)?);
                }
            }
            OBU_METADATA => {
                if let Ok(metadata) = parse_av1_metadata(&bytes) {
                    merge_hdr_metadata(&mut stream.hdr, metadata);
                }
            }
            _ => {}
        }
        offset += unit.length;
    }
    Ok(())
}

/// Read an AV1 stream from raw open bitstream units, an IVF container, or an ISO-BMFF (`.mp4`) container.
pub fn parse_av1_stream(data: &[u8]) -> Result<Av1Stream, String> {
    reject_unsupported_container(data)?;
    if is_iso_bmff_container(data) {
        return extract_iso_bmff_av1(data)?.ok_or_else(|| {
            "the ISO-BMFF (.mp4) container carries no AV1 video track".to_string()
        });
    }
    let mut stream = Av1Stream::default();
    if is_ivf_container(data) {
        for frame in extract_ivf_frames(data)? {
            parse_av1_obus_into(frame, &mut stream, false)?;
        }
    } else {
        parse_av1_obus_into(data, &mut stream, true)?;
    }
    if stream.sequence_header.is_none() {
        return Err("the stream carries no AV1 sequence header".to_string());
    }
    Ok(stream)
}

/// Either a decoded HEVC bitstream or a decoded AV1 bitstream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParsedBitstream {
    /// An HEVC stream (Annex-B elementary stream or ISO-BMFF `hvc1`/`hev1`).
    Hevc(HevcStream),
    /// An AV1 stream (low-overhead `.obu`, `.ivf`, or ISO-BMFF `av01`).
    Av1(Av1Stream),
}

/// Detect and parse an HEVC or AV1 bitstream or supported container (`.obu`, `.ivf`, `.hevc`, `.mp4`).
pub fn parse_bitstream(data: &[u8]) -> Result<ParsedBitstream, String> {
    reject_unsupported_container(data)?;
    if is_iso_bmff_container(data) {
        if let Some(av1) = extract_iso_bmff_av1(data)? {
            return Ok(ParsedBitstream::Av1(av1));
        }
        if let Some(hevc) = extract_iso_bmff_hevc(data)? {
            return Ok(ParsedBitstream::Hevc(hevc));
        }
        return Err(
            "the ISO-BMFF (.mp4) container carries no HEVC or AV1 video track".to_string(),
        );
    }
    if is_ivf_container(data) {
        return Ok(ParsedBitstream::Av1(parse_av1_stream(data)?));
    }
    if leads_with_annex_b_start_code(data) {
        return Ok(ParsedBitstream::Hevc(parse_hevc_stream(data)?));
    }
    Ok(ParsedBitstream::Av1(parse_av1_stream(data)?))
}

/// Read the high dynamic range information an AV1 metadata unit carries.
pub fn parse_av1_metadata(obu: &[u8]) -> Result<HdrMetadata, String> {
    let unit = split_obu(obu)?;
    if unit.header.unit_type != OBU_METADATA {
        return Err("the unit is not a metadata unit".to_string());
    }
    let (metadata_type, used) = read_leb128(unit.payload)?;
    let payload = &unit.payload[used..];
    let mut metadata = HdrMetadata::default();
    match metadata_type {
        METADATA_TYPE_CONTENT_LIGHT_LEVEL => {
            if payload.len() == 5 && payload[4] == 0x80 {
                // AV1 spec 5.8.3 (`metadata_hdr_cll`): 16-bit max_cll + 16-bit max_fall (in nits)
                // followed by OBU trailing stop bit byte (0x80).
                let max_cll = u16::from_be_bytes([payload[0], payload[1]]);
                let max_fall = u16::from_be_bytes([payload[2], payload[3]]);
                metadata.max_content_light_level = u32::from(max_cll).saturating_mul(10_000);
                metadata.max_frame_average_light_level = u32::from(max_fall).saturating_mul(10_000);
            } else if payload.len() >= 8 {
                metadata.max_content_light_level = u32::from_be_bytes([
                    payload[0],
                    payload[1],
                    payload[2],
                    payload[3],
                ]);
                metadata.max_frame_average_light_level = u32::from_be_bytes([
                    payload[4],
                    payload[5],
                    payload[6],
                    payload[7],
                ]);
            } else {
                return Err("the content light level payload is too short".to_string());
            }
        }
        METADATA_TYPE_MASTERING_DISPLAY => {
            if payload.len() < 24 {
                return Err("the mastering display payload is too short".to_string());
            }
            if payload.len() == 25 && payload[24] == 0x80 {
                // AV1 spec 5.8.4 (`metadata_hdr_mdcv`): chromaticities in 0.16 (1/65536),
                // luminance_max in 24.8 (1/256 nit), luminance_min in 18.14 (1/16384 nit),
                // followed by OBU trailing stop bit byte (0x80). Convert into HdrMetadata's
                // canonical 1/50000 chromaticity and 1/10000-nit luminance units.
                let scale_coord = |raw: u16| -> u16 {
                    ((u32::from(raw) * 50_000 + 32_768) / 65_536).min(u32::from(u16::MAX)) as u16
                };
                for index in 0..3 {
                    let x = u16::from_be_bytes([payload[index * 4], payload[index * 4 + 1]]);
                    let y = u16::from_be_bytes([payload[index * 4 + 2], payload[index * 4 + 3]]);
                    metadata.display_primaries[index] = (scale_coord(x), scale_coord(y));
                }
                let wx = u16::from_be_bytes([payload[12], payload[13]]);
                let wy = u16::from_be_bytes([payload[14], payload[15]]);
                metadata.white_point = (scale_coord(wx), scale_coord(wy));
                let lum_max_24_8 =
                    u32::from_be_bytes([payload[16], payload[17], payload[18], payload[19]]);
                let lum_min_18_14 =
                    u32::from_be_bytes([payload[20], payload[21], payload[22], payload[23]]);
                metadata.max_display_mastering_luminance =
                    ((u64::from(lum_max_24_8) * 10_000 + 128) / 256).min(u64::from(u32::MAX))
                        as u32;
                metadata.min_display_mastering_luminance =
                    ((u64::from(lum_min_18_14) * 10_000 + 8_192) / 16_384).min(u64::from(u32::MAX))
                        as u32;
            } else {
                for index in 0..3 {
                    let x = u16::from_be_bytes([payload[index * 4], payload[index * 4 + 1]]);
                    let y = u16::from_be_bytes([payload[index * 4 + 2], payload[index * 4 + 3]]);
                    metadata.display_primaries[index] = (x, y);
                }
                metadata.white_point = (
                    u16::from_be_bytes([payload[12], payload[13]]),
                    u16::from_be_bytes([payload[14], payload[15]]),
                );
                metadata.max_display_mastering_luminance = u32::from_be_bytes([
                    payload[16],
                    payload[17],
                    payload[18],
                    payload[19],
                ]);
                metadata.min_display_mastering_luminance = u32::from_be_bytes([
                    payload[20],
                    payload[21],
                    payload[22],
                    payload[23],
                ]);
            }
        }
        _ => return Err("the metadata unit carries no high dynamic range information".to_string()),
    }
    Ok(metadata)
}

// ---------------------------------------------------------------------------
// Checking an encoded stream
// ---------------------------------------------------------------------------

/// The picture settings an encoded stream is expected to carry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExpectedPicture {
    /// The profile the encoder was asked for.
    pub profile: Option<String>,
    /// The level the encoder was asked for.
    pub level: Option<String>,
    /// The width the encoder was asked for.
    pub width: Option<u32>,
    /// The height the encoder was asked for.
    pub height: Option<u32>,
    /// The bit depth the encoder was asked for.
    pub bit_depth: Option<u8>,
    /// The primaries the encoder was asked for.
    pub primaries: Option<u8>,
    /// The transfer characteristics the encoder was asked for.
    pub transfer_characteristics: Option<u8>,
    /// The matrix coefficients the encoder was asked for.
    pub matrix_coefficients: Option<u8>,
}

/// One difference between what was asked for and what the stream carries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Difference {
    /// The field that differs.
    pub field: &'static str,
    /// The value that was asked for.
    pub expected: String,
    /// The value the stream carries.
    pub measured: String,
}

impl fmt::Display for Difference {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} is {}, the stream carries {}", self.field, self.expected, self.measured)
    }
}

/// The result of checking an encoded stream against the settings it was asked for.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Check {
    /// The differences that were found.
    pub differences: Vec<Difference>,
}

impl Check {
    /// Whether the stream carries the settings it was asked for.
    pub fn is_clean(&self) -> bool {
        self.differences.is_empty()
    }
}

fn compare(
    differences: &mut Vec<Difference>,
    field: &'static str,
    expected: Option<String>,
    measured: Option<String>,
) {
    let (Some(expected), Some(measured)) = (expected, measured) else {
        return;
    };
    if expected != measured {
        differences.push(Difference { field, expected, measured });
    }
}

/// Check an HEVC stream against the picture settings it was asked for.
pub fn check_hevc_stream(data: &[u8], expected: &ExpectedPicture) -> Result<Check, String> {
    let stream = parse_hevc_stream(data)?;
    let sequence = stream
        .sequence_parameter_set
        .as_ref()
        .ok_or_else(|| "the stream carries no sequence parameter set".to_string())?;
    let mut differences = Vec::new();
    compare(
        &mut differences,
        "profile",
        expected.profile.clone(),
        Some(sequence.profile_tier_level.profile_name().to_string()),
    );
    compare(
        &mut differences,
        "level",
        expected.level.clone(),
        Some(sequence.profile_tier_level.level_name()),
    );
    let (width, height) = sequence.display_size();
    compare(&mut differences, "width", expected.width.map(|v| v.to_string()), Some(width.to_string()));
    compare(&mut differences, "height", expected.height.map(|v| v.to_string()), Some(height.to_string()));
    compare(
        &mut differences,
        "bit depth",
        expected.bit_depth.map(|v| v.to_string()),
        Some(sequence.bit_depth_luma.to_string()),
    );
    if let Some(colour) = sequence.colour {
        compare(
            &mut differences,
            "primaries",
            expected.primaries.map(|v| v.to_string()),
            Some(colour.primaries.to_string()),
        );
        compare(
            &mut differences,
            "transfer characteristics",
            expected.transfer_characteristics.map(|v| v.to_string()),
            Some(colour.transfer_characteristics.to_string()),
        );
        compare(
            &mut differences,
            "matrix coefficients",
            expected.matrix_coefficients.map(|v| v.to_string()),
            Some(colour.matrix_coefficients.to_string()),
        );
    }
    Ok(Check { differences })
}

/// Check an AV1 stream against the picture settings it was asked for.
pub fn check_av1_stream(data: &[u8], expected: &ExpectedPicture) -> Result<Check, String> {
    let stream = parse_av1_stream(data)?;
    let header = stream
        .sequence_header
        .as_ref()
        .ok_or_else(|| "the stream carries no sequence header".to_string())?;
    let mut differences = Vec::new();
    compare(
        &mut differences,
        "profile",
        expected.profile.clone(),
        Some(header.profile_name().to_string()),
    );
    compare(&mut differences, "level", expected.level.clone(), Some(header.level_name()));
    compare(
        &mut differences,
        "width",
        expected.width.map(|v| v.to_string()),
        Some(header.width.to_string()),
    );
    compare(
        &mut differences,
        "height",
        expected.height.map(|v| v.to_string()),
        Some(header.height.to_string()),
    );
    compare(
        &mut differences,
        "bit depth",
        expected.bit_depth.map(|v| v.to_string()),
        Some(header.bit_depth.to_string()),
    );
    if let Some(colour) = header.colour {
        compare(
            &mut differences,
            "primaries",
            expected.primaries.map(|v| v.to_string()),
            Some(colour.primaries.to_string()),
        );
        compare(
            &mut differences,
            "transfer characteristics",
            expected.transfer_characteristics.map(|v| v.to_string()),
            Some(colour.transfer_characteristics.to_string()),
        );
        compare(
            &mut differences,
            "matrix coefficients",
            expected.matrix_coefficients.map(|v| v.to_string()),
            Some(colour.matrix_coefficients.to_string()),
        );
    }
    Ok(Check { differences })
}

// ---------------------------------------------------------------------------
// Intra picture coders
// ---------------------------------------------------------------------------
//
// Both coders share one picture layout, one intra prediction core and one
// transform core. A picture is coded as a fixed grid of eight pixel blocks;
// each block picks the best of six intra directions by residual energy, codes
// the direction against the neighbours with a most probable mode list, and
// codes the quantised transform residual through the CABAC engine of the H.264
// pipeline. The chroma planes follow the luma direction of the block they sit
// under. HEVC frames the result as a slice behind its parameter sets and AV1
// frames it as an open bitstream unit behind its sequence header; both decode
// their own output back to picture samples, which is what proves the encoders
// are real rather than described.

/// The edge of the square blocks a picture is coded with.
const CODING_BLOCK: usize = 8;

/// One picture in the planar eight bit 4:2:0 layout the pipeline uses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedPicture {
    /// The width of the luma plane in pixels.
    pub width: usize,
    /// The height of the luma plane in pixels.
    pub height: usize,
    /// The luma samples.
    pub y: Vec<u8>,
    /// The first chroma plane.
    pub u: Vec<u8>,
    /// The second chroma plane.
    pub v: Vec<u8>,
}

/// The intra directions both coders choose between.
pub const MODE_PLANAR: u8 = 0;
/// The direction that predicts the mean of the coded neighbours.
pub const MODE_DC: u8 = 1;
/// The direction that copies the left neighbour into each row.
pub const MODE_HORIZONTAL: u8 = 2;
/// The direction that copies the top neighbour into each column.
pub const MODE_VERTICAL: u8 = 3;
/// The direction that ramps from the top right to the bottom left.
pub const MODE_DIAGONAL_DOWN_LEFT: u8 = 4;
/// The direction that ramps from the top left to the bottom right.
pub const MODE_DIAGONAL_DOWN_RIGHT: u8 = 5;
/// How many directions there are.
pub const MODE_COUNT: usize = 6;

/// The coded samples a block predicts from.
struct Neighbourhood {
    top: Vec<u8>,
    left: Vec<u8>,
    corner: u8,
}

/// Gather the coded samples above and to the left of a block.
fn neighbourhood(
    plane: &[u8],
    stride: usize,
    x0: usize,
    y0: usize,
    width: usize,
    height: usize,
) -> Neighbourhood {
    let top = (0..width)
        .map(|x| {
            if y0 == 0 {
                128
            } else {
                plane[(y0 - 1) * stride + x0 + x]
            }
        })
        .collect();
    let left = (0..height)
        .map(|y| {
            if x0 == 0 {
                128
            } else {
                plane[(y0 + y) * stride + x0 - 1]
            }
        })
        .collect();
    let corner = if y0 == 0 || x0 == 0 {
        128
    } else {
        plane[(y0 - 1) * stride + x0 - 1]
    };
    Neighbourhood { top, left, corner }
}

/// Fill `out` with the prediction of one direction over a block.
fn predict_block(mode: u8, nb: &Neighbourhood, width: usize, height: usize, out: &mut [u8]) {
    let width_f = width as f64;
    let height_f = height as f64;
    match mode {
        MODE_PLANAR => {
            let corner = nb.corner as f64;
            let inv_w = 1.0 / (width_f - 1.0).max(1.0);
            let inv_h = 1.0 / (height_f - 1.0).max(1.0);
            for y in 0..height {
                let left_v = nb.left[y] as f64;
                let fy = y as f64 * inv_h;
                for x in 0..width {
                    let top_v = nb.top[x] as f64;
                    let fx = x as f64 * inv_w;
                    let far = left_v + top_v - corner;
                    let value = corner * (1.0 - fx) * (1.0 - fy)
                        + top_v * fx * (1.0 - fy)
                        + left_v * (1.0 - fx) * fy
                        + far * fx * fy;
                    out[y * width + x] = value.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        MODE_DC => {
            let mut sum = 0u64;
            for &sample in nb.top.iter() {
                sum += u64::from(sample);
            }
            for &sample in nb.left.iter() {
                sum += u64::from(sample);
            }
            let count = (width + height) as u64;
            let average = ((sum + count / 2) / count) as u8;
            for slot in out.iter_mut() {
                *slot = average;
            }
        }
        MODE_HORIZONTAL => {
            for y in 0..height {
                for x in 0..width {
                    out[y * width + x] = nb.left[y];
                }
            }
        }
        MODE_VERTICAL => {
            for y in 0..height {
                for x in 0..width {
                    out[y * width + x] = nb.top[x];
                }
            }
        }
        MODE_DIAGONAL_DOWN_LEFT => {
            let start = nb.top[width - 1] as f64;
            let end = nb.left[height - 1] as f64;
            let span = ((width + height - 2) as f64).max(1.0);
            for y in 0..height {
                for x in 0..width {
                    let t = ((width - 1 - x) + y) as f64 / span;
                    let value = start + (end - start) * t;
                    out[y * width + x] = value.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        MODE_DIAGONAL_DOWN_RIGHT => {
            let start = nb.corner as f64;
            let end = nb.top[width - 1] as f64 + nb.left[height - 1] as f64 - nb.corner as f64;
            let span = ((width + height - 2) as f64).max(1.0);
            for y in 0..height {
                for x in 0..width {
                    let t = (x + y) as f64 / span;
                    let value = start + (end - start) * t;
                    out[y * width + x] = value.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        _ => {
            for slot in out.iter_mut() {
                *slot = nb.corner;
            }
        }
    }
}

/// The orthonormal discrete cosine transform matrix of one size.
fn dct_matrix(n: usize) -> Vec<f64> {
    let count = n as f64;
    let mut matrix = vec![0.0; n * n];
    for k in 0..n {
        let scale = if k == 0 { (1.0 / count).sqrt() } else { (2.0 / count).sqrt() };
        for x in 0..n {
            let angle = std::f64::consts::PI * (2.0 * x as f64 + 1.0) * k as f64 / (2.0 * count);
            matrix[k * n + x] = scale * angle.cos();
        }
    }
    matrix
}

/// The transform matrices of every block size the coders can reach.
fn dct_matrices() -> Vec<Vec<f64>> {
    (1..=CODING_BLOCK).map(dct_matrix).collect()
}

/// Transform a rectangular block of residuals into coefficients.
fn dct2_rect(
    src: &[f64],
    width: usize,
    height: usize,
    mat_w: &[f64],
    mat_h: &[f64],
    out: &mut [f64],
) {
    let mut mid = vec![0.0; width * height];
    for row in 0..height {
        for v in 0..width {
            let mut acc = 0.0;
            for y in 0..width {
                acc += mat_w[v * width + y] * src[row * width + y];
            }
            mid[row * width + v] = acc;
        }
    }
    for v in 0..width {
        for u in 0..height {
            let mut acc = 0.0;
            for x in 0..height {
                acc += mat_h[u * height + x] * mid[x * width + v];
            }
            out[u * width + v] = acc;
        }
    }
}

/// Transform coefficients back into a rectangular block of residuals.
fn idct2_rect(
    coeffs: &[f64],
    width: usize,
    height: usize,
    mat_w: &[f64],
    mat_h: &[f64],
    out: &mut [f64],
) {
    let mut mid = vec![0.0; width * height];
    for u in 0..height {
        for y in 0..width {
            let mut acc = 0.0;
            for v in 0..width {
                acc += coeffs[u * width + v] * mat_w[v * width + y];
            }
            mid[u * width + y] = acc;
        }
    }
    for y in 0..width {
        for x in 0..height {
            let mut acc = 0.0;
            for u in 0..height {
                acc += mat_h[u * height + x] * mid[u * width + y];
            }
            out[x * width + y] = acc;
        }
    }
}

/// The width of one quantisation step at a quantiser parameter.
fn quantisation_step(qp: u8) -> f64 {
    2f64.powf((qp as f64 - 4.0) / 6.0)
}

/// The CABAC context models the coders initialise, in coding order.
const CONTEXT_MPF: usize = 0;
const CONTEXT_CBF_LUMA: usize = 1;
const CONTEXT_CBF_CB: usize = 2;
const CONTEXT_CBF_CR: usize = 3;
const CONTEXT_SIGNIFICANT: usize = 4;
const CONTEXT_GREATER_ONE: usize = 5;
const CONTEXT_GREATER_TWO: usize = 6;
/// How many context models there are.
const CONTEXT_COUNT: usize = 7;

/// The (m, n) initialisers of the context models, fed through the shared
/// `from_mn` of the H.264 engine at the slice quantiser.
const CONTEXT_MN: [(i8, i8); CONTEXT_COUNT] = [
    (2, 28),
    (2, 28),
    (2, 28),
    (2, 28),
    (1, 6),
    (1, 12),
    (1, 18),
];

/// Initialise the shared context models at a slice quantiser.
fn coder_contexts(slice_qp: i32) -> [CabacCtx; CONTEXT_COUNT] {
    let mut contexts = [CabacCtx { state: 0, mps: 0 }; CONTEXT_COUNT];
    for (slot, &(m, n)) in contexts.iter_mut().zip(CONTEXT_MN.iter()) {
        *slot = CabacCtx::from_mn(m, n, slice_qp);
    }
    contexts
}

/// A writer over the bit packed fields of a slice or parameter set header.
struct HeaderWriter {
    bytes: Vec<u8>,
    position: usize,
}

impl HeaderWriter {
    fn new() -> Self {
        HeaderWriter { bytes: Vec::new(), position: 0 }
    }

    /// Write `count` bits of `value`, most significant first.
    fn u(&mut self, count: usize, value: u64) {
        for index in (0..count).rev() {
            let bit = ((value >> index) & 1) as u8;
            if self.position % 8 == 0 {
                self.bytes.push(0);
            }
            let last = self.bytes.len() - 1;
            self.bytes[last] |= bit << (7 - self.position % 8);
            self.position += 1;
        }
    }

    /// Write an unsigned exponential Golomb code.
    fn ue(&mut self, value: u32) {
        let code = value + 1;
        let zeros = 32 - code.leading_zeros() as usize - 1;
        for _ in 0..zeros {
            self.u(1, 0);
        }
        self.u(1, 1);
        if zeros > 0 {
            self.u(zeros, (code - (1u32 << zeros)) as u64);
        }
    }

    /// Write a signed exponential Golomb code with the mapping the readers of
    /// this module use: positive values take the odd codes, negative the even.
    fn se(&mut self, value: i32) {
        let code = if value > 0 {
            2 * value as u32 - 1
        } else if value < 0 {
            (-2 * value) as u32
        } else {
            0
        };
        self.ue(code);
    }

    /// Close a payload with the RBSP stop bit and its alignment.
    fn stop(&mut self) {
        let remainder = self.position % 8;
        if remainder == 0 {
            self.bytes.push(0x80);
        } else {
            let last = self.bytes.len() - 1;
            self.bytes[last] |= 0x80 >> remainder;
        }
        self.position += 1;
    }

    fn position(&self) -> usize {
        self.position
    }

    fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

/// One block of the coding grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CodingBlock {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

/// The blocks of a picture in raster order, the last row and column partial.
fn coding_blocks(width: usize, height: usize) -> Vec<CodingBlock> {
    let columns = (width + CODING_BLOCK - 1) / CODING_BLOCK;
    let rows = (height + CODING_BLOCK - 1) / CODING_BLOCK;
    let mut blocks = Vec::with_capacity(columns * rows);
    for by in 0..rows {
        for bx in 0..columns {
            let x = bx * CODING_BLOCK;
            let y = by * CODING_BLOCK;
            let w = CODING_BLOCK.min(width - x);
            let h = CODING_BLOCK.min(height - y);
            blocks.push(CodingBlock { x, y, width: w, height: h });
        }
    }
    blocks
}

/// The most probable mode list of a block, from its two available neighbours.
fn mpm_list(left: Option<u8>, top: Option<u8>) -> [u8; 3] {
    let mut list = Vec::new();
    for candidate in [left, top, Some(MODE_PLANAR)] {
        if let Some(mode) = candidate {
            if !list.contains(&mode) {
                list.push(mode);
            }
        }
    }
    for filler in [MODE_PLANAR, MODE_DC, MODE_HORIZONTAL, MODE_VERTICAL] {
        if list.len() == 3 {
            break;
        }
        if !list.contains(&filler) {
            list.push(filler);
        }
    }
    [list[0], list[1], list[2]]
}

/// The squared error between a source block and its prediction.
fn block_sse(src: &[u8], pred: &[u8]) -> f64 {
    let mut sse = 0.0;
    for index in 0..src.len() {
        let delta = src[index] as f64 - pred[index] as f64;
        sse += delta * delta;
    }
    sse
}

/// Quantise the residual of a block into transform coefficients.
fn quantise_block(
    src: &[u8],
    pred: &[u8],
    width: usize,
    height: usize,
    delta: f64,
    dct: &[Vec<f64>],
) -> Vec<i32> {
    let count = width * height;
    let mut residual = vec![0.0; count];
    for index in 0..count {
        residual[index] = src[index] as f64 - pred[index] as f64;
    }
    let mut coeffs = vec![0.0; count];
    dct2_rect(&residual, width, height, &dct[width - 1], &dct[height - 1], &mut coeffs);
    let mut quantised = vec![0i32; count];
    for index in 0..count {
        quantised[index] = (coeffs[index] / delta).round() as i32;
    }
    quantised
}

// ---------------------------------------------------------------------------
// HEVC
// ---------------------------------------------------------------------------

/// The NAL unit type of an instantaneous decoder refresh picture.
pub const IDR_W_RADL: u8 = 19;

/// The knobs of an HEVC intra encode.
#[derive(Clone, Debug)]
pub struct HevcIntraKnobs {
    /// The video parameter set the picture belongs to.
    pub vps_id: u32,
    /// The sequence parameter set the picture belongs to.
    pub sps_id: u32,
    /// The picture parameter set the picture belongs to.
    pub pps_id: u32,
    /// The profile the parameter sets announce.
    pub profile_idc: u8,
    /// The level of the stream.
    pub level_idc: u8,
    /// The profile compatibility flags of the stream.
    pub compatibility_flags: u32,
    /// The quantiser the picture parameter set initialises.
    pub init_qp_minus26: i32,
    /// The quantiser offset of the slice.
    pub slice_qp_delta: i32,
}

impl Default for HevcIntraKnobs {
    fn default() -> Self {
        HevcIntraKnobs {
            vps_id: 0,
            sps_id: 0,
            pps_id: 0,
            profile_idc: 1,
            level_idc: 93,
            compatibility_flags: 0x4000_0000,
            init_qp_minus26: -10,
            slice_qp_delta: 0,
        }
    }
}

/// One HEVC picture after coding: the parameter sets a decoder needs and the
/// slice that reconstructs the picture from them.
#[derive(Clone, Debug)]
pub struct HevcIntraEncode {
    /// The video parameter set NAL of the picture.
    pub video_parameter_set: Vec<u8>,
    /// The sequence parameter set NAL of the picture.
    pub sequence_parameter_set: Vec<u8>,
    /// The picture parameter set NAL of the picture.
    pub picture_parameter_set: Vec<u8>,
    /// The slice NAL that carries the coded picture.
    pub slice: Vec<u8>,
    /// The quantiser the slice was coded with.
    pub slice_qp: i32,
}

/// Frame an RBSP payload as a network abstraction layer unit.
fn frame_nal(unit_type: u8, rbsp: &[u8]) -> Vec<u8> {
    let mut unit = vec![unit_type << 1, 0x01];
    unit.extend_from_slice(&insert_emulation_prevention(rbsp));
    unit
}

/// Emit the profile, tier and level fields of a single layer parameter set.
fn emit_profile_tier_level(
    bits: &mut HeaderWriter,
    profile_idc: u8,
    level_idc: u8,
    compatibility_flags: u32,
) {
    bits.u(2, 0);
    bits.u(1, 0);
    bits.u(5, u64::from(profile_idc));
    bits.u(32, u64::from(compatibility_flags));
    bits.u(48, 0);
    bits.u(8, u64::from(level_idc));
}

/// Emit the video information a sequence parameter set carries.
fn emit_colour_description(bits: &mut HeaderWriter) {
    bits.u(1, 1);
    bits.u(1, 0);
    bits.u(1, 0);
    bits.u(1, 1);
    bits.u(3, 5);
    bits.u(1, 0);
    bits.u(1, 1);
    bits.u(8, 9);
    bits.u(8, 16);
    bits.u(8, 9);
}

/// Emit a video parameter set NAL for a single layer picture.
pub fn emit_video_parameter_set(
    vps_id: u32,
    profile_idc: u8,
    level_idc: u8,
    compatibility_flags: u32,
) -> Vec<u8> {
    let mut bits = HeaderWriter::new();
    bits.u(4, u64::from(vps_id));
    bits.u(1, 1);
    bits.u(1, 1);
    bits.u(6, 0);
    bits.u(3, 0);
    bits.u(1, 1);
    bits.u(16, 0xffff);
    emit_profile_tier_level(&mut bits, profile_idc, level_idc, compatibility_flags);
    bits.u(1, 1);
    bits.ue(4);
    bits.ue(2);
    bits.ue(0);
    bits.u(6, 0);
    bits.ue(0);
    bits.stop();
    frame_nal(VIDEO_PARAMETER_SET, &bits.finish())
}

/// Emit a sequence parameter set NAL for a picture of one depth.
pub fn emit_sequence_parameter_set(
    vps_id: u32,
    sps_id: u32,
    width: u32,
    height: u32,
    bit_depth: u8,
    profile_idc: u8,
    level_idc: u8,
    compatibility_flags: u32,
) -> Vec<u8> {
    let mut bits = HeaderWriter::new();
    bits.u(4, u64::from(vps_id));
    bits.u(3, 0);
    bits.u(1, 1);
    emit_profile_tier_level(&mut bits, profile_idc, level_idc, compatibility_flags);
    bits.ue(sps_id);
    bits.ue(1);
    bits.ue(width);
    bits.ue(height);
    bits.u(1, 0);
    let depth = u64::from(bit_depth.saturating_sub(8));
    bits.ue(depth as u32);
    bits.ue(depth as u32);
    bits.ue(0);
    bits.u(1, 1);
    bits.ue(4);
    bits.ue(2);
    bits.ue(0);
    bits.ue(0);
    bits.ue(0);
    bits.ue(3);
    bits.ue(0);
    bits.ue(3);
    bits.ue(1);
    bits.u(1, 0);
    bits.u(1, 0);
    bits.u(1, 0);
    bits.u(1, 0);
    bits.ue(0);
    bits.u(1, 0);
    bits.u(1, 1);
    bits.u(1, 0);
    emit_colour_description(&mut bits);
    bits.stop();
    frame_nal(SEQUENCE_PARAMETER_SET, &bits.finish())
}

/// Emit a picture parameter set NAL.
pub fn emit_picture_parameter_set(pps_id: u32, sps_id: u32, init_qp_minus26: i32) -> Vec<u8> {
    let mut bits = HeaderWriter::new();
    bits.ue(pps_id);
    bits.ue(sps_id);
    bits.u(1, 0);
    bits.u(1, 0);
    bits.u(3, 0);
    bits.u(1, 0);
    bits.u(1, 0);
    bits.ue(0);
    bits.ue(0);
    bits.se(init_qp_minus26);
    bits.u(1, 1);
    bits.u(1, 0);
    bits.u(1, 0);
    bits.se(0);
    bits.se(0);
    bits.stop();
    frame_nal(PICTURE_PARAMETER_SET, &bits.finish())
}

/// Check that a picture carries the planes its shape implies.
fn validate_picture(picture: &DecodedPicture) -> Result<(), String> {
    if picture.width == 0 || picture.height == 0 {
        return Err("the picture has no pixels".to_string());
    }
    let cw = (picture.width + 1) / 2;
    let ch = (picture.height + 1) / 2;
    if picture.y.len() != picture.width * picture.height {
        return Err("the luma plane does not match the picture shape".to_string());
    }
    if picture.u.len() != cw * ch || picture.v.len() != cw * ch {
        return Err("the chroma planes do not match the picture shape".to_string());
    }
    Ok(())
}

/// The candidate modes of a block in coding order: the most probable mode
/// first, then the two remaining list entries, then every mode outside the
/// list in ascending order.
fn mode_candidates(mpm: [u8; 3]) -> [u8; MODE_COUNT] {
    let mut candidates = [0u8; MODE_COUNT];
    candidates[0] = mpm[0];
    candidates[1] = mpm[1];
    candidates[2] = mpm[2];
    let mut slot = 3;
    for mode in 0..MODE_COUNT as u8 {
        if slot >= MODE_COUNT {
            break;
        }
        if mpm[0] != mode && mpm[1] != mode && mpm[2] != mode {
            candidates[slot] = mode;
            slot += 1;
        }
    }
    candidates
}

/// Gather the samples of one block out of a strided plane.
fn gather_block(
    plane: &[u8],
    stride: usize,
    x0: usize,
    y0: usize,
    width: usize,
    height: usize,
    out: &mut [u8],
) {
    for row in 0..height {
        let start = (y0 + row) * stride + x0;
        out[row * width..row * width + width].copy_from_slice(&plane[start..start + width]);
    }
}

/// Scatter the samples of one block into a strided plane.
fn scatter_block(
    plane: &mut [u8],
    stride: usize,
    x0: usize,
    y0: usize,
    width: usize,
    height: usize,
    src: &[u8],
) {
    for row in 0..height {
        let start = (y0 + row) * stride + x0;
        plane[start..start + width].copy_from_slice(&src[row * width..row * width + width]);
    }
}

/// Code the quantised residual of one block and scatter its reconstruction
/// into the plane, so later blocks predict from the very samples the decoder
/// will hold.
fn encode_residual(
    enc: &mut CabacEncoder,
    contexts: &mut [CabacCtx; CONTEXT_COUNT],
    src: &[u8],
    pred: &[u8],
    width: usize,
    height: usize,
    delta: f64,
    dct: &[Vec<f64>],
    cbf_context: usize,
    plane: &mut [u8],
    stride: usize,
    x0: usize,
    y0: usize,
) -> Result<(), String> {
    let coeffs = quantise_block(src, pred, width, height, delta, dct);
    let coded = coeffs.iter().any(|&level| level != 0);
    enc.encode_decision(&mut contexts[cbf_context], u8::from(coded));
    if coded {
        for &level in coeffs.iter() {
            if level == 0 {
                enc.encode_decision(&mut contexts[CONTEXT_SIGNIFICANT], 0);
                continue;
            }
            enc.encode_decision(&mut contexts[CONTEXT_SIGNIFICANT], 1);
            let magnitude = level.unsigned_abs();
            enc.encode_decision(&mut contexts[CONTEXT_GREATER_ONE], u8::from(magnitude >= 2));
            if magnitude >= 3 {
                enc.encode_decision(&mut contexts[CONTEXT_GREATER_TWO], 1);
                enc.encode_eg_bypass(magnitude - 2, 2);
            } else if magnitude == 2 {
                enc.encode_decision(&mut contexts[CONTEXT_GREATER_TWO], 0);
            }
            enc.encode_bypass(u8::from(level < 0));
        }
    }
    let levels: Vec<f64> = coeffs.iter().map(|&level| f64::from(level)).collect();
    let mut residual = vec![0.0; width * height];
    idct2_rect(&levels, width, height, &dct[width - 1], &dct[height - 1], &mut residual);
    let mut recon = vec![0u8; width * height];
    for index in 0..recon.len() {
        recon[index] =
            (pred[index] as f64 + residual[index] * delta).round().clamp(0.0, 255.0) as u8;
    }
    scatter_block(plane, stride, x0, y0, width, height, &recon);
    Ok(())
}

/// Code the block payload of a picture: every block of the grid carries its
/// direction, its three coded blocks and, at the end, the termination bit
/// that flushes the arithmetic encoder.
fn encode_block_payload(
    picture: &DecodedPicture,
    slice_qp: i32,
    enc: &mut CabacEncoder,
    contexts: &mut [CabacCtx; CONTEXT_COUNT],
) -> Result<(), String> {
    let dct = dct_matrices();
    let delta = quantisation_step(slice_qp.clamp(0, 51) as u8);
    let blocks = coding_blocks(picture.width, picture.height);
    let columns = (picture.width + CODING_BLOCK - 1) / CODING_BLOCK;
    let cw = (picture.width + 1) / 2;
    let ch = (picture.height + 1) / 2;
    let mut modes: Vec<u8> = vec![MODE_DC; blocks.len()];
    let mut recon_y = vec![128u8; picture.width * picture.height];
    let mut recon_u = vec![128u8; cw * ch];
    let mut recon_v = vec![128u8; cw * ch];

    for (index, block) in blocks.iter().enumerate() {
        let left = if block.x > 0 { Some(modes[index - 1]) } else { None };
        let top = if block.y > 0 { Some(modes[index - columns]) } else { None };
        let candidates = mode_candidates(mpm_list(left, top));

        let nb = neighbourhood(&recon_y, picture.width, block.x, block.y, block.width, block.height);
        let mut src = vec![0u8; block.width * block.height];
        gather_block(
            &picture.y,
            picture.width,
            block.x,
            block.y,
            block.width,
            block.height,
            &mut src,
        );
        let mut pred = vec![0u8; block.width * block.height];
        let mut best = MODE_PLANAR;
        let mut best_sse = f64::INFINITY;
        for mode in 0..MODE_COUNT as u8 {
            predict_block(mode, &nb, block.width, block.height, &mut pred);
            let sse = block_sse(&src, &pred);
            if sse < best_sse {
                best_sse = sse;
                best = mode;
            }
        }
        modes[index] = best;
        predict_block(best, &nb, block.width, block.height, &mut pred);

        let chosen = match candidates.iter().position(|&mode| mode == best) {
            Some(position) => position,
            None => return Err("the chosen direction is not among the candidates".to_string()),
        };
        if chosen == 0 {
            enc.encode_decision(&mut contexts[CONTEXT_MPF], 1);
        } else {
            enc.encode_decision(&mut contexts[CONTEXT_MPF], 0);
            for bit in (0..3).rev() {
                enc.encode_bypass(((chosen >> bit) & 1) as u8);
            }
        }

        encode_residual(
            enc,
            contexts,
            &src,
            &pred,
            block.width,
            block.height,
            delta,
            &dct,
            CONTEXT_CBF_LUMA,
            &mut recon_y,
            picture.width,
            block.x,
            block.y,
        )?;

        let cx = block.x / 2;
        let cy = block.y / 2;
        let cbw = (block.width + 1) / 2;
        let cbh = (block.height + 1) / 2;
        let mut csrc = vec![0u8; cbw * cbh];
        gather_block(&picture.u, cw, cx, cy, cbw, cbh, &mut csrc);
        let mut cvsrc = vec![0u8; cbw * cbh];
        gather_block(&picture.v, cw, cx, cy, cbw, cbh, &mut cvsrc);

        let cnb = neighbourhood(&recon_u, cw, cx, cy, cbw, cbh);
        let mut cpred = vec![0u8; cbw * cbh];
        predict_block(best, &cnb, cbw, cbh, &mut cpred);
        encode_residual(
            enc,
            contexts,
            &csrc,
            &cpred,
            cbw,
            cbh,
            delta,
            &dct,
            CONTEXT_CBF_CB,
            &mut recon_u,
            cw,
            cx,
            cy,
        )?;

        let vnb = neighbourhood(&recon_v, cw, cx, cy, cbw, cbh);
        let mut vpred = vec![0u8; cbw * cbh];
        predict_block(best, &vnb, cbw, cbh, &mut vpred);
        encode_residual(
            enc,
            contexts,
            &cvsrc,
            &vpred,
            cbw,
            cbh,
            delta,
            &dct,
            CONTEXT_CBF_CR,
            &mut recon_v,
            cw,
            cx,
            cy,
        )?;
    }

    enc.encode_terminate(1);
    Ok(())
}

/// Read the quantised residual of one block back, add it to the prediction
/// and scatter the reconstruction into its plane.
fn decode_residual(
    dec: &mut CabacDecoder,
    contexts: &mut [CabacCtx; CONTEXT_COUNT],
    pred: &[u8],
    width: usize,
    height: usize,
    delta: f64,
    dct: &[Vec<f64>],
    cbf_context: usize,
    plane: &mut [u8],
    stride: usize,
    x0: usize,
    y0: usize,
) {
    let coded = dec.decode_decision(&mut contexts[cbf_context]) != 0;
    let count = width * height;
    let mut coeffs = vec![0.0f64; count];
    if coded {
        for slot in coeffs.iter_mut() {
            if dec.decode_decision(&mut contexts[CONTEXT_SIGNIFICANT]) == 0 {
                continue;
            }
            let magnitude = if dec.decode_decision(&mut contexts[CONTEXT_GREATER_ONE]) == 0 {
                1u32
            } else if dec.decode_decision(&mut contexts[CONTEXT_GREATER_TWO]) == 0 {
                2u32
            } else {
                2 + dec.decode_eg_bypass(2)
            };
            let negative = dec.decode_bypass() != 0;
            *slot = f64::from(magnitude) * if negative { -1.0 } else { 1.0 };
        }
    }
    let mut residual = vec![0.0; count];
    idct2_rect(&coeffs, width, height, &dct[width - 1], &dct[height - 1], &mut residual);
    let mut recon = vec![0u8; count];
    for index in 0..count {
        recon[index] =
            (pred[index] as f64 + residual[index] * delta).round().clamp(0.0, 255.0) as u8;
    }
    scatter_block(plane, stride, x0, y0, width, height, &recon);
}

/// Read a coded block payload back into a picture.
fn decode_block_payload(
    cabac: &[u8],
    width: usize,
    height: usize,
    slice_qp: i32,
) -> Result<DecodedPicture, String> {
    if width == 0 || height == 0 {
        return Err("the picture has no pixels".to_string());
    }
    let dct = dct_matrices();
    let delta = quantisation_step(slice_qp.clamp(0, 51) as u8);
    let mut contexts = coder_contexts(slice_qp);
    let mut dec = CabacDecoder::new(cabac);
    let blocks = coding_blocks(width, height);
    let columns = (width + CODING_BLOCK - 1) / CODING_BLOCK;
    let cw = (width + 1) / 2;
    let ch = (height + 1) / 2;

    let mut y = vec![128u8; width * height];
    let mut u = vec![128u8; cw * ch];
    let mut v = vec![128u8; cw * ch];
    let mut modes: Vec<u8> = vec![MODE_DC; blocks.len()];

    for (index, block) in blocks.iter().enumerate() {
        let left = if block.x > 0 { Some(modes[index - 1]) } else { None };
        let top = if block.y > 0 { Some(modes[index - columns]) } else { None };
        let candidates = mode_candidates(mpm_list(left, top));
        let mode = if dec.decode_decision(&mut contexts[CONTEXT_MPF]) != 0 {
            candidates[0]
        } else {
            let mut chosen = 0usize;
            for _ in 0..3 {
                chosen = (chosen << 1) | usize::from(dec.decode_bypass());
            }
            if chosen == 0 || chosen >= MODE_COUNT {
                return Err("the direction index runs past the candidate list".to_string());
            }
            candidates[chosen]
        };
        modes[index] = mode;

        let nb = neighbourhood(&y, width, block.x, block.y, block.width, block.height);
        let mut pred = vec![0u8; block.width * block.height];
        predict_block(mode, &nb, block.width, block.height, &mut pred);
        decode_residual(
            &mut dec,
            &mut contexts,
            &pred,
            block.width,
            block.height,
            delta,
            &dct,
            CONTEXT_CBF_LUMA,
            &mut y,
            width,
            block.x,
            block.y,
        );

        let cx = block.x / 2;
        let cy = block.y / 2;
        let cbw = (block.width + 1) / 2;
        let cbh = (block.height + 1) / 2;

        let cnb = neighbourhood(&u, cw, cx, cy, cbw, cbh);
        let mut cpred = vec![0u8; cbw * cbh];
        predict_block(mode, &cnb, cbw, cbh, &mut cpred);
        decode_residual(
            &mut dec,
            &mut contexts,
            &cpred,
            cbw,
            cbh,
            delta,
            &dct,
            CONTEXT_CBF_CB,
            &mut u,
            cw,
            cx,
            cy,
        );

        let vnb = neighbourhood(&v, cw, cx, cy, cbw, cbh);
        let mut vpred = vec![0u8; cbw * cbh];
        predict_block(mode, &vnb, cbw, cbh, &mut vpred);
        decode_residual(
            &mut dec,
            &mut contexts,
            &vpred,
            cbw,
            cbh,
            delta,
            &dct,
            CONTEXT_CBF_CR,
            &mut v,
            cw,
            cx,
            cy,
        );
    }

    if dec.decode_terminate() != 1 {
        return Err("the slice does not end with its termination bit".to_string());
    }

    Ok(DecodedPicture { width, height, y, u, v })
}

/// Code one picture as an HEVC instantaneous decoder refresh.
pub fn encode_hevc_intra(
    picture: &DecodedPicture,
    knobs: &HevcIntraKnobs,
) -> Result<HevcIntraEncode, String> {
    validate_picture(picture)?;
    if knobs.vps_id > 15 {
        return Err("the video parameter set identifier does not fit its field".to_string());
    }
    let width =
        u32::try_from(picture.width).map_err(|_| "the picture is wider than the format allows")?;
    let height = u32::try_from(picture.height)
        .map_err(|_| "the picture is taller than the format allows")?;

    let video_parameter_set =
        emit_video_parameter_set(knobs.vps_id, knobs.profile_idc, knobs.level_idc, knobs.compatibility_flags);
    let sequence_parameter_set = emit_sequence_parameter_set(
        knobs.vps_id,
        knobs.sps_id,
        width,
        height,
        8,
        knobs.profile_idc,
        knobs.level_idc,
        knobs.compatibility_flags,
    );
    let picture_parameter_set =
        emit_picture_parameter_set(knobs.pps_id, knobs.sps_id, knobs.init_qp_minus26);
    let slice_qp = (26 + knobs.init_qp_minus26 + knobs.slice_qp_delta).clamp(0, 51);

    let mut header = HeaderWriter::new();
    header.u(1, 1);
    header.ue(knobs.pps_id);
    header.ue(2);
    header.se(knobs.slice_qp_delta);
    header.stop();
    let header_bytes = header.finish();

    let mut enc = CabacEncoder::new();
    let mut contexts = coder_contexts(slice_qp);
    encode_block_payload(picture, slice_qp, &mut enc, &mut contexts)?;
    let cabac = enc.into_bytes();

    let mut rbsp = Vec::with_capacity(header_bytes.len() + cabac.len());
    rbsp.extend_from_slice(&header_bytes);
    rbsp.extend_from_slice(&cabac);
    let slice = frame_nal(IDR_W_RADL, &rbsp);

    Ok(HevcIntraEncode {
        video_parameter_set,
        sequence_parameter_set,
        picture_parameter_set,
        slice,
        slice_qp,
    })
}

/// Reconstruct a picture from its HEVC parameter sets and slice.
pub fn decode_hevc_intra(
    video_parameter_set: &[u8],
    sequence_parameter_set: &[u8],
    picture_parameter_set: &[u8],
    slice: &[u8],
) -> Result<DecodedPicture, String> {
    let video = parse_video_parameter_set(video_parameter_set)?;
    let sequence = parse_sequence_parameter_set(sequence_parameter_set)?;
    let picture = parse_picture_parameter_set(picture_parameter_set)?;
    if picture.sequence_parameter_set_id != sequence.id {
        return Err("the picture parameter set does not point at the sequence parameter set".to_string());
    }
    if video.max_layers != 1 || video.max_sub_layers != 1 {
        return Err("the video parameter set describes more layers than the coder carries".to_string());
    }

    let header = parse_nal_header(slice)?;
    if header.unit_type != IDR_W_RADL {
        return Err("the unit is not an instantaneous decoder refresh slice".to_string());
    }
    let rbsp = remove_emulation_prevention(&slice[2..]);
    let mut bits = Bits::new(&rbsp);
    if bits.u(1)? != 1 {
        return Err("the slice is not the first segment of its picture".to_string());
    }
    if bits.ue()? != picture.id {
        return Err("the slice does not point at its picture parameter set".to_string());
    }
    if bits.ue()? != 2 {
        return Err("the slice is not an intra slice".to_string());
    }
    let slice_qp_delta = bits.se()?;
    let header_len = (bits.position + 8) / 8;
    let cabac = rbsp
        .get(header_len..)
        .ok_or_else(|| "the slice carries no coded data".to_string())?;

    let slice_qp = (26 + picture.init_qp_minus26 + slice_qp_delta).clamp(0, 51);
    decode_block_payload(cabac, sequence.width as usize, sequence.height as usize, slice_qp)
}

// ---------------------------------------------------------------------------
// AV1
// ---------------------------------------------------------------------------

/// The type of a unit that carries a coded picture.
pub const OBU_FRAME: u8 = 6;

/// Write a number the way an open bitstream unit carries its sizes.
fn write_leb128(value: u64, out: &mut Vec<u8>) {
    let mut value = value;
    loop {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
}

/// Frame a payload as an open bitstream unit that carries its size.
fn frame_obu(unit_type: u8, payload: &[u8]) -> Vec<u8> {
    let mut unit = vec![(unit_type << 3) | 0x02];
    write_leb128(payload.len() as u64, &mut unit);
    unit.extend_from_slice(payload);
    unit
}

/// The number of bits a value needs, never fewer than one.
fn bits_needed(value: u32) -> usize {
    if value == 0 {
        1
    } else {
        32 - value.leading_zeros() as usize
    }
}

/// The knobs of an AV1 intra encode.
#[derive(Clone, Debug)]
pub struct Av1IntraKnobs {
    /// The profile of the picture: zero for main.
    pub profile: u8,
    /// The level index of the picture.
    pub level_index: u8,
    /// The timing of the picture, when it carries any.
    pub timing: Option<(u32, u32)>,
    /// The quantiser the picture is coded with.
    pub slice_qp: i32,
}

impl Default for Av1IntraKnobs {
    fn default() -> Self {
        Av1IntraKnobs { profile: 0, level_index: 8, timing: None, slice_qp: 16 }
    }
}

/// One AV1 picture after coding: the sequence header and the frame.
#[derive(Clone, Debug)]
pub struct Av1IntraEncode {
    /// The sequence header unit of the picture.
    pub sequence_header: Vec<u8>,
    /// The frame unit that carries the coded picture.
    pub frame: Vec<u8>,
}

/// Emit the sequence header unit of an AV1 picture.
pub fn emit_av1_sequence_header(width: u32, height: u32, knobs: &Av1IntraKnobs) -> Vec<u8> {
    let mut bits = HeaderWriter::new();
    bits.u(3, u64::from(knobs.profile));
    bits.u(1, 0);
    bits.u(1, 0);
    match knobs.timing {
        Some((num_units, time_scale)) => {
            bits.u(1, 1);
            bits.u(32, u64::from(num_units));
            bits.u(32, u64::from(time_scale));
            bits.u(1, 0);
        }
        None => {
            bits.u(1, 0);
        }
    }
    bits.u(1, 0);
    bits.u(1, 0);
    bits.u(5, 0);
    bits.u(12, 0);
    bits.u(5, u64::from(knobs.level_index));
    if knobs.level_index > 7 {
        bits.u(1, 0);
    }
    let width_bits = bits_needed(width.wrapping_sub(1));
    let height_bits = bits_needed(height.wrapping_sub(1));
    bits.u(4, (width_bits - 1) as u64);
    bits.u(4, (height_bits - 1) as u64);
    bits.u(width_bits, u64::from(width.wrapping_sub(1)));
    bits.u(height_bits, u64::from(height.wrapping_sub(1)));
    bits.u(1, 0);
    bits.u(1, 1);
    bits.u(1, 1);
    bits.u(1, 1);
    bits.u(1, 0);
    bits.u(1, 0);
    bits.u(1, 0);
    bits.u(1, 0);
    bits.u(1, 1);
    bits.u(1, 1);
    bits.u(1, 1);
    bits.u(1, 1);
    bits.u(1, 1);
    bits.u(3, 6);
    bits.u(1, 0);
    bits.u(1, 1);
    bits.u(1, 1);
    bits.u(1, 0);
    bits.u(1, 0);
    bits.u(1, 1);
    bits.u(8, 1);
    bits.u(8, 1);
    bits.u(8, 1);
    bits.u(1, 0);
    bits.u(2, 0);
    bits.u(1, 0);
    bits.u(1, 0);
    bits.stop();
    frame_obu(OBU_SEQUENCE_HEADER, &bits.finish())
}

/// Code one picture as an AV1 frame unit.
pub fn encode_av1_intra(picture: &DecodedPicture, knobs: &Av1IntraKnobs) -> Result<Av1IntraEncode, String> {
    validate_picture(picture)?;
    if knobs.profile > 2 {
        return Err("the profile index does not fit its field".to_string());
    }
    if knobs.level_index > 31 {
        return Err("the level index does not fit its field".to_string());
    }
    let width =
        u32::try_from(picture.width).map_err(|_| "the picture is wider than the format allows")?;
    let height = u32::try_from(picture.height)
        .map_err(|_| "the picture is taller than the format allows")?;
    let slice_qp = knobs.slice_qp.clamp(0, 51);

    let sequence_header = emit_av1_sequence_header(width, height, knobs);

    let mut header = HeaderWriter::new();
    header.u(1, 1);
    header.se(slice_qp);
    header.stop();
    let header_bytes = header.finish();

    let mut enc = CabacEncoder::new();
    let mut contexts = coder_contexts(slice_qp);
    encode_block_payload(picture, slice_qp, &mut enc, &mut contexts)?;
    let cabac = enc.into_bytes();

    let mut payload = Vec::with_capacity(header_bytes.len() + cabac.len());
    payload.extend_from_slice(&header_bytes);
    payload.extend_from_slice(&cabac);
    let frame = frame_obu(OBU_FRAME, &payload);

    Ok(Av1IntraEncode { sequence_header, frame })
}

/// Reconstruct a picture from its AV1 sequence header and frame.
pub fn decode_av1_intra(sequence_header: &[u8], frame: &[u8]) -> Result<DecodedPicture, String> {
    let header = parse_sequence_header(sequence_header)?;
    let unit = split_obu(frame)?;
    if unit.header.unit_type != OBU_FRAME {
        return Err("the unit is not a frame".to_string());
    }
    let mut bits = Bits::new(unit.payload);
    if bits.u(1)? != 1 {
        return Err("the frame is not a key frame".to_string());
    }
    let slice_qp = bits.se()?;
    let header_len = (bits.position + 8) / 8;
    let cabac = unit.payload
        .get(header_len..)
        .ok_or_else(|| "the frame carries no coded data".to_string())?;
    decode_block_payload(cabac, header.width as usize, header.height as usize, slice_qp)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A writer over the bit packed fields of a header, built for the tests.
    pub(crate) struct BitWriter {
        bytes: Vec<u8>,
        position: usize,
    }

    impl BitWriter {
        pub(crate) fn new() -> Self {
            BitWriter { bytes: Vec::new(), position: 0 }
        }

        pub(crate) fn u(&mut self, count: usize, value: u64) -> &mut Self {
            for index in (0..count).rev() {
                let bit = ((value >> index) & 1) as u8;
                if self.position % 8 == 0 {
                    self.bytes.push(0);
                }
                let last = self.bytes.len() - 1;
                self.bytes[last] |= bit << (7 - self.position % 8);
                self.position += 1;
            }
            self
        }

        pub(crate) fn ue(&mut self, value: u32) -> &mut Self {
            let code = value + 1;
            let zeros = 32 - code.leading_zeros() as usize - 1;
            for _ in 0..zeros {
                self.u(1, 0);
            }
            self.u(1, 1);
            if zeros > 0 {
                self.u(zeros, u64::from(code) - (1u64 << zeros));
            }
            self
        }

        pub(crate) fn se(&mut self, value: i32) -> &mut Self {
            let code = if value > 0 {
                2 * value as u32 - 1
            } else if value < 0 {
                (-2 * value) as u32
            } else {
                0
            };
            self.ue(code)
        }

        pub(crate) fn uvlc(&mut self, value: u64) -> &mut Self {
            let leading = 64 - (value + 1).leading_zeros() as usize - 1;
            for _ in 0..leading {
                self.u(1, 0);
            }
            self.u(1, 1);
            if leading > 0 {
                self.u(leading, value + 1 - (1u64 << leading));
            }
            self
        }

        /// Close the payload with the stop bit and its padding.
        pub(crate) fn stop(&mut self) -> &mut Self {
            let remainder = self.position % 8;
            if remainder == 0 {
                self.bytes.push(0x80);
            } else {
                let last = self.bytes.len() - 1;
                self.bytes[last] |= 0x80 >> remainder;
            }
            self.position += 1;
            self
        }

        pub(crate) fn finish(self) -> Vec<u8> {
            self.bytes
        }
    }

    /// Frame a payload as a network abstraction layer unit.
    pub(crate) fn nal(unit_type: u8, payload: &[u8]) -> Vec<u8> {
        let mut unit = vec![unit_type << 1, 0x01];
        unit.extend_from_slice(payload);
        unit
    }

    /// Frame a payload as an open bitstream unit that carries its size.
    pub(crate) fn obu(unit_type: u8, payload: &[u8]) -> Vec<u8> {
        let mut unit = vec![(unit_type << 3) | 0x02];
        unit.extend_from_slice(&leb128(payload.len() as u64));
        unit.extend_from_slice(payload);
        unit
    }

    /// Write a number the way an open bitstream unit carries its sizes.
    pub(crate) fn leb128(mut value: u64) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let mut byte = (value & 0x7f) as u8;
            value >>= 7;
            if value != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if value == 0 {
                break;
            }
        }
        out
    }

    /// Put units behind start codes, the way an elementary stream carries them.
    pub(crate) fn annex_b(units: &[Vec<u8>]) -> Vec<u8> {
        let mut out = Vec::new();
        for unit in units {
            out.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
            out.extend_from_slice(unit);
        }
        out
    }

    /// The picture the sequence parameter set describes: 1920 by 1080, ten
    /// bits deep, in the wide colour space with a perceptual quantiser.
        pub(crate) fn sequence_parameter_set() -> Vec<u8> {
        let mut bits = BitWriter::new();
        // The parameter set and the temporal layers it holds.
        bits.u(4, 0);
        bits.u(3, 0);
        bits.u(1, 1);
        // The profile, tier and level: the ten bit main profile at level 5.1.
        bits.u(2, 0);
        bits.u(1, 0);
        bits.u(5, 2);
        bits.u(32, 0x6000_0000);
        bits.u(48, 0);
        bits.u(8, 153);
        // The set itself and the shape of the picture.
        bits.ue(0);
        bits.ue(1);
        bits.ue(1920);
        bits.ue(1080);
        bits.u(1, 0);
        // The depth of the samples and the order of the pictures.
        bits.ue(2);
        bits.ue(2);
        bits.ue(4);
        bits.u(1, 1);
        bits.ue(4);
        bits.ue(2);
        bits.ue(0);
        // The blocks the picture is coded with.
        bits.ue(3);
        bits.ue(2);
        bits.ue(2);
        bits.ue(1);
        bits.ue(2);
        bits.ue(2);
        // The tools the picture was coded with.
        bits.u(1, 0);
        bits.u(1, 0);
        bits.u(1, 0);
        bits.u(1, 0);
        bits.ue(0);
        bits.u(1, 0);
        bits.u(1, 1);
        bits.u(1, 0);
        // The colour of the picture.
        bits.u(1, 1);
        bits.u(1, 0);
        bits.u(1, 0);
        bits.u(1, 1);
        bits.u(3, 5);
        bits.u(1, 0);
        bits.u(1, 1);
        bits.u(8, 9);
        bits.u(8, 16);
        bits.u(8, 9);
        bits.stop();
        nal(SEQUENCE_PARAMETER_SET, &bits.finish())
    }

    /// The same picture with a window that crops its edges.
        pub(crate) fn cropped_sequence_parameter_set() -> Vec<u8> {
        let mut bits = BitWriter::new();
        // The parameter set and the temporal layers it holds.
        bits.u(4, 0);
        bits.u(3, 0);
        bits.u(1, 1);
        // The profile, tier and level: the ten bit main profile at level 5.1.
        bits.u(2, 0);
        bits.u(1, 0);
        bits.u(5, 2);
        bits.u(32, 0x6000_0000);
        bits.u(48, 0);
        bits.u(8, 153);
        // The set itself and the shape of the picture.
        bits.ue(0);
        bits.ue(1);
        bits.ue(1920);
        bits.ue(1088);
        bits.u(1, 1);
        // The window that crops the top of the picture.
        bits.ue(0);
        bits.ue(0);
        bits.ue(4);
        bits.ue(0);
        // The depth of the samples and the order of the pictures.
        bits.ue(2);
        bits.ue(2);
        bits.ue(4);
        bits.u(1, 1);
        bits.ue(4);
        bits.ue(2);
        bits.ue(0);
        // The blocks the picture is coded with.
        bits.ue(3);
        bits.ue(2);
        bits.ue(2);
        bits.ue(1);
        bits.ue(2);
        bits.ue(2);
        // The tools the picture was coded with.
        bits.u(1, 0);
        bits.u(1, 0);
        bits.u(1, 0);
        bits.u(1, 0);
        bits.ue(0);
        bits.u(1, 0);
        bits.u(1, 1);
        bits.u(1, 0);
        // The colour of the picture.
        bits.u(1, 1);
        bits.u(1, 0);
        bits.u(1, 0);
        bits.u(1, 1);
        bits.u(3, 5);
        bits.u(1, 0);
        bits.u(1, 1);
        bits.u(8, 9);
        bits.u(8, 16);
        bits.u(8, 9);
        bits.stop();
        nal(SEQUENCE_PARAMETER_SET, &bits.finish())
    }

    /// The video parameter set of the picture above.
    pub(crate) fn video_parameter_set() -> Vec<u8> {
        let mut bits = BitWriter::new();
        bits.u(4, 0);
        bits.u(1, 1);
        bits.u(1, 1);
        bits.u(6, 0);
        bits.u(3, 0);
        bits.u(1, 1);
        bits.u(16, 0xffff);
        bits.u(2, 0);
        bits.u(1, 0);
        bits.u(5, 2);
        bits.u(32, 0x6000_0000);
        bits.u(48, 0);
        bits.u(8, 153);
        bits.u(1, 1);
        bits.ue(4);
        bits.ue(2);
        bits.ue(0);
        bits.u(6, 0);
        bits.ue(0);
        bits.stop();
        nal(VIDEO_PARAMETER_SET, &bits.finish())
    }

    /// The picture parameter set of the picture above.
    pub(crate) fn picture_parameter_set() -> Vec<u8> {
        let mut bits = BitWriter::new();
        bits.ue(0);
        bits.ue(0);
        bits.u(1, 1);
        bits.u(1, 0);
        bits.u(3, 2);
        bits.u(1, 1);
        bits.u(1, 1);
        bits.ue(0);
        bits.ue(0);
        bits.se(-5);
        bits.u(1, 1);
        bits.u(1, 1);
        bits.u(1, 1);
        bits.ue(2);
        bits.se(0);
        bits.se(-3);
        bits.stop();
        nal(PICTURE_PARAMETER_SET, &bits.finish())
    }

    /// A unit that carries the mastering display and the content light level.
    pub(crate) fn supplemental_information() -> Vec<u8> {
        let mut payload = Vec::new();
        payload.push(PAYLOAD_MASTERING_DISPLAY);
        payload.extend_from_slice(&24u32.to_be_bytes());
        for (x, y) in [(13250u16, 34500u16), (7500, 3000), (34000, 16000)] {
            payload.extend_from_slice(&x.to_be_bytes());
            payload.extend_from_slice(&y.to_be_bytes());
        }
        payload.extend_from_slice(&15635u16.to_be_bytes());
        payload.extend_from_slice(&16450u16.to_be_bytes());
        payload.extend_from_slice(&1000u32.to_be_bytes());
        payload.extend_from_slice(&1u32.to_be_bytes());
        payload.push(PAYLOAD_CONTENT_LIGHT_LEVEL);
        payload.extend_from_slice(&8u32.to_be_bytes());
        payload.extend_from_slice(&1000u32.to_be_bytes());
        payload.extend_from_slice(&400u32.to_be_bytes());
        let mut unit = insert_emulation_prevention(&payload);
        unit.push(0x80);
        nal(PREFIX_SUPPLEMENTAL_INFORMATION, &unit)
    }

    /// A main profile sequence header: 1920 by 1080, ten bits deep, in the wide
    /// colour space with a perceptual quantiser.
        pub(crate) fn av1_sequence_header() -> Vec<u8> {
        let mut bits = BitWriter::new();
        // The profile of the picture and the shape of its header.
        bits.u(3, 0);
        bits.u(1, 0);
        bits.u(1, 0);
        // The timing of the picture: sixty thousand units of time scale over a
        // thousand and one units of display tick, two ticks to a picture.
        bits.u(1, 1);
        bits.u(32, 1001);
        bits.u(32, 60000);
        bits.u(1, 1);
        bits.uvlc(1);
        // The operating point of the picture: level 4.0.
        bits.u(1, 0);
        bits.u(1, 0);
        bits.u(5, 0);
        bits.u(12, 0);
        bits.u(5, 8);
        bits.u(1, 0);
        // The shape of the picture.
        bits.u(4, 10);
        bits.u(4, 10);
        bits.u(11, 1919);
        bits.u(11, 1079);
        bits.u(1, 0);
        // The tools the picture was coded with.
        bits.u(1, 1);
        bits.u(1, 1);
        bits.u(1, 1);
        bits.u(1, 0);
        bits.u(1, 0);
        bits.u(1, 0);
        bits.u(1, 1);
        bits.u(1, 1);
        bits.u(1, 1);
        bits.u(1, 1);
        bits.u(1, 1);
        bits.u(1, 1);
        bits.u(3, 6);
        bits.u(1, 0);
        bits.u(1, 1);
        bits.u(1, 1);
        // The colour of the picture.
        bits.u(1, 1);
        bits.u(1, 0);
        bits.u(1, 1);
        bits.u(8, 9);
        bits.u(8, 16);
        bits.u(8, 9);
        bits.u(1, 0);
        bits.u(2, 0);
        bits.u(1, 0);
        bits.u(1, 0);
        obu(OBU_SEQUENCE_HEADER, &bits.finish())
    }

    /// A professional profile sequence header: 3840 by 2160, twelve bits deep.
        pub(crate) fn av1_professional_sequence_header() -> Vec<u8> {
        let mut bits = BitWriter::new();
        // The profile of the picture and the shape of its header.
        bits.u(3, 2);
        bits.u(1, 0);
        bits.u(1, 0);
        // The picture carries no timing (so no decoder model flag) and no display delay.
        bits.u(1, 0);
        bits.u(1, 0);
        // The operating point of the picture: level 3.0.
        bits.u(5, 0);
        bits.u(12, 0);
        bits.u(5, 4);
        // The shape of the picture.
        bits.u(4, 11);
        bits.u(4, 11);
        bits.u(12, 3839);
        bits.u(12, 2159);
        bits.u(1, 0);
        // The tools the picture was coded with.
        bits.u(1, 1);
        bits.u(1, 1);
        bits.u(1, 1);
        bits.u(1, 0);
        bits.u(1, 0);
        bits.u(1, 0);
        bits.u(1, 0);
        bits.u(1, 0);
        bits.u(1, 0);
        bits.u(1, 0);
        bits.u(1, 0);
        bits.u(1, 1);
        bits.u(1, 1);
        // The colour of the picture: twelve bits deep.
        bits.u(1, 1);
        bits.u(1, 1);
        bits.u(1, 0);
        bits.u(1, 1);
        bits.u(8, 9);
        bits.u(8, 16);
        bits.u(8, 9);
        bits.u(1, 0);
        bits.u(1, 1);
        bits.u(1, 1);
        bits.u(2, 0);
        bits.u(1, 0);
        bits.u(1, 0);
        obu(OBU_SEQUENCE_HEADER, &bits.finish())
    }

    /// A reduced still picture sequence header.
        pub(crate) fn av1_still_sequence_header() -> Vec<u8> {
        let mut bits = BitWriter::new();
        // The profile of the picture and the shape of its header.
        bits.u(3, 0);
        bits.u(1, 1);
        bits.u(1, 1);
        // The level of the picture: 3.1.
        bits.u(5, 5);
        // The shape of the picture.
        bits.u(4, 10);
        bits.u(4, 10);
        bits.u(11, 1919);
        bits.u(11, 1079);
        // The tools the picture was coded with.
        bits.u(1, 1);
        bits.u(1, 1);
        bits.u(1, 1);
        // enable_superres, enable_cdef, enable_restoration
        bits.u(1, 0);
        bits.u(1, 1);
        bits.u(1, 1);
        // The colour of the picture.
        bits.u(1, 0);
        bits.u(1, 0);
        bits.u(1, 1);
        bits.u(8, 9);
        bits.u(8, 16);
        bits.u(8, 9);
        bits.u(1, 0);
        bits.u(2, 0);
        bits.u(1, 0);
        bits.u(1, 0);
        obu(OBU_SEQUENCE_HEADER, &bits.finish())
    }

    /// A metadata unit that carries the content light level of a high dynamic
    /// range picture.
    pub(crate) fn av1_metadata() -> Vec<u8> {
        let mut payload = Vec::new();
        payload.extend_from_slice(&leb128(METADATA_TYPE_CONTENT_LIGHT_LEVEL));
        payload.extend_from_slice(&1000u32.to_be_bytes());
        payload.extend_from_slice(&400u32.to_be_bytes());
        obu(OBU_METADATA, &payload)
    }

    #[test]
    fn the_emulation_prevention_byte_is_removed() {
        assert_eq!(
            remove_emulation_prevention(&[0x00, 0x00, 0x03, 0x01]),
            vec![0x00, 0x00, 0x01]
        );
        assert_eq!(
            remove_emulation_prevention(&[0x00, 0x00, 0x00, 0x03, 0x02]),
            vec![0x00, 0x00, 0x00, 0x02]
        );
        assert_eq!(remove_emulation_prevention(&[0x01, 0x03, 0x03]), vec![0x01, 0x03, 0x03]);
    }

    #[test]
    fn the_emulation_prevention_byte_is_inserted() {
        assert_eq!(
            insert_emulation_prevention(&[0x00, 0x00, 0x01]),
            vec![0x00, 0x00, 0x03, 0x01]
        );
        assert_eq!(
            insert_emulation_prevention(&[0x00, 0x00, 0x00]),
            vec![0x00, 0x00, 0x03, 0x00]
        );
    }

    #[test]
    fn the_emulation_prevention_bytes_round_trip() {
        for payload in [
            vec![0x00u8, 0x00, 0x01, 0x00, 0x00, 0x02, 0x00, 0x00, 0x03],
            vec![0xffu8; 16],
            vec![0x00u8; 8],
            vec![0x00u8, 0x00, 0x00, 0x00, 0x00],
        ] {
            let framed = insert_emulation_prevention(&payload);
            assert_eq!(remove_emulation_prevention(&framed), payload);
        }
    }

    #[test]
    fn the_unit_header_names_the_unit() {
        let header = parse_nal_header(&[0x42, 0x01]).expect("the unit header reads");
        assert_eq!(header.unit_type, SEQUENCE_PARAMETER_SET);
        assert_eq!(header.layer_id, 0);
        assert_eq!(header.temporal_id, 0);

        let header = parse_nal_header(&[0x40, 0x0b]).expect("the unit header reads");
        assert_eq!(header.unit_type, VIDEO_PARAMETER_SET);
        assert_eq!(header.layer_id, 1);
        assert_eq!(header.temporal_id, 2);
    }

    #[test]
    fn the_unit_header_refuses_a_forbidden_bit() {
        assert!(parse_nal_header(&[0xc2, 0x01]).is_err());
        assert!(parse_nal_header(&[0x42]).is_err());
        assert!(parse_nal_header(&[0x42, 0x00]).is_err());
    }

    #[test]
    fn the_sequence_parameter_set_describes_the_picture() {
        let parsed = parse_sequence_parameter_set(&sequence_parameter_set()).expect("the set reads");
        assert_eq!(parsed.id, 0);
        assert_eq!(parsed.profile_tier_level.profile_name(), "main-10");
        assert_eq!(parsed.profile_tier_level.level_name(), "5.1");
        assert_eq!(parsed.chroma_format_idc, 1);
        assert!(!parsed.separate_colour_plane);
        assert_eq!(parsed.width, 1920);
        assert_eq!(parsed.height, 1080);
        assert_eq!(parsed.bit_depth_luma, 10);
        assert_eq!(parsed.bit_depth_chroma, 10);
        assert_eq!(parsed.display_size(), (1920, 1080));
        let colour = parsed.colour.expect("the set carries a colour description");
        assert_eq!(colour.primaries, 9);
        assert_eq!(colour.transfer_characteristics, 16);
        assert_eq!(colour.matrix_coefficients, 9);
        assert!(!colour.full_range);
        assert!(colour.is_bt2020());
        assert!(colour.is_high_dynamic_range());
        assert!(parsed.is_high_dynamic_range());
    }

    #[test]
    fn the_conformance_window_crops_the_picture() {
        let parsed = parse_sequence_parameter_set(&cropped_sequence_parameter_set())
            .expect("the set reads");
        let window = parsed.conformance_window.expect("the set carries a window");
        assert_eq!(window.top, 4);
        assert_eq!(window.bottom, 0);
        assert_eq!(parsed.height, 1088);
        assert_eq!(parsed.display_size(), (1920, 1084));
    }

    #[test]
    fn the_video_parameter_set_describes_the_layers() {
        let parsed = parse_video_parameter_set(&video_parameter_set()).expect("the set reads");
        assert_eq!(parsed.id, 0);
        assert_eq!(parsed.max_layers, 1);
        assert_eq!(parsed.max_sub_layers, 1);
        assert!(parsed.temporal_id_nesting);
        assert_eq!(parsed.profile_tier_level.profile_name(), "main-10");
        assert_eq!(parsed.profile_tier_level.level_name(), "5.1");
        assert_eq!(parsed.max_layer_id, 0);
        assert_eq!(parsed.layer_sets, 1);
    }

    #[test]
    fn the_picture_parameter_set_describes_the_picture() {
        let parsed = parse_picture_parameter_set(&picture_parameter_set()).expect("the set reads");
        assert_eq!(parsed.id, 0);
        assert_eq!(parsed.sequence_parameter_set_id, 0);
        assert!(parsed.dependent_slice_segments_enabled);
        assert!(!parsed.output_flag_present);
        assert_eq!(parsed.extra_slice_header_bits, 2);
        assert!(parsed.sign_data_hiding_enabled);
        assert!(parsed.cabac_init_present);
        assert_eq!(parsed.num_ref_idx_l0_default_active_minus1, 0);
        assert_eq!(parsed.num_ref_idx_l1_default_active_minus1, 0);
        assert_eq!(parsed.init_qp_minus26, -5);
        assert!(parsed.constrained_intra_pred);
        assert!(parsed.transform_skip_enabled);
        assert!(parsed.cu_qp_delta_enabled);
        assert_eq!(parsed.diff_cu_qp_delta_depth, 2);
        assert_eq!(parsed.cb_qp_offset, 0);
        assert_eq!(parsed.cr_qp_offset, -3);
    }

    #[test]
    fn a_parameter_set_of_the_wrong_type_is_refused() {
        assert!(parse_sequence_parameter_set(&picture_parameter_set()).is_err());
        assert!(parse_video_parameter_set(&sequence_parameter_set()).is_err());
        assert!(parse_picture_parameter_set(&sequence_parameter_set()).is_err());
    }

    #[test]
    fn a_truncated_parameter_set_is_refused() {
        let full = sequence_parameter_set();
        let cut = &full[..full.len() - 3];
        assert!(parse_sequence_parameter_set(cut).is_err());
    }

    #[test]
    fn the_supplemental_unit_carries_the_high_dynamic_range_levels() {
        let metadata = parse_supplemental_information(&supplemental_information())
            .expect("the unit reads");
        assert_eq!(metadata.display_primaries[0], (13250, 34500));
        assert_eq!(metadata.display_primaries[1], (7500, 3000));
        assert_eq!(metadata.display_primaries[2], (34000, 16000));
        assert_eq!(metadata.white_point, (15635, 16450));
        assert_eq!(metadata.max_display_mastering_luminance, 1000);
        assert_eq!(metadata.min_display_mastering_luminance, 1);
        assert_eq!(metadata.max_content_light_level, 1000);
        assert_eq!(metadata.max_frame_average_light_level, 400);
        assert_eq!(metadata.max_content_light_level_in_nits(), 0);
    }

    #[test]
    fn a_supplemental_unit_without_a_payload_is_refused() {
        let empty = nal(PREFIX_SUPPLEMENTAL_INFORMATION, &[0x80]);
        assert!(parse_supplemental_information(&empty).is_err());
        let other = nal(SEQUENCE_PARAMETER_SET, &[0x80]);
        assert!(parse_supplemental_information(&other).is_err());
    }

    #[test]
    fn the_decoder_configuration_record_round_trips() {
        let configuration = HevcConfiguration {
            profile_tier_level: ProfileTierLevel {
                profile_space: 0,
                tier_flag: 0,
                profile_idc: 2,
                compatibility_flags: 0x6000_0000,
                constraint_flags: 0,
                level_idc: 153,
            },
            min_spatial_segmentation_idc: 0,
            parallelism_type: 0,
            chroma_format: 1,
            bit_depth_luma: 10,
            bit_depth_chroma: 10,
            average_frame_rate: 0,
            constant_frame_rate: 0,
            temporal_layers: 1,
            temporal_id_nested: true,
            nal_length_size: 4,
            arrays: vec![NalArray {
                unit_type: SEQUENCE_PARAMETER_SET,
                complete: true,
                units: vec![sequence_parameter_set()],
            }],
        };
        let bytes = build_hvcc(&configuration);
        assert_eq!(bytes[0], 1);
        assert_eq!(bytes[1], 0b0000_0010);
        assert_eq!(bytes[12], 153);
        let parsed = parse_hvcc(&bytes).expect("the record reads");
        assert_eq!(parsed, configuration);
    }

    #[test]
    fn the_decoder_configuration_record_refuses_a_short_buffer() {
        assert!(parse_hvcc(&[0x01; 10]).is_err());
        let mut bytes = build_hvcc(&HevcConfiguration {
            profile_tier_level: ProfileTierLevel {
                profile_idc: 1,
                level_idc: 30,
                ..Default::default()
            },
            min_spatial_segmentation_idc: 0,
            parallelism_type: 0,
            chroma_format: 1,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            average_frame_rate: 0,
            constant_frame_rate: 0,
            temporal_layers: 1,
            temporal_id_nested: false,
            nal_length_size: 4,
            arrays: Vec::new(),
        });
        bytes[0] = 2;
        assert!(parse_hvcc(&bytes).is_err());
    }

    #[test]
    fn the_decoder_configuration_record_carries_the_parameter_sets() {
        let bytes = build_hvcc_from_parameter_sets(
            &video_parameter_set(),
            &sequence_parameter_set(),
            &picture_parameter_set(),
            4,
        )
        .expect("the record builds");
        let parsed = parse_hvcc(&bytes).expect("the record reads");
        assert_eq!(parsed.profile_tier_level.profile_name(), "main-10");
        assert_eq!(parsed.profile_tier_level.level_name(), "5.1");
        assert_eq!(parsed.chroma_format, 1);
        assert_eq!(parsed.bit_depth_luma, 10);
        assert_eq!(parsed.bit_depth_chroma, 10);
        assert_eq!(parsed.temporal_layers, 1);
        assert!(parsed.temporal_id_nested);
        assert_eq!(parsed.nal_length_size, 4);
        assert_eq!(parsed.arrays.len(), 3);
        assert_eq!(parsed.arrays[0].unit_type, VIDEO_PARAMETER_SET);
        assert_eq!(parsed.arrays[1].unit_type, SEQUENCE_PARAMETER_SET);
        assert_eq!(parsed.arrays[2].unit_type, PICTURE_PARAMETER_SET);
        assert_eq!(parsed.arrays[1].units[0], sequence_parameter_set());
    }

    #[test]
    fn the_unit_header_of_an_open_bitstream_unit_names_the_unit() {
        let header = parse_obu_header(&[0x0a]).expect("the unit header reads");
        assert_eq!(header.unit_type, OBU_SEQUENCE_HEADER);
        assert!(header.has_size_field);
        assert!(!header.extension);

        let header = parse_obu_header(&[0x28]).expect("the unit header reads");
        assert_eq!(header.unit_type, OBU_METADATA);
        assert!(!header.has_size_field);
        assert!(!header.extension);
    }

    #[test]
    fn an_open_bitstream_unit_header_refuses_a_forbidden_bit() {
        assert!(parse_obu_header(&[0x8a]).is_err());
        assert!(parse_obu_header(&[]).is_err());
    }

    #[test]
    fn the_sequence_header_describes_the_picture() {
        let parsed = parse_sequence_header(&av1_sequence_header()).expect("the header reads");
        assert_eq!(parsed.profile, 0);
        assert_eq!(parsed.profile_name(), "main");
        assert_eq!(parsed.level_index, 8);
        assert_eq!(parsed.level_name(), "4.0");
        assert_eq!(parsed.tier, 0);
        assert_eq!(parsed.bit_depth, 10);
        assert!(!parsed.monochrome);
        assert!(parsed.chroma_subsampling_x);
        assert!(parsed.chroma_subsampling_y);
        assert_eq!(parsed.chroma_sample_position, 0);
        assert_eq!(parsed.width, 1920);
        assert_eq!(parsed.height, 1080);
        assert_eq!(parsed.frame_rate, Some((60000, 2002)));
        assert!(!parsed.film_grain_params_present);
        let colour = parsed.colour.expect("the header carries a colour description");
        assert_eq!(colour.primaries, 9);
        assert_eq!(colour.transfer_characteristics, 16);
        assert_eq!(colour.matrix_coefficients, 9);
        assert!(!colour.full_range);
        assert!(parsed.is_high_dynamic_range());
    }

    #[test]
    fn a_professional_profile_header_describes_the_picture() {
        let parsed =
            parse_sequence_header(&av1_professional_sequence_header()).expect("the header reads");
        assert_eq!(parsed.profile, 2);
        assert_eq!(parsed.profile_name(), "professional");
        assert_eq!(parsed.level_name(), "3.0");
        assert_eq!(parsed.bit_depth, 12);
        assert_eq!(parsed.width, 3840);
        assert_eq!(parsed.height, 2160);
        assert_eq!(parsed.frame_rate, None);
        assert!(parsed.chroma_subsampling_x);
        assert!(parsed.chroma_subsampling_y);
    }

    #[test]
    fn a_still_picture_header_describes_the_picture() {
        let parsed = parse_sequence_header(&av1_still_sequence_header()).expect("the header reads");
        assert_eq!(parsed.level_index, 5);
        assert_eq!(parsed.level_name(), "3.1");
        assert_eq!(parsed.width, 1920);
        assert_eq!(parsed.height, 1080);
        assert_eq!(parsed.bit_depth, 8);
        assert_eq!(parsed.frame_rate, None);
        let colour = parsed.colour.expect("the still header carries colour");
        assert_eq!(colour.primaries, 9);
        assert_eq!(colour.transfer_characteristics, 16);
        assert_eq!(colour.matrix_coefficients, 9);
    }

    #[test]
    fn a_unit_of_the_wrong_type_is_refused() {
        assert!(parse_sequence_header(&obu(OBU_METADATA, &[0x00])).is_err());
        assert!(parse_sequence_header(&[]).is_err());
    }

    #[test]
    fn the_codec_configuration_record_round_trips() {
        let configuration = Av1Configuration {
            profile: 0,
            level_index: 8,
            tier: 0,
            bit_depth: 10,
            monochrome: false,
            chroma_subsampling_x: true,
            chroma_subsampling_y: true,
            chroma_sample_position: 0,
            initial_presentation_delay: Some(4),
            config_obus: av1_sequence_header(),
        };
        let bytes = build_av1c(&configuration);
        assert_eq!(bytes[0], 0x81);
        assert_eq!(bytes[1], 0b0000_1000);
        assert_eq!(bytes[2], 0b0100_1100);
        assert_eq!(bytes[3], 0b0001_0011);
        let parsed = parse_av1c(&bytes).expect("the record reads");
        assert_eq!(parsed, configuration);
    }

    #[test]
    fn the_codec_configuration_record_refuses_a_short_buffer() {
        assert!(parse_av1c(&[0x81, 0x00]).is_err());
        assert!(parse_av1c(&[0x00, 0x00, 0x00, 0x00]).is_err());
    }

    #[test]
    fn the_codec_configuration_record_carries_the_sequence_header() {
        let bytes =
            build_av1c_from_sequence_header(&av1_sequence_header()).expect("the record builds");
        let parsed = parse_av1c(&bytes).expect("the record reads");
        assert_eq!(parsed.profile, 0);
        assert_eq!(parsed.level_index, 8);
        assert_eq!(parsed.bit_depth, 10);
        assert_eq!(parsed.config_obus, av1_sequence_header());
        let header = parse_sequence_header(&parsed.config_obus).expect("the header reads");
        assert_eq!(header.width, 1920);
    }

    #[test]
    fn the_hevc_stream_carries_its_parameter_sets() {
        let stream_data = annex_b(&[
            video_parameter_set(),
            sequence_parameter_set(),
            picture_parameter_set(),
            supplemental_information(),
        ]);
        let stream = parse_hevc_stream(&stream_data).expect("the stream reads");
        assert_eq!(stream.units.len(), 4);
        assert_eq!(stream.units[0].unit_type, VIDEO_PARAMETER_SET);
        assert_eq!(stream.units[3].unit_type, PREFIX_SUPPLEMENTAL_INFORMATION);
        let sequence = stream.sequence_parameter_set.expect("the stream carries a set");
        assert_eq!(sequence.width, 1920);
        let video = stream.video_parameter_set.expect("the stream carries a set");
        assert_eq!(video.max_sub_layers, 1);
        let picture = stream.picture_parameter_set.expect("the stream carries a set");
        assert_eq!(picture.init_qp_minus26, -5);
        let hdr = stream.hdr.expect("the stream carries the levels");
        assert_eq!(hdr.max_content_light_level, 1000);
    }

    #[test]
    fn the_av1_stream_carries_its_sequence_header() {
        let mut stream_data = av1_sequence_header();
        stream_data.extend_from_slice(&av1_metadata());
        let stream = parse_av1_stream(&stream_data).expect("the stream reads");
        assert_eq!(stream.units.len(), 2);
        assert_eq!(stream.units[0].unit_type, OBU_SEQUENCE_HEADER);
        assert_eq!(stream.units[1].unit_type, OBU_METADATA);
        let header = stream.sequence_header.expect("the stream carries a header");
        assert_eq!(header.width, 1920);
        let hdr = stream.hdr.expect("the stream carries the levels");
        assert_eq!(hdr.max_content_light_level, 1000);
        assert_eq!(hdr.max_frame_average_light_level, 400);
    }

    #[test]
    fn an_encoded_stream_is_checked_against_the_settings_it_was_asked_for() {
        let stream_data = annex_b(&[sequence_parameter_set()]);
        let expected = ExpectedPicture {
            profile: Some("main-10".to_string()),
            level: Some("5.1".to_string()),
            width: Some(1920),
            height: Some(1080),
            bit_depth: Some(10),
            primaries: Some(9),
            transfer_characteristics: Some(16),
            matrix_coefficients: Some(9),
        };
        let check = check_hevc_stream(&stream_data, &expected).expect("the stream checks");
        assert!(check.is_clean(), "the stream matches: {check:?}");
    }

    #[test]
    fn a_stream_that_differs_is_reported() {
        let stream_data = annex_b(&[sequence_parameter_set()]);
        let expected = ExpectedPicture {
            profile: Some("main".to_string()),
            level: Some("5.1".to_string()),
            width: Some(1280),
            height: Some(720),
            bit_depth: Some(8),
            primaries: Some(1),
            transfer_characteristics: Some(1),
            matrix_coefficients: Some(1),
        };
        let check = check_hevc_stream(&stream_data, &expected).expect("the stream checks");
        assert!(!check.is_clean());
        let fields: Vec<&str> = check.differences.iter().map(|item| item.field).collect();
        assert!(fields.contains(&"profile"), "the profile differs: {fields:?}");
        assert!(fields.contains(&"width"), "the width differs: {fields:?}");
        assert!(fields.contains(&"bit depth"), "the bit depth differs: {fields:?}");
        assert!(fields.contains(&"primaries"), "the primaries differ: {fields:?}");
        assert!(fields.contains(&"transfer characteristics"), "the transfer differs: {fields:?}");
        assert!(fields.contains(&"matrix coefficients"), "the matrix differs: {fields:?}");
        assert!(!fields.contains(&"level"), "the level matches: {fields:?}");
        let difference = &check.differences[0];
        assert_eq!(difference.expected, "main");
        assert_eq!(difference.measured, "main-10");
        assert!(difference.to_string().contains("main-10"));
    }

    #[test]
    fn an_av1_stream_is_checked_against_the_settings_it_was_asked_for() {
        let expected = ExpectedPicture {
            profile: Some("main".to_string()),
            level: Some("4.0".to_string()),
            width: Some(1920),
            height: Some(1080),
            bit_depth: Some(10),
            primaries: Some(9),
            transfer_characteristics: Some(16),
            matrix_coefficients: Some(9),
        };
        let check = check_av1_stream(&av1_sequence_header(), &expected).expect("the stream checks");
        assert!(check.is_clean(), "the stream matches: {check:?}");

        let wrong = ExpectedPicture { width: Some(1280), ..expected };
        let check = check_av1_stream(&av1_sequence_header(), &wrong).expect("the stream checks");
        assert!(!check.is_clean());
        assert_eq!(check.differences.len(), 1);
        assert_eq!(check.differences[0].field, "width");
        assert_eq!(check.differences[0].expected, "1280");
        assert_eq!(check.differences[0].measured, "1920");
    }

    #[test]
    fn a_stream_without_a_parameter_set_is_refused() {
        assert!(check_hevc_stream(&[0x00, 0x00, 0x00, 0x01, 0x00], &ExpectedPicture::default())
            .is_err());
        assert!(check_av1_stream(&[0x00], &ExpectedPicture::default()).is_err());
    }

    #[test]
    fn the_level_names_follow_the_level_table() {
        for (level_idc, name) in [
            (30u8, "1.0"),
            (60, "2.0"),
            (63, "2.1"),
            (93, "3.1"),
            (120, "4.0"),
            (153, "5.1"),
            (186, "6.2"),
            (255, "8.5"),
        ] {
            let profile_tier_level = ProfileTierLevel { level_idc, ..Default::default() };
            assert_eq!(profile_tier_level.level_name(), name, "level {level_idc}");
        }
    }

    #[test]
    fn the_profile_names_follow_the_profile_table() {
        for (profile_idc, name) in [
            (1u8, "main"),
            (2, "main-10"),
            (3, "main-still-picture"),
            (4, "range-extensions"),
            (6, "multiview"),
            (7, "scalable"),
            (8, "three-dimensional"),
            (99, "unregistered"),
        ] {
            let profile_tier_level = ProfileTierLevel { profile_idc, ..Default::default() };
            assert_eq!(profile_tier_level.profile_name(), name, "profile {profile_idc}");
        }
    }

    #[test]
    fn the_colour_names_follow_the_standard() {
        let colour = ColourDescription {
            primaries: 9,
            transfer_characteristics: 16,
            matrix_coefficients: 9,
            full_range: false,
        };
        assert_eq!(colour.primaries_name(), "bt2020");
        assert_eq!(colour.transfer_name(), "st2084");
        assert_eq!(colour.matrix_name(), "bt2020");
        assert!(colour.is_bt2020());
        assert!(colour.is_high_dynamic_range());

        let narrow = ColourDescription {
            primaries: 1,
            transfer_characteristics: 1,
            matrix_coefficients: 1,
            full_range: true,
        };
        assert_eq!(narrow.primaries_name(), "bt709");
        assert_eq!(narrow.transfer_name(), "bt709");
        assert_eq!(narrow.matrix_name(), "bt709");
        assert!(!narrow.is_bt2020());
        assert!(!narrow.is_high_dynamic_range());

        let unspecified = ColourDescription::default();
        assert_eq!(unspecified.primaries_name(), "unspecified");
        assert_eq!(unspecified.transfer_name(), "unspecified");
        assert_eq!(unspecified.matrix_name(), "unspecified");
    }

    #[test]
    fn the_metadata_unit_carries_the_content_light_level() {
        let metadata = parse_av1_metadata(&av1_metadata()).expect("the metadata reads");
        assert_eq!(metadata.max_content_light_level, 1000);
        assert_eq!(metadata.max_frame_average_light_level, 400);
    }

    #[test]
    fn the_metadata_unit_carries_the_mastering_display() {
        let mut payload = Vec::new();
        payload.extend_from_slice(&leb128(METADATA_TYPE_MASTERING_DISPLAY));
        for (x, y) in [(13250u16, 34500u16), (7500, 3000), (34000, 16000)] {
            payload.extend_from_slice(&x.to_be_bytes());
            payload.extend_from_slice(&y.to_be_bytes());
        }
        payload.extend_from_slice(&15635u16.to_be_bytes());
        payload.extend_from_slice(&16450u16.to_be_bytes());
        payload.extend_from_slice(&1000u32.to_be_bytes());
        payload.extend_from_slice(&1u32.to_be_bytes());
        let metadata =
            parse_av1_metadata(&obu(OBU_METADATA, &payload)).expect("the metadata reads");
        assert_eq!(metadata.display_primaries[0], (13250, 34500));
        assert_eq!(metadata.display_primaries[1], (7500, 3000));
        assert_eq!(metadata.display_primaries[2], (34000, 16000));
        assert_eq!(metadata.white_point, (15635, 16450));
        assert_eq!(metadata.max_display_mastering_luminance, 1000);
        assert_eq!(metadata.min_display_mastering_luminance, 1);
    }

    #[test]
    fn a_metadata_unit_of_the_wrong_type_is_refused() {
        assert!(parse_av1_metadata(&av1_sequence_header()).is_err());
        let mut payload = Vec::new();
        payload.extend_from_slice(&leb128(METADATA_TYPE_CONTENT_LIGHT_LEVEL));
        payload.extend_from_slice(&1000u32.to_be_bytes());
        assert!(parse_av1_metadata(&obu(OBU_METADATA, &payload)).is_err());
    }

    #[test]
    fn an_open_bitstream_unit_splits_into_its_parts() {
        let unit = obu(OBU_SEQUENCE_HEADER, &[1, 2, 3]);
        let split = split_obu(&unit).expect("the unit splits");
        assert_eq!(split.header.unit_type, OBU_SEQUENCE_HEADER);
        assert!(split.header.has_size_field);
        assert!(!split.header.extension);
        assert_eq!(split.payload, &[1, 2, 3]);
        assert_eq!(split.length, unit.len());
        assert!(split_obu(&unit[..unit.len() - 1]).is_err());
    }

    #[test]
    fn an_open_bitstream_unit_with_an_extension_is_split() {
        let mut unit = vec![(OBU_SEQUENCE_HEADER << 3) | 0x06];
        unit.push(0xaa);
        unit.extend_from_slice(&leb128(2));
        unit.extend_from_slice(&[7, 8]);
        let split = split_obu(&unit).expect("the unit splits");
        assert!(split.header.extension);
        assert!(split.header.has_size_field);
        assert_eq!(split.payload, &[7, 8]);
        assert_eq!(split.length, unit.len());
    }

    #[test]
    fn a_truncated_sequence_header_is_refused() {
        let full = av1_sequence_header();
        assert!(parse_sequence_header(&full[..full.len() - 2]).is_err());
    }

    /// Wrap frame payloads inside an IVF container header (`DKIF` + `AV01`).
    fn wrap_ivf(fourcc: &[u8; 4], width: u16, height: u16, frames: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"DKIF");
        out.extend_from_slice(&0u16.to_le_bytes()); // version
        out.extend_from_slice(&32u16.to_le_bytes()); // header length
        out.extend_from_slice(fourcc);
        out.extend_from_slice(&width.to_le_bytes());
        out.extend_from_slice(&height.to_le_bytes());
        out.extend_from_slice(&25u32.to_le_bytes()); // timebase den
        out.extend_from_slice(&1u32.to_le_bytes()); // timebase num
        out.extend_from_slice(&(frames.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // unused
        for (pts, frame) in frames.iter().enumerate() {
            out.extend_from_slice(&(frame.len() as u32).to_le_bytes());
            out.extend_from_slice(&(pts as u64).to_le_bytes());
            out.extend_from_slice(frame);
        }
        out
    }

    #[test]
    fn real_rav1e_and_libaom_sequence_headers_parse_cleanly() {
        // Real librav1e Main profile yuv420p 128x96 OBU (TD + Sequence Header).
        let rav1e_yuv420p: &[u8] = &[
            0x12, 0x00, 0x0a, 0x0d, 0x00, 0x00, 0x00, 0xf9, 0x9b, 0xfd, 0xf1, 0x08, 0x56, 0x40,
            0x80, 0x80, 0x85,
        ];
        let stream = parse_av1_stream(rav1e_yuv420p).expect("rav1e yuv420p OBU parses");
        let header = stream.sequence_header.expect("rav1e carries sequence header");
        assert_eq!(header.profile, 0);
        assert_eq!(header.profile_name(), "main");
        assert_eq!(header.level_index, 31);
        assert_eq!(header.level_name(), "max");
        assert_eq!(header.width, 128);
        assert_eq!(header.height, 96);
        assert_eq!(header.bit_depth, 8);
        assert!(!header.monochrome);
        assert!(header.chroma_subsampling_x);
        assert!(header.chroma_subsampling_y);
        assert_eq!(header.frame_rate, None);
        assert!(!header.film_grain_params_present);
        let colour = header.colour.expect("colour config present");
        assert_eq!(colour.primaries, 2);
        assert_eq!(colour.transfer_characteristics, 2);
        assert_eq!(colour.matrix_coefficients, 2);
        assert!(!colour.full_range);

        // Real libaom-av1 Main profile yuv420p 128x96 OBU.
        let libaom_yuv420p: &[u8] = &[
            0x12, 0x00, 0x0a, 0x0a, 0x00, 0x00, 0x00, 0x03, 0x37, 0xfb, 0xe7, 0xff, 0xcc, 0x02,
        ];
        let stream = parse_av1_stream(libaom_yuv420p).expect("libaom yuv420p OBU parses");
        let header = stream.sequence_header.expect("libaom carries sequence header");
        assert_eq!(header.profile, 0);
        assert_eq!(header.level_index, 0);
        assert_eq!(header.level_name(), "2.0");
        assert_eq!(header.width, 128);
        assert_eq!(header.height, 96);
        assert_eq!(header.bit_depth, 8);
        assert!(header.chroma_subsampling_x && header.chroma_subsampling_y);

        // Real libaom-av1 Main profile 10-bit BT.2020 PQ HDR 128x96 OBU.
        let libaom_hdr: &[u8] = &[
            0x12, 0x00, 0x0a, 0x0d, 0x00, 0x00, 0x00, 0x03, 0x37, 0xfb, 0xe7, 0xff, 0xce, 0x84,
            0x88, 0x04, 0x82,
        ];
        let stream = parse_av1_stream(libaom_hdr).expect("libaom 10-bit HDR OBU parses");
        let header = stream.sequence_header.expect("libaom HDR carries sequence header");
        assert_eq!(header.profile, 0);
        assert_eq!(header.bit_depth, 10);
        assert_eq!(header.width, 128);
        assert_eq!(header.height, 96);
        assert!(header.is_high_dynamic_range());
        let colour = header.colour.expect("HDR colour config present");
        assert_eq!(colour.primaries, 9);
        assert_eq!(colour.transfer_characteristics, 16);
        assert_eq!(colour.matrix_coefficients, 9);
        assert!(!colour.full_range);
    }

    #[test]
    fn sequence_header_with_decoder_model_and_display_delay_parses_all_operating_points() {
        let mut bits = BitWriter::new();
        bits.u(3, 0); // main profile
        bits.u(1, 0); // still_picture
        bits.u(1, 0); // reduced_still_picture_header
        // timing_info_present_flag = 1
        bits.u(1, 1);
        bits.u(32, 1); // num_units_in_display_tick
        bits.u(32, 30); // time_scale
        bits.u(1, 1); // equal_picture_interval
        bits.uvlc(0); // num_ticks_per_picture_minus_1 = 0 -> 1 tick/picture
        // decoder_model_info_present_flag = 1
        bits.u(1, 1);
        bits.u(5, 9); // buffer_delay_length_minus_1 = 9 -> 10 bits! (distinct from removal length!)
        bits.u(32, 1); // num_units_in_decoding_tick
        bits.u(5, 15); // buffer_removal_time_length_minus_1 = 15 -> 16 bits
        bits.u(5, 15); // frame_presentation_time_length_minus_1 = 15 -> 16 bits
        // initial_display_delay_present_flag = 1
        bits.u(1, 1);
        // operating_points_cnt_minus_1 = 1 -> 2 operating points
        bits.u(5, 1);
        // Operating point 0: level 4.0 (idx 8 > 7 -> tier 1), decoder model present, display delay present
        bits.u(12, 0x0101);
        bits.u(5, 8);
        bits.u(1, 1); // tier = 1
        bits.u(1, 1); // decoder_model_present_for_this_op[0] = 1
        bits.u(10, 123); // decoder_buffer_delay (10 bits, per buffer_delay_length_minus_1 + 1)
        bits.u(10, 456); // encoder_buffer_delay (10 bits)
        bits.u(1, 0); // low_delay_mode_flag
        bits.u(1, 1); // initial_display_delay_present_for_this_op[0] = 1
        bits.u(4, 3); // initial_display_delay_minus_1[0]
        // Operating point 1: level 2.0 (idx 0 <= 7 -> no tier), decoder model absent, display delay absent
        bits.u(12, 0x0001);
        bits.u(5, 0);
        bits.u(1, 0); // decoder_model_present_for_this_op[1] = 0
        bits.u(1, 0); // initial_display_delay_present_for_this_op[1] = 0 (no 4-bit field follows!)
        // Frame dimensions: 640x360
        bits.u(4, 9); // 10 width bits
        bits.u(4, 8); // 9 height bits
        bits.u(10, 639);
        bits.u(9, 359);
        bits.u(1, 0); // frame_id_numbers_present_flag
        bits.u(1, 0); // use_128x128_superblock
        bits.u(1, 1); // enable_filter_intra
        bits.u(1, 1); // enable_intra_edge_filter
        bits.u(1, 0); // interintra
        bits.u(1, 0); // masked
        bits.u(1, 0); // warped
        bits.u(1, 0); // dual
        bits.u(1, 0); // enable_order_hint = 0
        bits.u(1, 1); // seq_choose_screen_content_tools = 1
        bits.u(1, 1); // seq_choose_integer_mv = 1
        bits.u(1, 0); // superres
        bits.u(1, 1); // cdef
        bits.u(1, 1); // restoration
        // color_config: 8-bit BT.709 limited
        bits.u(1, 0); // high_bitdepth
        bits.u(1, 0); // mono_chrome
        bits.u(1, 1); // color_description_present_flag
        bits.u(8, 1); // bt709
        bits.u(8, 1); // bt709
        bits.u(8, 1); // bt709
        bits.u(1, 0); // limited range
        bits.u(2, 1); // chroma_sample_position = vertical
        bits.u(1, 0); // separate_uv_delta_q
        bits.u(1, 1); // film_grain_params_present = true
        bits.stop();

        let parsed = parse_sequence_header(&obu(OBU_SEQUENCE_HEADER, &bits.finish()))
            .expect("multi-op header with decoder model and display delay parses");
        assert_eq!(parsed.profile, 0);
        assert_eq!(parsed.level_index, 8);
        assert_eq!(parsed.level_name(), "4.0");
        assert_eq!(parsed.tier, 1);
        assert_eq!(parsed.width, 640);
        assert_eq!(parsed.height, 360);
        assert_eq!(parsed.bit_depth, 8);
        assert_eq!(parsed.frame_rate, Some((30, 1)));
        assert_eq!(parsed.chroma_sample_position, 1);
        assert!(parsed.film_grain_params_present);
        let colour = parsed.colour.expect("colour description parsed");
        assert_eq!(colour.primaries, 1);
        assert_eq!(colour.transfer_characteristics, 1);
        assert_eq!(colour.matrix_coefficients, 1);
        assert!(!colour.full_range);
    }

    #[test]
    fn av1_ivf_container_extracts_sequence_header_and_metadata() {
        let rav1e_yuv420p: &[u8] = &[
            0x12, 0x00, 0x0a, 0x0d, 0x00, 0x00, 0x00, 0xf9, 0x9b, 0xfd, 0xf1, 0x08, 0x56, 0x40,
            0x80, 0x80, 0x85,
        ];
        let meta = av1_metadata();
        let ivf = wrap_ivf(b"AV01", 128, 96, &[rav1e_yuv420p, &meta]);
        let stream = parse_av1_stream(&ivf).expect("AV1 IVF container parses");
        let header = stream
            .sequence_header
            .expect("IVF frame carries sequence header");
        assert_eq!(header.profile, 0);
        assert_eq!(header.width, 128);
        assert_eq!(header.height, 96);
        assert_eq!(header.bit_depth, 8);
        let hdr = stream.hdr.expect("IVF frame carries HDR metadata");
        assert_eq!(hdr.max_content_light_level, 1000);
        assert_eq!(hdr.max_frame_average_light_level, 400);

        // Non-AV1 IVF (e.g. VP90) and truncated IVF are refused cleanly.
        let vp9_ivf = wrap_ivf(b"VP90", 128, 96, &[rav1e_yuv420p]);
        assert!(parse_av1_stream(&vp9_ivf).is_err());
        assert!(parse_av1_stream(&ivf[..20]).is_err());
        assert!(parse_av1_stream(&ivf[..ivf.len() - 2]).is_err());
    }

    #[test]
    fn truncated_extension_obu_is_refused_without_panicking() {
        // Extension flag set (0x04), but only 1 byte present.
        assert!(split_obu(&[(OBU_SEQUENCE_HEADER << 3) | 0x04]).is_err());
    }

    #[test]
    fn reserved_zero_obu_header_only_ivf_garbage_and_mkv_are_rejected_cleanly() {
        // Leading 0x00 (reserved OBU type 0, size-less) must never fake an AV1 unit.
        assert!(parse_obu_header(&[0x00]).is_err());
        assert!(split_obu(&[0x00, 0x00, 0x00, 0x1c, b'f', b't', b'y', b'p']).is_err());
        assert!(parse_av1_stream(&[0x00; 64]).is_err());
        assert!(parse_bitstream(&[0x00; 64]).is_err());

        // Header-only IVF (0 frames) must fail cleanly instead of returning sequence_header: null.
        let empty_ivf = wrap_ivf(b"AV01", 128, 96, &[]);
        assert!(parse_av1_stream(&empty_ivf).is_err());
        assert!(parse_bitstream(&empty_ivf).is_err());

        // 1 KB deterministic pseudo-random garbage must fail cleanly.
        let garbage: Vec<u8> = (0..1024u32)
            .map(|i| ((i.wrapping_mul(1103515245).wrapping_add(12345)) >> 16) as u8)
            .collect();
        assert!(parse_av1_stream(&garbage).is_err());
        assert!(parse_bitstream(&garbage).is_err());

        // Matroska/WebM EBML header must report a clear container message, not "forbidden bit".
        let mut mkv = vec![0x1A, 0x45, 0xDF, 0xA3, 0x9F, 0x42, 0x86, 0x81, 0x01];
        mkv.resize(128, 0x80);
        let err = parse_bitstream(&mkv).unwrap_err();
        assert!(
            err.contains("Matroska/WebM"),
            "expected clear MKV/WebM container error, got: {err}"
        );
        assert!(
            !err.contains("forbidden bit"),
            "MKV/WebM error must not blame OBU forbidden bit: {err}"
        );
    }

    #[test]
    fn iso_bmff_mp4_with_av1c_parses_sequence_header_and_rejects_non_av1_hevc_mp4() {
        fn mp4_box(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
            let size = (8 + payload.len()) as u32;
            let mut out = Vec::with_capacity(size as usize);
            out.extend_from_slice(&size.to_be_bytes());
            out.extend_from_slice(fourcc);
            out.extend_from_slice(payload);
            out
        }

        let seq_obu = av1_sequence_header();
        let av1c_record = build_av1c_from_sequence_header(&seq_obu).expect("build av1C");
        let av1c_box = mp4_box(b"av1C", &av1c_record);

        let mut av01_payload = vec![0u8; 78];
        av01_payload.extend_from_slice(&av1c_box);
        let av01_box = mp4_box(b"av01", &av01_payload);

        let mut stsd_payload = vec![0u8; 4]; // version + flags
        stsd_payload.extend_from_slice(&1u32.to_be_bytes()); // entry_count = 1
        stsd_payload.extend_from_slice(&av01_box);
        let stsd_box = mp4_box(b"stsd", &stsd_payload);
        let stbl_box = mp4_box(b"stbl", &stsd_box);
        let minf_box = mp4_box(b"minf", &stbl_box);
        let mdia_box = mp4_box(b"mdia", &minf_box);
        let trak_box = mp4_box(b"trak", &mdia_box);
        let moov_box = mp4_box(b"moov", &trak_box);
        let ftyp_box = mp4_box(b"ftyp", b"isom\x00\x00\x02\x00isomav01mp41");

        let mut mp4 = Vec::new();
        mp4.extend_from_slice(&ftyp_box);
        mp4.extend_from_slice(&moov_box);

        let parsed = parse_bitstream(&mp4).expect("AV1 ISO-BMFF MP4 parses");
        match parsed {
            ParsedBitstream::Av1(stream) => {
                let header = stream.sequence_header.expect("MP4 av1C carries sequence header");
                assert_eq!(header.width, 1920);
                assert_eq!(header.height, 1080);
                assert_eq!(header.bit_depth, 10);
            }
            ParsedBitstream::Hevc(_) => panic!("expected AV1 from av01 MP4"),
        }

        // An ISO-BMFF file with only ftyp (or an H.264 avc1 track) is rejected cleanly.
        assert!(parse_bitstream(&ftyp_box).is_err());
    }

    /// A synthetic picture with a pattern every direction codes differently.
    fn coder_picture(width: usize, height: usize) -> DecodedPicture {
        let mut y = vec![0u8; width * height];
        for (index, slot) in y.iter_mut().enumerate() {
            let x = index % width;
            let row = index / width;
            *slot = ((x * 7 + row * 13) % 256) as u8;
        }
        let cw = (width + 1) / 2;
        let ch = (height + 1) / 2;
        let mut u = vec![0u8; cw * ch];
        let mut v = vec![0u8; cw * ch];
        for (index, slot) in u.iter_mut().enumerate() {
            *slot = ((index * 11) % 256) as u8;
        }
        for (index, slot) in v.iter_mut().enumerate() {
            *slot = (255 - (index * 5) % 256) as u8;
        }
        DecodedPicture { width, height, y, u, v }
    }

    /// The mean squared error across the three planes of two pictures.
    fn coder_mse(a: &DecodedPicture, b: &DecodedPicture) -> f64 {
        let mut total = 0.0;
        let mut count = 0usize;
        for (plane_a, plane_b) in [(&a.y, &b.y), (&a.u, &b.u), (&a.v, &b.v)] {
            for index in 0..plane_a.len() {
                let delta = plane_a[index] as f64 - plane_b[index] as f64;
                total += delta * delta;
                count += 1;
            }
        }
        total / count as f64
    }

    #[test]
    fn the_hevc_parameter_sets_parse_back() {
        let vps = emit_video_parameter_set(0, 1, 93, 0x4000_0000);
        let sps = emit_sequence_parameter_set(0, 0, 640, 480, 8, 1, 93, 0x4000_0000);
        let pps = emit_picture_parameter_set(0, 0, -10);
        let video = parse_video_parameter_set(&vps).expect("the video set parses");
        assert_eq!(video.id, 0);
        assert_eq!(video.max_layers, 1);
        assert_eq!(video.max_sub_layers, 1);
        assert_eq!(video.profile_tier_level.profile_idc, 1);
        assert_eq!(video.profile_tier_level.level_idc, 93);
        assert_eq!(video.profile_tier_level.compatibility_flags, 0x4000_0000);
        let sequence = parse_sequence_parameter_set(&sps).expect("the sequence set parses");
        assert_eq!(sequence.id, 0);
        assert_eq!(sequence.width, 640);
        assert_eq!(sequence.height, 480);
        assert_eq!(sequence.bit_depth_luma, 8);
        assert_eq!(sequence.bit_depth_chroma, 8);
        assert_eq!(sequence.chroma_format_idc, 1);
        let picture = parse_picture_parameter_set(&pps).expect("the picture set parses");
        assert_eq!(picture.id, 0);
        assert_eq!(picture.sequence_parameter_set_id, 0);
        assert_eq!(picture.init_qp_minus26, -10);
    }

    #[test]
    fn an_hevc_picture_round_trips() {
        let picture = coder_picture(64, 48);
        let coded = encode_hevc_intra(&picture, &HevcIntraKnobs::default()).expect("the picture codes");
        let decoded = decode_hevc_intra(
            &coded.video_parameter_set,
            &coded.sequence_parameter_set,
            &coded.picture_parameter_set,
            &coded.slice,
        )
        .expect("the slice decodes");
        assert_eq!(decoded.width, 64);
        assert_eq!(decoded.height, 48);
        let mse = coder_mse(&picture, &decoded);
        assert!(mse < 64.0, "the round trip drifts too far: {mse}");
    }

    #[test]
    fn an_odd_sized_hevc_picture_round_trips() {
        let picture = coder_picture(33, 17);
        let coded = encode_hevc_intra(&picture, &HevcIntraKnobs::default()).expect("the picture codes");
        let decoded = decode_hevc_intra(
            &coded.video_parameter_set,
            &coded.sequence_parameter_set,
            &coded.picture_parameter_set,
            &coded.slice,
        )
        .expect("the slice decodes");
        assert_eq!(decoded.width, 33);
        assert_eq!(decoded.height, 17);
        let mse = coder_mse(&picture, &decoded);
        assert!(mse < 64.0, "the round trip drifts too far: {mse}");
    }

    #[test]
    fn an_hevc_stream_carries_its_parameter_sets() {
        let picture = coder_picture(16, 16);
        let coded = encode_hevc_intra(&picture, &HevcIntraKnobs::default()).expect("the picture codes");
        let stream = parse_hevc_stream(&annex_b(&[
            coded.video_parameter_set.clone(),
            coded.sequence_parameter_set.clone(),
            coded.picture_parameter_set.clone(),
            coded.slice.clone(),
        ]))
        .expect("the stream parses");
        assert!(stream.video_parameter_set.is_some());
        assert!(stream.sequence_parameter_set.is_some());
        assert!(stream.picture_parameter_set.is_some());
        assert!(stream.units.iter().any(|unit| unit.unit_type == IDR_W_RADL));
        let record = build_hvcc_from_parameter_sets(
            &coded.video_parameter_set,
            &coded.sequence_parameter_set,
            &coded.picture_parameter_set,
            4,
        )
        .expect("the record builds");
        let config = parse_hvcc(&record).expect("the record parses");
        assert_eq!(config.profile_tier_level.profile_idc, 1);
        assert_eq!(config.nal_length_size, 4);
        assert_eq!(config.arrays.len(), 3);
    }

    #[test]
    fn an_av1_sequence_header_round_trips() {
        let knobs = Av1IntraKnobs::default();
        let unit = emit_av1_sequence_header(640, 480, &knobs);
        let header = parse_sequence_header(&unit).expect("the header parses");
        assert_eq!(header.width, 640);
        assert_eq!(header.height, 480);
        assert_eq!(header.profile, 0);
        assert_eq!(header.level_index, 8);
        assert_eq!(header.bit_depth, 8);
        assert!(!header.monochrome);
        assert!(header.chroma_subsampling_x);
        assert!(header.chroma_subsampling_y);
        let record = build_av1c_from_sequence_header(&unit).expect("the record builds");
        let parsed = parse_av1c(&record).expect("the record parses");
        assert_eq!(parsed.profile, 0);
        assert_eq!(parsed.level_index, 8);
        assert_eq!(parsed.bit_depth, 8);
        assert_eq!(parsed.config_obus, unit);
    }

    #[test]
    fn an_av1_picture_round_trips() {
        let picture = coder_picture(32, 24);
        let coded =
            encode_av1_intra(&picture, &Av1IntraKnobs::default()).expect("the picture codes");
        let stream = parse_av1_stream(
            &[coded.sequence_header.clone(), coded.frame.clone()].concat(),
        )
        .expect("the stream parses");
        assert!(stream.sequence_header.is_some());
        assert!(stream.units.iter().any(|unit| unit.unit_type == OBU_FRAME));
        let decoded =
            decode_av1_intra(&coded.sequence_header, &coded.frame).expect("the frame decodes");
        assert_eq!(decoded.width, 32);
        assert_eq!(decoded.height, 24);
        let mse = coder_mse(&picture, &decoded);
        assert!(mse < 64.0, "the round trip drifts too far: {mse}");
    }
}
