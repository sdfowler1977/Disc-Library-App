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
//! ISO/IEC 23008-2 Main Profile intra HEVC encoder and decoder and an AOMedia
//! AV1 Main Profile intra encoder and decoder.

use std::fmt;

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

/// A writer over the bit packed fields of a slice, frame, or parameter set header.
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

    /// Write a signed exponential Golomb code: positive values take odd codes, negative take even.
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

    /// Close a payload with the RBSP/OBU trailing stop bit and zero alignment.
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

    /// Pad with zero bits until byte-aligned (AV1 `byte_alignment()`).
    fn byte_align_zero(&mut self) {
        while self.position % 8 != 0 {
            self.u(1, 0);
        }
    }

    fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

// ---------------------------------------------------------------------------
// HEVC (ISO/IEC 23008-2 Main Profile Intra Codec)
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

/// Minimum HEVC level supporting the coded luma sample count (Table A.8).
fn hevc_level_for_dimensions(coded_width: u32, coded_height: u32, requested: u8) -> u8 {
    let samples = u64::from(coded_width) * u64::from(coded_height);
    let required = if samples <= 983_040 {
        93 // Level 3.1
    } else if samples <= 2_228_224 {
        120 // Level 4.0
    } else if samples <= 8_912_896 {
        153 // Level 5.1
    } else if samples <= 35_651_584 {
        183 // Level 6.1
    } else {
        186 // Level 6.2
    };
    requested.max(required)
}

/// Emit the profile, tier and level fields of a single layer parameter set.
fn emit_profile_tier_level(
    bits: &mut HeaderWriter,
    profile_idc: u8,
    level_idc: u8,
    compatibility_flags: u32,
) {
    bits.u(2, 0); // general_profile_space
    bits.u(1, 0); // general_tier_flag
    bits.u(5, u64::from(profile_idc));
    bits.u(32, u64::from(compatibility_flags));
    // general_progressive_source_flag = 1, general_frame_only_constraint_flag = 1
    bits.u(48, 0x9000_0000_0000);
    bits.u(8, u64::from(level_idc));
}

/// Emit the VUI parameters of an 8-bit limited-range BT.601 sequence parameter set.
fn emit_vui_parameters(bits: &mut HeaderWriter) {
    bits.u(1, 1); // vui_parameters_present_flag
    bits.u(1, 0); // aspect_ratio_info_present_flag
    bits.u(1, 0); // overscan_info_present_flag
    bits.u(1, 1); // video_signal_type_present_flag
    bits.u(3, 5); // video_format = unspecified
    bits.u(1, 0); // video_full_range_flag = limited range
    bits.u(1, 1); // colour_description_present_flag
    bits.u(8, 6); // colour_primaries = SMPTE 170M / BT.601
    bits.u(8, 6); // transfer_characteristics = BT.601
    bits.u(8, 6); // matrix_coeffs = BT.601
    bits.u(1, 0); // chroma_loc_info_present_flag
    bits.u(1, 0); // neutral_chroma_indication_flag
    bits.u(1, 0); // field_seq_flag
    bits.u(1, 0); // frame_field_info_present_flag
    bits.u(1, 0); // default_display_window_flag
    bits.u(1, 0); // vui_timing_info_present_flag
    bits.u(1, 0); // bitstream_restriction_flag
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
    bits.u(1, 1); // vps_base_layer_internal_flag
    bits.u(1, 1); // vps_base_layer_available_flag
    bits.u(6, 0); // vps_max_layers_minus1
    bits.u(3, 0); // vps_max_sub_layers_minus1
    bits.u(1, 1); // vps_temporal_id_nesting_flag
    bits.u(16, 0xffff); // vps_reserved_0xffff_16bits
    emit_profile_tier_level(&mut bits, profile_idc, level_idc, compatibility_flags);
    bits.u(1, 0); // vps_sub_layer_ordering_info_present_flag
    bits.ue(0); // vps_max_dec_pic_buffering_minus1[0]
    bits.ue(0); // vps_max_num_reorder_pics[0]
    bits.ue(0); // vps_max_latency_increase_plus1[0]
    bits.u(6, 0); // vps_max_layer_id
    bits.ue(0); // vps_num_layer_sets_minus1
    bits.u(1, 0); // vps_timing_info_present_flag
    bits.u(1, 0); // vps_extension_flag
    bits.stop();
    frame_nal(VIDEO_PARAMETER_SET, &bits.finish())
}

/// Emit a sequence parameter set NAL for a Main Profile 4:2:0 intra sequence.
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
    let coded_width = (width + 7) & !7;
    let coded_height = (height + 7) & !7;
    let has_crop = coded_width != width || coded_height != height;

    let mut bits = HeaderWriter::new();
    bits.u(4, u64::from(vps_id));
    bits.u(3, 0); // sps_max_sub_layers_minus1
    bits.u(1, 1); // sps_temporal_id_nesting_flag
    emit_profile_tier_level(&mut bits, profile_idc, level_idc, compatibility_flags);
    bits.ue(sps_id);
    bits.ue(1); // chroma_format_idc = 4:2:0
    bits.ue(coded_width);
    bits.ue(coded_height);
    if has_crop {
        bits.u(1, 1); // conformance_window_flag
        bits.ue(0); // conf_win_left_offset
        bits.ue((coded_width - width) / 2); // conf_win_right_offset (SubWidthC = 2)
        bits.ue(0); // conf_win_top_offset
        bits.ue((coded_height - height) / 2); // conf_win_bottom_offset (SubHeightC = 2)
    } else {
        bits.u(1, 0);
    }
    let depth = u32::from(bit_depth.saturating_sub(8));
    bits.ue(depth); // bit_depth_luma_minus8
    bits.ue(depth); // bit_depth_chroma_minus8
    bits.ue(0); // log2_max_pic_order_cnt_lsb_minus4
    bits.u(1, 0); // sps_sub_layer_ordering_info_present_flag
    bits.ue(0); // sps_max_dec_pic_buffering_minus1[0]
    bits.ue(0); // sps_max_num_reorder_pics[0]
    bits.ue(0); // sps_max_latency_increase_plus1[0]
    bits.ue(0); // log2_min_luma_coding_block_size_minus3 -> MinCb = 8
    bits.ue(1); // log2_diff_max_min_luma_coding_block_size -> Ctb = 16
    bits.ue(0); // log2_min_luma_transform_block_size_minus2 -> MinTb = 4
    bits.ue(1); // log2_diff_max_min_luma_transform_block_size -> MaxTb = 8
    bits.ue(0); // max_transform_hierarchy_depth_inter
    bits.ue(0); // max_transform_hierarchy_depth_intra
    bits.u(1, 0); // scaling_list_enabled_flag
    bits.u(1, 0); // amp_enabled_flag
    bits.u(1, 0); // sample_adaptive_offset_enabled_flag
    bits.u(1, 0); // pcm_enabled_flag
    bits.ue(0); // num_short_term_ref_pic_sets
    bits.u(1, 0); // long_term_ref_pics_present_flag
    bits.u(1, 0); // sps_temporal_mvp_enabled_flag
    bits.u(1, 0); // strong_intra_smoothing_enabled_flag
    emit_vui_parameters(&mut bits);
    bits.u(1, 0); // sps_extension_present_flag
    bits.stop();
    frame_nal(SEQUENCE_PARAMETER_SET, &bits.finish())
}

/// Emit a picture parameter set NAL with deblocking disabled for exact intra reconstruction.
pub fn emit_picture_parameter_set(pps_id: u32, sps_id: u32, init_qp_minus26: i32) -> Vec<u8> {
    let mut bits = HeaderWriter::new();
    bits.ue(pps_id);
    bits.ue(sps_id);
    bits.u(1, 0); // dependent_slice_segments_enabled_flag
    bits.u(1, 0); // output_flag_present_flag
    bits.u(3, 0); // num_extra_slice_header_bits
    bits.u(1, 0); // sign_data_hiding_enabled_flag
    bits.u(1, 0); // cabac_init_present_flag
    bits.ue(0); // num_ref_idx_l0_default_active_minus1
    bits.ue(0); // num_ref_idx_l1_default_active_minus1
    bits.se(init_qp_minus26);
    bits.u(1, 0); // constrained_intra_pred_flag
    bits.u(1, 0); // transform_skip_enabled_flag
    bits.u(1, 0); // cu_qp_delta_enabled_flag
    bits.se(0); // pps_cb_qp_offset
    bits.se(0); // pps_cr_qp_offset
    bits.u(1, 0); // pps_slice_chroma_qp_offsets_present_flag
    bits.u(1, 0); // weighted_pred_flag
    bits.u(1, 0); // weighted_bipred_flag
    bits.u(1, 0); // transquant_bypass_enabled_flag
    bits.u(1, 0); // tiles_enabled_flag
    bits.u(1, 0); // entropy_coding_sync_enabled_flag
    bits.u(1, 0); // pps_loop_filter_across_slices_enabled_flag
    bits.u(1, 1); // deblocking_filter_control_present_flag
    bits.u(1, 0); // deblocking_filter_override_enabled_flag
    bits.u(1, 1); // pps_deblocking_filter_disabled_flag
    bits.u(1, 0); // pps_scaling_list_data_present_flag
    bits.u(1, 0); // lists_modification_present_flag
    bits.ue(0); // log2_parallel_merge_level_minus2
    bits.u(1, 0); // slice_segment_header_extension_present_flag
    bits.u(1, 0); // pps_extension_present_flag
    bits.stop();
    frame_nal(PICTURE_PARAMETER_SET, &bits.finish())
}

/// Check that a picture carries positive even 4:2:0 planes matching its shape.
fn validate_picture(picture: &DecodedPicture) -> Result<(), String> {
    if picture.width == 0 || picture.height == 0 {
        return Err("the picture has no pixels".to_string());
    }
    if picture.width % 2 != 0 || picture.height % 2 != 0 {
        return Err("a 4:2:0 picture requires positive even width and height".to_string());
    }
    let cw = picture.width / 2;
    let ch = picture.height / 2;
    if picture.y.len() != picture.width * picture.height {
        return Err("the luma plane does not match the picture shape".to_string());
    }
    if picture.u.len() != cw * ch || picture.v.len() != cw * ch {
        return Err("the chroma planes do not match the picture shape".to_string());
    }
    Ok(())
}

// --- HEVC CABAC arithmetic coder (ISO/IEC 23008-2 Section 9.3) ---

const HEVC_RANGE_TAB_LPS: [[u8; 4]; 64] = [
    [128, 176, 208, 240], [128, 167, 197, 227], [128, 158, 187, 216], [123, 150, 178, 205],
    [116, 142, 169, 195], [111, 135, 160, 185], [105, 128, 152, 175], [100, 122, 144, 166],
    [ 95, 116, 137, 158], [ 90, 110, 130, 150], [ 85, 104, 123, 142], [ 81,  99, 117, 135],
    [ 77,  94, 111, 128], [ 73,  89, 105, 122], [ 69,  85, 100, 116], [ 66,  80,  95, 110],
    [ 62,  76,  90, 104], [ 59,  72,  86,  99], [ 56,  69,  81,  94], [ 53,  65,  77,  89],
    [ 51,  62,  73,  85], [ 48,  59,  69,  80], [ 46,  56,  66,  76], [ 43,  53,  63,  72],
    [ 41,  50,  59,  69], [ 39,  48,  56,  65], [ 37,  45,  54,  62], [ 35,  43,  51,  59],
    [ 33,  41,  48,  56], [ 32,  39,  46,  53], [ 30,  37,  43,  50], [ 29,  35,  41,  48],
    [ 27,  33,  39,  45], [ 26,  31,  37,  43], [ 24,  30,  35,  41], [ 23,  28,  33,  39],
    [ 22,  27,  32,  37], [ 21,  26,  30,  35], [ 20,  24,  29,  33], [ 19,  23,  27,  31],
    [ 18,  22,  26,  30], [ 17,  21,  25,  28], [ 16,  20,  23,  27], [ 15,  19,  22,  25],
    [ 14,  18,  21,  24], [ 14,  17,  20,  23], [ 13,  16,  19,  22], [ 12,  15,  18,  21],
    [ 12,  14,  17,  20], [ 11,  14,  16,  19], [ 11,  13,  15,  18], [ 10,  12,  15,  17],
    [ 10,  12,  14,  16], [  9,  11,  13,  15], [  9,  11,  12,  14], [  8,  10,  12,  14],
    [  8,   9,  11,  13], [  7,   9,  11,  12], [  7,   9,  10,  12], [  7,   8,  10,  11],
    [  6,   8,   9,  11], [  6,   7,   9,  10], [  6,   7,   8,   9], [  2,   2,   2,   2],
];

const HEVC_TRANS_IDX_LPS: [u8; 64] = [
     0,  0,  1,  2,  2,  4,  4,  5,  6,  7,  8,  9,  9, 11, 11, 12,
    13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21, 21, 22, 22, 23, 24,
    24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33,
    33, 33, 34, 34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
];

const HEVC_TRANS_IDX_MPS: [u8; 64] = [
     1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16,
    17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
    33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
    49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 62, 63,
];

#[derive(Clone, Copy)]
struct HevcCtx {
    state: u8,
    mps: u8,
}

impl HevcCtx {
    fn from_init(init_value: u8, slice_qp: i32) -> Self {
        let slope_idx = i32::from(init_value >> 4);
        let offset_idx = i32::from(init_value & 15);
        let m = slope_idx * 5 - 45;
        let n = (offset_idx << 3) - 16;
        let pre = (((m * slice_qp.clamp(0, 51)) >> 4) + n).clamp(1, 126);
        if pre <= 63 {
            Self { state: (63 - pre) as u8, mps: 0 }
        } else {
            Self { state: (pre - 64) as u8, mps: 1 }
        }
    }
}

struct HevcCabacEnc {
    low: u32,
    range: u32,
    first_bit: bool,
    outstanding: u32,
    out: Vec<u8>,
    cur_byte: u8,
    cur_bits: u8,
}

impl HevcCabacEnc {
    fn new() -> Self {
        Self {
            low: 0,
            range: 510,
            first_bit: true,
            outstanding: 0,
            out: Vec::with_capacity(2048),
            cur_byte: 0,
            cur_bits: 0,
        }
    }

    #[inline]
    fn write_raw_bit(&mut self, bit: u8) {
        self.cur_byte = (self.cur_byte << 1) | (bit & 1);
        self.cur_bits += 1;
        if self.cur_bits == 8 {
            self.out.push(self.cur_byte);
            self.cur_byte = 0;
            self.cur_bits = 0;
        }
    }

    #[inline]
    fn put_bit(&mut self, bit: u8) {
        if self.first_bit {
            self.first_bit = false;
        } else {
            self.write_raw_bit(bit);
        }
        let inv = 1 - bit;
        while self.outstanding > 0 {
            self.write_raw_bit(inv);
            self.outstanding -= 1;
        }
    }

    #[inline]
    fn renorm(&mut self) {
        while self.range < 256 {
            if self.low < 256 {
                self.put_bit(0);
            } else if self.low >= 512 {
                self.low -= 512;
                self.put_bit(1);
            } else {
                self.low -= 256;
                self.outstanding += 1;
            }
            self.range <<= 1;
            self.low <<= 1;
        }
    }

    #[inline]
    fn encode_bin(&mut self, ctx: &mut HevcCtx, bin: u8) {
        let q = ((self.range >> 6) & 3) as usize;
        let r_lps = u32::from(HEVC_RANGE_TAB_LPS[usize::from(ctx.state)][q]);
        self.range -= r_lps;
        if bin != ctx.mps {
            self.low += self.range;
            self.range = r_lps;
            if ctx.state == 0 {
                ctx.mps = 1 - ctx.mps;
            }
            ctx.state = HEVC_TRANS_IDX_LPS[usize::from(ctx.state)];
        } else {
            ctx.state = HEVC_TRANS_IDX_MPS[usize::from(ctx.state)];
        }
        self.renorm();
    }

    #[inline]
    fn encode_bypass(&mut self, bin: u8) {
        self.low <<= 1;
        if bin != 0 {
            self.low += self.range;
        }
        if self.low >= 1024 {
            self.put_bit(1);
            self.low -= 1024;
        } else if self.low < 512 {
            self.put_bit(0);
        } else {
            self.low -= 512;
            self.outstanding += 1;
        }
    }

    #[inline]
    fn encode_bypass_bins(&mut self, val: u32, count: usize) {
        for shift in (0..count).rev() {
            self.encode_bypass(((val >> shift) & 1) as u8);
        }
    }

    #[inline]
    fn encode_terminate(&mut self, bin: u8) {
        self.range -= 2;
        if bin != 0 {
            self.low += self.range;
            self.range = 2;
            self.renorm();
            self.put_bit(((self.low >> 9) & 1) as u8);
            self.write_raw_bit(((self.low >> 8) & 1) as u8);
            self.write_raw_bit(1);
            while self.cur_bits != 0 {
                self.write_raw_bit(0);
            }
        } else {
            self.renorm();
        }
    }

    fn finish(self) -> Vec<u8> {
        self.out
    }
}

struct HevcCabacDec<'a> {
    data: &'a [u8],
    bit_pos: usize,
    range: u32,
    offset: u32,
}

impl<'a> HevcCabacDec<'a> {
    fn new(data: &'a [u8]) -> Result<Self, String> {
        if data.len() < 2 {
            return Err("the HEVC CABAC slice payload is too short".to_string());
        }
        let mut dec = Self { data, bit_pos: 0, range: 510, offset: 0 };
        let mut offset = 0u32;
        for _ in 0..9 {
            offset = (offset << 1) | u32::from(dec.read_bit());
        }
        dec.offset = offset;
        Ok(dec)
    }

    #[inline]
    fn read_bit(&mut self) -> u8 {
        let byte_idx = self.bit_pos / 8;
        let bit_idx = 7 - (self.bit_pos % 8);
        self.bit_pos += 1;
        self.data.get(byte_idx).map_or(0, |&b| (b >> bit_idx) & 1)
    }

    #[inline]
    fn decode_bin(&mut self, ctx: &mut HevcCtx) -> u8 {
        let q = ((self.range >> 6) & 3) as usize;
        let r_lps = u32::from(HEVC_RANGE_TAB_LPS[usize::from(ctx.state)][q]);
        self.range -= r_lps;
        let bin = if self.offset >= self.range {
            self.offset -= self.range;
            self.range = r_lps;
            let b = 1 - ctx.mps;
            if ctx.state == 0 {
                ctx.mps = 1 - ctx.mps;
            }
            ctx.state = HEVC_TRANS_IDX_LPS[usize::from(ctx.state)];
            b
        } else {
            let b = ctx.mps;
            ctx.state = HEVC_TRANS_IDX_MPS[usize::from(ctx.state)];
            b
        };
        while self.range < 256 {
            self.range <<= 1;
            self.offset = (self.offset << 1) | u32::from(self.read_bit());
        }
        bin
    }

    #[inline]
    fn decode_bypass(&mut self) -> u8 {
        self.offset = (self.offset << 1) | u32::from(self.read_bit());
        if self.offset >= self.range {
            self.offset -= self.range;
            1
        } else {
            0
        }
    }

    #[inline]
    fn decode_bypass_bins(&mut self, count: usize) -> u32 {
        let mut v = 0u32;
        for _ in 0..count {
            v = (v << 1) | u32::from(self.decode_bypass());
        }
        v
    }

    #[inline]
    fn decode_terminate(&mut self) -> u8 {
        self.range -= 2;
        if self.offset >= self.range {
            1
        } else {
            while self.range < 256 {
                self.range <<= 1;
                self.offset = (self.offset << 1) | u32::from(self.read_bit());
            }
            0
        }
    }
}

struct HevcSliceContexts {
    split_cu: [HevcCtx; 3],
    part_mode: HevcCtx,
    prev_intra_luma: HevcCtx,
    intra_chroma: HevcCtx,
    cbf_luma: [HevcCtx; 2],
    cbf_chroma: [HevcCtx; 4],
    last_x_prefix: [HevcCtx; 18],
    last_y_prefix: [HevcCtx; 18],
    coded_sb: [HevcCtx; 4],
    sig_coeff: [HevcCtx; 42],
    gt1: [HevcCtx; 24],
    gt2: [HevcCtx; 6],
}

impl HevcSliceContexts {
    fn new(slice_qp: i32) -> Self {
        const LAST_PREFIX_INIT: [u8; 18] = [
            110, 110, 124, 125, 140, 153, 125, 127, 140,
            109, 111, 143, 127, 111,  79, 108, 123,  63,
        ];
        const SIG_COEFF_INIT: [u8; 42] = [
            111, 111, 125, 110, 110,  94, 124, 108, 124,
            107, 125, 141, 179, 153, 125, 107, 125, 141,
            179, 153, 125, 107, 125, 141, 179, 153, 125,
            140, 139, 182, 182, 152, 136, 152, 136, 153,
            136, 139, 111, 136, 139, 111,
        ];
        const GT1_INIT: [u8; 24] = [
            140,  92, 137, 138, 140, 152, 138, 139,
            153,  74, 149,  92, 139, 107, 122, 152,
            140, 179, 166, 182, 140, 227, 122, 197,
        ];
        const GT2_INIT: [u8; 6] = [138, 153, 136, 167, 152, 152];
        let mk = |v: u8| HevcCtx::from_init(v, slice_qp);
        Self {
            split_cu: [mk(139), mk(141), mk(157)],
            part_mode: mk(184),
            prev_intra_luma: mk(184),
            intra_chroma: mk(63),
            cbf_luma: [mk(111), mk(141)],
            cbf_chroma: [mk(94), mk(138), mk(182), mk(154)],
            last_x_prefix: LAST_PREFIX_INIT.map(mk),
            last_y_prefix: LAST_PREFIX_INIT.map(mk),
            coded_sb: [mk(91), mk(171), mk(134), mk(141)],
            sig_coeff: SIG_COEFF_INIT.map(mk),
            gt1: GT1_INIT.map(mk),
            gt2: GT2_INIT.map(mk),
        }
    }
}

// --- HEVC Intra Prediction (ISO/IEC 23008-2 Section 8.4.4.2) ---

const HEVC_INTRA_PRED_ANGLE: [i32; 33] = [
    32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32,
    -26, -21, -17, -13, -9, -5, -2, 0, 2, 5, 9, 13, 17, 21, 26, 32,
];

const HEVC_INV_ANGLE: [i32; 15] = [
    -4096, -1638, -910, -630, -482, -390, -315, -256,
    -315, -390, -482, -630, -910, -1638, -4096,
];

/// Build the substituted reference sample chain `ref_line[0..=4*n]` for an `n x n`
/// intra block at `(x0, y0)` inside a `(pw, ph)` plane in 16x16 CTU Z-order.
fn hevc_build_ref_samples(
    plane: &[u8],
    pw: usize,
    ph: usize,
    x0: usize,
    y0: usize,
    n: usize,
) -> [u8; 33] {
    let bx = (x0 / n) & 1;
    let by = (y0 / n) & 1;
    let has_left = x0 > 0;
    let has_top = y0 > 0;
    let has_top_left = has_left && has_top;
    let has_bottom_left = bx == 0 && by == 0 && has_left && y0 + n < ph;
    let has_top_right = !(bx == 1 && by == 1) && has_top && x0 + n < pw;

    let total = 4 * n + 1;
    let mut vals = [128u8; 33];
    let mut avail = [false; 33];

    // 0..n: bottom-left (from y0+2n-1 up to y0+n)
    if has_bottom_left {
        for i in 0..n {
            let y = y0 + 2 * n - 1 - i;
            if y < ph {
                vals[i] = plane[y * pw + (x0 - 1)];
                avail[i] = true;
            }
        }
    }
    // n..2n: left (from y0+n-1 up to y0)
    if has_left {
        for i in 0..n {
            let y = y0 + n - 1 - i;
            if y < ph {
                vals[n + i] = plane[y * pw + (x0 - 1)];
                avail[n + i] = true;
            }
        }
    }
    // 2n: top-left
    if has_top_left {
        vals[2 * n] = plane[(y0 - 1) * pw + (x0 - 1)];
        avail[2 * n] = true;
    }
    // 2n+1..3n+1: top (from x0 to x0+n-1)
    if has_top {
        for i in 0..n {
            let x = x0 + i;
            if x < pw {
                vals[2 * n + 1 + i] = plane[(y0 - 1) * pw + x];
                avail[2 * n + 1 + i] = true;
            }
        }
    }
    // 3n+1..4n+1: top-right (from x0+n to x0+2n-1)
    if has_top_right {
        for i in 0..n {
            let x = x0 + n + i;
            if x < pw {
                vals[3 * n + 1 + i] = plane[(y0 - 1) * pw + x];
                avail[3 * n + 1 + i] = true;
            }
        }
    }

    if let Some(first) = (0..total).find(|&i| avail[i]) {
        let first_val = vals[first];
        for i in 0..first {
            vals[i] = first_val;
        }
        for i in (first + 1)..total {
            if !avail[i] {
                vals[i] = vals[i - 1];
            }
        }
    }
    vals
}

/// Predict one `n x n` (`n = 4` or `8`) HEVC intra block using exact H.265 Section 8.4.4.2 rules.
fn hevc_predict_intra(
    raw_ref: &[u8; 33],
    n: usize,
    c_idx: usize,
    mode: u8,
    out: &mut [u8],
) {
    let total = 4 * n + 1;
    let filter_flag = c_idx == 0
        && n == 8
        && mode != 1
        && (mode == 0 || (i32::from(mode) - 10).abs().min((i32::from(mode) - 26).abs()) > 7);

    let mut r = *raw_ref;
    if filter_flag {
        for i in 1..(total - 1) {
            r[i] = ((u16::from(raw_ref[i - 1])
                + 2 * u16::from(raw_ref[i])
                + u16::from(raw_ref[i + 1])
                + 2)
                >> 2) as u8;
        }
    }

    let log2_n = if n == 8 { 3u32 } else { 2u32 };
    let corner = i32::from(r[2 * n]);
    let p_top = |x: usize| i32::from(r[2 * n + 1 + x]);
    let p_left = |y: usize| i32::from(r[2 * n - 1 - y]);

    match mode {
        0 => {
            // Planar (H.265 8.4.4.2.4)
            let top_n = p_top(n);
            let left_n = p_left(n);
            let n_i = n as i32;
            for y in 0..n {
                let ly = p_left(y);
                let y_i = y as i32;
                for x in 0..n {
                    let x_i = x as i32;
                    let v = (n_i - 1 - x_i) * ly
                        + (x_i + 1) * top_n
                        + (n_i - 1 - y_i) * p_top(x)
                        + (y_i + 1) * left_n
                        + n_i;
                    out[y * n + x] = (v >> (log2_n + 1)) as u8;
                }
            }
        }
        1 => {
            // DC (H.265 8.4.4.2.5)
            let mut sum = n as i32;
            for i in 0..n {
                sum += p_top(i) + p_left(i);
            }
            let dc = sum >> (log2_n + 1);
            if c_idx == 0 {
                out[0] = ((p_left(0) + 2 * dc + p_top(0) + 2) >> 2) as u8;
                for x in 1..n {
                    out[x] = ((p_top(x) + 3 * dc + 2) >> 2) as u8;
                }
                for y in 1..n {
                    out[y * n] = ((p_left(y) + 3 * dc + 2) >> 2) as u8;
                    for x in 1..n {
                        out[y * n + x] = dc as u8;
                    }
                }
            } else {
                for slot in out.iter_mut().take(n * n) {
                    *slot = dc as u8;
                }
            }
        }
        2..=34 => {
            // Angular (H.265 8.4.4.2.6)
            let angle = HEVC_INTRA_PRED_ANGLE[(mode - 2) as usize];
            let mut ref_buf = [0i32; 33]; // indexed by k + n where k in -n..=2n
            let is_ver = mode >= 18;
            ref_buf[n] = corner;
            if is_ver {
                for k in 1..=(2 * n) {
                    ref_buf[n + k] = p_top(k - 1);
                }
                if angle < 0 {
                    let min_k = ((n as i32) * angle) >> 5;
                    if min_k < -1 {
                        let inv = HEVC_INV_ANGLE[(mode - 11) as usize];
                        for k in min_k..=-1 {
                            let idx = ((k * inv + 128) >> 8) as isize;
                            let pos = (2 * n as isize - idx).clamp(0, (total - 1) as isize) as usize;
                            ref_buf[(n as isize + k as isize) as usize] = i32::from(r[pos]);
                        }
                    }
                }
                for y in 0..n {
                    let delta = (y as i32 + 1) * angle;
                    let i_idx = delta >> 5;
                    let i_fact = delta & 31;
                    for x in 0..n {
                        let base = (n as i32 + x as i32 + i_idx + 1) as usize;
                        let val = if i_fact != 0 {
                            ((32 - i_fact) * ref_buf[base] + i_fact * ref_buf[base + 1] + 16) >> 5
                        } else {
                            ref_buf[base]
                        };
                        out[y * n + x] = val.clamp(0, 255) as u8;
                    }
                }
                if mode == 26 && c_idx == 0 {
                    let t0 = p_top(0);
                    for y in 0..n {
                        out[y * n] = (t0 + ((p_left(y) - corner) >> 1)).clamp(0, 255) as u8;
                    }
                }
            } else {
                for k in 1..=(2 * n) {
                    ref_buf[n + k] = p_left(k - 1);
                }
                if angle < 0 {
                    let min_k = ((n as i32) * angle) >> 5;
                    if min_k < -1 {
                        let inv = HEVC_INV_ANGLE[(mode - 11) as usize];
                        for k in min_k..=-1 {
                            let idx = ((k * inv + 128) >> 8) as isize;
                            let pos = (2 * n as isize + idx).clamp(0, (total - 1) as isize) as usize;
                            ref_buf[(n as isize + k as isize) as usize] = i32::from(r[pos]);
                        }
                    }
                }
                for x in 0..n {
                    let delta = (x as i32 + 1) * angle;
                    let i_idx = delta >> 5;
                    let i_fact = delta & 31;
                    for y in 0..n {
                        let base = (n as i32 + y as i32 + i_idx + 1) as usize;
                        let val = if i_fact != 0 {
                            ((32 - i_fact) * ref_buf[base] + i_fact * ref_buf[base + 1] + 16) >> 5
                        } else {
                            ref_buf[base]
                        };
                        out[y * n + x] = val.clamp(0, 255) as u8;
                    }
                }
                if mode == 10 && c_idx == 0 {
                    let l0 = p_left(0);
                    for x in 0..n {
                        out[x] = (l0 + ((p_top(x) - corner) >> 1)).clamp(0, 255) as u8;
                    }
                }
            }
        }
        _ => {
            for slot in out.iter_mut().take(n * n) {
                *slot = 128;
            }
        }
    }
}

/// Derive the 3-entry HEVC luma MPM list (H.265 Section 8.4.2).
fn hevc_mpm_list(cand_a: u8, cand_b: u8) -> [u8; 3] {
    if cand_a == cand_b {
        if cand_a < 2 {
            [0, 1, 26]
        } else {
            [
                cand_a,
                2 + ((cand_a + 29) % 32),
                2 + ((cand_a - 2 + 1) % 32),
            ]
        }
    } else {
        let third = if cand_a != 0 && cand_b != 0 {
            0
        } else if cand_a + cand_b < 2 {
            26
        } else {
            1
        };
        [cand_a, cand_b, third]
    }
}

/// Derive chroma intra prediction mode from `intra_chroma_pred_mode` (0..=4) and `luma_mode` (Table 8-2).
fn hevc_chroma_mode(chroma_idx: u8, luma_mode: u8) -> u8 {
    match chroma_idx {
        4 => luma_mode,
        0 => if luma_mode == 0 { 34 } else { 0 },
        1 => if luma_mode == 26 { 34 } else { 26 },
        2 => if luma_mode == 10 { 34 } else { 10 },
        3 => if luma_mode == 1 { 34 } else { 1 },
        _ => luma_mode,
    }
}

// --- HEVC Integer DCT-II Transform & Quantisation (ISO/IEC 23008-2 Sections 8.6.3 - 8.6.4) ---

const HEVC_T4: [[i32; 4]; 4] = [
    [64,  64,  64,  64],
    [83,  36, -36, -83],
    [64, -64, -64,  64],
    [36, -83,  83, -36],
];

const HEVC_T8: [[i32; 8]; 8] = [
    [64,  64,  64,  64,  64,  64,  64,  64],
    [89,  75,  50,  18, -18, -50, -75, -89],
    [83,  36, -36, -83, -83, -36,  36,  83],
    [75, -18, -89, -50,  50,  89,  18, -75],
    [64, -64, -64,  64,  64, -64, -64,  64],
    [50, -89,  18,  75, -75, -18,  89, -50],
    [36, -83,  83, -36, -36,  83, -83,  36],
    [18, -50,  75, -89,  89, -75,  50, -18],
];

const HEVC_LEVEL_SCALE: [i32; 6] = [40, 45, 51, 57, 64, 72];
const HEVC_QUANT_SCALE: [i32; 6] = [26214, 23302, 20560, 18396, 16384, 14564];
const HEVC_QP_C_TABLE: [i32; 14] = [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37];

fn hevc_chroma_qp(qp_y: i32) -> i32 {
    let qpi = qp_y.clamp(0, 57);
    if qpi < 30 {
        qpi
    } else if qpi <= 43 {
        HEVC_QP_C_TABLE[(qpi - 30) as usize]
    } else {
        qpi - 6
    }
}

/// Forward HEVC 4x4 or 8x8 DCT-II + uniform quantisation into `coeffs[y * n + x]`.
fn hevc_forward_transform_quant(
    src: &[u8],
    pred: &[u8],
    n: usize,
    qp: i32,
    coeffs: &mut [i32],
) -> bool {
    let log2_n = if n == 8 { 3u32 } else { 2u32 };
    let shift1 = log2_n - 1;
    let add1 = 1i32 << (shift1 - 1);
    let shift2 = log2_n + 6;
    let add2 = 1i32 << (shift2 - 1);

    let mut mid = [0i32; 64];
    for row in 0..n {
        for k in 0..n {
            let mut sum = 0i32;
            for j in 0..n {
                let res = i32::from(src[row * n + j]) - i32::from(pred[row * n + j]);
                let t = if n == 8 { HEVC_T8[k][j] } else { HEVC_T4[k][j] };
                sum += t * res;
            }
            mid[row * n + k] = (sum + add1) >> shift1;
        }
    }

    let q_rem = (qp % 6) as usize;
    let q_div = (qp / 6) as u32;
    let q_scale = i64::from(HEVC_QUANT_SCALE[q_rem]);
    let q_bits = 21 + q_div - log2_n;
    // Intra deadzone offset (~1/3 of a step, matching standard intra quantisation).
    let q_offset = (1i64 << q_bits) / 3;

    let mut any_nonzero = false;
    for u in 0..n {
        for v in 0..n {
            let mut sum = 0i32;
            for i in 0..n {
                let t = if n == 8 { HEVC_T8[u][i] } else { HEVC_T4[u][i] };
                sum += t * mid[i * n + v];
            }
            let f = (sum + add2) >> shift2;
            let abs_f = i64::from(f.abs());
            let level = ((abs_f * q_scale + q_offset) >> q_bits) as i32;
            let signed = if f < 0 { -level } else { level }.clamp(-32767, 32767);
            coeffs[u * n + v] = signed;
            if signed != 0 {
                any_nonzero = true;
            }
        }
    }
    any_nonzero
}

/// Exact HEVC dequantisation + vertical-then-horizontal inverse DCT-II + clip (H.265 8.6.3 - 8.6.4).
fn hevc_dequant_inverse_transform(
    coeffs: &[i32],
    pred: &[u8],
    n: usize,
    qp: i32,
    recon: &mut [u8],
) {
    let log2_n = if n == 8 { 3u32 } else { 2u32 };
    let bd_shift = 8 + log2_n - 5;
    let add = 1i64 << (bd_shift - 1);
    let scale = i64::from(HEVC_LEVEL_SCALE[(qp % 6) as usize]) << (qp / 6);

    let mut d = [0i32; 64];
    for idx in 0..(n * n) {
        let val = ((i64::from(coeffs[idx]) * 16 * scale + add) >> bd_shift)
            .clamp(-32768, 32767) as i32;
        d[idx] = val;
    }

    // First pass: vertical (columns), shift 7, clip to i16.
    let mut e = [0i32; 64];
    for j in 0..n {
        for i in 0..n {
            let mut sum = 0i32;
            for k in 0..n {
                let t = if n == 8 { HEVC_T8[k][i] } else { HEVC_T4[k][i] };
                sum += t * d[k * n + j];
            }
            e[i * n + j] = ((sum + 64) >> 7).clamp(-32768, 32767);
        }
    }

    // Second pass: horizontal (rows), shift 12, add prediction, clip 0..=255.
    for i in 0..n {
        for j in 0..n {
            let mut sum = 0i32;
            for k in 0..n {
                let t = if n == 8 { HEVC_T8[k][j] } else { HEVC_T4[k][j] };
                sum += t * e[i * n + k];
            }
            let res = (sum + 2048) >> 12;
            recon[i * n + j] = (i32::from(pred[i * n + j]) + res).clamp(0, 255) as u8;
        }
    }
}

// --- HEVC Residual Coding (ISO/IEC 23008-2 Section 7.3.8.11) ---

const HEVC_SCAN_DIAG: usize = 0;
const HEVC_SCAN_HORIZ: usize = 1;
const HEVC_SCAN_VERT: usize = 2;

const HEVC_DIAG_2X2_X: [usize; 4] = [0, 0, 1, 1];
const HEVC_DIAG_2X2_Y: [usize; 4] = [0, 1, 0, 1];
const HEVC_HORIZ_2X2_X: [usize; 4] = [0, 1, 0, 1];
const HEVC_HORIZ_2X2_Y: [usize; 4] = [0, 0, 1, 1];
const HEVC_VERT_2X2_X: [usize; 4] = [0, 0, 1, 1];
const HEVC_VERT_2X2_Y: [usize; 4] = [0, 1, 0, 1];

const HEVC_DIAG_4X4_X: [usize; 16] = [0, 0, 1, 0, 1, 2, 0, 1, 2, 3, 1, 2, 3, 2, 3, 3];
const HEVC_DIAG_4X4_Y: [usize; 16] = [0, 1, 0, 2, 1, 0, 3, 2, 1, 0, 3, 2, 1, 3, 2, 3];
const HEVC_HORIZ_4X4_X: [usize; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
const HEVC_HORIZ_4X4_Y: [usize; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
const HEVC_VERT_4X4_X: [usize; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
const HEVC_VERT_4X4_Y: [usize; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];

const HEVC_SIG_CTX_MAP: [[[usize; 16]; 5]; 3] = [
    // SCAN_DIAG
    [
        [0, 2, 1, 6, 3, 4, 7, 6, 4, 5, 7, 8, 5, 8, 8, 8], // 4x4
        [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // prev_sig == 0
        [2, 1, 2, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 0, 0, 0], // prev_sig == 1
        [2, 2, 1, 2, 1, 0, 2, 1, 0, 0, 1, 0, 0, 0, 0, 0], // prev_sig == 2
        [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], // prev_sig == 3
    ],
    // SCAN_HORIZ
    [
        [0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 8],
        [1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        [2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        [2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0],
        [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
    ],
    // SCAN_VERT
    [
        [0, 2, 6, 7, 1, 3, 6, 7, 4, 4, 8, 8, 5, 5, 8, 8],
        [1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        [2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0],
        [2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
    ],
];

fn hevc_scan_idx(pred_mode: u8) -> usize {
    if (6..=14).contains(&pred_mode) {
        HEVC_SCAN_VERT
    } else if (22..=30).contains(&pred_mode) {
        HEVC_SCAN_HORIZ
    } else {
        HEVC_SCAN_DIAG
    }
}

fn hevc_scan_tables(
    log2_n: usize,
    scan_idx: usize,
) -> (&'static [usize], &'static [usize], &'static [usize], &'static [usize]) {
    let (cg_x, cg_y): (&[usize], &[usize]) = if log2_n == 2 {
        (&[0][..], &[0][..])
    } else {
        match scan_idx {
            HEVC_SCAN_HORIZ => (&HEVC_HORIZ_2X2_X[..], &HEVC_HORIZ_2X2_Y[..]),
            HEVC_SCAN_VERT => (&HEVC_VERT_2X2_X[..], &HEVC_VERT_2X2_Y[..]),
            _ => (&HEVC_DIAG_2X2_X[..], &HEVC_DIAG_2X2_Y[..]),
        }
    };
    let (off_x, off_y): (&[usize], &[usize]) = match scan_idx {
        HEVC_SCAN_HORIZ => (&HEVC_HORIZ_4X4_X[..], &HEVC_HORIZ_4X4_Y[..]),
        HEVC_SCAN_VERT => (&HEVC_VERT_4X4_X[..], &HEVC_VERT_4X4_Y[..]),
        _ => (&HEVC_DIAG_4X4_X[..], &HEVC_DIAG_4X4_Y[..]),
    };
    (cg_x, cg_y, off_x, off_y)
}

fn hevc_last_prefix_and_suffix(pos: usize) -> (usize, Option<(u32, usize)>) {
    match pos {
        0..=3 => (pos, None),
        4..=5 => (4, Some(((pos - 4) as u32, 1))),
        6..=7 => (5, Some(((pos - 6) as u32, 1))),
        _ => (5, Some((1, 1))),
    }
}

fn hevc_encode_last_prefix(
    enc: &mut HevcCabacEnc,
    ctxs: &mut [HevcCtx; 18],
    c_idx: usize,
    log2_n: usize,
    prefix: usize,
) {
    let (ctx_offset, ctx_shift) = if c_idx == 0 {
        (3 * (log2_n - 2) + ((log2_n - 1) >> 2), (log2_n + 1) >> 2)
    } else {
        (15, log2_n - 2)
    };
    let c_max = (log2_n << 1) - 1;
    for bin_idx in 0..prefix {
        enc.encode_bin(&mut ctxs[ctx_offset + (bin_idx >> ctx_shift)], 1);
    }
    if prefix < c_max {
        enc.encode_bin(&mut ctxs[ctx_offset + (prefix >> ctx_shift)], 0);
    }
}

fn hevc_decode_last_prefix(
    dec: &mut HevcCabacDec,
    ctxs: &mut [HevcCtx; 18],
    c_idx: usize,
    log2_n: usize,
) -> usize {
    let (ctx_offset, ctx_shift) = if c_idx == 0 {
        (3 * (log2_n - 2) + ((log2_n - 1) >> 2), (log2_n + 1) >> 2)
    } else {
        (15, log2_n - 2)
    };
    let c_max = (log2_n << 1) - 1;
    let mut prefix = 0usize;
    while prefix < c_max {
        if dec.decode_bin(&mut ctxs[ctx_offset + (prefix >> ctx_shift)]) == 0 {
            break;
        }
        prefix += 1;
    }
    prefix
}

fn hevc_encode_abs_remaining(enc: &mut HevcCabacEnc, rem: u32, rice_param: u32) {
    let tr_max = 4u32 << rice_param;
    if rem < tr_max {
        let prefix = rem >> rice_param;
        for _ in 0..prefix {
            enc.encode_bypass(1);
        }
        enc.encode_bypass(0);
        if rice_param > 0 {
            enc.encode_bypass_bins(rem & ((1u32 << rice_param) - 1), rice_param as usize);
        }
    } else {
        let mut prefix = 4u32;
        let mut suffix_bits = rice_param + 1;
        let mut base = tr_max;
        while rem >= base + (1u32 << suffix_bits) {
            base += 1u32 << suffix_bits;
            prefix += 1;
            suffix_bits += 1;
        }
        for _ in 0..prefix {
            enc.encode_bypass(1);
        }
        enc.encode_bypass(0);
        enc.encode_bypass_bins(rem - base, suffix_bits as usize);
    }
}

fn hevc_decode_abs_remaining(dec: &mut HevcCabacDec, rice_param: u32) -> Result<u32, String> {
    let mut prefix = 0u32;
    while dec.decode_bypass() == 1 {
        prefix += 1;
        if prefix > 30 {
            return Err("HEVC residual level prefix overflow".to_string());
        }
    }
    if prefix < 4 {
        let suffix = if rice_param > 0 {
            dec.decode_bypass_bins(rice_param as usize)
        } else {
            0
        };
        Ok((prefix << rice_param) | suffix)
    } else {
        let suffix_bits = (prefix - 3 + rice_param) as usize;
        let suffix = dec.decode_bypass_bins(suffix_bits);
        let base = ((1u32 << (prefix - 3)) + 2) << rice_param;
        Ok(base + suffix)
    }
}

fn hevc_sig_ctx_base(
    c_idx: usize,
    log2_n: usize,
    scan_idx: usize,
    x_cg: usize,
    y_cg: usize,
) -> usize {
    let mut base = if c_idx != 0 { 27 } else { 0 };
    if log2_n > 2 {
        if c_idx == 0 {
            if x_cg > 0 || y_cg > 0 {
                base += 3;
            }
            base += if scan_idx == HEVC_SCAN_DIAG { 9 } else { 15 };
        } else {
            base += 9;
        }
    }
    base
}

fn hevc_encode_residual(
    enc: &mut HevcCabacEnc,
    ctx: &mut HevcSliceContexts,
    coeffs: &[i32],
    log2_n: usize,
    c_idx: usize,
    pred_mode: u8,
) {
    let n = 1usize << log2_n;
    let scan_idx = hevc_scan_idx(pred_mode);
    let (cg_x, cg_y, off_x, off_y) = hevc_scan_tables(log2_n, scan_idx);
    let num_subblocks = cg_x.len();

    // Locate the last significant coefficient in scan order.
    let mut last_sb = 0usize;
    let mut last_pos_in_sb = 0usize;
    let mut last_x = 0usize;
    let mut last_y = 0usize;
    for i in (0..num_subblocks).rev() {
        let xc = cg_x[i];
        let yc = cg_y[i];
        let mut found = false;
        for pos in (0..16).rev() {
            let x = (xc << 2) + off_x[pos];
            let y = (yc << 2) + off_y[pos];
            if coeffs[y * n + x] != 0 {
                last_sb = i;
                last_pos_in_sb = pos;
                last_x = x;
                last_y = y;
                found = true;
                break;
            }
        }
        if found {
            break;
        }
    }

    let (enc_x, enc_y) = if scan_idx == HEVC_SCAN_VERT {
        (last_y, last_x)
    } else {
        (last_x, last_y)
    };
    let (px, sx) = hevc_last_prefix_and_suffix(enc_x);
    let (py, sy) = hevc_last_prefix_and_suffix(enc_y);
    hevc_encode_last_prefix(enc, &mut ctx.last_x_prefix, c_idx, log2_n, px);
    hevc_encode_last_prefix(enc, &mut ctx.last_y_prefix, c_idx, log2_n, py);
    if let Some((val, bits)) = sx {
        enc.encode_bypass_bins(val, bits);
    }
    if let Some((val, bits)) = sy {
        enc.encode_bypass_bins(val, bits);
    }

    let mut sb_flag = [[0u8; 2]; 2];
    let cg_max = (n >> 2) - 1;
    let mut last_gt1_ctx = 1usize;

    for i in (0..=last_sb).rev() {
        let xc = cg_x[i];
        let yc = cg_y[i];
        let has_nz = (0..16).any(|pos| {
            let x = (xc << 2) + off_x[pos];
            let y = (yc << 2) + off_y[pos];
            coeffs[y * n + x] != 0
        });
        let mut implicit_nz = false;
        if i < last_sb && i > 0 {
            let mut csbf_ctx = 0usize;
            if xc < cg_max {
                csbf_ctx += usize::from(sb_flag[xc + 1][yc]);
            }
            if yc < cg_max {
                csbf_ctx += usize::from(sb_flag[xc][yc + 1]);
            }
            csbf_ctx = csbf_ctx.min(1) + if c_idx > 0 { 2 } else { 0 };
            enc.encode_bin(&mut ctx.coded_sb[csbf_ctx], u8::from(has_nz));
            sb_flag[xc][yc] = u8::from(has_nz);
            implicit_nz = true;
        } else {
            sb_flag[xc][yc] = u8::from(i == last_sb || i == 0);
        }

        if sb_flag[xc][yc] == 0 {
            continue;
        }

        let mut prev_sig = 0usize;
        if xc < cg_max {
            prev_sig += usize::from(sb_flag[xc + 1][yc]);
        }
        if yc < cg_max {
            prev_sig += usize::from(sb_flag[xc][yc + 1]) << 1;
        }
        let scf_base = hevc_sig_ctx_base(c_idx, log2_n, scan_idx, xc, yc);
        let map_row = if log2_n == 2 { 0 } else { prev_sig + 1 };
        let ctx_map = &HEVC_SIG_CTX_MAP[scan_idx][map_row];

        let mut sig_positions = [0usize; 16];
        let mut sig_count = 0usize;
        let n_end: isize = if i == last_sb {
            sig_positions[0] = last_pos_in_sb;
            sig_count = 1;
            last_pos_in_sb as isize - 1
        } else {
            15
        };

        let nb0 = sig_count;
        if n_end >= 0 {
            for pos in (1..=(n_end as usize)).rev() {
                let x = (xc << 2) + off_x[pos];
                let y = (yc << 2) + off_y[pos];
                let nz = coeffs[y * n + x] != 0;
                enc.encode_bin(&mut ctx.sig_coeff[scf_base + ctx_map[pos]], u8::from(nz));
                if nz {
                    sig_positions[sig_count] = pos;
                    sig_count += 1;
                }
            }
            if sig_count != nb0 {
                implicit_nz = false;
            }
            let x0 = (xc << 2) + off_x[0];
            let y0 = (yc << 2) + off_y[0];
            let nz0 = coeffs[y0 * n + x0] != 0;
            if !implicit_nz {
                let c0 = if i == 0 {
                    if c_idx == 0 { 0 } else { 27 }
                } else {
                    scf_base + 2
                };
                enc.encode_bin(&mut ctx.sig_coeff[c0], u8::from(nz0));
                if nz0 {
                    sig_positions[sig_count] = 0;
                    sig_count += 1;
                }
            } else {
                sig_positions[sig_count] = 0;
                sig_count += 1;
            }
        }

        if sig_count == 0 {
            continue;
        }

        let mut ctx_set = if i > 0 && c_idx == 0 { 2usize } else { 0usize };
        if i != last_sb && last_gt1_ctx == 0 {
            ctx_set += 1;
        }
        let mut gt1_ctx = 1usize;
        let mut gt1_flags = [0u8; 8];
        let mut first_gt1: Option<usize> = None;
        let gt1_limit = sig_count.min(8);
        let gt1_base = if c_idx > 0 { 16 } else { 0 };

        for m in 0..gt1_limit {
            let pos = sig_positions[m];
            let x = (xc << 2) + off_x[pos];
            let y = (yc << 2) + off_y[pos];
            let abs_lvl = coeffs[y * n + x].unsigned_abs();
            let flag = u8::from(abs_lvl > 1);
            enc.encode_bin(&mut ctx.gt1[gt1_base + (ctx_set << 2) + gt1_ctx], flag);
            gt1_flags[m] = flag;
            if flag != 0 {
                if first_gt1.is_none() {
                    first_gt1 = Some(m);
                }
                gt1_ctx = 0;
            } else if gt1_ctx > 0 && gt1_ctx < 3 {
                gt1_ctx += 1;
            }
        }
        last_gt1_ctx = gt1_ctx;

        if let Some(first_m) = first_gt1 {
            let pos = sig_positions[first_m];
            let x = (xc << 2) + off_x[pos];
            let y = (yc << 2) + off_y[pos];
            let abs_lvl = coeffs[y * n + x].unsigned_abs();
            let gt2 = u8::from(abs_lvl > 2);
            let gt2_ctx = ctx_set + if c_idx > 0 { 4 } else { 0 };
            enc.encode_bin(&mut ctx.gt2[gt2_ctx], gt2);
            gt1_flags[first_m] += gt2;
        }

        for m in 0..sig_count {
            let pos = sig_positions[m];
            let x = (xc << 2) + off_x[pos];
            let y = (yc << 2) + off_y[pos];
            enc.encode_bypass(u8::from(coeffs[y * n + x] < 0));
        }

        let mut rice_param = 0u32;
        for m in 0..sig_count {
            let pos = sig_positions[m];
            let x = (xc << 2) + off_x[pos];
            let y = (yc << 2) + off_y[pos];
            let abs_lvl = coeffs[y * n + x].unsigned_abs();
            let base_lvl = if m < 8 {
                let threshold = if Some(m) == first_gt1 { 3 } else { 2 };
                let cur = 1 + u32::from(gt1_flags[m]);
                if cur == threshold { Some(cur) } else { None }
            } else {
                Some(1)
            };
            if let Some(base) = base_lvl {
                hevc_encode_abs_remaining(enc, abs_lvl - base, rice_param);
                if abs_lvl > (3u32 << rice_param) {
                    rice_param = (rice_param + 1).min(4);
                }
            }
        }
    }
}

fn hevc_decode_residual(
    dec: &mut HevcCabacDec,
    ctx: &mut HevcSliceContexts,
    coeffs: &mut [i32],
    log2_n: usize,
    c_idx: usize,
    pred_mode: u8,
) -> Result<(), String> {
    let n = 1usize << log2_n;
    for slot in coeffs.iter_mut().take(n * n) {
        *slot = 0;
    }
    let scan_idx = hevc_scan_idx(pred_mode);
    let (cg_x, cg_y, off_x, off_y) = hevc_scan_tables(log2_n, scan_idx);

    let px = hevc_decode_last_prefix(dec, &mut ctx.last_x_prefix, c_idx, log2_n);
    let py = hevc_decode_last_prefix(dec, &mut ctx.last_y_prefix, c_idx, log2_n);
    let mut last_x = if px > 3 {
        let bits = (px >> 1) - 1;
        let suffix = dec.decode_bypass_bins(bits) as usize;
        ((1usize << bits) * (2 + (px & 1))) + suffix
    } else {
        px
    };
    let mut last_y = if py > 3 {
        let bits = (py >> 1) - 1;
        let suffix = dec.decode_bypass_bins(bits) as usize;
        ((1usize << bits) * (2 + (py & 1))) + suffix
    } else {
        py
    };
    if scan_idx == HEVC_SCAN_VERT {
        std::mem::swap(&mut last_x, &mut last_y);
    }
    if last_x >= n || last_y >= n {
        return Err("HEVC last significant coefficient coordinate out of bounds".to_string());
    }

    let mut last_sb = 0usize;
    let mut last_pos_in_sb = 0usize;
    for i in 0..cg_x.len() {
        if cg_x[i] == (last_x >> 2) && cg_y[i] == (last_y >> 2) {
            last_sb = i;
            for pos in 0..16 {
                if off_x[pos] == (last_x & 3) && off_y[pos] == (last_y & 3) {
                    last_pos_in_sb = pos;
                    break;
                }
            }
            break;
        }
    }

    let mut sb_flag = [[0u8; 2]; 2];
    let cg_max = (n >> 2) - 1;
    let mut last_gt1_ctx = 1usize;

    for i in (0..=last_sb).rev() {
        let xc = cg_x[i];
        let yc = cg_y[i];
        let mut implicit_nz = false;
        if i < last_sb && i > 0 {
            let mut csbf_ctx = 0usize;
            if xc < cg_max {
                csbf_ctx += usize::from(sb_flag[xc + 1][yc]);
            }
            if yc < cg_max {
                csbf_ctx += usize::from(sb_flag[xc][yc + 1]);
            }
            csbf_ctx = csbf_ctx.min(1) + if c_idx > 0 { 2 } else { 0 };
            sb_flag[xc][yc] = dec.decode_bin(&mut ctx.coded_sb[csbf_ctx]);
            implicit_nz = true;
        } else {
            sb_flag[xc][yc] = u8::from(i == last_sb || i == 0);
        }

        if sb_flag[xc][yc] == 0 {
            continue;
        }

        let mut prev_sig = 0usize;
        if xc < cg_max {
            prev_sig += usize::from(sb_flag[xc + 1][yc]);
        }
        if yc < cg_max {
            prev_sig += usize::from(sb_flag[xc][yc + 1]) << 1;
        }
        let scf_base = hevc_sig_ctx_base(c_idx, log2_n, scan_idx, xc, yc);
        let map_row = if log2_n == 2 { 0 } else { prev_sig + 1 };
        let ctx_map = &HEVC_SIG_CTX_MAP[scan_idx][map_row];

        let mut sig_positions = [0usize; 16];
        let mut sig_count = 0usize;
        let n_end: isize = if i == last_sb {
            sig_positions[0] = last_pos_in_sb;
            sig_count = 1;
            last_pos_in_sb as isize - 1
        } else {
            15
        };

        let nb0 = sig_count;
        if n_end >= 0 {
            for pos in (1..=(n_end as usize)).rev() {
                if dec.decode_bin(&mut ctx.sig_coeff[scf_base + ctx_map[pos]]) != 0 {
                    sig_positions[sig_count] = pos;
                    sig_count += 1;
                }
            }
            if sig_count != nb0 {
                implicit_nz = false;
            }
            if !implicit_nz {
                let c0 = if i == 0 {
                    if c_idx == 0 { 0 } else { 27 }
                } else {
                    scf_base + 2
                };
                if dec.decode_bin(&mut ctx.sig_coeff[c0]) != 0 {
                    sig_positions[sig_count] = 0;
                    sig_count += 1;
                }
            } else {
                sig_positions[sig_count] = 0;
                sig_count += 1;
            }
        }

        if sig_count == 0 {
            continue;
        }

        let mut ctx_set = if i > 0 && c_idx == 0 { 2usize } else { 0usize };
        if i != last_sb && last_gt1_ctx == 0 {
            ctx_set += 1;
        }
        let mut gt1_ctx = 1usize;
        let mut gt1_flags = [0u8; 8];
        let mut first_gt1: Option<usize> = None;
        let gt1_limit = sig_count.min(8);
        let gt1_base = if c_idx > 0 { 16 } else { 0 };

        for m in 0..gt1_limit {
            let flag = dec.decode_bin(&mut ctx.gt1[gt1_base + (ctx_set << 2) + gt1_ctx]);
            gt1_flags[m] = flag;
            if flag != 0 {
                if first_gt1.is_none() {
                    first_gt1 = Some(m);
                }
                gt1_ctx = 0;
            } else if gt1_ctx > 0 && gt1_ctx < 3 {
                gt1_ctx += 1;
            }
        }
        last_gt1_ctx = gt1_ctx;

        if let Some(first_m) = first_gt1 {
            let gt2_ctx = ctx_set + if c_idx > 0 { 4 } else { 0 };
            gt1_flags[first_m] += dec.decode_bin(&mut ctx.gt2[gt2_ctx]);
        }

        let mut signs = [0u8; 16];
        for m in 0..sig_count {
            signs[m] = dec.decode_bypass();
        }

        let mut rice_param = 0u32;
        for m in 0..sig_count {
            let pos = sig_positions[m];
            let x = (xc << 2) + off_x[pos];
            let y = (yc << 2) + off_y[pos];
            let abs_lvl = if m < 8 {
                let mut lvl = 1 + u32::from(gt1_flags[m]);
                let threshold = if Some(m) == first_gt1 { 3 } else { 2 };
                if lvl == threshold {
                    lvl += hevc_decode_abs_remaining(dec, rice_param)?;
                    if lvl > (3u32 << rice_param) {
                        rice_param = (rice_param + 1).min(4);
                    }
                }
                lvl
            } else {
                let lvl = 1 + hevc_decode_abs_remaining(dec, rice_param)?;
                if lvl > (3u32 << rice_param) {
                    rice_param = (rice_param + 1).min(4);
                }
                lvl
            };
            let val = if signs[m] != 0 {
                -(abs_lvl as i32)
            } else {
                abs_lvl as i32
            };
            coeffs[y * n + x] = val;
        }
    }
    Ok(())
}

/// Pad a planar 4:2:0 plane from `(w, h)` to `(pw, ph)` by edge replication.
fn pad_plane(src: &[u8], w: usize, h: usize, pw: usize, ph: usize) -> Vec<u8> {
    if w == pw && h == ph {
        return src.to_vec();
    }
    let mut dst = vec![0u8; pw * ph];
    for y in 0..ph {
        let sy = y.min(h - 1);
        let srow = &src[sy * w..(sy + 1) * w];
        let drow = &mut dst[y * pw..(y + 1) * pw];
        drow[..w].copy_from_slice(srow);
        let edge = srow[w - 1];
        for slot in &mut drow[w..pw] {
            *slot = edge;
        }
    }
    dst
}

/// Crop a planar 4:2:0 plane from `(pw, ph)` to `(left, top, w, h)`.
fn crop_plane(src: &[u8], pw: usize, left: usize, top: usize, w: usize, h: usize) -> Vec<u8> {
    if left == 0 && top == 0 && w == pw && src.len() == w * h {
        return src.to_vec();
    }
    let mut dst = vec![0u8; w * h];
    for y in 0..h {
        let start = (top + y) * pw + left;
        dst[y * w..(y + 1) * w].copy_from_slice(&src[start..start + w]);
    }
    dst
}

/// Gather an `n x n` square block from a strided plane.
fn gather_square(plane: &[u8], stride: usize, x0: usize, y0: usize, n: usize, out: &mut [u8]) {
    for row in 0..n {
        let start = (y0 + row) * stride + x0;
        out[row * n..row * n + n].copy_from_slice(&plane[start..start + n]);
    }
}

/// Scatter an `n x n` square block into a strided plane.
fn scatter_square(plane: &mut [u8], stride: usize, x0: usize, y0: usize, n: usize, src: &[u8]) {
    for row in 0..n {
        let start = (y0 + row) * stride + x0;
        plane[start..start + n].copy_from_slice(&src[row * n..row * n + n]);
    }
}

/// Code one picture as an ISO/IEC 23008-2 Main Profile HEVC IDR intra picture.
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
    let coded_w = (picture.width + 7) & !7;
    let coded_h = (picture.height + 7) & !7;
    let level_idc = hevc_level_for_dimensions(coded_w as u32, coded_h as u32, knobs.level_idc);

    let video_parameter_set =
        emit_video_parameter_set(knobs.vps_id, knobs.profile_idc, level_idc, knobs.compatibility_flags);
    let sequence_parameter_set = emit_sequence_parameter_set(
        knobs.vps_id,
        knobs.sps_id,
        width,
        height,
        8,
        knobs.profile_idc,
        level_idc,
        knobs.compatibility_flags,
    );
    let picture_parameter_set =
        emit_picture_parameter_set(knobs.pps_id, knobs.sps_id, knobs.init_qp_minus26);
    let slice_qp = (26 + knobs.init_qp_minus26 + knobs.slice_qp_delta).clamp(0, 51);
    let chroma_qp = hevc_chroma_qp(slice_qp);

    let mut header = HeaderWriter::new();
    header.u(1, 1); // first_slice_segment_in_pic_flag
    header.u(1, 0); // no_output_of_prior_pics_flag (required for IDR_W_RADL)
    header.ue(knobs.pps_id);
    header.ue(2); // slice_type = I
    header.se(knobs.slice_qp_delta);
    header.stop(); // byte_alignment()
    let header_bytes = header.finish();

    let pad_y = pad_plane(&picture.y, picture.width, picture.height, coded_w, coded_h);
    let pad_u = pad_plane(&picture.u, picture.width / 2, picture.height / 2, coded_w / 2, coded_h / 2);
    let pad_v = pad_plane(&picture.v, picture.width / 2, picture.height / 2, coded_w / 2, coded_h / 2);

    let cw = coded_w / 2;
    let ch = coded_h / 2;
    let cu_cols = coded_w / 8;
    let cu_rows = coded_h / 8;
    let ctu_cols = (coded_w + 15) / 16;
    let ctu_rows = (coded_h + 15) / 16;
    let total_ctus = ctu_cols * ctu_rows;

    let mut recon_y = vec![128u8; coded_w * coded_h];
    let mut recon_u = vec![128u8; cw * ch];
    let mut recon_v = vec![128u8; cw * ch];
    let mut luma_modes = vec![1u8; cu_cols * cu_rows];

    let mut enc = HevcCabacEnc::new();
    let mut ctx = HevcSliceContexts::new(slice_qp);

    let mut src_y = [0u8; 64];
    let mut pred_y = [0u8; 64];
    let mut best_pred_y = [0u8; 64];
    let mut recon_blk_y = [0u8; 64];
    let mut coeffs_y = [0i32; 64];

    let mut src_u = [0u8; 16];
    let mut src_v = [0u8; 16];
    let mut pred_u = [0u8; 16];
    let mut pred_v = [0u8; 16];
    let mut best_pred_u = [0u8; 16];
    let mut best_pred_v = [0u8; 16];
    let mut recon_blk_u = [0u8; 16];
    let mut recon_blk_v = [0u8; 16];
    let mut coeffs_u = [0i32; 16];
    let mut coeffs_v = [0i32; 16];

    const SEARCH_MODES: [u8; 11] = [0, 1, 10, 26, 2, 18, 34, 6, 14, 22, 30];

    let mut ctu_idx = 0usize;
    for ctu_y in 0..ctu_rows {
        for ctu_x in 0..ctu_cols {
            let x0 = ctu_x * 16;
            let y0 = ctu_y * 16;
            if x0 + 16 <= coded_w && y0 + 16 <= coded_h {
                let split_ctx = usize::from(x0 > 0) + usize::from(y0 > 0);
                enc.encode_bin(&mut ctx.split_cu[split_ctx], 1);
            }

            for (dx, dy) in [(0usize, 0usize), (8, 0), (0, 8), (8, 8)] {
                let cx = x0 + dx;
                let cy = y0 + dy;
                if cx >= coded_w || cy >= coded_h {
                    continue;
                }
                let bx = cx / 8;
                let by = cy / 8;

                // PART_2Nx2N at MinCbSizeY (8x8)
                enc.encode_bin(&mut ctx.part_mode, 1);

                let cand_a = if bx > 0 { luma_modes[by * cu_cols + (bx - 1)] } else { 1 };
                let cand_b = if (cy & 15) == 0 {
                    1
                } else {
                    luma_modes[(by - 1) * cu_cols + bx]
                };
                let mpm = hevc_mpm_list(cand_a, cand_b);

                gather_square(&pad_y, coded_w, cx, cy, 8, &mut src_y);
                let ref_y = hevc_build_ref_samples(&recon_y, coded_w, coded_h, cx, cy, 8);

                let mut best_mode = mpm[0];
                let mut best_cost = u64::MAX;
                let mut tried = [false; 35];
                for &mode in mpm.iter().chain(SEARCH_MODES.iter()) {
                    let m_idx = usize::from(mode);
                    if tried[m_idx] {
                        continue;
                    }
                    tried[m_idx] = true;
                    hevc_predict_intra(&ref_y, 8, 0, mode, &mut pred_y);
                    let mut sse = 0u64;
                    for i in 0..64 {
                        let d = i32::from(src_y[i]) - i32::from(pred_y[i]);
                        sse += (d * d) as u64;
                    }
                    // Slight preference for MPM candidates (saves ~4 bits per CU).
                    let penalty = if mpm.contains(&mode) { 0 } else { 256 };
                    let cost = sse + penalty;
                    if cost < best_cost {
                        best_cost = cost;
                        best_mode = mode;
                        best_pred_y.copy_from_slice(&pred_y);
                    }
                }
                luma_modes[by * cu_cols + bx] = best_mode;

                if let Some(mpm_pos) = mpm.iter().position(|&m| m == best_mode) {
                    enc.encode_bin(&mut ctx.prev_intra_luma, 1);
                    match mpm_pos {
                        0 => enc.encode_bypass(0),
                        1 => {
                            enc.encode_bypass(1);
                            enc.encode_bypass(0);
                        }
                        _ => {
                            enc.encode_bypass(1);
                            enc.encode_bypass(1);
                        }
                    }
                } else {
                    enc.encode_bin(&mut ctx.prev_intra_luma, 0);
                    let mut sorted = mpm;
                    sorted.sort_unstable();
                    let mut rem = best_mode;
                    for &m in sorted.iter().rev() {
                        if rem > m {
                            rem -= 1;
                        }
                    }
                    enc.encode_bypass_bins(u32::from(rem), 5);
                }

                // Chroma prediction mode selection (DM_CHROMA + 4 fixed candidates).
                let ch_x = cx / 2;
                let ch_y = cy / 2;
                gather_square(&pad_u, cw, ch_x, ch_y, 4, &mut src_u);
                gather_square(&pad_v, cw, ch_x, ch_y, 4, &mut src_v);
                let ref_u = hevc_build_ref_samples(&recon_u, cw, ch, ch_x, ch_y, 4);
                let ref_v = hevc_build_ref_samples(&recon_v, cw, ch, ch_x, ch_y, 4);

                let mut best_chroma_idx = 4u8;
                let mut best_chroma_mode = best_mode;
                let mut best_chroma_cost = u64::MAX;
                for chroma_idx in [4u8, 0, 1, 2, 3] {
                    let cmode = hevc_chroma_mode(chroma_idx, best_mode);
                    hevc_predict_intra(&ref_u, 4, 1, cmode, &mut pred_u);
                    hevc_predict_intra(&ref_v, 4, 2, cmode, &mut pred_v);
                    let mut sse = 0u64;
                    for i in 0..16 {
                        let du = i32::from(src_u[i]) - i32::from(pred_u[i]);
                        let dv = i32::from(src_v[i]) - i32::from(pred_v[i]);
                        sse += (du * du + dv * dv) as u64;
                    }
                    let cost = sse + if chroma_idx == 4 { 0 } else { 64 };
                    if cost < best_chroma_cost {
                        best_chroma_cost = cost;
                        best_chroma_idx = chroma_idx;
                        best_chroma_mode = cmode;
                        best_pred_u.copy_from_slice(&pred_u);
                        best_pred_v.copy_from_slice(&pred_v);
                    }
                }
                if best_chroma_idx == 4 {
                    enc.encode_bin(&mut ctx.intra_chroma, 0);
                } else {
                    enc.encode_bin(&mut ctx.intra_chroma, 1);
                    enc.encode_bypass_bins(u32::from(best_chroma_idx), 2);
                }

                // Forward transform + quantisation.
                let cbf_y = hevc_forward_transform_quant(&src_y, &best_pred_y, 8, slice_qp, &mut coeffs_y);
                let cbf_u = hevc_forward_transform_quant(&src_u, &best_pred_u, 4, chroma_qp, &mut coeffs_u);
                let cbf_v = hevc_forward_transform_quant(&src_v, &best_pred_v, 4, chroma_qp, &mut coeffs_v);

                // transform_tree / transform_unit CBF order: cbf_cb, cbf_cr, cbf_luma (H.265 7.3.8.8)
                enc.encode_bin(&mut ctx.cbf_chroma[0], u8::from(cbf_u));
                enc.encode_bin(&mut ctx.cbf_chroma[0], u8::from(cbf_v));
                enc.encode_bin(&mut ctx.cbf_luma[1], u8::from(cbf_y));

                if cbf_y {
                    hevc_encode_residual(&mut enc, &mut ctx, &coeffs_y, 3, 0, best_mode);
                    hevc_dequant_inverse_transform(&coeffs_y, &best_pred_y, 8, slice_qp, &mut recon_blk_y);
                    scatter_square(&mut recon_y, coded_w, cx, cy, 8, &recon_blk_y);
                } else {
                    scatter_square(&mut recon_y, coded_w, cx, cy, 8, &best_pred_y);
                }

                if cbf_u {
                    hevc_encode_residual(&mut enc, &mut ctx, &coeffs_u, 2, 1, best_chroma_mode);
                    hevc_dequant_inverse_transform(&coeffs_u, &best_pred_u, 4, chroma_qp, &mut recon_blk_u);
                    scatter_square(&mut recon_u, cw, ch_x, ch_y, 4, &recon_blk_u);
                } else {
                    scatter_square(&mut recon_u, cw, ch_x, ch_y, 4, &best_pred_u);
                }

                if cbf_v {
                    hevc_encode_residual(&mut enc, &mut ctx, &coeffs_v, 2, 2, best_chroma_mode);
                    hevc_dequant_inverse_transform(&coeffs_v, &best_pred_v, 4, chroma_qp, &mut recon_blk_v);
                    scatter_square(&mut recon_v, cw, ch_x, ch_y, 4, &recon_blk_v);
                } else {
                    scatter_square(&mut recon_v, cw, ch_x, ch_y, 4, &best_pred_v);
                }
            }

            ctu_idx += 1;
            enc.encode_terminate(u8::from(ctu_idx == total_ctus));
        }
    }

    let cabac = enc.finish();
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

/// Reconstruct a picture from its ISO/IEC 23008-2 HEVC parameter sets and intra IDR slice.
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
    if sequence.chroma_format_idc != 1 || sequence.bit_depth_luma != 8 || sequence.bit_depth_chroma != 8 {
        return Err("only 8-bit 4:2:0 HEVC intra pictures are supported".to_string());
    }
    let coded_w = sequence.width as usize;
    let coded_h = sequence.height as usize;
    if coded_w == 0 || coded_h == 0 || coded_w % 8 != 0 || coded_h % 8 != 0 {
        return Err("HEVC coded picture dimensions must be positive multiples of 8".to_string());
    }

    let header = parse_nal_header(slice)?;
    if header.unit_type != IDR_W_RADL && header.unit_type != 20 {
        return Err("the unit is not an instantaneous decoder refresh slice".to_string());
    }
    let rbsp = remove_emulation_prevention(&slice[2..]);
    let mut bits = Bits::new(&rbsp);
    if bits.u(1)? != 1 {
        return Err("the slice is not the first segment of its picture".to_string());
    }
    let _no_output_of_prior_pics = bits.u(1)?;
    if bits.ue()? != picture.id {
        return Err("the slice does not point at its picture parameter set".to_string());
    }
    if bits.ue()? != 2 {
        return Err("the slice is not an intra slice".to_string());
    }
    let slice_qp_delta = bits.se()?;
    // Consume byte_alignment(): 1 stop bit + zero padding to next byte.
    if bits.u(1)? != 1 {
        return Err("the slice header is missing its alignment bit".to_string());
    }
    while bits.position % 8 != 0 {
        if bits.u(1)? != 0 {
            return Err("the slice header has non-zero alignment padding".to_string());
        }
    }
    let header_len = bits.position / 8;
    let cabac = rbsp
        .get(header_len..)
        .ok_or_else(|| "the slice carries no coded data".to_string())?;

    let slice_qp = (26 + picture.init_qp_minus26 + slice_qp_delta).clamp(0, 51);
    let chroma_qp = hevc_chroma_qp(slice_qp);

    let cw = coded_w / 2;
    let ch = coded_h / 2;
    let cu_cols = coded_w / 8;
    let cu_rows = coded_h / 8;
    let ctu_cols = (coded_w + 15) / 16;
    let ctu_rows = (coded_h + 15) / 16;
    let total_ctus = ctu_cols * ctu_rows;

    let mut recon_y = vec![128u8; coded_w * coded_h];
    let mut recon_u = vec![128u8; cw * ch];
    let mut recon_v = vec![128u8; cw * ch];
    let mut luma_modes = vec![1u8; cu_cols * cu_rows];

    let mut dec = HevcCabacDec::new(cabac)?;
    let mut ctx = HevcSliceContexts::new(slice_qp);

    let mut pred_y = [0u8; 64];
    let mut recon_blk_y = [0u8; 64];
    let mut coeffs_y = [0i32; 64];
    let mut pred_u = [0u8; 16];
    let mut pred_v = [0u8; 16];
    let mut recon_blk_u = [0u8; 16];
    let mut recon_blk_v = [0u8; 16];
    let mut coeffs_u = [0i32; 16];
    let mut coeffs_v = [0i32; 16];

    let mut ctu_idx = 0usize;
    for ctu_y in 0..ctu_rows {
        for ctu_x in 0..ctu_cols {
            let x0 = ctu_x * 16;
            let y0 = ctu_y * 16;
            if x0 + 16 <= coded_w && y0 + 16 <= coded_h {
                let split_ctx = usize::from(x0 > 0) + usize::from(y0 > 0);
                if dec.decode_bin(&mut ctx.split_cu[split_ctx]) != 1 {
                    return Err("HEVC decoder expects 8x8 intra coding units".to_string());
                }
            }

            for (dx, dy) in [(0usize, 0usize), (8, 0), (0, 8), (8, 8)] {
                let cx = x0 + dx;
                let cy = y0 + dy;
                if cx >= coded_w || cy >= coded_h {
                    continue;
                }
                let bx = cx / 8;
                let by = cy / 8;

                if dec.decode_bin(&mut ctx.part_mode) != 1 {
                    return Err("HEVC decoder expects PART_2Nx2N coding units".to_string());
                }

                let cand_a = if bx > 0 { luma_modes[by * cu_cols + (bx - 1)] } else { 1 };
                let cand_b = if (cy & 15) == 0 {
                    1
                } else {
                    luma_modes[(by - 1) * cu_cols + bx]
                };
                let mpm = hevc_mpm_list(cand_a, cand_b);

                let luma_mode = if dec.decode_bin(&mut ctx.prev_intra_luma) != 0 {
                    let idx = if dec.decode_bypass() == 0 {
                        0
                    } else if dec.decode_bypass() == 0 {
                        1
                    } else {
                        2
                    };
                    mpm[idx]
                } else {
                    let mut sorted = mpm;
                    sorted.sort_unstable();
                    let mut rem = dec.decode_bypass_bins(5) as u8;
                    for &m in &sorted {
                        if rem >= m {
                            rem += 1;
                        }
                    }
                    rem
                };
                luma_modes[by * cu_cols + bx] = luma_mode;

                let chroma_idx = if dec.decode_bin(&mut ctx.intra_chroma) == 0 {
                    4u8
                } else {
                    dec.decode_bypass_bins(2) as u8
                };
                let chroma_mode = hevc_chroma_mode(chroma_idx, luma_mode);

                let cbf_u = dec.decode_bin(&mut ctx.cbf_chroma[0]) != 0;
                let cbf_v = dec.decode_bin(&mut ctx.cbf_chroma[0]) != 0;
                let cbf_y = dec.decode_bin(&mut ctx.cbf_luma[1]) != 0;

                let ref_y = hevc_build_ref_samples(&recon_y, coded_w, coded_h, cx, cy, 8);
                hevc_predict_intra(&ref_y, 8, 0, luma_mode, &mut pred_y);
                if cbf_y {
                    hevc_decode_residual(&mut dec, &mut ctx, &mut coeffs_y, 3, 0, luma_mode)?;
                    hevc_dequant_inverse_transform(&coeffs_y, &pred_y, 8, slice_qp, &mut recon_blk_y);
                    scatter_square(&mut recon_y, coded_w, cx, cy, 8, &recon_blk_y);
                } else {
                    scatter_square(&mut recon_y, coded_w, cx, cy, 8, &pred_y);
                }

                let ch_x = cx / 2;
                let ch_y = cy / 2;
                let ref_u = hevc_build_ref_samples(&recon_u, cw, ch, ch_x, ch_y, 4);
                hevc_predict_intra(&ref_u, 4, 1, chroma_mode, &mut pred_u);
                if cbf_u {
                    hevc_decode_residual(&mut dec, &mut ctx, &mut coeffs_u, 2, 1, chroma_mode)?;
                    hevc_dequant_inverse_transform(&coeffs_u, &pred_u, 4, chroma_qp, &mut recon_blk_u);
                    scatter_square(&mut recon_u, cw, ch_x, ch_y, 4, &recon_blk_u);
                } else {
                    scatter_square(&mut recon_u, cw, ch_x, ch_y, 4, &pred_u);
                }

                let ref_v = hevc_build_ref_samples(&recon_v, cw, ch, ch_x, ch_y, 4);
                hevc_predict_intra(&ref_v, 4, 2, chroma_mode, &mut pred_v);
                if cbf_v {
                    hevc_decode_residual(&mut dec, &mut ctx, &mut coeffs_v, 2, 2, chroma_mode)?;
                    hevc_dequant_inverse_transform(&coeffs_v, &pred_v, 4, chroma_qp, &mut recon_blk_v);
                    scatter_square(&mut recon_v, cw, ch_x, ch_y, 4, &recon_blk_v);
                } else {
                    scatter_square(&mut recon_v, cw, ch_x, ch_y, 4, &pred_v);
                }
            }

            ctu_idx += 1;
            let end_flag = dec.decode_terminate();
            if ctu_idx == total_ctus {
                if end_flag != 1 {
                    return Err("the slice does not end with its termination bit".to_string());
                }
            } else if end_flag != 0 {
                return Err("the slice terminated before every coding tree unit was decoded".to_string());
            }
        }
    }

    let (crop_l, crop_r, crop_t, crop_b) = match sequence.conformance_window {
        Some(win) => (
            (win.left as usize) * 2,
            (win.right as usize) * 2,
            (win.top as usize) * 2,
            (win.bottom as usize) * 2,
        ),
        None => (0, 0, 0, 0),
    };
    let disp_w = coded_w
        .checked_sub(crop_l + crop_r)
        .filter(|&w| w > 0 && w % 2 == 0)
        .ok_or_else(|| "invalid HEVC conformance window width".to_string())?;
    let disp_h = coded_h
        .checked_sub(crop_t + crop_b)
        .filter(|&h| h > 0 && h % 2 == 0)
        .ok_or_else(|| "invalid HEVC conformance window height".to_string())?;

    let y = crop_plane(&recon_y, coded_w, crop_l, crop_t, disp_w, disp_h);
    let u = crop_plane(&recon_u, cw, crop_l / 2, crop_t / 2, disp_w / 2, disp_h / 2);
    let v = crop_plane(&recon_v, cw, crop_l / 2, crop_t / 2, disp_w / 2, disp_h / 2);

    Ok(DecodedPicture { width: disp_w, height: disp_h, y, u, v })
}

// ---------------------------------------------------------------------------
// AV1 (Main Profile Intra Codec)
// ---------------------------------------------------------------------------

include!("hevc_av1_tables.rs");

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

/// Minimum AV1 level index supporting the picture dimensions (Annex A.3).
fn av1_level_for_dimensions(width: u32, height: u32, requested: u8) -> u8 {
    let samples = u64::from(width) * u64::from(height);
    let required = if samples <= 2_359_296 {
        8 // Level 4.0
    } else if samples <= 8_912_896 {
        13 // Level 5.1
    } else if samples <= 35_651_584 {
        17 // Level 6.1
    } else {
        19 // Level 6.3
    };
    requested.max(required).min(31)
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

/// Emit a compliant Main Profile 8-bit 4:2:0 AV1 sequence header OBU.
pub fn emit_av1_sequence_header(width: u32, height: u32, knobs: &Av1IntraKnobs) -> Vec<u8> {
    let level_index = av1_level_for_dimensions(width, height, knobs.level_index);
    let mut bits = HeaderWriter::new();
    bits.u(3, u64::from(knobs.profile));
    bits.u(1, 0); // still_picture
    bits.u(1, 0); // reduced_still_picture_header
    match knobs.timing {
        Some((num_units, time_scale)) => {
            bits.u(1, 1); // timing_info_present_flag
            bits.u(32, u64::from(num_units));
            bits.u(32, u64::from(time_scale));
            bits.u(1, 0); // equal_picture_interval
            bits.u(1, 0); // decoder_model_info_present_flag (only present when timing_info_present_flag == 1)
        }
        None => {
            bits.u(1, 0); // timing_info_present_flag
        }
    }
    bits.u(1, 0); // initial_display_delay_present_flag
    bits.u(5, 0); // operating_points_cnt_minus_1
    bits.u(12, 0); // operating_point_idc[0]
    bits.u(5, u64::from(level_index)); // seq_level_idx[0]
    if level_index > 7 {
        bits.u(1, 0); // seq_tier[0]
    }
    let width_bits = bits_needed(width.saturating_sub(1));
    let height_bits = bits_needed(height.saturating_sub(1));
    bits.u(4, (width_bits - 1) as u64);
    bits.u(4, (height_bits - 1) as u64);
    bits.u(width_bits, u64::from(width.saturating_sub(1)));
    bits.u(height_bits, u64::from(height.saturating_sub(1)));
    bits.u(1, 0); // frame_id_numbers_present_flag
    bits.u(1, 0); // use_128x128_superblock (64x64 superblocks)
    bits.u(1, 0); // enable_filter_intra
    bits.u(1, 0); // enable_intra_edge_filter
    bits.u(1, 0); // enable_interintra_compound
    bits.u(1, 0); // enable_masked_compound
    bits.u(1, 0); // enable_warped_motion
    bits.u(1, 0); // enable_dual_filter
    bits.u(1, 0); // enable_order_hint
    bits.u(1, 0); // seq_choose_screen_content_tools
    bits.u(1, 0); // seq_force_screen_content_tools = 0
    bits.u(1, 0); // enable_superres
    bits.u(1, 0); // enable_cdef
    bits.u(1, 0); // enable_restoration
    // color_config(): 8-bit 4:2:0 limited-range BT.601
    bits.u(1, 0); // high_bitdepth
    bits.u(1, 0); // mono_chrome
    bits.u(1, 1); // color_description_present_flag
    bits.u(8, 6); // color_primaries = SMPTE 170M / BT.601
    bits.u(8, 6); // transfer_characteristics = BT.601
    bits.u(8, 6); // matrix_coefficients = BT.601
    bits.u(1, 0); // color_range = limited
    bits.u(2, 0); // chroma_sample_position = unknown
    bits.u(1, 0); // separate_uv_delta_q
    bits.u(1, 0); // film_grain_params_present
    bits.stop(); // trailing_bits()
    frame_obu(OBU_SEQUENCE_HEADER, &bits.finish())
}

// --- AV1 Multisymbol Range Coder (Section 8.2) ---

fn av1_update_cdf(cdf: &mut [u16], sym: usize) {
    let n = cdf.len() - 1;
    let count = cdf[n];
    let log2_n = (31 - (n as u32).leading_zeros()) as u32;
    let rate = 3 + u32::from(count > 15) + u32::from(count > 31) + log2_n.min(2);
    let mut tmp = 0u16;
    for i in 0..(n - 1) {
        if i == sym {
            tmp = 32768;
        }
        if tmp < cdf[i] {
            cdf[i] -= (cdf[i] - tmp) >> rate;
        } else {
            cdf[i] += (tmp - cdf[i]) >> rate;
        }
    }
    if count < 32 {
        cdf[n] = count + 1;
    }
}

struct Av1EcEnc {
    low: u64,
    rng: u32,
    pending: u32,
    precarry: Vec<u16>,
}

impl Av1EcEnc {
    fn new() -> Self {
        Self { low: 0, rng: 32768, pending: 0, precarry: Vec::with_capacity(2048) }
    }

    #[inline]
    fn encode_interval(&mut self, u: u32, v: u32) {
        self.low += u64::from(self.rng - u);
        self.rng = u - v;
        let d = self.rng.leading_zeros() - 16;
        self.rng <<= d;
        self.low <<= d;
        self.pending += d;
        while self.pending >= 8 {
            self.pending -= 8;
            let shift = 15 + self.pending;
            let out = (self.low >> shift) as u16;
            self.low &= (1u64 << shift) - 1;
            self.precarry.push(out);
        }
    }

    #[inline]
    fn encode_symbol_no_update(&mut self, cdf: &[u16], sym: usize) {
        let n = cdf.len() - 1;
        let r8 = self.rng >> 8;
        let u = if sym == 0 {
            self.rng
        } else {
            let f = u32::from(32768 - cdf[sym - 1]);
            ((r8 * (f >> 6)) >> 1) + 4 * (n - sym) as u32
        };
        let v = if sym + 1 == n {
            0
        } else {
            let f = u32::from(32768 - cdf[sym]);
            ((r8 * (f >> 6)) >> 1) + 4 * (n - sym - 1) as u32
        };
        self.encode_interval(u, v);
    }

    #[inline]
    fn encode_symbol(&mut self, cdf: &mut [u16], sym: usize) {
        self.encode_symbol_no_update(cdf, sym);
        av1_update_cdf(cdf, sym);
    }

    #[inline]
    fn encode_bool(&mut self, bit: u8) {
        let cdf = [16384u16, 32768u16, 0u16];
        self.encode_symbol_no_update(&cdf, usize::from(bit & 1));
    }

    #[inline]
    fn encode_literal(&mut self, val: u32, bits: usize) {
        for shift in (0..bits).rev() {
            self.encode_bool(((val >> shift) & 1) as u8);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        let x = ((self.low + 16383) & !32767u64) + 16384;
        let shift = 7 + self.pending;
        let shifted = x >> shift;
        let carry = (shifted >> 8) as u16;
        let last_byte = (shifted & 0xFF) as u16;
        if carry != 0 {
            if let Some(prev) = self.precarry.last_mut() {
                *prev += carry;
            }
        }
        self.precarry.push(last_byte);
        let mut out = vec![0u8; self.precarry.len()];
        let mut c = 0u16;
        for i in (0..self.precarry.len()).rev() {
            let sum = self.precarry[i] + c;
            out[i] = (sum & 0xFF) as u8;
            c = sum >> 8;
        }
        out
    }
}

struct Av1EcDec<'a> {
    data: &'a [u8],
    bit_pos: usize,
    value: u32,
    rng: u32,
    max_bits: i64,
}

impl<'a> Av1EcDec<'a> {
    fn new(data: &'a [u8]) -> Result<Self, String> {
        if data.is_empty() {
            return Err("the AV1 tile carries no entropy-coded bytes".to_string());
        }
        let mut dec = Self {
            data,
            bit_pos: 0,
            value: 0,
            rng: 32768,
            max_bits: (data.len() as i64) * 8 - 15,
        };
        let num_bits = (data.len() * 8).min(15);
        let mut buf = 0u32;
        for _ in 0..num_bits {
            buf = (buf << 1) | u32::from(dec.read_raw_bit());
        }
        let padded = buf << (15 - num_bits);
        dec.value = 32767 ^ padded;
        Ok(dec)
    }

    #[inline]
    fn read_raw_bit(&mut self) -> u8 {
        let byte_idx = self.bit_pos / 8;
        let bit_idx = 7 - (self.bit_pos % 8);
        self.bit_pos += 1;
        self.data.get(byte_idx).map_or(0, |&b| (b >> bit_idx) & 1)
    }

    #[inline]
    fn decode_symbol_no_update(&mut self, cdf: &[u16]) -> usize {
        let n = cdf.len() - 1;
        let r8 = self.rng >> 8;
        let mut cur = self.rng;
        let mut sym = 0usize;
        let prev = loop {
            let prev = cur;
            let f = u32::from(32768 - cdf[sym]);
            cur = ((r8 * (f >> 6)) >> 1) + 4 * (n - sym - 1) as u32;
            if self.value >= cur || sym + 1 == n {
                break prev;
            }
            sym += 1;
        };
        self.rng = prev - cur;
        self.value -= cur;
        let bits = self.rng.leading_zeros() - 16;
        if bits > 0 {
            self.rng <<= bits;
            let avail = self.max_bits.max(0) as u32;
            let num_bits = bits.min(avail);
            let mut new_data = 0u32;
            for _ in 0..num_bits {
                new_data = (new_data << 1) | u32::from(self.read_raw_bit());
            }
            let padded = new_data << (bits - num_bits);
            self.value = padded ^ (((self.value + 1) << bits) - 1);
            self.max_bits -= i64::from(bits);
        }
        sym
    }

    #[inline]
    fn decode_symbol(&mut self, cdf: &mut [u16]) -> usize {
        let sym = self.decode_symbol_no_update(cdf);
        av1_update_cdf(cdf, sym);
        sym
    }

    #[inline]
    fn decode_bool(&mut self) -> u8 {
        let cdf = [16384u16, 32768u16, 0u16];
        self.decode_symbol_no_update(&cdf) as u8
    }

    #[inline]
    fn decode_literal(&mut self, bits: usize) -> u32 {
        let mut v = 0u32;
        for _ in 0..bits {
            v = (v << 1) | u32::from(self.decode_bool());
        }
        v
    }

    fn exit_check(&self) -> Result<(), String> {
        if self.max_bits < -14 {
            return Err("AV1 tile symbol decoder overran tile payload".to_string());
        }
        Ok(())
    }
}

fn expand_cdf<const N: usize, const M: usize>(src: &[u16; N]) -> [u16; M] {
    let mut dst = [0u16; M];
    dst[..N].copy_from_slice(src);
    dst[N] = 32768;
    dst[N + 1] = 0;
    dst
}

struct Av1TileCdfs {
    part_w8: [[u16; 5]; 4],
    part_w16: [[u16; 11]; 4],
    part_w32: [[u16; 11]; 4],
    part_w64: [[u16; 11]; 4],
    skip: [[u16; 3]; 3],
    kf_y_mode: [[[u16; 14]; 5]; 5],
    uv_mode_cfl: [[u16; 15]; 13],
    intra_tx_set2: [[[u16; 6]; 13]; 2],
    txb_skip: [[[u16; 3]; 13]; 2],
    eob_pt_16: [[u16; 6]; 2],
    eob_pt_64: [u16; 8],
    eob_extra: [[[[u16; 3]; 5]; 2]; 2],
    dc_sign: [[[u16; 3]; 3]; 2],
    coeff_base_eob: [[[[u16; 4]; 4]; 2]; 2],
    coeff_base: [[[u16; 5]; 42]; 3],
    coeff_br: [[[u16; 5]; 21]; 3],
}

impl Av1TileCdfs {
    fn new(base_q_idx: u8) -> Self {
        let qctx = if base_q_idx <= 20 {
            0
        } else if base_q_idx <= 60 {
            1
        } else if base_q_idx <= 120 {
            2
        } else {
            3
        };
        let mut kf_y_mode = [[[0u16; 14]; 5]; 5];
        for a in 0..5 {
            for l in 0..5 {
                kf_y_mode[a][l] = expand_cdf(&AV1_KF_Y_MODE_CDF[a][l]);
            }
        }
        let mut uv_mode_cfl = [[0u16; 15]; 13];
        for m in 0..13 {
            uv_mode_cfl[m] = expand_cdf(&AV1_UV_MODE_CFL_CDF[m]);
        }
        let mut intra_tx_set2 = [[[0u16; 6]; 13]; 2];
        for t in 0..2 {
            for m in 0..13 {
                intra_tx_set2[t][m] = expand_cdf(&AV1_INTRA_TX_SET2_CDF[t][m]);
            }
        }
        let mut txb_skip = [[[0u16; 3]; 13]; 2];
        for t in 0..2 {
            for c in 0..13 {
                txb_skip[t][c] = expand_cdf(&AV1_TXB_SKIP_CDF[qctx][t][c]);
            }
        }
        let mut eob_pt_16 = [[0u16; 6]; 2];
        for p in 0..2 {
            eob_pt_16[p] = expand_cdf(&AV1_EOB_PT_16_CDF[qctx][p]);
        }
        let eob_pt_64 = expand_cdf(&AV1_EOB_PT_64_CDF[qctx]);
        let mut eob_extra = [[[[0u16; 3]; 5]; 2]; 2];
        for t in 0..2 {
            for p in 0..2 {
                for e in 0..5 {
                    eob_extra[t][p][e] = expand_cdf(&AV1_EOB_EXTRA_CDF[qctx][t][p][e]);
                }
            }
        }
        let mut dc_sign = [[[0u16; 3]; 3]; 2];
        for p in 0..2 {
            for c in 0..3 {
                dc_sign[p][c] = expand_cdf(&AV1_DC_SIGN_CDF[qctx][p][c]);
            }
        }
        let mut coeff_base_eob = [[[[0u16; 4]; 4]; 2]; 2];
        for t in 0..2 {
            for p in 0..2 {
                for c in 0..4 {
                    coeff_base_eob[t][p][c] = expand_cdf(&AV1_COEFF_BASE_EOB_CDF[qctx][t][p][c]);
                }
            }
        }
        let mut coeff_base = [[[0u16; 5]; 42]; 3];
        for slot in 0..3 {
            for c in 0..42 {
                coeff_base[slot][c] = expand_cdf(&AV1_COEFF_BASE_CDF[qctx][slot][c]);
            }
        }
        let mut coeff_br = [[[0u16; 5]; 21]; 3];
        for slot in 0..3 {
            for c in 0..21 {
                coeff_br[slot][c] = expand_cdf(&AV1_COEFF_BR_CDF[qctx][slot][c]);
            }
        }
        Self {
            part_w8: AV1_PART_W8_CDF.map(|c| expand_cdf(&c)),
            part_w16: AV1_PART_W16_CDF.map(|c| expand_cdf(&c)),
            part_w32: AV1_PART_W32_CDF.map(|c| expand_cdf(&c)),
            part_w64: AV1_PART_W64_CDF.map(|c| expand_cdf(&c)),
            skip: AV1_SKIP_CDF.map(|c| expand_cdf(&c)),
            kf_y_mode,
            uv_mode_cfl,
            intra_tx_set2,
            txb_skip,
            eob_pt_16,
            eob_pt_64,
            eob_extra,
            dc_sign,
            coeff_base_eob,
            coeff_base,
            coeff_br,
        }
    }
}

// --- AV1 Intra Prediction (Section 7.11.2) ---

const AV1_DC_PRED: usize = 0;
const AV1_SMOOTH_PRED: usize = 9;
const AV1_SMOOTH_V_PRED: usize = 10;
const AV1_SMOOTH_H_PRED: usize = 11;
const AV1_PAETH_PRED: usize = 12;

const AV1_INTRA_MODE_CTX: [usize; 13] = [0, 1, 2, 3, 4, 4, 4, 4, 3, 0, 1, 2, 0];

fn av1_predict_intra(
    plane: &[u8],
    pw: usize,
    x: usize,
    y: usize,
    n: usize,
    have_above: bool,
    have_left: bool,
    mode: usize,
    out: &mut [u8],
) {
    let mut above = [0i32; 8];
    let mut left = [0i32; 8];
    if !have_above && have_left {
        let v = i32::from(plane[y * pw + (x - 1)]);
        for i in 0..n {
            above[i] = v;
        }
    } else if !have_above && !have_left {
        for i in 0..n {
            above[i] = 127;
        }
    } else {
        for i in 0..n {
            above[i] = i32::from(plane[(y - 1) * pw + (x + i)]);
        }
    }

    if !have_left && have_above {
        let v = i32::from(plane[(y - 1) * pw + x]);
        for i in 0..n {
            left[i] = v;
        }
    } else if !have_left && !have_above {
        for i in 0..n {
            left[i] = 129;
        }
    } else {
        for i in 0..n {
            left[i] = i32::from(plane[(y + i) * pw + (x - 1)]);
        }
    }

    let top_left = if have_above && have_left {
        i32::from(plane[(y - 1) * pw + (x - 1)])
    } else if have_above {
        i32::from(plane[(y - 1) * pw + x])
    } else if have_left {
        i32::from(plane[y * pw + (x - 1)])
    } else {
        128
    };

    let log2_n = if n == 8 { 3u32 } else { 2u32 };
    let sm: &[i32] = if n == 8 { &AV1_SM_WEIGHTS_8 } else { &AV1_SM_WEIGHTS_4 };

    match mode {
        AV1_DC_PRED => {
            let dc = if have_left && have_above {
                let mut sum = 0i32;
                for i in 0..n {
                    sum += left[i] + above[i];
                }
                ((sum + n as i32) / (2 * n as i32)).clamp(0, 255) as u8
            } else if have_left {
                let sum: i32 = left[..n].iter().sum();
                ((sum + (n as i32 >> 1)) >> log2_n).clamp(0, 255) as u8
            } else if have_above {
                let sum: i32 = above[..n].iter().sum();
                ((sum + (n as i32 >> 1)) >> log2_n).clamp(0, 255) as u8
            } else {
                128
            };
            for slot in out.iter_mut().take(n * n) {
                *slot = dc;
            }
        }
        AV1_SMOOTH_PRED => {
            let bottom_left = left[n - 1];
            let top_right = above[n - 1];
            for i in 0..n {
                let wy = sm[i];
                for j in 0..n {
                    let wx = sm[j];
                    let v = wy * above[j]
                        + (256 - wy) * bottom_left
                        + wx * left[i]
                        + (256 - wx) * top_right;
                    out[i * n + j] = ((v + 256) >> 9).clamp(0, 255) as u8;
                }
            }
        }
        AV1_SMOOTH_V_PRED => {
            let bottom_left = left[n - 1];
            for i in 0..n {
                let wy = sm[i];
                for j in 0..n {
                    let v = wy * above[j] + (256 - wy) * bottom_left;
                    out[i * n + j] = ((v + 128) >> 8).clamp(0, 255) as u8;
                }
            }
        }
        AV1_SMOOTH_H_PRED => {
            let top_right = above[n - 1];
            for i in 0..n {
                for j in 0..n {
                    let wx = sm[j];
                    let v = wx * left[i] + (256 - wx) * top_right;
                    out[i * n + j] = ((v + 128) >> 8).clamp(0, 255) as u8;
                }
            }
        }
        AV1_PAETH_PRED => {
            for i in 0..n {
                let l = left[i];
                for j in 0..n {
                    let a = above[j];
                    let base = a + l - top_left;
                    let pl = (base - l).abs();
                    let pt = (base - a).abs();
                    let ptl = (base - top_left).abs();
                    let chosen = if pl <= pt && pl <= ptl {
                        l
                    } else if pt <= ptl {
                        a
                    } else {
                        top_left
                    };
                    out[i * n + j] = chosen.clamp(0, 255) as u8;
                }
            }
        }
        _ => {
            for slot in out.iter_mut().take(n * n) {
                *slot = 128;
            }
        }
    }
}

// --- AV1 Transforms & Quantisation (Sections 7.12 - 7.13) ---

const AV1_COS128: [i32; 65] = [
    4096, 4095, 4091, 4085, 4076, 4065, 4052, 4036,
    4017, 3996, 3973, 3948, 3920, 3889, 3857, 3822,
    3784, 3745, 3703, 3659, 3612, 3564, 3513, 3461,
    3406, 3349, 3290, 3229, 3166, 3102, 3035, 2967,
    2896, 2824, 2751, 2675, 2598, 2520, 2440, 2359,
    2276, 2191, 2106, 2019, 1931, 1842, 1751, 1660,
    1567, 1474, 1380, 1285, 1189, 1092,  995,  897,
     799,  700,  601,  501,  401,  301,  201,  101,
       0,
];

#[inline]
fn av1_cos128(angle: i32) -> i32 {
    let a = (angle & 255) as usize;
    if a <= 64 {
        AV1_COS128[a]
    } else if a <= 128 {
        -AV1_COS128[128 - a]
    } else if a <= 192 {
        -AV1_COS128[a - 128]
    } else {
        AV1_COS128[256 - a]
    }
}

#[inline]
fn av1_sin128(angle: i32) -> i32 {
    av1_cos128(angle - 64)
}

#[inline]
fn av1_round2(x: i64, n: u32) -> i32 {
    if n == 0 {
        x as i32
    } else {
        ((x + (1i64 << (n - 1))) >> n) as i32
    }
}

#[inline]
fn av1_butterfly(t: &mut [i32], a: usize, b: usize, angle: i32, flip: bool) {
    let c = i64::from(av1_cos128(angle));
    let s = i64::from(av1_sin128(angle));
    let ta = i64::from(t[a]);
    let tb = i64::from(t[b]);
    let x = av1_round2(ta * c - tb * s, 12);
    let y = av1_round2(ta * s + tb * c, 12);
    if flip {
        t[a] = y;
        t[b] = x;
    } else {
        t[a] = x;
        t[b] = y;
    }
}

#[inline]
fn av1_hadamard(t: &mut [i32], a: usize, b: usize, flip: bool, clamp_min: i32, clamp_max: i32) {
    let (i, j) = if flip { (b, a) } else { (a, b) };
    let x = t[i];
    let y = t[j];
    t[i] = (x + y).clamp(clamp_min, clamp_max);
    t[j] = (x - y).clamp(clamp_min, clamp_max);
}

fn av1_idct4_1d(t: &mut [i32; 4], r: u32) {
    let cmax = (1i32 << (r - 1)) - 1;
    let cmin = -(1i32 << (r - 1));
    t.swap(1, 2);
    av1_butterfly(t, 0, 1, 32, true);
    av1_butterfly(t, 2, 3, 48, false);
    av1_hadamard(t, 0, 3, false, cmin, cmax);
    av1_hadamard(t, 1, 2, false, cmin, cmax);
}

fn av1_idct8_1d(t: &mut [i32; 8], r: u32) {
    let cmax = (1i32 << (r - 1)) - 1;
    let cmin = -(1i32 << (r - 1));
    let perm = [t[0], t[4], t[2], t[6], t[1], t[5], t[3], t[7]];
    *t = perm;
    av1_butterfly(t, 4, 7, 56, false);
    av1_butterfly(t, 5, 6, 24, false);
    av1_butterfly(t, 0, 1, 32, true);
    av1_butterfly(t, 2, 3, 48, false);
    av1_hadamard(t, 4, 5, false, cmin, cmax);
    av1_hadamard(t, 6, 7, true, cmin, cmax);
    av1_hadamard(t, 0, 3, false, cmin, cmax);
    av1_hadamard(t, 1, 2, false, cmin, cmax);
    av1_butterfly(t, 6, 5, 32, true);
    av1_hadamard(t, 0, 7, false, cmin, cmax);
    av1_hadamard(t, 1, 6, false, cmin, cmax);
    av1_hadamard(t, 2, 5, false, cmin, cmax);
    av1_hadamard(t, 3, 4, false, cmin, cmax);
}

fn av1_iwht4_1d(t: &mut [i32; 4], shift: u32) {
    let mut a = t[0] >> shift;
    let mut c = t[1] >> shift;
    let mut d = t[2] >> shift;
    let mut b = t[3] >> shift;
    a += c;
    d -= b;
    let e = (a - d) >> 1;
    b = e - b;
    c = e - c;
    a -= b;
    d += c;
    t[0] = a;
    t[1] = b;
    t[2] = c;
    t[3] = d;
}

fn av1_fwht4_1d(x: [i32; 4]) -> [i32; 4] {
    let mut a = x[0];
    let mut b = x[1];
    let mut c = x[2];
    let mut d = x[3];
    a += b;
    d -= c;
    let e = (a - d) >> 1;
    b = e - b;
    c = e - c;
    a -= c;
    d += b;
    [a, c, d, b]
}

fn av1_forward_wht4x4(src: &[u8], pred: &[u8], quant: &mut [i32; 16]) -> bool {
    let mut tmp = [0i32; 16];
    // Invert column iwht first, then row iwht.
    for col in 0..4 {
        let v = av1_fwht4_1d([
            i32::from(src[col]) - i32::from(pred[col]),
            i32::from(src[4 + col]) - i32::from(pred[4 + col]),
            i32::from(src[8 + col]) - i32::from(pred[8 + col]),
            i32::from(src[12 + col]) - i32::from(pred[12 + col]),
        ]);
        for row in 0..4 {
            tmp[row * 4 + col] = v[row];
        }
    }
    let mut any_nz = false;
    for row in 0..4 {
        let v = av1_fwht4_1d([
            tmp[row * 4],
            tmp[row * 4 + 1],
            tmp[row * 4 + 2],
            tmp[row * 4 + 3],
        ]);
        for col in 0..4 {
            quant[row * 4 + col] = v[col];
            if v[col] != 0 {
                any_nz = true;
            }
        }
    }
    any_nz
}

fn av1_forward_dct_quant(
    src: &[u8],
    pred: &[u8],
    n: usize,
    base_q_idx: u8,
    quant: &mut [i32],
) -> bool {
    let dc_q = f64::from(AV1_DC_Q[usize::from(base_q_idx)]);
    let ac_q = f64::from(AV1_AC_Q[usize::from(base_q_idx)]);
    let nf = n as f64;
    let mut basis = [0.0f64; 64];
    for k in 0..n {
        let scale = if k == 0 { (1.0 / nf).sqrt() } else { (2.0 / nf).sqrt() };
        for x in 0..n {
            let angle = std::f64::consts::PI * (2.0 * x as f64 + 1.0) * k as f64 / (2.0 * nf);
            basis[k * n + x] = scale * angle.cos();
        }
    }
    let mut mid = [0.0f64; 64];
    for row in 0..n {
        for v in 0..n {
            let mut acc = 0.0;
            for x in 0..n {
                acc += basis[v * n + x] * f64::from(i32::from(src[row * n + x]) - i32::from(pred[row * n + x]));
            }
            mid[row * n + v] = acc;
        }
    }
    let mut any_nz = false;
    for u in 0..n {
        for v in 0..n {
            let mut acc = 0.0;
            for y in 0..n {
                acc += basis[u * n + y] * mid[y * n + v];
            }
            let q = if u == 0 && v == 0 { dc_q } else { ac_q };
            let level = ((acc * 8.0) / q).round() as i32;
            let clamped = level.clamp(-2047, 2047);
            quant[u * n + v] = clamped;
            if clamped != 0 {
                any_nz = true;
            }
        }
    }
    any_nz
}

/// Exact AV1 dequantisation + 2D inverse transform (DCT-II or lossless 4x4 WHT) + reconstruction.
fn av1_reconstruct_block(
    quant: &[i32],
    pred: &[u8],
    n: usize,
    base_q_idx: u8,
    lossless: bool,
    recon: &mut [u8],
) {
    let dc_q = AV1_DC_Q[usize::from(base_q_idx)];
    let ac_q = AV1_AC_Q[usize::from(base_q_idx)];
    let mut dq = [0i32; 64];
    for i in 0..n {
        for j in 0..n {
            let q = if i == 0 && j == 0 { dc_q } else { ac_q };
            let prod = i64::from(quant[i * n + j]) * i64::from(q);
            let sign = if prod < 0 { -1i64 } else { 1i64 };
            let dq2 = sign * (prod.abs() & 0xFF_FFFF);
            dq[i * n + j] = dq2.clamp(-32768, 32767) as i32;
        }
    }

    let mut res = [0i32; 64];
    let row_shift = if lossless || n == 4 { 0u32 } else { 1u32 };
    let col_shift = if lossless { 0u32 } else { 4u32 };

    // Row transforms (r = 16 for 8-bit)
    for i in 0..n {
        if n == 4 {
            let mut t = [dq[i * 4], dq[i * 4 + 1], dq[i * 4 + 2], dq[i * 4 + 3]];
            if lossless {
                av1_iwht4_1d(&mut t, 2);
            } else {
                av1_idct4_1d(&mut t, 16);
            }
            for j in 0..4 {
                res[i * 4 + j] = av1_round2(i64::from(t[j]), row_shift).clamp(-32768, 32767);
            }
        } else {
            let mut t = [
                dq[i * 8], dq[i * 8 + 1], dq[i * 8 + 2], dq[i * 8 + 3],
                dq[i * 8 + 4], dq[i * 8 + 5], dq[i * 8 + 6], dq[i * 8 + 7],
            ];
            av1_idct8_1d(&mut t, 16);
            for j in 0..8 {
                res[i * 8 + j] = av1_round2(i64::from(t[j]), row_shift).clamp(-32768, 32767);
            }
        }
    }

    // Column transforms (r = 16 for 8-bit)
    for j in 0..n {
        if n == 4 {
            let mut t = [res[j], res[4 + j], res[8 + j], res[12 + j]];
            if lossless {
                av1_iwht4_1d(&mut t, 0);
            } else {
                av1_idct4_1d(&mut t, 16);
            }
            for i in 0..4 {
                let r_val = av1_round2(i64::from(t[i]), col_shift);
                recon[i * 4 + j] = (i32::from(pred[i * 4 + j]) + r_val).clamp(0, 255) as u8;
            }
        } else {
            let mut t = [
                res[j], res[8 + j], res[16 + j], res[24 + j],
                res[32 + j], res[40 + j], res[48 + j], res[56 + j],
            ];
            av1_idct8_1d(&mut t, 16);
            for i in 0..8 {
                let r_val = av1_round2(i64::from(t[i]), col_shift);
                recon[i * 8 + j] = (i32::from(pred[i * 8 + j]) + r_val).clamp(0, 255) as u8;
            }
        }
    }
}

// --- AV1 Coefficient Coding (Section 5.11.33 & Section 8.3.2) ---

const AV1_SCAN_4X4: [usize; 16] = [
    0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15,
];

const AV1_SCAN_8X8: [usize; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

const AV1_BASE_CTX_OFFSET_4X4: [[usize; 5]; 5] = [
    [0,  1,  6,  6,  0],
    [1,  6,  6, 21,  0],
    [6,  6, 21, 21,  0],
    [6, 21, 21, 21,  0],
    [0,  0,  0,  0,  0],
];

const AV1_BASE_CTX_OFFSET_8X8: [[usize; 5]; 5] = [
    [ 0,  1,  6,  6, 21],
    [ 1,  6,  6, 21, 21],
    [ 6,  6, 21, 21, 21],
    [ 6, 21, 21, 21, 21],
    [21, 21, 21, 21, 21],
];

const AV1_SIG_REF_OFFSETS: [(usize, usize); 5] = [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0)];
const AV1_MAG_REF_OFFSETS: [(usize, usize); 3] = [(0, 1), (1, 0), (1, 1)];

fn av1_coeff_base_slot(tx_sz: usize, ptype: usize) -> usize {
    if tx_sz == 0 { ptype } else { 2 }
}

fn av1_coeff_base_eob_ctx(c: usize, seg_eob: usize) -> usize {
    if c == 0 {
        0
    } else if c <= seg_eob / 8 {
        1
    } else if c <= seg_eob / 4 {
        2
    } else {
        3
    }
}

fn av1_coeff_base_ctx(n: usize, abs_levels: &[u32], pos: usize) -> usize {
    let bwl = if n == 8 { 3 } else { 2 };
    let row = pos >> bwl;
    let col = pos & (n - 1);
    if row == 0 && col == 0 {
        return 0;
    }
    let mut mag = 0u32;
    for &(dr, dc) in &AV1_SIG_REF_OFFSETS {
        let rr = row + dr;
        let rc = col + dc;
        if rr < n && rc < n {
            mag += abs_levels[(rr << bwl) + rc].min(3);
        }
    }
    let ctx = (((mag + 1) >> 1) as usize).min(4);
    let offset = if n == 4 {
        AV1_BASE_CTX_OFFSET_4X4[row.min(4)][col.min(4)]
    } else {
        AV1_BASE_CTX_OFFSET_8X8[row.min(4)][col.min(4)]
    };
    ctx + offset
}

fn av1_coeff_br_ctx(n: usize, abs_levels: &[u32], pos: usize) -> usize {
    let bwl = if n == 8 { 3 } else { 2 };
    let row = pos >> bwl;
    let col = pos & (n - 1);
    let mut mag = 0u32;
    for &(dr, dc) in &AV1_MAG_REF_OFFSETS {
        let rr = row + dr;
        let rc = col + dc;
        if rr < n && rc < n {
            mag += abs_levels[(rr << bwl) + rc].min(15);
        }
    }
    let mag_ctx = (((mag + 1) >> 1) as usize).min(6);
    if pos == 0 {
        mag_ctx
    } else if row < 2 && col < 2 {
        mag_ctx + 7
    } else {
        mag_ctx + 14
    }
}

fn av1_txb_skip_ctx(
    plane: usize,
    x4: usize,
    y4: usize,
    w4: usize,
    bw: usize,
    n: usize,
    max_x4: usize,
    max_y4: usize,
    above_lvl: &[u8],
    left_lvl: &[u8],
    above_dc: &[u8],
    left_dc: &[u8],
) -> usize {
    if plane == 0 {
        if bw == n {
            return 0;
        }
        let mut top = 0u8;
        let mut left = 0u8;
        for k in 0..w4 {
            if x4 + k < max_x4 {
                top = top.max(above_lvl[x4 + k]);
            }
            if y4 + k < max_y4 {
                left = left.max(left_lvl[y4 + k]);
            }
        }
        if top == 0 && left == 0 {
            1
        } else if top == 0 || left == 0 {
            2 + usize::from(top.max(left) > 3)
        } else if top.max(left) <= 3 {
            4
        } else if top.min(left) <= 3 {
            5
        } else {
            6
        }
    } else {
        let mut above = 0u8;
        let mut left = 0u8;
        for k in 0..w4 {
            if x4 + k < max_x4 {
                above |= above_lvl[x4 + k] | above_dc[x4 + k];
            }
            if y4 + k < max_y4 {
                left |= left_lvl[y4 + k] | left_dc[y4 + k];
            }
        }
        7 + usize::from(above != 0) + usize::from(left != 0)
    }
}

fn av1_dc_sign_ctx(
    x4: usize,
    y4: usize,
    w4: usize,
    max_x4: usize,
    max_y4: usize,
    above_dc: &[u8],
    left_dc: &[u8],
) -> usize {
    let mut sum = 0i32;
    for k in 0..w4 {
        if x4 + k < max_x4 {
            match above_dc[x4 + k] {
                1 => sum -= 1,
                2 => sum += 1,
                _ => {}
            }
        }
        if y4 + k < max_y4 {
            match left_dc[y4 + k] {
                1 => sum -= 1,
                2 => sum += 1,
                _ => {}
            }
        }
    }
    if sum < 0 { 1 } else if sum > 0 { 2 } else { 0 }
}

fn av1_encode_coeffs(
    enc: &mut Av1EcEnc,
    cdfs: &mut Av1TileCdfs,
    plane: usize,
    y_mode: usize,
    lossless: bool,
    x4: usize,
    y4: usize,
    n: usize,
    bw: usize,
    max_x4: usize,
    max_y4: usize,
    quant: &[i32],
    above_lvl: &mut [u8],
    left_lvl: &mut [u8],
    above_dc: &mut [u8],
    left_dc: &mut [u8],
) {
    let tx_sz = if n == 8 { 1usize } else { 0usize };
    let w4 = n >> 2;
    let ptype = usize::from(plane > 0);
    let scan: &[usize] = if n == 8 { &AV1_SCAN_8X8 } else { &AV1_SCAN_4X4 };
    let seg_eob = n * n;

    let mut eob = 0usize;
    for c in (0..seg_eob).rev() {
        if quant[scan[c]] != 0 {
            eob = c + 1;
            break;
        }
    }

    let txb_ctx = av1_txb_skip_ctx(
        plane, x4, y4, w4, bw, n, max_x4, max_y4, above_lvl, left_lvl, above_dc, left_dc,
    );
    let all_zero = usize::from(eob == 0);
    enc.encode_symbol(&mut cdfs.txb_skip[tx_sz][txb_ctx], all_zero);

    let mut cul_level = 0u32;
    let mut dc_cat = 0u8;

    if eob > 0 {
        if plane == 0 && !lossless {
            // Tx_Type_Intra_Inv_Set2 = [IDTX, DCT_DCT, ADST_ADST, ADST_DCT, DCT_ADST] -> DCT_DCT = 1
            enc.encode_symbol(&mut cdfs.intra_tx_set2[tx_sz][y_mode], 1);
        }

        let eob_pt = if eob == 1 {
            1
        } else {
            (32 - ((eob - 1) as u32).leading_zeros() as usize) + 1
        };
        if n == 4 {
            enc.encode_symbol(&mut cdfs.eob_pt_16[ptype], eob_pt - 1);
        } else {
            enc.encode_symbol(&mut cdfs.eob_pt_64, eob_pt - 1);
        }
        if eob_pt >= 3 {
            let base = (1usize << (eob_pt - 2)) + 1;
            let diff = eob - base;
            let top_shift = eob_pt - 3;
            let extra = (diff >> top_shift) & 1;
            enc.encode_symbol(&mut cdfs.eob_extra[tx_sz][ptype][eob_pt - 3], extra);
            for shift in (0..top_shift).rev() {
                enc.encode_bool(((diff >> shift) & 1) as u8);
            }
        }

        let slot = av1_coeff_base_slot(tx_sz, ptype);
        let mut abs_levels = [0u32; 64];
        for c in (0..eob).rev() {
            let pos = scan[c];
            let abs_v = quant[pos].unsigned_abs();
            if c == eob - 1 {
                let ctx = av1_coeff_base_eob_ctx(c, seg_eob);
                let sym = (abs_v.min(3) - 1) as usize;
                enc.encode_symbol(&mut cdfs.coeff_base_eob[tx_sz][ptype][ctx], sym);
            } else {
                let ctx = av1_coeff_base_ctx(n, &abs_levels, pos);
                let sym = abs_v.min(3) as usize;
                enc.encode_symbol(&mut cdfs.coeff_base[slot][ctx], sym);
            }
            if abs_v >= 3 {
                let br_ctx = av1_coeff_br_ctx(n, &abs_levels, pos);
                let mut rem = abs_v - 3;
                for _ in 0..4 {
                    let sym = rem.min(3) as usize;
                    enc.encode_symbol(&mut cdfs.coeff_br[slot][br_ctx], sym);
                    if sym < 3 {
                        break;
                    }
                    rem -= 3;
                }
            }
            abs_levels[pos] = abs_v.min(15);
        }

        let dc_ctx = av1_dc_sign_ctx(x4, y4, w4, max_x4, max_y4, above_dc, left_dc);
        for c in 0..eob {
            let pos = scan[c];
            let val = quant[pos];
            let abs_v = val.unsigned_abs();
            if abs_v != 0 {
                let sign = usize::from(val < 0);
                if c == 0 {
                    enc.encode_symbol(&mut cdfs.dc_sign[ptype][dc_ctx], sign);
                    dc_cat = if sign != 0 { 1 } else { 2 };
                } else {
                    enc.encode_bool(sign as u8);
                }
                if abs_v > 14 {
                    let x = abs_v - 14; // >= 1
                    let len = 32 - x.leading_zeros() as usize;
                    for _ in 0..(len - 1) {
                        enc.encode_bool(0);
                    }
                    enc.encode_bool(1);
                    if len > 1 {
                        enc.encode_literal(x & ((1u32 << (len - 1)) - 1), len - 1);
                    }
                }
                cul_level += abs_v;
            }
        }
    }

    let cul = cul_level.min(63) as u8;
    for k in 0..w4 {
        if x4 + k < max_x4 {
            above_lvl[x4 + k] = cul;
            above_dc[x4 + k] = dc_cat;
        }
        if y4 + k < max_y4 {
            left_lvl[y4 + k] = cul;
            left_dc[y4 + k] = dc_cat;
        }
    }
}

fn av1_decode_coeffs(
    dec: &mut Av1EcDec,
    cdfs: &mut Av1TileCdfs,
    plane: usize,
    y_mode: usize,
    lossless: bool,
    x4: usize,
    y4: usize,
    n: usize,
    bw: usize,
    max_x4: usize,
    max_y4: usize,
    quant: &mut [i32],
    above_lvl: &mut [u8],
    left_lvl: &mut [u8],
    above_dc: &mut [u8],
    left_dc: &mut [u8],
) -> Result<usize, String> {
    let tx_sz = if n == 8 { 1usize } else { 0usize };
    let w4 = n >> 2;
    let ptype = usize::from(plane > 0);
    let scan: &[usize] = if n == 8 { &AV1_SCAN_8X8 } else { &AV1_SCAN_4X4 };
    let seg_eob = n * n;
    for slot in quant.iter_mut().take(seg_eob) {
        *slot = 0;
    }

    let txb_ctx = av1_txb_skip_ctx(
        plane, x4, y4, w4, bw, n, max_x4, max_y4, above_lvl, left_lvl, above_dc, left_dc,
    );
    let all_zero = dec.decode_symbol(&mut cdfs.txb_skip[tx_sz][txb_ctx]);
    let mut eob = 0usize;
    let mut cul_level = 0u32;
    let mut dc_cat = 0u8;

    if all_zero == 0 {
        if plane == 0 && !lossless {
            let tx_idx = dec.decode_symbol(&mut cdfs.intra_tx_set2[tx_sz][y_mode]);
            if tx_idx != 1 {
                return Err("AV1 intra decoder expects DCT_DCT transform type".to_string());
            }
        }
        let eob_pt = if n == 4 {
            dec.decode_symbol(&mut cdfs.eob_pt_16[ptype]) + 1
        } else {
            dec.decode_symbol(&mut cdfs.eob_pt_64) + 1
        };
        eob = if eob_pt < 2 {
            eob_pt
        } else {
            (1usize << (eob_pt - 2)) + 1
        };
        if eob_pt >= 3 {
            let top_shift = eob_pt - 3;
            if dec.decode_symbol(&mut cdfs.eob_extra[tx_sz][ptype][eob_pt - 3]) != 0 {
                eob += 1usize << top_shift;
            }
            for shift in (0..top_shift).rev() {
                if dec.decode_bool() != 0 {
                    eob += 1usize << shift;
                }
            }
        }
        if eob == 0 || eob > seg_eob {
            return Err("AV1 coefficient EOB exceeds transform block size".to_string());
        }

        let slot = av1_coeff_base_slot(tx_sz, ptype);
        let mut abs_levels = [0u32; 64];
        for c in (0..eob).rev() {
            let pos = scan[c];
            let mut lvl = if c == eob - 1 {
                let ctx = av1_coeff_base_eob_ctx(c, seg_eob);
                (dec.decode_symbol(&mut cdfs.coeff_base_eob[tx_sz][ptype][ctx]) + 1) as u32
            } else {
                let ctx = av1_coeff_base_ctx(n, &abs_levels, pos);
                dec.decode_symbol(&mut cdfs.coeff_base[slot][ctx]) as u32
            };
            if lvl > 2 {
                let br_ctx = av1_coeff_br_ctx(n, &abs_levels, pos);
                for _ in 0..4 {
                    let br = dec.decode_symbol(&mut cdfs.coeff_br[slot][br_ctx]) as u32;
                    lvl += br;
                    if br < 3 {
                        break;
                    }
                }
            }
            abs_levels[pos] = lvl;
            quant[pos] = lvl as i32;
        }

        let dc_ctx = av1_dc_sign_ctx(x4, y4, w4, max_x4, max_y4, above_dc, left_dc);
        for c in 0..eob {
            let pos = scan[c];
            let mut abs_v = quant[pos] as u32;
            if abs_v != 0 {
                let sign = if c == 0 {
                    dec.decode_symbol(&mut cdfs.dc_sign[ptype][dc_ctx])
                } else {
                    usize::from(dec.decode_bool())
                };
                if abs_v > 14 {
                    let mut len = 0usize;
                    loop {
                        len += 1;
                        if len > 20 {
                            return Err("AV1 Golomb coefficient overflow".to_string());
                        }
                        if dec.decode_bool() != 0 {
                            break;
                        }
                    }
                    let mut x = 1u32;
                    for _ in 1..len {
                        x = (x << 1) | u32::from(dec.decode_bool());
                    }
                    abs_v = x + 14;
                }
                abs_v &= 0xF_FFFF;
                if pos == 0 && abs_v > 0 {
                    dc_cat = if sign != 0 { 1 } else { 2 };
                }
                cul_level += abs_v;
                quant[pos] = if sign != 0 { -(abs_v as i32) } else { abs_v as i32 };
            }
        }
    }

    let cul = cul_level.min(63) as u8;
    for k in 0..w4 {
        if x4 + k < max_x4 {
            above_lvl[x4 + k] = cul;
            above_dc[x4 + k] = dc_cat;
        }
        if y4 + k < max_y4 {
            left_lvl[y4 + k] = cul;
            left_dc[y4 + k] = dc_cat;
        }
    }
    Ok(eob)
}

// --- AV1 Tile Layout & Partition Tree ---

fn av1_tile_log2(blk_size: usize, target: usize) -> usize {
    let mut k = 0usize;
    while (blk_size << k) < target {
        k += 1;
    }
    k
}

fn av1_split_or_horz_cdf(part_cdf: &[u16; 11]) -> [u16; 3] {
    // PARTITION_VERT=2, SPLIT=3, HORZ_A=4, VERT_A=6, VERT_B=7, VERT_4=9
    let psum = (part_cdf[2] - part_cdf[1])
        + (part_cdf[3] - part_cdf[2])
        + (part_cdf[4] - part_cdf[3])
        + (part_cdf[6] - part_cdf[5])
        + (part_cdf[7] - part_cdf[6])
        + (part_cdf[9] - part_cdf[8]);
    [32768 - psum, 32768, 0]
}

fn av1_split_or_vert_cdf(part_cdf: &[u16; 11]) -> [u16; 3] {
    // PARTITION_HORZ=1, SPLIT=3, HORZ_A=4, HORZ_B=5, VERT_A=6, HORZ_4=8
    let psum = (part_cdf[1] - part_cdf[0])
        + (part_cdf[3] - part_cdf[2])
        + (part_cdf[4] - part_cdf[3])
        + (part_cdf[5] - part_cdf[4])
        + (part_cdf[6] - part_cdf[5])
        + (part_cdf[8] - part_cdf[7]);
    [32768 - psum, 32768, 0]
}

struct Av1TileGrid {
    mi_cols: usize,
    mi_rows: usize,
    tile_cols_log2: usize,
    tile_rows_log2: usize,
    max_log2_tile_cols: usize,
    max_log2_tile_rows: usize,
    col_starts: Vec<usize>,
    row_starts: Vec<usize>,
}

fn av1_tile_grid(width: usize, height: usize) -> Av1TileGrid {
    let mi_cols = 2 * ((width + 7) >> 3);
    let mi_rows = 2 * ((height + 7) >> 3);
    let sb_cols = (mi_cols + 15) >> 4;
    let sb_rows = (mi_rows + 15) >> 4;
    let min_log2_cols = av1_tile_log2(64, sb_cols);
    let max_log2_cols = av1_tile_log2(1, sb_cols.min(64));
    let min_log2_tiles = min_log2_cols.max(av1_tile_log2(2304, sb_rows * sb_cols));
    let min_log2_rows = min_log2_tiles.saturating_sub(min_log2_cols);
    let max_log2_rows = av1_tile_log2(1, sb_rows.min(64));

    let tile_width_sb = (sb_cols + (1 << min_log2_cols) - 1) >> min_log2_cols;
    let mut col_starts = Vec::new();
    let mut start_sb = 0usize;
    while start_sb < sb_cols {
        col_starts.push(start_sb << 4);
        start_sb += tile_width_sb;
    }
    col_starts.push(mi_cols);

    let tile_height_sb = (sb_rows + (1 << min_log2_rows) - 1) >> min_log2_rows;
    let mut row_starts = Vec::new();
    start_sb = 0;
    while start_sb < sb_rows {
        row_starts.push(start_sb << 4);
        start_sb += tile_height_sb;
    }
    row_starts.push(mi_rows);

    Av1TileGrid {
        mi_cols,
        mi_rows,
        tile_cols_log2: min_log2_cols,
        tile_rows_log2: min_log2_rows,
        max_log2_tile_cols: max_log2_cols,
        max_log2_tile_rows: max_log2_rows,
        col_starts,
        row_starts,
    }
}

struct Av1TileEncodeCtx<'a> {
    pad_y: &'a [u8],
    pad_u: &'a [u8],
    pad_v: &'a [u8],
    recon_y: &'a mut [u8],
    recon_u: &'a mut [u8],
    recon_v: &'a mut [u8],
    pw: usize,
    cw: usize,
    mi_cols: usize,
    mi_rows: usize,
    tile_r0: usize,
    tile_c0: usize,
    base_q_idx: u8,
    lossless: bool,
    y_modes: Vec<u8>,
    skips: Vec<u8>,
    above_lvl: [Vec<u8>; 3],
    left_lvl: [Vec<u8>; 3],
    above_dc: [Vec<u8>; 3],
    left_dc: [Vec<u8>; 3],
}

impl<'a> Av1TileEncodeCtx<'a> {
    fn encode_partition(
        &mut self,
        enc: &mut Av1EcEnc,
        cdfs: &mut Av1TileCdfs,
        r: usize,
        c: usize,
        bsl: usize, // 4 = 64x64, 3 = 32x32, 2 = 16x16, 1 = 8x8
    ) {
        if r >= self.mi_rows || c >= self.mi_cols {
            return;
        }
        let num4 = 1usize << bsl;
        let half4 = num4 >> 1;
        let has_rows = r + half4 < self.mi_rows;
        let has_cols = c + half4 < self.mi_cols;
        let avail_u = r > self.tile_r0;
        let avail_l = c > self.tile_c0;
        // Every previously coded leaf block is 8x8 (mi_log2 = 1), so for bsl > 1
        // both above and left have mi_log2 < bsl; for bsl == 1 neither does!
        let pctx = if bsl > 1 {
            usize::from(avail_l) * 2 + usize::from(avail_u)
        } else {
            0
        };

        if bsl == 1 {
            enc.encode_symbol(&mut cdfs.part_w8[pctx], 0); // PARTITION_NONE -> 8x8 leaf
            self.encode_block_8x8(enc, cdfs, r, c);
            return;
        }

        if has_rows && has_cols {
            let cdf = match bsl {
                2 => &mut cdfs.part_w16[pctx],
                3 => &mut cdfs.part_w32[pctx],
                _ => &mut cdfs.part_w64[pctx],
            };
            enc.encode_symbol(cdf, 3); // PARTITION_SPLIT
        } else if has_cols {
            let part_cdf = match bsl {
                2 => &cdfs.part_w16[pctx],
                3 => &cdfs.part_w32[pctx],
                _ => &cdfs.part_w64[pctx],
            };
            let tmp = av1_split_or_horz_cdf(part_cdf);
            enc.encode_symbol_no_update(&tmp, 1); // split_or_horz = 1 (SPLIT)
        } else if has_rows {
            let part_cdf = match bsl {
                2 => &cdfs.part_w16[pctx],
                3 => &cdfs.part_w32[pctx],
                _ => &cdfs.part_w64[pctx],
            };
            let tmp = av1_split_or_vert_cdf(part_cdf);
            enc.encode_symbol_no_update(&tmp, 1); // split_or_vert = 1 (SPLIT)
        }
        self.encode_partition(enc, cdfs, r, c, bsl - 1);
        self.encode_partition(enc, cdfs, r, c + half4, bsl - 1);
        self.encode_partition(enc, cdfs, r + half4, c, bsl - 1);
        self.encode_partition(enc, cdfs, r + half4, c + half4, bsl - 1);
    }

    fn encode_block_8x8(&mut self, enc: &mut Av1EcEnc, cdfs: &mut Av1TileCdfs, r: usize, c: usize) {
        let avail_u = r > self.tile_r0;
        let avail_l = c > self.tile_c0;
        let x = c * 4;
        let y = r * 4;
        let cx = x / 2;
        let cy = y / 2;

        let mut src_y = [0u8; 64];
        let mut src_u = [0u8; 16];
        let mut src_v = [0u8; 16];
        gather_square(self.pad_y, self.pw, x, y, 8, &mut src_y);
        gather_square(self.pad_u, self.cw, cx, cy, 4, &mut src_u);
        gather_square(self.pad_v, self.cw, cx, cy, 4, &mut src_v);

        // Pick best non-directional luma mode among DC, SMOOTH, SMOOTH_V, SMOOTH_H, PAETH.
        const LUMA_MODES: [usize; 5] = [
            AV1_DC_PRED,
            AV1_SMOOTH_PRED,
            AV1_SMOOTH_V_PRED,
            AV1_SMOOTH_H_PRED,
            AV1_PAETH_PRED,
        ];
        let mut best_y_mode = AV1_DC_PRED;
        let mut best_sse = u64::MAX;
        let mut pred_y = [0u8; 64];
        let mut best_pred_y = [0u8; 64];
        for &mode in &LUMA_MODES {
            av1_predict_intra(self.recon_y, self.pw, x, y, 8, avail_u, avail_l, mode, &mut pred_y);
            let mut sse = 0u64;
            for i in 0..64 {
                let d = i32::from(src_y[i]) - i32::from(pred_y[i]);
                sse += (d * d) as u64;
            }
            if sse < best_sse {
                best_sse = sse;
                best_y_mode = mode;
                best_pred_y.copy_from_slice(&pred_y);
            }
        }

        // Chroma uses DC_PRED (Mode_To_Txfm[DC_PRED] == DCT_DCT).
        let mut pred_u = [0u8; 16];
        let mut pred_v = [0u8; 16];
        av1_predict_intra(self.recon_u, self.cw, cx, cy, 4, avail_u, avail_l, AV1_DC_PRED, &mut pred_u);
        av1_predict_intra(self.recon_v, self.cw, cx, cy, 4, avail_u, avail_l, AV1_DC_PRED, &mut pred_v);

        let mut q_y = [0i32; 64];
        let mut q_y_4x4 = [[0i32; 16]; 4];
        let mut q_u = [0i32; 16];
        let mut q_v = [0i32; 16];
        let mut any_y = false;
        let any_u: bool;
        let any_v: bool;

        if self.lossless {
            // 4x4 WHT: predict and reconstruct each 4x4 subblock sequentially!
            let mut sub_y = [0u8; 16];
            let mut sub_pred = [0u8; 16];
            let mut sub_recon = [0u8; 16];
            let mut tmp_y = self.recon_y.to_vec();
            for (idx, (dy, dx)) in [(0usize, 0usize), (0, 4), (4, 0), (4, 4)].into_iter().enumerate() {
                let sx = x + dx;
                let sy = y + dy;
                let ha = sy > self.tile_r0 * 4;
                let hl = sx > self.tile_c0 * 4;
                gather_square(self.pad_y, self.pw, sx, sy, 4, &mut sub_y);
                av1_predict_intra(&tmp_y, self.pw, sx, sy, 4, ha, hl, best_y_mode, &mut sub_pred);
                let nz = av1_forward_wht4x4(&sub_y, &sub_pred, &mut q_y_4x4[idx]);
                any_y |= nz;
                if nz {
                    av1_reconstruct_block(&q_y_4x4[idx], &sub_pred, 4, 0, true, &mut sub_recon);
                    scatter_square(&mut tmp_y, self.pw, sx, sy, 4, &sub_recon);
                } else {
                    scatter_square(&mut tmp_y, self.pw, sx, sy, 4, &sub_pred);
                }
            }
            any_u = av1_forward_wht4x4(&src_u, &pred_u, &mut q_u);
            any_v = av1_forward_wht4x4(&src_v, &pred_v, &mut q_v);
        } else {
            any_y = av1_forward_dct_quant(&src_y, &best_pred_y, 8, self.base_q_idx, &mut q_y);
            any_u = av1_forward_dct_quant(&src_u, &pred_u, 4, self.base_q_idx, &mut q_u);
            any_v = av1_forward_dct_quant(&src_v, &pred_v, 4, self.base_q_idx, &mut q_v);
        }

        let skip = !any_y && !any_u && !any_v;
        let skip_ctx = usize::from(avail_u && self.skips[(r - 1) * self.mi_cols + c] != 0)
            + usize::from(avail_l && self.skips[r * self.mi_cols + (c - 1)] != 0);
        enc.encode_symbol(&mut cdfs.skip[skip_ctx], usize::from(skip));

        let above_m = if avail_u {
            AV1_INTRA_MODE_CTX[usize::from(self.y_modes[(r - 1) * self.mi_cols + c])]
        } else {
            AV1_INTRA_MODE_CTX[AV1_DC_PRED]
        };
        let left_m = if avail_l {
            AV1_INTRA_MODE_CTX[usize::from(self.y_modes[r * self.mi_cols + (c - 1)])]
        } else {
            AV1_INTRA_MODE_CTX[AV1_DC_PRED]
        };
        enc.encode_symbol(&mut cdfs.kf_y_mode[above_m][left_m], best_y_mode);
        enc.encode_symbol(&mut cdfs.uv_mode_cfl[best_y_mode], AV1_DC_PRED);

        for dr in 0..2 {
            for dc in 0..2 {
                let idx = (r + dr) * self.mi_cols + (c + dc);
                self.y_modes[idx] = best_y_mode as u8;
                self.skips[idx] = u8::from(skip);
            }
        }

        if skip {
            if self.lossless {
                let mut sub_pred = [0u8; 16];
                for (dy, dx) in [(0usize, 0usize), (0, 4), (4, 0), (4, 4)] {
                    let sx = x + dx;
                    let sy = y + dy;
                    let ha = sy > self.tile_r0 * 4;
                    let hl = sx > self.tile_c0 * 4;
                    av1_predict_intra(self.recon_y, self.pw, sx, sy, 4, ha, hl, best_y_mode, &mut sub_pred);
                    scatter_square(self.recon_y, self.pw, sx, sy, 4, &sub_pred);
                }
            } else {
                scatter_square(self.recon_y, self.pw, x, y, 8, &best_pred_y);
            }
            scatter_square(self.recon_u, self.cw, cx, cy, 4, &pred_u);
            scatter_square(self.recon_v, self.cw, cx, cy, 4, &pred_v);
            for k in 0..2 {
                self.above_lvl[0][c + k] = 0;
                self.left_lvl[0][r + k] = 0;
                self.above_dc[0][c + k] = 0;
                self.left_dc[0][r + k] = 0;
            }
            for p in 1..3 {
                self.above_lvl[p][c / 2] = 0;
                self.left_lvl[p][r / 2] = 0;
                self.above_dc[p][c / 2] = 0;
                self.left_dc[p][r / 2] = 0;
            }
            return;
        }

        // Plane 0 (luma)
        if self.lossless {
            let mut sub_pred = [0u8; 16];
            let mut sub_recon = [0u8; 16];
            for (idx, (dy, dx)) in [(0usize, 0usize), (0, 4), (4, 0), (4, 4)].into_iter().enumerate() {
                let sx = x + dx;
                let sy = y + dy;
                let ha = sy > self.tile_r0 * 4;
                let hl = sx > self.tile_c0 * 4;
                av1_predict_intra(self.recon_y, self.pw, sx, sy, 4, ha, hl, best_y_mode, &mut sub_pred);
                av1_encode_coeffs(
                    enc,
                    cdfs,
                    0,
                    best_y_mode,
                    true,
                    sx >> 2,
                    sy >> 2,
                    4,
                    8,
                    self.mi_cols,
                    self.mi_rows,
                    &q_y_4x4[idx],
                    &mut self.above_lvl[0],
                    &mut self.left_lvl[0],
                    &mut self.above_dc[0],
                    &mut self.left_dc[0],
                );
                av1_reconstruct_block(&q_y_4x4[idx], &sub_pred, 4, 0, true, &mut sub_recon);
                scatter_square(self.recon_y, self.pw, sx, sy, 4, &sub_recon);
            }
        } else {
            av1_encode_coeffs(
                enc,
                cdfs,
                0,
                best_y_mode,
                false,
                c,
                r,
                8,
                8,
                self.mi_cols,
                self.mi_rows,
                &q_y,
                &mut self.above_lvl[0],
                &mut self.left_lvl[0],
                &mut self.above_dc[0],
                &mut self.left_dc[0],
            );
            let mut recon_blk = [0u8; 64];
            if any_y {
                av1_reconstruct_block(&q_y, &best_pred_y, 8, self.base_q_idx, false, &mut recon_blk);
                scatter_square(self.recon_y, self.pw, x, y, 8, &recon_blk);
            } else {
                scatter_square(self.recon_y, self.pw, x, y, 8, &best_pred_y);
            }
        }

        // Plane 1 (Cb) & Plane 2 (Cr)
        let mut recon_c = [0u8; 16];
        av1_encode_coeffs(
            enc,
            cdfs,
            1,
            best_y_mode,
            self.lossless,
            c / 2,
            r / 2,
            4,
            4,
            self.mi_cols / 2,
            self.mi_rows / 2,
            &q_u,
            &mut self.above_lvl[1],
            &mut self.left_lvl[1],
            &mut self.above_dc[1],
            &mut self.left_dc[1],
        );
        if any_u {
            av1_reconstruct_block(&q_u, &pred_u, 4, self.base_q_idx, self.lossless, &mut recon_c);
            scatter_square(self.recon_u, self.cw, cx, cy, 4, &recon_c);
        } else {
            scatter_square(self.recon_u, self.cw, cx, cy, 4, &pred_u);
        }

        av1_encode_coeffs(
            enc,
            cdfs,
            2,
            best_y_mode,
            self.lossless,
            c / 2,
            r / 2,
            4,
            4,
            self.mi_cols / 2,
            self.mi_rows / 2,
            &q_v,
            &mut self.above_lvl[2],
            &mut self.left_lvl[2],
            &mut self.above_dc[2],
            &mut self.left_dc[2],
        );
        if any_v {
            av1_reconstruct_block(&q_v, &pred_v, 4, self.base_q_idx, self.lossless, &mut recon_c);
            scatter_square(self.recon_v, self.cw, cx, cy, 4, &recon_c);
        } else {
            scatter_square(self.recon_v, self.cw, cx, cy, 4, &pred_v);
        }
    }
}

struct Av1TileDecodeCtx<'a> {
    recon_y: &'a mut [u8],
    recon_u: &'a mut [u8],
    recon_v: &'a mut [u8],
    pw: usize,
    cw: usize,
    mi_cols: usize,
    mi_rows: usize,
    tile_r0: usize,
    tile_c0: usize,
    base_q_idx: u8,
    lossless: bool,
    y_modes: Vec<u8>,
    skips: Vec<u8>,
    above_lvl: [Vec<u8>; 3],
    left_lvl: [Vec<u8>; 3],
    above_dc: [Vec<u8>; 3],
    left_dc: [Vec<u8>; 3],
}

impl<'a> Av1TileDecodeCtx<'a> {
    fn decode_partition(
        &mut self,
        dec: &mut Av1EcDec,
        cdfs: &mut Av1TileCdfs,
        r: usize,
        c: usize,
        bsl: usize,
    ) -> Result<(), String> {
        if r >= self.mi_rows || c >= self.mi_cols {
            return Ok(());
        }
        let num4 = 1usize << bsl;
        let half4 = num4 >> 1;
        let has_rows = r + half4 < self.mi_rows;
        let has_cols = c + half4 < self.mi_cols;
        let avail_u = r > self.tile_r0;
        let avail_l = c > self.tile_c0;
        let pctx = if bsl > 1 {
            usize::from(avail_l) * 2 + usize::from(avail_u)
        } else {
            0
        };

        if bsl == 1 {
            let part = dec.decode_symbol(&mut cdfs.part_w8[pctx]);
            if part != 0 {
                return Err("AV1 intra decoder expects 8x8 leaf blocks".to_string());
            }
            return self.decode_block_8x8(dec, cdfs, r, c);
        }

        let part = if has_rows && has_cols {
            let cdf = match bsl {
                2 => &mut cdfs.part_w16[pctx],
                3 => &mut cdfs.part_w32[pctx],
                _ => &mut cdfs.part_w64[pctx],
            };
            dec.decode_symbol(cdf)
        } else if has_cols {
            let part_cdf = match bsl {
                2 => &cdfs.part_w16[pctx],
                3 => &cdfs.part_w32[pctx],
                _ => &cdfs.part_w64[pctx],
            };
            let tmp = av1_split_or_horz_cdf(part_cdf);
            if dec.decode_symbol_no_update(&tmp) != 0 { 3 } else { 1 }
        } else if has_rows {
            let part_cdf = match bsl {
                2 => &cdfs.part_w16[pctx],
                3 => &cdfs.part_w32[pctx],
                _ => &cdfs.part_w64[pctx],
            };
            let tmp = av1_split_or_vert_cdf(part_cdf);
            if dec.decode_symbol_no_update(&tmp) != 0 { 3 } else { 2 }
        } else {
            3
        };
        if part != 3 {
            return Err("AV1 intra decoder expects recursive split down to 8x8 blocks".to_string());
        }
        self.decode_partition(dec, cdfs, r, c, bsl - 1)?;
        self.decode_partition(dec, cdfs, r, c + half4, bsl - 1)?;
        self.decode_partition(dec, cdfs, r + half4, c, bsl - 1)?;
        self.decode_partition(dec, cdfs, r + half4, c + half4, bsl - 1)?;
        Ok(())
    }

    fn decode_block_8x8(
        &mut self,
        dec: &mut Av1EcDec,
        cdfs: &mut Av1TileCdfs,
        r: usize,
        c: usize,
    ) -> Result<(), String> {
        let avail_u = r > self.tile_r0;
        let avail_l = c > self.tile_c0;
        let x = c * 4;
        let y = r * 4;
        let cx = x / 2;
        let cy = y / 2;

        let skip_ctx = usize::from(avail_u && self.skips[(r - 1) * self.mi_cols + c] != 0)
            + usize::from(avail_l && self.skips[r * self.mi_cols + (c - 1)] != 0);
        let skip = dec.decode_symbol(&mut cdfs.skip[skip_ctx]) != 0;

        let above_m = if avail_u {
            AV1_INTRA_MODE_CTX[usize::from(self.y_modes[(r - 1) * self.mi_cols + c])]
        } else {
            AV1_INTRA_MODE_CTX[AV1_DC_PRED]
        };
        let left_m = if avail_l {
            AV1_INTRA_MODE_CTX[usize::from(self.y_modes[r * self.mi_cols + (c - 1)])]
        } else {
            AV1_INTRA_MODE_CTX[AV1_DC_PRED]
        };
        let y_mode = dec.decode_symbol(&mut cdfs.kf_y_mode[above_m][left_m]);
        if !matches!(
            y_mode,
            AV1_DC_PRED | AV1_SMOOTH_PRED | AV1_SMOOTH_V_PRED | AV1_SMOOTH_H_PRED | AV1_PAETH_PRED
        ) {
            return Err(format!("AV1 intra decoder does not support luma mode {y_mode}"));
        }
        let uv_mode = dec.decode_symbol(&mut cdfs.uv_mode_cfl[y_mode]);
        if uv_mode != AV1_DC_PRED {
            return Err(format!("AV1 intra decoder does not support chroma mode {uv_mode}"));
        }

        for dr in 0..2 {
            for dc in 0..2 {
                let idx = (r + dr) * self.mi_cols + (c + dc);
                self.y_modes[idx] = y_mode as u8;
                self.skips[idx] = u8::from(skip);
            }
        }

        let mut pred_u = [0u8; 16];
        let mut pred_v = [0u8; 16];
        av1_predict_intra(self.recon_u, self.cw, cx, cy, 4, avail_u, avail_l, uv_mode, &mut pred_u);
        av1_predict_intra(self.recon_v, self.cw, cx, cy, 4, avail_u, avail_l, uv_mode, &mut pred_v);

        if skip {
            if self.lossless {
                let mut sub_pred = [0u8; 16];
                for (dy, dx) in [(0usize, 0usize), (0, 4), (4, 0), (4, 4)] {
                    let sx = x + dx;
                    let sy = y + dy;
                    let ha = sy > self.tile_r0 * 4;
                    let hl = sx > self.tile_c0 * 4;
                    av1_predict_intra(self.recon_y, self.pw, sx, sy, 4, ha, hl, y_mode, &mut sub_pred);
                    scatter_square(self.recon_y, self.pw, sx, sy, 4, &sub_pred);
                }
            } else {
                let mut pred_y = [0u8; 64];
                av1_predict_intra(self.recon_y, self.pw, x, y, 8, avail_u, avail_l, y_mode, &mut pred_y);
                scatter_square(self.recon_y, self.pw, x, y, 8, &pred_y);
            }
            scatter_square(self.recon_u, self.cw, cx, cy, 4, &pred_u);
            scatter_square(self.recon_v, self.cw, cx, cy, 4, &pred_v);
            for k in 0..2 {
                self.above_lvl[0][c + k] = 0;
                self.left_lvl[0][r + k] = 0;
                self.above_dc[0][c + k] = 0;
                self.left_dc[0][r + k] = 0;
            }
            for p in 1..3 {
                self.above_lvl[p][c / 2] = 0;
                self.left_lvl[p][r / 2] = 0;
                self.above_dc[p][c / 2] = 0;
                self.left_dc[p][r / 2] = 0;
            }
            return Ok(());
        }

        if self.lossless {
            let mut sub_pred = [0u8; 16];
            let mut sub_recon = [0u8; 16];
            let mut q4 = [0i32; 16];
            for (dy, dx) in [(0usize, 0usize), (0, 4), (4, 0), (4, 4)] {
                let sx = x + dx;
                let sy = y + dy;
                let ha = sy > self.tile_r0 * 4;
                let hl = sx > self.tile_c0 * 4;
                av1_predict_intra(self.recon_y, self.pw, sx, sy, 4, ha, hl, y_mode, &mut sub_pred);
                let eob = av1_decode_coeffs(
                    dec,
                    cdfs,
                    0,
                    y_mode,
                    true,
                    sx >> 2,
                    sy >> 2,
                    4,
                    8,
                    self.mi_cols,
                    self.mi_rows,
                    &mut q4,
                    &mut self.above_lvl[0],
                    &mut self.left_lvl[0],
                    &mut self.above_dc[0],
                    &mut self.left_dc[0],
                )?;
                if eob > 0 {
                    av1_reconstruct_block(&q4, &sub_pred, 4, 0, true, &mut sub_recon);
                    scatter_square(self.recon_y, self.pw, sx, sy, 4, &sub_recon);
                } else {
                    scatter_square(self.recon_y, self.pw, sx, sy, 4, &sub_pred);
                }
            }
        } else {
            let mut pred_y = [0u8; 64];
            let mut recon_y_blk = [0u8; 64];
            let mut q8 = [0i32; 64];
            av1_predict_intra(self.recon_y, self.pw, x, y, 8, avail_u, avail_l, y_mode, &mut pred_y);
            let eob = av1_decode_coeffs(
                dec,
                cdfs,
                0,
                y_mode,
                false,
                c,
                r,
                8,
                8,
                self.mi_cols,
                self.mi_rows,
                &mut q8,
                &mut self.above_lvl[0],
                &mut self.left_lvl[0],
                &mut self.above_dc[0],
                &mut self.left_dc[0],
            )?;
            if eob > 0 {
                av1_reconstruct_block(&q8, &pred_y, 8, self.base_q_idx, false, &mut recon_y_blk);
                scatter_square(self.recon_y, self.pw, x, y, 8, &recon_y_blk);
            } else {
                scatter_square(self.recon_y, self.pw, x, y, 8, &pred_y);
            }
        }

        let mut qc = [0i32; 16];
        let mut recon_c = [0u8; 16];
        let eob_u = av1_decode_coeffs(
            dec,
            cdfs,
            1,
            y_mode,
            self.lossless,
            c / 2,
            r / 2,
            4,
            4,
            self.mi_cols / 2,
            self.mi_rows / 2,
            &mut qc,
            &mut self.above_lvl[1],
            &mut self.left_lvl[1],
            &mut self.above_dc[1],
            &mut self.left_dc[1],
        )?;
        if eob_u > 0 {
            av1_reconstruct_block(&qc, &pred_u, 4, self.base_q_idx, self.lossless, &mut recon_c);
            scatter_square(self.recon_u, self.cw, cx, cy, 4, &recon_c);
        } else {
            scatter_square(self.recon_u, self.cw, cx, cy, 4, &pred_u);
        }

        let eob_v = av1_decode_coeffs(
            dec,
            cdfs,
            2,
            y_mode,
            self.lossless,
            c / 2,
            r / 2,
            4,
            4,
            self.mi_cols / 2,
            self.mi_rows / 2,
            &mut qc,
            &mut self.above_lvl[2],
            &mut self.left_lvl[2],
            &mut self.above_dc[2],
            &mut self.left_dc[2],
        )?;
        if eob_v > 0 {
            av1_reconstruct_block(&qc, &pred_v, 4, self.base_q_idx, self.lossless, &mut recon_c);
            scatter_square(self.recon_v, self.cw, cx, cy, 4, &recon_c);
        } else {
            scatter_square(self.recon_v, self.cw, cx, cy, 4, &pred_v);
        }
        Ok(())
    }
}

/// Code one picture as a compliant Main Profile AV1 KEY_FRAME OBU.
pub fn encode_av1_intra(
    picture: &DecodedPicture,
    knobs: &Av1IntraKnobs,
) -> Result<Av1IntraEncode, String> {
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
    let base_q_idx: u8 = if slice_qp == 0 {
        0
    } else {
        (slice_qp * 5).clamp(1, 255) as u8
    };
    let lossless = base_q_idx == 0;

    let sequence_header = emit_av1_sequence_header(width, height, knobs);
    let grid = av1_tile_grid(picture.width, picture.height);
    let tile_cols = grid.col_starts.len() - 1;
    let tile_rows = grid.row_starts.len() - 1;
    let num_tiles = tile_cols * tile_rows;

    // Build uncompressed_header() per AV1 Section 5.9.2
    let mut hdr = HeaderWriter::new();
    hdr.u(1, 0); // show_existing_frame = 0
    hdr.u(2, 0); // frame_type = KEY_FRAME
    hdr.u(1, 1); // show_frame = 1 (error_resilient_mode inferred 1, refresh_frame_flags = 0xFF)
    hdr.u(1, 0); // disable_cdf_update = 0
    hdr.u(1, 0); // frame_size_override_flag = 0
    hdr.u(1, 0); // render_and_frame_size_different = 0
    hdr.u(1, 1); // disable_frame_end_update_cdf = 1
    // tile_info()
    hdr.u(1, 1); // uniform_tile_spacing_flag = 1
    if grid.tile_cols_log2 < grid.max_log2_tile_cols {
        hdr.u(1, 0); // increment_tile_cols_log2 = 0
    }
    if grid.tile_rows_log2 < grid.max_log2_tile_rows {
        hdr.u(1, 0); // increment_tile_rows_log2 = 0
    }
    if grid.tile_cols_log2 > 0 || grid.tile_rows_log2 > 0 {
        hdr.u(grid.tile_rows_log2 + grid.tile_cols_log2, 0); // context_update_tile_id = 0
        hdr.u(2, 3); // tile_size_bytes_minus_1 = 3 (4 bytes)
    }
    // quantization_params()
    hdr.u(8, u64::from(base_q_idx));
    hdr.u(1, 0); // DeltaQYDc absent
    hdr.u(1, 0); // DeltaQUDc absent
    hdr.u(1, 0); // DeltaQUAc absent
    hdr.u(1, 0); // using_qmatrix = 0
    // segmentation_params()
    hdr.u(1, 0); // segmentation_enabled = 0
    // delta_q_params()
    if base_q_idx > 0 {
        hdr.u(1, 0); // delta_q_present = 0
    }
    // loop_filter_params()
    if !lossless {
        hdr.u(6, 0); // loop_filter_level[0] = 0
        hdr.u(6, 0); // loop_filter_level[1] = 0
        hdr.u(3, 0); // loop_filter_sharpness = 0
        hdr.u(1, 0); // loop_filter_delta_enabled = 0
    }
    // tx_mode()
    if !lossless {
        hdr.u(1, 0); // tx_mode_select = 0 -> TX_MODE_LARGEST
    }
    hdr.u(1, 1); // reduced_tx_set = 1
    hdr.byte_align_zero(); // byte_alignment() before tile_group_obu()
    if num_tiles > 1 {
        hdr.u(1, 0); // tile_start_and_end_present_flag = 0
        hdr.byte_align_zero();
    }
    let header_bytes = hdr.finish();

    let pw = grid.mi_cols * 4;
    let ph = grid.mi_rows * 4;
    let cw = pw / 2;
    let ch = ph / 2;
    let pad_y = pad_plane(&picture.y, picture.width, picture.height, pw, ph);
    let pad_u = pad_plane(&picture.u, picture.width / 2, picture.height / 2, cw, ch);
    let pad_v = pad_plane(&picture.v, picture.width / 2, picture.height / 2, cw, ch);
    let mut recon_y = vec![128u8; pw * ph];
    let mut recon_u = vec![128u8; cw * ch];
    let mut recon_v = vec![128u8; cw * ch];

    let mut payload = header_bytes;
    let mut tile_index = 0usize;
    for tr in 0..tile_rows {
        for tc in 0..tile_cols {
            let r0 = grid.row_starts[tr];
            let r1 = grid.row_starts[tr + 1];
            let c0 = grid.col_starts[tc];
            let c1 = grid.col_starts[tc + 1];

            let mut enc = Av1EcEnc::new();
            let mut cdfs = Av1TileCdfs::new(base_q_idx);
            let mut ctx = Av1TileEncodeCtx {
                pad_y: &pad_y,
                pad_u: &pad_u,
                pad_v: &pad_v,
                recon_y: &mut recon_y,
                recon_u: &mut recon_u,
                recon_v: &mut recon_v,
                pw,
                cw,
                mi_cols: grid.mi_cols,
                mi_rows: grid.mi_rows,
                tile_r0: r0,
                tile_c0: c0,
                base_q_idx,
                lossless,
                y_modes: vec![0u8; grid.mi_cols * grid.mi_rows],
                skips: vec![0u8; grid.mi_cols * grid.mi_rows],
                above_lvl: [
                    vec![0u8; grid.mi_cols],
                    vec![0u8; grid.mi_cols / 2],
                    vec![0u8; grid.mi_cols / 2],
                ],
                left_lvl: [
                    vec![0u8; grid.mi_rows],
                    vec![0u8; grid.mi_rows / 2],
                    vec![0u8; grid.mi_rows / 2],
                ],
                above_dc: [
                    vec![0u8; grid.mi_cols],
                    vec![0u8; grid.mi_cols / 2],
                    vec![0u8; grid.mi_cols / 2],
                ],
                left_dc: [
                    vec![0u8; grid.mi_rows],
                    vec![0u8; grid.mi_rows / 2],
                    vec![0u8; grid.mi_rows / 2],
                ],
            };
            let mut r = r0;
            while r < r1 {
                let mut c = c0;
                while c < c1 {
                    ctx.encode_partition(&mut enc, &mut cdfs, r, c, 4);
                    c += 16;
                }
                r += 16;
            }
            let tile_bytes = enc.finish();
            tile_index += 1;
            if tile_index < num_tiles {
                let sz_m1 = u32::try_from(tile_bytes.len().saturating_sub(1))
                    .map_err(|_| "AV1 tile exceeds 4-byte size limit".to_string())?;
                payload.extend_from_slice(&sz_m1.to_le_bytes());
            }
            payload.extend_from_slice(&tile_bytes);
        }
    }

    let frame = frame_obu(OBU_FRAME, &payload);
    Ok(Av1IntraEncode { sequence_header, frame })
}

/// Reconstruct a picture from its AV1 sequence header OBU and KEY_FRAME OBU.
pub fn decode_av1_intra(sequence_header: &[u8], frame: &[u8]) -> Result<DecodedPicture, String> {
    let header = parse_sequence_header(sequence_header)?;
    if header.profile != 0 || header.bit_depth != 8 || header.monochrome {
        return Err("only 8-bit 4:2:0 Main Profile AV1 frames are supported".to_string());
    }
    let width = header.width as usize;
    let height = header.height as usize;
    if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
        return Err("AV1 4:2:0 frame dimensions must be positive even integers".to_string());
    }

    let unit = split_obu(frame)?;
    if unit.header.unit_type != OBU_FRAME {
        return Err("the unit is not an AV1 frame OBU".to_string());
    }
    let mut bits = Bits::new(unit.payload);
    if bits.u(1)? != 0 {
        return Err("show_existing_frame is not supported in intra decode".to_string());
    }
    if bits.u(2)? != 0 {
        return Err("the AV1 frame is not a key frame".to_string());
    }
    if bits.u(1)? != 1 {
        return Err("the AV1 key frame is not marked show_frame".to_string());
    }
    if bits.u(1)? != 0 {
        return Err("AV1 intra decoder expects CDF updates enabled".to_string());
    }
    if bits.u(1)? != 0 {
        return Err("AV1 frame_size_override_flag is not supported".to_string());
    }
    if bits.u(1)? != 0 {
        return Err("AV1 separate render_size is not supported".to_string());
    }
    let _disable_frame_end_update_cdf = bits.u(1)?;

    // tile_info()
    let grid = av1_tile_grid(width, height);
    let tile_cols = grid.col_starts.len() - 1;
    let tile_rows = grid.row_starts.len() - 1;
    let num_tiles = tile_cols * tile_rows;
    if bits.u(1)? != 1 {
        return Err("AV1 non-uniform tile spacing is not supported".to_string());
    }
    let mut tile_cols_log2 = grid.tile_cols_log2;
    while tile_cols_log2 < grid.max_log2_tile_cols {
        if bits.u(1)? == 1 {
            tile_cols_log2 += 1;
        } else {
            break;
        }
    }
    let mut tile_rows_log2 = grid.tile_rows_log2;
    while tile_rows_log2 < grid.max_log2_tile_rows {
        if bits.u(1)? == 1 {
            tile_rows_log2 += 1;
        } else {
            break;
        }
    }
    if tile_cols_log2 != grid.tile_cols_log2 || tile_rows_log2 != grid.tile_rows_log2 {
        return Err("AV1 tile grid layout differs from expected default spacing".to_string());
    }
    let tile_size_bytes = if tile_cols_log2 > 0 || tile_rows_log2 > 0 {
        let _ctx_tile = bits.u(tile_rows_log2 + tile_cols_log2)?;
        bits.u(2)? as usize + 1
    } else {
        0
    };

    // quantization_params()
    let base_q_idx = bits.u(8)? as u8;
    if bits.u(1)? != 0 || bits.u(1)? != 0 || bits.u(1)? != 0 {
        return Err("AV1 non-zero delta_q is not supported".to_string());
    }
    if bits.u(1)? != 0 {
        return Err("AV1 quantisation matrices are not supported".to_string());
    }
    // segmentation_params()
    if bits.u(1)? != 0 {
        return Err("AV1 segmentation is not supported".to_string());
    }
    // delta_q_params()
    if base_q_idx > 0 && bits.u(1)? != 0 {
        return Err("AV1 block-level delta_q is not supported".to_string());
    }
    let lossless = base_q_idx == 0;
    // loop_filter_params()
    if !lossless {
        let lf0 = bits.u(6)?;
        let lf1 = bits.u(6)?;
        if lf0 != 0 || lf1 != 0 {
            return Err("AV1 non-zero loop filter is not supported".to_string());
        }
        let _sharpness = bits.u(3)?;
        if bits.u(1)? != 0 {
            return Err("AV1 loop filter delta is not supported".to_string());
        }
    }
    // tx_mode()
    if !lossless && bits.u(1)? != 0 {
        return Err("AV1 TX_MODE_SELECT is not supported".to_string());
    }
    if bits.u(1)? != 1 {
        return Err("AV1 intra decoder expects reduced_tx_set".to_string());
    }
    // byte_alignment()
    while bits.position % 8 != 0 {
        if bits.u(1)? != 0 {
            return Err("AV1 frame header alignment padding is non-zero".to_string());
        }
    }
    if num_tiles > 1 {
        if bits.u(1)? != 0 {
            return Err("AV1 partial tile group is not supported".to_string());
        }
        while bits.position % 8 != 0 {
            if bits.u(1)? != 0 {
                return Err("AV1 tile group alignment padding is non-zero".to_string());
            }
        }
    }

    let mut offset = bits.position / 8;
    let pw = grid.mi_cols * 4;
    let ph = grid.mi_rows * 4;
    let cw = pw / 2;
    let ch = ph / 2;
    let mut recon_y = vec![128u8; pw * ph];
    let mut recon_u = vec![128u8; cw * ch];
    let mut recon_v = vec![128u8; cw * ch];

    let mut tile_index = 0usize;
    for tr in 0..tile_rows {
        for tc in 0..tile_cols {
            tile_index += 1;
            let tile_slice = if tile_index < num_tiles {
                if offset + tile_size_bytes > unit.payload.len() {
                    return Err("AV1 tile size prefix is truncated".to_string());
                }
                let mut sz = 0usize;
                for i in 0..tile_size_bytes {
                    sz |= usize::from(unit.payload[offset + i]) << (8 * i);
                }
                offset += tile_size_bytes;
                let tile_len = sz + 1;
                if offset + tile_len > unit.payload.len() {
                    return Err("AV1 tile data is truncated".to_string());
                }
                let slice = &unit.payload[offset..offset + tile_len];
                offset += tile_len;
                slice
            } else {
                unit.payload
                    .get(offset..)
                    .ok_or_else(|| "AV1 final tile data is missing".to_string())?
            };

            let r0 = grid.row_starts[tr];
            let r1 = grid.row_starts[tr + 1];
            let c0 = grid.col_starts[tc];
            let c1 = grid.col_starts[tc + 1];

            let mut dec = Av1EcDec::new(tile_slice)?;
            let mut cdfs = Av1TileCdfs::new(base_q_idx);
            let mut ctx = Av1TileDecodeCtx {
                recon_y: &mut recon_y,
                recon_u: &mut recon_u,
                recon_v: &mut recon_v,
                pw,
                cw,
                mi_cols: grid.mi_cols,
                mi_rows: grid.mi_rows,
                tile_r0: r0,
                tile_c0: c0,
                base_q_idx,
                lossless,
                y_modes: vec![0u8; grid.mi_cols * grid.mi_rows],
                skips: vec![0u8; grid.mi_cols * grid.mi_rows],
                above_lvl: [
                    vec![0u8; grid.mi_cols],
                    vec![0u8; grid.mi_cols / 2],
                    vec![0u8; grid.mi_cols / 2],
                ],
                left_lvl: [
                    vec![0u8; grid.mi_rows],
                    vec![0u8; grid.mi_rows / 2],
                    vec![0u8; grid.mi_rows / 2],
                ],
                above_dc: [
                    vec![0u8; grid.mi_cols],
                    vec![0u8; grid.mi_cols / 2],
                    vec![0u8; grid.mi_cols / 2],
                ],
                left_dc: [
                    vec![0u8; grid.mi_rows],
                    vec![0u8; grid.mi_rows / 2],
                    vec![0u8; grid.mi_rows / 2],
                ],
            };
            let mut r = r0;
            while r < r1 {
                let mut c = c0;
                while c < c1 {
                    ctx.decode_partition(&mut dec, &mut cdfs, r, c, 4)?;
                    c += 16;
                }
                r += 16;
            }
            dec.exit_check()?;
        }
    }

    let y = crop_plane(&recon_y, pw, 0, 0, width, height);
    let u = crop_plane(&recon_u, cw, 0, 0, width / 2, height / 2);
    let v = crop_plane(&recon_v, cw, 0, 0, width / 2, height / 2);
    Ok(DecodedPicture { width, height, y, u, v })
}

/// Decode one AV1 container sample containing raw OBUs (ISOBMFF `av01` /
/// Matroska `V_AV1` temporal unit, without a four-byte length prefix).
///
/// Uses an in-band sequence header OBU when the sample carries one, falling
/// back to the sequence header OBU in `config_obus` from `av1C`.
pub fn decode_av1_sample(config_obus: &[u8], sample: &[u8]) -> Result<DecodedPicture, String> {
    if sample.is_empty() {
        return Err("the AV1 sample is empty".to_string());
    }
    let mut seq_obu: Option<&[u8]> = None;
    let mut cfg_pos = 0usize;
    while cfg_pos < config_obus.len() {
        let unit = split_obu(&config_obus[cfg_pos..])?;
        if unit.header.unit_type == OBU_SEQUENCE_HEADER {
            seq_obu = Some(&config_obus[cfg_pos..cfg_pos + unit.length]);
            break;
        }
        cfg_pos += unit.length;
    }

    let mut frame_obu: Option<&[u8]> = None;
    let mut pos = 0usize;
    while pos < sample.len() {
        let unit = split_obu(&sample[pos..])?;
        let slice = &sample[pos..pos + unit.length];
        match unit.header.unit_type {
            OBU_SEQUENCE_HEADER => seq_obu = Some(slice),
            OBU_FRAME => {
                if frame_obu.is_some() {
                    return Err("the AV1 sample carries more than one frame unit".to_string());
                }
                frame_obu = Some(slice);
            }
            2 | OBU_METADATA | 15 => {}
            other => {
                return Err(format!("unsupported AV1 unit type {other} inside sample"));
            }
        }
        pos += unit.length;
    }
    let seq = seq_obu.ok_or_else(|| "the AV1 stream carries no sequence header".to_string())?;
    let frame = frame_obu.ok_or_else(|| "the AV1 sample carries no frame unit".to_string())?;
    decode_av1_intra(seq, frame)
}

/// Decode HEVC container samples (`hvc1`/`hev1` in MP4 or `V_MPEGH/ISO/HEVC` in
/// Matroska) carrying length-prefixed NAL units against an `hvcC` record.
pub fn decode_hevc_hvcc_samples(
    hvcc: &[u8],
    samples: &[Vec<u8>],
) -> Result<(usize, usize, Vec<DecodedPicture>), String> {
    let configuration = parse_hvcc(hvcc)?;
    let length_size = usize::from(configuration.nal_length_size);
    if !matches!(length_size, 1 | 2 | 4) {
        return Err(format!("unsupported HEVC NAL length size {length_size}"));
    }
    let mut parameter_sets: [Option<&Vec<u8>>; 3] = [None, None, None];
    for array in &configuration.arrays {
        let slot = match array.unit_type {
            VIDEO_PARAMETER_SET => 0,
            SEQUENCE_PARAMETER_SET => 1,
            PICTURE_PARAMETER_SET => 2,
            _ => continue,
        };
        let first = array
            .units
            .first()
            .ok_or("The decoder configuration record carries an empty parameter set array")?;
        parameter_sets[slot] = Some(first);
    }
    let [Some(vps), Some(sps), Some(pps)] = parameter_sets else {
        return Err("The decoder configuration record carries no parameter sets".to_string());
    };
    let mut pictures = Vec::with_capacity(samples.len());
    let mut shape: Option<(usize, usize)> = None;
    for sample in samples {
        let mut pos = 0usize;
        let mut slice_nal: Option<&[u8]> = None;
        while pos < sample.len() {
            let len_bytes = sample
                .get(pos..pos + length_size)
                .ok_or("The HEVC sample carries a truncated unit length")?;
            let length = len_bytes
                .iter()
                .fold(0usize, |acc, &b| (acc << 8) | usize::from(b));
            pos += length_size;
            let end = pos
                .checked_add(length)
                .ok_or("The HEVC unit length overflows")?;
            let nal = sample
                .get(pos..end)
                .ok_or("The HEVC sample carries a truncated NAL unit")?;
            pos = end;
            let hdr = parse_nal_header(nal)?;
            if matches!(hdr.unit_type, 19 | 20) {
                if slice_nal.is_some() {
                    return Err("The HEVC sample carries more than one slice unit".to_string());
                }
                slice_nal = Some(nal);
            }
        }
        let slice = slice_nal.ok_or("The HEVC sample carries no IDR slice unit")?;
        let picture = decode_hevc_intra(vps, sps, pps, slice)?;
        let dims = (picture.width, picture.height);
        if shape.is_some_and(|prev| prev != dims) {
            return Err("HEVC picture dimensions change within the stream".to_string());
        }
        shape = Some(dims);
        pictures.push(picture);
    }
    let (width, height) = shape.ok_or("The HEVC stream carries no pictures")?;
    Ok((width, height, pictures))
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
    fn a_non_multiple_of_eight_hevc_picture_round_trips_and_odd_is_refused() {
        let picture = coder_picture(34, 18);
        let coded = encode_hevc_intra(&picture, &HevcIntraKnobs::default()).expect("the picture codes");
        let decoded = decode_hevc_intra(
            &coded.video_parameter_set,
            &coded.sequence_parameter_set,
            &coded.picture_parameter_set,
            &coded.slice,
        )
        .expect("the slice decodes");
        assert_eq!(decoded.width, 34);
        assert_eq!(decoded.height, 18);
        let mse = coder_mse(&picture, &decoded);
        assert!(mse < 64.0, "the round trip drifts too far: {mse}");

        let odd = coder_picture(33, 17);
        assert!(encode_hevc_intra(&odd, &HevcIntraKnobs::default()).is_err());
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

    #[test]
    fn an_av1_non_multiple_of_eight_picture_round_trips_and_odd_is_refused() {
        let picture = coder_picture(34, 18);
        let coded =
            encode_av1_intra(&picture, &Av1IntraKnobs::default()).expect("the picture codes");
        let decoded =
            decode_av1_intra(&coded.sequence_header, &coded.frame).expect("the frame decodes");
        assert_eq!((decoded.width, decoded.height), (34, 18));
        let mse = coder_mse(&picture, &decoded);
        assert!(mse < 64.0, "non-multiple-of-eight AV1 drifted too far: {mse}");

        let odd = DecodedPicture {
            width: 33,
            height: 17,
            y: vec![128; 33 * 17],
            u: vec![128; 17 * 9],
            v: vec![128; 17 * 9],
        };
        assert!(
            encode_av1_intra(&odd, &Av1IntraKnobs::default()).is_err(),
            "odd 4:2:0 AV1 dimensions must be refused"
        );
    }

    #[test]
    fn an_av1_lossless_picture_round_trips_bit_exact() {
        let picture = coder_picture(32, 24);
        let mut knobs = Av1IntraKnobs::default();
        knobs.slice_qp = 0;
        let coded = encode_av1_intra(&picture, &knobs).expect("lossless AV1 codes");
        let decoded =
            decode_av1_intra(&coded.sequence_header, &coded.frame).expect("lossless AV1 decodes");
        assert_eq!(decoded.y, picture.y);
        assert_eq!(decoded.u, picture.u);
        assert_eq!(decoded.v, picture.v);
    }
}
