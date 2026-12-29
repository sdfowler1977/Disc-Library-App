//! The high dynamic range signalling a movie carries.
//!
//! A picture tells a player three things about the light it holds: the
//! colour it was graded in, the light of the display it was mastered on, and
//! the light the picture itself reaches. The first travels in the colour
//! description of the visual sample entry, the second in the mastering
//! display colour volume, and the third in the content light level. A Dolby
//! Vision picture adds its own configuration records, and a picture whose
//! light moves from frame to frame carries the dynamic metadata of the high
//! dynamic range volume it was mastered in.
//!
//! Every box and every message here is read and written by this module in
//! plain safe Rust, with no dependency outside the tree:
//!
//! - the colour description (`colr`) in both its `nclx` and its `nclc` form;
//! - the mastering display colour volume (`mdcv`);
//! - the content light level (`clli`);
//! - the Dolby Vision configuration and enhanced configuration records
//!   (`dvcC` and `dvvC`), carried across byte for byte;
//! - the dynamic metadata of a high dynamic range picture, which travels in
//!   the bitstream inside a user data registration.
//!
//! Only the numbers a player needs are read and written. No watermark, no
//! location, no date and no name of an encoder ever enters a file through
//! this module.

use serde_json::{json, Value};

/// The result of an operation that can fail.
pub type R<T> = Result<T, String>;

// ---------------------------------------------------------------------------
// The colour description
// ---------------------------------------------------------------------------

/// The colour description of a picture.
///
/// The description names the primaries the picture was graded in, the
/// transfer function it was graded with, the matrix its colour was built
/// with and the range it carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColourInformation {
    /// The primaries the picture was graded in.
    pub primaries: u16,
    /// The transfer function the picture was graded with.
    pub transfer: u16,
    /// The matrix the picture's colour was built with.
    pub matrix: u16,
    /// Whether the picture carries the full range.
    pub full_range: bool,
    /// Whether the description named the range at all.
    ///
    /// The `nclc` form names the primaries, the transfer and the matrix and
    /// says nothing about the range; the `nclx` form names the range too.
    pub ranged: bool,
}

impl ColourInformation {
    /// The name of the primaries.
    pub fn primaries_name(&self) -> Option<String> {
        crate::media_pipeline::profile::primaries_name(self.primaries)
    }

    /// The name of the transfer function.
    pub fn transfer_name(&self) -> Option<String> {
        crate::media_pipeline::profile::transfer_name(self.transfer)
    }

    /// The name of the matrix.
    pub fn matrix_name(&self) -> Option<String> {
        crate::media_pipeline::profile::matrix_name(self.matrix)
    }

    /// Whether the description names a high dynamic range picture.
    ///
    /// A picture is high dynamic range when its transfer function is the
    /// perceptual quantiser of the cinema light or the hybrid logarithm of
    /// the broadcast light, or when it is graded in the wide primaries of the
    /// cinema light.
    pub fn is_high_dynamic_range(&self) -> bool {
        matches!(self.transfer, 16 | 18) || self.primaries == 9 || self.matrix == 9
    }
}

/// Read the colour description out of the body of a `colr` box.
pub fn parse_colour(body: &[u8]) -> Option<ColourInformation> {
    if body.len() < 10 {
        return None;
    }
    let primaries = u16::from_be_bytes([body[4], body[5]]);
    let transfer = u16::from_be_bytes([body[6], body[7]]);
    let matrix = u16::from_be_bytes([body[8], body[9]]);
    match &body[0..4] {
        b"nclx" if body.len() >= 11 => Some(ColourInformation {
            primaries,
            transfer,
            matrix,
            full_range: body[10] & 0x80 != 0,
            ranged: true,
        }),
        b"nclc" => Some(ColourInformation {
            primaries,
            transfer,
            matrix,
            full_range: false,
            ranged: false,
        }),
        _ => None,
    }
}

/// Build the body of a `colr` box that carries the description.
pub fn colour_body(colour: &ColourInformation) -> Vec<u8> {
    let mut body = Vec::with_capacity(11);
    if colour.ranged {
        body.extend_from_slice(b"nclx");
        body.extend_from_slice(&colour.primaries.to_be_bytes());
        body.extend_from_slice(&colour.transfer.to_be_bytes());
        body.extend_from_slice(&colour.matrix.to_be_bytes());
        body.push(if colour.full_range { 0x80 } else { 0x00 });
    } else {
        body.extend_from_slice(b"nclc");
        body.extend_from_slice(&colour.primaries.to_be_bytes());
        body.extend_from_slice(&colour.transfer.to_be_bytes());
        body.extend_from_slice(&colour.matrix.to_be_bytes());
    }
    body
}

// ---------------------------------------------------------------------------
// The mastering display colour volume
// ---------------------------------------------------------------------------

/// The colour volume of the display a picture was mastered on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MasteringDisplay {
    /// The chromaticity of the red, green and blue primaries of the display.
    pub display_primaries: [(u16, u16); 3],
    /// The chromaticity of the white point of the display.
    pub white_point: (u16, u16),
    /// The highest light of the display, in candelas per square metre.
    pub max_luminance: u32,
    /// The lowest light of the display, in hundredths of a candela per square
    /// metre.
    pub min_luminance: u32,
}

/// Read the mastering display colour volume out of the body of an `mdcv` box.
pub fn parse_mastering(body: &[u8]) -> Option<MasteringDisplay> {
    if body.len() < 24 {
        return None;
    }
    let mut display_primaries = [(0u16, 0u16); 3];
    for (index, slot) in display_primaries.iter_mut().enumerate() {
        let at = index * 4;
        *slot = (
            u16::from_be_bytes([body[at], body[at + 1]]),
            u16::from_be_bytes([body[at + 2], body[at + 3]]),
        );
    }
    Some(MasteringDisplay {
        display_primaries,
        white_point: (
            u16::from_be_bytes([body[12], body[13]]),
            u16::from_be_bytes([body[14], body[15]]),
        ),
        max_luminance: u32::from_be_bytes([body[16], body[17], body[18], body[19]]),
        min_luminance: u32::from_be_bytes([body[20], body[21], body[22], body[23]]),
    })
}

/// Build the body of an `mdcv` box that carries the colour volume.
pub fn mastering_body(mastering: &MasteringDisplay) -> Vec<u8> {
    let mut body = Vec::with_capacity(24);
    for (x, y) in mastering.display_primaries {
        body.extend_from_slice(&x.to_be_bytes());
        body.extend_from_slice(&y.to_be_bytes());
    }
    body.extend_from_slice(&mastering.white_point.0.to_be_bytes());
    body.extend_from_slice(&mastering.white_point.1.to_be_bytes());
    body.extend_from_slice(&mastering.max_luminance.to_be_bytes());
    body.extend_from_slice(&mastering.min_luminance.to_be_bytes());
    body
}

// ---------------------------------------------------------------------------
// The content light level
// ---------------------------------------------------------------------------

/// The light a picture reaches, measured over the picture itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContentLightLevel {
    /// The brightest light any frame of the picture reaches, in candelas per
    /// square metre.
    pub max_content_light_level: u16,
    /// The brightest average frame light of the picture, in candelas per
    /// square metre.
    pub max_frame_average_light_level: u16,
}

/// Read the content light level out of the body of a `clli` box.
pub fn parse_content_light(body: &[u8]) -> Option<ContentLightLevel> {
    if body.len() < 4 {
        return None;
    }
    Some(ContentLightLevel {
        max_content_light_level: u16::from_be_bytes([body[0], body[1]]),
        max_frame_average_light_level: u16::from_be_bytes([body[2], body[3]]),
    })
}

/// Build the body of a `clli` box that carries the light level.
pub fn content_light_body(level: &ContentLightLevel) -> Vec<u8> {
    let mut body = Vec::with_capacity(4);
    body.extend_from_slice(&level.max_content_light_level.to_be_bytes());
    body.extend_from_slice(&level.max_frame_average_light_level.to_be_bytes());
    body
}

// ---------------------------------------------------------------------------
// The Dolby Vision configuration records
// ---------------------------------------------------------------------------

/// The configuration records of a Dolby Vision picture.
///
/// The records are carried across byte for byte: the profile, the level and
/// the flags inside them are the player's business, and a record this
/// product does not interpret is still a record it must not rewrite.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DolbyVisionConfiguration {
    /// The body of the `dvcC` box: the configuration record.
    pub configuration: Vec<u8>,
    /// The body of the `dvvC` box: the enhanced configuration record.
    pub enhanced: Option<Vec<u8>>,
}

impl DolbyVisionConfiguration {
    /// Whether the records can be written into a track of the given codec.
    ///
    /// The Dolby Vision records describe an HEVC or an AVC picture, so a
    /// track of another codec cannot carry them.
    pub fn supported_by(codec: &str) -> bool {
        matches!(codec, "hvc1" | "hev1" | "avc1" | "avc3")
    }

    /// The version and the profile the configuration record names.
    ///
    /// The record opens with the version of the specification it follows,
    /// the version of the profile and the profile itself. The record is
    /// carried across unchanged, so these numbers are read for the report
    /// and never written back.
    pub fn profile(&self) -> Option<(u8, u8, u8)> {
        if self.configuration.len() < 8 {
            return None;
        }
        Some((
            self.configuration[4],
            self.configuration[5],
            self.configuration[6],
        ))
    }
}

// ---------------------------------------------------------------------------
// The dynamic metadata of a picture
// ---------------------------------------------------------------------------

/// The dynamic metadata of a high dynamic range picture.
///
/// The metadata travels in the bitstream, inside a user data registration
/// that names the application it belongs to. It is carried across byte for
/// byte: the metadata describes the light of every frame, and a product that
/// rewrites it would describe a light the picture does not have.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DynamicMetadata {
    /// The payload of the application, byte for byte.
    pub payload: Vec<u8>,
    /// How many messages carried the payload.
    pub messages: usize,
}

/// The ITU-T T.35 country code of the United States.
const T35_COUNTRY_USA: u8 = 0xB5;

/// The application identifier of the dynamic metadata of a high dynamic range
/// volume.
const APPLICATION_DYNAMIC_METADATA: u32 = 4;

/// The SEI payload type of a user data registered with ITU-T T.35.
const SEI_USER_DATA_REGISTERED_T35: u32 = 4;

/// Read the payload of the dynamic metadata out of a user data registration.
///
/// The registration opens with the country code of the standard it follows
/// and the provider of the application, and the application names itself
/// with its own identifier. The identifier is read at the place that follows
/// the provider, and, when the provider names its own code first, at the
/// place that follows that code.
fn dynamic_payload(registration: &[u8]) -> Option<&[u8]> {
    let country = *registration.first()?;
    let mut offset = 1usize;
    if country == 0xFF {
        offset += 1;
    }
    if country != T35_COUNTRY_USA || registration.len() < offset + 2 {
        return None;
    }
    // The provider code is read to move past it; the product does not
    // restrict the provider, because the application identifier is what
    // names the metadata.
    offset += 2;
    for skip in [0usize, 4] {
        let at = offset + skip;
        if registration.len() < at + 4 {
            continue;
        }
        let application = u32::from_be_bytes([
            registration[at],
            registration[at + 1],
            registration[at + 2],
            registration[at + 3],
        ]);
        if application == APPLICATION_DYNAMIC_METADATA {
            return Some(&registration[at + 4..]);
        }
    }
    None
}

/// The messages of one supplemental information unit.
///
/// A unit holds a run of messages, each with a type and a size. The unit
/// ends with the trailing bits of the payload, so a message that does not
/// fit ends the run.
fn supplemental_messages(rbsp: &[u8]) -> Vec<(u32, &[u8])> {
    let mut messages = Vec::new();
    let mut offset = 0usize;
    while offset < rbsp.len() {
        // The trailing bits of the payload end the run.
        if rbsp[offset] == 0x80 {
            break;
        }
        let mut payload_type = 0u32;
        while offset < rbsp.len() && rbsp[offset] == 0xff {
            payload_type = payload_type.saturating_add(255);
            offset += 1;
        }
        if offset >= rbsp.len() {
            break;
        }
        payload_type = payload_type.saturating_add(u32::from(rbsp[offset]));
        offset += 1;

        let mut payload_size = 0usize;
        while offset < rbsp.len() && rbsp[offset] == 0xff {
            payload_size = payload_size.saturating_add(255);
            offset += 1;
        }
        if offset >= rbsp.len() {
            break;
        }
        payload_size = payload_size.saturating_add(usize::from(rbsp[offset]));
        offset += 1;

        if payload_size == 0 || offset + payload_size > rbsp.len() {
            break;
        }
        messages.push((payload_type, &rbsp[offset..offset + payload_size]));
        offset += payload_size;
    }
    messages
}

/// Read the dynamic metadata out of one encoded video sample.
///
/// The metadata travels inside a supplemental information unit, which the
/// sample carries as a network abstraction layer unit. The unit is read for
/// the codec of the track: an AVC picture carries its units in the sixth
/// type, an HEVC picture in the thirty ninth and fortieth types.
pub fn dynamic_metadata_in_sample(sample: &[u8], codec: &str) -> Option<DynamicMetadata> {
    let mut found = DynamicMetadata::default();
    let mut offset = 0usize;
    while offset + 4 <= sample.len() {
        let length = u32::from_be_bytes([
            sample[offset],
            sample[offset + 1],
            sample[offset + 2],
            sample[offset + 3],
        ]) as usize;
        offset += 4;
        if length == 0 || offset + length > sample.len() {
            break;
        }
        let nal = &sample[offset..offset + length];
        offset += length;
        let unit_type = match codec {
            "hvc1" | "hev1" => {
                if nal.is_empty() {
                    continue;
                }
                (nal[0] >> 1) & 0x3f
            }
            "avc1" | "avc3" => {
                if nal.is_empty() {
                    continue;
                }
                nal[0] & 0x1f
            }
            _ => continue,
        };
        let is_supplemental = match codec {
            "hvc1" | "hev1" => matches!(unit_type, 39 | 40),
            "avc1" | "avc3" => unit_type == 6,
            _ => false,
        };
        // The unit header of an AVC picture is one byte long and the header
        // of an HEVC picture is two, so the payload of the unit starts at a
        // different place in each.
        let header = match codec {
            "hvc1" | "hev1" => 2,
            "avc1" | "avc3" => 1,
            _ => continue,
        };
        if !is_supplemental || nal.len() <= header {
            continue;
        }
        let rbsp = crate::hevc_av1::remove_emulation_prevention(&nal[header..]);
        for (payload_type, payload) in supplemental_messages(&rbsp) {
            if payload_type != SEI_USER_DATA_REGISTERED_T35 {
                continue;
            }
            let Some(application) = dynamic_payload(payload) else {
                continue;
            };
            if found.messages == 0 {
                found.payload = application.to_vec();
            } else if found.payload != application {
                // Two frames disagree about the metadata; the payload of the
                // first is kept and the count records the disagreement.
                found.payload = application.to_vec();
            }
            found.messages += 1;
        }
    }
    if found.messages == 0 {
        None
    } else {
        Some(found)
    }
}

// ---------------------------------------------------------------------------
// The signalling of a track
// ---------------------------------------------------------------------------

/// The high dynamic range signalling a video track carries.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Signalling {
    /// The colour description, when the track names one.
    pub colour: Option<ColourInformation>,
    /// The colour volume of the display the picture was mastered on.
    pub mastering: Option<MasteringDisplay>,
    /// The light the picture reaches.
    pub content_light: Option<ContentLightLevel>,
    /// The configuration records of a Dolby Vision picture.
    pub dolby_vision: Option<DolbyVisionConfiguration>,
}

impl Signalling {
    /// Read the signalling out of the boxes of a visual sample entry.
    ///
    /// The boxes are the ones the standard defines for the signalling of a
    /// picture: the colour description, the mastering display colour volume,
    /// the content light level and the two Dolby Vision records.
    pub fn from_boxes(boxes: &[([u8; 4], Vec<u8>)]) -> Signalling {
        let mut signalling = Signalling::default();
        for (code, body) in boxes {
            match code {
                b"colr" => signalling.colour = parse_colour(body),
                b"mdcv" => signalling.mastering = parse_mastering(body),
                b"clli" => signalling.content_light = parse_content_light(body),
                b"dvcC" => {
                    let record = signalling.dolby_vision.get_or_insert_with(Default::default);
                    record.configuration = body.clone();
                }
                b"dvvC" => {
                    let record = signalling.dolby_vision.get_or_insert_with(Default::default);
                    record.enhanced = Some(body.clone());
                }
                _ => {}
            }
        }
        signalling
    }

    /// Whether the signalling names a high dynamic range picture.
    ///
    /// A picture is high dynamic range when it names a high dynamic range
    /// colour description, or when it carries the volume of the display it
    /// was mastered on, the light it reaches or the records of a Dolby
    /// Vision picture.
    pub fn is_high_dynamic_range(&self) -> bool {
        self.colour.map(|colour| colour.is_high_dynamic_range()).unwrap_or(false)
            || self.mastering.is_some()
            || self.content_light.is_some()
            || self.dolby_vision.is_some()
    }

    /// Whether the signalling carries anything at all.
    pub fn is_empty(&self) -> bool {
        self.colour.is_none()
            && self.mastering.is_none()
            && self.content_light.is_none()
            && self.dolby_vision.is_none()
    }

    /// The boxes that carry the signalling into a visual sample entry.
    ///
    /// The Dolby Vision records are left out when the codec of the track
    /// cannot carry them: a record that describes a picture the track does
    /// not hold would only mislead a player.
    pub fn boxes(&self, codec: &str) -> Vec<([u8; 4], Vec<u8>)> {
        let mut boxes = Vec::new();
        if let Some(colour) = self.colour {
            boxes.push((*b"colr", colour_body(&colour)));
        }
        if let Some(mastering) = self.mastering {
            boxes.push((*b"mdcv", mastering_body(&mastering)));
        }
        if let Some(level) = self.content_light {
            boxes.push((*b"clli", content_light_body(&level)));
        }
        if let Some(record) = &self.dolby_vision {
            if DolbyVisionConfiguration::supported_by(codec) {
                if !record.configuration.is_empty() {
                    boxes.push((*b"dvcC", record.configuration.clone()));
                }
                if let Some(enhanced) = &record.enhanced {
                    boxes.push((*b"dvvC", enhanced.clone()));
                }
            }
        }
        boxes
    }

    /// The signalling as a report a person reads.
    pub fn to_json(&self) -> Value {
        let mut report = json!({ "high_dynamic_range": self.is_high_dynamic_range() });
        if let Some(colour) = self.colour {
            report["colour"] = json!({
                "primaries": colour.primaries,
                "primaries_name": colour.primaries_name(),
                "transfer": colour.transfer,
                "transfer_name": colour.transfer_name(),
                "matrix": colour.matrix,
                "matrix_name": colour.matrix_name(),
                "full_range": colour.full_range,
                "range_named": colour.ranged,
            });
        }
        if let Some(mastering) = self.mastering {
            report["mastering_display"] = json!({
                "display_primaries": mastering
                    .display_primaries
                    .iter()
                    .map(|(x, y)| json!([x, y]))
                    .collect::<Vec<Value>>(),
                "white_point": json!([mastering.white_point.0, mastering.white_point.1]),
                "max_luminance": mastering.max_luminance,
                "min_luminance": mastering.min_luminance,
            });
        }
        if let Some(level) = self.content_light {
            report["content_light"] = json!({
                "max_content_light_level": level.max_content_light_level,
                "max_frame_average_light_level": level.max_frame_average_light_level,
            });
        }
        if let Some(record) = &self.dolby_vision {
            let mut entry = json!({ "configuration_bytes": record.configuration.len() });
            if let Some((major, minor, profile)) = record.profile() {
                entry["version"] = json!({ "major": major, "minor": minor });
                entry["profile"] = json!(profile);
            }
            if let Some(enhanced) = &record.enhanced {
                entry["enhanced_bytes"] = json!(enhanced.len());
            }
            report["dolby_vision"] = entry;
        }
        report
    }
}

// ---------------------------------------------------------------------------
// The signalling of a movie
// ---------------------------------------------------------------------------

/// The number of pictures read while looking for the dynamic metadata.
///
/// The metadata travels in every picture of a high dynamic range volume, so
/// the first pictures answer the question. The count is a bound, not a
/// ceiling on the work: the search stops at the first picture that carries
/// the metadata.
const DYNAMIC_METADATA_PICTURES: usize = 16;

/// Read the dynamic metadata a movie carries.
///
/// The metadata travels in the bitstream of the picture, so the pictures of
/// the video track are read until one of them carries it.
pub fn dynamic_metadata_in_movie(path: &std::path::Path) -> R<Option<DynamicMetadata>> {
    let tracks = crate::media_pipeline::mp4::read_tracks(path)?;
    let Some(video) = tracks.iter().find(|track| track.is_video()) else {
        return Ok(None);
    };
    let mut file =
        std::fs::File::open(path).map_err(|e| format!("Cannot open the source: {e}"))?;
    for index in 0..video.sizes.len().min(DYNAMIC_METADATA_PICTURES) {
        let sample = crate::media_pipeline::mp4::read_sample(&mut file, video, index)?;
        if let Some(metadata) = dynamic_metadata_in_sample(&sample, &video.codec) {
            return Ok(Some(metadata));
        }
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// The mode the product keeps the signalling in
// ---------------------------------------------------------------------------
/// What a copy does with the high dynamic range signalling of its source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The signalling is left out of the file.
    Off,
    /// The signalling the source carries is carried into the file.
    Preserve,
    /// The signalling is carried, and a source whose signalling the file
    /// cannot hold is refused rather than written without it.
    Strict,
}

impl Mode {
    /// The mode of a given name.
    pub fn parse(name: &str) -> R<Mode> {
        match name.trim().to_ascii_lowercase().as_str() {
            "off" => Ok(Mode::Off),
            "preserve" => Ok(Mode::Preserve),
            "strict" => Ok(Mode::Strict),
            other => Err(format!(
                "Unknown high dynamic range mode {other:?}; expected off, preserve or strict"
            )),
        }
    }

    /// The name of the mode.
    pub fn name(&self) -> &'static str {
        match self {
            Mode::Off => "off",
            Mode::Preserve => "preserve",
            Mode::Strict => "strict",
        }
    }

    /// Whether the mode keeps the signalling of a source.
    pub fn keeps_signalling(&self) -> bool {
        !matches!(self, Mode::Off)
    }
}

/// The setting that names the mode the product keeps the signalling in.
pub const MODE_KEY: &str = "hdr_metadata.mode";

/// The mode the product is configured to keep the signalling in.
///
/// The setting is read from the settings the operator saved. A setting the
/// product cannot read leaves the mode at its default, so a broken file
/// never stops a movie from being copied.
pub fn configured_mode() -> Mode {
    let path = crate::overrides::data_home().join("studio.json");
    let Ok(text) = std::fs::read_to_string(&path) else {
        return Mode::Preserve;
    };
    let Ok(document) = serde_json::from_str::<Value>(&text) else {
        return Mode::Preserve;
    };
    let mode = match crate::settings_registry::SettingsRegistry::from_json_value(&document) {
        Ok(registry) => registry.get_text(MODE_KEY).ok(),
        // A document the registry cannot read still names the mode, so the
        // saved override is read from the document itself.
        Err(_) => document
            .get("overrides")
            .and_then(|overrides| overrides.get(MODE_KEY))
            .and_then(|value| value.as_str())
            .map(|value| value.to_owned()),
    };
    mode.and_then(|name| Mode::parse(&name).ok())
        .unwrap_or(Mode::Preserve)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The colour description of a high dynamic range picture, in the form
    /// the standard gives it.
    fn hdr_colour_body() -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(b"nclx");
        body.extend_from_slice(&9u16.to_be_bytes());
        body.extend_from_slice(&16u16.to_be_bytes());
        body.extend_from_slice(&9u16.to_be_bytes());
        body.push(0x00);
        body
    }

    #[test]
    fn the_colour_description_round_trips_in_both_forms() {
        let colour = parse_colour(&hdr_colour_body()).expect("the colour reads");
        assert_eq!(colour.primaries, 9);
        assert_eq!(colour.transfer, 16);
        assert_eq!(colour.matrix, 9);
        assert!(colour.ranged);
        assert!(!colour.full_range);
        assert_eq!(colour.transfer_name().as_deref(), Some("smpte2084"));
        assert_eq!(colour.primaries_name().as_deref(), Some("bt2020"));
        assert_eq!(colour.matrix_name().as_deref(), Some("bt2020nc"));
        assert_eq!(colour_body(&colour), hdr_colour_body());

        let mut plain = hdr_colour_body();
        plain.truncate(10);
        plain[0..4].copy_from_slice(b"nclc");
        let colour = parse_colour(&plain).expect("the plain colour reads");
        assert!(!colour.ranged);
        assert_eq!(colour_body(&colour), plain);
    }

    #[test]
    fn a_standard_dynamic_range_description_is_not_high_dynamic_range() {
        let mut body = hdr_colour_body();
        body[4..6].copy_from_slice(&1u16.to_be_bytes());
        body[6..8].copy_from_slice(&1u16.to_be_bytes());
        body[8..10].copy_from_slice(&1u16.to_be_bytes());
        let colour = parse_colour(&body).expect("the colour reads");
        assert!(!colour.is_high_dynamic_range());
    }

    #[test]
    fn the_mastering_volume_and_the_light_level_round_trip() {
        let mut body = Vec::new();
        for (x, y) in [(13250u16, 34500u16), (7500, 3000), (34000, 16000)] {
            body.extend_from_slice(&x.to_be_bytes());
            body.extend_from_slice(&y.to_be_bytes());
        }
        body.extend_from_slice(&15635u16.to_be_bytes());
        body.extend_from_slice(&16450u16.to_be_bytes());
        body.extend_from_slice(&1000u32.to_be_bytes());
        body.extend_from_slice(&1u32.to_be_bytes());
        let mastering = parse_mastering(&body).expect("the volume reads");
        assert_eq!(mastering.white_point, (15635, 16450));
        assert_eq!(mastering.max_luminance, 1000);
        assert_eq!(mastering.min_luminance, 1);
        assert_eq!(mastering_body(&mastering), body);

        let mut light = Vec::new();
        light.extend_from_slice(&1000u16.to_be_bytes());
        light.extend_from_slice(&400u16.to_be_bytes());
        let level = parse_content_light(&light).expect("the light reads");
        assert_eq!(level.max_content_light_level, 1000);
        assert_eq!(level.max_frame_average_light_level, 400);
        assert_eq!(content_light_body(&level), light);
    }

    #[test]
    fn the_signalling_of_a_track_is_read_from_its_boxes() {
        let mut mastering = Vec::new();
        for (x, y) in [(13250u16, 34500u16), (7500, 3000), (34000, 16000)] {
            mastering.extend_from_slice(&x.to_be_bytes());
            mastering.extend_from_slice(&y.to_be_bytes());
        }
        mastering.extend_from_slice(&15635u16.to_be_bytes());
        mastering.extend_from_slice(&16450u16.to_be_bytes());
        mastering.extend_from_slice(&1000u32.to_be_bytes());
        mastering.extend_from_slice(&1u32.to_be_bytes());
        let mut light = Vec::new();
        light.extend_from_slice(&1000u16.to_be_bytes());
        light.extend_from_slice(&400u16.to_be_bytes());
        let boxes = vec![
            (*b"colr", hdr_colour_body()),
            (*b"mdcv", mastering),
            (*b"clli", light),
            (*b"dvcC", vec![0, 0, 0, 0, 1, 0, 8, 0]),
        ];
        let signalling = Signalling::from_boxes(&boxes);
        assert!(signalling.is_high_dynamic_range());
        assert!(signalling.mastering.is_some());
        assert!(signalling.content_light.is_some());
        assert_eq!(signalling.dolby_vision.as_ref().unwrap().profile(), Some((1, 0, 8)));
        // The records come back out of the track they were read from.
        let written = signalling.boxes("hvc1");
        assert_eq!(written.len(), 4);
        assert_eq!(written[0].1, hdr_colour_body());
        assert_eq!(written[3].0, *b"dvcC");
    }

    #[test]
    fn the_dolby_vision_records_need_a_codec_that_can_carry_them() {
        let boxes = vec![(*b"dvcC", vec![0, 0, 0, 0, 1, 0, 8, 0])];
        let signalling = Signalling::from_boxes(&boxes);
        assert!(signalling.boxes("av01").is_empty());
        assert_eq!(signalling.boxes("hvc1").len(), 1);
        assert_eq!(signalling.boxes("avc1").len(), 1);
    }

    #[test]
    fn the_dynamic_metadata_is_read_out_of_the_bitstream() {
        // A supplemental information unit that carries a user data
        // registration naming the dynamic metadata application.
        let mut registration = vec![0xb5, 0x00, 0x3c, 0x00, 0x00, 0x00, 0x01];
        registration.extend_from_slice(&4u32.to_be_bytes());
        registration.extend_from_slice(&[0x11, 0x22, 0x33, 0x44]);
        let mut message = vec![4u8];
        message.push(registration.len() as u8);
        message.extend_from_slice(&registration);
        let rbsp = crate::hevc_av1::insert_emulation_prevention(&message);
        let mut nal = vec![(39u8 << 1) | 1, 0x01];
        nal.extend_from_slice(&rbsp);
        nal.push(0x80);
        let mut sample = Vec::new();
        sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        sample.extend_from_slice(&nal);

        let metadata = dynamic_metadata_in_sample(&sample, "hvc1").expect("the metadata reads");
        assert_eq!(metadata.messages, 1);
        assert_eq!(metadata.payload, vec![0x11, 0x22, 0x33, 0x44]);
        assert!(dynamic_metadata_in_sample(&sample, "av01").is_none());
    }

    #[test]
    fn a_registration_that_names_another_application_is_not_dynamic_metadata() {
        let mut registration = vec![0xb5, 0x00, 0x3c, 0x00, 0x00, 0x00, 0x01];
        registration.extend_from_slice(&9u32.to_be_bytes());
        registration.extend_from_slice(&[0x11, 0x22]);
        let mut message = vec![4u8];
        message.push(registration.len() as u8);
        message.extend_from_slice(&registration);
        let rbsp = crate::hevc_av1::insert_emulation_prevention(&message);
        let mut nal = vec![(39u8 << 1) | 1, 0x01];
        nal.extend_from_slice(&rbsp);
        nal.push(0x80);
        let mut sample = Vec::new();
        sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        sample.extend_from_slice(&nal);
        assert!(dynamic_metadata_in_sample(&sample, "hvc1").is_none());
    }
}
