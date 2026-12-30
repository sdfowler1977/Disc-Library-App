//! The high dynamic range signalling a movie carries.
//!
//! A picture tells a player three things about the light it holds: the
//! colour it was graded in, the light of the display it was mastered on, and
//! the light the picture itself reaches. The first travels in the colour
//! description of the visual sample entry, the second in the mastering
//! display colour volume, and the third in the content light level. A
//! dual-layer high dynamic range picture adds its own configuration records,
//! and a picture whose light moves from frame to frame carries the dynamic
//! metadata of the high dynamic range volume it was mastered in.
//!
//! Every box and every message here is read and written by this module in
//! plain safe Rust, with no dependency outside the tree:
//!
//! - the colour description (`colr`) in both its `nclx` and its `nclc` form;
//! - the mastering display colour volume (`mdcv`);
//! - the content light level (`clli`);
//! - the HDR configuration and extension configuration records (`dvcC` and
//!   `dvvC`), carried across byte for byte;
//! - the dynamic metadata of a high dynamic range picture, which travels in
//!   the bitstream inside a standard ITU-T T.35 user data registration
//!   (SMPTE ST 2094-40).
//!
//! Only the numbers a player needs are read and written. No watermark, no
//! location, no date and no name of an encoder ever enters a file through
//! this module.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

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
    /// A picture is high dynamic range when its transfer function is an HDR
    /// transfer characteristic: the perceptual quantiser (PQ, ITU-T H.273
    /// code 16) or hybrid log-gamma (HLG, ITU-T H.273 code 18). Wide-gamut
    /// primaries or matrix coefficients (such as BT.2020 code 9 with SDR
    /// transfer 14 or 15 per ITU-T H.Sup19 §7.2.4) do not by themselves make
    /// a picture high dynamic range.
    pub fn is_high_dynamic_range(&self) -> bool {
        matches!(self.transfer, 16 | 18)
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
    /// The highest light of the display, in units of 0.0001 cd/m²
    /// (ten-thousandths of a candela per square metre, per ITU-T H.274 §8.9.2).
    pub max_luminance: u32,
    /// The lowest light of the display, in units of 0.0001 cd/m²
    /// (ten-thousandths of a candela per square metre, per ITU-T H.274 §8.9.2).
    pub min_luminance: u32,
}

/// Mastering display luminance raw code scale: 10,000 units per 1 cd/m²
/// (0.0001 cd/m² per unit, per ITU-T H.274 §8.9.2 / SMPTE ST 2086).
pub const MASTERING_LUMINANCE_UNITS_PER_CD_M2: u64 = 10_000;

/// Format a raw mastering display luminance value (in 0.0001 cd/m² units) as an
/// exact decimal candela-per-square-metre string without trailing fractional
/// zeroes.
pub fn format_mastering_luminance_cd_m2(raw_ten_thousandths: u64) -> String {
    let whole = raw_ten_thousandths / MASTERING_LUMINANCE_UNITS_PER_CD_M2;
    let frac = raw_ten_thousandths % MASTERING_LUMINANCE_UNITS_PER_CD_M2;
    if frac == 0 {
        format!("{whole}")
    } else {
        let mut frac_str = format!("{frac:04}");
        while frac_str.ends_with('0') {
            frac_str.pop();
        }
        format!("{whole}.{frac_str}")
    }
}

impl MasteringDisplay {
    /// The highest light of the display, in candelas per square metre (cd/m²).
    pub fn max_luminance_cd_m2(&self) -> f64 {
        f64::from(self.max_luminance) / MASTERING_LUMINANCE_UNITS_PER_CD_M2 as f64
    }

    /// The lowest light of the display, in candelas per square metre (cd/m²).
    pub fn min_luminance_cd_m2(&self) -> f64 {
        f64::from(self.min_luminance) / MASTERING_LUMINANCE_UNITS_PER_CD_M2 as f64
    }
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
// The HDR profile configuration records (`dvcC` / `dvvC`)
// ---------------------------------------------------------------------------

/// The ISO BMFF HDR configuration records of a video track (`dvcC` / `dvvC`).
///
/// The records are carried across byte for byte: the profile, the level and
/// the flags inside them are the player's business, and a record this
/// product does not interpret is still a record it must not rewrite.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HdrConfigurationRecord {
    /// The body of the `dvcC` box: the base configuration record.
    pub configuration: Vec<u8>,
    /// The body of the `dvvC` box: the extension configuration record.
    pub extension: Option<Vec<u8>>,
}

impl HdrConfigurationRecord {
    /// Whether the records can be written into a track of the given codec.
    ///
    /// These records describe an HEVC or an AVC picture, so a track of
    /// another codec cannot carry them.
    pub fn supported_by(codec: &str) -> bool {
        matches!(codec, "hvc1" | "hev1" | "avc1" | "avc3")
    }

    /// The version and the profile the configuration record names.
    ///
    /// The record is carried across unchanged, so these numbers are read for
    /// the report and never written back.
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
// The dynamic metadata of a picture (SMPTE ST 2094-40 over ITU-T T.35)
// ---------------------------------------------------------------------------

/// The dynamic metadata of a high dynamic range picture.
///
/// The metadata travels in the bitstream, inside a standard ITU-T T.35 user
/// data registration (SMPTE ST 2094-40 / ATSC A/341 / AOM metadata header).
/// It is carried across byte for byte: the metadata describes the light of
/// every frame, and a product that rewrites it would describe a light the
/// picture does not have.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DynamicMetadata {
    /// The 8-bit `application_version` of the first dynamic metadata message.
    pub application_version: u8,
    /// The payload of the first dynamic metadata message, byte for byte.
    pub payload: Vec<u8>,
    /// Total number of dynamic metadata messages found across scanned pictures.
    pub messages: usize,
    /// Number of pictures carrying at least one dynamic metadata message.
    pub pictures_with_metadata: usize,
    /// Zero-based index of the first picture carrying dynamic metadata.
    pub first_picture_index: usize,
    /// Deterministic SHA-256 digest over every dynamic metadata message
    /// `(picture_index, application_version, payload_len, payload)` in order.
    pub digest: [u8; 32],
}

/// The ITU-T T.35 country code of the United States (`0xB5`).
const T35_COUNTRY_USA: u8 = 0xB5;

/// The 16-bit ITU-T T.35 terminal provider code for SMPTE ST 2094-40 (`0x003C`).
const T35_TERMINAL_PROVIDER_ST2094_40: u16 = 0x003C;

/// The 16-bit ITU-T T.35 terminal provider-oriented code for SMPTE ST 2094-40 (`0x0001`).
const T35_PROVIDER_ORIENTED_ST2094_40: u16 = 0x0001;

/// The 8-bit `application_identifier` for SMPTE ST 2094-40 dynamic HDR metadata (`0x04`).
const APPLICATION_IDENTIFIER_ST2094_40: u8 = 0x04;

/// The SEI payload type of a user data registered with ITU-T T.35 (`4`).
const SEI_USER_DATA_REGISTERED_T35: u32 = 4;

/// The AV1 OBU type for `OBU_METADATA` (`5`).
const AV1_OBU_METADATA: u8 = 5;

/// The AV1 `metadata_type` for `METADATA_TYPE_ITUT_T35` (`4`).
const AV1_METADATA_TYPE_ITUT_T35: u64 = 4;

/// Parse a standard SMPTE ST 2094-40 ITU-T T.35 registration header and
/// return `(application_version, application_payload)`.
///
/// Standard wire layout (ATSC A/341 Amendment 2094-40 / CTA-861-G / AOM):
/// - byte 0: `itu_t_t35_country_code` = `0xB5` (8 bits)
/// - bytes 1..3: `itu_t_t35_terminal_provider_code` = `0x003C` (16 bits BE)
/// - bytes 3..5: `itu_t_t35_terminal_provider_oriented_code` = `0x0001` (16 bits BE)
/// - byte 5: `application_identifier` = `0x04` (8 bits)
/// - byte 6: `application_version` (8 bits, e.g. `0x00` or `0x01`)
/// - bytes 7..: ST 2094-40 dynamic metadata payload (non-empty)
fn dynamic_payload(registration: &[u8]) -> Option<(u8, &[u8])> {
    if registration.len() <= 7 {
        return None;
    }
    let country = registration[0];
    if country != T35_COUNTRY_USA {
        return None;
    }
    let terminal_provider = u16::from_be_bytes([registration[1], registration[2]]);
    if terminal_provider != T35_TERMINAL_PROVIDER_ST2094_40 {
        return None;
    }
    let provider_oriented = u16::from_be_bytes([registration[3], registration[4]]);
    if provider_oriented != T35_PROVIDER_ORIENTED_ST2094_40 {
        return None;
    }
    let application_identifier = registration[5];
    if application_identifier != APPLICATION_IDENTIFIER_ST2094_40 {
        return None;
    }
    let application_version = registration[6];
    Some((application_version, &registration[7..]))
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
        // The RBSP trailing bits (0x80 followed only by optional zero padding) end the run.
        if rbsp[offset] == 0x80 && rbsp[offset + 1..].iter().all(|&b| b == 0) {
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

/// Read an unsigned LEB128 integer as defined by the AV1 bitstream specification.
fn read_av1_leb128(data: &[u8], offset: &mut usize) -> Option<u64> {
    let mut value = 0u64;
    for i in 0..8 {
        let byte = *data.get(*offset)?;
        *offset += 1;
        value |= u64::from(byte & 0x7f) << (i * 7);
        if byte & 0x80 == 0 {
            return Some(value);
        }
    }
    None
}

/// Extract every standard ST 2094-40 dynamic metadata message from one
/// encoded video sample, invoking `visit(application_version, payload)`.
fn visit_sample_dynamic_messages(
    sample: &[u8],
    codec: &str,
    mut visit: impl FnMut(u8, &[u8]),
) {
    match codec {
        "hvc1" | "hev1" | "avc1" | "avc3" => {
            let is_hevc = matches!(codec, "hvc1" | "hev1");
            let header = if is_hevc { 2 } else { 1 };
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
                if nal.len() <= header {
                    continue;
                }
                let is_supplemental = if is_hevc {
                    let unit_type = (nal[0] >> 1) & 0x3f;
                    matches!(unit_type, 39 | 40)
                } else {
                    let unit_type = nal[0] & 0x1f;
                    unit_type == 6
                };
                if !is_supplemental {
                    continue;
                }
                let rbsp = crate::hevc_av1::remove_emulation_prevention(&nal[header..]);
                for (payload_type, payload) in supplemental_messages(&rbsp) {
                    if payload_type != SEI_USER_DATA_REGISTERED_T35 {
                        continue;
                    }
                    if let Some((version, application)) = dynamic_payload(payload) {
                        visit(version, application);
                    }
                }
            }
        }
        "av01" => {
            let mut offset = 0usize;
            while offset < sample.len() {
                let header = sample[offset];
                if header & 0x80 != 0 {
                    break;
                }
                let obu_type = (header >> 3) & 0x0f;
                let has_extension = (header >> 2) & 1 != 0;
                let has_size = (header >> 1) & 1 != 0;
                offset += 1;
                if has_extension {
                    if offset >= sample.len() {
                        break;
                    }
                    offset += 1;
                }
                let payload_len = if has_size {
                    let Some(sz) = read_av1_leb128(sample, &mut offset) else {
                        break;
                    };
                    let Ok(sz) = usize::try_from(sz) else {
                        break;
                    };
                    sz
                } else {
                    sample.len() - offset
                };
                if offset + payload_len > sample.len() {
                    break;
                }
                let obu_payload = &sample[offset..offset + payload_len];
                offset += payload_len;
                if obu_type == AV1_OBU_METADATA {
                    let mut meta_off = 0usize;
                    if let Some(meta_type) = read_av1_leb128(obu_payload, &mut meta_off) {
                        if meta_type == AV1_METADATA_TYPE_ITUT_T35 {
                            if let Some((version, application)) =
                                dynamic_payload(&obu_payload[meta_off..])
                            {
                                visit(version, application);
                            }
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

/// Read the dynamic metadata out of one encoded video sample.
///
/// The metadata travels inside a supplemental information unit for AVC
/// (unit type 6) and HEVC (unit types 39 and 40), or inside an AV1
/// `OBU_METADATA` unit (`METADATA_TYPE_ITUT_T35`).
pub fn dynamic_metadata_in_sample(sample: &[u8], codec: &str) -> Option<DynamicMetadata> {
    let mut found = DynamicMetadata::default();
    let mut hasher = Sha256::new();
    visit_sample_dynamic_messages(sample, codec, |version, application| {
        if found.messages == 0 {
            found.application_version = version;
            found.payload = application.to_vec();
            found.pictures_with_metadata = 1;
            found.first_picture_index = 0;
        }
        hasher.update(0u64.to_be_bytes());
        hasher.update([version]);
        hasher.update((application.len() as u64).to_be_bytes());
        hasher.update(application);
        found.messages += 1;
    });
    if found.messages == 0 {
        None
    } else {
        found.digest = hasher.finalize().into();
        Some(found)
    }
}

/// Remove standard SMPTE ST 2094-40 dynamic HDR metadata from one encoded video
/// sample while leaving all picture data and unrelated supplemental metadata
/// intact.
///
/// - For AVC (`avc1`/`avc3`) and HEVC (`hvc1`/`hev1`), ST 2094-40 ITU-T T.35
///   messages are removed from SEI NAL units. If an SEI NAL unit carries only
///   ST 2094-40 messages, the entire SEI NAL unit is omitted; if it also
///   carries other SEI messages (such as closed captions), only those other
///   messages are kept in a rebuilt SEI NAL unit.
/// - For AV1 (`av01`), `OBU_METADATA` units carrying `METADATA_TYPE_ITUT_T35`
///   with an ST 2094-40 registration header are omitted while all other OBUs
///   are copied byte-for-byte.
pub fn strip_dynamic_metadata_from_sample(sample: &[u8], codec: &str) -> Vec<u8> {
    match codec {
        "hvc1" | "hev1" | "avc1" | "avc3" => {
            let is_hevc = matches!(codec, "hvc1" | "hev1");
            let header = if is_hevc { 2 } else { 1 };
            let mut out = Vec::with_capacity(sample.len());
            let mut offset = 0usize;
            while offset + 4 <= sample.len() {
                let nal_start = offset;
                let length = u32::from_be_bytes([
                    sample[offset],
                    sample[offset + 1],
                    sample[offset + 2],
                    sample[offset + 3],
                ]) as usize;
                offset += 4;
                if length == 0 || offset + length > sample.len() {
                    out.extend_from_slice(&sample[nal_start..]);
                    return out;
                }
                let nal = &sample[offset..offset + length];
                offset += length;

                let is_supplemental = nal.len() > header
                    && if is_hevc {
                        let unit_type = (nal[0] >> 1) & 0x3f;
                        matches!(unit_type, 39 | 40)
                    } else {
                        let unit_type = nal[0] & 0x1f;
                        unit_type == 6
                    };

                if !is_supplemental {
                    out.extend_from_slice(&sample[nal_start..offset]);
                    continue;
                }

                let rbsp = crate::hevc_av1::remove_emulation_prevention(&nal[header..]);
                let messages = supplemental_messages(&rbsp);
                let mut removed_any = false;
                let mut kept = Vec::with_capacity(messages.len());
                for (payload_type, payload) in messages {
                    if payload_type == SEI_USER_DATA_REGISTERED_T35
                        && dynamic_payload(payload).is_some()
                    {
                        removed_any = true;
                    } else {
                        kept.push((payload_type, payload));
                    }
                }

                if !removed_any {
                    out.extend_from_slice(&sample[nal_start..offset]);
                    continue;
                }

                if kept.is_empty() {
                    continue;
                }

                let mut new_rbsp = Vec::new();
                for (payload_type, payload) in kept {
                    let mut pt = payload_type;
                    while pt >= 255 {
                        new_rbsp.push(0xff);
                        pt -= 255;
                    }
                    new_rbsp.push(pt as u8);

                    let mut ps = payload.len();
                    while ps >= 255 {
                        new_rbsp.push(0xff);
                        ps -= 255;
                    }
                    new_rbsp.push(ps as u8);
                    new_rbsp.extend_from_slice(payload);
                }
                new_rbsp.push(0x80);
                let ebsp = crate::hevc_av1::insert_emulation_prevention(&new_rbsp);
                let new_len = header + ebsp.len();
                out.extend_from_slice(&(new_len as u32).to_be_bytes());
                out.extend_from_slice(&nal[..header]);
                out.extend_from_slice(&ebsp);
            }
            if offset < sample.len() {
                out.extend_from_slice(&sample[offset..]);
            }
            out
        }
        "av01" => {
            let mut out = Vec::with_capacity(sample.len());
            let mut offset = 0usize;
            while offset < sample.len() {
                let obu_start = offset;
                let header = sample[offset];
                if header & 0x80 != 0 {
                    out.extend_from_slice(&sample[obu_start..]);
                    return out;
                }
                let obu_type = (header >> 3) & 0x0f;
                let has_extension = (header >> 2) & 1 != 0;
                let has_size = (header >> 1) & 1 != 0;
                offset += 1;
                if has_extension {
                    if offset >= sample.len() {
                        out.extend_from_slice(&sample[obu_start..]);
                        return out;
                    }
                    offset += 1;
                }
                let payload_len = if has_size {
                    let Some(sz) = read_av1_leb128(sample, &mut offset) else {
                        out.extend_from_slice(&sample[obu_start..]);
                        return out;
                    };
                    let Ok(sz) = usize::try_from(sz) else {
                        out.extend_from_slice(&sample[obu_start..]);
                        return out;
                    };
                    sz
                } else {
                    sample.len() - offset
                };
                if offset + payload_len > sample.len() {
                    out.extend_from_slice(&sample[obu_start..]);
                    return out;
                }
                let obu_payload = &sample[offset..offset + payload_len];
                offset += payload_len;

                let is_st2094_40 = if obu_type == AV1_OBU_METADATA {
                    let mut meta_off = 0usize;
                    read_av1_leb128(obu_payload, &mut meta_off)
                        .filter(|&meta_type| meta_type == AV1_METADATA_TYPE_ITUT_T35)
                        .and_then(|_| dynamic_payload(&obu_payload[meta_off..]))
                        .is_some()
                } else {
                    false
                };
                if !is_st2094_40 {
                    out.extend_from_slice(&sample[obu_start..offset]);
                }
            }
            out
        }
        _ => sample.to_vec(),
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
    /// The ISO BMFF HDR profile configuration records (`dvcC` / `dvvC`).
    pub hdr_configuration: Option<HdrConfigurationRecord>,
}

impl Signalling {
    /// Read the signalling out of the boxes of a visual sample entry.
    ///
    /// The boxes are the ones the standard defines for the signalling of a
    /// picture: the colour description, the mastering display colour volume,
    /// the content light level and the HDR configuration records.
    pub fn from_boxes(boxes: &[([u8; 4], Vec<u8>)]) -> Signalling {
        let mut signalling = Signalling::default();
        for (code, body) in boxes {
            match code {
                b"colr" => signalling.colour = parse_colour(body),
                b"mdcv" => signalling.mastering = parse_mastering(body),
                b"clli" => signalling.content_light = parse_content_light(body),
                b"dvcC" => {
                    let record = signalling
                        .hdr_configuration
                        .get_or_insert_with(Default::default);
                    record.configuration = body.clone();
                }
                b"dvvC" => {
                    let record = signalling
                        .hdr_configuration
                        .get_or_insert_with(Default::default);
                    record.extension = Some(body.clone());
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
    /// was mastered on, the light it reaches or HDR configuration records.
    pub fn is_high_dynamic_range(&self) -> bool {
        self.colour
            .map(|colour| colour.is_high_dynamic_range())
            .unwrap_or(false)
            || self.mastering.is_some()
            || self.content_light.is_some()
            || self.hdr_configuration.is_some()
    }

    /// Whether the signalling carries anything at all.
    pub fn is_empty(&self) -> bool {
        self.colour.is_none()
            && self.mastering.is_none()
            && self.content_light.is_none()
            && self.hdr_configuration.is_none()
    }

    /// The boxes that carry the signalling into a visual sample entry.
    ///
    /// The HDR configuration records are left out when the codec of the track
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
        if let Some(record) = &self.hdr_configuration {
            if HdrConfigurationRecord::supported_by(codec) {
                if !record.configuration.is_empty() {
                    boxes.push((*b"dvcC", record.configuration.clone()));
                }
                if let Some(extension) = &record.extension {
                    boxes.push((*b"dvvC", extension.clone()));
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
        if let Some(record) = &self.hdr_configuration {
            let mut entry = json!({ "configuration_bytes": record.configuration.len() });
            if let Some((major, minor, profile)) = record.profile() {
                entry["version"] = json!({ "major": major, "minor": minor });
                entry["profile"] = json!(profile);
            }
            if let Some(extension) = &record.extension {
                entry["extension_bytes"] = json!(extension.len());
            }
            report["hdr_configuration"] = entry;
        }
        report
    }
}

// ---------------------------------------------------------------------------
// The signalling of a movie
// ---------------------------------------------------------------------------

/// Read all dynamic metadata a movie carries across every video picture.
///
/// Every picture in the video track is scanned sequentially with a single
/// reusable buffer so dynamic metadata appearing anywhere in the stream is
/// found and fingerprinted without artificial sample limits.
pub fn dynamic_metadata_in_movie(path: &std::path::Path) -> R<Option<DynamicMetadata>> {
    let tracks = crate::media_pipeline::mp4::read_tracks(path)?;
    let Some(video) = tracks.iter().find(|track| track.is_video()) else {
        return Ok(None);
    };
    let mut file =
        std::fs::File::open(path).map_err(|e| format!("Cannot open the source: {e}"))?;
    let mut buffer = Vec::new();
    let mut found = DynamicMetadata::default();
    let mut hasher = Sha256::new();

    for index in 0..video.sizes.len() {
        crate::media_pipeline::mp4::read_sample_into(&mut file, video, index, &mut buffer)?;
        let mut saw_in_picture = false;
        visit_sample_dynamic_messages(&buffer, &video.codec, |version, application| {
            if found.messages == 0 {
                found.application_version = version;
                found.payload = application.to_vec();
                found.first_picture_index = index;
            }
            hasher.update((index as u64).to_be_bytes());
            hasher.update([version]);
            hasher.update((application.len() as u64).to_be_bytes());
            hasher.update(application);
            found.messages += 1;
            saw_in_picture = true;
        });
        if saw_in_picture {
            found.pictures_with_metadata += 1;
        }
    }

    if found.messages == 0 {
        Ok(None)
    } else {
        found.digest = hasher.finalize().into();
        Ok(Some(found))
    }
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

    /// Build a standard SMPTE ST 2094-40 ITU-T T.35 registration payload.
    fn standard_t35_registration(app_version: u8, payload: &[u8]) -> Vec<u8> {
        let mut registration = vec![
            0xB5, // itu_t_t35_country_code (USA)
            0x00, 0x3C, // itu_t_t35_terminal_provider_code (0x003C)
            0x00, 0x01, // itu_t_t35_terminal_provider_oriented_code (0x0001)
            0x04, // application_identifier (4)
            app_version, // application_version (8-bit)
        ];
        registration.extend_from_slice(payload);
        registration
    }

    /// Wrap a T.35 registration inside a length-prefixed HEVC prefix SEI sample.
    fn hevc_sei_sample(registration: &[u8]) -> Vec<u8> {
        let mut message = vec![4u8];
        let mut remaining = registration.len();
        while remaining >= 255 {
            message.push(0xff);
            remaining -= 255;
        }
        message.push(remaining as u8);
        message.extend_from_slice(registration);
        message.push(0x80);
        let rbsp = crate::hevc_av1::insert_emulation_prevention(&message);
        let mut nal = vec![(39u8 << 1) | 1, 0x01];
        nal.extend_from_slice(&rbsp);
        let mut sample = Vec::new();
        sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        sample.extend_from_slice(&nal);
        sample
    }

    /// Wrap a T.35 registration inside a length-prefixed AVC SEI sample.
    fn avc_sei_sample(registration: &[u8]) -> Vec<u8> {
        let mut message = vec![4u8];
        let mut remaining = registration.len();
        while remaining >= 255 {
            message.push(0xff);
            remaining -= 255;
        }
        message.push(remaining as u8);
        message.extend_from_slice(registration);
        message.push(0x80);
        let rbsp = crate::hevc_av1::insert_emulation_prevention(&message);
        let mut nal = vec![0x06u8];
        nal.extend_from_slice(&rbsp);
        let mut sample = Vec::new();
        sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        sample.extend_from_slice(&nal);
        sample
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
    fn bt2020_sdr_wide_gamut_colour_is_not_classified_as_high_dynamic_range() {
        let make_nclx = |primaries: u16, transfer: u16, matrix: u16| -> Vec<u8> {
            let mut body = Vec::with_capacity(11);
            body.extend_from_slice(b"nclx");
            body.extend_from_slice(&primaries.to_be_bytes());
            body.extend_from_slice(&transfer.to_be_bytes());
            body.extend_from_slice(&matrix.to_be_bytes());
            body.push(0x00);
            body
        };

        // ITU-T H.Sup19 §7.2.4 Table 6: SDR WCG BT.2020 10-bit (9/14/9) and 12-bit (9/15/9).
        let bt2020_sdr_10 = parse_colour(&make_nclx(9, 14, 9)).expect("9/14/9 reads");
        assert!(!bt2020_sdr_10.is_high_dynamic_range());
        assert_eq!(bt2020_sdr_10.primaries_name().as_deref(), Some("bt2020"));
        assert_eq!(bt2020_sdr_10.transfer_name().as_deref(), Some("bt2020-10"));
        assert_eq!(bt2020_sdr_10.matrix_name().as_deref(), Some("bt2020nc"));

        let signalling = Signalling::from_boxes(&[(*b"colr", make_nclx(9, 14, 9))]);
        assert!(!signalling.is_high_dynamic_range());
        assert_eq!(signalling.to_json()["high_dynamic_range"], false);
        assert_eq!(signalling.to_json()["colour"]["transfer_name"], "bt2020-10");

        // nclc form of 9/14/9 must also classify as SDR.
        let mut nclc_9_14_9 = make_nclx(9, 14, 9);
        nclc_9_14_9.truncate(10);
        nclc_9_14_9[0..4].copy_from_slice(b"nclc");
        let nclc_colour = parse_colour(&nclc_9_14_9).expect("nclc 9/14/9 reads");
        assert!(!nclc_colour.is_high_dynamic_range());

        // BT.2020 12-bit SDR (9/15/9) and BT.2020 primaries/matrix with BT.709 transfer.
        let bt2020_sdr_12 = parse_colour(&make_nclx(9, 15, 9)).expect("9/15/9 reads");
        assert!(!bt2020_sdr_12.is_high_dynamic_range());
        assert_eq!(bt2020_sdr_12.transfer_name().as_deref(), Some("bt2020-12"));
        for (p, t, m) in [(9, 1, 9), (9, 1, 1), (1, 1, 9), (9, 6, 9)] {
            let sdr = parse_colour(&make_nclx(p, t, m)).expect("sdr tuple reads");
            assert!(
                !sdr.is_high_dynamic_range(),
                "SDR tuple {p}/{t}/{m} must not classify as HDR"
            );
        }

        // HDR transfer characteristics (PQ=16, HLG=18) classify as HDR regardless of primaries/matrix.
        for (p, t, m) in [(9, 16, 9), (9, 18, 9), (1, 16, 1), (1, 18, 1), (12, 16, 9)] {
            let hdr = parse_colour(&make_nclx(p, t, m)).expect("hdr tuple reads");
            assert!(
                hdr.is_high_dynamic_range(),
                "HDR tuple {p}/{t}/{m} must classify as HDR"
            );
        }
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
            (*b"dvvC", vec![0, 0, 0, 0, 1, 0, 5, 0]),
        ];
        let signalling = Signalling::from_boxes(&boxes);
        assert!(signalling.is_high_dynamic_range());
        assert!(signalling.mastering.is_some());
        assert!(signalling.content_light.is_some());
        let record = signalling.hdr_configuration.as_ref().unwrap();
        assert_eq!(record.profile(), Some((1, 0, 8)));
        assert_eq!(record.extension.as_deref(), Some(&[0, 0, 0, 0, 1, 0, 5, 0][..]));
        // The report uses neutral field names with no vendor brand tokens.
        let report = signalling.to_json();
        assert_eq!(report["hdr_configuration"]["profile"], 8);
        assert_eq!(report["hdr_configuration"]["extension_bytes"], 8);
        let mut keys: Vec<&str> = report
            .as_object()
            .expect("report is an object")
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            vec![
                "colour",
                "content_light",
                "hdr_configuration",
                "high_dynamic_range",
                "mastering_display",
            ]
        );
        // The records come back out of the track they were read from.
        let written = signalling.boxes("hvc1");
        assert_eq!(written.len(), 5);
        assert_eq!(written[0].1, hdr_colour_body());
        assert_eq!(written[3].0, *b"dvcC");
        assert_eq!(written[4].0, *b"dvvC");
    }

    #[test]
    fn the_hdr_configuration_records_need_a_codec_that_can_carry_them() {
        let boxes = vec![(*b"dvcC", vec![0, 0, 0, 0, 1, 0, 8, 0])];
        let signalling = Signalling::from_boxes(&boxes);
        assert!(signalling.boxes("av01").is_empty());
        assert_eq!(signalling.boxes("hvc1").len(), 1);
        assert_eq!(signalling.boxes("avc1").len(), 1);
    }

    #[test]
    fn the_dynamic_metadata_is_read_out_of_standard_st2094_40_registration() {
        // Standard SMPTE ST 2094-40 header: country 0xB5, terminal provider
        // 0x003C, provider-oriented 0x0001, 8-bit application_identifier 0x04,
        // 8-bit application_version 0x01, followed by payload.
        let reg_v1 = standard_t35_registration(0x01, &[0x11, 0x22, 0x33, 0x44]);
        let hevc_sample = hevc_sei_sample(&reg_v1);
        let metadata =
            dynamic_metadata_in_sample(&hevc_sample, "hvc1").expect("the HEVC metadata reads");
        assert_eq!(metadata.messages, 1);
        assert_eq!(metadata.application_version, 1);
        assert_eq!(metadata.payload, vec![0x11, 0x22, 0x33, 0x44]);
        assert!(dynamic_metadata_in_sample(&hevc_sample, "av01").is_none());

        // Also verify application_version 0x00 inside an AVC SEI unit.
        let reg_v0 = standard_t35_registration(0x00, &[0x01, 0x02, 0x03]);
        let avc_sample = avc_sei_sample(&reg_v0);
        let metadata =
            dynamic_metadata_in_sample(&avc_sample, "avc1").expect("the AVC metadata reads");
        assert_eq!(metadata.messages, 1);
        assert_eq!(metadata.application_version, 0);
        assert_eq!(metadata.payload, vec![0x01, 0x02, 0x03]);
    }

    #[test]
    fn the_dynamic_metadata_is_read_out_of_av1_metadata_obu() {
        let reg = standard_t35_registration(0x01, &[0x55, 0x66, 0x77, 0x88]);
        let mut obu_payload = vec![4u8]; // METADATA_TYPE_ITUT_T35
        obu_payload.extend_from_slice(&reg);
        let mut sample = Vec::new();
        // OBU_METADATA (5 << 3) | obu_has_size_field (1 << 1)
        sample.push((AV1_OBU_METADATA << 3) | 0x02);
        sample.push(obu_payload.len() as u8);
        sample.extend_from_slice(&obu_payload);

        let metadata =
            dynamic_metadata_in_sample(&sample, "av01").expect("the AV1 metadata reads");
        assert_eq!(metadata.messages, 1);
        assert_eq!(metadata.application_version, 1);
        assert_eq!(metadata.payload, vec![0x55, 0x66, 0x77, 0x88]);
    }

    #[test]
    fn a_registration_that_names_another_application_or_nonstandard_layout_is_not_dynamic_metadata() {
        // Wrong 8-bit application identifier (0x09 instead of 0x04).
        let wrong_app = vec![0xB5, 0x00, 0x3C, 0x00, 0x01, 0x09, 0x01, 0x11, 0x22];
        assert!(dynamic_metadata_in_sample(&hevc_sei_sample(&wrong_app), "hvc1").is_none());

        // Wrong terminal provider (ATSC A/53 closed captions 0x0031 "GA94").
        let captions = vec![0xB5, 0x00, 0x31, b'G', b'A', b'9', b'4', 0x03, 0x41];
        assert!(dynamic_metadata_in_sample(&avc_sei_sample(&captions), "avc1").is_none());

        // Legacy malformed 32-bit application identifier layout is rejected.
        let mut malformed = vec![0xB5, 0x00, 0x3C, 0x00, 0x00, 0x00, 0x01];
        malformed.extend_from_slice(&4u32.to_be_bytes());
        malformed.extend_from_slice(&[0x11, 0x22, 0x33, 0x44]);
        assert!(dynamic_metadata_in_sample(&hevc_sei_sample(&malformed), "hvc1").is_none());
    }

    #[test]
    fn stripping_dynamic_metadata_removes_st2094_40_and_preserves_video_and_other_sei() {
        // 1. AVC sample: SEI carrying only ST 2094-40 followed by an IDR slice.
        let reg = standard_t35_registration(0x01, &[0xAA, 0xBB, 0xCC, 0xDD]);
        let mut avc_sample = avc_sei_sample(&reg);
        let idr_nal = [0x65u8, 0x88, 0x84, 0x00];
        let mut idr_framed = Vec::new();
        idr_framed.extend_from_slice(&(idr_nal.len() as u32).to_be_bytes());
        idr_framed.extend_from_slice(&idr_nal);
        avc_sample.extend_from_slice(&idr_framed);

        assert!(dynamic_metadata_in_sample(&avc_sample, "avc1").is_some());
        let stripped_avc = strip_dynamic_metadata_from_sample(&avc_sample, "avc1");
        assert!(dynamic_metadata_in_sample(&stripped_avc, "avc1").is_none());
        assert_eq!(stripped_avc, idr_framed);

        // 2. HEVC mixed SEI NAL: ATSC A/53 closed captions + ST 2094-40 in one
        // prefix SEI NAL, followed by a slice NAL. Only ST 2094-40 is stripped.
        let captions = vec![0xB5, 0x00, 0x31, b'G', b'A', b'9', b'4', 0x03, 0x41];
        let mut mixed_rbsp = Vec::new();
        mixed_rbsp.push(4);
        mixed_rbsp.push(captions.len() as u8);
        mixed_rbsp.extend_from_slice(&captions);
        mixed_rbsp.push(4);
        mixed_rbsp.push(reg.len() as u8);
        mixed_rbsp.extend_from_slice(&reg);
        mixed_rbsp.push(0x80);
        let ebsp = crate::hevc_av1::insert_emulation_prevention(&mixed_rbsp);
        let mut mixed_nal = vec![(39u8 << 1) | 1, 0x01];
        mixed_nal.extend_from_slice(&ebsp);
        let mut hevc_sample = Vec::new();
        hevc_sample.extend_from_slice(&(mixed_nal.len() as u32).to_be_bytes());
        hevc_sample.extend_from_slice(&mixed_nal);
        let hevc_slice = [0x26u8, 0x01, 0xAF, 0x08];
        hevc_sample.extend_from_slice(&(hevc_slice.len() as u32).to_be_bytes());
        hevc_sample.extend_from_slice(&hevc_slice);

        assert!(dynamic_metadata_in_sample(&hevc_sample, "hvc1").is_some());
        let stripped_hevc = strip_dynamic_metadata_from_sample(&hevc_sample, "hvc1");
        assert!(dynamic_metadata_in_sample(&stripped_hevc, "hvc1").is_none());
        // The closed-caption T.35 bytes and the HEVC slice must both remain.
        assert!(stripped_hevc.windows(captions.len()).any(|w| w == captions.as_slice()));
        assert!(stripped_hevc.windows(hevc_slice.len()).any(|w| w == hevc_slice.as_slice()));
        assert!(!stripped_hevc.windows(4).any(|w| w == [0xAA, 0xBB, 0xCC, 0xDD]));

        // 3. AV1 sample: ST 2094-40 metadata OBU + non-ST-2094-40 metadata OBU + frame OBU.
        let mut st2094_obu_payload = vec![4u8];
        st2094_obu_payload.extend_from_slice(&reg);
        let mut caption_obu_payload = vec![4u8];
        caption_obu_payload.extend_from_slice(&captions);
        let frame_obu = [0x32u8, 0x03, 0x10, 0x20, 0x30]; // OBU_FRAME (6 << 3) | has_size

        let mut av1_sample = Vec::new();
        av1_sample.push((AV1_OBU_METADATA << 3) | 0x02);
        av1_sample.push(st2094_obu_payload.len() as u8);
        av1_sample.extend_from_slice(&st2094_obu_payload);
        let kept_start = av1_sample.len();
        av1_sample.push((AV1_OBU_METADATA << 3) | 0x02);
        av1_sample.push(caption_obu_payload.len() as u8);
        av1_sample.extend_from_slice(&caption_obu_payload);
        av1_sample.extend_from_slice(&frame_obu);

        assert!(dynamic_metadata_in_sample(&av1_sample, "av01").is_some());
        let stripped_av1 = strip_dynamic_metadata_from_sample(&av1_sample, "av01");
        assert!(dynamic_metadata_in_sample(&stripped_av1, "av01").is_none());
        assert_eq!(stripped_av1, av1_sample[kept_start..]);
    }

    #[test]
    fn mastering_luminance_scales_from_ten_thousandths_of_a_candela_per_square_metre() {
        assert_eq!(format_mastering_luminance_cd_m2(10_000_000), "1000");
        assert_eq!(format_mastering_luminance_cd_m2(40_000_000), "4000");
        assert_eq!(format_mastering_luminance_cd_m2(50), "0.005");
        assert_eq!(format_mastering_luminance_cd_m2(1), "0.0001");
        assert_eq!(format_mastering_luminance_cd_m2(500), "0.05");
        assert_eq!(format_mastering_luminance_cd_m2(12_345_678), "1234.5678");
        assert_eq!(format_mastering_luminance_cd_m2(0), "0");

        let mastering = MasteringDisplay {
            display_primaries: [(13250, 34500), (7500, 3000), (34000, 16000)],
            white_point: (15635, 16450),
            max_luminance: 10_000_000,
            min_luminance: 50,
        };
        assert!((mastering.max_luminance_cd_m2() - 1000.0).abs() < 1e-9);
        assert!((mastering.min_luminance_cd_m2() - 0.005).abs() < 1e-9);
    }
}
