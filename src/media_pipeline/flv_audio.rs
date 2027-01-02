//! Pure-Rust Flash Video (FLV) and Enhanced RTMP audio tag header and
//! AMF0 `audioTrackIdInfoMap` parser.
//!
//! Specifications referenced:
//! - Adobe Video File Format Specification Version 10.1 (FLV v10.1),
//!   Annex E.4.2.1 (`AUDIODATA` header bitfields and `SoundFormat` table).
//! - Veovera Software Organization Enhanced RTMP Specification (v2):
//!   `SoundFormat == 9` (`ExHeader`), `AudioPacketType` (`SequenceStart = 0`,
//!   `CodedFrames = 1`, `SequenceEnd = 2`, `MultichannelConfig = 4`,
//!   `Multitrack = 5`, `ModEx = 7`), `AvMultitrackType` (`OneTrack = 0`,
//!   `ManyTracks = 1`, `ManyTracksManyCodecs = 2`), and `AudioFourCc`.
//! - Adobe Action Message Format — AMF 0 Specification (section 2.1 type
//!   markers `0x00..=0x0C`) for `onMetaData` `audioTrackIdInfoMap` parsing.

use std::collections::BTreeMap;

/// Adobe FLV v10.1 Annex E.4.2.1: SoundFormat 0 = Linear PCM, platform endian.
pub const SOUND_FORMAT_PCM_BE: u8 = 0;
/// Adobe FLV v10.1 Annex E.4.2.1: SoundFormat 2 = MP3.
pub const SOUND_FORMAT_MP3: u8 = 2;
/// Adobe FLV v10.1 Annex E.4.2.1: SoundFormat 3 = Linear PCM, little endian.
pub const SOUND_FORMAT_PCM_LE: u8 = 3;
/// Enhanced RTMP v2: SoundFormat 9 (`ExHeader`, reserved in FLV v10.1) signals
/// an `ExAudioTagHeader` whose low 4 bits carry `AudioPacketType`.
pub const SOUND_FORMAT_EX_HEADER: u8 = 9;
/// Adobe FLV v10.1 Annex E.4.2.1: SoundFormat 10 = AAC.
pub const SOUND_FORMAT_AAC: u8 = 10;

/// Enhanced RTMP v2 `AudioPacketType::SequenceStart` (0).
pub const AUDIO_PACKET_SEQUENCE_START: u8 = 0;
/// Enhanced RTMP v2 `AudioPacketType::CodedFrames` (1).
pub const AUDIO_PACKET_CODED_FRAMES: u8 = 1;
/// Enhanced RTMP v2 `AudioPacketType::SequenceEnd` (2).
pub const AUDIO_PACKET_SEQUENCE_END: u8 = 2;
/// Enhanced RTMP v2 `AudioPacketType::MultichannelConfig` (4).
pub const AUDIO_PACKET_MULTICHANNEL_CONFIG: u8 = 4;
/// Enhanced RTMP v2 `AudioPacketType::Multitrack` (5).
pub const AUDIO_PACKET_MULTITRACK: u8 = 5;
/// Enhanced RTMP v2 `AudioPacketType::ModEx` (7).
pub const AUDIO_PACKET_MOD_EX: u8 = 7;

/// Enhanced RTMP v2 `AvMultitrackType::OneTrack` (0).
pub const MULTITRACK_ONE_TRACK: u8 = 0;
/// Enhanced RTMP v2 `AvMultitrackType::ManyTracks` (1).
pub const MULTITRACK_MANY_TRACKS: u8 = 1;
/// Enhanced RTMP v2 `AvMultitrackType::ManyTracksManyCodecs` (2).
pub const MULTITRACK_MANY_TRACKS_MANY_CODECS: u8 = 2;

/// Adobe FLV v10.1 Annex E.4.2.1: `SoundRate` 2-bit index table (Hz).
pub const LEGACY_SOUND_RATES_HZ: [u32; 4] = [5_512, 11_025, 22_050, 44_100];

/// Enhanced RTMP v2 `AudioFourCc` length in bytes (ISO/IEC 14496-12 4CC).
const FOURCC_LEN: usize = 4;
/// Enhanced RTMP v2 `sizeOfAudioTrack` field width in bytes (`UI24` big-endian).
const TRACK_SIZE_U24_LEN: usize = 3;
/// Enhanced RTMP v2 fixed header length for a non-ModEx `Multitrack` audio tag:
/// `ExAudioTagHeader` (1 byte) + `AvMultitrackType|AudioPacketType` (1 byte)
/// + `AudioFourCc` (4 bytes) + `trackId` (1 byte) = 7 bytes.
pub const ENHANCED_MULTITRACK_HEADER_LEN: usize = 7;
/// Enhanced RTMP v2 `modExDataSize` 1-byte sentinel indicating an extended
/// big-endian `UI16` size field follows (`modExDataSize == 0xFF`).
const MOD_EX_EXTENDED_SIZE_SENTINEL: u8 = 0xFF;

/// One decoded audio track segment extracted from an Enhanced FLV (`SoundFormat == 9`)
/// audio tag payload, expressed as a byte range within the tag payload so both
/// in-memory decoders and file-backed indexers can consume it without copying.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnhancedAudioSegment {
    /// Track identifier (`0` for single-track Enhanced FLV tags; `trackId` byte
    /// from the multitrack header for `AudioPacketType::Multitrack`).
    pub track_id: u8,
    /// FourCC codec identifier (e.g. `b"mp4a"`, `b"Opus"`, `b"fLaC"`, `b".mp3"`, `b"ac-3"`).
    pub fourcc: [u8; 4],
    /// Effective `AudioPacketType` (`0` SequenceStart, `1` CodedFrames,
    /// `2` SequenceEnd, `4` MultichannelConfig).
    pub packet_type: u8,
    /// Byte offset of the codec payload relative to the start of the FLV audio tag payload.
    pub body_offset: usize,
    /// Length in bytes of the codec payload within the FLV audio tag payload.
    pub body_len: usize,
}

/// Optional per-track metadata carried by AMF0 `onMetaData.audioTrackIdInfoMap`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FlvAudioTrackMeta {
    pub name: Option<String>,
    pub language: Option<[u8; 3]>,
}

/// Scalar and per-track metadata extracted from an FLV AMF0 `onMetaData` tag.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FlvOnMetadata {
    pub duration_seconds: Option<f64>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub audio_tracks: BTreeMap<u8, FlvAudioTrackMeta>,
}

/// Outcome of parsing an Enhanced FLV (`SoundFormat == 9`) audio tag when
/// malformed `SequenceEnd` tags are scoped to the offending tag so they do
/// not discard an otherwise valid file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EnhancedAudioTagOutcome {
    /// One or more valid track segments (including valid `SequenceEnd`
    /// packets with per-track entries).
    Segments(Vec<EnhancedAudioSegment>),
    /// A malformed `SequenceEnd` tag (such as a multitrack `SequenceEnd` with
    /// no per-track entries) that was scoped to the tag instead of rejecting
    /// the entire file.
    MalformedSequenceEnd(String),
}

/// Parse an Enhanced FLV (`SoundFormat == 9`) audio tag payload into one or more
/// [`EnhancedAudioSegment`] entries per the Enhanced RTMP v2 specification.
pub fn parse_enhanced_audio_tag(payload: &[u8]) -> Result<Vec<EnhancedAudioSegment>, String> {
    let first = *payload.first().ok_or("Empty FLV audio tag")?;
    let sound_format = first >> 4;
    if sound_format != SOUND_FORMAT_EX_HEADER {
        return Err(format!(
            "Expected Enhanced FLV audio SoundFormat {SOUND_FORMAT_EX_HEADER}, got {sound_format}"
        ));
    }

    let mut pkt_type = first & 0x0F;
    let mut pos = 1usize;

    // Unwrap zero or more leading Enhanced RTMP v2 ModEx modifier headers.
    while pkt_type == AUDIO_PACKET_MOD_EX {
        let size_byte = *payload
            .get(pos)
            .ok_or("Truncated Enhanced FLV audio ModEx size")?;
        pos += 1;
        let mod_ex_data_len = if size_byte == MOD_EX_EXTENDED_SIZE_SENTINEL {
            let ext = payload
                .get(pos..pos + 2)
                .ok_or("Truncated Enhanced FLV audio ModEx extended size")?;
            pos += 2;
            usize::from(u16::from_be_bytes([ext[0], ext[1]])) + 1
        } else {
            usize::from(size_byte) + 1
        };
        let next_pos = pos
            .checked_add(mod_ex_data_len)
            .ok_or("Enhanced FLV audio ModEx offset overflow")?;
        if next_pos >= payload.len() {
            return Err("Truncated Enhanced FLV audio ModEx payload".into());
        }
        pos = next_pos;
        let mod_ex_next = payload[pos];
        pos += 1;
        pkt_type = mod_ex_next & 0x0F;
    }

    match pkt_type {
        AUDIO_PACKET_SEQUENCE_START
        | AUDIO_PACKET_CODED_FRAMES
        | AUDIO_PACKET_SEQUENCE_END
        | AUDIO_PACKET_MULTICHANNEL_CONFIG => {
            let fourcc = read_fourcc(payload, pos, "Truncated Enhanced FLV audio tag")?;
            let body_offset = pos + FOURCC_LEN;
            Ok(vec![EnhancedAudioSegment {
                track_id: 0,
                fourcc,
                packet_type: pkt_type,
                body_offset,
                body_len: payload.len() - body_offset,
            }])
        }
        AUDIO_PACKET_MULTITRACK => {
            let mt_header = *payload
                .get(pos)
                .ok_or("Truncated Enhanced FLV multitrack audio tag")?;
            pos += 1;
            let mt_type = mt_header >> 4;
            let inner_pkt = mt_header & 0x0F;
            if !matches!(
                inner_pkt,
                AUDIO_PACKET_SEQUENCE_START
                    | AUDIO_PACKET_CODED_FRAMES
                    | AUDIO_PACKET_SEQUENCE_END
                    | AUDIO_PACKET_MULTICHANNEL_CONFIG
            ) {
                return Err(format!(
                    "Unsupported Enhanced FLV audio packet type {inner_pkt}"
                ));
            }
            match mt_type {
                MULTITRACK_ONE_TRACK => {
                    let fourcc = read_fourcc(
                        payload,
                        pos,
                        "Truncated Enhanced FLV multitrack audio tag",
                    )?;
                    pos += FOURCC_LEN;
                    let track_id = *payload
                        .get(pos)
                        .ok_or("Truncated Enhanced FLV multitrack audio tag")?;
                    pos += 1;
                    Ok(vec![EnhancedAudioSegment {
                        track_id,
                        fourcc,
                        packet_type: inner_pkt,
                        body_offset: pos,
                        body_len: payload.len() - pos,
                    }])
                }
                MULTITRACK_MANY_TRACKS => {
                    let fourcc = read_fourcc(
                        payload,
                        pos,
                        "Truncated Enhanced FLV multitrack audio tag",
                    )?;
                    pos += FOURCC_LEN;
                    let mut segments = Vec::new();
                    while pos < payload.len() {
                        let track_id = *payload
                            .get(pos)
                            .ok_or("Truncated Enhanced FLV multitrack audio tag")?;
                        pos += 1;
                        let body_len = read_u24_be(
                            payload,
                            pos,
                            "Truncated Enhanced FLV multitrack audio track size",
                        )?;
                        pos += TRACK_SIZE_U24_LEN;
                        let end = pos
                            .checked_add(body_len)
                            .ok_or("Enhanced FLV multitrack audio track size overflow")?;
                        if end > payload.len() {
                            return Err("Truncated Enhanced FLV multitrack audio track body".into());
                        }
                        segments.push(EnhancedAudioSegment {
                            track_id,
                            fourcc,
                            packet_type: inner_pkt,
                            body_offset: pos,
                            body_len,
                        });
                        pos = end;
                    }
                    if segments.is_empty() {
                        return Err("Empty Enhanced FLV multitrack audio tag".into());
                    }
                    Ok(segments)
                }
                MULTITRACK_MANY_TRACKS_MANY_CODECS => {
                    let mut segments = Vec::new();
                    while pos < payload.len() {
                        let fourcc = read_fourcc(
                            payload,
                            pos,
                            "Truncated Enhanced FLV multitrack audio tag",
                        )?;
                        pos += FOURCC_LEN;
                        let track_id = *payload
                            .get(pos)
                            .ok_or("Truncated Enhanced FLV multitrack audio tag")?;
                        pos += 1;
                        let body_len = read_u24_be(
                            payload,
                            pos,
                            "Truncated Enhanced FLV multitrack audio track size",
                        )?;
                        pos += TRACK_SIZE_U24_LEN;
                        let end = pos
                            .checked_add(body_len)
                            .ok_or("Enhanced FLV multitrack audio track size overflow")?;
                        if end > payload.len() {
                            return Err("Truncated Enhanced FLV multitrack audio track body".into());
                        }
                        segments.push(EnhancedAudioSegment {
                            track_id,
                            fourcc,
                            packet_type: inner_pkt,
                            body_offset: pos,
                            body_len,
                        });
                        pos = end;
                    }
                    if segments.is_empty() {
                        return Err("Empty Enhanced FLV multitrack audio tag".into());
                    }
                    Ok(segments)
                }
                other => Err(format!(
                    "Unsupported Enhanced FLV audio multitrack type {other}"
                )),
            }
        }
        other => Err(format!(
            "Unsupported Enhanced FLV audio packet type {other}"
        )),
    }
}

/// Parse an Enhanced FLV (`SoundFormat == 9`) audio tag payload, scoping
/// malformed `SequenceEnd` tags (such as a multitrack `SequenceEnd` carrying
/// no per-track entries) to [`EnhancedAudioTagOutcome::MalformedSequenceEnd`]
/// so container readers do not unnecessarily discard an otherwise valid file.
///
/// Valid `SequenceEnd` tags (single-track or multitrack with per-track entries)
/// still return [`EnhancedAudioTagOutcome::Segments`]. Non-`SequenceEnd` errors
/// (including empty `SequenceStart`/`CodedFrames` multitrack tags, unsupported
/// packet or multitrack types, and truncated headers or bodies) remain `Err`.
pub fn parse_enhanced_audio_tag_scoped(payload: &[u8]) -> Result<EnhancedAudioTagOutcome, String> {
    match parse_enhanced_audio_tag(payload) {
        Ok(segments) => Ok(EnhancedAudioTagOutcome::Segments(segments)),
        Err(err) if is_enhanced_audio_sequence_end(payload) => {
            Ok(EnhancedAudioTagOutcome::MalformedSequenceEnd(err))
        }
        Err(err) => Err(err),
    }
}

/// Returns `true` when the tag's outer header (unwrapping valid leading `ModEx`
/// headers) declares a valid `AudioPacketType::SequenceEnd` — either single-track
/// or multitrack with a recognized `AvMultitrackType`.
fn is_enhanced_audio_sequence_end(payload: &[u8]) -> bool {
    let Some(&first) = payload.first() else {
        return false;
    };
    if (first >> 4) != SOUND_FORMAT_EX_HEADER {
        return false;
    }
    let mut pkt_type = first & 0x0F;
    let mut pos = 1usize;
    while pkt_type == AUDIO_PACKET_MOD_EX {
        let Some(&size_byte) = payload.get(pos) else {
            return false;
        };
        pos += 1;
        let mod_ex_data_len = if size_byte == MOD_EX_EXTENDED_SIZE_SENTINEL {
            let Some(ext) = payload.get(pos..pos + 2) else {
                return false;
            };
            pos += 2;
            usize::from(u16::from_be_bytes([ext[0], ext[1]])) + 1
        } else {
            usize::from(size_byte) + 1
        };
        let Some(next_pos) = pos.checked_add(mod_ex_data_len) else {
            return false;
        };
        let Some(&mod_ex_next) = payload.get(next_pos) else {
            return false;
        };
        pos = next_pos + 1;
        pkt_type = mod_ex_next & 0x0F;
    }
    match pkt_type {
        AUDIO_PACKET_SEQUENCE_END => true,
        AUDIO_PACKET_MULTITRACK => {
            let Some(&mt_header) = payload.get(pos) else {
                return false;
            };
            let mt_type = mt_header >> 4;
            let inner_pkt = mt_header & 0x0F;
            matches!(
                mt_type,
                MULTITRACK_ONE_TRACK | MULTITRACK_MANY_TRACKS | MULTITRACK_MANY_TRACKS_MANY_CODECS
            ) && inner_pkt == AUDIO_PACKET_SEQUENCE_END
        }
        _ => false,
    }
}

/// Inspect the leading bytes of an Enhanced FLV (`SoundFormat == 9`) audio tag
/// when only a short prefix was read from disk. Returns `(fourcc, track_id, packet_type)`
/// for the first audio track described by the header, or `None` if the prefix is
/// incomplete or uses an unrecognized header layout.
pub fn peek_enhanced_audio_header(prefix: &[u8]) -> Option<([u8; 4], u8, u8)> {
    let first = *prefix.first()?;
    if (first >> 4) != SOUND_FORMAT_EX_HEADER {
        return None;
    }
    let mut pkt_type = first & 0x0F;
    let mut pos = 1usize;
    while pkt_type == AUDIO_PACKET_MOD_EX {
        let size_byte = *prefix.get(pos)?;
        pos += 1;
        let mod_ex_data_len = if size_byte == MOD_EX_EXTENDED_SIZE_SENTINEL {
            let ext = prefix.get(pos..pos + 2)?;
            pos += 2;
            usize::from(u16::from_be_bytes([ext[0], ext[1]])) + 1
        } else {
            usize::from(size_byte) + 1
        };
        pos = pos.checked_add(mod_ex_data_len)?;
        let next = *prefix.get(pos)?;
        pos += 1;
        pkt_type = next & 0x0F;
    }
    match pkt_type {
        AUDIO_PACKET_SEQUENCE_START
        | AUDIO_PACKET_CODED_FRAMES
        | AUDIO_PACKET_SEQUENCE_END
        | AUDIO_PACKET_MULTICHANNEL_CONFIG => {
            let fourcc: [u8; 4] = prefix.get(pos..pos + FOURCC_LEN)?.try_into().ok()?;
            Some((fourcc, 0, pkt_type))
        }
        AUDIO_PACKET_MULTITRACK => {
            let mt_header = *prefix.get(pos)?;
            pos += 1;
            let mt_type = mt_header >> 4;
            let inner_pkt = mt_header & 0x0F;
            if !matches!(
                mt_type,
                MULTITRACK_ONE_TRACK | MULTITRACK_MANY_TRACKS | MULTITRACK_MANY_TRACKS_MANY_CODECS
            ) || !matches!(
                inner_pkt,
                AUDIO_PACKET_SEQUENCE_START
                    | AUDIO_PACKET_CODED_FRAMES
                    | AUDIO_PACKET_SEQUENCE_END
                    | AUDIO_PACKET_MULTICHANNEL_CONFIG
            ) {
                return None;
            }
            let fourcc: [u8; 4] = prefix.get(pos..pos + FOURCC_LEN)?.try_into().ok()?;
            let track_id = *prefix.get(pos + FOURCC_LEN)?;
            Some((fourcc, track_id, inner_pkt))
        }
        _ => None,
    }
}

/// Format an Enhanced FLV FourCC as readable ASCII for diagnostic errors.
pub fn format_fourcc(fourcc: [u8; 4]) -> String {
    let mut out = String::with_capacity(FOURCC_LEN);
    for byte in fourcc {
        if byte.is_ascii_graphic() || byte == b' ' {
            out.push(char::from(byte));
        } else {
            out.push_str(&format!("\\x{byte:02x}"));
        }
    }
    out
}

/// Parse scalar metadata (`duration`, `width`, `height`) and
/// `audioTrackIdInfoMap` entries (`trackId -> { name, language }`) from an
/// FLV AMF0 `onMetaData` script tag payload (Adobe AMF0 spec section 2.1).
pub fn parse_on_metadata(script_payload: &[u8]) -> FlvOnMetadata {
    let mut result = FlvOnMetadata::default();
    let mut pos = 0usize;
    // First AMF0 value must be String (0x02) `"onMetaData"`.
    if script_payload.first().copied() != Some(0x02) {
        return result;
    }
    pos += 1;
    let Some(name) = amf0_read_short_string(script_payload, &mut pos) else {
        return result;
    };
    if name != "onMetaData" {
        return result;
    }
    let Some(&marker) = script_payload.get(pos) else {
        return result;
    };
    pos += 1;
    match marker {
        0x08 => {
            // AMF0 ECMA Array: 4-byte approximate entry count before key/value pairs.
            if pos + 4 > script_payload.len() {
                return result;
            }
            pos += 4;
        }
        0x03 => {}
        _ => return result,
    }

    while let Some(key) = amf0_read_object_key(script_payload, &mut pos) {
        if key == "audioTrackIdInfoMap" {
            parse_audio_track_id_info_map(script_payload, &mut pos, &mut result.audio_tracks);
        } else if matches!(key, "duration" | "width" | "height")
            && script_payload.get(pos).copied() == Some(0x00)
        {
            pos += 1;
            let Some(num_bytes) = script_payload.get(pos..pos + 8) else {
                break;
            };
            pos += 8;
            let value = f64::from_be_bytes([
                num_bytes[0],
                num_bytes[1],
                num_bytes[2],
                num_bytes[3],
                num_bytes[4],
                num_bytes[5],
                num_bytes[6],
                num_bytes[7],
            ]);
            if value.is_finite() && value > 0.0 {
                match key {
                    "duration" => result.duration_seconds = Some(value),
                    "width" if value <= f64::from(u32::MAX) => {
                        result.width = Some(value.round() as u32);
                    }
                    "height" if value <= f64::from(u32::MAX) => {
                        result.height = Some(value.round() as u32);
                    }
                    _ => {}
                }
            }
        } else if !amf0_skip_value(script_payload, &mut pos) {
            break;
        }
    }
    result
}

/// Parse `audioTrackIdInfoMap` entries (`trackId -> { name, language }`) from an
/// FLV AMF0 `onMetaData` script tag payload (Adobe AMF0 spec section 2.1).
pub fn parse_on_metadata_audio_track_map(script_payload: &[u8]) -> BTreeMap<u8, FlvAudioTrackMeta> {
    parse_on_metadata(script_payload).audio_tracks
}

fn parse_audio_track_id_info_map(
    data: &[u8],
    pos: &mut usize,
    out: &mut BTreeMap<u8, FlvAudioTrackMeta>,
) {
    let Some(&marker) = data.get(*pos) else {
        return;
    };
    *pos += 1;
    match marker {
        0x08 => {
            if *pos + 4 > data.len() {
                return;
            }
            *pos += 4;
        }
        0x03 => {}
        _ => {
            *pos -= 1;
            let _ = amf0_skip_value(data, pos);
            return;
        }
    }

    while let Some(track_key) = amf0_read_object_key(data, pos) {
        if let Ok(track_id) = track_key.parse::<u8>() {
            if let Some(meta) = parse_track_meta_object(data, pos) {
                out.insert(track_id, meta);
            } else {
                break;
            }
        } else if !amf0_skip_value(data, pos) {
            break;
        }
    }
}

fn parse_track_meta_object(data: &[u8], pos: &mut usize) -> Option<FlvAudioTrackMeta> {
    let marker = *data.get(*pos)?;
    *pos += 1;
    match marker {
        0x08 => {
            if *pos + 4 > data.len() {
                return None;
            }
            *pos += 4;
        }
        0x03 => {}
        _ => {
            *pos -= 1;
            if amf0_skip_value(data, pos) {
                return Some(FlvAudioTrackMeta::default());
            }
            return None;
        }
    }
    let mut meta = FlvAudioTrackMeta::default();
    while let Some(prop) = amf0_read_object_key(data, pos) {
        if prop == "name" && data.get(*pos).copied() == Some(0x02) {
            *pos += 1;
            let value = amf0_read_short_string(data, pos)?;
            if !value.is_empty() {
                meta.name = Some(value.to_owned());
            }
        } else if prop == "language" && data.get(*pos).copied() == Some(0x02) {
            *pos += 1;
            let value = amf0_read_short_string(data, pos)?;
            let norm = crate::audio_codecs::normalize_language_code(value);
            meta.language = Some(norm);
        } else if !amf0_skip_value(data, pos) {
            return None;
        }
    }
    Some(meta)
}

fn amf0_read_short_string<'a>(data: &'a [u8], pos: &mut usize) -> Option<&'a str> {
    let len_bytes = data.get(*pos..*pos + 2)?;
    let len = usize::from(u16::from_be_bytes([len_bytes[0], len_bytes[1]]));
    *pos += 2;
    let raw = data.get(*pos..*pos + len)?;
    *pos += len;
    std::str::from_utf8(raw).ok()
}

/// Read the next property key in an AMF0 Object / ECMA Array.
/// Returns `None` on the AMF0 object-end marker (`0x00 0x00 0x09`) or EOF.
fn amf0_read_object_key<'a>(data: &'a [u8], pos: &mut usize) -> Option<&'a str> {
    let len_bytes = data.get(*pos..*pos + 2)?;
    let len = usize::from(u16::from_be_bytes([len_bytes[0], len_bytes[1]]));
    *pos += 2;
    if len == 0 {
        if data.get(*pos).copied() == Some(0x09) {
            *pos += 1;
        }
        return None;
    }
    let raw = data.get(*pos..*pos + len)?;
    *pos += len;
    std::str::from_utf8(raw).ok()
}

enum Amf0Frame {
    /// Reading key/value pairs of an AMF0 Object (0x03) or ECMA Array (0x08).
    Object,
    /// Reading `remaining` elements of an AMF0 Strict Array (0x0A).
    StrictArray(usize),
}

/// Skip one complete AMF0 value iteratively without any fixed nesting cap.
/// Every step strictly consumes bytes from `data`, guaranteeing termination.
fn amf0_skip_value(data: &[u8], pos: &mut usize) -> bool {
    let mut stack: Vec<Amf0Frame> = Vec::new();
    let mut expect_value = true;

    loop {
        if expect_value {
            let Some(&marker) = data.get(*pos) else {
                return false;
            };
            *pos += 1;
            match marker {
                0x00 => {
                    // AMF0 Number: IEEE 754 double (8 bytes).
                    if *pos + 8 > data.len() {
                        return false;
                    }
                    *pos += 8;
                    expect_value = false;
                }
                0x01 => {
                    // AMF0 Boolean: 1 byte.
                    if *pos + 1 > data.len() {
                        return false;
                    }
                    *pos += 1;
                    expect_value = false;
                }
                0x02 => {
                    // AMF0 String: U16 length + UTF-8 bytes.
                    let Some(len_b) = data.get(*pos..*pos + 2) else {
                        return false;
                    };
                    let len = usize::from(u16::from_be_bytes([len_b[0], len_b[1]]));
                    *pos += 2;
                    if *pos + len > data.len() {
                        return false;
                    }
                    *pos += len;
                    expect_value = false;
                }
                0x03 => {
                    // AMF0 Object.
                    stack.push(Amf0Frame::Object);
                    expect_value = false;
                }
                0x05 | 0x06 => {
                    // AMF0 Null / Undefined: 0 bytes.
                    expect_value = false;
                }
                0x07 => {
                    // AMF0 Reference: U16 index (2 bytes).
                    if *pos + 2 > data.len() {
                        return false;
                    }
                    *pos += 2;
                    expect_value = false;
                }
                0x08 => {
                    // AMF0 ECMA Array: U32 count + key/value pairs.
                    if *pos + 4 > data.len() {
                        return false;
                    }
                    *pos += 4;
                    stack.push(Amf0Frame::Object);
                    expect_value = false;
                }
                0x0A => {
                    // AMF0 Strict Array: U32 element count + values.
                    let Some(cnt_b) = data.get(*pos..*pos + 4) else {
                        return false;
                    };
                    let count = u32::from_be_bytes([cnt_b[0], cnt_b[1], cnt_b[2], cnt_b[3]]) as usize;
                    *pos += 4;
                    if count > data.len() - *pos {
                        return false;
                    }
                    if count > 0 {
                        stack.push(Amf0Frame::StrictArray(count));
                    }
                    expect_value = false;
                }
                0x0B => {
                    // AMF0 Date: 8-byte double + 2-byte timezone offset (10 bytes).
                    if *pos + 10 > data.len() {
                        return false;
                    }
                    *pos += 10;
                    expect_value = false;
                }
                0x0C => {
                    // AMF0 Long String: U32 length + UTF-8 bytes.
                    let Some(len_b) = data.get(*pos..*pos + 4) else {
                        return false;
                    };
                    let len = u32::from_be_bytes([len_b[0], len_b[1], len_b[2], len_b[3]]) as usize;
                    *pos += 4;
                    if *pos + len > data.len() {
                        return false;
                    }
                    *pos += len;
                    expect_value = false;
                }
                _ => return false,
            }
        } else {
            let Some(top) = stack.last_mut() else {
                return true;
            };
            match top {
                Amf0Frame::Object => {
                    let Some(len_b) = data.get(*pos..*pos + 2) else {
                        return false;
                    };
                    let len = usize::from(u16::from_be_bytes([len_b[0], len_b[1]]));
                    *pos += 2;
                    if len == 0 {
                        if data.get(*pos).copied() != Some(0x09) {
                            return false;
                        }
                        *pos += 1;
                        stack.pop();
                    } else {
                        if *pos + len > data.len() {
                            return false;
                        }
                        *pos += len;
                        expect_value = true;
                    }
                }
                Amf0Frame::StrictArray(remaining) => {
                    if *remaining == 0 {
                        stack.pop();
                    } else {
                        *remaining -= 1;
                        expect_value = true;
                    }
                }
            }
        }
    }
}

fn read_fourcc(payload: &[u8], pos: usize, err: &str) -> Result<[u8; 4], String> {
    let slice = payload.get(pos..pos + FOURCC_LEN).ok_or(err)?;
    Ok([slice[0], slice[1], slice[2], slice[3]])
}

fn read_u24_be(payload: &[u8], pos: usize, err: &str) -> Result<usize, String> {
    let b = payload.get(pos..pos + TRACK_SIZE_U24_LEN).ok_or(err)?;
    Ok((usize::from(b[0]) << 16) | (usize::from(b[1]) << 8) | usize::from(b[2]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_enhanced_single_track_and_multitrack_one_track() {
        let single_seq = [0x90, b'm', b'p', b'4', b'a', 0x11, 0x90];
        let segs = parse_enhanced_audio_tag(&single_seq).unwrap();
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].track_id, 0);
        assert_eq!(segs[0].fourcc, *b"mp4a");
        assert_eq!(segs[0].packet_type, AUDIO_PACKET_SEQUENCE_START);
        assert_eq!(&single_seq[segs[0].body_offset..segs[0].body_offset + segs[0].body_len], &[0x11, 0x90]);

        let mt_one = [0x95, 0x01, b'm', b'p', b'4', b'a', 3, 0xAA, 0xBB, 0xCC];
        let segs = parse_enhanced_audio_tag(&mt_one).unwrap();
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].track_id, 3);
        assert_eq!(segs[0].fourcc, *b"mp4a");
        assert_eq!(segs[0].packet_type, AUDIO_PACKET_CODED_FRAMES);
        assert_eq!(&mt_one[segs[0].body_offset..segs[0].body_offset + segs[0].body_len], &[0xAA, 0xBB, 0xCC]);
    }

    #[test]
    fn parses_many_tracks_many_codecs_and_mod_ex() {
        // ManyTracks (mt_type=1, inner_pkt=1 CodedFrames), shared mp4a, two tracks.
        let many = [
            0x95, 0x11, b'm', b'p', b'4', b'a',
            1, 0, 0, 2, 0xDE, 0xAD,
            2, 0, 0, 3, 0xBE, 0xEF, 0x01,
        ];
        let segs = parse_enhanced_audio_tag(&many).unwrap();
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].track_id, 1);
        assert_eq!(&many[segs[0].body_offset..segs[0].body_offset + segs[0].body_len], &[0xDE, 0xAD]);
        assert_eq!(segs[1].track_id, 2);
        assert_eq!(&many[segs[1].body_offset..segs[1].body_offset + segs[1].body_len], &[0xBE, 0xEF, 0x01]);

        // ManyTracksManyCodecs (mt_type=2, inner_pkt=1 CodedFrames) wrapped in ModEx (0x97).
        let mod_ex_many = [
            0x97, // SoundFormat=9 | ModEx(7)
            2,    // modExDataSize - 1 = 2 -> 3 bytes of ModEx data (e.g. TimestampOffsetNano)
            0x01, 0x02, 0x03,
            0x05, // ModExType=0 | next AudioPacketType=5 (Multitrack)
            0x21, // ManyTracksManyCodecs(2) | CodedFrames(1)
            b'm', b'p', b'4', b'a', 1, 0, 0, 1, 0x55,
            b'O', b'p', b'u', b's', 2, 0, 0, 2, 0x66, 0x77,
        ];
        let segs = parse_enhanced_audio_tag(&mod_ex_many).unwrap();
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].fourcc, *b"mp4a");
        assert_eq!(segs[0].track_id, 1);
        assert_eq!(&mod_ex_many[segs[0].body_offset..segs[0].body_offset + segs[0].body_len], &[0x55]);
        assert_eq!(segs[1].fourcc, *b"Opus");
        assert_eq!(segs[1].track_id, 2);
        assert_eq!(&mod_ex_many[segs[1].body_offset..segs[1].body_offset + segs[1].body_len], &[0x66, 0x77]);
    }

    #[test]
    fn rejects_invalid_enhanced_packet_and_multitrack_types() {
        assert!(parse_enhanced_audio_tag(&[0x93, b'm', b'p', b'4', b'a']).is_err());
        assert!(parse_enhanced_audio_tag(&[0x95, 0x31, b'm', b'p', b'4', b'a', 1]).is_err());
        assert!(parse_enhanced_audio_tag(&[0x95, 0x05, b'm', b'p', b'4', b'a', 1]).is_err());
        assert!(parse_enhanced_audio_tag(&[0x95, 0x00, b'm', b'p']).is_err());
    }

    #[test]
    fn parses_on_metadata_audio_track_id_info_map() {
        let mut meta = Vec::new();
        let push_key = |buf: &mut Vec<u8>, k: &str| {
            buf.extend_from_slice(&(k.len() as u16).to_be_bytes());
            buf.extend_from_slice(k.as_bytes());
        };
        meta.push(0x02);
        push_key(&mut meta, "onMetaData");
        meta.push(0x08);
        meta.extend_from_slice(&2u32.to_be_bytes());
        push_key(&mut meta, "duration");
        meta.push(0x00);
        meta.extend_from_slice(&2.5f64.to_be_bytes());
        push_key(&mut meta, "audioTrackIdInfoMap");
        meta.push(0x03);
        push_key(&mut meta, "1");
        meta.push(0x03);
        push_key(&mut meta, "name");
        meta.push(0x02);
        push_key(&mut meta, "Track 2");
        push_key(&mut meta, "language");
        meta.push(0x02);
        push_key(&mut meta, "fra");
        meta.extend_from_slice(&[0x00, 0x00, 0x09]);
        meta.extend_from_slice(&[0x00, 0x00, 0x09]);
        meta.extend_from_slice(&[0x00, 0x00, 0x09]);

        let parsed = parse_on_metadata_audio_track_map(&meta);
        assert_eq!(parsed.len(), 1);
        let t1 = parsed.get(&1).unwrap();
        assert_eq!(t1.name.as_deref(), Some("Track 2"));
        assert_eq!(t1.language, Some(*b"fra"));
    }
}
