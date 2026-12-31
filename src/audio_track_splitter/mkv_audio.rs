//! Matroska audio: an EBML reader that pulls the first sound track out of an
//! MKV, MKA or WebM file and decodes it in process.
//!
//! The reader walks the EBML tree far enough to read the track headers -
//! track type, codec identifier, codec private data, sample rate and channel
//! count - and then collects every block of that track from the clusters.
//! Vorbis and Opus carry their setup headers in the first blocks of the
//! track, FLAC carries its STREAMINFO as codec private data, and AAC-LC
//! carries its AudioSpecificConfig the same way; each is decoded through the
//! codecs this module already owns. No external program runs at any point.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::memory_budget::{self, AccountedVec, BudgetLease};

use super::aac_lc;
use super::audio_codecs::{flac, mpeg_audio, ogg, opus, PcmTrack};
use super::stream::R;

/// Result of streaming audio-only Matroska playability verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MkvAudioPlayability {
    pub codec: String,
    pub sample_rate: u32,
    pub channels: usize,
    pub audio_frames: u64,
    pub duration_ms: u64,
}

/// Summary of one track header read from a Matroska `Tracks` element.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MkvStreamTrackSummary {
    pub kind: String,
    pub codec: String,
    pub language: String,
}

/// Container header and track summary read from a Matroska file by streaming
/// EBML headers without loading media payloads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MkvContainerSummary {
    pub finalized: bool,
    pub tracks: Vec<MkvStreamTrackSummary>,
}

/// The audio of one Matroska file: the codec that carries it and the decoded
/// PCM track.
pub struct MkvAudio {
    /// The Matroska codec identifier: `A_VORBIS`, `A_OPUS`, `A_FLAC`,
    /// `A_AAC`, or whatever the file names.
    pub codec: String,
    pub track: PcmTrack,
}

/// One element of the EBML tree: its identifier and the range of its body.
struct Elem {
    id: u64,
    body: (usize, usize),
}

/// The EBML element identifiers this reader knows.
const ID_SEGMENT: u64 = 0x1853_8067;
const ID_TRACKS: u64 = 0x1654_AE6B;
const ID_TRACK_ENTRY: u64 = 0xAE;
const ID_CLUSTER: u64 = 0x1F43_B675;
const ID_BLOCK: u64 = 0xA3;
const ID_BLOCK_GROUP: u64 = 0xA0;
const ID_BLOCK_IN_GROUP: u64 = 0xA1;
const ID_CODEC_SETTINGS: u64 = 0xE1;
const ID_TRACK_NUMBER: u64 = 0xD7;
const ID_TRACK_TYPE: u64 = 0x83;
const ID_CODEC_ID: u64 = 0x86;
const ID_CODEC_PRIVATE: u64 = 0x63A2;
const ID_SAMPLING_FREQUENCY: u64 = 0xB5;
const ID_CHANNELS: u64 = 0x9F;
const ID_BIT_DEPTH: u64 = 0x6264;
const ID_LANGUAGE: u64 = 0x22B59C;
const ID_TRACK_NAME: u64 = 0x536E;

/// Read one EBML variable-size integer at a position, returning the value
/// with its width marker intact and the number of bytes it occupies.
fn vint_at(bytes: &[u8], pos: usize) -> Option<(u64, usize)> {
    let first = *bytes.get(pos)?;
    if first == 0 {
        return None;
    }
    let width = first.leading_zeros() as usize + 1;
    if width > 8 || pos + width > bytes.len() {
        return None;
    }
    let mut value = 0u64;
    for i in 0..width {
        value = (value << 8) | u64::from(bytes[pos + i]);
    }
    Some((value, width))
}

/// The value of a variable-size integer with the width marker removed.
fn vint_value(raw: u64, width: usize) -> u64 {
    let mask = if width >= 9 {
        u64::MAX
    } else {
        (1u64 << (7 * width)) - 1
    };
    raw & mask
}

/// Walk the EBML elements of one byte range, resolving unknown sizes against
/// the following sibling.
fn walk(bytes: &[u8], base: usize, limit: usize) -> Vec<Elem> {
    let mut raw: Vec<(usize, u64, usize, Option<usize>)> = Vec::new();
    let mut pos = base;
    while pos + 2 <= limit {
        let Some((id, id_width)) = vint_at(bytes, pos) else {
            break;
        };
        let Some((size, size_width)) = vint_at(bytes, pos + id_width) else {
            break;
        };
        let header = id_width + size_width;
        let mask = if size_width >= 9 {
            u64::MAX
        } else {
            (1u64 << (7 * size_width)) - 1
        };
        let sized = size & mask;
        let known = if sized == mask {
            None
        } else {
            Some(sized as usize)
        };
        raw.push((pos, id, header, known));
        match known {
            Some(len) => {
                let Some(next) = pos.checked_add(header).and_then(|p| p.checked_add(len)) else {
                    break;
                };
                if next > limit {
                    break;
                }
                pos = next;
            }
            None => {
                // Unknown-size master element extends to the end of its parent range.
                break;
            }
        }
    }
    let mut out = Vec::with_capacity(raw.len());
    for (index, (pos, id, header, known)) in raw.iter().enumerate() {
        let body = pos + header;
        let end = match known {
            Some(size) => (body + size).min(limit),
            None => raw
                .get(index + 1)
                .map(|(next, _, _, _)| *next)
                .unwrap_or(limit),
        };
        if end < body {
            break;
        }
        out.push(Elem {
            id: *id,
            body: (body, end),
        });
    }
    out
}

/// The unsigned integer one element body carries.
fn element_uint(bytes: &[u8], body: (usize, usize)) -> Option<u64> {
    let span = bytes.get(body.0..body.1)?;
    if span.is_empty() || span.len() > 8 {
        return None;
    }
    let mut value = 0u64;
    for &byte in span {
        value = (value << 8) | u64::from(byte);
    }
    Some(value)
}

/// The sample rate one element body carries, as a 32 or 64-bit float.
fn element_float(bytes: &[u8], body: (usize, usize)) -> Option<f64> {
    let span = &bytes[body.0..body.1];
    match span.len() {
        4 => Some(f32::from_be_bytes([span[0], span[1], span[2], span[3]]) as f64),
        8 => {
            let mut buf = [0u8; 8];
            buf.copy_from_slice(span);
            Some(f64::from_be_bytes(buf))
        }
        _ => None,
    }
}

/// One sound track as the file declares it.
struct MkvTrackInfo {
    number: u64,
    codec: String,
    codec_private: Vec<u8>,
    sample_rate: u32,
    channels: usize,
    bit_depth: Option<u8>,
    language: [u8; 3],
    name: String,
}

/// Read the audio of one Matroska file into its codec and decoded track.
///
/// The primary audio track is the one read: the English main track when the
/// file declares one, ahead of commentary and secondary-language tracks
/// whatever order the file lists them in. A file whose audio codec this
/// operation does not carry is reported by name; a track whose blocks are
/// truncated is reported as truncated.
pub fn read_mkv_audio(bytes: &[u8]) -> R<MkvAudio> {
    if bytes.len() < 4 || bytes[0..4] != [0x1A, 0x45, 0xDF, 0xA3] {
        return Err("File is not an EBML Matroska container".into());
    }
    let top = walk(bytes, 0, bytes.len());
    let segment = top
        .iter()
        .find(|e| e.id == ID_SEGMENT)
        .ok_or("Matroska file carries no Segment")?;
    let segment_elems = walk(bytes, segment.body.0, segment.body.1);

    let tracks = segment_elems
        .iter()
        .find(|e| e.id == ID_TRACKS)
        .ok_or("Matroska file carries no Tracks element")?;
    let track_entries: Vec<Elem> = walk(bytes, tracks.body.0, tracks.body.1)
        .into_iter()
        .filter(|e| e.id == ID_TRACK_ENTRY)
        .collect();
    let mut candidates: Vec<MkvTrackInfo> = track_entries
        .iter()
        .filter_map(|entry| read_track_info(bytes, entry))
        .collect();
    if candidates.is_empty() {
        return Err("Matroska file carries no audio track".into());
    }
    super::audio_codecs::order_english_first(
        &mut candidates,
        |track| track.language,
        |track| track.channels,
        |track| track.name.as_str(),
    );
    let audio = candidates.remove(0);

    let mut packets: Vec<Vec<u8>> = Vec::new();
    for cluster in segment_elems.iter().filter(|e| e.id == ID_CLUSTER) {
        for block in walk(bytes, cluster.body.0, cluster.body.1) {
            match block.id {
                ID_BLOCK => collect_block(bytes, &block, audio.number, &mut packets),
                ID_BLOCK_GROUP => {
                    let inner = walk(bytes, block.body.0, block.body.1);
                    for child in inner.into_iter().filter(|e| e.id == ID_BLOCK_IN_GROUP) {
                        collect_block(bytes, &child, audio.number, &mut packets);
                    }
                }
                _ => {}
            }
        }
    }

    let track = decode_track(&audio, &packets)?;
    Ok(MkvAudio {
        codec: audio.codec,
        track,
    })
}

/// Read one TrackEntry into an audio track record, or `None` when the entry
/// is not an audio track this reader can describe.
fn read_track_info(bytes: &[u8], entry: &Elem) -> Option<MkvTrackInfo> {
    let children = walk(bytes, entry.body.0, entry.body.1);
    let mut number = 0u64;
    let mut track_type = 0u64;
    let mut codec: Option<String> = None;
    let mut codec_private: Vec<u8> = Vec::new();
    let mut sample_rate = 0u32;
    let mut channels = 0usize;
    let mut bit_depth: Option<u8> = None;
    // The Matroska default when a track declares no language is English.
    let mut language = *b"eng";
    let mut name = String::new();
    for child in &children {
        match child.id {
            ID_TRACK_NUMBER => number = element_uint(bytes, child.body)?,
            ID_TRACK_TYPE => track_type = element_uint(bytes, child.body)?,
            ID_CODEC_ID => {
                codec = Some(String::from_utf8_lossy(&bytes[child.body.0..child.body.1]).into_owned());
            }
            ID_CODEC_PRIVATE => {
                codec_private = bytes[child.body.0..child.body.1].to_vec();
            }
            ID_BIT_DEPTH => {
                if let Some(depth) = element_uint(bytes, child.body) {
                    if depth > 0 && depth <= u64::from(u8::MAX) {
                        bit_depth = Some(depth as u8);
                    }
                }
            }
            ID_LANGUAGE => {
                let span = &bytes[child.body.0..child.body.1];
                if span.len() == 3 && span.iter().all(u8::is_ascii_lowercase) {
                    language.copy_from_slice(span);
                }
            }
            ID_TRACK_NAME => {
                if let Ok(text) = std::str::from_utf8(&bytes[child.body.0..child.body.1]) {
                    name = text.to_owned();
                }
            }
            ID_SAMPLING_FREQUENCY => {
                if let Some(rate) = element_float(bytes, child.body) {
                    if rate > 0.0 {
                        sample_rate = rate.round() as u32;
                    }
                }
            }
            ID_CHANNELS => {
                if let Some(count) = element_uint(bytes, child.body) {
                    channels = usize::try_from(count).unwrap_or(0);
                }
            }
            ID_CODEC_SETTINGS => {
                let settings = walk(bytes, child.body.0, child.body.1);
                for setting in &settings {
                    match setting.id {
                        ID_SAMPLING_FREQUENCY => {
                            if let Some(rate) = element_float(bytes, setting.body) {
                                if rate > 0.0 && sample_rate == 0 {
                                    sample_rate = rate.round() as u32;
                                }
                            }
                        }
                        ID_CHANNELS => {
                            if let Some(count) = element_uint(bytes, setting.body) {
                                if channels == 0 {
                                    channels = usize::try_from(count).unwrap_or(0);
                                }
                            }
                        }
                        ID_BIT_DEPTH => {
                            if let Some(depth) = element_uint(bytes, setting.body) {
                                if depth > 0 && depth <= u64::from(u8::MAX) && bit_depth.is_none() {
                                    bit_depth = Some(depth as u8);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    // TrackType 2 is audio; every other type is skipped.
    if track_type != 2 {
        return None;
    }
    let codec = codec?;
    Some(MkvTrackInfo {
        number,
        codec,
        codec_private,
        sample_rate,
        channels,
        bit_depth,
        language,
        name,
    })
}

/// Collect the frames of one block into the packet list when the block
/// belongs to the wanted track.
fn collect_block(bytes: &[u8], block: &Elem, track_number: u64, packets: &mut Vec<Vec<u8>>) {
    let payload = &bytes[block.body.0..block.body.1];
    let mut pos = 0usize;
    let Some((raw_number, width)) = vint_at(payload, pos) else {
        return;
    };
    pos += width;
    if vint_value(raw_number, width) != track_number {
        return;
    }
    // The relative block timecode is a fixed two-byte big-endian integer.
    pos += 2;
    let Some(&flags) = payload.get(pos) else {
        return;
    };
    pos += 1;
    let lacing = (flags >> 1) & 0x03;
    if lacing == 0 {
        packets.push(payload[pos..].to_vec());
        return;
    }
    let Some(&count_byte) = payload.get(pos) else {
        return;
    };
    pos += 1;
    let frames = usize::from(count_byte) + 1;
    match lacing {
        1 => {
            // Xiph lacing: one length list up front, then the joined frames.
            let mut sizes = Vec::with_capacity(frames.saturating_sub(1));
            for _ in 0..frames - 1 {
                let mut size = 0usize;
                loop {
                    let Some(&run) = payload.get(pos) else {
                        return;
                    };
                    pos += 1;
                    size = size.saturating_add(usize::from(run));
                    if run < 255 {
                        break;
                    }
                }
                sizes.push(size);
            }
            let mut start = pos;
            for size in sizes {
                let Some(end) = start.checked_add(size) else {
                    return;
                };
                if end > payload.len() {
                    return;
                }
                packets.push(payload[start..end].to_vec());
                start = end;
            }
            if start <= payload.len() {
                packets.push(payload[start..].to_vec());
            }
        }
        2 => {
            // Fixed-size lacing splits the remaining bytes evenly.
            let remaining = payload.len().saturating_sub(pos);
            if frames == 0 || remaining % frames != 0 {
                return;
            }
            let size = remaining / frames;
            let mut start = pos;
            for _ in 0..frames {
                packets.push(payload[start..start + size].to_vec());
                start += size;
            }
        }
        3 => {
            // EBML lacing: an unsigned first size, then signed deltas.
            let Some((raw, width)) = vint_at(payload, pos) else {
                return;
            };
            pos += width;
            let mut sizes = Vec::with_capacity(frames);
            let mut previous = vint_value(raw, width) as i64;
            if previous < 0 {
                return;
            }
            sizes.push(previous as usize);
            for _ in 1..frames - 1 {
                let Some((raw, width)) = vint_at(payload, pos) else {
                    return;
                };
                pos += width;
                let range_bits = 7 * width;
                let bias = (1i64 << (range_bits - 1)) - 1;
                let delta = vint_value(raw, width) as i64 - bias;
                previous += delta;
                if previous < 0 {
                    return;
                }
                sizes.push(previous as usize);
            }
            let mut start = pos;
            for size in sizes {
                let Some(end) = start.checked_add(size) else {
                    return;
                };
                if end > payload.len() {
                    return;
                }
                packets.push(payload[start..end].to_vec());
                start = end;
            }
            if start <= payload.len() {
                packets.push(payload[start..].to_vec());
            }
        }
        _ => {}
    }
}

/// Split Xiph-laced CodecPrivate bytes into their packets.
pub(crate) fn xiph_lace_packets(data: &[u8]) -> Option<Vec<&[u8]>> {
    let mut pos = 0usize;
    let count = usize::from(*data.get(pos)?) + 1;
    pos += 1;
    let mut sizes = Vec::with_capacity(count.saturating_sub(1));
    for _ in 0..count - 1 {
        let mut size = 0usize;
        loop {
            let &run = data.get(pos)?;
            pos += 1;
            size = size.checked_add(usize::from(run))?;
            if run < 255 {
                break;
            }
        }
        sizes.push(size);
    }
    let mut out = Vec::with_capacity(count);
    for size in sizes {
        let end = pos.checked_add(size)?;
        out.push(data.get(pos..end)?);
        pos = end;
    }
    out.push(data.get(pos..)?);
    Some(out)
}

/// Decode the collected packets of one Matroska audio track.
fn decode_track(audio: &MkvTrackInfo, packets: &[Vec<u8>]) -> R<PcmTrack> {
    match audio.codec.as_str() {
        "A_VORBIS" => {
            let mut track = if let Some(headers) = xiph_lace_packets(&audio.codec_private)
                .filter(|headers| headers.len() >= 3)
            {
                ogg::decode_vorbis_packets(
                    headers[0],
                    headers[1],
                    headers[2],
                    packets,
                    None,
                )?
            } else {
                if packets.len() < 4 {
                    return Err("Matroska Vorbis track carries no audio packets".into());
                }
                ogg::decode_vorbis_packets(
                    &packets[0],
                    &packets[1],
                    &packets[2],
                    &packets[3..],
                    None,
                )?
            };
            track.bit_depth = 16;
            Ok(track)
        }
        "A_OPUS" => {
            if packets.is_empty() {
                return Err("Matroska Opus track carries no packets".into());
            }
            if audio.codec_private.starts_with(b"OpusHead") {
                opus::decode_opus_packets(&audio.codec_private, packets, None)
            } else {
                opus::decode_opus_packets(&packets[0], &packets[1..], None)
            }
        }
        "A_FLAC" => {
            if audio.codec_private.is_empty() {
                return Err("Matroska FLAC track carries no CodecPrivate STREAMINFO".into());
            }
            if packets.is_empty() {
                return Err("Matroska FLAC track carries no audio frames".into());
            }
            flac::decode_flac_packets(&audio.codec_private, packets)
        }
        "A_AAC" => {
            if audio.codec_private.is_empty() {
                return Err("Matroska AAC track carries no CodecPrivate configuration".into());
            }
            if audio.sample_rate == 0 || audio.channels == 0 {
                return Err("Matroska AAC track declares no sample rate or channels".into());
            }
            let (rate, channels) = aac_lc::validate_aac_lc_config(&audio.codec_private)
                .unwrap_or((audio.sample_rate, audio.channels as u16));
            // 48 kHz takes the default-rate entry point; every other
            // declared rate goes through the rate-carrying decoder.
            let samples = if rate == 48_000 {
                aac_lc::decode_audio(packets, usize::from(channels))?
            } else {
                aac_lc::decode_audio_with_rate(packets, usize::from(channels), rate)?
            };
            let mut track = PcmTrack::new(rate, usize::from(channels), samples);
            track.bit_depth = 16;
            Ok(track)
        }
        "A_MPEG/L3" | "A_MPEG/L2" => {
            if packets.is_empty() {
                return Err("Matroska MPEG audio track carries no frames".into());
            }
            let total_len: usize = packets.iter().map(Vec::len).sum();
            let mut joined = Vec::with_capacity(total_len);
            for packet in packets {
                joined.extend_from_slice(packet);
            }
            mpeg_audio::decode_mpeg_audio(&joined)
        }
        "A_PCM/INT/LIT" | "A_PCM/INT/BIG" | "A_PCM/FLOAT/IEEE" => {
            decode_mkv_pcm(audio, packets)
        }
        other => Err(format!(
            "Matroska audio codec {other:?} has no in-process decoder in this operation"
        )),
    }
}

/// Decode uncompressed Matroska PCM packets (little/big-endian integer or IEEE float).
fn decode_mkv_pcm(audio: &MkvTrackInfo, packets: &[Vec<u8>]) -> R<PcmTrack> {
    if audio.sample_rate == 0 || audio.channels == 0 {
        return Err("Matroska PCM track declares no sample rate or channels".into());
    }
    if packets.is_empty() {
        return Err("Matroska PCM track carries no audio packets".into());
    }
    let is_float = audio.codec == "A_PCM/FLOAT/IEEE";
    let big_endian = audio.codec == "A_PCM/INT/BIG";
    let bits = audio.bit_depth.unwrap_or(if is_float { 32 } else { 16 });
    let bytes_per_sample = usize::from(bits) / 8;
    if bytes_per_sample == 0 || usize::from(bits) % 8 != 0 {
        return Err(format!("Matroska PCM track declares unsupported bit depth {bits}"));
    }
    let total_bytes: usize = packets.iter().map(Vec::len).sum();
    let frame_bytes = bytes_per_sample
        .checked_mul(audio.channels)
        .filter(|&v| v > 0)
        .ok_or("Matroska PCM track frame size overflow")?;
    let mut samples = Vec::with_capacity(total_bytes / bytes_per_sample);
    for packet in packets {
        let usable = (packet.len() / frame_bytes) * frame_bytes;
        for raw in packet[..usable].chunks_exact(bytes_per_sample) {
            let sample = if is_float {
                match bits {
                    32 => f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
                    64 => {
                        let mut buf = [0u8; 8];
                        buf.copy_from_slice(raw);
                        f64::from_le_bytes(buf) as f32
                    }
                    _ => return Err(format!("Unsupported Matroska float PCM bit depth {bits}")),
                }
            } else {
                match bits {
                    8 => (f32::from(raw[0]) - 128.0) / 128.0,
                    16 => {
                        let v = if big_endian {
                            i16::from_be_bytes([raw[0], raw[1]])
                        } else {
                            i16::from_le_bytes([raw[0], raw[1]])
                        };
                        f32::from(v) / 32768.0
                    }
                    24 => {
                        let v = if big_endian {
                            ((raw[0] as i32) << 16) | ((raw[1] as i32) << 8) | (raw[2] as i32)
                        } else {
                            (raw[0] as i32) | ((raw[1] as i32) << 8) | ((raw[2] as i32) << 16)
                        };
                        let signed = if v & 0x0080_0000 != 0 { v | !0x00FF_FFFF } else { v };
                        signed as f32 / 8388608.0
                    }
                    32 => {
                        let v = if big_endian {
                            i32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]])
                        } else {
                            i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])
                        };
                        v as f32 / 2147483648.0
                    }
                    _ => return Err(format!("Unsupported Matroska integer PCM bit depth {bits}")),
                }
            };
            samples.push(sample);
        }
    }
    if samples.len() < audio.channels {
        return Err("Matroska PCM track decoded to zero audio frames".into());
    }
    let mut track = PcmTrack::new(audio.sample_rate, audio.channels, samples);
    track.bit_depth = bits;
    track.float = is_float;
    Ok(track)
}

const ID_EBML: u64 = 0x1A45_DFA3;
const ID_INFO: u64 = 0x1549_A966;
const ID_SEEK_HEAD: u64 = 0x114D_9B74;
const ID_CUES: u64 = 0x1C53_BB6B;
const ID_TAGS: u64 = 0x1254_C367;
const ID_CHAPTERS: u64 = 0x1043_A770;
const ID_ATTACHMENTS: u64 = 0x1941_A469;

fn check_cancelled(cancel: &AtomicBool, context: &str) -> R<()> {
    if cancel.load(Ordering::Acquire) {
        return Err(format!("Matroska {context} cancelled"));
    }
    Ok(())
}

fn terminates_unknown_cluster(id: u64) -> bool {
    matches!(
        id,
        ID_CLUSTER
            | ID_TRACKS
            | ID_INFO
            | ID_CUES
            | ID_SEEK_HEAD
            | ID_TAGS
            | ID_CHAPTERS
            | ID_ATTACHMENTS
            | ID_SEGMENT
            | ID_EBML
    )
}

fn read_byte_stream(reader: &mut BufReader<File>, pos: u64, limit: u64) -> R<Option<u8>> {
    if pos >= limit {
        return Ok(None);
    }
    reader
        .seek(SeekFrom::Start(pos))
        .map_err(|e| format!("Seek Matroska at {pos}: {e}"))?;
    let mut byte = [0u8; 1];
    match reader.read(&mut byte) {
        Ok(0) => Ok(None),
        Ok(_) => Ok(Some(byte[0])),
        Err(e) => Err(format!("Read Matroska at {pos}: {e}")),
    }
}

fn skip_zero_padding_stream(
    reader: &mut BufReader<File>,
    mut pos: u64,
    limit: u64,
    cancel: &AtomicBool,
) -> R<u64> {
    let mut chunk = [0u8; 64];
    while pos < limit {
        check_cancelled(cancel, "audio verification")?;
        let to_read = (limit - pos).min(chunk.len() as u64) as usize;
        reader
            .seek(SeekFrom::Start(pos))
            .map_err(|e| format!("Seek Matroska padding at {pos}: {e}"))?;
        let n = reader
            .read(&mut chunk[..to_read])
            .map_err(|e| format!("Read Matroska padding at {pos}: {e}"))?;
        if n == 0 {
            return Ok(limit);
        }
        for (i, &b) in chunk[..n].iter().enumerate() {
            if b != 0 {
                return pos
                    .checked_add(i as u64)
                    .ok_or_else(|| "Matroska stream offset overflow".to_owned());
            }
        }
        pos = pos
            .checked_add(n as u64)
            .ok_or_else(|| "Matroska stream offset overflow".to_owned())?;
    }
    Ok(limit)
}

/// Read one EBML VINT at `pos` directly from the stream. Returns `(raw_with_marker, value, width, next_pos)`.
fn read_vint_stream(
    reader: &mut BufReader<File>,
    pos: u64,
    limit: u64,
) -> R<Option<(u64, u64, usize, u64)>> {
    let Some(first) = read_byte_stream(reader, pos, limit)? else {
        return Ok(None);
    };
    if first == 0 {
        return Ok(None);
    }
    let width = first.leading_zeros() as usize + 1;
    if width > 8 {
        return Ok(None);
    }
    let next_pos = pos
        .checked_add(width as u64)
        .ok_or_else(|| "Matroska VINT offset overflow".to_owned())?;
    if next_pos > limit {
        return Ok(None);
    }
    let mut buf = [0u8; 8];
    buf[0] = first;
    if width > 1 {
        reader
            .read_exact(&mut buf[1..width])
            .map_err(|e| format!("Read Matroska VINT at {pos}: {e}"))?;
    }
    let mut raw = 0u64;
    for &b in &buf[..width] {
        raw = (raw << 8) | u64::from(b);
    }
    let value = vint_value(raw, width);
    Ok(Some((raw, value, width, next_pos)))
}

/// Read one EBML element header `(id, known_size, data_pos)` at `pos`.
fn read_element_header_stream(
    reader: &mut BufReader<File>,
    pos: u64,
    limit: u64,
) -> R<Option<(u64, Option<u64>, u64)>> {
    let Some((id, _, id_width, after_id)) = read_vint_stream(reader, pos, limit)? else {
        return Ok(None);
    };
    if id_width > 4 {
        return Ok(None);
    }
    let Some((_, size_val, size_width, data_pos)) = read_vint_stream(reader, after_id, limit)?
    else {
        return Ok(None);
    };
    let all_ones = (1u64 << (7 * size_width)) - 1;
    let known = if size_val == all_ones {
        None
    } else {
        Some(size_val)
    };
    Ok(Some((id, known, data_pos)))
}

/// Reserve memory under the active R16 policy and fallibly read `len` bytes
/// from `offset`. In YOLO mode software budget ceilings are lifted while
/// checked arithmetic, fallible allocation, and cancellation remain active.
fn read_bytes_budgeted(
    reader: &mut BufReader<File>,
    offset: u64,
    len: u64,
    scope: &str,
    cancel: &AtomicBool,
) -> R<(Vec<u8>, BudgetLease)> {
    check_cancelled(cancel, scope)?;
    let len_usize = usize::try_from(len)
        .map_err(|_| format!("Matroska {scope} ({len} bytes) exceeds addressable memory"))?;
    let mut lease = BudgetLease::reserve(scope, len, false)?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(len_usize)
        .map_err(|e| format!("Could not allocate Matroska {scope} ({len} bytes): {e}"))?;
    buf.resize(len_usize, 0);
    let live_bytes = u64::try_from(buf.capacity())
        .map_err(|_| format!("Matroska {scope} live capacity overflow"))?;
    lease.resize(scope, live_bytes, false)?;
    reader
        .seek(SeekFrom::Start(offset))
        .map_err(|e| format!("Seek Matroska {scope} at {offset}: {e}"))?;
    reader
        .read_exact(&mut buf)
        .map_err(|e| format!("Read Matroska {scope} at {offset}: {e}"))?;
    Ok((buf, lease))
}

/// Reusable R16-budgeted packet buffer that reads one audio packet at a time
/// with fallible allocation and drops oversized capacity after large packets.
struct StreamPacketBuffer {
    buf: Vec<u8>,
    lease: BudgetLease,
}

impl StreamPacketBuffer {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            lease: BudgetLease::empty(),
        }
    }

    fn read_packet(
        &mut self,
        reader: &mut BufReader<File>,
        offset: u64,
        len: u64,
        cancel: &AtomicBool,
    ) -> R<&[u8]> {
        check_cancelled(cancel, "audio packet read")?;
        let len_usize = usize::try_from(len)
            .map_err(|_| format!("Matroska audio packet ({len} bytes) exceeds addressable memory"))?;
        if self.buf.capacity() > len_usize.saturating_mul(4).max(65_536) {
            self.buf = Vec::new();
            self.lease.release();
        }
        if len_usize > self.buf.capacity() {
            let needed = u64::try_from(len_usize)
                .map_err(|_| "Matroska audio packet byte count overflow".to_owned())?;
            self.lease.resize("mkv-audio-packet", needed, false)?;
            self.buf.clear();
            self.buf
                .try_reserve_exact(len_usize)
                .map_err(|e| format!("Could not allocate Matroska audio packet ({len} bytes): {e}"))?;
            let live = u64::try_from(self.buf.capacity())
                .map_err(|_| "Matroska audio packet capacity overflow".to_owned())?;
            self.lease.resize("mkv-audio-packet", live, false)?;
        }
        self.buf.resize(len_usize, 0);
        reader
            .seek(SeekFrom::Start(offset))
            .map_err(|e| format!("Seek Matroska audio packet at {offset}: {e}"))?;
        reader
            .read_exact(&mut self.buf)
            .map_err(|e| format!("Read Matroska audio packet at {offset}: {e}"))?;
        Ok(&self.buf)
    }
}

/// Inspect a Matroska container's finalization state and declared tracks by
/// streaming EBML headers directly from disk through the active R16 memory
/// budget, never reading media clusters or loading the whole file.
pub fn inspect_mkv_container_streaming(
    path: &Path,
    cancel: &AtomicBool,
) -> R<MkvContainerSummary> {
    check_cancelled(cancel, "header inspection")?;
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    let mut reader = BufReader::with_capacity(64 * 1024, file);

    let mut finalized = false;
    let mut tracks = Vec::new();
    let mut top_pos = 0u64;
    while top_pos < file_len {
        check_cancelled(cancel, "header inspection")?;
        top_pos = skip_zero_padding_stream(&mut reader, top_pos, file_len, cancel)?;
        if top_pos >= file_len {
            break;
        }
        let Some((id, size_opt, data_pos)) =
            read_element_header_stream(&mut reader, top_pos, file_len)?
        else {
            break;
        };
        if id == ID_SEGMENT {
            finalized = match size_opt {
                Some(sz) if sz > 0 => data_pos
                    .checked_add(sz)
                    .is_some_and(|end| end <= file_len),
                _ => false,
            };
            let seg_limit = match size_opt {
                Some(sz) => data_pos
                    .checked_add(sz)
                    .ok_or_else(|| "Matroska Segment size overflow".to_owned())?
                    .min(file_len),
                None => file_len,
            };
            let mut pos = data_pos;
            while pos < seg_limit {
                check_cancelled(cancel, "header inspection")?;
                pos = skip_zero_padding_stream(&mut reader, pos, seg_limit, cancel)?;
                if pos >= seg_limit {
                    break;
                }
                let Some((cid, csize, cdata)) =
                    read_element_header_stream(&mut reader, pos, seg_limit)?
                else {
                    break;
                };
                if cid == ID_TRACKS {
                    let Some(sz) = csize else {
                        break;
                    };
                    let cend = cdata
                        .checked_add(sz)
                        .ok_or_else(|| "Matroska Tracks size overflow".to_owned())?
                        .min(seg_limit);
                    let actual_len = cend
                        .checked_sub(cdata)
                        .ok_or_else(|| "Matroska Tracks length underflow".to_owned())?;
                    let (body, _lease) = read_bytes_budgeted(
                        &mut reader,
                        cdata,
                        actual_len,
                        "mkv-tracks-inspect",
                        cancel,
                    )?;
                    tracks = parse_track_summaries(&body);
                    break;
                }
                if cid == ID_CLUSTER {
                    break;
                }
                let Some(sz) = csize else {
                    break;
                };
                pos = cdata
                    .checked_add(sz)
                    .ok_or_else(|| "Matroska Segment child size overflow".to_owned())?;
            }
            break;
        }
        let Some(sz) = size_opt else {
            break;
        };
        top_pos = data_pos
            .checked_add(sz)
            .ok_or_else(|| "Matroska top-level element size overflow".to_owned())?;
    }

    Ok(MkvContainerSummary { finalized, tracks })
}

fn parse_track_summaries(body: &[u8]) -> Vec<MkvStreamTrackSummary> {
    let mut tracks = Vec::new();
    for entry in walk(body, 0, body.len())
        .into_iter()
        .filter(|e| e.id == ID_TRACK_ENTRY)
    {
        let mut kind = "other".to_owned();
        let mut codec = "unknown".to_owned();
        let mut language = String::new();
        for field in walk(body, entry.body.0, entry.body.1) {
            let span = &body[field.body.0..field.body.1];
            match field.id {
                ID_TRACK_TYPE => {
                    if let Some(v) = element_uint(body, field.body) {
                        kind = if v == 1 {
                            "video".to_owned()
                        } else if v == 2 {
                            "audio".to_owned()
                        } else {
                            "other".to_owned()
                        };
                    }
                }
                ID_CODEC_ID if !span.is_empty() => {
                    codec = String::from_utf8_lossy(span).into_owned();
                }
                ID_LANGUAGE => {
                    language = String::from_utf8_lossy(span)
                        .trim_end_matches('\0')
                        .to_owned();
                }
                _ => {}
            }
        }
        tracks.push(MkvStreamTrackSummary {
            kind,
            codec,
            language,
        });
    }
    tracks
}

/// Stateful per-packet decoder for streaming Matroska audio verification.
enum StreamingAudioDecoder {
    Aac(aac_lc::AacStreamDecoder),
    Flac {
        decoder: flac::FlacStreamDecoder,
        total_emitted: u64,
    },
    VorbisReady(ogg::VorbisStreamDecoder),
    VorbisHeaders {
        headers: Vec<(Vec<u8>, BudgetLease)>,
    },
    OpusReady(opus::OpusStreamDecoder),
    OpusAwaitingHead,
    Mpeg(mpeg_audio::MpegAudioStreamDecoder),
    Pcm {
        sample_rate: u32,
        channels: usize,
        bits: u8,
        frame_bytes: usize,
        is_float: bool,
        big_endian: bool,
    },
}

impl StreamingAudioDecoder {
    fn new(audio: &MkvTrackInfo) -> R<Self> {
        match audio.codec.as_str() {
            "A_AAC" => {
                if audio.codec_private.is_empty() {
                    return Err("Matroska AAC track carries no CodecPrivate configuration".into());
                }
                if audio.sample_rate == 0 || audio.channels == 0 {
                    return Err("Matroska AAC track declares no sample rate or channels".into());
                }
                let (rate, channels) = aac_lc::validate_aac_lc_config(&audio.codec_private)
                    .unwrap_or((audio.sample_rate, audio.channels as u16));
                let decoder = aac_lc::AacStreamDecoder::new(usize::from(channels), rate)?;
                Ok(Self::Aac(decoder))
            }
            "A_FLAC" => {
                if audio.codec_private.is_empty() {
                    return Err("Matroska FLAC track carries no CodecPrivate STREAMINFO".into());
                }
                let decoder = flac::FlacStreamDecoder::from_codec_private(&audio.codec_private)?;
                Ok(Self::Flac {
                    decoder,
                    total_emitted: 0,
                })
            }
            "A_VORBIS" => {
                if let Some(headers) =
                    xiph_lace_packets(&audio.codec_private).filter(|headers| headers.len() >= 3)
                {
                    let decoder = ogg::VorbisStreamDecoder::from_headers(
                        headers[0],
                        headers[1],
                        headers[2],
                    )?;
                    Ok(Self::VorbisReady(decoder))
                } else {
                    Ok(Self::VorbisHeaders {
                        headers: Vec::new(),
                    })
                }
            }
            "A_OPUS" => {
                if audio.codec_private.starts_with(b"OpusHead") {
                    let decoder = opus::OpusStreamDecoder::from_head(&audio.codec_private)?;
                    Ok(Self::OpusReady(decoder))
                } else {
                    Ok(Self::OpusAwaitingHead)
                }
            }
            "A_MPEG/L3" | "A_MPEG/L2" => Ok(Self::Mpeg(mpeg_audio::MpegAudioStreamDecoder::new())),
            "A_PCM/INT/LIT" | "A_PCM/INT/BIG" | "A_PCM/FLOAT/IEEE" => {
                if audio.sample_rate == 0 || audio.channels == 0 {
                    return Err("Matroska PCM track declares no sample rate or channels".into());
                }
                let is_float = audio.codec == "A_PCM/FLOAT/IEEE";
                let big_endian = audio.codec == "A_PCM/INT/BIG";
                let bits = audio.bit_depth.unwrap_or(if is_float { 32 } else { 16 });
                let supported = if is_float {
                    matches!(bits, 32 | 64)
                } else {
                    matches!(bits, 8 | 16 | 24 | 32)
                };
                if !supported {
                    return Err(format!(
                        "Matroska PCM track declares unsupported bit depth {bits}"
                    ));
                }
                let bytes_per_sample = usize::from(bits) / 8;
                let frame_bytes = bytes_per_sample
                    .checked_mul(audio.channels)
                    .filter(|&v| v > 0)
                    .ok_or("Matroska PCM track frame size overflow")?;
                Ok(Self::Pcm {
                    sample_rate: audio.sample_rate,
                    channels: audio.channels,
                    bits,
                    frame_bytes,
                    is_float,
                    big_endian,
                })
            }
            other => Err(format!(
                "Matroska audio codec {other:?} has no in-process decoder in this operation"
            )),
        }
    }

    fn sample_rate(&self, fallback: u32) -> u32 {
        match self {
            Self::Aac(d) => d.sample_rate(),
            Self::Flac { decoder, .. } => decoder.sample_rate(),
            Self::VorbisReady(d) => d.sample_rate(),
            Self::OpusReady(d) => d.sample_rate(),
            Self::Mpeg(d) => {
                let r = d.sample_rate();
                if r > 0 { r } else { fallback }
            }
            Self::Pcm { sample_rate, .. } => *sample_rate,
            Self::VorbisHeaders { .. } | Self::OpusAwaitingHead => fallback,
        }
    }

    fn channels(&self, fallback: usize) -> usize {
        match self {
            Self::Aac(d) => d.channels(),
            Self::Flac { decoder, .. } => decoder.channels(),
            Self::VorbisReady(d) => d.channels(),
            Self::OpusReady(d) => d.channels(),
            Self::Mpeg(d) => {
                let c = d.channels();
                if c > 0 { c } else { fallback }
            }
            Self::Pcm { channels, .. } => *channels,
            Self::VorbisHeaders { .. } | Self::OpusAwaitingHead => fallback,
        }
    }

    fn decode_disk_frame(
        &mut self,
        reader: &mut BufReader<File>,
        packet_buf: &mut StreamPacketBuffer,
        offset: u64,
        len: u64,
        cancel: &AtomicBool,
    ) -> R<u64> {
        check_cancelled(cancel, "audio decode")?;
        if let Self::Pcm {
            frame_bytes,
            bits,
            is_float,
            big_endian,
            ..
        } = *self
        {
            return stream_verify_pcm_span(
                reader,
                offset,
                len,
                frame_bytes,
                bits,
                is_float,
                big_endian,
                cancel,
            );
        }

        let packet = packet_buf.read_packet(reader, offset, len, cancel)?;
        match self {
            Self::Aac(decoder) => decoder.decode_packet_frame_count(packet),
            Self::Flac {
                decoder,
                total_emitted,
            } => {
                let mut frames = decoder.decode_packet_frame_count(packet)?;
                let expected = decoder.total_samples();
                if expected > 0 {
                    let remaining = expected.saturating_sub(*total_emitted);
                    frames = frames.min(remaining);
                }
                *total_emitted = total_emitted
                    .checked_add(frames)
                    .ok_or("FLAC frame count overflow")?;
                Ok(frames)
            }
            Self::VorbisReady(decoder) => decoder.decode_packet_frame_count(packet),
            Self::VorbisHeaders { headers } => {
                let pkt_len = u64::try_from(packet.len())
                    .map_err(|_| "Vorbis header length overflow".to_owned())?;
                let lease = BudgetLease::reserve("mkv-audio-vorbis-header", pkt_len, false)?;
                let mut owned = Vec::new();
                owned
                    .try_reserve_exact(packet.len())
                    .map_err(|e| format!("Could not allocate Vorbis header ({pkt_len} bytes): {e}"))?;
                owned.extend_from_slice(packet);
                headers.push((owned, lease));
                if headers.len() == 3 {
                    let decoder = ogg::VorbisStreamDecoder::from_headers(
                        &headers[0].0,
                        &headers[1].0,
                        &headers[2].0,
                    )?;
                    // Transitioning drops the buffered header Vecs and their BudgetLeases.
                    *self = Self::VorbisReady(decoder);
                }
                Ok(0)
            }
            Self::OpusReady(decoder) => decoder.decode_packet_frame_count(packet),
            Self::OpusAwaitingHead => {
                let decoder = opus::OpusStreamDecoder::from_head(packet)?;
                *self = Self::OpusReady(decoder);
                Ok(0)
            }
            Self::Mpeg(decoder) => decoder.push_packet_frame_count(packet),
            Self::Pcm { .. } => unreachable!(),
        }
    }
}

/// Stream and verify one uncompressed Matroska PCM block span on disk in
/// memory-budget-sized chunks aligned to `frame_bytes` without loading the
/// whole block into RAM.
#[allow(clippy::too_many_arguments)]
fn stream_verify_pcm_span(
    reader: &mut BufReader<File>,
    offset: u64,
    len: u64,
    frame_bytes: usize,
    bits: u8,
    is_float: bool,
    big_endian: bool,
    cancel: &AtomicBool,
) -> R<u64> {
    let frame_bytes_u64 = u64::try_from(frame_bytes)
        .map_err(|_| "Matroska PCM frame size overflow".to_owned())?;
    let complete_frames = len / frame_bytes_u64;
    if complete_frames == 0 {
        return Ok(0);
    }
    let usable_bytes = complete_frames
        .checked_mul(frame_bytes_u64)
        .ok_or("Matroska PCM span byte length overflow")?;

    let chunk_bytes_u64 = choose_pcm_chunk_bytes(usable_bytes, frame_bytes_u64);
    let chunk_bytes = usize::try_from(chunk_bytes_u64)
        .map_err(|_| "Matroska PCM chunk size exceeds addressable memory".to_owned())?;

    let mut lease = BudgetLease::reserve("mkv-audio-pcm-chunk", chunk_bytes_u64, false)?;
    let mut chunk = Vec::new();
    chunk
        .try_reserve_exact(chunk_bytes)
        .map_err(|e| format!("Could not allocate Matroska PCM chunk ({chunk_bytes} bytes): {e}"))?;
    chunk.resize(chunk_bytes, 0);
    let live_bytes = u64::try_from(chunk.capacity())
        .map_err(|_| "Matroska PCM chunk capacity overflow".to_owned())?;
    lease.resize("mkv-audio-pcm-chunk", live_bytes, false)?;

    reader
        .seek(SeekFrom::Start(offset))
        .map_err(|e| format!("Seek Matroska PCM span at {offset}: {e}"))?;

    let bytes_per_sample = usize::from(bits) / 8;
    let mut remaining = usable_bytes;
    let mut total_frames = 0u64;
    while remaining > 0 {
        check_cancelled(cancel, "PCM audio verification")?;
        let step_u64 = remaining.min(chunk_bytes_u64);
        let step = usize::try_from(step_u64)
            .map_err(|_| "Matroska PCM chunk step overflow".to_owned())?;
        let slice = &mut chunk[..step];
        reader
            .read_exact(slice)
            .map_err(|e| format!("Read Matroska PCM chunk: {e}"))?;
        // Validate every sample conversion identically to `decode_mkv_pcm`.
        for raw in slice.chunks_exact(bytes_per_sample) {
            let _sample = decode_pcm_sample(raw, bits, is_float, big_endian)?;
        }
        let step_frames = step_u64 / frame_bytes_u64;
        total_frames = total_frames
            .checked_add(step_frames)
            .ok_or("Matroska PCM frame count overflow")?;
        remaining = remaining
            .checked_sub(step_u64)
            .ok_or("Matroska PCM remaining byte underflow")?;
    }
    Ok(total_frames)
}

fn choose_pcm_chunk_bytes(usable_bytes: u64, frame_bytes: u64) -> u64 {
    let target = if memory_budget::shared_mode().is_yolo() {
        usable_bytes.min(memory_budget::YOLO_DELIVERY_CHUNK_BYTES as u64)
    } else {
        let headroom = {
            let ledger = memory_budget::shared_ledger()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            ledger.headroom_system()
        };
        let preferred = usable_bytes.min(64 * 1024);
        if headroom == 0 {
            frame_bytes
        } else {
            preferred.min(headroom)
        }
    };
    let aligned = (target / frame_bytes).saturating_mul(frame_bytes);
    aligned.max(frame_bytes)
}

fn decode_pcm_sample(raw: &[u8], bits: u8, is_float: bool, big_endian: bool) -> R<f32> {
    if is_float {
        match bits {
            32 => Ok(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])),
            64 => {
                let mut buf = [0u8; 8];
                buf.copy_from_slice(raw);
                Ok(f64::from_le_bytes(buf) as f32)
            }
            _ => Err(format!("Unsupported Matroska float PCM bit depth {bits}")),
        }
    } else {
        match bits {
            8 => Ok((f32::from(raw[0]) - 128.0) / 128.0),
            16 => {
                let v = if big_endian {
                    i16::from_be_bytes([raw[0], raw[1]])
                } else {
                    i16::from_le_bytes([raw[0], raw[1]])
                };
                Ok(f32::from(v) / 32768.0)
            }
            24 => {
                let v = if big_endian {
                    ((raw[0] as i32) << 16) | ((raw[1] as i32) << 8) | (raw[2] as i32)
                } else {
                    (raw[0] as i32) | ((raw[1] as i32) << 8) | ((raw[2] as i32) << 16)
                };
                let signed = if v & 0x0080_0000 != 0 {
                    v | !0x00FF_FFFF
                } else {
                    v
                };
                Ok(signed as f32 / 8388608.0)
            }
            32 => {
                let v = if big_endian {
                    i32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]])
                } else {
                    i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])
                };
                Ok(v as f32 / 2147483648.0)
            }
            _ => Err(format!("Unsupported Matroska integer PCM bit depth {bits}")),
        }
    }
}

/// Parse the frame spans `(offset, len)` of one Matroska `SimpleBlock` or
/// `Block` directly from the stream without loading its payload bytes into RAM.
fn parse_block_frame_spans_streaming(
    reader: &mut BufReader<File>,
    block_start: u64,
    block_end: u64,
    track_number: u64,
    cancel: &AtomicBool,
) -> R<AccountedVec<(u64, u64)>> {
    let yolo = memory_budget::shared_mode().is_yolo();
    let mut spans = AccountedVec::new("mkv-audio-block-spans", yolo);
    check_cancelled(cancel, "block parse")?;

    let Some((_, tn, _, after_tn)) = read_vint_stream(reader, block_start, block_end)? else {
        return Ok(spans);
    };
    if tn != track_number {
        return Ok(spans);
    }
    let header_end = after_tn
        .checked_add(3)
        .ok_or_else(|| "Matroska block header offset overflow".to_owned())?;
    if header_end > block_end {
        return Ok(spans);
    }
    reader
        .seek(SeekFrom::Start(after_tn))
        .map_err(|e| format!("Seek Matroska block header at {after_tn}: {e}"))?;
    let mut hdr = [0u8; 3];
    reader
        .read_exact(&mut hdr)
        .map_err(|e| format!("Read Matroska block header at {after_tn}: {e}"))?;
    let flags = hdr[2];
    let lacing = (flags >> 1) & 0x03;

    if lacing == 0 {
        let payload_len = block_end
            .checked_sub(header_end)
            .ok_or_else(|| "Matroska block payload length underflow".to_owned())?;
        spans.push((header_end, payload_len))?;
        return Ok(spans);
    }

    let Some(count_byte) = read_byte_stream(reader, header_end, block_end)? else {
        return Ok(spans);
    };
    let mut pos = header_end
        .checked_add(1)
        .ok_or_else(|| "Matroska laced header offset overflow".to_owned())?;
    let frames = usize::from(count_byte) + 1;

    match lacing {
        1 => {
            // Xiph lacing: frame_count - 1 run-length sizes, then frames.
            let mut sizes = AccountedVec::<u64>::try_with_exact_capacity(
                frames.saturating_sub(1),
                "mkv-audio-lace-sizes",
                "Matroska Xiph lace sizes",
                yolo,
            )?;
            for _ in 0..frames - 1 {
                check_cancelled(cancel, "Xiph lacing parse")?;
                let mut size = 0u64;
                loop {
                    let Some(run) = read_byte_stream(reader, pos, block_end)? else {
                        return Ok(AccountedVec::new("mkv-audio-block-spans", yolo));
                    };
                    pos = pos
                        .checked_add(1)
                        .ok_or_else(|| "Matroska Xiph lace offset overflow".to_owned())?;
                    size = size
                        .checked_add(u64::from(run))
                        .ok_or_else(|| "Matroska Xiph lace size overflow".to_owned())?;
                    if run < 255 {
                        break;
                    }
                }
                sizes.push(size)?;
            }
            let mut cursor = pos;
            for &size in sizes.as_slice() {
                let end = cursor
                    .checked_add(size)
                    .ok_or_else(|| "Matroska Xiph frame offset overflow".to_owned())?;
                if end > block_end {
                    return Ok(AccountedVec::new("mkv-audio-block-spans", yolo));
                }
                spans.push((cursor, size))?;
                cursor = end;
            }
            if cursor <= block_end {
                spans.push((cursor, block_end - cursor))?;
            }
        }
        2 => {
            // Fixed-size lacing splits the remaining bytes evenly.
            let remaining = block_end
                .checked_sub(pos)
                .ok_or_else(|| "Matroska fixed-lace remaining underflow".to_owned())?;
            let frames_u64 = frames as u64;
            if frames_u64 == 0 || remaining % frames_u64 != 0 {
                return Ok(spans);
            }
            let size = remaining / frames_u64;
            let mut cursor = pos;
            for _ in 0..frames {
                check_cancelled(cancel, "fixed lacing parse")?;
                let end = cursor
                    .checked_add(size)
                    .ok_or_else(|| "Matroska fixed-lace frame offset overflow".to_owned())?;
                if end > block_end {
                    return Ok(AccountedVec::new("mkv-audio-block-spans", yolo));
                }
                spans.push((cursor, size))?;
                cursor = end;
            }
        }
        3 => {
            // EBML lacing: unsigned first size, then signed VINT deltas.
            let Some((_, first_val, _, next_pos)) = read_vint_stream(reader, pos, block_end)?
            else {
                return Ok(spans);
            };
            pos = next_pos;
            let mut sizes = AccountedVec::<u64>::try_with_exact_capacity(
                frames.saturating_sub(1),
                "mkv-audio-lace-sizes",
                "Matroska EBML lace sizes",
                yolo,
            )?;
            let mut previous = i64::try_from(first_val)
                .map_err(|_| "Matroska EBML lace initial size overflow".to_owned())?;
            sizes.push(first_val)?;
            for _ in 1..frames - 1 {
                check_cancelled(cancel, "EBML lacing parse")?;
                let Some((_, raw_val, width, next_pos)) =
                    read_vint_stream(reader, pos, block_end)?
                else {
                    return Ok(AccountedVec::new("mkv-audio-block-spans", yolo));
                };
                pos = next_pos;
                let range_bits = 7 * width;
                let bias = (1i64 << (range_bits - 1)) - 1;
                let raw_i64 = i64::try_from(raw_val)
                    .map_err(|_| "Matroska EBML lace delta overflow".to_owned())?;
                let delta = raw_i64
                    .checked_sub(bias)
                    .ok_or_else(|| "Matroska EBML lace delta underflow".to_owned())?;
                previous = previous
                    .checked_add(delta)
                    .ok_or_else(|| "Matroska EBML lace size overflow".to_owned())?;
                if previous < 0 {
                    return Ok(AccountedVec::new("mkv-audio-block-spans", yolo));
                }
                sizes.push(previous as u64)?;
            }
            let mut cursor = pos;
            for &size in sizes.as_slice() {
                let end = cursor
                    .checked_add(size)
                    .ok_or_else(|| "Matroska EBML frame offset overflow".to_owned())?;
                if end > block_end {
                    return Ok(AccountedVec::new("mkv-audio-block-spans", yolo));
                }
                spans.push((cursor, size))?;
                cursor = end;
            }
            if cursor <= block_end {
                spans.push((cursor, block_end - cursor))?;
            }
        }
        _ => {}
    }

    Ok(spans)
}

#[allow(clippy::too_many_arguments)]
fn stream_cluster_audio(
    reader: &mut BufReader<File>,
    cluster_start: u64,
    cluster_limit: u64,
    known_size: bool,
    track_number: u64,
    decoder: &mut StreamingAudioDecoder,
    packet_buf: &mut StreamPacketBuffer,
    total_frames: &mut u64,
    cancel: &AtomicBool,
) -> R<u64> {
    let mut pos = cluster_start;
    while pos < cluster_limit {
        check_cancelled(cancel, "cluster scan")?;
        pos = skip_zero_padding_stream(reader, pos, cluster_limit, cancel)?;
        if pos >= cluster_limit {
            break;
        }
        let elem_start = pos;
        let Some((cid, csize, cdata)) =
            read_element_header_stream(reader, pos, cluster_limit)?
        else {
            break;
        };
        if !known_size && terminates_unknown_cluster(cid) {
            return Ok(elem_start);
        }
        let Some(sz) = csize else {
            return Ok(cluster_limit);
        };
        let Some(cend) = cdata.checked_add(sz) else {
            return Err("Matroska cluster child element size overflow".into());
        };
        if cend > cluster_limit {
            // Interrupted recordings can end on a truncated trailing block.
            return Ok(cluster_limit);
        }

        if cid == ID_BLOCK {
            let spans =
                parse_block_frame_spans_streaming(reader, cdata, cend, track_number, cancel)?;
            for &(frame_off, frame_len) in spans.as_slice() {
                let frames = decoder.decode_disk_frame(
                    reader,
                    packet_buf,
                    frame_off,
                    frame_len,
                    cancel,
                )?;
                *total_frames = total_frames
                    .checked_add(frames)
                    .ok_or("Matroska audio frame count overflow")?;
            }
        } else if cid == ID_BLOCK_GROUP {
            let mut gp = cdata;
            while gp < cend {
                check_cancelled(cancel, "block group scan")?;
                gp = skip_zero_padding_stream(reader, gp, cend, cancel)?;
                if gp >= cend {
                    break;
                }
                let Some((bid, bsize, bdata)) = read_element_header_stream(reader, gp, cend)?
                else {
                    break;
                };
                let Some(bsz) = bsize else {
                    break;
                };
                let Some(bend) = bdata.checked_add(bsz) else {
                    return Err("Matroska BlockGroup child size overflow".into());
                };
                if bend > cend {
                    break;
                }
                if bid == ID_BLOCK_IN_GROUP {
                    let spans = parse_block_frame_spans_streaming(
                        reader,
                        bdata,
                        bend,
                        track_number,
                        cancel,
                    )?;
                    for &(frame_off, frame_len) in spans.as_slice() {
                        let frames = decoder.decode_disk_frame(
                            reader,
                            packet_buf,
                            frame_off,
                            frame_len,
                            cancel,
                        )?;
                        *total_frames = total_frames
                            .checked_add(frames)
                            .ok_or("Matroska audio frame count overflow")?;
                    }
                }
                gp = bend;
            }
        }
        pos = cend;
    }
    Ok(pos)
}

/// Verify that an audio-only Matroska file holds genuinely playable, decodable
/// audio by streaming EBML clusters and packets directly from disk through the
/// active R16 memory budget with fallible allocations, checked arithmetic, and
/// cooperative cancellation.
///
/// No full-file read (`fs::read`) or full-track PCM accumulation occurs, and no
/// hard byte caps are imposed: Standard and Performance modes honor the active
/// memory budget while YOLO mode remains uncapped.
pub fn verify_mkv_audio_playable_streaming(
    path: &Path,
    cancel: &AtomicBool,
) -> R<MkvAudioPlayability> {
    check_cancelled(cancel, "audio verification")?;
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    if file_len < 4 {
        return Err("File is not an EBML Matroska container".into());
    }
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut magic = [0u8; 4];
    reader
        .read_exact(&mut magic)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if magic != [0x1A, 0x45, 0xDF, 0xA3] {
        return Err("File is not an EBML Matroska container".into());
    }

    let yolo = memory_budget::shared_mode().is_yolo();
    let mut selected_track: Option<MkvTrackInfo> = None;
    let mut track_private_lease = BudgetLease::empty();
    let mut decoder: Option<StreamingAudioDecoder> = None;
    let mut packet_buf = StreamPacketBuffer::new();
    let mut deferred_clusters: AccountedVec<(u64, u64, bool)> =
        AccountedVec::new("mkv-audio-deferred-clusters", yolo);
    let mut total_frames = 0u64;
    let mut found_segment = false;

    let mut top_pos = 0u64;
    while top_pos < file_len {
        check_cancelled(cancel, "audio verification")?;
        top_pos = skip_zero_padding_stream(&mut reader, top_pos, file_len, cancel)?;
        if top_pos >= file_len {
            break;
        }
        let Some((top_id, top_size, seg_start)) =
            read_element_header_stream(&mut reader, top_pos, file_len)?
        else {
            break;
        };
        let seg_limit = match top_size {
            Some(sz) => seg_start
                .checked_add(sz)
                .ok_or_else(|| "Matroska top-level element size overflow".to_owned())?
                .min(file_len),
            None => file_len,
        };
        if top_id != ID_SEGMENT {
            top_pos = seg_limit;
            continue;
        }
        found_segment = true;

        let mut pos = seg_start;
        while pos < seg_limit {
            check_cancelled(cancel, "audio verification")?;
            pos = skip_zero_padding_stream(&mut reader, pos, seg_limit, cancel)?;
            if pos >= seg_limit {
                break;
            }
            let elem_start = pos;
            let Some((cid, csize, cdata)) =
                read_element_header_stream(&mut reader, pos, seg_limit)?
            else {
                break;
            };
            if top_size.is_none() && cid == ID_EBML {
                pos = elem_start;
                break;
            }
            let known_size = csize.is_some();
            let cend = match csize {
                Some(sz) => {
                    let end = cdata
                        .checked_add(sz)
                        .ok_or_else(|| "Matroska Segment child element size overflow".to_owned())?;
                    if cid == ID_TRACKS && end > seg_limit {
                        return Err("Matroska Tracks element is truncated".into());
                    }
                    end.min(seg_limit)
                }
                None => seg_limit,
            };

            match cid {
                ID_TRACKS if selected_track.is_none() => {
                    let body_len = cend
                        .checked_sub(cdata)
                        .ok_or_else(|| "Matroska Tracks length underflow".to_owned())?;
                    let (body, body_lease) = read_bytes_budgeted(
                        &mut reader,
                        cdata,
                        body_len,
                        "mkv-audio-tracks",
                        cancel,
                    )?;
                    let mut candidates: Vec<MkvTrackInfo> = walk(&body, 0, body.len())
                        .into_iter()
                        .filter(|e| e.id == ID_TRACK_ENTRY)
                        .filter_map(|entry| read_track_info(&body, &entry))
                        .collect();
                    drop(body);
                    drop(body_lease);
                    if candidates.is_empty() {
                        return Err("Matroska file carries no audio track".into());
                    }
                    super::audio_codecs::order_english_first(
                        &mut candidates,
                        |track| track.language,
                        |track| track.channels,
                        |track| track.name.as_str(),
                    );
                    let audio = candidates.remove(0);
                    drop(candidates);
                    let priv_len = u64::try_from(audio.codec_private.capacity())
                        .map_err(|_| "Matroska CodecPrivate capacity overflow".to_owned())?;
                    track_private_lease.resize("mkv-audio-codec-private", priv_len, false)?;
                    let mut dec = StreamingAudioDecoder::new(&audio)?;

                    // Drain any clusters encountered before Tracks.
                    if !deferred_clusters.is_empty() {
                        for &(c_start, c_end, c_known) in deferred_clusters.as_slice() {
                            let _ = stream_cluster_audio(
                                &mut reader,
                                c_start,
                                c_end,
                                c_known,
                                audio.number,
                                &mut dec,
                                &mut packet_buf,
                                &mut total_frames,
                                cancel,
                            )?;
                        }
                        deferred_clusters.clear_and_release();
                    }

                    selected_track = Some(audio);
                    decoder = Some(dec);
                    pos = cend;
                }
                ID_CLUSTER => {
                    if let (Some(audio), Some(dec)) =
                        (selected_track.as_ref(), decoder.as_mut())
                    {
                        pos = stream_cluster_audio(
                            &mut reader,
                            cdata,
                            cend,
                            known_size,
                            audio.number,
                            dec,
                            &mut packet_buf,
                            &mut total_frames,
                            cancel,
                        )?;
                    } else if known_size {
                        deferred_clusters.push((cdata, cend, true))?;
                        pos = cend;
                    } else {
                        // Unknown-size cluster before Tracks: scan element headers only.
                        let mut cp = cdata;
                        while cp < seg_limit {
                            check_cancelled(cancel, "deferred cluster scan")?;
                            cp = skip_zero_padding_stream(&mut reader, cp, seg_limit, cancel)?;
                            if cp >= seg_limit {
                                break;
                            }
                            let sub_start = cp;
                            let Some((sub_id, sub_sz, sub_data)) =
                                read_element_header_stream(&mut reader, cp, seg_limit)?
                            else {
                                break;
                            };
                            if terminates_unknown_cluster(sub_id) {
                                cp = sub_start;
                                break;
                            }
                            let Some(sz) = sub_sz else {
                                cp = seg_limit;
                                break;
                            };
                            let Some(next) = sub_data.checked_add(sz) else {
                                return Err("Matroska deferred cluster child size overflow".into());
                            };
                            if next > seg_limit {
                                cp = seg_limit;
                                break;
                            }
                            cp = next;
                        }
                        deferred_clusters.push((cdata, cp, true))?;
                        pos = cp;
                    }
                }
                _ => {
                    pos = cend;
                }
            }
        }
        top_pos = if top_size.is_none() {
            pos
        } else {
            pos.max(seg_limit)
        };
    }

    if !found_segment {
        return Err("Matroska file carries no Segment".into());
    }
    let (Some(audio), Some(dec)) = (selected_track, decoder) else {
        return Err("Matroska file carries no audio track".into());
    };
    let sample_rate = dec.sample_rate(audio.sample_rate);
    let channels = dec.channels(audio.channels);
    if total_frames == 0 || sample_rate == 0 || channels == 0 {
        return Err("Matroska audio track decoded to zero playable samples".into());
    }
    let duration_ms = total_frames
        .checked_mul(1_000)
        .map(|num| num / u64::from(sample_rate))
        .unwrap_or_else(|| {
            let whole_secs = total_frames / u64::from(sample_rate);
            let rem_frames = total_frames % u64::from(sample_rate);
            whole_secs
                .saturating_mul(1_000)
                .saturating_add(rem_frames.saturating_mul(1_000) / u64::from(sample_rate))
        });

    drop(dec);
    drop(packet_buf);
    drop(deferred_clusters);
    drop(track_private_lease);

    Ok(MkvAudioPlayability {
        codec: audio.codec,
        sample_rate,
        channels,
        audio_frames: total_frames,
        duration_ms,
    })
}