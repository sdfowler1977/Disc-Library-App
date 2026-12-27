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

use super::aac_lc;
use super::audio_codecs::{flac, mpeg_audio, ogg, opus, PcmTrack};
use super::stream::R;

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