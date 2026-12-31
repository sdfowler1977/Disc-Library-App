//! ASF container reader for streams whose codec is implemented in this crate.
//!
//! ASF packetization is kept separate from codec decoding: packet payloads are
//! reassembled into complete media objects, then passed to the owned MPEG-2,
//! H.264, AAC, AC-3, or PCM decoder. WMV and WMA bitstreams are identified and
//! rejected explicitly because this crate does not yet contain those codecs.

use crate::audio_mastering::Soundtrack;
use crate::footage::Clip;

const HEADER_OBJECT: [u8; 16] = [
    0x30, 0x26, 0xb2, 0x75, 0x8e, 0x66, 0xcf, 0x11, 0xa6, 0xd9, 0x00, 0xaa, 0x00, 0x62, 0xce, 0x6c,
];
const DATA_OBJECT: [u8; 16] = [
    0x36, 0x26, 0xb2, 0x75, 0x8e, 0x66, 0xcf, 0x11, 0xa6, 0xd9, 0x00, 0xaa, 0x00, 0x62, 0xce, 0x6c,
];
const FILE_PROPERTIES: [u8; 16] = [
    0xa1, 0xdc, 0xab, 0x8c, 0x47, 0xa9, 0xcf, 0x11, 0x8e, 0xe4, 0x00, 0xc0, 0x0c, 0x20, 0x53, 0x65,
];
const STREAM_PROPERTIES: [u8; 16] = [
    0x91, 0x07, 0xdc, 0xb7, 0xb7, 0xa9, 0xcf, 0x11, 0x8e, 0xe6, 0x00, 0xc0, 0x0c, 0x20, 0x53, 0x65,
];
const VIDEO_MEDIA: [u8; 16] = [
    0xc0, 0xef, 0x19, 0xbc, 0x4d, 0x5b, 0xcf, 0x11, 0xa8, 0xfd, 0x00, 0x80, 0x5f, 0x5c, 0x44, 0x2b,
];
const AUDIO_MEDIA: [u8; 16] = [
    0x40, 0x9e, 0x69, 0xf8, 0x4d, 0x5b, 0xcf, 0x11, 0xa8, 0xfd, 0x00, 0x80, 0x5f, 0x5c, 0x44, 0x2b,
];

#[derive(Clone)]
enum StreamKind {
    Video(VideoFormat),
    Audio(AudioFormat),
}

#[derive(Clone)]
struct Stream {
    number: u8,
    kind: StreamKind,
}

#[derive(Clone)]
struct VideoFormat {
    fourcc: [u8; 4],
    width: usize,
    height: usize,
    depth: u16,
    compression: u32,
    private: Vec<u8>,
}

#[derive(Clone)]
struct AudioFormat {
    tag: u16,
    channels: usize,
    rate: u32,
    bits: u16,
    block_align: usize,
    private: Vec<u8>,
}

#[derive(Clone)]
struct Sample {
    stream: u8,
    number: u32,
    timestamp: u32,
    bytes: Vec<u8>,
}

struct Assembly {
    stream: u8,
    number: u32,
    timestamp: u32,
    expected: Option<usize>,
    bytes: Vec<u8>,
}

fn u16le(data: &[u8], at: usize) -> Result<u16, String> {
    let value = data.get(at..at + 2).ok_or("Truncated ASF 16-bit field")?;
    Ok(u16::from_le_bytes([value[0], value[1]]))
}

fn u32le(data: &[u8], at: usize) -> Result<u32, String> {
    let value = data.get(at..at + 4).ok_or("Truncated ASF 32-bit field")?;
    Ok(u32::from_le_bytes([value[0], value[1], value[2], value[3]]))
}

fn u64le(data: &[u8], at: usize) -> Result<u64, String> {
    let value = data.get(at..at + 8).ok_or("Truncated ASF 64-bit field")?;
    Ok(u64::from_le_bytes([
        value[0], value[1], value[2], value[3], value[4], value[5], value[6], value[7],
    ]))
}

fn variable(data: &[u8], at: &mut usize, width_code: u8) -> Result<u32, String> {
    let width = match width_code & 3 {
        0 => 0,
        1 => 1,
        2 => 2,
        _ => 4,
    };
    let end = at.checked_add(width).ok_or("ASF integer offset overflow")?;
    let bytes = data.get(*at..end).ok_or("Truncated ASF packet integer")?;
    *at = end;
    Ok(match width {
        0 => 0,
        1 => u32::from(bytes[0]),
        2 => u32::from(u16::from_le_bytes([bytes[0], bytes[1]])),
        _ => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
    })
}

fn object(data: &[u8], at: usize, end: usize) -> Result<([u8; 16], &[u8], usize), String> {
    let header_end = at.checked_add(24).ok_or("ASF object offset overflow")?;
    let header = data
        .get(at..header_end)
        .ok_or("Truncated ASF object header")?;
    let id: [u8; 16] = header[..16]
        .try_into()
        .map_err(|_| "Invalid ASF object identifier")?;
    let size = usize::try_from(u64::from_le_bytes(
        header[16..24]
            .try_into()
            .map_err(|_| "Invalid ASF object size")?,
    ))
    .map_err(|_| "ASF object is too large")?;
    let finish = if size == 0 {
        end
    } else {
        at.checked_add(size).ok_or("ASF object size overflow")?
    };
    if finish < header_end || finish > end {
        return Err("ASF object exceeds its parent".into());
    }
    Ok((id, &data[header_end..finish], finish))
}

fn video_format(data: &[u8]) -> Result<VideoFormat, String> {
    if data.len() < 11 {
        return Err("Truncated ASF video format".into());
    }
    let width = usize::try_from(u32le(data, 0)?).map_err(|_| "ASF picture width overflow")?;
    let height = usize::try_from(u32le(data, 4)?).map_err(|_| "ASF picture height overflow")?;
    let format_size = usize::from(u16le(data, 9)?);
    let format_end = 11usize
        .checked_add(format_size)
        .ok_or("ASF video format size overflow")?;
    let bitmap = data
        .get(11..format_end)
        .ok_or("Truncated ASF bitmap header")?;
    if bitmap.len() < 40 {
        return Err("Truncated ASF bitmap header".into());
    }
    let bitmap_header_size =
        usize::try_from(u32le(bitmap, 0)?).map_err(|_| "ASF bitmap header size overflow")?;
    if bitmap_header_size < 40 || bitmap_header_size > bitmap.len() {
        return Err("Invalid ASF bitmap header size".into());
    }
    let fourcc: [u8; 4] = bitmap[16..20]
        .try_into()
        .map_err(|_| "Truncated ASF video codec identifier")?;
    let depth = u16le(bitmap, 14)?;
    let compression = u32le(bitmap, 16)?;
    Ok(VideoFormat {
        fourcc,
        width,
        height,
        depth,
        compression,
        private: bitmap[bitmap_header_size..].to_vec(),
    })
}

fn audio_format(data: &[u8]) -> Result<AudioFormat, String> {
    if data.len() < 16 {
        return Err("Truncated ASF audio format".into());
    }
    let tag = u16le(data, 0)?;
    let channels = usize::from(u16le(data, 2)?);
    let rate = u32le(data, 4)?;
    let block_align = usize::from(u16le(data, 12)?);
    let bits = u16le(data, 14)?;
    let extra_size = if data.len() >= 18 {
        usize::from(u16le(data, 16)?)
    } else {
        0
    };
    let private_start: usize = if data.len() >= 18 { 18 } else { 16 };
    let private_end = private_start
        .checked_add(extra_size)
        .ok_or("ASF audio extra-data size overflow")?;
    let private = data
        .get(private_start..private_end)
        .ok_or("Truncated ASF audio codec data")?
        .to_vec();
    if channels == 0 || rate == 0 {
        return Err("Invalid ASF audio geometry".into());
    }
    Ok(AudioFormat {
        tag,
        channels,
        rate,
        bits,
        block_align,
        private,
    })
}

fn stream_properties(data: &[u8]) -> Result<Option<Stream>, String> {
    if data.len() < 54 {
        return Err("Truncated ASF stream properties".into());
    }
    let stream_number = (u16le(data, 48)? & 0x7f) as u8;
    if stream_number == 0 {
        return Err("ASF stream number zero is reserved".into());
    }
    let format_len =
        usize::try_from(u32le(data, 40)?).map_err(|_| "ASF stream format is too large")?;
    let format_end = 54usize
        .checked_add(format_len)
        .ok_or("ASF stream format size overflow")?;
    let format = data
        .get(54..format_end)
        .ok_or("Truncated ASF stream-specific format")?;
    let kind = if data[..16] == VIDEO_MEDIA {
        StreamKind::Video(video_format(format)?)
    } else if data[..16] == AUDIO_MEDIA {
        StreamKind::Audio(audio_format(format)?)
    } else {
        return Ok(None);
    };
    Ok(Some(Stream {
        number: stream_number,
        kind,
    }))
}

fn header(data: &[u8]) -> Result<(Vec<Stream>, usize, usize, usize, u64), String> {
    if data.len() < 30 || data[..16] != HEADER_OBJECT {
        return Err("Not an ASF file".into());
    }
    let header_size = usize::try_from(u64le(data, 16)?).map_err(|_| "ASF header is too large")?;
    let header_end = header_size.max(30);
    if header_end > data.len() {
        return Err("Truncated ASF header object".into());
    }
    let count = usize::try_from(u32le(data, 24)?).map_err(|_| "ASF object count overflow")?;
    let mut streams = Vec::new();
    let mut min_packet = 0usize;
    let mut max_packet = 0usize;
    let mut declared_packets = 0u64;
    let mut at = 30usize;
    for _ in 0..count {
        let (id, body, next) = object(data, at, header_end)?;
        if id == STREAM_PROPERTIES {
            if let Some(stream) = stream_properties(body)? {
                if streams
                    .iter()
                    .any(|existing: &Stream| existing.number == stream.number)
                {
                    return Err("Duplicate ASF stream number".into());
                }
                streams.push(stream);
            }
        } else if id == FILE_PROPERTIES {
            if body.len() < 80 {
                return Err("Truncated ASF file properties".into());
            }
            declared_packets = u64le(body, 32)?;
            min_packet = usize::try_from(u32le(body, 68)?)
                .map_err(|_| "ASF minimum packet size overflow")?;
            max_packet = usize::try_from(u32le(body, 72)?)
                .map_err(|_| "ASF maximum packet size overflow")?;
        }
        at = next;
    }
    if at != header_end {
        return Err("ASF header object count or length does not match".into());
    }
    if streams.is_empty() {
        return Err("ASF file has no audio or video stream".into());
    }
    Ok((
        streams,
        header_end,
        min_packet,
        max_packet,
        declared_packets,
    ))
}

fn data_object(data: &[u8], at: usize) -> Result<(&[u8], usize), String> {
    let mut cursor = at;
    while cursor < data.len() {
        let (id, body, next) = object(data, cursor, data.len())?;
        if id == DATA_OBJECT {
            if body.len() < 26 {
                return Err("Truncated ASF data object".into());
            }
            return Ok((body, next));
        }
        if next <= cursor {
            return Err("Invalid ASF top-level object size".into());
        }
        cursor = next;
    }
    Err("ASF file has no data object".into())
}

fn packet_size(data: &[u8], fixed: Option<usize>) -> Result<usize, String> {
    let length = packet_size_header(data, fixed)?;
    if length > data.len() {
        return Err("Invalid ASF packet length".into());
    }
    Ok(length)
}

fn packet_size_header(data: &[u8], fixed: Option<usize>) -> Result<usize, String> {
    let first = *data.first().ok_or("Truncated ASF packet")?;
    let mut at = 0usize;
    let length_flags;
    if first & 0x80 != 0 {
        let correction_type = (first >> 5) & 3;
        let correction_len = match correction_type {
            0 => usize::from(first & 15),
            1 => 1,
            2 => 2,
            _ => 4,
        };
        at = at
            .checked_add(1 + correction_len)
            .ok_or("ASF correction offset overflow")?;
        if at >= data.len() {
            return Err("Truncated ASF error correction data".into());
        }
        length_flags = data[at];
        at += 1;
    } else {
        length_flags = first;
        at = 1;
    }
    let encoded = variable(data, &mut at, (length_flags >> 5) & 3)?;
    let length = if (length_flags >> 5) & 3 == 0 {
        fixed.ok_or("Variable-size ASF packets omit their packet length")?
    } else {
        usize::try_from(encoded).map_err(|_| "ASF packet length overflow")?
    };
    if length < at {
        return Err("Invalid ASF packet length".into());
    }
    Ok(length)
}

fn extract_packet(
    packet: &[u8],
    samples: &mut Vec<Sample>,
    assemblies: &mut Vec<Assembly>,
) -> Result<(), String> {
    extract_packet_admitted(packet, samples, assemblies, &mut |_| Ok(()))
}

fn extract_packet_admitted(
    packet: &[u8],
    samples: &mut Vec<Sample>,
    assemblies: &mut Vec<Assembly>,
    admit: &mut impl FnMut(usize) -> Result<(), String>,
) -> Result<(), String> {
    let first = *packet.first().ok_or("Empty ASF packet")?;
    let mut at = 0usize;
    let length_flags;
    if first & 0x80 != 0 {
        let correction_type = (first >> 5) & 3;
        let correction_len = match correction_type {
            0 => usize::from(first & 15),
            1 => 1,
            2 => 2,
            _ => 4,
        };
        at = at
            .checked_add(1 + correction_len)
            .ok_or("ASF correction offset overflow")?;
        length_flags = *packet.get(at).ok_or("Truncated ASF packet flags")?;
        at += 1;
    } else {
        length_flags = first;
        at = 1;
    }
    let property_flags = *packet.get(at).ok_or("Truncated ASF packet properties")?;
    at += 1;
    let packet_length_code = (length_flags >> 5) & 3;
    let packet_length = usize::try_from(variable(packet, &mut at, packet_length_code)?)
        .map_err(|_| "ASF packet length overflow")?;
    if packet_length_code != 0 && packet_length != packet.len() {
        return Err("ASF packet header length differs from packet boundary".into());
    }
    let _sequence = variable(packet, &mut at, (length_flags >> 1) & 3)?;
    let padding = variable(packet, &mut at, (length_flags >> 3) & 3)? as usize;
    let send_time = u32le(packet, at)?;
    at += 6;
    let packet_end = packet
        .len()
        .checked_sub(padding)
        .ok_or("ASF padding exceeds packet")?;
    if packet_end < at {
        return Err("ASF payload starts beyond packet end".into());
    }
    let multiple = length_flags & 1 != 0;
    let (payload_count, payload_length_type) = if multiple {
        let payload_flags = *packet.get(at).ok_or("Truncated ASF payload count")?;
        at += 1;
        (usize::from(payload_flags & 0x3f), payload_flags >> 6)
    } else {
        (1, 0)
    };
    if payload_count == 0 {
        return Err("ASF packet has no payloads".into());
    }
    if multiple && payload_length_type == 0 {
        return Err("ASF multiple-payload packet omits payload lengths".into());
    }
    for payload_index in 0..payload_count {
        // Older single-object packets counted the header in a leading
        // length. Standard packets put the data length after replicated data.
        let mut legacy = false;
        if multiple && payload_count == 1 {
            let mut cursor = at;
            let length = variable(packet, &mut cursor, payload_length_type)? as usize;
            if cursor.checked_add(length) == Some(packet_end) {
                legacy = true;
                at = cursor;
            }
        }
        let stream_flags = *packet
            .get(at)
            .ok_or("Truncated ASF payload stream number")?;
        at += 1;
        let stream = stream_flags & 0x7f;
        let object_number = variable(packet, &mut at, (property_flags >> 4) & 3)?;
        let offset = variable(packet, &mut at, (property_flags >> 2) & 3)? as usize;
        let replicated_len = variable(packet, &mut at, property_flags & 3)? as usize;
        let replicated_end = at
            .checked_add(replicated_len)
            .ok_or("ASF replicated data overflow")?;
        let replicated = packet
            .get(at..replicated_end)
            .ok_or("Truncated ASF replicated data")?;
        at = replicated_end;
        let payload_end = if multiple && !legacy {
            let length = variable(packet, &mut at, payload_length_type)? as usize;
            if length == 0 {
                return Err("ASF multiple-payload packet has an empty payload".into());
            }
            at.checked_add(length)
                .ok_or("ASF payload length overflow")?
        } else {
            packet_end
        };
        if payload_end > packet_end || payload_end < at {
            return Err("ASF payload exceeds packet".into());
        }
        if replicated_len == 1 {
            let presentation =
                u32::try_from(offset).map_err(|_| "ASF presentation time overflow")?;
            let delta = u32::from(replicated[0]);
            let mut sub_index = 0u32;
            while at < payload_end {
                let size = usize::from(*packet.get(at).ok_or("Truncated ASF sub-payload size")?);
                at += 1;
                let finish = at.checked_add(size).ok_or("ASF sub-payload overflow")?;
                if finish > payload_end {
                    return Err("Truncated ASF sub-payload".into());
                }
                let bytes = packet.get(at..finish).ok_or("Truncated ASF sub-payload")?;
                samples
                    .try_reserve(1)
                    .map_err(|_| "ASF sample index allocation failed")?;
                let mut stored = Vec::new();
                stored
                    .try_reserve_exact(bytes.len())
                    .map_err(|_| "ASF sample allocation failed")?;
                stored.extend_from_slice(bytes);
                samples.push(Sample {
                    stream,
                    number: object_number.wrapping_add(sub_index),
                    timestamp: presentation.wrapping_add(sub_index.wrapping_mul(delta)),
                    bytes: stored,
                });
                at = finish;
                sub_index = sub_index.wrapping_add(1);
            }
        } else {
            let bytes = packet
                .get(at..payload_end)
                .ok_or("Truncated ASF payload bytes")?;
            let mut timestamp = send_time;
            let mut expected = None;
            if replicated_len >= 8 {
                let size = usize::try_from(u32le(replicated, 0)?)
                    .map_err(|_| "ASF media object size overflow")?;
                expected = Some(size);
                timestamp = u32le(replicated, 4)?;
            }
            let assembly_bytes = assemblies
                .iter()
                .map(|assembly| assembly.bytes.capacity())
                .sum::<usize>();
            let existing = assemblies.iter_mut().rev().find(|assembly| {
                assembly.stream == stream
                    && assembly.number == object_number
                    && assembly.bytes.len() == offset
                    && assembly
                        .expected
                        .is_none_or(|size| assembly.bytes.len() < size)
            });
            let assembly = if let Some(assembly) = existing {
                assembly
            } else {
                if offset != 0 {
                    return Err("ASF media object starts with a missing fragment".into());
                }
                assemblies
                    .try_reserve(1)
                    .map_err(|_| "ASF assembly index allocation failed")?;
                assemblies.push(Assembly {
                    stream,
                    number: object_number,
                    timestamp,
                    expected,
                    bytes: Vec::new(),
                });
                assemblies
                    .last_mut()
                    .ok_or("ASF media object allocation failed")?
            };
            if assembly
                .expected
                .is_some_and(|size| offset + bytes.len() > size)
            {
                return Err("ASF media object fragment exceeds its declared size".into());
            }
            admit(assembly_bytes.saturating_add(bytes.len()))?;
            assembly
                .bytes
                .try_reserve_exact(bytes.len())
                .map_err(|_| "ASF assembly allocation failed")?;
            assembly.bytes.extend_from_slice(bytes);
            if assembly
                .expected
                .is_some_and(|size| assembly.bytes.len() == size)
            {
                samples
                    .try_reserve(1)
                    .map_err(|_| "ASF sample index allocation failed")?;
                samples.push(Sample {
                    stream: assembly.stream,
                    number: assembly.number,
                    timestamp: assembly.timestamp,
                    bytes: std::mem::take(&mut assembly.bytes),
                });
                assembly.expected = Some(0);
            } else if assembly.expected.is_none() && offset == 0 {
                samples
                    .try_reserve(1)
                    .map_err(|_| "ASF sample index allocation failed")?;
                samples.push(Sample {
                    stream: assembly.stream,
                    number: assembly.number,
                    timestamp: assembly.timestamp,
                    bytes: std::mem::take(&mut assembly.bytes),
                });
                assembly.expected = Some(0);
            }
            at = payload_end;
        }
        if multiple {
            if at != payload_end {
                return Err("ASF multiple-payload length does not match".into());
            }
        }
        if payload_index + 1 == payload_count {
            at = packet_end;
        }
    }
    Ok(())
}

fn pcm_samples(data: &[u8], format: &AudioFormat) -> Result<Vec<f32>, String> {
    let width = usize::from(format.bits / 8);
    if width == 0
        || data.len() % width != 0
        || (format.block_align > 0 && data.len() % format.block_align != 0)
    {
        return Err("Invalid ASF PCM sample alignment".into());
    }
    data.chunks_exact(width)
        .map(|sample| match (format.tag, format.bits) {
            (1, 8) => Ok((f32::from(sample[0]) - 128.0) / 128.0),
            (1, 16) => Ok(f32::from(i16::from_le_bytes([sample[0], sample[1]])) / 32768.0),
            (1, 24) => {
                let raw = i32::from_le_bytes([
                    sample[0],
                    sample[1],
                    sample[2],
                    if sample[2] & 0x80 != 0 { 0xff } else { 0 },
                ]);
                Ok(raw as f32 / 8_388_608.0)
            }
            (1, 32) => Ok(i32::from_le_bytes(
                sample.try_into().map_err(|_| "Invalid ASF PCM sample")?,
            ) as f32
                / 2_147_483_648.0),
            (3, 32) => {
                let value =
                    f32::from_le_bytes(sample.try_into().map_err(|_| "Invalid ASF float sample")?);
                if value.is_finite() {
                    Ok(value)
                } else {
                    Err("Nonfinite ASF PCM sample".into())
                }
            }
            _ => Err(format!(
                "Unsupported ASF PCM tag {}, {} bits",
                format.tag, format.bits
            )),
        })
        .collect()
}

fn decode_video(
    format: &VideoFormat,
    samples: &[Sample],
    stream: u8,
) -> Result<(usize, usize, Vec<Vec<u8>>, (u32, u32)), String> {
    let mut samples = samples
        .iter()
        .filter(|sample| sample.stream == stream)
        .cloned()
        .collect::<Vec<_>>();
    samples.sort_by_key(|sample| (sample.timestamp, sample.number));
    if samples.is_empty() {
        return Err("ASF video stream contains no complete media objects".into());
    }
    let codec = &format.fourcc;
    if matches!(codec, b"WMV1" | b"WMV2" | b"WMV3" | b"WVC1") {
        return Err(format!(
            "ASF video codec {} is identified, but the owned WMV/VC-1 decoder is not implemented",
            String::from_utf8_lossy(codec)
        ));
    }
    if matches!(codec, b"MPG2" | b"MPEG" | b"PIM2") {
        let elementary = samples
            .iter()
            .flat_map(|sample| sample.bytes.iter().copied())
            .collect::<Vec<_>>();
        let mut decoder = crate::media_pipeline::mpeg2::Mpeg2Reader::new();
        decoder.push(&elementary);
        decoder.finish();
        let mut frames = Vec::new();
        let mut shape = None;
        loop {
            let pictures = decoder.next_pictures()?;
            if pictures.is_empty() {
                break;
            }
            for picture in pictures {
                let dimensions = (picture.width, picture.height);
                if shape.is_some_and(|previous| previous != dimensions) {
                    return Err("ASF MPEG-2 picture dimensions change".into());
                }
                shape = Some(dimensions);
                frames.push(crate::media_pipeline::color::yuv420p_to_rgb24(
                    &picture.y,
                    &picture.cb,
                    &picture.cr,
                    picture.width,
                    picture.height,
                )?);
            }
        }
        let (width, height) = shape.ok_or("ASF MPEG-2 stream contains no decodable pictures")?;
        let fps = crate::media_pipeline::mpeg2::frame_rate(&elementary).unwrap_or((25, 1));
        return Ok((width, height, frames, fps));
    }
    if matches!(codec, b"H264" | b"AVC1" | b"avc1") {
        let mut decoder =
            crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(&format.private)?;
        let mut frames = Vec::new();
        let mut shape = None;
        for sample in &samples {
            let decoded = decoder.decode_avcc_sample(&sample.bytes)?;
            let dimensions = (decoded.width, decoded.height);
            if shape.is_some_and(|previous| previous != dimensions) {
                return Err("ASF H.264 picture dimensions change".into());
            }
            shape = Some(dimensions);
            frames.push(crate::media_pipeline::color::yuv420p_to_rgb24(
                &decoded.y,
                &decoded.u,
                &decoded.v,
                decoded.width,
                decoded.height,
            )?);
        }
        let (width, height) = shape.ok_or("ASF H.264 stream contains no pictures")?;
        return Ok((width, height, frames, sample_rate(&samples)));
    }
    if (codec == b"DIB " || format.compression == 0) && matches!(format.depth, 24 | 32) {
        let mut frames = Vec::with_capacity(samples.len());
        for sample in &samples {
            frames.push(decode_bitmap(
                &sample.bytes,
                format.width,
                format.height,
                format.depth,
            )?);
        }
        return Ok((format.width, format.height, frames, sample_rate(&samples)));
    }
    Err(format!(
        "Unsupported ASF video codec {}",
        String::from_utf8_lossy(codec)
    ))
}

fn sample_rate(samples: &[Sample]) -> (u32, u32) {
    if samples.len() < 2 {
        return (25, 1);
    }
    let first = u64::from(samples[0].timestamp);
    let last = u64::from(samples[samples.len() - 1].timestamp);
    let Some(elapsed) = last.checked_sub(first).filter(|elapsed| *elapsed > 0) else {
        return (25, 1);
    };
    let Some(numerator) = u64::try_from(samples.len() - 1)
        .ok()
        .and_then(|count| count.checked_mul(1000))
    else {
        return (25, 1);
    };
    let mut a = numerator;
    let mut b = elapsed;
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    if a == 0 {
        return (25, 1);
    }
    match (u32::try_from(numerator / a), u32::try_from(elapsed / a)) {
        (Ok(rate), Ok(scale)) if rate > 0 && scale > 0 => (rate, scale),
        _ => (25, 1),
    }
}

pub(crate) fn decode_bitmap(
    data: &[u8],
    width: usize,
    height: usize,
    depth: u16,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err("Invalid ASF bitmap dimensions".into());
    }
    let pixel_bytes = usize::from(depth / 8);
    let row = width
        .checked_mul(pixel_bytes)
        .ok_or("ASF bitmap row overflow")?;
    let stride = row.checked_add(3).ok_or("ASF bitmap stride overflow")? & !3;
    let needed = stride
        .checked_mul(height)
        .ok_or("ASF bitmap size overflow")?;
    if data.len() < needed {
        return Err("Truncated ASF bitmap frame".into());
    }
    let count = width
        .checked_mul(height)
        .and_then(|value| value.checked_mul(3))
        .ok_or("ASF bitmap output overflow")?;
    let mut rgb = Vec::new();
    rgb.try_reserve_exact(count)
        .map_err(|_| "Unable to allocate ASF bitmap output")?;
    rgb.resize(count, 0u8);
    for y in 0..height {
        let source_y = height - 1 - y;
        for x in 0..width {
            let input = source_y * stride + x * pixel_bytes;
            let output = (y * width + x) * 3;
            rgb[output..output + 3].copy_from_slice(&[
                data[input + 2],
                data[input + 1],
                data[input],
            ]);
        }
    }
    Ok(rgb)
}

fn decode_audio(stream: &Stream, samples: &[Sample]) -> Result<Option<Soundtrack>, String> {
    let StreamKind::Audio(format) = &stream.kind else {
        return Ok(None);
    };
    let mut packets = samples
        .iter()
        .filter(|sample| sample.stream == stream.number)
        .cloned()
        .collect::<Vec<_>>();
    packets.sort_by_key(|sample| (sample.timestamp, sample.number));
    if packets.is_empty() {
        return Ok(None);
    }
    let mut sound = match format.tag {
        1 | 3 => {
            let data = packets
                .iter()
                .flat_map(|packet| packet.bytes.iter().copied())
                .collect::<Vec<_>>();
            let pcm = pcm_samples(&data, format)?;
            if pcm.len() % format.channels != 0 {
                return Err("ASF PCM channel alignment mismatch".into());
            }
            Soundtrack::new(format.rate, format.channels, pcm)
        }
        0x0050 => {
            let bytes = packets
                .iter()
                .flat_map(|packet| packet.bytes.iter().copied())
                .collect::<Vec<_>>();
            let pcm = crate::media_pipeline::mp2::decode_pcm(&bytes)?;
            Soundtrack::new(pcm.sample_rate, pcm.channels, pcm.samples)
        }
        0x00ff | 0x1601 => {
            if format.tag == 0x00ff && format.private.len() >= 2 {
                crate::media_pipeline::aac_lc::validate_aac_lc_config(&format.private)?;
            } else if format.tag == 0x1601 && format.private.len() >= 14 {
                crate::media_pipeline::aac_lc::validate_aac_lc_config(&format.private[12..])?;
            }
            let frames = packets
                .iter()
                .map(|packet| packet.bytes.clone())
                .collect::<Vec<_>>();
            let pcm = crate::media_pipeline::aac_lc::decode_audio_with_rate(
                &frames,
                format.channels,
                format.rate,
            )?;
            Soundtrack::new(format.rate, format.channels, pcm)
        }
        0x1600 => {
            let mut frames = Vec::new();
            for packet in &packets {
                frames.extend(split_adts(&packet.bytes)?);
            }
            let pcm = crate::media_pipeline::aac_lc::decode_audio_with_rate(
                &frames,
                format.channels,
                format.rate,
            )?;
            Soundtrack::new(format.rate, format.channels, pcm)
        }
        0x2000 => {
            let bytes = packets
                .iter()
                .flat_map(|packet| packet.bytes.iter().copied())
                .collect::<Vec<_>>();
            let pcm = crate::media_pipeline::ac3::decode_pcm(&bytes)?;
            let frame_count = pcm.planes.first().map_or(0, Vec::len);
            let mut interleaved = Vec::with_capacity(frame_count * pcm.channels);
            for frame in 0..frame_count {
                for channel in &pcm.planes {
                    interleaved.push(f32::from(channel[frame]) / 32768.0);
                }
            }
            Soundtrack::new(pcm.sample_rate, pcm.channels, interleaved)
        }
        0x0160..=0x0163 => {
            return Err(format!(
                "ASF WMA tag 0x{:04x} is identified, but the owned WMA decoder is not implemented",
                format.tag
            ));
        }
        tag => return Err(format!("Unsupported ASF audio format tag 0x{tag:04x}")),
    };
    if !format.private.is_empty() {
        sound.name = "Sound".into();
    }
    Ok(Some(sound))
}

fn split_adts(data: &[u8]) -> Result<Vec<Vec<u8>>, String> {
    let mut frames = Vec::new();
    let mut at = 0usize;
    while at < data.len() {
        let header = data
            .get(at..at + 7)
            .ok_or("Truncated ASF AAC ADTS header")?;
        if header[0] != 0xff || header[1] & 0xf6 != 0xf0 {
            return Err("Invalid ASF AAC ADTS sync word".into());
        }
        let profile = (header[2] >> 6) & 0x03;
        if profile != 1 {
            return Err("Only AAC-LC audio is decodable".into());
        }
        let header_size = if header[1] & 1 == 0 { 9usize } else { 7usize };
        let frame_size = (usize::from(header[3] & 3) << 11)
            | (usize::from(header[4]) << 3)
            | usize::from(header[5] >> 5);
        if frame_size < header_size {
            return Err("Invalid ASF AAC ADTS frame length".into());
        }
        let end = at.checked_add(frame_size).ok_or("ASF AAC frame overflow")?;
        let frame = data.get(at..end).ok_or("Truncated ASF AAC ADTS frame")?;
        frames.push(frame[header_size..].to_vec());
        at = end;
    }
    if frames.is_empty() {
        return Err("ASF AAC stream contains no ADTS frames".into());
    }
    Ok(frames)
}

#[cfg(test)]
pub(crate) fn stream_video_samples(
    bytes: &[u8],
    mut emit: impl FnMut([u8; 4], usize, usize, u16, u32, &[u8], u32, &[u8]) -> Result<(), String>,
) -> Result<(), String> {
    let (streams, header_end, minimum, maximum, declared_packets) = header(bytes)?;
    let video = streams
        .iter()
        .find(|stream| matches!(stream.kind, StreamKind::Video(_)))
        .ok_or("ASF file has no video stream")?;
    let StreamKind::Video(format) = &video.kind else {
        return Err("Invalid ASF video stream".into());
    };
    let (data_body, _) = data_object(bytes, header_end)?;
    let declared = u64le(data_body, 16)?;
    let count = if declared == 0 {
        declared_packets
    } else {
        declared
    };
    let packet_bytes = data_body.get(26..).ok_or("Truncated ASF packet data")?;
    let fixed = (minimum > 0 && minimum == maximum).then_some(minimum);
    let mut samples = Vec::new();
    let mut assemblies = Vec::new();
    let mut at = 0usize;
    let mut processed = 0u64;
    let mut emitted = 0usize;
    while at < packet_bytes.len() && (count == 0 || processed < count) {
        let size = packet_size(&packet_bytes[at..], fixed)?;
        let end = at.checked_add(size).ok_or("ASF packet offset overflow")?;
        let packet = packet_bytes
            .get(at..end)
            .ok_or("Truncated ASF data packet")?;
        emitted += process_video_packet(
            packet,
            video.number,
            format,
            &mut samples,
            &mut assemblies,
            &mut |_| Ok(()),
            &mut emit,
        )?;
        at = end;
        processed += 1;
    }
    if processed == 0 || (count != 0 && processed != count) {
        return Err("ASF packet count does not match data object".into());
    }
    if assemblies.iter().any(|assembly| {
        assembly
            .expected
            .is_some_and(|size| size != 0 && size != assembly.bytes.len())
            || (assembly.expected.is_none() && !assembly.bytes.is_empty())
    }) {
        return Err("ASF data ends with an incomplete media object".into());
    }
    if emitted == 0 {
        return Err("ASF video stream contains no complete media objects".into());
    }
    Ok(())
}

fn process_video_packet(
    packet: &[u8],
    stream: u8,
    format: &VideoFormat,
    samples: &mut Vec<Sample>,
    assemblies: &mut Vec<Assembly>,
    admit: &mut impl FnMut(usize) -> Result<(), String>,
    emit: &mut impl FnMut([u8; 4], usize, usize, u16, u32, &[u8], u32, &[u8]) -> Result<(), String>,
) -> Result<usize, String> {
    extract_packet_admitted(packet, samples, assemblies, admit)?;
    let mut emitted = 0;
    for sample in samples.drain(..) {
        if sample.stream == stream {
            emit(
                format.fourcc,
                format.width,
                format.height,
                format.depth,
                format.compression,
                &format.private,
                sample.timestamp,
                &sample.bytes,
            )?;
            emitted += 1;
        }
    }
    assemblies.retain(|assembly| assembly.expected != Some(0));
    Ok(emitted)
}

pub(crate) fn stream_video_file<Rd: std::io::Read + std::io::Seek>(
    file: &mut Rd,
    file_len: u64,
    mut admit: impl FnMut(usize, usize, usize) -> Result<(), String>,
    mut poll: impl FnMut() -> Result<(), String>,
    mut emit: impl FnMut(
        [u8; 4],
        usize,
        usize,
        u16,
        u32,
        &[u8],
        u32,
        &[u8],
        usize,
    ) -> Result<(), String>,
) -> Result<(), String> {
    use std::io::SeekFrom;
    if file_len < 30 {
        return Err("Truncated ASF header".into());
    }
    let mut first = [0u8; 30];
    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    file.read_exact(&mut first).map_err(|e| e.to_string())?;
    let header_len = usize::try_from(u64le(&first, 16)?).map_err(|_| "ASF header size overflow")?;
    if header_len < 30 || header_len as u64 > file_len {
        return Err("Truncated ASF header object".into());
    }
    admit(header_len, 0, 0)?;
    let mut header_bytes = Vec::new();
    header_bytes
        .try_reserve_exact(header_len)
        .map_err(|_| "ASF header allocation failed")?;
    header_bytes.resize(header_len, 0);
    header_bytes[..30].copy_from_slice(&first);
    file.read_exact(&mut header_bytes[30..])
        .map_err(|e| e.to_string())?;
    let (streams, _, min_packet, max_packet, declared_packets) = header(&header_bytes)?;
    let video = streams
        .iter()
        .find(|s| matches!(s.kind, StreamKind::Video(_)))
        .ok_or("ASF file has no video stream")?;
    let StreamKind::Video(format) = &video.kind else {
        return Err("Invalid ASF video stream".into());
    };
    let mut object_at = header_len as u64;
    let (data_start, data_end, declared) = loop {
        if object_at.checked_add(24).is_none_or(|n| n > file_len) {
            return Err("ASF file has no data object".into());
        }
        let mut object_header = [0u8; 24];
        file.seek(SeekFrom::Start(object_at))
            .map_err(|e| e.to_string())?;
        file.read_exact(&mut object_header)
            .map_err(|e| e.to_string())?;
        let raw_size = u64le(&object_header, 16)?;
        let object_end = if raw_size == 0 {
            file_len
        } else {
            object_at
                .checked_add(raw_size)
                .ok_or("ASF object size overflow")?
        };
        if object_end > file_len || object_end < object_at + 24 {
            return Err("ASF object exceeds file".into());
        }
        if object_header[..16] == DATA_OBJECT {
            if object_at + 50 > object_end {
                return Err("Truncated ASF data object".into());
            }
            let mut prefix = [0u8; 26];
            file.read_exact(&mut prefix).map_err(|e| e.to_string())?;
            break (object_at + 50, object_end, u64le(&prefix, 16)?);
        }
        object_at = object_end;
    };
    let count = if declared == 0 {
        declared_packets
    } else {
        declared
    };
    let fixed = (min_packet > 0 && min_packet == max_packet).then_some(min_packet);
    let mut at = data_start;
    let mut processed = 0u64;
    let mut emitted = 0usize;
    let mut samples = Vec::new();
    let mut assemblies = Vec::new();
    while at < data_end && (count == 0 || processed < count) {
        poll()?;
        let prefix_len = (data_end - at).min(24) as usize;
        let mut prefix = [0u8; 24];
        file.seek(SeekFrom::Start(at)).map_err(|e| e.to_string())?;
        file.read_exact(&mut prefix[..prefix_len])
            .map_err(|e| e.to_string())?;
        let size = packet_size_header(&prefix[..prefix_len], fixed)?;
        let end = at
            .checked_add(size as u64)
            .ok_or("ASF packet offset overflow")?;
        if end > data_end {
            return Err("Truncated ASF data packet".into());
        }
        admit(header_len, size, 0)?;
        let mut packet = Vec::new();
        packet
            .try_reserve_exact(size)
            .map_err(|_| "ASF packet allocation failed")?;
        packet.resize(size, 0);
        file.seek(SeekFrom::Start(at)).map_err(|e| e.to_string())?;
        file.read_exact(&mut packet).map_err(|e| e.to_string())?;
        let resident = std::cell::Cell::new(0usize);
        emitted += process_video_packet(
            &packet,
            video.number,
            format,
            &mut samples,
            &mut assemblies,
            &mut |bytes| {
                admit(header_len, size, bytes)?;
                resident.set(resident.get().max(bytes));
                Ok(())
            },
            &mut |codec, w, h, depth, compression, private, timestamp, sample| {
                emit(
                    codec,
                    w,
                    h,
                    depth,
                    compression,
                    private,
                    timestamp,
                    sample,
                    header_len
                        .saturating_mul(2)
                        .saturating_add(size.saturating_mul(64))
                        .saturating_add(resident.get()),
                )
            },
        )?;
        at = end;
        processed += 1;
    }
    if processed == 0 || (count != 0 && processed != count) {
        return Err("ASF packet count does not match data object".into());
    }
    if assemblies.iter().any(|a| {
        a.expected.is_some_and(|n| n != 0 && n != a.bytes.len())
            || (a.expected.is_none() && !a.bytes.is_empty())
    }) {
        return Err("ASF data ends with an incomplete media object".into());
    }
    if emitted == 0 {
        return Err("ASF video stream contains no complete media objects".into());
    }
    Ok(())
}

pub(crate) fn decode(bytes: &[u8]) -> Result<Clip, String> {
    let (streams, header_end, minimum, maximum, declared_packets) = header(bytes)?;
    let (data_body, _) = data_object(bytes, header_end)?;
    let packet_count =
        usize::try_from(u64le(data_body, 16)?).map_err(|_| "ASF packet count overflow")?;
    let packet_count = if packet_count == 0 {
        usize::try_from(declared_packets).map_err(|_| "ASF packet count overflow")?
    } else {
        packet_count
    };
    let packet_bytes = data_body.get(26..).ok_or("Truncated ASF packet data")?;
    let fixed_size = if minimum > 0 && minimum == maximum {
        Some(minimum)
    } else {
        None
    };
    let mut samples = Vec::new();
    let mut assemblies = Vec::new();
    let mut at = 0usize;
    let mut processed = 0usize;
    while at < packet_bytes.len() && (packet_count == 0 || processed < packet_count) {
        let size = packet_size(&packet_bytes[at..], fixed_size)?;
        let end = at.checked_add(size).ok_or("ASF packet offset overflow")?;
        let packet = packet_bytes
            .get(at..end)
            .ok_or("Truncated ASF data packet")?;
        extract_packet(packet, &mut samples, &mut assemblies)?;
        at = end;
        processed += 1;
    }
    if processed == 0 {
        return Err("ASF data object contains no packets".into());
    }
    if packet_count != 0 && processed != packet_count {
        return Err("ASF packet count does not match data object".into());
    }
    if assemblies.iter().any(|assembly| {
        (assembly
            .expected
            .is_some_and(|size| size != 0 && size != assembly.bytes.len()))
            || (assembly.expected.is_none() && !assembly.bytes.is_empty())
    }) {
        return Err("ASF data ends with an incomplete media object".into());
    }
    let video = streams
        .iter()
        .find(|stream| matches!(stream.kind, StreamKind::Video(_)))
        .ok_or("ASF file has no video stream")?;
    let StreamKind::Video(video_format) = &video.kind else {
        return Err("Invalid ASF video stream".into());
    };
    let (width, height, frames, fps) = decode_video(video_format, &samples, video.number)?;
    if frames.is_empty() {
        return Err("ASF video stream contains no decodable pictures".into());
    }
    let mut audio = Vec::new();
    for stream in &streams {
        if let Some(sound) = decode_audio(stream, &samples)? {
            audio.push(sound);
        }
    }
    Ok(Clip {
        width,
        height,
        fps,
        frames,
        audio,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};

    fn object(id: &[u8; 16], body: &[u8]) -> Vec<u8> {
        let mut bytes = id.to_vec();
        bytes.extend_from_slice(&(u64::try_from(body.len() + 24).unwrap()).to_le_bytes());
        bytes.extend_from_slice(body);
        bytes
    }

    fn stream_properties(number: u16, kind: [u8; 16], format: &[u8]) -> Vec<u8> {
        let mut body = kind.to_vec();
        body.extend_from_slice(&[0; 16]);
        body.extend_from_slice(&0u64.to_le_bytes());
        body.extend_from_slice(&u32::try_from(format.len()).unwrap().to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&number.to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(format);
        object(&STREAM_PROPERTIES, &body)
    }

    fn bitmap_stream(number: u16, width: u32, height: u32, fourcc: &[u8; 4]) -> Vec<u8> {
        let mut bitmap = vec![0u8; 40];
        bitmap[..4].copy_from_slice(&40u32.to_le_bytes());
        bitmap[4..8].copy_from_slice(&width.to_le_bytes());
        bitmap[8..12].copy_from_slice(&height.to_le_bytes());
        bitmap[12..14].copy_from_slice(&1u16.to_le_bytes());
        bitmap[14..16].copy_from_slice(&24u16.to_le_bytes());
        bitmap[16..20].copy_from_slice(fourcc);
        let mut format = Vec::new();
        format.extend_from_slice(&width.to_le_bytes());
        format.extend_from_slice(&height.to_le_bytes());
        format.push(0);
        format.extend_from_slice(&40u16.to_le_bytes());
        format.extend_from_slice(&bitmap);
        stream_properties(number, VIDEO_MEDIA, &format)
    }

    fn audio_stream(number: u16) -> Vec<u8> {
        let mut format = vec![0u8; 18];
        format[..2].copy_from_slice(&1u16.to_le_bytes());
        format[2..4].copy_from_slice(&1u16.to_le_bytes());
        format[4..8].copy_from_slice(&8000u32.to_le_bytes());
        format[8..12].copy_from_slice(&16000u32.to_le_bytes());
        format[12..14].copy_from_slice(&2u16.to_le_bytes());
        format[14..16].copy_from_slice(&16u16.to_le_bytes());
        stream_properties(number, AUDIO_MEDIA, &format)
    }

    fn packet(stream: u8, number: u8, data: &[u8], packet_size: usize) -> Vec<u8> {
        let used = 21usize.checked_add(data.len()).unwrap();
        let padding = packet_size.checked_sub(used).unwrap();
        let mut packet = vec![0x08, 0x55, u8::try_from(padding).unwrap()];
        packet.extend_from_slice(&[0; 6]);
        packet.extend_from_slice(&[stream, number, 0, 8]);
        packet.extend_from_slice(&u32::try_from(data.len()).unwrap().to_le_bytes());
        packet.extend_from_slice(&0u32.to_le_bytes());
        packet.extend_from_slice(data);
        packet.resize(packet_size, 0);
        packet
    }

    fn file(video_data: &[u8], audio_data: &[u8], fourcc: &[u8; 4]) -> Vec<u8> {
        let video_header = bitmap_stream(1, 16, 16, fourcc);
        let audio_header = audio_stream(2);
        let mut file_properties = vec![0u8; 80];
        file_properties[32..40].copy_from_slice(&2u64.to_le_bytes());
        let packet_size = 21usize
            .checked_add(video_data.len())
            .unwrap()
            .max(21usize.checked_add(audio_data.len()).unwrap());
        let video_packet = packet(1, 0, video_data, packet_size);
        let audio_packet = packet(2, 1, audio_data, packet_size);
        file_properties[68..72].copy_from_slice(&(packet_size as u32).to_le_bytes());
        file_properties[72..76].copy_from_slice(&(packet_size as u32).to_le_bytes());
        let mut children = object(&FILE_PROPERTIES, &file_properties);
        children.extend_from_slice(&video_header);
        children.extend_from_slice(&audio_header);
        let mut header_body = Vec::new();
        header_body.extend_from_slice(&3u32.to_le_bytes());
        header_body.extend_from_slice(&[1, 2]);
        header_body.extend_from_slice(&children);
        let mut header_object = HEADER_OBJECT.to_vec();
        header_object
            .extend_from_slice(&(u64::try_from(header_body.len() + 24).unwrap()).to_le_bytes());
        header_object.extend_from_slice(&header_body);
        let mut data_body = vec![0u8; 26];
        data_body[16..24].copy_from_slice(&2u64.to_le_bytes());
        data_body.extend_from_slice(&video_packet);
        data_body.extend_from_slice(&audio_packet);
        let data_object = object(&DATA_OBJECT, &data_body);
        header_object.extend_from_slice(&data_object);
        header_object
    }

    #[test]
    fn demuxes_asf_packets_and_decodes_real_mpeg2_and_pcm() {
        let video = generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 16,
            height: 16,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 1,
            telecined: false,
            letterboxed: false,
            luma_level: 128,
        });
        let audio = [0x00, 0x40, 0x00, 0xc0];
        let clip = decode(&file(&video, &audio, b"MPG2")).expect("decode ASF streams");
        assert_eq!((clip.width, clip.height), (16, 16));
        assert_eq!(clip.frames.len(), 1);
        assert_eq!(clip.frames[0].len(), 16 * 16 * 3);
        assert_eq!(clip.audio.len(), 1);
        assert_eq!(clip.audio[0].samples.len(), 2);
        assert!(clip.audio[0].samples[0] > 0.0);
    }

    #[test]
    fn streams_video_objects_without_collecting_audio_packets() {
        let video = generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 16,
            height: 16,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 1,
            telecined: false,
            letterboxed: false,
            luma_level: 128,
        });
        let bytes = file(&video, &[0x00, 0x40, 0x00, 0xc0], b"MPG2");
        let mut seen = 0;
        stream_video_samples(
            &bytes,
            |codec, width, height, _, _, _, timestamp, sample| {
                assert_eq!(codec, *b"MPG2");
                assert_eq!((width, height), (16, 16));
                assert_eq!(timestamp, 0);
                assert_eq!(sample, video);
                seen += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(seen, 1);
        let mut cursor = std::io::Cursor::new(&bytes);
        let mut streamed = 0;
        stream_video_file(
            &mut cursor,
            bytes.len() as u64,
            |header, packet, assembly| {
                assert!(header <= bytes.len());
                assert!(packet <= bytes.len());
                assert!(assembly <= bytes.len());
                Ok(())
            },
            || Ok(()),
            |codec, w, h, _, _, _, _, sample, _| {
                assert_eq!((codec, w, h), (*b"MPG2", 16, 16));
                assert_eq!(sample, video);
                streamed += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(streamed, seen);
    }

    #[test]
    fn identifies_wmv_without_fabricating_a_picture() {
        let result = decode(&file(&[0; 16], &[0; 4], b"WMV3"));
        let error = result.expect_err("WMV3 requires a real video decoder");
        assert!(error.contains("WMV3"), "{error}");
        assert!(error.contains("not implemented"), "{error}");
    }

    #[test]
    fn rejects_truncated_asf_objects_and_packet_fragments() {
        assert!(decode(&HEADER_OBJECT).is_err());
        assert!(packet_size(&[0], None).is_err());
    }

    #[test]
    fn separate_lengths_follow_each_stream_header_in_a_shared_packet() {
        let mut packet = vec![0x01, 0x55];
        packet.extend_from_slice(&[0; 6]);
        packet.push(0x82);
        for stream in [1, 2] {
            packet.extend_from_slice(&[stream, 0, 0, 8]);
            packet.extend_from_slice(&3u32.to_le_bytes());
            packet.extend_from_slice(&42u32.to_le_bytes());
            packet.extend_from_slice(&3u16.to_le_bytes());
            packet.extend_from_slice(&[stream; 3]);
        }
        let mut samples = Vec::new();
        extract_packet(&packet, &mut samples, &mut Vec::new()).unwrap();
        assert_eq!(samples.len(), 2);
        for sample in &samples {
            assert_eq!(sample.timestamp, 42);
            assert_eq!(sample.bytes, [sample.stream; 3]);
        }
    }

    #[test]
    fn reads_multiple_payload_lengths_after_the_length_field() {
        let media = [1, 0, 0, 8, 3, 0, 0, 0, 100, 0, 0, 0, 0xaa, 0xbb, 0xcc];
        let mut packet = vec![0x09, 0x55, 0];
        packet.extend_from_slice(&[0; 6]);
        packet.extend_from_slice(&[0x41, media.len() as u8]);
        packet.extend_from_slice(&media);
        let mut samples = Vec::new();
        let mut assemblies = Vec::new();
        extract_packet(&packet, &mut samples, &mut assemblies).expect("valid multiple payload");
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].stream, 1);
        assert_eq!(samples[0].timestamp, 100);
        assert_eq!(samples[0].bytes, [0xaa, 0xbb, 0xcc]);
    }

    #[test]
    fn splits_adts_frames_into_raw_aac_access_units() {
        let mut first = [0u8; 9];
        first[0] = 0xff;
        first[1] = 0xf1;
        first[2] = 0x50;
        first[4] = 1;
        first[5] = 0x20;
        first[7..].copy_from_slice(&[0x12, 0x34]);
        let mut second = first;
        second[7..].copy_from_slice(&[0x56, 0x78]);
        let mut stream = first.to_vec();
        stream.extend_from_slice(&second);
        let frames = split_adts(&stream).expect("two complete ADTS frames");
        assert_eq!(frames, vec![vec![0x12, 0x34], vec![0x56, 0x78]]);
    }

    #[test]
    fn estimates_picture_rate_from_presentation_times() {
        let samples = vec![
            Sample {
                stream: 1,
                number: 0,
                timestamp: 100,
                bytes: Vec::new(),
            },
            Sample {
                stream: 1,
                number: 1,
                timestamp: 140,
                bytes: Vec::new(),
            },
        ];
        assert_eq!(sample_rate(&samples), (25, 1));
    }
}
