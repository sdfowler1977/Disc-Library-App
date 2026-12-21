//! ASF container reader for streams whose codec is implemented in this crate.
//!
//! ASF packetization is kept separate from codec decoding: packet payloads are
//! reassembled into complete media objects, then passed to the owned MPEG-2,
//! H.264, AAC, AC-3, or PCM decoder. Progressive WMV and VC-1 intra pictures
//! share block and prediction syntax. Unsupported streams fail before publication.

#[path = "asf/intra.rs"]
mod intra;
#[path = "asf/vc1.rs"]
mod vc1;
#[path = "asf/vc1_bidirectional.rs"]
mod vc1_bidirectional;
#[path = "asf/vc1_motion.rs"]
mod vc1_motion;
#[path = "asf/vc1_tables.rs"]
mod vc1_tables;
#[path = "asf/vlc.rs"]
mod vlc;
#[path = "asf/wmv_tables.rs"]
mod wmv_tables;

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
    language: [u8; 3],
    frame_ticks: u64,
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
    // Some ASF writers count codec initialization bytes in biSize itself.
    let private_start = match &fourcc {
        b"WMV1" | b"WMV2" | b"WMV3" | b"WVC1" | b"WMVA" => 40,
        _ => bitmap_header_size,
    };
    let mut private = bitmap[private_start..].to_vec();
    private.extend_from_slice(&data[format_end..]);
    Ok(VideoFormat {
        fourcc,
        width,
        height,
        depth,
        compression,
        private,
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
        language: *b"und",
        frame_ticks: 0,
        kind,
    }))
}

// Language lists and extended stream properties can occur in either order.
#[derive(Default)]
struct StreamMetadata {
    languages: Vec<[u8; 3]>,
    properties: std::collections::BTreeMap<u8, (usize, u64)>,
}

impl StreamMetadata {
    fn extension(&mut self, data: &[u8]) -> Result<(), String> {
        const LANGUAGES: [u8; 16] = [
            0xa9, 0x46, 0x43, 0x7c, 0xe0, 0xef, 0xfc, 0x4b, 0xb2, 0x29, 0x39, 0x3e, 0xde, 0x41,
            0x5c, 0x85,
        ];
        const EXTENDED: [u8; 16] = [
            0xcb, 0xa5, 0xe6, 0x14, 0x72, 0xc6, 0x32, 0x43, 0x83, 0x99, 0xa9, 0x69, 0x52, 0x06,
            0x5b, 0x5a,
        ];
        let mut at = 22;
        if data.len() < at || data.len() - at != u32le(data, 18)? as usize {
            return Err("Invalid ASF header extension length".into());
        }
        while at < data.len() {
            let (id, body, next) = object(data, at, data.len())?;
            if id == LANGUAGES {
                let count = u16le(body, 0)?;
                let mut pos = 2;
                for _ in 0..count {
                    let len = usize::from(*body.get(pos).ok_or("Truncated ASF language length")?);
                    pos += 1;
                    let bytes = body
                        .get(pos..pos + len)
                        .filter(|_| len % 2 == 0)
                        .ok_or("Invalid ASF language length")?;
                    let units = bytes
                        .chunks_exact(2)
                        .map(|b| u16::from_le_bytes([b[0], b[1]]))
                        .collect::<Vec<_>>();
                    let label =
                        String::from_utf16(&units).map_err(|_| "Invalid ASF language label")?;
                    let label = label
                        .trim_end_matches('\0')
                        .split(['-', '_'])
                        .next()
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    let code = match label.as_bytes() {
                        &[a, b] => crate::playback::iso639_2(u16::from_be_bytes([a, b]) as u64)
                            .as_bytes()
                            .try_into()
                            .unwrap_or(*b"und"),
                        &[a, b, c] if label.bytes().all(|c| c.is_ascii_lowercase()) => [a, b, c],
                        _ => *b"und",
                    };
                    self.languages.push(code);
                    pos += len;
                }
            } else if id == EXTENDED {
                let number = (u16le(body, 48)? & 0x7f) as u8;
                self.properties
                    .insert(number, (u16le(body, 50)? as usize, u64le(body, 52)?));
            }
            at = next;
        }
        Ok(())
    }
}

fn header(data: &[u8]) -> Result<(Vec<Stream>, usize, usize, usize, u64), String> {
    if data.len() < 30 || data[..16] != HEADER_OBJECT {
        return Err("Not an ASF file".into());
    }
    let header_size = usize::try_from(u64le(data, 16)?).map_err(|_| "ASF header is too large")?;
    if header_size < 30 {
        return Err("Invalid ASF header object size".into());
    }
    let header_end = header_size;
    if header_end > data.len() {
        return Err("Truncated ASF header object".into());
    }
    let count = usize::try_from(u32le(data, 24)?).map_err(|_| "ASF object count overflow")?;
    let mut streams = Vec::new();
    let mut metadata = StreamMetadata::default();
    const EXTENSION: [u8; 16] = [
        0xb5, 0x03, 0xbf, 0x5f, 0x2e, 0xa9, 0xcf, 0x11, 0x8e, 0xe3, 0x00, 0xc0, 0x0c, 0x20, 0x53,
        0x65,
    ];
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
        } else if id == EXTENSION {
            metadata.extension(body)?;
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
    for stream in &mut streams {
        if let Some(&(index, ticks)) = metadata.properties.get(&stream.number) {
            stream.frame_ticks = ticks;
            if let Some(&language) = metadata.languages.get(index) {
                stream.language = language;
            }
        }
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
    if length < at || length > data.len() {
        return Err("Invalid ASF packet length".into());
    }
    Ok(length)
}

fn extract_packet(
    packet: &[u8],
    samples: &mut Vec<Sample>,
    assemblies: &mut Vec<Assembly>,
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
                samples.push(Sample {
                    stream,
                    number: object_number.wrapping_add(sub_index),
                    timestamp: presentation.wrapping_add(sub_index.wrapping_mul(delta)),
                    bytes: bytes.to_vec(),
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
            assembly.bytes.extend_from_slice(bytes);
            if assembly
                .expected
                .is_some_and(|size| assembly.bytes.len() == size)
            {
                samples.push(Sample {
                    stream: assembly.stream,
                    number: assembly.number,
                    timestamp: assembly.timestamp,
                    bytes: std::mem::take(&mut assembly.bytes),
                });
                assembly.expected = Some(0);
            } else if assembly.expected.is_none() && offset == 0 {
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

struct Bits<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Bits<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    fn read(&mut self, count: usize) -> Result<u32, String> {
        if count > 32
            || self
                .position
                .checked_add(count)
                .zip(self.bytes.len().checked_mul(8))
                .is_none_or(|(end, limit)| end > limit)
        {
            return Err(format!(
                "Truncated ASF video bitstream at bit {}, requested {count}, total {}",
                self.position,
                self.bytes.len().saturating_mul(8)
            ));
        }
        let mut value = 0u32;
        for _ in 0..count {
            let bit = (self.bytes[self.position / 8] >> (7 - self.position % 8)) & 1;
            value = (value << 1) | u32::from(bit);
            self.position += 1;
        }
        Ok(value)
    }

    fn read012(&mut self) -> Result<u8, String> {
        if self.read(1)? == 0 {
            Ok(0)
        } else {
            Ok(1 + self.read(1)? as u8)
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Wmv2Header {
    slices: usize,
    payload_bit: usize,
    intra: bool,
    quantizer: u8,
    coefficient_table: Option<(u8, u8)>,
    dc_table: Option<u8>,
    joint_transform: bool,
}

struct Wmv2PredictedHeader {
    skipped: Vec<bool>,
    payload_bit: usize,
    pattern_table: u8,
    coefficient_table: Option<u8>,
    dc_table: u8,
    motion_table: u8,
    mspel: bool,
    alternative_motion: bool,
    transform: Option<u8>,
}

fn wmv2_predicted_header(
    private: &[u8],
    sample: &[u8],
    width: usize,
    height: usize,
) -> Result<Wmv2PredictedHeader, String> {
    let first = wmv2_header(private, sample)?;
    if first.intra {
        return Err("WMV2 predicted parser received an intra picture".into());
    }
    let mw = width.div_ceil(16);
    let mh = height.div_ceil(16);
    let count = mw
        .checked_mul(mh)
        .ok_or("WMV2 macroblock geometry overflow")?;
    if count == 0 {
        return Err("Empty WMV2 predicted picture".into());
    }
    let mut seq = Bits::new(private);
    seq.read(16)?;
    let motion_precision = seq.read(1)? != 0;
    seq.read(1)?;
    let block_transform = seq.read(1)? != 0;
    seq.read(1)?;
    let alternative_motion = seq.read(1)? != 0;
    let per_mb_table = seq.read(1)? != 0;
    let mut bits = Bits::new(sample);
    bits.position = first.payload_bit;
    let kind = bits.read(2)?;
    let mut skipped = Vec::new();
    skipped
        .try_reserve_exact(count)
        .map_err(|_| "WMV2 skip-map allocation failed")?;
    skipped.resize(count, false);
    match kind {
        0 => {}
        1 => {
            for value in &mut skipped {
                *value = bits.read(1)? != 0;
            }
        }
        2 => {
            for row in 0..mh {
                let all = bits.read(1)? != 0;
                for col in 0..mw {
                    skipped[row * mw + col] = all || bits.read(1)? != 0;
                }
            }
        }
        _ => {
            for col in 0..mw {
                let all = bits.read(1)? != 0;
                for row in 0..mh {
                    skipped[row * mw + col] = all || bits.read(1)? != 0;
                }
            }
        }
    }
    let pattern_code = bits.read012()? as usize;
    let pattern_table = match first.quantizer {
        1..=10 => [0, 2, 1][pattern_code],
        11..=20 => [1, 0, 2][pattern_code],
        _ => [2, 1, 0][pattern_code],
    };
    let mspel = motion_precision && bits.read(1)? != 0;
    let transform = if block_transform {
        if bits.read(1)? == 0 {
            None
        } else {
            Some(bits.read012()?)
        }
    } else {
        Some(0)
    };
    let coefficient_table = if per_mb_table && bits.read(1)? != 0 {
        None
    } else {
        Some(bits.read012()?)
    };
    let dc_table = bits.read(1)? as u8;
    let motion_table = bits.read(1)? as u8;
    Ok(Wmv2PredictedHeader {
        skipped,
        payload_bit: bits.position,
        pattern_table,
        coefficient_table,
        dc_table,
        motion_table,
        mspel,
        alternative_motion,
        transform,
    })
}

fn decode_vc1(format: &VideoFormat, samples: &[Sample]) -> Result<Vec<Vec<u8>>, String> {
    if format.private.len() < 4 {
        return Err("Missing WMV3 sequence header".into());
    }
    let mut frames = Vec::new();
    frames
        .try_reserve_exact(samples.len())
        .map_err(|_| "VC-1 frame allocation failed")?;
    let mut past: Option<intra::Planes> = None;
    let mut future: Option<(intra::Planes, Vec<vc1_motion::MotionVector>)> = None;
    let mut rounding = 1u8;
    for sample in samples {
        match vc1::picture_kind(&sample.bytes, &format.private)? {
            vc1::PictureKind::Intra => {
                if let Some((picture, _)) = future.take() {
                    frames.push(picture.rgb()?);
                }
                let picture = intra::decode(format, &sample.bytes)?;
                frames.push(picture.rgb()?);
                past = Some(picture);
                rounding = 1;
            }
            vc1::PictureKind::Predicted => {
                if let Some((picture, _)) = future.take() {
                    frames.push(picture.rgb()?);
                    past = Some(picture);
                }
                let anchor = past
                    .as_ref()
                    .ok_or("VC-1 P picture has no past reference")?;
                rounding ^= 1;
                future = Some(vc1::decode_predicted_with_motion(
                    &sample.bytes,
                    &format.private,
                    anchor,
                    rounding,
                )?);
            }
            vc1::PictureKind::Bidirectional => {
                if vc1_bidirectional::is_bi(&sample.bytes, &format.private)? {
                    let picture = vc1_bidirectional::decode_bi(format, &sample.bytes)?;
                    frames.push(picture.rgb()?);
                    continue;
                }
                let previous = past
                    .as_ref()
                    .ok_or("VC-1 B picture has no past reference")?;
                let (next, vectors) = future
                    .as_ref()
                    .ok_or("VC-1 B picture has no future reference")?;
                let picture = vc1_bidirectional::decode_with_motion(
                    &sample.bytes,
                    &format.private,
                    previous,
                    next,
                    vectors,
                    rounding,
                )?;
                frames.push(picture.rgb()?);
            }
            vc1::PictureKind::Skipped => {
                let picture = future
                    .as_ref()
                    .map(|v| &v.0)
                    .or(past.as_ref())
                    .ok_or("VC-1 skipped picture has no reference")?;
                frames.push(picture.rgb()?);
            }
        }
    }
    if let Some((picture, _)) = future {
        frames.push(picture.rgb()?);
    }
    Ok(frames)
}

fn wmv2_header(private: &[u8], sample: &[u8]) -> Result<Wmv2Header, String> {
    if private.len() < 4 {
        return Err("WMV2 codec private data is missing".into());
    }
    let mut sequence = Bits::new(private);
    let _frame_rate = sequence.read(5)?;
    let _bit_rate = sequence.read(11)?;
    let _motion_precision = sequence.read(1)?;
    let _loop_filter = sequence.read(1)?;
    let _block_transform = sequence.read(1)?;
    let joint_transform_enabled = sequence.read(1)? != 0;
    let _motion_prediction = sequence.read(1)?;
    let per_macroblock_table = sequence.read(1)? != 0;
    let slices = sequence.read(3)?;
    if slices == 0 {
        return Err("WMV2 sequence has no slices".into());
    }
    let mut bits = Bits::new(sample);
    let intra = bits.read(1)? == 0;
    if intra {
        let _picture_code = bits.read(7)?;
    }
    let quantizer = bits.read(5)? as u8;
    if quantizer == 0 {
        return Err("WMV2 picture quantizer is zero".into());
    }
    if !intra {
        return Ok(Wmv2Header {
            slices: slices as usize,
            payload_bit: bits.position,
            intra,
            quantizer,
            coefficient_table: None,
            dc_table: None,
            joint_transform: false,
        });
    }
    let joint_transform = joint_transform_enabled && bits.read(1)? != 0;
    let mut coefficient_table = None;
    let mut dc_table = None;
    if !joint_transform {
        let table_per_macroblock = per_macroblock_table && bits.read(1)? != 0;
        if !table_per_macroblock {
            coefficient_table = Some((bits.read012()?, bits.read012()?));
        }
        dc_table = Some(bits.read(1)? as u8);
    }
    Ok(Wmv2Header {
        slices: slices as usize,
        payload_bit: bits.position,
        intra,
        quantizer,
        coefficient_table,
        dc_table,
        joint_transform,
    })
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
    if codec == b"WMV3" {
        let frames = decode_vc1(format, &samples)?;
        return Ok((format.width, format.height, frames, sample_rate(&samples)));
    }
    if codec == b"WMV2" {
        let mut frames: Vec<Vec<u8>> = Vec::new();
        frames
            .try_reserve_exact(samples.len())
            .map_err(|_| "ASF frame allocation failed")?;
        let mut reference: Option<intra::Planes> = None;
        let mut wmv_no_rounding = true;
        for sample in &samples {
            let heading = wmv2_header(&format.private, &sample.bytes)?;
            if !heading.intra {
                wmv_no_rounding = !wmv_no_rounding;
                let prediction = wmv2_predicted_header(
                    &format.private,
                    &sample.bytes,
                    format.width,
                    format.height,
                )?;
                if prediction.skipped.iter().all(|skip| *skip) {
                    let picture = reference
                        .as_ref()
                        .ok_or("WMV2 skipped picture has no reference")?;
                    frames.push(picture.rgb()?);
                    continue;
                }
                let previous = reference
                    .as_ref()
                    .ok_or("WMV2 predicted picture has no reference")?;
                let picture = intra::decode_predicted(
                    format,
                    &sample.bytes,
                    previous,
                    &prediction,
                    wmv_no_rounding,
                )?;
                frames.push(picture.rgb()?);
                reference = Some(picture);
                continue;
            }
            let picture = intra::decode(format, &sample.bytes)?;
            frames.push(picture.rgb()?);
            reference = Some(picture);
            wmv_no_rounding = true;
        }
        return Ok((format.width, format.height, frames, sample_rate(&samples)));
    }
    if matches!(codec, b"WMV1" | b"WVC1" | b"WMVA") {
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

fn decode_bitmap(data: &[u8], width: usize, height: usize, depth: u16) -> Result<Vec<u8>, String> {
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
        0x00ff | 0x1601 => {
            let frames = packets
                .iter()
                .map(|packet| packet.bytes.clone())
                .collect::<Vec<_>>();
            let pcm = crate::media_pipeline::decode_audio(&frames, format.channels)?;
            Soundtrack::new(format.rate, format.channels, pcm)
        }
        0x1600 => {
            let mut frames = Vec::new();
            for packet in &packets {
                frames.extend(split_adts(&packet.bytes)?);
            }
            let pcm = crate::media_pipeline::decode_audio(&frames, format.channels)?;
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
    sound.language = stream.language;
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

pub(super) fn decode(bytes: &[u8]) -> Result<Clip, String> {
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
    let (width, height, frames, mut fps) = decode_video(video_format, &samples, video.number)?;
    if video.frame_ticks != 0 {
        let mut a = 10_000_000;
        let mut b = video.frame_ticks;
        while b != 0 {
            (a, b) = (b, a % b);
        }
        fps = (
            (10_000_000 / a) as u32,
            u32::try_from(video.frame_ticks / a)
                .map_err(|_| "ASF picture clock exceeds supported precision")?,
        );
    }
    if frames.is_empty() {
        return Err("ASF video stream contains no decodable pictures".into());
    }
    let mut audio = Vec::new();
    for stream in &streams {
        if let Some(sound) = decode_audio(stream, &samples)? {
            audio.push(sound);
        }
    }
    audio.sort_by_key(|sound| !sound.language.eq_ignore_ascii_case(b"eng"));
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

    #[test]
    #[ignore = "Requires ASF_INTRA and ASF_INTRA_RGB reference media"]
    fn reconstructs_intra_reference() {
        let input = std::fs::read(std::env::var("ASF_INTRA").unwrap()).unwrap();
        let expected = std::fs::read(std::env::var("ASF_INTRA_RGB").unwrap()).unwrap();
        let clip = decode(&input).expect("decode intra ASF");
        let pixels = clip.frames.concat();
        assert_eq!(pixels.len(), expected.len());
        let errors: Vec<_> = pixels
            .iter()
            .zip(&expected)
            .map(|(a, b)| a.abs_diff(*b) as usize)
            .collect();
        let mean = errors.iter().sum::<usize>() as f64 / errors.len() as f64;
        eprintln!(
            "frames {} audio {} mean {} max {}",
            clip.frames.len(),
            clip.audio.len(),
            mean,
            errors.iter().max().unwrap()
        );
        assert_eq!(clip.frames.len(), 5);
        assert_eq!(clip.audio.len(), 2);
        assert!(mean < 2.0, "pixel mean error {mean}");
    }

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
    fn identifies_wmv_without_fabricating_a_picture() {
        let result = decode(&file(&[0; 16], &[0; 4], b"WMV3"));
        let error = result.expect_err("WMV3 requires a sequence header");
        assert!(error.contains("WMV3"), "{error}");
        assert!(error.contains("sequence header"), "{error}");
    }

    #[test]
    #[ignore = "Needs ASF_REFERENCE pointing at the two-picture WMV2 reference"]
    fn recognizes_external_compressed_reference() {
        let path = std::env::var("ASF_REFERENCE").expect("ASF_REFERENCE");
        let bytes = std::fs::read(path).expect("read ASF reference");
        let (streams, header_end, minimum, maximum, declared) = header(&bytes).expect("ASF header");
        let video = streams
            .iter()
            .find_map(|stream| match &stream.kind {
                StreamKind::Video(format) => Some(format),
                _ => None,
            })
            .expect("video stream");
        assert_eq!(&video.fourcc, b"WMV2");
        let (body, _) = data_object(&bytes, header_end).expect("data object");
        let packet_count = usize::try_from(u64le(body, 16).unwrap())
            .unwrap()
            .max(declared as usize);
        let fixed = (minimum > 0 && minimum == maximum).then_some(minimum);
        let mut samples = Vec::new();
        let mut assemblies = Vec::new();
        let mut at = 26;
        for _ in 0..packet_count {
            let size = packet_size(&body[at..], fixed).expect("packet size");
            extract_packet(&body[at..at + size], &mut samples, &mut assemblies).expect("packet");
            at += size;
        }
        let video_samples = samples
            .iter()
            .filter(|sample| sample.stream == 1)
            .collect::<Vec<_>>();
        assert_eq!(video_samples.len(), 2);
        assert_eq!(
            video_samples
                .iter()
                .map(|sample| sample.bytes.len())
                .collect::<Vec<_>>(),
            [941, 236]
        );
        let first =
            wmv2_header(&video.private, &video_samples[0].bytes).expect("first WMV2 header");
        let second =
            wmv2_header(&video.private, &video_samples[1].bytes).expect("second WMV2 header");
        assert!(first.intra);
        assert!(!second.intra);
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
