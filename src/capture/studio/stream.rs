//! Streaming outputs: endpoint parsing, FLV muxing, the RTMP chunk encoder
//! and authenticated live packet transport.
//!
//! RTMP carries FLV tags, so both record and stream outputs speak the same
//! packet language: an FLV-tagged packet is chunked onto an RTMP connection,
//! while encoded packets cross the authenticated live link. Everything here is a pure byte function
//! except the connection helpers, and the connection helpers run against a
//! loopback server in the tests, so the whole wire path is proven without a
//! live endpoint.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs, UdpSocket};
use std::net::SocketAddr;
use std::time::{Duration, Instant};

use super::super::frame::R;
use super::encoder::{Packet, PacketKind, PacketSink};

/// Which tracks a streaming output carries.
///
/// The picture track joins the stream once an encoder feeds encoded video
/// into the packet stream. Until then the picture packets carry the
/// composited frame itself, which no receiver can decode, so a stream that
/// is asked for the sound alone carries the sound alone and says so in its
/// container header.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StreamTracks {
    /// The picture track.
    pub video: bool,
    /// The sound track.
    pub audio: bool,
}

impl StreamTracks {
    /// The picture and the sound.
    pub const BOTH: StreamTracks = StreamTracks {
        video: true,
        audio: true,
    };
    /// The sound alone.
    pub const AUDIO_ONLY: StreamTracks = StreamTracks {
        video: false,
        audio: true,
    };

    /// Whether a packet of this kind belongs on the stream.
    pub fn carries(&self, kind: PacketKind) -> bool {
        match kind {
            PacketKind::Audio => self.audio,
            _ => self.video,
        }
    }
}

/// A parsed stream endpoint: rtmp, rtmps or srt with its connection details.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Endpoint {
    Rtmp {
        host: String,
        port: u16,
        app: String,
        stream: String,
    },
    Rtmps {
        host: String,
        port: u16,
        app: String,
        stream: String,
    },
    Srt {
        host: String,
        port: u16,
        stream_id: String,
        mode: Option<String>,
    },
}

impl Endpoint {
    /// Parse an rtmp, rtmps or srt address. The application and stream key
    /// come from the path segments; the SRT stream id comes from the
    /// `streamid` query parameter or, failing that, from a path segment.
    pub fn parse(url: &str) -> R<Self> {
        let trimmed = url.trim();
        let lower = trimmed.to_ascii_lowercase();
        let (scheme, rest) = if lower.starts_with("rtmps://") {
            ("rtmps", &trimmed["rtmps://".len()..])
        } else if lower.starts_with("rtmp://") {
            ("rtmp", &trimmed["rtmp://".len()..])
        } else if lower.starts_with("srt://") {
            ("srt", &trimmed["srt://".len()..])
        } else {
            return Err(format!(
                "The stream endpoint must be an rtmp, rtmps or srt address: {url}"
            ));
        };
        let (authority, remainder) = match rest.find(|c| c == '/' || c == '?') {
            Some(index) => (&rest[..index], &rest[index..]),
            None => (rest, ""),
        };
        match scheme {
            "srt" => {
                let (host, port) = split_host_port(authority, 9_710)?;
                let (path_part, query) = match remainder.find('?') {
                    Some(index) => (&remainder[..index], &remainder[index + 1..]),
                    None => (remainder, ""),
                };
                let mut stream_id = String::new();
                let mut mode = None;
                for pair in query.split('&') {
                    if let Some((key, value)) = pair.split_once('=') {
                        if key.eq_ignore_ascii_case("streamid") {
                            stream_id = value.to_owned();
                        } else if key.eq_ignore_ascii_case("mode") {
                            if !matches!(value, "caller" | "listener" | "rendezvous" | "live") {
                                return Err("SRT mode must be caller, listener or rendezvous".into());
                            }
                            mode = Some(if value == "live" { "caller" } else { value }.to_owned());
                        }
                    }
                }
                if stream_id.is_empty() {
                    stream_id = path_part.trim_matches('/').to_owned();
                }
                Ok(Endpoint::Srt {
                    host,
                    port,
                    stream_id,
                    mode,
                })
            }
            _ => {
                let default_port = if scheme == "rtmps" { 443 } else { 1_935 };
                let (host, port) = split_host_port(authority, default_port)?;
                let segments: Vec<&str> = remainder
                    .trim_start_matches('/')
                    .split('/')
                    .filter(|segment| !segment.is_empty())
                    .collect();
                if segments.len() < 2 {
                    return Err(format!(
                        "The {scheme} endpoint needs an application and a stream key: {url}"
                    ));
                }
                let app = segments[0].to_owned();
                let stream = segments[1..].join("/");
                if scheme == "rtmps" {
                    Ok(Endpoint::Rtmps { host, port, app, stream })
                } else {
                    Ok(Endpoint::Rtmp { host, port, app, stream })
                }
            }
        }
    }

    pub fn scheme(&self) -> &'static str {
        match self {
            Endpoint::Rtmp { .. } => "rtmp",
            Endpoint::Rtmps { .. } => "rtmps",
            Endpoint::Srt { .. } => "srt",
        }
    }

    pub fn host(&self) -> &str {
        match self {
            Endpoint::Rtmp { host, .. } => host,
            Endpoint::Rtmps { host, .. } => host,
            Endpoint::Srt { host, .. } => host,
        }
    }

    pub fn port(&self) -> u16 {
        match self {
            Endpoint::Rtmp { port, .. } => *port,
            Endpoint::Rtmps { port, .. } => *port,
            Endpoint::Srt { port, .. } => *port,
        }
    }

    /// The application and stream key of an RTMP endpoint.
    pub fn rtmp_parts(&self) -> Option<(&str, &str)> {
        match self {
            Endpoint::Rtmp { app, stream, .. } => Some((app, stream)),
            Endpoint::Rtmps { app, stream, .. } => Some((app, stream)),
            Endpoint::Srt { .. } => None,
        }
    }
}

/// Split `host[:port]`, applying `default_port` when none is given. Bracketed
/// IPv6 literals are supported.
fn split_host_port(authority: &str, default_port: u16) -> R<(String, u16)> {
    if authority.is_empty() {
        return Err("The stream endpoint names no host".into());
    }
    let (host, port_text) = if let Some(rest) = authority.strip_prefix('[') {
        let close = rest
            .find(']')
            .ok_or("The stream endpoint holds an unterminated IPv6 host")?;
        let host = format!("[{}]", &rest[..close]);
        match rest[close + 1..].strip_prefix(':') {
            Some(port) => (host, Some(port)),
            None => (host, None),
        }
    } else {
        match authority.split_once(':') {
            Some((host, port)) => (host.to_owned(), Some(port)),
            None => (authority.to_owned(), None),
        }
    };
    if host.is_empty() {
        return Err("The stream endpoint names no host".into());
    }
    let port = match port_text {
        Some(text) => text
            .parse::<u16>()
            .map_err(|_| format!("The stream endpoint holds a bad port: {text}"))?,
        None => default_port,
    };
    if port == 0 {
        return Err("The stream endpoint port must be between 1 and 65535".into());
    }
    Ok((host, port))
}

// -- FLV --------------------------------------------------------------------

/// The FLV header: signature, version 1, the audio/video flag bits and the
/// 9-byte header length.
pub fn flv_header(has_audio: bool, has_video: bool) -> Vec<u8> {
    let mut flags = 0u8;
    if has_audio {
        flags |= 0x04;
    }
    if has_video {
        flags |= 0x01;
    }
    let mut out = vec![b'F', b'L', b'V', 1, flags];
    out.extend_from_slice(&9u32.to_be_bytes());
    out
}

/// One FLV tag: the 11-byte tag header, the payload, then the 4-byte
/// previous-tag size the container demands after every tag.
pub fn flv_tag(kind: u8, timestamp_ms: u32, payload: &[u8]) -> Vec<u8> {
    let size = payload.len() as u32;
    let ts24 = timestamp_ms & 0x00FF_FFFF;
    let mut out = Vec::with_capacity(15 + payload.len());
    out.push(kind);
    out.push((size >> 16) as u8);
    out.push((size >> 8) as u8);
    out.push(size as u8);
    out.push((ts24 >> 16) as u8);
    out.push((ts24 >> 8) as u8);
    out.push(ts24 as u8);
    out.push((timestamp_ms >> 24) as u8);
    out.extend_from_slice(&[0, 0, 0]);
    out.extend_from_slice(payload);
    out.extend_from_slice(&(11 + size).to_be_bytes());
    out
}

/// The FLV video-tag payload for one AVC packet: the frame-type/codec-ID
/// first byte, then the packet type with the composition time spread across
/// the next bytes, then length-prefixed NALU payloads.
pub fn flv_video_payload(
    frame_type: u8,
    codec_id: u8,
    packet_type: u8,
    composition_time: i32,
    payloads: &[&[u8]],
) -> Vec<u8> {
    let ct = composition_time as u32;
    let mut out = Vec::with_capacity(5 + payloads.iter().map(|p| 4 + p.len()).sum::<usize>());
    out.push((frame_type << 4) | (codec_id & 0x0F));
    out.push((packet_type << 6) | ((ct >> 18) & 0x3F) as u8);
    out.push((ct >> 10) as u8);
    out.push((ct >> 2) as u8);
    out.push(((ct & 0x03) << 6) as u8);
    for payload in payloads {
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(payload);
    }
    out
}

/// The FLV audio-tag payload for one block of little-endian 16-bit PCM: the
/// sound-format byte, a zero byte, then the samples. FLV has no 48 kHz rate
/// slot, so 48 kHz is signed as the 44 kHz rate, which every RTMP decoder
/// tolerates; the engine's own receive side reads the real rate from its
/// sideband.
pub fn flv_audio_payload(samples_le: &[u8], channels: u16) -> Vec<u8> {
    // SoundFormat 3 = PCM little-endian, SoundRate 3 = 44 kHz (nearest slot),
    // SoundSize 1 = 16-bit, SoundType 1 = stereo, 0 = mono.
    let sound_type = u8::from(channels >= 2);
    let first = 0x03 | (3 << 1) | (1 << 3) | (sound_type << 5);
    let mut out = Vec::with_capacity(2 + samples_le.len());
    out.push(first);
    out.push(0);
    out.extend_from_slice(samples_le);
    out
}

// -- AMF0 -------------------------------------------------------------------

/// AMF0 number: marker 0x00 plus a big-endian double.
pub fn amf0_number(value: f64) -> Vec<u8> {
    let mut out = vec![0x00];
    out.extend_from_slice(&value.to_be_bytes());
    out
}

/// AMF0 string: marker 0x02, a big-endian u16 length, then UTF-8 bytes.
pub fn amf0_string(value: &str) -> Vec<u8> {
    let bytes = value.as_bytes();
    let mut out = vec![0x02];
    out.extend_from_slice(&(bytes.len() as u16).to_be_bytes());
    out.extend_from_slice(bytes);
    out
}

/// AMF0 null: marker 0x05.
pub fn amf0_null() -> Vec<u8> {
    vec![0x05]
}

/// AMF0 object: marker 0x03, key/value pairs, then the end-of-object marker.
pub fn amf0_object(fields: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut out = vec![0x03];
    for (key, value) in fields {
        out.extend_from_slice(&(key.len() as u16).to_be_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(value);
    }
    out.extend_from_slice(&[0x00, 0x00, 0x09]);
    out
}

/// Read one AMF0 value at `offset`: its marker and the offset just past it.
/// The kinds the engine's own commands use are decoded; an unknown kind ends
/// the walk.
fn amf0_value_at(payload: &[u8], offset: usize) -> Option<(u8, usize)> {
    let marker = *payload.get(offset)?;
    match marker {
        // A number: eight bytes of IEEE-754 double.
        0x00 => Some((marker, offset + 9)),
        // A boolean: one byte.
        0x01 => Some((marker, offset + 2)),
        // A string: a 16-bit length and the bytes.
        0x02 => {
            let len =
                u16::from_be_bytes(payload.get(offset + 1..offset + 3)?.try_into().ok()?) as usize;
            Some((marker, offset + 3 + len))
        }
        // An object or an ECMA array: a count, then key/value pairs, then
        // the end marker behind an empty key.
        0x03 | 0x08 => {
            let mut cursor = offset + 3;
            if marker == 0x08 {
                // The ECMA array carries a 32-bit count.
                cursor += 4;
            }
            loop {
                let len =
                    u16::from_be_bytes(payload.get(cursor..cursor + 2)?.try_into().ok()?) as usize;
                cursor += 2;
                if len == 0 {
                    break;
                }
                cursor += len;
                cursor = amf0_value_at(payload, cursor)?.1;
            }
            // The empty key is followed by the three-byte end marker.
            Some((marker, cursor + 3))
        }
        // Null and undefined.
        0x05 | 0x06 => Some((marker, offset + 1)),
        _ => None,
    }
}

/// The stream id inside a createStream reply: an AMF0 command whose name is
/// `_result`, followed by the transaction id and the stream id. The stream
/// id is the last number the reply carries. Best-effort - the engine falls
/// back to id 1 when the reply does not parse.
fn parse_stream_id(payload: &[u8]) -> Option<u32> {
    if payload.first()? != &0x02 {
        return None;
    }
    let len = u16::from_be_bytes(payload[1..3].try_into().ok()?) as usize;
    let mut cursor = 3 + len;
    let mut numbers: Vec<f64> = Vec::new();
    while let Some((marker, next)) = amf0_value_at(payload, cursor) {
        if marker == 0x00 {
            let bits = u64::from_be_bytes(payload.get(cursor + 1..cursor + 9)?.try_into().ok()?);
            numbers.push(f64::from_bits(bits));
        }
        if next <= cursor {
            break;
        }
        cursor = next;
    }
    let value = *numbers.last()?;
    if value.is_finite() && value >= 0.0 && value <= u32::MAX as f64 {
        Some(value as u32)
    } else {
        None
    }
}

// -- RTMP -------------------------------------------------------------------

/// The RTMP message type ids the white-room stream path speaks.
pub const RTMP_MSG_SET_CHUNK_SIZE: u8 = 0x01;
pub const RTMP_MSG_ACK: u8 = 0x03;
pub const RTMP_MSG_USER_CONTROL: u8 = 0x04;
pub const RTMP_MSG_AUDIO: u8 = 0x08;
pub const RTMP_MSG_VIDEO: u8 = 0x09;
/// The AMF0 command message: connect, createStream and publish ride on it.
pub const RTMP_MSG_COMMAND: u8 = 0x14;

/// The chunk size the engine negotiates after the protocol default of 128.
const NEGOTIATED_CHUNK_SIZE: u32 = 4_096;

/// The RTMP message header, fmt 0: the basic header - one byte, two bytes
/// or three, as the channel id demands - plus the 11-byte message header.
pub fn rtmp_message_header(
    fmt: u8,
    csid: u32,
    timestamp: u32,
    message_length: u32,
    msg_type: u8,
    stream_id: u32,
) -> R<Vec<u8>> {
    if fmt > 3 {
        return Err(format!("The RTMP chunk format {fmt} does not exist"));
    }
    if !(2..=65_599).contains(&csid) {
        return Err(format!("The RTMP channel id {csid} is out of range"));
    }
    let mut out = Vec::with_capacity(24);
    if csid < 64 {
        // The channel id rides in the basic header byte.
        out.push((fmt << 6) | csid as u8);
    } else if csid < 320 {
        // The two-byte form: channel field 1, then (csid - 64).
        out.push((fmt << 6) | 1);
        out.push((csid - 64) as u8);
    } else {
        // The three-byte form: channel field 1, then (csid - 64) little-endian.
        out.push((fmt << 6) | 1);
        out.extend_from_slice(&(csid - 64).to_le_bytes());
    }
    // The message header: a three byte timestamp, the three byte length,
    // the type and the four byte stream id. A timestamp too large for the
    // three byte field sets it to all ones and adds the real value.
    if timestamp >= 0x00FF_FFFF {
        out.extend_from_slice(&[0xFF, 0xFF, 0xFF]);
        out.extend_from_slice(&timestamp.to_be_bytes());
    } else {
        out.push((timestamp >> 16) as u8);
        out.push((timestamp >> 8) as u8);
        out.push(timestamp as u8);
    }
    out.push((message_length >> 16) as u8);
    out.push((message_length >> 8) as u8);
    out.push(message_length as u8);
    out.push(msg_type);
    out.extend_from_slice(&stream_id.to_le_bytes());
    Ok(out)
}

/// Chunk one RTMP message: the first chunk carries the fmt 0 header, every
/// later chunk carries only the one-byte fmt 3 continuation header, and the
/// payload is cut into `chunk_size` blocks. This is the simple mode every
/// RTMP decoder accepts.
pub fn rtmp_chunk_message(
    csid: u32,
    timestamp: u32,
    msg_type: u8,
    stream_id: u32,
    chunk_size: u32,
    payload: &[u8],
) -> R<Vec<u8>> {
    if !(1..=0x00FF_FFFF).contains(&chunk_size) {
        return Err(format!("The RTMP chunk size {chunk_size} is out of range"));
    }
    let mut out = rtmp_message_header(0, csid, timestamp, payload.len() as u32, msg_type, stream_id)?;
    let mut first = true;
    for block in payload.chunks(chunk_size as usize) {
        if !first {
            out.push(0xC0 | (csid & 0x3F) as u8);
        }
        first = false;
        out.extend_from_slice(block);
    }
    Ok(out)
}

/// The C0+C1 handshake bytes: the version byte, then C1's 1536 bytes - a
/// four byte timestamp, four zero bytes and 1528 bytes of random data. C2
/// is a separate message: the server's own S1 block echoed back.
pub fn rtmp_c0c1(timestamp: u32, random: &[u8; 1528]) -> Vec<u8> {
    let mut out = Vec::with_capacity(1_537);
    out.push(3);
    out.extend_from_slice(&timestamp.to_be_bytes());
    out.extend_from_slice(&[0u8; 4]);
    out.extend_from_slice(random);
    out
}

/// C2: echo the server's S1 block back, proving the round trip.
pub fn rtmp_c2(s1: &[u8; 1536]) -> Vec<u8> {
    s1.to_vec()
}

/// A deterministic pseudo-random block for the C1 handshake: no random crate
/// in this workspace, and the handshake only needs variety, not entropy.
fn handshake_random() -> [u8; 1528] {
    let mut seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
        ^ ((std::process::id() as u64) << 32);
    let mut out = [0u8; 1528];
    for chunk in out.chunks_exact_mut(8) {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        chunk.copy_from_slice(&seed.to_le_bytes());
    }
    out
}

/// Read exactly n bytes from the connection.
fn read_n(stream: &mut TcpStream, n: usize) -> R<Vec<u8>> {
    let mut buf = vec![0u8; n];
    let mut filled = 0;
    while filled < n {
        let read = stream
            .read(&mut buf[filled..])
            .map_err(|e| format!("The RTMP connection broke: {e}"))?;
        if read == 0 {
            return Err("The RTMP connection closed mid-message".into());
        }
        filled += read;
    }
    Ok(buf)
}

/// The header a chunk carries forward to the next chunk on its channel.
#[derive(Clone, Copy)]
struct ChunkHeader {
    msg_type: u8,
    timestamp: u32,
    length: u32,
}

/// Read one basic header: the chunk format, the channel id and the bytes the
/// channel field itself took.
fn read_basic_header(stream: &mut TcpStream) -> R<(u8, u32)> {
    let basic = read_n(stream, 1)?[0];
    let fmt = basic >> 6;
    let csid = (basic & 0x3F) as u32;
    if csid == 0 {
        // One extra byte: channel 64..319.
        Ok((fmt, read_n(stream, 1)?[0] as u32 + 64))
    } else if csid == 1 {
        // Two extra bytes, little-endian: the wider channel range.
        Ok((fmt, u16::from_le_bytes(read_n(stream, 2)?.try_into().unwrap()) as u32 + 64))
    } else {
        Ok((fmt, csid))
    }
}

/// Read one RTMP message back, handling every chunk format a server may use.
/// The header seen on a channel is carried forward, so a fmt 1, 2 or 3 chunk
/// resolves to the message it belongs to. Returns (message type, channel id,
/// timestamp, payload).
fn read_message(
    stream: &mut TcpStream,
    chunk_size: u32,
    headers: &mut HashMap<u32, ChunkHeader>,
) -> R<(u8, u32, u32, Vec<u8>)> {
    let (fmt, csid) = read_basic_header(stream)?;
    let carried = headers.get(&csid).copied();
    let header = match fmt {
        // fmt 0: the full 11-byte header.
        0 => {
            let raw = read_n(stream, 11)?;
            let mut timestamp = u32::from_be_bytes([raw[0], raw[1], raw[2], 0]);
            if timestamp == 0x00FF_FFFF {
                timestamp = u32::from_be_bytes(read_n(stream, 4)?.try_into().unwrap());
            }
            ChunkHeader {
                msg_type: raw[6],
                timestamp,
                length: u32::from_be_bytes([0, raw[3], raw[4], raw[5]]),
            }
        }
        // fmt 1: the timestamp, the length and the type.
        1 => {
            let raw = read_n(stream, 7)?;
            let mut timestamp = u32::from_be_bytes([raw[0], raw[1], raw[2], 0]);
            if timestamp == 0x00FF_FFFF {
                timestamp = u32::from_be_bytes(read_n(stream, 4)?.try_into().unwrap());
            }
            ChunkHeader {
                msg_type: raw[6],
                timestamp,
                length: u32::from_be_bytes([0, raw[3], raw[4], raw[5]]),
            }
        }
        // fmt 2: the timestamp only; the length and the type carry forward.
        2 => {
            let raw = read_n(stream, 3)?;
            let mut timestamp = u32::from_be_bytes([raw[0], raw[1], raw[2], 0]);
            if timestamp == 0x00FF_FFFF {
                timestamp = u32::from_be_bytes(read_n(stream, 4)?.try_into().unwrap());
            }
            let carried = carried.ok_or("The RTMP server sent a fmt 2 chunk before any header")?;
            ChunkHeader {
                timestamp,
                ..carried
            }
        }
        // fmt 3: no header at all; every field carries forward.
        _ => carried.ok_or("The RTMP server sent a fmt 3 chunk before any header")?,
    };
    headers.insert(csid, header);
    let mut payload = Vec::with_capacity(header.length as usize);
    while (payload.len() as u32) < header.length {
        if !payload.is_empty() {
            // Every later chunk of the message starts with its own basic
            // header, which the message does not need.
            let _ = read_basic_header(stream)?;
        }
        let want = (header.length as usize - payload.len()).min(chunk_size as usize);
        payload.extend_from_slice(&read_n(stream, want)?);
    }
    Ok((header.msg_type, csid, header.timestamp, payload))
}

/// A connected RTMP session: handshake done, chunk size negotiated, ready
/// for commands and media.
pub struct RtmpConnection {
    stream: TcpStream,
    chunk_size: u32,
    stream_id: u32,
    headers: HashMap<u32, ChunkHeader>,
}

impl RtmpConnection {
    /// Connect, perform the simple handshake and negotiate the chunk size.
    pub fn connect(host: &str, port: u16, timeout: Duration) -> R<Self> {
        let address = (host, port)
            .to_socket_addrs()
            .map_err(|e| format!("Could not resolve {host}:{port}: {e}"))?
            .next()
            .ok_or(format!("The endpoint {host}:{port} resolved to nothing"))?;
        let mut stream = TcpStream::connect_timeout(&address, timeout)
            .map_err(|e| format!("Could not reach {host}:{port}: {e}"))?;
        let low_latency = crate::engine_cli::runtime_settings()
            .ok()
            .and_then(|r| r.get_bool("stream.low_latency_network").ok())
            .unwrap_or(true);
        let _ = stream.set_nodelay(low_latency);
        stream
            .set_read_timeout(Some(timeout))
            .map_err(|e| format!("Could not set the RTMP read timeout: {e}"))?;
        stream
            .set_write_timeout(Some(timeout))
            .map_err(|e| format!("Could not set the RTMP write timeout: {e}"))?;
        let random = handshake_random();
        stream
            .write_all(&rtmp_c0c1(0, &random))
            .map_err(|e| format!("The RTMP handshake failed: {e}"))?;
        let s0s1s2 = read_n(&mut stream, 1 + 1_536 + 1_536)?;
        if s0s1s2[0] != 3 {
            return Err(format!("The server answered RTMP version {}", s0s1s2[0]));
        }
        let s1: [u8; 1536] = s0s1s2[1..1_537].try_into().unwrap();
        stream
            .write_all(&rtmp_c2(&s1))
            .map_err(|e| format!("The RTMP handshake failed: {e}"))?;
        let mut connection = Self {
            stream,
            chunk_size: 128,
            stream_id: 1,
            headers: HashMap::new(),
        };
        connection.send_message(
            RTMP_MSG_SET_CHUNK_SIZE,
            2,
            0,
            0,
            &NEGOTIATED_CHUNK_SIZE.to_le_bytes(),
        )?;
        connection.chunk_size = NEGOTIATED_CHUNK_SIZE;
        Ok(connection)
    }

    /// Send one RTMP message, chunked for the wire.
    pub fn send_message(
        &mut self,
        msg_type: u8,
        csid: u32,
        timestamp: u32,
        stream_id: u32,
        payload: &[u8],
    ) -> R<()> {
        let chunked = rtmp_chunk_message(csid, timestamp, msg_type, stream_id, self.chunk_size, payload)?;
        self.stream
            .write_all(&chunked)
            .map_err(|e| format!("The RTMP connection broke: {e}"))?;
        Ok(())
    }

    /// Send one AMF0 command and read the server's reply payload back.
    pub fn command(&mut self, name: &str, args: &[Vec<u8>]) -> R<Vec<u8>> {
        let mut payload = amf0_string(name);
        for arg in args {
            payload.extend_from_slice(arg);
        }
        self.send_message(RTMP_MSG_COMMAND, 3, 0, 0, &payload)?;
        self.read_reply()
    }

    /// Read one message back, honouring a server chunk-size change.
    fn read_reply(&mut self) -> R<Vec<u8>> {
        let (msg_type, _csid, _timestamp, payload) =
            read_message(&mut self.stream, self.chunk_size, &mut self.headers)?;
        if msg_type == RTMP_MSG_SET_CHUNK_SIZE && payload.len() >= 4 {
            self.chunk_size =
                u32::from_le_bytes(payload[..4].try_into().unwrap()).clamp(128, 0x00FF_FFFF);
        }
        Ok(payload)
    }

    /// The connect/createStream/publish sequence for one endpoint.
    pub fn publish(&mut self, endpoint: &Endpoint) -> R<()> {
        let (app, stream) = endpoint
            .rtmp_parts()
            .ok_or("The SRT endpoint does not carry an RTMP application")?;
        let tc_url = format!("{}://{}:{}{}", endpoint.scheme(), endpoint.host(), endpoint.port(), app);
        self.command(
            "connect",
            &[
                amf0_object(&[
                    ("app", amf0_string(app)),
                    ("tcUrl", amf0_string(&tc_url)),
                    ("flashVer", amf0_string("FMLE/3.0 (compatible; disc-capture)")),
                ]),
                amf0_null(),
            ],
        )?;
        let reply = self.command("createStream", &[amf0_null()])?;
        if let Some(id) = parse_stream_id(&reply) {
            self.stream_id = id;
        }
        self.command(
            "publish",
            &[amf0_string(stream), amf0_string("live"), amf0_number(0.0)],
        )?;
        Ok(())
    }

    pub fn stream_id(&self) -> u32 {
        self.stream_id
    }

    /// Close the sending side of the connection: the peer sees the end of
    /// the stream instead of waiting for bytes that never come.
    pub fn shutdown(&mut self) {
        let _ = self.stream.shutdown(std::net::Shutdown::Write);
    }
}

/// The RTMP streaming output: FLV-tagged packets chunked onto a live
/// connection. The publish sequence runs on connect, so a sink is a live
/// stream from the moment it exists.
pub struct RtmpStreamSink {
    connection: RtmpConnection,
    tracks: StreamTracks,
    header_sent: bool,
}

impl RtmpStreamSink {
    pub fn connect(endpoint: &Endpoint, tracks: StreamTracks, timeout: Duration) -> R<Self> {
        let mut connection = RtmpConnection::connect(endpoint.host(), endpoint.port(), timeout)?;
        connection.publish(endpoint)?;
        Ok(Self {
            connection,
            tracks,
            header_sent: false,
        })
    }

    /// FLV-tag one packet and send it: audio on channel 4, video on 5, both
    /// on the negotiated stream id. The first packet carries the FLV header
    /// the container starts with, so a receiver reads a stream and not a
    /// bare sequence of tags.
    pub fn send_packet(&mut self, packet: &Packet) -> R<()> {
        if !self.tracks.carries(packet.kind) {
            return Ok(());
        }
        let timestamp = u32::try_from(packet.pts_ms).unwrap_or(u32::MAX);
        let payload = match packet.kind {
            PacketKind::Audio => flv_audio_payload(&packet.bytes, 2),
            PacketKind::KeyFrame => flv_video_payload(1, 7, 1, 0, &[&packet.bytes]),
            PacketKind::DeltaFrame => flv_video_payload(2, 7, 1, 0, &[&packet.bytes]),
            PacketKind::Config => flv_video_payload(0, 7, 0, 0, &[&packet.bytes]),
        };
        let (msg_type, csid) = if packet.kind == PacketKind::Audio {
            (RTMP_MSG_AUDIO, 4)
        } else {
            (RTMP_MSG_VIDEO, 5)
        };
        let mut body = payload;
        if !self.header_sent {
            let mut with_header = flv_header(self.tracks.audio, self.tracks.video);
            with_header.append(&mut body);
            body = with_header;
            self.header_sent = true;
        }
        self.connection
            .send_message(msg_type, csid, timestamp, self.connection.stream_id(), &body)
    }
}

impl PacketSink for RtmpStreamSink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        self.send_packet(packet)
    }

    fn finish(&mut self) -> R<()> {
        self.connection.shutdown();
        Ok(())
    }
}

// -- SRT --------------------------------------------------------------------

/// The SRT data-packet payload unit: the size one datagram carries.
pub const SRT_MTU: usize = 1_316;

fn configured_srt_transport() -> R<(crate::transport_srt::TransportConfig, Duration)> {
    let settings = crate::engine_cli::runtime_settings()?;
    let number = |name: &str| -> R<u64> {
        if let Some((variable, raw)) = crate::overrides::studio_environment(name)? {
            return raw.parse::<u64>().map_err(|_| format!("{variable} must be a positive integer"));
        }
        let value = settings.get_int(name).map_err(|e| e.to_string())?;
        u64::try_from(value).map_err(|_| format!("{name} must be nonnegative"))
    };
    let mut latency = u32::try_from(number("srt.latency_ms")?).map_err(|_| "invalid SRT latency")?;
    if let Ok((val, origin)) = settings.get_with_origin("stream.low_latency_network") {
        if matches!(
            origin,
            disc_library::settings_registry::Origin::UserOverride
                | disc_library::settings_registry::Origin::Profile
                | disc_library::settings_registry::Origin::CliOrServeSession
        ) && settings.get_with_origin("srt.latency_ms").is_ok_and(|(_, o)| {
            o == disc_library::settings_registry::Origin::BuiltInDefault
        }) {
            if val.as_bool() == Some(false) {
                latency = latency.saturating_mul(2).max(240);
            }
        }
    }
    let mtu = usize::try_from(number("srt.mtu")?).map_err(|_| "invalid SRT MTU")?;
    let window = usize::try_from(number("srt.window_packets")?).map_err(|_| "invalid SRT window")?;
    let timeout_ms = number("srt.timeout_ms")?;
    let timeout = Duration::from_millis(timeout_ms);
    let config = crate::transport_srt::TransportConfig::new(latency, timeout_ms,
        mtu, 0, crate::transport_srt::FecMatrix::new(2, 2)?, window)?;
    Ok((config, timeout))
}

/// Where a packet sits inside the message it belongs to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FragmentPosition {
    /// The whole message rides in this one packet.
    Only,
    /// The first packet of a message.
    First,
    /// A packet between the first and the last.
    Middle,
    /// The last packet of a message.
    Last,
}

/// One SRT data packet: the 16-byte header the protocol defines - the
/// packet sequence number, the packet position flags and the message
/// number, the timestamp and the destination socket id - followed by the
/// payload.
pub fn srt_data_packet(
    sequence: u32,
    message_number: u32,
    timestamp_us: u32,
    position: FragmentPosition,
    payload: &[u8],
) -> Vec<u8> {
    // The packet position: 00 is a whole message, 10 starts one, 11
    // continues it and 01 ends it. The order bit says the packets arrive
    // in order.
    let position_bits = match position {
        FragmentPosition::Only => 0b00,
        FragmentPosition::First => 0b10,
        FragmentPosition::Middle => 0b11,
        FragmentPosition::Last => 0b01,
    };
    let flags = (position_bits << 30) | (1 << 29) | (message_number & 0x03FF_FFFF);
    let mut out = Vec::with_capacity(16 + payload.len());
    out.extend_from_slice(&sequence.to_be_bytes());
    out.extend_from_slice(&flags.to_be_bytes());
    out.extend_from_slice(&timestamp_us.to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(payload);
    out
}

/// Split a payload into SRT packets of at most `mtu` bytes each, numbered
/// from `sequence` and wrapping at 65535 like the protocol does.
pub fn srt_fragment(
    sequence: u32,
    message_number: u32,
    timestamp_us: u32,
    mtu: usize,
    payload: &[u8],
) -> Vec<Vec<u8>> {
    let mtu = mtu.max(1);
    let chunks: Vec<&[u8]> = payload.chunks(mtu).collect();
    let count = chunks.len();
    chunks
        .iter()
        .enumerate()
        .map(|(index, chunk)| {
            let position = match (index, count) {
                (0, 1) => FragmentPosition::Only,
                (0, _) => FragmentPosition::First,
                (index, count) if index + 1 == count => FragmentPosition::Last,
                _ => FragmentPosition::Middle,
            };
            srt_data_packet(
                sequence.wrapping_add(index as u32),
                message_number,
                timestamp_us,
                position,
                chunk,
            )
        })
        .collect()
}

/// Connect an SRT endpoint over UDP. Real SRT runs a handshake over the same
/// socket; this white-room path sends datagrams straight after connecting,
/// which is what the engine's own receive side reads.
pub fn connect_srt(endpoint: &Endpoint, timeout: Duration) -> R<UdpSocket> {
    let socket = UdpSocket::bind("0.0.0.0:0")
        .map_err(|e| format!("Could not bind the SRT socket: {e}"))?;
    socket
        .set_write_timeout(Some(timeout))
        .map_err(|e| format!("Could not set the SRT write timeout: {e}"))?;
    socket
        .connect((endpoint.host(), endpoint.port()))
        .map_err(|e| format!("Could not reach {}: {}", endpoint.host(), e))?;
    Ok(socket)
}

/// The SRT streaming output: encoded packets carried over a protected link.
/// The link handshake and passphrase proof finish before packets are sent.
pub struct SrtStreamSink {
    link: Option<crate::stream::LiveLink>,
    connection: SrtConnection,
    passphrase: String,
    tracks: StreamTracks,
    recovery: crate::streaming_outputs::ReconnectController,
    started: Instant,
    config_packet: Option<Packet>,
    needs_keyframe: bool,
    dropped_packets: u64,
    reconnect_result: Option<std::sync::mpsc::Receiver<R<crate::stream::LiveLink>>>,
}

#[derive(Clone)]
struct SrtConnection {
    role: crate::transport_srt::PeerRole,
    bind: SocketAddr,
    peer: Option<SocketAddr>,
    config: crate::transport_srt::TransportConfig,
    timeout: Duration,
}

impl SrtConnection {
    fn from_endpoint(endpoint: &Endpoint, requested_timeout: Duration) -> R<Self> {
        let Endpoint::Srt { mode, .. } = endpoint else { return Err("SRT endpoint required".into()); };
        let settings = crate::engine_cli::runtime_settings()?;
        let text = |key: &str| -> R<String> {
            if let Some((_, value)) = crate::overrides::studio_environment(key)? { return Ok(value); }
            settings.get_text(key).map_err(|e| e.to_string())
        };
        let role_text = mode.as_deref().filter(|s| !s.is_empty())
            .map(str::to_owned).unwrap_or(text("srt.role")?);
        let role = match role_text.as_str() {
            "" | "caller" => crate::transport_srt::PeerRole::Caller,
            "listener" => crate::transport_srt::PeerRole::Listener,
            "rendezvous" => crate::transport_srt::PeerRole::Rendezvous,
            _ => return Err("SRT role must be caller, listener or rendezvous".into()),
        };
        let endpoint_addr = (endpoint.host(), endpoint.port()).to_socket_addrs()
            .map_err(|e| format!("resolve SRT endpoint: {e}"))?.next()
            .ok_or("SRT endpoint has no address")?;
        let bind_text = text("srt.bind")?;
        let stream_bind_ip = settings.get_text("stream.bind_ip").unwrap_or_default();
        let bind = if bind_text.trim().is_empty() {
            match role {
                crate::transport_srt::PeerRole::Caller => {
                    if !stream_bind_ip.trim().is_empty() {
                        format!("{}:0", stream_bind_ip.trim())
                            .parse()
                            .map_err(|e| format!("stream.bind_ip: {e}"))?
                    } else if endpoint_addr.is_ipv4() {
                        "0.0.0.0:0".parse().map_err(|e| format!("SRT bind: {e}"))?
                    } else {
                        "[::]:0".parse().map_err(|e| format!("SRT bind: {e}"))?
                    }
                }
                crate::transport_srt::PeerRole::Listener => endpoint_addr,
                crate::transport_srt::PeerRole::Rendezvous =>
                    return Err("SRT rendezvous requires srt.bind".into()),
            }
        } else { bind_text.parse().map_err(|e| format!("invalid srt.bind: {e}"))? };
        let peer_text = text("srt.peer")?;
        let peer = if !peer_text.trim().is_empty() {
            Some(peer_text.parse().map_err(|e| format!("invalid srt.peer: {e}"))?)
        } else if role == crate::transport_srt::PeerRole::Listener { None }
        else { Some(endpoint_addr) };
        let (config, configured_timeout) = configured_srt_transport()?;
        Ok(Self { role, bind, peer, config, timeout: requested_timeout.max(configured_timeout) })
    }

    fn open(&self, passphrase: &str) -> R<crate::stream::LiveLink> {
        crate::stream::LiveLink::open(self.role, self.bind, self.peer, passphrase,
            self.config.clone(), self.timeout)
    }
}

impl SrtStreamSink {
    pub fn connect(endpoint: &Endpoint, tracks: StreamTracks, timeout: Duration) -> R<Self> {
        let passphrase = crate::engine_cli::stream_passphrase()?
            .filter(|s| !s.is_empty()).ok_or("SRT passphrase is not configured")?;
        Self::connect_with_passphrase(endpoint, tracks, &passphrase, timeout)
    }

    pub fn connect_with_passphrase(endpoint: &Endpoint, tracks: StreamTracks,
                                  passphrase: &str, timeout: Duration) -> R<Self> {
        let connection = SrtConnection::from_endpoint(endpoint, timeout)?;
        let link = connection.open(passphrase)?;
        let policy = if let Ok(reg) = crate::engine_cli::runtime_settings() {
            use disc_library::settings_registry::Origin;
            let explicit = |k: &str| {
                reg.get_with_origin(k).is_ok_and(|(_, o)| {
                    matches!(o, Origin::UserOverride | Origin::Profile | Origin::CliOrServeSession)
                })
            };
            if explicit("stream.auto_reconnect")
                || explicit("stream.reconnect_delay_sec")
                || explicit("stream.reconnect_max_retries")
            {
                let auto = reg.get_bool("stream.auto_reconnect").unwrap_or(true);
                let delay_ms = (reg.get_int("stream.reconnect_delay_sec").unwrap_or(2).max(1) as u64)
                    .saturating_mul(1_000);
                let max_retries = if !auto {
                    Some(0u32)
                } else {
                    let r = reg.get_int("stream.reconnect_max_retries").unwrap_or(20).max(0);
                    (r > 0).then_some(r as u32)
                };
                crate::streaming_outputs::ReconnectPolicy::new(max_retries, delay_ms, 2.0, None, 0.0)?
            } else {
                crate::streaming_outputs::ReconnectPolicy::new(None, 100, 2.0, None, 0.0)?
            }
        } else {
            crate::streaming_outputs::ReconnectPolicy::new(None, 100, 2.0, None, 0.0)?
        };
        Ok(Self {
            link: Some(link),
            connection,
            passphrase: passphrase.to_owned(),
            tracks,
            recovery: crate::streaming_outputs::ReconnectController::new(policy, 0),
            started: Instant::now(),
            config_packet: None,
            needs_keyframe: false,
            dropped_packets: 0,
            reconnect_result: None,
        })
    }

    /// Carry one encoded packet over the authenticated link.
    pub fn send_packet(&mut self, packet: &Packet) -> R<()> {
        if !self.tracks.carries(packet.kind) {
            return Ok(());
        }
        if packet.kind == PacketKind::Config {
            self.config_packet = Some(packet.clone());
        }
        if self.link.is_none() {
            if let Err(reason) = self.poll_reconnect() {
                self.dropped_packets += 1;
                return Err(reason);
            }
            if self.link.is_none() {
                self.dropped_packets += 1;
                return Err("SRT_RETRYABLE: reconnect pending".into());
            }
        }
        if self.needs_keyframe {
            if packet.kind != PacketKind::KeyFrame {
                self.dropped_packets += 1;
                return Err("SRT_RETRYABLE: waiting for key frame".into());
            }
            if let Some(config) = self.config_packet.clone() {
                self.send_encoded(&config)?;
            } else {
                self.dropped_packets += 1;
                return Err("SRT_RETRYABLE: waiting for decoder configuration".into());
            }
            self.needs_keyframe = false;
        }
        self.send_encoded(packet)
    }

    fn send_encoded(&mut self, packet: &Packet) -> R<()> {
        let live = crate::stream::LivePacket { kind: match packet.kind {
            PacketKind::Config => 0, PacketKind::KeyFrame => 1,
            PacketKind::DeltaFrame => 2, PacketKind::Audio => 3,
        }, pts_ms: packet.pts_ms, payload: packet.bytes.clone() };
        if let Err(reason) = self.link.as_mut().ok_or("SRT link disconnected")?.send(&live) {
            self.link.take();
            let now_ms = self.started.elapsed().as_millis().min(u64::MAX as u128) as u64;
            self.recovery.begin("srt", now_ms)?;
            self.dropped_packets += 1;
            return Err(format!("SRT_RETRYABLE: link lost: {reason}"));
        }
        Ok(())
    }

    pub fn dropped_packets(&self) -> u64 { self.dropped_packets }

    fn poll_reconnect(&mut self) -> R<()> {
        use crate::streaming_outputs::ReconnectPoll;
        use std::sync::mpsc::TryRecvError;
        if let Some(receiver) = &self.reconnect_result {
            match receiver.try_recv() {
                Ok(Ok(link)) => {
                    self.reconnect_result = None;
                    self.link = Some(link);
                    self.recovery.reset("srt");
                    self.needs_keyframe = self.tracks.video;
                    return Ok(());
                }
                Ok(Err(reason)) => {
                    self.reconnect_result = None;
                    return Err(format!("SRT_RETRYABLE: reconnect failed: {reason}"));
                }
                Err(TryRecvError::Disconnected) => {
                    self.reconnect_result = None;
                    return Err("SRT_RETRYABLE: reconnect task ended".into());
                }
                Err(TryRecvError::Empty) => return Ok(()),
            }
        }
        let now_ms = self.started.elapsed().as_millis().min(u64::MAX as u128) as u64;
        match self.recovery.poll("srt", now_ms)? {
            ReconnectPoll::Waiting => {}
            ReconnectPoll::GivenUp { .. } => return Err("SRT_RETRYABLE: retry policy exhausted".into()),
            ReconnectPoll::Due(_) => {
                let connection = self.connection.clone();
                let passphrase = self.passphrase.clone();
                let (sender, receiver) = std::sync::mpsc::sync_channel(1);
                std::thread::Builder::new().name("srt-reconnect".into()).spawn(move || {
                    let _ = sender.send(connection.open(&passphrase));
                }).map_err(|error| format!("SRT_RETRYABLE: start reconnect: {error}"))?;
                self.reconnect_result = Some(receiver);
            }
        }
        Ok(())
    }
}

impl PacketSink for SrtStreamSink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        self.send_packet(packet)
    }

    fn finish(&mut self) -> R<()> {
        Ok(())
    }
}

/// Ingest encoded packets from a peer into the studio's packet path.
pub struct SrtStreamSource {
    link: Option<crate::stream::LiveLink>,
    pending_accept: Option<std::sync::mpsc::Receiver<R<crate::stream::LiveLink>>>,
    accept_stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    role: crate::transport_srt::PeerRole,
    bind: std::net::SocketAddr,
    peer: Option<std::net::SocketAddr>,
    passphrase: String,
    timeout: Duration,
    generation: u64,
}

impl Drop for SrtStreamSource {
    fn drop(&mut self) {
        self.accept_stop
            .store(true, std::sync::atomic::Ordering::Release);
    }
}

impl SrtStreamSource {
    pub fn open(role: crate::transport_srt::PeerRole, bind: std::net::SocketAddr,
                peer: Option<std::net::SocketAddr>, passphrase: &str,
                timeout: Duration) -> R<Self> {
        let (config, configured_timeout) = configured_srt_transport()?;
        let link = crate::stream::LiveLink::open(role, bind, peer, passphrase, config,
            timeout.max(configured_timeout))?;
        Ok(Self {
            link: Some(link),
            pending_accept: None,
            accept_stop: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            role,
            bind,
            peer,
            passphrase: passphrase.to_owned(),
            timeout,
            generation: 0,
        })
    }

    /// Bind an SRT listener socket immediately so callers can connect at once,
    /// then wait for the caller's SRT handshake (interruptible via `stop`) and
    /// complete PBKDF2 passphrase negotiation before starting media capture.
    pub fn open_listener_until_stopped(
        bind: std::net::SocketAddr,
        passphrase: &str,
        timeout: Duration,
        stop: &std::sync::atomic::AtomicBool,
    ) -> R<Self> {
        let (config, configured_timeout) = configured_srt_transport()?;
        let effective_timeout = timeout.max(configured_timeout).max(Duration::from_secs(30));
        let mut socket = crate::stream::LiveLink::bind_socket(
            crate::transport_srt::PeerRole::Listener,
            bind,
            None,
            passphrase,
            config,
        )?;
        socket.accept_until_stopped(stop)?;
        socket.negotiate_passphrase(passphrase, effective_timeout)?;
        let link = crate::stream::LiveLink::from_established_socket(socket);
        Ok(Self {
            link: Some(link),
            pending_accept: None,
            accept_stop: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            role: crate::transport_srt::PeerRole::Listener,
            bind,
            peer: None,
            passphrase: passphrase.to_owned(),
            timeout: effective_timeout,
            generation: 0,
        })
    }

    pub fn open_listener_async(
        bind: std::net::SocketAddr,
        passphrase: &str,
        timeout: Duration,
    ) -> R<Self> {
        let (config, configured_timeout) = configured_srt_transport()?;
        let effective_timeout = timeout.max(configured_timeout).max(Duration::from_secs(20));
        let socket = crate::stream::LiveLink::bind_socket(
            crate::transport_srt::PeerRole::Listener,
            bind,
            None,
            passphrase,
            config.clone(),
        )?;
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_worker = stop.clone();
        let pass_owned = passphrase.to_owned();
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("srt-listener-accept".into())
            .spawn(move || {
                let mut sock = socket;
                match sock.accept_until_stopped(&stop_worker) {
                    Ok(_) => {
                        let res = sock
                            .negotiate_passphrase(&pass_owned, effective_timeout)
                            .map(|()| crate::stream::LiveLink::from_established_socket(sock));
                        let _ = tx.send(res);
                    }
                    Err(e) if e == "listener stopped" => {}
                    Err(e) => {
                        let _ = tx.send(Err(e));
                    }
                }
            })
            .map_err(|e| format!("spawn SRT listener accept: {e}"))?;
        Ok(Self {
            link: None,
            pending_accept: Some(rx),
            accept_stop: stop,
            role: crate::transport_srt::PeerRole::Listener,
            bind,
            peer: None,
            passphrase: passphrase.to_owned(),
            timeout: effective_timeout,
            generation: 0,
        })
    }

    pub fn receive(&mut self, wait: Duration) -> R<Vec<Packet>> {
        if self.link.is_none() {
            if let Some(rx) = &self.pending_accept {
                match rx.try_recv() {
                    Ok(Ok(established)) => {
                        self.pending_accept = None;
                        self.link = Some(established);
                    }
                    Ok(Err(err)) => {
                        self.pending_accept = None;
                        return Err(err);
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => {
                        return Ok(Vec::new());
                    }
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        self.pending_accept = None;
                        return Err("SRT listener accept terminated".into());
                    }
                }
            }
        }
        if self.link.as_ref().is_some_and(|link| link.peer_is_idle()) {
            self.reconnect()?;
        }
        self.link.as_mut().ok_or("source disconnected")?.receive(wait)?.into_iter().map(|packet| {
            let kind = match packet.kind {
                0 => PacketKind::Config, 1 => PacketKind::KeyFrame,
                2 => PacketKind::DeltaFrame, 3 => PacketKind::Audio,
                _ => return Err("unknown encoded packet kind".into()),
            };
            Ok(Packet { kind, pts_ms: packet.pts_ms, bytes: packet.payload })
        }).collect()
    }

    pub fn reconnect(&mut self) -> R<()> {
        let (config, configured_timeout) = configured_srt_transport()?;
        self.link.take();
        let next_gen = self.generation.wrapping_add(1);
        if self.role == crate::transport_srt::PeerRole::Listener {
            let mut reopened = Self::open_listener_async(self.bind, &self.passphrase, self.timeout)?;
            reopened.generation = next_gen;
            *self = reopened;
        } else {
            self.link = Some(crate::stream::LiveLink::open(
                self.role,
                self.bind,
                self.peer,
                &self.passphrase,
                config,
                self.timeout.max(configured_timeout),
            )?);
            self.generation = next_gen;
        }
        Ok(())
    }

    pub fn generation(&self) -> u64 { self.generation }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    struct SrtTestSettings {
        data: Option<std::ffi::OsString>,
        transport: Vec<(&'static str, Option<std::ffi::OsString>)>,
    }
    impl SrtTestSettings {
        fn isolate() -> Self {
            let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("bloat/tmp/srt-capture-test");
            std::fs::create_dir_all(&path).unwrap();
            let previous = std::env::var_os("DISC_LIBRARY_DATA");
            std::env::set_var("DISC_LIBRARY_DATA", path);
            let transport = ["DISC_LIBRARY_SRT_ROLE", "DISC_LIBRARY_SRT_BIND", "DISC_LIBRARY_SRT_PEER"]
                .into_iter().map(|key| {
                    let saved = std::env::var_os(key);
                    std::env::remove_var(key);
                    (key, saved)
                }).collect();
            Self { data: previous, transport }
        }
    }
    impl Drop for SrtTestSettings {
        fn drop(&mut self) {
            if let Some(value) = &self.data { std::env::set_var("DISC_LIBRARY_DATA", value); }
            else { std::env::remove_var("DISC_LIBRARY_DATA"); }
            for (key, saved) in &self.transport {
                if let Some(value) = saved { std::env::set_var(key, value); }
                else { std::env::remove_var(key); }
            }
        }
    }

    #[test]
    fn endpoint_parsing_covers_every_scheme() {
        let rtmp = Endpoint::parse("rtmp://localhost/live/key").unwrap();
        assert_eq!(
            rtmp,
            Endpoint::Rtmp {
                host: "localhost".into(),
                port: 1_935,
                app: "live".into(),
                stream: "key".into(),
            }
        );
        let custom = Endpoint::parse("rtmp://example.invalid:1936/app/sub/key").unwrap();
        assert_eq!(custom.port(), 1_936);
        assert_eq!(custom.rtmp_parts(), Some(("app", "sub/key")));

        let rtmps = Endpoint::parse("rtmps://example.invalid/live/key").unwrap();
        assert_eq!(rtmps.port(), 443);
        assert_eq!(rtmps.scheme(), "rtmps");

        // Case-insensitive schemes.
        assert!(Endpoint::parse("RTMP://example.invalid/live/key").is_ok());

        let srt = Endpoint::parse("srt://localhost:1234").unwrap();
        assert_eq!(
            srt,
            Endpoint::Srt {
                host: "localhost".into(),
                port: 1_234,
                stream_id: String::new(),
                mode: None,
            }
        );
        let srt_default = Endpoint::parse("srt://localhost").unwrap();
        assert_eq!(srt_default.port(), 9_710);
        let srt_query = Endpoint::parse("srt://localhost:1234?streamid=mystream&mode=live").unwrap();
        assert_eq!(srt_query.rtmp_parts(), None);
        match srt_query {
            Endpoint::Srt { stream_id, mode, .. } => {
                assert_eq!(stream_id, "mystream");
                assert_eq!(mode.as_deref(), Some("caller"));
            },
            other => panic!("expected srt, got {other:?}"),
        }
        let caller = Endpoint::parse("srt://localhost:1234?mode=caller").unwrap();
        assert!(matches!(caller, Endpoint::Srt { mode: Some(mode), .. } if mode == "caller"));
        // The streamid query wins over a path segment.
        let both = Endpoint::parse("srt://localhost:1234/pathkey?streamid=querykey").unwrap();
        match both {
            Endpoint::Srt { stream_id, .. } => assert_eq!(stream_id, "querykey"),
            other => panic!("expected srt, got {other:?}"),
        }
        // A bare path is the stream id.
        let path_key = Endpoint::parse("srt://localhost:1234/pathkey").unwrap();
        match path_key {
            Endpoint::Srt { stream_id, .. } => assert_eq!(stream_id, "pathkey"),
            other => panic!("expected srt, got {other:?}"),
        }
    }

    #[test]
    fn endpoint_parsing_refuses_broken_addresses() {
        assert!(Endpoint::parse("http://example.invalid/live").is_err());
        assert!(Endpoint::parse("").is_err());
        assert!(Endpoint::parse("rtmp://").is_err());
        assert!(Endpoint::parse("rtmp://localhost").is_err());
        assert!(Endpoint::parse("rtmp://localhost/live").is_err());
        assert!(Endpoint::parse("rtmp://localhost:99999/live/key").is_err());
        assert!(Endpoint::parse("rtmp://:1935/live/key").is_err());
        assert!(Endpoint::parse("srt://localhost:notaport").is_err());
        // Bracketed IPv6 hosts parse.
        let v6 = Endpoint::parse("rtmp://[::1]:1935/live/key").unwrap();
        assert_eq!(v6.host(), "[::1]");
        assert_eq!(v6.port(), 1_935);
    }

    #[test]
    fn flv_header_and_tag_bytes_are_exact() {
        assert_eq!(flv_header(true, true), b"FLV\x01\x05\x00\x00\x00\x09");
        assert_eq!(flv_header(true, false), b"FLV\x01\x04\x00\x00\x00\x09");
        assert_eq!(flv_header(false, true), b"FLV\x01\x01\x00\x00\x00\x09");
        assert_eq!(flv_header(false, false), b"FLV\x01\x00\x00\x00\x00\x09");

        let tag = flv_tag(9, 1_000, &[1, 2, 3]);
        assert_eq!(
            tag,
            vec![
                9, 0, 0, 3, // tag type + size
                0, 3, 0xE8, 0, // timestamp 1000 ms
                0, 0, 0, // stream id
                1, 2, 3, // payload
                0, 0, 0, 14, // previous tag size: 11 + 3
            ]
        );
        // Timestamps beyond 24 bits spill into the extended byte.
        let far = flv_tag(8, 0x0102_0304, &[]);
        assert_eq!(&far[4..8], &[0x02, 0x03, 0x04, 0x01]);
        assert_eq!(far.len(), 15);
    }

    #[test]
    fn flv_payloads_carry_the_codec_and_nalu_framing() {
        // A key frame: frame type 1, codec 7 (AVC), NALU packet type 1.
        let payload = flv_video_payload(1, 7, 1, 0, &[&[0xAA, 0xBB]]);
        assert_eq!(payload[0], 0x17);
        assert_eq!(payload[1], 0x40);
        assert_eq!(&payload[5..9], &[0, 0, 0, 2]);
        assert_eq!(&payload[9..], &[0xAA, 0xBB]);
        // A sequence header: frame type 0, packet type 0.
        let header = flv_video_payload(0, 7, 0, 0, &[&[1, 2, 3, 4]]);
        assert_eq!(header[0], 0x07);
        assert_eq!(header[1], 0x00);
        // Composition time survives the split encoding: -3 as a 24-bit value.
        let cts = flv_video_payload(1, 7, 1, -3, &[&[9]]);
        let ct = ((cts[1] as u32 & 0x3F) << 18)
            | ((cts[2] as u32) << 10)
            | ((cts[3] as u32) << 2)
            | (cts[4] as u32 >> 6);
        assert_eq!(ct, 0x00FF_FFFD);
        assert_eq!(cts.len(), 5 + 4 + 1);

        let audio = flv_audio_payload(&[0x34, 0x12], 2);
        assert_eq!(audio[0], 0x03 | (3 << 1) | (1 << 3) | (1 << 5));
        assert_eq!(audio[1], 0);
        assert_eq!(&audio[2..], &[0x34, 0x12]);
        let mono = flv_audio_payload(&[1], 1);
        assert_eq!(mono[0] >> 5, 0);
    }

    #[test]
    fn amf0_encodings_are_exact() {
        assert_eq!(amf0_number(1.0), vec![0x00, 0x3F, 0xF0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(amf0_null(), vec![0x05]);
        assert_eq!(
            amf0_string("hi"),
            vec![0x02, 0x00, 0x02, b'h', b'i']
        );
        let object = amf0_object(&[("app", amf0_string("live"))]);
        assert_eq!(object[0], 0x03);
        // The object ends with the end-of-object marker.
        assert_eq!(&object[object.len() - 3..], &[0x00, 0x00, 0x09]);
        assert!(object.windows(2).any(|w| w == [0x00, 0x03]));

        // The stream-id parser reads a createStream reply.
        let mut reply = amf0_string("_result");
        reply.extend_from_slice(&amf0_number(7.0));
        reply.extend_from_slice(&amf0_null());
        assert_eq!(parse_stream_id(&reply), Some(7));
        // A server that answers with the transaction id and then the stream
        // id: the stream id is the last number the reply carries.
        let mut full = amf0_string("_result");
        full.extend_from_slice(&amf0_number(3.0));
        full.extend_from_slice(&amf0_null());
        full.extend_from_slice(&amf0_number(9.0));
        assert_eq!(parse_stream_id(&full), Some(9));
        assert_eq!(parse_stream_id(&[0x05]), None);
        assert_eq!(parse_stream_id(&amf0_number(7.0)), None);
    }

    #[test]
    fn rtmp_headers_and_chunking_are_exact() {
        let header = rtmp_message_header(0, 3, 0, 4, RTMP_MSG_SET_CHUNK_SIZE, 0).unwrap();
        // Basic header fmt 0 csid 3, then timestamp/length/type/stream-id.
        assert_eq!(header[0], 0x03);
        assert_eq!(header.len(), 12);
        assert_eq!(header[4..7], [0u8, 0, 4]);
        assert_eq!(header[7], RTMP_MSG_SET_CHUNK_SIZE);

        // Channel ids at or above 64 use the two-byte form: channel field 1
        // then (csid - 64) little-endian.
        let big = rtmp_message_header(0, 64, 0, 0, 0, 0).unwrap();
        assert_eq!(big[0], 0x01);
        assert_eq!(&big[1..3], &[0x00, 0x00]);
        assert_eq!(big.len(), 13);
        let wide = rtmp_message_header(0, 320, 0, 0, 0, 0).unwrap();
        assert_eq!(wide[0], 0x01);
        assert_eq!(&wide[1..3], &(256u16.to_le_bytes()));

        // Timestamps at the 24-bit ceiling spill into the extended field:
        // the three byte field turns to all ones and the real value follows.
        let far = rtmp_message_header(0, 3, 0x00FF_FFFF, 0, 0, 0).unwrap();
        assert_eq!(&far[1..4], &[0xFF, 0xFF, 0xFF]);
        assert_eq!(&far[4..8], &0x00FF_FFFFu32.to_be_bytes());
        assert_eq!(far.len(), 16);

        assert!(rtmp_message_header(4, 3, 0, 0, 0, 0).is_err());
        assert!(rtmp_chunk_message(3, 0, 0, 0, 0, &[1, 2, 3]).is_err());

        // A small payload stays in one chunk; a large one splits with fmt 3
        // continuation headers.
        let one = rtmp_chunk_message(5, 100, RTMP_MSG_VIDEO, 1, 128, &[7; 50]).unwrap();
        assert_eq!(one.len(), 12 + 50);
        let many = rtmp_chunk_message(5, 100, RTMP_MSG_VIDEO, 1, 10, &[9; 25]).unwrap();
        // header + 10 bytes + (1 + 10) + (1 + 5)
        assert_eq!(many.len(), 12 + 10 + 11 + 6);
        assert_eq!(many[12..22], [9; 10]);
        assert_eq!(many[22], 0xC5);
        assert_eq!(many[23..33], [9; 10]);
        assert_eq!(many[33], 0xC5);
        assert_eq!(many[34..39], [9; 5]);
        // An empty payload is header only.
        let empty = rtmp_chunk_message(5, 0, 0x14, 0, 128, &[]).unwrap();
        assert_eq!(empty.len(), 12);
    }

    #[test]
    fn handshake_bytes_are_well_formed() {
        let random = handshake_random();
        assert!(random.iter().any(|&b| b != 0));
        let c0c1 = rtmp_c0c1(0, &random);
        // C0 is the version byte and C1 is 1536 bytes: the timestamp, four
        // zero bytes and the random block. C2 is a message of its own.
        assert_eq!(c0c1.len(), 1_537);
        assert_eq!(c0c1[0], 3);
        assert_eq!(&c0c1[1..5], &[0, 0, 0, 0], "the C1 timestamp starts at zero");
        assert_eq!(&c0c1[5..9], &[0, 0, 0, 0], "the C1 zero field follows");
        assert_eq!(&c0c1[9..9 + 1_528], &random);
        let s1 = [5u8; 1536];
        assert_eq!(rtmp_c2(&s1), s1.to_vec());
        assert_eq!(rtmp_c2(&s1).len(), 1_536);
    }

    /// A loopback RTMP server: answers the handshake, answers commands with
    /// _result, reassembles chunked messages and collects them. The listener
    /// is bound by the caller, so the client can never race the bind.
    fn loopback_server(
        listener: TcpListener,
        assigned_stream_id: u32,
    ) -> std::thread::JoinHandle<Vec<(u8, u32, Vec<u8>)>> {
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut hello = vec![0u8; 1_537];
            stream.read_exact(&mut hello).unwrap();
            assert_eq!(hello[0], 3, "the client opens with the protocol version");
            // S1 is 1536 bytes: the timestamp, four zero bytes and the
            // random block. S2 echoes S1.
            let mut s1 = vec![0u8; 4];
            s1.extend_from_slice(&[0u8; 4]);
            s1.extend_from_slice(&[7u8; 1_528]);
            assert_eq!(s1.len(), 1_536);
            let mut response = vec![3u8];
            response.extend_from_slice(&s1);
            response.extend_from_slice(&s1);
            stream.write_all(&response).unwrap();
            let mut c2 = vec![0u8; 1_536];
            stream.read_exact(&mut c2).unwrap();
            assert_eq!(c2, s1, "C2 must echo S1");

            let mut chunk_size: u32 = 128;
            let mut collected: Vec<(u8, u32, Vec<u8>)> = Vec::new();
            loop {
                let mut basic = [0u8; 1];
                if stream.read_exact(&mut basic).is_err() {
                    break;
                }
                let fmt = basic[0] >> 6;
                let csid = (basic[0] & 0x3F) as u32;
                let mut header = [0u8; 11];
                if stream.read_exact(&mut header).is_err() {
                    break;
                }
                let length = u32::from_be_bytes([0, header[3], header[4], header[5]]);
                let msg_type = header[6];
                let stream_id = u32::from_le_bytes([header[7], header[8], header[9], header[10]]);
                let mut payload = Vec::new();
                while (payload.len() as u32) < length {
                    if !payload.is_empty() {
                        let mut cont = [0u8; 1];
                        stream.read_exact(&mut cont).unwrap();
                    }
                    let want = (length as usize - payload.len()).min(chunk_size as usize);
                    let mut block = vec![0u8; want];
                    stream.read_exact(&mut block).unwrap();
                    payload.extend_from_slice(&block);
                }
                let _ = fmt;
                let _ = csid;
                if msg_type == RTMP_MSG_SET_CHUNK_SIZE {
                    chunk_size = u32::from_le_bytes(payload[..4].try_into().unwrap());
                    continue;
                }
                if msg_type == RTMP_MSG_COMMAND {
                    // Answer every command with a _result; createStream
                    // carries the assigned stream id.
                    let is_create = payload.starts_with(&amf0_string("createStream"));
                    let mut reply = amf0_string("_result");
                    if is_create {
                        reply.extend_from_slice(&amf0_number(assigned_stream_id as f64));
                    }
                    reply.extend_from_slice(&amf0_null());
                    let out = rtmp_chunk_message(3, 0, RTMP_MSG_COMMAND, 0, chunk_size, &reply).unwrap();
                    stream.write_all(&out).unwrap();
                    continue;
                }
                collected.push((msg_type, stream_id, payload));
            }
            collected
        })
    }

    #[test]
    fn the_rtmp_session_connects_publishes_and_sends_media() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = loopback_server(listener, 7);

        let endpoint = Endpoint::parse(&format!("rtmp://127.0.0.1:{port}/live/key")).unwrap();
        let mut sink =
            RtmpStreamSink::connect(&endpoint, StreamTracks::BOTH, Duration::from_secs(5)).unwrap();
        assert_eq!(sink.connection.stream_id(), 7, "the createStream reply must set the stream id");

        // Send a config packet, a key frame larger than one chunk and an
        // audio block, so the chunked path is exercised end to end.
        sink.send_packet(&Packet {
            kind: PacketKind::Config,
            pts_ms: 0,
            bytes: vec![0x01, 0x02],
        })
        .unwrap();
        sink.send_packet(&Packet {
            kind: PacketKind::KeyFrame,
            pts_ms: 0,
            bytes: vec![0xAA; 5_000],
        })
        .unwrap();
        sink.send_packet(&Packet {
            kind: PacketKind::Audio,
            pts_ms: 21,
            bytes: vec![0x34, 0x12, 0x78, 0x56],
        })
        .unwrap();
        sink.finish().unwrap();

        let collected = server.join().unwrap();
        // Three media messages, in order.
        assert_eq!(collected.len(), 3);
        assert_eq!(collected[0].0, RTMP_MSG_VIDEO);
        assert_eq!(collected[1].0, RTMP_MSG_VIDEO);
        assert_eq!(collected[2].0, RTMP_MSG_AUDIO);
        // Media rides on the assigned stream id.
        assert_eq!(collected[0].1, 7);
        assert_eq!(collected[1].1, 7);
        assert_eq!(collected[2].1, 7);
        // The stream opens with the FLV header the container starts with.
        assert_eq!(&collected[0].2[..9], &flv_header(true, true)[..]);
        // The key frame chunked at 4096 still reassembles byte-exact.
        let video = &collected[1].2;
        assert_eq!(&video[0..5], &[0x17, 0x40, 0, 0, 0]);
        assert_eq!(&video[9..9 + 5_000], &[0xAA; 5_000][..]);
        // The audio tag carries the PCM samples.
        let audio = &collected[2].2;
        assert_eq!(&audio[audio.len() - 4..], &[0x34, 0x12, 0x78, 0x56]);
    }

    #[test]
    fn an_audio_only_stream_leaves_the_picture_out() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = loopback_server(listener, 3);

        let endpoint = Endpoint::parse(&format!("rtmp://127.0.0.1:{port}/live/key")).unwrap();
        let mut sink =
            RtmpStreamSink::connect(&endpoint, StreamTracks::AUDIO_ONLY, Duration::from_secs(5))
                .unwrap();
        // A picture packet has no place on a sound-only stream.
        sink.send_packet(&Packet {
            kind: PacketKind::KeyFrame,
            pts_ms: 0,
            bytes: vec![0xAA; 32],
        })
        .unwrap();
        sink.send_packet(&Packet {
            kind: PacketKind::Audio,
            pts_ms: 21,
            bytes: vec![0x34, 0x12, 0x78, 0x56],
        })
        .unwrap();
        sink.finish().unwrap();

        let collected = server.join().unwrap();
        assert_eq!(collected.len(), 1, "only the sound packet reaches the stream");
        assert_eq!(collected[0].0, RTMP_MSG_AUDIO);
        // The header announces the sound track alone.
        assert_eq!(&collected[0].2[..9], &flv_header(true, false)[..]);
        assert_eq!(&collected[0].2[collected[0].2.len() - 4..], &[0x34, 0x12, 0x78, 0x56]);
    }

    #[test]
    fn the_srt_sink_fragments_onto_the_wire() {
        let _lock = crate::overrides::test_env_lock();
        let _settings = SrtTestSettings::isolate();
        let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        let addr = socket.local_addr().unwrap();
        drop(socket);
        let receiver = std::thread::spawn(move || {
            let config = crate::transport_srt::TransportConfig::new(200, 5_000, SRT_MTU + 16,
                0, crate::transport_srt::FecMatrix::new(2, 2).unwrap(), 256).unwrap();
            let mut link = crate::stream::LiveLink::open(
                crate::transport_srt::PeerRole::Listener, addr, None,
                "local stream phrase", config, Duration::from_secs(20)).unwrap();
            let received_by = Instant::now() + Duration::from_secs(20);
            loop {
                if let Some(packet) = link.receive(Duration::from_millis(50)).unwrap().pop() {
                    return packet;
                }
                assert!(Instant::now() < received_by, "SRT sink did not send encoded packet");
            }
        });
        let ready_by = Instant::now() + Duration::from_secs(20);
        while UdpSocket::bind(addr).is_ok() {
            assert!(Instant::now() < ready_by, "SRT receiver did not bind");
            std::thread::sleep(Duration::from_millis(2));
        }
        let endpoint = Endpoint::parse(&format!("srt://{}:{}", addr.ip(), addr.port())).unwrap();
        let mut sink =
            SrtStreamSink::connect_with_passphrase(&endpoint, StreamTracks::BOTH,
                "local stream phrase", Duration::from_secs(20)).unwrap();
        sink.send_packet(&Packet {
            kind: PacketKind::KeyFrame,
            pts_ms: 500,
            // Larger than one SRT MTU, so it fragments.
            bytes: vec![0xBB; SRT_MTU],
        })
        .unwrap();
        sink.finish().unwrap();

        let packet = receiver.join().unwrap();
        assert_eq!(packet.kind, 1);
        assert_eq!(packet.pts_ms, 500);
        assert_eq!(packet.payload, vec![0xBB; SRT_MTU]);
    }

    #[test]
    fn srt_capture_sink_accepts_listener_mode_from_endpoint() {
        let _lock = crate::overrides::test_env_lock();
        let _settings = SrtTestSettings::isolate();
        let reserved = UdpSocket::bind("127.0.0.1:0").unwrap();
        let address = reserved.local_addr().unwrap();
        drop(reserved);
        let endpoint = Endpoint::parse(&format!("srt://127.0.0.1:{}?mode=listener", address.port())).unwrap();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let sender = std::thread::spawn(move || {
            let mut sink = SrtStreamSink::connect_with_passphrase(&endpoint,
                StreamTracks::BOTH, "listener phrase", Duration::from_secs(20)).unwrap();
            sink.send_packet(&Packet { kind: PacketKind::Audio, pts_ms: 81,
                bytes: vec![3, 1, 4] }).unwrap();
            done_rx.recv_timeout(Duration::from_secs(20)).unwrap();
        });
        let ready_by = Instant::now() + Duration::from_secs(20);
        while UdpSocket::bind(address).is_ok() {
            assert!(Instant::now() < ready_by, "SRT listener did not bind");
            std::thread::sleep(Duration::from_millis(2));
        }
        let config = crate::transport_srt::TransportConfig::new(200, 5_000, SRT_MTU + 16,
            0, crate::transport_srt::FecMatrix::new(2, 2).unwrap(), 256).unwrap();
        let connect_by = Instant::now() + Duration::from_secs(20);
        let mut receiver = loop {
            match crate::stream::LiveLink::open(
                crate::transport_srt::PeerRole::Caller, "127.0.0.1:0".parse().unwrap(),
                Some(address), "listener phrase", config.clone(), Duration::from_secs(20)) {
                Ok(link) => break link,
                Err(reason) if reason.contains("Connection refused") => {
                    assert!(Instant::now() < connect_by, "SRT caller did not connect: {reason}");
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(reason) => panic!("SRT caller failed: {reason}"),
            }
        };
        let received_by = Instant::now() + Duration::from_secs(20);
        let packet = loop {
            if let Some(packet) = receiver.receive(Duration::from_millis(50)).unwrap().pop() {
                break packet;
            }
            assert!(Instant::now() < received_by, "SRT listener did not send encoded audio");
        };
        done_tx.send(()).unwrap();
        sender.join().unwrap();
        assert_eq!(packet.kind, 3);
        assert_eq!(packet.pts_ms, 81);
        assert_eq!(packet.payload, vec![3, 1, 4]);
    }
}
