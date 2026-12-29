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
use std::net::SocketAddr;
use std::net::{TcpStream, ToSocketAddrs, UdpSocket};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use disc_library::simulcast_failover::{
    decide as decide_failover, probe_order as failover_probe_order, FailoverEndpoint,
    FailoverPolicy, FailoverRecord, ProbeOrder,
};

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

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

/// A parsed stream endpoint: rtmp, rtmps, srt, rist, or whip (RFC 9725 WebRTC ingest).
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
    Rist {
        host: String,
        port: u16,
        stream_id: String,
        url: String,
    },
    Whip {
        secure: bool,
        host: String,
        port: u16,
        path: String,
        bearer_token: Option<String>,
    },
}

impl Endpoint {
    /// Parse an rtmp, rtmps, srt, rist, whip, whips, or HTTPS WHIP ingest address.
    pub fn parse(url: &str) -> R<Self> {
        let trimmed = url.trim();
        let lower = trimmed.to_ascii_lowercase();
        let (scheme, rest) = if lower.starts_with("rtmps://") {
            ("rtmps", &trimmed["rtmps://".len()..])
        } else if lower.starts_with("rtmp://") {
            ("rtmp", &trimmed["rtmp://".len()..])
        } else if lower.starts_with("srt://") {
            ("srt", &trimmed["srt://".len()..])
        } else if lower.starts_with("rist://") {
            let parsed = crate::transport_rist::RistUrl::parse(trimmed)?;
            return Ok(Endpoint::Rist {
                host: parsed.host,
                port: parsed.port,
                stream_id: parsed.stream_id,
                url: trimmed.to_owned(),
            });
        } else if lower.starts_with("whips://") {
            ("whips", &trimmed["whips://".len()..])
        } else if lower.starts_with("whip://") {
            ("whip", &trimmed["whip://".len()..])
        } else if lower.starts_with("https://")
            && (lower.contains("/whip")
                || lower.contains("/webrtc")
                || lower.contains("/publish")
                || lower.contains("/offer"))
        {
            ("whips", &trimmed["https://".len()..])
        } else {
            return Err(format!(
                "The stream endpoint must be an rtmp, rtmps, srt, rist, whip, or whips address: {}",
                crate::transport_rist::redact_rist_url(url)
            ));
        };
        let (authority, remainder) = match rest.find(|c| c == '/' || c == '?') {
            Some(index) => (&rest[..index], &rest[index..]),
            None => (rest, ""),
        };
        match scheme {
            "whip" | "whips" => {
                let secure = scheme == "whips";
                let default_port = if secure { 443 } else { 80 };
                let (host, port) = split_host_port(authority, default_port)?;
                let (raw_path, query) = match remainder.find('?') {
                    Some(index) => (&remainder[..index], Some(&remainder[index + 1..])),
                    None => (remainder, None),
                };
                let mut bearer_token = None;
                let mut kept_query = Vec::new();
                if let Some(q) = query {
                    for pair in q.split('&') {
                        if pair.is_empty() {
                            continue;
                        }
                        if let Some((k, v)) = pair.split_once('=') {
                            if (k.eq_ignore_ascii_case("token") || k.eq_ignore_ascii_case("bearer"))
                                && !v.is_empty()
                            {
                                bearer_token = Some(v.to_owned());
                                continue;
                            }
                        }
                        kept_query.push(pair);
                    }
                }
                let mut path = if raw_path.is_empty() {
                    "/whip".to_owned()
                } else if raw_path.starts_with('/') {
                    raw_path.to_owned()
                } else {
                    format!("/{raw_path}")
                };
                if !kept_query.is_empty() {
                    path.push('?');
                    path.push_str(&kept_query.join("&"));
                }
                Ok(Endpoint::Whip {
                    secure,
                    host,
                    port,
                    path,
                    bearer_token,
                })
            }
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
                                return Err(
                                    "SRT mode must be caller, listener or rendezvous".into()
                                );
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
                    Ok(Endpoint::Rtmps {
                        host,
                        port,
                        app,
                        stream,
                    })
                } else {
                    Ok(Endpoint::Rtmp {
                        host,
                        port,
                        app,
                        stream,
                    })
                }
            }
        }
    }

    pub fn scheme(&self) -> &'static str {
        match self {
            Endpoint::Rtmp { .. } => "rtmp",
            Endpoint::Rtmps { .. } => "rtmps",
            Endpoint::Srt { .. } => "srt",
            Endpoint::Rist { .. } => "rist",
            Endpoint::Whip { secure: true, .. } => "whips",
            Endpoint::Whip { secure: false, .. } => "whip",
        }
    }

    pub fn host(&self) -> &str {
        match self {
            Endpoint::Rtmp { host, .. } => host,
            Endpoint::Rtmps { host, .. } => host,
            Endpoint::Srt { host, .. } => host,
            Endpoint::Rist { host, .. } => host,
            Endpoint::Whip { host, .. } => host,
        }
    }

    pub fn port(&self) -> u16 {
        match self {
            Endpoint::Rtmp { port, .. } => *port,
            Endpoint::Rtmps { port, .. } => *port,
            Endpoint::Srt { port, .. } => *port,
            Endpoint::Rist { port, .. } => *port,
            Endpoint::Whip { port, .. } => *port,
        }
    }

    /// The application and stream key of an RTMP endpoint.
    pub fn rtmp_parts(&self) -> Option<(&str, &str)> {
        match self {
            Endpoint::Rtmp { app, stream, .. } => Some((app, stream)),
            Endpoint::Rtmps { app, stream, .. } => Some((app, stream)),
            Endpoint::Srt { .. } | Endpoint::Rist { .. } | Endpoint::Whip { .. } => None,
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

/// The FLV video-tag payload for one AVC packet (FLV v10.1 spec):
/// byte 0 = `(frame_type << 4) | (codec_id & 0x0F)` (e.g. `0x17` keyframe AVC,
/// `0x27` interframe AVC), byte 1 = `AVCPacketType` (`0` sequence header, `1`
/// NALU, `2` end of sequence), bytes 2..5 = 24-bit signed big-endian
/// `CompositionTime` in ms.
///
/// For `packet_type == 0` (AVC sequence header / `avcC`), payloads are written
/// raw without a 4-byte NALU length prefix. For `packet_type == 1` (AVC NALU),
/// each slice in `payloads` is prefixed with its 4-byte big-endian length.
pub fn flv_video_payload(
    frame_type: u8,
    codec_id: u8,
    packet_type: u8,
    composition_time: i32,
    payloads: &[&[u8]],
) -> Vec<u8> {
    let ct = composition_time as u32;
    let body_len: usize = if packet_type == 0 {
        payloads.iter().map(|p| p.len()).sum()
    } else {
        payloads.iter().map(|p| 4 + p.len()).sum()
    };
    let mut out = Vec::with_capacity(5 + body_len);
    out.push(((frame_type & 0x0F) << 4) | (codec_id & 0x0F));
    out.push(packet_type);
    out.push(((ct >> 16) & 0xFF) as u8);
    out.push(((ct >> 8) & 0xFF) as u8);
    out.push((ct & 0xFF) as u8);
    if packet_type == 0 {
        for payload in payloads {
            out.extend_from_slice(payload);
        }
    } else {
        for payload in payloads {
            out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
            out.extend_from_slice(payload);
        }
    }
    out
}

/// FLV v10.1 AVC Sequence Header (`0x17 0x00 0x00 0x00 0x00` + raw `avcC`).
pub fn flv_avc_sequence_header(avcc_record: &[u8]) -> Vec<u8> {
    flv_video_payload(1, 7, 0, 0, &[avcc_record])
}

/// FLV v10.1 AVC NALU payload for an ALREADY 4-byte length-prefixed AVCC
/// sample (as produced by `RealH264Encoder::encode_yuv420p`), avoiding double
/// length-prefixing.
pub fn flv_avc_avcc_sample(keyframe: bool, composition_time: i32, avcc_sample: &[u8]) -> Vec<u8> {
    let ct = composition_time as u32;
    let frame_type: u8 = if keyframe { 1 } else { 2 };
    let mut out = Vec::with_capacity(5 + avcc_sample.len());
    out.push((frame_type << 4) | 7);
    out.push(1); // AVCPacketType = 1 (AVC NALU)
    out.push(((ct >> 16) & 0xFF) as u8);
    out.push(((ct >> 8) & 0xFF) as u8);
    out.push((ct & 0xFF) as u8);
    out.extend_from_slice(avcc_sample);
    out
}

/// Video codec negotiated on an RTMP/RTMPS connection.
///
/// `H264` uses classic FLV v10.1 AVC tags (`0x17`/`0x27`), while `Hevc`
/// (`hvc1`) and `Av1` (`av01`) negotiate Enhanced RTMP v2 (`fourCcList` +
/// `IsExHeader = 1` extended video headers).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RtmpVideoCodec {
    #[default]
    H264,
    Hevc,
    Av1,
}

impl RtmpVideoCodec {
    pub fn parse(label: &str) -> Self {
        match label.trim().to_ascii_lowercase().as_str() {
            "hevc" | "h265" | "h.265" | "hvc1" => Self::Hevc,
            "av1" | "av01" => Self::Av1,
            _ => Self::H264,
        }
    }

    pub const fn from_live_codec(codec: disc_os_ffi::h264_annexb::LiveVideoCodec) -> Self {
        match codec {
            disc_os_ffi::h264_annexb::LiveVideoCodec::H264 => Self::H264,
            disc_os_ffi::h264_annexb::LiveVideoCodec::Hevc => Self::Hevc,
            disc_os_ffi::h264_annexb::LiveVideoCodec::Av1 => Self::Av1,
        }
    }

    /// FourCC for Enhanced RTMP v2 (`None` for classic AVC/H.264).
    pub const fn enhanced_fourcc(self) -> Option<[u8; 4]> {
        match self {
            Self::H264 => None,
            Self::Hevc => Some(*b"hvc1"),
            Self::Av1 => Some(*b"av01"),
        }
    }

    /// Numeric `videocodecid` advertised in AMF0 `onMetaData` (7 for AVC,
    /// big-endian FourCC integer for Enhanced RTMP v2 HEVC/AV1).
    pub const fn amf_videocodecid(self) -> f64 {
        match self {
            Self::H264 => 7.0,
            Self::Hevc => u32::from_be_bytes(*b"hvc1") as f64,
            Self::Av1 => u32::from_be_bytes(*b"av01") as f64,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::H264 => "H.264",
            Self::Hevc => "HEVC",
            Self::Av1 => "AV1",
        }
    }
}

/// Enhanced RTMP (E-RTMP v2) extended video header carrying FourCC (`b"hvc1"`
/// for HEVC, `b"av01"` for AV1) with `IsExHeader = 1` (`0x80`).
pub fn flv_enhanced_video_payload(
    frame_type: u8,
    packet_type: u8,
    fourcc: [u8; 4],
    payload: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(5 + payload.len());
    out.push(0x80 | ((frame_type & 0x07) << 4) | (packet_type & 0x0F));
    out.extend_from_slice(&fourcc);
    out.extend_from_slice(payload);
    out
}

/// Codec-aware FLV/RTMP video sequence header payload: classic AVC `0x17 0x00`
/// for H.264, or Enhanced RTMP v2 `PacketTypeSequenceStart` (`0x90` + FourCC)
/// for HEVC (`hvcC`) and AV1 (`av1C`).
pub fn flv_video_sequence_header(codec: RtmpVideoCodec, config_record: &[u8]) -> Vec<u8> {
    match codec {
        RtmpVideoCodec::H264 => flv_avc_sequence_header(config_record),
        RtmpVideoCodec::Hevc => flv_enhanced_video_payload(1, 0, *b"hvc1", config_record),
        RtmpVideoCodec::Av1 => flv_enhanced_video_payload(1, 0, *b"av01", config_record),
    }
}

/// Codec-aware FLV/RTMP coded video frame payload:
/// - `H264`: classic AVC NALU (`0x17`/`0x27` `0x01` + SI24 CTS + AVCC sample)
/// - `Hevc`: E-RTMP v2 `PacketTypeCodedFramesX` (`0x93`/`0xA3` + `"hvc1"` + HVCC)
///   when `composition_time == 0`, or `PacketTypeCodedFrames` (`0x91`/`0xA1` + `"hvc1"` + SI24 CTS + HVCC)
/// - `Av1`: E-RTMP v2 `PacketTypeCodedFrames` (`0x91`/`0xA1` + `"av01"` + raw OBU access unit)
pub fn flv_video_coded_frame(
    codec: RtmpVideoCodec,
    keyframe: bool,
    composition_time: i32,
    sample: &[u8],
) -> Vec<u8> {
    let frame_type: u8 = if keyframe { 1 } else { 2 };
    match codec {
        RtmpVideoCodec::H264 => flv_avc_avcc_sample(keyframe, composition_time, sample),
        RtmpVideoCodec::Hevc => {
            if composition_time == 0 {
                flv_enhanced_video_payload(frame_type, 3, *b"hvc1", sample)
            } else {
                let ct = composition_time as u32;
                let mut out = Vec::with_capacity(8 + sample.len());
                out.push(0x80 | ((frame_type & 0x07) << 4) | 1);
                out.extend_from_slice(b"hvc1");
                out.push(((ct >> 16) & 0xFF) as u8);
                out.push(((ct >> 8) & 0xFF) as u8);
                out.push((ct & 0xFF) as u8);
                out.extend_from_slice(sample);
                out
            }
        }
        RtmpVideoCodec::Av1 => flv_enhanced_video_payload(frame_type, 1, *b"av01", sample),
    }
}

/// The FLV audio-tag payload for one block of little-endian 16-bit PCM
/// (FLV v10.1 spec):
/// bits 7..4 = SoundFormat (3 = linear PCM LE), bits 3..2 = SoundRate
/// (3 = 44 kHz slot), bit 1 = SoundSize (1 = 16-bit), bit 0 = SoundType
/// (1 = stereo, 0 = mono), followed directly by raw PCM bytes.
pub fn flv_audio_payload(samples_le: &[u8], channels: u16) -> Vec<u8> {
    let sound_type = u8::from(channels >= 2);
    let first = (3u8 << 4) | (3u8 << 2) | (1u8 << 1) | sound_type;
    let mut out = Vec::with_capacity(1 + samples_le.len());
    out.push(first);
    out.extend_from_slice(samples_le);
    out
}

/// FLV v10.1 AAC Sequence Header (`0xAF 0x00` + ISO 14496-3 AudioSpecificConfig).
pub fn flv_aac_sequence_header(audio_specific_config: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + audio_specific_config.len());
    out.push(0xAF); // SoundFormat=10 (AAC), SoundRate=3 (44kHz), SoundSize=1 (16-bit), SoundType=1 (stereo)
    out.push(0x00); // AACPacketType = 0 (AAC sequence header)
    out.extend_from_slice(audio_specific_config);
    out
}

/// FLV v10.1 AAC Raw Frame (`0xAF 0x01` + raw ISO 14496-3 AAC-LC payload).
pub fn flv_aac_frame_payload(aac_raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + aac_raw.len());
    out.push(0xAF);
    out.push(0x01); // AACPacketType = 1 (AAC raw)
    out.extend_from_slice(aac_raw);
    out
}

/// Enhanced RTMP v2 Multitrack Audio Sequence Start (`ExAudioTagHeader`
/// `SoundFormat=9 | AudioPacketType=5 (Multitrack)`, `AvMultitrackType=0 (OneTrack) |
/// AudioPacketType=0 (SequenceStart)`, FourCC `mp4a`, `trackId`, AudioSpecificConfig).
pub fn flv_enhanced_audio_multitrack_sequence_header(
    track_id: u8,
    audio_specific_config: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(7 + audio_specific_config.len());
    out.push(0x95); // SoundFormat=9 (ExHeader) | AudioPacketType=5 (Multitrack)
    out.push(0x00); // AvMultitrackType=0 (OneTrack) | AudioPacketType=0 (SequenceStart)
    out.extend_from_slice(b"mp4a");
    out.push(track_id);
    out.extend_from_slice(audio_specific_config);
    out
}

/// Enhanced RTMP v2 Multitrack Audio Coded Frame (`ExAudioTagHeader`
/// `SoundFormat=9 | AudioPacketType=5 (Multitrack)`, `AvMultitrackType=0 (OneTrack) |
/// AudioPacketType=1 (CodedFrames)`, FourCC `mp4a`, `trackId`, raw AAC-LC frame).
pub fn flv_enhanced_audio_multitrack_frame(track_id: u8, aac_raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(7 + aac_raw.len());
    out.push(0x95); // SoundFormat=9 (ExHeader) | AudioPacketType=5 (Multitrack)
    out.push(0x01); // AvMultitrackType=0 (OneTrack) | AudioPacketType=1 (CodedFrames)
    out.extend_from_slice(b"mp4a");
    out.push(track_id);
    out.extend_from_slice(aac_raw);
    out
}

// -- AMF0 -------------------------------------------------------------------

/// AMF0 number: marker 0x00 plus a big-endian double.
pub fn amf0_number(value: f64) -> Vec<u8> {
    let mut out = vec![0x00];
    out.extend_from_slice(&value.to_be_bytes());
    out
}

/// AMF0 boolean: marker 0x01 plus a single byte (0 or 1).
pub fn amf0_bool(value: bool) -> Vec<u8> {
    vec![0x01, u8::from(value)]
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

/// AMF0 ECMA array: marker 0x08, 32-bit BE count, key/value pairs, then end-of-object marker.
pub fn amf0_ecma_array(fields: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut out = vec![0x08];
    out.extend_from_slice(&(fields.len() as u32).to_be_bytes());
    for (key, value) in fields {
        out.extend_from_slice(&(key.len() as u16).to_be_bytes());
        out.extend_from_slice(key.as_bytes());
        out.extend_from_slice(value);
    }
    out.extend_from_slice(&[0x00, 0x00, 0x09]);
    out
}

/// AMF0 strict array: marker 0x0A, 32-bit BE item count, then encoded items
/// (used for Enhanced RTMP v2 `fourCcList` negotiation in `connect`).
pub fn amf0_strict_array(items: &[Vec<u8>]) -> Vec<u8> {
    let mut out = vec![0x0A];
    out.extend_from_slice(&(items.len() as u32).to_be_bytes());
    for item in items {
        out.extend_from_slice(item);
    }
    out
}

/// Read one AMF0 value at `offset`: its marker and the offset just past it.
/// Follows AMF0 specification byte offsets accurately for Number,
/// Boolean, String, Object, Null, Undefined, and ECMA Array.
fn amf0_value_at(payload: &[u8], offset: usize) -> Option<(u8, usize)> {
    let marker = *payload.get(offset)?;
    match marker {
        // Number: marker (1) + IEEE-754 double (8).
        0x00 => (offset + 9 <= payload.len()).then_some((marker, offset + 9)),
        // Boolean: marker (1) + flag (1).
        0x01 => (offset + 2 <= payload.len()).then_some((marker, offset + 2)),
        // String: marker (1) + 16-bit BE length (2) + bytes.
        0x02 => {
            let len =
                u16::from_be_bytes(payload.get(offset + 1..offset + 3)?.try_into().ok()?) as usize;
            let end = offset + 3 + len;
            (end <= payload.len()).then_some((marker, end))
        }
        // Object (0x03) or ECMA Array (0x08): marker (1) + [4-byte count for 0x08]
        // + key/value pairs terminated by 0x00 0x00 0x09.
        0x03 | 0x08 => {
            let mut cursor = offset + 1;
            if marker == 0x08 {
                cursor += 4;
            }
            loop {
                let len =
                    u16::from_be_bytes(payload.get(cursor..cursor + 2)?.try_into().ok()?) as usize;
                cursor += 2;
                if len == 0 {
                    // Terminator byte 0x09 immediately follows the empty key length.
                    if *payload.get(cursor)? != 0x09 {
                        return None;
                    }
                    return Some((marker, cursor + 1));
                }
                cursor += len;
                cursor = amf0_value_at(payload, cursor)?.1;
            }
        }
        // Null and undefined.
        0x05 | 0x06 => Some((marker, offset + 1)),
        // Strict array: marker (1) + 32-bit count (4) + items.
        0x0A => {
            let count =
                u32::from_be_bytes(payload.get(offset + 1..offset + 5)?.try_into().ok()?) as usize;
            let mut cursor = offset + 5;
            for _ in 0..count {
                cursor = amf0_value_at(payload, cursor)?.1;
            }
            Some((marker, cursor))
        }
        // Long string: marker (1) + 32-bit length (4) + bytes.
        0x0C => {
            let len =
                u32::from_be_bytes(payload.get(offset + 1..offset + 5)?.try_into().ok()?) as usize;
            let end = offset + 5 + len;
            (end <= payload.len()).then_some((marker, end))
        }
        _ => None,
    }
}

/// Extract the leading AMF0 command name string (e.g. `"_result"`, `"_error"`, `"onStatus"`).
fn amf0_command_name(payload: &[u8]) -> Option<String> {
    if *payload.first()? != 0x02 {
        return None;
    }
    let len = u16::from_be_bytes(payload.get(1..3)?.try_into().ok()?) as usize;
    let bytes = payload.get(3..3 + len)?;
    std::str::from_utf8(bytes).ok().map(str::to_owned)
}

/// Inspect an AMF0 command payload for server rejections (`_error`, `level = "error"`,
/// `NetConnection.Connect.Rejected`, `NetStream.Publish.BadName`, etc.).
fn amf0_error_reason(payload: &[u8]) -> Option<String> {
    let name = amf0_command_name(payload)?;
    if name == "_error" {
        return Some("RTMP server rejected command (_error)".into());
    }
    if name == "onStatus" {
        let lower = String::from_utf8_lossy(payload).to_ascii_lowercase();
        if lower.contains("badname")
            || lower.contains("rejected")
            || lower.contains("failed")
            || lower.contains("unauthorized")
            || lower.contains("level\x02\x00\x05error")
        {
            return Some("RTMP server rejected stream publish (onStatus error)".into());
        }
    }
    None
}

/// The stream id inside a createStream reply: an AMF0 command whose name is
/// `_result`, followed by the transaction id, null command object, and the
/// assigned stream id. Best-effort - the engine falls back to id 1 when the
/// reply does not carry a valid numeric stream id.
fn parse_stream_id(payload: &[u8]) -> Option<u32> {
    if payload.first()? != &0x02 {
        return None;
    }
    let len = u16::from_be_bytes(payload.get(1..3)?.try_into().ok()?) as usize;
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

/// The RTMP message type ids the white-room stream path speaks (RTMP 1.0 spec).
pub const RTMP_MSG_SET_CHUNK_SIZE: u8 = 0x01;
pub const RTMP_MSG_ACK: u8 = 0x03;
pub const RTMP_MSG_USER_CONTROL: u8 = 0x04;
pub const RTMP_MSG_WINDOW_ACK_SIZE: u8 = 0x05;
pub const RTMP_MSG_SET_PEER_BANDWIDTH: u8 = 0x06;
pub const RTMP_MSG_AUDIO: u8 = 0x08;
pub const RTMP_MSG_VIDEO: u8 = 0x09;
/// AMF0 data message (`@setDataFrame` / `onMetaData`).
pub const RTMP_MSG_DATA: u8 = 0x12;
/// AMF0 command message (`connect`, `releaseStream`, `FCPublish`, `createStream`, `publish`).
pub const RTMP_MSG_COMMAND: u8 = 0x14;

/// The chunk size the engine negotiates after the protocol default of 128.
const NEGOTIATED_CHUNK_SIZE: u32 = 4_096;

/// Encode an RTMP chunk basic header (1, 2, or 3 bytes per RTMP spec §5.3.1.1).
fn push_rtmp_basic_header(out: &mut Vec<u8>, fmt: u8, csid: u32) {
    if csid < 64 {
        out.push((fmt << 6) | csid as u8);
    } else if csid < 320 {
        // Two-byte form: csid field = 0, followed by (csid - 64) as u8.
        out.push(fmt << 6);
        out.push((csid - 64) as u8);
    } else {
        // Three-byte form: csid field = 1, followed by (csid - 64) as u16 little-endian.
        out.push((fmt << 6) | 1);
        out.extend_from_slice(&((csid - 64) as u16).to_le_bytes());
    }
}

/// The RTMP message header, fmt 0 (RTMP spec §5.3.1.1–§5.3.1.3):
/// basic header (1..3 bytes) + 11-byte message header (3-byte BE timestamp,
/// 3-byte BE length, 1-byte type, 4-byte LE stream id) + optional 4-byte BE
/// extended timestamp AFTER stream_id when `timestamp >= 0x00FF_FFFF`.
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
    let mut out = Vec::with_capacity(20);
    push_rtmp_basic_header(&mut out, fmt, csid);
    let extended = timestamp >= 0x00FF_FFFF;
    if extended {
        out.extend_from_slice(&[0xFF, 0xFF, 0xFF]);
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
    if extended {
        out.extend_from_slice(&timestamp.to_be_bytes());
    }
    Ok(out)
}

/// Chunk one RTMP message: the first chunk carries the fmt 0 header, every
/// later chunk carries a fmt 3 continuation basic header (plus repeated 4-byte
/// extended timestamp when `timestamp >= 0x00FF_FFFF` per RTMP spec §5.3.1.3),
/// and the payload is cut into `chunk_size` blocks.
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
    let mut out = rtmp_message_header(
        0,
        csid,
        timestamp,
        payload.len() as u32,
        msg_type,
        stream_id,
    )?;
    let extended = timestamp >= 0x00FF_FFFF;
    let mut first = true;
    for block in payload.chunks(chunk_size as usize) {
        if !first {
            push_rtmp_basic_header(&mut out, 3, csid);
            if extended {
                out.extend_from_slice(&timestamp.to_be_bytes());
            }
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

/// Underlying stream transport for RTMP (plain TCP) and RTMPS (OS-native TLS 1.2/1.3).
enum RtmpTransport {
    Plain(TcpStream),
    Tls(disc_os_ffi::tls_http::TlsStream),
}

impl Read for RtmpTransport {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            RtmpTransport::Plain(s) => s.read(buf),
            RtmpTransport::Tls(s) => s.read(buf),
        }
    }
}

impl Write for RtmpTransport {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            RtmpTransport::Plain(s) => s.write(buf),
            RtmpTransport::Tls(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            RtmpTransport::Plain(s) => s.flush(),
            RtmpTransport::Tls(s) => s.flush(),
        }
    }
}

impl RtmpTransport {
    fn shutdown(&mut self) {
        match self {
            RtmpTransport::Plain(s) => {
                let _ = s.shutdown(std::net::Shutdown::Write);
            }
            RtmpTransport::Tls(s) => s.shutdown(),
        }
    }
}

/// Read exactly n bytes from any RTMP transport.
fn read_n<S: Read>(stream: &mut S, n: usize) -> R<Vec<u8>> {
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
    has_extended_ts: bool,
}

/// Read one basic header: the chunk format and channel id (1, 2, or 3 bytes).
fn read_basic_header<S: Read>(stream: &mut S) -> R<(u8, u32)> {
    let basic = read_n(stream, 1)?[0];
    let fmt = basic >> 6;
    let csid = (basic & 0x3F) as u32;
    if csid == 0 {
        // One extra byte: channel 64..319.
        Ok((fmt, read_n(stream, 1)?[0] as u32 + 64))
    } else if csid == 1 {
        // Two extra bytes, little-endian: channel 64..65599.
        Ok((
            fmt,
            u16::from_le_bytes(read_n(stream, 2)?.try_into().unwrap()) as u32 + 64,
        ))
    } else {
        Ok((fmt, csid))
    }
}

/// Read one RTMP message back, handling every chunk format (0..3) and extended
/// timestamps per RTMP spec §5.3.1. Returns `(msg_type, csid, timestamp, payload)`.
fn read_message<S: Read>(
    stream: &mut S,
    chunk_size: u32,
    headers: &mut HashMap<u32, ChunkHeader>,
) -> R<(u8, u32, u32, Vec<u8>)> {
    let (fmt, csid) = read_basic_header(stream)?;
    let carried = headers.get(&csid).copied();
    let header = match fmt {
        // fmt 0: 11-byte header, extended timestamp follows AFTER stream_id.
        0 => {
            let raw = read_n(stream, 11)?;
            let mut timestamp = u32::from_be_bytes([0, raw[0], raw[1], raw[2]]);
            let has_extended_ts = timestamp == 0x00FF_FFFF;
            if has_extended_ts {
                timestamp = u32::from_be_bytes(read_n(stream, 4)?.try_into().unwrap());
            }
            ChunkHeader {
                msg_type: raw[6],
                timestamp,
                length: u32::from_be_bytes([0, raw[3], raw[4], raw[5]]),
                has_extended_ts,
            }
        }
        // fmt 1: 7-byte header (timestamp delta, length, type), extended ts after type.
        1 => {
            let raw = read_n(stream, 7)?;
            let mut delta = u32::from_be_bytes([0, raw[0], raw[1], raw[2]]);
            let has_extended_ts = delta == 0x00FF_FFFF;
            if has_extended_ts {
                delta = u32::from_be_bytes(read_n(stream, 4)?.try_into().unwrap());
            }
            let base = carried.map_or(0, |c| c.timestamp);
            ChunkHeader {
                msg_type: raw[6],
                timestamp: base.wrapping_add(delta),
                length: u32::from_be_bytes([0, raw[3], raw[4], raw[5]]),
                has_extended_ts,
            }
        }
        // fmt 2: 3-byte timestamp delta only; length & type carry forward.
        2 => {
            let raw = read_n(stream, 3)?;
            let mut delta = u32::from_be_bytes([0, raw[0], raw[1], raw[2]]);
            let has_extended_ts = delta == 0x00FF_FFFF;
            if has_extended_ts {
                delta = u32::from_be_bytes(read_n(stream, 4)?.try_into().unwrap());
            }
            let carried = carried.ok_or("The RTMP server sent a fmt 2 chunk before any header")?;
            ChunkHeader {
                timestamp: carried.timestamp.wrapping_add(delta),
                has_extended_ts,
                ..carried
            }
        }
        // fmt 3: no message header; every field carries forward.
        _ => {
            let mut carried =
                carried.ok_or("The RTMP server sent a fmt 3 chunk before any header")?;
            if carried.has_extended_ts {
                carried.timestamp = u32::from_be_bytes(read_n(stream, 4)?.try_into().unwrap());
            }
            carried
        }
    };
    headers.insert(csid, header);
    let mut payload = Vec::with_capacity(header.length as usize);
    while (payload.len() as u32) < header.length {
        if !payload.is_empty() {
            let _ = read_basic_header(stream)?;
            if header.has_extended_ts {
                let _ = read_n(stream, 4)?;
            }
        }
        let want = (header.length as usize - payload.len()).min(chunk_size as usize);
        payload.extend_from_slice(&read_n(stream, want)?);
    }
    Ok((header.msg_type, csid, header.timestamp, payload))
}

/// Optional stream metadata announced via `@setDataFrame` / `onMetaData`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtmpStreamMetadata {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub video_bitrate_kbps: u32,
    pub audio_bitrate_kbps: u32,
    pub video_codec: RtmpVideoCodec,
}

impl Default for RtmpStreamMetadata {
    fn default() -> Self {
        Self {
            width: 1_920,
            height: 1_080,
            fps: 30,
            video_bitrate_kbps: 6_000,
            audio_bitrate_kbps: 192,
            video_codec: RtmpVideoCodec::H264,
        }
    }
}

/// A connected RTMP or RTMPS session: handshake done, chunk size negotiated
/// (independent outgoing & incoming chunk sizes), ready for commands and media.
pub struct RtmpConnection {
    stream: RtmpTransport,
    out_chunk_size: u32,
    in_chunk_size: u32,
    stream_id: u32,
    headers: HashMap<u32, ChunkHeader>,
    wire_bytes_sent: u64,
    packets_sent: u64,
    /// Round-trip time measured only from real peer round-trips (handshake /
    /// command reply), never blended with local `write_all` call duration.
    rtt_ms: Option<f64>,
    /// Local `write_all`/flush duration diagnostic (not RTT or buffer depth).
    last_send_ms: Option<f64>,
}

impl RtmpConnection {
    /// Connect over plain RTMP TCP, complete C0/C1/C2 handshake, and negotiate
    /// outgoing chunk size (big-endian per RTMP spec §5.4.1).
    pub fn connect(host: &str, port: u16, timeout: Duration) -> R<Self> {
        Self::connect_with_tls(host, port, false, timeout)
    }

    /// Connect to an `Endpoint::Rtmp` (plain TCP) or `Endpoint::Rtmps`
    /// (OS-native verified TLS 1.2/1.3 via Windows Schannel or Linux libssl).
    pub fn connect_endpoint(endpoint: &Endpoint, timeout: Duration) -> R<Self> {
        let use_tls = matches!(endpoint, Endpoint::Rtmps { .. });
        Self::connect_with_tls(endpoint.host(), endpoint.port(), use_tls, timeout)
    }

    fn connect_with_tls(host: &str, port: u16, use_tls: bool, timeout: Duration) -> R<Self> {
        let low_latency = crate::engine_cli::runtime_settings()
            .ok()
            .and_then(|r| r.get_bool("stream.low_latency_network").ok())
            .unwrap_or(true);
        let mut transport = if use_tls {
            RtmpTransport::Tls(disc_os_ffi::tls_http::TlsStream::connect(
                host,
                port,
                timeout,
                low_latency,
            )?)
        } else {
            let clean_host = host.trim_start_matches('[').trim_end_matches(']');
            let address = (clean_host, port)
                .to_socket_addrs()
                .map_err(|e| format!("Could not resolve {host}:{port}: {e}"))?
                .next()
                .ok_or(format!("The endpoint {host}:{port} resolved to nothing"))?;
            let stream = TcpStream::connect_timeout(&address, timeout)
                .map_err(|e| format!("Could not reach {host}:{port}: {e}"))?;
            let _ = stream.set_nodelay(low_latency);
            stream
                .set_read_timeout(Some(timeout))
                .map_err(|e| format!("Could not set the RTMP read timeout: {e}"))?;
            stream
                .set_write_timeout(Some(timeout))
                .map_err(|e| format!("Could not set the RTMP write timeout: {e}"))?;
            RtmpTransport::Plain(stream)
        };

        let random = handshake_random();
        let hs_start = Instant::now();
        transport
            .write_all(&rtmp_c0c1(0, &random))
            .map_err(|e| format!("The RTMP handshake failed: {e}"))?;
        let s0s1s2 = read_n(&mut transport, 1 + 1_536 + 1_536)?;
        let handshake_rtt_ms = hs_start.elapsed().as_secs_f64() * 1_000.0;
        if s0s1s2[0] != 3 {
            return Err(format!("The server answered RTMP version {}", s0s1s2[0]));
        }
        let s1: [u8; 1536] = s0s1s2[1..1_537].try_into().unwrap();
        transport
            .write_all(&rtmp_c2(&s1))
            .map_err(|e| format!("The RTMP handshake failed: {e}"))?;
        let mut connection = Self {
            stream: transport,
            out_chunk_size: 128,
            in_chunk_size: 128,
            stream_id: 1,
            headers: HashMap::new(),
            wire_bytes_sent: 0,
            packets_sent: 0,
            rtt_ms: Some(handshake_rtt_ms),
            last_send_ms: None,
        };
        // RTMP spec §5.4.1: SetChunkSize payload is 4-byte BIG-ENDIAN unsigned integer (MSB=0).
        connection.send_message(
            RTMP_MSG_SET_CHUNK_SIZE,
            2,
            0,
            0,
            &NEGOTIATED_CHUNK_SIZE.to_be_bytes(),
        )?;
        connection.out_chunk_size = NEGOTIATED_CHUNK_SIZE;
        Ok(connection)
    }

    /// Send one RTMP message, chunked for the wire using `out_chunk_size`.
    pub fn send_message(
        &mut self,
        msg_type: u8,
        csid: u32,
        timestamp: u32,
        stream_id: u32,
        payload: &[u8],
    ) -> R<()> {
        let chunked = rtmp_chunk_message(
            csid,
            timestamp,
            msg_type,
            stream_id,
            self.out_chunk_size,
            payload,
        )?;
        let write_start = Instant::now();
        self.stream
            .write_all(&chunked)
            .map_err(|e| format!("The RTMP connection broke: {e}"))?;
        let _ = self.stream.flush();
        let write_ms = write_start.elapsed().as_secs_f64() * 1_000.0;
        self.last_send_ms = Some(write_ms);
        self.packets_sent = self.packets_sent.saturating_add(1);
        self.wire_bytes_sent = self.wire_bytes_sent.saturating_add(chunked.len() as u64);
        Ok(())
    }

    /// Cumulative RTMP chunk wire bytes written on this connection.
    pub fn wire_bytes_sent(&self) -> u64 {
        self.wire_bytes_sent
    }

    /// Peer round-trip time measured from RTMP handshake and command replies,
    /// in milliseconds. Never derived from local `write_all` duration.
    pub fn rtt_ms(&self) -> Option<f64> {
        self.rtt_ms.filter(|v| v.is_finite() && *v >= 0.0)
    }

    /// Local socket write/flush duration diagnostic in milliseconds (not RTT
    /// and not send-buffer occupancy).
    pub fn last_send_ms(&self) -> Option<f64> {
        self.last_send_ms
    }

    pub fn packets_sent(&self) -> u64 {
        self.packets_sent
    }

    /// Send one AMF0 command on stream 0 and wait for the server's `_result` /
    /// `onStatus` reply while honouring interleaved server control messages.
    pub fn command(&mut self, name: &str, args: &[Vec<u8>]) -> R<Vec<u8>> {
        self.command_on_stream(0, 3, name, args)
    }

    fn command_on_stream(
        &mut self,
        stream_id: u32,
        csid: u32,
        name: &str,
        args: &[Vec<u8>],
    ) -> R<Vec<u8>> {
        let mut payload = amf0_string(name);
        for arg in args {
            payload.extend_from_slice(arg);
        }
        let rtt_start = Instant::now();
        self.send_message(RTMP_MSG_COMMAND, csid, 0, stream_id, &payload)?;
        let reply = self.read_command_reply()?;
        let cmd_rtt_ms = rtt_start.elapsed().as_secs_f64() * 1_000.0;
        if cmd_rtt_ms.is_finite() && cmd_rtt_ms >= 0.0 {
            self.rtt_ms = Some(match self.rtt_ms {
                Some(prev) => 0.75 * prev + 0.25 * cmd_rtt_ms,
                None => cmd_rtt_ms,
            });
        }
        Ok(reply)
    }

    /// Read server messages until a command response (`_result`, `_error`, or
    /// `onStatus`) arrives, processing interleaved `SetChunkSize` (big-endian),
    /// `WindowAckSize`, `SetPeerBandwidth`, and `PingRequest -> PingResponse`.
    fn read_command_reply(&mut self) -> R<Vec<u8>> {
        for _ in 0..32 {
            let (msg_type, _csid, _timestamp, payload) =
                read_message(&mut self.stream, self.in_chunk_size, &mut self.headers)?;
            match msg_type {
                RTMP_MSG_SET_CHUNK_SIZE if payload.len() >= 4 => {
                    let size = u32::from_be_bytes(payload[..4].try_into().unwrap()) & 0x7FFF_FFFF;
                    self.in_chunk_size = size.clamp(1, 0x00FF_FFFF);
                }
                RTMP_MSG_WINDOW_ACK_SIZE => {
                    // Server announced its window acknowledgement size.
                }
                RTMP_MSG_SET_PEER_BANDWIDTH if payload.len() >= 4 => {
                    // Per RTMP spec §5.4.5, acknowledge peer bandwidth with WindowAckSize.
                    let _ = self.send_message(RTMP_MSG_WINDOW_ACK_SIZE, 2, 0, 0, &payload[..4]);
                }
                RTMP_MSG_USER_CONTROL if payload.len() >= 6 => {
                    let event_type = u16::from_be_bytes([payload[0], payload[1]]);
                    if event_type == 6 {
                        // PingRequest -> PingResponse (event 7) echoing 4-byte timestamp.
                        let mut pong = vec![0x00, 0x07];
                        pong.extend_from_slice(&payload[2..6]);
                        let _ = self.send_message(RTMP_MSG_USER_CONTROL, 2, 0, 0, &pong);
                    }
                }
                RTMP_MSG_ACK => {}
                RTMP_MSG_COMMAND => {
                    if let Some(err) = amf0_error_reason(&payload) {
                        return Err(err);
                    }
                    let cmd = amf0_command_name(&payload).unwrap_or_default();
                    if cmd == "_result" || cmd == "onStatus" {
                        return Ok(payload);
                    }
                    // Ignore advisory server callbacks like `onBWDone` / `_onbwcheck` and keep reading.
                }
                _ => {}
            }
        }
        Err("The RTMP server did not answer the command within 32 control messages".into())
    }

    /// Standard RTMP / FMLE `connect` -> `createStream` -> `publish`
    /// sequence with valid AMF0 Transaction IDs and leading `/` on `tcUrl`.
    pub fn publish(&mut self, endpoint: &Endpoint) -> R<()> {
        self.publish_with_codec(endpoint, RtmpVideoCodec::H264)
    }

    /// Standard RTMP + Enhanced RTMP v2 `connect` -> `createStream` -> `publish`
    /// sequence, announcing `fourCcList` (`["hvc1", "av01"]`) in the `connect` command
    /// object whenever streaming HEVC or AV1.
    pub fn publish_with_codec(&mut self, endpoint: &Endpoint, codec: RtmpVideoCodec) -> R<()> {
        self.publish_with_capabilities(endpoint, codec, false)
    }

    /// Standard RTMP + Enhanced RTMP v2 `connect` -> `createStream` -> `publish`
    /// sequence, announcing `fourCcList` in the `connect` command object whenever
    /// streaming HEVC, AV1, or Enhanced RTMP v2 multitrack AAC audio (`mp4a`).
    pub fn publish_with_capabilities(
        &mut self,
        endpoint: &Endpoint,
        codec: RtmpVideoCodec,
        multitrack_audio: bool,
    ) -> R<()> {
        let (app, stream) = endpoint
            .rtmp_parts()
            .ok_or("The SRT endpoint does not carry an RTMP application")?;
        let tc_url = format!(
            "{}://{}:{}/{}",
            endpoint.scheme(),
            endpoint.host(),
            endpoint.port(),
            app
        );
        let mut connect_fields: Vec<(&str, Vec<u8>)> = vec![
            ("app", amf0_string(app)),
            ("type", amf0_string("nonprivate")),
            ("flashVer", amf0_string("FMLE/3.0")),
            ("tcUrl", amf0_string(&tc_url)),
            ("fpad", amf0_bool(false)),
            ("capabilities", amf0_number(15.0)),
            ("audioCodecs", amf0_number(0x0400 as f64)), // SUPPORT_SND_AAC
            ("videoCodecs", amf0_number(0x0080 as f64)), // SUPPORT_VID_H264
            ("videoFunction", amf0_number(1.0)),
        ];
        if codec.enhanced_fourcc().is_some() || multitrack_audio {
            let mut fourccs = Vec::new();
            if codec.enhanced_fourcc().is_some() {
                fourccs.push(amf0_string("hvc1"));
                fourccs.push(amf0_string("av01"));
            }
            if multitrack_audio {
                fourccs.push(amf0_string("mp4a"));
            }
            connect_fields.push(("fourCcList", amf0_strict_array(&fourccs)));
        }
        self.command("connect", &[amf0_number(1.0), amf0_object(&connect_fields)])?;
        let reply = self.command("createStream", &[amf0_number(2.0), amf0_null()])?;
        if let Some(id) = parse_stream_id(&reply) {
            if id > 0 {
                self.stream_id = id;
            }
        }
        self.command_on_stream(
            self.stream_id,
            8,
            "publish",
            &[
                amf0_number(0.0),
                amf0_null(),
                amf0_string(stream),
                amf0_string("live"),
            ],
        )?;
        Ok(())
    }

    /// Announce stream geometry, frame rate, and codec metadata via AMF0
    /// `@setDataFrame` / `onMetaData` (RTMP message type `0x12`).
    pub fn send_metadata(&mut self, tracks: StreamTracks, meta: RtmpStreamMetadata) -> R<()> {
        let mut fields: Vec<(&str, Vec<u8>)> = Vec::new();
        if tracks.video {
            fields.push(("width", amf0_number(f64::from(meta.width))));
            fields.push(("height", amf0_number(f64::from(meta.height))));
            fields.push(("framerate", amf0_number(f64::from(meta.fps.max(1)))));
            fields.push((
                "videocodecid",
                amf0_number(meta.video_codec.amf_videocodecid()),
            ));
            fields.push((
                "videodatarate",
                amf0_number(f64::from(meta.video_bitrate_kbps)),
            ));
        }
        if tracks.audio {
            fields.push(("audiocodecid", amf0_number(10.0))); // AAC
            fields.push(("audiosamplerate", amf0_number(48_000.0)));
            fields.push(("audiosamplesize", amf0_number(16.0)));
            fields.push(("stereo", amf0_bool(true)));
            fields.push((
                "audiodatarate",
                amf0_number(f64::from(meta.audio_bitrate_kbps)),
            ));
        }
        let mut payload = amf0_string("@setDataFrame");
        payload.extend_from_slice(&amf0_string("onMetaData"));
        payload.extend_from_slice(&amf0_ecma_array(&fields));
        self.send_message(RTMP_MSG_DATA, 4, 0, self.stream_id, &payload)
    }

    pub fn stream_id(&self) -> u32 {
        self.stream_id
    }

    /// Close the sending side of the connection cleanly.
    pub fn shutdown(&mut self) {
        self.stream.shutdown();
    }
}

/// Audio wire encoding mode for [`RtmpStreamSink`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RtmpAudioMode {
    /// Production broadcast mode: real ISO/IEC 14496-3 AAC-LC (`0xAF 0x00` ASC + `0xAF 0x01` raw frames).
    AacLc,
    /// Raw 16-bit stereo PCM FLV audio tags (`0x3F` + samples), useful for local diagnostics.
    PcmLe,
}

/// The RTMP / RTMPS streaming output: standard FLV video/audio tags
/// chunked onto a live plain or OS-TLS connection with real H.264 AVCC framing,
/// pure-Rust ISO/IEC 14496-3 AAC-LC audio encoding, `@setDataFrame`/`onMetaData`,
/// and automatic background reconnect via `streaming_outputs::ReconnectController`.
pub struct RtmpStreamSink {
    endpoint: Endpoint,
    backup_endpoint: Option<Endpoint>,
    failover_policy: FailoverPolicy,
    failover: FailoverRecord,
    timeout: Duration,
    connection: Option<RtmpConnection>,
    tracks: StreamTracks,
    metadata: RtmpStreamMetadata,
    audio_mode: RtmpAudioMode,
    audio_tracks: u32,
    aac_encoder: crate::media_pipeline::aac::AacPcmStream,
    aac_config_sent: bool,
    aux_audio_tracks:
        std::collections::BTreeMap<u8, (crate::media_pipeline::aac::AacPcmStream, bool)>,
    video_config_cache: Option<Vec<u8>>,
    needs_keyframe: bool,
    recovery: crate::streaming_outputs::ReconnectController,
    started: Instant,
    reconnect_result: Option<std::sync::mpsc::Receiver<R<(FailoverEndpoint, RtmpConnection)>>>,
    dropped_packets: u64,
    wire_bytes_offset: u64,
}

fn rtmp_reconnect_policy() -> crate::streaming_outputs::ReconnectPolicy {
    if let Ok(reg) = crate::engine_cli::runtime_settings() {
        let auto = reg.get_bool("stream.auto_reconnect").unwrap_or(true);
        let delay_ms = (reg
            .get_int("stream.reconnect_delay_sec")
            .unwrap_or(2)
            .max(1) as u64)
            .saturating_mul(1_000);
        let max_retries = if !auto {
            Some(0u32)
        } else {
            let r = reg
                .get_int("stream.reconnect_max_retries")
                .unwrap_or(20)
                .max(0);
            (r > 0).then_some(r as u32)
        };
        if let Ok(p) = crate::streaming_outputs::ReconnectPolicy::new(
            max_retries,
            delay_ms,
            2.0,
            Some(30_000),
            0.0,
        ) {
            return p;
        }
    }
    crate::streaming_outputs::ReconnectPolicy::new(Some(20), 2_000, 2.0, Some(30_000), 0.0)
        .expect("default RTMP reconnect policy")
}

impl RtmpStreamSink {
    pub fn connect(endpoint: &Endpoint, tracks: StreamTracks, timeout: Duration) -> R<Self> {
        Self::connect_with_metadata(
            endpoint,
            tracks,
            RtmpStreamMetadata::default(),
            RtmpAudioMode::AacLc,
            timeout,
        )
    }

    pub fn connect_with_metadata(
        endpoint: &Endpoint,
        tracks: StreamTracks,
        metadata: RtmpStreamMetadata,
        audio_mode: RtmpAudioMode,
        timeout: Duration,
    ) -> R<Self> {
        Self::connect_with_metadata_and_audio_tracks(
            endpoint,
            tracks,
            metadata,
            audio_mode,
            if tracks.audio { 1 } else { 0 },
            timeout,
        )
    }

    pub fn connect_with_metadata_and_audio_tracks(
        endpoint: &Endpoint,
        tracks: StreamTracks,
        metadata: RtmpStreamMetadata,
        audio_mode: RtmpAudioMode,
        audio_tracks: u32,
        timeout: Duration,
    ) -> R<Self> {
        Self::connect_with_failover(
            endpoint,
            None,
            FailoverPolicy::default(),
            FailoverRecord::default(),
            tracks,
            metadata,
            audio_mode,
            audio_tracks,
            timeout,
        )
    }

    /// Connect an RTMP/RTMPS streaming sink with optional backup endpoint and
    /// automatic failover both at connection setup and mid-stream when an
    /// established connection breaks.
    #[allow(clippy::too_many_arguments)]
    pub fn connect_with_failover(
        primary: &Endpoint,
        backup: Option<&Endpoint>,
        failover_policy: FailoverPolicy,
        mut failover: FailoverRecord,
        tracks: StreamTracks,
        metadata: RtmpStreamMetadata,
        audio_mode: RtmpAudioMode,
        audio_tracks: u32,
        timeout: Duration,
    ) -> R<Self> {
        if audio_tracks > u32::from(u8::MAX) + 1 {
            return Err("RTMP audio track IDs must fit in one byte".into());
        }
        let open_conn = |ep: &Endpoint| -> R<RtmpConnection> {
            let mut conn = RtmpConnection::connect_endpoint(ep, timeout)?;
            conn.publish_with_capabilities(
                ep,
                metadata.video_codec,
                tracks.audio && audio_tracks > 1,
            )?;
            conn.send_metadata(tracks, metadata)?;
            Ok(conn)
        };
        let has_backup = backup.is_some();
        let now = now_unix_ms();
        let order = failover_probe_order(has_backup, &failover, &failover_policy, now);
        let connection = match order {
            ProbeOrder::PrimaryFirst => match open_conn(primary) {
                Ok(conn) => {
                    let _ = decide_failover(
                        has_backup,
                        &mut failover,
                        &failover_policy,
                        Some(true),
                        None,
                        now,
                        None,
                    );
                    conn
                }
                Err(primary_err) => {
                    let decision = decide_failover(
                        has_backup,
                        &mut failover,
                        &failover_policy,
                        Some(false),
                        None,
                        now,
                        None,
                    );
                    if let (Some(backup_ep), FailoverEndpoint::Backup) = (backup, decision.endpoint)
                    {
                        open_conn(backup_ep).map_err(|backup_err| {
                            format!("{primary_err}; backup endpoint also refused: {backup_err}")
                        })?
                    } else {
                        return Err(primary_err);
                    }
                }
            },
            ProbeOrder::BackupFirst => {
                if let Some(backup_ep) = backup {
                    match open_conn(backup_ep) {
                        Ok(conn) => conn,
                        Err(backup_err) => {
                            let conn = open_conn(primary).map_err(|primary_err| {
                                format!(
                                    "{backup_err}; primary endpoint also refused: {primary_err}"
                                )
                            })?;
                            failover.active = FailoverEndpoint::Primary;
                            failover.primary_failures = 0;
                            failover.failbacks = failover.failbacks.saturating_add(1);
                            failover.last_reason =
                                "the backup endpoint refused the connection; the primary endpoint carried the stream"
                                    .to_string();
                            failover.switched_at_ms = now;
                            conn
                        }
                    }
                } else {
                    open_conn(primary)?
                }
            }
        };
        let aac_bitrate = metadata.audio_bitrate_kbps.max(64);
        let aac = crate::media_pipeline::aac::AacPcmStream::new(
            crate::media_pipeline::aac::AacEncoder::new(48_000, 2, aac_bitrate),
        );
        let mut aux_audio_tracks = std::collections::BTreeMap::new();
        if tracks.audio && audio_tracks > 1 {
            for track_idx in 1..audio_tracks {
                let aux_aac = crate::media_pipeline::aac::AacPcmStream::new(
                    crate::media_pipeline::aac::AacEncoder::new(48_000, 2, aac_bitrate),
                );
                aux_audio_tracks.insert(track_idx as u8, (aux_aac, false));
            }
        }
        Ok(Self {
            endpoint: primary.clone(),
            backup_endpoint: backup.cloned(),
            failover_policy,
            failover,
            timeout,
            connection: Some(connection),
            tracks,
            metadata,
            audio_mode,
            audio_tracks,
            aac_encoder: aac,
            aac_config_sent: false,
            aux_audio_tracks,
            video_config_cache: None,
            needs_keyframe: false,
            recovery: crate::streaming_outputs::ReconnectController::new(
                rtmp_reconnect_policy(),
                0,
            ),
            started: Instant::now(),
            reconnect_result: None,
            dropped_packets: 0,
            wire_bytes_offset: 0,
        })
    }

    /// Attach a backup endpoint and failover policy to an established RTMP sink.
    pub fn with_failover(
        mut self,
        backup: Endpoint,
        policy: FailoverPolicy,
        record: FailoverRecord,
    ) -> Self {
        self.backup_endpoint = Some(backup);
        self.failover_policy = policy;
        self.failover = record;
        self
    }

    /// The endpoint currently carrying this RTMP stream (`Primary` or `Backup`).
    pub fn active_endpoint(&self) -> FailoverEndpoint {
        self.failover.active
    }

    /// Snapshot of this RTMP sink's failover state.
    pub fn failover_record(&self) -> &FailoverRecord {
        &self.failover
    }

    /// Whether this RTMP sink currently holds an established live connection.
    pub fn is_connected(&self) -> bool {
        self.connection.is_some()
    }

    pub fn stream_id(&self) -> u32 {
        self.connection
            .as_ref()
            .map_or(0, RtmpConnection::stream_id)
    }

    pub fn dropped_packets(&self) -> u64 {
        self.dropped_packets
    }

    /// Cumulative RTMP wire bytes written by this sink across the session.
    pub fn wire_bytes_sent(&self) -> u64 {
        self.wire_bytes_offset.saturating_add(
            self.connection
                .as_ref()
                .map_or(0, RtmpConnection::wire_bytes_sent),
        )
    }

    /// Live measured RTMP/RTMPS wire telemetry for the stream health monitor.
    ///
    /// Preserves metrics that RTMP/TCP does not expose (`jitter_ms`,
    /// `packet_loss_percent`, `send_buffer_percent`) as `None` instead of
    /// substituting local write-time proxies, and marks local transmit rate and
    /// drop/delivery counters as `LocalEstimate` while marking handshake/command
    /// round-trip time as `ReceiverMeasured`.
    pub fn telemetry_counters(
        &self,
        local_tx_bitrate_kbps: Option<f64>,
    ) -> disc_library::stream_health::ProtocolCounters {
        use disc_library::stream_health::{MetricOrigin, MetricSources, ProtocolCounters};
        let bitrate_kbps = local_tx_bitrate_kbps.filter(|v| v.is_finite() && *v >= 0.0);
        if let Some(conn) = &self.connection {
            let rtt_ms = conn.rtt_ms();
            ProtocolCounters {
                rtt_ms,
                jitter_ms: None,
                packet_loss_percent: None,
                bitrate_kbps,
                dropped_frames: Some(self.dropped_packets),
                send_buffer_percent: None,
                measurement_sources: MetricSources {
                    rtt_ms: rtt_ms.map(|_| MetricOrigin::ReceiverMeasured),
                    jitter_ms: None,
                    packet_loss_percent: None,
                    bitrate_kbps: bitrate_kbps.map(|_| MetricOrigin::LocalEstimate),
                    dropped_frames: Some(MetricOrigin::LocalEstimate),
                    send_buffer_percent: None,
                    delivery: Some(MetricOrigin::LocalEstimate),
                },
            }
        } else {
            ProtocolCounters {
                rtt_ms: None,
                jitter_ms: None,
                packet_loss_percent: None,
                bitrate_kbps: None,
                dropped_frames: Some(self.dropped_packets),
                send_buffer_percent: None,
                measurement_sources: MetricSources {
                    rtt_ms: None,
                    jitter_ms: None,
                    packet_loss_percent: None,
                    bitrate_kbps: None,
                    dropped_frames: Some(MetricOrigin::LocalEstimate),
                    send_buffer_percent: None,
                    delivery: Some(MetricOrigin::LocalEstimate),
                },
            }
        }
    }

    fn open_rtmp_endpoint(&self, endpoint: &Endpoint) -> R<RtmpConnection> {
        let mut conn = RtmpConnection::connect_endpoint(endpoint, self.timeout)?;
        conn.publish_with_capabilities(
            endpoint,
            self.metadata.video_codec,
            self.tracks.audio && self.audio_tracks > 1,
        )?;
        conn.send_metadata(self.tracks, self.metadata)?;
        Ok(conn)
    }

    fn handle_send_error(&mut self, reason: String) -> String {
        if let Some(mut conn) = self.connection.take() {
            self.wire_bytes_offset = self
                .wire_bytes_offset
                .saturating_add(conn.wire_bytes_sent());
            conn.shutdown();
        }
        self.aac_config_sent = false;
        for (_, sent) in self.aux_audio_tracks.values_mut() {
            *sent = false;
        }
        let has_backup = self.backup_endpoint.is_some();
        let now_unix = now_unix_ms();
        if has_backup {
            let previous = self.failover.active;
            if previous == FailoverEndpoint::Primary {
                let decision = decide_failover(
                    true,
                    &mut self.failover,
                    &self.failover_policy,
                    Some(false),
                    None,
                    now_unix,
                    None,
                );
                if decision.endpoint == FailoverEndpoint::Backup {
                    if let Some(backup_ep) = self.backup_endpoint.clone() {
                        if let Ok(conn) = self.open_rtmp_endpoint(&backup_ep) {
                            self.connection = Some(conn);
                            self.recovery.reset("rtmp");
                            self.needs_keyframe = self.tracks.video;
                            return format!(
                                "RTMP_RETRYABLE: primary lost ({reason}); failed over to backup endpoint"
                            );
                        }
                    }
                }
            } else {
                let _ = decide_failover(
                    true,
                    &mut self.failover,
                    &self.failover_policy,
                    None,
                    Some(false),
                    now_unix,
                    None,
                );
                let primary_ep = self.endpoint.clone();
                if let Ok(conn) = self.open_rtmp_endpoint(&primary_ep) {
                    self.failover.active = FailoverEndpoint::Primary;
                    self.failover.primary_failures = 0;
                    self.failover.failbacks = self.failover.failbacks.saturating_add(1);
                    self.failover.last_reason =
                        "the backup endpoint lost its connection; failed back to primary"
                            .to_string();
                    self.failover.switched_at_ms = now_unix;
                    self.connection = Some(conn);
                    self.recovery.reset("rtmp");
                    self.needs_keyframe = self.tracks.video;
                    return format!(
                        "RTMP_RETRYABLE: backup lost ({reason}); failed back to primary endpoint"
                    );
                }
            }
        }
        let now_ms = self.started.elapsed().as_millis().min(u64::MAX as u128) as u64;
        let _ = self.recovery.begin("rtmp", now_ms);
        self.dropped_packets += 1;
        format!("RTMP_RETRYABLE: link lost: {reason}")
    }

    fn poll_reconnect(&mut self) -> R<()> {
        use crate::streaming_outputs::ReconnectPoll;
        use std::sync::mpsc::TryRecvError;
        if let Some(rx) = &self.reconnect_result {
            match rx.try_recv() {
                Ok(Ok((connected_ep, conn))) => {
                    self.reconnect_result = None;
                    let now_unix = now_unix_ms();
                    let has_backup = self.backup_endpoint.is_some();
                    if connected_ep == FailoverEndpoint::Primary {
                        let _ = decide_failover(
                            has_backup,
                            &mut self.failover,
                            &self.failover_policy,
                            Some(true),
                            None,
                            now_unix,
                            None,
                        );
                        self.failover.active = FailoverEndpoint::Primary;
                        self.failover.primary_failures = 0;
                    } else {
                        self.failover.active = FailoverEndpoint::Backup;
                    }
                    self.connection = Some(conn);
                    self.recovery.reset("rtmp");
                    self.aac_config_sent = false;
                    for (_, sent) in self.aux_audio_tracks.values_mut() {
                        *sent = false;
                    }
                    self.needs_keyframe = self.tracks.video;
                    return Ok(());
                }
                Ok(Err(reason)) => {
                    self.reconnect_result = None;
                    let now_unix = now_unix_ms();
                    let has_backup = self.backup_endpoint.is_some();
                    if has_backup && self.failover.active == FailoverEndpoint::Primary {
                        let _ = decide_failover(
                            true,
                            &mut self.failover,
                            &self.failover_policy,
                            Some(false),
                            None,
                            now_unix,
                            None,
                        );
                    }
                    return Err(format!("RTMP_RETRYABLE: reconnect failed: {reason}"));
                }
                Err(TryRecvError::Disconnected) => {
                    self.reconnect_result = None;
                    return Err("RTMP_RETRYABLE: reconnect worker ended".into());
                }
                Err(TryRecvError::Empty) => return Ok(()),
            }
        }
        let now_ms = self.started.elapsed().as_millis().min(u64::MAX as u128) as u64;
        match self.recovery.poll("rtmp", now_ms)? {
            ReconnectPoll::Waiting => {}
            ReconnectPoll::GivenUp { .. } => {
                return Err("RTMP reconnect attempts exhausted".into());
            }
            ReconnectPoll::Due(_) => {
                let now_unix = now_unix_ms();
                let has_backup = self.backup_endpoint.is_some();
                let order = failover_probe_order(
                    has_backup,
                    &self.failover,
                    &self.failover_policy,
                    now_unix,
                );
                let (target_kind, endpoint) = match (order, &self.backup_endpoint) {
                    (ProbeOrder::BackupFirst, Some(backup)) => {
                        (FailoverEndpoint::Backup, backup.clone())
                    }
                    _ => (FailoverEndpoint::Primary, self.endpoint.clone()),
                };
                let tracks = self.tracks;
                let meta = self.metadata;
                let multitrack_audio = tracks.audio && self.audio_tracks > 1;
                let timeout = self.timeout;
                let (tx, rx) = std::sync::mpsc::sync_channel(1);
                std::thread::Builder::new()
                    .name("rtmp-reconnect".into())
                    .spawn(move || {
                        let res = (|| -> R<(FailoverEndpoint, RtmpConnection)> {
                            let mut conn = RtmpConnection::connect_endpoint(&endpoint, timeout)?;
                            conn.publish_with_capabilities(
                                &endpoint,
                                meta.video_codec,
                                multitrack_audio,
                            )?;
                            conn.send_metadata(tracks, meta)?;
                            Ok((target_kind, conn))
                        })();
                        let _ = tx.send(res);
                    })
                    .map_err(|e| format!("RTMP_RETRYABLE: start reconnect: {e}"))?;
                self.reconnect_result = Some(rx);
            }
        }
        Ok(())
    }

    fn write_rtmp(&mut self, msg_type: u8, csid: u32, timestamp: u32, payload: &[u8]) -> R<()> {
        let Some(conn) = self.connection.as_mut() else {
            return Err("RTMP_RETRYABLE: disconnected".into());
        };
        let sid = conn.stream_id();
        if let Err(reason) = conn.send_message(msg_type, csid, timestamp, sid, payload) {
            return Err(self.handle_send_error(reason));
        }
        Ok(())
    }

    /// Encode and send one media packet over RTMP/RTMPS with spec-compliant FLV
    /// tag payloads (NEVER injecting a container FLV file header on the wire).
    pub fn send_packet(&mut self, packet: &Packet) -> R<()> {
        if !self.tracks.carries(packet.kind) {
            return Ok(());
        }
        if packet.kind == PacketKind::Config {
            self.video_config_cache = Some(packet.bytes.clone());
        }
        if self.connection.is_none() {
            if let Err(reason) = self.poll_reconnect() {
                self.dropped_packets += 1;
                return Err(reason);
            }
            if self.connection.is_none() {
                self.dropped_packets += 1;
                return Err("RTMP_RETRYABLE: reconnect pending".into());
            }
        }
        if self.needs_keyframe && packet.kind != PacketKind::Audio {
            if packet.kind != PacketKind::KeyFrame {
                self.dropped_packets += 1;
                return Err("RTMP_RETRYABLE: waiting for key frame".into());
            }
            if let Some(cfg) = self.video_config_cache.clone() {
                let seq = flv_video_sequence_header(self.metadata.video_codec, &cfg);
                self.write_rtmp(RTMP_MSG_VIDEO, 5, packet.pts_ms as u32, &seq)?;
            }
            self.needs_keyframe = false;
        }
        let timestamp = u32::try_from(packet.pts_ms).unwrap_or(u32::MAX);
        match packet.kind {
            PacketKind::Config => {
                let payload = flv_video_sequence_header(self.metadata.video_codec, &packet.bytes);
                self.write_rtmp(RTMP_MSG_VIDEO, 5, timestamp, &payload)
            }
            PacketKind::KeyFrame => {
                let payload =
                    flv_video_coded_frame(self.metadata.video_codec, true, 0, &packet.bytes);
                self.write_rtmp(RTMP_MSG_VIDEO, 5, timestamp, &payload)
            }
            PacketKind::DeltaFrame => {
                let payload =
                    flv_video_coded_frame(self.metadata.video_codec, false, 0, &packet.bytes);
                self.write_rtmp(RTMP_MSG_VIDEO, 5, timestamp, &payload)
            }
            PacketKind::Audio => match self.audio_mode {
                RtmpAudioMode::PcmLe => {
                    let payload = flv_audio_payload(&packet.bytes, 2);
                    self.write_rtmp(RTMP_MSG_AUDIO, 4, timestamp, &payload)
                }
                RtmpAudioMode::AacLc => {
                    if !self.aac_config_sent {
                        let asc = self.aac_encoder.audio_specific_config();
                        let seq = flv_aac_sequence_header(&asc);
                        self.write_rtmp(RTMP_MSG_AUDIO, 4, timestamp, &seq)?;
                        self.aac_config_sent = true;
                    }
                    let samples: Vec<i16> = packet
                        .bytes
                        .chunks_exact(2)
                        .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
                        .collect();
                    let aac_frames = self.aac_encoder.push(&samples);
                    for frame in aac_frames {
                        let aac_ts = u32::try_from(frame.pts_us / 1_000).unwrap_or(timestamp);
                        let payload = flv_aac_frame_payload(&frame.data);
                        self.write_rtmp(RTMP_MSG_AUDIO, 4, aac_ts, &payload)?;
                    }
                    Ok(())
                }
            },
        }
    }

    /// Encode and send one auxiliary audio track (`track_id >= 1`) as Enhanced
    /// RTMP v2 Multitrack AAC-LC (`ExAudioTagHeader` + `mp4a` + `track_id`).
    pub fn send_aux_audio_pcm(&mut self, track_id: u8, pts_ms: u64, pcm_le: &[u8]) -> R<()> {
        if !self.tracks.audio || track_id == 0 {
            return Ok(());
        }
        if self.connection.is_none() {
            return Ok(());
        }
        let timestamp = u32::try_from(pts_ms).unwrap_or(u32::MAX);
        let aac_bitrate = self.metadata.audio_bitrate_kbps.max(64);
        let (asc_opt, frames) = {
            let entry = self.aux_audio_tracks.entry(track_id).or_insert_with(|| {
                (
                    crate::media_pipeline::aac::AacPcmStream::new(
                        crate::media_pipeline::aac::AacEncoder::new(48_000, 2, aac_bitrate),
                    ),
                    false,
                )
            });
            let asc = if !entry.1 {
                entry.1 = true;
                Some(entry.0.audio_specific_config())
            } else {
                None
            };
            let samples: Vec<i16> = pcm_le
                .chunks_exact(2)
                .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
                .collect();
            (asc, entry.0.push(&samples))
        };
        if let Some(asc) = asc_opt {
            let seq = flv_enhanced_audio_multitrack_sequence_header(track_id, &asc);
            self.write_rtmp(RTMP_MSG_AUDIO, 4, timestamp, &seq)?;
        }
        for frame in frames {
            let aac_ts = u32::try_from(frame.pts_us / 1_000).unwrap_or(timestamp);
            let payload = flv_enhanced_audio_multitrack_frame(track_id, &frame.data);
            self.write_rtmp(RTMP_MSG_AUDIO, 4, aac_ts, &payload)?;
        }
        Ok(())
    }
}

impl PacketSink for RtmpStreamSink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        let first = self.send_packet(packet);
        // If mid-stream failover switched cleanly to a new live connection on
        // this call and the current packet is a KeyFrame or Config (or Audio),
        // immediately transmit it on the backup connection without losing it!
        if first.is_err()
            && self.connection.is_some()
            && matches!(
                packet.kind,
                PacketKind::KeyFrame | PacketKind::Config | PacketKind::Audio
            )
        {
            return self.send_packet(packet);
        }
        first
    }

    fn wants_keyframe(&self) -> bool {
        self.needs_keyframe
    }

    fn finish(&mut self) -> R<()> {
        if self.tracks.audio && self.audio_mode == RtmpAudioMode::AacLc && self.connection.is_some()
        {
            let tail = self.aac_encoder.finish();
            for frame in tail {
                if !self.aac_config_sent {
                    let asc = self.aac_encoder.audio_specific_config();
                    let seq = flv_aac_sequence_header(&asc);
                    let _ = self.write_rtmp(RTMP_MSG_AUDIO, 4, 0, &seq);
                    self.aac_config_sent = true;
                }
                let aac_ts = u32::try_from(frame.pts_us / 1_000).unwrap_or(0);
                let payload = flv_aac_frame_payload(&frame.data);
                let _ = self.write_rtmp(RTMP_MSG_AUDIO, 4, aac_ts, &payload);
            }
            let aux_ids: Vec<u8> = self.aux_audio_tracks.keys().copied().collect();
            for track_id in aux_ids {
                let (asc_opt, tail) =
                    if let Some((enc, sent)) = self.aux_audio_tracks.get_mut(&track_id) {
                        let tail = enc.finish();
                        let asc = if !tail.is_empty() && !*sent {
                            *sent = true;
                            Some(enc.audio_specific_config())
                        } else {
                            None
                        };
                        (asc, tail)
                    } else {
                        (None, Vec::new())
                    };
                if let Some(asc) = asc_opt {
                    let seq = flv_enhanced_audio_multitrack_sequence_header(track_id, &asc);
                    let _ = self.write_rtmp(RTMP_MSG_AUDIO, 4, 0, &seq);
                }
                for frame in tail {
                    let aac_ts = u32::try_from(frame.pts_us / 1_000).unwrap_or(0);
                    let payload = flv_enhanced_audio_multitrack_frame(track_id, &frame.data);
                    let _ = self.write_rtmp(RTMP_MSG_AUDIO, 4, aac_ts, &payload);
                }
            }
        }
        if let Some(conn) = self.connection.as_mut() {
            conn.shutdown();
        }
        Ok(())
    }

    fn telemetry_counters(&self) -> Option<disc_library::stream_health::ProtocolCounters> {
        Some(RtmpStreamSink::telemetry_counters(self, None))
    }
}

// -- SRT --------------------------------------------------------------------

/// The SRT data-packet payload unit: the size one datagram carries.
pub const SRT_MTU: usize = 1_316;

fn configured_srt_transport() -> R<(crate::transport_srt::TransportConfig, Duration)> {
    let settings = crate::engine_cli::runtime_settings()?;
    let number = |name: &str| -> R<u64> {
        if let Some((variable, raw)) = crate::overrides::studio_environment(name)? {
            return raw
                .parse::<u64>()
                .map_err(|_| format!("{variable} must be a positive integer"));
        }
        let value = settings.get_int(name).map_err(|e| e.to_string())?;
        u64::try_from(value).map_err(|_| format!("{name} must be nonnegative"))
    };
    let mut latency =
        u32::try_from(number("srt.latency_ms")?).map_err(|_| "invalid SRT latency")?;
    if let Ok((val, origin)) = settings.get_with_origin("stream.low_latency_network") {
        if matches!(
            origin,
            disc_library::settings_registry::Origin::UserOverride
                | disc_library::settings_registry::Origin::Profile
                | disc_library::settings_registry::Origin::CliOrServeSession
        ) && settings
            .get_with_origin("srt.latency_ms")
            .is_ok_and(|(_, o)| o == disc_library::settings_registry::Origin::BuiltInDefault)
        {
            if val.as_bool() == Some(false) {
                latency = latency.saturating_mul(2).max(240);
            }
        }
    }
    let mtu = usize::try_from(number("srt.mtu")?).map_err(|_| "invalid SRT MTU")?;
    let window =
        usize::try_from(number("srt.window_packets")?).map_err(|_| "invalid SRT window")?;
    let timeout_ms = number("srt.timeout_ms")?;
    let timeout = Duration::from_millis(timeout_ms);
    let config = crate::transport_srt::TransportConfig::new(
        latency,
        timeout_ms,
        mtu,
        0,
        crate::transport_srt::FecMatrix::new(2, 2)?,
        window,
    )?;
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
    let socket =
        UdpSocket::bind("0.0.0.0:0").map_err(|e| format!("Could not bind the SRT socket: {e}"))?;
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
    studio_pcm: bool,
    connection: SrtConnection,
    passphrase: String,
    backup_connection: Option<(SrtConnection, String)>,
    failover_policy: FailoverPolicy,
    failover: FailoverRecord,
    tracks: StreamTracks,
    recovery: crate::streaming_outputs::ReconnectController,
    started: Instant,
    config_packet: Option<Packet>,
    needs_keyframe: bool,
    dropped_packets: u64,
    wire_bytes_sent: u64,
    reconnect_result:
        Option<std::sync::mpsc::Receiver<R<(FailoverEndpoint, crate::stream::LiveLink)>>>,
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
        let Endpoint::Srt { mode, .. } = endpoint else {
            return Err("SRT endpoint required".into());
        };
        let settings = crate::engine_cli::runtime_settings()?;
        let text = |key: &str| -> R<String> {
            if let Some((_, value)) = crate::overrides::studio_environment(key)? {
                return Ok(value);
            }
            settings.get_text(key).map_err(|e| e.to_string())
        };
        let role_text = mode
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or(text("srt.role")?);
        let role = match role_text.as_str() {
            "" | "caller" => crate::transport_srt::PeerRole::Caller,
            "listener" => crate::transport_srt::PeerRole::Listener,
            "rendezvous" => crate::transport_srt::PeerRole::Rendezvous,
            _ => return Err("SRT role must be caller, listener or rendezvous".into()),
        };
        let endpoint_addr = (endpoint.host(), endpoint.port())
            .to_socket_addrs()
            .map_err(|e| format!("resolve SRT endpoint: {e}"))?
            .next()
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
                crate::transport_srt::PeerRole::Rendezvous => {
                    return Err("SRT rendezvous requires srt.bind".into())
                }
            }
        } else {
            bind_text
                .parse()
                .map_err(|e| format!("invalid srt.bind: {e}"))?
        };
        let peer_text = text("srt.peer")?;
        let peer = if !peer_text.trim().is_empty() {
            Some(
                peer_text
                    .parse()
                    .map_err(|e| format!("invalid srt.peer: {e}"))?,
            )
        } else if role == crate::transport_srt::PeerRole::Listener {
            None
        } else {
            Some(endpoint_addr)
        };
        let (config, configured_timeout) = configured_srt_transport()?;
        Ok(Self {
            role,
            bind,
            peer,
            config,
            timeout: requested_timeout.max(configured_timeout),
        })
    }

    fn open(&self, passphrase: &str) -> R<crate::stream::LiveLink> {
        if passphrase.is_empty() {
            let mut random = [0u8; 8];
            getrandom::fill(&mut random).map_err(|e| format!("SRT socket identity: {e}"))?;
            let socket_id = u32::from_be_bytes([random[0], random[1], random[2], random[3]]);
            let cookie = u32::from_be_bytes([random[4], random[5], random[6], random[7]]);
            let mut options =
                crate::transport_srt::SocketOptions::new(self.role, self.bind, socket_id, cookie);
            if let Some(peer) = self.peer {
                options = options.with_peer(peer);
            }
            let mut socket =
                crate::transport_srt::SocketLink::connect(options, self.config.clone())?;
            socket.handshake(self.timeout)?;
            Ok(crate::stream::LiveLink::from_established_socket(socket))
        } else {
            crate::stream::LiveLink::open(
                self.role,
                self.bind,
                self.peer,
                passphrase,
                self.config.clone(),
                self.timeout,
            )
        }
    }
}

impl SrtStreamSink {
    /// Studio ingest expects 48 kHz stereo PCM. Other callers supply
    /// encoded access units which must stay intact regardless of size.
    pub(crate) fn with_studio_pcm(mut self) -> Self {
        self.studio_pcm = true;
        self
    }

    pub fn connect(endpoint: &Endpoint, tracks: StreamTracks, timeout: Duration) -> R<Self> {
        let passphrase = crate::engine_cli::stream_passphrase()?
            .filter(|s| !s.is_empty())
            .ok_or("SRT passphrase is not configured")?;
        Self::connect_with_passphrase(endpoint, tracks, &passphrase, timeout)
    }

    pub fn connect_with_passphrase(
        endpoint: &Endpoint,
        tracks: StreamTracks,
        passphrase: &str,
        timeout: Duration,
    ) -> R<Self> {
        Self::connect_with_failover(
            endpoint,
            passphrase,
            None,
            FailoverPolicy::default(),
            FailoverRecord::default(),
            tracks,
            timeout,
        )
    }

    /// Connect an SRT streaming sink with optional backup SRT endpoint and
    /// automatic failover both at connection setup and mid-stream when an
    /// established link breaks or the peer becomes idle.
    #[allow(clippy::too_many_arguments)]
    pub fn connect_with_failover(
        primary: &Endpoint,
        primary_passphrase: &str,
        backup: Option<(&Endpoint, &str)>,
        failover_policy: FailoverPolicy,
        mut failover: FailoverRecord,
        tracks: StreamTracks,
        timeout: Duration,
    ) -> R<Self> {
        let connection = SrtConnection::from_endpoint(primary, timeout)?;
        let backup_connection = match backup {
            Some((ep, pass)) => Some((SrtConnection::from_endpoint(ep, timeout)?, pass.to_owned())),
            None => None,
        };
        let has_backup = backup_connection.is_some();
        let now = now_unix_ms();
        let order = failover_probe_order(has_backup, &failover, &failover_policy, now);
        let link = match order {
            ProbeOrder::PrimaryFirst => match connection.open(primary_passphrase) {
                Ok(link) => {
                    let _ = decide_failover(
                        has_backup,
                        &mut failover,
                        &failover_policy,
                        Some(true),
                        None,
                        now,
                        None,
                    );
                    link
                }
                Err(primary_err) => {
                    let decision = decide_failover(
                        has_backup,
                        &mut failover,
                        &failover_policy,
                        Some(false),
                        None,
                        now,
                        None,
                    );
                    if let (Some((backup_conn, backup_pass)), FailoverEndpoint::Backup) =
                        (&backup_connection, decision.endpoint)
                    {
                        backup_conn.open(backup_pass).map_err(|backup_err| {
                            format!("{primary_err}; backup SRT endpoint also refused: {backup_err}")
                        })?
                    } else {
                        return Err(primary_err);
                    }
                }
            },
            ProbeOrder::BackupFirst => {
                if let Some((backup_conn, backup_pass)) = &backup_connection {
                    match backup_conn.open(backup_pass) {
                        Ok(link) => link,
                        Err(backup_err) => {
                            let link = connection.open(primary_passphrase).map_err(|primary_err| {
                                format!("{backup_err}; primary SRT endpoint also refused: {primary_err}")
                            })?;
                            failover.active = FailoverEndpoint::Primary;
                            failover.primary_failures = 0;
                            failover.failbacks = failover.failbacks.saturating_add(1);
                            failover.last_reason =
                                "the backup SRT endpoint refused the connection; the primary endpoint carried the stream"
                                    .to_string();
                            failover.switched_at_ms = now;
                            link
                        }
                    }
                } else {
                    connection.open(primary_passphrase)?
                }
            }
        };
        let policy = if let Ok(reg) = crate::engine_cli::runtime_settings() {
            use disc_library::settings_registry::Origin;
            let explicit = |k: &str| {
                reg.get_with_origin(k).is_ok_and(|(_, o)| {
                    matches!(
                        o,
                        Origin::UserOverride | Origin::Profile | Origin::CliOrServeSession
                    )
                })
            };
            if explicit("stream.auto_reconnect")
                || explicit("stream.reconnect_delay_sec")
                || explicit("stream.reconnect_max_retries")
            {
                let auto = reg.get_bool("stream.auto_reconnect").unwrap_or(true);
                let delay_ms = (reg
                    .get_int("stream.reconnect_delay_sec")
                    .unwrap_or(2)
                    .max(1) as u64)
                    .saturating_mul(1_000);
                let max_retries = if !auto {
                    Some(0u32)
                } else {
                    let r = reg
                        .get_int("stream.reconnect_max_retries")
                        .unwrap_or(20)
                        .max(0);
                    (r > 0).then_some(r as u32)
                };
                crate::streaming_outputs::ReconnectPolicy::new(
                    max_retries,
                    delay_ms,
                    2.0,
                    None,
                    0.0,
                )?
            } else {
                crate::streaming_outputs::ReconnectPolicy::new(None, 100, 2.0, None, 0.0)?
            }
        } else {
            crate::streaming_outputs::ReconnectPolicy::new(None, 100, 2.0, None, 0.0)?
        };
        Ok(Self {
            link: Some(link),
            connection,
            passphrase: primary_passphrase.to_owned(),
            backup_connection,
            failover_policy,
            failover,
            tracks,
            recovery: crate::streaming_outputs::ReconnectController::new(policy, 0),
            started: Instant::now(),
            config_packet: None,
            needs_keyframe: false,
            dropped_packets: 0,
            wire_bytes_sent: 0,
            studio_pcm: false,
            reconnect_result: None,
        })
    }

    /// Attach a backup SRT endpoint and failover policy to an established sink.
    pub fn with_failover(
        mut self,
        backup_endpoint: &Endpoint,
        backup_passphrase: &str,
        policy: FailoverPolicy,
        record: FailoverRecord,
    ) -> R<Self> {
        let backup_conn = SrtConnection::from_endpoint(backup_endpoint, self.connection.timeout)?;
        self.backup_connection = Some((backup_conn, backup_passphrase.to_owned()));
        self.failover_policy = policy;
        self.failover = record;
        Ok(self)
    }

    /// The endpoint currently carrying this SRT stream (`Primary` or `Backup`).
    pub fn active_endpoint(&self) -> FailoverEndpoint {
        self.failover.active
    }

    /// Snapshot of this SRT sink's failover state.
    pub fn failover_record(&self) -> &FailoverRecord {
        &self.failover
    }

    /// Whether this SRT sink currently holds an established live link.
    pub fn is_connected(&self) -> bool {
        self.link.is_some()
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
        // The mixer reports PCM accumulated since the previous compositor
        // tick. A slow encoder can hand us seconds of sound in one batch,
        // larger than a transport window. Let the link process feedback
        // between 100 ms blocks without dropping or resampling any audio.
        const BYTES_PER_MS: usize = 48 * 2 * 2;
        const BLOCK: usize = 100 * BYTES_PER_MS;
        if self.studio_pcm && packet.kind == PacketKind::Audio && packet.bytes.len() > BLOCK {
            for (index, bytes) in packet.bytes.chunks(BLOCK).enumerate() {
                let remaining = packet.bytes.len() - index * BLOCK - bytes.len();
                let pts = packet
                    .pts_ms
                    .saturating_sub((remaining / BYTES_PER_MS) as u64);
                self.send_live_kind(3, pts, bytes.to_vec())?;
            }
            return Ok(());
        }
        self.send_live_kind(
            match packet.kind {
                PacketKind::Config => 0,
                PacketKind::KeyFrame => 1,
                PacketKind::DeltaFrame => 2,
                PacketKind::Audio => 3,
            },
            packet.pts_ms,
            packet.bytes.clone(),
        )
    }

    /// Carry an auxiliary multi-track audio packet (`track_id` in `1..=127`) using
    /// the product's canonical high-bit audio track kind (`0x80 | track_id`).
    pub fn send_aux_audio(&mut self, track_id: u8, pts_ms: u64, bytes: Vec<u8>) -> R<()> {
        if track_id > 0x7f {
            return Err("The live audio track ID must fit in seven bits".into());
        }
        if !self.tracks.audio || track_id == 0 {
            return Ok(());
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
            return Ok(());
        }
        self.send_live_kind(0x80 | track_id, pts_ms, bytes)
    }

    fn handle_srt_link_loss(&mut self, reason: String) -> R<String> {
        self.link.take();
        let has_backup = self.backup_connection.is_some();
        let now_unix = now_unix_ms();
        if has_backup {
            let previous = self.failover.active;
            if previous == FailoverEndpoint::Primary {
                let decision = decide_failover(
                    true,
                    &mut self.failover,
                    &self.failover_policy,
                    Some(false),
                    None,
                    now_unix,
                    None,
                );
                if decision.endpoint == FailoverEndpoint::Backup {
                    if let Some((ref backup_conn, ref backup_pass)) = self.backup_connection {
                        if let Ok(link) = backup_conn.open(backup_pass) {
                            self.link = Some(link);
                            self.recovery.reset("srt");
                            self.needs_keyframe = self.tracks.video;
                            return Ok(format!(
                                "SRT_RETRYABLE: primary lost ({reason}); failed over to backup endpoint"
                            ));
                        }
                    }
                }
            } else {
                let _ = decide_failover(
                    true,
                    &mut self.failover,
                    &self.failover_policy,
                    None,
                    Some(false),
                    now_unix,
                    None,
                );
                if let Ok(link) = self.connection.open(&self.passphrase) {
                    self.failover.active = FailoverEndpoint::Primary;
                    self.failover.primary_failures = 0;
                    self.failover.failbacks = self.failover.failbacks.saturating_add(1);
                    self.failover.last_reason =
                        "the backup SRT endpoint lost its connection; failed back to primary"
                            .to_string();
                    self.failover.switched_at_ms = now_unix;
                    self.link = Some(link);
                    self.recovery.reset("srt");
                    self.needs_keyframe = self.tracks.video;
                    return Ok(format!(
                        "SRT_RETRYABLE: backup lost ({reason}); failed back to primary endpoint"
                    ));
                }
            }
        }
        let now_ms = self.started.elapsed().as_millis().min(u64::MAX as u128) as u64;
        self.recovery.begin("srt", now_ms)?;
        self.dropped_packets += 1;
        Ok(format!("SRT_RETRYABLE: link lost: {reason}"))
    }

    fn send_live_kind(&mut self, kind: u8, pts_ms: u64, payload: Vec<u8>) -> R<()> {
        // Pump any queued peer ACKs / ICMP resets from the OS UDP receive
        // buffer BEFORE testing `peer_is_idle()`, so a healthy peer whose ACK
        // arrived while encoding the next frame is not falsely marked idle.
        if let Some(link) = self.link.as_mut() {
            if let Err(reason) = link.pump_live() {
                let msg = self.handle_srt_link_loss(reason)?;
                return Err(msg);
            }
            if link.peer_is_idle() {
                let msg = self.handle_srt_link_loss("SRT peer went idle".into())?;
                return Err(msg);
            }
        }
        let live = crate::stream::LivePacket {
            kind,
            pts_ms,
            payload,
        };
        match self
            .link
            .as_mut()
            .ok_or("SRT link disconnected")?
            .send(&live)
        {
            Ok(written) => {
                self.wire_bytes_sent = self.wire_bytes_sent.saturating_add(written as u64);
                Ok(())
            }
            Err(reason) => {
                let msg = self.handle_srt_link_loss(reason)?;
                Err(msg)
            }
        }
    }

    pub fn dropped_packets(&self) -> u64 {
        self.dropped_packets
    }

    /// Cumulative SRT datagram wire bytes written by this sink.
    pub fn wire_bytes_sent(&self) -> u64 {
        self.wire_bytes_sent
    }

    /// The round-trip time the last SRT acknowledgement measured, in
    /// milliseconds, or `None` while no acknowledgement has arrived or the
    /// link is down.
    pub fn network_rtt_ms(&self) -> Option<u64> {
        self.link.as_ref().and_then(|link| link.network_rtt_ms())
    }

    /// Live measured SRT wire telemetry for the stream health monitor.
    ///
    /// Preserves unavailable peer readings as `None` when disconnected or
    /// before peer ACK/NAK feedback has arrived, distinguishes receiver-backed
    /// RTT/jitter/loss from local send-window/rate/drop readings, and never
    /// fabricates zero for missing values.
    pub fn telemetry_counters(
        &self,
        local_tx_bitrate_kbps: Option<f64>,
    ) -> disc_library::stream_health::ProtocolCounters {
        use disc_library::stream_health::{MetricOrigin, MetricSources, ProtocolCounters};
        let bitrate_kbps = local_tx_bitrate_kbps.filter(|v| v.is_finite() && *v >= 0.0);
        if let Some(link) = &self.link {
            let (rtt_ms, jitter_ms, packet_loss_percent, send_buffer_percent) =
                link.wire_telemetry();
            ProtocolCounters {
                rtt_ms,
                jitter_ms,
                packet_loss_percent,
                bitrate_kbps,
                dropped_frames: Some(self.dropped_packets),
                send_buffer_percent: Some(send_buffer_percent),
                measurement_sources: MetricSources {
                    rtt_ms: rtt_ms.map(|_| MetricOrigin::ReceiverMeasured),
                    jitter_ms: jitter_ms.map(|_| MetricOrigin::ReceiverMeasured),
                    packet_loss_percent: packet_loss_percent
                        .map(|_| MetricOrigin::ReceiverMeasured),
                    bitrate_kbps: bitrate_kbps.map(|_| MetricOrigin::LocalEstimate),
                    dropped_frames: Some(MetricOrigin::LocalEstimate),
                    send_buffer_percent: Some(MetricOrigin::LocalEstimate),
                    delivery: Some(MetricOrigin::LocalEstimate),
                },
            }
        } else {
            ProtocolCounters {
                rtt_ms: None,
                jitter_ms: None,
                packet_loss_percent: None,
                bitrate_kbps: None,
                dropped_frames: Some(self.dropped_packets),
                send_buffer_percent: None,
                measurement_sources: MetricSources {
                    rtt_ms: None,
                    jitter_ms: None,
                    packet_loss_percent: None,
                    bitrate_kbps: None,
                    dropped_frames: Some(MetricOrigin::LocalEstimate),
                    send_buffer_percent: None,
                    delivery: Some(MetricOrigin::LocalEstimate),
                },
            }
        }
    }

    fn poll_reconnect(&mut self) -> R<()> {
        use crate::streaming_outputs::ReconnectPoll;
        use std::sync::mpsc::TryRecvError;
        if let Some(receiver) = &self.reconnect_result {
            match receiver.try_recv() {
                Ok(Ok((connected_ep, link))) => {
                    self.reconnect_result = None;
                    let now_unix = now_unix_ms();
                    let has_backup = self.backup_connection.is_some();
                    if connected_ep == FailoverEndpoint::Primary {
                        let _ = decide_failover(
                            has_backup,
                            &mut self.failover,
                            &self.failover_policy,
                            Some(true),
                            None,
                            now_unix,
                            None,
                        );
                        self.failover.active = FailoverEndpoint::Primary;
                        self.failover.primary_failures = 0;
                    } else {
                        self.failover.active = FailoverEndpoint::Backup;
                    }
                    self.link = Some(link);
                    self.recovery.reset("srt");
                    self.needs_keyframe = self.tracks.video;
                    return Ok(());
                }
                Ok(Err(reason)) => {
                    self.reconnect_result = None;
                    let now_unix = now_unix_ms();
                    let has_backup = self.backup_connection.is_some();
                    if has_backup && self.failover.active == FailoverEndpoint::Primary {
                        let _ = decide_failover(
                            true,
                            &mut self.failover,
                            &self.failover_policy,
                            Some(false),
                            None,
                            now_unix,
                            None,
                        );
                    }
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
            ReconnectPoll::GivenUp { .. } => {
                return Err("SRT_RETRYABLE: retry policy exhausted".into())
            }
            ReconnectPoll::Due(_) => {
                let now_unix = now_unix_ms();
                let has_backup = self.backup_connection.is_some();
                let order = failover_probe_order(
                    has_backup,
                    &self.failover,
                    &self.failover_policy,
                    now_unix,
                );
                let (target_kind, connection, passphrase) = match (order, &self.backup_connection) {
                    (ProbeOrder::BackupFirst, Some((bconn, bpass))) => {
                        (FailoverEndpoint::Backup, bconn.clone(), bpass.clone())
                    }
                    _ => (
                        FailoverEndpoint::Primary,
                        self.connection.clone(),
                        self.passphrase.clone(),
                    ),
                };
                let (sender, receiver) = std::sync::mpsc::sync_channel(1);
                std::thread::Builder::new()
                    .name("srt-reconnect".into())
                    .spawn(move || {
                        let _ = sender.send(connection.open(&passphrase).map(|l| (target_kind, l)));
                    })
                    .map_err(|error| format!("SRT_RETRYABLE: start reconnect: {error}"))?;
                self.reconnect_result = Some(receiver);
            }
        }
        Ok(())
    }
}

impl PacketSink for SrtStreamSink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        let first = self.send_packet(packet);
        if first.is_err()
            && self.link.is_some()
            && matches!(packet.kind, PacketKind::KeyFrame | PacketKind::Config)
        {
            return self.send_packet(packet);
        }
        first
    }

    fn wants_keyframe(&self) -> bool {
        self.needs_keyframe
    }

    fn finish(&mut self) -> R<()> {
        if let Some(ref mut link) = self.link {
            let _ = link.drain(Duration::from_millis(500));
        }
        Ok(())
    }

    fn telemetry_counters(&self) -> Option<disc_library::stream_health::ProtocolCounters> {
        Some(SrtStreamSink::telemetry_counters(self, None))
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
    pub fn open(
        role: crate::transport_srt::PeerRole,
        bind: std::net::SocketAddr,
        peer: Option<std::net::SocketAddr>,
        passphrase: &str,
        timeout: Duration,
    ) -> R<Self> {
        let (config, configured_timeout) = configured_srt_transport()?;
        let link = crate::stream::LiveLink::open(
            role,
            bind,
            peer,
            passphrase,
            config,
            timeout.max(configured_timeout),
        )?;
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
        self.link
            .as_mut()
            .ok_or("source disconnected")?
            .receive(wait)?
            .into_iter()
            .map(|packet| {
                let kind = match packet.kind {
                    0 => PacketKind::Config,
                    1 => PacketKind::KeyFrame,
                    2 => PacketKind::DeltaFrame,
                    3 => PacketKind::Audio,
                    _ => return Err("unknown encoded packet kind".into()),
                };
                Ok(Packet {
                    kind,
                    pts_ms: packet.pts_ms,
                    bytes: packet.payload,
                })
            })
            .collect()
    }

    pub fn reconnect(&mut self) -> R<()> {
        let (config, configured_timeout) = configured_srt_transport()?;
        self.link.take();
        let next_gen = self.generation.wrapping_add(1);
        if self.role == crate::transport_srt::PeerRole::Listener {
            let mut reopened =
                Self::open_listener_async(self.bind, &self.passphrase, self.timeout)?;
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

    pub fn generation(&self) -> u64 {
        self.generation
    }
}

// -- RIST (VSF TR-06-1 Simple & VSF TR-06-2 Main) ---------------------------

/// Build a `RistConfig` from runtime settings and optional `rist://` URL parameters.
pub fn configured_rist_transport(
    url_override: Option<&crate::transport_rist::RistUrl>,
    passphrase_override: Option<&str>,
) -> R<(crate::transport_rist::RistConfig, Duration)> {
    let mut cfg = crate::transport_rist::RistConfig::default();
    if let Ok(settings) = crate::engine_cli::runtime_settings() {
        let get_u64 = |name: &str| -> Option<u64> {
            if let Ok(Some((_, raw))) = crate::overrides::studio_environment(name) {
                return raw.trim().parse::<u64>().ok();
            }
            settings
                .get_int(name)
                .ok()
                .and_then(|v| u64::try_from(v).ok())
        };
        let get_text = |name: &str| -> Option<String> {
            if let Ok(Some((_, raw))) = crate::overrides::studio_environment(name) {
                return Some(raw);
            }
            settings.get_text(name).ok()
        };
        if let Some(p) = get_text("rist.profile").filter(|s| !s.is_empty()) {
            cfg.profile = crate::transport_rist::RistProfile::parse(&p)?;
        }
        if let Some(v) = get_u64("rist.buffer_ms") {
            cfg.buffer_ms = u32::try_from(v).map_err(|_| "invalid rist.buffer_ms")?;
        }
        if let Some(v) = get_u64("rist.mtu") {
            cfg.mtu = usize::try_from(v).map_err(|_| "invalid rist.mtu")?;
        }
        if let Some(v) = get_u64("rist.reorder_window_packets") {
            cfg.reorder_window_packets =
                usize::try_from(v).map_err(|_| "invalid rist.reorder_window_packets")?;
        }
        if let Some(v) = get_u64("rist.nack_interval_ms") {
            cfg.nack_interval_ms = u32::try_from(v).map_err(|_| "invalid rist.nack_interval_ms")?;
        }
        if let Some(v) = get_u64("rist.max_retransmits") {
            cfg.max_retransmits = u32::try_from(v).map_err(|_| "invalid rist.max_retransmits")?;
        }
        if let Some(v) = get_u64("rist.rtcp_interval_ms") {
            cfg.rtcp_interval_ms = u32::try_from(v).map_err(|_| "invalid rist.rtcp_interval_ms")?;
        }
        if let Some(v) = get_u64("rist.keepalive_ms") {
            cfg.keepalive_ms = u32::try_from(v).map_err(|_| "invalid rist.keepalive_ms")?;
        }
        if let Some(v) = get_u64("rist.keepalive_startup_burst") {
            cfg.keepalive_startup_burst =
                u32::try_from(v).map_err(|_| "invalid rist.keepalive_startup_burst")?;
        }
        if let Some(v) = get_u64("rist.keepalive_startup_interval_ms") {
            cfg.keepalive_startup_interval_ms =
                u32::try_from(v).map_err(|_| "invalid rist.keepalive_startup_interval_ms")?;
        }
        if let Some(v) = get_u64("rist.peer_idle_timeout_ms") {
            cfg.peer_idle_timeout_ms = v;
        }
        if let Some(v) = get_u64("rist.reassembly_max_bytes") {
            cfg.reassembly_max_bytes =
                usize::try_from(v).map_err(|_| "invalid rist.reassembly_max_bytes")?;
        }
        if let Some(v) = get_u64("rist.reassembly_timeout_ms") {
            cfg.reassembly_timeout_ms = v;
        }
        if let Some(v) = get_u64("rist.drain_ms") {
            cfg.drain_ms = v;
        }
        if let Some(v) = get_u64("rist.timeout_ms") {
            cfg.timeout_ms = v;
        }
        if let Some(enc) = get_text("rist.encryption").filter(|s| !s.is_empty()) {
            cfg.encryption = crate::transport_rist::RistEncryption::parse(&enc)?;
        }
        if let Some(tm) = get_text("rist.tunnel_mode").filter(|s| !s.is_empty()) {
            cfg.tunnel_mode = crate::transport_rist::TunnelMode::parse(&tm)?;
        }
        if let Some(ip) = get_text("rist.tunnel_src_ip").filter(|s| !s.trim().is_empty()) {
            cfg.tunnel_src_ip = ip
                .trim()
                .parse()
                .map_err(|_| "invalid rist.tunnel_src_ip")?;
        }
        if let Some(ip) = get_text("rist.tunnel_dst_ip").filter(|s| !s.trim().is_empty()) {
            cfg.tunnel_dst_ip = ip
                .trim()
                .parse()
                .map_err(|_| "invalid rist.tunnel_dst_ip")?;
        }
        if let Some(nm) = get_text("rist.nack_mode").filter(|s| !s.is_empty()) {
            cfg.nack_mode = crate::transport_rist::NackMode::parse(&nm)?;
        }
        if let Some(v) = get_u64("rist.virt_src_port") {
            cfg.virt_src_port = u16::try_from(v).map_err(|_| "invalid rist.virt_src_port")?;
        }
        if let Some(v) = get_u64("rist.virt_dst_port") {
            cfg.virt_dst_port = u16::try_from(v).map_err(|_| "invalid rist.virt_dst_port")?;
        }
        if let Some(v) = get_u64("rist.bandwidth_kbps") {
            cfg.bandwidth_kbps = u32::try_from(v).map_err(|_| "invalid rist.bandwidth_kbps")?;
        }
        if let Some(v) = get_u64("rist.pbkdf2_iterations") {
            cfg.pbkdf2_iterations =
                u32::try_from(v).map_err(|_| "invalid rist.pbkdf2_iterations")?;
        }
        if let Some(v) = get_u64("rist.key_rotation_packets") {
            cfg.key_rotation_packets = v;
        }
        if let Some(c) = get_text("rist.cname").filter(|s| !s.is_empty()) {
            cfg.cname = c;
        }
    }
    if let Some(u) = url_override {
        u.apply_to(&mut cfg);
    }
    if let Some(pass) = passphrase_override.filter(|s| !s.is_empty()) {
        cfg.passphrase = pass.to_owned();
        if cfg.encryption == crate::transport_rist::RistEncryption::None
            && cfg.profile == crate::transport_rist::RistProfile::Main
        {
            cfg.encryption = crate::transport_rist::RistEncryption::Aes256;
        }
    } else if cfg.passphrase.is_empty() {
        if let Ok(Some(secret)) = crate::engine_cli::rist_passphrase() {
            if !secret.is_empty() {
                cfg.passphrase = secret;
                if cfg.encryption == crate::transport_rist::RistEncryption::None
                    && cfg.profile == crate::transport_rist::RistProfile::Main
                {
                    cfg.encryption = crate::transport_rist::RistEncryption::Aes256;
                }
            }
        }
    }
    cfg.payload_type = crate::transport_rist::RTP_PT_LIVE_FRAME;
    cfg.validate()?;
    let timeout = Duration::from_millis(cfg.timeout_ms);
    Ok((cfg, timeout))
}

/// RIST streaming output sink implementing `PacketSink` for live Studio & fan-out destinations.
pub struct RistStreamSink {
    sender: crate::transport_rist::RistSender,
    tracks: StreamTracks,
    wire_bytes_sent: u64,
}

impl RistStreamSink {
    pub fn connect(endpoint: &Endpoint, tracks: StreamTracks, timeout: Duration) -> R<Self> {
        Self::connect_with_passphrase(endpoint, tracks, "", timeout)
    }

    pub fn connect_with_passphrase(
        endpoint: &Endpoint,
        tracks: StreamTracks,
        passphrase: &str,
        timeout: Duration,
    ) -> R<Self> {
        let Endpoint::Rist {
            url, host, port, ..
        } = endpoint
        else {
            return Err("RIST endpoint required".into());
        };
        let parsed = crate::transport_rist::RistUrl::parse(url)?;
        let (cfg, configured_timeout) = configured_rist_transport(
            Some(&parsed),
            (!passphrase.is_empty()).then_some(passphrase),
        )?;
        let effective_timeout = timeout.max(configured_timeout);

        let role = parsed.role.unwrap_or_else(|| {
            crate::engine_cli::runtime_settings()
                .ok()
                .and_then(|s| s.get_text("rist.role").ok())
                .filter(|r| !r.is_empty())
                .and_then(|r| crate::transport_rist::RistRole::parse(&r).ok())
                .unwrap_or(crate::transport_rist::RistRole::Caller)
        });
        let endpoint_addr = (host.as_str(), *port)
            .to_socket_addrs()
            .map_err(|e| format!("resolve RIST endpoint: {e}"))?
            .next()
            .ok_or("RIST endpoint has no address")?;

        let (bind, peer) = match role {
            crate::transport_rist::RistRole::Caller => {
                let bind = if endpoint_addr.is_ipv4() {
                    "0.0.0.0:0".parse().expect("v4 bind")
                } else {
                    "[::]:0".parse().expect("v6 bind")
                };
                (bind, Some(endpoint_addr))
            }
            crate::transport_rist::RistRole::Listener => (endpoint_addr, None),
            crate::transport_rist::RistRole::Rendezvous => {
                let bind_str = crate::engine_cli::runtime_settings()
                    .ok()
                    .and_then(|s| s.get_text("rist.bind").ok())
                    .filter(|s| !s.trim().is_empty())
                    .ok_or("RIST rendezvous requires rist.bind")?;
                let bind = bind_str
                    .parse()
                    .map_err(|e| format!("invalid rist.bind: {e}"))?;
                (bind, Some(endpoint_addr))
            }
        };

        let mut sender = crate::transport_rist::RistSender::open(role, bind, peer, cfg)?;
        if role == crate::transport_rist::RistRole::Listener {
            sender.wait_for_peer(effective_timeout)?;
        }
        Ok(Self {
            sender,
            tracks,
            wire_bytes_sent: 0,
        })
    }

    pub fn send_packet(&mut self, packet: &Packet) -> R<()> {
        if !self.tracks.carries(packet.kind) {
            return Ok(());
        }
        let kind = match packet.kind {
            PacketKind::Config => 0,
            PacketKind::KeyFrame => 1,
            PacketKind::DeltaFrame => 2,
            PacketKind::Audio => 3,
        };
        self.send_live_kind(kind, packet.pts_ms, packet.bytes.clone())
    }

    /// Carry an auxiliary multi-track audio packet (`track_id` in `1..=7`).
    pub fn send_aux_audio(&mut self, track_id: u8, pts_ms: u64, bytes: Vec<u8>) -> R<()> {
        if !self.tracks.audio || track_id == 0 {
            return Ok(());
        }
        self.send_live_kind(0x80 | track_id.min(7), pts_ms, bytes)
    }

    fn send_live_kind(&mut self, kind: u8, pts_ms: u64, payload: Vec<u8>) -> R<()> {
        let live = crate::transport_rist::RistLivePacket {
            kind,
            pts_ms,
            payload,
        };
        let written = self.sender.send_message(
            crate::transport_rist::RTP_PT_LIVE_FRAME,
            pts_ms,
            &live.encode(),
        )?;
        self.wire_bytes_sent = self.wire_bytes_sent.saturating_add(written as u64);
        Ok(())
    }

    pub fn wire_bytes_sent(&self) -> u64 {
        self.wire_bytes_sent
    }

    pub fn stats(&self) -> crate::transport_rist::RistStats {
        self.sender.stats()
    }

    /// Live measured RIST wire telemetry for the stream health monitor.
    /// Preserves unavailable peer readings as `None` until RTCP RR / Echo feedback arrives.
    pub fn telemetry_counters(
        &self,
        local_tx_bitrate_kbps: Option<f64>,
    ) -> disc_library::stream_health::ProtocolCounters {
        use disc_library::stream_health::{MetricOrigin, MetricSources, ProtocolCounters};
        let stats = self.sender.stats();
        let bitrate_kbps = local_tx_bitrate_kbps.filter(|v| v.is_finite() && *v >= 0.0);
        let has_feedback = self.sender.has_peer_feedback();
        let rtt_ms = (has_feedback && stats.rtt_ms > 0.0).then_some(stats.rtt_ms);
        let jitter_ms = (has_feedback && stats.jitter_ms > 0.0).then_some(stats.jitter_ms);
        let packet_loss_percent = if has_feedback && stats.packets_sent > 0 {
            let pct = ((stats.retransmitted_packets as f64 / stats.packets_sent as f64) * 100.0)
                .clamp(0.0, 100.0);
            Some(pct)
        } else {
            None
        };
        let send_buffer_percent = self.sender.history_fill_percent();
        ProtocolCounters {
            rtt_ms,
            jitter_ms,
            packet_loss_percent,
            bitrate_kbps,
            dropped_frames: Some(stats.rtx_not_found),
            send_buffer_percent,
            measurement_sources: MetricSources {
                rtt_ms: rtt_ms.map(|_| MetricOrigin::ReceiverMeasured),
                jitter_ms: jitter_ms.map(|_| MetricOrigin::ReceiverMeasured),
                packet_loss_percent: packet_loss_percent.map(|_| MetricOrigin::ReceiverMeasured),
                bitrate_kbps: bitrate_kbps.map(|_| MetricOrigin::LocalEstimate),
                dropped_frames: Some(MetricOrigin::LocalEstimate),
                send_buffer_percent: send_buffer_percent.map(|_| MetricOrigin::LocalEstimate),
                delivery: Some(MetricOrigin::LocalEstimate),
            },
        }
    }
}

impl PacketSink for RistStreamSink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        self.send_packet(packet)
    }

    fn telemetry_counters(&self) -> Option<disc_library::stream_health::ProtocolCounters> {
        Some(RistStreamSink::telemetry_counters(self, None))
    }

    fn finish(&mut self) -> R<()> {
        let drain_ms = self.sender.config().effective_drain_ms();
        self.sender.drain(Duration::from_millis(drain_ms))
    }
}

/// RIST live capture input source receiving RTP/RTCP (Simple & Main profiles) into Studio scenes.
pub struct RistStreamSource {
    receiver: crate::transport_rist::RistReceiver,
    generation: u64,
}

impl RistStreamSource {
    pub fn open_from_url(url: &str, passphrase: Option<&str>) -> R<Self> {
        let parsed = crate::transport_rist::RistUrl::parse(url)?;
        let (cfg, _) = configured_rist_transport(Some(&parsed), passphrase)?;
        let role = parsed
            .role
            .unwrap_or(crate::transport_rist::RistRole::Listener);
        let addr = (parsed.host.as_str(), parsed.port)
            .to_socket_addrs()
            .map_err(|e| format!("resolve RIST source address: {e}"))?
            .next()
            .ok_or("RIST source endpoint has no address")?;
        let (bind, peer) = match role {
            crate::transport_rist::RistRole::Listener => (addr, None),
            crate::transport_rist::RistRole::Caller => {
                let b = if addr.is_ipv4() {
                    "0.0.0.0:0".parse().expect("v4 bind")
                } else {
                    "[::]:0".parse().expect("v6 bind")
                };
                (b, Some(addr))
            }
            crate::transport_rist::RistRole::Rendezvous => (addr, Some(addr)),
        };
        let receiver = crate::transport_rist::RistReceiver::open(role, bind, peer, cfg)?;
        Ok(Self {
            receiver,
            generation: 0,
        })
    }

    pub fn open(
        role: crate::transport_rist::RistRole,
        bind: SocketAddr,
        peer: Option<SocketAddr>,
        config: crate::transport_rist::RistConfig,
    ) -> R<Self> {
        let receiver = crate::transport_rist::RistReceiver::open(role, bind, peer, config)?;
        Ok(Self {
            receiver,
            generation: 0,
        })
    }

    pub fn local_addr(&self) -> R<SocketAddr> {
        self.receiver.local_addr()
    }

    pub fn receive(&mut self, wait: Duration) -> R<Vec<Packet>> {
        let messages = self.receiver.receive_messages(wait)?;
        let mut out = Vec::with_capacity(messages.len());
        for (_id, _ts, msg) in messages {
            let live = crate::transport_rist::RistLivePacket::decode(&msg)?;
            let kind = match live.kind {
                0 => PacketKind::Config,
                1 => PacketKind::KeyFrame,
                2 => PacketKind::DeltaFrame,
                3 => PacketKind::Audio,
                k if (k & 0x80) != 0 => continue, // Auxiliary audio track handled separately
                _ => return Err("unknown encoded RIST live packet kind".into()),
            };
            out.push(Packet {
                kind,
                pts_ms: live.pts_ms,
                bytes: live.payload,
            });
        }
        Ok(out)
    }

    pub fn stats(&self) -> crate::transport_rist::RistStats {
        self.receiver.stats()
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }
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
            let transport = [
                "DISC_LIBRARY_SRT_ROLE",
                "DISC_LIBRARY_SRT_BIND",
                "DISC_LIBRARY_SRT_PEER",
            ]
            .into_iter()
            .map(|key| {
                let saved = std::env::var_os(key);
                std::env::remove_var(key);
                (key, saved)
            })
            .collect();
            Self {
                data: previous,
                transport,
            }
        }
    }
    impl Drop for SrtTestSettings {
        fn drop(&mut self) {
            if let Some(value) = &self.data {
                std::env::set_var("DISC_LIBRARY_DATA", value);
            } else {
                std::env::remove_var("DISC_LIBRARY_DATA");
            }
            for (key, saved) in &self.transport {
                if let Some(value) = saved {
                    std::env::set_var(key, value);
                } else {
                    std::env::remove_var(key);
                }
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
        let srt_query =
            Endpoint::parse("srt://localhost:1234?streamid=mystream&mode=live").unwrap();
        assert_eq!(srt_query.rtmp_parts(), None);
        match srt_query {
            Endpoint::Srt {
                stream_id, mode, ..
            } => {
                assert_eq!(stream_id, "mystream");
                assert_eq!(mode.as_deref(), Some("caller"));
            }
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
    fn flv_payloads_carry_spec_compliant_avc_enhanced_and_aac_framing() {
        // FLV v10.1 AVC keyframe NALU: 0x17, packet_type=0x01, 24-bit BE CTS=0, 4-byte NALU len + bytes.
        let payload = flv_video_payload(1, 7, 1, 0, &[&[0xAA, 0xBB]]);
        assert_eq!(&payload[0..5], &[0x17, 0x01, 0x00, 0x00, 0x00]);
        assert_eq!(&payload[5..9], &[0, 0, 0, 2]);
        assert_eq!(&payload[9..], &[0xAA, 0xBB]);

        // AVC Sequence Header (avcC): 0x17, packet_type=0x00, CTS=0, raw avcC bytes (NO 4-byte length prefix).
        let seq = flv_avc_sequence_header(&[0x01, 0x64, 0x00, 0x28]);
        assert_eq!(
            seq,
            vec![0x17, 0x00, 0x00, 0x00, 0x00, 0x01, 0x64, 0x00, 0x28]
        );

        // Pre-length-prefixed AVCC sample avoids double length-prefixing.
        let avcc_sample = vec![0x00, 0x00, 0x00, 0x02, 0x65, 0x88];
        let sample_tag = flv_avc_avcc_sample(true, 33, &avcc_sample);
        assert_eq!(&sample_tag[0..5], &[0x17, 0x01, 0x00, 0x00, 0x21]);
        assert_eq!(&sample_tag[5..], &avcc_sample[..]);

        // Signed 24-bit BE composition time (-3 = 0xFFFFFD).
        let cts = flv_video_payload(1, 7, 1, -3, &[&[9]]);
        assert_eq!(&cts[0..5], &[0x17, 0x01, 0xFF, 0xFF, 0xFD]);
        assert_eq!(cts.len(), 5 + 4 + 1);

        // Enhanced RTMP v2 (HEVC FourCC "hvc1", IsExHeader=1, keyframe=1, seq start=0).
        let hevc = flv_enhanced_video_payload(1, 0, *b"hvc1", &[0x01, 0x02]);
        assert_eq!(hevc, vec![0x90, b'h', b'v', b'c', b'1', 0x01, 0x02]);

        // FLV v10.1 PCM LE audio header: SoundFormat=3 (0x30), Rate=3 (0x0C), Size=1 (0x02), Type=1/0.
        let audio = flv_audio_payload(&[0x34, 0x12], 2);
        assert_eq!(audio[0], 0x3F);
        assert_eq!(&audio[1..], &[0x34, 0x12]);
        let mono = flv_audio_payload(&[1], 1);
        assert_eq!(mono[0], 0x3E);

        // FLV v10.1 AAC sequence header (0xAF 0x00 + ASC) and raw AAC frame (0xAF 0x01 + data).
        assert_eq!(
            flv_aac_sequence_header(&[0x11, 0x90]),
            vec![0xAF, 0x00, 0x11, 0x90]
        );
        assert_eq!(
            flv_aac_frame_payload(&[0xDE, 0xAD]),
            vec![0xAF, 0x01, 0xDE, 0xAD]
        );
    }

    #[test]
    fn amf0_encodings_are_exact() {
        assert_eq!(amf0_number(1.0), vec![0x00, 0x3F, 0xF0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(amf0_bool(true), vec![0x01, 0x01]);
        assert_eq!(amf0_null(), vec![0x05]);
        assert_eq!(amf0_string("hi"), vec![0x02, 0x00, 0x02, b'h', b'i']);
        let object = amf0_object(&[("app", amf0_string("live"))]);
        assert_eq!(object[0], 0x03);
        assert_eq!(&object[object.len() - 3..], &[0x00, 0x00, 0x09]);
        // amf0_value_at accurately parses the full AMF0 object length!
        assert_eq!(amf0_value_at(&object, 0), Some((0x03, object.len())));

        let ecma = amf0_ecma_array(&[("width", amf0_number(1920.0))]);
        assert_eq!(amf0_value_at(&ecma, 0), Some((0x08, ecma.len())));

        // The stream-id parser reads a createStream reply including an AMF0 object before the id.
        let mut reply = amf0_string("_result");
        reply.extend_from_slice(&amf0_number(2.0));
        reply.extend_from_slice(&amf0_object(&[("fmsVer", amf0_string("FMS/3,5"))]));
        reply.extend_from_slice(&amf0_number(9.0));
        assert_eq!(parse_stream_id(&reply), Some(9));
        assert_eq!(parse_stream_id(&[0x05]), None);
        assert_eq!(parse_stream_id(&amf0_number(7.0)), None);

        // Error detection catches _error and NetStream.Publish.BadName.
        let err = amf0_string("_error");
        assert!(amf0_error_reason(&err).is_some());
        let mut bad_pub = amf0_string("onStatus");
        bad_pub.extend_from_slice(&amf0_number(0.0));
        bad_pub.extend_from_slice(&amf0_null());
        bad_pub.extend_from_slice(&amf0_object(&[
            ("level", amf0_string("error")),
            ("code", amf0_string("NetStream.Publish.BadName")),
        ]));
        assert!(amf0_error_reason(&bad_pub).is_some());
    }

    #[test]
    fn rtmp_headers_and_chunking_are_exact() {
        let header = rtmp_message_header(0, 3, 0, 4, RTMP_MSG_SET_CHUNK_SIZE, 0).unwrap();
        // Basic header fmt 0 csid 3, then timestamp/length/type/stream-id.
        assert_eq!(header[0], 0x03);
        assert_eq!(header.len(), 12);
        assert_eq!(header[4..7], [0u8, 0, 4]);
        assert_eq!(header[7], RTMP_MSG_SET_CHUNK_SIZE);

        // RTMP spec §5.3.1.1: csid 64..319 uses 2-byte basic header (csid field=0, 1 extra byte).
        let big = rtmp_message_header(0, 64, 0, 0, 0, 0).unwrap();
        assert_eq!(big[0], 0x00);
        assert_eq!(big[1], 0x00);
        assert_eq!(big.len(), 13);
        // csid 320..65599 uses 3-byte basic header (csid field=1, 2-byte LE (csid - 64)).
        let wide = rtmp_message_header(0, 320, 0, 0, 0, 0).unwrap();
        assert_eq!(wide[0], 0x01);
        assert_eq!(&wide[1..3], &(256u16.to_le_bytes()));
        assert_eq!(wide.len(), 14);

        // RTMP spec §5.3.1.3: extended timestamp follows AFTER stream_id (bytes 12..16).
        let far = rtmp_message_header(0, 3, 0x0102_0304, 5, RTMP_MSG_VIDEO, 7).unwrap();
        assert_eq!(&far[1..4], &[0xFF, 0xFF, 0xFF]);
        assert_eq!(&far[4..7], &[0x00, 0x00, 0x05]);
        assert_eq!(far[7], RTMP_MSG_VIDEO);
        assert_eq!(&far[8..12], &7u32.to_le_bytes());
        assert_eq!(&far[12..16], &0x0102_0304u32.to_be_bytes());
        assert_eq!(far.len(), 16);

        // Continuation chunks with extended timestamp repeat the 4-byte extended timestamp.
        let far_chunked =
            rtmp_chunk_message(5, 0x0102_0304, RTMP_MSG_VIDEO, 1, 4, &[0xAA; 6]).unwrap();
        assert_eq!(far_chunked.len(), 16 + 4 + 1 + 4 + 2);
        assert_eq!(far_chunked[20], 0xC5);
        assert_eq!(&far_chunked[21..25], &0x0102_0304u32.to_be_bytes());

        assert!(rtmp_message_header(4, 3, 0, 0, 0, 0).is_err());
        assert!(rtmp_chunk_message(3, 0, 0, 0, 0, &[1, 2, 3]).is_err());

        // A small payload stays in one chunk; a large one splits with fmt 3
        // continuation headers.
        let one = rtmp_chunk_message(5, 100, RTMP_MSG_VIDEO, 1, 128, &[7; 50]).unwrap();
        assert_eq!(one.len(), 12 + 50);
        let many = rtmp_chunk_message(5, 100, RTMP_MSG_VIDEO, 1, 10, &[9; 25]).unwrap();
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
        assert_eq!(c0c1.len(), 1_537);
        assert_eq!(c0c1[0], 3);
        assert_eq!(
            &c0c1[1..5],
            &[0, 0, 0, 0],
            "the C1 timestamp starts at zero"
        );
        assert_eq!(&c0c1[5..9], &[0, 0, 0, 0], "the C1 zero field follows");
        assert_eq!(&c0c1[9..9 + 1_528], &random);
        let s1 = [5u8; 1536];
        assert_eq!(rtmp_c2(&s1), s1.to_vec());
        assert_eq!(rtmp_c2(&s1).len(), 1_536);
    }

    /// An RFC-compliant loopback RTMP server verifying:
    /// - big-endian SetChunkSize from client
    /// - server-sent SetChunkSize (big-endian) + WindowAckSize + PingRequest -> client PingResponse
    /// - valid `tcUrl` containing `/live` and AMF0 transaction IDs
    /// - reassembles chunked commands, `@setDataFrame`/`onMetaData`, and media messages
    fn loopback_server(
        listener: TcpListener,
        assigned_stream_id: u32,
    ) -> std::thread::JoinHandle<Vec<(u8, u32, Vec<u8>)>> {
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut hello = vec![0u8; 1_537];
            stream.read_exact(&mut hello).unwrap();
            assert_eq!(hello[0], 3, "the client opens with RTMP version 3");
            let mut s1 = vec![0u8; 4];
            s1.extend_from_slice(&[0u8; 4]);
            s1.extend_from_slice(&[7u8; 1_528]);
            let mut response = vec![3u8];
            response.extend_from_slice(&s1);
            response.extend_from_slice(&s1);
            stream.write_all(&response).unwrap();
            let mut c2 = vec![0u8; 1_536];
            stream.read_exact(&mut c2).unwrap();
            assert_eq!(c2, s1, "C2 must echo S1");

            let mut in_chunk_size: u32 = 128;
            let mut out_chunk_size: u32 = 128;
            let mut headers = HashMap::new();
            let mut collected: Vec<(u8, u32, Vec<u8>)> = Vec::new();
            let mut ping_pong_seen = false;
            loop {
                let Ok((msg_type, _csid, _ts, payload)) =
                    read_message(&mut stream, in_chunk_size, &mut headers)
                else {
                    break;
                };
                if msg_type == RTMP_MSG_SET_CHUNK_SIZE {
                    // MUST be big-endian!
                    in_chunk_size = u32::from_be_bytes(payload[..4].try_into().unwrap());
                    assert_eq!(in_chunk_size, NEGOTIATED_CHUNK_SIZE);
                    continue;
                }
                if msg_type == RTMP_MSG_USER_CONTROL && payload.len() >= 6 {
                    let evt = u16::from_be_bytes([payload[0], payload[1]]);
                    if evt == 7 && &payload[2..6] == &[0x12, 0x34, 0x56, 0x78] {
                        ping_pong_seen = true;
                    }
                    continue;
                }
                if msg_type == RTMP_MSG_WINDOW_ACK_SIZE {
                    continue;
                }
                if msg_type == RTMP_MSG_COMMAND {
                    let cmd = amf0_command_name(&payload).unwrap_or_default();
                    if cmd == "connect" {
                        let text = String::from_utf8_lossy(&payload);
                        assert!(
                            text.contains("/live"),
                            "connect tcUrl must include leading '/' before app, got {text}"
                        );
                        // Send interleaved control messages (WindowAckSize, SetPeerBandwidth,
                        // SetChunkSize BE 4096, PingRequest) BEFORE _result — just like Twitch/YouTube!
                        let win = rtmp_chunk_message(
                            2,
                            0,
                            RTMP_MSG_WINDOW_ACK_SIZE,
                            0,
                            out_chunk_size,
                            &2_500_000u32.to_be_bytes(),
                        )
                        .unwrap();
                        stream.write_all(&win).unwrap();
                        let bw = rtmp_chunk_message(
                            2,
                            0,
                            RTMP_MSG_SET_PEER_BANDWIDTH,
                            0,
                            out_chunk_size,
                            &[0x00, 0x26, 0x25, 0xA0, 0x02],
                        )
                        .unwrap();
                        stream.write_all(&bw).unwrap();
                        let scs = rtmp_chunk_message(
                            2,
                            0,
                            RTMP_MSG_SET_CHUNK_SIZE,
                            0,
                            out_chunk_size,
                            &4_096u32.to_be_bytes(),
                        )
                        .unwrap();
                        stream.write_all(&scs).unwrap();
                        out_chunk_size = 4_096;
                        let ping = rtmp_chunk_message(
                            2,
                            0,
                            RTMP_MSG_USER_CONTROL,
                            0,
                            out_chunk_size,
                            &[0x00, 0x06, 0x12, 0x34, 0x56, 0x78],
                        )
                        .unwrap();
                        stream.write_all(&ping).unwrap();

                        let mut reply = amf0_string("_result");
                        reply.extend_from_slice(&amf0_number(1.0));
                        reply
                            .extend_from_slice(&amf0_object(&[("fmsVer", amf0_string("FMS/3,5"))]));
                        reply.extend_from_slice(&amf0_object(&[(
                            "code",
                            amf0_string("NetConnection.Connect.Success"),
                        )]));
                        let out =
                            rtmp_chunk_message(3, 0, RTMP_MSG_COMMAND, 0, out_chunk_size, &reply)
                                .unwrap();
                        stream.write_all(&out).unwrap();
                    } else if cmd == "createStream" {
                        let mut reply = amf0_string("_result");
                        reply.extend_from_slice(&amf0_number(2.0));
                        reply.extend_from_slice(&amf0_null());
                        reply.extend_from_slice(&amf0_number(assigned_stream_id as f64));
                        let out =
                            rtmp_chunk_message(3, 0, RTMP_MSG_COMMAND, 0, out_chunk_size, &reply)
                                .unwrap();
                        stream.write_all(&out).unwrap();
                    } else if cmd == "publish" {
                        let mut reply = amf0_string("onStatus");
                        reply.extend_from_slice(&amf0_number(0.0));
                        reply.extend_from_slice(&amf0_null());
                        reply.extend_from_slice(&amf0_object(&[
                            ("level", amf0_string("status")),
                            ("code", amf0_string("NetStream.Publish.Start")),
                        ]));
                        let out = rtmp_chunk_message(
                            5,
                            0,
                            RTMP_MSG_COMMAND,
                            assigned_stream_id,
                            out_chunk_size,
                            &reply,
                        )
                        .unwrap();
                        stream.write_all(&out).unwrap();
                    }
                    continue;
                }
                collected.push((msg_type, assigned_stream_id, payload));
            }
            assert!(
                ping_pong_seen,
                "client must answer server PingRequest with PingResponse"
            );
            collected
        })
    }

    #[test]
    fn the_rtmp_session_connects_publishes_and_sends_h264_and_aac_media() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = loopback_server(listener, 7);

        let endpoint = Endpoint::parse(&format!("rtmp://127.0.0.1:{port}/live/key")).unwrap();
        let mut sink =
            RtmpStreamSink::connect(&endpoint, StreamTracks::BOTH, Duration::from_secs(5)).unwrap();
        assert_eq!(
            sink.stream_id(),
            7,
            "the createStream reply must set the stream id"
        );

        // Send avcC config, a large pre-length-prefixed AVCC keyframe (> 4096 bytes),
        // and 1024 stereo PCM samples (4096 bytes) so AAC-LC produces a real frame.
        let avcc = vec![0x01, 0x64, 0x00, 0x28, 0xFF];
        sink.send_packet(&Packet {
            kind: PacketKind::Config,
            pts_ms: 0,
            bytes: avcc.clone(),
        })
        .unwrap();
        let mut avcc_sample = Vec::with_capacity(4 + 5_000);
        avcc_sample.extend_from_slice(&5_000u32.to_be_bytes());
        avcc_sample.extend(std::iter::repeat(0x65u8).take(5_000));
        sink.send_packet(&Packet {
            kind: PacketKind::KeyFrame,
            pts_ms: 33,
            bytes: avcc_sample.clone(),
        })
        .unwrap();
        let mut pcm = Vec::with_capacity(1024 * 2 * 2);
        for i in 0..1024usize {
            let s = ((i as f64 * 0.05).sin() * 8000.0) as i16;
            pcm.extend_from_slice(&s.to_le_bytes());
            pcm.extend_from_slice(&s.to_le_bytes());
        }
        sink.send_packet(&Packet {
            kind: PacketKind::Audio,
            pts_ms: 21,
            bytes: pcm,
        })
        .unwrap();
        sink.finish().unwrap();

        let collected = server.join().unwrap();
        // Expect: [0] @setDataFrame/onMetaData, [1] AVC seq header, [2] AVC keyframe,
        //         [3] AAC seq header (0xAF 0x00 + ASC), [4] AAC raw frame (0xAF 0x01 + data).
        assert_eq!(collected.len(), 5, "got {} messages", collected.len());
        assert_eq!(collected[0].0, RTMP_MSG_DATA);
        assert!(String::from_utf8_lossy(&collected[0].2).contains("onMetaData"));

        // RTMP media messages MUST NOT carry an FLV file header ("FLV\x01...").
        assert_eq!(collected[1].0, RTMP_MSG_VIDEO);
        assert!(!collected[1].2.starts_with(b"FLV"));
        assert_eq!(&collected[1].2[0..5], &[0x17, 0x00, 0x00, 0x00, 0x00]);
        assert_eq!(&collected[1].2[5..], &avcc[..]);

        assert_eq!(collected[2].0, RTMP_MSG_VIDEO);
        assert_eq!(&collected[2].2[0..5], &[0x17, 0x01, 0x00, 0x00, 0x00]);
        assert_eq!(&collected[2].2[5..], &avcc_sample[..]);

        assert_eq!(collected[3].0, RTMP_MSG_AUDIO);
        assert_eq!(collected[3].2, vec![0xAF, 0x00, 0x11, 0x90]); // 48 kHz stereo AAC-LC ASC

        assert_eq!(collected[4].0, RTMP_MSG_AUDIO);
        assert_eq!(&collected[4].2[0..2], &[0xAF, 0x01]);
        assert!(
            collected[4].2.len() > 4,
            "AAC-LC frame must carry encoded bitstream bytes"
        );
    }

    #[test]
    fn enhanced_rtmp_v2_negotiates_fourcc_and_streams_hevc_and_av1() {
        for (codec, expected_fourcc, key_hdr, delta_hdr) in [
            (RtmpVideoCodec::Hevc, *b"hvc1", 0x93u8, 0xA3u8),
            (RtmpVideoCodec::Av1, *b"av01", 0x91u8, 0xA1u8),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let saw_fourcc_list = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let saw_flag = saw_fourcc_list.clone();
            let server = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let mut hello = vec![0u8; 1_537];
                stream.read_exact(&mut hello).unwrap();
                let s1 = vec![0x33u8; 1_536];
                let mut resp = vec![3u8];
                resp.extend_from_slice(&s1);
                resp.extend_from_slice(&s1);
                stream.write_all(&resp).unwrap();
                let mut c2 = vec![0u8; 1_536];
                stream.read_exact(&mut c2).unwrap();

                let mut in_chunk = 128u32;
                let mut headers = HashMap::new();
                let mut collected = Vec::new();
                while let Ok((msg_type, _csid, _ts, payload)) =
                    read_message(&mut stream, in_chunk, &mut headers)
                {
                    if msg_type == RTMP_MSG_SET_CHUNK_SIZE && payload.len() >= 4 {
                        in_chunk = u32::from_be_bytes(payload[..4].try_into().unwrap());
                        continue;
                    }
                    if msg_type == RTMP_MSG_COMMAND {
                        let cmd = amf0_command_name(&payload).unwrap_or_default();
                        if cmd == "connect" {
                            let text = String::from_utf8_lossy(&payload);
                            if text.contains("fourCcList")
                                && text.contains("hvc1")
                                && text.contains("av01")
                            {
                                saw_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                            }
                            let mut reply = amf0_string("_result");
                            reply.extend_from_slice(&amf0_number(1.0));
                            reply.extend_from_slice(&amf0_null());
                            reply.extend_from_slice(&amf0_object(&[(
                                "code",
                                amf0_string("NetConnection.Connect.Success"),
                            )]));
                            stream
                                .write_all(
                                    &rtmp_chunk_message(3, 0, RTMP_MSG_COMMAND, 0, 128, &reply)
                                        .unwrap(),
                                )
                                .unwrap();
                        } else if cmd == "createStream" {
                            let mut reply = amf0_string("_result");
                            reply.extend_from_slice(&amf0_number(2.0));
                            reply.extend_from_slice(&amf0_null());
                            reply.extend_from_slice(&amf0_number(1.0));
                            stream
                                .write_all(
                                    &rtmp_chunk_message(3, 0, RTMP_MSG_COMMAND, 0, 128, &reply)
                                        .unwrap(),
                                )
                                .unwrap();
                        } else if cmd == "publish" {
                            let mut reply = amf0_string("onStatus");
                            reply.extend_from_slice(&amf0_number(0.0));
                            reply.extend_from_slice(&amf0_null());
                            reply.extend_from_slice(&amf0_object(&[(
                                "code",
                                amf0_string("NetStream.Publish.Start"),
                            )]));
                            stream
                                .write_all(
                                    &rtmp_chunk_message(5, 0, RTMP_MSG_COMMAND, 1, 128, &reply)
                                        .unwrap(),
                                )
                                .unwrap();
                        }
                        continue;
                    }
                    collected.push((msg_type, payload));
                }
                collected
            });

            let ep = Endpoint::parse(&format!("rtmp://127.0.0.1:{port}/live/ertmp")).unwrap();
            let meta = RtmpStreamMetadata {
                width: 1920,
                height: 1080,
                fps: 60,
                video_bitrate_kbps: 8_000,
                audio_bitrate_kbps: 192,
                video_codec: codec,
            };
            let mut sink = RtmpStreamSink::connect_with_metadata(
                &ep,
                StreamTracks::BOTH,
                meta,
                RtmpAudioMode::AacLc,
                Duration::from_secs(5),
            )
            .unwrap();
            let cfg = vec![0x81, 0x04, 0x0C, 0x00];
            let key_bytes = vec![0xAA, 0xBB, 0xCC, 0xDD];
            let delta_bytes = vec![0x11, 0x22, 0x33];
            sink.send_packet(&Packet {
                kind: PacketKind::Config,
                pts_ms: 0,
                bytes: cfg.clone(),
            })
            .unwrap();
            sink.send_packet(&Packet {
                kind: PacketKind::KeyFrame,
                pts_ms: 0,
                bytes: key_bytes.clone(),
            })
            .unwrap();
            sink.send_packet(&Packet {
                kind: PacketKind::DeltaFrame,
                pts_ms: 16,
                bytes: delta_bytes.clone(),
            })
            .unwrap();
            sink.finish().unwrap();

            let collected = server.join().unwrap();
            assert!(
                saw_fourcc_list.load(std::sync::atomic::Ordering::SeqCst),
                "{codec:?} must advertise fourCcList in RTMP connect"
            );
            assert_eq!(collected.len(), 4);
            assert_eq!(collected[0].0, RTMP_MSG_DATA);
            // Enhanced RTMP v2 SequenceStart (IsExHeader=1, KeyFrame=1, PacketType=0 => 0x90) + FourCC + config
            assert_eq!(collected[1].0, RTMP_MSG_VIDEO);
            assert_eq!(collected[1].1[0], 0x90);
            assert_eq!(&collected[1].1[1..5], &expected_fourcc);
            assert_eq!(&collected[1].1[5..], &cfg[..]);
            // KeyFrame
            assert_eq!(collected[2].0, RTMP_MSG_VIDEO);
            assert_eq!(collected[2].1[0], key_hdr);
            assert_eq!(&collected[2].1[1..5], &expected_fourcc);
            assert_eq!(&collected[2].1[5..], &key_bytes[..]);
            // DeltaFrame
            assert_eq!(collected[3].0, RTMP_MSG_VIDEO);
            assert_eq!(collected[3].1[0], delta_hdr);
            assert_eq!(&collected[3].1[1..5], &expected_fourcc);
            assert_eq!(&collected[3].1[5..], &delta_bytes[..]);
        }
    }

    #[test]
    fn an_audio_only_stream_leaves_the_picture_out() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = loopback_server(listener, 3);

        let endpoint = Endpoint::parse(&format!("rtmp://127.0.0.1:{port}/live/key")).unwrap();
        let mut sink = RtmpStreamSink::connect_with_metadata(
            &endpoint,
            StreamTracks::AUDIO_ONLY,
            RtmpStreamMetadata::default(),
            RtmpAudioMode::PcmLe,
            Duration::from_secs(5),
        )
        .unwrap();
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
        // Metadata + 1 audio message (no video message).
        assert_eq!(collected.len(), 2);
        assert_eq!(collected[0].0, RTMP_MSG_DATA);
        assert_eq!(collected[1].0, RTMP_MSG_AUDIO);
        assert_eq!(collected[1].2[0], 0x3F);
        assert_eq!(&collected[1].2[1..], &[0x34, 0x12, 0x78, 0x56]);
    }

    #[test]
    fn the_srt_sink_fragments_onto_the_wire() {
        let _lock = crate::overrides::test_env_lock();
        let _settings = SrtTestSettings::isolate();
        let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        let addr = socket.local_addr().unwrap();
        drop(socket);
        let receiver = std::thread::spawn(move || {
            let config = crate::transport_srt::TransportConfig::new(
                200,
                5_000,
                SRT_MTU + 16,
                0,
                crate::transport_srt::FecMatrix::new(2, 2).unwrap(),
                256,
            )
            .unwrap();
            let mut link = crate::stream::LiveLink::open(
                crate::transport_srt::PeerRole::Listener,
                addr,
                None,
                "local stream phrase",
                config,
                Duration::from_secs(20),
            )
            .unwrap();
            let received_by = Instant::now() + Duration::from_secs(20);
            loop {
                if let Some(packet) = link.receive(Duration::from_millis(50)).unwrap().pop() {
                    return packet;
                }
                assert!(
                    Instant::now() < received_by,
                    "SRT sink did not send encoded packet"
                );
            }
        });
        let ready_by = Instant::now() + Duration::from_secs(20);
        while UdpSocket::bind(addr).is_ok() {
            assert!(Instant::now() < ready_by, "SRT receiver did not bind");
            std::thread::sleep(Duration::from_millis(2));
        }
        let endpoint = Endpoint::parse(&format!("srt://{}:{}", addr.ip(), addr.port())).unwrap();
        let mut sink = SrtStreamSink::connect_with_passphrase(
            &endpoint,
            StreamTracks::BOTH,
            "local stream phrase",
            Duration::from_secs(20),
        )
        .unwrap();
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
        let endpoint =
            Endpoint::parse(&format!("srt://127.0.0.1:{}?mode=listener", address.port())).unwrap();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let sender = std::thread::spawn(move || {
            let mut sink = SrtStreamSink::connect_with_passphrase(
                &endpoint,
                StreamTracks::BOTH,
                "listener phrase",
                Duration::from_secs(20),
            )
            .unwrap();
            sink.send_packet(&Packet {
                kind: PacketKind::Audio,
                pts_ms: 81,
                bytes: vec![3, 1, 4],
            })
            .unwrap();
            done_rx.recv_timeout(Duration::from_secs(20)).unwrap();
        });
        let ready_by = Instant::now() + Duration::from_secs(20);
        while UdpSocket::bind(address).is_ok() {
            assert!(Instant::now() < ready_by, "SRT listener did not bind");
            std::thread::sleep(Duration::from_millis(2));
        }
        let config = crate::transport_srt::TransportConfig::new(
            200,
            5_000,
            SRT_MTU + 16,
            0,
            crate::transport_srt::FecMatrix::new(2, 2).unwrap(),
            256,
        )
        .unwrap();
        let connect_by = Instant::now() + Duration::from_secs(20);
        let mut receiver = loop {
            match crate::stream::LiveLink::open(
                crate::transport_srt::PeerRole::Caller,
                "127.0.0.1:0".parse().unwrap(),
                Some(address),
                "listener phrase",
                config.clone(),
                Duration::from_secs(20),
            ) {
                Ok(link) => break link,
                Err(reason) if reason.contains("Connection refused") => {
                    assert!(
                        Instant::now() < connect_by,
                        "SRT caller did not connect: {reason}"
                    );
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
            assert!(
                Instant::now() < received_by,
                "SRT listener did not send encoded audio"
            );
        };
        done_tx.send(()).unwrap();
        sender.join().unwrap();
        assert_eq!(packet.kind, 3);
        assert_eq!(packet.pts_ms, 81);
        assert_eq!(packet.payload, vec![3, 1, 4]);
    }

    #[test]
    fn established_rtmp_stream_sink_switches_to_backup_mid_stream_on_primary_drop() {
        let _lock = crate::overrides::test_env_lock();
        let _settings = SrtTestSettings::isolate();

        let spawn_rtmp =
            |drop_after_video: Option<usize>| -> (u16, std::thread::JoinHandle<usize>) {
                let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
                let port = listener.local_addr().unwrap().port();
                let handle = std::thread::spawn(move || {
                    let (mut s, _) = listener.accept().unwrap();
                    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                    let mut c0c1 = vec![0u8; 1537];
                    s.read_exact(&mut c0c1).unwrap();
                    let mut s0s1s2 = vec![3u8];
                    let s1 = vec![0x33u8; 1536];
                    s0s1s2.extend_from_slice(&s1);
                    s0s1s2.extend_from_slice(&c0c1[1..]);
                    s.write_all(&s0s1s2).unwrap();
                    let mut c2 = vec![0u8; 1536];
                    s.read_exact(&mut c2).unwrap();
                    let mut chunk_size = 128usize;
                    let mut headers: HashMap<u32, (usize, u8, u32)> = HashMap::new();
                    let mut video_count = 0usize;
                    let read_basic = |st: &mut TcpStream| -> Option<(u8, u32)> {
                        let mut b = [0u8; 1];
                        st.read_exact(&mut b).ok()?;
                        let fmt = b[0] >> 6;
                        let low = (b[0] & 0x3F) as u32;
                        let csid = if low == 0 {
                            let mut x = [0u8; 1];
                            st.read_exact(&mut x).ok()?;
                            u32::from(x[0]) + 64
                        } else if low == 1 {
                            let mut x = [0u8; 2];
                            st.read_exact(&mut x).ok()?;
                            u32::from(u16::from_le_bytes(x)) + 64
                        } else {
                            low
                        };
                        Some((fmt, csid))
                    };
                    let send_reply = |st: &mut TcpStream, csid: u8, sid: u32, payload: &[u8]| {
                        let len = payload.len() as u32;
                        let mut out = vec![
                            csid,
                            0,
                            0,
                            0,
                            (len >> 16) as u8,
                            (len >> 8) as u8,
                            len as u8,
                            0x14,
                        ];
                        out.extend_from_slice(&sid.to_le_bytes());
                        for (i, ch) in payload.chunks(128).enumerate() {
                            if i > 0 {
                                out.push(0xC0 | csid);
                            }
                            out.extend_from_slice(ch);
                        }
                        let _ = st.write_all(&out);
                    };
                    while let Some((fmt, csid)) = read_basic(&mut s) {
                        let prev = headers.get(&csid).copied();
                        let (len, mtype, sid) = match fmt {
                            0 => {
                                let mut raw = [0u8; 11];
                                if s.read_exact(&mut raw).is_err() {
                                    break;
                                }
                                let ts = u32::from_be_bytes([0, raw[0], raw[1], raw[2]]);
                                if ts == 0x00FF_FFFF {
                                    let mut ext = [0u8; 4];
                                    let _ = s.read_exact(&mut ext);
                                }
                                (
                                    u32::from_be_bytes([0, raw[3], raw[4], raw[5]]) as usize,
                                    raw[6],
                                    u32::from_le_bytes([raw[7], raw[8], raw[9], raw[10]]),
                                )
                            }
                            1 => {
                                let mut raw = [0u8; 7];
                                if s.read_exact(&mut raw).is_err() {
                                    break;
                                }
                                let (_, _, psid) = prev.unwrap();
                                (
                                    u32::from_be_bytes([0, raw[3], raw[4], raw[5]]) as usize,
                                    raw[6],
                                    psid,
                                )
                            }
                            2 => {
                                let mut raw = [0u8; 3];
                                if s.read_exact(&mut raw).is_err() {
                                    break;
                                }
                                prev.unwrap()
                            }
                            _ => prev.unwrap(),
                        };
                        headers.insert(csid, (len, mtype, sid));
                        let mut payload = Vec::with_capacity(len);
                        while payload.len() < len {
                            if !payload.is_empty() && read_basic(&mut s).is_none() {
                                break;
                            }
                            let want = (len - payload.len()).min(chunk_size);
                            let mut part = vec![0u8; want];
                            if s.read_exact(&mut part).is_err() {
                                break;
                            }
                            payload.extend_from_slice(&part);
                        }
                        match mtype {
                            0x01 if payload.len() >= 4 => {
                                chunk_size = (u32::from_be_bytes([
                                    payload[0], payload[1], payload[2], payload[3],
                                ]) & 0x7FFF_FFFF)
                                    as usize;
                            }
                            0x14 => {
                                if payload.windows(7).any(|w| w == b"connect") {
                                    let mut rep = Vec::new();
                                    rep.extend_from_slice(&[0x02, 0x00, 0x07]);
                                    rep.extend_from_slice(b"_result");
                                    rep.push(0x00);
                                    rep.extend_from_slice(&1.0f64.to_be_bytes());
                                    rep.push(0x05);
                                    rep.push(0x05);
                                    send_reply(&mut s, 3, 0, &rep);
                                } else if payload.windows(12).any(|w| w == b"createStream") {
                                    let mut rep = Vec::new();
                                    rep.extend_from_slice(&[0x02, 0x00, 0x07]);
                                    rep.extend_from_slice(b"_result");
                                    rep.push(0x00);
                                    rep.extend_from_slice(&2.0f64.to_be_bytes());
                                    rep.push(0x05);
                                    rep.push(0x00);
                                    rep.extend_from_slice(&1.0f64.to_be_bytes());
                                    send_reply(&mut s, 3, 0, &rep);
                                } else if payload.windows(7).any(|w| w == b"publish") {
                                    let mut rep = Vec::new();
                                    rep.extend_from_slice(&[0x02, 0x00, 0x08]);
                                    rep.extend_from_slice(b"onStatus");
                                    rep.push(0x00);
                                    rep.extend_from_slice(&0.0f64.to_be_bytes());
                                    rep.push(0x05);
                                    rep.push(0x05);
                                    send_reply(&mut s, 5, 1, &rep);
                                }
                            }
                            0x09 => {
                                video_count += 1;
                                if drop_after_video.is_some_and(|limit| video_count >= limit) {
                                    let _ = s.shutdown(std::net::Shutdown::Both);
                                    drop(s);
                                    break;
                                }
                            }
                            _ => {}
                        }
                    }
                    video_count
                });
                (port, handle)
            };

        // Primary drops after receiving sequence header + 1 keyframe (2 video messages).
        let (primary_port, primary_srv) = spawn_rtmp(Some(2));
        let (backup_port, backup_srv) = spawn_rtmp(None);

        let primary_ep =
            Endpoint::parse(&format!("rtmp://127.0.0.1:{primary_port}/live/primary_key")).unwrap();
        let backup_ep =
            Endpoint::parse(&format!("rtmp://127.0.0.1:{backup_port}/live/backup_key")).unwrap();

        let mut sink = RtmpStreamSink::connect_with_failover(
            &primary_ep,
            Some(&backup_ep),
            FailoverPolicy::default(),
            FailoverRecord::default(),
            StreamTracks::BOTH,
            RtmpStreamMetadata::default(),
            RtmpAudioMode::AacLc,
            1,
            Duration::from_secs(5),
        )
        .unwrap();
        assert_eq!(sink.active_endpoint(), FailoverEndpoint::Primary);

        // Send AVCC config + initial keyframe to established primary.
        let avcc = vec![
            1, 0x42, 0xE0, 0x1F, 0xFF, 0xE1, 0, 4, 0x67, 0x42, 0xE0, 0x1F, 1, 0, 2, 0x68, 0xCE,
        ];
        sink.write_packet(&Packet {
            kind: PacketKind::Config,
            pts_ms: 0,
            bytes: avcc,
        })
        .unwrap();
        sink.write_packet(&Packet {
            kind: PacketKind::KeyFrame,
            pts_ms: 0,
            bytes: vec![0, 0, 0, 4, 0x65, 0x88, 0x84, 0x21],
        })
        .unwrap();

        // Wait until primary server has closed the socket mid-stream.
        let primary_videos = primary_srv.join().unwrap();
        assert_eq!(
            primary_videos, 2,
            "primary took config + first keyframe before dropping"
        );

        // Keep streaming packets until TCP write detects the closed primary socket
        // and triggers mid-stream automatic failover to backup!
        let mut switched = false;
        for step in 1..=64u64 {
            let pkt = Packet {
                kind: if sink.wants_keyframe() || step % 4 == 0 {
                    PacketKind::KeyFrame
                } else {
                    PacketKind::DeltaFrame
                },
                pts_ms: step * 33,
                // Large enough payload to force OS TCP send error promptly after peer close.
                bytes: vec![0x41; 64 * 1024],
            };
            let _ = sink.write_packet(&pkt);
            if sink.active_endpoint() == FailoverEndpoint::Backup && sink.is_connected() {
                switched = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            switched,
            "established RTMP sink must fail over to backup mid-stream"
        );
        assert_eq!(sink.failover_record().failovers, 1);

        // Send a fresh keyframe + delta frame on the backup endpoint (simulating
        // EncodedStreamSink responding to wants_keyframe()).
        sink.write_packet(&Packet {
            kind: PacketKind::KeyFrame,
            pts_ms: 3_000,
            bytes: vec![0, 0, 0, 4, 0x65, 0x88, 0x84, 0x21],
        })
        .unwrap();
        sink.write_packet(&Packet {
            kind: PacketKind::DeltaFrame,
            pts_ms: 3_033,
            bytes: vec![0, 0, 0, 4, 0x41, 0x9A, 0x22, 0x11],
        })
        .unwrap();
        sink.finish().unwrap();

        let backup_videos = backup_srv.join().unwrap();
        assert!(
            backup_videos >= 3,
            "backup RTMP server must receive replayed AVCC config + keyframe + delta (got {backup_videos})"
        );
    }

    #[test]
    fn established_srt_stream_sink_switches_to_backup_mid_stream_on_primary_drop() {
        let _lock = crate::overrides::test_env_lock();
        let _settings = SrtTestSettings::isolate();

        let reserve_udp = || -> SocketAddr {
            let s = UdpSocket::bind("127.0.0.1:0").unwrap();
            let a = s.local_addr().unwrap();
            drop(s);
            a
        };
        let primary_addr = reserve_udp();
        let backup_addr = reserve_udp();

        // Short peer idle timeout so dropping the primary SRT listener is
        // detected deterministically mid-stream without long sleeps.
        let srt_cfg = crate::transport_srt::TransportConfig::new(
            120,
            500,
            SRT_MTU + 16,
            0,
            crate::transport_srt::FecMatrix::new(2, 2).unwrap(),
            256,
        )
        .unwrap();

        // Primary listener receives 2 packets (config + keyframe), then drops its socket!
        let p_cfg = srt_cfg.clone();
        let primary_srv = std::thread::spawn(move || {
            let mut link = crate::stream::LiveLink::open(
                crate::transport_srt::PeerRole::Listener,
                primary_addr,
                None,
                "primary-srt-phrase",
                p_cfg,
                Duration::from_secs(10),
            )
            .unwrap();
            let mut got = 0usize;
            let deadline = Instant::now() + Duration::from_secs(10);
            while got < 2 && Instant::now() < deadline {
                if let Ok(pkts) = link.receive(Duration::from_millis(20)) {
                    got += pkts.len();
                }
            }
            got
        });

        // Backup listener waits for failover and captures config + keyframe + delta!
        let b_cfg = crate::transport_srt::TransportConfig::new(
            120,
            15_000,
            SRT_MTU + 16,
            0,
            crate::transport_srt::FecMatrix::new(2, 2).unwrap(),
            256,
        )
        .unwrap();
        let backup_srv = std::thread::spawn(move || {
            let mut link = crate::stream::LiveLink::open(
                crate::transport_srt::PeerRole::Listener,
                backup_addr,
                None,
                "backup-srt-phrase",
                b_cfg,
                Duration::from_secs(15),
            )
            .unwrap();
            let mut packets = Vec::new();
            let deadline = Instant::now() + Duration::from_secs(10);
            while packets.len() < 3 && Instant::now() < deadline {
                if let Ok(pkts) = link.receive(Duration::from_millis(25)) {
                    packets.extend(pkts);
                }
            }
            packets
        });

        let wait_bound = |addr: SocketAddr| {
            let deadline = Instant::now() + Duration::from_secs(10);
            while UdpSocket::bind(addr).is_ok() {
                assert!(
                    Instant::now() < deadline,
                    "SRT listener did not bind {addr}"
                );
                std::thread::sleep(Duration::from_millis(2));
            }
        };
        wait_bound(primary_addr);
        wait_bound(backup_addr);

        // Configure tight SRT timeout (500 ms) via settings so peer_is_idle fires promptly.
        let _ = crate::engine_cli::settings_command(&[
            "--settings-set".to_string(),
            "srt.timeout_ms=500".to_string(),
        ]);

        let primary_ep = Endpoint::parse(&format!("srt://{primary_addr}")).unwrap();
        let backup_ep = Endpoint::parse(&format!("srt://{backup_addr}")).unwrap();

        let mut sink = SrtStreamSink::connect_with_failover(
            &primary_ep,
            "primary-srt-phrase",
            Some((&backup_ep, "backup-srt-phrase")),
            FailoverPolicy::default(),
            FailoverRecord::default(),
            StreamTracks::BOTH,
            Duration::from_secs(10),
        )
        .unwrap();
        assert_eq!(sink.active_endpoint(), FailoverEndpoint::Primary);

        // Stream config + first keyframe onto established primary SRT link.
        sink.write_packet(&Packet {
            kind: PacketKind::Config,
            pts_ms: 0,
            bytes: vec![1, 0x42, 0xE0, 0x1F, 0xFF, 0xE1, 0, 2, 0x67, 0x42],
        })
        .unwrap();
        sink.write_packet(&Packet {
            kind: PacketKind::KeyFrame,
            pts_ms: 0,
            bytes: vec![0, 0, 0, 1, 0x65, 0x88, 0x84],
        })
        .unwrap();

        // Primary listener closes mid-stream!
        assert_eq!(primary_srv.join().unwrap(), 2);

        // Wait past peer_is_idle window (500 ms) or ICMP reset, then keep streaming;
        // SrtStreamSink switches automatically to backup mid-stream!
        let mut switched = false;
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut seq = 1u64;
        while Instant::now() < deadline {
            let pkt = Packet {
                kind: if sink.wants_keyframe() {
                    PacketKind::KeyFrame
                } else {
                    PacketKind::DeltaFrame
                },
                pts_ms: seq * 33,
                bytes: vec![0, 0, 0, 1, 0x41, seq as u8],
            };
            let _ = sink.write_packet(&pkt);
            if sink.active_endpoint() == FailoverEndpoint::Backup && sink.is_connected() {
                switched = true;
                break;
            }
            seq += 1;
            std::thread::sleep(Duration::from_millis(40));
        }
        assert!(
            switched,
            "established SRT sink must fail over to backup mid-stream"
        );
        assert_eq!(sink.failover_record().failovers, 1);

        // Now send a keyframe (fulfilling wants_keyframe) and a delta frame on backup!
        sink.write_packet(&Packet {
            kind: PacketKind::KeyFrame,
            pts_ms: 1_000,
            bytes: vec![0, 0, 0, 1, 0x65, 0xAA, 0xBB],
        })
        .unwrap();
        sink.write_packet(&Packet {
            kind: PacketKind::DeltaFrame,
            pts_ms: 1_033,
            bytes: vec![0, 0, 0, 1, 0x41, 0xCC, 0xDD],
        })
        .unwrap();
        sink.finish().unwrap();

        let backup_packets = backup_srv.join().unwrap();
        assert!(
            backup_packets.len() >= 3,
            "backup SRT listener must receive replayed config + keyframe + delta (got {})",
            backup_packets.len()
        );
        assert_eq!(backup_packets[0].kind, 0, "backup opens with config packet");
        assert_eq!(backup_packets[1].kind, 1, "backup follows with keyframe");
    }
}
