//! Pure-Rust WebRTC WHIP (RFC 9725) ingest and WHEP (`draft-ietf-wish-whep`)
//! viewer + egress subsystem for Studio live sources.
//!
//! Two distinct standards are implemented cleanly without conflation:
//!
//! 1. **WHEP Studio Viewer Client (`draft-ietf-wish-whep`, WebRTC-HTTP Egress
//!    Protocol)** — [`WhepClientSession`] connects to any standards-compliant
//!    WHEP server URL (`whep://`, `wheps://`, `http://`, `https://`), sends an
//!    `a=recvonly` SDP offer (`POST <url>`), verifies `201 Created` + `Location`
//!    + `ETag`, runs ICE/STUN connectivity checks and DTLS 1.2 (`a=setup:passive`
//!    or `a=setup:active` with mandatory SHA-256 fingerprint verification),
//!    decrypts bundled SRTP H.264 video + Opus/PCMU audio, sends RFC 4585
//!    NACK/PLI/FIR and RFC 3550 RR feedback, feeds Studio [`Frame`] +
//!    [`AudioChunk`] streams, and tears down cleanly via `DELETE <Location>`.
//! 2. **WHIP Ingest Server (RFC 9725, WebRTC-HTTP Ingestion Protocol)** and
//!    **WHEP Egress Server (`draft-ietf-wish-whep`)** — [`WhepEndpoint`] serves:
//!    - `POST /whip/<resource>` (`a=sendonly`/`a=sendrecv` offer -> `201 Created`
//!      RFC 3264 §6 `a=recvonly` answer + `Location` + `ETag`), `PATCH` trickle
//!      ICE, `DELETE` teardown, and `GET` status; incoming H.264 + Opus/PCMU
//!      media feeds Studio AND fans out to attached WHEP egress viewers.
//!    - `POST /whep/<resource>` (`a=recvonly`/`a=sendrecv` viewer offer OR empty
//!      `POST` server-offer -> `201 Created` RFC 3264 §6 `a=sendonly` answer/offer
//!      + `Location: /whep/<resource>/viewers/<id>` + `ETag`), `PATCH` answer /
//!      trickle ICE, `DELETE` teardown, and `GET` status; streams live H.264 +
//!      Opus/PCMU media out to viewers with per-viewer DTLS/SRTP, NACK resend
//!      ring, and PLI/FIR handling.
//!
//! Zero `unsafe` code, zero external binaries, zero third-party WebRTC SDKs.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::super::analysis::AudioChunk;
use super::super::frame::{Frame, R};
use super::super::upscale;
use super::sources::FrameSource;
use super::webrtc::*;
use super::whip::{
    build_rtcp_sender_report, is_rtcp_packet, packetize_h264_rtp, parse_rtcp_compound,
};
use crate::media_pipeline::color::yuv420p_to_rgb24;
use crate::media_pipeline::h264::BaselineH264Decoder;
use crate::media_pipeline::opus_celt::OpusCeltDecoder;

/// The default local endpoint name used when no `name` is supplied.
pub const DEFAULT_ENDPOINT: &str = "default";

/// Largest HTTP request body accepted by the signaling listener (64 KiB).
const MAX_SDP_BYTES: usize = 64 * 1024;

/// Maximum concurrent HTTP signaling connections handled simultaneously.
const MAX_SIGNALING_CONNECTIONS: usize = 64;

/// Largest number of decoded video frames kept for a consumer in Standard mode.
const DEFAULT_FRAME_QUEUE: usize = 8;

/// Largest number of decoded audio chunks kept for a consumer in Standard mode.
const DEFAULT_AUDIO_QUEUE: usize = 64;

/// Reordering buffer packet capacity in Standard mode.
const DEFAULT_JITTER_PACKETS: usize = 512;

/// Reordering buffer packet capacity in YOLO mode.
const YOLO_JITTER_PACKETS: usize = 16 * 1024;

/// Maximum delay waiting for an out-of-order packet before requesting NACK.
const DEFAULT_JITTER_DELAY: Duration = Duration::from_millis(120);

/// Handshake timeout for DTLS sessions.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(20);

/// Retransmission ring capacity for WHEP egress viewers (RFC 4585 NACK).
const EGRESS_RTX_RING: usize = 512;

const CORS_HEADERS: &[(&str, &str)] = &[
    ("Access-Control-Allow-Origin", "*"),
    (
        "Access-Control-Allow-Methods",
        "POST, PATCH, DELETE, GET, OPTIONS",
    ),
    (
        "Access-Control-Allow-Headers",
        "Authorization, Content-Type, If-Match, Accept",
    ),
    (
        "Access-Control-Expose-Headers",
        "Location, ETag, Link, Accept-Patch",
    ),
    (
        "Accept-Patch",
        "application/trickle-ice-sdpfrag, application/sdp",
    ),
];

// ============================================================================
// 1. RFC 3264 SDP parsing and offer/answer generation
// ============================================================================

/// Media direction attribute in an SDP `m=` section (RFC 3264 §5.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SdpDirection {
    SendOnly,
    RecvOnly,
    #[default]
    SendRecv,
    Inactive,
}

/// Supported WebRTC audio receive/egress codecs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WhepAudioCodec {
    Opus,
    Pcmu,
}

/// One parsed `m=` section of an SDP offer or answer.
#[derive(Clone, Debug, Default)]
pub struct SdpMediaSection {
    /// Media type token (`"video"`, `"audio"`, `"application"`, ...).
    pub kind: String,
    /// Offered/answered port (`0` means rejected per RFC 3264 §6).
    pub port: u16,
    /// Transport protocol (e.g. `UDP/TLS/RTP/SAVPF`).
    pub proto: String,
    /// Format/payload-type tokens from the `m=` line in preference order.
    pub fmts: Vec<String>,
    /// `a=mid:<value>` identifier if present.
    pub mid: Option<String>,
    /// Direction attribute (`sendonly`, `recvonly`, `sendrecv`, `inactive`).
    pub direction: SdpDirection,
    /// `a=rtpmap:<pt> <encoding/clock[/params]>` entries.
    pub rtpmap: Vec<(u8, String)>,
    /// `a=fmtp:<pt> <params>` entries.
    pub fmtp: HashMap<u8, String>,
    /// Media-level `a=ice-ufrag`, if set.
    pub ice_ufrag: Option<String>,
    /// Media-level `a=ice-pwd`, if set.
    pub ice_pwd: Option<String>,
    /// Media-level normalized SHA-256 fingerprint, if set.
    pub fingerprint: Option<String>,
    /// Media-level `a=setup:` value, if set.
    pub setup: Option<String>,
}

/// Parsed SDP offer or answer for WHIP (RFC 9725) and WHEP (`draft-ietf-wish-whep`).
#[derive(Clone, Debug, Default)]
pub struct WhepOffer {
    /// Remote ICE username fragment.
    pub ice_ufrag: String,
    /// Remote ICE password.
    pub ice_pwd: String,
    /// Remote DTLS SHA-256 certificate fingerprint (upper-case hex without separators).
    pub fingerprint: String,
    /// Remote DTLS role (`active`, `passive`, or `actpass`).
    pub setup: String,
    /// First offered/answered video codec (`a=rtpmap` value, lower-case).
    pub video_codec: Option<String>,
    /// First offered/answered audio codec (`a=rtpmap` value, lower-case).
    pub audio_codec: Option<String>,
    /// All `m=` sections in exact wire order (RFC 3264 §6).
    pub media: Vec<SdpMediaSection>,
    /// Candidate UDP socket addresses advertised in `a=candidate:` lines.
    pub candidates: Vec<SocketAddr>,
    /// Connection IPv4/IPv6 address from `c=IN ...`.
    pub connection_ip: Option<String>,
}

/// Negotiated payload types and codecs between offer and answer.
#[derive(Clone, Copy, Debug)]
pub struct NegotiatedMedia {
    pub video_pt: Option<u8>,
    pub audio_pt: Option<u8>,
    pub audio_codec: Option<WhepAudioCodec>,
}

impl WhepOffer {
    /// Whether any active `m=` section sends media from the remote peer.
    pub fn remote_sends(&self) -> bool {
        self.media.iter().any(|m| {
            m.port != 0 && matches!(m.direction, SdpDirection::SendOnly | SdpDirection::SendRecv)
        })
    }

    /// Whether any active `m=` section receives media at the remote peer.
    pub fn remote_receives(&self) -> bool {
        self.media.iter().any(|m| {
            m.port != 0 && matches!(m.direction, SdpDirection::RecvOnly | SdpDirection::SendRecv)
        })
    }

    /// Resolve the remote UDP media address from ICE candidates or `c=` + `m=`.
    pub fn resolve_media_addr(&self, fallback_host: &str) -> R<SocketAddr> {
        if let Some(sa) = self.candidates.iter().find(|a| a.is_ipv4()).copied() {
            return Ok(sa);
        }
        if let Some(sa) = self.candidates.first().copied() {
            return Ok(sa);
        }
        let port = self
            .media
            .iter()
            .find_map(|m| (m.port > 0 && m.port != 9).then_some(m.port))
            .ok_or("SDP description contains no UDP ICE candidate or media port")?;
        let host = self.connection_ip.as_deref().unwrap_or(fallback_host);
        (host, port)
            .to_socket_addrs()
            .map_err(|e| format!("Could not resolve WebRTC media address {host}:{port}: {e}"))?
            .next()
            .ok_or_else(|| "WebRTC media address resolved to nothing".to_string())
    }

    /// Determine the negotiated H.264 video PT and Opus/PCMU audio PT from this SDP.
    pub fn negotiated_media(&self) -> NegotiatedMedia {
        let mut video_pt = None;
        let mut audio_pt = None;
        let mut audio_codec = None;
        for m in &self.media {
            if m.port == 0 || m.direction == SdpDirection::Inactive {
                continue;
            }
            if m.kind == "video" && video_pt.is_none() {
                video_pt = pick_h264_pt(m);
            } else if m.kind == "audio" && audio_pt.is_none() {
                if let Some((pt, codec)) = pick_audio_pt(m) {
                    audio_pt = Some(pt);
                    audio_codec = Some(codec);
                }
            }
        }
        NegotiatedMedia {
            video_pt,
            audio_pt,
            audio_codec,
        }
    }
}

/// Normalise a WebRTC fingerprint to upper-case hex without separators.
fn normalize_fingerprint(value: &str) -> String {
    value
        .chars()
        .filter(|c| c.is_ascii_hexdigit())
        .collect::<String>()
        .to_ascii_uppercase()
}

/// Select an offered H.264 payload type from a `video` `m=` section, honoring
/// offered format order.
fn pick_h264_pt(section: &SdpMediaSection) -> Option<u8> {
    for fmt in &section.fmts {
        if let Ok(pt) = fmt.parse::<u8>() {
            if section
                .rtpmap
                .iter()
                .any(|(map_pt, codec)| *map_pt == pt && codec.starts_with("h264/"))
            {
                return Some(pt);
            }
        }
    }
    section
        .rtpmap
        .iter()
        .find(|(_, codec)| codec.starts_with("h264/"))
        .map(|(pt, _)| *pt)
}

/// Select an offered Opus (48 kHz preferred) or PCMU (8 kHz fallback) payload type.
fn pick_audio_pt(section: &SdpMediaSection) -> Option<(u8, WhepAudioCodec)> {
    // Prefer Opus 48 kHz.
    for fmt in &section.fmts {
        if let Ok(pt) = fmt.parse::<u8>() {
            if section
                .rtpmap
                .iter()
                .any(|(map_pt, codec)| *map_pt == pt && codec.starts_with("opus/48000"))
            {
                return Some((pt, WhepAudioCodec::Opus));
            }
        }
    }
    // Fallback to G.711 μ-law (PCMU, static PT 0 or explicit rtpmap).
    for fmt in &section.fmts {
        if let Ok(pt) = fmt.parse::<u8>() {
            if pt == 0
                || section
                    .rtpmap
                    .iter()
                    .any(|(map_pt, codec)| *map_pt == pt && codec.starts_with("pcmu/"))
            {
                return Some((pt, WhepAudioCodec::Pcmu));
            }
        }
    }
    None
}

/// Parse an SDP description (offer or answer) without imposing a DTLS role
/// restriction.
pub fn parse_sdp_description(sdp: &str) -> R<WhepOffer> {
    let mut offer = WhepOffer::default();
    let mut session_dir = SdpDirection::SendRecv;
    let mut current: Option<SdpMediaSection> = None;

    for raw in sdp.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("m=") {
            if let Some(prev) = current.take() {
                offer.media.push(prev);
            }
            let mut parts = rest.split_whitespace();
            let kind = parts.next().unwrap_or("").to_ascii_lowercase();
            let port = parts
                .next()
                .and_then(|p| p.parse::<u16>().ok())
                .unwrap_or(0);
            let proto = parts.next().unwrap_or("UDP/TLS/RTP/SAVPF").to_string();
            let fmts: Vec<String> = parts.map(str::to_string).collect();
            current = Some(SdpMediaSection {
                kind,
                port,
                proto,
                fmts,
                direction: session_dir,
                ..SdpMediaSection::default()
            });
            continue;
        }
        if let Some(rest) = line.strip_prefix("c=IN IP4 ") {
            let ip = rest.split('/').next().unwrap_or("").trim();
            if !ip.is_empty() && ip != "0.0.0.0" && offer.connection_ip.is_none() {
                offer.connection_ip = Some(ip.to_string());
            }
        } else if let Some(rest) = line.strip_prefix("c=IN IP6 ") {
            let ip = rest.split('/').next().unwrap_or("").trim();
            if !ip.is_empty() && ip != "::" && offer.connection_ip.is_none() {
                offer.connection_ip = Some(ip.to_string());
            }
        } else if let Some(v) = line.strip_prefix("a=ice-ufrag:") {
            let val = v.trim().to_string();
            if let Some(sec) = current.as_mut() {
                sec.ice_ufrag = Some(val.clone());
            }
            if offer.ice_ufrag.is_empty() {
                offer.ice_ufrag = val;
            }
        } else if let Some(v) = line.strip_prefix("a=ice-pwd:") {
            let val = v.trim().to_string();
            if let Some(sec) = current.as_mut() {
                sec.ice_pwd = Some(val.clone());
            }
            if offer.ice_pwd.is_empty() {
                offer.ice_pwd = val;
            }
        } else if let Some(v) = line.strip_prefix("a=fingerprint:") {
            let mut parts = v.split_whitespace();
            let algo = parts.next().unwrap_or("").to_ascii_lowercase();
            let value = parts.next().unwrap_or("");
            if algo == "sha-256" {
                let norm = normalize_fingerprint(value);
                if let Some(sec) = current.as_mut() {
                    sec.fingerprint = Some(norm.clone());
                }
                if offer.fingerprint.is_empty() {
                    offer.fingerprint = norm;
                }
            }
        } else if let Some(v) = line.strip_prefix("a=setup:") {
            let val = v.trim().to_ascii_lowercase();
            if let Some(sec) = current.as_mut() {
                sec.setup = Some(val.clone());
            }
            if offer.setup.is_empty() {
                offer.setup = val;
            }
        } else if let Some(v) = line.strip_prefix("a=mid:") {
            if let Some(sec) = current.as_mut() {
                sec.mid = Some(v.trim().to_string());
            }
        } else if line == "a=sendonly" {
            if let Some(sec) = current.as_mut() {
                sec.direction = SdpDirection::SendOnly;
            } else {
                session_dir = SdpDirection::SendOnly;
            }
        } else if line == "a=recvonly" {
            if let Some(sec) = current.as_mut() {
                sec.direction = SdpDirection::RecvOnly;
            } else {
                session_dir = SdpDirection::RecvOnly;
            }
        } else if line == "a=sendrecv" {
            if let Some(sec) = current.as_mut() {
                sec.direction = SdpDirection::SendRecv;
            } else {
                session_dir = SdpDirection::SendRecv;
            }
        } else if line == "a=inactive" {
            if let Some(sec) = current.as_mut() {
                sec.direction = SdpDirection::Inactive;
            } else {
                session_dir = SdpDirection::Inactive;
            }
        } else if let Some(v) = line.strip_prefix("a=rtpmap:") {
            let mut parts = v.split_whitespace();
            let (pt, codec) = match (
                parts.next().and_then(|p| p.parse::<u8>().ok()),
                parts.next(),
            ) {
                (Some(pt), Some(codec)) => (pt, codec.to_ascii_lowercase()),
                _ => continue,
            };
            if let Some(sec) = current.as_mut() {
                if sec.kind == "video" && offer.video_codec.is_none() {
                    offer.video_codec = Some(codec.clone());
                } else if sec.kind == "audio" && offer.audio_codec.is_none() {
                    offer.audio_codec = Some(codec.clone());
                }
                sec.rtpmap.push((pt, codec));
            }
        } else if let Some(v) = line.strip_prefix("a=fmtp:") {
            if let Some((pt_s, params)) = v.split_once(' ') {
                if let Ok(pt) = pt_s.trim().parse::<u8>() {
                    if let Some(sec) = current.as_mut() {
                        sec.fmtp.insert(pt, params.trim().to_string());
                    }
                }
            }
        } else if let Some(v) = line.strip_prefix("a=candidate:") {
            let tokens: Vec<&str> = v.split_whitespace().collect();
            if tokens.len() >= 6 && tokens[2].eq_ignore_ascii_case("udp") {
                if let Ok(port) = tokens[5].parse::<u16>() {
                    if let Ok(ip) = tokens[4].parse::<IpAddr>() {
                        offer.candidates.push(SocketAddr::new(ip, port));
                    } else if let Ok(mut resolved) = (tokens[4], port).to_socket_addrs() {
                        if let Some(sa) = resolved.next() {
                            offer.candidates.push(sa);
                        }
                    }
                }
            }
        }
    }
    if let Some(last) = current.take() {
        offer.media.push(last);
    }

    if offer.ice_ufrag.is_empty() || offer.ice_pwd.is_empty() {
        return Err("SDP description is missing its ICE credentials".into());
    }
    if offer.fingerprint.is_empty() {
        return Err("SDP description is missing its DTLS SHA-256 certificate fingerprint".into());
    }
    if offer.media.is_empty() {
        return Err("SDP description contains no media (m=) sections".into());
    }
    Ok(offer)
}

/// Parse an SDP offer received by a local DTLS-server endpoint (`/whip/<resource>`
/// or `/whep/<resource>`), enforcing that the peer can act as the DTLS client.
pub fn parse_whep_offer(sdp: &str) -> R<WhepOffer> {
    let offer = parse_sdp_description(sdp)?;
    if offer.setup == "passive" {
        return Err("SDP offer asks the local DTLS server endpoint to be the DTLS client".into());
    }
    Ok(offer)
}

/// Build an RFC 3264 §6 compliant SDP answer matching the offer's exact `m=`
/// count, `mid`s, order, and offered payload types.
pub fn build_sdp_answer_for_direction(
    offer: &WhepOffer,
    answer_dir: SdpDirection,
    local_ufrag: &str,
    local_pwd: &str,
    fingerprint: &str,
    udp_port: u16,
    host: &str,
) -> (String, NegotiatedMedia) {
    let dir_attr = match answer_dir {
        SdpDirection::RecvOnly => "a=recvonly",
        SdpDirection::SendOnly => "a=sendonly",
        SdpDirection::SendRecv => "a=sendrecv",
        SdpDirection::Inactive => "a=inactive",
    };

    let mut accepted_mids: Vec<String> = Vec::new();
    let mut media_blocks: Vec<String> = Vec::with_capacity(offer.media.len());
    let mut negotiated = NegotiatedMedia {
        video_pt: None,
        audio_pt: None,
        audio_codec: None,
    };

    for (idx, sec) in offer.media.iter().enumerate() {
        let mid = sec.mid.clone().unwrap_or_else(|| idx.to_string());
        let mut block = String::with_capacity(384);
        let rejected = sec.port == 0 || sec.direction == SdpDirection::Inactive;

        if !rejected && sec.kind == "video" && negotiated.video_pt.is_none() {
            if let Some(pt) = pick_h264_pt(sec) {
                negotiated.video_pt = Some(pt);
                accepted_mids.push(mid.clone());
                block.push_str(&format!("m=video {udp_port} UDP/TLS/RTP/SAVPF {pt}\r\n"));
                block.push_str(&format!("c=IN IP4 {host}\r\n"));
                block.push_str(&format!("a=mid:{mid}\r\n"));
                block.push_str(&format!("{dir_attr}\r\n"));
                block.push_str("a=rtcp-mux\r\n");
                block.push_str(&format!(
                    "a=candidate:1 1 udp 2122260223 {host} {udp_port} typ host\r\n"
                ));
                block.push_str(&format!("a=rtpmap:{pt} H264/90000\r\n"));
                let fmtp = sec.fmtp.get(&pt).map(String::as_str).unwrap_or(
                    "level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e01f",
                );
                block.push_str(&format!("a=fmtp:{pt} {fmtp}\r\n"));
                block.push_str(&format!("a=rtcp-fb:{pt} nack\r\n"));
                block.push_str(&format!("a=rtcp-fb:{pt} nack pli\r\n"));
                block.push_str(&format!("a=rtcp-fb:{pt} ccm fir\r\n"));
                media_blocks.push(block);
                continue;
            }
        } else if !rejected && sec.kind == "audio" && negotiated.audio_pt.is_none() {
            if let Some((pt, codec)) = pick_audio_pt(sec) {
                negotiated.audio_pt = Some(pt);
                negotiated.audio_codec = Some(codec);
                accepted_mids.push(mid.clone());
                block.push_str(&format!("m=audio {udp_port} UDP/TLS/RTP/SAVPF {pt}\r\n"));
                block.push_str(&format!("c=IN IP4 {host}\r\n"));
                block.push_str(&format!("a=mid:{mid}\r\n"));
                block.push_str(&format!("{dir_attr}\r\n"));
                block.push_str("a=rtcp-mux\r\n");
                block.push_str(&format!(
                    "a=candidate:1 1 udp 2122260223 {host} {udp_port} typ host\r\n"
                ));
                match codec {
                    WhepAudioCodec::Opus => {
                        block.push_str(&format!("a=rtpmap:{pt} opus/48000/2\r\n"));
                        block.push_str(&format!(
                            "a=fmtp:{pt} minptime=10;useinbandfec=1;stereo=1\r\n"
                        ));
                    }
                    WhepAudioCodec::Pcmu => {
                        block.push_str(&format!("a=rtpmap:{pt} PCMU/8000\r\n"));
                    }
                }
                media_blocks.push(block);
                continue;
            }
        }

        // RFC 3264 §6: reject unsupported or duplicate media sections with port 0
        // while keeping the exact number and order of `m=` lines.
        let fallback_fmt = sec.fmts.first().map(String::as_str).unwrap_or("0");
        let proto = if sec.proto.is_empty() {
            "UDP/TLS/RTP/SAVPF"
        } else {
            sec.proto.as_str()
        };
        block.push_str(&format!("m={} 0 {proto} {fallback_fmt}\r\n", sec.kind));
        block.push_str(&format!("c=IN IP4 {host}\r\n"));
        block.push_str(&format!("a=mid:{mid}\r\n"));
        block.push_str("a=inactive\r\n");
        media_blocks.push(block);
    }

    let mut sdp = String::with_capacity(1024);
    sdp.push_str("v=0\r\n");
    sdp.push_str("o=- 0 0 IN IP4 127.0.0.1\r\n");
    sdp.push_str("s=-\r\n");
    sdp.push_str("t=0 0\r\n");
    if !accepted_mids.is_empty() {
        sdp.push_str(&format!("a=group:BUNDLE {}\r\n", accepted_mids.join(" ")));
    }
    sdp.push_str(&format!("a=ice-ufrag:{local_ufrag}\r\n"));
    sdp.push_str(&format!("a=ice-pwd:{local_pwd}\r\n"));
    sdp.push_str(&format!("a=fingerprint:sha-256 {fingerprint}\r\n"));
    sdp.push_str("a=setup:passive\r\n");
    sdp.push_str("a=ice-options:trickle\r\n");
    sdp.push_str(&format!("c=IN IP4 {host}\r\n"));
    for block in media_blocks {
        sdp.push_str(&block);
    }
    (sdp, negotiated)
}

/// Build an RFC 3264 §6 receive-only SDP answer for an RFC 9725 WHIP publisher.
pub fn build_whep_sdp_answer(
    offer: &WhepOffer,
    local_ufrag: &str,
    local_pwd: &str,
    fingerprint: &str,
    udp_port: u16,
    host: &str,
) -> String {
    build_sdp_answer_for_direction(
        offer,
        SdpDirection::RecvOnly,
        local_ufrag,
        local_pwd,
        fingerprint,
        udp_port,
        host,
    )
    .0
}

/// Build a `draft-ietf-wish-whep` client `a=recvonly` SDP offer for subscribing
/// to a remote WHEP server (LiveKit, MediaMTX, Janus, standard WHEP endpoints, or local egress).
pub fn build_whep_client_offer(
    local_ufrag: &str,
    local_pwd: &str,
    fingerprint: &str,
    udp_port: u16,
    host: &str,
) -> String {
    let mut sdp = String::with_capacity(1280);
    sdp.push_str("v=0\r\n");
    sdp.push_str("o=- 0 0 IN IP4 127.0.0.1\r\n");
    sdp.push_str("s=-\r\n");
    sdp.push_str("t=0 0\r\n");
    sdp.push_str("a=group:BUNDLE 0 1\r\n");
    sdp.push_str(&format!("a=ice-ufrag:{local_ufrag}\r\n"));
    sdp.push_str(&format!("a=ice-pwd:{local_pwd}\r\n"));
    sdp.push_str(&format!("a=fingerprint:sha-256 {fingerprint}\r\n"));
    sdp.push_str("a=setup:actpass\r\n");
    sdp.push_str("a=ice-options:trickle\r\n");
    sdp.push_str(&format!("c=IN IP4 {host}\r\n"));
    sdp.push_str(&format!("m=video {udp_port} UDP/TLS/RTP/SAVPF 96\r\n"));
    sdp.push_str(&format!("c=IN IP4 {host}\r\n"));
    sdp.push_str("a=mid:0\r\n");
    sdp.push_str("a=recvonly\r\n");
    sdp.push_str("a=rtcp-mux\r\n");
    sdp.push_str(&format!(
        "a=candidate:1 1 udp 2122260223 {host} {udp_port} typ host\r\n"
    ));
    sdp.push_str("a=rtpmap:96 H264/90000\r\n");
    sdp.push_str(
        "a=fmtp:96 level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e01f\r\n",
    );
    sdp.push_str("a=rtcp-fb:96 nack\r\n");
    sdp.push_str("a=rtcp-fb:96 nack pli\r\n");
    sdp.push_str("a=rtcp-fb:96 ccm fir\r\n");
    sdp.push_str(&format!("m=audio {udp_port} UDP/TLS/RTP/SAVPF 111 0\r\n"));
    sdp.push_str(&format!("c=IN IP4 {host}\r\n"));
    sdp.push_str("a=mid:1\r\n");
    sdp.push_str("a=recvonly\r\n");
    sdp.push_str("a=rtcp-mux\r\n");
    sdp.push_str(&format!(
        "a=candidate:1 1 udp 2122260223 {host} {udp_port} typ host\r\n"
    ));
    sdp.push_str("a=rtpmap:111 opus/48000/2\r\n");
    sdp.push_str("a=fmtp:111 minptime=10;useinbandfec=1;stereo=1\r\n");
    sdp.push_str("a=rtpmap:0 PCMU/8000\r\n");
    sdp
}

/// Build a `draft-ietf-wish-whep` §4.1 server `a=sendonly` SDP offer for empty
/// `POST /whep/<resource>` viewers.
pub fn build_whep_server_offer(
    local_ufrag: &str,
    local_pwd: &str,
    fingerprint: &str,
    udp_port: u16,
    host: &str,
) -> String {
    build_whep_client_offer(local_ufrag, local_pwd, fingerprint, udp_port, host)
        .replace("a=recvonly", "a=sendonly")
}

// ============================================================================
// 2. Unwrapped 64-bit RTP reordering buffer and RTP clock tracker
// ============================================================================

/// One received RTP packet waiting in the reordering buffer.
struct JitterPacket {
    arrival: Instant,
    timestamp: u32,
    payload: Vec<u8>,
    marker: bool,
}

/// A bounded reordering buffer keyed by unwrapped 48-bit/64-bit SRTP extended
/// sequence numbers, immune to 16-bit sequence wraparound and late-packet NACK
/// storms.
struct JitterBuffer {
    packets: BTreeMap<u64, JitterPacket>,
    next_seq: Option<u64>,
    capacity: usize,
}

impl JitterBuffer {
    fn new(capacity: usize) -> Self {
        Self {
            packets: BTreeMap::new(),
            next_seq: None,
            capacity: capacity.max(1),
        }
    }

    /// Accept a packet keyed by unwrapped extended sequence number `ext_seq`.
    fn insert(
        &mut self,
        ext_seq: u64,
        timestamp: u32,
        payload: Vec<u8>,
        marker: bool,
        now: Instant,
    ) {
        if let Some(next) = self.next_seq {
            // Discard stale/late packets that already missed the playout cursor.
            if ext_seq < next {
                return;
            }
        } else {
            self.next_seq = Some(ext_seq);
        }
        if self.packets.contains_key(&ext_seq) {
            return;
        }
        while self.packets.len() >= self.capacity {
            if let Some(&oldest) = self.packets.keys().next() {
                self.packets.remove(&oldest);
                if self.next_seq.is_some_and(|n| oldest >= n) {
                    self.next_seq = Some(oldest.saturating_add(1));
                }
            } else {
                break;
            }
        }
        self.packets.insert(
            ext_seq,
            JitterPacket {
                arrival: now,
                timestamp,
                payload,
                marker,
            },
        );
    }

    /// Take the next in-order packet, together with the 16-bit RTP sequence
    /// numbers lost before it (for RFC 4585 NACK).
    fn take(&mut self, now: Instant, max_delay: Duration) -> Option<(JitterPacket, Vec<u16>)> {
        let &head = self.packets.keys().next()?;
        let expected = self.next_seq.unwrap_or(head);
        if head <= expected {
            let packet = self.packets.remove(&head)?;
            self.next_seq = Some(head.saturating_add(1));
            return Some((packet, Vec::new()));
        }
        let waiting = self
            .packets
            .get(&head)
            .map(|p| now.duration_since(p.arrival) >= max_delay)
            .unwrap_or(false);
        if !waiting {
            return None;
        }
        let mut lost = Vec::new();
        let gap = head - expected;
        let report_count = gap.min(512);
        for offset in 0..report_count {
            lost.push(expected.wrapping_add(offset) as u16);
        }
        let packet = self.packets.remove(&head)?;
        self.next_seq = Some(head.saturating_add(1));
        Some((packet, lost))
    }
}

/// Exact RTP clock-to-milliseconds PTS accumulator supporting 32-bit wraparound
/// at any RTP clock rate (90 kHz for video, 48 kHz for Opus, 8 kHz for PCMU).
struct RtpClockTracker {
    clock_hz: u64,
    last_ts: Option<u32>,
    elapsed_ticks: u64,
}

impl RtpClockTracker {
    fn new(clock_hz: u64) -> Self {
        Self {
            clock_hz: clock_hz.max(1),
            last_ts: None,
            elapsed_ticks: 0,
        }
    }

    /// Advance the 64-bit tick clock from a wrapping 32-bit RTP timestamp and
    /// return the exact presentation timestamp in milliseconds.
    fn pts_ms(&mut self, rtp_ts: u32) -> u64 {
        let ticks = match self.last_ts {
            None => {
                self.last_ts = Some(rtp_ts);
                0
            }
            Some(prev) => {
                let delta = rtp_ts.wrapping_sub(prev) as i32;
                if delta >= 0 {
                    self.elapsed_ticks = self.elapsed_ticks.saturating_add(delta as u64);
                    self.last_ts = Some(rtp_ts);
                    self.elapsed_ticks
                } else {
                    self.elapsed_ticks
                        .saturating_sub(delta.unsigned_abs() as u64)
                }
            }
        };
        ticks.saturating_mul(1000) / self.clock_hz
    }
}

/// Per-SSRC RFC 3550 §A.3 + §A.8 reception statistics tracker for exact
/// Receiver Reports (interval `fraction_lost`, 24-bit `cumulative_lost`,
/// 32-bit extended highest sequence, interarrival `jitter`, and `LSR`/`DLSR`).
struct RtcpStreamTracker {
    clock_hz: u64,
    base_ext_seq: Option<u64>,
    max_ext_seq: u64,
    received: u32,
    expected_prior: u64,
    received_prior: u32,
    jitter: f64,
    last_transit: Option<i64>,
    start_instant: Instant,
    last_sr_lsr: u32,
    last_sr_arrival: Option<Instant>,
}

impl RtcpStreamTracker {
    fn new(clock_hz: u64) -> Self {
        Self {
            clock_hz: clock_hz.max(1),
            base_ext_seq: None,
            max_ext_seq: 0,
            received: 0,
            expected_prior: 0,
            received_prior: 0,
            jitter: 0.0,
            last_transit: None,
            start_instant: Instant::now(),
            last_sr_lsr: 0,
            last_sr_arrival: None,
        }
    }

    fn note_packet(&mut self, ext_seq: u64, rtp_ts: u32, arrival: Instant) {
        if self.base_ext_seq.is_none() {
            self.base_ext_seq = Some(ext_seq);
            self.max_ext_seq = ext_seq;
        } else if ext_seq > self.max_ext_seq {
            self.max_ext_seq = ext_seq;
        }
        self.received = self.received.wrapping_add(1);

        // RFC 3550 §A.8 interarrival jitter in RTP clock units.
        let arrival_ticks = ((arrival.duration_since(self.start_instant).as_nanos()
            * u128::from(self.clock_hz))
            / 1_000_000_000) as i64;
        let transit = arrival_ticks.wrapping_sub(i64::from(rtp_ts));
        if let Some(prev) = self.last_transit {
            let d = (transit.wrapping_sub(prev)).abs() as f64;
            self.jitter += (d - self.jitter) / 16.0;
        }
        self.last_transit = Some(transit);
    }

    fn note_sender_report(&mut self, lsr: u32, arrival: Instant) {
        self.last_sr_lsr = lsr;
        self.last_sr_arrival = Some(arrival);
    }

    /// Build RFC 3550 §6.4.2 RR metrics for this interval and advance priors.
    fn snapshot_rr(&mut self, now: Instant) -> Option<(u8, i32, u32, u32, u32, u32)> {
        let base = self.base_ext_seq?;
        let expected = self.max_ext_seq.saturating_sub(base).saturating_add(1);
        let cumulative_lost =
            (expected as i64 - i64::from(self.received)).clamp(-0x80_0000, 0x7F_FFFF) as i32;

        let expected_interval = expected.saturating_sub(self.expected_prior);
        self.expected_prior = expected;
        let received_interval = u64::from(self.received.wrapping_sub(self.received_prior));
        self.received_prior = self.received;
        let lost_interval = expected_interval as i64 - received_interval as i64;
        let fraction_lost = if expected_interval == 0 || lost_interval <= 0 {
            0u8
        } else {
            (((lost_interval as u64) * 256) / expected_interval).min(255) as u8
        };

        let dlsr = match self.last_sr_arrival {
            Some(at) => {
                let elapsed = now.duration_since(at);
                ((elapsed.as_nanos() * 65_536) / 1_000_000_000).min(u128::from(u32::MAX)) as u32
            }
            None => 0,
        };

        Some((
            fraction_lost,
            cumulative_lost,
            (self.max_ext_seq & 0xFFFF_FFFF) as u32,
            self.jitter.round().max(0.0) as u32,
            self.last_sr_lsr,
            dlsr,
        ))
    }
}

// ============================================================================
// 3. RFC 6184 H.264 depacketizer (multi-slice, loss-safe, dynamic SPS/PPS)
// ============================================================================

/// A FU-A fragment being reassembled.
struct FuAssembly {
    indicator: u8,
    header: u8,
    data: Vec<u8>,
}

/// RFC 6184 H.264 depacketizer supporting single NAL units, STAP-A aggregates,
/// FU-A fragments, multi-slice pictures, mid-stream SPS/PPS generation
/// tracking, and clean FU-A reset on packet loss.
#[derive(Default)]
struct H264Depacketizer {
    sps: Option<Vec<u8>>,
    pps: Option<Vec<u8>>,
    param_gen: u64,
    fu: Option<FuAssembly>,
    unit: Vec<Vec<u8>>,
    current_ts: Option<u32>,
}

impl H264Depacketizer {
    /// Reset any in-flight FU-A fragment after a reported RTP sequence gap.
    fn on_packet_loss(&mut self) {
        self.fu = None;
    }

    /// Monotonic generation counter bumped whenever SPS or PPS bytes change.
    fn param_gen(&self) -> u64 {
        self.param_gen
    }

    /// Feed one RTP payload with its 90 kHz timestamp; returns 0..=2 finished
    /// `(timestamp, nals)` access units (flushing the prior AU if the RTP
    /// timestamp changed after a lost marker packet, plus the current AU on
    /// `marker == true`).
    fn push_with_timestamp(
        &mut self,
        timestamp: u32,
        payload: &[u8],
        marker: bool,
    ) -> Vec<(u32, Vec<Vec<u8>>)> {
        let mut ready = Vec::new();
        if let Some(prev_ts) = self.current_ts {
            if prev_ts != timestamp {
                self.fu = None;
                let prev_unit = std::mem::take(&mut self.unit);
                if !prev_unit.is_empty() {
                    ready.push((prev_ts, prev_unit));
                }
            }
        }
        self.current_ts = Some(timestamp);

        if !payload.is_empty() {
            match payload[0] & 0x1F {
                24 => self.push_stap_a(payload),
                28 => self.push_fu_a(payload),
                _ => {
                    self.fu = None;
                    self.push_nal(payload.to_vec());
                }
            }
        }

        if marker {
            self.fu = None;
            let unit = std::mem::take(&mut self.unit);
            self.current_ts = None;
            if !unit.is_empty() {
                ready.push((timestamp, unit));
            }
        }
        ready
    }

    /// Feed one RTP payload for single-timestamp test callers.
    #[cfg(test)]
    fn push(&mut self, payload: &[u8], marker: bool) -> Option<Vec<Vec<u8>>> {
        let ts = self.current_ts.unwrap_or(0);
        self.push_with_timestamp(ts, payload, marker)
            .into_iter()
            .last()
            .map(|(_, unit)| unit)
    }

    fn push_stap_a(&mut self, payload: &[u8]) {
        self.fu = None;
        let mut off = 1usize;
        while off + 2 <= payload.len() {
            let len = u16::from_be_bytes([payload[off], payload[off + 1]]) as usize;
            off += 2;
            if off + len > payload.len() {
                break;
            }
            let nal = payload[off..off + len].to_vec();
            off += len;
            self.push_nal(nal);
        }
    }

    fn push_fu_a(&mut self, payload: &[u8]) {
        if payload.len() < 3 {
            return;
        }
        let indicator = payload[0];
        let header = payload[1];
        let start = header & 0x80 != 0;
        let end = header & 0x40 != 0;
        if start {
            self.fu = Some(FuAssembly {
                indicator,
                header,
                data: payload[2..].to_vec(),
            });
        } else if let Some(fu) = self.fu.as_mut() {
            // Verify fragment NAL type matches the in-progress FU-A.
            if (fu.header & 0x1F) != (header & 0x1F) {
                self.fu = None;
                return;
            }
            fu.data.extend_from_slice(&payload[2..]);
        } else {
            return;
        }
        if end {
            if let Some(fu) = self.fu.take() {
                let mut nal = Vec::with_capacity(fu.data.len() + 1);
                nal.push((fu.indicator & 0xE0) | (fu.header & 0x1F));
                nal.extend_from_slice(&fu.data);
                self.push_nal(nal);
            }
        }
    }

    fn push_nal(&mut self, nal: Vec<u8>) {
        if nal.is_empty() {
            return;
        }
        match nal[0] & 0x1F {
            7 => {
                if self.sps.as_deref() != Some(nal.as_slice()) {
                    self.sps = Some(nal);
                    self.param_gen = self.param_gen.wrapping_add(1);
                }
            }
            8 => {
                if self.pps.as_deref() != Some(nal.as_slice()) {
                    self.pps = Some(nal);
                    self.param_gen = self.param_gen.wrapping_add(1);
                }
            }
            _ => {
                // Keep every slice (including multi-slice type 1/5 pictures)
                // until access-unit end (marker bit or RTP timestamp advance).
                self.unit.push(nal);
            }
        }
    }

    /// Return the `avcC` configuration record for the parameter sets seen so far.
    fn avcc_config(&self) -> Option<Vec<u8>> {
        let sps = self.sps.as_ref()?;
        let pps = self.pps.as_ref()?;
        if sps.len() < 4 {
            return None;
        }
        let mut out = Vec::with_capacity(sps.len() + pps.len() + 16);
        out.push(1);
        out.extend_from_slice(&sps[1..4]);
        out.push(0xFF); // 4-byte NAL length prefixes
        out.push(0xE1); // one sequence parameter set
        out.extend_from_slice(&(sps.len() as u16).to_be_bytes());
        out.extend_from_slice(sps);
        out.push(1);
        out.extend_from_slice(&(pps.len() as u16).to_be_bytes());
        out.extend_from_slice(pps);
        Some(out)
    }

    fn sps_pps_pair(&self) -> Option<(Vec<u8>, Vec<u8>)> {
        Some((self.sps.clone()?, self.pps.clone()?))
    }
}

/// Build an AVCC sample from the NAL units of one access unit.
fn avcc_sample(nals: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for nal in nals {
        out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        out.extend_from_slice(nal);
    }
    out
}

/// Whether an H.264 access unit contains an IDR slice (NAL type 5) anywhere in
/// the unit (even when preceded by AUD/SEI/SPS/PPS NALs).
fn access_unit_is_keyframe(nals: &[Vec<u8>]) -> bool {
    nals.iter()
        .any(|nal| !nal.is_empty() && (nal[0] & 0x1F) == 5)
}

/// ITU-T G.711 μ-law decoder (8-bit μ-law -> linear 16-bit PCM).
fn ulaw_to_linear16(u: u8) -> i16 {
    let u = !u;
    let sign = (u & 0x80) != 0;
    let exponent = ((u >> 4) & 0x07) as i32;
    let mantissa = (u & 0x0F) as i32;
    let sample = (((mantissa << 3) + 0x84) << exponent) - 0x84;
    if sign {
        (-sample).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
    } else {
        sample.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
    }
}

/// Decode a G.711 μ-law 8 kHz mono RTP payload and upsample cleanly to 48 kHz
/// interleaved stereo PCM16 for Studio mixing.
fn decode_pcmu_to_48k_stereo(payload: &[u8]) -> Vec<i16> {
    let mut out = Vec::with_capacity(payload.len() * 12);
    for (i, &b) in payload.iter().enumerate() {
        let cur = i32::from(ulaw_to_linear16(b));
        let next = payload
            .get(i + 1)
            .map(|&nb| i32::from(ulaw_to_linear16(nb)))
            .unwrap_or(cur);
        for step in 0..6 {
            let interp = (cur * (6 - step) + next * step) / 6;
            let s = interp.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
            out.push(s);
            out.push(s);
        }
    }
    out
}

// ============================================================================
// 4. Shared media queues, stats, and egress fan-out
// ============================================================================

/// Bounded queue of decoded BGRA video frames.
#[derive(Default)]
struct FrameQueue {
    frames: VecDeque<Frame>,
    capacity: usize,
}

impl FrameQueue {
    fn new(capacity: usize) -> Self {
        Self {
            frames: VecDeque::new(),
            capacity: capacity.max(1),
        }
    }

    fn push(&mut self, frame: Frame) {
        while self.frames.len() >= self.capacity {
            self.frames.pop_front();
        }
        self.frames.push_back(frame);
    }

    fn pop(&mut self) -> Option<Frame> {
        self.frames.pop_front()
    }
}

/// Bounded queue of decoded 48 kHz stereo PCM audio chunks stamped with PTS ms.
#[derive(Default)]
struct AudioQueue {
    chunks: VecDeque<(u64, AudioChunk)>,
    capacity: usize,
}

impl AudioQueue {
    fn new(capacity: usize) -> Self {
        Self {
            chunks: VecDeque::new(),
            capacity: capacity.max(1),
        }
    }

    fn push(&mut self, pts_ms: u64, chunk: AudioChunk) {
        while self.chunks.len() >= self.capacity {
            self.chunks.pop_front();
        }
        self.chunks.push_back((pts_ms, chunk));
    }

    fn take_up_to(&mut self, pts_ms: u64) -> Option<AudioChunk> {
        let mut mixed: Option<AudioChunk> = None;
        while self.chunks.front().is_some_and(|(ts, _)| *ts <= pts_ms) {
            let (_, chunk) = self.chunks.pop_front()?;
            if let Some(existing) = mixed.as_mut() {
                existing.samples.extend(chunk.samples);
            } else {
                mixed = Some(chunk);
            }
        }
        mixed
    }
}

/// Counters describing a live WebRTC receive session (WHIP ingest or WHEP viewer).
#[derive(Clone, Copy, Debug, Default)]
pub struct WhepSessionStats {
    /// RTP packets accepted after SRTP authentication and decryption.
    pub packets: u64,
    /// Audio RTP packets accepted after SRTP decryption.
    pub audio_packets: u64,
    /// Packets reported missing by the reordering buffer.
    pub lost: u64,
    /// RFC 4585 NACK feedback messages sent.
    pub nacks: u64,
    /// RFC 4585 PLI / RFC 5104 FIR keyframe requests sent.
    pub plis: u64,
    /// H.264 access units recovered from video RTP.
    pub units: u64,
    /// Decoded BGRA video frames produced.
    pub frames: u64,
    /// Decoded 48 kHz stereo audio chunks produced.
    pub audio_chunks: u64,
}

/// One live media item fanned out from a WHIP ingest session (or Studio feed)
/// to attached WHEP egress viewers.
#[derive(Clone)]
pub enum EgressMediaUnit {
    Video {
        avcc_sample: Vec<u8>,
        sps_pps: Option<(Vec<u8>, Vec<u8>)>,
        keyframe: bool,
        ts_90khz: u32,
    },
    Audio {
        codec: WhepAudioCodec,
        payload: Vec<u8>,
        ts_clock: u32,
    },
}

/// Shared fan-out state for a resource allowing multiple WHEP egress viewers
/// to subscribe to a live WHIP ingest publisher on the same `<resource>`.
#[derive(Default)]
struct ResourceEgressHub {
    last_keyframe: Option<(Vec<u8>, Option<(Vec<u8>, Vec<u8>)>, u32)>,
    viewers: Vec<Arc<WhepEgressViewer>>,
    pli_requested: AtomicBool,
}

impl ResourceEgressHub {
    fn publish(&mut self, unit: EgressMediaUnit) {
        if let EgressMediaUnit::Video {
            ref avcc_sample,
            ref sps_pps,
            keyframe: true,
            ts_90khz,
        } = unit
        {
            self.last_keyframe = Some((avcc_sample.clone(), sps_pps.clone(), ts_90khz));
        }
        self.viewers.retain(|v| !v.is_stopped());
        for viewer in &self.viewers {
            viewer.enqueue_media(unit.clone());
        }
    }

    fn attach_viewer(&mut self, viewer: Arc<WhepEgressViewer>) {
        if let Some((avcc, sps_pps, ts_90khz)) = self.last_keyframe.clone() {
            viewer.enqueue_media(EgressMediaUnit::Video {
                avcc_sample: avcc,
                sps_pps,
                keyframe: true,
                ts_90khz,
            });
        }
        self.pli_requested.store(true, Ordering::Release);
        self.viewers.push(viewer);
    }

    fn take_pli_request(&self) -> bool {
        self.pli_requested.swap(false, Ordering::AcqRel)
    }
}

// ============================================================================
// 5. Receive media plane (shared by WHIP ingest server & WHEP viewer client)
// ============================================================================

struct VideoReceivePipeline {
    expected_pt: Option<u8>,
    ssrc: Option<u32>,
    jitter: JitterBuffer,
    depacketizer: H264Depacketizer,
    decoder: Option<BaselineH264Decoder>,
    decoder_param_gen: u64,
    clock: RtpClockTracker,
    rtcp: RtcpStreamTracker,
    keyframe_seen: bool,
    last_pli: Option<Instant>,
    fir_seq: u8,
}

impl VideoReceivePipeline {
    fn new(expected_pt: Option<u8>, jitter_packets: usize) -> Self {
        Self {
            expected_pt,
            ssrc: None,
            jitter: JitterBuffer::new(jitter_packets),
            depacketizer: H264Depacketizer::default(),
            decoder: None,
            decoder_param_gen: 0,
            clock: RtpClockTracker::new(90_000),
            rtcp: RtcpStreamTracker::new(90_000),
            keyframe_seen: false,
            last_pli: None,
            fir_seq: 0,
        }
    }

    fn decode_access_unit(&mut self, nals: &[Vec<u8>], pts_ms: u64) -> Option<Frame> {
        let gen = self.depacketizer.param_gen();
        if self.decoder.is_none() || self.decoder_param_gen != gen {
            let config = self.depacketizer.avcc_config()?;
            self.decoder = BaselineH264Decoder::from_avcc(&config).ok();
            self.decoder_param_gen = gen;
        }
        let sample = avcc_sample(nals);
        let decoder = self.decoder.as_mut()?;
        let decoded = match decoder.decode_avcc_sample(&sample) {
            Ok(frame) => frame,
            Err(_) => {
                // Decode failure (e.g., corrupted reference after loss) -> demand fresh IDR.
                self.keyframe_seen = false;
                return None;
            }
        };
        let rgb = yuv420p_to_rgb24(
            &decoded.y,
            &decoded.u,
            &decoded.v,
            decoded.width,
            decoded.height,
        )
        .ok()?;
        Frame::from_bgra(
            decoded.width as u32,
            decoded.height as u32,
            pts_ms,
            upscale::rgb24_to_bgra(&rgb),
        )
        .ok()
    }
}

struct AudioReceivePipeline {
    expected_pt: Option<u8>,
    codec: WhepAudioCodec,
    ssrc: Option<u32>,
    jitter: JitterBuffer,
    opus_decoder: OpusCeltDecoder,
    clock: RtpClockTracker,
    rtcp: RtcpStreamTracker,
}

impl AudioReceivePipeline {
    fn new(expected_pt: Option<u8>, codec: WhepAudioCodec, jitter_packets: usize) -> Self {
        let clock_hz = match codec {
            WhepAudioCodec::Opus => 48_000,
            WhepAudioCodec::Pcmu => 8_000,
        };
        Self {
            expected_pt,
            codec,
            ssrc: None,
            jitter: JitterBuffer::new(jitter_packets),
            opus_decoder: OpusCeltDecoder::new(),
            clock: RtpClockTracker::new(clock_hz),
            rtcp: RtcpStreamTracker::new(clock_hz),
        }
    }

    fn decode_payload(&mut self, payload: &[u8]) -> Option<AudioChunk> {
        if payload.is_empty() {
            return None;
        }
        match self.codec {
            WhepAudioCodec::Opus => {
                let pcm = self.opus_decoder.decode_frame(payload).ok()?;
                if pcm.is_empty() {
                    return None;
                }
                Some(AudioChunk {
                    sample_rate: 48_000,
                    channels: 2,
                    samples: pcm,
                })
            }
            WhepAudioCodec::Pcmu => {
                let pcm = decode_pcmu_to_48k_stereo(payload);
                if pcm.is_empty() {
                    return None;
                }
                Some(AudioChunk {
                    sample_rate: 48_000,
                    channels: 2,
                    samples: pcm,
                })
            }
        }
    }
}

/// Complete SRTP/SRTCP receive pipeline with bundled video + audio demux,
/// per-SSRC ROC/replay protection, RFC 4585 NACK/PLI/FIR, and RFC 3550 RR.
struct MediaReceiveState {
    socket: UdpSocket,
    local_pwd: String,
    srtp: SrtpReceiver,
    srtcp: SrtpContext,
    peer: SocketAddr,
    local_ssrc: u32,
    video: VideoReceivePipeline,
    audio: AudioReceivePipeline,
    last_report: Instant,
}

impl MediaReceiveState {
    fn new(
        socket: UdpSocket,
        local_pwd: String,
        srtp: SrtpReceiver,
        srtcp: SrtpContext,
        peer: SocketAddr,
        negotiated: NegotiatedMedia,
        jitter_packets: usize,
    ) -> R<Self> {
        let local_ssrc = u32::from_be_bytes(random_bytes::<4>()?);
        Ok(Self {
            socket,
            local_pwd,
            srtp,
            srtcp,
            peer,
            local_ssrc,
            video: VideoReceivePipeline::new(negotiated.video_pt, jitter_packets),
            audio: AudioReceivePipeline::new(
                negotiated.audio_pt,
                negotiated.audio_codec.unwrap_or(WhepAudioCodec::Opus),
                jitter_packets,
            ),
            last_report: Instant::now(),
        })
    }

    fn send_feedback(&mut self, rtcp: &[u8]) {
        if rtcp.is_empty() {
            return;
        }
        if let Ok(protected) = self.srtcp.protect_rtcp(rtcp) {
            let _ = self.socket.send_to(&protected, self.peer);
        }
    }

    fn request_keyframe(&mut self, now: Instant) -> bool {
        let Some(media_ssrc) = self.video.ssrc else {
            return false;
        };
        if let Some(last) = self.video.last_pli {
            if now.duration_since(last) < Duration::from_millis(250) {
                return false;
            }
        }
        self.video.last_pli = Some(now);
        let mut compound = build_rtcp_pli(self.local_ssrc, media_ssrc);
        self.video.fir_seq = self.video.fir_seq.wrapping_add(1);
        compound.extend_from_slice(&build_rtcp_fir(
            self.local_ssrc,
            media_ssrc,
            self.video.fir_seq,
        ));
        self.send_feedback(&compound);
        true
    }

    fn request_retransmit(&mut self, media_ssrc: u32, seqs: &[u16]) {
        if seqs.is_empty() {
            return;
        }
        let rtcp = build_rtcp_nack(self.local_ssrc, media_ssrc, seqs);
        self.send_feedback(&rtcp);
    }

    fn send_reports_if_due(&mut self, now: Instant) {
        if now.duration_since(self.last_report) < Duration::from_secs(1) {
            return;
        }
        self.last_report = now;
        if let Some(v_ssrc) = self.video.ssrc {
            if let Some((frac, cum, ext_hi, jit, lsr, dlsr)) = self.video.rtcp.snapshot_rr(now) {
                let rr = build_rtcp_receiver_report(
                    self.local_ssrc,
                    v_ssrc,
                    frac,
                    cum,
                    ext_hi,
                    jit,
                    lsr,
                    dlsr,
                );
                self.send_feedback(&rr);
            }
        }
        if let Some(a_ssrc) = self.audio.ssrc {
            if let Some((frac, cum, ext_hi, jit, lsr, dlsr)) = self.audio.rtcp.snapshot_rr(now) {
                let rr = build_rtcp_receiver_report(
                    self.local_ssrc,
                    a_ssrc,
                    frac,
                    cum,
                    ext_hi,
                    jit,
                    lsr,
                    dlsr,
                );
                self.send_feedback(&rr);
            }
        }
    }

    /// Process one incoming RTP or RTCP packet (RFC 5761 §4 demux).
    fn on_rtp_or_rtcp(&mut self, pkt: &[u8], now: Instant, stats: &Mutex<WhepSessionStats>) {
        if is_rtcp_packet(pkt) {
            if let Ok(plain) = self.srtp.unprotect_rtcp(pkt) {
                if let Some((sr_ssrc, lsr)) = parse_rtcp_sender_report_lsr(&plain) {
                    if self.video.ssrc == Some(sr_ssrc) {
                        self.video.rtcp.note_sender_report(lsr, now);
                    } else if self.audio.ssrc == Some(sr_ssrc) {
                        self.audio.rtcp.note_sender_report(lsr, now);
                    }
                }
            }
            return;
        }

        let Ok((rtp, ext_seq)) = self.srtp.unprotect_rtp_with_index(pkt) else {
            return;
        };
        let Some((pt, _seq, timestamp, marker, ssrc, payload)) = parse_rtp_packet(&rtp) else {
            return;
        };

        let is_audio = self.audio.expected_pt == Some(pt)
            || (self.audio.expected_pt.is_none()
                && self.video.expected_pt != Some(pt)
                && (pt == 111 || pt == 0));

        if is_audio {
            self.audio.ssrc = Some(ssrc);
            self.audio.rtcp.note_packet(ext_seq, timestamp, now);
            self.audio
                .jitter
                .insert(ext_seq, timestamp, payload, marker, now);
            if let Ok(mut s) = stats.lock() {
                s.packets += 1;
                s.audio_packets += 1;
            }
        } else if self.video.expected_pt.is_none() || self.video.expected_pt == Some(pt) {
            self.video.ssrc = Some(ssrc);
            self.video.rtcp.note_packet(ext_seq, timestamp, now);
            self.video
                .jitter
                .insert(ext_seq, timestamp, payload, marker, now);
            if let Ok(mut s) = stats.lock() {
                s.packets += 1;
            }
        }
    }

    /// Drain video and audio reordering buffers, decode into Studio frames and
    /// audio chunks, emit NACK/PLI/RR feedback, and fan out to egress viewers.
    fn drain_and_decode(
        &mut self,
        now: Instant,
        stats: &Mutex<WhepSessionStats>,
        frames: &Mutex<FrameQueue>,
        audio: &Mutex<AudioQueue>,
        egress: Option<&Mutex<ResourceEgressHub>>,
    ) {
        // 1. Drain video jitter buffer.
        loop {
            let Some((packet, lost)) = self.video.jitter.take(now, DEFAULT_JITTER_DELAY) else {
                break;
            };
            if !lost.is_empty() {
                self.video.depacketizer.on_packet_loss();
                self.video.keyframe_seen = false;
                if let Some(v_ssrc) = self.video.ssrc {
                    self.request_retransmit(v_ssrc, &lost);
                }
                if let Ok(mut s) = stats.lock() {
                    s.lost += lost.len() as u64;
                    s.nacks += 1;
                }
            }
            let units = self.video.depacketizer.push_with_timestamp(
                packet.timestamp,
                &packet.payload,
                packet.marker,
            );
            for (au_ts, unit) in units {
                let keyframe = access_unit_is_keyframe(&unit);
                if keyframe {
                    self.video.keyframe_seen = true;
                }
                if let Ok(mut s) = stats.lock() {
                    s.units += 1;
                }
                // Fan out encoded H.264 access unit to any attached WHEP egress viewers.
                if let Some(hub_mutex) = egress {
                    let sample = avcc_sample(&unit);
                    let sps_pps = self.video.depacketizer.sps_pps_pair();
                    if let Ok(mut hub) = hub_mutex.lock() {
                        hub.publish(EgressMediaUnit::Video {
                            avcc_sample: sample,
                            sps_pps,
                            keyframe,
                            ts_90khz: au_ts,
                        });
                    }
                }
                let pts_ms = self.video.clock.pts_ms(au_ts);
                if let Some(frame) = self.video.decode_access_unit(&unit, pts_ms) {
                    if let Ok(mut q) = frames.lock() {
                        q.push(frame);
                    }
                    if let Ok(mut s) = stats.lock() {
                        s.frames += 1;
                    }
                }
            }
        }

        // 2. Drain audio jitter buffer.
        loop {
            let Some((packet, lost)) = self.audio.jitter.take(now, DEFAULT_JITTER_DELAY) else {
                break;
            };
            if !lost.is_empty() {
                if let Some(a_ssrc) = self.audio.ssrc {
                    self.request_retransmit(a_ssrc, &lost);
                }
                if let Ok(mut s) = stats.lock() {
                    s.lost += lost.len() as u64;
                    s.nacks += 1;
                }
            }
            if let Some(hub_mutex) = egress {
                if let Ok(mut hub) = hub_mutex.lock() {
                    hub.publish(EgressMediaUnit::Audio {
                        codec: self.audio.codec,
                        payload: packet.payload.clone(),
                        ts_clock: packet.timestamp,
                    });
                }
            }
            let pts_ms = self.audio.clock.pts_ms(packet.timestamp);
            if let Some(chunk) = self.audio.decode_payload(&packet.payload) {
                if let Ok(mut q) = audio.lock() {
                    q.push(pts_ms, chunk);
                }
                if let Ok(mut s) = stats.lock() {
                    s.audio_chunks += 1;
                }
            }
        }

        // 3. Request keyframe if no IDR has arrived yet, after loss/decode error,
        //    or when an attached WHEP egress viewer requested one.
        let egress_wants_keyframe = egress
            .and_then(|h| h.lock().ok())
            .map(|h| h.take_pli_request())
            .unwrap_or(false);
        if (!self.video.keyframe_seen || egress_wants_keyframe) && self.request_keyframe(now) {
            if let Ok(mut s) = stats.lock() {
                s.plis += 1;
            }
        }

        // 4. Send RFC 3550 Receiver Reports.
        self.send_reports_if_due(now);
    }
}

/// Split an RTP packet into `(pt, sequence, timestamp, marker, ssrc, payload)`.
fn parse_rtp_packet(packet: &[u8]) -> Option<(u8, u16, u32, bool, u32, Vec<u8>)> {
    if packet.len() < 12 || (packet[0] >> 6) != 2 {
        return None;
    }
    let pt = packet[1] & 0x7F;
    let marker = packet[1] & 0x80 != 0;
    let seq = u16::from_be_bytes([packet[2], packet[3]]);
    let timestamp = u32::from_be_bytes([packet[4], packet[5], packet[6], packet[7]]);
    let ssrc = u32::from_be_bytes([packet[8], packet[9], packet[10], packet[11]]);
    let header_len = SrtpContext::rtp_header_len(packet).ok()?;
    Some((
        pt,
        seq,
        timestamp,
        marker,
        ssrc,
        packet[header_len..].to_vec(),
    ))
}

/// Answer an authenticated STUN Binding Request on `socket`.
fn maybe_answer_stun(socket: &UdpSocket, pkt: &[u8], from: SocketAddr, local_pwd: &str) {
    if let Ok(tx_id) = verify_stun_binding_request(pkt, local_pwd) {
        let resp = build_stun_binding_response(&tx_id, from, local_pwd);
        let _ = socket.send_to(&resp, from);
    }
}

// ============================================================================
// 6. WHIP ingest session (RFC 9725) & WHEP egress viewer (`draft-ietf-wish-whep`)
// ============================================================================

/// A live WHIP (RFC 9725) ingest session: one publisher sending media into the
/// local endpoint, producing Studio video+audio and fanning out to WHEP viewers.
pub struct WhepSession {
    /// The resource name the publisher claimed (e.g. `"camera1"`).
    pub resource: String,
    /// HTTP `ETag` associated with this session resource.
    pub etag: String,
    /// The publisher's UDP address once ICE/DTLS starts.
    pub peer: Mutex<Option<SocketAddr>>,
    /// Reception and decode counters for this session.
    pub stats: Mutex<WhepSessionStats>,
    /// Whether the publisher completed authenticated DTLS 1.2 handshake.
    established: AtomicBool,
    queue: Arc<Mutex<FrameQueue>>,
    audio_queue: Arc<Mutex<AudioQueue>>,
    egress: Arc<Mutex<ResourceEgressHub>>,
    stop: Arc<AtomicBool>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl WhepSession {
    fn new(
        resource: String,
        etag: String,
        queue: Arc<Mutex<FrameQueue>>,
        audio_queue: Arc<Mutex<AudioQueue>>,
        egress: Arc<Mutex<ResourceEgressHub>>,
        stop: Arc<AtomicBool>,
    ) -> Self {
        Self {
            resource,
            etag,
            peer: Mutex::new(None),
            stats: Mutex::new(WhepSessionStats::default()),
            established: AtomicBool::new(false),
            queue,
            audio_queue,
            egress,
            stop,
            thread: Mutex::new(None),
        }
    }

    /// Whether the publisher completed the DTLS handshake and may send media.
    pub fn is_established(&self) -> bool {
        self.established.load(Ordering::Acquire)
    }

    /// Whether this session has been stopped.
    pub fn is_stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    /// Signal the session media thread to exit, stop attached egress viewers,
    /// and wait for the media thread (and its UDP socket) to close cleanly.
    pub fn stop_session(&self) {
        self.stop.store(true, Ordering::Release);
        let viewers: Vec<Arc<WhepEgressViewer>> = {
            let mut hub = self.egress.lock().unwrap();
            std::mem::take(&mut hub.viewers)
        };
        for viewer in viewers {
            viewer.stop_viewer();
        }
        let handle = self.thread.lock().unwrap().take();
        if let Some(h) = handle {
            if h.thread().id() != std::thread::current().id() {
                let _ = h.join();
            }
        }
    }

    /// Take the next decoded BGRA frame, if one is waiting.
    pub fn take_frame(&self) -> Option<Frame> {
        self.queue.lock().unwrap().pop()
    }

    /// Take decoded 48 kHz stereo PCM audio chunks ready at `pts_ms`.
    pub fn take_audio(&self, pts_ms: u64) -> Option<AudioChunk> {
        self.audio_queue.lock().unwrap().take_up_to(pts_ms)
    }

    /// Push a raw encoded media unit directly into this resource's WHEP egress
    /// fan-out (also allows Studio output to feed remote WHEP viewers).
    pub fn push_egress_unit(&self, unit: EgressMediaUnit) {
        if let Ok(mut hub) = self.egress.lock() {
            hub.publish(unit);
        }
    }
}

/// Statistics for one remote WHEP egress viewer subscribed via `/whep/<resource>`.
#[derive(Clone, Copy, Debug, Default)]
pub struct WhepEgressStats {
    pub video_packets: u64,
    pub audio_packets: u64,
    pub nack_retransmits: u64,
    pub pli_requests: u64,
}

/// One remote `draft-ietf-wish-whep` egress viewer receiving `a=sendonly` media
/// from the local endpoint over DTLS 1.2 + SRTP.
pub struct WhepEgressViewer {
    pub viewer_id: String,
    pub resource: String,
    pub etag: String,
    established: AtomicBool,
    stop: Arc<AtomicBool>,
    media_queue: Arc<Mutex<VecDeque<EgressMediaUnit>>>,
    /// Pending client fingerprint supplied via `PATCH` for server-offer flows.
    pending_fingerprint: Arc<Mutex<Option<String>>>,
    stats: Arc<Mutex<WhepEgressStats>>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl WhepEgressViewer {
    pub fn is_established(&self) -> bool {
        self.established.load(Ordering::Acquire)
    }

    pub fn is_stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    pub fn stats(&self) -> WhepEgressStats {
        *self.stats.lock().unwrap()
    }

    fn enqueue_media(&self, unit: EgressMediaUnit) {
        if let Ok(mut q) = self.media_queue.lock() {
            while q.len() >= 128 {
                q.pop_front();
            }
            q.push_back(unit);
        }
    }

    fn apply_patch_answer(&self, answer: &WhepOffer) {
        if let Ok(mut fp) = self.pending_fingerprint.lock() {
            *fp = Some(answer.fingerprint.clone());
        }
    }

    pub fn stop_viewer(&self) {
        self.stop.store(true, Ordering::Release);
        let handle = self.thread.lock().unwrap().take();
        if let Some(h) = handle {
            if h.thread().id() != std::thread::current().id() {
                let _ = h.join();
            }
        }
    }
}

/// Build an RTP packet for WHEP egress audio (`Opus` or `PCMU`).
fn build_audio_rtp_packet(pt: u8, seq: u16, ts: u32, ssrc: u32, payload: &[u8]) -> Vec<u8> {
    let mut pkt = Vec::with_capacity(12 + payload.len());
    pkt.push(0x80); // V=2, P=0, X=0, CC=0
    pkt.push(pt & 0x7F);
    pkt.extend_from_slice(&seq.to_be_bytes());
    pkt.extend_from_slice(&ts.to_be_bytes());
    pkt.extend_from_slice(&ssrc.to_be_bytes());
    pkt.extend_from_slice(payload);
    pkt
}

/// Run the DTLS-server media loop for one RFC 9725 WHIP ingest session.
#[allow(clippy::too_many_arguments)]
fn run_whip_ingest_loop(
    socket: UdpSocket,
    mut server: DtlsServerHandshake,
    negotiated: NegotiatedMedia,
    jitter_packets: usize,
    session: Arc<WhepSession>,
    endpoint_stop: Arc<AtomicBool>,
) {
    let mut buf = [0u8; 2048];
    let handshake_deadline = Instant::now() + HANDSHAKE_TIMEOUT;
    let mut peer: Option<SocketAddr> = None;
    let mut media: Option<MediaReceiveState> = None;
    let _ = socket.set_read_timeout(Some(Duration::from_millis(10)));

    while !session.stop.load(Ordering::Acquire) && !endpoint_stop.load(Ordering::Acquire) {
        let now = Instant::now();
        match socket.recv_from(&mut buf) {
            Ok((n, from)) => {
                if n == 0 {
                    continue;
                }
                if peer.is_none() {
                    peer = Some(from);
                    if let Ok(mut p) = session.peer.lock() {
                        *p = Some(from);
                    }
                }
                let pkt = &buf[..n];
                // RFC 7983 first-byte demux: 0..=3 STUN, 20..=63 DTLS, 128..=191 RTP/RTCP.
                if is_stun_packet(pkt) {
                    maybe_answer_stun(&socket, pkt, from, server.local_pwd());
                    continue;
                }
                let first = pkt[0];
                if (20..=63).contains(&first) {
                    match server.on_datagram(pkt, now) {
                        Ok(out) => {
                            for datagram in &out {
                                let _ = socket.send_to(datagram, from);
                            }
                        }
                        Err(e) => {
                            eprintln!("WHIP session {} DTLS failed: {e}", session.resource);
                            return;
                        }
                    }
                    if media.is_none() && server.is_complete() {
                        match server.srtp_keys() {
                            Ok(keys) => {
                                let srtp = SrtpReceiver::derive(
                                    &keys.client_write_key,
                                    &keys.client_write_salt,
                                );
                                let srtcp = SrtpContext::derive(
                                    &keys.server_write_key,
                                    &keys.server_write_salt,
                                );
                                match socket.try_clone().map_err(|e| e.to_string()).and_then(
                                    |sock_clone| {
                                        MediaReceiveState::new(
                                            sock_clone,
                                            server.local_pwd().to_string(),
                                            srtp,
                                            srtcp,
                                            from,
                                            negotiated,
                                            jitter_packets,
                                        )
                                    },
                                ) {
                                    Ok(m) => {
                                        media = Some(m);
                                        session.established.store(true, Ordering::Release);
                                    }
                                    Err(e) => {
                                        eprintln!(
                                            "WHIP session {} media init failed: {e}",
                                            session.resource
                                        );
                                        return;
                                    }
                                }
                            }
                            Err(e) => {
                                eprintln!(
                                    "WHIP session {} SRTP key export failed: {e}",
                                    session.resource
                                );
                                return;
                            }
                        }
                    }
                    continue;
                }
                if let Some(m) = media.as_mut() {
                    m.on_rtp_or_rtcp(pkt, now, &session.stats);
                }
            }
            Err(_) => {
                // Drive RFC 6347 DTLS server retransmissions & deadline on socket timeout!
                if media.is_none() {
                    if now > handshake_deadline {
                        eprintln!(
                            "WHIP session {} timed out waiting for DTLS handshake",
                            session.resource
                        );
                        return;
                    }
                    if let Some(p) = peer {
                        if server.needs_retransmit(now) {
                            for datagram in server.retransmit_flight(now) {
                                let _ = socket.send_to(&datagram, p);
                            }
                        }
                    }
                }
            }
        }

        if let Some(m) = media.as_mut() {
            m.drain_and_decode(
                Instant::now(),
                &session.stats,
                &session.queue,
                &session.audio_queue,
                Some(&session.egress),
            );
        }
    }
}

/// Run the DTLS-server SRTP egress loop for one `draft-ietf-wish-whep` viewer.
#[allow(clippy::too_many_arguments)]
fn run_whep_egress_loop(
    socket: UdpSocket,
    mut server: DtlsServerHandshake,
    negotiated: NegotiatedMedia,
    viewer: Arc<WhepEgressViewer>,
    hub: Arc<Mutex<ResourceEgressHub>>,
    endpoint_stop: Arc<AtomicBool>,
) {
    let mut buf = [0u8; 2048];
    let handshake_deadline = Instant::now() + HANDSHAKE_TIMEOUT;
    let mut peer: Option<SocketAddr> = None;
    let mut srtp_tx: Option<SrtpContext> = None;
    let mut srtcp_rx: Option<SrtpContext> = None;
    let mut rtx_ring: VecDeque<(u16, Vec<u8>)> = VecDeque::with_capacity(EGRESS_RTX_RING);
    let video_ssrc = random_bytes::<4>()
        .map(u32::from_be_bytes)
        .unwrap_or(0x7001_0001);
    let audio_ssrc = random_bytes::<4>()
        .map(u32::from_be_bytes)
        .unwrap_or(0x7001_0002);
    let mut video_seq: u16 = 1;
    let mut audio_seq: u16 = 1;
    let mut video_pkts_sent: u32 = 0;
    let mut video_octets_sent: u32 = 0;
    let mut last_video_ts: u32 = 0;
    let mut last_sr = Instant::now();
    let _ = socket.set_read_timeout(Some(Duration::from_millis(10)));

    while !viewer.stop.load(Ordering::Acquire) && !endpoint_stop.load(Ordering::Acquire) {
        let now = Instant::now();
        // Apply deferred PATCH SDP answer fingerprint (server-offer flow).
        if let Ok(mut pending) = viewer.pending_fingerprint.lock() {
            if let Some(fp) = pending.take() {
                server.expect_client_fingerprint(fp);
            }
        }

        match socket.recv_from(&mut buf) {
            Ok((n, from)) => {
                if n == 0 {
                    continue;
                }
                if peer.is_none() {
                    peer = Some(from);
                }
                let pkt = &buf[..n];
                if is_stun_packet(pkt) {
                    maybe_answer_stun(&socket, pkt, from, server.local_pwd());
                    continue;
                }
                if (20..=63).contains(&pkt[0]) {
                    match server.on_datagram(pkt, now) {
                        Ok(out) => {
                            for datagram in &out {
                                let _ = socket.send_to(datagram, from);
                            }
                        }
                        Err(e) => {
                            eprintln!("WHEP egress viewer {} DTLS failed: {e}", viewer.viewer_id);
                            return;
                        }
                    }
                    if srtp_tx.is_none() && server.is_complete() {
                        if let Ok(keys) = server.srtp_keys() {
                            // Server sends media encrypted with server_write_key,
                            // and authenticates viewer RTCP feedback with client_write_key.
                            srtp_tx = Some(SrtpContext::derive(
                                &keys.server_write_key,
                                &keys.server_write_salt,
                            ));
                            srtcp_rx = Some(SrtpContext::derive(
                                &keys.client_write_key,
                                &keys.client_write_salt,
                            ));
                            viewer.established.store(true, Ordering::Release);
                            if let Ok(h) = hub.lock() {
                                h.pli_requested.store(true, Ordering::Release);
                            }
                        }
                    }
                    continue;
                }
                if is_rtcp_packet(pkt) {
                    if let Some(rx) = srtcp_rx.as_ref() {
                        if let Ok(plain) = rx.unprotect_rtcp(pkt) {
                            let events = parse_rtcp_compound(&plain);
                            if !events.nack_seqs.is_empty() {
                                if let Some(p) = peer {
                                    for seq in &events.nack_seqs {
                                        if let Some((_, protected)) =
                                            rtx_ring.iter().find(|(s, _)| s == seq)
                                        {
                                            let _ = socket.send_to(protected, p);
                                            if let Ok(mut st) = viewer.stats.lock() {
                                                st.nack_retransmits += 1;
                                            }
                                        }
                                    }
                                }
                            }
                            if events.keyframe_requested {
                                if let Ok(mut st) = viewer.stats.lock() {
                                    st.pli_requests += 1;
                                }
                                if let Ok(h) = hub.lock() {
                                    h.pli_requested.store(true, Ordering::Release);
                                }
                            }
                        }
                    }
                }
            }
            Err(_) => {
                if srtp_tx.is_none() {
                    if now > handshake_deadline {
                        return;
                    }
                    if let Some(p) = peer {
                        if server.needs_retransmit(now) {
                            for datagram in server.retransmit_flight(now) {
                                let _ = socket.send_to(&datagram, p);
                            }
                        }
                    }
                }
            }
        }

        // Send queued media units once DTLS is established.
        let (Some(tx), Some(p)) = (srtp_tx.as_mut(), peer) else {
            continue;
        };
        let mut batch = Vec::new();
        if let Ok(mut q) = viewer.media_queue.lock() {
            while let Some(u) = q.pop_front() {
                batch.push(u);
            }
        }
        for unit in batch {
            match unit {
                EgressMediaUnit::Video {
                    avcc_sample,
                    sps_pps,
                    keyframe,
                    ts_90khz,
                } => {
                    let Some(vpt) = negotiated.video_pt else {
                        continue;
                    };
                    let sp = sps_pps.as_ref().map(|(s, p)| (s.as_slice(), p.as_slice()));
                    let pkts = packetize_h264_rtp(
                        &avcc_sample,
                        sp,
                        keyframe,
                        vpt,
                        ts_90khz,
                        video_ssrc,
                        &mut video_seq,
                    );
                    last_video_ts = ts_90khz;
                    for rtp in pkts {
                        let seq_num = u16::from_be_bytes([rtp[2], rtp[3]]);
                        video_octets_sent = video_octets_sent.wrapping_add(rtp.len() as u32);
                        video_pkts_sent = video_pkts_sent.wrapping_add(1);
                        if let Ok(protected) = tx.protect_rtp(&rtp) {
                            let _ = socket.send_to(&protected, p);
                            while rtx_ring.len() >= EGRESS_RTX_RING {
                                rtx_ring.pop_front();
                            }
                            rtx_ring.push_back((seq_num, protected));
                            if let Ok(mut st) = viewer.stats.lock() {
                                st.video_packets += 1;
                            }
                        }
                    }
                }
                EgressMediaUnit::Audio {
                    codec,
                    payload,
                    ts_clock,
                } => {
                    let (Some(apt), Some(neg_codec)) =
                        (negotiated.audio_pt, negotiated.audio_codec)
                    else {
                        continue;
                    };
                    if codec != neg_codec {
                        continue;
                    }
                    let rtp =
                        build_audio_rtp_packet(apt, audio_seq, ts_clock, audio_ssrc, &payload);
                    audio_seq = audio_seq.wrapping_add(1);
                    if let Ok(protected) = tx.protect_rtp(&rtp) {
                        let _ = socket.send_to(&protected, p);
                        if let Ok(mut st) = viewer.stats.lock() {
                            st.audio_packets += 1;
                        }
                    }
                }
            }
        }
        if video_pkts_sent > 0 && now.duration_since(last_sr) >= Duration::from_secs(1) {
            last_sr = now;
            let sr = build_rtcp_sender_report(
                video_ssrc,
                last_video_ts,
                video_pkts_sent,
                video_octets_sent,
            );
            if let Ok(protected) = tx.protect_rtcp(&sr) {
                let _ = socket.send_to(&protected, p);
            }
        }
    }
}

// ============================================================================
// 7. WHEP Studio Viewer Client (`draft-ietf-wish-whep` HTTP/HTTPS client)
// ============================================================================

/// Parsed WHEP endpoint URL (`whep://`, `wheps://`, `http://`, or `https://`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedWhepUrl {
    pub secure: bool,
    pub host: String,
    pub port: u16,
    pub path: String,
    pub token_from_query: Option<String>,
}

/// Parse a remote WHEP server URL (`whep://`, `wheps://`, `http://`, `https://`).
pub fn parse_whep_url(raw: &str) -> R<ParsedWhepUrl> {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    let (secure, rest, default_port) = if lower.starts_with("wheps://") {
        (true, &trimmed["wheps://".len()..], 443u16)
    } else if lower.starts_with("whep://") {
        (false, &trimmed["whep://".len()..], 80u16)
    } else if lower.starts_with("https://") {
        (true, &trimmed["https://".len()..], 443u16)
    } else if lower.starts_with("http://") {
        (false, &trimmed["http://".len()..], 80u16)
    } else {
        return Err(format!(
            "WHEP viewer URL must start with whep://, wheps://, http://, or https://: {raw}"
        ));
    };
    let (authority, remainder) = match rest.find(['/', '?']) {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    if authority.is_empty() {
        return Err(format!("WHEP viewer URL is missing its host: {raw}"));
    }
    let (host, port) = if let Some(bracket_end) = authority.rfind(']') {
        if authority.starts_with('[') {
            let h = authority[..=bracket_end].to_string();
            let after = &authority[bracket_end + 1..];
            let p = if let Some(ps) = after.strip_prefix(':') {
                ps.parse::<u16>()
                    .map_err(|_| format!("Invalid WHEP URL port in {raw}"))?
            } else {
                default_port
            };
            (h, p)
        } else {
            return Err(format!("Malformed IPv6 authority in WHEP URL: {raw}"));
        }
    } else if let Some((h, ps)) = authority.rsplit_once(':') {
        let p = ps
            .parse::<u16>()
            .map_err(|_| format!("Invalid WHEP URL port in {raw}"))?;
        (h.to_string(), p)
    } else {
        (authority.to_string(), default_port)
    };
    let (raw_path, query) = match remainder.find('?') {
        Some(idx) => (&remainder[..idx], Some(&remainder[idx + 1..])),
        None => (remainder, None),
    };
    let mut token_from_query = None;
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
                    token_from_query = Some(v.to_string());
                    continue;
                }
            }
            kept_query.push(pair);
        }
    }
    let mut path = if raw_path.is_empty() {
        "/whep".to_string()
    } else if raw_path.starts_with('/') {
        raw_path.to_string()
    } else {
        format!("/{raw_path}")
    };
    if !kept_query.is_empty() {
        path.push('?');
        path.push_str(&kept_query.join("&"));
    }
    Ok(ParsedWhepUrl {
        secure,
        host,
        port,
        path,
        token_from_query,
    })
}

struct ClientHttpReply {
    code: u16,
    location: Option<String>,
    etag: Option<String>,
    body: String,
}

fn whep_client_http_request(
    secure: bool,
    host: &str,
    port: u16,
    verb: &str,
    path: &str,
    bearer_token: Option<&str>,
    content_type: Option<&str>,
    if_match: Option<&str>,
    body: &[u8],
    timeout: Duration,
) -> R<ClientHttpReply> {
    let auth_hdr = bearer_token
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(|t| format!("Bearer {t}"));

    if secure {
        let mut hdrs: Vec<(&str, &str)> = Vec::new();
        if let Some(ct) = content_type {
            hdrs.push(("Content-Type", ct));
        }
        if let Some(ref auth) = auth_hdr {
            hdrs.push(("Authorization", auth.as_str()));
        }
        if let Some(im) = if_match {
            hdrs.push(("If-Match", im));
        }
        let reply = disc_os_ffi::tls_http::send(&disc_os_ffi::tls_http::Request {
            verb,
            host,
            port,
            path,
            headers: &hdrs,
            body,
            connect_timeout: timeout,
            timeout,
            max_reply: 256 * 1024,
        })?;
        return Ok(ClientHttpReply {
            code: reply.code,
            location: reply.header("location").map(str::to_owned),
            etag: reply.header("etag").map(str::to_owned),
            body: String::from_utf8_lossy(&reply.body).into_owned(),
        });
    }

    let clean_host = host.trim_start_matches('[').trim_end_matches(']');
    let addr = (clean_host, port)
        .to_socket_addrs()
        .map_err(|e| format!("Resolve WHEP host {host}:{port}: {e}"))?
        .next()
        .ok_or_else(|| format!("WHEP host {host}:{port} resolved to nothing"))?;
    let mut tcp = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|e| format!("Connect WHEP server {host}:{port}: {e}"))?;
    let _ = tcp.set_read_timeout(Some(timeout));
    let _ = tcp.set_write_timeout(Some(timeout));

    let mut req = format!(
        "{verb} {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\nContent-Length: {}\r\n",
        body.len()
    );
    if let Some(ct) = content_type {
        req.push_str(&format!("Content-Type: {ct}\r\n"));
    }
    if let Some(ref auth) = auth_hdr {
        req.push_str(&format!("Authorization: {auth}\r\n"));
    }
    if let Some(im) = if_match {
        req.push_str(&format!("If-Match: {im}\r\n"));
    }
    req.push_str("\r\n");
    tcp.write_all(req.as_bytes())
        .and_then(|_| tcp.write_all(body))
        .and_then(|_| tcp.flush())
        .map_err(|e| format!("Send WHEP HTTP request: {e}"))?;

    let mut raw = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut expected_total: Option<usize> = None;
    while raw.len() < 256 * 1024 {
        if let Some(total) = expected_total {
            if raw.len() >= total {
                break;
            }
        }
        match tcp.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                raw.extend_from_slice(&chunk[..n]);
                if expected_total.is_none() {
                    if let Some(sep) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        if let Ok(head_s) = std::str::from_utf8(&raw[..sep]) {
                            for line in head_s.split("\r\n").skip(1) {
                                if let Some((k, v)) = line.split_once(':') {
                                    if k.trim().eq_ignore_ascii_case("content-length") {
                                        if let Ok(cl) = v.trim().parse::<usize>() {
                                            expected_total = Some(sep + 4 + cl);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut
                    || (e.kind() == std::io::ErrorKind::ConnectionReset
                        && raw.windows(4).any(|w| w == b"\r\n\r\n")) =>
            {
                break;
            }
            Err(e) => return Err(format!("Read WHEP HTTP reply: {e}")),
        }
    }
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or("Incomplete WHEP HTTP response")?;
    let head = std::str::from_utf8(&raw[..sep]).map_err(|_| "Invalid WHEP HTTP headers")?;
    let mut lines = head.split("\r\n");
    let status_line = lines.next().ok_or("Missing WHEP HTTP status line")?;
    let code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or("Invalid WHEP HTTP status code")?;
    let mut location = None;
    let mut etag = None;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("location") {
                location = Some(v.trim().to_string());
            } else if k.trim().eq_ignore_ascii_case("etag") {
                etag = Some(v.trim().to_string());
            }
        }
    }
    let body_bytes = if let Some(total) = expected_total {
        &raw[sep + 4..raw.len().min(total)]
    } else {
        &raw[sep + 4..]
    };
    Ok(ClientHttpReply {
        code,
        location,
        etag,
        body: String::from_utf8_lossy(body_bytes).into_owned(),
    })
}

fn resolve_http_location(
    base_secure: bool,
    base_host: &str,
    base_port: u16,
    location: &str,
) -> (bool, String, u16, String) {
    let trimmed = location.trim();
    if let Ok(parsed) = parse_whep_url(trimmed) {
        return (parsed.secure, parsed.host, parsed.port, parsed.path);
    }
    let path = if trimmed.starts_with('/') {
        trimmed.to_string()
    } else {
        format!("/{trimmed}")
    };
    (base_secure, base_host.to_string(), base_port, path)
}

/// A live `draft-ietf-wish-whep` Studio Viewer client subscribed to a remote
/// WHEP server URL, decoding arriving SRTP video + audio for Studio scenes.
pub struct WhepClientSession {
    pub name: String,
    pub url: String,
    pub location: Option<String>,
    pub etag: Option<String>,
    pub fingerprint: String,
    pub yolo: bool,
    pub stats: Arc<Mutex<WhepSessionStats>>,
    established: Arc<AtomicBool>,
    queue: Arc<Mutex<FrameQueue>>,
    audio_queue: Arc<Mutex<AudioQueue>>,
    stop: Arc<AtomicBool>,
    delete_target: Option<(bool, String, u16, String)>,
    bearer_token: Option<String>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl WhepClientSession {
    /// Subscribe to a remote WHEP server URL (`draft-ietf-wish-whep`) and
    /// complete HTTP signaling, ICE/STUN, DTLS 1.2, and SRTP setup.
    pub fn connect(
        name: &str,
        url: &str,
        token: Option<&str>,
        yolo: bool,
        timeout: Duration,
    ) -> R<Arc<Self>> {
        let parsed = parse_whep_url(url)?;
        let effective_token = token
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_owned)
            .or(parsed.token_from_query.clone());

        let cert_key = P256KeyPair::generate()?;
        let cert_der = cert_key.build_self_signed_cert_der()?;
        let fingerprint = cert_sha256_fingerprint(&cert_der);
        let local_ufrag = random_alnum(8)?;
        let local_pwd = random_alnum(24)?;

        let socket = UdpSocket::bind("0.0.0.0:0")
            .map_err(|e| format!("WHEP viewer UDP bind failed: {e}"))?;
        let local_port = socket
            .local_addr()
            .map_err(|e| format!("WHEP viewer UDP local_addr failed: {e}"))?
            .port();
        let advertised_host = if parsed.host == "127.0.0.1" || parsed.host == "localhost" {
            "127.0.0.1".to_string()
        } else {
            discover_local_ipv4()
        };

        let offer_sdp = build_whep_client_offer(
            &local_ufrag,
            &local_pwd,
            &fingerprint,
            local_port,
            &advertised_host,
        );

        let reply = whep_client_http_request(
            parsed.secure,
            &parsed.host,
            parsed.port,
            "POST",
            &parsed.path,
            effective_token.as_deref(),
            Some("application/sdp"),
            None,
            offer_sdp.as_bytes(),
            timeout,
        )?;
        if reply.code != 201 && reply.code != 200 {
            return Err(format!(
                "WHEP server rejected POST {} with HTTP {}: {}",
                parsed.path,
                reply.code,
                reply.body.trim()
            ));
        }

        let answer = parse_sdp_description(&reply.body)?;
        if !answer.remote_sends() {
            return Err("WHEP server SDP answer offered no sendonly/sendrecv media".into());
        }
        let remote_addr = answer.resolve_media_addr(&parsed.host)?;
        let negotiated = answer.negotiated_media();
        if negotiated.video_pt.is_none() && negotiated.audio_pt.is_none() {
            return Err(
                "WHEP server SDP answer negotiated no supported H.264/Opus/PCMU media".into(),
            );
        }

        // ICE / STUN connectivity check (RFC 5389 / RFC 8445).
        let tx_id = random_bytes::<12>()?;
        let stun_req =
            build_stun_binding_request(&answer.ice_ufrag, &local_ufrag, &answer.ice_pwd, &tx_id);
        let stun_deadline = Instant::now() + timeout.min(Duration::from_secs(6));
        let mut stun_ok = false;
        let mut rx_buf = [0u8; 2048];
        let _ = socket.set_read_timeout(Some(Duration::from_millis(150)));
        while !stun_ok && Instant::now() < stun_deadline {
            let _ = socket.send_to(&stun_req, remote_addr);
            match socket.recv_from(&mut rx_buf) {
                Ok((n, from)) if n >= 20 && is_stun_packet(&rx_buf[..n]) => {
                    let msg_type = u16::from_be_bytes([rx_buf[0], rx_buf[1]]);
                    if msg_type == STUN_BINDING_RESPONSE && &rx_buf[8..20] == &tx_id {
                        stun_ok = true;
                    } else if msg_type == STUN_BINDING_REQUEST {
                        maybe_answer_stun(&socket, &rx_buf[..n], from, &local_pwd);
                    }
                }
                _ => {}
            }
        }
        if !stun_ok {
            return Err(format!(
                "WHEP viewer ICE/STUN check to {remote_addr} timed out"
            ));
        }

        // DTLS 1.2 + use_srtp handshake per remote `a=setup:` role with
        // mandatory remote SHA-256 fingerprint verification.
        let (srtp_rx, srtcp_tx) = if answer.setup == "active" {
            let mut server = DtlsServerHandshake::new(cert_der, cert_key, &local_pwd)?;
            server.expect_client_fingerprint(answer.fingerprint.clone());
            let dtls_deadline = Instant::now() + timeout;
            let mut dtls_buf = [0u8; 2048];
            let _ = socket.set_read_timeout(Some(Duration::from_millis(25)));
            while !server.is_complete() {
                let now = Instant::now();
                if now >= dtls_deadline {
                    return Err("WHEP viewer DTLS server handshake timed out".into());
                }
                match socket.recv_from(&mut dtls_buf) {
                    Ok((n, from)) if n > 0 => {
                        if is_stun_packet(&dtls_buf[..n]) {
                            maybe_answer_stun(&socket, &dtls_buf[..n], from, &local_pwd);
                            continue;
                        }
                        let out = server.on_datagram(&dtls_buf[..n], now)?;
                        for dg in &out {
                            let _ = socket.send_to(dg, from);
                        }
                    }
                    _ => {
                        if server.needs_retransmit(now) {
                            for dg in server.retransmit_flight(now) {
                                let _ = socket.send_to(&dg, remote_addr);
                            }
                        }
                    }
                }
            }
            let keys = server.srtp_keys()?;
            (
                SrtpReceiver::derive(&keys.client_write_key, &keys.client_write_salt),
                SrtpContext::derive(&keys.server_write_key, &keys.server_write_salt),
            )
        } else {
            let keys = run_dtls12_srtp_client_handshake(
                &socket,
                remote_addr,
                &cert_key,
                &cert_der,
                &local_pwd,
                Some(answer.fingerprint.as_str()),
                timeout,
            )?;
            (
                SrtpReceiver::derive(&keys.server_write_key, &keys.server_write_salt),
                SrtpContext::derive(&keys.client_write_key, &keys.client_write_salt),
            )
        };

        let frame_cap = if yolo {
            DEFAULT_FRAME_QUEUE * 64
        } else {
            DEFAULT_FRAME_QUEUE
        };
        let audio_cap = if yolo {
            DEFAULT_AUDIO_QUEUE * 16
        } else {
            DEFAULT_AUDIO_QUEUE
        };
        let jitter_packets = if yolo {
            YOLO_JITTER_PACKETS
        } else {
            DEFAULT_JITTER_PACKETS
        };

        let queue = Arc::new(Mutex::new(FrameQueue::new(frame_cap)));
        let audio_queue = Arc::new(Mutex::new(AudioQueue::new(audio_cap)));
        let stats = Arc::new(Mutex::new(WhepSessionStats::default()));
        let established = Arc::new(AtomicBool::new(true));
        let stop = Arc::new(AtomicBool::new(false));
        let delete_target = reply
            .location
            .as_deref()
            .map(|loc| resolve_http_location(parsed.secure, &parsed.host, parsed.port, loc));

        let mut media = MediaReceiveState::new(
            socket,
            local_pwd,
            srtp_rx,
            srtcp_tx,
            remote_addr,
            negotiated,
            jitter_packets,
        )?;
        let _ = media
            .socket
            .set_read_timeout(Some(Duration::from_millis(10)));

        let session = Arc::new(Self {
            name: name.to_string(),
            url: url.to_string(),
            location: reply.location,
            etag: reply.etag,
            fingerprint,
            yolo,
            stats: stats.clone(),
            established,
            queue: queue.clone(),
            audio_queue: audio_queue.clone(),
            stop: stop.clone(),
            delete_target,
            bearer_token: effective_token,
            thread: Mutex::new(None),
        });

        let handle = std::thread::Builder::new()
            .name(format!("whep-viewer-{name}"))
            .spawn(move || {
                let mut buf = [0u8; 2048];
                while !stop.load(Ordering::Acquire) {
                    let now = Instant::now();
                    match media.socket.recv_from(&mut buf) {
                        Ok((n, from)) if n > 0 => {
                            let pkt = &buf[..n];
                            if is_stun_packet(pkt) {
                                maybe_answer_stun(&media.socket, pkt, from, &media.local_pwd);
                                continue;
                            }
                            media.on_rtp_or_rtcp(pkt, now, &stats);
                        }
                        _ => {}
                    }
                    media.drain_and_decode(Instant::now(), &stats, &queue, &audio_queue, None);
                }
            })
            .map_err(|e| format!("WHEP viewer media thread could not start: {e}"))?;
        *session.thread.lock().unwrap() = Some(handle);

        Ok(session)
    }

    pub fn is_established(&self) -> bool {
        self.established.load(Ordering::Acquire)
    }

    pub fn is_stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    pub fn take_frame(&self) -> Option<Frame> {
        self.queue.lock().unwrap().pop()
    }

    pub fn take_audio(&self, pts_ms: u64) -> Option<AudioChunk> {
        self.audio_queue.lock().unwrap().take_up_to(pts_ms)
    }

    /// Stop the viewer media thread, close its UDP socket, and send
    /// `DELETE <Location>` to the remote WHEP server per `draft-ietf-wish-whep`.
    pub fn disconnect(&self) {
        let was_stopped = self.stop.swap(true, Ordering::AcqRel);
        let handle = self.thread.lock().unwrap().take();
        if let Some(h) = handle {
            if h.thread().id() != std::thread::current().id() {
                let _ = h.join();
            }
        }
        if !was_stopped {
            if let Some((secure, ref host, port, ref path)) = self.delete_target {
                let _ = whep_client_http_request(
                    secure,
                    host,
                    port,
                    "DELETE",
                    path,
                    self.bearer_token.as_deref(),
                    None,
                    self.etag.as_deref(),
                    &[],
                    Duration::from_secs(3),
                );
            }
        }
    }
}

impl Drop for WhepClientSession {
    fn drop(&mut self) {
        self.disconnect();
    }
}

// ============================================================================
// 8. Local signaling endpoint (WHIP RFC 9725 ingest + WHEP egress)
// ============================================================================

/// Configuration for a local WHIP ingest + WHEP egress endpoint.
#[derive(Clone, Debug)]
pub struct WhepEndpointConfig {
    /// Registry name for this endpoint.
    pub name: String,
    /// TCP port for HTTP signaling (`0` picks an ephemeral port).
    pub http_port: u16,
    /// Bind address for HTTP signaling (e.g. `"127.0.0.1"` or `"0.0.0.0"`).
    pub bind: String,
    /// Bearer token required on signaling requests; empty disables auth.
    pub token: String,
    /// Whether this endpoint uses YOLO resource budgets.
    pub yolo: bool,
}

impl Default for WhepEndpointConfig {
    fn default() -> Self {
        Self {
            name: DEFAULT_ENDPOINT.to_string(),
            http_port: 0,
            bind: "127.0.0.1".to_string(),
            token: String::new(),
            yolo: false,
        }
    }
}

/// Local WebRTC signaling server exposing both:
/// - `/whip/<resource>` (RFC 9725 WHIP ingest)
/// - `/whep/<resource>` (`draft-ietf-wish-whep` WHEP egress)
pub struct WhepEndpoint {
    pub name: String,
    pub http_port: u16,
    pub fingerprint: String,
    pub ice_pwd: String,
    config: WhepEndpointConfig,
    sessions: Arc<Mutex<HashMap<String, Arc<WhepSession>>>>,
    hubs: Arc<Mutex<HashMap<String, Arc<Mutex<ResourceEgressHub>>>>>,
    egress_viewers: Arc<Mutex<HashMap<String, Arc<WhepEgressViewer>>>>,
    stop: Arc<AtomicBool>,
    cert_der: Vec<u8>,
    cert_key: P256KeyPair,
    next_id: AtomicU64,
    active_conns: Arc<AtomicUsize>,
    signal_thread: Mutex<Option<JoinHandle<()>>>,
}

static ENDPOINTS: OnceLock<Mutex<HashMap<String, Arc<WhepEndpoint>>>> = OnceLock::new();
static VIEWERS: OnceLock<Mutex<HashMap<String, Arc<WhepClientSession>>>> = OnceLock::new();
static SAVED_PRE_YOLO_BUDGET: OnceLock<Mutex<Option<crate::memory_budget::BudgetConfig>>> =
    OnceLock::new();

fn endpoints() -> &'static Mutex<HashMap<String, Arc<WhepEndpoint>>> {
    ENDPOINTS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn viewers() -> &'static Mutex<HashMap<String, Arc<WhepClientSession>>> {
    VIEWERS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn saved_pre_yolo_budget() -> &'static Mutex<Option<crate::memory_budget::BudgetConfig>> {
    SAVED_PRE_YOLO_BUDGET.get_or_init(|| Mutex::new(None))
}

/// Reconcile the process-wide R16 memory budget mode against active YOLO
/// endpoints and YOLO WHEP viewer sessions, restoring the prior budget cleanly
/// once the last YOLO endpoint/viewer stops.
fn sync_yolo_memory_budget() {
    let any_yolo_ep = endpoints()
        .lock()
        .unwrap()
        .values()
        .any(|ep| ep.config.yolo && !ep.is_stopped());
    let any_yolo_viewer = viewers()
        .lock()
        .unwrap()
        .values()
        .any(|v| v.yolo && !v.is_stopped());
    let want_yolo = any_yolo_ep || any_yolo_viewer;
    let mut saved = saved_pre_yolo_budget().lock().unwrap();
    if want_yolo {
        if saved.is_none() {
            *saved = Some(crate::memory_budget::shared_config());
        }
        crate::memory_budget::apply_shared_config(crate::memory_budget::BudgetConfig::new(
            crate::memory_budget::ResourceMode::Yolo,
        ));
    } else if let Some(prev) = saved.take() {
        crate::memory_budget::apply_shared_config(prev);
    }
}

/// Look up a live local endpoint by name.
pub fn endpoint(name: &str) -> Option<Arc<WhepEndpoint>> {
    endpoints().lock().unwrap().get(name).cloned()
}

/// Look up a live WHEP viewer client by name.
pub fn viewer(name: &str) -> Option<Arc<WhepClientSession>> {
    viewers().lock().unwrap().get(name).cloned()
}

/// Every live local endpoint.
pub fn all_endpoints() -> Vec<Arc<WhepEndpoint>> {
    endpoints().lock().unwrap().values().cloned().collect()
}

/// Discover the primary local non-loopback IPv4 address via routing table lookup
/// without sending any packets, falling back to `127.0.0.1` when offline.
fn discover_local_ipv4() -> String {
    if let Ok(sock) = UdpSocket::bind("0.0.0.0:0") {
        if sock.connect("192.0.2.1:80").is_ok() {
            if let Ok(SocketAddr::V4(v4)) = sock.local_addr() {
                if !v4.ip().is_unspecified() && !v4.ip().is_loopback() {
                    return v4.ip().to_string();
                }
            }
        }
    }
    "127.0.0.1".to_string()
}

impl WhepEndpoint {
    /// Bind the HTTP signaling listener and start serving `/whip/` and `/whep/`.
    pub fn start(config: WhepEndpointConfig) -> R<Arc<Self>> {
        let listener =
            TcpListener::bind((config.bind.as_str(), config.http_port)).map_err(|e| {
                format!(
                    "WHEP/WHIP endpoint could not bind {}:{}: {e}",
                    config.bind, config.http_port
                )
            })?;
        let endpoint = Self::from_bound_listener(config, listener)?;
        let previous = endpoints()
            .lock()
            .unwrap()
            .insert(endpoint.name.clone(), endpoint.clone());
        if let Some(prev) = previous {
            prev.stop_without_registry_remove();
        }
        sync_yolo_memory_budget();
        Ok(endpoint)
    }

    fn from_bound_listener(config: WhepEndpointConfig, listener: TcpListener) -> R<Arc<Self>> {
        let http_port = listener
            .local_addr()
            .map_err(|e| format!("Endpoint could not read its address: {e}"))?
            .port();
        let cert_key = P256KeyPair::generate()?;
        let cert_der = cert_key.build_self_signed_cert_der()?;
        let fingerprint = cert_sha256_fingerprint(&cert_der);
        let ice_pwd = random_alnum(24)?;
        let stop = Arc::new(AtomicBool::new(false));
        let sessions = Arc::new(Mutex::new(HashMap::new()));
        let hubs = Arc::new(Mutex::new(HashMap::new()));
        let egress_viewers = Arc::new(Mutex::new(HashMap::new()));

        let endpoint = Arc::new(Self {
            name: config.name.clone(),
            http_port,
            fingerprint,
            ice_pwd,
            config: config.clone(),
            sessions,
            hubs,
            egress_viewers,
            stop,
            cert_der,
            cert_key,
            next_id: AtomicU64::new(1),
            active_conns: Arc::new(AtomicUsize::new(0)),
            signal_thread: Mutex::new(None),
        });

        let worker = endpoint.clone();
        let handle = std::thread::Builder::new()
            .name(format!("whep-signal-{}", config.name))
            .spawn(move || worker.serve(listener))
            .map_err(|e| format!("Signaling thread could not start: {e}"))?;
        *endpoint.signal_thread.lock().unwrap() = Some(handle);

        Ok(endpoint)
    }

    /// Whether this endpoint has been stopped.
    pub fn is_stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    /// Whether this endpoint runs in YOLO resource mode.
    pub fn is_yolo(&self) -> bool {
        self.config.yolo
    }

    fn stop_without_registry_remove(&self) {
        self.stop.store(true, Ordering::Release);
        let sessions: Vec<Arc<WhepSession>> = {
            let mut map = self.sessions.lock().unwrap();
            map.drain().map(|(_, s)| s).collect()
        };
        for session in sessions {
            session.stop_session();
        }
        let viewers: Vec<Arc<WhepEgressViewer>> = {
            let mut map = self.egress_viewers.lock().unwrap();
            map.drain().map(|(_, v)| v).collect()
        };
        for viewer in viewers {
            viewer.stop_viewer();
        }
        let handle = self.signal_thread.lock().unwrap().take();
        if let Some(h) = handle {
            if h.thread().id() != std::thread::current().id() {
                let _ = h.join();
            }
        }
    }

    /// Stop the endpoint, every ingest session, and every egress viewer cleanly.
    pub fn stop(&self) {
        {
            let mut map = endpoints().lock().unwrap();
            if map
                .get(&self.name)
                .is_some_and(|ep| std::ptr::eq(Arc::as_ptr(ep), self))
            {
                map.remove(&self.name);
            }
        }
        self.stop_without_registry_remove();
        sync_yolo_memory_budget();
    }

    /// Established WHIP publisher resource names on this endpoint.
    pub fn session_list(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .sessions
            .lock()
            .unwrap()
            .values()
            .filter(|session| session.is_established() && !session.is_stopped())
            .map(|session| session.resource.clone())
            .collect();
        names.sort();
        names
    }

    /// Active WHEP egress viewer IDs on this endpoint.
    pub fn viewer_list(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .egress_viewers
            .lock()
            .unwrap()
            .values()
            .filter(|v| !v.is_stopped())
            .map(|v| format!("{}/{}", v.resource, v.viewer_id))
            .collect();
        names.sort();
        names
    }

    /// Look up the live WHIP ingest session for `resource`.
    pub fn session(&self, resource: &str) -> Option<Arc<WhepSession>> {
        self.sessions.lock().unwrap().get(resource).cloned()
    }

    /// Get or create the egress fan-out hub for `resource`.
    fn hub_for(&self, resource: &str) -> Arc<Mutex<ResourceEgressHub>> {
        let mut hubs = self.hubs.lock().unwrap();
        hubs.entry(resource.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(ResourceEgressHub::default())))
            .clone()
    }

    /// Publish an encoded media unit directly to any WHEP egress viewers on `resource`.
    pub fn publish_egress(&self, resource: &str, unit: EgressMediaUnit) {
        let hub = self.hub_for(resource);
        if let Ok(mut guard) = hub.lock() {
            guard.publish(unit);
        };
    }

    fn advertised_host(&self) -> String {
        let bind = self.config.bind.trim();
        if bind.is_empty() || bind == "0.0.0.0" {
            discover_local_ipv4()
        } else {
            bind.to_string()
        }
    }

    fn next_etag(&self) -> String {
        let seq = self.next_id.fetch_add(1, Ordering::Relaxed);
        format!("\"{}-{seq}\"", self.name)
    }

    fn serve(self: Arc<Self>, listener: TcpListener) {
        let _ = listener.set_nonblocking(true);
        while !self.stop.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let prev = self.active_conns.fetch_add(1, Ordering::AcqRel);
                    if prev >= MAX_SIGNALING_CONNECTIONS {
                        self.active_conns.fetch_sub(1, Ordering::AcqRel);
                        let _ = write_http_response(
                            &mut stream,
                            503,
                            "Service Unavailable",
                            "text/plain",
                            CORS_HEADERS,
                            b"Too many concurrent signaling connections",
                        );
                        continue;
                    }
                    let worker = self.clone();
                    let counter = self.active_conns.clone();
                    if std::thread::Builder::new()
                        .name("whep-conn".to_string())
                        .spawn(move || {
                            let _ = worker.handle_connection(stream);
                            counter.fetch_sub(1, Ordering::AcqRel);
                        })
                        .is_err()
                    {
                        self.active_conns.fetch_sub(1, Ordering::AcqRel);
                    }
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    }

    fn handle_connection(self: Arc<Self>, mut stream: TcpStream) -> R<()> {
        let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));

        let request = match read_http_request(&mut stream) {
            Ok(req) => req,
            Err(HttpReadError::PayloadTooLarge(msg)) => {
                return write_http_response(
                    &mut stream,
                    413,
                    "Payload Too Large",
                    "text/plain",
                    CORS_HEADERS,
                    msg.as_bytes(),
                );
            }
            Err(HttpReadError::BadRequest(msg)) => {
                return write_http_response(
                    &mut stream,
                    400,
                    "Bad Request",
                    "text/plain",
                    CORS_HEADERS,
                    msg.as_bytes(),
                );
            }
            Err(HttpReadError::Io(msg)) => return Err(msg),
        };

        let method = request.method.as_str();
        let path_only = request
            .path
            .split('?')
            .next()
            .unwrap_or(request.path.as_str());

        if method == "OPTIONS" {
            return write_http_response(&mut stream, 204, "No Content", "", CORS_HEADERS, &[]);
        }

        if !self.authorized(&request) {
            let mut hdrs = CORS_HEADERS.to_vec();
            hdrs.push(("WWW-Authenticate", "Bearer realm=\"webrtc\""));
            return write_http_response(
                &mut stream,
                401,
                "Unauthorized",
                "text/plain",
                &hdrs,
                b"Missing or invalid Bearer token",
            );
        }

        // Route 1: RFC 9725 WHIP Ingest (`/whip/<resource>`)
        if let Some(resource) = path_only.strip_prefix("/whip/") {
            let resource = resource.trim_matches('/');
            if resource.is_empty() || resource.contains('/') {
                return write_http_response(
                    &mut stream,
                    404,
                    "Not Found",
                    "text/plain",
                    CORS_HEADERS,
                    b"WHIP resource path must be /whip/<resource>",
                );
            }
            return match method {
                "POST" => self.handle_whip_post(&mut stream, resource, &request),
                "PATCH" => self.handle_whip_patch(&mut stream, resource, &request),
                "DELETE" => {
                    let removed = self.sessions.lock().unwrap().remove(resource);
                    if let Some(session) = removed {
                        session.stop_session();
                        write_http_response(&mut stream, 200, "OK", "", CORS_HEADERS, &[])
                    } else {
                        write_http_response(
                            &mut stream,
                            404,
                            "Not Found",
                            "text/plain",
                            CORS_HEADERS,
                            b"WHIP session not found",
                        )
                    }
                }
                "GET" => {
                    let body = match self.session(resource) {
                        Some(s) => json!({
                            "protocol": "whip",
                            "rfc": "RFC 9725",
                            "resource": resource,
                            "state": if s.is_established() { "connected" } else { "pending" },
                        })
                        .to_string(),
                        None => json!({
                            "protocol": "whip",
                            "rfc": "RFC 9725",
                            "resource": resource,
                            "state": "absent",
                        })
                        .to_string(),
                    };
                    write_http_response(
                        &mut stream,
                        200,
                        "OK",
                        "application/json",
                        CORS_HEADERS,
                        body.as_bytes(),
                    )
                }
                _ => write_http_response(
                    &mut stream,
                    405,
                    "Method Not Allowed",
                    "text/plain",
                    CORS_HEADERS,
                    b"Allowed: POST, PATCH, DELETE, GET, OPTIONS",
                ),
            };
        }

        // Route 2: `draft-ietf-wish-whep` WHEP Egress (`/whep/<resource>` and
        // `/whep/<resource>/viewers/<viewer_id>`).
        if let Some(rest) = path_only.strip_prefix("/whep/") {
            let rest = rest.trim_matches('/');
            if rest.is_empty() {
                return write_http_response(
                    &mut stream,
                    404,
                    "Not Found",
                    "text/plain",
                    CORS_HEADERS,
                    b"WHEP resource path must be /whep/<resource>",
                );
            }
            if let Some((resource, viewer_id)) = rest.split_once("/viewers/") {
                if resource.is_empty() || viewer_id.is_empty() || viewer_id.contains('/') {
                    return write_http_response(
                        &mut stream,
                        404,
                        "Not Found",
                        "text/plain",
                        CORS_HEADERS,
                        b"Invalid WHEP viewer resource path",
                    );
                }
                return match method {
                    "PATCH" => self.handle_whep_viewer_patch(&mut stream, viewer_id, &request),
                    "DELETE" => {
                        let removed = self.egress_viewers.lock().unwrap().remove(viewer_id);
                        if let Some(viewer) = removed {
                            viewer.stop_viewer();
                            write_http_response(&mut stream, 200, "OK", "", CORS_HEADERS, &[])
                        } else {
                            write_http_response(
                                &mut stream,
                                404,
                                "Not Found",
                                "text/plain",
                                CORS_HEADERS,
                                b"WHEP viewer session not found",
                            )
                        }
                    }
                    "GET" => {
                        let body = match self.egress_viewers.lock().unwrap().get(viewer_id) {
                            Some(v) => {
                                let st = v.stats();
                                json!({
                                    "protocol": "whep",
                                    "spec": "draft-ietf-wish-whep",
                                    "resource": v.resource,
                                    "viewer_id": v.viewer_id,
                                    "state": if v.is_established() { "connected" } else { "pending" },
                                    "video_packets": st.video_packets,
                                    "audio_packets": st.audio_packets,
                                })
                                .to_string()
                            }
                            None => json!({
                                "protocol": "whep",
                                "resource": resource,
                                "viewer_id": viewer_id,
                                "state": "absent",
                            })
                            .to_string(),
                        };
                        write_http_response(
                            &mut stream,
                            200,
                            "OK",
                            "application/json",
                            CORS_HEADERS,
                            body.as_bytes(),
                        )
                    }
                    _ => write_http_response(
                        &mut stream,
                        405,
                        "Method Not Allowed",
                        "text/plain",
                        CORS_HEADERS,
                        b"Allowed: PATCH, DELETE, GET, OPTIONS",
                    ),
                };
            }
            if rest.contains('/') {
                return write_http_response(
                    &mut stream,
                    404,
                    "Not Found",
                    "text/plain",
                    CORS_HEADERS,
                    b"Unknown WHEP sub-resource",
                );
            }
            let resource = rest;
            return match method {
                "POST" => self.handle_whep_egress_post(&mut stream, resource, &request),
                "GET" => {
                    let viewer_count = self
                        .egress_viewers
                        .lock()
                        .unwrap()
                        .values()
                        .filter(|v| v.resource == resource && !v.is_stopped())
                        .count();
                    let body = json!({
                        "protocol": "whep",
                        "spec": "draft-ietf-wish-whep",
                        "resource": resource,
                        "publisher_active": self.session(resource).is_some_and(|s| s.is_established()),
                        "viewers": viewer_count,
                    })
                    .to_string();
                    write_http_response(
                        &mut stream,
                        200,
                        "OK",
                        "application/json",
                        CORS_HEADERS,
                        body.as_bytes(),
                    )
                }
                _ => write_http_response(
                    &mut stream,
                    405,
                    "Method Not Allowed",
                    "text/plain",
                    CORS_HEADERS,
                    b"Allowed: POST, GET, OPTIONS",
                ),
            };
        }

        write_http_response(
            &mut stream,
            404,
            "Not Found",
            "text/plain",
            CORS_HEADERS,
            b"Use /whip/<resource> (RFC 9725 ingest) or /whep/<resource> (WHEP egress)",
        )
    }

    fn authorized(&self, request: &HttpRequest) -> bool {
        if self.config.token.is_empty() {
            return true;
        }
        let Some(header) = request.header("authorization") else {
            return false;
        };
        let Some(value) = header
            .strip_prefix("Bearer ")
            .or_else(|| header.strip_prefix("bearer "))
        else {
            return false;
        };
        value.trim() == self.config.token
    }

    /// Handle RFC 9725 `POST /whip/<resource>` from a remote publisher.
    fn handle_whip_post(
        self: Arc<Self>,
        stream: &mut TcpStream,
        resource: &str,
        request: &HttpRequest,
    ) -> R<()> {
        if let Some(ct) = request.header("content-type") {
            let mime = ct.split(';').next().unwrap_or("").trim();
            if !mime.is_empty() && !mime.eq_ignore_ascii_case("application/sdp") {
                return write_http_response(
                    stream,
                    415,
                    "Unsupported Media Type",
                    "text/plain",
                    CORS_HEADERS,
                    b"WHIP POST requires Content-Type: application/sdp",
                );
            }
        }
        let Ok(sdp) = std::str::from_utf8(&request.body) else {
            return write_http_response(
                stream,
                400,
                "Bad Request",
                "text/plain",
                CORS_HEADERS,
                b"WHIP SDP offer must be valid UTF-8",
            );
        };
        let offer = match parse_whep_offer(sdp) {
            Ok(o) => o,
            Err(e) => {
                return write_http_response(
                    stream,
                    400,
                    "Bad Request",
                    "text/plain",
                    CORS_HEADERS,
                    e.as_bytes(),
                );
            }
        };
        if !offer.remote_sends() {
            return write_http_response(
                stream,
                406,
                "Not Acceptable",
                "text/plain",
                CORS_HEADERS,
                b"WHIP ingest expects a sendonly/sendrecv publisher offer; use /whep/<resource> for WHEP egress viewing",
            );
        }

        let socket = match UdpSocket::bind("0.0.0.0:0") {
            Ok(s) => s,
            Err(e) => {
                return write_http_response(
                    stream,
                    500,
                    "Internal Server Error",
                    "text/plain",
                    CORS_HEADERS,
                    format!("WHIP media socket failed: {e}").as_bytes(),
                );
            }
        };
        let media_port = match socket.local_addr() {
            Ok(a) => a.port(),
            Err(e) => {
                return write_http_response(
                    stream,
                    500,
                    "Internal Server Error",
                    "text/plain",
                    CORS_HEADERS,
                    format!("WHIP media socket address failed: {e}").as_bytes(),
                );
            }
        };
        let ice_ufrag = random_alnum(8)?;
        let mut server =
            DtlsServerHandshake::new(self.cert_der.clone(), self.cert_key.clone(), &self.ice_pwd)?;
        server.expect_client_fingerprint(offer.fingerprint.clone());

        let (answer, negotiated) = build_sdp_answer_for_direction(
            &offer,
            SdpDirection::RecvOnly,
            &ice_ufrag,
            &self.ice_pwd,
            &self.fingerprint,
            media_port,
            &self.advertised_host(),
        );
        if negotiated.video_pt.is_none() && negotiated.audio_pt.is_none() {
            return write_http_response(
                stream,
                406,
                "Not Acceptable",
                "text/plain",
                CORS_HEADERS,
                b"No mutually supported H.264/Opus/PCMU codec in WHIP offer",
            );
        }

        let frame_cap = if self.config.yolo {
            DEFAULT_FRAME_QUEUE * 64
        } else {
            DEFAULT_FRAME_QUEUE
        };
        let audio_cap = if self.config.yolo {
            DEFAULT_AUDIO_QUEUE * 16
        } else {
            DEFAULT_AUDIO_QUEUE
        };
        let jitter_packets = if self.config.yolo {
            YOLO_JITTER_PACKETS
        } else {
            DEFAULT_JITTER_PACKETS
        };

        let queue = Arc::new(Mutex::new(FrameQueue::new(frame_cap)));
        let audio_queue = Arc::new(Mutex::new(AudioQueue::new(audio_cap)));
        let hub = self.hub_for(resource);
        let stop = Arc::new(AtomicBool::new(false));
        let etag = self.next_etag();
        let session = Arc::new(WhepSession::new(
            resource.to_string(),
            etag.clone(),
            queue,
            audio_queue,
            hub,
            stop,
        ));

        // Stop any replaced session cleanly before installing the new one (P1-5).
        let previous = self
            .sessions
            .lock()
            .unwrap()
            .insert(resource.to_string(), session.clone());
        if let Some(old) = previous {
            old.stop_session();
        }

        let runner = session.clone();
        let endpoint_stop = self.stop.clone();
        let handle = std::thread::Builder::new()
            .name(format!("whip-media-{resource}"))
            .spawn(move || {
                run_whip_ingest_loop(
                    socket,
                    server,
                    negotiated,
                    jitter_packets,
                    runner,
                    endpoint_stop,
                );
            })
            .map_err(|e| format!("WHIP media thread could not start: {e}"))?;
        *session.thread.lock().unwrap() = Some(handle);

        let location = format!("/whip/{resource}");
        let mut hdrs = CORS_HEADERS.to_vec();
        hdrs.push(("Location", location.as_str()));
        hdrs.push(("ETag", etag.as_str()));
        write_http_response(
            stream,
            201,
            "Created",
            "application/sdp",
            &hdrs,
            answer.as_bytes(),
        )
    }

    fn handle_whip_patch(
        self: Arc<Self>,
        stream: &mut TcpStream,
        resource: &str,
        request: &HttpRequest,
    ) -> R<()> {
        if self.session(resource).is_none() {
            return write_http_response(
                stream,
                404,
                "Not Found",
                "text/plain",
                CORS_HEADERS,
                b"WHIP session not found",
            );
        }
        let ct = request
            .header("content-type")
            .unwrap_or("")
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        if !ct.eq_ignore_ascii_case("application/trickle-ice-sdpfrag") {
            return write_http_response(
                stream,
                415,
                "Unsupported Media Type",
                "text/plain",
                CORS_HEADERS,
                b"WHIP PATCH expects application/trickle-ice-sdpfrag",
            );
        }
        write_http_response(stream, 204, "No Content", "", CORS_HEADERS, &[])
    }

    /// Handle `draft-ietf-wish-whep` `POST /whep/<resource>` from a remote WHEP viewer.
    ///
    /// Supports both client-offer (`Content-Type: application/sdp` with `recvonly`/`sendrecv`)
    /// and server-offer (empty `POST` returning `201 Created` `sendonly` offer, completed via
    /// `PATCH /whep/<resource>/viewers/<id>` with `application/sdp` answer).
    fn handle_whep_egress_post(
        self: Arc<Self>,
        stream: &mut TcpStream,
        resource: &str,
        request: &HttpRequest,
    ) -> R<()> {
        let is_empty_server_offer = request.body.iter().all(|b| b.is_ascii_whitespace());

        let socket = match UdpSocket::bind("0.0.0.0:0") {
            Ok(s) => s,
            Err(e) => {
                return write_http_response(
                    stream,
                    500,
                    "Internal Server Error",
                    "text/plain",
                    CORS_HEADERS,
                    format!("WHEP egress socket failed: {e}").as_bytes(),
                );
            }
        };
        let media_port = match socket.local_addr() {
            Ok(a) => a.port(),
            Err(e) => {
                return write_http_response(
                    stream,
                    500,
                    "Internal Server Error",
                    "text/plain",
                    CORS_HEADERS,
                    format!("WHEP egress socket address failed: {e}").as_bytes(),
                );
            }
        };
        let ice_ufrag = random_alnum(8)?;
        let mut server =
            DtlsServerHandshake::new(self.cert_der.clone(), self.cert_key.clone(), &self.ice_pwd)?;

        let (sdp_out, negotiated) = if is_empty_server_offer {
            let offer_sdp = build_whep_server_offer(
                &ice_ufrag,
                &self.ice_pwd,
                &self.fingerprint,
                media_port,
                &self.advertised_host(),
            );
            (
                offer_sdp,
                NegotiatedMedia {
                    video_pt: Some(96),
                    audio_pt: Some(111),
                    audio_codec: Some(WhepAudioCodec::Opus),
                },
            )
        } else {
            if let Some(ct) = request.header("content-type") {
                let mime = ct.split(';').next().unwrap_or("").trim();
                if !mime.is_empty() && !mime.eq_ignore_ascii_case("application/sdp") {
                    return write_http_response(
                        stream,
                        415,
                        "Unsupported Media Type",
                        "text/plain",
                        CORS_HEADERS,
                        b"WHEP POST requires Content-Type: application/sdp or empty body",
                    );
                }
            }
            let Ok(sdp) = std::str::from_utf8(&request.body) else {
                return write_http_response(
                    stream,
                    400,
                    "Bad Request",
                    "text/plain",
                    CORS_HEADERS,
                    b"WHEP SDP offer must be valid UTF-8",
                );
            };
            let offer = match parse_whep_offer(sdp) {
                Ok(o) => o,
                Err(e) => {
                    return write_http_response(
                        stream,
                        400,
                        "Bad Request",
                        "text/plain",
                        CORS_HEADERS,
                        e.as_bytes(),
                    );
                }
            };
            if !offer.remote_receives() {
                return write_http_response(
                    stream,
                    406,
                    "Not Acceptable",
                    "text/plain",
                    CORS_HEADERS,
                    b"WHEP egress expects a recvonly/sendrecv viewer offer or empty POST; use /whip/<resource> for RFC 9725 WHIP publishing",
                );
            }
            server.expect_client_fingerprint(offer.fingerprint.clone());
            let (answer, neg) = build_sdp_answer_for_direction(
                &offer,
                SdpDirection::SendOnly,
                &ice_ufrag,
                &self.ice_pwd,
                &self.fingerprint,
                media_port,
                &self.advertised_host(),
            );
            if neg.video_pt.is_none() && neg.audio_pt.is_none() {
                return write_http_response(
                    stream,
                    406,
                    "Not Acceptable",
                    "text/plain",
                    CORS_HEADERS,
                    b"No mutually supported H.264/Opus/PCMU codec in WHEP viewer offer",
                );
            }
            (answer, neg)
        };

        let seq = self.next_id.fetch_add(1, Ordering::Relaxed);
        let viewer_id = format!("viewer-{seq}");
        let etag = self.next_etag();
        let hub = self.hub_for(resource);

        let viewer = Arc::new(WhepEgressViewer {
            viewer_id: viewer_id.clone(),
            resource: resource.to_string(),
            etag: etag.clone(),
            established: AtomicBool::new(false),
            stop: Arc::new(AtomicBool::new(false)),
            media_queue: Arc::new(Mutex::new(VecDeque::new())),
            pending_fingerprint: Arc::new(Mutex::new(None)),
            stats: Arc::new(Mutex::new(WhepEgressStats::default())),
            thread: Mutex::new(None),
        });

        hub.lock().unwrap().attach_viewer(viewer.clone());
        self.egress_viewers
            .lock()
            .unwrap()
            .insert(viewer_id.clone(), viewer.clone());

        let v_clone = viewer.clone();
        let hub_clone = hub.clone();
        let ep_stop = self.stop.clone();
        let handle = std::thread::Builder::new()
            .name(format!("whep-egress-{viewer_id}"))
            .spawn(move || {
                run_whep_egress_loop(socket, server, negotiated, v_clone, hub_clone, ep_stop);
            })
            .map_err(|e| format!("WHEP egress thread could not start: {e}"))?;
        *viewer.thread.lock().unwrap() = Some(handle);

        let location = format!("/whep/{resource}/viewers/{viewer_id}");
        let mut hdrs = CORS_HEADERS.to_vec();
        hdrs.push(("Location", location.as_str()));
        hdrs.push(("ETag", etag.as_str()));
        write_http_response(
            stream,
            201,
            "Created",
            "application/sdp",
            &hdrs,
            sdp_out.as_bytes(),
        )
    }

    fn handle_whep_viewer_patch(
        self: Arc<Self>,
        stream: &mut TcpStream,
        viewer_id: &str,
        request: &HttpRequest,
    ) -> R<()> {
        let Some(viewer) = self.egress_viewers.lock().unwrap().get(viewer_id).cloned() else {
            return write_http_response(
                stream,
                404,
                "Not Found",
                "text/plain",
                CORS_HEADERS,
                b"WHEP viewer session not found",
            );
        };
        let ct = request
            .header("content-type")
            .unwrap_or("")
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        if ct.eq_ignore_ascii_case("application/sdp") {
            let Ok(sdp) = std::str::from_utf8(&request.body) else {
                return write_http_response(
                    stream,
                    400,
                    "Bad Request",
                    "text/plain",
                    CORS_HEADERS,
                    b"WHEP SDP answer must be valid UTF-8",
                );
            };
            let answer = match parse_whep_offer(sdp) {
                Ok(a) => a,
                Err(e) => {
                    return write_http_response(
                        stream,
                        400,
                        "Bad Request",
                        "text/plain",
                        CORS_HEADERS,
                        e.as_bytes(),
                    );
                }
            };
            viewer.apply_patch_answer(&answer);
            return write_http_response(stream, 204, "No Content", "", CORS_HEADERS, &[]);
        }
        if ct.eq_ignore_ascii_case("application/trickle-ice-sdpfrag") {
            return write_http_response(stream, 204, "No Content", "", CORS_HEADERS, &[]);
        }
        write_http_response(
            stream,
            415,
            "Unsupported Media Type",
            "text/plain",
            CORS_HEADERS,
            b"WHEP PATCH expects application/sdp or application/trickle-ice-sdpfrag",
        )
    }
}

/// One parsed HTTP signaling request.
struct HttpRequest {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl HttpRequest {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

enum HttpReadError {
    BadRequest(String),
    PayloadTooLarge(String),
    Io(String),
}

/// Read one HTTP request head and body, rejecting oversized `Content-Length`
/// immediately before buffering.
fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest, HttpReadError> {
    let mut raw = Vec::new();
    let mut buf = [0u8; 4096];
    let mut head_end = None;
    while head_end.is_none() {
        let n = stream
            .read(&mut buf)
            .map_err(|e| HttpReadError::Io(format!("Signaling read failed: {e}")))?;
        if n == 0 {
            break;
        }
        raw.extend_from_slice(&buf[..n]);
        head_end = raw.windows(4).position(|w| w == b"\r\n\r\n").map(|i| i + 4);
        if head_end.is_none() && raw.len() > 16 * 1024 {
            return Err(HttpReadError::BadRequest(
                "HTTP request headers exceed 16 KiB".into(),
            ));
        }
    }
    let head_end = head_end.ok_or_else(|| {
        HttpReadError::BadRequest("Incomplete HTTP signaling request headers".into())
    })?;
    let head = String::from_utf8_lossy(&raw[..head_end]).into_owned();
    let mut lines = head.split("\r\n");
    let request_line = lines.next().unwrap_or_default();
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_string();
    let path = parts.next().unwrap_or_default().to_string();
    if method.is_empty() || path.is_empty() {
        return Err(HttpReadError::BadRequest(
            "Malformed HTTP request line".into(),
        ));
    }
    let mut headers = Vec::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    let content_length: usize = match headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
    {
        Some((_, v)) => v
            .trim()
            .parse()
            .map_err(|_| HttpReadError::BadRequest("Invalid Content-Length header".into()))?,
        None => 0,
    };
    if content_length > MAX_SDP_BYTES {
        return Err(HttpReadError::PayloadTooLarge(format!(
            "HTTP request body {content_length} bytes exceeds limit {MAX_SDP_BYTES}"
        )));
    }
    let mut body = raw[head_end..].to_vec();
    if body.len() > MAX_SDP_BYTES {
        return Err(HttpReadError::PayloadTooLarge(format!(
            "HTTP request body exceeds limit {MAX_SDP_BYTES}"
        )));
    }
    while body.len() < content_length {
        let remaining = content_length - body.len();
        let to_read = remaining.min(buf.len());
        let n = stream
            .read(&mut buf[..to_read])
            .map_err(|e| HttpReadError::Io(format!("Signaling body read failed: {e}")))?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&buf[..n]);
    }
    body.truncate(content_length);
    Ok(HttpRequest {
        method,
        path,
        headers,
        body,
    })
}

fn write_http_response(
    stream: &mut TcpStream,
    code: u16,
    reason: &str,
    content_type: &str,
    extra: &[(&str, &str)],
    body: &[u8],
) -> R<()> {
    let mut head = format!("HTTP/1.1 {code} {reason}\r\n");
    if !content_type.is_empty() {
        head.push_str(&format!("Content-Type: {content_type}\r\n"));
    }
    for (k, v) in extra {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str(&format!("Content-Length: {}\r\n", body.len()));
    head.push_str("Connection: close\r\n\r\n");
    stream
        .write_all(head.as_bytes())
        .map_err(|e| format!("Signaling write failed: {e}"))?;
    if !body.is_empty() {
        stream
            .write_all(body)
            .map_err(|e| format!("Signaling body write failed: {e}"))?;
    }
    let _ = stream.flush();
    Ok(())
}

// ============================================================================
// 9. Studio FrameSource (local ingest, named WHEP viewer, or remote WHEP URL)
// ============================================================================

/// Target parsed from a Studio `SourceKind::WhepStream` scene source id.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WhepSourceTarget {
    /// Local endpoint ingest resource (`whep:<endpoint>/<resource>`, `whep:<resource>`,
    /// or `whip:<endpoint>/<resource>`), or named viewer (`whep:viewer/<name>`).
    Local { endpoint: String, resource: String },
    /// Direct remote `draft-ietf-wish-whep` URL (`whep://...`, `wheps://...`,
    /// `http://...`, `https://...`).
    RemoteUrl(String),
}

enum WhepFrameSourceMode {
    Local {
        endpoint_name: String,
        resource: String,
        endpoint: Option<Arc<WhepEndpoint>>,
        session: Option<Arc<WhepSession>>,
        viewer: Option<Arc<WhepClientSession>>,
    },
    DirectViewer(Arc<WhepClientSession>),
}

/// Studio scene source backed by either:
/// - a live `draft-ietf-wish-whep` viewer subscribed to a remote WHEP URL, OR
/// - a local RFC 9725 WHIP ingest session (auto-recovering on endpoint restart
///   or publisher reconnect!).
///
/// Delivers both decoded BGRA video frames (`read_frame`) and 48 kHz stereo
/// PCM audio (`take_audio`).
pub struct WhepFrameSource {
    mode: WhepFrameSourceMode,
    stop: Arc<AtomicBool>,
}

impl WhepFrameSource {
    /// Bind lazily to a local endpoint resource or named viewer (`endpoint == "viewer"`).
    pub fn connect(endpoint_name: &str, resource: &str, stop: Arc<AtomicBool>) -> R<Self> {
        Ok(Self {
            mode: WhepFrameSourceMode::Local {
                endpoint_name: endpoint_name.to_string(),
                resource: resource.to_string(),
                endpoint: None,
                session: None,
                viewer: None,
            },
            stop,
        })
    }

    /// Connect directly to a remote `draft-ietf-wish-whep` URL as a Studio source.
    pub fn connect_url(url: &str, token: Option<&str>, stop: Arc<AtomicBool>) -> R<Self> {
        let client = WhepClientSession::connect(
            "studio-source",
            url,
            token,
            false,
            Duration::from_secs(15),
        )?;
        Ok(Self {
            mode: WhepFrameSourceMode::DirectViewer(client),
            stop,
        })
    }

    fn refresh_local(&mut self) {
        let WhepFrameSourceMode::Local {
            endpoint_name,
            resource,
            endpoint: ep_slot,
            session: sess_slot,
            viewer: viewer_slot,
        } = &mut self.mode
        else {
            return;
        };

        if endpoint_name == "viewer" {
            let need_refresh = viewer_slot.as_ref().is_none_or(|v| v.is_stopped());
            if need_refresh {
                *viewer_slot = viewer(resource);
            }
            return;
        }

        // Refresh endpoint handle if stopped or replaced in the global registry.
        let current_ep = endpoint(endpoint_name);
        let ep_changed = match (&*ep_slot, &current_ep) {
            (Some(old), Some(cur)) => old.is_stopped() || !Arc::ptr_eq(old, cur),
            (None, Some(_)) => true,
            (Some(old), None) => old.is_stopped(),
            (None, None) => false,
        };
        if ep_changed {
            *ep_slot = current_ep;
            *sess_slot = None;
        }

        // Refresh session handle if stopped or replaced by a reconnected publisher.
        if let Some(ep) = ep_slot.as_ref() {
            let current_sess = ep.session(resource);
            let sess_changed = match (&*sess_slot, &current_sess) {
                (Some(old), Some(cur)) => old.is_stopped() || !Arc::ptr_eq(old, cur),
                (None, Some(_)) => true,
                (Some(old), None) => old.is_stopped(),
                (None, None) => false,
            };
            if sess_changed {
                *sess_slot = current_sess;
            }
        } else if viewer_slot.as_ref().is_none_or(|v| v.is_stopped()) {
            // Also allow `whep:<viewer_name>` to bind directly to a named WHEP viewer.
            *viewer_slot = viewer(resource);
        }
    }
}

impl FrameSource for WhepFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        if self.stop.load(Ordering::Acquire) {
            return Ok(None);
        }
        self.refresh_local();
        match &self.mode {
            WhepFrameSourceMode::Local {
                session, viewer, ..
            } => {
                if let Some(s) = session.as_ref() {
                    return Ok(s.take_frame());
                }
                if let Some(v) = viewer.as_ref() {
                    return Ok(v.take_frame());
                }
                Ok(None)
            }
            WhepFrameSourceMode::DirectViewer(v) => Ok(v.take_frame()),
        }
    }

    fn take_audio(&mut self, pts_ms: u64) -> R<Option<AudioChunk>> {
        if self.stop.load(Ordering::Acquire) {
            return Ok(None);
        }
        self.refresh_local();
        match &self.mode {
            WhepFrameSourceMode::Local {
                session, viewer, ..
            } => {
                if let Some(s) = session.as_ref() {
                    return Ok(s.take_audio(pts_ms));
                }
                if let Some(v) = viewer.as_ref() {
                    return Ok(v.take_audio(pts_ms));
                }
                Ok(None)
            }
            WhepFrameSourceMode::DirectViewer(v) => Ok(v.take_audio(pts_ms)),
        }
    }
}

/// Established WebRTC sources across all local ingest endpoints and active WHEP
/// viewer clients, as `(endpoint_or_viewer, resource)` pairs.
pub fn established_sessions() -> Vec<(String, String)> {
    let mut out = Vec::new();
    for ep in endpoints().lock().unwrap().values() {
        if ep.is_stopped() {
            continue;
        }
        for session in ep.sessions.lock().unwrap().values() {
            if session.is_established() && !session.is_stopped() {
                out.push((ep.name.clone(), session.resource.clone()));
            }
        }
    }
    for v in viewers().lock().unwrap().values() {
        if v.is_established() && !v.is_stopped() {
            out.push(("viewer".to_string(), v.name.clone()));
        }
    }
    out.sort();
    out
}

/// Parse a Studio `SourceKind::WhepStream` id into either a remote WHEP URL or
/// a local endpoint/viewer target.
pub fn parse_source_target(id: &str) -> R<WhepSourceTarget> {
    let trimmed = id.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("whep://")
        || lower.starts_with("wheps://")
        || lower.starts_with("http://")
        || lower.starts_with("https://")
    {
        parse_whep_url(trimmed)?;
        return Ok(WhepSourceTarget::RemoteUrl(trimmed.to_string()));
    }
    let (endpoint, resource) = parse_source_id(trimmed)?;
    Ok(WhepSourceTarget::Local { endpoint, resource })
}

/// Parse a `whep:<endpoint>/<resource>`, `whep:<resource>`, or
/// `whip:<endpoint>/<resource>` Studio scene source id into `(endpoint, resource)`.
pub fn parse_source_id(id: &str) -> R<(String, String)> {
    let trimmed = id.trim();
    let rest = trimmed
        .strip_prefix("whep:")
        .or_else(|| trimmed.strip_prefix("whip:"))
        .ok_or_else(|| format!("{id} is not a WHEP/WHIP scene source"))?;
    if rest.starts_with("//") {
        return Err(format!(
            "{id} is a remote WHEP URL; use parse_source_target"
        ));
    }
    match rest.split_once('/') {
        Some((endpoint, resource)) => {
            if endpoint.is_empty() || resource.is_empty() {
                return Err(format!(
                    "WHEP scene source {id} is missing its resource name"
                ));
            }
            Ok((endpoint.to_string(), resource.to_string()))
        }
        None if !rest.is_empty() => Ok((DEFAULT_ENDPOINT.to_string(), rest.to_string())),
        None => Err(format!(
            "WHEP scene source {id} is missing its resource name"
        )),
    }
}

// ============================================================================
// 10. Operation surface (CLI, MCP --serve, and Operations UI)
// ============================================================================

/// Start, stop, connect, disconnect, or inspect the WHEP studio viewer and
/// local WHIP/WHEP signaling endpoint.
pub fn operation(x: &Value) -> Result<Value, String> {
    let action = x
        .get("action")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("status")
        .to_ascii_lowercase();
    let name = x
        .get("name")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_ENDPOINT)
        .to_string();

    match action.as_str() {
        "start" => {
            let bind = x
                .get("bind")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("127.0.0.1")
                .to_string();
            let http_port = x.get("http_port").and_then(|v| v.as_u64()).unwrap_or(0) as u16;
            let token = x
                .get("token")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string();
            let yolo = x.get("yolo").and_then(|v| v.as_bool()).unwrap_or(false);
            let config = WhepEndpointConfig {
                name: name.clone(),
                http_port,
                bind: bind.clone(),
                token,
                yolo,
            };

            // Bind the replacement listener BEFORE stopping the running endpoint
            // whenever possible so an invalid bind/occupied port never destroys
            // a live endpoint (P2-5). Only stop first when restarting in-place
            // on the exact same explicit non-zero port already held by `name`.
            let same_explicit_port = endpoint(&name).is_some_and(|existing| {
                config.http_port != 0
                    && existing.http_port == config.http_port
                    && existing.config.bind == config.bind
            });
            if same_explicit_port {
                if let Some(existing) = endpoint(&name) {
                    existing.stop();
                }
            }
            let started = WhepEndpoint::start(config)?;
            Ok(json!({
                "endpoint": started.name,
                "bind": started.config.bind,
                "http_port": started.http_port,
                "fingerprint": started.fingerprint,
                "whip_path": "/whip/<resource>",
                "whep_path": "/whep/<resource>",
                "state": "listening",
                "resource_mode": if started.is_yolo() { "yolo" } else { "standard" },
            }))
        }
        "stop" => match endpoint(&name) {
            Some(existing) => {
                existing.stop();
                let mode = crate::memory_budget::shared_config().mode.key();
                Ok(json!({
                    "endpoint": name,
                    "state": "stopped",
                    "resource_mode": mode,
                }))
            }
            None => {
                let mode = crate::memory_budget::shared_config().mode.key();
                Ok(json!({
                    "endpoint": name,
                    "state": "absent",
                    "resource_mode": mode,
                }))
            }
        },
        "connect" => {
            let url = x
                .get("url")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("WHEP viewer connect requires a non-empty url")?;
            let token = x
                .get("token")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let yolo = x.get("yolo").and_then(|v| v.as_bool()).unwrap_or(false);

            // Connect the new viewer before disconnecting any existing viewer of
            // the same name so a failed connect does not tear down a live feed.
            let client =
                WhepClientSession::connect(&name, url, token, yolo, Duration::from_secs(15))?;
            let previous = viewers()
                .lock()
                .unwrap()
                .insert(name.clone(), client.clone());
            if let Some(old) = previous {
                old.disconnect();
            }
            sync_yolo_memory_budget();
            Ok(json!({
                "endpoint": client.name,
                "role": "viewer",
                "url": client.url,
                "location": client.location,
                "etag": client.etag,
                "fingerprint": client.fingerprint,
                "state": "connected",
                "resource_mode": if client.yolo { "yolo" } else { "standard" },
            }))
        }
        "disconnect" => {
            let removed = viewers().lock().unwrap().remove(&name);
            match removed {
                Some(existing) => {
                    existing.disconnect();
                    sync_yolo_memory_budget();
                    let mode = crate::memory_budget::shared_config().mode.key();
                    Ok(json!({
                        "endpoint": name,
                        "role": "viewer",
                        "state": "disconnected",
                        "resource_mode": mode,
                    }))
                }
                None => {
                    let mode = crate::memory_budget::shared_config().mode.key();
                    Ok(json!({
                        "endpoint": name,
                        "role": "viewer",
                        "state": "absent",
                        "resource_mode": mode,
                    }))
                }
            }
        }
        "status" => {
            if let Some(existing) = endpoint(&name) {
                let viewer_obj = viewer(&name).map(|v| {
                    let st = *v.stats.lock().unwrap();
                    json!({
                        "url": v.url,
                        "location": v.location,
                        "state": if v.is_established() { "connected" } else { "pending" },
                        "frames": st.frames,
                        "audio_chunks": st.audio_chunks,
                    })
                });
                let mut obj = json!({
                    "endpoint": existing.name,
                    "bind": existing.config.bind,
                    "http_port": existing.http_port,
                    "fingerprint": existing.fingerprint,
                    "whip_path": "/whip/<resource>",
                    "whep_path": "/whep/<resource>",
                    "state": "listening",
                    "resource_mode": if existing.is_yolo() { "yolo" } else { "standard" },
                    "sessions": existing.session_list(),
                    "viewers": existing.viewer_list(),
                });
                if let Some(v) = viewer_obj {
                    obj["viewer"] = v;
                }
                Ok(obj)
            } else if let Some(v) = viewer(&name) {
                let st = *v.stats.lock().unwrap();
                Ok(json!({
                    "endpoint": v.name,
                    "role": "viewer",
                    "url": v.url,
                    "location": v.location,
                    "fingerprint": v.fingerprint,
                    "state": if v.is_established() { "connected" } else { "pending" },
                    "resource_mode": if v.yolo { "yolo" } else { "standard" },
                    "sessions": [v.name],
                    "packets": st.packets,
                    "audio_packets": st.audio_packets,
                    "lost": st.lost,
                    "nacks": st.nacks,
                    "plis": st.plis,
                    "units": st.units,
                    "frames": st.frames,
                    "audio_chunks": st.audio_chunks,
                }))
            } else {
                let mode = crate::memory_budget::shared_config().mode.key();
                Ok(json!({
                    "endpoint": name,
                    "state": "absent",
                    "resource_mode": mode,
                    "sessions": [],
                }))
            }
        }
        "sessions" => {
            let mut out = Vec::new();
            let mut egress_out = Vec::new();
            let mut found = false;
            if let Some(existing) = endpoint(&name) {
                found = true;
                for session in existing.sessions.lock().unwrap().values() {
                    let stats = *session.stats.lock().unwrap();
                    out.push(json!({
                        "role": "whip_ingest",
                        "resource": session.resource,
                        "state": if session.is_established() { "connected" } else { "pending" },
                        "packets": stats.packets,
                        "audio_packets": stats.audio_packets,
                        "lost": stats.lost,
                        "nacks": stats.nacks,
                        "plis": stats.plis,
                        "units": stats.units,
                        "frames": stats.frames,
                        "audio_chunks": stats.audio_chunks,
                    }));
                }
                for ev in existing.egress_viewers.lock().unwrap().values() {
                    let stats = ev.stats();
                    egress_out.push(json!({
                        "role": "whep_egress_viewer",
                        "resource": ev.resource,
                        "viewer_id": ev.viewer_id,
                        "state": if ev.is_established() { "connected" } else { "pending" },
                        "video_packets": stats.video_packets,
                        "audio_packets": stats.audio_packets,
                        "nack_retransmits": stats.nack_retransmits,
                        "pli_requests": stats.pli_requests,
                    }));
                }
            }
            if let Some(v) = viewer(&name) {
                found = true;
                let stats = *v.stats.lock().unwrap();
                out.push(json!({
                    "role": "whep_viewer",
                    "resource": v.name,
                    "url": v.url,
                    "state": if v.is_established() { "connected" } else { "pending" },
                    "packets": stats.packets,
                    "audio_packets": stats.audio_packets,
                    "lost": stats.lost,
                    "nacks": stats.nacks,
                    "plis": stats.plis,
                    "units": stats.units,
                    "frames": stats.frames,
                    "audio_chunks": stats.audio_chunks,
                }));
            }
            if !found {
                return Err(format!("WHEP endpoint or viewer {name} is not running"));
            }
            let mode = endpoint(&name)
                .map(|e| if e.is_yolo() { "yolo" } else { "standard" })
                .or_else(|| viewer(&name).map(|v| if v.yolo { "yolo" } else { "standard" }))
                .unwrap_or("standard");
            Ok(json!({
                "endpoint": name,
                "resource_mode": mode,
                "sessions": out,
                "viewers": egress_out,
            }))
        }
        other => Err(format!("Unknown WHEP action {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use super::super::encoder::{Packet, PacketKind, PacketSink};
    use super::super::stream::{Endpoint, StreamTracks};
    use super::super::whip::WhipStreamSink;
    use crate::media_pipeline::compute::ComputeTopology;
    use crate::media_pipeline::h264::{H264EncoderConfig, RateControlMode, RealH264Encoder};
    use crate::media_pipeline::types::MemoryPolicy;

    /// A publisher offer in the shape an RFC 9725 WHIP client sends.
    fn publisher_offer() -> String {
        "v=0\r\n\
         o=- 1 2 IN IP4 127.0.0.1\r\n\
         s=-\r\n\
         t=0 0\r\n\
         a=group:BUNDLE 0\r\n\
         m=video 40000 UDP/TLS/RTP/SAVPF 102\r\n\
         c=IN IP4 127.0.0.1\r\n\
         a=ice-ufrag:pubufr\r\n\
         a=ice-pwd:publisherpassword1234\r\n\
         a=fingerprint:sha-256 11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00\r\n\
         a=setup:actpass\r\n\
         a=mid:v0\r\n\
         a=sendonly\r\n\
         a=rtcp-mux\r\n\
         a=rtpmap:102 H264/90000\r\n\
         a=candidate:1 1 udp 2122260223 127.0.0.1 40000 typ host\r\n"
            .to_string()
    }

    fn post_raw(port: u16, path: &str, body: &str, token: Option<&str>) -> String {
        let mut stream =
            TcpStream::connect(("127.0.0.1", port)).expect("the endpoint accepts connections");
        let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
        let mut request = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/sdp\r\nContent-Length: {}\r\nConnection: close\r\n",
            body.len()
        );
        if let Some(token) = token {
            request.push_str(&format!("Authorization: Bearer {token}\r\n"));
        }
        request.push_str("\r\n");
        request.push_str(body);
        stream
            .write_all(request.as_bytes())
            .expect("the request is sent");
        let mut raw = Vec::new();
        let _ = stream.read_to_end(&mut raw);
        String::from_utf8_lossy(&raw).into_owned()
    }

    fn delete_raw(port: u16, path: &str, token: Option<&str>) -> String {
        let mut stream =
            TcpStream::connect(("127.0.0.1", port)).expect("the endpoint accepts connections");
        let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
        let mut request =
            format!("DELETE {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n");
        if let Some(token) = token {
            request.push_str(&format!("Authorization: Bearer {token}\r\n"));
        }
        request.push_str("\r\n");
        stream
            .write_all(request.as_bytes())
            .expect("delete request is sent");
        let mut raw = Vec::new();
        let _ = stream.read_to_end(&mut raw);
        String::from_utf8_lossy(&raw).into_owned()
    }

    #[test]
    fn whep_offer_parses_media_sections_codecs_and_rfc3264_answer() {
        let offer = parse_whep_offer(&publisher_offer()).expect("the offer parses");
        assert_eq!(offer.ice_ufrag, "pubufr");
        assert_eq!(offer.ice_pwd, "publisherpassword1234");
        assert_eq!(offer.setup, "actpass");
        assert_eq!(offer.video_codec.as_deref(), Some("h264/90000"));
        assert_eq!(offer.audio_codec, None);
        assert_eq!(offer.media.len(), 1);
        assert_eq!(offer.media[0].kind, "video");
        assert_eq!(offer.media[0].mid.as_deref(), Some("v0"));

        // RFC 3264 §6: 1 m= line in offer => exact 1 m= line in answer, echoing mid & PT 102!
        let answer = build_whep_sdp_answer(
            &offer,
            "localufr",
            "localpassword1234567",
            "AABBCCDDEEFF",
            5004,
            "127.0.0.1",
        );
        let m_lines: Vec<&str> = answer.lines().filter(|l| l.starts_with("m=")).collect();
        assert_eq!(
            m_lines.len(),
            1,
            "RFC 3264 m= count must match offer: {answer}"
        );
        assert!(
            answer.contains("m=video 5004 UDP/TLS/RTP/SAVPF 102"),
            "{answer}"
        );
        assert!(answer.contains("a=mid:v0"), "{answer}");
        assert!(answer.contains("a=group:BUNDLE v0"), "{answer}");
        assert!(answer.contains("a=rtpmap:102 H264/90000"), "{answer}");
        assert!(answer.contains("a=recvonly"), "{answer}");
        assert!(!answer.contains("a=sendonly"), "{answer}");

        // Offer without fingerprint or with setup:passive is refused.
        let without_fp = publisher_offer().replace(
            "a=fingerprint:sha-256 11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00\r\n",
            "",
        );
        assert!(parse_whep_offer(&without_fp).is_err());
        let passive = publisher_offer().replace("a=setup:actpass", "a=setup:passive");
        assert!(parse_whep_offer(&passive).is_err());
    }

    #[test]
    fn whep_jitter_buffer_handles_16bit_wraparound_and_discards_stale_packets() {
        let mut buffer = JitterBuffer::new(8);
        let now = Instant::now();
        // Cross the 16-bit boundary cleanly via unwrapped extended indices.
        buffer.insert(65_535, 9000, vec![1], false, now);
        buffer.insert(65_536, 9000, vec![2], true, now);
        let (p1, l1) = buffer.take(now, Duration::from_millis(50)).unwrap();
        assert_eq!(p1.payload, vec![1]);
        assert!(l1.is_empty());
        let (p2, l2) = buffer.take(now, Duration::from_millis(50)).unwrap();
        assert_eq!(p2.payload, vec![2]);
        assert!(l2.is_empty());

        // Inserting a stale packet behind next_seq (65_537) must be silently
        // dropped without stalling or generating bogus NACKs.
        buffer.insert(65_530, 6000, vec![99], false, now);
        buffer.insert(65_537, 12000, vec![3], true, now);
        let (p3, l3) = buffer.take(now, Duration::from_millis(50)).unwrap();
        assert_eq!(p3.payload, vec![3]);
        assert!(
            l3.is_empty(),
            "stale packet must not cause NACK storm: {l3:?}"
        );

        // Genuine gap reports missing sequence after delay budget expires.
        buffer.insert(65_539, 15000, vec![5], true, now);
        assert!(buffer.take(now, Duration::from_millis(50)).is_none());
        let (p5, lost) = buffer
            .take(now + Duration::from_millis(60), Duration::from_millis(50))
            .unwrap();
        assert_eq!(p5.payload, vec![5]);
        assert_eq!(lost, vec![65_538u64 as u16]);
    }

    #[test]
    fn whep_clock_tracker_computes_exact_90khz_pts_across_32bit_wraparound() {
        let mut clock = RtpClockTracker::new(90_000);
        assert_eq!(clock.pts_ms(0xFFFF_F800), 0);
        // +3600 ticks @ 90 kHz = 40 ms (wraps past u32::MAX!).
        assert_eq!(clock.pts_ms(0xFFFF_F800u32.wrapping_add(3_600)), 40);
        // +7200 ticks = 80 ms.
        assert_eq!(clock.pts_ms(0xFFFF_F800u32.wrapping_add(7_200)), 80);
    }

    #[test]
    fn whep_h264_depacketizer_preserves_multi_slice_frames_resets_fu_on_loss_and_tracks_sps_change()
    {
        let mut dep = H264Depacketizer::default();
        // STAP-A carrying SPS + PPS.
        let stap_a = [24u8, 0, 4, 0x67, 0x42, 0xE0, 0x1F, 0, 2, 0x68, 0xCE];
        assert!(dep.push_with_timestamp(9000, &stap_a, false).is_empty());
        let gen1 = dep.param_gen();

        // Multi-slice IDR frame: two type-5 NAL units with same RTP timestamp.
        let slice1 = [0x65u8, 0x88, 0x84, 0x21];
        let slice2 = [0x65u8, 0x99, 0x01, 0x02];
        assert!(dep.push_with_timestamp(9000, &slice1, false).is_empty());
        let units = dep.push_with_timestamp(9000, &slice2, true);
        assert_eq!(units.len(), 1);
        assert_eq!(
            units[0].1.len(),
            2,
            "multi-slice frame must preserve every slice NAL"
        );
        assert!(access_unit_is_keyframe(&units[0].1));

        // Mid-stream SPS change bumps param_gen so decoder re-initializes.
        let new_sps = [0x67u8, 0x42, 0xE0, 0x28];
        dep.push_with_timestamp(12000, &new_sps, false);
        assert_ne!(dep.param_gen(), gen1, "SPS update must bump param_gen");

        // Packet loss resets dangling FU-A so next end fragment cannot corrupt a NAL.
        assert!(dep
            .push_with_timestamp(15000, &[0x7C, 0x85, 0xAA, 0xBB], false)
            .is_empty());
        dep.on_packet_loss();
        let units = dep.push_with_timestamp(15000, &[0x7C, 0x45, 0xCC], true);
        assert!(
            units.is_empty(),
            "orphan FU-A end fragment after loss must be discarded"
        );
    }

    #[test]
    fn whep_srtp_receiver_guards_roc_underflow_replay_window_and_per_ssrc_bundle() {
        let mk = [0x11u8; 16];
        let ms = [0x22u8; 14];
        let mut tx = SrtpContext::derive(&mk, &ms);
        let mut rx = SrtpReceiver::derive(&mk, &ms);

        let make_rtp = |ssrc: u32, seq: u16, payload: &[u8]| {
            let mut rtp = vec![0x80, 96];
            rtp.extend_from_slice(&seq.to_be_bytes());
            rtp.extend_from_slice(&9000u32.to_be_bytes());
            rtp.extend_from_slice(&ssrc.to_be_bytes());
            rtp.extend_from_slice(payload);
            rtp
        };

        // 1. ROC == 0 underflow guard: first packet seq=10, then spoofed/late seq=65530.
        let p10 = tx.protect_rtp(&make_rtp(0xAAAA_0001, 10, b"v10")).unwrap();
        assert!(rx.unprotect_rtp(&p10).is_ok());
        // Construct a packet at seq=65530 with roc=0; receiver must reject underflow without corrupting roc.
        let mut tx_bad = SrtpContext::derive(&mk, &ms);
        let p_old = tx_bad
            .protect_rtp(&make_rtp(0xAAAA_0001, 65530, b"old"))
            .unwrap();
        assert!(rx.unprotect_rtp(&p_old).is_err());
        let p11 = tx.protect_rtp(&make_rtp(0xAAAA_0001, 11, b"v11")).unwrap();
        assert!(
            rx.unprotect_rtp(&p11).is_ok(),
            "ROC must stay intact after rejected ROC-0 underflow"
        );

        // 2. Sliding 128-packet replay window: replaying p10 after >130 packets MUST fail!
        for seq in 12u16..150u16 {
            let pkt = tx.protect_rtp(&make_rtp(0xAAAA_0001, seq, b"ok")).unwrap();
            assert!(rx.unprotect_rtp(&pkt).is_ok());
        }
        assert!(
            rx.unprotect_rtp(&p10).is_err(),
            "packet behind 128-packet sliding replay window must be rejected"
        );

        // 3. Per-SSRC BUNDLE isolation: audio SSRC at seq 1 interleaved with video SSRC at seq 150.
        let a1 = tx.protect_rtp(&make_rtp(0xBBBB_0002, 1, b"opus1")).unwrap();
        let v150 = tx
            .protect_rtp(&make_rtp(0xAAAA_0001, 150, b"v150"))
            .unwrap();
        let a2 = tx.protect_rtp(&make_rtp(0xBBBB_0002, 2, b"opus2")).unwrap();
        assert_eq!(&rx.unprotect_rtp(&a1).unwrap()[12..], b"opus1");
        assert_eq!(&rx.unprotect_rtp(&v150).unwrap()[12..], b"v150");
        assert_eq!(&rx.unprotect_rtp(&a2).unwrap()[12..], b"opus2");
    }

    #[test]
    fn whep_rtcp_nack_and_rr_wire_format_conform_to_rfc3550_and_rfc4585() {
        let nack = build_rtcp_nack(0x1111_2222, 0x3333_4444, &[10, 11, 12, 15, 40]);
        let words = u16::from_be_bytes([nack[2], nack[3]]) as usize;
        assert_eq!(
            (words + 1) * 4,
            nack.len(),
            "RTCP NACK length word must match exact byte size"
        );
        let parsed = parse_rtcp_compound(&nack);
        assert_eq!(parsed.nack_seqs, vec![10, 11, 12, 15, 40]);

        let rr =
            build_rtcp_receiver_report(0x1111_2222, 0x3333_4444, 64, 12, 0x0001_0005, 42, 1, 2);
        assert_eq!(rr[0], 0x81, "RR must carry V=2 and RC=1");
        assert_eq!(rr[1], 201);
        assert_eq!(u16::from_be_bytes([rr[2], rr[3]]), 7);
        assert_eq!(rr.len(), 32);
        let parsed_rr = parse_rtcp_compound(&rr);
        assert_eq!(parsed_rr.rr_fraction_lost, Some(64));
    }

    #[test]
    fn whep_dtls_server_enforces_wire_framing_client_auth_and_retransmit_seq_numbers() {
        let srv_key = P256KeyPair::generate().unwrap();
        let srv_cert = srv_key.build_self_signed_cert_der().unwrap();
        let cli_key = P256KeyPair::generate().unwrap();
        let cli_cert = cli_key.build_self_signed_cert_der().unwrap();
        let cli_fp = cert_sha256_fingerprint_hex(&cli_cert);

        let mut server = DtlsServerHandshake::new(srv_cert, srv_key, "localpwd1234").unwrap();
        server.expect_client_fingerprint(cli_fp);

        // 1. Cookie exchange + ServerHello + CertificateRequest wire framing check (P0-3).
        let now = Instant::now();
        let cr = [0x42u8; 32];
        let ch0 = make_dtls_hs(HS_CLIENT_HELLO, 0, &build_client_hello_body(&cr, &[]));
        let hvr_dgs = server
            .on_datagram(&encode_dtls_record(CT_HANDSHAKE, 0, 0, &ch0), now)
            .unwrap();
        assert_eq!(hvr_dgs.len(), 1);
        let hvr_recs = parse_dtls_records(&hvr_dgs[0]);
        let cookie_len = hvr_recs[0].payload[12 + 2] as usize;
        let cookie = hvr_recs[0].payload[15..15 + cookie_len].to_vec();

        // Retransmitting HVR advances record sequence number (P1-7).
        assert!(server.needs_retransmit(now + Duration::from_millis(600)));
        let hvr_rtx = server.retransmit_flight(now + Duration::from_millis(600));
        assert_eq!(hvr_rtx.len(), 1);
        assert_ne!(
            &hvr_dgs[0][5..11],
            &hvr_rtx[0][5..11],
            "retransmitted DTLS record must carry a fresh sequence number"
        );
        // Backoff doubled to 1000 ms.
        assert!(!server.needs_retransmit(now + Duration::from_millis(1200)));

        let ch1 = make_dtls_hs(HS_CLIENT_HELLO, 1, &build_client_hello_body(&cr, &cookie));
        let srv_flight = server
            .on_datagram(
                &encode_dtls_record(CT_HANDSHAKE, 0, 1, &ch1),
                now + Duration::from_millis(700),
            )
            .unwrap();
        assert_eq!(srv_flight.len(), 5);

        let sh_rec = &parse_dtls_records(&srv_flight[0])[0];
        let (_, has_use_srtp) = parse_dtls_server_hello(&sh_rec.payload[12..])
            .expect("ServerHello extensions including use_srtp must be strictly RFC 5764 valid");
        assert!(has_use_srtp);

        let cr_rec = &parse_dtls_records(&srv_flight[3])[0];
        validate_dtls_certificate_request(&cr_rec.payload[12..])
            .expect("CertificateRequest must include TLS 1.2 supported_signature_algorithms");

        // 2. Attempting to bypass client Certificate by sending ClientKeyExchange directly MUST fail (P0-4).
        let ecdhe = P256KeyPair::generate().unwrap();
        let mut cke_body = vec![65u8];
        cke_body.extend_from_slice(&ecdhe.pub_point.to_uncompressed());
        let cke_msg = make_dtls_hs(HS_CLIENT_KEY_EXCHANGE, 2, &cke_body);
        assert!(
            server
                .on_datagram(
                    &encode_dtls_record(CT_HANDSHAKE, 0, 2, &cke_msg),
                    now + Duration::from_millis(800),
                )
                .is_err(),
            "DTLS server must reject ClientKeyExchange without verified client Certificate"
        );
    }

    #[test]
    fn whep_http_signaling_enforces_protocol_direction_and_http_error_responses() {
        let ep = WhepEndpoint::start(WhepEndpointConfig {
            name: "http-dir-test".to_string(),
            http_port: 0,
            bind: "127.0.0.1".to_string(),
            token: "secret-tok".to_string(),
            yolo: false,
        })
        .expect("endpoint starts");
        let port = ep.http_port;

        // Unauthorized request returns 401.
        let unauth = post_raw(port, "/whip/cam1", &publisher_offer(), None);
        assert!(unauth.starts_with("HTTP/1.1 401"), "{unauth}");

        // Invalid SDP returns 400 Bad Request (never drops connection!).
        let bad = post_raw(port, "/whip/cam1", "not-sdp", Some("secret-tok"));
        assert!(bad.starts_with("HTTP/1.1 400"), "expected 400: {bad}");

        // Sending a publisher sendonly offer to /whep/cam1 is refused with 406 (P0-2).
        let wrong_proto = post_raw(port, "/whep/cam1", &publisher_offer(), Some("secret-tok"));
        assert!(
            wrong_proto.starts_with("HTTP/1.1 406"),
            "sendonly publisher offer on /whep/ must return 406: {wrong_proto}"
        );

        // Sending a viewer recvonly offer to /whip/cam1 is refused with 406 (P0-2).
        let viewer_offer = build_whep_client_offer(
            "vufr",
            "viewerpassword123456",
            "11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00",
            50000,
            "127.0.0.1",
        );
        let wrong_whip = post_raw(port, "/whip/cam1", &viewer_offer, Some("secret-tok"));
        assert!(
            wrong_whip.starts_with("HTTP/1.1 406"),
            "recvonly viewer offer on /whip/ must return 406: {wrong_whip}"
        );

        // Valid WHIP publisher POST /whip/cam1 returns 201 Created + Location + ETag + a=recvonly.
        let whip_ok = post_raw(port, "/whip/cam1", &publisher_offer(), Some("secret-tok"));
        assert!(whip_ok.starts_with("HTTP/1.1 201"), "{whip_ok}");
        assert!(whip_ok.contains("Location: /whip/cam1"), "{whip_ok}");
        assert!(whip_ok.contains("ETag: "), "{whip_ok}");
        assert!(whip_ok.contains("a=recvonly"), "{whip_ok}");

        // Duplicate POST replaces & stops the prior session cleanly (P1-5).
        let first_session = ep.session("cam1").unwrap();
        let whip_ok2 = post_raw(port, "/whip/cam1", &publisher_offer(), Some("secret-tok"));
        assert!(whip_ok2.starts_with("HTTP/1.1 201"), "{whip_ok2}");
        assert!(
            first_session.is_stopped(),
            "replaced WHIP session must be stopped to avoid media thread leak"
        );

        // DELETE stops the active session cleanly (P1-5).
        let second_session = ep.session("cam1").unwrap();
        let del = delete_raw(port, "/whip/cam1", Some("secret-tok"));
        assert!(del.starts_with("HTTP/1.1 200"), "{del}");
        assert!(
            second_session.is_stopped(),
            "deleted WHIP session must stop its media thread"
        );

        // Valid WHEP viewer POST /whep/cam1 returns 201 Created + a=sendonly!
        let whep_ok = post_raw(port, "/whep/cam1", &viewer_offer, Some("secret-tok"));
        assert!(whep_ok.starts_with("HTTP/1.1 201"), "{whep_ok}");
        assert!(
            whep_ok.contains("Location: /whep/cam1/viewers/"),
            "{whep_ok}"
        );
        assert!(whep_ok.contains("a=sendonly"), "{whep_ok}");

        // Empty POST /whep/cam1 triggers draft-ietf-wish-whep §4.1 server-offer.
        let srv_offer = post_raw(port, "/whep/cam1", "", Some("secret-tok"));
        assert!(srv_offer.starts_with("HTTP/1.1 201"), "{srv_offer}");
        assert!(srv_offer.contains("a=sendonly"), "{srv_offer}");
        assert!(srv_offer.contains("a=setup:actpass"), "{srv_offer}");

        ep.stop();
        assert!(ep.is_stopped());
    }

    #[test]
    fn whep_end_to_end_whip_ingest_and_whep_viewer_client_stream_bundled_video_and_audio() {
        let ep = WhepEndpoint::start(WhepEndpointConfig {
            name: "e2e-full".to_string(),
            http_port: 0,
            bind: "127.0.0.1".to_string(),
            token: "live-tok".to_string(),
            yolo: false,
        })
        .expect("endpoint starts");
        let port = ep.http_port;

        // 1. RFC 9725 WHIP publisher connects to /whip/camera1 with BOTH video + audio!
        let whip_url = format!("whip://127.0.0.1:{port}/whip/camera1?token=live-tok");
        let parsed_whip = Endpoint::parse(&whip_url).expect("WHIP URL parses");
        let mut publisher = WhipStreamSink::connect(
            &parsed_whip,
            StreamTracks::BOTH,
            None,
            Duration::from_secs(15),
        )
        .expect("WHIP publisher completes POST, ICE, DTLS 1.2, and SRTP");

        // 2. Real draft-ietf-wish-whep Studio Viewer Client connects to /whep/camera1!
        let whep_url = format!("whep://127.0.0.1:{port}/whep/camera1");
        let viewer = WhepClientSession::connect(
            "remote-viewer",
            &whep_url,
            Some("live-tok"),
            false,
            Duration::from_secs(15),
        )
        .expect("WHEP viewer client completes POST, ICE, DTLS 1.2, and SRTP");
        assert!(viewer.is_established());
        assert!(viewer
            .location
            .as_deref()
            .unwrap_or("")
            .contains("/whep/camera1/viewers/"));

        // 3. Encode two real H.264 frames (40 ms apart -> 25 fps) + 20 ms stereo PCM audio.
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (width, height) = (160usize, 128usize);
        let config = H264EncoderConfig {
            rate_control: RateControlMode::Cqp { qp: 24 },
            b_frames: 0,
            ..H264EncoderConfig::new(width, height, 25, 4_000)
        };
        let mut encoder = RealH264Encoder::with_config(config);
        let mut y = vec![16u8; width * height];
        let u = vec![128u8; (width / 2) * (height / 2)];
        let v = vec![128u8; (width / 2) * (height / 2)];
        for (index, pixel) in y.iter_mut().enumerate() {
            *pixel = ((index % width) as u8).wrapping_mul(2);
        }
        let mut coded = encoder.encode_picture(&topo, &y, &u, &v, 0, true);
        coded.extend(encoder.encode_picture(&topo, &y, &u, &v, 40_000, false));
        coded.extend(encoder.flush_pictures(&topo));
        assert!(coded.len() >= 2);

        publisher
            .write_packet(&Packet {
                kind: PacketKind::Config,
                pts_ms: 0,
                bytes: encoder.avcc_record(),
            })
            .unwrap();
        publisher
            .write_packet(&Packet {
                kind: PacketKind::KeyFrame,
                pts_ms: 0,
                bytes: coded[0].0.avcc_sample.clone(),
            })
            .unwrap();
        publisher
            .write_packet(&Packet {
                kind: PacketKind::DeltaFrame,
                pts_ms: 40,
                bytes: coded[1].0.avcc_sample.clone(),
            })
            .unwrap();

        // 960 stereo 48 kHz samples (20 ms) of a 440 Hz tone -> Opus CELT packet.
        let mut pcm_bytes = Vec::with_capacity(960 * 4);
        for i in 0..960usize {
            let s = ((i as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 12_000.0) as i16;
            pcm_bytes.extend_from_slice(&s.to_le_bytes());
            pcm_bytes.extend_from_slice(&s.to_le_bytes());
        }
        publisher
            .write_packet(&Packet {
                kind: PacketKind::Audio,
                pts_ms: 0,
                bytes: pcm_bytes,
            })
            .unwrap();

        // 4. Verify BOTH the WHIP ingest session AND the WHEP viewer client decode
        //    real BGRA frames (with exact 90 kHz 40 ms PTS!) AND Opus stereo audio!
        let deadline = Instant::now() + Duration::from_secs(15);
        while Instant::now() < deadline {
            let ingest_ready = ep
                .session("camera1")
                .map(|s| {
                    let st = *s.stats.lock().unwrap();
                    st.frames >= 2 && st.audio_chunks >= 1
                })
                .unwrap_or(false);
            let viewer_ready = {
                let st = *viewer.stats.lock().unwrap();
                st.frames >= 2 && st.audio_chunks >= 1
            };
            if ingest_ready && viewer_ready {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }

        let ingest = ep.session("camera1").expect("ingest session live");
        let f1 = ingest.take_frame().expect("ingest frame 1");
        let f2 = ingest.take_frame().expect("ingest frame 2");
        assert_eq!((f1.width, f1.height), (width as u32, height as u32));
        assert_eq!(f1.pts_ms, 0);
        assert_eq!(f2.pts_ms, 40, "90 kHz PTS delta must be 40 ms (not 1 ms)");
        let a1 = ingest
            .take_audio(100)
            .expect("ingest decoded Opus audio chunk");
        assert_eq!(a1.sample_rate, 48_000);
        assert_eq!(a1.channels, 2);
        assert!(!a1.samples.is_empty());

        let vf1 = viewer.take_frame().expect("WHEP viewer frame 1");
        let vf2 = viewer.take_frame().expect("WHEP viewer frame 2");
        assert_eq!((vf1.width, vf1.height), (width as u32, height as u32));
        assert_eq!(vf1.pts_ms, 0);
        assert_eq!(vf2.pts_ms, 40, "WHEP viewer 90 kHz PTS delta must be 40 ms");
        let va1 = viewer
            .take_audio(100)
            .expect("WHEP viewer decoded Opus audio chunk");
        assert_eq!(va1.sample_rate, 48_000);
        assert_eq!(va1.channels, 2);
        assert!(!va1.samples.is_empty());

        // 5. Disconnect sends DELETE <Location> and closes the viewer on the server.
        viewer.disconnect();
        assert!(viewer.is_stopped());
        let del_deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < del_deadline && !ep.viewer_list().is_empty() {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(
            ep.viewer_list().is_empty(),
            "WHEP viewer DELETE teardown must remove viewer from egress endpoint"
        );

        ep.stop();
        assert!(
            ingest.is_stopped(),
            "endpoint stop must stop ingest media thread"
        );
    }

    #[test]
    fn whep_source_ids_and_remote_urls_parse_cleanly() {
        assert_eq!(
            parse_source_id("whep:default/camera1").unwrap(),
            ("default".to_string(), "camera1".to_string())
        );
        assert_eq!(
            parse_source_id("whep:camera1").unwrap(),
            ("default".to_string(), "camera1".to_string())
        );
        assert_eq!(
            parse_source_id("whip:studio/cam2").unwrap(),
            ("studio".to_string(), "cam2".to_string())
        );
        assert_eq!(
            parse_source_target("whep://127.0.0.1:8889/cam1/whep").unwrap(),
            WhepSourceTarget::RemoteUrl("whep://127.0.0.1:8889/cam1/whep".to_string())
        );
        assert!(parse_source_id("srt:127.0.0.1:9000").is_err());
        assert!(parse_source_id("whep:default/").is_err());
    }

    #[test]
    fn whep_operation_non_destructive_restart_and_yolo_budget_restore() {
        let ep_name = "non-destructive-test";
        let started = operation(&json!({
            "action": "START",
            "name": format!("  {ep_name}  "),
            "bind": "127.0.0.1",
            "http_port": 0,
            "yolo": true,
        }))
        .expect("case-insensitive action and padded name must succeed (P2-4)");
        assert_eq!(started["resource_mode"], "yolo");
        let original_port = started["http_port"].as_u64().unwrap();
        assert_eq!(
            crate::memory_budget::shared_config().mode,
            crate::memory_budget::ResourceMode::Yolo
        );

        // Status must report resource_mode (P2-5).
        let st = operation(&json!({"action": "status", "name": ep_name})).unwrap();
        assert_eq!(st["resource_mode"], "yolo");
        assert_eq!(st["http_port"], json!(original_port));

        // Failing restart (invalid bind) must NOT destroy the running endpoint (P2-5)!
        let bad_restart = operation(&json!({
            "action": "start",
            "name": ep_name,
            "bind": "999.999.999.999",
            "http_port": 0,
        }));
        assert!(bad_restart.is_err());
        let still_up = operation(&json!({"action": "status", "name": ep_name})).unwrap();
        assert_eq!(still_up["state"], "listening");
        assert_eq!(still_up["http_port"], json!(original_port));

        // Stopping must restore the pre-YOLO R16 memory budget (P2-5).
        let stopped = operation(&json!({"action": "stop", "name": ep_name})).unwrap();
        assert_eq!(stopped["state"], "stopped");
        assert_eq!(stopped["resource_mode"], "standard");
        assert_eq!(
            crate::memory_budget::shared_config().mode,
            crate::memory_budget::ResourceMode::Standard
        );
    }
}
