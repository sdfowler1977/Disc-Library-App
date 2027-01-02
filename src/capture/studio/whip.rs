//! Pure-Rust WHIP (RFC 9725 WebRTC-HTTP Ingestion Protocol) sub-second live
//! streaming client.
//!
//! Zero `unsafe` code, zero external binaries, zero third-party WebRTC SDKs:
//!
//! 1. **RFC 9725 HTTP/HTTPS Signaling**: `POST` SDP Offer (`Content-Type:
//!    application/sdp`, optional `Authorization: Bearer <token>`) -> `201 Created`
//!    SDP Answer + `Location` resource URL + `DELETE <Location>` clean teardown.
//! 2. **RFC 5389 / RFC 8445 ICE/STUN**: Binding Request with `USERNAME`,
//!    `PRIORITY`, `ICE-CONTROLLING`, `USE-CANDIDATE`, HMAC-SHA1 `MESSAGE-INTEGRITY`,
//!    and IEEE CRC-32 `FINGERPRINT`, plus server Binding Request responder.
//! 3. **Pure-Rust NIST P-256 (`secp256r1`) ECDHE + ECDSA-SHA256 + X.509v3**:
//!    Generates an ephemeral self-signed DER certificate per session and exports
//!    its exact `a=fingerprint:sha-256` digest in the SDP Offer.
//! 4. **RFC 6347 + RFC 5764 DTLS 1.2 (`TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256`
//!    + `use_srtp` `SRTP_AES128_CM_HMAC_SHA1_80`)**: Completes the UDP DTLS 1.2
//!    handshake (including `HelloVerifyRequest` cookies and retransmits) and
//!    derives client/server SRTP master keys & salts via TLS 1.2 PRF
//!    (`"EXTRACTOR-dtls_srtp"`).
//! 5. **RFC 3711 SRTP & SRTCP (`AES_128_CM_HMAC_SHA1_80`)**: Encrypts RTP and
//!    RTCP payloads via AES-128-ICM and appends 80-bit HMAC-SHA1 authentication tags.
//! 6. **Multi-Codec Video RTP (RFC 6184 H.264, RFC 7798 HEVC/H.265, AOMedia AV1),
//!    RFC 7587 Opus (48 kHz Stereo CELT) & G.711 μ-law (PCMU) Fallback**: Single
//!    NALU, STAP-A / HEVC AP parameter sets, FU-A / HEVC FU / AV1 OBU `Z/Y/W/N`
//!    fragmentation at 1,200-byte MTU, RFC 8285 TWCC one-byte header extensions,
//!    pure-Rust RFC 6716 48 kHz stereo Opus CELT (preferred), and automatic 8 kHz
//!    μ-law fallback.
//! 7. **RTCP Feedback & Congestion Control (RFC 4585 / RFC 5104 / TWCC / REMB)**:
//!    512-packet SRTP NACK retransmission ring, instant PLI/FIR keyframe triggers,
//!    and Receiver Report / REMB / Transport-Wide CC AIMD dynamic bitrate control.

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs, UdpSocket};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use disc_os_ffi::h264_annexb::LiveVideoCodec;

use crate::media_pipeline::opus_celt::{
    opus_max_bitrate_kbps, opus_multistream_channel_mapping, opus_multistream_layout,
    OpusCeltEncoder, OpusMultistreamEncoder, OPUS_FRAME_SAMPLES,
};

use super::super::frame::R;
use super::encoder::{Packet, PacketKind, PacketSink};
use super::stream::{Endpoint, StreamTracks};
use super::webrtc::*;

// ============================================================================
// 7. WebRTC SDP Offer Builder & Answer Parser (H.264 / HEVC / AV1 + Opus + RTCP-FB)
// ============================================================================

const TWCC_EXT_URI: &str =
    "http://www.ietf.org/id/draft-holmer-rmcat-transport-wide-cc-extensions-01";
const DEFAULT_TWCC_EXT_ID: u8 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WhipVideoCodec {
    H264,
    Hevc,
    Av1,
}

impl WhipVideoCodec {
    pub(crate) fn from_live_codec(codec: LiveVideoCodec) -> Self {
        match codec {
            LiveVideoCodec::H264 => Self::H264,
            LiveVideoCodec::Hevc => Self::Hevc,
            LiveVideoCodec::Av1 => Self::Av1,
        }
    }

    pub(crate) fn to_live_codec(self) -> LiveVideoCodec {
        match self {
            Self::H264 => LiveVideoCodec::H264,
            Self::Hevc => LiveVideoCodec::Hevc,
            Self::Av1 => LiveVideoCodec::Av1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WhipAudioCodec {
    /// Studio-grade 48 kHz stereo RFC 6716 Opus CELT (RFC 7587 RTP, 48 kHz clock).
    Opus,
    /// Multichannel (3..=8 ch) 48 kHz RFC 7845 / WebRTC `multiopus` CELT.
    MultiOpus { channels: u8 },
    /// Universal 8 kHz G.711 μ-law fallback (RFC 3550 RTP, 8 kHz clock).
    Pcmu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WhipAudioMode {
    /// Offer `multiopus` + RFC 7587 `opus/48000/2` when input >2ch, and automatically
    /// retry with a strictly RFC 7587 single-track stereo offer if the server rejects it.
    Auto,
    /// Strictly RFC 7587 single-track `opus/48000/2` (+ PCMU fallback), downmixing >2ch cleanly.
    Rfc7587Stereo,
    /// Prefer `draft-shin-avtcore-rtp-multi-opus-05` multichannel negotiation alongside RFC 7587 fallback.
    MultiOpus,
}

impl WhipAudioMode {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "rfc7587_stereo" | "stereo" | "opus" => Self::Rfc7587Stereo,
            "multiopus" | "multichannel" => Self::MultiOpus,
            _ => Self::Auto,
        }
    }
}

/// Auditable record of how WHIP audio negotiation resolved against the remote peer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WhipNegotiationReport {
    pub requested_channels: usize,
    pub negotiated_channels: usize,
    pub negotiated_codec: String,
    pub used_rfc7587_retry: bool,
    pub fallback_reason: Option<String>,
    pub audio_rejected: bool,
    pub etag: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct WhipSdpAnswer {
    pub(crate) remote_ufrag: String,
    pub(crate) remote_pwd: String,
    pub(crate) remote_fingerprint: Option<String>,
    pub(crate) remote_addr: SocketAddr,
    pub(crate) video_pt: u8,
    pub(crate) video_codec: WhipVideoCodec,
    pub(crate) audio_pt: u8,
    pub(crate) audio_codec: WhipAudioCodec,
    pub(crate) audio_rejected: bool,
    pub(crate) twcc_ext_id: Option<u8>,
}

fn push_video_rtcp_fb(sdp: &mut String, pt: u8) {
    sdp.push_str(&format!("a=rtcp-fb:{pt} nack\r\n"));
    sdp.push_str(&format!("a=rtcp-fb:{pt} nack pli\r\n"));
    sdp.push_str(&format!("a=rtcp-fb:{pt} ccm fir\r\n"));
    sdp.push_str(&format!("a=rtcp-fb:{pt} goog-remb\r\n"));
    sdp.push_str(&format!("a=rtcp-fb:{pt} transport-cc\r\n"));
}

fn build_whip_sdp_offer(
    ufrag: &str,
    pwd: &str,
    fingerprint: &str,
    vid_ssrc: u32,
    aud_ssrc: u32,
    tracks: StreamTracks,
    preferred_video: WhipVideoCodec,
    audio_bitrate_kbps: u32,
) -> String {
    build_whip_sdp_offer_multitrack(
        ufrag,
        pwd,
        fingerprint,
        vid_ssrc,
        &[aud_ssrc],
        tracks,
        preferred_video,
        audio_bitrate_kbps,
        2,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_whip_sdp_offer_multitrack(
    ufrag: &str,
    pwd: &str,
    fingerprint: &str,
    vid_ssrc: u32,
    aud_ssrcs: &[u32],
    tracks: StreamTracks,
    preferred_video: WhipVideoCodec,
    audio_bitrate_kbps: u32,
    audio_channels: usize,
) -> String {
    let ch = audio_channels.clamp(1, 8);
    let audio_track_count = if tracks.audio { aud_ssrcs.len().max(1) } else { 0 };
    let mut sdp = String::with_capacity(2048 + audio_track_count * 512);
    let primary_aud_ssrc = aud_ssrcs.first().copied().unwrap_or(2);
    let session_id = u64::from(vid_ssrc) * 1_000_003 + u64::from(primary_aud_ssrc);
    // RFC 7022 ephemeral random CNAME and RFC 8830 MSID stream id (zero product digital trail).
    let session_cname = random_alnum(16).unwrap_or_else(|_| format!("c{session_id:015x}"));
    let session_msid = random_alnum(16).unwrap_or_else(|_| format!("m{session_id:015x}"));
    sdp.push_str("v=0\r\n");
    sdp.push_str(&format!("o=- {session_id} 2 IN IP4 127.0.0.1\r\n"));
    sdp.push_str("s=-\r\n");
    sdp.push_str("t=0 0\r\n");
    let mut mids = Vec::new();
    if tracks.video {
        mids.push("0".to_owned());
    }
    for idx in 0..audio_track_count {
        mids.push((idx + 1).to_string());
    }
    if !mids.is_empty() {
        sdp.push_str(&format!("a=group:BUNDLE {}\r\n", mids.join(" ")));
    }
    sdp.push_str("a=msid-semantic: WMS *\r\n");

    if tracks.video {
        let pt_list = match preferred_video {
            WhipVideoCodec::Av1 => "98 97 96",
            WhipVideoCodec::Hevc => "97 96 98",
            WhipVideoCodec::H264 => "96 97 98",
        };
        sdp.push_str(&format!("m=video 9 UDP/TLS/RTP/SAVPF {pt_list}\r\n"));
        sdp.push_str("c=IN IP4 0.0.0.0\r\n");
        sdp.push_str("a=rtcp:9 IN IP4 0.0.0.0\r\n");
        sdp.push_str(&format!("a=ice-ufrag:{ufrag}\r\n"));
        sdp.push_str(&format!("a=ice-pwd:{pwd}\r\n"));
        sdp.push_str("a=ice-options:trickle\r\n");
        sdp.push_str(&format!("a=fingerprint:sha-256 {fingerprint}\r\n"));
        sdp.push_str("a=setup:actpass\r\n");
        sdp.push_str("a=mid:0\r\n");
        sdp.push_str("a=sendonly\r\n");
        sdp.push_str("a=rtcp-mux\r\n");
        sdp.push_str(&format!("a=extmap:{DEFAULT_TWCC_EXT_ID} {TWCC_EXT_URI}\r\n"));
        // 96: H.264 (RFC 6184)
        sdp.push_str("a=rtpmap:96 H264/90000\r\n");
        sdp.push_str(
            "a=fmtp:96 level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e01f\r\n",
        );
        push_video_rtcp_fb(&mut sdp, 96);
        // 97: HEVC / H.265 (RFC 7798)
        sdp.push_str("a=rtpmap:97 H265/90000\r\n");
        sdp.push_str("a=fmtp:97 profile-id=1;tier-flag=0;level-id=120\r\n");
        push_video_rtcp_fb(&mut sdp, 97);
        // 98: AV1 (AOMedia AV1 RTP)
        sdp.push_str("a=rtpmap:98 AV1/90000\r\n");
        sdp.push_str("a=fmtp:98 profile=0;level-idx=8;tier=0\r\n");
        push_video_rtcp_fb(&mut sdp, 98);
        sdp.push_str(&format!("a=ssrc:{vid_ssrc} cname:{session_cname}\r\n"));
        sdp.push_str(&format!("a=ssrc:{vid_ssrc} msid:{session_msid} video0\r\n"));
    }
    for track_idx in 0..audio_track_count {
        let ssrc = aud_ssrcs
            .get(track_idx)
            .copied()
            .unwrap_or_else(|| primary_aud_ssrc.wrapping_add(track_idx as u32));
        let mid = track_idx + 1;
        let max_stereo_bps = audio_bitrate_kbps
            .clamp(32, opus_max_bitrate_kbps(2))
            .saturating_mul(1_000);
        if ch > 2 {
            let max_multi_bps = audio_bitrate_kbps
                .clamp(32, opus_max_bitrate_kbps(ch))
                .saturating_mul(1_000);
            let (num_streams, coupled_streams) = opus_multistream_layout(ch);
            let mapping_str = opus_multistream_channel_mapping(ch)
                .into_iter()
                .map(|m| m.to_string())
                .collect::<Vec<_>>()
                .join(",");
            sdp.push_str("m=audio 9 UDP/TLS/RTP/SAVPF 112 111 0\r\n");
            sdp.push_str("c=IN IP4 0.0.0.0\r\n");
            sdp.push_str("a=rtcp:9 IN IP4 0.0.0.0\r\n");
            sdp.push_str(&format!("a=ice-ufrag:{ufrag}\r\n"));
            sdp.push_str(&format!("a=ice-pwd:{pwd}\r\n"));
            sdp.push_str("a=ice-options:trickle\r\n");
            sdp.push_str(&format!("a=fingerprint:sha-256 {fingerprint}\r\n"));
            sdp.push_str("a=setup:actpass\r\n");
            sdp.push_str(&format!("a=mid:{mid}\r\n"));
            sdp.push_str("a=sendonly\r\n");
            sdp.push_str("a=rtcp-mux\r\n");
            sdp.push_str(&format!("a=extmap:{DEFAULT_TWCC_EXT_ID} {TWCC_EXT_URI}\r\n"));
            sdp.push_str(&format!("a=rtpmap:112 multiopus/48000/{ch}\r\n"));
            sdp.push_str(&format!(
                "a=fmtp:112 minptime=10;useinbandfec=1;channel_mapping={mapping_str};num_streams={num_streams};coupled_streams={coupled_streams};maxaveragebitrate={max_multi_bps}\r\n"
            ));
            sdp.push_str("a=rtpmap:111 opus/48000/2\r\n");
            sdp.push_str(&format!(
                "a=fmtp:111 minptime=10;useinbandfec=1;stereo=1;sprop-stereo=1;maxaveragebitrate={max_stereo_bps}\r\n"
            ));
            sdp.push_str("a=rtpmap:0 PCMU/8000\r\n");
        } else {
            sdp.push_str("m=audio 9 UDP/TLS/RTP/SAVPF 111 0\r\n");
            sdp.push_str("c=IN IP4 0.0.0.0\r\n");
            sdp.push_str("a=rtcp:9 IN IP4 0.0.0.0\r\n");
            sdp.push_str(&format!("a=ice-ufrag:{ufrag}\r\n"));
            sdp.push_str(&format!("a=ice-pwd:{pwd}\r\n"));
            sdp.push_str("a=ice-options:trickle\r\n");
            sdp.push_str(&format!("a=fingerprint:sha-256 {fingerprint}\r\n"));
            sdp.push_str("a=setup:actpass\r\n");
            sdp.push_str(&format!("a=mid:{mid}\r\n"));
            sdp.push_str("a=sendonly\r\n");
            sdp.push_str("a=rtcp-mux\r\n");
            sdp.push_str(&format!("a=extmap:{DEFAULT_TWCC_EXT_ID} {TWCC_EXT_URI}\r\n"));
            sdp.push_str("a=rtpmap:111 opus/48000/2\r\n");
            sdp.push_str(&format!(
                "a=fmtp:111 minptime=10;useinbandfec=1;stereo=1;sprop-stereo=1;maxaveragebitrate={max_stereo_bps}\r\n"
            ));
            sdp.push_str("a=rtpmap:0 PCMU/8000\r\n");
        }
        sdp.push_str(&format!("a=ssrc:{ssrc} cname:{session_cname}\r\n"));
        sdp.push_str(&format!("a=ssrc:{ssrc} msid:{session_msid} audio{track_idx}\r\n"));
    }
    sdp
}

/// Validate `draft-shin-avtcore-rtp-multi-opus-05` `a=fmtp` stream parameters when present.
fn validate_multiopus_fmtp(channels: u8, fmtp: &str) -> bool {
    let ch = usize::from(channels);
    if !(3..=8).contains(&ch) {
        return false;
    }
    let mut num_streams: Option<usize> = None;
    let mut coupled_streams: Option<usize> = None;
    let mut mapping: Option<Vec<usize>> = None;
    for part in fmtp.split(';') {
        if let Some((k, v)) = part.trim().split_once('=') {
            match k.trim().to_ascii_lowercase().as_str() {
                "num_streams" => {
                    let Ok(n) = v.trim().parse::<usize>() else {
                        return false;
                    };
                    num_streams = Some(n);
                }
                "coupled_streams" => {
                    let Ok(c) = v.trim().parse::<usize>() else {
                        return false;
                    };
                    coupled_streams = Some(c);
                }
                "channel_mapping" => {
                    let mut parsed = Vec::new();
                    for tok in v.split(',') {
                        let Ok(idx) = tok.trim().parse::<usize>() else {
                            return false;
                        };
                        parsed.push(idx);
                    }
                    mapping = Some(parsed);
                }
                _ => {}
            }
        }
    }
    if let (Some(ns), Some(cs)) = (num_streams, coupled_streams) {
        if ns == 0 || cs > ns || ns + cs < ch {
            return false;
        }
        if let Some(ref map) = mapping {
            if map.len() != ch {
                return false;
            }
            let max_decoded = ns + cs;
            if map.iter().any(|&idx| idx != 255 && idx >= max_decoded) {
                return false;
            }
        }
    } else if num_streams.is_some() || coupled_streams.is_some() {
        return false;
    } else if let Some(ref map) = mapping {
        if map.len() != ch {
            return false;
        }
    }
    true
}

pub(crate) fn parse_whip_sdp_answer(
    sdp: &str,
    fallback_host: &str,
    preferred_video: WhipVideoCodec,
) -> R<WhipSdpAnswer> {
    let mut remote_ufrag = String::new();
    let mut remote_pwd = String::new();
    let mut remote_fingerprint: Option<String> = None;
    let mut h264_pt: Option<u8> = None;
    let mut hevc_pt: Option<u8> = None;
    let mut av1_pt: Option<u8> = None;
    let mut audio_m_pts: Vec<u8> = Vec::new();
    let mut audio_rejected = false;
    let mut audio_rtpmaps: std::collections::HashMap<u8, WhipAudioCodec> =
        std::collections::HashMap::new();
    let mut audio_fmtps: std::collections::HashMap<u8, String> = std::collections::HashMap::new();
    let mut twcc_ext_id: Option<u8> = None;
    let mut c_ip: Option<String> = None;
    let mut m_port: Option<u16> = None;
    let mut candidate_addrs: Vec<SocketAddr> = Vec::new();
    let mut current_media = "";

    for raw_line in sdp.lines() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("m=") {
            let mut parts = rest.split_whitespace();
            current_media = parts.next().unwrap_or("");
            if let Some(port_s) = parts.next() {
                if let Ok(port) = port_s.parse::<u16>() {
                    if current_media == "audio" && port == 0 {
                        audio_rejected = true;
                    }
                    if port > 0 && port != 9 && m_port.is_none() {
                        m_port = Some(port);
                    }
                }
            }
            let _proto = parts.next();
            if current_media == "audio" && audio_m_pts.is_empty() && !audio_rejected {
                for pt_tok in parts {
                    if let Ok(pt) = pt_tok.parse::<u8>() {
                        audio_m_pts.push(pt);
                    }
                }
            }
        } else if let Some(rest) = line.strip_prefix("c=IN IP4 ") {
            let ip = rest.split('/').next().unwrap_or("").trim();
            if !ip.is_empty() && ip != "0.0.0.0" && c_ip.is_none() {
                c_ip = Some(ip.to_owned());
            }
        } else if let Some(val) = line.strip_prefix("a=ice-ufrag:") {
            if remote_ufrag.is_empty() {
                remote_ufrag = val.trim().to_owned();
            }
        } else if let Some(val) = line.strip_prefix("a=ice-pwd:") {
            if remote_pwd.is_empty() {
                remote_pwd = val.trim().to_owned();
            }
        } else if let Some(val) = line.strip_prefix("a=fingerprint:sha-256 ") {
            if remote_fingerprint.is_none() {
                remote_fingerprint = Some(val.trim().to_owned());
            }
        } else if let Some(val) = line.strip_prefix("a=extmap:") {
            // a=extmap:<id>[/<dir>] <uri>
            let mut toks = val.split_whitespace();
            if let (Some(id_tok), Some(uri)) = (toks.next(), toks.next()) {
                if uri.contains("transport-wide-cc") {
                    let id_str = id_tok.split('/').next().unwrap_or("");
                    if let Ok(id) = id_str.parse::<u8>() {
                        if (1..=14).contains(&id) && twcc_ext_id.is_none() {
                            twcc_ext_id = Some(id);
                        }
                    }
                }
            }
        } else if let Some(val) = line.strip_prefix("a=rtpmap:") {
            if let Some((pt_str, codec)) = val.split_once(' ') {
                if let Ok(pt) = pt_str.trim().parse::<u8>() {
                    let lc = codec.to_ascii_lowercase();
                    if current_media == "video" {
                        if lc.starts_with("h264/") {
                            h264_pt.get_or_insert(pt);
                        } else if lc.starts_with("h265/") || lc.starts_with("hevc/") {
                            hevc_pt.get_or_insert(pt);
                        } else if lc.starts_with("av1/") {
                            av1_pt.get_or_insert(pt);
                        }
                    } else if current_media == "audio" {
                        if let Some(rest) = lc.strip_prefix("multiopus/48000/") {
                            if let Some(ch) = rest
                                .trim()
                                .parse::<u8>()
                                .ok()
                                .filter(|&c| (3..=8).contains(&c))
                            {
                                audio_rtpmaps
                                    .entry(pt)
                                    .or_insert(WhipAudioCodec::MultiOpus { channels: ch });
                            }
                        } else if lc.starts_with("opus/48000") {
                            audio_rtpmaps.entry(pt).or_insert(WhipAudioCodec::Opus);
                        } else if lc.starts_with("pcmu/") {
                            audio_rtpmaps.entry(pt).or_insert(WhipAudioCodec::Pcmu);
                        }
                    }
                }
            }
        } else if let Some(val) = line.strip_prefix("a=fmtp:") {
            if current_media == "audio" {
                if let Some((pt_str, params)) = val.split_once(' ') {
                    if let Ok(pt) = pt_str.trim().parse::<u8>() {
                        audio_fmtps.entry(pt).or_insert_with(|| params.trim().to_owned());
                    }
                }
            }
        } else if let Some(val) = line.strip_prefix("a=candidate:") {
            let tokens: Vec<&str> = val.split_whitespace().collect();
            if tokens.len() >= 6 && tokens[2].eq_ignore_ascii_case("udp") {
                if let Ok(port) = tokens[5].parse::<u16>() {
                    if let Ok(ip) = tokens[4].parse::<std::net::IpAddr>() {
                        candidate_addrs.push(SocketAddr::new(ip, port));
                    } else if let Ok(mut resolved) = (tokens[4], port).to_socket_addrs() {
                        if let Some(sa) = resolved.next() {
                            candidate_addrs.push(sa);
                        }
                    }
                }
            }
        }
    }

    if remote_ufrag.is_empty() || remote_pwd.is_empty() {
        return Err("WHIP SDP answer missing ice-ufrag or ice-pwd".into());
    }
    let remote_addr = if let Some(sa) = candidate_addrs.iter().find(|a| a.is_ipv4()).copied() {
        sa
    } else if let Some(sa) = candidate_addrs.first().copied() {
        sa
    } else if let Some(port) = m_port {
        let host = c_ip.as_deref().unwrap_or(fallback_host);
        (host, port)
            .to_socket_addrs()
            .map_err(|e| format!("Could not resolve WHIP media address {host}:{port}: {e}"))?
            .next()
            .ok_or("WHIP SDP answer resolved to no UDP media address")?
    } else {
        return Err("WHIP SDP answer contained no UDP ICE candidate".into());
    };

    // Match the preferred codec if accepted by the WHIP server; otherwise pick any accepted codec.
    let (video_codec, video_pt) = match preferred_video {
        WhipVideoCodec::Av1 => av1_pt
            .map(|pt| (WhipVideoCodec::Av1, pt))
            .or_else(|| hevc_pt.map(|pt| (WhipVideoCodec::Hevc, pt)))
            .or_else(|| h264_pt.map(|pt| (WhipVideoCodec::H264, pt)))
            .unwrap_or((WhipVideoCodec::H264, 96)),
        WhipVideoCodec::Hevc => hevc_pt
            .map(|pt| (WhipVideoCodec::Hevc, pt))
            .or_else(|| h264_pt.map(|pt| (WhipVideoCodec::H264, pt)))
            .or_else(|| av1_pt.map(|pt| (WhipVideoCodec::Av1, pt)))
            .unwrap_or((WhipVideoCodec::H264, 96)),
        WhipVideoCodec::H264 => h264_pt
            .map(|pt| (WhipVideoCodec::H264, pt))
            .or_else(|| hevc_pt.map(|pt| (WhipVideoCodec::Hevc, pt)))
            .or_else(|| av1_pt.map(|pt| (WhipVideoCodec::Av1, pt)))
            .unwrap_or((WhipVideoCodec::H264, 96)),
    };

    // Follow RFC 3264 §6.1 m=audio payload-type preference order and validate any
    // multiopus fmtp parameters before enabling experimental multichannel RTP.
    let mut chosen_audio: Option<(WhipAudioCodec, u8)> = None;
    for &pt in &audio_m_pts {
        let codec_opt = audio_rtpmaps
            .get(&pt)
            .copied()
            .or_else(|| (pt == 0).then_some(WhipAudioCodec::Pcmu));
        if let Some(codec) = codec_opt {
            if let WhipAudioCodec::MultiOpus { channels } = codec {
                if let Some(fmtp) = audio_fmtps.get(&pt) {
                    if !validate_multiopus_fmtp(channels, fmtp) {
                        continue;
                    }
                }
            }
            chosen_audio = Some((codec, pt));
            break;
        }
    }
    let (audio_codec, audio_pt) = chosen_audio.unwrap_or_else(|| {
        if let Some((&pt, &codec)) = audio_rtpmaps
            .iter()
            .find(|(_, c)| matches!(c, WhipAudioCodec::Opus))
        {
            (codec, pt)
        } else {
            (WhipAudioCodec::Pcmu, 0)
        }
    });

    Ok(WhipSdpAnswer {
        remote_ufrag,
        remote_pwd,
        remote_fingerprint,
        remote_addr,
        video_pt,
        video_codec,
        audio_pt,
        audio_codec,
        audio_rejected,
        twcc_ext_id,
    })
}

// ============================================================================
// 8. Multi-Codec RTP Packetizers (H.264 RFC 6184, HEVC RFC 7798, AV1 RTP) + Audio
// ============================================================================

const RTP_MAX_PAYLOAD: usize = 1_200;

fn build_rtp_packet(
    pt: u8,
    marker: bool,
    seq: u16,
    timestamp: u32,
    ssrc: u32,
    payload: &[u8],
) -> Vec<u8> {
    build_rtp_packet_with_twcc(pt, marker, seq, timestamp, ssrc, None, payload)
}

fn build_rtp_packet_with_twcc(
    pt: u8,
    marker: bool,
    seq: u16,
    timestamp: u32,
    ssrc: u32,
    twcc: Option<(u8, u16)>,
    payload: &[u8],
) -> Vec<u8> {
    let ext_bytes = if twcc.is_some() { 8 } else { 0 };
    let mut pkt = Vec::with_capacity(12 + ext_bytes + payload.len());
    // V=2, P=0, X=(1 if TWCC ext), CC=0
    pkt.push(if twcc.is_some() { 0x90 } else { 0x80 });
    pkt.push((pt & 0x7F) | if marker { 0x80 } else { 0x00 });
    pkt.extend_from_slice(&seq.to_be_bytes());
    pkt.extend_from_slice(&timestamp.to_be_bytes());
    pkt.extend_from_slice(&ssrc.to_be_bytes());
    if let Some((ext_id, twcc_seq)) = twcc {
        // RFC 8285 one-byte header extension (profile 0xBEDE, length = 1 32-bit word)
        pkt.extend_from_slice(&[0xBE, 0xDE, 0x00, 0x01]);
        // (ext_id << 4) | (len - 1 = 1 -> 2 bytes of transport-wide seq), 1 padding byte
        pkt.push(((ext_id & 0x0F) << 4) | 0x01);
        pkt.extend_from_slice(&twcc_seq.to_be_bytes());
        pkt.push(0x00);
    }
    pkt.extend_from_slice(payload);
    pkt
}

/// Extract SPS and PPS NALUs from an ISO/IEC 14496-15 `avcC` record.
fn parse_avcc_sps_pps(avcc: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    if avcc.len() < 11 || avcc[0] != 1 {
        return None;
    }
    let num_sps = (avcc[5] & 0x1F) as usize;
    if num_sps == 0 {
        return None;
    }
    let mut off = 6usize;
    let sps_len = u16::from_be_bytes([avcc[off], avcc[off + 1]]) as usize;
    off += 2;
    if off + sps_len >= avcc.len() {
        return None;
    }
    let sps = avcc[off..off + sps_len].to_vec();
    off += sps_len;
    // Skip any extra SPS entries
    for _ in 1..num_sps {
        if off + 2 > avcc.len() {
            return None;
        }
        let l = u16::from_be_bytes([avcc[off], avcc[off + 1]]) as usize;
        off += 2 + l;
    }
    if off + 3 > avcc.len() {
        return None;
    }
    let num_pps = avcc[off] as usize;
    off += 1;
    if num_pps == 0 || off + 2 > avcc.len() {
        return None;
    }
    let pps_len = u16::from_be_bytes([avcc[off], avcc[off + 1]]) as usize;
    off += 2;
    if off + pps_len > avcc.len() {
        return None;
    }
    let pps = avcc[off..off + pps_len].to_vec();
    Some((sps, pps))
}

/// Split 4-byte length-prefixed AVCC sample into raw H.264 NAL units.
fn split_avcc_nalus(sample: &[u8]) -> Vec<&[u8]> {
    let mut nalus = Vec::new();
    let mut off = 0usize;
    while off + 4 <= sample.len() {
        let len = u32::from_be_bytes([sample[off], sample[off + 1], sample[off + 2], sample[off + 3]])
            as usize;
        off += 4;
        if len == 0 || off + len > sample.len() {
            break;
        }
        nalus.push(&sample[off..off + len]);
        off += len;
    }
    nalus
}

/// Packetize one AVCC H.264 frame into RFC 6184 RTP packets (STAP-A for
/// SPS/PPS on keyframes + Single NALU or FU-A fragmentation at 1,200 B MTU).
pub(crate) fn packetize_h264_rtp(
    avcc_sample: &[u8],
    sps_pps: Option<(&[u8], &[u8])>,
    keyframe: bool,
    pt: u8,
    ts_90khz: u32,
    ssrc: u32,
    seq: &mut u16,
) -> Vec<Vec<u8>> {
    let mut pkts = Vec::new();
    if keyframe {
        if let Some((sps, pps)) = sps_pps {
            let stap_len = 1 + 2 + sps.len() + 2 + pps.len();
            if stap_len <= RTP_MAX_PAYLOAD {
                let mut stap = Vec::with_capacity(stap_len);
                // STAP-A header: NRI=3 (0x60) | type=24 (0x18) = 0x78
                stap.push(0x78);
                stap.extend_from_slice(&(sps.len() as u16).to_be_bytes());
                stap.extend_from_slice(sps);
                stap.extend_from_slice(&(pps.len() as u16).to_be_bytes());
                stap.extend_from_slice(pps);
                pkts.push(build_rtp_packet(pt, false, *seq, ts_90khz, ssrc, &stap));
                *seq = seq.wrapping_add(1);
            } else {
                for ps in [sps, pps] {
                    pkts.push(build_rtp_packet(pt, false, *seq, ts_90khz, ssrc, ps));
                    *seq = seq.wrapping_add(1);
                }
            }
        }
    }

    let nalus = split_avcc_nalus(avcc_sample);
    for (idx, nalu) in nalus.iter().enumerate() {
        let is_last_nalu = idx + 1 == nalus.len();
        if nalu.len() <= RTP_MAX_PAYLOAD {
            pkts.push(build_rtp_packet(pt, is_last_nalu, *seq, ts_90khz, ssrc, nalu));
            *seq = seq.wrapping_add(1);
        } else {
            // RFC 6184 §5.8 FU-A fragmentation
            let nri = nalu[0] & 0x60;
            let nal_type = nalu[0] & 0x1F;
            let fu_indicator = nri | 28; // FU-A = 28
            let body = &nalu[1..];
            let max_frag = RTP_MAX_PAYLOAD - 2;
            let mut off = 0usize;
            while off < body.len() {
                let end = (off + max_frag).min(body.len());
                let is_start = off == 0;
                let is_end = end == body.len();
                let mut fu_hdr = nal_type;
                if is_start {
                    fu_hdr |= 0x80; // S bit
                }
                if is_end {
                    fu_hdr |= 0x40; // E bit
                }
                let mut payload = Vec::with_capacity(2 + (end - off));
                payload.push(fu_indicator);
                payload.push(fu_hdr);
                payload.extend_from_slice(&body[off..end]);
                pkts.push(build_rtp_packet(
                    pt,
                    is_last_nalu && is_end,
                    *seq,
                    ts_90khz,
                    ssrc,
                    &payload,
                ));
                *seq = seq.wrapping_add(1);
                off = end;
            }
        }
    }
    pkts
}

/// Extract VPS / SPS / PPS NAL units from an ISO/IEC 14496-15 §8.3.3.1 `hvcC` record.
pub(crate) fn parse_hvcc_vps_sps_pps(hvcc: &[u8]) -> Option<Vec<Vec<u8>>> {
    if hvcc.len() < 23 || hvcc[0] != 1 {
        return None;
    }
    let num_arrays = hvcc[22] as usize;
    let mut off = 23usize;
    let mut params = Vec::new();
    for _ in 0..num_arrays {
        if off + 3 > hvcc.len() {
            break;
        }
        let nal_type = hvcc[off] & 0x3F;
        let num_nalus = u16::from_be_bytes([hvcc[off + 1], hvcc[off + 2]]) as usize;
        off += 3;
        for _ in 0..num_nalus {
            if off + 2 > hvcc.len() {
                return (!params.is_empty()).then_some(params);
            }
            let len = u16::from_be_bytes([hvcc[off], hvcc[off + 1]]) as usize;
            off += 2;
            if off + len > hvcc.len() {
                return (!params.is_empty()).then_some(params);
            }
            if matches!(nal_type, 32..=34) && len >= 2 {
                params.push(hvcc[off..off + len].to_vec());
            }
            off += len;
        }
    }
    (!params.is_empty()).then_some(params)
}

/// Packetize one HVCC (4-byte length-prefixed) HEVC/H.265 frame into RFC 7798
/// RTP packets (AP type 48 for VPS/SPS/PPS on keyframes + Single NAL or FU
/// type 49 fragmentation at 1,200 B MTU).
#[allow(clippy::too_many_arguments)]
pub(crate) fn packetize_hevc_rtp(
    hvcc_sample: &[u8],
    vps_sps_pps: Option<&[Vec<u8>]>,
    keyframe: bool,
    pt: u8,
    ts_90khz: u32,
    ssrc: u32,
    seq: &mut u16,
    mut next_twcc: impl FnMut() -> Option<(u8, u16)>,
) -> Vec<Vec<u8>> {
    let mut pkts = Vec::new();
    if keyframe {
        if let Some(params) = vps_sps_pps {
            if !params.is_empty() {
                let ap_len = 2 + params.iter().map(|n| 2 + n.len()).sum::<usize>();
                if ap_len <= RTP_MAX_PAYLOAD {
                    let mut ap = Vec::with_capacity(ap_len);
                    // RFC 7798 §4.4.2 AP PayloadHdr: F=0, Type=48 (0x60), LayerId=0, TID=1
                    ap.push(48u8 << 1);
                    ap.push(1u8);
                    for n in params {
                        ap.extend_from_slice(&(n.len() as u16).to_be_bytes());
                        ap.extend_from_slice(n);
                    }
                    pkts.push(build_rtp_packet_with_twcc(
                        pt,
                        false,
                        *seq,
                        ts_90khz,
                        ssrc,
                        next_twcc(),
                        &ap,
                    ));
                    *seq = seq.wrapping_add(1);
                } else {
                    for n in params {
                        pkts.push(build_rtp_packet_with_twcc(
                            pt,
                            false,
                            *seq,
                            ts_90khz,
                            ssrc,
                            next_twcc(),
                            n,
                        ));
                        *seq = seq.wrapping_add(1);
                    }
                }
            }
        }
    }

    let nalus = split_avcc_nalus(hvcc_sample);
    for (idx, nalu) in nalus.iter().enumerate() {
        if nalu.len() < 2 {
            continue;
        }
        let is_last_nalu = idx + 1 == nalus.len();
        if nalu.len() <= RTP_MAX_PAYLOAD {
            pkts.push(build_rtp_packet_with_twcc(
                pt,
                is_last_nalu,
                *seq,
                ts_90khz,
                ssrc,
                next_twcc(),
                nalu,
            ));
            *seq = seq.wrapping_add(1);
        } else {
            // RFC 7798 §4.4.3 Fragmentation Unit (FU, NAL type 49)
            let nal_type = (nalu[0] >> 1) & 0x3F;
            let payload_hdr0 = (nalu[0] & 0x81) | (49u8 << 1);
            let payload_hdr1 = nalu[1];
            let body = &nalu[2..];
            let max_frag = RTP_MAX_PAYLOAD - 3;
            let mut off = 0usize;
            while off < body.len() {
                let end = (off + max_frag).min(body.len());
                let is_start = off == 0;
                let is_end = end == body.len();
                let mut fu_hdr = nal_type;
                if is_start {
                    fu_hdr |= 0x80; // S bit
                }
                if is_end {
                    fu_hdr |= 0x40; // E bit
                }
                let mut payload = Vec::with_capacity(3 + (end - off));
                payload.push(payload_hdr0);
                payload.push(payload_hdr1);
                payload.push(fu_hdr);
                payload.extend_from_slice(&body[off..end]);
                pkts.push(build_rtp_packet_with_twcc(
                    pt,
                    is_last_nalu && is_end,
                    *seq,
                    ts_90khz,
                    ssrc,
                    next_twcc(),
                    &payload,
                ));
                *seq = seq.wrapping_add(1);
                off = end;
            }
        }
    }
    pkts
}

fn read_leb128(data: &[u8]) -> Option<(usize, usize)> {
    let mut val = 0usize;
    for (i, &b) in data.iter().take(8).enumerate() {
        val |= ((b & 0x7F) as usize) << (i * 7);
        if (b & 0x80) == 0 {
            return Some((val, i + 1));
        }
    }
    None
}

fn write_leb128(out: &mut Vec<u8>, mut val: usize) {
    loop {
        let mut b = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            b |= 0x80;
        }
        out.push(b);
        if val == 0 {
            break;
        }
    }
}

/// Parse an AV1 OBU bitstream into RTP-ready OBU elements (dropping
/// `OBU_TEMPORAL_DELIMITER` type 2 and clearing `obu_has_size_field` per
/// AOMedia AV1 RTP Payload Format §5).
fn extract_av1_rtp_obus(bitstream: &[u8]) -> Vec<(u8, Vec<u8>)> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < bitstream.len() {
        let hdr = bitstream[off];
        let obu_type = (hdr >> 3) & 0x0F;
        let has_ext = (hdr & 0x04) != 0;
        let has_size = (hdr & 0x02) != 0;
        let mut cursor = off + 1;
        let ext_byte = if has_ext {
            if cursor >= bitstream.len() {
                break;
            }
            let e = bitstream[cursor];
            cursor += 1;
            Some(e)
        } else {
            None
        };
        let payload_len = if has_size {
            match read_leb128(&bitstream[cursor..]) {
                Some((len, consumed)) => {
                    cursor += consumed;
                    len
                }
                None => break,
            }
        } else {
            bitstream.len().saturating_sub(cursor)
        };
        let end = cursor.saturating_add(payload_len).min(bitstream.len());
        let payload = &bitstream[cursor..end];
        off = end;
        // Drop OBU_TEMPORAL_DELIMITER (type 2) and OBU_PADDING (type 15) on the wire.
        if obu_type == 2 || obu_type == 15 {
            continue;
        }
        let mut elem = Vec::with_capacity(2 + payload.len());
        // Clear obu_has_size_field (bit 1) per AV1 RTP spec §5.
        elem.push(hdr & !0x02);
        if let Some(ext) = ext_byte {
            elem.push(ext);
        }
        elem.extend_from_slice(payload);
        out.push((obu_type, elem));
    }
    out
}

/// Packetize one AV1 temporal unit (raw OBU sequence) into AOMedia AV1 RTP
/// packets with exact `Z/Y/W/N` aggregation header and LEB128 OBU sizes at
/// 1,200-byte MTU.
#[allow(clippy::too_many_arguments)]
pub(crate) fn packetize_av1_rtp(
    obu_sample: &[u8],
    seq_hdr_obu: Option<&[u8]>,
    keyframe: bool,
    pt: u8,
    ts_90khz: u32,
    ssrc: u32,
    seq: &mut u16,
    mut next_twcc: impl FnMut() -> Option<(u8, u16)>,
) -> Vec<Vec<u8>> {
    let mut obus = extract_av1_rtp_obus(obu_sample);
    let has_seq_hdr = obus.iter().any(|(t, _)| *t == 1);
    if keyframe && !has_seq_hdr {
        if let Some(sh_raw) = seq_hdr_obu {
            let mut prefix = extract_av1_rtp_obus(sh_raw);
            prefix.append(&mut obus);
            obus = prefix;
        }
    }
    if obus.is_empty() {
        return Vec::new();
    }

    let mut pkts = Vec::new();
    let mut is_first_pkt_of_cvs = keyframe && obus.iter().any(|(t, _)| *t == 1);
    let max_body = RTP_MAX_PAYLOAD - 1;

    let mut idx = 0usize;
    while idx < obus.len() {
        let (_, ref cur) = obus[idx];
        if cur.len() > max_body {
            // Fragment oversized OBU across packets with W=1 (no size prefix needed).
            let is_last_obu = idx + 1 == obus.len();
            let mut off = 0usize;
            while off < cur.len() {
                let end = (off + max_body).min(cur.len());
                let z = if off > 0 { 0x80 } else { 0x00 };
                let y = if end < cur.len() { 0x40 } else { 0x00 };
                let w = 0x10; // W = 1 element
                let n = if is_first_pkt_of_cvs { 0x08 } else { 0x00 };
                is_first_pkt_of_cvs = false;
                let mut payload = Vec::with_capacity(1 + (end - off));
                payload.push(z | y | w | n);
                payload.extend_from_slice(&cur[off..end]);
                pkts.push(build_rtp_packet_with_twcc(
                    pt,
                    is_last_obu && end == cur.len(),
                    *seq,
                    ts_90khz,
                    ssrc,
                    next_twcc(),
                    &payload,
                ));
                *seq = seq.wrapping_add(1);
                off = end;
            }
            idx += 1;
        } else {
            // Pack as many whole OBUs as fit into this single RTP packet (up to 3 for compact W=1..3,
            // or W=0 with explicit LEB128 size on every OBU when packing >3 tiny OBUs).
            let mut group: Vec<&[u8]> = Vec::new();
            let mut used = 0usize;
            while idx < obus.len() {
                let cand = obus[idx].1.as_slice();
                let mut size_prefix = Vec::new();
                write_leb128(&mut size_prefix, cand.len());
                let projected = if group.is_empty() {
                    cand.len()
                } else {
                    used + size_prefix.len() + cand.len() + 2
                };
                if !group.is_empty() && (projected > max_body || group.len() >= 3) {
                    break;
                }
                if !group.is_empty() {
                    // Reserve LEB128 size for the previous element when appending another.
                    let mut prev_len_b = Vec::new();
                    write_leb128(&mut prev_len_b, group.last().unwrap().len());
                    used += prev_len_b.len();
                }
                used += cand.len();
                group.push(cand);
                idx += 1;
            }
            let w_val = (group.len().min(3) as u8) << 4;
            let n = if is_first_pkt_of_cvs { 0x08 } else { 0x00 };
            is_first_pkt_of_cvs = false;
            let mut payload = Vec::with_capacity(1 + used + 8);
            payload.push(w_val | n); // Z=0, Y=0
            for (g_idx, elem) in group.iter().enumerate() {
                if g_idx + 1 < group.len() {
                    write_leb128(&mut payload, elem.len());
                }
                payload.extend_from_slice(elem);
            }
            let is_last = idx == obus.len();
            pkts.push(build_rtp_packet_with_twcc(
                pt,
                is_last,
                *seq,
                ts_90khz,
                ssrc,
                next_twcc(),
                &payload,
            ));
            *seq = seq.wrapping_add(1);
        }
    }
    pkts
}

/// Extract the Sequence Header OBU from an ISO/IEC 14496-15 / AV1-ISOBMFF `av1C`
/// box (`configOBUs` start at byte 4).
pub(crate) fn parse_av1c_seq_header(av1c: &[u8]) -> Option<Vec<u8>> {
    if av1c.len() <= 4 || (av1c[0] & 0x80) == 0 {
        return None;
    }
    Some(av1c[4..].to_vec())
}

// ============================================================================
// 8b. RTCP Feedback (NACK / PLI / FIR / REMB / TWCC) + GCC/AIMD Bitrate Control
// ============================================================================

const RTCP_PT_SR: u8 = 200;
const RTCP_PT_RR: u8 = 201;
const RTCP_PT_RTPFB: u8 = 205;
const RTCP_PT_PSFB: u8 = 206;

const RTCP_RTPFB_NACK: u8 = 1;
const RTCP_RTPFB_TWCC: u8 = 15;
const RTCP_PSFB_PLI: u8 = 1;
const RTCP_PSFB_FIR: u8 = 4;
const RTCP_PSFB_AFB: u8 = 15;

/// Shared feedback channel from `WhipStreamSink` (RTCP receiver) back into
/// `EncodedStreamSink` (hardware/software live encoder).
#[derive(Clone, Debug, Default)]
pub struct WhipEncoderFeedback {
    pub keyframe_requested: bool,
    pub target_bitrate_kbps: Option<u32>,
    pub nack_retransmits: u64,
    pub pli_fir_count: u64,
    pub twcc_reports: u64,
    pub last_loss_percent: f32,
    pub loss_measured: bool,
}

impl WhipEncoderFeedback {
    pub fn take_keyframe_request(&mut self) -> bool {
        let was = self.keyframe_requested;
        self.keyframe_requested = false;
        was
    }

    pub fn take_target_bitrate_kbps(&mut self) -> Option<u32> {
        self.target_bitrate_kbps.take()
    }
}

/// Parsed RTCP control events from one compound RTCP datagram.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct RtcpFeedbackEvents {
    pub(crate) nack_seqs: Vec<u16>,
    pub(crate) keyframe_requested: bool,
    pub(crate) remb_bps: Option<u64>,
    pub(crate) rr_fraction_lost: Option<u8>,
    pub(crate) rr_jitter_ticks: Option<u32>,
    pub(crate) rr_lsr: Option<u32>,
    pub(crate) rr_dlsr: Option<u32>,
    pub(crate) twcc_received: u32,
    pub(crate) twcc_total: u32,
}

pub(crate) fn is_rtcp_packet(pkt: &[u8]) -> bool {
    pkt.len() >= 8 && (pkt[0] & 0xC0) == 0x80 && (192..=223).contains(&pkt[1])
}

/// Build an RFC 3550 §6.4.1 RTCP Sender Report (`PT=200`, 28 bytes).
pub(crate) fn build_rtcp_sender_report(
    ssrc: u32,
    rtp_ts: u32,
    pkt_count: u32,
    octet_count: u32,
) -> Vec<u8> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    // NTP epoch offset 1900 -> 1970 = 2_208_988_800 s
    let ntp_sec = now.as_secs().wrapping_add(2_208_988_800) as u32;
    let ntp_frac = (((u64::from(now.subsec_nanos())) << 32) / 1_000_000_000) as u32;
    let mut sr = Vec::with_capacity(28);
    sr.push(0x80); // V=2, P=0, RC=0
    sr.push(RTCP_PT_SR);
    sr.extend_from_slice(&6u16.to_be_bytes()); // length = 6 32-bit words (28 bytes total)
    sr.extend_from_slice(&ssrc.to_be_bytes());
    sr.extend_from_slice(&ntp_sec.to_be_bytes());
    sr.extend_from_slice(&ntp_frac.to_be_bytes());
    sr.extend_from_slice(&rtp_ts.to_be_bytes());
    sr.extend_from_slice(&pkt_count.to_be_bytes());
    sr.extend_from_slice(&octet_count.to_be_bytes());
    sr
}

/// Parse an RFC 3550 / RFC 4585 / RFC 5104 / REMB / TWCC compound RTCP packet.
pub(crate) fn parse_rtcp_compound(compound: &[u8]) -> RtcpFeedbackEvents {
    let mut events = RtcpFeedbackEvents::default();
    let mut off = 0usize;
    while off + 4 <= compound.len() {
        let v = compound[off] >> 6;
        if v != 2 {
            break;
        }
        let rc_or_fmt = compound[off] & 0x1F;
        let pt = compound[off + 1];
        let words = u16::from_be_bytes([compound[off + 2], compound[off + 3]]) as usize;
        let pkt_len = (words + 1) * 4;
        if off + pkt_len > compound.len() || pkt_len < 8 {
            break;
        }
        let pkt = &compound[off..off + pkt_len];
        off += pkt_len;

        match pt {
            RTCP_PT_RR => {
                // Header (8 bytes) + RC report blocks (24 bytes each):
                // [8..12] SSRC_1 | [12] fraction_lost | [13..16] cum_lost
                // [16..20] ext_high_seq | [20..24] interarrival_jitter
                // [24..28] LSR | [28..32] DLSR
                if rc_or_fmt >= 1 && pkt.len() >= 32 {
                    let frac = pkt[12];
                    events.rr_fraction_lost = Some(
                        events
                            .rr_fraction_lost
                            .map_or(frac, |prev| prev.max(frac)),
                    );
                    let jitter = u32::from_be_bytes([pkt[20], pkt[21], pkt[22], pkt[23]]);
                    events.rr_jitter_ticks = Some(
                        events
                            .rr_jitter_ticks
                            .map_or(jitter, |prev| prev.max(jitter)),
                    );
                    let lsr = u32::from_be_bytes([pkt[24], pkt[25], pkt[26], pkt[27]]);
                    let dlsr = u32::from_be_bytes([pkt[28], pkt[29], pkt[30], pkt[31]]);
                    if lsr != 0 {
                        events.rr_lsr = Some(lsr);
                        events.rr_dlsr = Some(dlsr);
                    }
                }
            }
            RTCP_PT_RTPFB => {
                if pkt.len() < 12 {
                    continue;
                }
                let fci = &pkt[12..];
                match rc_or_fmt {
                    RTCP_RTPFB_NACK => {
                        for chunk in fci.chunks_exact(4) {
                            let pid = u16::from_be_bytes([chunk[0], chunk[1]]);
                            let blp = u16::from_be_bytes([chunk[2], chunk[3]]);
                            events.nack_seqs.push(pid);
                            for bit in 0..16u16 {
                                if (blp & (1u16 << bit)) != 0 {
                                    events.nack_seqs.push(pid.wrapping_add(1 + bit));
                                }
                            }
                        }
                    }
                    RTCP_RTPFB_TWCC => {
                        // draft-holmer-rmcat-transport-wide-cc-extensions §3.1:
                        // base_seq(2) | packet_status_count(2) | ref_time(3) | fb_pkt_count(1) | chunks...
                        if fci.len() >= 8 {
                            let status_count = u16::from_be_bytes([fci[2], fci[3]]) as u32;
                            let mut remaining = status_count;
                            let mut pos = 8usize;
                            while remaining > 0 && pos + 2 <= fci.len() {
                                let chunk = u16::from_be_bytes([fci[pos], fci[pos + 1]]);
                                pos += 2;
                                if (chunk & 0x8000) == 0 {
                                    // Run Length Chunk: T=0 | S(2) | RunLength(13)
                                    let symbol = (chunk >> 13) & 0x03;
                                    let run = u32::from(chunk & 0x1FFF).min(remaining);
                                    events.twcc_total += run;
                                    if symbol == 1 || symbol == 2 {
                                        events.twcc_received += run;
                                    }
                                    remaining -= run;
                                } else {
                                    // Status Vector Chunk: T=1 | S(1) | symbols(14 bits)
                                    let two_bit = (chunk & 0x4000) != 0;
                                    if !two_bit {
                                        let count = 14u32.min(remaining);
                                        for i in 0..count {
                                            let bit = (chunk >> (13 - i)) & 1;
                                            events.twcc_total += 1;
                                            if bit != 0 {
                                                events.twcc_received += 1;
                                            }
                                        }
                                        remaining -= count;
                                    } else {
                                        let count = 7u32.min(remaining);
                                        for i in 0..count {
                                            let sym = (chunk >> (12 - i * 2)) & 0x03;
                                            events.twcc_total += 1;
                                            if sym == 1 || sym == 2 {
                                                events.twcc_received += 1;
                                            }
                                        }
                                        remaining -= count;
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            RTCP_PT_PSFB => {
                match rc_or_fmt {
                    RTCP_PSFB_PLI | RTCP_PSFB_FIR => {
                        events.keyframe_requested = true;
                    }
                    RTCP_PSFB_AFB => {
                        // draft-alvestrand-rmcat-remb: 12-byte header + "REMB"(4) + num_ssrc(1) + br_exp(6b)|br_mantissa(18b)
                        if pkt.len() >= 20 && &pkt[12..16] == b"REMB" {
                            let exp = (pkt[17] >> 2) as u32;
                            let mantissa = (u64::from(pkt[17] & 0x03) << 16)
                                | (u64::from(pkt[18]) << 8)
                                | u64::from(pkt[19]);
                            let bps = mantissa.checked_shl(exp.min(40)).unwrap_or(u64::MAX);
                            if bps > 0 {
                                events.remb_bps = Some(bps);
                            }
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    events
}

/// Smooth GCC/AIMD congestion controller reacting to RTCP RR, TWCC, and REMB.
#[derive(Clone, Debug)]
pub(crate) struct WhipCongestionController {
    min_kbps: u32,
    max_kbps: u32,
    current_kbps: u32,
    remb_cap_kbps: Option<u32>,
    last_loss_ratio: Option<f32>,
}

impl WhipCongestionController {
    pub(crate) fn new(initial_kbps: u32) -> Self {
        let max_kbps = initial_kbps.max(400);
        let min_kbps = (max_kbps / 5).max(300).min(max_kbps);
        Self {
            min_kbps,
            max_kbps,
            current_kbps: max_kbps,
            remb_cap_kbps: None,
            last_loss_ratio: None,
        }
    }

    pub(crate) fn current_kbps(&self) -> u32 {
        self.current_kbps
    }

    pub(crate) fn apply_feedback(&mut self, events: &RtcpFeedbackEvents) -> Option<u32> {
        let prev = self.current_kbps;

        if let Some(bps) = events.remb_bps {
            let remb_kbps = ((bps / 1_000) as u32).clamp(self.min_kbps, self.max_kbps);
            self.remb_cap_kbps = Some(remb_kbps);
            if remb_kbps < self.current_kbps {
                self.current_kbps = remb_kbps;
            }
        }

        let loss_ratio = if events.twcc_total >= 4 {
            let lost = events.twcc_total.saturating_sub(events.twcc_received);
            Some(lost as f32 / events.twcc_total as f32)
        } else {
            events.rr_fraction_lost.map(|f| f as f32 / 256.0)
        };

        if let Some(loss) = loss_ratio {
            self.last_loss_ratio = Some(loss);
            if loss > 0.05 {
                // Multiplicative decrease proportional to loss (at least 12% step-down).
                let factor = (1.0 - 0.5 * loss).min(0.88).max(0.5);
                self.current_kbps = ((self.current_kbps as f32 * factor).round() as u32)
                    .clamp(self.min_kbps, self.max_kbps);
            } else if loss < 0.02 {
                // Additive increase (+5% or +200 kbps), bounded by max & REMB ceiling.
                let step = (self.current_kbps / 20).max(150);
                let cap = self
                    .remb_cap_kbps
                    .map_or(self.max_kbps, |r| r.min(self.max_kbps));
                self.current_kbps = self.current_kbps.saturating_add(step).min(cap);
            }
        }

        if self.current_kbps != prev {
            Some(self.current_kbps)
        } else {
            None
        }
    }
}

/// ITU-T G.711 μ-law encoder (linear 16-bit PCM -> 8-bit μ-law sample).
fn linear16_to_ulaw(sample: i16) -> u8 {
    const BIAS: i32 = 0x84;
    const CLIP: i32 = 32_635;
    let mut s = i32::from(sample);
    let sign = if s < 0 {
        s = -s;
        0x80u8
    } else {
        0x00u8
    };
    if s > CLIP {
        s = CLIP;
    }
    s += BIAS;
    let mut exp = 7u8;
    let mut mask = 0x4000i32;
    while exp > 0 && (s & mask) == 0 {
        exp -= 1;
        mask >>= 1;
    }
    let mantissa = ((s >> (exp + 3)) & 0x0F) as u8;
    !(sign | (exp << 4) | mantissa)
}

// ============================================================================
// 9. RFC 9725 WHIP HTTP/HTTPS Signaling & Live WhipStreamSink
// ============================================================================

struct HttpAnswer {
    code: u16,
    location: Option<String>,
    etag: Option<String>,
    body: String,
}

fn whip_http_request(
    secure: bool,
    host: &str,
    port: u16,
    verb: &str,
    path: &str,
    bearer_token: Option<&str>,
    content_type: Option<&str>,
    body: &[u8],
    timeout: Duration,
) -> R<HttpAnswer> {
    let auth_hdr = bearer_token
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(|t| format!("Bearer {t}"));

    if secure {
        // The encrypted request is written whole - the head and the body it
        // describes - so the SDP offer and the media reach the peer. The
        // product's TLS client is a stream, so the answer is read back over
        // the same connection.
        let mut encrypted = disc_os_ffi::tls_http::TlsStream::connect(host, port, timeout, true)
            .map_err(|e| format!("Connect WHIP server {host}:{port}: {e}"))?;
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
        req.push_str("\r\n");
        encrypted
            .write_all(req.as_bytes())
            .and_then(|_| encrypted.write_all(body))
            .and_then(|_| encrypted.flush())
            .map_err(|e| format!("Send WHIP HTTP request: {e}"))?;
        let raw = read_whip_http_answer(&mut encrypted)?;
        let (code, location, etag, text) = parse_whip_http_answer_with_meta(&raw)?;
        return Ok(HttpAnswer {
            code,
            location,
            etag,
            body: text,
        });
    }

    // Plain HTTP/1.1 for local/LAN/loopback `whip://` servers (e.g. MediaMTX / LiveKit).
    let clean_host = host.trim_start_matches('[').trim_end_matches(']');
    let addr = (clean_host, port)
        .to_socket_addrs()
        .map_err(|e| format!("Resolve WHIP host {host}:{port}: {e}"))?
        .next()
        .ok_or_else(|| format!("WHIP host {host}:{port} resolved to nothing"))?;
    let mut tcp = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|e| format!("Connect WHIP server {host}:{port}: {e}"))?;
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
    req.push_str("\r\n");
    tcp.write_all(req.as_bytes())
        .and_then(|_| tcp.write_all(body))
        .and_then(|_| tcp.flush())
        .map_err(|e| format!("Send WHIP HTTP request: {e}"))?;

    let raw = read_whip_http_answer(&mut tcp)?;
    let (code, location, etag, body) = parse_whip_http_answer_with_meta(&raw)?;
    Ok(HttpAnswer {
        code,
        location,
        etag,
        body,
    })
}

/// Whether HTTP response headers specify `Transfer-Encoding: chunked`.
fn http_headers_are_chunked(head: &str) -> bool {
    for line in head.split("\r\n").skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("transfer-encoding")
                && v.split(',')
                    .any(|token| token.trim().eq_ignore_ascii_case("chunked"))
            {
                return true;
            }
        }
    }
    false
}

/// Check whether `body` holds a complete RFC 9112 §7.1 chunked transfer body
/// (including the terminating `0`-size chunk and trailing CRLF or trailer block).
fn http_chunked_body_complete(body: &[u8]) -> bool {
    let mut pos = 0usize;
    loop {
        let Some(rel_crlf) = body[pos..].windows(2).position(|w| w == b"\r\n") else {
            return false;
        };
        let line_end = pos + rel_crlf;
        let Ok(size_line) = std::str::from_utf8(&body[pos..line_end]) else {
            return false;
        };
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let Ok(chunk_len) = usize::from_str_radix(size_hex, 16) else {
            return false;
        };
        pos = line_end + 2;
        if chunk_len == 0 {
            let rest = &body[pos..];
            if rest.starts_with(b"\r\n") {
                return true;
            }
            return rest.windows(4).any(|w| w == b"\r\n\r\n");
        }
        let Some(after_data) = pos.checked_add(chunk_len).and_then(|n| n.checked_add(2)) else {
            return false;
        };
        if after_data > body.len() {
            return false;
        }
        pos = after_data;
    }
}

/// Decode an RFC 9112 §7.1 `Transfer-Encoding: chunked` body into raw payload
/// bytes, stripping hex chunk-size headers, chunk extensions, and trailers.
fn decode_http_chunked_body(body: &[u8]) -> R<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    loop {
        let rel_crlf = body[pos..]
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or("Incomplete WHIP chunked HTTP body")?;
        let line_end = pos + rel_crlf;
        let size_line = std::str::from_utf8(&body[pos..line_end])
            .map_err(|_| "Invalid WHIP HTTP chunk size line")?;
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(size_hex, 16)
            .map_err(|_| format!("Invalid WHIP HTTP chunk size '{size_hex}'"))?;
        pos = line_end + 2;
        if chunk_len == 0 {
            let rest = &body[pos..];
            if rest.starts_with(b"\r\n") || rest.windows(4).any(|w| w == b"\r\n\r\n") {
                return Ok(out);
            }
            return Err("Incomplete WHIP chunked HTTP trailer".into());
        }
        let data_end = pos
            .checked_add(chunk_len)
            .ok_or("WHIP HTTP chunk length overflow")?;
        if data_end + 2 > body.len() {
            return Err("Truncated WHIP HTTP chunk payload".into());
        }
        if &body[data_end..data_end + 2] != b"\r\n" {
            return Err("Missing CRLF after WHIP HTTP chunk payload".into());
        }
        out.extend_from_slice(&body[pos..data_end]);
        pos = data_end + 2;
    }
}

/// Read one HTTP answer from a peer: the head, the blank line and the body.
/// The read stops once the announced `Content-Length` body or terminating
/// `Transfer-Encoding: chunked` `0\r\n\r\n` block has arrived, at the size
/// cap, or when the peer goes quiet, and whatever arrived is kept.
fn read_whip_http_answer<Peer: Read>(peer: &mut Peer) -> R<Vec<u8>> {
    let mut raw = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut header_end: Option<usize> = None;
    let mut expected_total: Option<usize> = None;
    let mut is_chunked = false;
    while raw.len() < 256 * 1024 {
        if let Some(total) = expected_total {
            if raw.len() >= total {
                break;
            }
        }
        if is_chunked {
            if let Some(sep) = header_end {
                if http_chunked_body_complete(&raw[sep + 4..]) {
                    break;
                }
            }
        }
        match peer.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                raw.extend_from_slice(&chunk[..n]);
                if header_end.is_none() {
                    if let Some(sep) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        header_end = Some(sep);
                        if let Ok(head_s) = std::str::from_utf8(&raw[..sep]) {
                            is_chunked = http_headers_are_chunked(head_s);
                            if !is_chunked {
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
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut
                    || (e.kind() == std::io::ErrorKind::ConnectionReset
                        && raw.windows(4).any(|w| w == b"\r\n\r\n")) =>
            {
                break;
            }
            Err(e) => return Err(format!("Read WHIP HTTP reply: {e}")),
        }
    }
    Ok(raw)
}

/// The status, the session resource and the body of one WHIP HTTP answer,
/// decoding `Transfer-Encoding: chunked` cleanly before returning the SDP body.
fn parse_whip_http_answer(raw: &[u8]) -> R<(u16, Option<String>, String)> {
    let (code, location, _etag, text) = parse_whip_http_answer_with_meta(raw)?;
    Ok((code, location, text))
}

fn parse_whip_http_answer_with_meta(
    raw: &[u8],
) -> R<(u16, Option<String>, Option<String>, String)> {
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or("Incomplete WHIP HTTP response")?;
    let head = std::str::from_utf8(&raw[..sep]).map_err(|_| "Invalid WHIP HTTP headers")?;
    let mut lines = head.split("\r\n");
    let status_line = lines.next().ok_or("Missing WHIP HTTP status line")?;
    let code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or("Invalid WHIP HTTP status code")?;
    let mut location = None;
    let mut etag = None;
    let mut content_length: Option<usize> = None;
    let chunked = http_headers_are_chunked(head);
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("location") {
                location = Some(v.trim().to_owned());
            } else if k.trim().eq_ignore_ascii_case("etag") {
                etag = Some(v.trim().to_owned());
            } else if k.trim().eq_ignore_ascii_case("content-length") {
                if let Ok(cl) = v.trim().parse::<usize>() {
                    content_length = Some(cl);
                }
            }
        }
    }
    let body_raw = &raw[sep + 4..];
    let body_bytes = if chunked {
        decode_http_chunked_body(body_raw)?
    } else if let Some(cl) = content_length {
        body_raw[..cl.min(body_raw.len())].to_vec()
    } else {
        body_raw.to_vec()
    };
    let text = String::from_utf8_lossy(&body_bytes).into_owned();
    Ok((code, location, etag, text))
}

fn resolve_whip_delete_target(
    base_secure: bool,
    base_host: &str,
    base_port: u16,
    location: &str,
) -> (bool, String, u16, String) {
    let trimmed = location.trim();
    if let Some(rest) = trimmed.strip_prefix("https://") {
        let (auth, path) = rest.split_once('/').map_or((rest, "/"), |(a, p)| (a, p));
        let (h, p) = auth
            .rsplit_once(':')
            .and_then(|(h, ps)| ps.parse::<u16>().ok().map(|p| (h.to_owned(), p)))
            .unwrap_or_else(|| (auth.to_owned(), 443));
        return (true, h, p, format!("/{path}"));
    }
    if let Some(rest) = trimmed.strip_prefix("http://") {
        let (auth, path) = rest.split_once('/').map_or((rest, "/"), |(a, p)| (a, p));
        let (h, p) = auth
            .rsplit_once(':')
            .and_then(|(h, ps)| ps.parse::<u16>().ok().map(|p| (h.to_owned(), p)))
            .unwrap_or_else(|| (auth.to_owned(), 80));
        return (false, h, p, format!("/{path}"));
    }
    let path = if trimmed.starts_with('/') {
        trimmed.to_owned()
    } else {
        format!("/{trimmed}")
    };
    (base_secure, base_host.to_owned(), base_port, path)
}

/// Per-track audio RTP state for multi-track WHIP streams.
struct WhipExtraAudioTrack {
    ssrc: u32,
    seq: u16,
    ts: u32,
    opus_encoder: OpusCeltEncoder,
    multiopus_encoder: Option<OpusMultistreamEncoder>,
}

/// Live WHIP (RFC 9725) WebRTC streaming sink carrying SRTP-encrypted H.264 /
/// HEVC (RFC 7798) / AV1 (AOMedia RTP) video + studio-grade 48 kHz stereo or
/// multichannel (up to 7.1 `multiopus`) Opus CELT (with automatic G.711 μ-law
/// fallback), optional per-track bundled audio streams, and live RTCP NACK /
/// PLI / FIR / REMB / TWCC feedback at sub-second glass-to-glass latency.
pub struct WhipStreamSink {
    socket: UdpSocket,
    remote: SocketAddr,
    local_pwd: String,
    tracks: StreamTracks,
    srtp_tx: SrtpContext,
    srtp_rx: SrtpContext,
    video_pt: u8,
    video_codec: WhipVideoCodec,
    audio_pt: u8,
    audio_codec: WhipAudioCodec,
    audio_input_channels: usize,
    twcc_ext_id: Option<u8>,
    twcc_seq: u16,
    video_ssrc: u32,
    audio_ssrc: u32,
    video_seq: u16,
    audio_seq: u16,
    audio_ts: u32,
    last_video_ts_90khz: u32,
    video_pkts_sent: u32,
    video_octets_sent: u32,
    wire_bytes_sent: u64,
    last_sr_sent: Instant,
    opus_encoder: OpusCeltEncoder,
    multiopus_encoder: Option<OpusMultistreamEncoder>,
    extra_audio_tracks: Vec<WhipExtraAudioTrack>,
    audio_ulaw_buf: Vec<u8>,
    sps_pps: Option<(Vec<u8>, Vec<u8>)>,
    hevc_params: Option<Vec<Vec<u8>>>,
    av1_seq_hdr: Option<Vec<u8>>,
    /// Bounded 512-packet ring of recently transmitted protected video SRTP
    /// packets `(rtp_seq, protected_bytes)` for instant RFC 4585 NACK resend.
    video_rtx_ring: VecDeque<(u16, Vec<u8>)>,
    congestion: WhipCongestionController,
    feedback: Arc<Mutex<WhipEncoderFeedback>>,
    // Live measured wire telemetry (ICE/STUN + RTCP RR/TWCC only; unavailable
    // receiver metrics stay `None`).
    rtt_ms: Option<f64>,
    jitter_ms: Option<f64>,
    last_send_ms: Option<f64>,
    dropped_packets: u64,
    // RFC 9725 teardown info (`DELETE <Location>` on `finish()`).
    delete_target: Option<(bool, String, u16, String)>,
    bearer_token: Option<String>,
    negotiation: WhipNegotiationReport,
    finished: bool,
}

fn configured_whip_audio_mode() -> WhipAudioMode {
    crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|reg| reg.get_text("stream.whip_audio_mode").ok())
        .map(|raw| WhipAudioMode::parse(&raw))
        .unwrap_or(WhipAudioMode::Auto)
}

fn configured_whip_audio_channels() -> usize {
    crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|reg| reg.get_text("audio.channels").ok())
        .map(|layout| match layout.trim().to_ascii_lowercase().as_str() {
            "mono" | "1" | "1.0" => 1,
            "surround_2_1" | "2.1" | "3" => 3,
            "surround_4_0" | "4.0" | "quad" | "4" => 4,
            "surround_5_1" | "5.1" | "6" => 6,
            "surround_7_1" | "7.1" | "8" => 8,
            _ => 2,
        })
        .unwrap_or(2)
}

fn configured_whip_audio_track_ids() -> R<Vec<u64>> {
    let raw = crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|reg| reg.get_text("stream.whip_audio_tracks").ok())
        .unwrap_or_default();
    disc_library::settings_registry::parse_whip_audio_tracks(&raw)
}

fn configured_whip_audio_bitrate_kbps() -> u32 {
    use disc_library::settings_registry::Origin;
    let channels = configured_whip_audio_channels();
    let max_kbps = opus_max_bitrate_kbps(channels);
    let Ok(reg) = crate::engine_cli::runtime_settings() else {
        return 192;
    };
    for key in ["stream.audio_bitrate_kbps", "audio.track1_bitrate_kbps"] {
        if reg.get_with_origin(key).is_ok_and(|(_, origin)| matches!(
            origin,
            Origin::Profile | Origin::UserOverride | Origin::CliOrServeSession
        )) {
            if let Ok(value) = reg.get_int(key) {
                return (value as u32).clamp(32, max_kbps);
            }
        }
    }
    reg.get_int("audio.bitrate_kbps")
        .ok()
        .map(|v| (v as u32).clamp(32, max_kbps))
        .unwrap_or(192)
}

fn downmix_pcm_i16_le_to_stereo(bytes: &[u8], in_channels: usize) -> Vec<u8> {
    if in_channels == 2 {
        return bytes.to_vec();
    }
    let ch = in_channels.clamp(1, 8);
    let frame_bytes = ch * 2;
    let frames = bytes.len() / frame_bytes;
    let mut out = Vec::with_capacity(frames * 4);
    for frame in bytes.chunks_exact(frame_bytes) {
        let mut s = [0.0f64; 8];
        for c in 0..ch {
            s[c] = f64::from(i16::from_le_bytes([frame[c * 2], frame[c * 2 + 1]]));
        }
        let (l, r) = if ch == 1 {
            (s[0], s[0])
        } else {
            let mut l = s[0];
            let mut r = s[1];
            if ch >= 3 {
                l += s[2] * 0.7071;
                r += s[2] * 0.7071;
            }
            if ch >= 6 {
                l += s[4] * 0.7071;
                r += s[5] * 0.7071;
            }
            if ch >= 8 {
                l += s[6] * 0.7071;
                r += s[7] * 0.7071;
            }
            (l, r)
        };
        let li = l.round().clamp(-32768.0, 32767.0) as i16;
        let ri = r.round().clamp(-32768.0, 32767.0) as i16;
        out.extend_from_slice(&li.to_le_bytes());
        out.extend_from_slice(&ri.to_le_bytes());
    }
    out
}

impl WhipStreamSink {
    /// Negotiate a live WHIP session (H.264 default, full RTCP/SRTCP feedback).
    pub fn connect(
        endpoint: &Endpoint,
        tracks: StreamTracks,
        fallback_bearer: Option<&str>,
        timeout: Duration,
    ) -> R<Self> {
        Self::connect_with_codec(
            endpoint,
            tracks,
            LiveVideoCodec::H264,
            6_000,
            fallback_bearer,
            Arc::new(Mutex::new(WhipEncoderFeedback::default())),
            timeout,
        )
    }

    /// Negotiate a live multi-codec WHIP session (H.264, HEVC RFC 7798, or AV1
    /// RTP) with shared RTCP NACK/PLI/REMB/TWCC congestion feedback wired back
    /// into the live encoder.
    #[allow(clippy::too_many_arguments)]
    pub fn connect_with_codec(
        endpoint: &Endpoint,
        tracks: StreamTracks,
        preferred_video: LiveVideoCodec,
        initial_video_bitrate_kbps: u32,
        fallback_bearer: Option<&str>,
        feedback: Arc<Mutex<WhipEncoderFeedback>>,
        timeout: Duration,
    ) -> R<Self> {
        let audio_channels = configured_whip_audio_channels();
        let audio_track_count = configured_whip_audio_track_ids()?.len();
        let audio_bitrate_kbps = configured_whip_audio_bitrate_kbps();
        let audio_mode = configured_whip_audio_mode();
        Self::connect_with_audio_options(
            endpoint,
            tracks,
            preferred_video,
            initial_video_bitrate_kbps,
            audio_channels,
            audio_track_count,
            audio_bitrate_kbps,
            audio_mode,
            fallback_bearer,
            feedback,
            timeout,
        )
    }

    /// Negotiate a live WHIP session with explicit audio channel count, track count,
    /// bitrate, and RFC 7587 / `multiopus` interoperability policy.
    #[allow(clippy::too_many_arguments)]
    pub fn connect_with_audio_options(
        endpoint: &Endpoint,
        tracks: StreamTracks,
        preferred_video: LiveVideoCodec,
        initial_video_bitrate_kbps: u32,
        audio_channels: usize,
        audio_track_count: usize,
        audio_bitrate_kbps: u32,
        audio_mode: WhipAudioMode,
        fallback_bearer: Option<&str>,
        feedback: Arc<Mutex<WhipEncoderFeedback>>,
        timeout: Duration,
    ) -> R<Self> {
        let Endpoint::Whip {
            secure,
            host,
            port,
            path,
            bearer_token,
        } = endpoint
        else {
            return Err("WhipStreamSink requires a whip://, whips://, or https:// WHIP endpoint".into());
        };
        let token = bearer_token
            .as_deref()
            .filter(|t| !t.is_empty())
            .or_else(|| fallback_bearer.filter(|t| !t.is_empty()))
            .map(str::to_owned);

        let cert_key = P256KeyPair::generate()?;
        let cert_der = cert_key.build_self_signed_cert_der()?;
        let fingerprint = cert_sha256_fingerprint(&cert_der);
        let local_ufrag = random_alnum(6)?;
        let local_pwd = random_alnum(24)?;
        let ssrc_bytes = random_bytes::<8>()?;
        let video_ssrc = u32::from_be_bytes([ssrc_bytes[0], ssrc_bytes[1], ssrc_bytes[2], ssrc_bytes[3]]).max(1);
        let audio_ssrc = u32::from_be_bytes([ssrc_bytes[4], ssrc_bytes[5], ssrc_bytes[6], ssrc_bytes[7]]).max(2);
        let requested_channels = audio_channels.clamp(1, 8);
        let offer_channels = match audio_mode {
            WhipAudioMode::Rfc7587Stereo => 2,
            WhipAudioMode::Auto | WhipAudioMode::MultiOpus => requested_channels,
        };
        let effective_track_count = match audio_mode {
            WhipAudioMode::Rfc7587Stereo => 1,
            WhipAudioMode::Auto | WhipAudioMode::MultiOpus => audio_track_count.clamp(1, 6),
        };
        let mut audio_ssrcs: Vec<u32> = (0..effective_track_count)
            .map(|i| audio_ssrc.wrapping_add(i as u32).max(2))
            .collect();
        let pref_vid = WhipVideoCodec::from_live_codec(preferred_video);

        let offer = build_whip_sdp_offer_multitrack(
            &local_ufrag,
            &local_pwd,
            &fingerprint,
            video_ssrc,
            &audio_ssrcs,
            tracks,
            pref_vid,
            audio_bitrate_kbps,
            offer_channels,
        );
        let mut answer_http = whip_http_request(
            *secure,
            host,
            *port,
            "POST",
            path,
            token.as_deref(),
            Some("application/sdp"),
            offer.as_bytes(),
            timeout,
        )?;
        let mut used_rfc7587_retry = false;
        let mut fallback_reason: Option<String> = None;
        let offered_non_rfc7587_audio =
            tracks.audio && (offer_channels > 2 || audio_ssrcs.len() > 1);
        if audio_mode == WhipAudioMode::Auto
            && offered_non_rfc7587_audio
            && matches!(answer_http.code, 400 | 406 | 415 | 422 | 501)
        {
            // Strict RFC 9725 / RFC 7587 endpoint refused experimental multiopus or
            // bundled multi-audio m-lines: automatically retry with standard stereo opus/48000/2.
            let orig_code = answer_http.code;
            audio_ssrcs.truncate(1);
            let retry_offer = build_whip_sdp_offer_multitrack(
                &local_ufrag,
                &local_pwd,
                &fingerprint,
                video_ssrc,
                &audio_ssrcs,
                tracks,
                pref_vid,
                audio_bitrate_kbps,
                2,
            );
            answer_http = whip_http_request(
                *secure,
                host,
                *port,
                "POST",
                path,
                token.as_deref(),
                Some("application/sdp"),
                retry_offer.as_bytes(),
                timeout,
            )?;
            used_rfc7587_retry = true;
            fallback_reason = Some(format!(
                "endpoint rejected multichannel offer (HTTP {orig_code}); negotiated standard RFC 7587 opus/48000/2"
            ));
        }
        if answer_http.code != 201 && answer_http.code != 200 {
            return Err(format!(
                "WHIP server rejected SDP offer with HTTP {}",
                answer_http.code
            ));
        }
        let delete_target = answer_http
            .location
            .as_deref()
            .map(|loc| resolve_whip_delete_target(*secure, host, *port, loc));
        let sdp_ans = parse_whip_sdp_answer(&answer_http.body, host, pref_vid)?;
        if fallback_reason.is_none() && requested_channels > 2 {
            match sdp_ans.audio_codec {
                WhipAudioCodec::Opus => {
                    fallback_reason = Some(if audio_mode == WhipAudioMode::Rfc7587Stereo {
                        "stream.whip_audio_mode=rfc7587_stereo enforced; downmixing to RFC 7587 opus/48000/2".into()
                    } else {
                        "peer selected standard RFC 7587 opus/48000/2; downmixing cleanly to stereo".into()
                    });
                }
                WhipAudioCodec::Pcmu => {
                    fallback_reason = Some("peer selected PCMU/8000 fallback".into());
                }
                WhipAudioCodec::MultiOpus { .. } => {}
            }
        }
        let (negotiated_channels, negotiated_codec_label) = match sdp_ans.audio_codec {
            WhipAudioCodec::MultiOpus { channels } => {
                (usize::from(channels), format!("multiopus/48000/{channels}"))
            }
            WhipAudioCodec::Opus => (2, "opus/48000/2".into()),
            WhipAudioCodec::Pcmu => (1, "PCMU/8000".into()),
        };
        let negotiation = WhipNegotiationReport {
            requested_channels,
            negotiated_channels: if sdp_ans.audio_rejected { 0 } else { negotiated_channels },
            negotiated_codec: negotiated_codec_label,
            used_rfc7587_retry,
            fallback_reason,
            audio_rejected: sdp_ans.audio_rejected,
            etag: answer_http.etag.clone(),
        };

        let bind_addr = if sdp_ans.remote_addr.is_ipv6() {
            "[::]:0"
        } else {
            "0.0.0.0:0"
        };
        let socket = UdpSocket::bind(bind_addr)
            .map_err(|e| format!("Bind WHIP UDP media socket: {e}"))?;

        // 1. STUN ICE connectivity check & controlling nomination.
        let tx_id = random_bytes::<12>()?;
        let stun_req = build_stun_binding_request(
            &sdp_ans.remote_ufrag,
            &local_ufrag,
            &sdp_ans.remote_pwd,
            &tx_id,
        );
        let stun_deadline = Instant::now() + timeout.min(Duration::from_secs(6));
        let mut ice_connected = false;
        let mut ice_rtt_ms: Option<f64> = None;
        let mut rx = [0u8; 2048];
        let mut last_send = Instant::now() - Duration::from_secs(1);
        while !ice_connected {
            if Instant::now() >= stun_deadline {
                return Err("WHIP ICE/STUN connectivity check timed out".into());
            }
            if last_send.elapsed() >= Duration::from_millis(250) {
                socket
                    .send_to(&stun_req, sdp_ans.remote_addr)
                    .map_err(|e| format!("Send WHIP STUN Binding Request: {e}"))?;
                last_send = Instant::now();
            }
            let _ = socket.set_read_timeout(Some(Duration::from_millis(200)));
            if let Ok((n, from)) = socket.recv_from(&mut rx) {
                let pkt = &rx[..n];
                if is_stun_packet(pkt) {
                    let msg_type = u16::from_be_bytes([pkt[0], pkt[1]]);
                    if msg_type == STUN_BINDING_RESPONSE && &pkt[8..20] == tx_id.as_slice() {
                        ice_rtt_ms = Some(last_send.elapsed().as_secs_f64() * 1_000.0);
                        ice_connected = true;
                    } else if msg_type == STUN_BINDING_REQUEST {
                        let mut peer_tx = [0u8; 12];
                        peer_tx.copy_from_slice(&pkt[8..20]);
                        let resp = build_stun_binding_response(&peer_tx, from, &local_pwd);
                        let _ = socket.send_to(&resp, from);
                    }
                }
            }
        }

        // 2. DTLS 1.2 + use_srtp handshake over the nominated UDP path.
        let srtp_keys = run_dtls12_srtp_client_handshake(
            &socket,
            sdp_ans.remote_addr,
            &cert_key,
            &cert_der,
            &local_pwd,
            sdp_ans.remote_fingerprint.as_deref(),
            timeout,
        )?;
        let _ = socket.set_nonblocking(true);
        let srtp_tx = SrtpContext::derive(&srtp_keys.client_write_key, &srtp_keys.client_write_salt);
        let srtp_rx = SrtpContext::derive(&srtp_keys.server_write_key, &srtp_keys.server_write_salt);

        let multiopus_encoder = match sdp_ans.audio_codec {
            WhipAudioCodec::MultiOpus { channels } => {
                Some(OpusMultistreamEncoder::new(usize::from(channels), audio_bitrate_kbps))
            }
            _ => None,
        };
        let extra_audio_tracks: Vec<WhipExtraAudioTrack> = audio_ssrcs
            .iter()
            .skip(1)
            .map(|&ssrc| WhipExtraAudioTrack {
                ssrc,
                seq: 1,
                ts: 0,
                opus_encoder: OpusCeltEncoder::new(audio_bitrate_kbps),
                multiopus_encoder: match sdp_ans.audio_codec {
                    WhipAudioCodec::MultiOpus { channels } => {
                        Some(OpusMultistreamEncoder::new(usize::from(channels), audio_bitrate_kbps))
                    }
                    _ => None,
                },
            })
            .collect();

        Ok(Self {
            socket,
            remote: sdp_ans.remote_addr,
            local_pwd,
            tracks,
            srtp_tx,
            srtp_rx,
            video_pt: sdp_ans.video_pt,
            video_codec: sdp_ans.video_codec,
            audio_pt: sdp_ans.audio_pt,
            audio_codec: sdp_ans.audio_codec,
            audio_input_channels: requested_channels,
            twcc_ext_id: sdp_ans.twcc_ext_id,
            twcc_seq: 1,
            video_ssrc,
            audio_ssrc,
            video_seq: 1,
            audio_seq: 1,
            audio_ts: 0,
            last_video_ts_90khz: 0,
            video_pkts_sent: 0,
            video_octets_sent: 0,
            wire_bytes_sent: 0,
            last_sr_sent: Instant::now(),
            opus_encoder: OpusCeltEncoder::new(audio_bitrate_kbps),
            multiopus_encoder,
            extra_audio_tracks,
            audio_ulaw_buf: Vec::with_capacity(320),
            sps_pps: None,
            hevc_params: None,
            av1_seq_hdr: None,
            video_rtx_ring: VecDeque::with_capacity(512),
            congestion: WhipCongestionController::new(initial_video_bitrate_kbps),
            feedback,
            rtt_ms: ice_rtt_ms,
            jitter_ms: None,
            last_send_ms: None,
            dropped_packets: 0,
            delete_target,
            bearer_token: token,
            negotiation,
            finished: false,
        })
    }

    /// Auditable negotiation outcome describing the agreed audio codec, channel count,
    /// RFC 7587 interoperability fallback, and RFC 9725 resource ETag.
    pub fn negotiation_report(&self) -> &WhipNegotiationReport {
        &self.negotiation
    }

    /// Number of bundled audio tracks negotiated on this WHIP session (`1..=6`).
    pub fn audio_track_count(&self) -> usize {
        1 + self.extra_audio_tracks.len()
    }

    /// Send interleaved 48 kHz `i16` PCM bytes on an auxiliary bundled WHIP
    /// audio track (`extra_index = 0` corresponds to the second negotiated track).
    pub fn write_extra_audio_track(&mut self, extra_index: usize, pcm_i16_le: &[u8]) -> R<()> {
        if !self.tracks.audio {
            return Ok(());
        }
        let Some(track) = self.extra_audio_tracks.get_mut(extra_index) else {
            return Ok(());
        };
        let packets = if let Some(ref mut multi) = track.multiopus_encoder {
            multi.push_i16_le(pcm_i16_le)?
        } else {
            let stereo = downmix_pcm_i16_le_to_stereo(pcm_i16_le, self.audio_input_channels);
            track.opus_encoder.push_i16_le(&stereo)?
        };
        let ssrc = track.ssrc;
        let audio_pt = self.audio_pt;
        for opus_pkt in packets {
            let twcc = self.next_twcc();
            let (seq, ts) = {
                let t = &mut self.extra_audio_tracks[extra_index];
                let cur_seq = t.seq;
                let cur_ts = t.ts;
                t.seq = t.seq.wrapping_add(1);
                t.ts = t.ts.wrapping_add(OPUS_FRAME_SAMPLES as u32);
                (cur_seq, cur_ts)
            };
            let rtp = build_rtp_packet_with_twcc(audio_pt, false, seq, ts, ssrc, twcc, &opus_pkt);
            self.send_audio_rtp(&rtp)?;
        }
        Ok(())
    }

    /// Negotiated audio codec for this WHIP session (`Opus` preferred, `Pcmu` fallback).
    pub(crate) fn audio_codec(&self) -> WhipAudioCodec {
        self.audio_codec
    }

    /// Negotiated video codec for this WHIP session (`H264`, `Hevc`, or `Av1`).
    pub(crate) fn video_codec(&self) -> WhipVideoCodec {
        self.video_codec
    }

    /// Shared RTCP congestion/PLI feedback handle.
    pub(crate) fn feedback_handle(&self) -> Arc<Mutex<WhipEncoderFeedback>> {
        self.feedback.clone()
    }

    /// Cumulative protected SRTP/SRTCP wire bytes sent over the UDP media socket.
    pub fn wire_bytes_sent(&self) -> u64 {
        self.wire_bytes_sent
    }

    /// Live measured WHIP/WebRTC wire telemetry for the stream health monitor.
    ///
    /// Preserves receiver-dependent readings (`jitter_ms`,
    /// `packet_loss_percent`) as `None` until RTCP RR / TWCC feedback actually
    /// arrives, keeps `send_buffer_percent` as `None` (UDP does not expose
    /// socket send-buffer occupancy; never substitutes a `last_send_ms` proxy),
    /// and tags local wire transmit rate / drop / delivery counters as
    /// `LocalEstimate` while tagging ICE/STUN/RTCP measurements as
    /// `ReceiverMeasured`.
    pub fn telemetry_counters(
        &self,
        local_tx_bitrate_kbps: Option<f64>,
    ) -> disc_library::stream_health::ProtocolCounters {
        use disc_library::stream_health::{MetricOrigin, MetricSources, ProtocolCounters};
        let rtt_ms = self.rtt_ms.filter(|v| v.is_finite() && *v >= 0.0);
        let jitter_ms = self.jitter_ms.filter(|v| v.is_finite() && *v >= 0.0);
        let packet_loss_percent = self
            .congestion
            .last_loss_ratio
            .map(|ratio| (f64::from(ratio) * 100.0).clamp(0.0, 100.0));
        let bitrate_kbps = local_tx_bitrate_kbps.filter(|v| v.is_finite() && *v >= 0.0);
        ProtocolCounters {
            rtt_ms,
            jitter_ms,
            packet_loss_percent,
            bitrate_kbps,
            dropped_frames: Some(self.dropped_packets),
            send_buffer_percent: None,
            measurement_sources: MetricSources {
                rtt_ms: rtt_ms.map(|_| MetricOrigin::ReceiverMeasured),
                jitter_ms: jitter_ms.map(|_| MetricOrigin::ReceiverMeasured),
                packet_loss_percent: packet_loss_percent.map(|_| MetricOrigin::ReceiverMeasured),
                bitrate_kbps: bitrate_kbps.map(|_| MetricOrigin::LocalEstimate),
                dropped_frames: Some(MetricOrigin::LocalEstimate),
                send_buffer_percent: None,
                delivery: Some(MetricOrigin::LocalEstimate),
            },
        }
    }

    /// Video codec actually negotiated with the WHIP server in the SDP answer.
    pub(crate) fn negotiated_video_codec(&self) -> LiveVideoCodec {
        self.video_codec.to_live_codec()
    }

    fn next_twcc(&mut self) -> Option<(u8, u16)> {
        let id = self.twcc_ext_id?;
        let seq = self.twcc_seq;
        self.twcc_seq = self.twcc_seq.wrapping_add(1);
        Some((id, seq))
    }

    fn send_video_rtp(&mut self, rtp: &[u8]) -> R<()> {
        let seq = u16::from_be_bytes([rtp[2], rtp[3]]);
        let protected = self.srtp_tx.protect_rtp(rtp)?;
        let send_start = Instant::now();
        if let Err(e) = self.socket.send_to(&protected, self.remote) {
            self.dropped_packets = self.dropped_packets.saturating_add(1);
            return Err(format!("WHIP SRTP video send failed: {e}"));
        }
        let send_ms = send_start.elapsed().as_secs_f64() * 1_000.0;
        self.last_send_ms = Some(send_ms);
        self.wire_bytes_sent = self.wire_bytes_sent.saturating_add(protected.len() as u64);
        self.video_pkts_sent = self.video_pkts_sent.wrapping_add(1);
        self.video_octets_sent = self
            .video_octets_sent
            .wrapping_add(rtp.len().saturating_sub(12) as u32);
        if self.video_rtx_ring.len() >= 512 {
            self.video_rtx_ring.pop_front();
        }
        self.video_rtx_ring.push_back((seq, protected));
        Ok(())
    }

    fn send_audio_rtp(&mut self, rtp: &[u8]) -> R<()> {
        let protected = self.srtp_tx.protect_rtp(rtp)?;
        self.socket
            .send_to(&protected, self.remote)
            .map_err(|e| format!("WHIP SRTP audio send failed: {e}"))?;
        self.wire_bytes_sent = self.wire_bytes_sent.saturating_add(protected.len() as u64);
        Ok(())
    }

    /// Drain incoming UDP STUN consent checks and SRTCP feedback (NACK, PLI,
    /// FIR, RR, REMB, TWCC) without blocking media transmission.
    pub(crate) fn poll_rtcp_feedback(&mut self) {
        let mut rx = [0u8; 2048];
        for _ in 0..32 {
            match self.socket.recv_from(&mut rx) {
                Ok((n, from)) => {
                    let pkt = &rx[..n];
                    if is_stun_packet(pkt) {
                        let msg_type = u16::from_be_bytes([pkt[0], pkt[1]]);
                        if msg_type == STUN_BINDING_REQUEST {
                            let mut tx_id = [0u8; 12];
                            tx_id.copy_from_slice(&pkt[8..20]);
                            let resp = build_stun_binding_response(&tx_id, from, &self.local_pwd);
                            let _ = self.socket.send_to(&resp, from);
                        }
                        continue;
                    }
                    if is_rtcp_packet(pkt) {
                        let Ok(plain) = self.srtp_rx.unprotect_rtcp(pkt) else {
                            continue;
                        };
                        let events = parse_rtcp_compound(&plain);
                        let mut retransmits = 0u64;
                        for seq in &events.nack_seqs {
                            if let Some((_, cached)) =
                                self.video_rtx_ring.iter().rev().find(|(s, _)| s == seq)
                            {
                                let _ = self.socket.send_to(cached, self.remote);
                                retransmits += 1;
                            }
                        }
                        let new_br = self.congestion.apply_feedback(&events);
                        if let Some(jitter_ticks) = events.rr_jitter_ticks {
                            // 90 kHz RTP video clock -> milliseconds (RFC 3550 RR interarrival jitter).
                            self.jitter_ms = Some(f64::from(jitter_ticks) / 90.0);
                        }
                        if let (Some(lsr), Some(dlsr)) = (events.rr_lsr, events.rr_dlsr) {
                            let now = SystemTime::now()
                                .duration_since(UNIX_EPOCH)
                                .unwrap_or_default();
                            let ntp_sec = now.as_secs().wrapping_add(2_208_988_800) as u32;
                            let ntp_frac =
                                (((u64::from(now.subsec_nanos())) << 32) / 1_000_000_000) as u32;
                            let now_compact = (ntp_sec << 16) | (ntp_frac >> 16);
                            let rtt_compact = now_compact.wrapping_sub(lsr).wrapping_sub(dlsr);
                            // Compact NTP units are 1/65536 s; ignore implausible wraparound (> 60 s).
                            if rtt_compact < 60 * 65_536 {
                                let rr_rtt_ms = (f64::from(rtt_compact) / 65_536.0) * 1_000.0;
                                self.rtt_ms = Some(match self.rtt_ms {
                                    Some(prev) => 0.75 * prev + 0.25 * rr_rtt_ms,
                                    None => rr_rtt_ms,
                                });
                            }
                        }
                        if let Ok(mut fb) = self.feedback.lock() {
                            if events.keyframe_requested {
                                fb.keyframe_requested = true;
                                fb.pli_fir_count += 1;
                            }
                            if let Some(br) = new_br {
                                fb.target_bitrate_kbps = Some(br);
                            }
                            fb.nack_retransmits += retransmits;
                            if events.twcc_total > 0 {
                                fb.twcc_reports += 1;
                            }
                            if let Some(ratio) = self.congestion.last_loss_ratio {
                                fb.last_loss_percent = ratio * 100.0;
                                fb.loss_measured = true;
                            }
                        }
                    }
                }
                Err(_) => break,
            }
        }

        // Periodically transmit an RFC 3550 SRTCP Sender Report every 2 seconds.
        if self.video_pkts_sent > 0 && self.last_sr_sent.elapsed() >= Duration::from_secs(2) {
            let sr = build_rtcp_sender_report(
                self.video_ssrc,
                self.last_video_ts_90khz,
                self.video_pkts_sent,
                self.video_octets_sent,
            );
            if let Ok(srtcp) = self.srtp_tx.protect_rtcp(&sr) {
                let _ = self.socket.send_to(&srtcp, self.remote);
            }
            self.last_sr_sent = Instant::now();
        }
    }
}

impl PacketSink for WhipStreamSink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        self.poll_rtcp_feedback();
        if !self.tracks.carries(packet.kind) {
            return Ok(());
        }
        match packet.kind {
            PacketKind::Config => {
                match self.video_codec {
                    WhipVideoCodec::H264 => {
                        if let Some((sps, pps)) = parse_avcc_sps_pps(&packet.bytes) {
                            self.sps_pps = Some((sps, pps));
                        }
                    }
                    WhipVideoCodec::Hevc => {
                        if let Some(params) = parse_hvcc_vps_sps_pps(&packet.bytes) {
                            self.hevc_params = Some(params);
                        }
                    }
                    WhipVideoCodec::Av1 => {
                        if let Some(seq_hdr) = parse_av1c_seq_header(&packet.bytes) {
                            self.av1_seq_hdr = Some(seq_hdr);
                        }
                    }
                }
                Ok(())
            }
            PacketKind::KeyFrame | PacketKind::DeltaFrame => {
                let ts_90khz = ((u128::from(packet.pts_ms) * 90) & 0xFFFF_FFFF) as u32;
                self.last_video_ts_90khz = ts_90khz;
                let keyframe = packet.kind == PacketKind::KeyFrame;
                let twcc_id = self.twcc_ext_id;
                let mut twcc_seq = self.twcc_seq;
                let mut next_twcc = || -> Option<(u8, u16)> {
                    let id = twcc_id?;
                    let cur = twcc_seq;
                    twcc_seq = twcc_seq.wrapping_add(1);
                    Some((id, cur))
                };
                let rtp_pkts = match self.video_codec {
                    WhipVideoCodec::H264 => {
                        let sps_pps_ref = self
                            .sps_pps
                            .as_ref()
                            .map(|(s, p)| (s.as_slice(), p.as_slice()));
                        let raw_pkts = packetize_h264_rtp(
                            &packet.bytes,
                            sps_pps_ref,
                            keyframe,
                            self.video_pt,
                            ts_90khz,
                            self.video_ssrc,
                            &mut self.video_seq,
                        );
                        if let Some(id) = twcc_id {
                            raw_pkts
                                .into_iter()
                                .map(|p| {
                                    let seq = u16::from_be_bytes([p[2], p[3]]);
                                    let marker = (p[1] & 0x80) != 0;
                                    let cur = twcc_seq;
                                    twcc_seq = twcc_seq.wrapping_add(1);
                                    build_rtp_packet_with_twcc(
                                        self.video_pt,
                                        marker,
                                        seq,
                                        ts_90khz,
                                        self.video_ssrc,
                                        Some((id, cur)),
                                        &p[12..],
                                    )
                                })
                                .collect()
                        } else {
                            raw_pkts
                        }
                    }
                    WhipVideoCodec::Hevc => packetize_hevc_rtp(
                        &packet.bytes,
                        self.hevc_params.as_deref(),
                        keyframe,
                        self.video_pt,
                        ts_90khz,
                        self.video_ssrc,
                        &mut self.video_seq,
                        &mut next_twcc,
                    ),
                    WhipVideoCodec::Av1 => packetize_av1_rtp(
                        &packet.bytes,
                        self.av1_seq_hdr.as_deref(),
                        keyframe,
                        self.video_pt,
                        ts_90khz,
                        self.video_ssrc,
                        &mut self.video_seq,
                        &mut next_twcc,
                    ),
                };
                self.twcc_seq = twcc_seq;
                for rtp in rtp_pkts {
                    self.send_video_rtp(&rtp)?;
                }
                Ok(())
            }
            PacketKind::Audio => match self.audio_codec {
                WhipAudioCodec::MultiOpus { .. } => {
                    let packets = if let Some(ref mut multi) = self.multiopus_encoder {
                        multi.push_i16_le(&packet.bytes)?
                    } else {
                        let stereo = downmix_pcm_i16_le_to_stereo(&packet.bytes, self.audio_input_channels);
                        self.opus_encoder.push_i16_le(&stereo)?
                    };
                    for opus_pkt in packets {
                        let twcc = self.next_twcc();
                        let rtp = build_rtp_packet_with_twcc(
                            self.audio_pt,
                            false,
                            self.audio_seq,
                            self.audio_ts,
                            self.audio_ssrc,
                            twcc,
                            &opus_pkt,
                        );
                        self.audio_seq = self.audio_seq.wrapping_add(1);
                        self.audio_ts = self.audio_ts.wrapping_add(OPUS_FRAME_SAMPLES as u32);
                        self.send_audio_rtp(&rtp)?;
                    }
                    Ok(())
                }
                WhipAudioCodec::Opus => {
                    // RFC 7587: 48 kHz RTP clock, 20 ms (960 stereo samples) per Opus packet.
                    let stereo_bytes;
                    let pcm_slice = if self.audio_input_channels == 2 {
                        packet.bytes.as_slice()
                    } else {
                        stereo_bytes = downmix_pcm_i16_le_to_stereo(&packet.bytes, self.audio_input_channels);
                        stereo_bytes.as_slice()
                    };
                    let packets = self.opus_encoder.push_i16_le(pcm_slice)?;
                    for opus_pkt in packets {
                        let twcc = self.next_twcc();
                        let rtp = build_rtp_packet_with_twcc(
                            self.audio_pt,
                            false,
                            self.audio_seq,
                            self.audio_ts,
                            self.audio_ssrc,
                            twcc,
                            &opus_pkt,
                        );
                        self.audio_seq = self.audio_seq.wrapping_add(1);
                        self.audio_ts = self.audio_ts.wrapping_add(OPUS_FRAME_SAMPLES as u32);
                        self.send_audio_rtp(&rtp)?;
                    }
                    Ok(())
                }
                WhipAudioCodec::Pcmu => {
                    let stereo_bytes;
                    let pcm_slice = if self.audio_input_channels == 2 {
                        packet.bytes.as_slice()
                    } else {
                        stereo_bytes = downmix_pcm_i16_le_to_stereo(&packet.bytes, self.audio_input_channels);
                        stereo_bytes.as_slice()
                    };
                    // Decimate 48 kHz stereo S16LE (6 stereo frames = 24 bytes -> 1 8 kHz mono μ-law byte).
                    for block in pcm_slice.chunks_exact(24) {
                        let mut sum = 0i32;
                        for pair in block.chunks_exact(4) {
                            let l = i16::from_le_bytes([pair[0], pair[1]]);
                            let r = i16::from_le_bytes([pair[2], pair[3]]);
                            sum += i32::from(l) + i32::from(r);
                        }
                        let avg = (sum / 12).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
                        self.audio_ulaw_buf.push(linear16_to_ulaw(avg));
                    }
                    // Emit standard 20 ms G.711 μ-law RTP packets (160 samples @ 8 kHz).
                    while self.audio_ulaw_buf.len() >= 160 {
                        let payload: Vec<u8> = self.audio_ulaw_buf.drain(..160).collect();
                        let twcc = self.next_twcc();
                        let rtp = build_rtp_packet_with_twcc(
                            self.audio_pt,
                            false,
                            self.audio_seq,
                            self.audio_ts,
                            self.audio_ssrc,
                            twcc,
                            &payload,
                        );
                        self.audio_seq = self.audio_seq.wrapping_add(1);
                        self.audio_ts = self.audio_ts.wrapping_add(160);
                        self.send_audio_rtp(&rtp)?;
                    }
                    Ok(())
                }
            },
        }
    }

    fn finish(&mut self) -> R<()> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        if let Some((secure, ref host, port, ref path)) = self.delete_target {
            let _ = whip_http_request(
                secure,
                host,
                port,
                "DELETE",
                path,
                self.bearer_token.as_deref(),
                None,
                &[],
                Duration::from_secs(3),
            );
        }
        Ok(())
    }

    fn telemetry_counters(&self) -> Option<disc_library::stream_health::ProtocolCounters> {
        Some(WhipStreamSink::telemetry_counters(self, None))
    }
}

impl Drop for WhipStreamSink {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}


