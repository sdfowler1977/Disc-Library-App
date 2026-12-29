//! Pure-Rust WHEP (RFC 9725, WebRTC-HTTP Egress Protocol) receiving endpoint.
//!
//! This is the mirror of the WHIP publishing client in [`super::whip`]: where
//! WHIP *sends* a session to a remote endpoint, WHEP *receives* one. A remote
//! camera, collaborator or `disc-node` worker publishes into this endpoint and
//! the product turns the arriving media into a Studio scene source.
//!
//! Everything is self-contained and dependency-free at runtime:
//!
//! 1. **RFC 9725 HTTP signaling** - `POST /whep/<resource>` with an SDP offer
//!    answers `201 Created` with the SDP answer and a `Location` header;
//!    `DELETE /whep/<resource>` tears the session down; `GET` reports status.
//! 2. **RFC 6347 + RFC 5764 DTLS 1.2** - the endpoint is the DTLS *server*,
//!    so the publisher is the DTLS client. The handshake, the `HelloVerifyRequest`
//!    cookie exchange and the certificate/`CertificateVerify` checks all live in
//!    [`super::webrtc`].
//! 3. **RFC 3711 SRTP receive** - receiver-side roll-over-counter estimation
//!    and a replay window, so reordered packets decrypt correctly.
//! 4. **Low-latency ingest** - a bounded reordering buffer that reports the
//!    packets it never saw, an RFC 4585 NACK for the peer to retransmit, an
//!    RFC 4585 PLI when a keyframe is needed, and an RFC 3550 Receiver Report.
//! 5. **RFC 6184 H.264 depacketization** - single NAL units, STAP-A aggregates
//!    and FU-A fragments, decoded to BGRA frames by the product's own
//!    [`BaselineH264Decoder`].
//!
//! Zero `unsafe` code, zero external binaries, zero third-party WebRTC SDKs.

use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::super::frame::{Frame, R};
use super::super::upscale;
use super::sources::FrameSource;
use super::webrtc::*;
use crate::media_pipeline::color::yuv420p_to_rgb24;
use crate::media_pipeline::h264::BaselineH264Decoder;

/// The name of the endpoint the Studio resolves `whep:` sources against.
pub const DEFAULT_ENDPOINT: &str = "default";

/// The largest HTTP request body the signaling endpoint accepts.
const MAX_SDP_BYTES: usize = 64 * 1024;

/// The largest number of frames a session keeps for a late-arriving consumer.
const DEFAULT_FRAME_QUEUE: usize = 8;

/// The number of packets the reordering buffer holds before it starts dropping.
const DEFAULT_JITTER_PACKETS: usize = 512;

/// The number of packets the reordering buffer holds in YOLO mode.
const YOLO_JITTER_PACKETS: usize = 16 * 1024;

/// How long the reordering buffer waits for a missing packet before giving up
/// on it and asking the peer to retransmit.
const DEFAULT_JITTER_DELAY: Duration = Duration::from_millis(120);

/// How long a DTLS handshake may take before the session is dropped.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(20);

// ============================================================================
// 1. SDP offer parsing and answer generation
// ============================================================================

/// The parts of a publisher's SDP offer the endpoint needs.
#[derive(Clone, Debug, Default)]
pub struct WhepOffer {
    /// The publisher's ICE username fragment.
    pub ice_ufrag: String,
    /// The publisher's ICE password.
    pub ice_pwd: String,
    /// The publisher's DTLS certificate fingerprint, upper-case hex without
    /// separators.
    pub fingerprint: String,
    /// The publisher's requested DTLS role (`active`, `passive` or `actpass`).
    pub setup: String,
    /// The first video codec the publisher offers.
    pub video_codec: Option<String>,
    /// The first audio codec the publisher offers.
    pub audio_codec: Option<String>,
}

/// Normalise a WebRTC fingerprint to upper-case hex without separators.
fn normalize_fingerprint(value: &str) -> String {
    value
        .chars()
        .filter(|c| c.is_ascii_hexdigit())
        .collect::<String>()
        .to_ascii_uppercase()
}

/// Parse the SDP offer a publisher sends to `POST /whep/<resource>`.
pub fn parse_whep_offer(sdp: &str) -> R<WhepOffer> {
    let mut offer = WhepOffer::default();
    let mut section = String::new();
    for raw in sdp.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("m=") {
            section = rest.split_whitespace().nth(1).unwrap_or("").to_ascii_lowercase();
            continue;
        }
        if let Some(v) = line.strip_prefix("a=ice-ufrag:") {
            offer.ice_ufrag = v.trim().to_string();
        } else if let Some(v) = line.strip_prefix("a=ice-pwd:") {
            offer.ice_pwd = v.trim().to_string();
        } else if let Some(v) = line.strip_prefix("a=fingerprint:") {
            let mut parts = v.split_whitespace();
            let algo = parts.next().unwrap_or("").to_ascii_lowercase();
            let value = parts.next().unwrap_or("");
            if algo == "sha-256" {
                offer.fingerprint = normalize_fingerprint(value);
            }
        } else if let Some(v) = line.strip_prefix("a=setup:") {
            offer.setup = v.trim().to_ascii_lowercase();
        } else if let Some(v) = line.strip_prefix("a=rtpmap:") {
            let mut parts = v.split_whitespace();
            let (_pt, codec) = match (parts.next(), parts.next()) {
                (Some(pt), Some(codec)) => (pt, codec.to_ascii_lowercase()),
                _ => continue,
            };
            if section.starts_with("video") && offer.video_codec.is_none() {
                offer.video_codec = Some(codec);
            } else if section.starts_with("audio") && offer.audio_codec.is_none() {
                offer.audio_codec = Some(codec);
            }
        }
    }
    if offer.ice_ufrag.is_empty() || offer.ice_pwd.is_empty() {
        return Err("WHEP offer is missing its ICE credentials".into());
    }
    if offer.fingerprint.is_empty() {
        return Err("WHEP offer is missing its DTLS certificate fingerprint".into());
    }
    if offer.setup == "passive" {
        // The endpoint is the DTLS server, so the publisher has to be the
        // DTLS client (RFC 8843 §5).
        return Err("WHEP offer asks the endpoint to be the DTLS client".into());
    }
    Ok(offer)
}

/// Build the SDP answer for a publisher, describing our receive-only session.
///
/// The endpoint is the DTLS server (`a=setup:passive`) and the publisher is
/// the DTLS client, so the answer advertises `a=recvonly` media.
pub fn build_whep_sdp_answer(
    offer: &WhepOffer,
    local_ufrag: &str,
    local_pwd: &str,
    fingerprint: &str,
    udp_port: u16,
    host: &str,
) -> String {
    let mut sdp = String::with_capacity(1024);
    sdp.push_str("v=0\r\n");
    sdp.push_str("o=- 0 0 IN IP4 127.0.0.1\r\n");
    sdp.push_str("s=-\r\n");
    sdp.push_str("t=0 0\r\n");
    sdp.push_str("a=group:BUNDLE 0 1\r\n");
    sdp.push_str(&format!("a=ice-ufrag:{local_ufrag}\r\n"));
    sdp.push_str(&format!("a=ice-pwd:{local_pwd}\r\n"));
    sdp.push_str(&format!("a=fingerprint:sha-256 {fingerprint}\r\n"));
    sdp.push_str("a=setup:passive\r\n");
    sdp.push_str("a=ice-options:trickle\r\n");
    sdp.push_str(&format!("c=IN IP4 {host}\r\n"));
    sdp.push_str(&format!("m=video {udp_port} UDP/TLS/RTP/SAVPF 96\r\n"));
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
    sdp.push_str(&format!("m=audio {udp_port} UDP/TLS/RTP/SAVPF 111\r\n"));
    sdp.push_str("a=mid:1\r\n");
    sdp.push_str("a=recvonly\r\n");
    sdp.push_str("a=rtcp-mux\r\n");
    sdp.push_str("a=rtpmap:111 opus/48000/2\r\n");
    sdp.push_str("a=fmtp:111 minptime=10;useinbandfec=1\r\n");
    let _ = offer;
    sdp
}

// ============================================================================
// 2. RTP reordering buffer
// ============================================================================

/// One received RTP packet waiting in the reordering buffer.
struct JitterPacket {
    arrival: Instant,
    payload: Vec<u8>,
    marker: bool,
}

/// A bounded reordering buffer that also reports the packets it never saw.
///
/// Packets arrive out of order on a lossy link, so the buffer holds them until
/// the gap in front of them is either filled or given up on. Giving up
/// produces the sequence numbers for an RFC 4585 NACK.
struct JitterBuffer {
    packets: BTreeMap<u16, JitterPacket>,
    next_seq: Option<u16>,
    capacity: usize,
}

impl JitterBuffer {
    fn new(capacity: usize) -> Self {
        Self {
            packets: BTreeMap::new(),
            next_seq: None,
            capacity,
        }
    }

    /// Accept a packet, keeping the buffer bounded.
    fn insert(&mut self, seq: u16, payload: Vec<u8>, marker: bool, now: Instant) {
        if self.next_seq.is_none() {
            self.next_seq = Some(seq);
        }
        if self.packets.len() >= self.capacity {
            // Drop the oldest packet that is not the one we are waiting for.
            let oldest = self.packets.keys().next().copied();
            if let Some(oldest) = oldest {
                if oldest != self.next_seq.unwrap_or(oldest) {
                    self.packets.remove(&oldest);
                }
            }
        }
        self.packets.insert(
            seq,
            JitterPacket {
                arrival: now,
                payload,
                marker,
            },
        );
    }

    /// Take the next in-order packet, together with the sequence numbers that
    /// were lost before it.
    fn take(&mut self, now: Instant, max_delay: Duration) -> Option<(JitterPacket, Vec<u16>)> {
        let Some(head) = self.packets.keys().next().copied() else {
            return None;
        };
        let expected = self.next_seq.unwrap_or(head);
        if head == expected {
            let packet = self.packets.remove(&head)?;
            self.next_seq = Some(head.wrapping_add(1));
            return Some((packet, Vec::new()));
        }
        // A gap: wait for the missing packets until the delay budget expires.
        let waiting = self
            .packets
            .get(&head)
            .map(|p| now.duration_since(p.arrival) >= max_delay)
            .unwrap_or(false);
        if !waiting {
            return None;
        }
        let mut lost = Vec::new();
        let mut seq = expected;
        while seq != head {
            lost.push(seq);
            seq = seq.wrapping_add(1);
            if lost.len() > 512 {
                break;
            }
        }
        let packet = self.packets.remove(&head)?;
        self.next_seq = Some(head.wrapping_add(1));
        Some((packet, lost))
    }
}

// ============================================================================
// 3. RFC 6184 H.264 depacketizer
// ============================================================================

/// A FU-A fragment being reassembled.
struct FuAssembly {
    indicator: u8,
    header: u8,
    data: Vec<u8>,
}

/// RFC 6184 H.264 depacketizer: single NAL units, STAP-A aggregates and FU-A
/// fragments, tracked per access unit.
#[derive(Default)]
struct H264Depacketizer {
    sps: Option<Vec<u8>>,
    pps: Option<Vec<u8>>,
    fu: Option<FuAssembly>,
    unit: Vec<Vec<u8>>,
    in_picture: bool,
}

impl H264Depacketizer {
    /// Feed one RTP payload; returns the finished access unit, if any.
    fn push(&mut self, payload: &[u8], marker: bool) -> Option<Vec<Vec<u8>>> {
        if payload.is_empty() {
            return None;
        }
        match payload[0] & 0x1F {
            24 => self.push_stap_a(payload),
            28 => self.push_fu_a(payload),
            _ => {
                self.push_nal(payload.to_vec());
            }
        }
        if marker {
            let unit = std::mem::take(&mut self.unit);
            self.in_picture = false;
            if unit.is_empty() {
                None
            } else {
                Some(unit)
            }
        } else {
            None
        }
    }

    fn push_stap_a(&mut self, payload: &[u8]) {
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
            fu.data.extend_from_slice(&payload[2..]);
        } else {
            return;
        }
        if end {
            if let Some(fu) = self.fu.take() {
                // RFC 6184 §5.8: the reassembled NAL header keeps the
                // indicator's F and NRI bits and takes the type from the
                // fragment header.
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
            7 => self.sps = Some(nal),
            8 => self.pps = Some(nal),
            1 | 5 => {
                if self.in_picture {
                    // A new picture started: the previous one never closed.
                    self.unit.clear();
                }
                self.in_picture = true;
                self.unit.push(nal);
            }
            _ => self.unit.push(nal),
        }
    }

    /// The `avcC` configuration record for the parameter sets seen so far.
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

// ============================================================================
// 4. Session state
// ============================================================================

/// A decoded frame waiting for a consumer.
#[derive(Clone)]
struct QueuedFrame {
    frame: Frame,
}

/// The bounded queue of decoded frames a session keeps for its consumer.
#[derive(Default)]
struct FrameQueue {
    frames: Vec<QueuedFrame>,
    capacity: usize,
}

/// Counters describing what a session has received and asked for.
#[derive(Clone, Copy, Debug, Default)]
pub struct WhepSessionStats {
    /// RTP packets accepted after decryption.
    pub packets: u64,
    /// Packets the reordering buffer never saw.
    pub lost: u64,
    /// NACK feedback messages sent to the publisher.
    pub nacks: u64,
    /// PLI keyframe requests sent to the publisher.
    pub plis: u64,
    /// H.264 access units recovered from the RTP stream.
    pub units: u64,
    /// Decoder frames produced.
    pub frames: u64,
}

/// A live WHEP session: one publisher connected to this endpoint.
pub struct WhepSession {
    /// The resource name the publisher claimed.
    pub resource: String,
    /// The publisher's address.
    pub peer: Mutex<Option<SocketAddr>>,
    /// Counters for the live session.
    pub stats: Mutex<WhepSessionStats>,
    /// Whether the publisher completed the DTLS handshake.
    established: AtomicBool,
    queue: Arc<Mutex<FrameQueue>>,
    stop: Arc<AtomicBool>,
}

impl WhepSession {
    fn new(resource: String, queue: Arc<Mutex<FrameQueue>>, stop: Arc<AtomicBool>) -> Self {
        Self {
            resource,
            peer: Mutex::new(None),
            stats: Mutex::new(WhepSessionStats::default()),
            established: AtomicBool::new(false),
            queue,
            stop,
        }
    }

    /// Whether the publisher completed the DTLS handshake and may send media.
    pub fn is_established(&self) -> bool {
        self.established.load(Ordering::Relaxed)
    }

    /// Push a decoded frame into the queue, dropping the oldest when full.
    fn push_frame(&self, frame: Frame) {
        let mut queue = self.queue.lock().unwrap();
        if queue.frames.len() >= queue.capacity {
            queue.frames.remove(0);
        }
        queue.frames.push(QueuedFrame { frame });
    }

    /// Take the next decoded frame, if one is waiting.
    fn take_frame(&self) -> Option<Frame> {
        let mut queue = self.queue.lock().unwrap();
        if queue.frames.is_empty() {
            None
        } else {
            Some(queue.frames.remove(0).frame)
        }
    }
}

/// The media plane of a WHEP session: the DTLS handshake, the SRTP receive
/// path and the H.264 decode that turn a publisher's stream into frames.
struct SessionMedia {
    socket: UdpSocket,
    server: DtlsServerHandshake,
    srtp: Option<SrtpReceiver>,
    srtcp: Option<SrtpContext>,
    jitter: JitterBuffer,
    depacketizer: H264Depacketizer,
    decoder: Option<BaselineH264Decoder>,
    peer: Option<SocketAddr>,
    media_ssrc: u32,
    local_ssrc: u32,
    packets: u32,
    lost: u32,
    highest_seq: u32,
    keyframe_seen: bool,
    last_report: Instant,
    last_pli: Instant,
}

impl SessionMedia {
    fn new(socket: UdpSocket, server: DtlsServerHandshake, jitter_packets: usize) -> R<Self> {
        let local_ssrc = u32::from_be_bytes(random_bytes::<4>()?);
        Ok(Self {
            socket,
            server,
            srtp: None,
            srtcp: None,
            jitter: JitterBuffer::new(jitter_packets),
            depacketizer: H264Depacketizer::default(),
            decoder: None,
            peer: None,
            media_ssrc: 0,
            local_ssrc,
            packets: 0,
            lost: 0,
            highest_seq: 0,
            keyframe_seen: false,
            last_report: Instant::now(),
            last_pli: Instant::now(),
        })
    }

    /// Complete the DTLS handshake and derive the SRTP keys.
    fn complete_handshake(&mut self) -> R<()> {
        let keys = self.server.srtp_keys()?;
        // The publisher protects its media with the client write key.
        self.srtp = Some(SrtpReceiver::derive(&keys.client_write_key, &keys.client_write_salt));
        // We protect our RTCP feedback with the server write key.
        self.srtcp = Some(SrtpContext::derive(&keys.server_write_key, &keys.server_write_salt));
        Ok(())
    }

    /// Answer a STUN connectivity check.
    fn answer_stun(&mut self, packet: &[u8], from: SocketAddr) {
        if packet.len() < 20 {
            return;
        }
        let mut tx_id = [0u8; 12];
        tx_id.copy_from_slice(&packet[8..20]);
        let resp = build_stun_binding_response(&tx_id, from, self.server.local_pwd());
        let _ = self.socket.send_to(&resp, from);
    }

    /// Send one SRTCP-protected RTCP feedback message.
    fn send_feedback(&mut self, rtcp: Vec<u8>) {
        let Some(srtcp) = self.srtcp.as_mut() else {
            return;
        };
        let Some(peer) = self.peer else {
            return;
        };
        if let Ok(protected) = srtcp.protect_rtcp(&rtcp) {
            let _ = self.socket.send_to(&protected, peer);
        }
    }

    /// Ask the publisher for a keyframe (RFC 4585 Picture Loss Indication).
    fn request_keyframe(&mut self) -> bool {
        let now = Instant::now();
        if now.duration_since(self.last_pli) < Duration::from_millis(250) {
            return false;
        }
        self.last_pli = now;
        let rtcp = build_rtcp_pli(self.local_ssrc, self.media_ssrc);
        self.send_feedback(rtcp);
        true
    }

    /// Ask the publisher to retransmit the packets we never saw.
    fn request_retransmit(&mut self, seqs: &[u16]) {
        if seqs.is_empty() {
            return;
        }
        let rtcp = build_rtcp_nack(self.local_ssrc, self.media_ssrc, seqs);
        self.send_feedback(rtcp);
    }

    /// Report reception statistics (RFC 3550 Receiver Report).
    fn send_report(&mut self, now: Instant) {
        if now.duration_since(self.last_report) < Duration::from_secs(1) {
            return;
        }
        self.last_report = now;
        let rtcp = build_rtcp_receiver_report(
            self.local_ssrc,
            self.media_ssrc,
            self.highest_seq,
            self.packets,
            self.lost,
        );
        self.send_feedback(rtcp);
    }

    /// Decode one access unit into a frame.
    fn decode_access_unit(&mut self, nals: &[Vec<u8>], pts_ms: u64) -> Option<Frame> {
        if self.decoder.is_none() {
            let config = self.depacketizer.avcc_config()?;
            self.decoder = match BaselineH264Decoder::from_avcc(&config) {
                Ok(decoder) => Some(decoder),
                Err(_) => return None,
            };
        }
        let sample = avcc_sample(nals);
        let decoder = self.decoder.as_mut()?;
        let decoded = decoder.decode_avcc_sample(&sample).ok()?;
        let rgb = yuv420p_to_rgb24(&decoded.y, &decoded.u, &decoded.v, decoded.width, decoded.height)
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

// ============================================================================
// 5. The signaling endpoint
// ============================================================================

/// Configuration for a WHEP ingest endpoint.
#[derive(Clone, Debug)]
pub struct WhepEndpointConfig {
    /// The endpoint name the Studio resolves `whep:` sources against.
    pub name: String,
    /// The TCP port the HTTP signaling listens on; `0` picks a free port.
    pub http_port: u16,
    /// The address the HTTP signaling binds to.
    pub bind: String,
    /// The bearer token publishers must present; empty disables the check.
    pub token: String,
    /// Whether the endpoint runs without the standard resource budgets.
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

/// A WHEP ingest endpoint: an HTTP signaling listener plus the sessions the
/// publishers opened through it.
pub struct WhepEndpoint {
    /// The endpoint name.
    pub name: String,
    /// The TCP port the HTTP signaling listens on.
    pub http_port: u16,
    /// The certificate fingerprint published in every SDP answer.
    pub fingerprint: String,
    /// The endpoint's own ICE password.
    pub ice_pwd: String,
    config: WhepEndpointConfig,
    sessions: Arc<Mutex<HashMap<String, Arc<WhepSession>>>>,
    stop: Arc<AtomicBool>,
    cert_der: Vec<u8>,
    cert_key: P256KeyPair,
}

static ENDPOINTS: OnceLock<Mutex<HashMap<String, Arc<WhepEndpoint>>>> = OnceLock::new();

/// The registry of live WHEP endpoints, keyed by endpoint name.
fn endpoints() -> &'static Mutex<HashMap<String, Arc<WhepEndpoint>>> {
    ENDPOINTS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Look up a live WHEP endpoint by name.
pub fn endpoint(name: &str) -> Option<Arc<WhepEndpoint>> {
    endpoints().lock().unwrap().get(name).cloned()
}

/// Every live WHEP endpoint.
pub fn all_endpoints() -> Vec<Arc<WhepEndpoint>> {
    endpoints().lock().unwrap().values().cloned().collect()
}

impl WhepEndpoint {
    /// Bind the HTTP signaling listener and start serving it.
    pub fn start(config: WhepEndpointConfig) -> R<Arc<Self>> {
        let listener = TcpListener::bind((config.bind.as_str(), config.http_port))
            .map_err(|e| format!("WHEP endpoint could not bind {}:{}: {e}", config.bind, config.http_port))?;
        let http_port = listener
            .local_addr()
            .map_err(|e| format!("WHEP endpoint could not read its address: {e}"))?
            .port();
        let cert_key = P256KeyPair::generate()?;
        let cert_der = cert_key.build_self_signed_cert_der()?;
        let fingerprint = cert_sha256_fingerprint(&cert_der);
        let ice_pwd = random_alnum(24)?;
        let stop = Arc::new(AtomicBool::new(false));
        let sessions: Arc<Mutex<HashMap<String, Arc<WhepSession>>>> = Arc::new(Mutex::new(HashMap::new()));

        let endpoint = Arc::new(Self {
            name: config.name.clone(),
            http_port,
            fingerprint,
            ice_pwd: ice_pwd.clone(),
            config: config.clone(),
            sessions: sessions.clone(),
            stop: stop.clone(),
            cert_der,
            cert_key,
        });

        let worker = endpoint.clone();
        std::thread::Builder::new()
            .name(format!("whep-signal-{}", config.name))
            .spawn(move || worker.serve(listener))
            .map_err(|e| format!("WHEP signaling thread could not start: {e}"))?;

        endpoints()
            .lock()
            .unwrap()
            .insert(config.name.clone(), endpoint.clone());
        Ok(endpoint)
    }

    /// Stop the endpoint and every session it owns.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
        let mut sessions = self.sessions.lock().unwrap();
        sessions.clear();
        endpoints().lock().unwrap().remove(&self.name);
    }

    /// The publishers that completed the DTLS handshake on this endpoint.
    pub fn session_list(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .sessions
            .lock()
            .unwrap()
            .values()
            .filter(|session| session.is_established())
            .map(|session| session.resource.clone())
            .collect();
        names.sort();
        names
    }

    /// The live session for a resource name, if a publisher holds it.
    pub fn session(&self, resource: &str) -> Option<Arc<WhepSession>> {
        self.sessions.lock().unwrap().get(resource).cloned()
    }

    /// The address the SDP answers advertise to publishers.
    fn advertised_host(&self) -> String {
        let bind = self.config.bind.trim();
        if bind.is_empty() || bind == "0.0.0.0" {
            "127.0.0.1".to_string()
        } else {
            bind.to_string()
        }
    }

    /// Serve the HTTP signaling requests until the endpoint stops.
    fn serve(self: Arc<Self>, listener: TcpListener) {
        let _ = listener.set_nonblocking(true);
        while !self.stop.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((stream, _)) => {
                    let worker = self.clone();
                    let _ = std::thread::Builder::new()
                        .name("whep-conn".to_string())
                        .spawn(move || {
                            if let Err(e) = worker.handle_connection(stream) {
                                eprintln!("WHEP signaling request failed: {e}");
                            }
                        });
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(20));
                }
                Err(e) => {
                    eprintln!("WHEP signaling listener stopped: {e}");
                    break;
                }
            }
        }
    }

    /// Read one HTTP request and answer it.
    fn handle_connection(self: Arc<Self>, mut stream: TcpStream) -> R<()> {
        let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
        let request = read_http_request(&mut stream)?;
        let Some(authorized) = self.authorized(&request) else {
            return write_http_response(&mut stream, 401, "Unauthorized", "", &[], &[]);
        };
        if !authorized {
            return write_http_response(
                &mut stream,
                401,
                "Unauthorized",
                "",
                &[("WWW-Authenticate", "Bearer realm=\"whep\"")],
                &[],
            );
        }
        let (method, path) = (request.method.as_str(), request.path.as_str());
        let Some(resource) = path.strip_prefix("/whep/") else {
            return write_http_response(&mut stream, 404, "Not Found", "", &[], &[]);
        };
        if resource.is_empty() {
            return write_http_response(&mut stream, 404, "Not Found", "", &[], &[]);
        }
        match method {
            "POST" => self.accept_publisher(&mut stream, resource, &request.body),
            "DELETE" => {
                self.sessions.lock().unwrap().remove(resource);
                write_http_response(&mut stream, 200, "OK", "", &[], &[])
            }
            "GET" => {
                let body = match self.session(resource) {
                    Some(_) => json!({ "resource": resource, "state": "active" }).to_string(),
                    None => json!({ "resource": resource, "state": "absent" }).to_string(),
                };
                write_http_response(
                    &mut stream,
                    200,
                    "OK",
                    "application/json",
                    &[],
                    body.as_bytes(),
                )
            }
            _ => write_http_response(&mut stream, 405, "Method Not Allowed", "", &[], &[]),
        }
    }

    /// Check the bearer token the publisher presented.
    fn authorized(&self, request: &HttpRequest) -> Option<bool> {
        if self.config.token.is_empty() {
            return Some(true);
        }
        let header = request.header("authorization")?;
        let value = header.strip_prefix("Bearer ").or_else(|| header.strip_prefix("bearer "))?;
        Some(value.trim() == self.config.token)
    }

    /// Accept a publisher: create the session and answer with an SDP offer.
    fn accept_publisher(
        self: Arc<Self>,
        stream: &mut TcpStream,
        resource: &str,
        body: &[u8],
    ) -> R<()> {
        let sdp = std::str::from_utf8(body).map_err(|_| "WHEP offer is not UTF-8".to_string())?;
        let offer = parse_whep_offer(sdp)?;
        let socket = UdpSocket::bind("0.0.0.0:0").map_err(|e| format!("WHEP media socket failed: {e}"))?;
        let media_port = socket
            .local_addr()
            .map_err(|e| format!("WHEP media socket address failed: {e}"))?
            .port();
        let ice_ufrag = random_alnum(8)?;
        let mut server = DtlsServerHandshake::new(
            self.cert_der.clone(),
            self.cert_key.clone(),
            &self.ice_pwd,
        )?;
        // The publisher proves it holds the certificate it announced in the
        // offer, so only the announced publisher is admitted.
        server.expect_client_fingerprint(offer.fingerprint.clone());
        let answer = build_whep_sdp_answer(
            &offer,
            &ice_ufrag,
            &self.ice_pwd,
            &self.fingerprint,
            media_port,
            &self.advertised_host(),
        );

        let capacity = if self.config.yolo {
            DEFAULT_FRAME_QUEUE * 64
        } else {
            DEFAULT_FRAME_QUEUE
        };
        let queue = Arc::new(Mutex::new(FrameQueue {
            frames: Vec::new(),
            capacity,
        }));
        let stop = Arc::new(AtomicBool::new(false));
        let session = Arc::new(WhepSession::new(
            resource.to_string(),
            queue,
            stop.clone(),
        ));
        self.sessions
            .lock()
            .unwrap()
            .insert(resource.to_string(), session.clone());

        let jitter_packets = if self.config.yolo {
            YOLO_JITTER_PACKETS
        } else {
            DEFAULT_JITTER_PACKETS
        };
        let media = SessionMedia::new(socket, server, jitter_packets)?;
        let runner = session.clone();
        let worker_stop = stop.clone();
        std::thread::Builder::new()
            .name(format!("whep-media-{resource}"))
            .spawn(move || {
                let mut media = media;
                run_media_loop(&mut media, &runner, &worker_stop);
            })
            .map_err(|e| format!("WHEP media thread could not start: {e}"))?;

        let location = format!("/whep/{resource}");
        write_http_response(
            stream,
            201,
            "Created",
            "application/sdp",
            &[("Location", location.as_str())],
            answer.as_bytes(),
        )
    }
}

/// One parsed HTTP request.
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

/// Read one HTTP request head and body from a connection.
fn read_http_request(stream: &mut TcpStream) -> R<HttpRequest> {
    let mut raw = Vec::new();
    let mut buf = [0u8; 4096];
    let mut head_end = None;
    while head_end.is_none() {
        let n = stream
            .read(&mut buf)
            .map_err(|e| format!("WHEP signaling read failed: {e}"))?;
        if n == 0 {
            break;
        }
        raw.extend_from_slice(&buf[..n]);
        if raw.len() > MAX_SDP_BYTES {
            break;
        }
        head_end = raw.windows(4).position(|w| w == b"\r\n\r\n").map(|i| i + 4);
    }
    let head_end = head_end.ok_or("WHEP signaling request head was incomplete".to_string())?;
    let head = String::from_utf8_lossy(&raw[..head_end]).into_owned();
    let mut lines = head.split("\r\n");
    let request_line = lines.next().unwrap_or_default();
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_string();
    let path = parts.next().unwrap_or_default().to_string();
    let mut headers = Vec::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    let content_length: usize = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
        .and_then(|(_, v)| v.trim().parse().ok())
        .unwrap_or(0);
    let mut body = raw[head_end..].to_vec();
    while body.len() < content_length {
        let n = stream
            .read(&mut buf)
            .map_err(|e| format!("WHEP signaling body read failed: {e}"))?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&buf[..n]);
        if body.len() > MAX_SDP_BYTES {
            return Err("WHEP signaling body is too large".into());
        }
    }
    body.truncate(content_length.min(MAX_SDP_BYTES));
    Ok(HttpRequest {
        method,
        path,
        headers,
        body,
    })
}

/// Write a complete HTTP response.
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
        .map_err(|e| format!("WHEP signaling write failed: {e}"))?;
    if !body.is_empty() {
        stream
            .write_all(body)
            .map_err(|e| format!("WHEP signaling body write failed: {e}"))?;
    }
    Ok(())
}

// ============================================================================
// 6. The media loop
// ============================================================================

/// Run a session's media plane until it stops or the publisher goes away.
fn run_media_loop(media: &mut SessionMedia, session: &Arc<WhepSession>, stop: &Arc<AtomicBool>) {
    let mut buf = [0u8; 2048];
    let handshake_deadline = Instant::now() + HANDSHAKE_TIMEOUT;
    let mut established = false;
    let mut pts_ms: u64 = 0;
    let mut last_timestamp: Option<u32> = None;

    while !stop.load(Ordering::Relaxed) {
        let _ = media.socket.set_read_timeout(Some(Duration::from_millis(10)));
        match media.socket.recv_from(&mut buf) {
            Ok((n, from)) => {
                if media.peer.is_none() {
                    media.peer = Some(from);
                    if let Ok(mut peer) = session.peer.lock() {
                        *peer = Some(from);
                    }
                }
                if is_stun_packet(&buf[..n]) {
                    media.answer_stun(&buf[..n], from);
                    continue;
                }
                if !established {
                    match media.server.on_datagram(&buf[..n], Instant::now()) {
                        Ok(out) => {
                            for datagram in &out {
                                let _ = media.socket.send_to(datagram, from);
                            }
                            if media.server.needs_retransmit(Instant::now()) {
                                for datagram in media.server.retransmit_flight() {
                                    let _ = media.socket.send_to(&datagram, from);
                                }
                            }
                        }
                        Err(e) => {
                            eprintln!("WHEP session {} handshake failed: {e}", session.resource);
                            return;
                        }
                    }
                    if media.server.is_complete() {
                        if let Err(e) = media.complete_handshake() {
                            eprintln!("WHEP session {} key derivation failed: {e}", session.resource);
                            return;
                        }
                        established = true;
                        session.established.store(true, Ordering::Relaxed);
                    } else if Instant::now() > handshake_deadline {
                        eprintln!(
                            "WHEP session {} timed out waiting for the DTLS handshake",
                            session.resource
                        );
                        return;
                    }
                    continue;
                }
                // Media plane: decrypt and hand the packet to the jitter buffer.
                let Some(srtp) = media.srtp.as_mut() else { continue };
                let Ok(rtp) = srtp.unprotect_rtp(&buf[..n]) else { continue };
                let Some((seq, timestamp, marker, ssrc, payload)) = parse_rtp_packet(&rtp) else {
                    continue;
                };
                media.media_ssrc = ssrc;
                media.packets = media.packets.wrapping_add(1);
                media.highest_seq = media.highest_seq.max(u32::from(seq));
                {
                    let mut stats = session.stats.lock().unwrap();
                    stats.packets += 1;
                }
                if last_timestamp != Some(timestamp) {
                    last_timestamp = Some(timestamp);
                    pts_ms = pts_ms.wrapping_add(1);
                }
                media.jitter.insert(seq, payload, marker, Instant::now());
            }
            Err(_) => {}
        }

        if !established {
            continue;
        }

        // Drain the reordering buffer into the depacketizer.
        let now = Instant::now();
        loop {
            let Some((packet, lost)) = media.jitter.take(now, DEFAULT_JITTER_DELAY) else {
                break;
            };
            if !lost.is_empty() {
                media.lost = media.lost.wrapping_add(lost.len() as u32);
                media.request_retransmit(&lost);
                let mut stats = session.stats.lock().unwrap();
                stats.lost += lost.len() as u64;
                stats.nacks += 1;
            }
            if let Some(unit) = media.depacketizer.push(&packet.payload, packet.marker) {
                let keyframe = unit
                    .first()
                    .map(|nal| nal[0] & 0x1F == 5)
                    .unwrap_or(false);
                if keyframe || !media.keyframe_seen {
                    media.keyframe_seen = true;
                }
                {
                    let mut stats = session.stats.lock().unwrap();
                    stats.units += 1;
                }
                if let Some(frame) = media.decode_access_unit(&unit, pts_ms) {
                    session.push_frame(frame);
                    let mut stats = session.stats.lock().unwrap();
                    stats.frames += 1;
                }
            }
        }

        // Ask for a keyframe when the stream has not produced one yet.
        if !media.keyframe_seen && media.request_keyframe() {
            let mut stats = session.stats.lock().unwrap();
            stats.plis += 1;
        }
        media.send_report(now);
    }
}

/// Split an RTP packet into `(sequence, timestamp, marker, ssrc, payload)`.
fn parse_rtp_packet(packet: &[u8]) -> Option<(u16, u32, bool, u32, Vec<u8>)> {
    if packet.len() < 12 {
        return None;
    }
    let marker = packet[1] & 0x80 != 0;
    let seq = u16::from_be_bytes([packet[2], packet[3]]);
    let timestamp = u32::from_be_bytes([packet[4], packet[5], packet[6], packet[7]]);
    let ssrc = u32::from_be_bytes([packet[8], packet[9], packet[10], packet[11]]);
    let header_len = SrtpContext::rtp_header_len(packet).ok()?;
    Some((seq, timestamp, marker, ssrc, packet[header_len..].to_vec()))
}

// ============================================================================
// 7. Studio source
// ============================================================================

/// A Studio scene source fed by a WHEP publisher.
///
/// The source binds to a resource name on the named endpoint; the publisher
/// may appear after the scene is built, so the source resolves its endpoint
/// and session lazily and simply has no frame to offer until then.
pub struct WhepFrameSource {
    endpoint_name: String,
    resource: String,
    endpoint: Option<Arc<WhepEndpoint>>,
    session: Option<Arc<WhepSession>>,
    stop: Arc<AtomicBool>,
}

impl WhepFrameSource {
    /// Bind to a resource on the named endpoint.
    pub fn connect(endpoint_name: &str, resource: &str, stop: Arc<AtomicBool>) -> R<Self> {
        Ok(Self {
            endpoint_name: endpoint_name.to_string(),
            resource: resource.to_string(),
            endpoint: None,
            session: None,
            stop,
        })
    }
}

impl FrameSource for WhepFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        if self.stop.load(Ordering::Relaxed) {
            return Ok(None);
        }
        if self.session.is_none() {
            if self.endpoint.is_none() {
                self.endpoint = endpoint(&self.endpoint_name);
            }
            if let Some(endpoint) = self.endpoint.as_ref() {
                self.session = endpoint.session(&self.resource);
            }
        }
        let Some(session) = self.session.as_ref() else {
            return Ok(None);
        };
        Ok(session.take_frame())
    }
}

/// The publishers that completed the DTLS handshake on every running
/// endpoint, as endpoint and resource name pairs.
pub fn established_sessions() -> Vec<(String, String)> {
    let mut out = Vec::new();
    for endpoint in endpoints().lock().unwrap().values() {
        for session in endpoint.sessions.lock().unwrap().values() {
            if session.is_established() {
                out.push((endpoint.name.clone(), session.resource.clone()));
            }
        }
    }
    out.sort();
    out
}

/// Parse a `whep:<endpoint>/<resource>` scene source id into its parts.
///
/// The endpoint name is optional: `whep:camera1` binds to the default
/// endpoint.
pub fn parse_source_id(id: &str) -> R<(String, String)> {
    let rest = id
        .trim()
        .strip_prefix("whep:")
        .ok_or_else(|| format!("{id} is not a WHEP scene source"))?;
    match rest.split_once('/') {
        Some((endpoint, resource)) => {
            if endpoint.is_empty() || resource.is_empty() {
                return Err(format!("WHEP scene source {id} is missing its resource name"));
            }
            Ok((endpoint.to_string(), resource.to_string()))
        }
        None if !rest.is_empty() => Ok((DEFAULT_ENDPOINT.to_string(), rest.to_string())),
        None => Err(format!("WHEP scene source {id} is missing its resource name")),
    }
}

// ============================================================================
// 8. The operation surface
// ============================================================================

/// Start, stop or inspect the WHEP ingest endpoint.
pub fn operation(x: &Value) -> Result<Value, String> {
    let action = x
        .get("action")
        .and_then(|v| v.as_str())
        .unwrap_or("status")
        .to_string();
    let name = x
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or(DEFAULT_ENDPOINT)
        .to_string();
    match action.as_str() {
        "start" => {
            let config = WhepEndpointConfig {
                name: name.clone(),
                http_port: x
                    .get("http_port")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as u16,
                bind: x
                    .get("bind")
                    .and_then(|v| v.as_str())
                    .unwrap_or("127.0.0.1")
                    .to_string(),
                token: x
                    .get("token")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_string(),
                yolo: x.get("yolo").and_then(|v| v.as_bool()).unwrap_or(false),
            };
            if let Some(existing) = endpoint(&name) {
                existing.stop();
            }
            let yolo = config.yolo;
            let started = WhepEndpoint::start(config)?;
            // YOLO mode lifts the process-wide software caps so the ingest
            // plane can use the whole host.
            if yolo {
                crate::memory_budget::apply_shared_config(
                    crate::memory_budget::BudgetConfig::new(crate::memory_budget::ResourceMode::Yolo),
                );
            }
            Ok(json!({
                "endpoint": started.name,
                "http_port": started.http_port,
                "fingerprint": started.fingerprint,
                "state": "listening",
                "resource_mode": if yolo { "yolo" } else { "standard" },
            }))
        }
        "stop" => {
            match endpoint(&name) {
                Some(existing) => {
                    existing.stop();
                    Ok(json!({ "endpoint": name, "state": "stopped" }))
                }
                None => Ok(json!({ "endpoint": name, "state": "absent" })),
            }
        }
        "status" => {
            match endpoint(&name) {
                Some(existing) => Ok(json!({
                    "endpoint": existing.name,
                    "http_port": existing.http_port,
                    "fingerprint": existing.fingerprint,
                    "state": "listening",
                    "sessions": existing.session_list(),
                })),
                None => Ok(json!({ "endpoint": name, "state": "absent", "sessions": [] })),
            }
        }
        "sessions" => {
            let existing = endpoint(&name)
                .ok_or_else(|| format!("WHEP endpoint {name} is not running"))?;
            let mut out = Vec::new();
            for session in existing.sessions.lock().unwrap().values() {
                let stats = *session.stats.lock().unwrap();
                out.push(json!({
                    "resource": session.resource,
                    "state": if session.is_established() { "connected" } else { "pending" },
                    "packets": stats.packets,
                    "lost": stats.lost,
                    "nacks": stats.nacks,
                    "plis": stats.plis,
                    "units": stats.units,
                    "frames": stats.frames,
                }));
            }
            Ok(json!({ "endpoint": name, "sessions": out }))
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

    /// A publisher offer in the shape a WHIP client sends.
    fn publisher_offer() -> String {
        "v=0\r\n\
         o=- 1 2 IN IP4 127.0.0.1\r\n\
         s=-\r\n\
         t=0 0\r\n\
         a=group:BUNDLE 0\r\n\
         m=video 40000 UDP/TLS/RTP/SAVPF 96\r\n\
         c=IN IP4 127.0.0.1\r\n\
         a=ice-ufrag:pubufr\r\n\
         a=ice-pwd:publisherpassword1234\r\n\
         a=fingerprint:sha-256 11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00\r\n\
         a=setup:actpass\r\n\
         a=mid:0\r\n\
         a=sendonly\r\n\
         a=rtcp-mux\r\n\
         a=rtpmap:96 H264/90000\r\n\
         a=candidate:1 1 udp 2122260223 127.0.0.1 40000 typ host\r\n"
            .to_string()
    }

    #[test]
    fn whep_offer_reads_the_ice_credentials_and_the_fingerprint() {
        let offer = parse_whep_offer(&publisher_offer()).expect("the offer parses");
        assert_eq!(offer.ice_ufrag, "pubufr");
        assert_eq!(offer.ice_pwd, "publisherpassword1234");
        assert_eq!(offer.setup, "actpass");
        assert!(
            offer.fingerprint.starts_with("112233"),
            "the fingerprint is normalised: {}",
            offer.fingerprint
        );
        assert!(!offer.fingerprint.contains(':'), "{:?}", offer.fingerprint);

        let without_fingerprint = publisher_offer().replace(
            "a=fingerprint:sha-256 11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00\r\n",
            "",
        );
        assert!(
            parse_whep_offer(&without_fingerprint).is_err(),
            "an offer without a fingerprint cannot be answered"
        );
    }

    #[test]
    fn whep_offer_that_asks_the_endpoint_to_be_the_dtls_client_is_refused() {
        let offer = publisher_offer().replace("a=setup:actpass", "a=setup:passive");
        assert!(
            parse_whep_offer(&offer).is_err(),
            "the endpoint is the DTLS server, so a publisher that wants the client role is refused"
        );
    }

    #[test]
    fn whep_answer_describes_a_receive_only_dtls_server_session() {
        let offer = parse_whep_offer(&publisher_offer()).expect("the offer parses");
        let answer = build_whep_sdp_answer(
            &offer,
            "localufr",
            "localpassword1234567",
            "AABBCCDDEEFF",
            5004,
            "127.0.0.1",
        );
        assert!(answer.contains("a=setup:passive"), "{answer}");
        assert!(answer.contains("a=recvonly"), "{answer}");
        assert!(answer.contains("a=ice-ufrag:localufr"), "{answer}");
        assert!(answer.contains("a=ice-pwd:localpassword1234567"), "{answer}");
        assert!(answer.contains("a=fingerprint:sha-256 AABBCCDDEEFF"), "{answer}");
        assert!(
            answer.contains("a=candidate:1 1 udp 2122260223 127.0.0.1 5004 typ host"),
            "{answer}"
        );
        assert!(answer.contains("m=video 5004 UDP/TLS/RTP/SAVPF 96"), "{answer}");
        assert!(answer.contains("a=rtpmap:96 H264/90000"), "{answer}");
        assert!(answer.contains("a=rtcp-fb:96 nack pli"), "{answer}");
        assert!(!answer.contains("a=sendonly"), "{answer}");
    }

    #[test]
    fn whep_jitter_buffer_orders_packets_and_reports_the_gap() {
        let mut buffer = JitterBuffer::new(8);
        let now = Instant::now();
        buffer.insert(10, vec![10], false, now);
        buffer.insert(12, vec![12], true, now);

        let (packet, lost) = buffer
            .take(now, Duration::from_millis(50))
            .expect("the head packet is ready");
        assert_eq!(packet.payload, vec![10]);
        assert!(lost.is_empty());

        assert!(
            buffer.take(now, Duration::from_millis(50)).is_none(),
            "a gap is only reported once the delay budget expires"
        );
        let (packet, lost) = buffer
            .take(now + Duration::from_millis(60), Duration::from_millis(50))
            .expect("the late packet arrives");
        assert_eq!(packet.payload, vec![12]);
        assert_eq!(lost, vec![11], "the missing packet is reported for a NACK");
    }

    #[test]
    fn whep_h264_depacketizer_handles_stap_a_single_nal_and_fu_a() {
        let mut depacketizer = H264Depacketizer::default();
        // STAP-A carrying the SPS and the PPS.
        let stap_a = [24u8, 0, 4, 0x67, 0x42, 0xE0, 0x1F, 0, 2, 0x68, 0xCE];
        assert!(depacketizer.push(&stap_a, false).is_none());
        // A single NAL IDR ends the access unit.
        let idr = [0x65u8, 0x88, 0x84, 0x21, 0x10];
        let unit = depacketizer.push(&idr, true).expect("the access unit");
        assert_eq!(unit.len(), 1);
        assert_eq!(unit[0], idr.to_vec());

        let config = depacketizer.avcc_config().expect("the avcC record");
        assert_eq!(config[0], 1, "the avcC configuration version");
        assert_eq!(config[4], 0xFF, "four byte NAL length prefixes");
        assert_eq!(config[5], 0xE1, "one sequence parameter set");

        // FU-A fragments rebuild the original NAL unit header.
        let mut depacketizer = H264Depacketizer::default();
        assert!(depacketizer.push(&[0x7C, 0x85, 0xAA, 0xBB], false).is_none());
        let unit = depacketizer
            .push(&[0x7C, 0x45, 0xCC], true)
            .expect("the reassembled access unit");
        assert_eq!(unit[0], vec![0x65, 0xAA, 0xBB, 0xCC]);
    }

    #[test]
    fn whep_source_ids_name_the_endpoint_and_the_resource() {
        assert_eq!(
            parse_source_id("whep:default/camera1").expect("the source id parses"),
            ("default".to_string(), "camera1".to_string())
        );
        assert_eq!(
            parse_source_id("whep:camera1").expect("the source id parses"),
            ("default".to_string(), "camera1".to_string())
        );
        assert!(parse_source_id("srt:127.0.0.1:9000").is_err());
        assert!(parse_source_id("whep:default/").is_err());
    }

    #[test]
    fn whep_endpoint_answers_a_publisher_offer_over_http() {
        let endpoint = WhepEndpoint::start(WhepEndpointConfig {
            name: "http-test".to_string(),
            http_port: 0,
            bind: "127.0.0.1".to_string(),
            token: "publish-token".to_string(),
            yolo: false,
        })
        .expect("the endpoint starts");
        let port = endpoint.http_port;

        // A publisher without the bearer token is refused.
        let refused = post_offer(port, "camera1", &publisher_offer(), None);
        assert!(
            refused.starts_with("HTTP/1.1 401"),
            "an unauthorized publisher is refused: {refused}"
        );

        let answered = post_offer(port, "camera1", &publisher_offer(), Some("publish-token"));
        assert!(
            answered.starts_with("HTTP/1.1 201"),
            "the publisher is answered: {answered}"
        );
        assert!(
            answered.contains("Location: /whep/camera1"),
            "the answer names the resource: {answered}"
        );
        assert!(
            answered.contains("a=setup:passive"),
            "the endpoint is the DTLS server: {answered}"
        );
        endpoint.stop();
    }

    /// POST a publisher offer and read the whole HTTP answer.
    fn post_offer(
        port: u16,
        resource: &str,
        offer: &str,
        token: Option<&str>,
    ) -> String {
        let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).expect("the endpoint accepts");
        let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
        let mut request = format!(
            "POST /whep/{resource} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/sdp\r\nContent-Length: {}\r\nConnection: close\r\n",
            offer.len()
        );
        if let Some(token) = token {
            request.push_str(&format!("Authorization: Bearer {token}\r\n"));
        }
        request.push_str("\r\n");
        request.push_str(offer);
        stream.write_all(request.as_bytes()).expect("the request is sent");
        let mut raw = Vec::new();
        let _ = stream.read_to_end(&mut raw);
        String::from_utf8_lossy(&raw).into_owned()
    }

    #[test]
    fn whep_end_to_end_receives_a_whip_publisher_over_dtls_and_srtp() {
        let endpoint = WhepEndpoint::start(WhepEndpointConfig {
            name: "e2e".to_string(),
            http_port: 0,
            bind: "127.0.0.1".to_string(),
            token: String::new(),
            yolo: false,
        })
        .expect("the endpoint starts");
        let port = endpoint.http_port;

        // The product's own WHIP client publishes into the endpoint.
        let url = format!("whip://127.0.0.1:{port}/whep/camera1");
        let ep = Endpoint::parse(&url).expect("the WHIP endpoint parses");
        let mut sink = WhipStreamSink::connect(
            &ep,
            StreamTracks {
                video: true,
                audio: false,
            },
            None,
            Duration::from_secs(15),
        )
        .expect("the WHIP client completes POST, ICE, DTLS 1.2 and SRTP");

        // A real H.264 keyframe from the product's own encoder.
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
        coded.extend(encoder.flush_pictures(&topo));
        let frame = coded
            .into_iter()
            .next()
            .map(|(frame, _)| frame)
            .expect("the encoder produced a picture");
        sink.write_packet(&Packet {
            kind: PacketKind::Config,
            pts_ms: 0,
            bytes: encoder.avcc_record(),
        })
        .expect("the configuration packet is sent");
        sink.write_packet(&Packet {
            kind: PacketKind::KeyFrame,
            pts_ms: 0,
            bytes: frame.avcc_sample,
        })
        .expect("the keyframe is sent");

        // The endpoint decrypts, depacketizes and decodes the picture.
        let deadline = Instant::now() + Duration::from_secs(15);
        let mut decoded = 0u64;
        let mut units = 0u64;
        let mut packets = 0u64;
        while Instant::now() < deadline {
            if let Some(session) = endpoint.session("camera1") {
                let stats = *session.stats.lock().unwrap();
                packets = stats.packets;
                units = stats.units;
                decoded = stats.frames;
                if decoded > 0 {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(packets > 0, "the endpoint received SRTP packets");
        assert!(units > 0, "the endpoint recovered H.264 access units");
        assert!(decoded > 0, "the endpoint decoded the published picture");

        let session = endpoint.session("camera1").expect("the session is live");
        let picture = session.take_frame().expect("the decoded picture is queued");
        assert_eq!(picture.width, width as u32);
        assert_eq!(picture.height, height as u32);
        endpoint.stop();
    }
}
