//! RIST (Reliable Internet Stream Transport) — VSF TR-06-1 Simple Profile and
//! VSF TR-06-2 Main Profile implemented in pure Rust with zero `unsafe` code
//! and zero external transport or cryptography dependencies.
//!
//! Architecture:
//!
//! 1. **RTP Framing (RFC 3550 + VSF TR-06-1 §5.1)** — 12-byte header, CSRCs,
//!    header extensions, padding, 90 kHz timestamps, 16-bit sequence numbers
//!    tracked in 32-bit extended sequence space, and TR-06-1 retransmission
//!    marking via SSRC LSB (`ssrc | 1`).
//! 2. **RTCP Control & ARQ (RFC 3550 + RFC 4585 + VSF TR-06-1 §5.2 + TR-06-2)** —
//!    compound RTCP encoding/decoding carrying Sender Reports (SR), Receiver
//!    Reports (RR) with RFC 3550 §A.8 jitter & RTT estimation, Source
//!    Description (SDES CNAME), BYE, RFC 4585 Bitmask NACK (PT=205, FMT=1),
//!    VSF TR-06-1 Range NACK (PT=204, subtype=0, name `RIST`), and TR-06-2
//!    Echo Request / Response (PT=204, subtype=2/3, name `RIST`).
//! 3. **GRE Tunneling & Main Profile Encryption (VSF TR-06-2 §5.1–§5.2)** —
//!    single-port bidirectional GRE tunneling (Reduced-Overhead `0x88B5` with
//!    virtual source/destination ports and full IPv4/UDP-in-GRE `0x0800`),
//!    dynamic peer learning for NAT traversal, keepalives, PBKDF2-HMAC-SHA256
//!    pre-shared key derivation, FIPS-197 AES-128-CTR and AES-256-CTR payload
//!    encryption with per-packet GRE Key + Sequence IV, key parity rotation,
//!    and optional constant-time HMAC-SHA256 packet authentication.
//! 4. **Retransmission Buffer & Jitter Buffer** — sender packet history indexed
//!    in 32-bit extended sequence space with immediate NACK-triggered
//!    retransmission and configurable retry limits; receiver reordering jitter
//!    buffer with gap detection, paced NACK scheduling, recovery accounting,
//!    and bounded late-drop so lost packets never stall live playout.
//! 5. **UDP Transport Endpoints (`RistSender`, `RistReceiver`, `RistLiveLink`)** —
//!    dual-port Simple Profile (`P` RTP + `P+1` RTCP) and single-port Main
//!    Profile GRE tunneling, supporting both raw MPEG-TS RTP (`PT=33`) and
//!    fragmented studio media / reliable file streams (`PT=96`/`PT=97`).
//! 6. **Operation Surface (`operation`)** — CLI, RPC/MCP, and UI entrypoints
//!    for `send`, `receive`, `listen`, `live-send`, `live-receive`, `inspect`,
//!    `probe`, and `stats`, with every operational parameter runtime-configurable
//!    and zero passphrase leakage.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, ToSocketAddrs, UdpSocket};
use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use serde_json::{json, Value};

use crate::transport_srt::{hmac_sha256, pbkdf2_hmac_sha256, Aes};

/// Result alias for RIST transport operations.
pub type R<T> = Result<T, String>;

/// Default RIST UDP port (VSF TR-06-1 / TR-06-2 convention).
pub const DEFAULT_RIST_PORT: u16 = 1968;
/// Default RTP payload size for 7 MPEG-TS packets (7 * 188 bytes).
pub const DEFAULT_RIST_MTU: usize = 1316;
/// Fixed RTP header length without CSRCs or extensions.
pub const RTP_HEADER_LEN: usize = 12;
/// Standard RTP payload type for MPEG-2 Transport Stream (RFC 2250).
pub const RTP_PT_MPEG_TS: u8 = 33;
/// Dynamic RTP payload type for studio live media frames (Config/Video/Audio).
pub const RTP_PT_LIVE_FRAME: u8 = 96;
/// Dynamic RTP payload type for framed byte stream / file transfer messages.
pub const RTP_PT_STREAM_MESSAGE: u8 = 97;

/// GRE protocol type for VSF TR-06-2 Reduced-Overhead tunneling.
pub const GRE_PROTO_RIST_REDUCED: u16 = 0x88B5;
/// GRE protocol type for IPv4-in-GRE tunneling (RFC 2784).
pub const GRE_PROTO_IPV4: u16 = 0x0800;

/// RTCP packet types.
pub const RTCP_PT_SR: u8 = 200;
pub const RTCP_PT_RR: u8 = 201;
pub const RTCP_PT_SDES: u8 = 202;
pub const RTCP_PT_BYE: u8 = 203;
pub const RTCP_PT_APP: u8 = 204;
pub const RTCP_PT_RTPFB: u8 = 205;

/// VSF TR-06-1 / TR-06-2 RTCP APP 4-byte ASCII name.
pub const RIST_APP_NAME: [u8; 4] = *b"RIST";
/// VSF TR-06-1 Range NACK APP subtype.
pub const RIST_APP_SUBTYPE_NACK_RANGE: u8 = 0;
/// VSF TR-06-2 Echo Request APP subtype.
pub const RIST_APP_SUBTYPE_ECHO_REQ: u8 = 2;
/// VSF TR-06-2 Echo Response APP subtype.
pub const RIST_APP_SUBTYPE_ECHO_RESP: u8 = 3;

/// Authentication tag length in bytes when packet authentication is active.
const AUTH_TAG_LEN: usize = 16;
/// Fragment header length for multi-packet message framing (`msg_id:u32, frag_idx:u16, frag_count:u16`).
const FRAG_HEADER_LEN: usize = 8;

/// Supported CLI/RPC/UI actions for `transport_rist`.
pub const ACTIONS: &[&str] = &[
    "send",
    "receive",
    "listen",
    "live-send",
    "live-receive",
    "inspect",
    "probe",
    "stats",
];

// ---------------------------------------------------------------------------
// Configuration & Profile Enums
// ---------------------------------------------------------------------------

/// RIST protocol profile (VSF TR-06-1 Simple vs. VSF TR-06-2 Main).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RistProfile {
    /// VSF TR-06-1 Simple Profile: dual-port RTP (P) + RTCP (P+1), no GRE tunnel.
    Simple,
    /// VSF TR-06-2 Main Profile: single-port GRE tunnel with virtual ports,
    /// keepalive/echo, and optional AES-128/AES-256 PSK encryption.
    Main,
}

impl RistProfile {
    pub fn id(self) -> &'static str {
        match self {
            Self::Simple => "simple",
            Self::Main => "main",
        }
    }

    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "simple" | "tr-06-1" | "tr06-1" | "0" => Ok(Self::Simple),
            "main" | "tr-06-2" | "tr06-2" | "1" | "" => Ok(Self::Main),
            other => Err(format!(
                "RIST profile must be 'simple' or 'main', got '{other}'"
            )),
        }
    }
}

/// Connection initiation role.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RistRole {
    /// Initiates traffic toward a known remote peer address.
    Caller,
    /// Binds a local port and accepts packets from a remote peer (learning NAT address).
    Listener,
    /// Binds a local port and targets a remote peer simultaneously.
    Rendezvous,
}

impl RistRole {
    pub fn id(self) -> &'static str {
        match self {
            Self::Caller => "caller",
            Self::Listener => "listener",
            Self::Rendezvous => "rendezvous",
        }
    }

    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "caller" | "sender" | "client" => Ok(Self::Caller),
            "listener" | "receiver" | "server" => Ok(Self::Listener),
            "rendezvous" | "bidirectional" => Ok(Self::Rendezvous),
            other => Err(format!(
                "RIST role must be 'caller', 'listener', or 'rendezvous', got '{other}'"
            )),
        }
    }
}

/// Main Profile encryption cipher selection (VSF TR-06-2 §5.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RistEncryption {
    None,
    Aes128,
    Aes256,
}

impl RistEncryption {
    pub fn id(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Aes128 => "aes128",
            Self::Aes256 => "aes256",
        }
    }

    pub fn key_len(self) -> usize {
        match self {
            Self::None => 0,
            Self::Aes128 => 16,
            Self::Aes256 => 32,
        }
    }

    pub fn gre_key_size_bits(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Aes128 => 1,
            Self::Aes256 => 2,
        }
    }

    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "" | "none" | "off" | "0" => Ok(Self::None),
            "aes128" | "aes-128" | "aes-128-ctr" | "128" => Ok(Self::Aes128),
            "aes256" | "aes-256" | "aes-256-ctr" | "256" => Ok(Self::Aes256),
            other => Err(format!(
                "RIST encryption must be 'none', 'aes128', or 'aes256', got '{other}'"
            )),
        }
    }
}

/// RTCP NACK encoding style (VSF TR-06-1 §5.2.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NackMode {
    /// VSF TR-06-1 compact Range-based NACK (PT=204 APP "RIST").
    Range,
    /// RFC 4585 Generic Bitmask NACK (PT=205 FMT=1).
    Bitmask,
    /// Emit both Range and Bitmask NACKs for maximum peer compatibility.
    Both,
}

impl NackMode {
    pub fn id(self) -> &'static str {
        match self {
            Self::Range => "range",
            Self::Bitmask => "bitmask",
            Self::Both => "both",
        }
    }

    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "" | "range" => Ok(Self::Range),
            "bitmask" | "rfc4585" => Ok(Self::Bitmask),
            "both" => Ok(Self::Both),
            other => Err(format!(
                "RIST nack_mode must be 'range', 'bitmask', or 'both', got '{other}'"
            )),
        }
    }
}

/// Main Profile GRE tunnel encapsulation format (VSF TR-06-2 §5.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TunnelMode {
    /// Reduced-Overhead GRE (`0x88B5`) with 4-byte virtual src/dst ports.
    ReducedOverhead,
    /// Full IPv4/UDP-in-GRE (`0x0800`) encapsulation.
    Ipv4Udp,
}

impl TunnelMode {
    pub fn id(self) -> &'static str {
        match self {
            Self::ReducedOverhead => "reduced_overhead",
            Self::Ipv4Udp => "ipv4_udp",
        }
    }

    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "" | "reduced_overhead" | "reduced" | "direct" => Ok(Self::ReducedOverhead),
            "ipv4_udp" | "ipv4" | "ip" => Ok(Self::Ipv4Udp),
            other => Err(format!(
                "RIST tunnel_mode must be 'reduced_overhead' or 'ipv4_udp', got '{other}'"
            )),
        }
    }
}

/// Complete runtime-configurable RIST transport configuration.
/// Zero hardcoded ceilings: every operational parameter can be configured at runtime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RistConfig {
    pub profile: RistProfile,
    /// Jitter / retransmission recovery buffer duration in milliseconds (0 = immediate playout).
    pub buffer_ms: u32,
    /// Maximum RTP payload bytes per packet (default 1316 = 7 * 188 MPEG-TS bytes).
    pub mtu: usize,
    /// Reorder window capacity in packets (0 = unbounded).
    pub reorder_window_packets: usize,
    /// Minimum interval between NACK retransmissions for the same missing sequence (ms).
    pub nack_interval_ms: u32,
    /// Maximum NACK / retransmission attempts per packet (0 = unlimited while within buffer).
    pub max_retransmits: u32,
    /// Periodic RTCP SR/RR + SDES interval in milliseconds.
    pub rtcp_interval_ms: u32,
    /// Main Profile GRE tunnel keepalive / echo interval in milliseconds.
    pub keepalive_ms: u32,
    /// Session idle / transfer timeout in milliseconds.
    pub timeout_ms: u64,
    /// Main Profile PSK encryption mode.
    pub encryption: RistEncryption,
    /// Pre-shared passphrase (never serialized to logs or responses).
    pub passphrase: String,
    /// PBKDF2-HMAC-SHA256 iteration count for key derivation (default 2048 per TR-06-2).
    pub pbkdf2_iterations: u32,
    /// Append and verify 16-byte HMAC-SHA256 authentication tag on encrypted Main Profile packets.
    pub authenticate_packets: bool,
    /// Rotate encryption key parity every N packets (0 = disabled).
    pub key_rotation_packets: u64,
    /// Main Profile GRE encapsulation format.
    pub tunnel_mode: TunnelMode,
    /// Main Profile virtual source port (even = RTP, odd = RTCP).
    pub virt_src_port: u16,
    /// Main Profile virtual destination port (even = RTP, odd = RTCP).
    pub virt_dst_port: u16,
    /// RTCP NACK encoding style.
    pub nack_mode: NackMode,
    /// Neutral RTCP SDES CNAME (must not carry user/host PII).
    pub cname: String,
    /// Optional bandwidth pacing cap in kbps (0 = uncapped).
    pub bandwidth_kbps: u32,
    /// RTP payload type (33 = MPEG-TS, 96 = live studio frames, 97 = stream messages).
    pub payload_type: u8,
}

impl Default for RistConfig {
    fn default() -> Self {
        Self {
            profile: RistProfile::Main,
            buffer_ms: 200,
            mtu: DEFAULT_RIST_MTU,
            reorder_window_packets: 1024,
            nack_interval_ms: 20,
            max_retransmits: 10,
            rtcp_interval_ms: 100,
            keepalive_ms: 1000,
            timeout_ms: 15_000,
            encryption: RistEncryption::None,
            passphrase: String::new(),
            pbkdf2_iterations: 2048,
            authenticate_packets: true,
            key_rotation_packets: 0,
            tunnel_mode: TunnelMode::ReducedOverhead,
            virt_src_port: DEFAULT_RIST_PORT,
            virt_dst_port: DEFAULT_RIST_PORT,
            nack_mode: NackMode::Range,
            cname: "disc-library".to_string(),
            bandwidth_kbps: 0,
            payload_type: RTP_PT_MPEG_TS,
        }
    }
}

impl RistConfig {
    /// Validate configuration invariants without imposing artificial ceilings.
    pub fn validate(&self) -> R<()> {
        if self.mtu < 16 {
            return Err("RIST mtu must be at least 16 bytes".into());
        }
        if self.nack_interval_ms == 0 {
            return Err("RIST nack_interval_ms must be greater than zero".into());
        }
        if self.rtcp_interval_ms == 0 {
            return Err("RIST rtcp_interval_ms must be greater than zero".into());
        }
        if self.keepalive_ms == 0 {
            return Err("RIST keepalive_ms must be greater than zero".into());
        }
        if self.timeout_ms == 0 {
            return Err("RIST timeout_ms must be greater than zero".into());
        }
        if self.payload_type > 127 {
            return Err("RIST RTP payload_type must be in 0..=127".into());
        }
        if self.encryption != RistEncryption::None {
            if self.profile == RistProfile::Simple {
                return Err(
                    "RIST encryption requires Main profile (VSF TR-06-2); Simple profile is unencrypted"
                        .into(),
                );
            }
            if self.passphrase.is_empty() {
                return Err("RIST encryption requires a non-empty passphrase".into());
            }
            if self.pbkdf2_iterations == 0 {
                return Err("RIST pbkdf2_iterations must be greater than zero".into());
            }
        }
        if self.profile == RistProfile::Main {
            if self.virt_src_port == 0 || self.virt_dst_port == 0 {
                return Err("RIST Main profile virtual ports must be in 1..=65534".into());
            }
            if self.virt_src_port == u16::MAX || self.virt_dst_port == u16::MAX {
                return Err("RIST Main profile virtual RTP port must allow port+1 for RTCP".into());
            }
        }
        if self.cname.len() > 255 {
            return Err("RIST RTCP SDES cname must be at most 255 bytes".into());
        }
        Ok(())
    }

    /// Return a secret-free JSON summary of the configuration.
    pub fn to_redacted_json(&self) -> Value {
        json!({
            "profile": self.profile.id(),
            "buffer_ms": self.buffer_ms,
            "mtu": self.mtu,
            "reorder_window_packets": self.reorder_window_packets,
            "nack_interval_ms": self.nack_interval_ms,
            "max_retransmits": self.max_retransmits,
            "rtcp_interval_ms": self.rtcp_interval_ms,
            "keepalive_ms": self.keepalive_ms,
            "timeout_ms": self.timeout_ms,
            "encryption": self.encryption.id(),
            "encrypted": self.encryption != RistEncryption::None,
            "passphrase_configured": !self.passphrase.is_empty(),
            "pbkdf2_iterations": self.pbkdf2_iterations,
            "authenticate_packets": self.authenticate_packets,
            "key_rotation_packets": self.key_rotation_packets,
            "tunnel_mode": self.tunnel_mode.id(),
            "virt_src_port": self.virt_src_port,
            "virt_dst_port": self.virt_dst_port,
            "nack_mode": self.nack_mode.id(),
            "cname": self.cname,
            "bandwidth_kbps": self.bandwidth_kbps,
            "payload_type": self.payload_type,
        })
    }
}

/// Parsed `rist://` URL representation (VSF TR-06-2 URL syntax).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RistUrl {
    pub host: String,
    pub port: u16,
    pub profile: Option<RistProfile>,
    pub role: Option<RistRole>,
    pub buffer_ms: Option<u32>,
    pub encryption: Option<RistEncryption>,
    pub passphrase: Option<String>,
    pub virt_dst_port: Option<u16>,
    pub virt_src_port: Option<u16>,
    pub tunnel_mode: Option<TunnelMode>,
    pub nack_mode: Option<NackMode>,
    pub cname: Option<String>,
    pub bandwidth_kbps: Option<u32>,
    pub stream_id: String,
}

impl RistUrl {
    /// Parse a `rist://host[:port][/stream_id][?param=value&...]` URL.
    pub fn parse(raw: &str) -> R<Self> {
        let trimmed = raw.trim();
        let lower = trimmed.to_ascii_lowercase();
        if !lower.starts_with("rist://") {
            return Err(format!("RIST URL must start with rist://: {trimmed}"));
        }
        let rest = &trimmed["rist://".len()..];
        let (authority, remainder) = match rest.find(|c| c == '/' || c == '?') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, ""),
        };
        if authority.is_empty() {
            return Err("RIST URL must specify a host".into());
        }
        // Optional leading `@` (RIST listener URL shorthand `rist://@0.0.0.0:1968`).
        let (at_listener, authority_clean) = match authority.strip_prefix('@') {
            Some(after) => (true, after),
            None => (false, authority),
        };
        let (host, port_text) = if let Some(v6) = authority_clean.strip_prefix('[') {
            let close = v6
                .find(']')
                .ok_or("RIST URL holds an unterminated IPv6 host")?;
            let host = format!("[{}]", &v6[..close]);
            let port = v6[close + 1..].strip_prefix(':');
            (host, port)
        } else {
            match authority_clean.split_once(':') {
                Some((h, p)) => (h.to_string(), Some(p)),
                None => (authority_clean.to_string(), None),
            }
        };
        if host.is_empty() {
            return Err("RIST URL must specify a host".into());
        }
        let port = match port_text {
            Some(p) => p
                .parse::<u16>()
                .map_err(|_| format!("RIST URL holds an invalid port: {p}"))?,
            None => DEFAULT_RIST_PORT,
        };
        if port == 0 {
            return Err("RIST URL port must be between 1 and 65535".into());
        }

        let (path_part, query) = match remainder.find('?') {
            Some(idx) => (&remainder[..idx], Some(&remainder[idx + 1..])),
            None => (remainder, None),
        };
        let mut out = Self {
            host,
            port,
            profile: None,
            role: at_listener.then_some(RistRole::Listener),
            buffer_ms: None,
            encryption: None,
            passphrase: None,
            virt_dst_port: None,
            virt_src_port: None,
            tunnel_mode: None,
            nack_mode: None,
            cname: None,
            bandwidth_kbps: None,
            stream_id: path_part.trim_matches('/').to_string(),
        };

        if let Some(q) = query {
            for pair in q.split('&') {
                if pair.is_empty() {
                    continue;
                }
                let Some((k, v)) = pair.split_once('=') else {
                    continue;
                };
                match k.to_ascii_lowercase().as_str() {
                    "profile" => out.profile = Some(RistProfile::parse(v)?),
                    "role" | "mode" => out.role = Some(RistRole::parse(v)?),
                    "buffer" | "buffer_ms" | "latency" | "latency_ms" => {
                        out.buffer_ms = Some(
                            v.parse::<u32>()
                                .map_err(|_| format!("invalid RIST buffer_ms: {v}"))?,
                        );
                    }
                    "encryption" | "aes-type" | "aes_type" => {
                        out.encryption = Some(RistEncryption::parse(v)?);
                    }
                    "secret" | "passphrase" => {
                        if !v.is_empty() {
                            out.passphrase = Some(v.to_string());
                        }
                    }
                    "virt-dst-port" | "virt_dst_port" => {
                        out.virt_dst_port = Some(
                            v.parse::<u16>()
                                .map_err(|_| format!("invalid RIST virt-dst-port: {v}"))?,
                        );
                    }
                    "virt-src-port" | "virt_src_port" => {
                        out.virt_src_port = Some(
                            v.parse::<u16>()
                                .map_err(|_| format!("invalid RIST virt-src-port: {v}"))?,
                        );
                    }
                    "tunnel" | "tunnel_mode" => out.tunnel_mode = Some(TunnelMode::parse(v)?),
                    "nack" | "nack_mode" => out.nack_mode = Some(NackMode::parse(v)?),
                    "cname" => out.cname = Some(v.to_string()),
                    "bandwidth" | "bandwidth_kbps" => {
                        out.bandwidth_kbps = Some(
                            v.parse::<u32>()
                                .map_err(|_| format!("invalid RIST bandwidth: {v}"))?,
                        );
                    }
                    "streamid" | "stream_id" => out.stream_id = v.to_string(),
                    _ => {}
                }
            }
        }
        Ok(out)
    }

    /// Apply URL overrides onto a base `RistConfig`.
    pub fn apply_to(&self, config: &mut RistConfig) {
        if let Some(p) = self.profile {
            config.profile = p;
        }
        if let Some(b) = self.buffer_ms {
            config.buffer_ms = b;
        }
        if let Some(ref pass) = self.passphrase {
            config.passphrase = pass.clone();
            if self.encryption.is_none() && config.encryption == RistEncryption::None {
                config.encryption = RistEncryption::Aes256;
            }
        }
        if let Some(e) = self.encryption {
            config.encryption = e;
        }
        if let Some(vp) = self.virt_dst_port {
            config.virt_dst_port = vp;
        }
        if let Some(vp) = self.virt_src_port {
            config.virt_src_port = vp;
        }
        if let Some(tm) = self.tunnel_mode {
            config.tunnel_mode = tm;
        }
        if let Some(nm) = self.nack_mode {
            config.nack_mode = nm;
        }
        if let Some(ref cn) = self.cname {
            config.cname = cn.clone();
        }
        if let Some(bw) = self.bandwidth_kbps {
            config.bandwidth_kbps = bw;
        }
    }
}

/// Live transport metrics collected truthfully from wire activity.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RistStats {
    pub packets_sent: u64,
    pub bytes_sent: u64,
    pub packets_received: u64,
    pub bytes_received: u64,
    pub retransmitted_packets: u64,
    pub recovered_packets: u64,
    pub nacks_sent: u64,
    pub nacks_received: u64,
    pub rtx_not_found: u64,
    pub late_dropped_packets: u64,
    pub duplicate_packets: u64,
    pub out_of_order_packets: u64,
    pub rtcp_sent: u64,
    pub rtcp_received: u64,
    pub keepalives_sent: u64,
    pub keepalives_received: u64,
    pub auth_failures: u64,
    pub key_rotations: u64,
    pub rtt_ms: f64,
    pub jitter_ms: f64,
}

impl RistStats {
    /// Link quality percentage (0.0..=100.0) computed from delivered vs. lost packets.
    pub fn quality_percent(&self) -> f64 {
        let total = self.packets_received.saturating_add(self.late_dropped_packets);
        if total == 0 {
            return 100.0;
        }
        let delivered = self.packets_received.saturating_sub(self.duplicate_packets);
        ((delivered as f64 / total as f64) * 100.0).clamp(0.0, 100.0)
    }

    pub fn to_json(&self) -> Value {
        json!({
            "packets_sent": self.packets_sent,
            "bytes_sent": self.bytes_sent,
            "packets_received": self.packets_received,
            "bytes_received": self.bytes_received,
            "retransmitted_packets": self.retransmitted_packets,
            "recovered_packets": self.recovered_packets,
            "nacks_sent": self.nacks_sent,
            "nacks_received": self.nacks_received,
            "rtx_not_found": self.rtx_not_found,
            "late_dropped_packets": self.late_dropped_packets,
            "duplicate_packets": self.duplicate_packets,
            "out_of_order_packets": self.out_of_order_packets,
            "rtcp_sent": self.rtcp_sent,
            "rtcp_received": self.rtcp_received,
            "keepalives_sent": self.keepalives_sent,
            "keepalives_received": self.keepalives_received,
            "auth_failures": self.auth_failures,
            "key_rotations": self.key_rotations,
            "rtt_ms": (self.rtt_ms * 1000.0).round() / 1000.0,
            "jitter_ms": (self.jitter_ms * 1000.0).round() / 1000.0,
            "quality_percent": (self.quality_percent() * 100.0).round() / 100.0,
        })
    }
}

// ---------------------------------------------------------------------------
// Utility Helpers
// ---------------------------------------------------------------------------

fn be_u16(bytes: &[u8]) -> u16 {
    u16::from_be_bytes([bytes[0], bytes[1]])
}

fn be_u32(bytes: &[u8]) -> u32 {
    u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn random_u32() -> R<u32> {
    let mut b = [0u8; 4];
    getrandom::fill(&mut b).map_err(|e| format!("random bytes: {e}"))?;
    Ok(u32::from_be_bytes(b))
}

fn ntp_now() -> (u32, u32) {
    const NTP_UNIX_DELTA: u64 = 2_208_988_800;
    let since = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = since.as_secs().wrapping_add(NTP_UNIX_DELTA) as u32;
    let frac = (((since.subsec_nanos() as u64) << 32) / 1_000_000_000) as u32;
    (secs, frac)
}

fn ntp_compact32(sec: u32, frac: u32) -> u32 {
    ((sec & 0xFFFF) << 16) | (frac >> 16)
}

fn monotonic_us(origin: Instant) -> u64 {
    origin.elapsed().as_micros().min(u64::MAX as u128) as u64
}

fn rtp_timestamp_90khz(elapsed_us: u64) -> u32 {
    ((elapsed_us as u128 * 90_000) / 1_000_000) as u32
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

// ---------------------------------------------------------------------------
// 1. RTP Framing (RFC 3550 + VSF TR-06-1 §5.1)
// ---------------------------------------------------------------------------

/// An RTP packet carrying MPEG-TS or framed live media over RIST.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RtpPacket {
    pub padding: bool,
    pub marker: bool,
    pub payload_type: u8,
    pub sequence: u16,
    pub timestamp: u32,
    pub ssrc: u32,
    pub csrcs: Vec<u32>,
    pub extension: Option<(u16, Vec<u8>)>,
    pub payload: Vec<u8>,
}

impl RtpPacket {
    /// Construct an original (non-retransmitted) RTP packet with even SSRC (LSB=0).
    pub fn new(
        payload_type: u8,
        sequence: u16,
        timestamp: u32,
        ssrc: u32,
        marker: bool,
        payload: Vec<u8>,
    ) -> Self {
        Self {
            padding: false,
            marker,
            payload_type: payload_type & 0x7F,
            sequence,
            timestamp,
            ssrc: ssrc & !1,
            csrcs: Vec::new(),
            extension: None,
            payload,
        }
    }

    /// True if this packet is a VSF TR-06-1 retransmission (`ssrc & 1 != 0`).
    pub fn is_retransmission(&self) -> bool {
        (self.ssrc & 1) != 0
    }

    /// Return the base stream SSRC with the retransmission bit cleared.
    pub fn original_ssrc(&self) -> u32 {
        self.ssrc & !1
    }

    /// Clone this packet marked as a VSF TR-06-1 retransmission (`ssrc | 1`).
    pub fn as_retransmission(&self) -> Self {
        let mut copy = self.clone();
        copy.ssrc |= 1;
        copy
    }

    /// Serialize to RFC 3550 wire bytes.
    pub fn encode(&self) -> R<Vec<u8>> {
        if self.csrcs.len() > 15 {
            return Err("RTP packet may carry at most 15 CSRC entries".into());
        }
        let ext_len = if let Some((_, ref data)) = self.extension {
            if data.len() % 4 != 0 {
                return Err("RTP header extension data must be 32-bit aligned".into());
            }
            4 + data.len()
        } else {
            0
        };
        let mut out = Vec::with_capacity(
            RTP_HEADER_LEN + self.csrcs.len() * 4 + ext_len + self.payload.len(),
        );
        let b0 = (2u8 << 6)
            | ((self.padding as u8) << 5)
            | ((self.extension.is_some() as u8) << 4)
            | (self.csrcs.len() as u8);
        let b1 = ((self.marker as u8) << 7) | (self.payload_type & 0x7F);
        out.push(b0);
        out.push(b1);
        out.extend_from_slice(&self.sequence.to_be_bytes());
        out.extend_from_slice(&self.timestamp.to_be_bytes());
        out.extend_from_slice(&self.ssrc.to_be_bytes());
        for &csrc in &self.csrcs {
            out.extend_from_slice(&csrc.to_be_bytes());
        }
        if let Some((profile, ref data)) = self.extension {
            out.extend_from_slice(&profile.to_be_bytes());
            out.extend_from_slice(&((data.len() / 4) as u16).to_be_bytes());
            out.extend_from_slice(data);
        }
        out.extend_from_slice(&self.payload);
        Ok(out)
    }

    /// Parse an RFC 3550 RTP packet from wire bytes.
    pub fn decode(bytes: &[u8]) -> R<Self> {
        if bytes.len() < RTP_HEADER_LEN {
            return Err("RTP packet shorter than 12-byte fixed header".into());
        }
        let version = bytes[0] >> 6;
        if version != 2 {
            return Err(format!("unsupported RTP version {version} (expected 2)"));
        }
        let padding = (bytes[0] & 0x20) != 0;
        let has_ext = (bytes[0] & 0x10) != 0;
        let cc = (bytes[0] & 0x0F) as usize;
        let marker = (bytes[1] & 0x80) != 0;
        let payload_type = bytes[1] & 0x7F;
        let sequence = be_u16(&bytes[2..4]);
        let timestamp = be_u32(&bytes[4..8]);
        let ssrc = be_u32(&bytes[8..12]);

        let mut offset = RTP_HEADER_LEN;
        if bytes.len() < offset + cc * 4 {
            return Err("RTP packet truncated inside CSRC list".into());
        }
        let mut csrcs = Vec::with_capacity(cc);
        for _ in 0..cc {
            csrcs.push(be_u32(&bytes[offset..offset + 4]));
            offset += 4;
        }

        let extension = if has_ext {
            if bytes.len() < offset + 4 {
                return Err("RTP packet truncated inside extension header".into());
            }
            let profile = be_u16(&bytes[offset..offset + 2]);
            let words = be_u16(&bytes[offset + 2..offset + 4]) as usize;
            offset += 4;
            let ext_bytes = words * 4;
            if bytes.len() < offset + ext_bytes {
                return Err("RTP packet truncated inside extension body".into());
            }
            let data = bytes[offset..offset + ext_bytes].to_vec();
            offset += ext_bytes;
            Some((profile, data))
        } else {
            None
        };

        let mut payload_end = bytes.len();
        if padding {
            if payload_end <= offset {
                return Err("RTP padding bit set on empty payload".into());
            }
            let pad_len = bytes[payload_end - 1] as usize;
            if pad_len == 0 || pad_len > payload_end - offset {
                return Err("invalid RTP padding length".into());
            }
            payload_end -= pad_len;
        }

        Ok(Self {
            padding,
            marker,
            payload_type,
            sequence,
            timestamp,
            ssrc,
            csrcs,
            extension,
            payload: bytes[offset..payload_end].to_vec(),
        })
    }
}

/// Wrap-around-safe 32-bit extended sequence number tracker for 16-bit RTP sequences.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExtendedSequence {
    initialized: bool,
    roc: u16,
    max_seq: u16,
}

impl ExtendedSequence {
    pub fn new() -> Self {
        Self::default()
    }

    /// Map a 16-bit RTP sequence into 32-bit extended sequence space, advancing
    /// the rollover counter when crossing 65535 -> 0.
    pub fn unwrap(&mut self, seq: u16) -> u32 {
        if !self.initialized {
            self.initialized = true;
            self.max_seq = seq;
            self.roc = 0;
            return seq as u32;
        }
        let delta = seq.wrapping_sub(self.max_seq);
        if delta < 0x8000 {
            if seq < self.max_seq {
                self.roc = self.roc.wrapping_add(1);
            }
            self.max_seq = seq;
            ((self.roc as u32) << 16) | (seq as u32)
        } else {
            // Reordered / older packet behind max_seq.
            let roc = if seq > self.max_seq {
                self.roc.wrapping_sub(1)
            } else {
                self.roc
            };
            ((roc as u32) << 16) | (seq as u32)
        }
    }

    /// Map a 16-bit sequence relative to a known highest extended sequence without mutating state.
    pub fn resolve_relative(reference_ext: u32, seq16: u16) -> u32 {
        let ref_lo = (reference_ext & 0xFFFF) as u16;
        let ref_hi = (reference_ext >> 16) as u16;
        let diff = seq16.wrapping_sub(ref_lo);
        if diff < 0x8000 {
            let hi = if seq16 < ref_lo {
                ref_hi.wrapping_add(1)
            } else {
                ref_hi
            };
            ((hi as u32) << 16) | (seq16 as u32)
        } else {
            let hi = if seq16 > ref_lo {
                ref_hi.wrapping_sub(1)
            } else {
                ref_hi
            };
            ((hi as u32) << 16) | (seq16 as u32)
        }
    }

    pub fn highest_extended(&self) -> Option<u32> {
        self.initialized
            .then_some(((self.roc as u32) << 16) | (self.max_seq as u32))
    }
}

// ---------------------------------------------------------------------------
// 2. RTCP Framing & NACK Encoding (RFC 3550 + RFC 4585 + VSF TR-06-1/TR-06-2)
// ---------------------------------------------------------------------------

/// RFC 3550 §6.4.1 Reception Report Block (24 bytes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReceptionReportBlock {
    pub ssrc: u32,
    pub fraction_lost: u8,
    pub cumulative_lost: i32,
    pub extended_highest_seq: u32,
    pub jitter: u32,
    pub lsr: u32,
    pub dlsr: u32,
}

impl ReceptionReportBlock {
    const LEN: usize = 24;

    fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.ssrc.to_be_bytes());
        let cum = (self.cumulative_lost.clamp(-8_388_608, 8_388_607) as u32) & 0x00FF_FFFF;
        let lost_word = ((self.fraction_lost as u32) << 24) | cum;
        out.extend_from_slice(&lost_word.to_be_bytes());
        out.extend_from_slice(&self.extended_highest_seq.to_be_bytes());
        out.extend_from_slice(&self.jitter.to_be_bytes());
        out.extend_from_slice(&self.lsr.to_be_bytes());
        out.extend_from_slice(&self.dlsr.to_be_bytes());
    }

    fn decode(bytes: &[u8]) -> R<Self> {
        if bytes.len() < Self::LEN {
            return Err("RTCP reception report block truncated".into());
        }
        let ssrc = be_u32(&bytes[0..4]);
        let lost_word = be_u32(&bytes[4..8]);
        let fraction_lost = (lost_word >> 24) as u8;
        let raw_cum = lost_word & 0x00FF_FFFF;
        let cumulative_lost = if (raw_cum & 0x0080_0000) != 0 {
            (raw_cum | 0xFF00_0000) as i32
        } else {
            raw_cum as i32
        };
        Ok(Self {
            ssrc,
            fraction_lost,
            cumulative_lost,
            extended_highest_seq: be_u32(&bytes[8..12]),
            jitter: be_u32(&bytes[12..16]),
            lsr: be_u32(&bytes[16..20]),
            dlsr: be_u32(&bytes[20..24]),
        })
    }
}

/// RFC 4585 Generic Bitmask NACK FCI entry (4 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitmaskNackEntry {
    pub pid: u16,
    pub blp: u16,
}

impl BitmaskNackEntry {
    pub fn expand(self) -> Vec<u16> {
        let mut seqs = vec![self.pid];
        for bit in 0..16u16 {
            if (self.blp & (1u16 << bit)) != 0 {
                seqs.push(self.pid.wrapping_add(bit + 1));
            }
        }
        seqs
    }
}

/// VSF TR-06-1 §5.2.3 Range NACK entry (4 bytes): `start` sequence + `additional` count.
/// `additional == 0` denotes 1 missing packet (`start`); `additional == k` denotes `k + 1` packets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RangeNackEntry {
    pub start: u16,
    pub additional: u16,
}

impl RangeNackEntry {
    pub fn expand(self) -> Vec<u16> {
        let count = (self.additional as usize) + 1;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            out.push(self.start.wrapping_add(i as u16));
        }
        out
    }
}

/// Compress a sorted/unsorted list of missing 16-bit sequence numbers into RFC 4585 bitmask entries.
pub fn encode_bitmask_nacks(seqs: &[u16]) -> Vec<BitmaskNackEntry> {
    if seqs.is_empty() {
        return Vec::new();
    }
    let mut entries = Vec::new();
    let mut i = 0usize;
    while i < seqs.len() {
        let pid = seqs[i];
        let mut blp = 0u16;
        i += 1;
        while i < seqs.len() {
            let diff = seqs[i].wrapping_sub(pid);
            if (1..=16).contains(&diff) {
                blp |= 1u16 << (diff - 1);
                i += 1;
            } else if diff == 0 {
                i += 1;
            } else {
                break;
            }
        }
        entries.push(BitmaskNackEntry { pid, blp });
    }
    entries
}

/// Compress a list of missing 16-bit sequence numbers into VSF TR-06-1 range entries.
pub fn encode_range_nacks(seqs: &[u16]) -> Vec<RangeNackEntry> {
    if seqs.is_empty() {
        return Vec::new();
    }
    let mut entries = Vec::new();
    let mut start = seqs[0];
    let mut additional = 0u16;
    for &seq in &seqs[1..] {
        let expected_next = start.wrapping_add(additional).wrapping_add(1);
        if seq == expected_next && additional < u16::MAX {
            additional += 1;
        } else if seq == start.wrapping_add(additional) {
            continue;
        } else {
            entries.push(RangeNackEntry { start, additional });
            start = seq;
            additional = 0;
        }
    }
    entries.push(RangeNackEntry { start, additional });
    entries
}

/// RTCP packets carried inside compound RTCP datagrams.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RtcpPacket {
    SenderReport {
        ssrc: u32,
        ntp_sec: u32,
        ntp_frac: u32,
        rtp_timestamp: u32,
        packet_count: u32,
        octet_count: u32,
        reports: Vec<ReceptionReportBlock>,
    },
    ReceiverReport {
        ssrc: u32,
        reports: Vec<ReceptionReportBlock>,
    },
    Sdes {
        chunks: Vec<(u32, String)>,
    },
    Bye {
        ssrcs: Vec<u32>,
        reason: Option<String>,
    },
    NackBitmask {
        sender_ssrc: u32,
        media_ssrc: u32,
        entries: Vec<BitmaskNackEntry>,
    },
    NackRange {
        sender_ssrc: u32,
        media_ssrc: u32,
        ranges: Vec<RangeNackEntry>,
    },
    EchoRequest {
        sender_ssrc: u32,
        ntp_sec: u32,
        ntp_frac: u32,
    },
    EchoResponse {
        sender_ssrc: u32,
        ntp_sec: u32,
        ntp_frac: u32,
        delay_ticks: u32,
    },
}

impl RtcpPacket {
    fn encode_into(&self, out: &mut Vec<u8>) -> R<()> {
        let start_pos = out.len();
        match self {
            Self::SenderReport {
                ssrc,
                ntp_sec,
                ntp_frac,
                rtp_timestamp,
                packet_count,
                octet_count,
                reports,
            } => {
                if reports.len() > 31 {
                    return Err("RTCP SR allows at most 31 reception reports".into());
                }
                let body_len = 24 + reports.len() * ReceptionReportBlock::LEN;
                let words = (body_len / 4) as u16;
                out.push((2u8 << 6) | (reports.len() as u8));
                out.push(RTCP_PT_SR);
                out.extend_from_slice(&words.to_be_bytes());
                out.extend_from_slice(&ssrc.to_be_bytes());
                out.extend_from_slice(&ntp_sec.to_be_bytes());
                out.extend_from_slice(&ntp_frac.to_be_bytes());
                out.extend_from_slice(&rtp_timestamp.to_be_bytes());
                out.extend_from_slice(&packet_count.to_be_bytes());
                out.extend_from_slice(&octet_count.to_be_bytes());
                for r in reports {
                    r.encode(out);
                }
            }
            Self::ReceiverReport { ssrc, reports } => {
                if reports.len() > 31 {
                    return Err("RTCP RR allows at most 31 reception reports".into());
                }
                let body_len = 4 + reports.len() * ReceptionReportBlock::LEN;
                let words = (body_len / 4) as u16;
                out.push((2u8 << 6) | (reports.len() as u8));
                out.push(RTCP_PT_RR);
                out.extend_from_slice(&words.to_be_bytes());
                out.extend_from_slice(&ssrc.to_be_bytes());
                for r in reports {
                    r.encode(out);
                }
            }
            Self::Sdes { chunks } => {
                if chunks.len() > 31 {
                    return Err("RTCP SDES allows at most 31 chunks".into());
                }
                let mut body = Vec::new();
                for (ssrc, cname) in chunks {
                    let cb = cname.as_bytes();
                    if cb.len() > 255 {
                        return Err("RTCP SDES CNAME exceeds 255 bytes".into());
                    }
                    body.extend_from_slice(&ssrc.to_be_bytes());
                    body.push(1); // CNAME item type
                    body.push(cb.len() as u8);
                    body.extend_from_slice(cb);
                    body.push(0); // End-of-items terminator
                    while body.len() % 4 != 0 {
                        body.push(0);
                    }
                }
                let words = (body.len() / 4) as u16;
                out.push((2u8 << 6) | (chunks.len() as u8));
                out.push(RTCP_PT_SDES);
                out.extend_from_slice(&words.to_be_bytes());
                out.extend_from_slice(&body);
            }
            Self::Bye { ssrcs, reason } => {
                if ssrcs.len() > 31 {
                    return Err("RTCP BYE allows at most 31 SSRCs".into());
                }
                let mut body = Vec::new();
                for ssrc in ssrcs {
                    body.extend_from_slice(&ssrc.to_be_bytes());
                }
                if let Some(ref r) = reason {
                    let rb = r.as_bytes();
                    if rb.len() > 255 {
                        return Err("RTCP BYE reason exceeds 255 bytes".into());
                    }
                    body.push(rb.len() as u8);
                    body.extend_from_slice(rb);
                    while body.len() % 4 != 0 {
                        body.push(0);
                    }
                }
                let words = (body.len() / 4) as u16;
                out.push((2u8 << 6) | (ssrcs.len() as u8));
                out.push(RTCP_PT_BYE);
                out.extend_from_slice(&words.to_be_bytes());
                out.extend_from_slice(&body);
            }
            Self::NackBitmask {
                sender_ssrc,
                media_ssrc,
                entries,
            } => {
                let body_len = 8 + entries.len() * 4;
                let words = (body_len / 4) as u16;
                out.push((2u8 << 6) | 1); // FMT = 1 (Generic NACK)
                out.push(RTCP_PT_RTPFB);
                out.extend_from_slice(&words.to_be_bytes());
                out.extend_from_slice(&sender_ssrc.to_be_bytes());
                out.extend_from_slice(&media_ssrc.to_be_bytes());
                for e in entries {
                    out.extend_from_slice(&e.pid.to_be_bytes());
                    out.extend_from_slice(&e.blp.to_be_bytes());
                }
            }
            Self::NackRange {
                sender_ssrc,
                media_ssrc,
                ranges,
            } => {
                // VSF TR-06-1 §5.2.3: APP packet PT=204, subtype=0, SSRC=sender, name="RIST",
                // followed by media_ssrc (4 bytes) and (start: u16, count: u16) range entries.
                let body_len = 12 + ranges.len() * 4;
                let words = (body_len / 4) as u16;
                out.push((2u8 << 6) | RIST_APP_SUBTYPE_NACK_RANGE);
                out.push(RTCP_PT_APP);
                out.extend_from_slice(&words.to_be_bytes());
                out.extend_from_slice(&sender_ssrc.to_be_bytes());
                out.extend_from_slice(&RIST_APP_NAME);
                out.extend_from_slice(&media_ssrc.to_be_bytes());
                for r in ranges {
                    out.extend_from_slice(&r.start.to_be_bytes());
                    out.extend_from_slice(&r.additional.to_be_bytes());
                }
            }
            Self::EchoRequest {
                sender_ssrc,
                ntp_sec,
                ntp_frac,
            } => {
                let words: u16 = 4; // 16 bytes body (ssrc + name + ntp_sec + ntp_frac)
                out.push((2u8 << 6) | RIST_APP_SUBTYPE_ECHO_REQ);
                out.push(RTCP_PT_APP);
                out.extend_from_slice(&words.to_be_bytes());
                out.extend_from_slice(&sender_ssrc.to_be_bytes());
                out.extend_from_slice(&RIST_APP_NAME);
                out.extend_from_slice(&ntp_sec.to_be_bytes());
                out.extend_from_slice(&ntp_frac.to_be_bytes());
            }
            Self::EchoResponse {
                sender_ssrc,
                ntp_sec,
                ntp_frac,
                delay_ticks,
            } => {
                let words: u16 = 5; // 20 bytes body
                out.push((2u8 << 6) | RIST_APP_SUBTYPE_ECHO_RESP);
                out.push(RTCP_PT_APP);
                out.extend_from_slice(&words.to_be_bytes());
                out.extend_from_slice(&sender_ssrc.to_be_bytes());
                out.extend_from_slice(&RIST_APP_NAME);
                out.extend_from_slice(&ntp_sec.to_be_bytes());
                out.extend_from_slice(&ntp_frac.to_be_bytes());
                out.extend_from_slice(&delay_ticks.to_be_bytes());
            }
        }
        debug_assert!((out.len() - start_pos) % 4 == 0);
        Ok(())
    }
}

/// Encode a compound RTCP packet (concatenation of 32-bit-aligned RTCP packets).
pub fn encode_compound_rtcp(packets: &[RtcpPacket]) -> R<Vec<u8>> {
    let mut out = Vec::with_capacity(packets.len() * 32);
    for pkt in packets {
        pkt.encode_into(&mut out)?;
    }
    Ok(out)
}

/// Decode a compound RTCP datagram into individual RTCP packets.
pub fn decode_compound_rtcp(bytes: &[u8]) -> R<Vec<RtcpPacket>> {
    let mut out = Vec::new();
    let mut offset = 0usize;
    while offset < bytes.len() {
        if bytes.len() - offset < 4 {
            return Err("RTCP compound packet truncated in header".into());
        }
        let b0 = bytes[offset];
        let version = b0 >> 6;
        if version != 2 {
            return Err(format!("unsupported RTCP version {version} (expected 2)"));
        }
        let padding = (b0 & 0x20) != 0;
        let count_or_fmt = b0 & 0x1F;
        let pt = bytes[offset + 1];
        let length_words = be_u16(&bytes[offset + 2..offset + 4]) as usize;
        let total_len = (length_words + 1) * 4;
        if bytes.len() - offset < total_len {
            return Err("RTCP packet length exceeds datagram bounds".into());
        }
        let mut body = &bytes[offset + 4..offset + total_len];
        if padding {
            if body.is_empty() {
                return Err("RTCP padding flag set on empty body".into());
            }
            let pad = body[body.len() - 1] as usize;
            if pad == 0 || pad > body.len() {
                return Err("invalid RTCP padding length".into());
            }
            body = &body[..body.len() - pad];
        }
        offset += total_len;

        match pt {
            RTCP_PT_SR => {
                if body.len() < 24 {
                    return Err("RTCP SR body shorter than 24 bytes".into());
                }
                let ssrc = be_u32(&body[0..4]);
                let ntp_sec = be_u32(&body[4..8]);
                let ntp_frac = be_u32(&body[8..12]);
                let rtp_timestamp = be_u32(&body[12..16]);
                let packet_count = be_u32(&body[16..20]);
                let octet_count = be_u32(&body[20..24]);
                let mut reports = Vec::with_capacity(count_or_fmt as usize);
                let mut r_off = 24;
                for _ in 0..count_or_fmt {
                    if body.len() < r_off + ReceptionReportBlock::LEN {
                        return Err("RTCP SR truncated in reception reports".into());
                    }
                    reports.push(ReceptionReportBlock::decode(
                        &body[r_off..r_off + ReceptionReportBlock::LEN],
                    )?);
                    r_off += ReceptionReportBlock::LEN;
                }
                out.push(RtcpPacket::SenderReport {
                    ssrc,
                    ntp_sec,
                    ntp_frac,
                    rtp_timestamp,
                    packet_count,
                    octet_count,
                    reports,
                });
            }
            RTCP_PT_RR => {
                if body.len() < 4 {
                    return Err("RTCP RR body shorter than 4 bytes".into());
                }
                let ssrc = be_u32(&body[0..4]);
                let mut reports = Vec::with_capacity(count_or_fmt as usize);
                let mut r_off = 4;
                for _ in 0..count_or_fmt {
                    if body.len() < r_off + ReceptionReportBlock::LEN {
                        return Err("RTCP RR truncated in reception reports".into());
                    }
                    reports.push(ReceptionReportBlock::decode(
                        &body[r_off..r_off + ReceptionReportBlock::LEN],
                    )?);
                    r_off += ReceptionReportBlock::LEN;
                }
                out.push(RtcpPacket::ReceiverReport { ssrc, reports });
            }
            RTCP_PT_SDES => {
                let mut chunks = Vec::with_capacity(count_or_fmt as usize);
                let mut pos = 0usize;
                for _ in 0..count_or_fmt {
                    if body.len() < pos + 4 {
                        return Err("RTCP SDES chunk truncated".into());
                    }
                    let ssrc = be_u32(&body[pos..pos + 4]);
                    pos += 4;
                    let mut cname = String::new();
                    while pos < body.len() {
                        let item_type = body[pos];
                        pos += 1;
                        if item_type == 0 {
                            while pos % 4 != 0 && pos < body.len() {
                                pos += 1;
                            }
                            break;
                        }
                        if pos >= body.len() {
                            return Err("RTCP SDES item length missing".into());
                        }
                        let item_len = body[pos] as usize;
                        pos += 1;
                        if pos + item_len > body.len() {
                            return Err("RTCP SDES item truncated".into());
                        }
                        if item_type == 1 {
                            cname = String::from_utf8_lossy(&body[pos..pos + item_len]).to_string();
                        }
                        pos += item_len;
                    }
                    chunks.push((ssrc, cname));
                }
                out.push(RtcpPacket::Sdes { chunks });
            }
            RTCP_PT_BYE => {
                let sc = count_or_fmt as usize;
                if body.len() < sc * 4 {
                    return Err("RTCP BYE truncated in SSRC list".into());
                }
                let mut ssrcs = Vec::with_capacity(sc);
                for i in 0..sc {
                    ssrcs.push(be_u32(&body[i * 4..i * 4 + 4]));
                }
                let pos = sc * 4;
                let reason = if pos < body.len() {
                    let rlen = body[pos] as usize;
                    if pos + 1 + rlen > body.len() {
                        return Err("RTCP BYE reason truncated".into());
                    }
                    Some(String::from_utf8_lossy(&body[pos + 1..pos + 1 + rlen]).to_string())
                } else {
                    None
                };
                out.push(RtcpPacket::Bye { ssrcs, reason });
            }
            RTCP_PT_RTPFB if count_or_fmt == 1 => {
                if body.len() < 8 || (body.len() - 8) % 4 != 0 {
                    return Err("RTCP Bitmask NACK has invalid length".into());
                }
                let sender_ssrc = be_u32(&body[0..4]);
                let media_ssrc = be_u32(&body[4..8]);
                let mut entries = Vec::with_capacity((body.len() - 8) / 4);
                let mut pos = 8;
                while pos + 4 <= body.len() {
                    entries.push(BitmaskNackEntry {
                        pid: be_u16(&body[pos..pos + 2]),
                        blp: be_u16(&body[pos + 2..pos + 4]),
                    });
                    pos += 4;
                }
                out.push(RtcpPacket::NackBitmask {
                    sender_ssrc,
                    media_ssrc,
                    entries,
                });
            }
            RTCP_PT_APP => {
                if body.len() < 8 {
                    return Err("RTCP APP body shorter than 8 bytes".into());
                }
                let sender_ssrc = be_u32(&body[0..4]);
                let name = &body[4..8];
                if name == &RIST_APP_NAME {
                    match count_or_fmt {
                        RIST_APP_SUBTYPE_NACK_RANGE => {
                            if body.len() < 12 || (body.len() - 12) % 4 != 0 {
                                return Err("RIST Range NACK has invalid length".into());
                            }
                            let media_ssrc = be_u32(&body[8..12]);
                            let mut ranges = Vec::with_capacity((body.len() - 12) / 4);
                            let mut pos = 12;
                            while pos + 4 <= body.len() {
                                ranges.push(RangeNackEntry {
                                    start: be_u16(&body[pos..pos + 2]),
                                    additional: be_u16(&body[pos + 2..pos + 4]),
                                });
                                pos += 4;
                            }
                            out.push(RtcpPacket::NackRange {
                                sender_ssrc,
                                media_ssrc,
                                ranges,
                            });
                        }
                        RIST_APP_SUBTYPE_ECHO_REQ => {
                            if body.len() < 16 {
                                return Err("RIST Echo Request truncated".into());
                            }
                            out.push(RtcpPacket::EchoRequest {
                                sender_ssrc,
                                ntp_sec: be_u32(&body[8..12]),
                                ntp_frac: be_u32(&body[12..16]),
                            });
                        }
                        RIST_APP_SUBTYPE_ECHO_RESP => {
                            if body.len() < 20 {
                                return Err("RIST Echo Response truncated".into());
                            }
                            out.push(RtcpPacket::EchoResponse {
                                sender_ssrc,
                                ntp_sec: be_u32(&body[8..12]),
                                ntp_frac: be_u32(&body[12..16]),
                                delay_ticks: be_u32(&body[16..20]),
                            });
                        }
                        _ => {}
                    }
                }
            }
            _ => {
                // Unknown/optional RTCP packet type skipped cleanly.
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 3. GRE Tunneling & Main Profile Encryption (VSF TR-06-2 §5.1–§5.2)
// ---------------------------------------------------------------------------

/// RFC 2784 / RFC 2890 / VSF TR-06-2 GRE header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GreHeader {
    pub checksum: Option<u16>,
    pub key: Option<u32>,
    pub sequence: Option<u32>,
    pub protocol_type: u16,
}

impl GreHeader {
    pub fn encode(&self) -> Vec<u8> {
        let mut flags = 0u16;
        if self.checksum.is_some() {
            flags |= 0x8000;
        }
        if self.key.is_some() {
            flags |= 0x2000;
        }
        if self.sequence.is_some() {
            flags |= 0x1000;
        }
        let mut out = Vec::with_capacity(16);
        out.extend_from_slice(&flags.to_be_bytes());
        out.extend_from_slice(&self.protocol_type.to_be_bytes());
        if let Some(csum) = self.checksum {
            out.extend_from_slice(&csum.to_be_bytes());
            out.extend_from_slice(&0u16.to_be_bytes());
        }
        if let Some(key) = self.key {
            out.extend_from_slice(&key.to_be_bytes());
        }
        if let Some(seq) = self.sequence {
            out.extend_from_slice(&seq.to_be_bytes());
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> R<(Self, usize)> {
        if bytes.len() < 4 {
            return Err("GRE header shorter than 4 bytes".into());
        }
        let flags = be_u16(&bytes[0..2]);
        let version = flags & 0x0007;
        if version != 0 {
            return Err(format!("unsupported GRE version {version} (expected 0)"));
        }
        let protocol_type = be_u16(&bytes[2..4]);
        let mut offset = 4;
        let checksum = if (flags & 0x8000) != 0 {
            if bytes.len() < offset + 4 {
                return Err("GRE checksum field truncated".into());
            }
            let c = be_u16(&bytes[offset..offset + 2]);
            offset += 4;
            Some(c)
        } else {
            None
        };
        let key = if (flags & 0x2000) != 0 {
            if bytes.len() < offset + 4 {
                return Err("GRE key field truncated".into());
            }
            let k = be_u32(&bytes[offset..offset + 4]);
            offset += 4;
            Some(k)
        } else {
            None
        };
        let sequence = if (flags & 0x1000) != 0 {
            if bytes.len() < offset + 4 {
                return Err("GRE sequence field truncated".into());
            }
            let s = be_u32(&bytes[offset..offset + 4]);
            offset += 4;
            Some(s)
        } else {
            None
        };
        Ok((
            Self {
                checksum,
                key,
                sequence,
                protocol_type,
            },
            offset,
        ))
    }
}

/// Pure-Rust Main Profile PSK AES-128-CTR / AES-256-CTR cipher with PBKDF2-HMAC-SHA256
/// key derivation, key parity rotation, and optional HMAC-SHA256 packet authentication.
pub struct RistTunnelCipher {
    mode: RistEncryption,
    passphrase: String,
    iterations: u32,
    authenticate: bool,
    current_key_id: u32,
    current_parity: u8,
    current_aes: Option<Aes>,
    current_mac_key: [u8; 32],
    cached_peer_keys: BTreeMap<u32, (Aes, [u8; 32])>,
}

impl RistTunnelCipher {
    pub fn new(
        mode: RistEncryption,
        passphrase: &str,
        iterations: u32,
        authenticate: bool,
    ) -> R<Self> {
        if mode == RistEncryption::None {
            return Ok(Self {
                mode,
                passphrase: String::new(),
                iterations,
                authenticate: false,
                current_key_id: 0,
                current_parity: 0,
                current_aes: None,
                current_mac_key: [0u8; 32],
                cached_peer_keys: BTreeMap::new(),
            });
        }
        if passphrase.is_empty() {
            return Err("RIST tunnel cipher requires a non-empty passphrase".into());
        }
        let salt_24 = random_u32()? & 0x00FF_FFFF;
        let mut cipher = Self {
            mode,
            passphrase: passphrase.to_string(),
            iterations: iterations.max(1),
            authenticate,
            current_key_id: 0,
            current_parity: 0,
            current_aes: None,
            current_mac_key: [0u8; 32],
            cached_peer_keys: BTreeMap::new(),
        };
        cipher.set_send_key(salt_24, 0)?;
        Ok(cipher)
    }

    pub fn is_encrypted(&self) -> bool {
        self.mode != RistEncryption::None
    }

    pub fn current_gre_key(&self) -> u32 {
        self.current_key_id
    }

    /// Encode the 32-bit VSF TR-06-2 GRE Key word:
    /// bits 31..29 = key size code (1=AES128, 2=AES256),
    /// bit 28 = auth tag flag,
    /// bit 27 = key rotation parity (0=even, 1=odd),
    /// bits 23..0 = 24-bit per-key salt / nonce seed.
    fn build_gre_key_word(&self, salt_24: u32, parity: u8) -> u32 {
        ((self.mode.gre_key_size_bits() & 0x7) << 29)
            | ((self.authenticate as u32) << 28)
            | (((parity as u32) & 1) << 27)
            | (salt_24 & 0x00FF_FFFF)
    }

    fn derive_material(&self, gre_key: u32) -> R<(Aes, [u8; 32])> {
        let mut salt = Vec::with_capacity(12);
        salt.extend_from_slice(b"RIST-PSK");
        salt.extend_from_slice(&gre_key.to_be_bytes());
        let enc_len = self.mode.key_len();
        let total = enc_len + 32;
        let derived = pbkdf2_hmac_sha256(
            self.passphrase.as_bytes(),
            &salt,
            self.iterations,
            total,
        )?;
        let aes = Aes::new(&derived[..enc_len])?;
        let mut mac_key = [0u8; 32];
        mac_key.copy_from_slice(&derived[enc_len..enc_len + 32]);
        Ok((aes, mac_key))
    }

    fn set_send_key(&mut self, salt_24: u32, parity: u8) -> R<()> {
        let gre_key = self.build_gre_key_word(salt_24, parity);
        let (aes, mac_key) = self.derive_material(gre_key)?;
        self.current_key_id = gre_key;
        self.current_parity = parity & 1;
        self.current_aes = Some(aes);
        self.current_mac_key = mac_key;
        Ok(())
    }

    /// Rotate the sending key to a fresh salt with toggled parity bit.
    pub fn rotate_key(&mut self) -> R<()> {
        if !self.is_encrypted() {
            return Ok(());
        }
        let next_salt = random_u32()? & 0x00FF_FFFF;
        let next_parity = self.current_parity ^ 1;
        self.set_send_key(next_salt, next_parity)
    }

    fn aes_ctr_xor(aes: &Aes, gre_key: u32, gre_seq: u32, input: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; input.len()];
        let mut block_counter: u64 = 0;
        let mut offset = 0usize;
        while offset < input.len() {
            let mut iv = [0u8; 16];
            iv[0..4].copy_from_slice(&gre_key.to_be_bytes());
            iv[4..8].copy_from_slice(&gre_seq.to_be_bytes());
            iv[8..16].copy_from_slice(&block_counter.to_be_bytes());
            aes.encrypt_block(&mut iv);
            let n = (input.len() - offset).min(16);
            for i in 0..n {
                out[offset + i] = input[offset + i] ^ iv[i];
            }
            offset += n;
            block_counter = block_counter.wrapping_add(1);
        }
        out
    }

    fn compute_mac(mac_key: &[u8; 32], gre_header: &[u8], ciphertext: &[u8]) -> [u8; AUTH_TAG_LEN] {
        let mut msg = Vec::with_capacity(gre_header.len() + ciphertext.len());
        msg.extend_from_slice(gre_header);
        msg.extend_from_slice(ciphertext);
        let full = hmac_sha256(mac_key, &msg);
        let mut tag = [0u8; AUTH_TAG_LEN];
        tag.copy_from_slice(&full[..AUTH_TAG_LEN]);
        tag
    }

    /// Encrypt a Main Profile tunnel payload under `(current_gre_key, gre_seq)`.
    pub fn encrypt(&self, gre_header: &[u8], gre_seq: u32, plaintext: &[u8]) -> R<Vec<u8>> {
        let Some(ref aes) = self.current_aes else {
            return Ok(plaintext.to_vec());
        };
        let mut ciphertext = Self::aes_ctr_xor(aes, self.current_key_id, gre_seq, plaintext);
        if self.authenticate {
            let tag = Self::compute_mac(&self.current_mac_key, gre_header, &ciphertext);
            ciphertext.extend_from_slice(&tag);
        }
        Ok(ciphertext)
    }

    /// Decrypt and (when enabled) authenticate a received Main Profile tunnel payload.
    pub fn decrypt(
        &mut self,
        gre_header: &[u8],
        gre_key: u32,
        gre_seq: u32,
        payload: &[u8],
    ) -> R<Vec<u8>> {
        if !self.is_encrypted() {
            return Err("received encrypted RIST tunnel packet on unencrypted receiver".into());
        }
        let wire_key_size = (gre_key >> 29) & 0x7;
        if wire_key_size != self.mode.gre_key_size_bits() {
            return Err(format!(
                "RIST encryption cipher mismatch (local {}, peer code {})",
                self.mode.id(),
                wire_key_size
            ));
        }
        let wire_auth = ((gre_key >> 28) & 1) != 0;
        if self.authenticate && !wire_auth {
            return Err("RIST tunnel packet missing required authentication tag".into());
        }
        if !self.cached_peer_keys.contains_key(&gre_key) {
            // Keep cache bounded to recent rotated keys.
            if self.cached_peer_keys.len() >= 8 {
                if let Some(&oldest) = self.cached_peer_keys.keys().next() {
                    self.cached_peer_keys.remove(&oldest);
                }
            }
            let mat = self.derive_material(gre_key)?;
            self.cached_peer_keys.insert(gre_key, mat);
        }
        let (aes, mac_key) = self
            .cached_peer_keys
            .get(&gre_key)
            .ok_or("RIST tunnel key cache missing")?;

        let ciphertext = if wire_auth {
            if payload.len() < AUTH_TAG_LEN {
                return Err("RIST authenticated tunnel packet too short".into());
            }
            let (ct, tag) = payload.split_at(payload.len() - AUTH_TAG_LEN);
            let expected = Self::compute_mac(mac_key, gre_header, ct);
            if !constant_time_eq(tag, &expected) {
                return Err(
                    "RIST tunnel authentication failed (wrong passphrase or corrupted datagram)"
                        .into(),
                );
            }
            ct
        } else {
            payload
        };

        Ok(Self::aes_ctr_xor(aes, gre_key, gre_seq, ciphertext))
    }
}

/// Decoded contents of a Main Profile GRE tunnel datagram.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TunnelPayload {
    Rtp {
        virt_src_port: u16,
        virt_dst_port: u16,
        data: Vec<u8>,
    },
    Rtcp {
        virt_src_port: u16,
        virt_dst_port: u16,
        data: Vec<u8>,
    },
    Keepalive {
        payload: Vec<u8>,
    },
}

/// Compute RFC 1071 16-bit Internet checksum for IPv4 headers inside IPv4-in-GRE.
fn ipv4_header_checksum(header: &[u8]) -> u16 {
    let mut sum = 0u32;
    for chunk in header.chunks_exact(2) {
        sum += u32::from(u16::from_be_bytes([chunk[0], chunk[1]]));
    }
    while (sum >> 16) != 0 {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    !(sum as u16)
}

/// VSF TR-06-2 Main Profile GRE tunnel codec (Reduced-Overhead `0x88B5` and IPv4/UDP `0x0800`).
pub struct GreTunnel {
    mode: TunnelMode,
    virt_src_port: u16,
    virt_dst_port: u16,
    cipher: RistTunnelCipher,
    next_gre_seq: u32,
    key_rotation_packets: u64,
    packets_since_rotation: u64,
    rotations: u64,
}

impl GreTunnel {
    pub fn new(config: &RistConfig) -> R<Self> {
        let cipher = RistTunnelCipher::new(
            config.encryption,
            &config.passphrase,
            config.pbkdf2_iterations,
            config.authenticate_packets,
        )?;
        Ok(Self {
            mode: config.tunnel_mode,
            virt_src_port: config.virt_src_port,
            virt_dst_port: config.virt_dst_port,
            cipher,
            next_gre_seq: 1,
            key_rotation_packets: config.key_rotation_packets,
            packets_since_rotation: 0,
            rotations: 0,
        })
    }

    pub fn rotations(&self) -> u64 {
        self.rotations
    }

    /// Wrap an RTP packet, RTCP packet, or tunnel keepalive in a GRE Main Profile datagram.
    pub fn wrap(&mut self, virt_src_port: u16, virt_dst_port: u16, inner: &[u8]) -> R<Vec<u8>> {
        if self.cipher.is_encrypted() && self.key_rotation_packets > 0 {
            self.packets_since_rotation += 1;
            if self.packets_since_rotation >= self.key_rotation_packets {
                self.cipher.rotate_key()?;
                self.packets_since_rotation = 0;
                self.rotations += 1;
            }
        }
        let gre_seq = self.next_gre_seq;
        self.next_gre_seq = self.next_gre_seq.wrapping_add(1);

        let (proto_type, plain_body) = match self.mode {
            TunnelMode::ReducedOverhead => {
                let mut body = Vec::with_capacity(4 + inner.len());
                body.extend_from_slice(&virt_src_port.to_be_bytes());
                body.extend_from_slice(&virt_dst_port.to_be_bytes());
                body.extend_from_slice(inner);
                (GRE_PROTO_RIST_REDUCED, body)
            }
            TunnelMode::Ipv4Udp => {
                let udp_len = (8 + inner.len())
                    .try_into()
                    .map_err(|_| "IPv4-in-GRE UDP payload exceeds 65527 bytes")?;
                let ip_len: u16 = (20u16)
                    .checked_add(udp_len)
                    .ok_or("IPv4-in-GRE packet exceeds 65535 bytes")?;
                let mut body = Vec::with_capacity(ip_len as usize);
                // Minimal RFC 791 IPv4 header with loopback/tunnel addresses (no host IP leaked).
                let mut ip = [0u8; 20];
                ip[0] = 0x45; // IPv4, IHL=5
                ip[2..4].copy_from_slice(&ip_len.to_be_bytes());
                ip[6] = 0x40; // DF
                ip[8] = 64; // TTL
                ip[9] = 17; // UDP
                ip[12..16].copy_from_slice(&Ipv4Addr::new(127, 0, 0, 1).octets());
                ip[16..20].copy_from_slice(&Ipv4Addr::new(127, 0, 0, 1).octets());
                let csum = ipv4_header_checksum(&ip);
                ip[10..12].copy_from_slice(&csum.to_be_bytes());
                body.extend_from_slice(&ip);
                // UDP header (8 bytes).
                body.extend_from_slice(&virt_src_port.to_be_bytes());
                body.extend_from_slice(&virt_dst_port.to_be_bytes());
                body.extend_from_slice(&udp_len.to_be_bytes());
                body.extend_from_slice(&0u16.to_be_bytes()); // UDP checksum optional in IPv4
                body.extend_from_slice(inner);
                (GRE_PROTO_IPV4, body)
            }
        };

        let header = GreHeader {
            checksum: None,
            key: self
                .cipher
                .is_encrypted()
                .then_some(self.cipher.current_gre_key()),
            sequence: Some(gre_seq),
            protocol_type: proto_type,
        };
        let hdr_bytes = header.encode();
        let payload_bytes = if self.cipher.is_encrypted() {
            self.cipher.encrypt(&hdr_bytes, gre_seq, &plain_body)?
        } else {
            plain_body
        };

        let mut out = Vec::with_capacity(hdr_bytes.len() + payload_bytes.len());
        out.extend_from_slice(&hdr_bytes);
        out.extend_from_slice(&payload_bytes);
        Ok(out)
    }

    pub fn wrap_rtp(&mut self, rtp_bytes: &[u8]) -> R<Vec<u8>> {
        self.wrap(self.virt_src_port, self.virt_dst_port, rtp_bytes)
    }

    pub fn wrap_rtcp(&mut self, rtcp_bytes: &[u8]) -> R<Vec<u8>> {
        self.wrap(
            self.virt_src_port.wrapping_add(1),
            self.virt_dst_port.wrapping_add(1),
            rtcp_bytes,
        )
    }

    pub fn wrap_keepalive(&mut self, payload: &[u8]) -> R<Vec<u8>> {
        // Virtual destination port 0 marks a Main Profile tunnel keepalive / control probe.
        self.wrap(0, 0, payload)
    }

    /// Unwrap a received Main Profile GRE datagram, decrypting & authenticating if configured.
    pub fn unwrap(&mut self, datagram: &[u8]) -> R<TunnelPayload> {
        let (header, hdr_len) = GreHeader::decode(datagram)?;
        let raw_payload = &datagram[hdr_len..];
        let plain = match (header.key, self.cipher.is_encrypted()) {
            (Some(gre_key), true) => {
                let seq = header.sequence.ok_or("encrypted GRE packet missing sequence number")?;
                self.cipher
                    .decrypt(&datagram[..hdr_len], gre_key, seq, raw_payload)?
            }
            (None, true) => {
                return Err("unencrypted GRE packet received on encrypted RIST receiver".into());
            }
            (Some(_), false) => {
                return Err("encrypted GRE packet received on unencrypted RIST receiver".into());
            }
            (None, false) => raw_payload.to_vec(),
        };

        let (v_src, v_dst, inner) = match header.protocol_type {
            GRE_PROTO_RIST_REDUCED => {
                if plain.len() < 4 {
                    return Err("Reduced-Overhead GRE payload shorter than 4-byte port header".into());
                }
                (be_u16(&plain[0..2]), be_u16(&plain[2..4]), plain[4..].to_vec())
            }
            GRE_PROTO_IPV4 => {
                if plain.len() < 28 {
                    return Err("IPv4-in-GRE payload shorter than IPv4+UDP headers".into());
                }
                let ihl = ((plain[0] & 0x0F) as usize) * 4;
                if ihl < 20 || plain.len() < ihl + 8 {
                    return Err("IPv4-in-GRE invalid IHL or truncated UDP header".into());
                }
                if plain[9] != 17 {
                    return Err(format!("IPv4-in-GRE unsupported IP protocol {}", plain[9]));
                }
                let udp_off = ihl;
                let v_src = be_u16(&plain[udp_off..udp_off + 2]);
                let v_dst = be_u16(&plain[udp_off + 2..udp_off + 4]);
                let udp_len = be_u16(&plain[udp_off + 4..udp_off + 6]) as usize;
                if udp_len < 8 || udp_off + udp_len > plain.len() {
                    return Err("IPv4-in-GRE invalid UDP length".into());
                }
                (v_src, v_dst, plain[udp_off + 8..udp_off + udp_len].to_vec())
            }
            other => {
                return Err(format!("unsupported GRE protocol type 0x{other:04X}"));
            }
        };

        if v_dst == 0 {
            return Ok(TunnelPayload::Keepalive { payload: inner });
        }
        // Distinguish RTCP vs RTP by virtual port parity (even = RTP, odd = RTCP)
        // with fallback inspection of RTCP packet types (200..=205) when ports match custom overrides.
        let is_rtcp = (v_dst == self.virt_dst_port.wrapping_add(1))
            || (v_dst == self.virt_src_port.wrapping_add(1))
            || (v_dst & 1 == 1 && inner.len() >= 8 && (200..=205).contains(&inner[1]));
        if is_rtcp {
            Ok(TunnelPayload::Rtcp {
                virt_src_port: v_src,
                virt_dst_port: v_dst,
                data: inner,
            })
        } else {
            Ok(TunnelPayload::Rtp {
                virt_src_port: v_src,
                virt_dst_port: v_dst,
                data: inner,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Sender Retransmission Buffer & Receiver Jitter Buffer
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct StoredRtpPacket {
    packet: RtpPacket,
    sent_at_us: u64,
    retransmit_count: u32,
}

/// Sender-side retransmission history supporting NACK-driven recovery.
pub struct RetransmitBuffer {
    packets: BTreeMap<u32, StoredRtpPacket>,
    latest_ext_seq: Option<u32>,
    max_packets: usize,
}

impl RetransmitBuffer {
    pub fn new(max_packets: usize) -> Self {
        Self {
            packets: BTreeMap::new(),
            latest_ext_seq: None,
            max_packets,
        }
    }

    pub fn insert(&mut self, ext_seq: u32, packet: RtpPacket, sent_at_us: u64) {
        self.latest_ext_seq = Some(ext_seq);
        self.packets.insert(
            ext_seq,
            StoredRtpPacket {
                packet,
                sent_at_us,
                retransmit_count: 0,
            },
        );
        if self.max_packets > 0 {
            while self.packets.len() > self.max_packets {
                if let Some(&oldest) = self.packets.keys().next() {
                    self.packets.remove(&oldest);
                } else {
                    break;
                }
            }
        }
    }

    pub fn prune_older_than(&mut self, now_us: u64, retention_us: u64) {
        if retention_us == 0 {
            return;
        }
        let cutoff = now_us.saturating_sub(retention_us);
        let expired: Vec<u32> = self
            .packets
            .iter()
            .take_while(|(_, entry)| entry.sent_at_us < cutoff)
            .map(|(&k, _)| k)
            .collect();
        for key in expired {
            self.packets.remove(&key);
        }
    }

    /// Look up a 16-bit sequence requested by a NACK, honoring `max_retransmits`
    /// (`0` = unlimited) and returning a TR-06-1 retransmission-marked `RtpPacket`.
    pub fn fetch_retransmit(&mut self, seq16: u16, max_retransmits: u32) -> Option<RtpPacket> {
        let ref_ext = self.latest_ext_seq?;
        let ext = ExtendedSequence::resolve_relative(ref_ext, seq16);
        let entry = self.packets.get_mut(&ext)?;
        if max_retransmits > 0 && entry.retransmit_count >= max_retransmits {
            return None;
        }
        entry.retransmit_count += 1;
        Some(entry.packet.as_retransmission())
    }

    pub fn len(&self) -> usize {
        self.packets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.packets.is_empty()
    }
}

#[derive(Clone, Debug)]
struct MissingSlot {
    first_detected_us: u64,
    last_nack_us: Option<u64>,
    nack_count: u32,
}

#[derive(Clone, Debug)]
struct BufferedRtp {
    packet: RtpPacket,
    arrived_at_us: u64,
}

/// Outcome of inserting an RTP packet into the receiver jitter buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JitterInsertOutcome {
    Accepted,
    Recovered,
    Duplicate,
    OutOfOrder,
    TooOld,
}

/// Receiver-side jitter buffer, sequence reorderer, loss detector, and NACK scheduler.
pub struct JitterBuffer {
    seq_tracker: ExtendedSequence,
    next_release: Option<u32>,
    highest_seen: Option<u32>,
    slots: BTreeMap<u32, BufferedRtp>,
    missing: BTreeMap<u32, MissingSlot>,
    max_window_packets: usize,
    // RFC 3550 §A.8 interarrival jitter estimation in 90 kHz ticks.
    last_transit: Option<i64>,
    jitter_90khz: f64,
    // Counters
    pub duplicate_packets: u64,
    pub out_of_order_packets: u64,
    pub recovered_packets: u64,
    pub late_dropped_packets: u64,
    pub total_received: u64,
    base_ext_seq: Option<u32>,
}

impl JitterBuffer {
    pub fn new(max_window_packets: usize) -> Self {
        Self {
            seq_tracker: ExtendedSequence::new(),
            next_release: None,
            highest_seen: None,
            slots: BTreeMap::new(),
            missing: BTreeMap::new(),
            max_window_packets,
            last_transit: None,
            jitter_90khz: 0.0,
            duplicate_packets: 0,
            out_of_order_packets: 0,
            recovered_packets: 0,
            late_dropped_packets: 0,
            total_received: 0,
            base_ext_seq: None,
        }
    }

    /// Insert a received RTP packet into the jitter buffer.
    pub fn push(&mut self, packet: RtpPacket, arrived_at_us: u64) -> JitterInsertOutcome {
        // Update RFC 3550 §A.8 interarrival jitter for original (non-retransmitted) packets.
        if !packet.is_retransmission() {
            let arrival_90khz = rtp_timestamp_90khz(arrived_at_us) as i64;
            let transit = arrival_90khz - (packet.timestamp as i64);
            if let Some(prev) = self.last_transit {
                let d = (transit - prev).abs() as f64;
                self.jitter_90khz += (d - self.jitter_90khz) / 16.0;
            }
            self.last_transit = Some(transit);
        }

        let ext_seq = self.seq_tracker.unwrap(packet.sequence);
        self.total_received += 1;

        if self.next_release.is_none() {
            self.next_release = Some(ext_seq);
            self.base_ext_seq = Some(ext_seq);
        }
        let next_rel = self.next_release.unwrap();
        if ext_seq < next_rel {
            self.duplicate_packets += 1;
            return JitterInsertOutcome::TooOld;
        }
        if self.slots.contains_key(&ext_seq) {
            self.duplicate_packets += 1;
            return JitterInsertOutcome::Duplicate;
        }

        let missing_slot = self.missing.remove(&ext_seq);
        let was_missing = missing_slot.is_some();
        let playout_anchor_us = missing_slot
            .map(|slot| slot.first_detected_us)
            .unwrap_or(arrived_at_us);
        let mut outcome = JitterInsertOutcome::Accepted;

        if let Some(highest) = self.highest_seen {
            if ext_seq > highest.wrapping_add(1) {
                // Gap detected: record every missing sequence in (highest+1 .. ext_seq).
                let gap = ext_seq.saturating_sub(highest + 1);
                let capped_gap = if self.max_window_packets > 0 {
                    gap.min(self.max_window_packets as u32)
                } else {
                    gap
                };
                let start_missing = ext_seq.saturating_sub(capped_gap);
                for missing_seq in start_missing..ext_seq {
                    if !self.slots.contains_key(&missing_seq) && missing_seq >= next_rel {
                        self.missing.entry(missing_seq).or_insert(MissingSlot {
                            first_detected_us: arrived_at_us,
                            last_nack_us: None,
                            nack_count: 0,
                        });
                    }
                }
                self.highest_seen = Some(ext_seq);
            } else if ext_seq == highest.wrapping_add(1) {
                self.highest_seen = Some(ext_seq);
            } else {
                // Arrived behind highest_seen: either a retransmission recovery or out-of-order.
                if was_missing || packet.is_retransmission() {
                    self.recovered_packets += 1;
                    outcome = JitterInsertOutcome::Recovered;
                } else {
                    self.out_of_order_packets += 1;
                    outcome = JitterInsertOutcome::OutOfOrder;
                }
            }
        } else {
            self.highest_seen = Some(ext_seq);
        }

        self.slots.insert(
            ext_seq,
            BufferedRtp {
                packet,
                arrived_at_us: playout_anchor_us,
            },
        );

        // Enforce reorder window limit if configured (> 0) by advancing next_release.
        if self.max_window_packets > 0 {
            if let Some(highest) = self.highest_seen {
                let min_allowed = highest.saturating_sub(self.max_window_packets as u32);
                if let Some(cur) = self.next_release {
                    if min_allowed > cur {
                        for seq in cur..min_allowed {
                            if self.missing.remove(&seq).is_some() {
                                self.late_dropped_packets += 1;
                            }
                            self.slots.remove(&seq);
                        }
                        self.next_release = Some(min_allowed);
                    }
                }
            }
        }

        outcome
    }

    /// Collect missing 16-bit sequence numbers due for NACK transmission at `now_us`.
    pub fn collect_due_nacks(
        &mut self,
        now_us: u64,
        nack_interval_us: u64,
        max_retransmits: u32,
    ) -> Vec<u16> {
        let mut due = Vec::new();
        for (&ext_seq, slot) in &mut self.missing {
            if max_retransmits > 0 && slot.nack_count >= max_retransmits {
                continue;
            }
            let ready = match slot.last_nack_us {
                None => true,
                Some(last) => now_us.saturating_sub(last) >= nack_interval_us,
            };
            if ready {
                slot.last_nack_us = Some(now_us);
                slot.nack_count += 1;
                due.push((ext_seq & 0xFFFF) as u16);
            }
        }
        due
    }

    /// Release all ready packets in strict sequence order.
    ///
    /// When `flush_all` is false, packets are held until `buffer_us` has elapsed
    /// since arrival (or immediately if `buffer_us == 0`), and missing head
    /// sequences older than `buffer_us` are late-dropped so live playout never
    /// permanently stalls.
    pub fn pop_ready(&mut self, now_us: u64, buffer_us: u64, flush_all: bool) -> Vec<RtpPacket> {
        let mut ready = Vec::new();
        while let Some(next_seq) = self.next_release {
            if let Some(entry) = self.slots.get(&next_seq) {
                if flush_all || buffer_us == 0 || now_us.saturating_sub(entry.arrived_at_us) >= buffer_us {
                    let removed = self.slots.remove(&next_seq).expect("checked slot");
                    ready.push(removed.packet);
                    self.next_release = Some(next_seq.wrapping_add(1));
                    continue;
                }
                break;
            }
            if let Some(miss) = self.missing.get(&next_seq) {
                let expired = flush_all
                    || (buffer_us > 0 && now_us.saturating_sub(miss.first_detected_us) >= buffer_us);
                if expired {
                    self.missing.remove(&next_seq);
                    self.late_dropped_packets += 1;
                    self.next_release = Some(next_seq.wrapping_add(1));
                    continue;
                }
                break;
            }
            // No packet at next_seq and no recorded missing gap yet (we're caught up).
            if let Some(&first_buffered) = self.slots.keys().next() {
                if flush_all && first_buffered > next_seq {
                    self.late_dropped_packets += (first_buffered - next_seq) as u64;
                    self.next_release = Some(first_buffered);
                    continue;
                }
            }
            break;
        }
        ready
    }

    /// Interarrival jitter in milliseconds (from 90 kHz RFC 3550 estimate).
    pub fn jitter_ms(&self) -> f64 {
        self.jitter_90khz / 90.0
    }

    pub fn jitter_90khz_u32(&self) -> u32 {
        self.jitter_90khz.round().max(0.0) as u32
    }

    pub fn missing_count(&self) -> usize {
        self.missing.len()
    }

    pub fn buffered_count(&self) -> usize {
        self.slots.len()
    }

    pub fn highest_extended_seq(&self) -> u32 {
        self.highest_seen.unwrap_or(0)
    }

    pub fn cumulative_lost(&self) -> i32 {
        let (Some(base), Some(highest)) = (self.base_ext_seq, self.highest_seen) else {
            return 0;
        };
        let expected = highest.saturating_sub(base).saturating_add(1) as i64;
        let unique_recv = self
            .total_received
            .saturating_sub(self.duplicate_packets) as i64;
        (expected - unique_recv).clamp(-8_388_608, 8_388_607) as i32
    }
}

// ---------------------------------------------------------------------------
// 5. Message Fragmentation / Reassembly (for live media frames & file transfer)
// ---------------------------------------------------------------------------

/// Fragment an arbitrary message into payload chunks carrying an 8-byte header
/// `(msg_id: u32, frag_idx: u16, frag_count: u16)`.
pub fn fragment_message(msg_id: u32, payload: &[u8], max_rtp_payload: usize) -> R<Vec<Vec<u8>>> {
    if max_rtp_payload <= FRAG_HEADER_LEN {
        return Err("RIST mtu too small for message framing".into());
    }
    let chunk_cap = max_rtp_payload - FRAG_HEADER_LEN;
    let total_chunks = if payload.is_empty() {
        1
    } else {
        payload.len().div_ceil(chunk_cap)
    };
    if total_chunks > u16::MAX as usize {
        return Err(format!(
            "message requires {total_chunks} fragments (exceeds 65535 per framed message)"
        ));
    }
    let count_u16 = total_chunks as u16;
    let mut out = Vec::with_capacity(total_chunks);
    for idx in 0..total_chunks {
        let start = idx * chunk_cap;
        let end = (start + chunk_cap).min(payload.len());
        let slice = if start < payload.len() {
            &payload[start..end]
        } else {
            &[]
        };
        let mut buf = Vec::with_capacity(FRAG_HEADER_LEN + slice.len());
        buf.extend_from_slice(&msg_id.to_be_bytes());
        buf.extend_from_slice(&(idx as u16).to_be_bytes());
        buf.extend_from_slice(&count_u16.to_be_bytes());
        buf.extend_from_slice(slice);
        out.push(buf);
    }
    Ok(out)
}

struct PartialMessage {
    frag_count: usize,
    parts: BTreeMap<u16, Vec<u8>>,
}

/// Reassembles fragmented messages carried over RTP packets.
#[derive(Default)]
pub struct MessageReassembler {
    in_flight: BTreeMap<u32, PartialMessage>,
    max_in_flight: usize,
}

impl MessageReassembler {
    pub fn new(max_in_flight: usize) -> Self {
        Self {
            in_flight: BTreeMap::new(),
            max_in_flight: max_in_flight.max(16),
        }
    }

    pub fn push(&mut self, fragment_payload: &[u8]) -> R<Option<(u32, Vec<u8>)>> {
        if fragment_payload.len() < FRAG_HEADER_LEN {
            return Err("framed RIST fragment shorter than 8-byte header".into());
        }
        let msg_id = be_u32(&fragment_payload[0..4]);
        let frag_idx = be_u16(&fragment_payload[4..6]);
        let frag_count = be_u16(&fragment_payload[6..8]) as usize;
        if frag_count == 0 || (frag_idx as usize) >= frag_count {
            return Err("invalid RIST fragment index/count".into());
        }
        let data = &fragment_payload[FRAG_HEADER_LEN..];
        if frag_count == 1 {
            return Ok(Some((msg_id, data.to_vec())));
        }
        let entry = self.in_flight.entry(msg_id).or_insert_with(|| PartialMessage {
            frag_count,
            parts: BTreeMap::new(),
        });
        entry.parts.insert(frag_idx, data.to_vec());
        if entry.parts.len() == entry.frag_count {
            let finished = self.in_flight.remove(&msg_id).expect("checked entry");
            let total_len: usize = finished.parts.values().map(Vec::len).sum();
            let mut full = Vec::with_capacity(total_len);
            for idx in 0..finished.frag_count as u16 {
                if let Some(chunk) = finished.parts.get(&idx) {
                    full.extend_from_slice(chunk);
                }
            }
            return Ok(Some((msg_id, full)));
        }
        while self.in_flight.len() > self.max_in_flight {
            if let Some(&oldest) = self.in_flight.keys().next() {
                self.in_flight.remove(&oldest);
            } else {
                break;
            }
        }
        Ok(None)
    }
}

// ---------------------------------------------------------------------------
// 6. Real UDP RIST Sender & Receiver (Simple + Main Profiles)
// ---------------------------------------------------------------------------

/// Bind a UDP socket with generous OS buffers and non-blocking mode.
fn bind_rist_udp(addr: SocketAddr) -> R<UdpSocket> {
    let sock = UdpSocket::bind(addr).map_err(|e| format!("bind RIST UDP {addr}: {e}"))?;
    sock.set_nonblocking(true)
        .map_err(|e| format!("configure RIST UDP nonblocking: {e}"))?;
    Ok(sock)
}

/// Bind a consecutive (RTP, RTCP = RTP + 1) UDP socket pair for Simple Profile.
fn bind_rist_simple_pair(addr: SocketAddr) -> R<(UdpSocket, UdpSocket)> {
    if addr.port() != 0 {
        let rtp = bind_rist_udp(addr)?;
        let rtcp_addr = SocketAddr::new(addr.ip(), addr.port().wrapping_add(1));
        let rtcp = bind_rist_udp(rtcp_addr)?;
        return Ok((rtp, rtcp));
    }
    // Ephemeral allocation: pick an even port P such that both P and P+1 bind cleanly.
    for _ in 0..64 {
        let probe = bind_rist_udp(addr)?;
        let p = probe
            .local_addr()
            .map_err(|e| format!("read ephemeral RIST port: {e}"))?
            .port();
        let even = if p % 2 == 0 { p } else { p.wrapping_add(1) };
        if even == 0 || even == u16::MAX {
            continue;
        }
        if p == even {
            if let Ok(rtcp) = bind_rist_udp(SocketAddr::new(addr.ip(), even + 1)) {
                return Ok((probe, rtcp));
            }
        } else {
            drop(probe);
            if let Ok(rtp) = bind_rist_udp(SocketAddr::new(addr.ip(), even)) {
                if let Ok(rtcp) = bind_rist_udp(SocketAddr::new(addr.ip(), even + 1)) {
                    return Ok((rtp, rtcp));
                }
            }
        }
    }
    // Fallback: bind any two independent ephemeral sockets.
    let rtp = bind_rist_udp(addr)?;
    let rtcp = bind_rist_udp(addr)?;
    Ok((rtp, rtcp))
}

/// RIST Sender supporting Simple Profile (dual-port RTP+RTCP) and Main Profile
/// (single-port GRE tunneling with encryption, keepalives, and RTCP NACK ARQ).
pub struct RistSender {
    config: RistConfig,
    role: RistRole,
    rtp_socket: UdpSocket,
    rtcp_socket: Option<UdpSocket>,
    peer_rtp: Option<SocketAddr>,
    peer_rtcp: Option<SocketAddr>,
    tunnel: Option<GreTunnel>,
    ssrc: u32,
    ext_seq_counter: u32,
    next_msg_id: u32,
    history: RetransmitBuffer,
    origin: Instant,
    last_sr_us: Option<u64>,
    last_keepalive_us: u64,
    last_peer_activity_us: u64,
    stats: RistStats,
    /// Optional deterministic test hook: drop packet sequence numbers in this set on initial send
    /// (retransmissions are still sent so loss recovery can be tested deterministically over real UDP).
    drop_initial_seqs: BTreeSet<u16>,
}

impl RistSender {
    /// Open a RIST sender bound to `bind` targeting optional `peer`.
    pub fn open(
        role: RistRole,
        bind: SocketAddr,
        peer: Option<SocketAddr>,
        config: RistConfig,
    ) -> R<Self> {
        config.validate()?;
        if matches!(role, RistRole::Caller | RistRole::Rendezvous) && peer.is_none() {
            return Err(format!("RIST {} role requires a peer address", role.id()));
        }

        let (rtp_socket, rtcp_socket, peer_rtcp, tunnel) = match config.profile {
            RistProfile::Simple => {
                let (rtp, rtcp) = if bind.port() == 0 {
                    (bind_rist_udp(bind)?, bind_rist_udp(bind)?)
                } else {
                    bind_rist_simple_pair(bind)?
                };
                let p_rtcp = peer.map(|p| SocketAddr::new(p.ip(), p.port().wrapping_add(1)));
                (rtp, Some(rtcp), p_rtcp, None)
            }
            RistProfile::Main => {
                let rtp = bind_rist_udp(bind)?;
                let tunnel = GreTunnel::new(&config)?;
                (rtp, None, peer, Some(tunnel))
            }
        };

        let ssrc = random_u32()? & !1; // Even SSRC for original packets (TR-06-1)
        let origin = Instant::now();
        let history_cap = config.reorder_window_packets.saturating_mul(2);
        let mut sender = Self {
            config,
            role,
            rtp_socket,
            rtcp_socket,
            peer_rtp: peer,
            peer_rtcp,
            tunnel,
            ssrc,
            ext_seq_counter: 0,
            next_msg_id: 1,
            history: RetransmitBuffer::new(history_cap),
            origin,
            last_sr_us: None,
            last_keepalive_us: 0,
            last_peer_activity_us: 0,
            stats: RistStats::default(),
            drop_initial_seqs: BTreeSet::new(),
        };
        if sender.peer_rtp.is_some() {
            match sender.config.profile {
                RistProfile::Main => {
                    let _ = sender.send_keepalive();
                }
                RistProfile::Simple => {
                    let _ = sender.maybe_send_periodic_rtcp(0, 0);
                }
            }
        }
        Ok(sender)
    }

    pub fn local_addr(&self) -> R<SocketAddr> {
        self.rtp_socket
            .local_addr()
            .map_err(|e| format!("local addr: {e}"))
    }

    pub fn local_rtcp_addr(&self) -> R<SocketAddr> {
        if let Some(ref sock) = self.rtcp_socket {
            sock.local_addr().map_err(|e| format!("rtcp local addr: {e}"))
        } else {
            self.local_addr()
        }
    }

    pub fn peer_addr(&self) -> Option<SocketAddr> {
        self.peer_rtp
    }

    pub fn ssrc(&self) -> u32 {
        self.ssrc
    }

    pub fn config(&self) -> &RistConfig {
        &self.config
    }

    pub fn stats(&self) -> RistStats {
        let mut s = self.stats.clone();
        if let Some(ref t) = self.tunnel {
            s.key_rotations = t.rotations();
        }
        s
    }

    /// Configure specific initial sequence numbers to simulate network packet loss
    /// (only the first transmission is omitted; NACK retransmissions go out on the wire).
    pub fn set_simulated_initial_drops(&mut self, seqs: impl IntoIterator<Item = u16>) {
        self.drop_initial_seqs = seqs.into_iter().collect();
    }

    /// Wait for a Listener-mode sender to discover its remote peer via incoming RTCP/keepalive.
    pub fn wait_for_peer(&mut self, timeout: Duration) -> R<SocketAddr> {
        if let Some(peer) = self.peer_rtp {
            return Ok(peer);
        }
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            self.pump()?;
            if let Some(peer) = self.peer_rtp {
                return Ok(peer);
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        Err("RIST listener sender timed out waiting for peer".into())
    }

    /// Send one raw RTP payload (e.g. up to 7 MPEG-TS 188-byte packets).
    pub fn send_rtp_payload(
        &mut self,
        payload_type: u8,
        timestamp_90khz: u32,
        marker: bool,
        payload: &[u8],
    ) -> R<usize> {
        self.pump()?;
        self.ext_seq_counter = self.ext_seq_counter.wrapping_add(1);
        let ext_seq = self.ext_seq_counter;
        let seq = (ext_seq & 0xFFFF) as u16;
        let rtp = RtpPacket::new(
            payload_type,
            seq,
            timestamp_90khz,
            self.ssrc,
            marker,
            payload.to_vec(),
        );
        let now_us = monotonic_us(self.origin);
        self.history.insert(ext_seq, rtp.clone(), now_us);
        // Retain at least 3x buffer_ms (min 2s) so burst NACKs always find packets.
        let retention_us = (u64::from(self.config.buffer_ms) * 3_000).max(2_000_000);
        self.history.prune_older_than(now_us, retention_us);

        let simulated_drop = self.drop_initial_seqs.remove(&seq);
        let written = if simulated_drop {
            0
        } else {
            self.transmit_rtp(&rtp)?
        };
        self.stats.packets_sent += 1;
        self.stats.bytes_sent += written as u64;

        self.maybe_send_periodic_rtcp(now_us, timestamp_90khz)?;
        Ok(written)
    }

    /// Send an arbitrarily-sized framed message (split into RTP fragments with 8-byte header).
    pub fn send_message(&mut self, payload_type: u8, pts_ms: u64, payload: &[u8]) -> R<usize> {
        let msg_id = self.next_msg_id;
        self.next_msg_id = self.next_msg_id.wrapping_add(1);
        let frags = fragment_message(msg_id, payload, self.config.mtu)?;
        let ts = ((pts_ms as u128 * 90) & 0xFFFF_FFFF) as u32;
        let last_idx = frags.len().saturating_sub(1);
        let mut total_bytes = 0usize;
        for (i, frag) in frags.into_iter().enumerate() {
            total_bytes += self.send_rtp_payload(payload_type, ts, i == last_idx, &frag)?;
        }
        Ok(total_bytes)
    }

    fn transmit_rtp(&mut self, packet: &RtpPacket) -> R<usize> {
        let peer = self
            .peer_rtp
            .ok_or("RIST sender has no connected peer address")?;
        let raw_rtp = packet.encode()?;
        let wire = if let Some(ref mut tunnel) = self.tunnel {
            tunnel.wrap_rtp(&raw_rtp)?
        } else {
            raw_rtp
        };
        send_udp_nonblocking(&self.rtp_socket, &wire, peer)
    }

    fn transmit_rtcp(&mut self, packets: &[RtcpPacket]) -> R<usize> {
        let raw_rtcp = encode_compound_rtcp(packets)?;
        let written = match self.config.profile {
            RistProfile::Main => {
                let Some(peer) = self.peer_rtp else {
                    return Ok(0);
                };
                let wire = self
                    .tunnel
                    .as_mut()
                    .ok_or("Main profile tunnel missing")?
                    .wrap_rtcp(&raw_rtcp)?;
                send_udp_nonblocking(&self.rtp_socket, &wire, peer)?
            }
            RistProfile::Simple => {
                let Some(peer) = self.peer_rtcp else {
                    return Ok(0);
                };
                let sock = self
                    .rtcp_socket
                    .as_ref()
                    .ok_or("Simple profile RTCP socket missing")?;
                send_udp_nonblocking(sock, &raw_rtcp, peer)?
            }
        };
        self.stats.rtcp_sent += 1;
        Ok(written)
    }

    /// Send a Main Profile GRE tunnel keepalive / echo probe.
    pub fn send_keepalive(&mut self) -> R<usize> {
        if self.config.profile != RistProfile::Main {
            return Ok(0);
        }
        let Some(peer) = self.peer_rtp else {
            return Ok(0);
        };
        let (ntp_sec, ntp_frac) = ntp_now();
        let mut body = Vec::with_capacity(12);
        body.extend_from_slice(&self.ssrc.to_be_bytes());
        body.extend_from_slice(&ntp_sec.to_be_bytes());
        body.extend_from_slice(&ntp_frac.to_be_bytes());
        let wire = self
            .tunnel
            .as_mut()
            .ok_or("Main profile tunnel missing")?
            .wrap_keepalive(&body)?;
        let n = send_udp_nonblocking(&self.rtp_socket, &wire, peer)?;
        self.stats.keepalives_sent += 1;
        self.last_keepalive_us = monotonic_us(self.origin);
        Ok(n)
    }

    fn maybe_send_periodic_rtcp(&mut self, now_us: u64, rtp_ts: u32) -> R<()> {
        let rtcp_iv = u64::from(self.config.rtcp_interval_ms) * 1_000;
        let sr_due = match self.last_sr_us {
            None => true,
            Some(last) => now_us.saturating_sub(last) >= rtcp_iv,
        };
        if sr_due {
            let (ntp_sec, ntp_frac) = ntp_now();
            let compound = vec![
                RtcpPacket::SenderReport {
                    ssrc: self.ssrc,
                    ntp_sec,
                    ntp_frac,
                    rtp_timestamp: rtp_ts,
                    packet_count: self.stats.packets_sent as u32,
                    octet_count: self.stats.bytes_sent as u32,
                    reports: Vec::new(),
                },
                RtcpPacket::Sdes {
                    chunks: vec![(self.ssrc, self.config.cname.clone())],
                },
            ];
            let _ = self.transmit_rtcp(&compound);
            self.last_sr_us = Some(now_us);
        }
        if self.config.profile == RistProfile::Main {
            let ka_iv = u64::from(self.config.keepalive_ms) * 1_000;
            if now_us.saturating_sub(self.last_keepalive_us) >= ka_iv {
                let _ = self.send_keepalive();
            }
        }
        Ok(())
    }

    /// Process incoming RTCP NACKs, RRs, Echo requests, and Main Profile keepalives.
    pub fn pump(&mut self) -> R<()> {
        let mut buf = [0u8; 65_535];
        let now_us = monotonic_us(self.origin);
        match self.config.profile {
            RistProfile::Main => loop {
                match self.rtp_socket.recv_from(&mut buf) {
                    Ok((n, from)) => {
                        let unwrapped = match self.tunnel.as_mut() {
                            Some(t) => t.unwrap(&buf[..n]),
                            None => continue,
                        };
                        match unwrapped {
                            Ok(TunnelPayload::Rtcp { data, .. }) => {
                                if self.role == RistRole::Listener || self.peer_rtp.is_none() {
                                    self.peer_rtp = Some(from);
                                    self.peer_rtcp = Some(from);
                                }
                                self.last_peer_activity_us = now_us;
                                self.handle_rtcp_bytes(&data)?;
                            }
                            Ok(TunnelPayload::Keepalive { .. }) => {
                                if self.role == RistRole::Listener || self.peer_rtp.is_none() {
                                    self.peer_rtp = Some(from);
                                    self.peer_rtcp = Some(from);
                                }
                                self.last_peer_activity_us = now_us;
                                self.stats.keepalives_received += 1;
                            }
                            Ok(TunnelPayload::Rtp { .. }) => {
                                if self.role == RistRole::Listener || self.peer_rtp.is_none() {
                                    self.peer_rtp = Some(from);
                                    self.peer_rtcp = Some(from);
                                }
                                self.last_peer_activity_us = now_us;
                            }
                            Err(_) => {
                                self.stats.auth_failures += 1;
                            }
                        }
                    }
                    Err(e) if is_would_block(&e) => break,
                    Err(_) => break,
                }
            },
            RistProfile::Simple => {
                let mut incoming = Vec::new();
                if let Some(ref sock) = self.rtcp_socket {
                    loop {
                        match sock.recv_from(&mut buf) {
                            Ok((n, from)) => {
                                incoming.push((buf[..n].to_vec(), from));
                            }
                            Err(e) if is_would_block(&e) => break,
                            Err(_) => break,
                        }
                    }
                }
                for (data, from) in incoming {
                    if self.role == RistRole::Listener && self.peer_rtcp.is_none() {
                        self.peer_rtcp = Some(from);
                        if self.peer_rtp.is_none() && from.port() > 0 {
                            self.peer_rtp = Some(SocketAddr::new(from.ip(), from.port() - 1));
                        }
                    }
                    self.last_peer_activity_us = now_us;
                    self.handle_rtcp_bytes(&data)?;
                }
            }
        }
        Ok(())
    }

    fn handle_rtcp_bytes(&mut self, data: &[u8]) -> R<()> {
        let Ok(packets) = decode_compound_rtcp(data) else {
            return Ok(());
        };
        self.stats.rtcp_received += 1;
        let mut missing_seqs = Vec::new();
        let mut echo_replies = Vec::new();

        for pkt in packets {
            match pkt {
                RtcpPacket::NackBitmask { entries, .. } => {
                    self.stats.nacks_received += 1;
                    for e in entries {
                        missing_seqs.extend(e.expand());
                    }
                }
                RtcpPacket::NackRange { ranges, .. } => {
                    self.stats.nacks_received += 1;
                    for r in ranges {
                        missing_seqs.extend(r.expand());
                    }
                }
                RtcpPacket::ReceiverReport { reports, .. }
                | RtcpPacket::SenderReport { reports, .. } => {
                    let (ntp_sec, ntp_frac) = ntp_now();
                    let now_compact = ntp_compact32(ntp_sec, ntp_frac);
                    for rep in reports {
                        if rep.lsr != 0 {
                            let rtt_fixed = now_compact
                                .wrapping_sub(rep.lsr)
                                .wrapping_sub(rep.dlsr);
                            let rtt_ms = (rtt_fixed as f64) * 1000.0 / 65536.0;
                            if rtt_ms >= 0.0 && rtt_ms < 60_000.0 {
                                self.stats.rtt_ms = rtt_ms;
                            }
                        }
                        self.stats.jitter_ms = (rep.jitter as f64) / 90.0;
                    }
                }
                RtcpPacket::EchoRequest {
                    ntp_sec, ntp_frac, ..
                } => {
                    echo_replies.push(RtcpPacket::EchoResponse {
                        sender_ssrc: self.ssrc,
                        ntp_sec,
                        ntp_frac,
                        delay_ticks: 0,
                    });
                }
                RtcpPacket::EchoResponse {
                    ntp_sec, ntp_frac, ..
                } => {
                    let (now_sec, now_frac) = ntp_now();
                    let now_c = ntp_compact32(now_sec, now_frac);
                    let req_c = ntp_compact32(ntp_sec, ntp_frac);
                    let rtt_ms = (now_c.wrapping_sub(req_c) as f64) * 1000.0 / 65536.0;
                    if rtt_ms >= 0.0 && rtt_ms < 60_000.0 {
                        self.stats.rtt_ms = rtt_ms;
                    }
                }
                RtcpPacket::Sdes { .. } | RtcpPacket::Bye { .. } => {}
            }
        }

        if !echo_replies.is_empty() {
            echo_replies.push(RtcpPacket::Sdes {
                chunks: vec![(self.ssrc, self.config.cname.clone())],
            });
            let _ = self.transmit_rtcp(&echo_replies);
        }

        // Retransmit requested packets with TR-06-1 SSRC LSB=1.
        for seq16 in missing_seqs {
            if let Some(rtx_pkt) = self
                .history
                .fetch_retransmit(seq16, self.config.max_retransmits)
            {
                if let Ok(written) = self.transmit_rtp(&rtx_pkt) {
                    self.stats.retransmitted_packets += 1;
                    self.stats.bytes_sent += written as u64;
                }
            } else {
                self.stats.rtx_not_found += 1;
            }
        }
        Ok(())
    }

    /// Keep pumping RTCP NACKs and retransmissions for `duration` before closing
    /// so trailing packet losses are recovered cleanly.
    pub fn drain(&mut self, duration: Duration) -> R<()> {
        let deadline = Instant::now() + duration;
        while Instant::now() < deadline {
            self.pump()?;
            std::thread::sleep(Duration::from_millis(5));
        }
        let _ = self.transmit_rtcp(&[RtcpPacket::Bye {
            ssrcs: vec![self.ssrc],
            reason: None,
        }]);
        Ok(())
    }
}

/// RIST Receiver supporting Simple Profile (dual-port RTP+RTCP) and Main Profile
/// (single-port GRE tunneling with decryption, jitter buffering, and RTCP NACK ARQ).
pub struct RistReceiver {
    config: RistConfig,
    role: RistRole,
    rtp_socket: UdpSocket,
    rtcp_socket: Option<UdpSocket>,
    peer_rtp: Option<SocketAddr>,
    peer_rtcp: Option<SocketAddr>,
    tunnel: Option<GreTunnel>,
    local_ssrc: u32,
    remote_ssrc: u32,
    jitter: JitterBuffer,
    reassembler: MessageReassembler,
    origin: Instant,
    last_rr_us: u64,
    last_keepalive_us: u64,
    last_sr_ntp_compact: u32,
    last_sr_received_us: u64,
    peer_sent_bye: bool,
    stats: RistStats,
}

impl RistReceiver {
    /// Open a RIST receiver bound to `bind` (and optional `peer` for Caller/Rendezvous).
    pub fn open(
        role: RistRole,
        bind: SocketAddr,
        peer: Option<SocketAddr>,
        config: RistConfig,
    ) -> R<Self> {
        config.validate()?;
        if matches!(role, RistRole::Caller | RistRole::Rendezvous) && peer.is_none() {
            return Err(format!("RIST {} role requires a peer address", role.id()));
        }
        let (rtp_socket, rtcp_socket, peer_rtcp, tunnel) = match config.profile {
            RistProfile::Simple => {
                let (rtp, rtcp) = bind_rist_simple_pair(bind)?;
                let p_rtcp = peer.map(|p| SocketAddr::new(p.ip(), p.port().wrapping_add(1)));
                (rtp, Some(rtcp), p_rtcp, None)
            }
            RistProfile::Main => {
                let rtp = bind_rist_udp(bind)?;
                let tunnel = GreTunnel::new(&config)?;
                (rtp, None, peer, Some(tunnel))
            }
        };

        let local_ssrc = random_u32()? & !1;
        let mut receiver = Self {
            jitter: JitterBuffer::new(config.reorder_window_packets),
            reassembler: MessageReassembler::new(256),
            config,
            role,
            rtp_socket,
            rtcp_socket,
            peer_rtp: peer,
            peer_rtcp,
            tunnel,
            local_ssrc,
            remote_ssrc: 0,
            origin: Instant::now(),
            last_rr_us: 0,
            last_keepalive_us: 0,
            last_sr_ntp_compact: 0,
            last_sr_received_us: 0,
            peer_sent_bye: false,
            stats: RistStats::default(),
        };
        if receiver.peer_rtp.is_some() && receiver.config.profile == RistProfile::Main {
            let _ = receiver.send_keepalive();
        }
        Ok(receiver)
    }

    pub fn local_addr(&self) -> R<SocketAddr> {
        self.rtp_socket
            .local_addr()
            .map_err(|e| format!("local addr: {e}"))
    }

    pub fn local_rtcp_addr(&self) -> R<SocketAddr> {
        if let Some(ref sock) = self.rtcp_socket {
            sock.local_addr().map_err(|e| format!("rtcp local addr: {e}"))
        } else {
            self.local_addr()
        }
    }

    pub fn peer_addr(&self) -> Option<SocketAddr> {
        self.peer_rtp
    }

    pub fn peer_sent_bye(&self) -> bool {
        self.peer_sent_bye
    }

    pub fn config(&self) -> &RistConfig {
        &self.config
    }

    pub fn stats(&self) -> RistStats {
        let mut s = self.stats.clone();
        s.recovered_packets = self.jitter.recovered_packets;
        s.late_dropped_packets = self.jitter.late_dropped_packets;
        s.duplicate_packets = self.jitter.duplicate_packets;
        s.out_of_order_packets = self.jitter.out_of_order_packets;
        s.jitter_ms = self.jitter.jitter_ms();
        s
    }

    /// Send a Main Profile GRE keepalive to initiate/maintain NAT traversal.
    pub fn send_keepalive(&mut self) -> R<usize> {
        if self.config.profile != RistProfile::Main {
            return Ok(0);
        }
        let Some(peer) = self.peer_rtp else {
            return Ok(0);
        };
        let (ntp_sec, ntp_frac) = ntp_now();
        let mut body = Vec::with_capacity(12);
        body.extend_from_slice(&self.local_ssrc.to_be_bytes());
        body.extend_from_slice(&ntp_sec.to_be_bytes());
        body.extend_from_slice(&ntp_frac.to_be_bytes());
        let wire = self
            .tunnel
            .as_mut()
            .ok_or("Main profile tunnel missing")?
            .wrap_keepalive(&body)?;
        let n = send_udp_nonblocking(&self.rtp_socket, &wire, peer)?;
        self.stats.keepalives_sent += 1;
        self.last_keepalive_us = monotonic_us(self.origin);
        Ok(n)
    }

    fn transmit_rtcp(&mut self, packets: &[RtcpPacket]) -> R<usize> {
        let raw_rtcp = encode_compound_rtcp(packets)?;
        let written = match self.config.profile {
            RistProfile::Main => {
                let Some(peer) = self.peer_rtp else {
                    return Ok(0);
                };
                let wire = self
                    .tunnel
                    .as_mut()
                    .ok_or("Main profile tunnel missing")?
                    .wrap_rtcp(&raw_rtcp)?;
                send_udp_nonblocking(&self.rtp_socket, &wire, peer)?
            }
            RistProfile::Simple => {
                let Some(peer) = self.peer_rtcp else {
                    return Ok(0);
                };
                let sock = self
                    .rtcp_socket
                    .as_ref()
                    .ok_or("Simple profile RTCP socket missing")?;
                send_udp_nonblocking(sock, &raw_rtcp, peer)?
            }
        };
        self.stats.rtcp_sent += 1;
        Ok(written)
    }

    /// Poll UDP sockets, update jitter buffer, emit due RTCP NACKs and RRs,
    /// and return ordered RTP packets ready for playout.
    pub fn receive_rtp(&mut self, wait: Duration) -> R<Vec<RtpPacket>> {
        let deadline = Instant::now() + wait;
        loop {
            self.poll_sockets()?;
            let now_us = monotonic_us(self.origin);
            self.service_rtcp(now_us)?;
            let buffer_us = u64::from(self.config.buffer_ms) * 1_000;
            let flush = self.peer_sent_bye && self.jitter.missing_count() == 0;
            let ready = self.jitter.pop_ready(now_us, buffer_us, flush);
            if !ready.is_empty() || Instant::now() >= deadline {
                return Ok(ready);
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            std::thread::sleep(remaining.min(Duration::from_millis(2)));
        }
    }

    /// Flush all currently buffered packets out of the jitter buffer in sequence order.
    pub fn flush_rtp(&mut self) -> Vec<RtpPacket> {
        let now_us = monotonic_us(self.origin);
        self.jitter.pop_ready(now_us, 0, true)
    }

    /// Receive reassembled framed messages (e.g. studio live frames or file chunks).
    pub fn receive_messages(&mut self, wait: Duration) -> R<Vec<(u32, u32, Vec<u8>)>> {
        let mut out = Vec::new();
        let packets = self.receive_rtp(wait)?;
        for pkt in packets {
            if let Ok(Some((msg_id, payload))) = self.reassembler.push(&pkt.payload) {
                out.push((msg_id, pkt.timestamp, payload));
            }
        }
        Ok(out)
    }

    fn poll_sockets(&mut self) -> R<()> {
        let mut buf = [0u8; 65_535];
        let now_us = monotonic_us(self.origin);

        match self.config.profile {
            RistProfile::Main => loop {
                match self.rtp_socket.recv_from(&mut buf) {
                    Ok((n, from)) => {
                        let unwrapped = match self.tunnel.as_mut() {
                            Some(t) => t.unwrap(&buf[..n]),
                            None => continue,
                        };
                        match unwrapped {
                            Ok(TunnelPayload::Rtp { data, .. }) => {
                                if self.role == RistRole::Listener || self.peer_rtp.is_none() {
                                    self.peer_rtp = Some(from);
                                    self.peer_rtcp = Some(from);
                                }
                                if let Ok(rtp) = RtpPacket::decode(&data) {
                                    self.remote_ssrc = rtp.original_ssrc();
                                    self.stats.packets_received += 1;
                                    self.stats.bytes_received += n as u64;
                                    self.jitter.push(rtp, now_us);
                                }
                            }
                            Ok(TunnelPayload::Rtcp { data, .. }) => {
                                if self.role == RistRole::Listener || self.peer_rtp.is_none() {
                                    self.peer_rtp = Some(from);
                                    self.peer_rtcp = Some(from);
                                }
                                self.handle_rtcp_bytes(&data, now_us)?;
                            }
                            Ok(TunnelPayload::Keepalive { .. }) => {
                                if self.role == RistRole::Listener || self.peer_rtp.is_none() {
                                    self.peer_rtp = Some(from);
                                    self.peer_rtcp = Some(from);
                                }
                                self.stats.keepalives_received += 1;
                            }
                            Err(_) => {
                                self.stats.auth_failures += 1;
                            }
                        }
                    }
                    Err(e) if is_would_block(&e) => break,
                    Err(_) => break,
                }
            },
            RistProfile::Simple => {
                loop {
                    match self.rtp_socket.recv_from(&mut buf) {
                        Ok((n, from)) => {
                            if self.peer_rtp.is_none() {
                                self.peer_rtp = Some(from);
                            }
                            if let Ok(rtp) = RtpPacket::decode(&buf[..n]) {
                                self.remote_ssrc = rtp.original_ssrc();
                                self.stats.packets_received += 1;
                                self.stats.bytes_received += n as u64;
                                self.jitter.push(rtp, now_us);
                            }
                        }
                        Err(e) if is_would_block(&e) => break,
                        Err(_) => break,
                    }
                }
                let mut rtcp_in = Vec::new();
                if let Some(ref sock) = self.rtcp_socket {
                    loop {
                        match sock.recv_from(&mut buf) {
                            Ok((n, from)) => {
                                rtcp_in.push((buf[..n].to_vec(), from));
                            }
                            Err(e) if is_would_block(&e) => break,
                            Err(_) => break,
                        }
                    }
                }
                for (data, from) in rtcp_in {
                    if self.peer_rtcp.is_none() {
                        self.peer_rtcp = Some(from);
                    }
                    self.handle_rtcp_bytes(&data, now_us)?;
                }
            }
        }
        Ok(())
    }

    fn handle_rtcp_bytes(&mut self, data: &[u8], now_us: u64) -> R<()> {
        let Ok(packets) = decode_compound_rtcp(data) else {
            return Ok(());
        };
        self.stats.rtcp_received += 1;
        for pkt in packets {
            match pkt {
                RtcpPacket::SenderReport {
                    ssrc,
                    ntp_sec,
                    ntp_frac,
                    ..
                } => {
                    self.remote_ssrc = ssrc & !1;
                    self.last_sr_ntp_compact = ntp_compact32(ntp_sec, ntp_frac);
                    self.last_sr_received_us = now_us;
                }
                RtcpPacket::Bye { .. } => {
                    self.peer_sent_bye = true;
                }
                RtcpPacket::EchoResponse {
                    ntp_sec, ntp_frac, ..
                } => {
                    let (now_sec, now_frac) = ntp_now();
                    let now_c = ntp_compact32(now_sec, now_frac);
                    let req_c = ntp_compact32(ntp_sec, ntp_frac);
                    let rtt_ms = (now_c.wrapping_sub(req_c) as f64) * 1000.0 / 65536.0;
                    if rtt_ms >= 0.0 && rtt_ms < 60_000.0 {
                        self.stats.rtt_ms = rtt_ms;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn service_rtcp(&mut self, now_us: u64) -> R<()> {
        // 1. Emit NACKs immediately when gaps are due.
        let nack_iv = u64::from(self.config.nack_interval_ms) * 1_000;
        let due_nacks =
            self.jitter
                .collect_due_nacks(now_us, nack_iv, self.config.max_retransmits);
        if !due_nacks.is_empty() && self.peer_rtcp.is_some() {
            let mut compound = vec![self.build_rr(now_us), self.build_sdes()];
            match self.config.nack_mode {
                NackMode::Range => {
                    compound.push(RtcpPacket::NackRange {
                        sender_ssrc: self.local_ssrc,
                        media_ssrc: self.remote_ssrc,
                        ranges: encode_range_nacks(&due_nacks),
                    });
                }
                NackMode::Bitmask => {
                    compound.push(RtcpPacket::NackBitmask {
                        sender_ssrc: self.local_ssrc,
                        media_ssrc: self.remote_ssrc,
                        entries: encode_bitmask_nacks(&due_nacks),
                    });
                }
                NackMode::Both => {
                    compound.push(RtcpPacket::NackRange {
                        sender_ssrc: self.local_ssrc,
                        media_ssrc: self.remote_ssrc,
                        ranges: encode_range_nacks(&due_nacks),
                    });
                    compound.push(RtcpPacket::NackBitmask {
                        sender_ssrc: self.local_ssrc,
                        media_ssrc: self.remote_ssrc,
                        entries: encode_bitmask_nacks(&due_nacks),
                    });
                }
            }
            let _ = self.transmit_rtcp(&compound);
            self.stats.nacks_sent += 1;
            self.last_rr_us = now_us;
        }

        // 2. Periodic RTCP Receiver Report + SDES (+ Echo Request in Main Profile).
        let rtcp_iv = u64::from(self.config.rtcp_interval_ms) * 1_000;
        if self.peer_rtcp.is_some() && now_us.saturating_sub(self.last_rr_us) >= rtcp_iv {
            let mut compound = vec![self.build_rr(now_us), self.build_sdes()];
            if self.config.profile == RistProfile::Main {
                let (ntp_sec, ntp_frac) = ntp_now();
                compound.push(RtcpPacket::EchoRequest {
                    sender_ssrc: self.local_ssrc,
                    ntp_sec,
                    ntp_frac,
                });
            }
            let _ = self.transmit_rtcp(&compound);
            self.last_rr_us = now_us;
        }

        // 3. Periodic Main Profile keepalive.
        if self.config.profile == RistProfile::Main && self.peer_rtp.is_some() {
            let ka_iv = u64::from(self.config.keepalive_ms) * 1_000;
            if now_us.saturating_sub(self.last_keepalive_us) >= ka_iv {
                let _ = self.send_keepalive();
            }
        }
        Ok(())
    }

    fn build_rr(&self, now_us: u64) -> RtcpPacket {
        let dlsr = if self.last_sr_ntp_compact != 0 {
            let elapsed_us = now_us.saturating_sub(self.last_sr_received_us);
            ((elapsed_us as u128 * 65536) / 1_000_000) as u32
        } else {
            0
        };
        let reports = if self.remote_ssrc != 0 {
            vec![ReceptionReportBlock {
                ssrc: self.remote_ssrc,
                fraction_lost: 0,
                cumulative_lost: self.jitter.cumulative_lost(),
                extended_highest_seq: self.jitter.highest_extended_seq(),
                jitter: self.jitter.jitter_90khz_u32(),
                lsr: self.last_sr_ntp_compact,
                dlsr,
            }]
        } else {
            Vec::new()
        };
        RtcpPacket::ReceiverReport {
            ssrc: self.local_ssrc,
            reports,
        }
    }

    fn build_sdes(&self) -> RtcpPacket {
        RtcpPacket::Sdes {
            chunks: vec![(self.local_ssrc, self.config.cname.clone())],
        }
    }
}

fn is_would_block(e: &std::io::Error) -> bool {
    matches!(
        e.kind(),
        ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
    )
}

fn send_udp_nonblocking(sock: &UdpSocket, bytes: &[u8], peer: SocketAddr) -> R<usize> {
    match sock.send_to(bytes, peer) {
        Ok(n) => Ok(n),
        Err(e) if is_would_block(&e) => {
            // Brief retry on transient OS UDP buffer pressure.
            std::thread::sleep(Duration::from_millis(1));
            sock.send_to(bytes, peer)
                .map_err(|err| format!("RIST UDP send to {peer}: {err}"))
        }
        Err(e) => Err(format!("RIST UDP send to {peer}: {e}")),
    }
}

// ---------------------------------------------------------------------------
// 7. Live Media Packet Encapsulation (`RistLivePacket`)
// ---------------------------------------------------------------------------

/// One encoded studio media packet carried over RIST (`kind`, `pts_ms`, `payload`),
/// matching the canonical `stream::LivePacket` wire encoding (1-byte kind + 8-byte BE pts_ms + payload).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RistLivePacket {
    pub kind: u8,
    pub pts_ms: u64,
    pub payload: Vec<u8>,
}

impl RistLivePacket {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(9 + self.payload.len());
        out.push(self.kind);
        out.extend_from_slice(&self.pts_ms.to_be_bytes());
        out.extend_from_slice(&self.payload);
        out
    }

    pub fn decode(bytes: &[u8]) -> R<Self> {
        if bytes.len() < 9 {
            return Err("RIST live media packet shorter than 9-byte header".into());
        }
        let kind = bytes[0];
        let pts_ms = u64::from_be_bytes(
            bytes[1..9]
                .try_into()
                .map_err(|_| "invalid RIST live packet timestamp")?,
        );
        Ok(Self {
            kind,
            pts_ms,
            payload: bytes[9..].to_vec(),
        })
    }
}

// ---------------------------------------------------------------------------
// 8. CLI / RPC / MCP / UI Operation Surface (`operation`)
// ---------------------------------------------------------------------------

fn validate_safe_file_path(path: &Path, role: &str) -> R<()> {
    let raw = path
        .to_str()
        .ok_or_else(|| format!("{role} path must be valid UTF-8"))?;
    if raw.trim().is_empty() {
        return Err(format!("{role} path must not be empty"));
    }
    if raw.chars().any(char::is_control) {
        return Err(format!("{role} path must not contain control characters"));
    }
    if path
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
        || raw.split(['/', '\\']).any(|seg| seg == "..")
    {
        return Err(format!(
            "{role} path must not contain '..' parent traversal: {}",
            path.display()
        ));
    }
    Ok(())
}

fn parse_socket_addr(raw: &str, label: &str) -> R<SocketAddr> {
    if let Ok(addr) = raw.trim().parse::<SocketAddr>() {
        return Ok(addr);
    }
    raw.trim()
        .to_socket_addrs()
        .map_err(|e| format!("invalid {label} address '{raw}': {e}"))?
        .next()
        .ok_or_else(|| format!("invalid {label} address '{raw}': resolved to no addresses"))
}

fn config_from_json(x: &Value) -> R<(RistConfig, Option<RistUrl>)> {
    let mut cfg = RistConfig::default();
    let parsed_url = if let Some(url_str) = x.get("url").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
        let u = RistUrl::parse(url_str)?;
        u.apply_to(&mut cfg);
        Some(u)
    } else {
        None
    };

    if let Some(p) = x.get("profile").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        cfg.profile = RistProfile::parse(p)?;
    }
    if let Some(v) = x.get("buffer_ms").and_then(Value::as_u64) {
        cfg.buffer_ms = u32::try_from(v).map_err(|_| "buffer_ms out of u32 range")?;
    } else if let Some(v) = x.get("latency_ms").and_then(Value::as_u64) {
        cfg.buffer_ms = u32::try_from(v).map_err(|_| "latency_ms out of u32 range")?;
    }
    if let Some(v) = x.get("mtu").and_then(Value::as_u64) {
        cfg.mtu = usize::try_from(v).map_err(|_| "mtu out of range")?;
    }
    if let Some(v) = x.get("reorder_window_packets").and_then(Value::as_u64) {
        cfg.reorder_window_packets =
            usize::try_from(v).map_err(|_| "reorder_window_packets out of range")?;
    }
    if let Some(v) = x.get("nack_interval_ms").and_then(Value::as_u64) {
        cfg.nack_interval_ms = u32::try_from(v).map_err(|_| "nack_interval_ms out of range")?;
    }
    if let Some(v) = x.get("max_retransmits").and_then(Value::as_u64) {
        cfg.max_retransmits = u32::try_from(v).map_err(|_| "max_retransmits out of range")?;
    }
    if let Some(v) = x.get("rtcp_interval_ms").and_then(Value::as_u64) {
        cfg.rtcp_interval_ms = u32::try_from(v).map_err(|_| "rtcp_interval_ms out of range")?;
    }
    if let Some(v) = x.get("keepalive_ms").and_then(Value::as_u64) {
        cfg.keepalive_ms = u32::try_from(v).map_err(|_| "keepalive_ms out of range")?;
    }
    if let Some(v) = x.get("timeout_ms").and_then(Value::as_u64) {
        cfg.timeout_ms = v;
    }
    if let Some(pass) = x.get("passphrase").and_then(Value::as_str) {
        if !pass.is_empty() {
            cfg.passphrase = pass.to_string();
        }
    }
    if let Some(enc) = x.get("encryption").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        cfg.encryption = RistEncryption::parse(enc)?;
    } else if !cfg.passphrase.is_empty()
        && cfg.encryption == RistEncryption::None
        && cfg.profile == RistProfile::Main
    {
        cfg.encryption = RistEncryption::Aes256;
    }
    if let Some(v) = x.get("pbkdf2_iterations").and_then(Value::as_u64) {
        cfg.pbkdf2_iterations = u32::try_from(v).map_err(|_| "pbkdf2_iterations out of range")?;
    }
    if let Some(v) = x.get("authenticate_packets").and_then(Value::as_bool) {
        cfg.authenticate_packets = v;
    }
    if let Some(v) = x.get("key_rotation_packets").and_then(Value::as_u64) {
        cfg.key_rotation_packets = v;
    }
    if let Some(tm) = x.get("tunnel_mode").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        cfg.tunnel_mode = TunnelMode::parse(tm)?;
    }
    if let Some(nm) = x.get("nack_mode").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        cfg.nack_mode = NackMode::parse(nm)?;
    }
    if let Some(v) = x.get("virt_src_port").and_then(Value::as_u64) {
        cfg.virt_src_port = u16::try_from(v).map_err(|_| "virt_src_port out of range")?;
    }
    if let Some(v) = x.get("virt_dst_port").and_then(Value::as_u64) {
        cfg.virt_dst_port = u16::try_from(v).map_err(|_| "virt_dst_port out of range")?;
    }
    if let Some(c) = x.get("cname").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        cfg.cname = c.to_string();
    }
    if let Some(v) = x.get("bandwidth_kbps").and_then(Value::as_u64) {
        cfg.bandwidth_kbps = u32::try_from(v).map_err(|_| "bandwidth_kbps out of range")?;
    }
    if let Some(v) = x.get("payload_type").and_then(Value::as_u64) {
        cfg.payload_type = u8::try_from(v).map_err(|_| "payload_type out of range")?;
    }

    cfg.validate()?;
    Ok((cfg, parsed_url))
}

fn resolve_endpoints(
    x: &Value,
    default_role: RistRole,
    parsed_url: Option<&RistUrl>,
) -> R<(RistRole, SocketAddr, Option<SocketAddr>)> {
    let role = if let Some(r) = x.get("role").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        RistRole::parse(r)?
    } else if let Some(u) = parsed_url.and_then(|u| u.role) {
        u
    } else {
        default_role
    };

    let url_addr = match parsed_url {
        Some(u) => Some(parse_socket_addr(&format!("{}:{}", u.host, u.port), "url")?),
        None => None,
    };

    let explicit_bind = x
        .get("bind")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(|s| parse_socket_addr(s, "bind"))
        .transpose()?;
    let explicit_peer = x
        .get("peer")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(|s| parse_socket_addr(s, "peer"))
        .transpose()?;

    let (bind, peer) = match role {
        RistRole::Caller => {
            let p = explicit_peer
                .or(url_addr)
                .ok_or("RIST caller requires 'peer' or 'url'")?;
            let b = explicit_bind.unwrap_or_else(|| {
                if p.is_ipv4() {
                    SocketAddr::from(([0, 0, 0, 0], 0))
                } else {
                    "[::]:0".parse().expect("ipv6 bind")
                }
            });
            (b, Some(p))
        }
        RistRole::Listener => {
            let b = explicit_bind
                .or(url_addr)
                .ok_or("RIST listener requires 'bind' or 'url'")?;
            (b, explicit_peer)
        }
        RistRole::Rendezvous => {
            let b = explicit_bind.ok_or("RIST rendezvous requires 'bind'")?;
            let p = explicit_peer
                .or(url_addr)
                .ok_or("RIST rendezvous requires 'peer' or 'url'")?;
            (b, Some(p))
        }
    };
    Ok((role, bind, peer))
}

/// Framed file transfer record tags sent inside `RTP_PT_STREAM_MESSAGE`.
const FILE_TAG_START: u8 = b'S';
const FILE_TAG_DATA: u8 = b'D';
const FILE_TAG_END: u8 = b'E';

fn operation_send_file(x: &Value, cfg: RistConfig, parsed_url: Option<&RistUrl>) -> R<Value> {
    let source = x
        .get("source")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or("RIST send requires 'source' file path")?;
    let source_path = Path::new(source);
    validate_safe_file_path(source_path, "source")?;
    let mut file = File::open(source_path).map_err(|e| format!("open source {source}: {e}"))?;
    let total_len = file
        .metadata()
        .map_err(|e| format!("stat source {source}: {e}"))?
        .len();

    let (role, bind, peer) = resolve_endpoints(x, RistRole::Caller, parsed_url)?;
    let timeout = Duration::from_millis(cfg.timeout_ms);
    let chunk_size = cfg.mtu.saturating_sub(FRAG_HEADER_LEN + 9).max(64);
    let mut sender = RistSender::open(role, bind, peer, cfg.clone())?;
    if role == RistRole::Listener {
        sender.wait_for_peer(timeout)?;
    }

    // Start frame: 'S' + 8-byte BE total length.
    let mut start_msg = Vec::with_capacity(9);
    start_msg.push(FILE_TAG_START);
    start_msg.extend_from_slice(&total_len.to_be_bytes());
    sender.send_message(RTP_PT_STREAM_MESSAGE, 0, &start_msg)?;

    let mut seq_num = 1u64;
    let mut sent_bytes = 0u64;
    let mut buf = vec![0u8; chunk_size];
    let started = Instant::now();
    loop {
        if started.elapsed() > timeout {
            return Err("RIST file send timed out".into());
        }
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("read source {source}: {e}"))?;
        if n == 0 {
            break;
        }
        let mut msg = Vec::with_capacity(9 + n);
        msg.push(FILE_TAG_DATA);
        msg.extend_from_slice(&seq_num.to_be_bytes());
        msg.extend_from_slice(&buf[..n]);
        sender.send_message(RTP_PT_STREAM_MESSAGE, seq_num, &msg)?;
        sent_bytes += n as u64;
        seq_num += 1;
        // Pace lightly if bandwidth_kbps is configured.
        if cfg.bandwidth_kbps > 0 {
            let expected_us = (sent_bytes * 8 * 1_000) / u64::from(cfg.bandwidth_kbps);
            let actual_us = started.elapsed().as_micros() as u64;
            if expected_us > actual_us {
                std::thread::sleep(Duration::from_micros((expected_us - actual_us).min(5_000)));
            }
        }
    }

    // End frame: 'E' + 8-byte BE total length.
    let mut end_msg = Vec::with_capacity(9);
    end_msg.push(FILE_TAG_END);
    end_msg.extend_from_slice(&total_len.to_be_bytes());
    sender.send_message(RTP_PT_STREAM_MESSAGE, seq_num, &end_msg)?;

    let drain_ms = (u64::from(cfg.buffer_ms) * 2).clamp(150, 2_000);
    sender.drain(Duration::from_millis(drain_ms))?;

    let stats = sender.stats();
    Ok(json!({
        "action": "send",
        "role": role.id(),
        "profile": cfg.profile.id(),
        "encryption": cfg.encryption.id(),
        "tunnel_mode": cfg.tunnel_mode.id(),
        "source": source,
        "bytes": sent_bytes,
        "chunk_count": seq_num.saturating_sub(1),
        "packet_count": stats.packets_sent,
        "stats": stats.to_json(),
    }))
}

fn operation_receive_file(
    x: &Value,
    action: &str,
    cfg: RistConfig,
    parsed_url: Option<&RistUrl>,
) -> R<Value> {
    let output = x
        .get("output")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or("RIST receive/listen requires 'output' file path")?;
    let output_path = Path::new(output);
    validate_safe_file_path(output_path, "output")?;

    let default_role = if action == "listen" {
        RistRole::Listener
    } else {
        RistRole::Caller
    };
    let (role, bind, peer) = resolve_endpoints(x, default_role, parsed_url)?;
    let timeout = Duration::from_millis(cfg.timeout_ms);
    let mut receiver = RistReceiver::open(role, bind, peer, cfg.clone())?;

    let deadline = Instant::now() + timeout;
    let mut declared_len: Option<u64> = None;
    let mut chunks: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
    let mut received_end = false;
    let mut end_seen_at: Option<Instant> = None;

    while Instant::now() < deadline {
        let msgs = receiver.receive_messages(Duration::from_millis(10))?;
        for (_msg_id, _ts, data) in msgs {
            if data.len() < 9 {
                continue;
            }
            let val = u64::from_be_bytes(data[1..9].try_into().unwrap());
            match data[0] {
                FILE_TAG_START => {
                    declared_len = Some(val);
                }
                FILE_TAG_DATA => {
                    chunks.insert(val, data[9..].to_vec());
                }
                FILE_TAG_END => {
                    declared_len = Some(val);
                    received_end = true;
                    if end_seen_at.is_none() {
                        end_seen_at = Some(Instant::now());
                    }
                }
                _ => {}
            }
        }
        if let Some(expected) = declared_len {
            let have_bytes: u64 = chunks.values().map(|v| v.len() as u64).sum();
            if received_end && have_bytes >= expected {
                break;
            }
        }
        if receiver.peer_sent_bye() {
            for pkt in receiver.flush_rtp() {
                if let Ok(Some((_, data))) = receiver.reassembler.push(&pkt.payload) {
                    if data.len() >= 9 {
                        let val = u64::from_be_bytes(data[1..9].try_into().unwrap());
                        match data[0] {
                            FILE_TAG_START => declared_len = Some(val),
                            FILE_TAG_DATA => {
                                chunks.insert(val, data[9..].to_vec());
                            }
                            FILE_TAG_END => {
                                declared_len = Some(val);
                            }
                            _ => {}
                        }
                    }
                }
            }
            break;
        }
        if let Some(at) = end_seen_at {
            if at.elapsed() > Duration::from_millis((u64::from(cfg.buffer_ms) * 2).max(300)) {
                break;
            }
        }
    }

    let expected_len = declared_len.ok_or("RIST receive timed out before stream start arrived")?;
    let mut assembled = Vec::with_capacity(expected_len as usize);
    for data in chunks.values() {
        assembled.extend_from_slice(data);
    }
    if assembled.len() as u64 != expected_len {
        return Err(format!(
            "RIST file transfer incomplete: received {} of {} bytes",
            assembled.len(),
            expected_len
        ));
    }

    if let Some(parent) = output_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create output dir {}: {e}", parent.display()))?;
    }
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output_path)
        .map_err(|e| format!("create output {output}: {e}"))?;
    file.write_all(&assembled)
        .and_then(|()| file.sync_all())
        .map_err(|e| format!("write output {output}: {e}"))?;

    let stats = receiver.stats();
    Ok(json!({
        "action": action,
        "role": role.id(),
        "profile": cfg.profile.id(),
        "encryption": cfg.encryption.id(),
        "tunnel_mode": cfg.tunnel_mode.id(),
        "output": output,
        "bytes": assembled.len(),
        "chunk_count": chunks.len(),
        "packet_count": stats.packets_received,
        "stats": stats.to_json(),
    }))
}

fn operation_live_send(x: &Value, cfg: RistConfig, parsed_url: Option<&RistUrl>) -> R<Value> {
    let items = x
        .get("packets")
        .and_then(Value::as_array)
        .ok_or("RIST live-send requires 'packets' array")?;
    if items.is_empty() {
        return Err("RIST live-send requires at least one packet".into());
    }
    let (role, bind, peer) = resolve_endpoints(x, RistRole::Caller, parsed_url)?;
    let timeout = Duration::from_millis(cfg.timeout_ms);
    let mut sender = RistSender::open(role, bind, peer, cfg.clone())?;
    if role == RistRole::Listener {
        sender.wait_for_peer(timeout)?;
    }

    let mut payload_bytes = 0usize;
    for item in items {
        let kind = item
            .get("kind")
            .and_then(Value::as_u64)
            .and_then(|v| u8::try_from(v).ok())
            .ok_or("live packet requires u8 'kind'")?;
        let pts_ms = item
            .get("pts_ms")
            .and_then(Value::as_u64)
            .ok_or("live packet requires u64 'pts_ms'")?;
        let b64 = item
            .get("payload_base64")
            .and_then(Value::as_str)
            .ok_or("live packet requires 'payload_base64'")?;
        let payload = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .map_err(|e| format!("decode live packet payload_base64: {e}"))?;
        payload_bytes += payload.len();
        let live = RistLivePacket {
            kind,
            pts_ms,
            payload,
        };
        sender.send_message(RTP_PT_LIVE_FRAME, pts_ms, &live.encode())?;
    }

    let drain_ms = (u64::from(cfg.buffer_ms) * 2).clamp(150, 1_500);
    sender.drain(Duration::from_millis(drain_ms))?;
    let stats = sender.stats();

    Ok(json!({
        "action": "live-send",
        "role": role.id(),
        "profile": cfg.profile.id(),
        "encryption": cfg.encryption.id(),
        "count": items.len(),
        "payload_bytes": payload_bytes,
        "stats": stats.to_json(),
    }))
}

fn operation_live_receive(x: &Value, cfg: RistConfig, parsed_url: Option<&RistUrl>) -> R<Value> {
    let expected_count = x
        .get("count")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .max(1) as usize;
    let (role, bind, peer) = resolve_endpoints(x, RistRole::Listener, parsed_url)?;
    let timeout = Duration::from_millis(cfg.timeout_ms);
    let mut receiver = RistReceiver::open(role, bind, peer, cfg.clone())?;

    let deadline = Instant::now() + timeout;
    let mut packets_out = Vec::with_capacity(expected_count);
    while packets_out.len() < expected_count && Instant::now() < deadline {
        for (_id, _ts, msg) in receiver.receive_messages(Duration::from_millis(10))? {
            if let Ok(live) = RistLivePacket::decode(&msg) {
                packets_out.push(json!({
                    "kind": live.kind,
                    "pts_ms": live.pts_ms,
                    "payload_base64": base64::engine::general_purpose::STANDARD.encode(&live.payload),
                    "payload_bytes": live.payload.len(),
                }));
                if packets_out.len() >= expected_count {
                    break;
                }
            }
        }
        if receiver.peer_sent_bye() && packets_out.len() < expected_count {
            for pkt in receiver.flush_rtp() {
                if let Ok(Some((_, msg))) = receiver.reassembler.push(&pkt.payload) {
                    if let Ok(live) = RistLivePacket::decode(&msg) {
                        packets_out.push(json!({
                            "kind": live.kind,
                            "pts_ms": live.pts_ms,
                            "payload_base64": base64::engine::general_purpose::STANDARD.encode(&live.payload),
                            "payload_bytes": live.payload.len(),
                        }));
                        if packets_out.len() >= expected_count {
                            break;
                        }
                    }
                }
            }
            break;
        }
    }

    if packets_out.len() < expected_count {
        return Err(format!(
            "RIST live-receive timed out: got {} of {} packets",
            packets_out.len(),
            expected_count
        ));
    }

    let stats = receiver.stats();
    Ok(json!({
        "action": "live-receive",
        "role": role.id(),
        "profile": cfg.profile.id(),
        "encryption": cfg.encryption.id(),
        "count": packets_out.len(),
        "packets": packets_out,
        "stats": stats.to_json(),
    }))
}

/// Unified CLI, RPC/MCP, and UI operation entrypoint for `transport_rist`.
pub fn operation(x: &Value) -> R<Value> {
    let action = x
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("inspect")
        .trim()
        .to_ascii_lowercase();
    let (cfg, parsed_url) = config_from_json(x)?;

    match action.as_str() {
        "send" => operation_send_file(x, cfg, parsed_url.as_ref()),
        "receive" | "listen" => operation_receive_file(x, &action, cfg, parsed_url.as_ref()),
        "live-send" => operation_live_send(x, cfg, parsed_url.as_ref()),
        "live-receive" => operation_live_receive(x, cfg, parsed_url.as_ref()),
        "inspect" | "probe" | "stats" => {
            let endpoint = parsed_url.as_ref().map(|u| {
                json!({
                    "host": u.host,
                    "port": u.port,
                    "stream_id": u.stream_id,
                    "role": u.role.map(RistRole::id),
                })
            });
            Ok(json!({
                "action": action,
                "protocol": "rist",
                "profiles_supported": ["simple", "main"],
                "encryptions_supported": ["none", "aes128", "aes256"],
                "tunnel_modes_supported": ["reduced_overhead", "ipv4_udp"],
                "nack_modes_supported": ["range", "bitmask", "both"],
                "endpoint": endpoint,
                "config": cfg.to_redacted_json(),
            }))
        }
        other => Err(format!(
            "unknown transport_rist action '{other}' (expected one of: {})",
            ACTIONS.join(", ")
        )),
    }
}
