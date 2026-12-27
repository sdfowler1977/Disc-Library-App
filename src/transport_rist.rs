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
//! 3. **GRE Tunneling & Main Profile Encryption (VSF TR-06-2:2026 §5, §7)** —
//!    single-port bidirectional GRE tunneling using the IEEE VSF EtherType
//!    (`0xCCE0`) with the 4-byte VSF Packet Header (`0x0000`/`0x0000` Reduced
//!    Overhead, `0x0000`/`0x8000` Keep-Alive, `0x0000`/`0x8001` Future Nonce),
//!    full IPv4/UDP-in-GRE (`0x0800`), backward-compatible reception of legacy
//!    TR-06-2:2021 EtherTypes (`0x88B6`/`0x88B5`), GRE header `RV` and `H`
//!    flags, random non-zero 32-bit Key/Nonce, PBKDF2-HMAC-SHA256 (default
//!    1,024 iterations) with raw 4-byte Key/Nonce salt, and FIPS-197
//!    AES-128-CTR / AES-256-CTR with 128-bit IV (`gre_seq_be || 0x00*12`).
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

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, ToSocketAddrs, UdpSocket};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use serde_json::{json, Value};

use crate::transport_srt::{pbkdf2_hmac_sha256, Aes};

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

/// Official IEEE VSF EtherType for VSF TR-06-2:2022–2026 GRE encapsulation (§5.2).
pub const GRE_PROTO_VSF: u16 = 0xCCE0;
/// Recommended GRE protocol type for VSF TR-06-2 Reduced-Overhead tunneling (`0xCCE0`).
pub const GRE_PROTO_RIST_REDUCED: u16 = GRE_PROTO_VSF;
/// Deprecated legacy GRE protocol type for TR-06-2:2020/2021 Reduced-Overhead (§5.3.2).
pub const GRE_PROTO_RIST_REDUCED_LEGACY: u16 = 0x88B6;
/// Deprecated legacy GRE protocol type for TR-06-2:2020/2021 Keep-Alive (§5.6.3).
pub const GRE_PROTO_RIST_KEEPALIVE_LEGACY: u16 = 0x88B5;
/// GRE protocol type for Full Datagram IPv4-in-GRE tunneling (§5.3.1, RFC 2784).
pub const GRE_PROTO_IPV4: u16 = 0x0800;

/// VSF Packet Header Protocol Type for RIST packets (§5.2).
pub const VSF_PROTO_RIST: u16 = 0x0000;
/// VSF Packet Header Subtype for RIST Main Profile Reduced-Overhead packets (§5.2, §5.3.2).
pub const VSF_SUBTYPE_REDUCED_OVERHEAD: u16 = 0x0000;
/// VSF Packet Header Subtype for RIST Main Profile Keep-Alive packets (§5.2, §5.6.3).
pub const VSF_SUBTYPE_KEEPALIVE: u16 = 0x8000;
/// VSF Packet Header Subtype for RIST Main Profile Future PSK Nonce Announcement (§5.2, §7.6).
pub const VSF_SUBTYPE_FUTURE_NONCE: u16 = 0x8001;

/// GRE header RIST Version (RV) value for TR-06-2:2022–2026 (`0b010`, §5.1).
pub const RIST_GRE_VERSION_2022: u8 = 0b010;
/// Default PBKDF2-HMAC-SHA256 iteration count mandated by VSF TR-06-2 §7.3.
pub const DEFAULT_PBKDF2_ITERATIONS: u32 = 1024;

/// VSF TR-06-2 §5.6.3 Keep-Alive capability flags (Figure 8, network byte order).
pub const KEEPALIVE_FLAG_DISCONNECT: u16 = 0x0080; // D bit (bit 8)
pub const KEEPALIVE_FLAG_RECONNECT: u16 = 0x0040; // T bit (bit 9)
pub const KEEPALIVE_FLAG_REDUCED_OVERHEAD: u16 = 0x0020; // V bit (bit 10)
pub const KEEPALIVE_FLAG_JSON: u16 = 0x0010; // J bit (bit 11)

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

    /// VSF TR-06-2 §5.1 GRE header H bit (`false` = AES-128, `true` = AES-256).
    pub fn gre_h_bit(self) -> bool {
        matches!(self, Self::Aes256)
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

/// Main Profile GRE tunnel encapsulation format (VSF TR-06-2 §5.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TunnelMode {
    /// Reduced-Overhead GRE (`0xCCE0` + VSF Packet Header + 4-byte virtual src/dst ports).
    ReducedOverhead,
    /// Full Datagram IPv4/UDP-in-GRE (`0x0800`) encapsulation.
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
    /// PBKDF2-HMAC-SHA256 iteration count for key derivation (default 1024 per TR-06-2 §7.3).
    pub pbkdf2_iterations: u32,
    /// Rotate encryption key nonce every N packets (0 = only on 32-bit GRE sequence wrap).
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
            pbkdf2_iterations: DEFAULT_PBKDF2_ITERATIONS,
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
    /// Link quality percentage (`0.0..=100.0`) computed from delivered vs. lost packets.
    /// Returns `None` when no packets have been observed (truthful unknown state).
    pub fn quality_percent(&self) -> Option<f64> {
        let total = self.packets_received.saturating_add(self.late_dropped_packets);
        if total == 0 {
            return None;
        }
        let delivered = self.packets_received.saturating_sub(self.duplicate_packets);
        Some(((delivered as f64 / total as f64) * 100.0).clamp(0.0, 100.0))
    }

    pub fn to_json(&self) -> Value {
        let quality = self
            .quality_percent()
            .map(|q| (q * 100.0).round() / 100.0);
        let quality_status = if quality.is_some() {
            "measured"
        } else {
            "unknown"
        };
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
            "quality_percent": quality,
            "quality_status": quality_status,
        })
    }
}

/// Live in-process RIST session telemetry registry so `action="stats"` reports
/// real active and completed transport measurements rather than static config echoes.
#[derive(Clone, Debug)]
struct RistSessionRecord {
    id: u64,
    direction: &'static str,
    profile: RistProfile,
    role: RistRole,
    encryption: RistEncryption,
    tunnel_mode: TunnelMode,
    local_addr: String,
    peer_addr: Option<String>,
    active: bool,
    stats: RistStats,
}

impl RistSessionRecord {
    fn to_json(&self) -> Value {
        json!({
            "session_id": self.id,
            "direction": self.direction,
            "profile": self.profile.id(),
            "role": self.role.id(),
            "encryption": self.encryption.id(),
            "tunnel_mode": self.tunnel_mode.id(),
            "local_addr": self.local_addr,
            "peer_addr": self.peer_addr,
            "active": self.active,
            "stats": self.stats.to_json(),
        })
    }
}

#[derive(Default)]
struct RistSessionRegistry {
    next_id: u64,
    sessions: Vec<RistSessionRecord>,
}

const MAX_COMPLETED_SESSION_HISTORY: usize = 64;

fn session_registry() -> &'static Mutex<RistSessionRegistry> {
    static REGISTRY: OnceLock<Mutex<RistSessionRegistry>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(RistSessionRegistry::default()))
}

fn register_rist_session(
    direction: &'static str,
    cfg: &RistConfig,
    role: RistRole,
    local_addr: SocketAddr,
    peer_addr: Option<SocketAddr>,
) -> u64 {
    let Ok(mut reg) = session_registry().lock() else {
        return 0;
    };
    reg.next_id = reg.next_id.saturating_add(1);
    let id = reg.next_id;
    reg.sessions.push(RistSessionRecord {
        id,
        direction,
        profile: cfg.profile,
        role,
        encryption: cfg.encryption,
        tunnel_mode: cfg.tunnel_mode,
        local_addr: local_addr.to_string(),
        peer_addr: peer_addr.map(|p| p.to_string()),
        active: true,
        stats: RistStats::default(),
    });
    id
}

fn update_rist_session(id: u64, peer_addr: Option<SocketAddr>, stats: RistStats, active: bool) {
    if id == 0 {
        return;
    }
    let Ok(mut reg) = session_registry().lock() else {
        return;
    };
    if let Some(rec) = reg.sessions.iter_mut().find(|r| r.id == id) {
        if let Some(p) = peer_addr {
            rec.peer_addr = Some(p.to_string());
        }
        rec.stats = stats;
        rec.active = active;
    }
    // Bound completed session history while retaining all active sessions.
    let completed = reg.sessions.iter().filter(|r| !r.active).count();
    if completed > MAX_COMPLETED_SESSION_HISTORY {
        let mut to_drop = completed - MAX_COMPLETED_SESSION_HISTORY;
        reg.sessions.retain(|r| {
            if !r.active && to_drop > 0 {
                to_drop -= 1;
                false
            } else {
                true
            }
        });
    }
}

fn aggregate_stats(records: &[&RistSessionRecord]) -> RistStats {
    let mut total = RistStats::default();
    let mut rtt_sum = 0.0;
    let mut rtt_count = 0u64;
    let mut jitter_sum = 0.0;
    let mut jitter_count = 0u64;
    for rec in records {
        let s = &rec.stats;
        total.packets_sent = total.packets_sent.saturating_add(s.packets_sent);
        total.bytes_sent = total.bytes_sent.saturating_add(s.bytes_sent);
        total.packets_received = total.packets_received.saturating_add(s.packets_received);
        total.bytes_received = total.bytes_received.saturating_add(s.bytes_received);
        total.retransmitted_packets = total
            .retransmitted_packets
            .saturating_add(s.retransmitted_packets);
        total.recovered_packets = total.recovered_packets.saturating_add(s.recovered_packets);
        total.nacks_sent = total.nacks_sent.saturating_add(s.nacks_sent);
        total.nacks_received = total.nacks_received.saturating_add(s.nacks_received);
        total.rtx_not_found = total.rtx_not_found.saturating_add(s.rtx_not_found);
        total.late_dropped_packets = total
            .late_dropped_packets
            .saturating_add(s.late_dropped_packets);
        total.duplicate_packets = total.duplicate_packets.saturating_add(s.duplicate_packets);
        total.out_of_order_packets = total
            .out_of_order_packets
            .saturating_add(s.out_of_order_packets);
        total.rtcp_sent = total.rtcp_sent.saturating_add(s.rtcp_sent);
        total.rtcp_received = total.rtcp_received.saturating_add(s.rtcp_received);
        total.keepalives_sent = total.keepalives_sent.saturating_add(s.keepalives_sent);
        total.keepalives_received = total
            .keepalives_received
            .saturating_add(s.keepalives_received);
        total.auth_failures = total.auth_failures.saturating_add(s.auth_failures);
        total.key_rotations = total.key_rotations.saturating_add(s.key_rotations);
        if s.rtt_ms > 0.0 {
            rtt_sum += s.rtt_ms;
            rtt_count += 1;
        }
        if s.jitter_ms > 0.0 {
            jitter_sum += s.jitter_ms;
            jitter_count += 1;
        }
    }
    if rtt_count > 0 {
        total.rtt_ms = rtt_sum / rtt_count as f64;
    }
    if jitter_count > 0 {
        total.jitter_ms = jitter_sum / jitter_count as f64;
    }
    total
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

fn random_nonzero_u32() -> R<u32> {
    loop {
        let v = random_u32()?;
        if v != 0 {
            return Ok(v);
        }
    }
}

fn random_local_mac() -> R<[u8; 6]> {
    let mut mac = [0u8; 6];
    getrandom::fill(&mut mac).map_err(|e| format!("random bytes: {e}"))?;
    // Locally administered unicast MAC (RFC 7042 / TR-06-2 §5.6.3); never leaks host MAC.
    mac[0] = (mac[0] & 0xFE) | 0x02;
    Ok(mac)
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
// 3. GRE Tunneling & Main Profile Encryption (VSF TR-06-2:2026 §5, §7)
// ---------------------------------------------------------------------------

/// Derive a VSF TR-06-2 §7.3 PSK AES-128 or AES-256 key via PBKDF2-HMAC-SHA256
/// using the 32-bit big-endian GRE Key/Nonce as the 4-byte salt (default 1,024 iterations).
pub fn derive_psk_key(
    passphrase: &[u8],
    nonce: u32,
    iterations: u32,
    mode: RistEncryption,
) -> R<Vec<u8>> {
    if mode == RistEncryption::None {
        return Err("cannot derive PSK key when encryption mode is none".into());
    }
    if passphrase.is_empty() {
        return Err("RIST PSK key derivation requires a non-empty passphrase".into());
    }
    if nonce == 0 {
        return Err("RIST PSK Key/Nonce must be non-zero per VSF TR-06-2 §7.2".into());
    }
    if iterations == 0 {
        return Err("RIST PBKDF2 iterations must be greater than zero".into());
    }
    pbkdf2_hmac_sha256(passphrase, &nonce.to_be_bytes(), iterations, mode.key_len())
}

/// Encrypt or decrypt bytes with VSF TR-06-2 §7.2 / §7.3 AES-CTR using a
/// 128-bit IV consisting of the 32-bit big-endian GRE Sequence Number in the
/// most significant 4 bytes followed by 12 zero bytes (incremented as a
/// 128-bit big-endian counter per 16-byte block).
pub fn aes_ctr_transform(key: &[u8], gre_seq: u32, input: &[u8]) -> R<Vec<u8>> {
    let aes = Aes::new(key)?;
    Ok(aes_ctr_xor_with_aes(&aes, gre_seq, input))
}

fn aes_ctr_xor_with_aes(aes: &Aes, gre_seq: u32, input: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; input.len()];
    let initial_counter: u128 = u128::from(gre_seq) << 96;
    let mut block_index: u128 = 0;
    let mut offset = 0usize;
    while offset < input.len() {
        let mut block = initial_counter.wrapping_add(block_index).to_be_bytes();
        aes.encrypt_block(&mut block);
        let n = (input.len() - offset).min(16);
        for i in 0..n {
            out[offset + i] = input[offset + i] ^ block[i];
        }
        offset += n;
        block_index = block_index.wrapping_add(1);
    }
    out
}

/// RFC 2784 / RFC 2890 / VSF TR-06-2:2026 §5.1 GRE header.
///
/// Flags word (16 bits, network byte order, MSB = bit 0):
/// - bit 0 (`0x8000`): C (Checksum Present)
/// - bit 2 (`0x2000`): K (Key/Nonce Present)
/// - bit 3 (`0x1000`): S (Sequence Number Present)
/// - bit 9 (`0x0040`): H (AES key size when RV >= 1 and PSK active: 0=AES-128, 1=AES-256)
/// - bits 10..12 (`0x0038`): RV (RIST Version: 0=2020, 1=2021, 2=2022–2026)
/// - bits 13..15 (`0x0007`): Ver (0)
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GreHeader {
    pub checksum: Option<u16>,
    pub key: Option<u32>,
    pub sequence: Option<u32>,
    pub key_size_256: bool,
    pub rist_version: u8,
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
        if self.key_size_256 && self.key.is_some() && self.rist_version >= 1 {
            flags |= 0x0040;
        }
        flags |= (u16::from(self.rist_version) & 0x07) << 3;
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
        let rist_version = ((flags >> 3) & 0x07) as u8;
        // VSF TR-06-2 §5.1: RV=101, 110, 111 are unknown formats and shall be discarded.
        if rist_version >= 5 {
            return Err(format!(
                "unsupported RIST GRE version RV={rist_version} (must be 0..=4)"
            ));
        }
        let protocol_type = be_u16(&bytes[2..4]);
        // VSF TR-06-2 §5.2: Senders shall not set RV=000 or RV=001 when Protocol Type=0xCCE0.
        if protocol_type == GRE_PROTO_VSF && rist_version < 2 {
            return Err(format!(
                "invalid RIST GRE version RV={rist_version} for VSF EtherType 0xCCE0"
            ));
        }
        let key_size_256 = ((flags & 0x0040) != 0) && rist_version >= 1;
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
                key_size_256,
                rist_version,
                protocol_type,
            },
            offset,
        ))
    }
}

/// Pure-Rust VSF TR-06-2:2026 §7 Main Profile PSK AES-128-CTR / AES-256-CTR cipher
/// using PBKDF2-HMAC-SHA256 (default 1,024 iterations, 4-byte Key/Nonce salt),
/// GRE header H-bit key-size signaling, and 128-bit IV (`gre_seq_be || 0x00*12`).
pub struct RistTunnelCipher {
    mode: RistEncryption,
    passphrase: String,
    iterations: u32,
    current_nonce: u32,
    current_aes: Option<Aes>,
    cached_peer_keys: BTreeMap<u32, Aes>,
}

impl RistTunnelCipher {
    pub fn new(mode: RistEncryption, passphrase: &str, iterations: u32) -> R<Self> {
        if mode == RistEncryption::None {
            return Ok(Self {
                mode,
                passphrase: String::new(),
                iterations,
                current_nonce: 0,
                current_aes: None,
                cached_peer_keys: BTreeMap::new(),
            });
        }
        if passphrase.is_empty() {
            return Err("RIST tunnel cipher requires a non-empty passphrase".into());
        }
        let nonce = random_nonzero_u32()?;
        let mut cipher = Self {
            mode,
            passphrase: passphrase.to_string(),
            iterations: iterations.max(1),
            current_nonce: 0,
            current_aes: None,
            cached_peer_keys: BTreeMap::new(),
        };
        cipher.set_send_nonce(nonce)?;
        Ok(cipher)
    }

    pub fn is_encrypted(&self) -> bool {
        self.mode != RistEncryption::None
    }

    pub fn mode(&self) -> RistEncryption {
        self.mode
    }

    pub fn current_gre_key(&self) -> u32 {
        self.current_nonce
    }

    fn derive_aes(&self, gre_nonce: u32) -> R<Aes> {
        let key_bytes = derive_psk_key(
            self.passphrase.as_bytes(),
            gre_nonce,
            self.iterations,
            self.mode,
        )?;
        Aes::new(&key_bytes)
    }

    fn set_send_nonce(&mut self, nonce: u32) -> R<()> {
        if nonce == 0 {
            return Err("RIST PSK Key/Nonce must be non-zero".into());
        }
        let aes = self.derive_aes(nonce)?;
        self.current_nonce = nonce;
        self.current_aes = Some(aes);
        Ok(())
    }

    /// Pre-derive and cache an AES key for an announced future PSK nonce (§7.6).
    pub fn precache_nonce(&mut self, future_nonce: u32) -> R<()> {
        if !self.is_encrypted() || future_nonce == 0 || self.cached_peer_keys.contains_key(&future_nonce) {
            return Ok(());
        }
        if self.cached_peer_keys.len() >= 8 {
            if let Some(&oldest) = self.cached_peer_keys.keys().next() {
                self.cached_peer_keys.remove(&oldest);
            }
        }
        let aes = self.derive_aes(future_nonce)?;
        self.cached_peer_keys.insert(future_nonce, aes);
        Ok(())
    }

    /// Rotate the sending key to a fresh random non-zero 32-bit Key/Nonce (§7.2).
    pub fn rotate_key(&mut self) -> R<()> {
        if !self.is_encrypted() {
            return Ok(());
        }
        let mut next_nonce = random_nonzero_u32()?;
        if next_nonce == self.current_nonce {
            next_nonce = next_nonce.wrapping_add(1).max(1);
        }
        self.set_send_nonce(next_nonce)
    }

    /// Encrypt a Main Profile GRE payload under `(current_nonce, gre_seq)`.
    pub fn encrypt(&self, gre_seq: u32, plaintext: &[u8]) -> R<Vec<u8>> {
        let Some(ref aes) = self.current_aes else {
            return Ok(plaintext.to_vec());
        };
        Ok(aes_ctr_xor_with_aes(aes, gre_seq, plaintext))
    }

    /// Decrypt a received Main Profile GRE payload per VSF TR-06-2:2026 §7.2–§7.3.
    pub fn decrypt(
        &mut self,
        rist_version: u8,
        key_size_256: bool,
        gre_nonce: u32,
        gre_seq: u32,
        payload: &[u8],
    ) -> R<Vec<u8>> {
        if !self.is_encrypted() {
            return Err("received encrypted RIST tunnel packet on unencrypted receiver".into());
        }
        if gre_nonce == 0 {
            return Err("RIST PSK packet has zero Key/Nonce".into());
        }
        // VSF TR-06-2 §7.2: RV=000 uses insecure TR-06-2:2020 LSB IV and must be rejected by default.
        if rist_version == 0 {
            return Err(
                "rejected legacy TR-06-2:2020 (RV=0) PSK packet with insecure LSB IV".into(),
            );
        }
        if key_size_256 != self.mode.gre_h_bit() {
            return Err(format!(
                "RIST encryption key size mismatch (local {}, peer H={})",
                self.mode.id(),
                u8::from(key_size_256)
            ));
        }
        if !self.cached_peer_keys.contains_key(&gre_nonce) {
            if self.cached_peer_keys.len() >= 8 {
                if let Some(&oldest) = self.cached_peer_keys.keys().next() {
                    self.cached_peer_keys.remove(&oldest);
                }
            }
            let aes = self.derive_aes(gre_nonce)?;
            self.cached_peer_keys.insert(gre_nonce, aes);
        }
        let aes = self
            .cached_peer_keys
            .get(&gre_nonce)
            .ok_or("RIST tunnel key cache missing")?;
        Ok(aes_ctr_xor_with_aes(aes, gre_seq, payload))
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
        mac: [u8; 6],
        flags: u16,
        payload: Vec<u8>,
    },
    FutureNonce {
        nonce: u32,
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

/// VSF TR-06-2:2026 Main Profile GRE tunnel codec (`0xCCE0` + VSF Packet Header
/// Reduced-Overhead / Keep-Alive / Future Nonce, Full Datagram IPv4/UDP `0x0800`,
/// and backward-compatible reception of legacy `0x88B6` / `0x88B5`).
pub struct GreTunnel {
    mode: TunnelMode,
    virt_src_port: u16,
    virt_dst_port: u16,
    device_mac: [u8; 6],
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
        )?;
        let device_mac = random_local_mac()?;
        Ok(Self {
            mode: config.tunnel_mode,
            virt_src_port: config.virt_src_port,
            virt_dst_port: config.virt_dst_port,
            device_mac,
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

    pub fn device_mac(&self) -> [u8; 6] {
        self.device_mac
    }

    fn next_sequence_and_maybe_rotate(&mut self) -> R<u32> {
        let gre_seq = self.next_gre_seq;
        self.next_gre_seq = self.next_gre_seq.wrapping_add(1);
        if self.cipher.is_encrypted() {
            // VSF TR-06-2 §7.2: generate a fresh nonce at least every time GRE seq wraps to 0.
            let wrapped = gre_seq == 0;
            let count_triggered = if self.key_rotation_packets > 0 {
                self.packets_since_rotation += 1;
                if self.packets_since_rotation >= self.key_rotation_packets {
                    self.packets_since_rotation = 0;
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if wrapped || count_triggered {
                self.cipher.rotate_key()?;
                self.rotations += 1;
            }
        }
        Ok(gre_seq)
    }

    fn finish_gre_packet(&mut self, proto_type: u16, plain_body: Vec<u8>) -> R<Vec<u8>> {
        let gre_seq = self.next_sequence_and_maybe_rotate()?;
        let encrypted = self.cipher.is_encrypted();
        let header = GreHeader {
            checksum: None,
            key: encrypted.then_some(self.cipher.current_gre_key()),
            sequence: Some(gre_seq),
            key_size_256: self.cipher.mode().gre_h_bit(),
            rist_version: RIST_GRE_VERSION_2022,
            protocol_type: proto_type,
        };
        let hdr_bytes = header.encode();
        let payload_bytes = if encrypted {
            self.cipher.encrypt(gre_seq, &plain_body)?
        } else {
            plain_body
        };
        let mut out = Vec::with_capacity(hdr_bytes.len() + payload_bytes.len());
        out.extend_from_slice(&hdr_bytes);
        out.extend_from_slice(&payload_bytes);
        Ok(out)
    }

    /// Wrap an RTP or RTCP packet in a VSF TR-06-2:2026 Main Profile GRE datagram.
    pub fn wrap(&mut self, virt_src_port: u16, virt_dst_port: u16, inner: &[u8]) -> R<Vec<u8>> {
        let (proto_type, plain_body) = match self.mode {
            TunnelMode::ReducedOverhead => {
                // VSF TR-06-2 §5.2 & §5.3.2: EtherType 0xCCE0 + 4-byte VSF Packet Header
                // (VSF Protocol Type=0x0000, Subtype=0x0000) + 4-byte Reduced UDP Header + payload.
                let mut body = Vec::with_capacity(8 + inner.len());
                body.extend_from_slice(&VSF_PROTO_RIST.to_be_bytes());
                body.extend_from_slice(&VSF_SUBTYPE_REDUCED_OVERHEAD.to_be_bytes());
                body.extend_from_slice(&virt_src_port.to_be_bytes());
                body.extend_from_slice(&virt_dst_port.to_be_bytes());
                body.extend_from_slice(inner);
                (GRE_PROTO_VSF, body)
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
        self.finish_gre_packet(proto_type, plain_body)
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

    /// Wrap a VSF TR-06-2 §5.6.3 Keep-Alive packet using EtherType `0xCCE0`,
    /// VSF Packet Header (`0x0000` / `0x8000`), 48-bit MAC, 16-bit capability flags,
    /// and optional JSON payload.
    pub fn wrap_keepalive(&mut self, json_payload: &[u8]) -> R<Vec<u8>> {
        let mut flags = KEEPALIVE_FLAG_REDUCED_OVERHEAD;
        if !json_payload.is_empty() {
            flags |= KEEPALIVE_FLAG_JSON;
        }
        let mut body = Vec::with_capacity(12 + json_payload.len());
        body.extend_from_slice(&VSF_PROTO_RIST.to_be_bytes());
        body.extend_from_slice(&VSF_SUBTYPE_KEEPALIVE.to_be_bytes());
        body.extend_from_slice(&self.device_mac);
        body.extend_from_slice(&flags.to_be_bytes());
        body.extend_from_slice(json_payload);
        self.finish_gre_packet(GRE_PROTO_VSF, body)
    }

    /// Wrap a VSF TR-06-2 §7.6 Future PSK Nonce Announcement packet (`0xCCE0`, subtype `0x8001`).
    pub fn wrap_future_nonce(&mut self, future_nonce: u32) -> R<Vec<u8>> {
        if future_nonce == 0 {
            return Err("future PSK nonce must be non-zero".into());
        }
        let mut body = Vec::with_capacity(8);
        body.extend_from_slice(&VSF_PROTO_RIST.to_be_bytes());
        body.extend_from_slice(&VSF_SUBTYPE_FUTURE_NONCE.to_be_bytes());
        body.extend_from_slice(&future_nonce.to_be_bytes());
        self.finish_gre_packet(GRE_PROTO_VSF, body)
    }

    /// Unwrap a received Main Profile GRE datagram, decrypting if PSK is active.
    pub fn unwrap(&mut self, datagram: &[u8]) -> R<TunnelPayload> {
        let (header, hdr_len) = GreHeader::decode(datagram)?;
        let raw_payload = &datagram[hdr_len..];
        let has_nonzero_key = header.key.is_some_and(|k| k != 0);
        let plain = match (has_nonzero_key, self.cipher.is_encrypted()) {
            (true, true) => {
                let gre_nonce = header.key.expect("checked non-zero key");
                let seq = header
                    .sequence
                    .ok_or("encrypted GRE packet missing sequence number")?;
                self.cipher.decrypt(
                    header.rist_version,
                    header.key_size_256,
                    gre_nonce,
                    seq,
                    raw_payload,
                )?
            }
            (false, true) => {
                return Err("unencrypted GRE packet received on encrypted RIST receiver".into());
            }
            (true, false) => {
                return Err("encrypted GRE packet received on unencrypted RIST receiver".into());
            }
            (false, false) => raw_payload.to_vec(),
        };

        let (v_src, v_dst, inner) = match header.protocol_type {
            GRE_PROTO_VSF => {
                if plain.len() < 4 {
                    return Err("VSF GRE payload shorter than 4-byte VSF Packet Header".into());
                }
                let vsf_proto = be_u16(&plain[0..2]);
                let vsf_subtype = be_u16(&plain[2..4]);
                if vsf_proto != VSF_PROTO_RIST {
                    return Err(format!(
                        "unsupported VSF Protocol Type 0x{vsf_proto:04X} (expected 0x0000)"
                    ));
                }
                match vsf_subtype {
                    VSF_SUBTYPE_REDUCED_OVERHEAD => {
                        if plain.len() < 8 {
                            return Err(
                                "VSF Reduced-Overhead payload shorter than VSF + Reduced UDP headers"
                                    .into(),
                            );
                        }
                        (be_u16(&plain[4..6]), be_u16(&plain[6..8]), plain[8..].to_vec())
                    }
                    VSF_SUBTYPE_KEEPALIVE => {
                        if plain.len() < 12 {
                            return Err("VSF Keep-Alive payload shorter than 12 bytes".into());
                        }
                        let mut mac = [0u8; 6];
                        mac.copy_from_slice(&plain[4..10]);
                        let flags = be_u16(&plain[10..12]);
                        let payload = plain[12..].to_vec();
                        if (flags & KEEPALIVE_FLAG_JSON) != 0 && !payload.is_empty() {
                            serde_json::from_slice::<Value>(&payload)
                                .map_err(|_| "VSF Keep-Alive JSON payload invalid")?;
                        }
                        return Ok(TunnelPayload::Keepalive {
                            mac,
                            flags,
                            payload,
                        });
                    }
                    VSF_SUBTYPE_FUTURE_NONCE => {
                        if plain.len() < 8 {
                            return Err("VSF Future Nonce payload shorter than 8 bytes".into());
                        }
                        let nonce = be_u32(&plain[4..8]);
                        if nonce == 0 {
                            return Err("VSF Future Nonce value must be non-zero".into());
                        }
                        self.cipher.precache_nonce(nonce)?;
                        return Ok(TunnelPayload::FutureNonce { nonce });
                    }
                    other => {
                        return Err(format!("unsupported VSF RIST subtype 0x{other:04X}"));
                    }
                }
            }
            GRE_PROTO_RIST_REDUCED_LEGACY => {
                // Backward-compatible reception of TR-06-2:2020/2021 Reduced Overhead (0x88B6).
                if plain.len() < 4 {
                    return Err("legacy Reduced-Overhead GRE payload shorter than 4 bytes".into());
                }
                (be_u16(&plain[0..2]), be_u16(&plain[2..4]), plain[4..].to_vec())
            }
            GRE_PROTO_RIST_KEEPALIVE_LEGACY => {
                // Backward-compatible reception of TR-06-2:2020/2021 Keep-Alive (0x88B5).
                if plain.len() < 8 {
                    return Err("legacy Keep-Alive GRE payload shorter than 8 bytes".into());
                }
                let mut mac = [0u8; 6];
                mac.copy_from_slice(&plain[0..6]);
                let flags = be_u16(&plain[6..8]);
                let payload = plain[8..].to_vec();
                if (flags & KEEPALIVE_FLAG_JSON) != 0 && !payload.is_empty() {
                    serde_json::from_slice::<Value>(&payload)
                        .map_err(|_| "legacy Keep-Alive JSON payload invalid")?;
                }
                return Ok(TunnelPayload::Keepalive {
                    mac,
                    flags,
                    payload,
                });
            }
            GRE_PROTO_IPV4 => {
                if plain.len() < 28 {
                    return Err("IPv4-in-GRE payload shorter than IPv4+UDP headers".into());
                }
                let version = plain[0] >> 4;
                if version != 4 {
                    return Err(format!("IPv4-in-GRE invalid IP version {version}"));
                }
                let ihl = ((plain[0] & 0x0F) as usize) * 4;
                if ihl < 20 || plain.len() < ihl + 8 {
                    return Err("IPv4-in-GRE invalid IHL or truncated UDP header".into());
                }
                if ipv4_header_checksum(&plain[..ihl]) != 0 {
                    return Err("IPv4-in-GRE header checksum failed".into());
                }
                let ip_total_len = be_u16(&plain[2..4]) as usize;
                if ip_total_len < ihl + 8 || ip_total_len > plain.len() {
                    return Err("IPv4-in-GRE invalid IP total length".into());
                }
                if plain[9] != 17 {
                    return Err(format!("IPv4-in-GRE unsupported IP protocol {}", plain[9]));
                }
                let udp_off = ihl;
                let v_src = be_u16(&plain[udp_off..udp_off + 2]);
                let v_dst = be_u16(&plain[udp_off + 2..udp_off + 4]);
                let udp_len = be_u16(&plain[udp_off + 4..udp_off + 6]) as usize;
                if udp_len < 8 || udp_off + udp_len > ip_total_len {
                    return Err("IPv4-in-GRE invalid UDP length".into());
                }
                (v_src, v_dst, plain[udp_off + 8..udp_off + udp_len].to_vec())
            }
            other => {
                return Err(format!("unsupported GRE protocol type 0x{other:04X}"));
            }
        };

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
    session_id: u64,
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
}

impl Drop for RistSender {
    fn drop(&mut self) {
        update_rist_session(self.session_id, self.peer_rtp, self.stats(), false);
    }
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

        let local = rtp_socket
            .local_addr()
            .map_err(|e| format!("local addr: {e}"))?;
        let session_id = register_rist_session("send", &config, role, local, peer);
        let ssrc = random_u32()? & !1; // Even SSRC for original packets (TR-06-1)
        let origin = Instant::now();
        let history_cap = config.reorder_window_packets.saturating_mul(2);
        let mut sender = Self {
            session_id,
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
        sender.sync_session_telemetry();
        Ok(sender)
    }

    fn sync_session_telemetry(&self) {
        update_rist_session(self.session_id, self.peer_rtp, self.stats(), true);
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

        let written = self.transmit_rtp(&rtp)?;
        self.stats.packets_sent += 1;
        self.stats.bytes_sent += written as u64;

        self.maybe_send_periodic_rtcp(now_us, timestamp_90khz)?;
        self.sync_session_telemetry();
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

    /// Send a VSF TR-06-2 §5.6.3 Main Profile GRE tunnel Keep-Alive message.
    pub fn send_keepalive(&mut self) -> R<usize> {
        if self.config.profile != RistProfile::Main {
            return Ok(0);
        }
        let Some(peer) = self.peer_rtp else {
            return Ok(0);
        };
        let wire = self
            .tunnel
            .as_mut()
            .ok_or("Main profile tunnel missing")?
            .wrap_keepalive(br#"{"routing":false}"#)?;
        let n = send_udp_nonblocking(&self.rtp_socket, &wire, peer)?;
        self.stats.keepalives_sent += 1;
        self.last_keepalive_us = monotonic_us(self.origin);
        self.sync_session_telemetry();
        Ok(n)
    }

    /// Send a compound RTCP Echo Request (`[SR, SDES, EchoRequest]`) to measure
    /// live peer reachability and round-trip latency.
    pub fn send_echo_request(&mut self) -> R<usize> {
        let (ntp_sec, ntp_frac) = ntp_now();
        let compound = vec![
            RtcpPacket::SenderReport {
                ssrc: self.ssrc,
                ntp_sec,
                ntp_frac,
                rtp_timestamp: rtp_timestamp_90khz(monotonic_us(self.origin)),
                packet_count: self.stats.packets_sent as u32,
                octet_count: self.stats.bytes_sent as u32,
                reports: Vec::new(),
            },
            RtcpPacket::Sdes {
                chunks: vec![(self.ssrc, self.config.cname.clone())],
            },
            RtcpPacket::EchoRequest {
                sender_ssrc: self.ssrc,
                ntp_sec,
                ntp_frac,
            },
        ];
        let written = self.transmit_rtcp(&compound)?;
        self.sync_session_telemetry();
        Ok(written)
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
                                let learned = self.role == RistRole::Listener || self.peer_rtp.is_none();
                                if learned {
                                    self.peer_rtp = Some(from);
                                    self.peer_rtcp = Some(from);
                                }
                                self.last_peer_activity_us = now_us;
                                self.stats.keepalives_received += 1;
                                if learned || self.stats.keepalives_sent == 0 {
                                    let _ = self.send_keepalive();
                                }
                            }
                            Ok(TunnelPayload::FutureNonce { .. }) => {
                                if self.role == RistRole::Listener || self.peer_rtp.is_none() {
                                    self.peer_rtp = Some(from);
                                    self.peer_rtcp = Some(from);
                                }
                                self.last_peer_activity_us = now_us;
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
        self.sync_session_telemetry();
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
    session_id: u64,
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

impl Drop for RistReceiver {
    fn drop(&mut self) {
        update_rist_session(self.session_id, self.peer_rtp, self.stats(), false);
    }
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

        let local = rtp_socket
            .local_addr()
            .map_err(|e| format!("local addr: {e}"))?;
        let session_id = register_rist_session("receive", &config, role, local, peer);
        let local_ssrc = random_u32()? & !1;
        let mut receiver = Self {
            session_id,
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
        receiver.sync_session_telemetry();
        Ok(receiver)
    }

    fn sync_session_telemetry(&self) {
        update_rist_session(self.session_id, self.peer_rtp, self.stats(), true);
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

    /// Send a VSF TR-06-2 §5.6.3 Main Profile GRE Keep-Alive message.
    pub fn send_keepalive(&mut self) -> R<usize> {
        if self.config.profile != RistProfile::Main {
            return Ok(0);
        }
        let Some(peer) = self.peer_rtp else {
            return Ok(0);
        };
        let wire = self
            .tunnel
            .as_mut()
            .ok_or("Main profile tunnel missing")?
            .wrap_keepalive(br#"{"routing":false}"#)?;
        let n = send_udp_nonblocking(&self.rtp_socket, &wire, peer)?;
        self.stats.keepalives_sent += 1;
        self.last_keepalive_us = monotonic_us(self.origin);
        self.sync_session_telemetry();
        Ok(n)
    }

    /// Send a compound RTCP Echo Request (`[RR, SDES, EchoRequest]`) to measure
    /// live peer reachability and round-trip latency.
    pub fn send_echo_request(&mut self) -> R<usize> {
        let now_us = monotonic_us(self.origin);
        let (ntp_sec, ntp_frac) = ntp_now();
        let compound = vec![
            self.build_rr(now_us),
            self.build_sdes(),
            RtcpPacket::EchoRequest {
                sender_ssrc: self.local_ssrc,
                ntp_sec,
                ntp_frac,
            },
        ];
        let written = self.transmit_rtcp(&compound)?;
        self.sync_session_telemetry();
        Ok(written)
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
                                if let Ok(rtp) = RtpPacket::decode(&data) {
                                    if self.role == RistRole::Listener || self.peer_rtp.is_none() {
                                        self.peer_rtp = Some(from);
                                        self.peer_rtcp = Some(from);
                                    }
                                    self.remote_ssrc = rtp.original_ssrc();
                                    self.stats.packets_received += 1;
                                    self.stats.bytes_received += n as u64;
                                    self.jitter.push(rtp, now_us);
                                } else {
                                    self.stats.auth_failures += 1;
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
                                let learned =
                                    self.role == RistRole::Listener || self.peer_rtp.is_none();
                                if learned {
                                    self.peer_rtp = Some(from);
                                    self.peer_rtcp = Some(from);
                                }
                                self.stats.keepalives_received += 1;
                                // VSF TR-06-2 §5.6.2: server begins sending keep-alives on first client keep-alive.
                                if learned || self.stats.keepalives_sent == 0 {
                                    let _ = self.send_keepalive();
                                }
                            }
                            Ok(TunnelPayload::FutureNonce { .. }) => {
                                if self.role == RistRole::Listener || self.peer_rtp.is_none() {
                                    self.peer_rtp = Some(from);
                                    self.peer_rtcp = Some(from);
                                }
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
        self.sync_session_telemetry();
        Ok(())
    }

    fn handle_rtcp_bytes(&mut self, data: &[u8], now_us: u64) -> R<()> {
        let Ok(packets) = decode_compound_rtcp(data) else {
            self.stats.auth_failures += 1;
            return Ok(());
        };
        self.stats.rtcp_received += 1;
        let mut echo_replies = Vec::new();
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
                RtcpPacket::EchoRequest {
                    ntp_sec, ntp_frac, ..
                } => {
                    echo_replies.push(RtcpPacket::EchoResponse {
                        sender_ssrc: self.local_ssrc,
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
                _ => {}
            }
        }
        if !echo_replies.is_empty() && self.peer_rtcp.is_some() {
            let mut compound = vec![self.build_rr(now_us), self.build_sdes()];
            compound.extend(echo_replies);
            let _ = self.transmit_rtcp(&compound);
        }
        self.sync_session_telemetry();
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

fn config_from_json(x: &Value, require_passphrase: bool) -> R<(RistConfig, Option<RistUrl>)> {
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

    if require_passphrase {
        cfg.validate()?;
    } else if cfg.encryption != RistEncryption::None && cfg.passphrase.is_empty() {
        let mut check = cfg.clone();
        check.encryption = RistEncryption::None;
        check.validate()?;
    } else {
        cfg.validate()?;
    }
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

struct StagingFileGuard {
    path: PathBuf,
    committed: bool,
}

impl StagingFileGuard {
    fn new(path: PathBuf) -> Self {
        Self {
            path,
            committed: false,
        }
    }

    fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for StagingFileGuard {
    fn drop(&mut self) {
        if !self.committed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn create_staging_file(output_path: &Path) -> R<(File, PathBuf)> {
    let parent = output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)
        .map_err(|e| format!("create output dir {}: {e}", parent.display()))?;
    let stem = output_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("rist-output");
    let pid = std::process::id();
    for attempt in 0..16u32 {
        let nonce = random_u32().unwrap_or(attempt);
        let candidate = parent.join(format!(".{stem}.rist-{pid}-{nonce:08x}.part"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((file, candidate)),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(format!(
                    "create RIST staging file {}: {e}",
                    candidate.display()
                ))
            }
        }
    }
    Err("could not allocate unique RIST staging file".into())
}

struct StreamedFileSink {
    file: File,
    declared_len: Option<u64>,
    received_end: bool,
    end_seen_at: Option<Instant>,
    next_seq: u64,
    written_bytes: u64,
    written_chunks: u64,
    pending: BTreeMap<u64, Vec<u8>>,
    pending_bytes: u64,
    max_pending_chunks: usize,
}

impl StreamedFileSink {
    fn new(file: File, reorder_window_packets: usize) -> Self {
        Self {
            file,
            declared_len: None,
            received_end: false,
            end_seen_at: None,
            next_seq: 1,
            written_bytes: 0,
            written_chunks: 0,
            pending: BTreeMap::new(),
            pending_bytes: 0,
            max_pending_chunks: if reorder_window_packets == 0 {
                0
            } else {
                reorder_window_packets.max(256)
            },
        }
    }

    fn ingest(&mut self, data: &[u8]) -> R<()> {
        if data.len() < 9 {
            return Ok(());
        }
        let val = u64::from_be_bytes(data[1..9].try_into().unwrap());
        match data[0] {
            FILE_TAG_START => {
                if let Some(prev) = self.declared_len {
                    if prev != val {
                        return Err(format!(
                            "RIST file start length {val} conflicts with prior length {prev}"
                        ));
                    }
                }
                let received_so_far = self.written_bytes.saturating_add(self.pending_bytes);
                if received_so_far > val {
                    return Err(format!(
                        "RIST received {received_so_far} bytes, exceeding declared start length {val}"
                    ));
                }
                self.declared_len = Some(val);
            }
            FILE_TAG_DATA => {
                if val == 0 {
                    return Err("RIST file chunk sequence number must be >= 1".into());
                }
                if val < self.next_seq || self.pending.contains_key(&val) {
                    return Ok(());
                }
                let payload = &data[9..];
                let projected = self
                    .written_bytes
                    .checked_add(self.pending_bytes)
                    .and_then(|n| n.checked_add(payload.len() as u64))
                    .ok_or("RIST received byte count overflow")?;
                if let Some(expected) = self.declared_len {
                    if projected > expected {
                        return Err(format!(
                            "RIST received {projected} bytes, exceeding declared length {expected}"
                        ));
                    }
                }
                if val == self.next_seq {
                    self.file
                        .write_all(payload)
                        .map_err(|e| format!("write RIST streamed chunk: {e}"))?;
                    self.written_bytes += payload.len() as u64;
                    self.written_chunks += 1;
                    self.next_seq = self.next_seq.saturating_add(1);
                    self.flush_contiguous()?;
                } else {
                    if self.max_pending_chunks > 0 && self.pending.len() >= self.max_pending_chunks
                    {
                        return Err(format!(
                            "RIST file reorder buffer exceeded ({} out-of-order chunks pending)",
                            self.pending.len()
                        ));
                    }
                    self.pending_bytes += payload.len() as u64;
                    self.pending.insert(val, payload.to_vec());
                }
            }
            FILE_TAG_END => {
                if let Some(prev) = self.declared_len {
                    if prev != val {
                        return Err(format!(
                            "RIST file end length {val} conflicts with start length {prev}"
                        ));
                    }
                }
                let received_so_far = self.written_bytes.saturating_add(self.pending_bytes);
                if received_so_far > val {
                    return Err(format!(
                        "RIST received {received_so_far} bytes, exceeding declared end length {val}"
                    ));
                }
                self.declared_len = Some(val);
                self.received_end = true;
                if self.end_seen_at.is_none() {
                    self.end_seen_at = Some(Instant::now());
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn flush_contiguous(&mut self) -> R<()> {
        while let Some(chunk) = self.pending.remove(&self.next_seq) {
            self.pending_bytes = self.pending_bytes.saturating_sub(chunk.len() as u64);
            self.file
                .write_all(&chunk)
                .map_err(|e| format!("write RIST streamed chunk: {e}"))?;
            self.written_bytes += chunk.len() as u64;
            self.written_chunks += 1;
            self.next_seq = self.next_seq.saturating_add(1);
        }
        Ok(())
    }

    fn is_complete(&self) -> bool {
        self.received_end
            && self.pending.is_empty()
            && self
                .declared_len
                .is_some_and(|expected| self.written_bytes == expected)
    }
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
    if output_path.exists() {
        return Err(format!("output path already exists: {output}"));
    }

    let default_role = if action == "listen" {
        RistRole::Listener
    } else {
        RistRole::Caller
    };
    let (role, bind, peer) = resolve_endpoints(x, default_role, parsed_url)?;
    let timeout = Duration::from_millis(cfg.timeout_ms);
    let mut receiver = RistReceiver::open(role, bind, peer, cfg.clone())?;

    let (staging_file, staging_path) = create_staging_file(output_path)?;
    let mut guard = StagingFileGuard::new(staging_path.clone());
    let mut sink = StreamedFileSink::new(staging_file, cfg.reorder_window_packets);

    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        let msgs = receiver.receive_messages(Duration::from_millis(10))?;
        for (_msg_id, _ts, data) in msgs {
            sink.ingest(&data)?;
        }
        if sink.is_complete() {
            break;
        }
        if receiver.peer_sent_bye() {
            for pkt in receiver.flush_rtp() {
                if let Ok(Some((_, data))) = receiver.reassembler.push(&pkt.payload) {
                    sink.ingest(&data)?;
                }
            }
            break;
        }
        if let Some(at) = sink.end_seen_at {
            if at.elapsed() > Duration::from_millis((u64::from(cfg.buffer_ms) * 2).max(300)) {
                break;
            }
        }
    }

    let expected_len = sink
        .declared_len
        .ok_or("RIST receive timed out before stream start arrived")?;
    if !sink.pending.is_empty() || sink.written_bytes != expected_len {
        let total_seen = sink.written_bytes.saturating_add(sink.pending_bytes);
        return Err(format!(
            "RIST file transfer incomplete: received {total_seen} of {expected_len} bytes ({} out-of-order chunks unmerged)",
            sink.pending.len()
        ));
    }

    sink.file
        .sync_all()
        .map_err(|e| format!("sync output {output}: {e}"))?;
    drop(sink.file);
    if output_path.exists() {
        return Err(format!("output path already exists: {output}"));
    }
    std::fs::rename(&staging_path, output_path)
        .map_err(|e| format!("commit output {output}: {e}"))?;
    guard.commit();

    let stats = receiver.stats();
    Ok(json!({
        "action": action,
        "role": role.id(),
        "profile": cfg.profile.id(),
        "encryption": cfg.encryption.id(),
        "tunnel_mode": cfg.tunnel_mode.id(),
        "output": output,
        "bytes": sink.written_bytes,
        "chunk_count": sink.written_chunks,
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
    let mut packets_out = Vec::with_capacity(expected_count.min(4096));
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

fn operation_probe(x: &Value, cfg: RistConfig, parsed_url: Option<&RistUrl>) -> R<Value> {
    let (role, bind, peer) = resolve_endpoints(x, RistRole::Caller, parsed_url)?;
    let probe_timeout_ms = if x.get("timeout_ms").and_then(Value::as_u64).is_some() {
        cfg.timeout_ms
    } else {
        cfg.timeout_ms.min(1_500)
    };
    let timeout = Duration::from_millis(probe_timeout_ms.max(50));
    let started = Instant::now();
    let deadline = started + timeout;

    let (local_addr, observed_peer, stats, measured_rtt_ms) = match role {
        RistRole::Caller | RistRole::Rendezvous => {
            let mut sender = RistSender::open(role, bind, peer, cfg.clone())?;
            let local = sender.local_addr()?;
            let mut echo_sent_at = Instant::now();
            let _ = sender.send_echo_request();
            let mut last_probe_at = echo_sent_at;
            let mut first_response_at: Option<Instant> = None;
            let mut measured_rtt: Option<f64> = None;

            while Instant::now() < deadline {
                sender.pump()?;
                let s = sender.stats();
                if s.rtcp_received > 0 {
                    measured_rtt = Some(if s.rtt_ms > 0.0 {
                        s.rtt_ms
                    } else {
                        echo_sent_at.elapsed().as_secs_f64() * 1000.0
                    });
                    break;
                }
                if s.keepalives_received > 0 {
                    let at = *first_response_at.get_or_insert_with(Instant::now);
                    // Wait briefly for EchoResponse RTT after receiving Keep-Alive.
                    if at.elapsed() >= Duration::from_millis(80) {
                        measured_rtt = Some(echo_sent_at.elapsed().as_secs_f64() * 1000.0);
                        break;
                    }
                }
                if last_probe_at.elapsed() >= Duration::from_millis(120) {
                    if cfg.profile == RistProfile::Main {
                        let _ = sender.send_keepalive();
                    }
                    echo_sent_at = Instant::now();
                    let _ = sender.send_echo_request();
                    last_probe_at = echo_sent_at;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            let stats = sender.stats();
            let peer_seen = sender.peer_addr().or(peer);
            (local, peer_seen, stats, measured_rtt)
        }
        RistRole::Listener => {
            let mut receiver = RistReceiver::open(role, bind, peer, cfg.clone())?;
            let local = receiver.local_addr()?;
            let mut measured_rtt: Option<f64> = None;
            while Instant::now() < deadline {
                let _ = receiver.receive_rtp(Duration::from_millis(10))?;
                let s = receiver.stats();
                if s.packets_received > 0 || s.rtcp_received > 0 || s.keepalives_received > 0 {
                    if s.rtt_ms > 0.0 {
                        measured_rtt = Some(s.rtt_ms);
                    }
                    break;
                }
            }
            let stats = receiver.stats();
            let peer_seen = receiver.peer_addr().or(peer);
            (local, peer_seen, stats, measured_rtt)
        }
    };

    let responses_received = stats
        .rtcp_received
        .saturating_add(stats.keepalives_received)
        .saturating_add(stats.packets_received);
    let reachable = responses_received > 0;
    let rtt_ms = measured_rtt_ms.map(|v| (v * 1000.0).round() / 1000.0);
    let elapsed_ms = (started.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;

    Ok(json!({
        "action": "probe",
        "protocol": "rist",
        "role": role.id(),
        "profile": cfg.profile.id(),
        "encryption": cfg.encryption.id(),
        "tunnel_mode": cfg.tunnel_mode.id(),
        "local_addr": local_addr.to_string(),
        "peer_addr": observed_peer.map(|p| p.to_string()),
        "reachable": reachable,
        "responses_received": responses_received,
        "rtt_ms": rtt_ms,
        "elapsed_ms": elapsed_ms,
        "stats": stats.to_json(),
        "config": cfg.to_redacted_json(),
    }))
}

fn operation_stats(x: &Value, cfg: RistConfig, parsed_url: Option<&RistUrl>) -> R<Value> {
    let filter_addr = x
        .get("peer")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)
        .or_else(|| {
            x.get("bind")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_owned)
        })
        .or_else(|| parsed_url.map(|u| format!("{}:{}", u.host, u.port)));

    let reg = session_registry()
        .lock()
        .map_err(|_| "RIST session telemetry lock poisoned")?;
    let matching: Vec<&RistSessionRecord> = reg
        .sessions
        .iter()
        .filter(|rec| match &filter_addr {
            Some(target) => {
                rec.local_addr == *target || rec.peer_addr.as_deref() == Some(target.as_str())
            }
            None => true,
        })
        .collect();
    let active_sessions = matching.iter().filter(|r| r.active).count();
    let completed_sessions = matching.iter().filter(|r| !r.active).count();
    let totals = aggregate_stats(&matching);
    let has_observations = totals.packets_sent > 0
        || totals.packets_received > 0
        || totals.rtcp_sent > 0
        || totals.rtcp_received > 0
        || totals.keepalives_sent > 0
        || totals.keepalives_received > 0
        || totals.auth_failures > 0;
    let observations = if has_observations { "measured" } else { "none" };
    let last_session = matching.last().map(|r| r.to_json());
    let sessions_json: Vec<Value> = matching.iter().rev().take(16).map(|r| r.to_json()).collect();

    Ok(json!({
        "action": "stats",
        "protocol": "rist",
        "observations": observations,
        "active_sessions": active_sessions,
        "completed_sessions": completed_sessions,
        "filter_endpoint": filter_addr,
        "stats": totals.to_json(),
        "last_session": last_session,
        "sessions": sessions_json,
        "config": cfg.to_redacted_json(),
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
    let (cfg, parsed_url) = config_from_json(x, action != "stats")?;

    match action.as_str() {
        "send" => operation_send_file(x, cfg, parsed_url.as_ref()),
        "receive" | "listen" => operation_receive_file(x, &action, cfg, parsed_url.as_ref()),
        "live-send" => operation_live_send(x, cfg, parsed_url.as_ref()),
        "live-receive" => operation_live_receive(x, cfg, parsed_url.as_ref()),
        "probe" => operation_probe(x, cfg, parsed_url.as_ref()),
        "stats" => operation_stats(x, cfg, parsed_url.as_ref()),
        "inspect" => {
            let endpoint = parsed_url.as_ref().map(|u| {
                json!({
                    "host": u.host,
                    "port": u.port,
                    "stream_id": u.stream_id,
                    "role": u.role.map(RistRole::id),
                })
            });
            Ok(json!({
                "action": "inspect",
                "protocol": "rist",
                "standard": "VSF TR-06-1 / TR-06-2:2026",
                "gre_vsf_ethertype": format!("0x{GRE_PROTO_VSF:04X}"),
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
