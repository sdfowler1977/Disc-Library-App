//! Native NDI studio input and output - discovery, receive and send -
//! implemented directly on the NDI wire protocol. No proprietary NDI SDK is
//! linked or bundled and no external NDI tool is spawned: every byte on the
//! wire is produced or parsed by this module plus the vendored pure-Rust
//! SpeedHQ codec in `crates/shq`.
//!
//! # Wire protocol
//!
//! The format is the one documented by the reverse-engineered NDI stacks
//! (VideoLAN's `libndi`/`libnoidea` and `lowlevl/nndi`); the scrambler below
//! is a product-owned port validated against their captured reference
//! vectors.
//!
//! - **Discovery** - mDNS service `_ndi._tcp.local.`: sources register the
//!   instance `HOSTNAME (source name)` carrying the TCP stream port and the
//!   `groups=public` TXT property.
//! - **Stream connection** - a TCP connection where both peers greet with
//!   scrambled text packets: `<ndi_version .../>`, `<ndi_identify .../>`, and
//!   the receiver additionally announces `<ndi_video quality="high"/>` and
//!   `<ndi_enabled_streams .../>`.
//! - **Packet framing** - a 12-byte little-endian header (packet version with
//!   the 0x8000 scrambled bit, kind, header size, payload size) followed by a
//!   block. Text blocks are scrambled whole (Type 1); video and audio blocks
//!   scramble their fixed header only (Type 2 at the NDI versions) and carry
//!   the SpeedHQ payload through untouched. The scrambler seed is the total
//!   block length.
//! - **Video** - SHQ2 (4:2:2 SpeedHQ) payload behind the 56-byte NDI video
//!   header (fourcc, dimensions, frame rate, aspect ratio, frame format,
//!   100 ns timestamp, NUL-terminated metadata).
//! - **Audio** - interleaved 16-bit PCM: `sowt` is sent; `fowt` receivers
//!   apply the per-channel float scale factors that precede their samples.
//!
//! # Studio integration
//!
//! - The `ndi_studio` operation (CLI, RPC/MCP, GUI) drives `discover`,
//!   `start`, `stop`, `status`, `sessions`, `connect` and `disconnect`.
//! - `start` makes this process an NDI *source*: the Studio program is
//!   advertised over mDNS and streamed to every connected receiver.
//! - The recorder publishes program frames and audio into the in-module feed
//!   ([`publish_program`]) while at least one NDI endpoint is live.
//! - `connect` opens an NDI *receiver* session; scene layers reference it as
//!   `ndi:<name>`, or `ndi://host:port` for a direct remote URL, wired through
//!   [`NdiFrameSource`].

use std::collections::{HashMap, VecDeque};
use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use shq::{ColorRange, Field, Layout};

use super::super::analysis::AudioChunk;
use super::super::frame::{Frame, R};
use super::sources::FrameSource;
use crate::memory_budget;

/// The mDNS service type every NDI source and receiver browses.
const SERVICE_TYPE: &str = "_ndi._tcp.local.";
/// The default operation name for endpoints and receiver sessions.
const DEFAULT_ENDPOINT: &str = "default";
/// SpeedHQ encode quality for the program video payload (NDI "high").
const SHQ_QUALITY: u8 = 98;
/// The frame rate advertised in the video header.
const PROGRAM_FPS_NUM: u32 = 30;
const PROGRAM_FPS_DEN: u32 = 1;

/// Packet kinds on the wire (the reverse-engineered `FrameKind` discriminants).
const KIND_VIDEO: u16 = 0;
const KIND_AUDIO: u16 = 1;
const KIND_TEXT: u16 = 2;
/// Protocol versions written per kind; the 0x8000 bit marks a packet scrambled.
const VERSION_VIDEO: u16 = 4;
const VERSION_AUDIO: u16 = 3;
const VERSION_TEXT: u16 = 1;

/// Connection parameters.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const GREETING_TIMEOUT: Duration = Duration::from_secs(5);
const WRITE_TIMEOUT: Duration = Duration::from_secs(10);
const FEED_POLL: Duration = Duration::from_millis(200);
const STOP_POLL: Duration = Duration::from_millis(50);
/// Upper bound on queued audio chunks per receiver session - a memory guard,
/// never a quality cap: the oldest undriven chunk is dropped past the bound.
const AUDIO_QUEUE_CAP: usize = 256;
/// Default mDNS discovery wait.
const DISCOVER_TIMEOUT: Duration = Duration::from_millis(2000);

/// The NDI block scrambler, ported from the reverse-engineered reference
/// implementations (nndi `io/scrambler.rs`, matching libndi's `ndi_scramble_*`
/// and validated against their captured vectors in the tests below).
enum Scrambler {
    Type1,
    Type2,
}

impl Scrambler {
    /// Detect the scrambler from the packet kind and the wire version.
    fn new(kind: u16, version: u16) -> Self {
        match kind {
            KIND_VIDEO if version > 3 => Self::Type2,
            KIND_AUDIO | KIND_TEXT if version > 2 => Self::Type2,
            _ => Self::Type1,
        }
    }

    /// Scramble `buf` in place with the given seed (the total block length).
    fn scramble(&self, buf: &mut [u8], seed: u32) {
        match self {
            Self::Type1 => Self::type1(buf, seed, true),
            Self::Type2 => Self::type2(buf, seed, true),
        }
    }

    /// Unscramble `buf` in place with the given seed.
    fn unscramble(&self, buf: &mut [u8], seed: u32) {
        match self {
            Self::Type1 => Self::type1(buf, seed, false),
            Self::Type2 => Self::type2(buf, seed, false),
        }
    }

    fn type1(buf: &mut [u8], seed: u32, scramble: bool) {
        let len = buf.len();
        let seed64 = ((seed as u64) << 32) | seed as u64;
        let mut seed1 = seed64 ^ 0xb711674bd24f4b24;
        let mut seed2 = seed64 ^ 0xb080d84f1fe3bf44;

        if len >= 8 {
            for chunk in buf.chunks_exact_mut(8) {
                let mut blob = u64::from_ne_bytes(chunk.try_into().expect("chunk of 8"));
                let mut temp = seed1;
                seed1 = seed2;
                temp ^= temp << 23;
                temp = ((seed1 >> 9 ^ temp) >> 17) ^ temp ^ seed1;
                if scramble {
                    seed2 = temp ^ blob;
                    blob ^= temp.wrapping_add(seed1);
                } else {
                    blob ^= temp.wrapping_add(seed1);
                    seed2 = temp ^ blob;
                }
                chunk.copy_from_slice(&blob.to_ne_bytes());
            }
        }

        let remainder = &mut buf[len - len % 8..];
        if !remainder.is_empty() {
            let mut padded = remainder.to_vec();
            padded.resize(8, 0);
            let mut blob = u64::from_ne_bytes(padded.try_into().expect("padded to 8"));
            seed1 ^= seed1 << 23;
            seed1 = ((seed2 >> 9 ^ seed1) >> 17) ^ seed1 ^ seed2;
            blob ^= seed1.wrapping_add(seed2);
            remainder.copy_from_slice(&blob.to_ne_bytes()[..remainder.len()]);
        }
    }

    fn type2(buf: &mut [u8], mut seed: u32, scramble: bool) {
        const XOR_TABLE: &[u8] = &[
            0x4e, 0x44, 0x49, 0xae, 0x2c, 0x20, 0xa9, 0x32, 0x30, 0x31, 0x37, 0x20, 0x4e, 0x65,
            0x77, 0x54, 0x65, 0x6b, 0x2c, 0x20, 0x50, 0x72, 0x6f, 0x70, 0x72, 0x69, 0x65, 0x74,
            0x79, 0x20, 0x61, 0x6e, 0x64, 0x20, 0x43, 0x6f, 0x6e, 0x66, 0x69, 0x64, 0x65, 0x6e,
            0x74, 0x69, 0x61, 0x6c, 0x2e, 0x20, 0x59, 0x6f, 0x75, 0x20, 0x61, 0x72, 0x65, 0x20,
            0x69, 0x6e, 0x20, 0x76, 0x69, 0x6f, 0x6c, 0x61, 0x74, 0x69, 0x6f, 0x6e, 0x20, 0x6f,
            0x66, 0x20, 0x74, 0x68, 0x65, 0x20, 0x4e, 0x44, 0x49, 0xae, 0x20, 0x53, 0x44, 0x4b,
            0x20, 0x6c, 0x69, 0x63, 0x65, 0x6e, 0x73, 0x65, 0x20, 0x61, 0x74, 0x20, 0x68, 0x74,
            0x74, 0x70, 0x3a, 0x2f, 0x2f, 0x6e, 0x65, 0x77, 0x2e, 0x74, 0x6b, 0x2f, 0x6e, 0x64,
            0x69, 0x73, 0x64, 0x6b, 0x5f, 0x6c, 0x69, 0x63, 0x65, 0x6e, 0x73, 0x65, 0x2f, 0x00,
            0x00, 0x00,
        ];

        let len = buf.len();
        if scramble {
            for (idx, byte) in buf.iter_mut().enumerate().take(len.min(XOR_TABLE.len())) {
                *byte ^= XOR_TABLE[idx];
            }
        }

        if len >= 8 {
            for chunk in buf.chunks_exact_mut(8) {
                let mut blob = u64::from_le_bytes(chunk.try_into().expect("chunk of 8"));
                let temp = seed as i64;
                let key = (temp
                    .wrapping_mul(len as i64)
                    .wrapping_mul(-0x61c8864680b583eb) as u64)
                    .wrapping_add(0xc42bd7dee6270f1b);
                if scramble {
                    blob = blob.wrapping_sub(0x2daa8c593b1b4591);
                    blob = (blob as i64).wrapping_mul(-0x61c8864680b583eb) as u64;
                    blob ^= key;
                    seed = (blob & 0xffffffff) as u32;
                } else {
                    seed = (blob & 0xffffffff) as u32;
                    blob ^= key;
                    blob = (blob as i64).wrapping_mul(-0xe217c1e66c88cc3) as u64;
                    blob = blob.wrapping_add(0x2daa8c593b1b4591);
                }
                chunk.copy_from_slice(&blob.to_le_bytes());
            }
        }

        if !scramble {
            for (idx, byte) in buf.iter_mut().enumerate().take(len.min(XOR_TABLE.len())) {
                *byte ^= XOR_TABLE[idx];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Metadata XML and naming
// ---------------------------------------------------------------------------

fn sdk_platform() -> &'static str {
    if cfg!(windows) {
        "windows"
    } else {
        "linux"
    }
}

fn version_xml() -> String {
    format!(
        "<ndi_version text=\"3\" video=\"5\" audio=\"4\" sdk=\"disc-library\" platform=\"{}\"/>",
        sdk_platform()
    )
}

fn xml_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
    out
}

fn identify_xml(name: &str) -> String {
    format!("<ndi_identify name=\"{}\"/>", xml_escape(name))
}

const VIDEO_QUALITY_XML: &str = "<ndi_video quality=\"high\"/>";
const ENABLED_STREAMS_XML: &str =
    "<ndi_enabled_streams text=\"true\" video=\"true\" audio=\"true\" shq_skip_block=\"false\" shq_short_dc=\"false\"/>";

/// The local host name, used in mDNS instance and identify names.
fn local_hostname() -> String {
    #[cfg(windows)]
    let name = std::env::var("COMPUTERNAME").unwrap_or_default();
    #[cfg(not(windows))]
    let name = std::fs::read_to_string("/etc/hostname").unwrap_or_default();
    let trimmed = name.trim();
    if trimmed.is_empty() {
        "disc-library".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// The mDNS instance name of an NDI source: `HOSTNAME (source)`.
fn ndi_instance_name(source: &str) -> String {
    format!("{} ({})", local_hostname().to_ascii_uppercase(), source)
}

fn xml_attr(xml: &str, element: &str, attr: &str) -> Option<String> {
    let start = xml.find(&format!("<{element}"))?;
    let tag = &xml[start..];
    let end = tag.find('>')?;
    let tag = &tag[..end];
    let key = format!("{attr}=\"");
    let from = tag.find(&key)? + key.len();
    let rest = &tag[from..];
    let quote = rest.find('"')?;
    Some(rest[..quote].to_string())
}

fn xml_flag(xml: &str, element: &str, attr: &str) -> Option<bool> {
    xml_attr(xml, element, attr).map(|value| value == "true")
}

fn now_100ns() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since| {
            i64::try_from(since.as_secs()).unwrap_or(i64::MAX) * 10_000_000
                + i64::from(since.subsec_nanos()) / 100
        })
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Packet framing and block codecs
// ---------------------------------------------------------------------------

/// Read exactly `buf.len()` bytes or report the closure.
fn read_exact(stream: &mut TcpStream, buf: &mut [u8]) -> R<()> {
    let mut filled = 0;
    while filled < buf.len() {
        match stream.read(&mut buf[filled..]) {
            Ok(0) => {
                return Err(if filled == 0 {
                    "NDI stream closed".into()
                } else {
                    "NDI stream closed mid-packet".into()
                })
            }
            Ok(count) => filled += count,
            Err(ref error) if error.kind() == ErrorKind::Interrupted => {}
            Err(error) => return Err(format!("NDI read: {error}")),
        }
    }
    Ok(())
}

/// One received NDI packet with its block header unscrambled.
struct NdiPacket {
    version: u16,
    kind: u16,
    header_size: usize,
    header: Vec<u8>,
    payload: Vec<u8>,
}

impl NdiPacket {
    /// The NUL-terminated XML of a text packet.
    fn text_xml(&self) -> String {
        let end = self
            .payload
            .iter()
            .position(|byte| *byte == 0)
            .unwrap_or(self.payload.len());
        String::from_utf8_lossy(&self.payload[..end]).into_owned()
    }
}

/// Read one NDI packet: the 12-byte header, then the block, with the fixed
/// header (video/audio) or the whole block (text) unscrambled.
fn read_packet(stream: &mut TcpStream) -> R<NdiPacket> {
    let mut head = [0u8; 12];
    read_exact(stream, &mut head)?;
    let version = u16::from_le_bytes([head[0], head[1]]) & 0x7fff;
    let kind = u16::from_le_bytes([head[2], head[3]]);
    let header_size = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
    let payload_size = u32::from_le_bytes([head[8], head[9], head[10], head[11]]) as usize;
    if kind != KIND_VIDEO && kind != KIND_AUDIO && kind != KIND_TEXT {
        return Err(format!("NDI packet carries unknown kind {kind}"));
    }
    // Boundary validation: a corrupt header must not drive a huge allocation.
    if header_size > 16 * 1024 * 1024
        || payload_size > 48 * 1024 * 1024
        || kind != KIND_TEXT
        && header_size > payload_size + header_size
    {
        return Err(format!(
            "NDI packet header is out of range ({kind}, {header_size}+{payload_size})"
        ));
    }
    let mut block = vec![0u8; header_size + payload_size];
    read_exact(stream, &mut block)?;
    let scrambler = Scrambler::new(kind, version);
    let seed = block.len() as u32;
    if kind == KIND_TEXT {
        scrambler.unscramble(&mut block, seed);
    } else {
        if header_size > block.len() {
            return Err("NDI header size exceeds the block".into());
        }
        scrambler.unscramble(&mut block[..header_size], seed);
    }
    Ok(NdiPacket {
        version,
        kind,
        header_size,
        header: block[..header_size].to_vec(),
        payload: block[header_size..].to_vec(),
    })
}

/// Write one NDI packet (12-byte header plus the already-scrambled block).
fn write_packet(
    out: &mut TcpStream,
    version: u16,
    kind: u16,
    header_size: usize,
    block: &[u8],
) -> R<()> {
    if block.len() < header_size {
        return Err("NDI block is shorter than its header".into());
    }
    let mut packet = Vec::with_capacity(12 + block.len());
    packet.extend_from_slice(&(version | 0x8000).to_le_bytes());
    packet.extend_from_slice(&kind.to_le_bytes());
    packet.extend_from_slice(&(header_size as u32).to_le_bytes());
    packet.extend_from_slice(&((block.len() - header_size) as u32).to_le_bytes());
    packet.extend_from_slice(block);
    out.write_all(&packet)
        .map_err(|error| format!("NDI write: {error}"))
}

/// Build a scrambled text block: an 8-byte header, the NUL-terminated XML,
/// and the whole block scrambled (Type 1 at the text version).
fn text_block(xml: &str) -> Vec<u8> {
    let mut block = Vec::with_capacity(9 + xml.len());
    block.extend_from_slice(&[0u8; 8]);
    block.extend_from_slice(xml.as_bytes());
    block.push(0);
    let seed = block.len() as u32;
    Scrambler::new(KIND_TEXT, VERSION_TEXT).scramble(&mut block, seed);
    block
}

fn write_text_packet(out: &mut TcpStream, xml: &str) -> R<()> {
    let block = text_block(xml);
    write_packet(out, VERSION_TEXT, KIND_TEXT, 8, &block)
}

/// The fixed NDI video header: fourcc, dimensions, frame rate, aspect ratio,
/// frame format, 100 ns timestamp and a NUL-terminated metadata string.
const VIDEO_HEADER_FIXED: usize = 56;

fn video_header(fourcc: &[u8; 4], width: u32, height: u32, timestamp_100ns: i64) -> Vec<u8> {
    let aspect = if height == 0 {
        0.0f32
    } else {
        width as f32 / height as f32
    };
    let mut header = Vec::with_capacity(VIDEO_HEADER_FIXED + 1);
    header.extend_from_slice(fourcc);
    header.extend_from_slice(&width.to_le_bytes());
    header.extend_from_slice(&height.to_le_bytes());
    header.extend_from_slice(&PROGRAM_FPS_NUM.to_le_bytes());
    header.extend_from_slice(&PROGRAM_FPS_DEN.to_le_bytes());
    header.extend_from_slice(&aspect.to_le_bytes());
    header.extend_from_slice(&[0u8; 4]);
    header.extend_from_slice(&1u32.to_le_bytes()); // frame_format: progressive
    header.extend_from_slice(&[0u8; 16]);
    header.extend_from_slice(&timestamp_100ns.to_le_bytes());
    header.push(0); // empty metadata string
    header
}

/// The decoded fields of an NDI video header that matter downstream.
struct VideoHeaderInfo {
    fourcc: [u8; 4],
    width: u32,
    height: u32,
}

fn parse_video_header(header: &[u8]) -> R<VideoHeaderInfo> {
    if header.len() < VIDEO_HEADER_FIXED {
        return Err(format!(
            "NDI video header holds {} bytes, expected at least {VIDEO_HEADER_FIXED}",
            header.len()
        ));
    }
    let mut fourcc = [0u8; 4];
    fourcc.copy_from_slice(&header[..4]);
    let width = u32::from_le_bytes(header[4..8].try_into().expect("4 bytes"));
    let height = u32::from_le_bytes(header[8..12].try_into().expect("4 bytes"));
    if width == 0 || height == 0 || width > 65535 || height > 65535 {
        return Err(format!("NDI video header declares {width}x{height}"));
    }
    Ok(VideoHeaderInfo {
        fourcc,
        width,
        height,
    })
}

const AUDIO_HEADER_FIXED: usize = 16;

fn audio_header(fourcc: &[u8; 4], samples: u32, channels: u32, sample_rate: u32) -> Vec<u8> {
    let mut header = Vec::with_capacity(AUDIO_HEADER_FIXED);
    header.extend_from_slice(fourcc);
    header.extend_from_slice(&samples.to_le_bytes());
    header.extend_from_slice(&channels.to_le_bytes());
    header.extend_from_slice(&sample_rate.to_le_bytes());
    header
}

struct AudioHeaderInfo {
    fourcc: [u8; 4],
    samples: u32,
    channels: u32,
    sample_rate: u32,
}

fn parse_audio_header(header: &[u8]) -> R<AudioHeaderInfo> {
    if header.len() < AUDIO_HEADER_FIXED {
        return Err(format!(
            "NDI audio header holds {} bytes, expected at least {AUDIO_HEADER_FIXED}",
            header.len()
        ));
    }
    let mut fourcc = [0u8; 4];
    fourcc.copy_from_slice(&header[..4]);
    let samples = u32::from_le_bytes(header[4..8].try_into().expect("4 bytes"));
    let channels = u32::from_le_bytes(header[8..12].try_into().expect("4 bytes"));
    let sample_rate = u32::from_le_bytes(header[12..16].try_into().expect("4 bytes"));
    if channels == 0 || channels > 16 {
        return Err(format!("NDI audio header declares {channels} channels"));
    }
    Ok(AudioHeaderInfo {
        fourcc,
        samples,
        channels,
        sample_rate,
    })
}

// ---------------------------------------------------------------------------
// SpeedHQ payload codec
// ---------------------------------------------------------------------------

fn swap_b_r(bytes: &mut [u8]) {
    for pixel in bytes.chunks_exact_mut(4) {
        pixel.swap(0, 2);
    }
}

fn bgra_to_rgba(bgra: &[u8]) -> Vec<u8> {
    let mut rgba = bgra.to_vec();
    swap_b_r(&mut rgba);
    rgba
}

fn rgba_to_bgra(rgba: &[u8]) -> Vec<u8> {
    let mut bgra = rgba.to_vec();
    swap_b_r(&mut bgra);
    bgra
}

fn shq_layout(fourcc: &[u8; 4]) -> R<Layout> {
    match fourcc {
        b"SHQ2" => Ok(Layout::Shq2),
        b"SHQ7" => Ok(Layout::Shq7),
        other => Err(format!(
            "NDI video fourcc {} is not SpeedHQ",
            String::from_utf8_lossy(other)
        )),
    }
}

/// Encode one program frame as an SHQ2 SpeedHQ payload.
fn encode_video_payload(frame: &Frame) -> R<Vec<u8>> {
    let rgba = bgra_to_rgba(&frame.bgra);
    let picture = shq::picture_from_rgba(frame.width, frame.height, Layout::Shq2, &rgba)
        .map_err(|error| format!("SHQ encode: {error}"))?;
    shq::encode(&picture, SHQ_QUALITY).map_err(|error| format!("SHQ encode: {error}"))
}

/// Decode an SHQ payload back to BGRA.
fn decode_video_payload(payload: &[u8], fourcc: &[u8; 4], width: u32, height: u32) -> R<Vec<u8>> {
    let layout = shq_layout(fourcc)?;
    let picture = shq::decode(payload, layout, width, height, Field::Progressive)
        .map_err(|error| format!("SHQ decode: {error}"))?;
    let rgba = shq::picture_to_rgba(&picture, ColorRange::Limited)
        .map_err(|error| format!("SHQ decode: {error}"))?;
    Ok(rgba_to_bgra(&rgba))
}

/// Build the scrambled video block for one program frame and payload.
fn build_video_block(frame: &Frame, payload: &[u8]) -> (usize, Vec<u8>) {
    let header = video_header(b"SHQ2", frame.width, frame.height, now_100ns());
    let header_size = header.len();
    let mut block = Vec::with_capacity(header_size + payload.len());
    block.extend_from_slice(&header);
    block.extend_from_slice(payload);
    let seed = block.len() as u32;
    Scrambler::new(KIND_VIDEO, VERSION_VIDEO).scramble(&mut block[..header_size], seed);
    (header_size, block)
}

/// Build the scrambled audio block for one program audio chunk (sowt).
fn build_audio_block(chunk: &AudioChunk) -> R<(usize, Vec<u8>)> {
    let channels = usize::from(chunk.channels.max(1));
    if chunk.samples.is_empty() || chunk.samples.len() % channels != 0 {
        return Err("NDI audio chunk does not align to whole sample frames".into());
    }
    let samples = (chunk.samples.len() / channels) as u32;
    let header = audio_header(b"sowt", samples, channels as u32, chunk.sample_rate);
    let header_size = header.len();
    let mut block = Vec::with_capacity(header_size + chunk.samples.len() * 2);
    block.extend_from_slice(&header);
    for sample in &chunk.samples {
        block.extend_from_slice(&sample.to_le_bytes());
    }
    let seed = block.len() as u32;
    Scrambler::new(KIND_AUDIO, VERSION_AUDIO).scramble(&mut block[..header_size], seed);
    Ok((header_size, block))
}

/// Rebuild an [`AudioChunk`] from a received audio packet, applying the
/// per-channel scale factors a `fowt` source carries ahead of its samples.
fn audio_chunk_from_packet(packet: &NdiPacket) -> R<AudioChunk> {
    let info = parse_audio_header(&packet.header)?;
    let channels = info.channels as usize;
    match &info.fourcc {
        b"sowt" => {
            let needed = info.samples as usize * channels * 2;
            if packet.payload.len() < needed {
                return Err(format!(
                    "NDI audio packet holds {} bytes, expected {needed}",
                    packet.payload.len()
                ));
            }
            let samples: Vec<i16> = packet.payload[..needed]
                .chunks_exact(2)
                .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
                .collect();
            Ok(AudioChunk {
                sample_rate: info.sample_rate,
                channels: channels as u16,
                samples,
            })
        }
        b"fowt" => {
            let scale_len = channels * 4;
            if packet.payload.len() < scale_len {
                return Err("NDI fowt audio packet is missing its scale factors".into());
            }
            let mut scale = Vec::with_capacity(channels);
            for index in 0..channels {
                scale.push(f32::from_le_bytes(
                    packet.payload[index * 4..index * 4 + 4]
                        .try_into()
                        .expect("4 bytes"),
                ));
            }
            let needed = info.samples as usize * channels * 2;
            if packet.payload.len() < scale_len + needed {
                return Err(format!(
                    "NDI fowt audio packet holds {} bytes, expected {}",
                    packet.payload.len(),
                    scale_len + needed
                ));
            }
            let samples: Vec<i16> = packet.payload[scale_len..scale_len + needed]
                .chunks_exact(2)
                .enumerate()
                .map(|(index, pair)| {
                    let value = i16::from_le_bytes([pair[0], pair[1]]) as f32;
                    let scaled = value * scale[index % channels] / 32767.0;
                    scaled.clamp(-32768.0, 32767.0) as i16
                })
                .collect();
            Ok(AudioChunk {
                sample_rate: info.sample_rate,
                channels: channels as u16,
                samples,
            })
        }
        other => Err(format!(
            "NDI audio fourcc {} is not PCM",
            String::from_utf8_lossy(other)
        )),
    }
}

// ---------------------------------------------------------------------------
// The program feed
// ---------------------------------------------------------------------------

struct ProgramFeed {
    frame: Option<Frame>,
    frame_version: u64,
    audio: Option<AudioChunk>,
    audio_version: u64,
    encoded: Option<(u64, Vec<u8>)>,
}

struct FeedState {
    feed: Mutex<ProgramFeed>,
    updated: Condvar,
}

static FEED: OnceLock<FeedState> = OnceLock::new();
static PROGRAM_ACTIVE: AtomicBool = AtomicBool::new(false);

fn feed() -> &'static FeedState {
    FEED.get_or_init(|| {
        FeedState {
            feed: Mutex::new(ProgramFeed {
                frame: None,
                frame_version: 0,
                audio: None,
                audio_version: 0,
                encoded: None,
            }),
            updated: Condvar::new(),
        }
    })
}

/// True while at least one NDI endpoint streams the Studio program.
pub fn program_interest() -> bool {
    PROGRAM_ACTIVE.load(Ordering::Relaxed)
}

/// True once the Studio program has published at least one frame.
pub fn program_has_frame() -> bool {
    feed().feed.lock().unwrap().frame.is_some()
}

/// Publish one program frame - and its optional audio - to every NDI endpoint.
pub fn publish_program(frame: &Frame, audio: Option<&AudioChunk>) {
    let state = feed();
    let mut feed = state.feed.lock().unwrap();
    feed.frame = Some(frame.clone());
    feed.frame_version += 1;
    feed.encoded = None;
    if let Some(audio) = audio {
        feed.audio = Some(audio.clone());
        feed.audio_version += 1;
    }
    drop(feed);
    state.updated.notify_all();
}

/// Wait for program updates newer than the given versions, up to `timeout`.
fn wait_for_program(
    last_video: u64,
    last_audio: u64,
    timeout: Duration,
) -> (Option<(Frame, u64)>, Option<(AudioChunk, u64)>) {
    let state = feed();
    let mut feed = state.feed.lock().unwrap();
    let deadline = Instant::now() + timeout;
    loop {
        let video = if feed.frame_version > last_video {
            feed.frame
                .as_ref()
                .map(|frame| (frame.clone(), feed.frame_version))
        } else {
            None
        };
        let audio = if feed.audio_version > last_audio {
            feed.audio
                .as_ref()
                .map(|chunk| (chunk.clone(), feed.audio_version))
        } else {
            None
        };
        if video.is_some() || audio.is_some() || Instant::now() >= deadline {
            return (video, audio);
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        feed = state
            .updated
            .wait_timeout_while(feed, remaining, |feed| {
                feed.frame_version <= last_video && feed.audio_version <= last_audio
            })
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .0;
    }
}

/// Encode - or reuse the cached encoding of - the latest program frame.
/// Returns the encoded version actually produced, which may be newer than
/// `want` when the feed advanced while waiting for the lock.
fn encoded_program(want: u64) -> Option<(u64, Vec<u8>)> {
    let state = feed();
    let mut feed = state.feed.lock().unwrap();
    if let Some((version, payload)) = feed.encoded.as_ref() {
        if *version >= want {
            return Some((*version, payload.clone()));
        }
    }
    let frame = feed.frame.as_ref()?;
    if feed.frame_version < want {
        return None;
    }
    let payload = encode_video_payload(frame).ok()?;
    let version = feed.frame_version;
    feed.encoded = Some((version, payload.clone()));
    Some((version, payload))
}

// ---------------------------------------------------------------------------
// Discovery
// ---------------------------------------------------------------------------

/// One NDI source found through mDNS.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NdiDiscoveredSource {
    pub name: String,
    pub instance: String,
    pub host: String,
    pub port: u16,
}

static DISCOVERED: OnceLock<Mutex<HashMap<String, NdiDiscoveredSource>>> = OnceLock::new();

fn discovered() -> &'static Mutex<HashMap<String, NdiDiscoveredSource>> {
    DISCOVERED.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Extract the source name from an mDNS instance fullname
/// (`HOSTNAME (source)._ndi._tcp.local.`).
fn source_name_from_instance(instance: &str) -> String {
    let stripped = instance.strip_suffix(SERVICE_TYPE).unwrap_or(instance);
    // The fullname joins the instance and the service type with a dot.
    let core = stripped.strip_suffix('.').unwrap_or(stripped);
    match core.rfind('(') {
        Some(open) if core.ends_with(')') && open + 1 < core.len() - 1 => {
            core[open + 1..core.len() - 1].to_string()
        }
        _ => core.to_string(),
    }
}

/// Resolve a bare source name through the last discovery cache.
fn discovered_target(name: &str) -> Option<(String, u16)> {
    discovered()
        .lock()
        .unwrap()
        .get(name)
        .map(|source| (source.host.clone(), source.port))
}

/// Browse the mDNS `_ndi._tcp.local.` service for NDI sources. The result is
/// cached so scene layers can resolve `ndi:<name>` without a new browse.
pub fn discover(timeout: Duration) -> R<Vec<NdiDiscoveredSource>> {
    let daemon = mdns_sd::ServiceDaemon::new()
        .map_err(|error| format!("NDI discovery mDNS daemon: {error}"))?;
    let receiver = daemon
        .browse(SERVICE_TYPE)
        .map_err(|error| format!("NDI browse: {error}"))?;
    let mut found: HashMap<String, NdiDiscoveredSource> = HashMap::new();
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Ok(mdns_sd::ServiceEvent::ServiceResolved(info)) =
            receiver.recv_timeout(Duration::from_millis(100))
        {
            let Some(host) = info.get_addresses_v4().into_iter().next() else {
                continue;
            };
            let instance = info.get_fullname().to_owned();
            let name = source_name_from_instance(&instance);
            found.entry(name.clone()).or_insert(NdiDiscoveredSource {
                name,
                instance,
                host: host.to_string(),
                port: info.get_port(),
            });
        }
    }
    let _ = daemon.stop_browse(SERVICE_TYPE);
    let _ = daemon.shutdown();
    let mut out: Vec<NdiDiscoveredSource> = found.into_values().collect();
    out.sort_by(|left, right| left.name.cmp(&right.name));
    let mut cache = discovered().lock().unwrap();
    for source in &out {
        cache.insert(source.name.clone(), source.clone());
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Registries and the R16 memory budget
// ---------------------------------------------------------------------------

static ENDPOINTS: OnceLock<Mutex<HashMap<String, Arc<NdiEndpoint>>>> = OnceLock::new();
static CLIENTS: OnceLock<Mutex<HashMap<String, Arc<NdiClientSession>>>> = OnceLock::new();
static SAVED_PRE_YOLO_BUDGET: OnceLock<Mutex<Option<memory_budget::BudgetConfig>>> =
    OnceLock::new();

fn endpoints() -> &'static Mutex<HashMap<String, Arc<NdiEndpoint>>> {
    ENDPOINTS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn clients() -> &'static Mutex<HashMap<String, Arc<NdiClientSession>>> {
    CLIENTS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn saved_pre_yolo_budget() -> &'static Mutex<Option<memory_budget::BudgetConfig>> {
    SAVED_PRE_YOLO_BUDGET.get_or_init(|| Mutex::new(None))
}

/// Reconcile the process-wide R16 memory budget mode against active YOLO
/// endpoints and YOLO receiver sessions, restoring the prior budget cleanly
/// once the last YOLO session stops.
fn sync_yolo_memory_budget() {
    let any_yolo_ep = endpoints()
        .lock()
        .unwrap()
        .values()
        .any(|ep| ep.yolo && !ep.is_stopped());
    let any_yolo_client = clients()
        .lock()
        .unwrap()
        .values()
        .any(|client| client.yolo && !client.is_stopped());
    let want_yolo = any_yolo_ep || any_yolo_client;
    let mut saved = saved_pre_yolo_budget().lock().unwrap();
    if want_yolo {
        if saved.is_none() {
            *saved = Some(memory_budget::shared_config());
        }
        memory_budget::apply_shared_config(memory_budget::BudgetConfig::new(
            memory_budget::ResourceMode::Yolo,
        ));
    } else if let Some(prev) = saved.take() {
        memory_budget::apply_shared_config(prev);
    }
}

fn refresh_program_interest() {
    PROGRAM_ACTIVE.store(
        endpoints()
            .lock()
            .unwrap()
            .values()
            .any(|ep| !ep.is_stopped()),
        Ordering::Relaxed,
    );
}

/// Look up a live NDI source endpoint by name.
pub fn endpoint(name: &str) -> Option<Arc<NdiEndpoint>> {
    endpoints().lock().unwrap().get(name).cloned()
}

/// Look up a live NDI receiver session by name.
pub fn client(name: &str) -> Option<Arc<NdiClientSession>> {
    clients().lock().unwrap().get(name).cloned()
}

/// Every live NDI receiver session as `(name, source label)` pairs, for the
/// Studio source listing.
pub fn established_sessions() -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = clients()
        .lock()
        .unwrap()
        .iter()
        .map(|(name, client)| (name.clone(), client.source_label()))
        .collect();
    out.sort_by(|left, right| left.0.cmp(&right.0));
    out
}

// ---------------------------------------------------------------------------
// The NDI source endpoint (send)
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct NdiEndpointConfig {
    pub name: String,
    pub bind: String,
    pub port: u16,
    pub yolo: bool,
}

/// One receiver connected to an [`NdiEndpoint`].
struct NdiSession {
    id: u64,
    remote: String,
    receiver_name: Mutex<Option<String>>,
    video_sent: AtomicU64,
    audio_sent: AtomicU64,
    video_errors: AtomicU64,
    audio_errors: AtomicU64,
    stopped: AtomicBool,
    control: Mutex<Option<TcpStream>>,
    readers: Mutex<Option<(JoinHandle<()>, JoinHandle<()>)>>,
}

/// A local NDI source: an mDNS-advertised TCP endpoint that streams the
/// Studio program to every receiver that connects.
pub struct NdiEndpoint {
    pub name: String,
    pub bind: String,
    pub port: u16,
    pub yolo: bool,
    listener: TcpListener,
    live: Arc<AtomicBool>,
    mdns: Mutex<Option<(mdns_sd::ServiceDaemon, String)>>,
    sessions: Mutex<Vec<Arc<NdiSession>>>,
    next_id: AtomicU64,
    accept: Mutex<Option<JoinHandle<()>>>,
}

impl NdiEndpoint {
    /// Bind the endpoint, register it on mDNS and start accepting receivers.
    pub fn start(config: NdiEndpointConfig) -> R<Arc<Self>> {
        let listener = TcpListener::bind((config.bind.as_str(), config.port)).map_err(|error| {
            format!("NDI endpoint bind {}:{} - {error}", config.bind, config.port)
        })?;
        let port = listener
            .local_addr()
            .map_err(|error| format!("NDI endpoint address: {error}"))?
            .port();
        listener
            .set_nonblocking(true)
            .map_err(|error| format!("NDI listener mode: {error}"))?;
        let endpoint = Arc::new(NdiEndpoint {
            name: config.name.clone(),
            bind: config.bind,
            port,
            yolo: config.yolo,
            listener,
            live: Arc::new(AtomicBool::new(true)),
            mdns: Mutex::new(None),
            sessions: Mutex::new(Vec::new()),
            next_id: AtomicU64::new(1),
            accept: Mutex::new(None),
        });
        register_mdns(&endpoint)?;
        let running = endpoint.clone();
        let handle = std::thread::Builder::new()
            .name(format!("ndi-accept-{}", endpoint.name))
            .spawn(move || running.accept_loop())
            .map_err(|error| format!("NDI accept thread: {error}"))?;
        *endpoint.accept.lock().unwrap() = Some(handle);
        endpoints()
            .lock()
            .unwrap()
            .insert(endpoint.name.clone(), endpoint.clone());
        refresh_program_interest();
        sync_yolo_memory_budget();
        Ok(endpoint)
    }

    pub fn is_stopped(&self) -> bool {
        !self.live.load(Ordering::Relaxed)
    }

    pub fn is_yolo(&self) -> bool {
        self.yolo
    }

    /// Stop the endpoint, drain every receiver session and leave the registry.
    pub fn stop(&self) {
        self.live.store(false, Ordering::Relaxed);
        let sessions: Vec<Arc<NdiSession>> = self.sessions.lock().unwrap().clone();
        for session in &sessions {
            session.stopped.store(true, Ordering::Relaxed);
            if let Some(control) = session.control.lock().unwrap().as_ref() {
                let _ = control.shutdown(Shutdown::Both);
            }
        }
        for session in sessions {
            if let Some((reader, writer)) = session.readers.lock().unwrap().take() {
                let _ = reader.join();
                let _ = writer.join();
            }
        }
        if let Some((daemon, fullname)) = self.mdns.lock().unwrap().take() {
            if let Ok(receiver) = daemon.unregister(&fullname) {
                let _ = receiver.recv_timeout(Duration::from_millis(500));
            }
            let _ = daemon.shutdown();
        }
        if let Some(handle) = self.accept.lock().unwrap().take() {
            let _ = handle.join();
        }
        endpoints().lock().unwrap().remove(&self.name);
        refresh_program_interest();
        sync_yolo_memory_budget();
    }

    /// The receiver sessions as JSON, for `status` and `sessions`.
    pub fn session_list(&self) -> Vec<Value> {
        self.sessions
            .lock()
            .unwrap()
            .iter()
            .map(|session| {
                json!({
                    "role": "ndi_receiver",
                    "remote": session.remote,
                    "receiver": session.receiver_name.lock().unwrap().clone()
                        .unwrap_or_else(|| "unknown".to_owned()),
                    "state": if session.stopped.load(Ordering::Relaxed) { "closing" } else { "connected" },
                    "video_packets": session.video_sent.load(Ordering::Relaxed),
                    "audio_packets": session.audio_sent.load(Ordering::Relaxed),
                    "video_errors": session.video_errors.load(Ordering::Relaxed),
                    "audio_errors": session.audio_errors.load(Ordering::Relaxed),
                })
            })
            .collect()
    }

    fn cleanup_session(&self, id: u64) {
        let mut sessions = self.sessions.lock().unwrap();
        if let Some(position) = sessions.iter().position(|session| session.id == id) {
            let session = sessions.remove(position);
            let control = {
                let mut guard = session.control.lock().unwrap();
                guard.take()
            };
            if let Some(control) = control {
                let _ = control.shutdown(Shutdown::Both);
            }
        }
    }

    fn accept_loop(self: &Arc<Self>) {
        while self.live.load(Ordering::Relaxed) {
            match self.listener.accept() {
                Ok((stream, addr)) => {
                    if !self.live.load(Ordering::Relaxed) {
                        break;
                    }
                    let endpoint = self.clone();
                    let _ = std::thread::Builder::new()
                        .name(format!("ndi-conn-{addr}"))
                        .spawn(move || endpoint.serve(stream));
                }
                Err(ref error) if error.kind() == ErrorKind::WouldBlock => {
                    std::thread::sleep(STOP_POLL);
                }
                Err(ref error) if error.kind() == ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
    }

    fn serve(self: &Arc<Self>, mut stream: TcpStream) {
        stream.set_nodelay(true).ok();
        let remote = stream
            .peer_addr()
            .map(|addr| addr.to_string())
            .unwrap_or_else(|_| "unknown".to_owned());
        // Read the receiver greeting (version, identify, enabled streams);
        // a silent peer is tolerated - the stream starts regardless.
        stream.set_read_timeout(Some(GREETING_TIMEOUT)).ok();
        let mut greeting = Greeting::default();
        let deadline = Instant::now() + GREETING_TIMEOUT * 3;
        while !greeting.complete() && Instant::now() < deadline {
            match read_packet(&mut stream) {
                Ok(packet) if packet.kind == KIND_TEXT => greeting.absorb(&packet.text_xml()),
                Ok(_) => {}
                Err(_) => break,
            }
        }
        stream.set_read_timeout(None).ok();
        if !self.live.load(Ordering::Relaxed) {
            return;
        }
        // Greet the receiver back, exactly as every NDI source does.
        if write_text_packet(&mut stream, &version_xml()).is_err()
            || write_text_packet(&mut stream, &identify_xml(&ndi_instance_name(&self.name)))
                .is_err()
        {
            return;
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let session = Arc::new(NdiSession {
            id,
            remote,
            receiver_name: Mutex::new(greeting.name),
            video_sent: AtomicU64::new(0),
            audio_sent: AtomicU64::new(0),
            video_errors: AtomicU64::new(0),
            audio_errors: AtomicU64::new(0),
            stopped: AtomicBool::new(false),
            control: Mutex::new(None),
            readers: Mutex::new(None),
        });
        let reader_stream = match stream.try_clone() {
            Ok(clone) => clone,
            Err(_) => return,
        };
        let writer_stream = match stream.try_clone() {
            Ok(clone) => clone,
            Err(_) => return,
        };
        let control_stream = match stream.try_clone() {
            Ok(clone) => clone,
            Err(_) => return,
        };
        *session.control.lock().unwrap() = Some(control_stream);
        self.sessions.lock().unwrap().push(session.clone());
        let reader = {
            let endpoint = self.clone();
            let session = session.clone();
            std::thread::Builder::new()
                .name(format!("ndi-read-{id}"))
                .spawn(move || session_read_loop(&endpoint, &session, reader_stream))
                .expect("NDI reader thread")
        };
        let writer = {
            let endpoint = self.clone();
            let session = session.clone();
            std::thread::Builder::new()
                .name(format!("ndi-write-{id}"))
                .spawn(move || session_write_loop(&endpoint, &session, writer_stream))
                .expect("NDI writer thread")
        };
        *session.readers.lock().unwrap() = Some((reader, writer));
    }
}

fn register_mdns(endpoint: &Arc<NdiEndpoint>) -> R<()> {
    let daemon = mdns_sd::ServiceDaemon::new()
        .map_err(|error| format!("NDI mDNS daemon: {error}"))?;
    let properties = [("groups", "public")];
    // mDNS requires the announcing host name to end with ".local.".
    let host_name = local_hostname();
    let host_name = if host_name.ends_with(".local.") {
        host_name
    } else {
        format!("{host_name}.local.")
    };
    let info = mdns_sd::ServiceInfo::new(
        SERVICE_TYPE,
        &ndi_instance_name(&endpoint.name),
        &host_name,
        (),
        endpoint.port,
        &properties[..],
    )
    .map_err(|error| format!("NDI mDNS service info: {error}"))?
    .enable_addr_auto();
    let fullname = info.get_fullname().to_owned();
    daemon
        .register(info)
        .map_err(|error| format!("NDI mDNS register: {error}"))?;
    *endpoint.mdns.lock().unwrap() = Some((daemon, fullname));
    Ok(())
}

/// The receiver greeting collected before a session starts streaming.
#[derive(Default)]
struct Greeting {
    name: Option<String>,
    done: bool,
}

impl Greeting {
    fn complete(&self) -> bool {
        self.done
    }

    fn absorb(&mut self, xml: &str) {
        if self.done {
            return;
        }
        if let Some(name) = xml_attr(xml, "ndi_identify", "name") {
            self.name = Some(name);
            self.done = true;
        }
    }
}

/// Drain receiver traffic (tally, enabled-stream changes) and detect the
/// disconnect that ends the session.
fn session_read_loop(endpoint: &Arc<NdiEndpoint>, session: &Arc<NdiSession>, mut stream: TcpStream) {
    stream.set_read_timeout(None).ok();
    stream.set_nonblocking(false).ok();
    loop {
        if session.stopped.load(Ordering::Relaxed) {
            break;
        }
        match read_packet(&mut stream) {
            Ok(packet) if packet.kind == KIND_TEXT => {
                let xml = packet.text_xml();
                if let Some(on_program) = xml_flag(&xml, "ndi_tally", "on_program") {
                    // Tally state is reported through the receiver name channel;
                    // keeping it here lets a future on-air indicator read it.
                    let _ = on_program;
                }
            }
            Ok(_) => {} // receivers do not send media
            Err(_) => break,
        }
    }
    session.stopped.store(true, Ordering::Relaxed);
    let _ = stream.shutdown(Shutdown::Both);
    endpoint.cleanup_session(session.id);
}

/// Stream every published program frame and audio chunk to one receiver.
fn session_write_loop(endpoint: &Arc<NdiEndpoint>, session: &Arc<NdiSession>, mut stream: TcpStream) {
    stream.set_write_timeout(Some(WRITE_TIMEOUT)).ok();
    stream.set_nonblocking(false).ok();
    let mut last_video = 0u64;
    let mut last_audio = 0u64;
    while !session.stopped.load(Ordering::Relaxed) && endpoint.live.load(Ordering::Relaxed) {
        let (video, audio) = wait_for_program(last_video, last_audio, FEED_POLL);
        if let Some((frame, version)) = video {
            match encoded_program(version) {
                Some((encoded_version, payload)) => {
                    let (header_size, block) = build_video_block(&frame, &payload);
                    if write_packet(
                        &mut stream,
                        VERSION_VIDEO,
                        KIND_VIDEO,
                        header_size,
                        &block,
                    )
                    .is_err()
                    {
                        session.video_errors.fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                    session.video_sent.fetch_add(1, Ordering::Relaxed);
                    last_video = encoded_version.max(version);
                }
                None => {
                    session.video_errors.fetch_add(1, Ordering::Relaxed);
                    last_video = version;
                }
            }
        }
        if let Some((chunk, version)) = audio {
            match build_audio_block(&chunk) {
                Ok((header_size, block)) => {
                    if write_packet(
                        &mut stream,
                        VERSION_AUDIO,
                        KIND_AUDIO,
                        header_size,
                        &block,
                    )
                    .is_err()
                    {
                        session.audio_errors.fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                    session.audio_sent.fetch_add(1, Ordering::Relaxed);
                }
                Err(_) => {
                    session.audio_errors.fetch_add(1, Ordering::Relaxed);
                }
            }
            last_audio = version;
        }
    }
    session.stopped.store(true, Ordering::Relaxed);
    let _ = stream.shutdown(Shutdown::Both);
    endpoint.cleanup_session(session.id);
}

// ---------------------------------------------------------------------------
// The NDI receiver (receive)
// ---------------------------------------------------------------------------

#[derive(Clone, Default)]
pub(crate) struct ClientStats {
    video_packets: u64,
    audio_packets: u64,
    text_packets: u64,
    frames: u64,
    audio_chunks: u64,
    decode_errors: u64,
    last_error: String,
}

/// Resolve an NDI target - `ndi://host:port`, `host:port`, or a discovered
/// source name - to `(host, port)`.
pub fn resolve_ndi_target(target: &str) -> R<(String, u16)> {
    let trimmed = target.trim();
    let lower = trimmed.to_ascii_lowercase();
    let stripped = if lower.starts_with("ndi://") {
        &trimmed["ndi://".len()..]
    } else {
        trimmed
    };
    if stripped.is_empty() {
        return Err("empty NDI target".into());
    }
    if !stripped.contains(':') {
        if let Some(found) = discovered_target(stripped) {
            return Ok(found);
        }
        return Err(format!(
            "NDI target {target} is neither host:port nor a discovered source name"
        ));
    }
    let (host, port) = stripped
        .rsplit_once(':')
        .ok_or_else(|| format!("NDI target {target} has no port"))?;
    if host.is_empty() {
        return Err(format!("NDI target {target} has no host"));
    }
    let port: u16 = port
        .parse()
        .map_err(|_| format!("NDI target {target} has an invalid port"))?;
    Ok((host.to_owned(), port))
}

/// One connected NDI receiver session: a live receive of a remote source.
pub struct NdiClientSession {
    pub name: String,
    pub url: String,
    pub host: String,
    pub port: u16,
    pub yolo: bool,
    live: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    started: Instant,
    handshake: AtomicBool,
    source_name: Mutex<Option<String>>,
    source_version: Mutex<Option<String>>,
    latest: Mutex<Option<Frame>>,
    frame_version: AtomicU64,
    audio: Mutex<VecDeque<(u64, AudioChunk)>>,
    stats: Mutex<ClientStats>,
    stream: Mutex<Option<TcpStream>>,
    reader: Mutex<Option<JoinHandle<()>>>,
}

impl NdiClientSession {
    /// Connect to an NDI source, greet it, and start receiving in background.
    pub fn connect(name: &str, target: &str, yolo: bool, timeout: Duration) -> R<Arc<Self>> {
        let (host, port) = resolve_ndi_target(target)?;
        let address = (host.as_str(), port)
            .to_socket_addrs()
            .map_err(|error| format!("NDI resolve {host}:{port} - {error}"))?
            .next()
            .ok_or_else(|| format!("NDI host {host} resolves to no address"))?;
        let mut stream = TcpStream::connect_timeout(&address, timeout)
            .map_err(|error| format!("NDI connect {host}:{port} - {error}"))?;
        stream
            .set_nodelay(true)
            .map_err(|error| format!("NDI socket mode: {error}"))?;
        // Greet the source the way every NDI receiver does.
        write_text_packet(&mut stream, &version_xml())?;
        write_text_packet(&mut stream, &identify_xml(&local_hostname()))?;
        write_text_packet(&mut stream, VIDEO_QUALITY_XML)?;
        write_text_packet(&mut stream, ENABLED_STREAMS_XML)?;
        let session = Arc::new(NdiClientSession {
            name: name.to_owned(),
            url: target.to_owned(),
            host,
            port,
            yolo,
            live: Arc::new(AtomicBool::new(true)),
            stop: Arc::new(AtomicBool::new(false)),
            started: Instant::now(),
            handshake: AtomicBool::new(false),
            source_name: Mutex::new(None),
            source_version: Mutex::new(None),
            latest: Mutex::new(None),
            frame_version: AtomicU64::new(0),
            audio: Mutex::new(VecDeque::new()),
            stats: Mutex::new(ClientStats::default()),
            stream: Mutex::new(None),
            reader: Mutex::new(None),
        });
        let reader_stream = stream
            .try_clone()
            .map_err(|error| format!("NDI stream clone: {error}"))?;
        *session.stream.lock().unwrap() = Some(stream);
        let reader = {
            let session = session.clone();
            std::thread::Builder::new()
                .name(format!("ndi-recv-{}", session.name))
                .spawn(move || session.read_loop(reader_stream))
                .map_err(|error| format!("NDI receiver thread: {error}"))?
        };
        *session.reader.lock().unwrap() = Some(reader);
        Ok(session)
    }

    pub fn is_live(&self) -> bool {
        self.live.load(Ordering::Relaxed)
    }

    pub fn is_established(&self) -> bool {
        self.is_live() && self.handshake.load(Ordering::Relaxed)
    }

    pub fn is_stopped(&self) -> bool {
        !self.live.load(Ordering::Relaxed)
    }

    /// The remote source's advertised name, or this session's own name.
    pub fn source_label(&self) -> String {
        self.source_name
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(|| self.name.clone())
    }

    pub fn source_version(&self) -> Option<String> {
        self.source_version.lock().unwrap().clone()
    }

    pub fn stats_snapshot(&self) -> ClientStats {
        self.stats.lock().unwrap().clone()
    }

    /// The latest received frame - the same always-newest pattern the SRT and
    /// network sources use.
    pub fn take_frame(&self) -> Option<Frame> {
        self.latest.lock().unwrap().clone()
    }

    /// Drain queued audio up to `pts_ms`, concatenated into one chunk.
    pub fn take_audio(&self, pts_ms: u64) -> Option<AudioChunk> {
        let mut queue = self.audio.lock().unwrap();
        let mut samples: Vec<i16> = Vec::new();
        let mut meta: Option<(u32, u16)> = None;
        while let Some((pts, _)) = queue.front() {
            if *pts > pts_ms {
                break;
            }
            let (_, chunk) = queue.pop_front().expect("front checked");
            if meta.is_none() {
                meta = Some((chunk.sample_rate, chunk.channels));
            }
            samples.extend_from_slice(&chunk.samples);
        }
        let (sample_rate, channels) = meta?;
        if samples.is_empty() {
            return None;
        }
        Some(AudioChunk {
            sample_rate,
            channels,
            samples,
        })
    }

    /// Disconnect: stop the reader and close the socket.
    pub fn disconnect(&self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(stream) = self.stream.lock().unwrap().as_ref() {
            let _ = stream.shutdown(Shutdown::Both);
        }
        if let Some(reader) = self.reader.lock().unwrap().take() {
            let _ = reader.join();
        }
        self.live.store(false, Ordering::Relaxed);
    }

    fn decode_video(&self, packet: &NdiPacket) -> R<(u32, u32, Vec<u8>)> {
        let info = parse_video_header(&packet.header)?;
        let bgra = decode_video_payload(&packet.payload, &info.fourcc, info.width, info.height)?;
        Ok((info.width, info.height, bgra))
    }

    fn read_loop(self: &Arc<Self>, mut stream: TcpStream) {
        stream.set_read_timeout(None).ok();
        stream.set_nonblocking(false).ok();
        loop {
            if self.stop.load(Ordering::Relaxed) {
                break;
            }
            match read_packet(&mut stream) {
                Ok(packet) => {
                    let mut stats = self.stats.lock().unwrap();
                    match packet.kind {
                        KIND_VIDEO => {
                            stats.video_packets += 1;
                            match self.decode_video(&packet) {
                                Ok((width, height, bgra)) => {
                                    let pts = self.started.elapsed().as_millis() as u64;
                                    match Frame::from_bgra(width, height, pts, bgra) {
                                        Ok(frame) => {
                                            *self.latest.lock().unwrap() = Some(frame);
                                            self.frame_version.fetch_add(1, Ordering::Relaxed);
                                            stats.frames += 1;
                                        }
                                        Err(error) => {
                                            stats.decode_errors += 1;
                                            stats.last_error = error;
                                        }
                                    }
                                }
                                Err(error) => {
                                    stats.decode_errors += 1;
                                    stats.last_error = error;
                                }
                            }
                        }
                        KIND_AUDIO => {
                            stats.audio_packets += 1;
                            match audio_chunk_from_packet(&packet) {
                                Ok(chunk) => {
                                    let pts = self.started.elapsed().as_millis() as u64;
                                    let mut queue = self.audio.lock().unwrap();
                                    while queue.len() >= AUDIO_QUEUE_CAP {
                                        queue.pop_front();
                                    }
                                    queue.push_back((pts, chunk));
                                    stats.audio_chunks += 1;
                                }
                                Err(error) => {
                                    stats.decode_errors += 1;
                                    stats.last_error = error;
                                }
                            }
                        }
                        _ => {
                            stats.text_packets += 1;
                            let xml = packet.text_xml();
                            if let Some(name) = xml_attr(&xml, "ndi_identify", "name") {
                                *self.source_name.lock().unwrap() = Some(name);
                                self.handshake.store(true, Ordering::Relaxed);
                            }
                            if xml.contains("<ndi_version") {
                                let version = xml_attr(&xml, "ndi_version", "sdk")
                                    .map(|sdk| format!("sdk {sdk}"))
                                    .unwrap_or_else(|| "ndi_version".to_owned());
                                *self.source_version.lock().unwrap() = Some(version);
                            }
                        }
                    }
                }
                Err(error) => {
                    self.stats.lock().unwrap().last_error = error;
                    break;
                }
            }
        }
        self.live.store(false, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------
// Scene source integration
// ---------------------------------------------------------------------------

#[derive(Debug, PartialEq, Eq)]
pub enum NdiSourceTarget {
    /// A named receiver session from the global registry.
    Local { name: String },
    /// A direct remote URL.
    RemoteUrl(String),
}

/// Parse an NDI Studio scene source id (`ndi:<name>` or `ndi://host:port`)
/// into a registry name or a direct remote URL.
pub fn parse_source_target(id: &str) -> R<NdiSourceTarget> {
    let trimmed = id.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("ndi://") {
        let target = trimmed["ndi://".len()..].trim();
        if target.is_empty() {
            return Err(format!("{id} is missing its NDI host"));
        }
        resolve_ndi_target(trimmed)?;
        return Ok(NdiSourceTarget::RemoteUrl(trimmed.to_owned()));
    }
    let rest = trimmed
        .strip_prefix("ndi:")
        .ok_or_else(|| format!("{id} is not an NDI scene source"))?;
    if rest.is_empty() {
        return Err(format!("NDI scene source {id} is missing its name"));
    }
    Ok(NdiSourceTarget::Local {
        name: rest.to_owned(),
    })
}

enum NdiFrameSourceMode {
    /// A named receiver session from the global registry.
    Local { client: Arc<NdiClientSession> },
    /// A direct remote session owned by this source.
    Direct(Arc<NdiClientSession>),
}

/// A scene layer fed by an NDI receiver session.
pub struct NdiFrameSource {
    mode: NdiFrameSourceMode,
    stop: Arc<AtomicBool>,
}

impl NdiFrameSource {
    /// Connect a scene source to a named NDI receiver session, resolving the
    /// name through the registry or the last discovery cache.
    pub fn connect_local(name: &str, stop: Arc<AtomicBool>) -> R<Self> {
        let client = match client(name) {
            Some(client) => client,
            None => {
                let (host, port) = discovered_target(name).ok_or_else(|| {
                    format!(
                        "NDI source {name} is not connected; run the ndi_studio discover or connect action first"
                    )
                })?;
                let created =
                    NdiClientSession::connect(name, &format!("{host}:{port}"), false, CONNECT_TIMEOUT)?;
                let previous = clients().lock().unwrap().insert(name.to_owned(), created.clone());
                if let Some(old) = previous {
                    old.disconnect();
                }
                sync_yolo_memory_budget();
                created
            }
        };
        Ok(Self {
            mode: NdiFrameSourceMode::Local { client },
            stop,
        })
    }

    /// Connect a scene source directly to a remote NDI URL.
    pub fn connect_url(url: &str, stop: Arc<AtomicBool>) -> R<Self> {
        let (host, port) = resolve_ndi_target(url)?;
        let client = NdiClientSession::connect(
            "direct",
            &format!("{host}:{port}"),
            false,
            CONNECT_TIMEOUT,
        )?;
        Ok(Self {
            mode: NdiFrameSourceMode::Direct(client),
            stop,
        })
    }
}

impl FrameSource for NdiFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        if self.stop.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let client = match &self.mode {
            NdiFrameSourceMode::Local { client } => client.clone(),
            NdiFrameSourceMode::Direct(client) => client.clone(),
        };
        Ok(client.take_frame())
    }

    fn take_audio(&mut self, pts_ms: u64) -> R<Option<AudioChunk>> {
        if self.stop.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let client = match &self.mode {
            NdiFrameSourceMode::Local { client } => client.clone(),
            NdiFrameSourceMode::Direct(client) => client.clone(),
        };
        Ok(client.take_audio(pts_ms))
    }
}

impl Drop for NdiFrameSource {
    fn drop(&mut self) {
        if let NdiFrameSourceMode::Direct(client) = &self.mode {
            client.disconnect();
        }
    }
}

// ---------------------------------------------------------------------------
// The ndi_studio operation
// ---------------------------------------------------------------------------

fn optional_text(value: &Value, key: &str) -> Option<String> {
    value
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_owned)
}

fn optional_u64(value: &Value, key: &str) -> Option<u64> {
    value.get(key).and_then(Value::as_u64)
}

fn optional_bool(value: &Value, key: &str) -> Option<bool> {
    value.get(key).and_then(Value::as_bool)
}

fn resource_mode() -> &'static str {
    memory_budget::shared_config().mode.key()
}

/// Drive the `ndi_studio` operation: discover, start, stop, status, sessions,
/// connect and disconnect.
pub fn operation(x: &Value) -> Result<Value, String> {
    let action = optional_text(x, "action")
        .unwrap_or_else(|| "status".to_owned())
        .to_ascii_lowercase();
    let name = optional_text(x, "name").unwrap_or_else(|| DEFAULT_ENDPOINT.to_owned());
    match action.as_str() {
        "discover" => {
            let timeout_ms = optional_u64(x, "timeout_ms")
                .filter(|millis| *millis > 0)
                .unwrap_or(DISCOVER_TIMEOUT.as_millis() as u64);
            let sources = discover(Duration::from_millis(timeout_ms))?;
            Ok(json!({
                "action": "discover",
                "count": sources.len(),
                "sources": sources.iter().map(|source| json!({
                    "name": source.name,
                    "instance": source.instance,
                    "host": source.host,
                    "port": source.port,
                })).collect::<Vec<_>>(),
                "resource_mode": resource_mode(),
            }))
        }
        "start" => {
            let bind = optional_text(x, "bind").unwrap_or_else(|| "0.0.0.0".to_owned());
            let port = optional_u64(x, "port").unwrap_or(0) as u16;
            let yolo = optional_bool(x, "yolo").unwrap_or(false);
            // Stop any endpoint of the same name first so the restart is clean.
            if let Some(existing) = endpoint(&name) {
                existing.stop();
            }
            let started = NdiEndpoint::start(NdiEndpointConfig {
                name: name.clone(),
                bind,
                port,
                yolo,
            })?;
            Ok(json!({
                "endpoint": started.name,
                "bind": started.bind,
                "port": started.port,
                "state": "listening",
                "program": program_has_frame(),
                "resource_mode": if started.yolo { "yolo" } else { "standard" },
            }))
        }
        "stop" => match endpoint(&name) {
            Some(existing) => {
                existing.stop();
                Ok(json!({
                    "endpoint": name,
                    "state": "stopped",
                    "resource_mode": resource_mode(),
                }))
            }
            None => Ok(json!({
                "endpoint": name,
                "state": "absent",
                "resource_mode": resource_mode(),
            })),
        },
        "connect" => {
            let url = optional_text(x, "url").ok_or("NDI receiver connect requires a non-empty url")?;
            let yolo = optional_bool(x, "yolo").unwrap_or(false);
            let (host, port) = resolve_ndi_target(&url)?;
            // Connect the replacement before dropping the previous session so
            // a failed connect never tears down a live feed.
            let client =
                NdiClientSession::connect(&name, &format!("{host}:{port}"), yolo, CONNECT_TIMEOUT)?;
            let previous = clients().lock().unwrap().insert(name.clone(), client.clone());
            if let Some(old) = previous {
                old.disconnect();
            }
            sync_yolo_memory_budget();
            Ok(json!({
                "endpoint": client.name,
                "role": "receiver",
                "url": client.url,
                "host": host,
                "port": port,
                "state": if client.is_established() { "connected" } else { "pending" },
                "resource_mode": if client.yolo { "yolo" } else { "standard" },
            }))
        }
        "disconnect" => {
            let removed = clients().lock().unwrap().remove(&name);
            match removed {
                Some(existing) => {
                    existing.disconnect();
                    sync_yolo_memory_budget();
                    Ok(json!({
                        "endpoint": name,
                        "role": "receiver",
                        "state": "disconnected",
                        "resource_mode": resource_mode(),
                    }))
                }
                None => Ok(json!({
                    "endpoint": name,
                    "role": "receiver",
                    "state": "absent",
                    "resource_mode": resource_mode(),
                })),
            }
        }
        "status" => {
            if let Some(existing) = endpoint(&name) {
                let mut obj = json!({
                    "endpoint": existing.name,
                    "bind": existing.bind,
                    "port": existing.port,
                    "state": if existing.is_stopped() { "stopped" } else { "listening" },
                    "program": program_has_frame(),
                    "resource_mode": if existing.is_yolo() { "yolo" } else { "standard" },
                    "sessions": existing.session_list(),
                });
                if let Some(receiver) = client(&name) {
                    let stats = receiver.stats_snapshot();
                    obj["receiver"] = json!({
                        "url": receiver.url,
                        "source": receiver.source_label(),
                        "state": if receiver.is_established() { "connected" } else if receiver.is_live() { "pending" } else { "stopped" },
                        "video_packets": stats.video_packets,
                        "audio_packets": stats.audio_packets,
                        "frames": stats.frames,
                        "audio_chunks": stats.audio_chunks,
                    });
                }
                Ok(obj)
            } else if let Some(receiver) = client(&name) {
                let stats = receiver.stats_snapshot();
                Ok(json!({
                    "endpoint": receiver.name,
                    "role": "receiver",
                    "url": receiver.url,
                    "host": receiver.host,
                    "port": receiver.port,
                    "source": receiver.source_label(),
                    "source_version": receiver.source_version(),
                    "state": if receiver.is_established() { "connected" } else if receiver.is_live() { "pending" } else { "stopped" },
                    "resource_mode": if receiver.yolo { "yolo" } else { "standard" },
                    "video_packets": stats.video_packets,
                    "audio_packets": stats.audio_packets,
                    "text_packets": stats.text_packets,
                    "frames": stats.frames,
                    "audio_chunks": stats.audio_chunks,
                    "decode_errors": stats.decode_errors,
                    "last_error": stats.last_error,
                }))
            } else {
                Ok(json!({
                    "endpoint": name,
                    "state": "absent",
                    "resource_mode": resource_mode(),
                    "sessions": [],
                }))
            }
        }
        "sessions" => {
            let mut out = Vec::new();
            let mut found = false;
            if let Some(existing) = endpoint(&name) {
                found = true;
                out.extend(existing.session_list());
            }
            if let Some(receiver) = client(&name) {
                found = true;
                let stats = receiver.stats_snapshot();
                out.push(json!({
                    "role": "ndi_receiver",
                    "resource": receiver.name,
                    "url": receiver.url,
                    "state": if receiver.is_established() { "connected" } else if receiver.is_live() { "pending" } else { "stopped" },
                    "video_packets": stats.video_packets,
                    "audio_packets": stats.audio_packets,
                    "frames": stats.frames,
                    "audio_chunks": stats.audio_chunks,
                }));
            }
            if !found {
                return Err(format!("NDI endpoint or receiver {name} is not running"));
            }
            Ok(json!({
                "endpoint": name,
                "resource_mode": resource_mode(),
                "sessions": out,
            }))
        }
        other => Err(format!("Unknown NDI action {other}")),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Serialises the tests that touch the process-wide endpoint registry,
    /// program feed, and discovery cache so parallel runs cannot observe
    /// each other's endpoints, frames, or sources. Poison is ignored so one
    /// failing test cannot cascade into the others.
    static GLOBAL_STATE: Mutex<()> = Mutex::new(());

    fn global_state() -> std::sync::MutexGuard<'static, ()> {
        GLOBAL_STATE.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// A real captured NDI text block (SDK 5.5.3) - the Type 1 reference.
    fn type1_capture() -> (Vec<u8>, Vec<u8>) {
        (
            vec![
                149, 6, 41, 151, 207, 93, 121, 59, 197, 203, 72, 41, 24, 15, 21, 178, 103, 230,
                30, 141, 146, 101, 1, 36, 91, 209, 55, 192, 74, 202, 221, 85, 170, 10, 12, 50,
                206, 78, 6, 245, 251, 208, 94, 149, 18, 215, 88, 195, 44, 238, 37, 124, 109, 186,
                4, 230, 113, 172, 99, 222, 42, 52, 36, 25, 171, 99, 145, 32, 129, 178, 177, 126,
                132, 155, 7, 107, 25, 174, 39, 175, 188,
            ],
            {
                let mut expected = vec![0u8; 8];
                expected.extend_from_slice(
                    b"<ndi_version text=\"3\" video=\"5\" audio=\"4\" sdk=\"5.5.3\" platform=\"LINUX\"/>\0",
                );
                expected
            },
        )
    }

    /// A real captured NDI video header (SHQ2) - the Type 2 reference.
    fn type2_capture() -> (Vec<u8>, Vec<u8>) {
        (
            vec![
                233, 100, 241, 22, 71, 237, 67, 214, 159, 81, 45, 219, 196, 196, 115, 101, 193,
                217, 237, 85, 56, 236, 206, 163, 253, 59, 47, 110, 105, 27, 24, 56, 91, 158, 144,
                69, 143, 214, 199, 1, 60, 218, 125, 131, 231, 185, 68, 99, 41, 157, 66, 169, 210,
                17, 87, 62, 105,
            ],
            vec![
                83, 72, 81, 50, 32, 2, 0, 0, 20, 2, 0, 0, 24, 0, 0, 0, 1, 0, 0, 0, 67, 164, 130,
                63, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 122, 233, 121, 101, 0, 0, 0,
                0, 62, 26, 146, 204, 10, 124, 60, 0, 0,
            ],
        )
    }

    #[test]
    fn scrambler_type1_roundtrips_and_matches_the_captured_vector() {
        let (scrambled, expected) = type1_capture();
        let seed = scrambled.len() as u32;
        let mut decoded = scrambled.clone();
        Scrambler::Type1.unscramble(&mut decoded, seed);
        assert_eq!(decoded, expected);

        let mut encoded = expected.clone();
        Scrambler::Type1.scramble(&mut encoded, seed);
        assert_eq!(encoded, scrambled);
    }

    #[test]
    fn scrambler_type2_roundtrips_and_matches_the_captured_vector() {
        let (scrambled, expected) = type2_capture();
        let mut decoded = scrambled.clone();
        Scrambler::Type2.unscramble(&mut decoded, 58786);
        assert_eq!(decoded, expected);

        let mut encoded = expected.clone();
        Scrambler::Type2.scramble(&mut encoded, 58786);
        assert_eq!(encoded, scrambled);
    }

    #[test]
    fn scrambler_selection_follows_the_wire_versions() {
        assert!(matches!(Scrambler::new(KIND_VIDEO, VERSION_VIDEO), Scrambler::Type2));
        assert!(matches!(Scrambler::new(KIND_AUDIO, VERSION_AUDIO), Scrambler::Type2));
        assert!(matches!(Scrambler::new(KIND_TEXT, VERSION_TEXT), Scrambler::Type1));
        // A legacy video version 3 falls back to Type 1, as the references do.
        assert!(matches!(Scrambler::new(KIND_VIDEO, 3), Scrambler::Type1));
    }

    #[test]
    fn text_packets_roundtrip_through_the_framing_codec() {
        let xml = "<ndi_identify name=\"TEST HOST (unit)\"/>";
        let mut block = text_block(xml);
        let seed = block.len() as u32;
        // Unscramble the way a receiver does: the whole text block.
        Scrambler::new(KIND_TEXT, VERSION_TEXT).unscramble(&mut block, seed);
        assert_eq!(&block[..8], &[0u8; 8]);
        let payload = &block[8..];
        let end = payload.iter().position(|byte| *byte == 0).unwrap();
        assert_eq!(&payload[..end], xml.as_bytes());
        assert_eq!(payload[end], 0);
    }

    #[test]
    fn video_and_audio_headers_roundtrip() {
        let header = video_header(b"SHQ2", 640, 480, 1234567890);
        assert_eq!(header.len(), VIDEO_HEADER_FIXED + 1);
        let info = parse_video_header(&header).expect("video header");
        assert_eq!(&info.fourcc, b"SHQ2");
        assert_eq!(info.width, 640);
        assert_eq!(info.height, 480);
        assert_eq!(
            u32::from_le_bytes(header[12..16].try_into().unwrap()),
            PROGRAM_FPS_NUM
        );
        assert_eq!(
            u32::from_le_bytes(header[28..32].try_into().unwrap()),
            1 // progressive
        );

        let audio = audio_header(b"sowt", 960, 2, 48_000);
        let info = parse_audio_header(&audio).expect("audio header");
        assert_eq!(&info.fourcc, b"sowt");
        assert_eq!(info.samples, 960);
        assert_eq!(info.channels, 2);
        assert_eq!(info.sample_rate, 48_000);
    }

    /// A real test pattern: colour quadrants plus a gradient, 160x96.
    fn test_pattern(pts_ms: u64) -> Frame {
        let (width, height) = (160u32, 96u32);
        let mut bgra = vec![0u8; (width * height * 4) as usize];
        for y in 0..height {
            for x in 0..width {
                let offset = ((y * width + x) * 4) as usize;
                let (blue, green, red): (u8, u8, u8) = if y < height / 2 {
                    if x < width / 2 {
                        (220, 40, 40)
                    } else {
                        (40, 200, 60)
                    }
                } else if x < width / 2 {
                    (60, 80, 210)
                } else {
                    (
                        (20 + (x % 32) * 6) as u8,
                        (90 + (y % 32) * 4) as u8,
                        (160 + (x % 16) * 5) as u8,
                    )
                };
                bgra[offset] = blue;
                bgra[offset + 1] = green;
                bgra[offset + 2] = red;
                bgra[offset + 3] = 255;
            }
        }
        Frame::from_bgra(width, height, pts_ms, bgra).expect("test pattern")
    }

    /// Mean absolute per-channel error between two BGRA frames.
    fn mean_error(left: &Frame, right: &Frame) -> f64 {
        assert_eq!(left.bgra.len(), right.bgra.len());
        let total: u64 = left
            .bgra
            .iter()
            .zip(&right.bgra)
            .map(|(a, b)| u64::from(a.abs_diff(*b)))
            .sum();
        total as f64 / left.bgra.len() as f64
    }

    #[test]
    fn shq2_payload_roundtrips_a_real_frame() {
        let frame = test_pattern(0);
        let payload = encode_video_payload(&frame).expect("encode");
        assert!(!payload.is_empty());
        let decoded = decode_video_payload(&payload, b"SHQ2", frame.width, frame.height)
            .expect("decode");
        let round = Frame::from_bgra(frame.width, frame.height, 0, decoded).expect("frame");
        // SpeedHQ is lossy: at Q98 the reference implementations measure
        // roughly 45 dB PSNR, so assert a tight per-channel error bound.
        assert!(mean_error(&frame, &round) < 6.0, "SHQ2 roundtrip error");
        assert_eq!(round.width, frame.width);
        assert_eq!(round.height, frame.height);
    }

    #[test]
    fn program_feed_publishes_and_encodes_once() {
        let _guard = global_state();
        let frame = test_pattern(10);
        let chunk = AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: vec![1_000, -1_000, 2_000, -2_000],
        };
        publish_program(&frame, Some(&chunk));
        let (video, audio) = wait_for_program(0, 0, Duration::from_millis(500));
        let (video_frame, video_version) = video.expect("video update");
        let (audio_chunk, _) = audio.expect("audio update");
        assert_eq!(video_frame.width, frame.width);
        assert_eq!(audio_chunk.samples, chunk.samples);

        let (first_version, first_payload) = encoded_program(video_version).expect("encode");
        let (second_version, second_payload) = encoded_program(first_version).expect("cache");
        assert_eq!(first_version, second_version);
        assert_eq!(first_payload, second_payload);

        // A newer publish invalidates the cache and wakes the waiter.
        let newer = test_pattern(20);
        publish_program(&newer, None);
        let (video, _) = wait_for_program(first_version, 0, Duration::from_millis(500));
        assert!(video.is_some());
        let (_, newer_version) = video.expect("newer video");
        let (encoded_version, payload) = encoded_program(newer_version).expect("re-encode");
        assert_eq!(encoded_version, newer_version);
        // The cache was invalidated: the re-encode must use the newer frame.
        assert_eq!(payload, encode_video_payload(&newer).expect("encode"));
    }

    #[test]
    fn target_resolution_accepts_urls_names_and_host_ports() {
        assert_eq!(
            resolve_ndi_target("ndi://127.0.0.1:5961").expect("url"),
            ("127.0.0.1".to_owned(), 5961)
        );
        assert_eq!(
            resolve_ndi_target("10.0.0.5:1234").expect("host:port"),
            ("10.0.0.5".to_owned(), 1234)
        );
        assert!(resolve_ndi_target("not-a-source").is_err());
        assert!(resolve_ndi_target("ndi://").is_err());

        assert_eq!(
            parse_source_target("ndi:cam").expect("local"),
            NdiSourceTarget::Local {
                name: "cam".to_owned()
            }
        );
        assert_eq!(
            parse_source_target("ndi://cam.local:5961").expect("remote"),
            NdiSourceTarget::RemoteUrl("ndi://cam.local:5961".to_owned())
        );
        assert!(parse_source_target("whep:default/program").is_err());
    }

    #[test]
    fn instance_names_yield_source_names() {
        assert_eq!(
            source_name_from_instance("BODHI (cam1)._ndi._tcp.local."),
            "cam1"
        );
        assert_eq!(source_name_from_instance("BODHI"), "BODHI");
    }

    #[test]
    fn operation_surface_rejects_unknown_actions_and_reports_absence() {
        let error = operation(&json!({"action": "teleport", "name": "nobody"}))
            .expect_err("unknown action");
        assert!(error.contains("Unknown NDI action"), "{error}");

        let absent = operation(&json!({"action": "status", "name": "never-started"}))
            .expect("absent status");
        assert_eq!(absent["state"], "absent");
        assert_eq!(absent["sessions"].as_array().unwrap().len(), 0);

        let missing = operation(&json!({"action": "connect", "name": "x"}))
            .expect_err("connect without url");
        assert!(missing.contains("non-empty url"), "{missing}");
    }

    /// Drive a full in-process NDI session: endpoint, receiver, real frames
    /// and real audio through the wire codec.
    #[test]
    fn endpoint_and_receiver_exchange_real_program_material() {
        let _guard = global_state();
        let frame = test_pattern(0);
        let samples: Vec<i16> = (0..1_920i32)
            .map(|index| {
                (24_000.0 * ((2.0 * std::f32::consts::PI * 440.0 * index as f32) / 48_000.0).sin())
                    .round() as i16
            })
            .collect();
        let chunk = AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: samples
                .iter()
                .flat_map(|sample| [*sample, *sample])
                .collect(),
        };

        let endpoint = NdiEndpoint::start(NdiEndpointConfig {
            name: "ndi-unit-test".to_owned(),
            bind: "127.0.0.1".to_owned(),
            port: 0,
            yolo: false,
        })
        .expect("endpoint start");
        assert!(endpoint.port > 0);
        assert!(program_interest());

        let client = NdiClientSession::connect(
            "ndi-unit-test-view",
            &format!("127.0.0.1:{}", endpoint.port),
            false,
            CONNECT_TIMEOUT,
        )
        .expect("client connect");

        // Publish the program after the receiver is connected.
        publish_program(&frame, Some(&chunk));

        // Wait for the handshake, the frame and the audio.
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            let stats = client.stats_snapshot();
            if client.is_established() && stats.frames >= 1 && stats.audio_chunks >= 1 {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(client.is_established(), "NDI handshake completed");
        let source = client.source_label();
        assert!(source.contains("ndi-unit-test"), "source name: {source}");

        let received = client.take_frame().expect("received frame");
        assert_eq!(received.width, frame.width);
        assert_eq!(received.height, frame.height);
        assert!(
            mean_error(&frame, &received) < 6.0,
            "received frame error {}",
            mean_error(&frame, &received)
        );

        let audio = client.take_audio(u64::MAX).expect("received audio");
        assert_eq!(audio.sample_rate, 48_000);
        assert_eq!(audio.channels, 2);
        // sowt is bit-exact 16-bit PCM on the wire.
        assert_eq!(audio.samples, chunk.samples);

        // The endpoint reports the receiver session.
        let sessions = endpoint.session_list();
        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0]["role"], "ndi_receiver");
        assert!(sessions[0]["video_packets"].as_u64().unwrap_or(0) >= 1);
        assert!(sessions[0]["audio_packets"].as_u64().unwrap_or(0) >= 1);

        client.disconnect();
        assert!(client.is_stopped());
        endpoint.stop();
        assert!(endpoint.is_stopped());
        assert!(!program_interest());
        assert!(super::endpoint("ndi-unit-test").is_none());
    }

    #[test]
    fn scene_source_reads_frames_from_a_named_receiver() {
        let _guard = global_state();
        let frame = test_pattern(7);
        // Drive the whole path through the operation surface: start the
        // endpoint, connect a named receiver, then read it back as a scene
        // source - exactly how Studio layers reference `ndi:<name>`.
        let started = operation(&json!({
            "action": "start",
            "name": "ndi-source-integration",
            "bind": "127.0.0.1",
            "port": 0,
        }))
        .expect("start");
        let port = started["port"].as_u64().expect("port");
        let connected = operation(&json!({
            "action": "connect",
            "name": "integration",
            "url": format!("127.0.0.1:{port}"),
        }))
        .expect("connect");
        assert_eq!(connected["role"], "receiver");
        publish_program(&frame, None);

        let client = super::client("integration").expect("registered client");
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline && client.stats_snapshot().frames == 0 {
            std::thread::sleep(Duration::from_millis(50));
        }

        let mut source = NdiFrameSource::connect_local("integration", Arc::new(AtomicBool::new(false)))
            .expect("scene source");
        let received = source.read_frame().expect("read").expect("frame");
        assert_eq!(received.width, frame.width);
        assert!(mean_error(&frame, &received) < 6.0);

        source.read_frame().expect("read after stop flag");
        operation(&json!({"action": "disconnect", "name": "integration"})).expect("disconnect");
        operation(&json!({"action": "stop", "name": "ndi-source-integration"})).expect("stop");
        assert!(super::client("integration").is_none());
        assert!(super::endpoint("ndi-source-integration").is_none());
    }

    #[test]
    fn discovery_browses_the_mdns_service() {
        let _guard = global_state();
        // The endpoint registers on mDNS; a browse in the same process must
        // see it through multicast loopback.
        let endpoint = NdiEndpoint::start(NdiEndpointConfig {
            name: "ndi-discovery-test".to_owned(),
            bind: "127.0.0.1".to_owned(),
            port: 0,
            yolo: false,
        })
        .expect("endpoint start");
        let found = discover(Duration::from_secs(5)).expect("discover");
        endpoint.stop();
        let entry = found
            .iter()
            .find(|source| source.name == "ndi-discovery-test")
            .expect("the endpoint is discovered over mDNS");
        assert!(entry.port > 0);
        assert!(entry.instance.contains("ndi-discovery-test"));
        // The discovery cache now resolves the bare name.
        assert!(discovered_target("ndi-discovery-test").is_some());
    }
}