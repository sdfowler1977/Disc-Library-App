//! Where Studio-mode layers get their pixels.
//!
//! A layer names a source kind and an id; the engine resolves that name
//! through a registry of [`FrameSource`] objects. The trait is the injection
//! seam: hardware sources (cameras, SDI, screen grabs) implement it against
//! the OS FFI, while [`MockFrameSource`] replays a prepared frame list so the
//! whole compositor is testable without a camera, a capture card or a
//! display.

use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc::{self, Receiver},
    Arc,
};
use std::thread;

use disc_os_ffi::capture_devices::{list_cameras, probe_sdi_devices, DeviceKind, SdiDevice};

use super::super::frame::{Frame, R};
use super::super::upscale;
use super::stream::SrtStreamSource;
use super::encoder::PacketKind;
use crate::media_pipeline::color::yuv420p_to_rgb24;
use crate::media_pipeline::h264::BaselineH264Decoder;
use std::time::Duration;

/// The kinds of input an Studio scene layer can name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind {
    /// A monitor region grab.
    Screen,
    /// One top-level window.
    Window,
    /// A full-screen or borderless game window capture.
    Game,
    /// A camera at this device index.
    Camera,
    /// A microphone at this device index.
    Microphone,
    /// A media file played through the engine.
    MediaFile,
    /// A static or live-reloaded raster image (PNG, BMP, PPM, TGA) with alpha.
    Image,
    /// Programmatic styled text / title / ticker overlay.
    Text,
    /// Self-contained pure-Rust HTML/SVG overlay card (no external webview).
    Browser,
    /// An SDI input, key or fill included.
    Sdi,
    /// A static colour: the backdrop behind every layer.
    Color,
    /// A live encoded feed received through the protected transport.
    Srt,
    /// A live network stream URL (HLS, MPEG-DASH, RTSP, or MPEG-TS).
    NetworkStream,
    /// A live WebRTC WHEP viewer (`draft-ietf-wish-whep`) or WHIP ingest (RFC 9725) feed.
    WhepStream,
}

impl SourceKind {
    /// The stable name persisted inside scene files.
    pub fn name(&self) -> &'static str {
        match self {
            SourceKind::Screen => "screen",
            SourceKind::Window => "window",
            SourceKind::Game => "game",
            SourceKind::Camera => "camera",
            SourceKind::Microphone => "microphone",
            SourceKind::MediaFile => "media",
            SourceKind::Image => "image",
            SourceKind::Text => "text",
            SourceKind::Browser => "browser",
            SourceKind::Sdi => "sdi",
            SourceKind::Color => "color",
            SourceKind::Srt => "srt",
            SourceKind::NetworkStream => "network_stream",
            SourceKind::WhepStream => "whep_stream",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Some(match name.trim().to_ascii_lowercase().as_str() {
            "screen" | "display" => SourceKind::Screen,
            "window" => SourceKind::Window,
            "game" | "game_capture" => SourceKind::Game,
            "camera" | "video_capture" => SourceKind::Camera,
            "microphone" | "audio_input" => SourceKind::Microphone,
            "media" | "media_file" => SourceKind::MediaFile,
            "image" | "image_source" => SourceKind::Image,
            "text" | "text_source" => SourceKind::Text,
            "browser" | "browser_source" | "overlay_html" => SourceKind::Browser,
            "sdi" => SourceKind::Sdi,
            "color" | "colour" => SourceKind::Color,
            "srt" => SourceKind::Srt,
            "network_stream" => SourceKind::NetworkStream,
            "whep_stream" => SourceKind::WhepStream,
            _ => return None,
        })
    }
}

/// One input the engine can offer to a scene layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceInfo {
    pub id: String,
    pub kind: SourceKind,
    pub name: String,
}

/// The layer's input specification is defined with the scene it belongs to;
/// the compositor resolves it through this module's registry, so it is
/// re-exported here and both import paths name the same type.
pub use super::scene::SourceSpec;

/// Enumerate the hardware inputs this platform offers: every camera, every
/// SDI interface, plus the screen source. Pure metadata - reading pixels goes
/// through a registered [`FrameSource`].
pub fn list_sources() -> Vec<SourceInfo> {
    let mut out = vec![SourceInfo {
        id: "screen".into(),
        kind: SourceKind::Screen,
        name: "Screen".into(),
    }];
    for camera in list_cameras() {
        let (kind, prefix) = match camera.kind {
            DeviceKind::Camera => (SourceKind::Camera, "camera"),
            DeviceKind::Microphone => (SourceKind::Microphone, "microphone"),
        };
        out.push(SourceInfo {
            id: format!("{prefix}:{}", camera.index),
            kind,
            name: camera.name,
        });
    }
    for sdi in probe_sdi_devices() {
        out.push(SourceInfo {
            id: format!("sdi:{}", sdi.vendor),
            kind: SourceKind::Sdi,
            name: format!("{} {}", sdi.vendor, sdi.model),
        });
    }
    for (endpoint, resource) in super::whep::established_sessions() {
        out.push(SourceInfo {
            id: format!("whep:{endpoint}/{resource}"),
            kind: SourceKind::WhepStream,
            name: format!("WHEP {resource}"),
        });
    }
    out
}

/// A layer's pixel source. Implementations must never panic; `None` means no
/// frame is ready right now (a mock ran dry, hardware is busy), which the
/// compositor treats as "skip this layer", never as a failure.
pub trait FrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>>;
    fn take_audio(&mut self, _pts_ms: u64) -> R<Option<super::super::analysis::AudioChunk>> { Ok(None) }
}

/// Decoder-backed source for an encoded live feed. Configuration packets
/// establish the decoder, and new links require fresh configuration.
pub struct SrtFrameSource {
    input: SrtStreamSource,
    decoder: Option<BaselineH264Decoder>,
    picture: Option<Frame>,
    generation: u64,
    local_ms: u64,
    origin: Option<(u64, u64)>,
    audio: std::collections::VecDeque<(u64, super::super::analysis::AudioChunk)>,
}

impl SrtFrameSource {
    pub fn new(input: SrtStreamSource) -> Self {
        let generation = input.generation();
        Self { input, decoder: None, picture: None, generation,
            local_ms: 0, origin: None, audio: std::collections::VecDeque::new() }
    }
}

impl FrameSource for SrtFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        // Drain the burst of fragments for a complete audio/video sample.
        // A compositor tick may fall between two input pictures.
        let packets = self.input.receive(Duration::from_millis(8))?;
        if self.input.generation() != self.generation {
            self.decoder = None;
            self.picture = None;
            self.origin = None;
            self.audio.clear();
            self.generation = self.input.generation();
        }
        for packet in packets {
            // Joining an existing program must not hold audio until the
            // local clock reaches the sender's entire prior running time.
            let &(remote, local) = &*self.origin.get_or_insert((packet.pts_ms, self.local_ms));
            let pts = local.saturating_add(packet.pts_ms.saturating_sub(remote));
            match packet.kind {
                PacketKind::Config => {
                    self.decoder = Some(BaselineH264Decoder::from_avcc(&packet.bytes)?);
                }
                PacketKind::KeyFrame | PacketKind::DeltaFrame => {
                    let decoder = self.decoder.as_mut().ok_or("live video has no decoder configuration")?;
                    let decoded = decoder.decode_avcc_sample(&packet.bytes)?;
                    let rgb = yuv420p_to_rgb24(&decoded.y, &decoded.u, &decoded.v,
                        decoded.width, decoded.height)?;
                    self.picture = Some(Frame::from_bgra(decoded.width as u32, decoded.height as u32,
                        pts, upscale::rgb24_to_bgra(&rgb))?);
                }
                PacketKind::Audio => {
                    if packet.bytes.len() % 4 != 0 { return Err("SRT audio packet is not stereo PCM16".into()); }
                    let samples = packet.bytes.chunks_exact(2)
                        .map(|pair| i16::from_le_bytes([pair[0], pair[1]])).collect();
                    self.audio.push_back((pts, super::super::analysis::AudioChunk {
                        sample_rate: 48_000, channels: 2, samples,
                    }));
                }
            }
        }
        Ok(self.picture.clone())
    }

    fn take_audio(&mut self, pts_ms: u64) -> R<Option<super::super::analysis::AudioChunk>> {
        self.local_ms = pts_ms;
        let mut mixed = None::<super::super::analysis::AudioChunk>;
        while self.audio.front().is_some_and(|(pts, _)| *pts <= pts_ms) {
            let (_, chunk) = self.audio.pop_front().expect("checked audio queue");
            if let Some(existing) = &mut mixed { existing.samples.extend(chunk.samples); }
            else { mixed = Some(chunk); }
        }
        Ok(mixed)
    }
}

/// A source that replays a prepared list of frames - the test and replay
/// seam. Runs of identical frames exercise the static classifier; fresh
/// frames exercise the motion path.
pub struct MockFrameSource {
    pub label: String,
    pub frames: std::collections::VecDeque<Frame>,
}

impl MockFrameSource {
    pub fn new(label: &str, frames: Vec<Frame>) -> Self {
        Self {
            label: label.into(),
            frames: frames.into(),
        }
    }
}

impl FrameSource for MockFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        Ok(self.frames.pop_front())
    }
}

/// A static colour source: the backdrop every scene starts from.
pub struct ColorSource {
    pub color: [u8; 4],
    pub width: u32,
    pub height: u32,
    pub pts_ms: u64,
}

impl FrameSource for ColorSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        Ok(Some(Frame::solid(self.color, self.width, self.height, self.pts_ms)))
    }
}

/// Game capture source targeting a fullscreen/borderless game window by title
/// or numeric window handle, falling back cleanly to `Ok(None)` when the target
/// window is minimized or absent.
pub struct GameCaptureSource {
    pub target: String,
    pub fallback_rect: Option<disc_os_ffi::capture_devices::CaptureRect>,
    pub pts_ms: u64,
}

impl GameCaptureSource {
    pub fn new(target: impl Into<String>) -> Self {
        Self {
            target: target.into(),
            fallback_rect: None,
            pts_ms: 0,
        }
    }

    fn resolve_rect(&self) -> Option<disc_os_ffi::capture_devices::CaptureRect> {
        let windows = disc_os_ffi::capture_devices::enumerate_windows();
        let needle = self
            .target
            .strip_prefix("game:")
            .unwrap_or(&self.target)
            .trim()
            .to_ascii_lowercase();
        if let Ok(hwnd) = needle.parse::<u64>() {
            if let Some(w) = windows.iter().find(|w| w.id == hwnd) {
                return Some(w.bounds.even());
            }
        }
        if !needle.is_empty() && needle != "auto" && needle != "any" && needle != "0" {
            if let Some(w) = windows
                .iter()
                .find(|w| w.title.to_ascii_lowercase().contains(&needle))
            {
                return Some(w.bounds.even());
            }
        }
        // Prefer the largest visible foreground-sized window when auto-matching.
        windows
            .iter()
            .filter(|w| w.bounds.width >= 320 && w.bounds.height >= 200)
            .max_by_key(|w| u64::from(w.bounds.width) * u64::from(w.bounds.height))
            .map(|w| w.bounds.even())
            .or(self.fallback_rect)
    }
}

impl FrameSource for GameCaptureSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        let Some(rect) = self.resolve_rect() else {
            return Ok(None);
        };
        if rect.width < 2 || rect.height < 2 {
            return Ok(None);
        }
        match disc_os_ffi::capture_devices::capture_region_bgra(rect) {
            Ok((w, h, mut bgra)) if w >= 2 && h >= 2 => {
                for px in bgra.chunks_exact_mut(4) {
                    px[3] = 255;
                }
                let pts = self.pts_ms;
                self.pts_ms = self.pts_ms.saturating_add(16);
                Ok(Some(Frame::from_bgra(w as u32, h as u32, pts, bgra)?))
            }
            _ => Ok(None),
        }
    }
}

/// Pure-Rust raster image scene source (PNG, 24/32-bit BMP, binary PPM/P6,
/// and uncompressed 24/32-bit TGA) with full alpha channel preservation and
/// automatic reload when the source file changes on disk.
pub struct ImageFrameSource {
    path: Option<std::path::PathBuf>,
    cached: Option<Frame>,
    last_mtime: Option<std::time::SystemTime>,
    pts_ms: u64,
}

impl ImageFrameSource {
    /// Load an image file from disk (`PNG`, `BMP`, `PPM`, or `TGA`).
    pub fn open(path: impl AsRef<std::path::Path>) -> R<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let mtime = std::fs::metadata(&path_buf).ok().and_then(|m| m.modified().ok());
        let bytes = std::fs::read(&path_buf)
            .map_err(|e| format!("Cannot read image source {}: {e}", path_buf.display()))?;
        let frame = decode_image_to_bgra_frame(&bytes, 0)?;
        Ok(Self {
            path: Some(path_buf),
            cached: Some(frame),
            last_mtime: mtime,
            pts_ms: 0,
        })
    }

    /// Construct directly from encoded image bytes (PNG/BMP/PPM/TGA).
    pub fn from_bytes(bytes: &[u8]) -> R<Self> {
        let frame = decode_image_to_bgra_frame(bytes, 0)?;
        Ok(Self {
            path: None,
            cached: Some(frame),
            last_mtime: None,
            pts_ms: 0,
        })
    }
}

impl FrameSource for ImageFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        if let Some(ref p) = self.path {
            let cur_mtime = std::fs::metadata(p).ok().and_then(|m| m.modified().ok());
            if cur_mtime.is_some() && cur_mtime != self.last_mtime {
                if let Ok(bytes) = std::fs::read(p) {
                    if let Ok(frame) = decode_image_to_bgra_frame(&bytes, self.pts_ms) {
                        self.cached = Some(frame);
                        self.last_mtime = cur_mtime;
                    }
                }
            }
        }
        let Some(mut frame) = self.cached.clone() else {
            return Ok(None);
        };
        frame.pts_ms = self.pts_ms;
        self.pts_ms = self.pts_ms.saturating_add(33);
        Ok(Some(frame))
    }
}

struct PngBitReader<'a> {
    data: &'a [u8],
    bit: usize,
}

impl<'a> PngBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit: 0 }
    }
    fn read_bits(&mut self, n: usize) -> R<u32> {
        if self.bit + n > self.data.len() * 8 {
            return Err("Truncated PNG deflate bitstream".into());
        }
        let mut out = 0u32;
        for i in 0..n {
            let b = (self.data[self.bit >> 3] >> (self.bit & 7)) & 1;
            out |= u32::from(b) << i;
            self.bit += 1;
        }
        Ok(out)
    }
    fn align_byte(&mut self) {
        self.bit = (self.bit + 7) & !7;
    }
    fn read_u16_le(&mut self) -> R<u16> {
        self.align_byte();
        let pos = self.bit >> 3;
        if pos + 2 > self.data.len() {
            return Err("Truncated PNG stored block header".into());
        }
        self.bit += 16;
        Ok(u16::from_le_bytes([self.data[pos], self.data[pos + 1]]))
    }
}

struct PngHuff {
    codes: Vec<(u8, u16, u16)>,
    max_len: usize,
}

impl PngHuff {
    fn from_lengths(lengths: &[u8]) -> R<Self> {
        let mut bl_count = [0u16; 16];
        let mut max_len = 0usize;
        for &l in lengths {
            if usize::from(l) >= bl_count.len() {
                return Err("PNG Huffman code length out of range".into());
            }
            if l > 0 {
                bl_count[usize::from(l)] += 1;
                max_len = max_len.max(usize::from(l));
            }
        }
        let mut next_code = [0u16; 16];
        let mut code = 0u16;
        for bits in 1..16 {
            code = code.wrapping_add(bl_count[bits - 1]) << 1;
            next_code[bits] = code;
        }
        let mut codes = Vec::new();
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let c = next_code[usize::from(l)];
                next_code[usize::from(l)] = c.wrapping_add(1);
                codes.push((l, c, sym as u16));
            }
        }
        Ok(Self { codes, max_len })
    }

    fn decode(&self, br: &mut PngBitReader<'_>) -> R<u16> {
        let mut code = 0u16;
        for len in 1..=self.max_len {
            code = (code << 1) | (br.read_bits(1)? as u16);
            for &(cl, cc, sym) in &self.codes {
                if usize::from(cl) == len && cc == code {
                    return Ok(sym);
                }
            }
        }
        Err("Invalid PNG Huffman code".into())
    }
}

fn png_inflate_zlib(zlib: &[u8], max_out: usize) -> R<Vec<u8>> {
    if zlib.len() < 6 {
        return Err("Truncated PNG zlib stream".into());
    }
    let cmf = zlib[0];
    let flg = zlib[1];
    if (cmf & 0x0F) != 8 || ((u16::from(cmf) << 8) | u16::from(flg)) % 31 != 0 {
        return Err("Invalid PNG zlib header".into());
    }
    let start = if (flg & 0x20) != 0 { 6 } else { 2 };
    if start >= zlib.len() {
        return Err("Truncated PNG zlib payload".into());
    }
    let mut br = PngBitReader::new(&zlib[start..]);
    let mut out = Vec::new();

    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [usize; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [usize; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        if btype == 0 {
            let len = br.read_u16_le()? as usize;
            let nlen = br.read_u16_le()? as usize;
            if (len ^ nlen) != 0xFFFF {
                return Err("PNG stored block length check failed".into());
            }
            let pos = br.bit >> 3;
            if pos + len > br.data.len() {
                return Err("Truncated PNG stored block".into());
            }
            if out.len().saturating_add(len) > max_out {
                return Err("PNG decompressed image exceeds pixel budget".into());
            }
            out.extend_from_slice(&br.data[pos..pos + len]);
            br.bit += len * 8;
        } else if btype == 1 || btype == 2 {
            let (lit_tree, dist_tree) = if btype == 1 {
                let mut lit = [0u8; 288];
                lit[0..144].fill(8);
                lit[144..256].fill(9);
                lit[256..280].fill(7);
                lit[280..288].fill(8);
                let dist = [5u8; 32];
                (PngHuff::from_lengths(&lit)?, PngHuff::from_lengths(&dist)?)
            } else {
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                let mut cl_lens = [0u8; 19];
                for i in 0..hclen {
                    cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                }
                let cl_tree = PngHuff::from_lengths(&cl_lens)?;
                let mut lens = Vec::with_capacity(hlit + hdist);
                while lens.len() < hlit + hdist {
                    let sym = cl_tree.decode(&mut br)?;
                    match sym {
                        0..=15 => lens.push(sym as u8),
                        16 => {
                            let rep = br.read_bits(2)? as usize + 3;
                            let prev = *lens.last().ok_or("PNG repeat without prior code")?;
                            lens.extend(std::iter::repeat_n(prev, rep));
                        }
                        17 => {
                            let rep = br.read_bits(3)? as usize + 3;
                            lens.extend(std::iter::repeat_n(0u8, rep));
                        }
                        18 => {
                            let rep = br.read_bits(7)? as usize + 11;
                            lens.extend(std::iter::repeat_n(0u8, rep));
                        }
                        _ => return Err("Invalid PNG code-length symbol".into()),
                    }
                }
                if lens.len() < hlit + hdist {
                    return Err("Truncated PNG Huffman tables".into());
                }
                (
                    PngHuff::from_lengths(&lens[..hlit])?,
                    PngHuff::from_lengths(&lens[hlit..hlit + hdist])?,
                )
            };
            loop {
                let sym = lit_tree.decode(&mut br)?;
                if sym < 256 {
                    if out.len() >= max_out {
                        return Err("PNG decompressed image exceeds pixel budget".into());
                    }
                    out.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else {
                    let li = (sym as usize).saturating_sub(257);
                    if li >= LEN_BASE.len() {
                        return Err("Invalid PNG length symbol".into());
                    }
                    let length = LEN_BASE[li] + br.read_bits(LEN_EXTRA[li])? as usize;
                    let di = dist_tree.decode(&mut br)? as usize;
                    if di >= DIST_BASE.len() {
                        return Err("Invalid PNG distance symbol".into());
                    }
                    let dist = DIST_BASE[di] + br.read_bits(DIST_EXTRA[di])? as usize;
                    if dist == 0 || dist > out.len() {
                        return Err("PNG back-reference outside buffer".into());
                    }
                    if out.len().saturating_add(length) > max_out {
                        return Err("PNG decompressed image exceeds pixel budget".into());
                    }
                    for _ in 0..length {
                        let b = out[out.len() - dist];
                        out.push(b);
                    }
                }
            }
        } else {
            return Err("Invalid PNG deflate block type".into());
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

fn png_paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = i32::from(a) + i32::from(b) - i32::from(c);
    let pa = (p - i32::from(a)).abs();
    let pb = (p - i32::from(b)).abs();
    let pc = (p - i32::from(c)).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn decode_png_rgba_local(bytes: &[u8]) -> R<(u32, u32, Vec<u8>)> {
    if bytes.len() < 33 || &bytes[..8] != b"\x89PNG\r\n\x1a\n" {
        return Err("Not a valid PNG file".into());
    }
    let mut off = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut depth = 0u8;
    let mut color = 0u8;
    let mut interlace = 0u8;
    let mut palette = Vec::new();
    let mut trns = Vec::new();
    let mut idat = Vec::new();
    while off + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
            as usize;
        let kind = &bytes[off + 4..off + 8];
        if off + 12 + len > bytes.len() {
            return Err("Truncated PNG chunk".into());
        }
        let payload = &bytes[off + 8..off + 8 + len];
        match kind {
            b"IHDR" if len == 13 => {
                width = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                height = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
                depth = payload[8];
                color = payload[9];
                interlace = payload[12];
            }
            b"PLTE" => palette = payload.to_vec(),
            b"tRNS" => trns = payload.to_vec(),
            b"IDAT" => idat.extend_from_slice(payload),
            b"IEND" => break,
            _ => {}
        }
        off += 12 + len;
    }
    if width == 0 || height == 0 || interlace != 0 || (depth != 8 && depth != 16) {
        return Err("Unsupported PNG layout (expected non-interlaced 8/16-bit PNG)".into());
    }
    let channels: usize = match color {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => return Err("Unsupported PNG color type".into()),
    };
    let bpp = channels * usize::from(depth / 8);
    let stride = (width as usize)
        .checked_mul(bpp)
        .ok_or("PNG dimensions overflow")?;
    let expected = (stride + 1)
        .checked_mul(height as usize)
        .ok_or("PNG dimensions overflow")?;
    let raw = png_inflate_zlib(&idat, expected.max(64 * 1024 * 1024))?;
    if raw.len() < expected {
        return Err("Truncated PNG scanlines".into());
    }
    let mut prev = vec![0u8; stride];
    let mut cur = vec![0u8; stride];
    let mut rgba = vec![0u8; (width as usize) * (height as usize) * 4];
    let step = usize::from(depth / 8);
    for y in 0..height as usize {
        let row_off = y * (stride + 1);
        let filter = raw[row_off];
        cur.copy_from_slice(&raw[row_off + 1..row_off + 1 + stride]);
        for i in 0..stride {
            let a = if i >= bpp { cur[i - bpp] } else { 0 };
            let b = prev[i];
            let c = if i >= bpp { prev[i - bpp] } else { 0 };
            cur[i] = match filter {
                0 => cur[i],
                1 => cur[i].wrapping_add(a),
                2 => cur[i].wrapping_add(b),
                3 => cur[i].wrapping_add(((u16::from(a) + u16::from(b)) >> 1) as u8),
                4 => cur[i].wrapping_add(png_paeth(a, b, c)),
                _ => return Err(format!("Unknown PNG scanline filter {filter}")),
            };
        }
        for x in 0..width as usize {
            let s = x * bpp;
            let d = (y * width as usize + x) * 4;
            let (r, g, b, a) = match color {
                0 => {
                    let v = cur[s];
                    (v, v, v, 255)
                }
                2 => (cur[s], cur[s + step], cur[s + 2 * step], 255),
                3 => {
                    let idx = usize::from(cur[s]);
                    if idx * 3 + 2 >= palette.len() {
                        (0, 0, 0, 255)
                    } else {
                        let al = trns.get(idx).copied().unwrap_or(255);
                        (palette[idx * 3], palette[idx * 3 + 1], palette[idx * 3 + 2], al)
                    }
                }
                4 => {
                    let v = cur[s];
                    (v, v, v, cur[s + step])
                }
                6 => (cur[s], cur[s + step], cur[s + 2 * step], cur[s + 3 * step]),
                _ => (0, 0, 0, 255),
            };
            rgba[d] = r;
            rgba[d + 1] = g;
            rgba[d + 2] = b;
            rgba[d + 3] = a;
        }
        prev.copy_from_slice(&cur);
    }
    Ok((width, height, rgba))
}

/// Decode PNG, 24/32-bit uncompressed BMP, P6 PPM, or uncompressed 24/32-bit TGA into BGRA [`Frame`].
pub fn decode_image_to_bgra_frame(bytes: &[u8], pts_ms: u64) -> R<Frame> {
    if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
        let (w, h, rgba) = decode_png_rgba_local(bytes)?;
        let mut bgra = Vec::with_capacity(rgba.len());
        for px in rgba.chunks_exact(4) {
            bgra.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
        }
        return Frame::from_bgra(w, h, pts_ms, bgra);
    }
    if bytes.len() >= 54 && &bytes[..2] == b"BM" {
        let data_off = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
        let w = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
        let h_raw = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
        let bpp = u16::from_le_bytes([bytes[28], bytes[29]]);
        let compression = u32::from_le_bytes([bytes[30], bytes[31], bytes[32], bytes[33]]);
        if w <= 0 || h_raw == 0 || (bpp != 24 && bpp != 32) || (compression != 0 && compression != 3) {
            return Err("Unsupported BMP image layout (expected uncompressed 24/32-bit BMP)".into());
        }
        let width = w as usize;
        let height = h_raw.unsigned_abs() as usize;
        let top_down = h_raw < 0;
        let bytes_per_px = (bpp / 8) as usize;
        let row_stride = (width * bytes_per_px).div_ceil(4) * 4;
        if data_off + row_stride * height > bytes.len() {
            return Err("Truncated BMP image data".into());
        }
        let mut bgra = vec![0u8; width * height * 4];
        for row in 0..height {
            let src_row = if top_down { row } else { height - 1 - row };
            let src_base = data_off + src_row * row_stride;
            for col in 0..width {
                let s = src_base + col * bytes_per_px;
                let d = (row * width + col) * 4;
                bgra[d] = bytes[s];
                bgra[d + 1] = bytes[s + 1];
                bgra[d + 2] = bytes[s + 2];
                bgra[d + 3] = if bytes_per_px == 4 { bytes[s + 3] } else { 255 };
            }
        }
        return Frame::from_bgra(width as u32, height as u32, pts_ms, bgra);
    }
    if bytes.starts_with(b"P6") {
        let mut pos = 2usize;
        let next_tok = |buf: &[u8], idx: &mut usize| -> Option<usize> {
            while *idx < buf.len() {
                let b = buf[*idx];
                if b == b'#' {
                    while *idx < buf.len() && buf[*idx] != b'\n' {
                        *idx += 1;
                    }
                } else if b.is_ascii_whitespace() {
                    *idx += 1;
                } else {
                    break;
                }
            }
            let start = *idx;
            while *idx < buf.len() && !buf[*idx].is_ascii_whitespace() {
                *idx += 1;
            }
            std::str::from_utf8(&buf[start..*idx]).ok()?.parse().ok()
        };
        let width = next_tok(bytes, &mut pos).ok_or("Invalid PPM width")?;
        let height = next_tok(bytes, &mut pos).ok_or("Invalid PPM height")?;
        let maxval = next_tok(bytes, &mut pos).ok_or("Invalid PPM maxval")?;
        if width == 0 || height == 0 || maxval != 255 {
            return Err("Unsupported PPM image header".into());
        }
        if pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        let need = width * height * 3;
        if pos + need > bytes.len() {
            return Err("Truncated PPM image body".into());
        }
        let mut bgra = Vec::with_capacity(width * height * 4);
        for rgb in bytes[pos..pos + need].chunks_exact(3) {
            bgra.extend_from_slice(&[rgb[2], rgb[1], rgb[0], 255]);
        }
        return Frame::from_bgra(width as u32, height as u32, pts_ms, bgra);
    }
    // Uncompressed true-color TGA (image_type == 2, 24 or 32 bpp).
    if bytes.len() >= 18 && bytes[1] == 0 && bytes[2] == 2 && (bytes[16] == 24 || bytes[16] == 32) {
        let id_len = usize::from(bytes[0]);
        let width = usize::from(u16::from_le_bytes([bytes[12], bytes[13]]));
        let height = usize::from(u16::from_le_bytes([bytes[14], bytes[15]]));
        let bpp = usize::from(bytes[16]) / 8;
        let top_origin = (bytes[17] & 0x20) != 0;
        let data_off = 18 + id_len;
        if width > 0 && height > 0 && data_off + width * height * bpp <= bytes.len() {
            let mut bgra = vec![0u8; width * height * 4];
            for row in 0..height {
                let src_row = if top_origin { row } else { height - 1 - row };
                for col in 0..width {
                    let s = data_off + (src_row * width + col) * bpp;
                    let d = (row * width + col) * 4;
                    bgra[d] = bytes[s];
                    bgra[d + 1] = bytes[s + 1];
                    bgra[d + 2] = bytes[s + 2];
                    bgra[d + 3] = if bpp == 4 { bytes[s + 3] } else { 255 };
                }
            }
            return Frame::from_bgra(width as u32, height as u32, pts_ms, bgra);
        }
    }
    Err("Unsupported image format (expected PNG, BMP, PPM, or TGA)".into())
}

/// Compact 5x7 ASCII bitmap glyph patterns (rows top-to-bottom, 5 bits MSB..LSB).
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10011, 0b10101, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        '!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100],
        '/' => [0b00001, 0b00010, 0b00100, 0b00100, 0b01000, 0b10000, 0b00000],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        ' ' => [0; 7],
        _ => [0b01110, 0b00001, 0b00110, 0b00100, 0b00000, 0b00100, 0b00000],
    }
}

fn draw_text_onto_bgra(
    frame: &mut Frame,
    text: &str,
    x0: i32,
    y0: i32,
    scale: u32,
    color: [u8; 4],
    shadow: Option<[u8; 4]>,
) {
    let scale = scale.max(1) as i32;
    let char_w = 6 * scale;
    let line_h = 9 * scale;
    for (line_idx, line) in text.lines().enumerate() {
        let ly = y0 + (line_idx as i32) * line_h;
        for (col_idx, ch) in line.chars().enumerate() {
            let gx = x0 + (col_idx as i32) * char_w;
            let bits = glyph_5x7(ch);
            for (r, &row_bits) in bits.iter().enumerate() {
                for c in 0..5 {
                    if (row_bits & (1 << (4 - c))) == 0 {
                        continue;
                    }
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = gx + c * scale + sx;
                            let py = ly + (r as i32) * scale + sy;
                            if let Some(sh) = shadow {
                                let spx = px + scale.max(1);
                                let spy = py + scale.max(1);
                                if spx >= 0 && spy >= 0 && (spx as u32) < frame.width && (spy as u32) < frame.height {
                                    frame.set_pixel(spx as u32, spy as u32, sh);
                                }
                            }
                            if px >= 0 && py >= 0 && (px as u32) < frame.width && (py as u32) < frame.height {
                                frame.set_pixel(px as u32, py as u32, color);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Pure-Rust styled text / title scene source with foreground, background box,
/// drop shadow, scaling, and live text-file reload (`file:<path>`).
pub struct TextFrameSource {
    pub text: String,
    pub file_path: Option<std::path::PathBuf>,
    pub width: u32,
    pub height: u32,
    pub scale: u32,
    pub fg_color: [u8; 4],
    pub bg_color: [u8; 4],
    pub shadow_color: Option<[u8; 4]>,
    pub pts_ms: u64,
}

impl TextFrameSource {
    pub fn new(text: impl Into<String>, width: u32, height: u32) -> Self {
        let raw = text.into();
        let (file_path, initial_text) = if let Some(p) = raw.strip_prefix("file:") {
            let pb = std::path::PathBuf::from(p.trim());
            let loaded = std::fs::read_to_string(&pb).unwrap_or_default();
            (Some(pb), loaded)
        } else {
            (None, raw)
        };
        Self {
            text: initial_text,
            file_path,
            width: width.max(16),
            height: height.max(16),
            scale: 2,
            fg_color: [255, 255, 255, 255],
            bg_color: [20, 20, 20, 180],
            shadow_color: Some([0, 0, 0, 220]),
            pts_ms: 0,
        }
    }
}

impl FrameSource for TextFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        if let Some(ref p) = self.file_path {
            if let Ok(contents) = std::fs::read_to_string(p) {
                self.text = contents;
            }
        }
        let mut frame = Frame::solid(self.bg_color, self.width, self.height, self.pts_ms);
        draw_text_onto_bgra(
            &mut frame,
            &self.text,
            12,
            12,
            self.scale,
            self.fg_color,
            self.shadow_color,
        );
        self.pts_ms = self.pts_ms.saturating_add(33);
        Ok(Some(frame))
    }
}

/// Self-contained pure-Rust HTML/CSS/SVG overlay card source (zero WebView or
/// external browser dependency). Extracts background colour, accent colour,
/// title, and body text from local HTML/SVG files or inline markup and renders
/// a crisp BGRA overlay frame with alpha transparency.
pub struct BrowserOverlaySource {
    pub spec: String,
    pub width: u32,
    pub height: u32,
    pub pts_ms: u64,
}

impl BrowserOverlaySource {
    pub fn new(spec: impl Into<String>, width: u32, height: u32) -> Self {
        Self {
            spec: spec.into(),
            width: width.max(32),
            height: height.max(32),
            pts_ms: 0,
        }
    }

    fn parse_hex_color(raw: &str) -> Option<[u8; 4]> {
        let hex = raw.trim().strip_prefix('#')?;
        if hex.len() == 6 {
            let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
            let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
            let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
            Some([b, g, r, 235])
        } else if hex.len() == 8 {
            let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
            let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
            let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
            let a = u8::from_str_radix(&hex[6..8], 16).ok()?;
            Some([b, g, r, a])
        } else {
            None
        }
    }

    fn strip_html_tags(markup: &str) -> String {
        let mut out = String::with_capacity(markup.len());
        let mut in_tag = false;
        for ch in markup.chars() {
            match ch {
                '<' => {
                    in_tag = true;
                    if !out.ends_with(' ') && !out.ends_with('\n') && !out.is_empty() {
                        out.push(' ');
                    }
                }
                '>' => in_tag = false,
                _ if !in_tag => out.push(ch),
                _ => {}
            }
        }
        out.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    fn load_markup(&self) -> String {
        let trimmed = self.spec.trim();
        if let Some(p) = trimmed.strip_prefix("file://") {
            if let Ok(s) = std::fs::read_to_string(p) {
                return s;
            }
        }
        let path = std::path::Path::new(trimmed);
        if path.is_file() {
            if let Ok(s) = std::fs::read_to_string(path) {
                return s;
            }
        }
        trimmed.to_owned()
    }
}

impl FrameSource for BrowserOverlaySource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        let markup = self.load_markup();
        let bg = markup
            .find("background:")
            .or_else(|| markup.find("background-color:"))
            .and_then(|pos| {
                let tail = &markup[pos..];
                let hash = tail.find('#')?;
                let slice = &tail[hash..];
                let end = slice
                    .find(|c: char| !c.is_ascii_hexdigit() && c != '#')
                    .unwrap_or(slice.len());
                Self::parse_hex_color(&slice[..end])
            })
            .unwrap_or([36, 26, 20, 224]);
        let fg = markup
            .find("color:")
            .and_then(|pos| {
                let tail = &markup[pos..];
                let hash = tail.find('#')?;
                let slice = &tail[hash..];
                let end = slice
                    .find(|c: char| !c.is_ascii_hexdigit() && c != '#')
                    .unwrap_or(slice.len());
                Self::parse_hex_color(&slice[..end])
            })
            .unwrap_or([255, 255, 255, 255]);

        let mut frame = Frame::solid(bg, self.width, self.height, self.pts_ms);
        // Subtle 4px top accent rule on overlay cards.
        let accent = [245, 190, 56, 255];
        for y in 0..4u32.min(self.height) {
            for x in 0..self.width {
                frame.set_pixel(x, y, accent);
            }
        }
        let text = Self::strip_html_tags(&markup);
        let display = if text.is_empty() {
            "OVERLAY".to_owned()
        } else {
            text
        };
        draw_text_onto_bgra(&mut frame, &display, 12, 14, 2, fg, Some([0, 0, 0, 200]));
        self.pts_ms = self.pts_ms.saturating_add(33);
        Ok(Some(frame))
    }
}

/// Pure-Rust live network stream scene source (`HLS`, `MPEG-DASH`, `RTSP`,
/// `MPEG-TS`) decoding incoming H.264 Annex-B bitstreams into BGRA frames on
/// a background thread so the Studio compositor never stalls on network I/O.
pub struct NetworkStreamFrameSource {
    rx: Receiver<Vec<u8>>,
    packer: disc_os_ffi::h264_annexb::H264AnnexBPacker,
    decoder: Option<BaselineH264Decoder>,
    picture: Option<Frame>,
    pts_ms: u64,
    stop: Arc<AtomicBool>,
}

impl NetworkStreamFrameSource {
    /// Construct from an Annex-B bitstream chunk receiver (also used directly in unit tests).
    pub fn from_annex_b_receiver(rx: Receiver<Vec<u8>>, stop: Arc<AtomicBool>) -> Self {
        Self {
            rx,
            packer: disc_os_ffi::h264_annexb::H264AnnexBPacker::new(),
            decoder: None,
            picture: None,
            pts_ms: 0,
            stop,
        }
    }

    /// Connect to a live network stream URL (`rtsp://`, `http(s)://...m3u8`,
    /// `http(s)://...ts`, `udp://`) and pump H.264 Annex-B access units into
    /// Studio compositing frames using `disc_library::stream_ingest`.
    pub fn connect(url: &str, stop: Arc<AtomicBool>) -> R<Self> {
        let proto = disc_library::stream_ingest::StreamProtocol::detect(url)?;
        let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(8);
        let url_owned = url.trim().to_owned();
        let stop_bg = stop.clone();
        thread::spawn(move || {
            let tmp = std::env::temp_dir().join(format!(
                "disc-studio-net-{}",
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0)
            ));
            let mut cfg = disc_library::stream_ingest::StreamIngestConfig::new(
                tmp.clone(),
                "StudioNetworkSource",
            );
            cfg.episode_auto_split = false;
            cfg.max_segments = Some(1);
            cfg.max_bytes = Some(2 * 1024 * 1024);
            cfg.timeout = Duration::from_secs(6);
            while !stop_bg.load(Ordering::Relaxed) {
                if let Ok(summary) =
                    disc_library::stream_ingest::capture_stream(&url_owned, &cfg, &stop_bg)
                {
                    for path in &summary.output_files {
                        if let Ok(bytes) = std::fs::read(path) {
                            let annex_b = match proto {
                                disc_library::stream_ingest::StreamProtocol::Rtsp => bytes,
                                _ => {
                                    let extracted = disc_library::stream_ingest::extract_h264_annex_b_from_mpegts(&bytes);
                                    if extracted.is_empty() { bytes } else { extracted }
                                }
                            };
                            if !annex_b.is_empty() {
                                let _ = tx.try_send(annex_b);
                            }
                        }
                        let _ = std::fs::remove_file(path);
                    }
                } else {
                    thread::sleep(Duration::from_millis(250));
                }
            }
            let _ = std::fs::remove_dir_all(&tmp);
        });
        Ok(Self::from_annex_b_receiver(rx, stop))
    }
}

impl Drop for NetworkStreamFrameSource {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

impl FrameSource for NetworkStreamFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        while let Ok(chunk) = self.rx.try_recv() {
            if let Some(packed) = self.packer.pack_annex_b(&chunk) {
                if let Some(avcc) = packed.avcc_record {
                    if let Ok(dec) = BaselineH264Decoder::from_avcc(&avcc) {
                        self.decoder = Some(dec);
                    }
                }
                if let Some(dec) = self.decoder.as_mut() {
                    if let Ok(decoded) = dec.decode_avcc_sample(&packed.avcc_sample) {
                        if let Ok(rgb) = yuv420p_to_rgb24(
                            &decoded.y,
                            &decoded.u,
                            &decoded.v,
                            decoded.width,
                            decoded.height,
                        ) {
                            if let Ok(frame) = Frame::from_bgra(
                                decoded.width as u32,
                                decoded.height as u32,
                                self.pts_ms,
                                upscale::rgb24_to_bgra(&rgb),
                            ) {
                                self.pts_ms = self.pts_ms.saturating_add(33);
                                self.picture = Some(frame);
                            }
                        }
                    }
                }
            }
        }
        Ok(self.picture.clone())
    }
}

/// The registry the engine resolves layer sources through.
#[derive(Default)]
pub struct SourceRegistry {
    sources: HashMap<String, Box<dyn FrameSource>>,
}

impl SourceRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, id: &str, source: Box<dyn FrameSource>) {
        self.sources.insert(id.into(), source);
    }

    pub fn register_srt(&mut self, id: &str, source: SrtStreamSource) {
        self.register(id, Box::new(SrtFrameSource::new(source)));
    }

    pub fn register_game(&mut self, id: &str, target: &str) {
        self.register(id, Box::new(GameCaptureSource::new(target)));
    }

    pub fn register_image(&mut self, id: &str, path: &std::path::Path) -> R<()> {
        let source = ImageFrameSource::open(path)?;
        self.register(id, Box::new(source));
        Ok(())
    }

    pub fn register_text(&mut self, id: &str, text: &str, width: u32, height: u32) {
        self.register(id, Box::new(TextFrameSource::new(text, width, height)));
    }

    pub fn register_browser(&mut self, id: &str, spec: &str, width: u32, height: u32) {
        self.register(id, Box::new(BrowserOverlaySource::new(spec, width, height)));
    }

    pub fn register_network_stream(
        &mut self,
        id: &str,
        url: &str,
        stop: Arc<AtomicBool>,
    ) -> R<()> {
        let source = NetworkStreamFrameSource::connect(url, stop)?;
        self.register(id, Box::new(source));
        Ok(())
    }

    /// Register a scene source fed by a local WHIP ingest session or named WHEP viewer.
    pub fn register_whep(
        &mut self,
        id: &str,
        endpoint_name: &str,
        resource: &str,
        stop: Arc<AtomicBool>,
    ) -> R<()> {
        let source = super::whep::WhepFrameSource::connect(endpoint_name, resource, stop)?;
        self.register(id, Box::new(source));
        Ok(())
    }

    /// Register a scene source subscribed directly to a remote WHEP (`draft-ietf-wish-whep`) URL.
    pub fn register_whep_url(
        &mut self,
        id: &str,
        url: &str,
        token: Option<&str>,
        stop: Arc<AtomicBool>,
    ) -> R<()> {
        let source = super::whep::WhepFrameSource::connect_url(url, token, stop)?;
        self.register(id, Box::new(source));
        Ok(())
    }

    pub fn get_mut(&mut self, id: &str) -> Option<&mut (dyn FrameSource + '_)> {
        match self.sources.get_mut(id) {
            Some(source) => Some(&mut **source),
            None => None,
        }
    }

    pub fn contains(&self, id: &str) -> bool {
        self.sources.contains_key(id)
    }

    pub fn ids(&self) -> Vec<String> {
        self.sources.keys().cloned().collect()
    }
}

/// The SDI capability probe the Studio mode exposes: which interfaces are
/// present and whether they carry timecode and key/fill.
pub fn sdi_inventory() -> Vec<SdiDevice> {
    probe_sdi_devices()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_kind_names_round_trip() {
        for kind in [
            SourceKind::Screen,
            SourceKind::Window,
            SourceKind::Game,
            SourceKind::Camera,
            SourceKind::Microphone,
            SourceKind::MediaFile,
            SourceKind::Image,
            SourceKind::Text,
            SourceKind::Browser,
            SourceKind::Sdi,
            SourceKind::Color,
            SourceKind::Srt,
            SourceKind::NetworkStream,
            SourceKind::WhepStream,
        ] {
            assert_eq!(SourceKind::parse(kind.name()), Some(kind));
        }
        assert_eq!(SourceKind::parse("nonsense"), None);
    }

    #[test]
    fn image_text_and_browser_sources_render_real_pixels() {
        // 1. Image source from real PNG bytes.
        let png = crate::snapshot_png::encode(8, 8, &vec![0x00_20_A0_F0; 64], &[]);
        let mut img_src = ImageFrameSource::from_bytes(&png).expect("PNG image source");
        let img_frame = img_src.read_frame().unwrap().unwrap();
        assert_eq!((img_frame.width, img_frame.height), (8, 8));
        assert_eq!(img_frame.pixel(4, 4), [0xF0, 0xA0, 0x20, 255]);

        // 2. Text source renders distinct foreground glyph pixels over background.
        let mut txt_src = TextFrameSource::new("LIVE", 96, 40);
        let txt_frame = txt_src.read_frame().unwrap().unwrap();
        assert_eq!((txt_frame.width, txt_frame.height), (96, 40));
        let white_pixels = txt_frame
            .bgra
            .chunks_exact(4)
            .filter(|px| px[0] == 255 && px[1] == 255 && px[2] == 255)
            .count();
        assert!(white_pixels > 20, "text source must rasterize visible glyph pixels, got {white_pixels}");

        // 3. Browser overlay source parses HTML/CSS without any webview and renders card pixels.
        let mut br_src = BrowserOverlaySource::new(
            "<div style='background:#102030; color:#ffffff'><h2>ON AIR</h2></div>",
            128,
            48,
        );
        let br_frame = br_src.read_frame().unwrap().unwrap();
        assert_eq!((br_frame.width, br_frame.height), (128, 48));
        // Background colour #102030 -> BGRA [0x30, 0x20, 0x10, 235]
        assert_eq!(br_frame.pixel(120, 44), [0x30, 0x20, 0x10, 235]);
        let fg_pixels = br_frame
            .bgra
            .chunks_exact(4)
            .filter(|px| px[0] == 255 && px[1] == 255 && px[2] == 255)
            .count();
        assert!(fg_pixels > 20, "browser overlay must render text pixels, got {fg_pixels}");
    }

    #[test]
    fn network_stream_source_decodes_live_h264_annex_b_into_studio_bgra_frame() {
        let (w, h) = (64usize, 64usize);
        let topo = crate::media_pipeline::active_topology(false);
        let mut enc = crate::media_pipeline::h264::RealH264Encoder::new(w, h, 30, 800);
        let y = vec![180u8; w * h];
        let u = vec![128u8; (w / 2) * (h / 2)];
        let v = vec![128u8; (w / 2) * (h / 2)];
        let (encoded, _) = enc.encode_yuv420p(&topo, &y, &u, &v, 0, true);
        let avcc = enc.avcc_record();
        // Rebuild Annex-B stream from avcC SPS/PPS + AVCC sample.
        let mut annex_b = Vec::new();
        let sps_len = u16::from_be_bytes([avcc[6], avcc[7]]) as usize;
        annex_b.extend_from_slice(&[0, 0, 0, 1]);
        annex_b.extend_from_slice(&avcc[8..8 + sps_len]);
        let pps_off = 8 + sps_len + 1;
        let pps_len = u16::from_be_bytes([avcc[pps_off], avcc[pps_off + 1]]) as usize;
        annex_b.extend_from_slice(&[0, 0, 0, 1]);
        annex_b.extend_from_slice(&avcc[pps_off + 2..pps_off + 2 + pps_len]);
        let mut off = 0usize;
        while off + 4 <= encoded.avcc_sample.len() {
            let nlen = u32::from_be_bytes([
                encoded.avcc_sample[off],
                encoded.avcc_sample[off + 1],
                encoded.avcc_sample[off + 2],
                encoded.avcc_sample[off + 3],
            ]) as usize;
            off += 4;
            annex_b.extend_from_slice(&[0, 0, 0, 1]);
            annex_b.extend_from_slice(&encoded.avcc_sample[off..off + nlen]);
            off += nlen;
        }

        let (tx, rx) = mpsc::channel();
        tx.send(annex_b).unwrap();
        let mut src = NetworkStreamFrameSource::from_annex_b_receiver(
            rx,
            Arc::new(AtomicBool::new(false)),
        );
        let frame = src
            .read_frame()
            .expect("NetworkStreamFrameSource decode must succeed")
            .expect("must yield decoded Studio BGRA frame");
        assert_eq!((frame.width, frame.height), (64, 64));
        assert!(frame.pixel(32, 32)[0] > 140, "decoded bright gray BGRA pixel");
    }

    #[test]
    fn mock_source_replays_then_runs_dry() {
        let frames = vec![
            Frame::solid([255, 0, 0, 255], 4, 4, 0),
            Frame::solid([0, 255, 0, 255], 4, 4, 33),
        ];
        let mut source = MockFrameSource::new("test", frames);
        let first = source.read_frame().unwrap().unwrap();
        assert_eq!(first.pixel(0, 0), [255, 0, 0, 255]);
        let second = source.read_frame().unwrap().unwrap();
        assert_eq!(second.pixel(0, 0), [0, 255, 0, 255]);
        // Dry: None, never an error, never a panic.
        assert!(source.read_frame().unwrap().is_none());
    }

    #[test]
    fn colour_source_produces_its_colour() {
        let mut source = ColorSource {
            color: [10, 20, 30, 255],
            width: 8,
            height: 8,
            pts_ms: 0,
        };
        let frame = source.read_frame().unwrap().unwrap();
        assert_eq!((frame.width, frame.height), (8, 8));
        assert_eq!(frame.pixel(3, 3), [10, 20, 30, 255]);
        // It keeps producing: a backdrop never runs dry.
        assert!(source.read_frame().unwrap().is_some());
    }

    #[test]
    fn registry_resolves_registered_sources_only() {
        let mut registry = SourceRegistry::new();
        registry.register(
            "cam:0",
            Box::new(MockFrameSource::new(
                "cam",
                vec![Frame::solid([1, 2, 3, 255], 2, 2, 0)],
            )),
        );
        assert!(registry.contains("cam:0"));
        assert!(!registry.contains("cam:1"));
        let frame = registry.get_mut("cam:0").unwrap().read_frame().unwrap();
        assert_eq!(frame.unwrap().pixel(0, 0), [1, 2, 3, 255]);
        assert!(registry.get_mut("cam:1").is_none());
        assert_eq!(registry.ids(), vec!["cam:0".to_string()]);
    }

    #[test]
    fn source_listing_always_offers_the_screen() {
        let sources = list_sources();
        assert!(sources.iter().any(|s| s.kind == SourceKind::Screen));
        // Every listed source carries a non-empty id and name.
        for source in &sources {
            assert!(!source.id.is_empty());
            assert!(!source.name.is_empty());
        }
    }
}
