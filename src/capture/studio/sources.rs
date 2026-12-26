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
    atomic::{AtomicBool, AtomicU64, Ordering},
    mpsc::{self, Receiver},
    Arc,
};
use std::thread;

use disc_os_ffi::capture_devices::{
    self as devices, list_cameras, probe_sdi_devices, CaptureRect, DeviceKind, MonitorInfo,
    SdiDevice, WindowInfo,
};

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
    /// A dedicated low-latency fullscreen or titled game capture.
    Game,
    /// A camera at this device index.
    Camera,
    /// A microphone at this device index.
    Microphone,
    /// A media file played through the engine.
    MediaFile,
    /// A static image overlay (PNG, BMP, PPM, or TGA) with alpha preservation.
    Image,
    /// A pure-Rust live text or watched-file lower-third/label source.
    Text,
    /// A self-contained pure-Rust HTTP/HTML overlay source (zero foreign browser runtime).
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
        Some(match name {
            "screen" => SourceKind::Screen,
            "window" => SourceKind::Window,
            "game" => SourceKind::Game,
            "camera" => SourceKind::Camera,
            "microphone" => SourceKind::Microphone,
            "media" => SourceKind::MediaFile,
            "image" => SourceKind::Image,
            "text" => SourceKind::Text,
            "browser" => SourceKind::Browser,
            "sdi" => SourceKind::Sdi,
            "color" => SourceKind::Color,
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

/// Enumerate the hardware inputs this platform offers: the screen source,
/// real visible desktop windows, distinct game capture targets (including any
/// borderless/fullscreen game windows), every camera/microphone, every SDI
/// interface, and active WHEP sessions. Pure metadata - reading pixels goes
/// through a registered [`FrameSource`].
pub fn list_sources() -> Vec<SourceInfo> {
    let mut out = vec![
        SourceInfo {
            id: "screen".into(),
            kind: SourceKind::Screen,
            name: "Screen".into(),
        },
        SourceInfo {
            id: "game:fullscreen".into(),
            kind: SourceKind::Game,
            name: "Game Capture (Fullscreen)".into(),
        },
        SourceInfo {
            id: "game:active".into(),
            kind: SourceKind::Game,
            name: "Game Capture (Active Window)".into(),
        },
        SourceInfo {
            id: "image".into(),
            kind: SourceKind::Image,
            name: "Image Overlay".into(),
        },
        SourceInfo {
            id: "text:Live".into(),
            kind: SourceKind::Text,
            name: "Text Overlay".into(),
        },
        SourceInfo {
            id: "browser:html:<h1>Studio Overlay</h1>".into(),
            kind: SourceKind::Browser,
            name: "Web Overlay".into(),
        },
    ];
    let monitors = devices::enumerate_monitors();
    let windows = devices::enumerate_windows();
    for win in &windows {
        if !win.visible {
            continue;
        }
        out.push(SourceInfo {
            id: format!("window:{}", win.id),
            kind: SourceKind::Window,
            name: format!("{} ({}x{})", win.title, win.bounds.width, win.bounds.height),
        });
        if is_fullscreen_window(win, &monitors) {
            out.push(SourceInfo {
                id: format!("game:window:{}", win.id),
                kind: SourceKind::Game,
                name: format!("Game: {}", win.title),
            });
        }
    }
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

// ---------------------------------------------------------------------------
// Pure-Rust Image, Text, Browser, and Game Studio Sources (P1-07)
// ---------------------------------------------------------------------------

/// Pure-Rust static image overlay source decoding BMP (24/32-bit), PPM (`P6`),
/// TGA (uncompressed 24/32-bit), and PNG (8-bit RGB/RGBA/Grayscale) into
/// alpha-preserving BGRA frames.
pub struct ImageFrameSource {
    frame: Frame,
}

impl ImageFrameSource {
    pub fn from_file(path: &std::path::Path) -> R<Self> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("Cannot read image source {}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> R<Self> {
        let (w, h, bgra) = decode_image_to_bgra(bytes)?;
        let frame = Frame::from_bgra(w, h, 0, bgra)?;
        Ok(Self { frame })
    }
}

impl FrameSource for ImageFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        Ok(Some(self.frame.clone()))
    }
}

fn decode_image_to_bgra(bytes: &[u8]) -> R<(u32, u32, Vec<u8>)> {
    if bytes.len() >= 8 && &bytes[0..8] == b"\x89PNG\r\n\x1A\n" {
        decode_png_to_bgra(bytes)
    } else if bytes.len() >= 54 && &bytes[0..2] == b"BM" {
        decode_bmp_to_bgra(bytes)
    } else if bytes.len() >= 9 && &bytes[0..2] == b"P6" {
        decode_ppm_to_bgra(bytes)
    } else if bytes.len() >= 18 && bytes[2] == 2 && matches!(bytes[16], 24 | 32) {
        decode_tga_to_bgra(bytes)
    } else {
        Err("Unsupported image format (expected PNG, BMP, PPM P6, or uncompressed TGA)".into())
    }
}

fn decode_bmp_to_bgra(bytes: &[u8]) -> R<(u32, u32, Vec<u8>)> {
    let pixel_offset = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
    let width = i32::from_le_bytes(bytes[18..22].try_into().unwrap());
    let height_raw = i32::from_le_bytes(bytes[22..26].try_into().unwrap());
    let bpp = u16::from_le_bytes(bytes[28..30].try_into().unwrap());
    let compression = u32::from_le_bytes(bytes[30..34].try_into().unwrap());
    if width <= 0 || height_raw == 0 || !matches!(bpp, 24 | 32) || (compression != 0 && compression != 3) {
        return Err("Unsupported BMP image layout (expected uncompressed 24-bit or 32-bit)".into());
    }
    let w = width as usize;
    let h = height_raw.unsigned_abs() as usize;
    let top_down = height_raw < 0;
    let src_bpp = (bpp / 8) as usize;
    let stride = (w * src_bpp + 3) & !3;
    if pixel_offset.saturating_add(stride.saturating_mul(h)) > bytes.len() {
        return Err("Truncated BMP image pixel data".into());
    }
    let mut bgra = vec![0u8; w * h * 4];
    for row in 0..h {
        let src_row = if top_down { row } else { h - 1 - row };
        let src_base = pixel_offset + src_row * stride;
        let dst_base = row * w * 4;
        for col in 0..w {
            let s = src_base + col * src_bpp;
            let d = dst_base + col * 4;
            bgra[d] = bytes[s];
            bgra[d + 1] = bytes[s + 1];
            bgra[d + 2] = bytes[s + 2];
            bgra[d + 3] = if src_bpp == 4 { bytes[s + 3] } else { 255 };
        }
    }
    Ok((w as u32, h as u32, bgra))
}

fn decode_ppm_to_bgra(bytes: &[u8]) -> R<(u32, u32, Vec<u8>)> {
    let mut pos = 2usize;
    let next_token = |pos: &mut usize| -> Option<String> {
        while *pos < bytes.len() {
            if bytes[*pos] == b'#' {
                while *pos < bytes.len() && bytes[*pos] != b'\n' {
                    *pos += 1;
                }
            } else if bytes[*pos].is_ascii_whitespace() {
                *pos += 1;
            } else {
                break;
            }
        }
        let start = *pos;
        while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
        (*pos > start).then(|| String::from_utf8_lossy(&bytes[start..*pos]).into_owned())
    };
    let w: usize = next_token(&mut pos)
        .and_then(|s| s.parse().ok())
        .ok_or("Invalid PPM width")?;
    let h: usize = next_token(&mut pos)
        .and_then(|s| s.parse().ok())
        .ok_or("Invalid PPM height")?;
    let maxval: u32 = next_token(&mut pos)
        .and_then(|s| s.parse().ok())
        .ok_or("Invalid PPM maxval")?;
    if w == 0 || h == 0 || maxval == 0 || maxval > 255 {
        return Err("Unsupported PPM dimensions or maxval".into());
    }
    if pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    let need = w.checked_mul(h).and_then(|p| p.checked_mul(3)).ok_or("PPM overflow")?;
    if pos + need > bytes.len() {
        return Err("Truncated PPM pixel payload".into());
    }
    let mut bgra = Vec::with_capacity(w * h * 4);
    for rgb in bytes[pos..pos + need].chunks_exact(3) {
        bgra.extend_from_slice(&[rgb[2], rgb[1], rgb[0], 255]);
    }
    Ok((w as u32, h as u32, bgra))
}

fn decode_tga_to_bgra(bytes: &[u8]) -> R<(u32, u32, Vec<u8>)> {
    let id_len = usize::from(bytes[0]);
    let w = usize::from(u16::from_le_bytes([bytes[12], bytes[13]]));
    let h = usize::from(u16::from_le_bytes([bytes[14], bytes[15]]));
    let bpp = usize::from(bytes[16]) / 8;
    let top_down = (bytes[17] & 0x20) != 0;
    let off = 18 + id_len;
    if w == 0 || h == 0 || off + w * h * bpp > bytes.len() {
        return Err("Truncated or empty TGA image".into());
    }
    let mut bgra = vec![0u8; w * h * 4];
    for row in 0..h {
        let src_row = if top_down { row } else { h - 1 - row };
        for col in 0..w {
            let s = off + (src_row * w + col) * bpp;
            let d = (row * w + col) * 4;
            bgra[d] = bytes[s];
            bgra[d + 1] = bytes[s + 1];
            bgra[d + 2] = bytes[s + 2];
            bgra[d + 3] = if bpp == 4 { bytes[s + 3] } else { 255 };
        }
    }
    Ok((w as u32, h as u32, bgra))
}

fn decode_png_to_bgra(bytes: &[u8]) -> R<(u32, u32, Vec<u8>)> {
    let mut pos = 8usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut idat = Vec::new();
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let kind = &bytes[pos + 4..pos + 8];
        if pos + 12 + len > bytes.len() {
            return Err("Truncated PNG chunk".into());
        }
        let data = &bytes[pos + 8..pos + 8 + len];
        pos += 12 + len;
        match kind {
            b"IHDR" if data.len() >= 13 => {
                width = u32::from_be_bytes(data[0..4].try_into().unwrap()) as usize;
                height = u32::from_be_bytes(data[4..8].try_into().unwrap()) as usize;
                bit_depth = data[8];
                color_type = data[9];
                if data[10] != 0 || data[11] != 0 || data[12] != 0 {
                    return Err("Unsupported interlaced or non-standard PNG".into());
                }
            }
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
    }
    if width == 0 || height == 0 || bit_depth != 8 || !matches!(color_type, 0 | 2 | 4 | 6) {
        return Err("Unsupported PNG parameters (expected 8-bit Gray/RGB/RGBA)".into());
    }
    if idat.len() < 6 {
        return Err("PNG IDAT zlib stream truncated".into());
    }
    let raw = inflate_deflate_blocks(&idat[2..idat.len() - 4])?;
    let bpp = match color_type {
        0 => 1usize,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => unreachable!(),
    };
    let stride = width * bpp;
    if raw.len() < height * (stride + 1) {
        return Err("Decompressed PNG scanlines truncated".into());
    }
    let mut prev = vec![0u8; stride];
    let mut cur = vec![0u8; stride];
    let mut bgra = vec![0u8; width * height * 4];
    for row in 0..height {
        let ftype = raw[row * (stride + 1)];
        let scan = &raw[row * (stride + 1) + 1..row * (stride + 1) + 1 + stride];
        for i in 0..stride {
            let a = if i >= bpp { cur[i - bpp] } else { 0 };
            let b = prev[i];
            let c = if i >= bpp { prev[i - bpp] } else { 0 };
            cur[i] = match ftype {
                0 => scan[i],
                1 => scan[i].wrapping_add(a),
                2 => scan[i].wrapping_add(b),
                3 => scan[i].wrapping_add(((u16::from(a) + u16::from(b)) / 2) as u8),
                4 => {
                    let p = i32::from(a) + i32::from(b) - i32::from(c);
                    let pa = (p - i32::from(a)).abs();
                    let pb = (p - i32::from(b)).abs();
                    let pc = (p - i32::from(c)).abs();
                    let pr = if pa <= pb && pa <= pc {
                        a
                    } else if pb <= pc {
                        b
                    } else {
                        c
                    };
                    scan[i].wrapping_add(pr)
                }
                _ => return Err(format!("Unsupported PNG scanline filter {ftype}")),
            };
        }
        for col in 0..width {
            let d = (row * width + col) * 4;
            match color_type {
                0 => {
                    let g = cur[col];
                    bgra[d..d + 4].copy_from_slice(&[g, g, g, 255]);
                }
                2 => {
                    let s = col * 3;
                    bgra[d..d + 4].copy_from_slice(&[cur[s + 2], cur[s + 1], cur[s], 255]);
                }
                4 => {
                    let s = col * 2;
                    let g = cur[s];
                    bgra[d..d + 4].copy_from_slice(&[g, g, g, cur[s + 1]]);
                }
                6 => {
                    let s = col * 4;
                    bgra[d..d + 4].copy_from_slice(&[cur[s + 2], cur[s + 1], cur[s], cur[s + 3]]);
                }
                _ => unreachable!(),
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    Ok((width as u32, height as u32, bgra))
}

fn inflate_deflate_blocks(data: &[u8]) -> R<Vec<u8>> {
    struct Bits<'a> {
        data: &'a [u8],
        pos: usize,
    }
    impl<'a> Bits<'a> {
        fn read(&mut self, n: usize) -> R<u32> {
            let mut v = 0u32;
            for i in 0..n {
                let byte_i = self.pos / 8;
                if byte_i >= self.data.len() {
                    return Err("Unexpected EOF in DEFLATE bitstream".into());
                }
                let bit = (self.data[byte_i] >> (self.pos % 8)) & 1;
                v |= u32::from(bit) << i;
                self.pos += 1;
            }
            Ok(v)
        }
        fn align_byte(&mut self) {
            self.pos = (self.pos + 7) & !7;
        }
    }
    struct Huff {
        codes: Vec<(u8, u16, u16)>, // (len, rev_code, sym)
    }
    impl Huff {
        fn from_lengths(lens: &[u8]) -> R<Self> {
            let max_bits = lens.iter().copied().max().unwrap_or(0) as usize;
            if max_bits == 0 {
                return Ok(Self { codes: Vec::new() });
            }
            let mut bl_count = [0u16; 16];
            for &l in lens {
                if l > 0 {
                    bl_count[l as usize] += 1;
                }
            }
            let mut next_code = [0u16; 16];
            let mut code = 0u16;
            for bits in 1..=max_bits {
                code = (code + bl_count[bits - 1]) << 1;
                next_code[bits] = code;
            }
            let mut codes = Vec::new();
            for (sym, &l) in lens.iter().enumerate() {
                if l > 0 {
                    let c = next_code[l as usize];
                    next_code[l as usize] += 1;
                    codes.push((l, c, sym as u16));
                }
            }
            Ok(Self { codes })
        }
        fn decode(&self, bits: &mut Bits<'_>) -> R<u16> {
            let mut acc = 0u16;
            for len in 1..=15u8 {
                acc = (acc << 1) | (bits.read(1)? as u16);
                if let Some(&(_, _, sym)) = self.codes.iter().find(|&&(l, c, _)| l == len && c == acc) {
                    return Ok(sym);
                }
            }
            Err("Invalid DEFLATE Huffman symbol".into())
        }
    }
    const LEN_BASE: [u16; 29] = [
        3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0,
    ];
    const DIST_BASE: [u16; 30] = [
        1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,
        1025,1537,2049,3073,4097,6145,8193,12289,16385,24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,
    ];
    let mut b = Bits { data, pos: 0 };
    let mut out = Vec::new();
    loop {
        let bfinal = b.read(1)?;
        let btype = b.read(2)?;
        match btype {
            0 => {
                b.align_byte();
                let byte_pos = b.pos / 8;
                if byte_pos + 4 > data.len() {
                    return Err("Truncated uncompressed DEFLATE block".into());
                }
                let len = u16::from_le_bytes([data[byte_pos], data[byte_pos + 1]]) as usize;
                let start = byte_pos + 4;
                if start + len > data.len() {
                    return Err("Truncated uncompressed DEFLATE payload".into());
                }
                out.extend_from_slice(&data[start..start + len]);
                b.pos = (start + len) * 8;
            }
            1 | 2 => {
                let (lit_huff, dist_huff) = if btype == 1 {
                    let mut lit = vec![8u8; 288];
                    for v in &mut lit[144..256] { *v = 9; }
                    for v in &mut lit[256..280] { *v = 7; }
                    let dist = vec![5u8; 32];
                    (Huff::from_lengths(&lit)?, Huff::from_lengths(&dist)?)
                } else {
                    let hlit = b.read(5)? as usize + 257;
                    let hdist = b.read(5)? as usize + 1;
                    let hclen = b.read(4)? as usize + 4;
                    const CL_ORDER: [usize; 19] = [
                        16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15,
                    ];
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[CL_ORDER[i]] = b.read(3)? as u8;
                    }
                    let cl_huff = Huff::from_lengths(&cl_lens)?;
                    let mut all = Vec::with_capacity(hlit + hdist);
                    while all.len() < hlit + hdist {
                        let sym = cl_huff.decode(&mut b)?;
                        match sym {
                            0..=15 => all.push(sym as u8),
                            16 => {
                                let rep = b.read(2)? as usize + 3;
                                let prev = *all.last().ok_or("Invalid DEFLATE repeat")?;
                                all.resize(all.len() + rep, prev);
                            }
                            17 => {
                                let rep = b.read(3)? as usize + 3;
                                all.resize(all.len() + rep, 0);
                            }
                            18 => {
                                let rep = b.read(7)? as usize + 11;
                                all.resize(all.len() + rep, 0);
                            }
                            _ => return Err("Invalid DEFLATE code-length symbol".into()),
                        }
                    }
                    (
                        Huff::from_lengths(&all[..hlit])?,
                        Huff::from_lengths(&all[hlit..hlit + hdist])?,
                    )
                };
                loop {
                    let sym = lit_huff.decode(&mut b)?;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let li = (sym - 257) as usize;
                        if li >= LEN_BASE.len() {
                            return Err("Invalid DEFLATE length symbol".into());
                        }
                        let length = usize::from(LEN_BASE[li])
                            + (b.read(usize::from(LEN_EXTRA[li]))? as usize);
                        let di = dist_huff.decode(&mut b)? as usize;
                        if di >= DIST_BASE.len() {
                            return Err("Invalid DEFLATE distance symbol".into());
                        }
                        let dist = usize::from(DIST_BASE[di])
                            + (b.read(usize::from(DIST_EXTRA[di]))? as usize);
                        if dist == 0 || dist > out.len() {
                            return Err("DEFLATE back-reference out of bounds".into());
                        }
                        for _ in 0..length {
                            let byte = out[out.len() - dist];
                            out.push(byte);
                        }
                    }
                }
            }
            _ => return Err("Invalid DEFLATE block type".into()),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

/// Pure-Rust live text & watched-file overlay source (`SourceKind::Text`).
pub struct TextFrameSource {
    inline_text: String,
    watch_file: Option<std::path::PathBuf>,
    last_text: String,
    width: u32,
    height: u32,
    font_size: f32,
    fg_bgra: [u8; 4],
    bg_bgra: [u8; 4],
    bold: bool,
    align: u32,
    cached: Option<Frame>,
}

impl TextFrameSource {
    /// Construct from a layer id: `"file:<path>"` watches a live text file,
    /// `"text:<label>"` or plain string renders inline text.
    pub fn from_spec(spec: &str, width: u32, height: u32) -> Self {
        let trimmed = spec.trim();
        let (watch_file, inline_text) = if let Some(path) = trimmed.strip_prefix("file:") {
            (Some(std::path::PathBuf::from(path.trim())), String::new())
        } else if let Some(txt) = trimmed.strip_prefix("text:") {
            (None, txt.to_owned())
        } else {
            (None, if trimmed.is_empty() { "Live".to_owned() } else { trimmed.to_owned() })
        };
        let w = width.max(64);
        let h = height.max(32);
        let font_size = ((h as f32) * 0.28).clamp(14.0, 48.0);
        Self {
            inline_text,
            watch_file,
            last_text: String::new(),
            width: w,
            height: h,
            font_size,
            fg_bgra: [250, 244, 240, 255],
            bg_bgra: [20, 14, 11, 185],
            bold: true,
            align: 0,
            cached: None,
        }
    }

    fn current_text(&self) -> String {
        if let Some(path) = &self.watch_file {
            std::fs::read_to_string(path).unwrap_or_else(|_| self.inline_text.clone())
        } else {
            self.inline_text.clone()
        }
    }
}

impl FrameSource for TextFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        let text = self.current_text();
        if self.cached.is_none() || text != self.last_text {
            let mut bgra = Vec::with_capacity((self.width * self.height * 4) as usize);
            for _ in 0..(self.width * self.height) {
                bgra.extend_from_slice(&self.bg_bgra);
            }
            let pad = ((self.width.min(self.height) as i32) / 14).clamp(6, 24);
            disc_library::ui_font::draw_text_bgra(
                &mut bgra,
                self.width,
                self.height,
                pad,
                pad,
                (self.width as i32 - pad * 2).max(16),
                (self.height as i32 - pad * 2).max(16),
                &text,
                self.font_size,
                self.bold,
                self.fg_bgra,
                self.align,
                true,
            );
            self.cached = Some(Frame::from_bgra(self.width, self.height, 0, bgra)?);
            self.last_text = text;
        }
        Ok(self.cached.clone())
    }
}

/// Pure-Rust self-contained live web/HTML overlay renderer (`SourceKind::Browser`).
///
/// Fetches HTTP/HTTPS overlay endpoints (or reads local HTML files / inline
/// `html:...` markup) without any external Chromium, WebView, or foreign UI
/// runtime (R1/R6), extracts headings, text, and basic CSS colors, and renders
/// live BGRA overlay frames into the Studio compositor.
pub struct BrowserFrameSource {
    rx: Receiver<Frame>,
    picture: Option<Frame>,
    stop: Arc<AtomicBool>,
}

fn parse_css_hex_color(html: &str, prop: &str) -> Option<[u8; 4]> {
    let lower = html.to_ascii_lowercase();
    let idx = lower.find(prop)?;
    let after = &lower[idx + prop.len()..];
    let hash = after.find('#')?;
    let hex = after[hash + 1..].trim();
    if hex.len() >= 6 {
        let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
        let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
        let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
        return Some([b, g, r, 235]);
    }
    None
}

fn render_html_to_frame(html: &str, width: u32, height: u32, pts_ms: u64) -> R<Frame> {
    let w = width.max(64);
    let h = height.max(32);
    let bg = parse_css_hex_color(html, "background-color").unwrap_or([24, 18, 12, 220]);
    let fg = parse_css_hex_color(html, "color").unwrap_or([250, 244, 240, 255]);
    // Strip <style>/<script> blocks and HTML tags into readable lines.
    let mut cleaned = String::with_capacity(html.len());
    let mut in_tag = false;
    let mut tag_buf = String::new();
    let mut skip_block: Option<&'static str> = None;
    for ch in html.chars() {
        if ch == '<' {
            in_tag = true;
            tag_buf.clear();
            continue;
        }
        if in_tag {
            if ch == '>' {
                in_tag = false;
                let tl = tag_buf.trim().to_ascii_lowercase();
                if tl.starts_with("script") {
                    skip_block = Some("/script");
                } else if tl.starts_with("style") {
                    skip_block = Some("/style");
                } else if let Some(end_tok) = skip_block {
                    if tl.starts_with(end_tok) {
                        skip_block = None;
                    }
                } else if matches!(
                    tl.split_whitespace().next().unwrap_or(""),
                    "br" | "br/" | "/p" | "/div" | "/h1" | "/h2" | "/h3" | "/li" | "/tr" | "/title"
                ) {
                    cleaned.push('\n');
                }
            } else {
                tag_buf.push(ch);
            }
            continue;
        }
        if skip_block.is_none() {
            cleaned.push(ch);
        }
    }
    let decoded = cleaned
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&nbsp;", " ");
    let body_lines: Vec<String> = decoded
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|l| !l.is_empty())
        .collect();
    let text = if body_lines.is_empty() {
        "Web Overlay".to_owned()
    } else {
        body_lines.join("\n")
    };
    let mut bgra = Vec::with_capacity((w * h * 4) as usize);
    for _ in 0..(w * h) {
        bgra.extend_from_slice(&bg);
    }
    let pad = ((w.min(h) as i32) / 14).clamp(6, 24);
    let font_size = ((h as f32) * 0.22).clamp(13.0, 36.0);
    disc_library::ui_font::draw_text_bgra(
        &mut bgra,
        w,
        h,
        pad,
        pad,
        (w as i32 - pad * 2).max(16),
        (h as i32 - pad * 2).max(16),
        &text,
        font_size,
        true,
        fg,
        0,
        true,
    );
    Frame::from_bgra(w, h, pts_ms, bgra)
}

impl BrowserFrameSource {
    /// Connect to an `http://`/`https://` URL, local HTML path, or inline
    /// `html:...` overlay specification.
    pub fn open(spec: &str, width: u32, height: u32, stop: Arc<AtomicBool>) -> R<Self> {
        let trimmed = spec.trim();
        let target = trimmed.strip_prefix("browser:").unwrap_or(trimmed).trim();
        let (tx, rx) = mpsc::sync_channel::<Frame>(2);
        if let Some(inline) = target.strip_prefix("html:") {
            let frame = render_html_to_frame(inline, width, height, 0)?;
            let _ = tx.try_send(frame.clone());
            return Ok(Self {
                rx,
                picture: Some(frame),
                stop,
            });
        }
        if target.starts_with("http://") || target.starts_with("https://") {
            let url = target.to_owned();
            let stop_bg = stop.clone();
            thread::spawn(move || {
                let mut pts = 0u64;
                while !stop_bg.load(Ordering::Relaxed) {
                    if let Ok(bytes) =
                        disc_library::stream_ingest::fetch_url(&url, &[], Duration::from_secs(4))
                    {
                        let html = String::from_utf8_lossy(&bytes);
                        if let Ok(frame) = render_html_to_frame(&html, width, height, pts) {
                            let _ = tx.try_send(frame);
                            pts = pts.saturating_add(1000);
                        }
                    }
                    for _ in 0..20 {
                        if stop_bg.load(Ordering::Relaxed) {
                            break;
                        }
                        thread::sleep(Duration::from_millis(100));
                    }
                }
            });
            return Ok(Self {
                rx,
                picture: None,
                stop,
            });
        }
        let html = std::fs::read_to_string(target)
            .map_err(|e| format!("Cannot read browser source {target:?}: {e}"))?;
        let frame = render_html_to_frame(&html, width, height, 0)?;
        Ok(Self {
            rx,
            picture: Some(frame),
            stop,
        })
    }
}

impl Drop for BrowserFrameSource {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

impl FrameSource for BrowserFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        while let Ok(frame) = self.rx.try_recv() {
            self.picture = Some(frame);
        }
        Ok(self.picture.clone())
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

// ---------------------------------------------------------------------------
// Distinct Platform Window & Game Capture Targets
// ---------------------------------------------------------------------------

/// Parsed selector for a Studio `SourceKind::Window` target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WindowTargetSelector {
    /// Capture the active foreground window (or first visible window when the
    /// platform does not report foreground title).
    Active,
    /// Capture a specific window by its platform handle / X11 XID.
    ById(u64),
    /// Capture a visible window matching this title (case-insensitive exact or substring).
    ByTitle(String),
}

/// Parsed selector for a Studio `SourceKind::Game` target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GameTargetSelector {
    /// Prefer a fullscreen / borderless game window covering a monitor; fall
    /// back to the active foreground window, or a fullscreen display only when
    /// no window list is exposed by the host.
    Fullscreen,
    /// Capture the currently active foreground game window.
    Active,
    /// Capture a specific game window by platform handle / X11 XID.
    ByWindowId(u64),
    /// Capture a game window matching a title or process name.
    ByTitle(String),
}

/// Concrete capture target resolved for a `SourceKind::Game` layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GameCaptureTarget {
    /// Distinct platform window captured directly by window handle/XID.
    Window(WindowInfo),
    /// Direct fullscreen monitor when no window server client list is present
    /// for `"game:fullscreen"`.
    FullscreenMonitor(MonitorInfo),
}

fn parse_window_numeric_id(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16).ok().filter(|&id| id != 0)
    } else {
        trimmed.parse::<u64>().ok().filter(|&id| id != 0)
    }
}

/// Parse a `SourceKind::Window` source ID (`window`, `window:active`,
/// `window:<id>`, `window:0x<hex>`, or `window:<title>`).
pub fn parse_window_selector(source_id: &str) -> WindowTargetSelector {
    let trimmed = source_id.trim();
    let stripped = trimmed
        .strip_prefix("window:")
        .or_else(|| trimmed.strip_prefix("win:"))
        .unwrap_or(trimmed)
        .trim();
    if stripped.is_empty()
        || stripped.eq_ignore_ascii_case("window")
        || stripped.eq_ignore_ascii_case("active")
    {
        return WindowTargetSelector::Active;
    }
    if let Some(id) = parse_window_numeric_id(stripped) {
        return WindowTargetSelector::ById(id);
    }
    WindowTargetSelector::ByTitle(stripped.to_owned())
}

/// Parse a `SourceKind::Game` source ID (`game`, `game:fullscreen`,
/// `game:active`, `game:window:<id>`, `game:<id>`, or `game:<title>`).
pub fn parse_game_selector(source_id: &str) -> GameTargetSelector {
    let trimmed = source_id.trim();
    let stripped = trimmed.strip_prefix("game:").unwrap_or(trimmed).trim();
    if stripped.is_empty()
        || stripped.eq_ignore_ascii_case("game")
        || stripped.eq_ignore_ascii_case("fullscreen")
    {
        return GameTargetSelector::Fullscreen;
    }
    if stripped.eq_ignore_ascii_case("active") {
        return GameTargetSelector::Active;
    }
    if let Some(win_spec) = stripped
        .strip_prefix("window:")
        .or_else(|| stripped.strip_prefix("win:"))
    {
        let win_spec = win_spec.trim();
        if let Some(id) = parse_window_numeric_id(win_spec) {
            return GameTargetSelector::ByWindowId(id);
        }
        if !win_spec.is_empty() {
            return GameTargetSelector::ByTitle(win_spec.to_owned());
        }
    }
    if let Some(id) = parse_window_numeric_id(stripped) {
        return GameTargetSelector::ByWindowId(id);
    }
    GameTargetSelector::ByTitle(stripped.to_owned())
}

/// True when `win` covers at least 95% of its owning monitor (typical for
/// borderless-windowed or exclusive-sized fullscreen game surfaces).
pub fn is_fullscreen_window(win: &WindowInfo, monitors: &[MonitorInfo]) -> bool {
    if !win.visible || win.bounds.width < 320 || win.bounds.height < 200 {
        return false;
    }
    let owner = win
        .monitor_index
        .and_then(|idx| monitors.get(idx))
        .or_else(|| {
            monitors
                .iter()
                .find(|m| m.bounds.intersection(&win.bounds).is_some())
        });
    let Some(mon) = owner else {
        return false;
    };
    let mon_area = mon.bounds.area();
    if mon_area == 0 {
        return false;
    }
    let overlap = win
        .bounds
        .intersection(&mon.bounds)
        .map(|r| r.area())
        .unwrap_or(0);
    overlap.saturating_mul(100) >= mon_area.saturating_mul(95)
}

fn match_window_by_title<'a>(windows: &'a [WindowInfo], needle: &str) -> Option<&'a WindowInfo> {
    let needle_lc = needle.trim().to_ascii_lowercase();
    if needle_lc.is_empty() {
        return None;
    }
    windows
        .iter()
        .find(|w| w.visible && w.title.trim().to_ascii_lowercase() == needle_lc)
        .or_else(|| {
            windows
                .iter()
                .find(|w| w.visible && w.title.to_ascii_lowercase().contains(&needle_lc))
        })
}

fn match_active_window<'a>(
    windows: &'a [WindowInfo],
    active: Option<&(String, String)>,
) -> Option<&'a WindowInfo> {
    let (title, process) = active?;
    if !title.trim().is_empty() {
        if let Some(found) = match_window_by_title(windows, title) {
            return Some(found);
        }
    }
    if !process.trim().is_empty() {
        if let Some(found) = match_window_by_title(windows, process) {
            return Some(found);
        }
    }
    None
}

/// Resolve a distinct visible desktop window for `SourceKind::Window`.
/// Refuses truthfully if the requested window does not exist rather than
/// silently aliasing the full display rectangle.
pub fn resolve_window_target(
    source_id: &str,
    windows: &[WindowInfo],
    active: Option<&(String, String)>,
) -> R<WindowInfo> {
    match parse_window_selector(source_id) {
        WindowTargetSelector::ById(id) => windows
            .iter()
            .find(|w| w.visible && w.id == id)
            .cloned()
            .ok_or_else(|| {
                format!(
                    "Window capture target '{source_id}' (id {id}) was not found among visible windows"
                )
            }),
        WindowTargetSelector::ByTitle(title) => match_window_by_title(windows, &title)
            .cloned()
            .ok_or_else(|| {
                format!(
                    "Window capture target '{source_id}' matching title {title:?} was not found among visible windows"
                )
            }),
        WindowTargetSelector::Active => match_active_window(windows, active)
            .or_else(|| windows.iter().find(|w| w.visible))
            .cloned()
            .ok_or_else(|| {
                format!("No visible desktop window is available for window capture target '{source_id}'")
            }),
    }
}

/// Resolve a distinct game capture target for `SourceKind::Game`.
///
/// Explicit window/title/active selectors ALWAYS bind to the matching window
/// (failing truthfully if missing). `"game:fullscreen"` prefers an actual
/// fullscreen/borderless game window, then an active window, and only targets a
/// fullscreen monitor when the platform exposes no visible windows at all.
pub fn resolve_game_target(
    source_id: &str,
    windows: &[WindowInfo],
    monitors: &[MonitorInfo],
    active: Option<&(String, String)>,
) -> R<GameCaptureTarget> {
    match parse_game_selector(source_id) {
        GameTargetSelector::ByWindowId(id) => windows
            .iter()
            .find(|w| w.visible && w.id == id)
            .cloned()
            .map(GameCaptureTarget::Window)
            .ok_or_else(|| {
                format!(
                    "Game capture target '{source_id}' (window id {id}) was not found among visible windows"
                )
            }),
        GameTargetSelector::ByTitle(title) => {
            if let Some(win) = match_window_by_title(windows, &title) {
                return Ok(GameCaptureTarget::Window(win.clone()));
            }
            if let Some((active_title, active_proc)) = active {
                let needle_lc = title.to_ascii_lowercase();
                if active_proc.to_ascii_lowercase().contains(&needle_lc)
                    || active_title.to_ascii_lowercase().contains(&needle_lc)
                {
                    if let Some(win) = match_active_window(windows, active) {
                        return Ok(GameCaptureTarget::Window(win.clone()));
                    }
                }
            }
            Err(format!(
                "Game capture target '{source_id}' matching {title:?} was not found among visible windows"
            ))
        }
        GameTargetSelector::Active => match_active_window(windows, active)
            .cloned()
            .map(GameCaptureTarget::Window)
            .ok_or_else(|| {
                format!(
                    "Game capture target '{source_id}' could not resolve an active foreground window"
                )
            }),
        GameTargetSelector::Fullscreen => {
            let fullscreen_wins: Vec<&WindowInfo> = windows
                .iter()
                .filter(|w| is_fullscreen_window(w, monitors))
                .collect();
            if let Some(active_win) = match_active_window(windows, active) {
                if fullscreen_wins.iter().any(|w| w.id == active_win.id) {
                    return Ok(GameCaptureTarget::Window(active_win.clone()));
                }
            }
            if let Some(first_fs) = fullscreen_wins.first() {
                return Ok(GameCaptureTarget::Window((*first_fs).clone()));
            }
            if let Some(active_win) = match_active_window(windows, active) {
                return Ok(GameCaptureTarget::Window(active_win.clone()));
            }
            if let Some(mon) = monitors
                .iter()
                .find(|m| m.primary)
                .or_else(|| monitors.first())
            {
                return Ok(GameCaptureTarget::FullscreenMonitor(mon.clone()));
            }
            Err(format!(
                "No fullscreen game window or monitor is available for target '{source_id}'"
            ))
        }
    }
}

/// Platform-backed Studio frame source bound to one distinct visible window
/// (`SourceKind::Window`), capturing that window's drawable/bounds directly
/// instead of aliasing the full display rectangle.
pub struct WindowFrameSource {
    source_id: String,
    window: WindowInfo,
    pts_ms: Arc<AtomicU64>,
    #[cfg(target_os = "linux")]
    x11: Option<devices::X11CaptureSession>,
}

impl WindowFrameSource {
    pub fn open(source_id: &str, pts_ms: Arc<AtomicU64>) -> R<Self> {
        let windows = devices::enumerate_windows();
        let active = devices::active_window_info();
        let window = resolve_window_target(source_id, &windows, active.as_ref())?;
        Ok(Self {
            source_id: source_id.to_owned(),
            window,
            pts_ms,
            #[cfg(target_os = "linux")]
            x11: devices::X11CaptureSession::open().ok(),
        })
    }

    pub fn target_window(&self) -> &WindowInfo {
        &self.window
    }

    fn try_rebind(&mut self) -> bool {
        let windows = devices::enumerate_windows();
        let active = devices::active_window_info();
        if let Ok(win) = resolve_window_target(&self.source_id, &windows, active.as_ref()) {
            self.window = win;
            return true;
        }
        false
    }
}

impl FrameSource for WindowFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        let grab = {
            #[cfg(target_os = "linux")]
            {
                if self.x11.is_none() {
                    self.x11 = devices::X11CaptureSession::open().ok();
                }
                if let Some(ref mut sess) = self.x11 {
                    sess.capture_window_bgra(self.window.id)
                } else {
                    devices::capture_window_bgra(self.window.id)
                }
            }
            #[cfg(not(target_os = "linux"))]
            {
                devices::capture_window_bgra(self.window.id)
            }
        };
        let (w, h, mut bgra) = match grab {
            Ok(frame) => frame,
            Err(_) => {
                // Window may have been recreated or closed; attempt to re-resolve
                // the same target (never silently falling back to the full display).
                if !self.try_rebind() {
                    return Ok(None);
                }
                match devices::capture_window_bgra(self.window.id) {
                    Ok(frame) => frame,
                    Err(_) => return Ok(None),
                }
            }
        };
        if w < 2 || h < 2 {
            return Ok(None);
        }
        for px in bgra.chunks_exact_mut(4) {
            px[3] = 255;
        }
        let pts = self.pts_ms.load(Ordering::Relaxed);
        Ok(Some(Frame::from_bgra(w as u32, h as u32, pts, bgra)?))
    }
}

/// Platform-backed Studio frame source bound to a distinct game capture target
/// (`SourceKind::Game`), capturing the resolved fullscreen/active/titled game
/// window directly instead of aliasing the display rectangle.
pub struct GameFrameSource {
    source_id: String,
    target: GameCaptureTarget,
    pts_ms: Arc<AtomicU64>,
    #[cfg(target_os = "linux")]
    x11: Option<devices::X11CaptureSession>,
}

impl GameFrameSource {
    pub fn open(source_id: &str, pts_ms: Arc<AtomicU64>) -> R<Self> {
        let windows = devices::enumerate_windows();
        let monitors = devices::enumerate_monitors();
        let active = devices::active_window_info();
        let target = resolve_game_target(source_id, &windows, &monitors, active.as_ref())?;
        Ok(Self {
            source_id: source_id.to_owned(),
            target,
            pts_ms,
            #[cfg(target_os = "linux")]
            x11: devices::X11CaptureSession::open().ok(),
        })
    }

    pub fn target(&self) -> &GameCaptureTarget {
        &self.target
    }

    fn try_rebind(&mut self) -> bool {
        let windows = devices::enumerate_windows();
        let monitors = devices::enumerate_monitors();
        let active = devices::active_window_info();
        if let Ok(target) = resolve_game_target(&self.source_id, &windows, &monitors, active.as_ref())
        {
            self.target = target;
            return true;
        }
        false
    }
}

impl FrameSource for GameFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        let grab = match &self.target {
            GameCaptureTarget::Window(win) => {
                #[cfg(target_os = "linux")]
                {
                    if self.x11.is_none() {
                        self.x11 = devices::X11CaptureSession::open().ok();
                    }
                    if let Some(ref mut sess) = self.x11 {
                        sess.capture_window_bgra(win.id)
                    } else {
                        devices::capture_window_bgra(win.id)
                    }
                }
                #[cfg(not(target_os = "linux"))]
                {
                    devices::capture_window_bgra(win.id)
                }
            }
            GameCaptureTarget::FullscreenMonitor(mon) => {
                let rect: CaptureRect = mon.bounds.even();
                #[cfg(target_os = "linux")]
                {
                    if self.x11.is_none() {
                        self.x11 = devices::X11CaptureSession::open().ok();
                    }
                    if let Some(ref mut sess) = self.x11 {
                        sess.capture_region_bgra(rect)
                    } else {
                        devices::capture_region_bgra(rect)
                    }
                }
                #[cfg(not(target_os = "linux"))]
                {
                    devices::capture_region_bgra(rect)
                }
            }
        };
        let (w, h, mut bgra) = match grab {
            Ok(frame) => frame,
            Err(_) => {
                if !self.try_rebind() {
                    return Ok(None);
                }
                match &self.target {
                    GameCaptureTarget::Window(win) => match devices::capture_window_bgra(win.id) {
                        Ok(frame) => frame,
                        Err(_) => return Ok(None),
                    },
                    GameCaptureTarget::FullscreenMonitor(mon) => {
                        match devices::capture_region_bgra(mon.bounds.even()) {
                            Ok(frame) => frame,
                            Err(_) => return Ok(None),
                        }
                    }
                }
            }
        };
        if w < 2 || h < 2 {
            return Ok(None);
        }
        for px in bgra.chunks_exact_mut(4) {
            px[3] = 255;
        }
        let pts = self.pts_ms.load(Ordering::Relaxed);
        Ok(Some(Frame::from_bgra(w as u32, h as u32, pts, bgra)?))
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

    pub fn register_image(&mut self, id: &str, path: &std::path::Path) -> R<()> {
        self.register(id, Box::new(ImageFrameSource::from_file(path)?));
        Ok(())
    }

    pub fn register_text(&mut self, id: &str, spec: &str, width: u32, height: u32) {
        self.register(id, Box::new(TextFrameSource::from_spec(spec, width, height)));
    }

    pub fn register_browser(
        &mut self,
        id: &str,
        spec: &str,
        width: u32,
        height: u32,
        stop: Arc<AtomicBool>,
    ) -> R<()> {
        self.register(id, Box::new(BrowserFrameSource::open(spec, width, height, stop)?));
        Ok(())
    }

    pub fn register_window(&mut self, id: &str, pts_ms: Arc<AtomicU64>) -> R<WindowInfo> {
        let source = WindowFrameSource::open(id, pts_ms)?;
        let info = source.target_window().clone();
        self.register(id, Box::new(source));
        Ok(info)
    }

    pub fn register_game(&mut self, id: &str, pts_ms: Arc<AtomicU64>) -> R<GameCaptureTarget> {
        let source = GameFrameSource::open(id, pts_ms)?;
        let target = source.target().clone();
        self.register(id, Box::new(source));
        Ok(target)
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
    fn image_text_and_browser_studio_sources_render_real_bgra_frames() {
        // 1. ImageFrameSource decodes a 4x4 32-bit BGRA BMP with alpha transparency.
        let mut bmp = Vec::new();
        let pixel_bytes = 4 * 4 * 4u32;
        bmp.extend_from_slice(b"BM");
        bmp.extend_from_slice(&(54 + pixel_bytes).to_le_bytes());
        bmp.extend_from_slice(&0u32.to_le_bytes());
        bmp.extend_from_slice(&54u32.to_le_bytes());
        bmp.extend_from_slice(&40u32.to_le_bytes());
        bmp.extend_from_slice(&4i32.to_le_bytes());
        bmp.extend_from_slice(&(-4i32).to_le_bytes()); // top-down
        bmp.extend_from_slice(&1u16.to_le_bytes());
        bmp.extend_from_slice(&32u16.to_le_bytes());
        bmp.extend_from_slice(&0u32.to_le_bytes());
        bmp.extend_from_slice(&pixel_bytes.to_le_bytes());
        bmp.extend_from_slice(&[0u8; 16]);
        for _ in 0..16 {
            bmp.extend_from_slice(&[10, 80, 220, 180]);
        }
        let mut img_src = ImageFrameSource::from_bytes(&bmp).unwrap();
        let img_frame = img_src.read_frame().unwrap().unwrap();
        assert_eq!((img_frame.width, img_frame.height), (4, 4));
        assert_eq!(img_frame.pixel(2, 2), [10, 80, 220, 180]);

        // 2. TextFrameSource renders inline text and refreshes when a watched file changes.
        let tmp_txt = std::env::temp_dir().join(format!(
            "disc-studio-text-src-{}.txt",
            std::process::id()
        ));
        std::fs::write(&tmp_txt, "Track One").unwrap();
        let mut txt_src = TextFrameSource::from_spec(
            &format!("file:{}", tmp_txt.display()),
            240,
            64,
        );
        let f1 = txt_src.read_frame().unwrap().unwrap();
        std::fs::write(&tmp_txt, "Track Two Updated").unwrap();
        let f2 = txt_src.read_frame().unwrap().unwrap();
        assert_ne!(f1.bgra, f2.bgra, "watched TextFrameSource must re-render on file update");
        let _ = std::fs::remove_file(&tmp_txt);

        // 3. BrowserFrameSource fetches live HTML over local loopback HTTP and renders BGRA overlay.
        use std::io::{Read, Write};
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = thread::spawn(move || {
            if let Ok((mut s, _)) = listener.accept() {
                let mut req = [0u8; 512];
                let _ = s.read(&mut req);
                let html = "<html><body style='background-color:#102030;color:#ffffff'><h1>Live Score</h1><p>Round 3</p></body></html>";
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{html}",
                    html.len()
                );
                let _ = s.write_all(resp.as_bytes());
            }
        });
        let stop = Arc::new(AtomicBool::new(false));
        let mut web_src = BrowserFrameSource::open(
            &format!("http://127.0.0.1:{port}/overlay"),
            240,
            80,
            stop.clone(),
        )
        .unwrap();
        let mut got = None;
        for _ in 0..40 {
            if let Some(frame) = web_src.read_frame().unwrap() {
                got = Some(frame);
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
        stop.store(true, Ordering::Relaxed);
        let _ = srv.join();
        let web_frame = got.expect("BrowserFrameSource must yield rendered BGRA frame");
        assert_eq!((web_frame.width, web_frame.height), (240, 80));
        // Background #102030 -> BGRA [0x30, 0x20, 0x10, 235]
        assert_eq!(web_frame.pixel(0, 0), [0x30, 0x20, 0x10, 235]);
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

    #[test]
    fn window_and_game_sources_select_distinct_targets_instead_of_aliasing_display() {
        let monitors = vec![MonitorInfo {
            id: "monitor:0".into(),
            index: 0,
            name: "Primary".into(),
            bounds: CaptureRect::new(0, 0, 1920, 1080),
            primary: true,
            scale_percent: 100,
            dpi_x1000: 96_000,
        }];
        let windows = vec![
            WindowInfo {
                id: 0x101,
                title: "Notes Editor".into(),
                pid: 1001,
                bounds: CaptureRect::new(100, 120, 640, 480),
                visible: true,
                monitor_index: Some(0),
            },
            WindowInfo {
                id: 0x202,
                title: "Arena Racer".into(),
                pid: 2002,
                bounds: CaptureRect::new(0, 0, 1920, 1080),
                visible: true,
                monitor_index: Some(0),
            },
        ];

        // Distinct window selection by decimal id, hex id, title, and active focus.
        let by_id = resolve_window_target("window:257", &windows, None).unwrap();
        assert_eq!(by_id.id, 0x101);
        assert_eq!(by_id.bounds, CaptureRect::new(100, 120, 640, 480));

        let by_hex = resolve_window_target("window:0x101", &windows, None).unwrap();
        assert_eq!(by_hex.id, 0x101);

        let by_title = resolve_window_target("window:Notes", &windows, None).unwrap();
        assert_eq!(by_title.id, 0x101);

        let active = ("Notes Editor".to_owned(), "notes".to_owned());
        let by_active = resolve_window_target("window:active", &windows, Some(&active)).unwrap();
        assert_eq!(by_active.id, 0x101);

        // Missing window target refuses truthfully instead of aliasing the display.
        assert!(resolve_window_target("window:0x9999", &windows, None).is_err());
        assert!(resolve_window_target("window:NonExistentApp", &windows, None).is_err());

        // Game capture fullscreen prefers the distinct borderless/fullscreen game window.
        let game_fs =
            resolve_game_target("game:fullscreen", &windows, &monitors, Some(&active)).unwrap();
        assert_eq!(game_fs, GameCaptureTarget::Window(windows[1].clone()));

        // Game capture by title or explicit window id binds directly to that window.
        let game_title = resolve_game_target("game:Arena Racer", &windows, &monitors, None).unwrap();
        assert_eq!(game_title, GameCaptureTarget::Window(windows[1].clone()));
        let game_wid = resolve_game_target("game:window:0x101", &windows, &monitors, None).unwrap();
        assert_eq!(game_wid, GameCaptureTarget::Window(windows[0].clone()));

        // Game capture active binds to active foreground window; missing explicit target fails.
        let game_act =
            resolve_game_target("game:active", &windows, &monitors, Some(&active)).unwrap();
        assert_eq!(game_act, GameCaptureTarget::Window(windows[0].clone()));
        assert!(resolve_game_target("game:MissingGame", &windows, &monitors, None).is_err());
        assert!(resolve_game_target("game:active", &windows, &monitors, None).is_err());

        // When no windows are reported at all, game:fullscreen falls back to the fullscreen monitor
        // while explicit window/game targets still refuse truthfully.
        let mon_only = resolve_game_target("game:fullscreen", &[], &monitors, None).unwrap();
        assert_eq!(mon_only, GameCaptureTarget::FullscreenMonitor(monitors[0].clone()));
        assert!(resolve_window_target("window:active", &[], None).is_err());
    }
}
