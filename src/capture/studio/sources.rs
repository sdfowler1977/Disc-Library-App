//! Where Studio-mode layers get their pixels.
//!
//! A layer names a source kind and an id; the engine resolves that name
//! through a registry of [`FrameSource`] objects. The trait is the injection
//! seam: hardware sources (cameras, SDI, screen grabs) implement it against
//! the OS FFI, while [`MockFrameSource`] replays a prepared frame list so the
//! whole compositor is testable without a camera, a capture card or a
//! display.

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    mpsc::{self, Receiver},
    Arc,
};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use disc_os_ffi::capture_devices::{
    self as devices, list_cameras, probe_sdi_devices, CaptureRect, DeviceKind, MonitorInfo,
    SdiDevice, WindowInfo,
};

use super::super::frame::{Frame, R};
use super::super::upscale;
use super::encoder::PacketKind;
use super::recorder::DisplaySource;
use super::stream::SrtStreamSource;
use crate::media_pipeline::color::yuv420p_to_rgb24;
use crate::media_pipeline::h264::BaselineH264Decoder;

/// The kinds of input an Studio scene layer can name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind {
    /// A monitor region grab.
    Screen,
    /// One top-level window.
    Window,
    /// A camera at this device index.
    Camera,
    /// A microphone at this device index.
    Microphone,
    /// A media file played through the engine.
    MediaFile,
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
    /// A pure-Rust HTML/CSS overlay or live web widget source.
    Browser,
    /// A static or watched image file (PNG, BMP, PPM) with full alpha compositing.
    Image,
    /// A pure-Rust text overlay or file-watched ticker / lower-third source.
    Text,
    /// A hook-free fullscreen, window, or executable game capture source.
    GameCapture,
}

impl SourceKind {
    /// The stable name persisted inside scene files.
    pub fn name(&self) -> &'static str {
        match self {
            SourceKind::Screen => "screen",
            SourceKind::Window => "window",
            SourceKind::Camera => "camera",
            SourceKind::Microphone => "microphone",
            SourceKind::MediaFile => "media",
            SourceKind::Sdi => "sdi",
            SourceKind::Color => "color",
            SourceKind::Srt => "srt",
            SourceKind::NetworkStream => "network_stream",
            SourceKind::WhepStream => "whep_stream",
            SourceKind::Browser => "browser",
            SourceKind::Image => "image",
            SourceKind::Text => "text",
            SourceKind::GameCapture => "game_capture",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "screen" => SourceKind::Screen,
            "window" => SourceKind::Window,
            "camera" => SourceKind::Camera,
            "microphone" => SourceKind::Microphone,
            "media" => SourceKind::MediaFile,
            "sdi" => SourceKind::Sdi,
            "color" => SourceKind::Color,
            "srt" => SourceKind::Srt,
            "network_stream" => SourceKind::NetworkStream,
            "whep_stream" => SourceKind::WhepStream,
            "browser" => SourceKind::Browser,
            "image" => SourceKind::Image,
            "text" => SourceKind::Text,
            "game_capture" | "game" => SourceKind::GameCapture,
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

/// A static or file-watched image source (PNG, BMP, or PPM) preserving alpha
/// transparency for Studio layer compositing.
pub struct ImageFrameSource {
    path: PathBuf,
    reload_on_change: bool,
    last_stamp: Option<(u64, Option<SystemTime>)>,
    cached: Option<Frame>,
    pts_ms: u64,
}

impl ImageFrameSource {
    pub fn open(path: &Path) -> R<Self> {
        let mut src = Self {
            path: path.to_path_buf(),
            reload_on_change: true,
            last_stamp: None,
            cached: None,
            pts_ms: 0,
        };
        src.load_now()?;
        Ok(src)
    }

    pub fn with_reload_on_change(mut self, reload: bool) -> Self {
        self.reload_on_change = reload;
        self
    }

    fn current_stamp(&self) -> Option<(u64, Option<SystemTime>)> {
        let meta = fs::metadata(&self.path).ok()?;
        Some((meta.len(), meta.modified().ok()))
    }

    fn load_now(&mut self) -> R<()> {
        if !self.path.is_file() {
            return Err(format!(
                "image source '{}' does not exist",
                self.path.display()
            ));
        }
        let raw = fs::read(&self.path)
            .map_err(|e| format!("image source '{}': {e}", self.path.display()))?;
        let (width, height, bgra) = decode_studio_image_to_bgra(&raw)?;
        let frame = Frame::from_bgra(width, height, self.pts_ms, bgra)?;
        self.last_stamp = self.current_stamp();
        self.cached = Some(frame);
        Ok(())
    }
}

/// Pure-Rust image decoder for Studio `ImageFrameSource` supporting PPM (P6/P3),
/// BMP (24/32-bit BI_RGB), and PNG (8-bit grayscale/RGB/palette/gray-alpha/RGBA
/// with RFC 1951 DEFLATE inflate and all 5 PNG scanline filters).
fn decode_studio_image_to_bgra(bytes: &[u8]) -> R<(u32, u32, Vec<u8>)> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return decode_png_to_bgra(bytes);
    }
    if bytes.len() >= 54 && &bytes[0..2] == b"BM" {
        return decode_bmp_to_bgra(bytes);
    }
    if bytes.len() >= 7 && (&bytes[0..2] == b"P6" || &bytes[0..2] == b"P3") {
        return decode_ppm_to_bgra(bytes);
    }
    Err("image source supports PNG, BMP, and PPM files".into())
}

fn decode_ppm_to_bgra(bytes: &[u8]) -> R<(u32, u32, Vec<u8>)> {
    let is_binary = &bytes[0..2] == b"P6";
    let mut i = 2usize;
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
        if *pos >= bytes.len() {
            return None;
        }
        let start = *pos;
        while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() && bytes[*pos] != b'#' {
            *pos += 1;
        }
        Some(String::from_utf8_lossy(&bytes[start..*pos]).into_owned())
    };
    let w: u32 = next_token(&mut i)
        .and_then(|s| s.parse().ok())
        .ok_or("PPM missing width")?;
    let h: u32 = next_token(&mut i)
        .and_then(|s| s.parse().ok())
        .ok_or("PPM missing height")?;
    let maxval: u32 = next_token(&mut i)
        .and_then(|s| s.parse().ok())
        .ok_or("PPM missing maxval")?;
    if w == 0 || h == 0 || maxval == 0 || maxval > 255 {
        return Err("PPM has unsupported dimensions or maxval".into());
    }
    let pixels = (w as usize)
        .checked_mul(h as usize)
        .ok_or("PPM dimensions overflow")?;
    let mut bgra = Vec::with_capacity(pixels * 4);
    if is_binary {
        if i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let need = pixels.checked_mul(3).ok_or("PPM size overflow")?;
        if i + need > bytes.len() {
            return Err("PPM pixel data truncated".into());
        }
        for rgb in bytes[i..i + need].chunks_exact(3) {
            bgra.extend_from_slice(&[rgb[2], rgb[1], rgb[0], 255]);
        }
    } else {
        for _ in 0..pixels {
            let r: u8 = next_token(&mut i)
                .and_then(|s| s.parse().ok())
                .ok_or("PPM P3 truncated")?;
            let g: u8 = next_token(&mut i)
                .and_then(|s| s.parse().ok())
                .ok_or("PPM P3 truncated")?;
            let b: u8 = next_token(&mut i)
                .and_then(|s| s.parse().ok())
                .ok_or("PPM P3 truncated")?;
            bgra.extend_from_slice(&[b, g, r, 255]);
        }
    }
    Ok((w, h, bgra))
}

fn decode_bmp_to_bgra(bytes: &[u8]) -> R<(u32, u32, Vec<u8>)> {
    let data_off = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
    let dib_size = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]);
    if dib_size < 40 {
        return Err("BMP DIB header too small".into());
    }
    let w = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
    let h_signed = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
    let bpp = u16::from_le_bytes([bytes[28], bytes[29]]);
    let compression = u32::from_le_bytes([bytes[30], bytes[31], bytes[32], bytes[33]]);
    if w <= 0 || h_signed == 0 || (bpp != 24 && bpp != 32) || (compression != 0 && compression != 3)
    {
        return Err("BMP must be uncompressed 24-bit or 32-bit RGB".into());
    }
    let width = w as usize;
    let height = h_signed.unsigned_abs() as usize;
    let top_down = h_signed < 0;
    let row_bytes = ((width * usize::from(bpp) + 31) / 32) * 4;
    if data_off + row_bytes * height > bytes.len() {
        return Err("BMP pixel payload truncated".into());
    }
    let mut bgra = vec![0u8; width * height * 4];
    for row in 0..height {
        let src_row = if top_down { row } else { height - 1 - row };
        let src = &bytes[data_off + src_row * row_bytes..data_off + (src_row + 1) * row_bytes];
        let dst = &mut bgra[row * width * 4..(row + 1) * width * 4];
        if bpp == 24 {
            for x in 0..width {
                dst[x * 4] = src[x * 3];
                dst[x * 4 + 1] = src[x * 3 + 1];
                dst[x * 4 + 2] = src[x * 3 + 2];
                dst[x * 4 + 3] = 255;
            }
        } else {
            dst.copy_from_slice(&src[..width * 4]);
        }
    }
    Ok((width as u32, height as u32, bgra))
}

fn inflate_zlib(zlib: &[u8]) -> R<Vec<u8>> {
    if zlib.len() < 6 || (zlib[0] & 0x0F) != 8 {
        return Err("PNG zlib header invalid".into());
    }
    let mut pos = 2usize;
    if (zlib[1] & 0x20) != 0 {
        pos += 4;
    }
    let stream = zlib.get(pos..).ok_or("PNG zlib truncated")?;
    let mut bit = 0usize;
    let read_bits = |bit: &mut usize, count: usize| -> R<u32> {
        let mut val = 0u32;
        for i in 0..count {
            let b = *stream
                .get((*bit + i) / 8)
                .ok_or("PNG deflate stream truncated")?;
            val |= u32::from((b >> ((*bit + i) % 8)) & 1) << i;
        }
        *bit += count;
        Ok(val)
    };
    struct Huff {
        counts: [u16; 16],
        syms: Vec<u16>,
    }
    let build_huff = |lens: &[u8]| -> R<Huff> {
        let mut counts = [0u16; 16];
        for &l in lens {
            if usize::from(l) >= 16 {
                return Err("PNG Huffman length out of range".into());
            }
            if l > 0 {
                counts[usize::from(l)] += 1;
            }
        }
        let mut offs = [0u16; 16];
        let mut total = 0u16;
        for i in 1..16 {
            offs[i] = total;
            total += counts[i];
        }
        let mut syms = vec![0u16; usize::from(total)];
        for (sym, &l) in lens.iter().enumerate() {
            if l > 0 {
                let idx = usize::from(offs[usize::from(l)]);
                syms[idx] = sym as u16;
                offs[usize::from(l)] += 1;
            }
        }
        Ok(Huff { counts, syms })
    };
    let decode_sym = |bit: &mut usize, h: &Huff| -> R<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for len in 1..16 {
            code |= read_bits(bit, 1)? as i32;
            let count = i32::from(h.counts[len]);
            if code - count < first {
                return Ok(h.syms[index + (code - first) as usize]);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("PNG invalid Huffman symbol".into())
    };
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    let mut out = Vec::new();
    loop {
        let bfinal = read_bits(&mut bit, 1)?;
        let btype = read_bits(&mut bit, 2)?;
        if btype == 0 {
            bit = (bit + 7) & !7;
            let off = bit / 8;
            if off + 4 > stream.len() {
                return Err("PNG stored block truncated".into());
            }
            let len = u16::from_le_bytes([stream[off], stream[off + 1]]) as usize;
            let start = off + 4;
            if start + len > stream.len() {
                return Err("PNG stored block data truncated".into());
            }
            out.extend_from_slice(&stream[start..start + len]);
            bit = (start + len) * 8;
        } else if btype == 1 || btype == 2 {
            let (lit_h, dist_h) = if btype == 1 {
                let mut ll = [0u8; 288];
                for x in &mut ll[0..144] { *x = 8; }
                for x in &mut ll[144..256] { *x = 9; }
                for x in &mut ll[256..280] { *x = 7; }
                for x in &mut ll[280..288] { *x = 8; }
                (build_huff(&ll)?, build_huff(&[5u8; 32])?)
            } else {
                let hlit = read_bits(&mut bit, 5)? as usize + 257;
                let hdist = read_bits(&mut bit, 5)? as usize + 1;
                let hclen = read_bits(&mut bit, 4)? as usize + 4;
                const CL_ORD: [usize; 19] = [
                    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
                ];
                let mut cl_lens = [0u8; 19];
                for k in 0..hclen {
                    cl_lens[CL_ORD[k]] = read_bits(&mut bit, 3)? as u8;
                }
                let cl_h = build_huff(&cl_lens)?;
                let mut lens = Vec::with_capacity(hlit + hdist);
                while lens.len() < hlit + hdist {
                    let sym = decode_sym(&mut bit, &cl_h)?;
                    if sym < 16 {
                        lens.push(sym as u8);
                    } else if sym == 16 {
                        let prev = *lens.last().ok_or("PNG invalid repeat code")?;
                        let rep = read_bits(&mut bit, 2)? as usize + 3;
                        lens.resize(lens.len() + rep, prev);
                    } else if sym == 17 {
                        let rep = read_bits(&mut bit, 3)? as usize + 3;
                        lens.resize(lens.len() + rep, 0);
                    } else {
                        let rep = read_bits(&mut bit, 7)? as usize + 11;
                        lens.resize(lens.len() + rep, 0);
                    }
                }
                (build_huff(&lens[..hlit])?, build_huff(&lens[hlit..hlit + hdist])?)
            };
            loop {
                let sym = decode_sym(&mut bit, &lit_h)?;
                if sym < 256 {
                    out.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else {
                    let li = usize::from(sym - 257);
                    if li >= LEN_BASE.len() {
                        return Err("PNG length code invalid".into());
                    }
                    let length = usize::from(LEN_BASE[li])
                        + read_bits(&mut bit, usize::from(LEN_EXTRA[li]))? as usize;
                    let di = usize::from(decode_sym(&mut bit, &dist_h)?);
                    if di >= DIST_BASE.len() {
                        return Err("PNG distance code invalid".into());
                    }
                    let dist = usize::from(DIST_BASE[di])
                        + read_bits(&mut bit, usize::from(DIST_EXTRA[di]))? as usize;
                    if dist == 0 || dist > out.len() {
                        return Err("PNG back-reference out of bounds".into());
                    }
                    for _ in 0..length {
                        let b = out[out.len() - dist];
                        out.push(b);
                    }
                }
            }
        } else {
            return Err("PNG unsupported deflate block type".into());
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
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

fn decode_png_to_bgra(bytes: &[u8]) -> R<(u32, u32, Vec<u8>)> {
    let mut pos = 8usize;
    let mut w = 0u32;
    let mut h = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut idat = Vec::new();
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let kind = &bytes[pos + 4..pos + 8];
        let body_start = pos + 8;
        let body_end = body_start + len;
        if body_end + 4 > bytes.len() {
            return Err("PNG chunk truncated".into());
        }
        let body = &bytes[body_start..body_end];
        match kind {
            b"IHDR" if body.len() >= 13 => {
                w = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
                h = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                bit_depth = body[8];
                color_type = body[9];
                if body[12] != 0 {
                    return Err("PNG interlaced images are unsupported".into());
                }
            }
            b"PLTE" => {
                for rgb in body.chunks_exact(3) {
                    palette.push([rgb[0], rgb[1], rgb[2]]);
                }
            }
            b"tRNS" => trns.extend_from_slice(body),
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => break,
            _ => {}
        }
        pos = body_end + 4;
    }
    if w == 0 || h == 0 || bit_depth != 8 {
        return Err("PNG must be 8-bit non-empty image".into());
    }
    let bpp = match color_type {
        0 | 3 => 1usize,
        4 => 2usize,
        2 => 3usize,
        6 => 4usize,
        _ => return Err("PNG unsupported color type".into()),
    };
    let raw = inflate_zlib(&idat)?;
    let row_bytes = w as usize * bpp;
    let stride = 1 + row_bytes;
    if raw.len() < stride * h as usize {
        return Err("PNG inflated pixel data truncated".into());
    }
    let mut prev = vec![0u8; row_bytes];
    let mut cur = vec![0u8; row_bytes];
    let mut bgra = Vec::with_capacity(w as usize * h as usize * 4);
    for y in 0..h as usize {
        let filt = raw[y * stride];
        let src = &raw[y * stride + 1..y * stride + stride];
        for i in 0..row_bytes {
            let left = if i >= bpp { cur[i - bpp] } else { 0 };
            let up = prev[i];
            let up_left = if i >= bpp { prev[i - bpp] } else { 0 };
            cur[i] = match filt {
                0 => src[i],
                1 => src[i].wrapping_add(left),
                2 => src[i].wrapping_add(up),
                3 => src[i].wrapping_add(((u16::from(left) + u16::from(up)) / 2) as u8),
                4 => src[i].wrapping_add(paeth_predictor(left, up, up_left)),
                _ => return Err("PNG unknown scanline filter".into()),
            };
        }
        match color_type {
            0 => {
                for &g in &cur {
                    bgra.extend_from_slice(&[g, g, g, 255]);
                }
            }
            2 => {
                for rgb in cur.chunks_exact(3) {
                    bgra.extend_from_slice(&[rgb[2], rgb[1], rgb[0], 255]);
                }
            }
            3 => {
                for &idx in &cur {
                    let rgb = palette.get(usize::from(idx)).copied().unwrap_or([0, 0, 0]);
                    let a = trns.get(usize::from(idx)).copied().unwrap_or(255);
                    bgra.extend_from_slice(&[rgb[2], rgb[1], rgb[0], a]);
                }
            }
            4 => {
                for ga in cur.chunks_exact(2) {
                    bgra.extend_from_slice(&[ga[0], ga[0], ga[0], ga[1]]);
                }
            }
            6 => {
                for rgba in cur.chunks_exact(4) {
                    bgra.extend_from_slice(&[rgba[2], rgba[1], rgba[0], rgba[3]]);
                }
            }
            _ => {}
        }
        prev.copy_from_slice(&cur);
    }
    Ok((w, h, bgra))
}

impl FrameSource for ImageFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        if self.cached.is_none()
            || (self.reload_on_change && self.current_stamp() != self.last_stamp)
        {
            self.load_now()?;
        }
        let Some(mut frame) = self.cached.clone() else {
            return Ok(None);
        };
        frame.pts_ms = self.pts_ms;
        self.pts_ms = self.pts_ms.saturating_add(33);
        Ok(Some(frame))
    }
}

/// 5x7 crisp monochrome bitmap glyph rows (top to bottom, 5 LSB bits, bit 4 = left).
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        ' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '"' => [0x0A, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00],
        '#' => [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00],
        '$' => [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '&' => [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D],
        '\'' => [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '*' => [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        ';' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x04, 0x08],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        '?' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
        '@' => [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        '\\' => [0x10, 0x08, 0x08, 0x04, 0x02, 0x02, 0x01],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '^' => [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '`' => [0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00],
        'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F],
        'b' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E],
        'c' => [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E],
        'd' => [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F],
        'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E],
        'f' => [0x06, 0x08, 0x1E, 0x08, 0x08, 0x08, 0x08],
        'g' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'h' => [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11],
        'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E],
        'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C],
        'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
        'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11],
        'n' => [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11],
        'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
        'p' => [0x00, 0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10],
        'q' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x01],
        'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
        's' => [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E],
        't' => [0x08, 0x08, 0x1E, 0x08, 0x08, 0x09, 0x06],
        'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D],
        'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A],
        'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11],
        'y' => [0x00, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'z' => [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F],
        '{' => [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '}' => [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08],
        '~' => [0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00],
        _ => [0x1F, 0x11, 0x15, 0x11, 0x15, 0x11, 0x1F],
    }
}

fn blend_pixel_bgra(buf: &mut [u8], width: usize, height: usize, x: i32, y: i32, bgra: [u8; 4]) {
    if x < 0 || y < 0 || x as usize >= width || y as usize >= height || bgra[3] == 0 {
        return;
    }
    let idx = (y as usize * width + x as usize) * 4;
    let a = u32::from(bgra[3]);
    if a == 255 {
        buf[idx..idx + 4].copy_from_slice(&bgra);
        return;
    }
    let inv = 255 - a;
    for c in 0..3 {
        buf[idx + c] = ((u32::from(bgra[c]) * a + u32::from(buf[idx + c]) * inv) / 255) as u8;
    }
    let dst_a = u32::from(buf[idx + 3]);
    buf[idx + 3] = (a + (dst_a * inv) / 255).min(255) as u8;
}

fn draw_text_line_bgra(
    buf: &mut [u8],
    width: usize,
    height: usize,
    x0: i32,
    y0: i32,
    text: &str,
    scale: u32,
    fg: [u8; 4],
    outline: Option<[u8; 4]>,
) {
    let sc = scale.max(1) as i32;
    let advance = 6 * sc;
    for (ci, ch) in text.chars().enumerate() {
        let rows = glyph_5x7(ch);
        let gx = x0 + ci as i32 * advance;
        if let Some(oc) = outline {
            for (ry, &bits) in rows.iter().enumerate() {
                for rx in 0..5 {
                    if (bits >> (4 - rx)) & 1 != 0 {
                        let px = gx + rx * sc;
                        let py = y0 + ry as i32 * sc;
                        for dy in -1..=sc {
                            for dx in -1..=sc {
                                blend_pixel_bgra(buf, width, height, px + dx, py + dy, oc);
                            }
                        }
                    }
                }
            }
        }
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits >> (4 - rx)) & 1 != 0 {
                    let px = gx + rx * sc;
                    let py = y0 + ry as i32 * sc;
                    for dy in 0..sc {
                        for dx in 0..sc {
                            blend_pixel_bgra(buf, width, height, px + dx, py + dy, fg);
                        }
                    }
                }
            }
        }
    }
}

/// Pure-Rust text overlay and file-watched lower-third source (`SourceKind::Text`).
pub struct TextFrameSource {
    pub text: String,
    pub file_path: Option<PathBuf>,
    pub scale: u32,
    pub fg_bgra: [u8; 4],
    pub bg_bgra: [u8; 4],
    pub outline_bgra: Option<[u8; 4]>,
    pub padding: u32,
    pub line_spacing: u32,
    pub fixed_size: Option<(u32, u32)>,
    last_stamp: Option<(u64, Option<SystemTime>)>,
    cached: Option<Frame>,
    pts_ms: u64,
}

impl TextFrameSource {
    pub fn new(text: &str) -> Self {
        Self {
            text: text.to_owned(),
            file_path: None,
            scale: 2,
            fg_bgra: [255, 255, 255, 255],
            bg_bgra: [0, 0, 0, 0],
            outline_bgra: Some([0, 0, 0, 220]),
            padding: 8,
            line_spacing: 4,
            fixed_size: None,
            last_stamp: None,
            cached: None,
            pts_ms: 0,
        }
    }

    pub fn from_file(path: &Path) -> R<Self> {
        let content = fs::read_to_string(path)
            .map_err(|e| format!("text source '{}': {e}", path.display()))?;
        let mut src = Self::new(&content);
        src.file_path = Some(path.to_path_buf());
        src.last_stamp = fs::metadata(path)
            .ok()
            .map(|m| (m.len(), m.modified().ok()));
        Ok(src)
    }

    pub fn from_spec_id(id: &str, canvas_w: u32, canvas_h: u32) -> R<Self> {
        let trimmed = id.trim();
        let mut src = if let Some(path_str) = trimmed.strip_prefix("file:") {
            Self::from_file(Path::new(path_str.trim()))?
        } else {
            let unescaped = trimmed.replace("\\n", "\n");
            Self::new(if unescaped.is_empty() { "Text" } else { &unescaped })
        };
        if canvas_w >= 2 && canvas_h >= 2 {
            src.fixed_size = Some((canvas_w, canvas_h));
        }
        Ok(src)
    }

    pub fn set_text(&mut self, text: &str) {
        if self.text != text {
            self.text = text.to_owned();
            self.cached = None;
        }
    }

    fn refresh_from_file(&mut self) -> R<()> {
        let Some(path) = self.file_path.as_ref() else {
            return Ok(());
        };
        let stamp = fs::metadata(path)
            .ok()
            .map(|m| (m.len(), m.modified().ok()));
        if stamp != self.last_stamp {
            let content = fs::read_to_string(path)
                .map_err(|e| format!("text source '{}': {e}", path.display()))?;
            self.text = content;
            self.last_stamp = stamp;
            self.cached = None;
        }
        Ok(())
    }

    fn render_now(&self) -> R<Frame> {
        let sc = self.scale.max(1);
        let lines: Vec<&str> = if self.text.is_empty() {
            vec![" "]
        } else {
            self.text.lines().collect()
        };
        let max_cols = lines
            .iter()
            .map(|l| l.chars().count() as u32)
            .max()
            .unwrap_or(1)
            .max(1);
        let glyph_h = 7 * sc;
        let line_h = glyph_h + self.line_spacing;
        let auto_w = (max_cols * 6 * sc + self.padding * 2).max(2);
        let auto_h = (lines.len() as u32 * line_h + self.padding * 2).max(2);
        let (w, h) = self.fixed_size.unwrap_or((auto_w, auto_h));
        let mut bgra = vec![0u8; w as usize * h as usize * 4];
        for px in bgra.chunks_exact_mut(4) {
            px.copy_from_slice(&self.bg_bgra);
        }
        for (li, line) in lines.iter().enumerate() {
            let y = self.padding as i32 + li as i32 * line_h as i32;
            draw_text_line_bgra(
                &mut bgra,
                w as usize,
                h as usize,
                self.padding as i32,
                y,
                line,
                sc,
                self.fg_bgra,
                self.outline_bgra,
            );
        }
        Frame::from_bgra(w, h, self.pts_ms, bgra)
    }
}

impl FrameSource for TextFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        self.refresh_from_file()?;
        if self.cached.is_none() {
            self.cached = Some(self.render_now()?);
        }
        let Some(mut frame) = self.cached.clone() else {
            return Ok(None);
        };
        frame.pts_ms = self.pts_ms;
        self.pts_ms = self.pts_ms.saturating_add(33);
        Ok(Some(frame))
    }
}

/// Target for a pure-Rust HTML/CSS overlay source (`SourceKind::Browser`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BrowserTarget {
    Url(String),
    File(PathBuf),
    InlineHtml(String),
}

fn parse_css_color_bgra(raw: &str) -> Option<[u8; 4]> {
    let s = raw.trim().to_ascii_lowercase();
    if s == "transparent" || s == "none" {
        return Some([0, 0, 0, 0]);
    }
    if let Some(hex) = s.strip_prefix('#') {
        if hex.len() == 3 {
            let r = u8::from_str_radix(&hex[0..1], 16).ok()? * 17;
            let g = u8::from_str_radix(&hex[1..2], 16).ok()? * 17;
            let b = u8::from_str_radix(&hex[2..3], 16).ok()? * 17;
            return Some([b, g, r, 255]);
        }
        if hex.len() == 6 {
            let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
            let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
            let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
            return Some([b, g, r, 255]);
        }
        if hex.len() == 8 {
            let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
            let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
            let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
            let a = u8::from_str_radix(&hex[6..8], 16).ok()?;
            return Some([b, g, r, a]);
        }
    }
    if let Some(inner) = s
        .strip_prefix("rgba(")
        .or_else(|| s.strip_prefix("rgb("))
        .and_then(|v| v.strip_suffix(')'))
    {
        let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
        if parts.len() >= 3 {
            let r = parts[0].parse::<u8>().ok()?;
            let g = parts[1].parse::<u8>().ok()?;
            let b = parts[2].parse::<u8>().ok()?;
            let a = if parts.len() >= 4 {
                if let Ok(af) = parts[3].parse::<f32>() {
                    if af <= 1.0 {
                        (af.clamp(0.0, 1.0) * 255.0).round() as u8
                    } else {
                        af.clamp(0.0, 255.0).round() as u8
                    }
                } else {
                    255
                }
            } else {
                255
            };
            return Some([b, g, r, a]);
        }
    }
    Some(match s.as_str() {
        "white" => [255, 255, 255, 255],
        "black" => [0, 0, 0, 255],
        "red" => [32, 32, 235, 255],
        "green" => [48, 200, 48, 255],
        "blue" => [235, 96, 32, 255],
        "yellow" | "gold" => [32, 215, 250, 255],
        "cyan" => [240, 220, 32, 255],
        "gray" | "grey" => [128, 128, 128, 255],
        _ => return None,
    })
}

fn decode_html_entities(raw: &str) -> String {
    raw.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&nbsp;", " ")
}

fn extract_css_property(css: &str, prop: &str) -> Option<String> {
    let lower = css.to_ascii_lowercase();
    let needle = format!("{prop}:");
    let mut best: Option<String> = None;
    let mut pos = 0usize;
    while let Some(rel) = lower[pos..].find(&needle) {
        let start = pos + rel + needle.len();
        let tail = &css[start..];
        let end = tail.find([';', '}']).unwrap_or(tail.len());
        let val = tail[..end].trim();
        if !val.is_empty() {
            best = Some(val.to_owned());
        }
        pos = start + end;
    }
    best
}

fn strip_html_tag_blocks(html: &str, tag: &str) -> String {
    let mut out = html.to_owned();
    let open_pat = format!("<{tag}");
    let close_pat = format!("</{tag}>");
    loop {
        let lower = out.to_ascii_lowercase();
        let Some(s) = lower.find(&open_pat) else {
            break;
        };
        let end = lower[s..]
            .find(&close_pat)
            .map(|e| s + e + close_pat.len())
            .unwrap_or(out.len());
        out.replace_range(s..end, " ");
    }
    out
}

fn collect_style_blocks(html: &str) -> String {
    let mut css = String::new();
    let lower = html.to_ascii_lowercase();
    let mut pos = 0usize;
    while let Some(rel) = lower[pos..].find("<style") {
        let start = pos + rel;
        let Some(gt) = lower[start..].find('>') else {
            break;
        };
        let body_start = start + gt + 1;
        let body_end = lower[body_start..]
            .find("</style>")
            .map(|e| body_start + e)
            .unwrap_or(html.len());
        css.push_str(&html[body_start..body_end]);
        css.push('\n');
        pos = body_end;
    }
    // Also fold inline style="..." declarations.
    let mut spos = 0usize;
    while let Some(rel) = lower[spos..].find("style=\"") {
        let val_start = spos + rel + 7;
        if let Some(q) = html[val_start..].find('"') {
            css.push_str(&html[val_start..val_start + q]);
            css.push(';');
            spos = val_start + q + 1;
        } else {
            break;
        }
    }
    css
}

/// Extract styled text lines from HTML markup without external engines.
fn parse_html_overlay_lines(html: &str) -> Vec<(String, u32)> {
    let cleaned = strip_html_tag_blocks(&strip_html_tag_blocks(html, "script"), "style");
    let cleaned = strip_html_tag_blocks(&cleaned, "head");
    let mut lines: Vec<(String, u32)> = Vec::new();
    let mut cur = String::new();
    let mut cur_scale = 2u32;
    let bytes = cleaned.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            if let Some(gt) = cleaned[i..].find('>') {
                let tag_raw = cleaned[i + 1..i + gt].trim();
                let tag_lower = tag_raw.to_ascii_lowercase();
                let tag_name = tag_lower
                    .trim_start_matches('/')
                    .split_whitespace()
                    .next()
                    .unwrap_or("");
                let is_close = tag_lower.starts_with('/');
                let is_block = matches!(
                    tag_name,
                    "h1" | "h2"
                        | "h3"
                        | "h4"
                        | "h5"
                        | "h6"
                        | "p"
                        | "div"
                        | "br"
                        | "li"
                        | "header"
                        | "footer"
                        | "section"
                        | "tr"
                );
                if is_block && !cur.trim().is_empty() {
                    lines.push((decode_html_entities(cur.trim()), cur_scale));
                    cur.clear();
                }
                if !is_close {
                    match tag_name {
                        "h1" => cur_scale = 4,
                        "h2" | "h3" => cur_scale = 3,
                        "p" | "div" | "li" | "span" => cur_scale = 2,
                        _ => {}
                    }
                } else if matches!(tag_name, "h1" | "h2" | "h3") {
                    cur_scale = 2;
                }
                i += gt + 1;
                continue;
            }
        }
        let ch = cleaned[i..].chars().next().unwrap_or(' ');
        if ch == '\r' || ch == '\n' || ch == '\t' {
            if !cur.ends_with(' ') {
                cur.push(' ');
            }
        } else {
            cur.push(ch);
        }
        i += ch.len_utf8();
    }
    if !cur.trim().is_empty() {
        lines.push((decode_html_entities(cur.trim()), cur_scale));
    }
    lines
}

fn fetch_browser_url(url: &str, timeout: Duration) -> R<String> {
    let trimmed = url.trim();
    if let Some(rest) = trimmed.strip_prefix("https://") {
        let (authority, path_and_query) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, "/"),
        };
        let (host, port) = match authority.rsplit_once(':') {
            Some((h, p)) => (h, p.parse::<u16>().unwrap_or(443)),
            None => (authority, 443),
        };
        let req = disc_os_ffi::tls_http::Request {
            verb: "GET",
            host,
            port,
            path: path_and_query,
            headers: &[],
            body: &[],
            connect_timeout: timeout,
            timeout,
            max_reply: 4 * 1024 * 1024,
        };
        let resp = disc_os_ffi::tls_http::send(&req)?;
        if resp.code < 200 || resp.code >= 300 {
            return Err(format!("browser source HTTP {} for '{trimmed}'", resp.code));
        }
        return Ok(String::from_utf8_lossy(&resp.body).into_owned());
    }
    let rest = trimmed
        .strip_prefix("http://")
        .ok_or_else(|| format!("browser source unsupported URL '{trimmed}'"))?;
    let (authority, path_and_query) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, p)) => (h, p.parse::<u16>().unwrap_or(80)),
        None => (authority, 80),
    };
    let addr = (host, port)
        .to_socket_addrs()
        .map_err(|e| format!("browser source resolve '{host}:{port}': {e}"))?
        .next()
        .ok_or_else(|| format!("browser source no address for '{host}'"))?;
    let mut stream = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|e| format!("browser source connect '{trimmed}': {e}"))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let req = format!(
        "GET {path_and_query} HTTP/1.1\r\nHost: {authority}\r\nConnection: close\r\nAccept: text/html, */*\r\n\r\n"
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("browser source request '{trimmed}': {e}"))?;
    let mut raw = Vec::new();
    let mut buf = [0u8; 4096];
    let mut total = 0usize;
    while total < 1024 * 1024 {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                raw.extend_from_slice(&buf[..n]);
                total += n;
            }
            Err(_) => break,
        }
    }
    let body = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|p| &raw[p + 4..])
        .unwrap_or(&raw[..]);
    Ok(String::from_utf8_lossy(body).into_owned())
}

/// Pure-Rust HTML/CSS overlay & live web widget source (`SourceKind::Browser`).
/// Renders HTML/CSS documents from HTTP/HTTPS URLs, local `.html` files, or
/// inline HTML strings directly into Studio BGRA frames with alpha compositing
/// and zero external browser or WebView dependencies.
pub struct BrowserFrameSource {
    pub target: BrowserTarget,
    pub width: u32,
    pub height: u32,
    pub custom_css: Option<String>,
    pub refresh_interval: Duration,
    last_fetch: Option<Instant>,
    last_file_stamp: Option<(u64, Option<SystemTime>)>,
    cached: Option<Frame>,
    pts_ms: u64,
}

impl BrowserFrameSource {
    pub fn new(target: BrowserTarget, width: u32, height: u32) -> Self {
        Self {
            target,
            width: width.max(2),
            height: height.max(2),
            custom_css: None,
            refresh_interval: Duration::from_secs(2),
            last_fetch: None,
            last_file_stamp: None,
            cached: None,
            pts_ms: 0,
        }
    }

    pub fn from_spec_id(id: &str, width: u32, height: u32) -> R<Self> {
        let trimmed = id.trim();
        let target = if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
            BrowserTarget::Url(trimmed.to_owned())
        } else if let Some(path) = trimmed.strip_prefix("file://") {
            BrowserTarget::File(PathBuf::from(path.trim_start_matches('/')))
        } else if let Some(html) = trimmed.strip_prefix("data:text/html,") {
            BrowserTarget::InlineHtml(html.to_owned())
        } else if trimmed.contains('<') && trimmed.contains('>') {
            BrowserTarget::InlineHtml(trimmed.to_owned())
        } else if Path::new(trimmed).is_file() {
            BrowserTarget::File(PathBuf::from(trimmed))
        } else if trimmed.is_empty() {
            BrowserTarget::InlineHtml("<div>Overlay</div>".to_owned())
        } else {
            BrowserTarget::InlineHtml(format!("<div>{trimmed}</div>"))
        };
        Ok(Self::new(target, width, height))
    }

    pub fn with_custom_css(mut self, css: &str) -> Self {
        self.custom_css = Some(css.to_owned());
        self.cached = None;
        self
    }

    fn load_html(&mut self) -> R<Option<String>> {
        match &self.target {
            BrowserTarget::InlineHtml(html) => {
                if self.cached.is_some() {
                    Ok(None)
                } else {
                    Ok(Some(html.clone()))
                }
            }
            BrowserTarget::File(path) => {
                let stamp = fs::metadata(path)
                    .ok()
                    .map(|m| (m.len(), m.modified().ok()));
                if self.cached.is_some() && stamp == self.last_file_stamp {
                    return Ok(None);
                }
                let html = fs::read_to_string(path)
                    .map_err(|e| format!("browser source file '{}': {e}", path.display()))?;
                self.last_file_stamp = stamp;
                Ok(Some(html))
            }
            BrowserTarget::Url(url) => {
                if self.cached.is_some()
                    && self
                        .last_fetch
                        .is_some_and(|t| t.elapsed() < self.refresh_interval)
                {
                    return Ok(None);
                }
                let html = fetch_browser_url(url, Duration::from_secs(3))?;
                self.last_fetch = Some(Instant::now());
                Ok(Some(html))
            }
        }
    }

    fn render_html(&self, html: &str) -> R<Frame> {
        let mut css = collect_style_blocks(html);
        if let Some(custom) = &self.custom_css {
            css.push('\n');
            css.push_str(custom);
        }
        let bg = extract_css_property(&css, "background-color")
            .or_else(|| extract_css_property(&css, "background"))
            .and_then(|v| parse_css_color_bgra(&v))
            .unwrap_or([0, 0, 0, 0]);
        let fg = extract_css_property(&css, "color")
            .and_then(|v| parse_css_color_bgra(&v))
            .unwrap_or([255, 255, 255, 255]);
        let border = extract_css_property(&css, "border-color")
            .and_then(|v| parse_css_color_bgra(&v));
        let pad = extract_css_property(&css, "padding")
            .and_then(|v| v.trim_end_matches("px").trim().parse::<i32>().ok())
            .unwrap_or(12)
            .clamp(2, 64);

        let w = self.width as usize;
        let h = self.height as usize;
        let mut bgra = vec![0u8; w * h * 4];
        for px in bgra.chunks_exact_mut(4) {
            px.copy_from_slice(&bg);
        }
        if let Some(bc) = border {
            for x in 0..w {
                blend_pixel_bgra(&mut bgra, w, h, x as i32, 0, bc);
                blend_pixel_bgra(&mut bgra, w, h, x as i32, h as i32 - 1, bc);
            }
            for y in 0..h {
                blend_pixel_bgra(&mut bgra, w, h, 0, y as i32, bc);
                blend_pixel_bgra(&mut bgra, w, h, w as i32 - 1, y as i32, bc);
            }
        }
        let lines = parse_html_overlay_lines(html);
        let mut y = pad;
        for (line, scale) in lines {
            draw_text_line_bgra(
                &mut bgra,
                w,
                h,
                pad,
                y,
                &line,
                scale,
                fg,
                Some([0, 0, 0, 180]),
            );
            y += (7 * scale + 6) as i32;
            if y >= h as i32 {
                break;
            }
        }
        Frame::from_bgra(self.width, self.height, self.pts_ms, bgra)
    }
}

impl FrameSource for BrowserFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        if let Some(html) = self.load_html()? {
            self.cached = Some(self.render_html(&html)?);
        }
        let Some(mut frame) = self.cached.clone() else {
            return Ok(None);
        };
        frame.pts_ms = self.pts_ms;
        self.pts_ms = self.pts_ms.saturating_add(33);
        Ok(Some(frame))
    }
}

/// Target matching rule for hook-free `SourceKind::GameCapture`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GameCaptureMode {
    /// Capture whichever application currently covers a monitor fullscreen (or active display).
    AnyFullscreen,
    /// Capture one specific window by id or title substring.
    SpecificWindow(String),
    /// Capture the window belonging to a matching executable / title identifier.
    ExecutableName(String),
}

impl GameCaptureMode {
    pub fn parse_spec_id(id: &str) -> Self {
        let trimmed = id.trim();
        let lower = trimmed.to_ascii_lowercase();
        if trimmed.is_empty()
            || matches!(
                lower.as_str(),
                "game_capture" | "game" | "any_fullscreen" | "fullscreen"
            )
        {
            GameCaptureMode::AnyFullscreen
        } else if let Some(exe) = trimmed
            .strip_prefix("exe:")
            .or_else(|| trimmed.strip_prefix("process:"))
        {
            GameCaptureMode::ExecutableName(exe.trim().to_owned())
        } else if let Some(win) = trimmed.strip_prefix("window:") {
            GameCaptureMode::SpecificWindow(win.trim().to_owned())
        } else {
            GameCaptureMode::SpecificWindow(trimmed.to_owned())
        }
    }
}

/// Resolve a game capture region against enumerated windows and monitors
/// without any process injection or hook DLLs.
pub fn resolve_game_capture_rect_from_state(
    mode: &GameCaptureMode,
    windows: &[WindowInfo],
    monitors: &[MonitorInfo],
    active_window: Option<(&str, &str)>,
) -> R<CaptureRect> {
    let find_by_needle = |needle: &str| -> Option<CaptureRect> {
        let trimmed = needle.trim();
        let trimmed_stem = trimmed
            .strip_suffix(".exe")
            .or_else(|| trimmed.strip_suffix(".EXE"))
            .unwrap_or(trimmed);
        let parsed_id = trimmed
            .strip_prefix("0x")
            .or_else(|| trimmed.strip_prefix("0X"))
            .and_then(|h| u64::from_str_radix(h, 16).ok())
            .or_else(|| trimmed.parse::<u64>().ok());
        let lower = trimmed.to_ascii_lowercase();
        let stem_lower = trimmed_stem.to_ascii_lowercase();
        windows
            .iter()
            .find(|w| parsed_id.is_some_and(|id| w.id == id))
            .or_else(|| windows.iter().find(|w| w.title.eq_ignore_ascii_case(trimmed)))
            .or_else(|| {
                windows.iter().find(|w| {
                    let tl = w.title.to_ascii_lowercase();
                    (!lower.is_empty() && tl.contains(&lower))
                        || (!stem_lower.is_empty() && tl.contains(&stem_lower))
                })
            })
            .map(|w| w.bounds.even())
            .filter(|r| r.width >= 2 && r.height >= 2)
    };

    match mode {
        GameCaptureMode::SpecificWindow(target) => find_by_needle(target).ok_or_else(|| {
            format!("game capture target window '{target}' is unavailable")
        }),
        GameCaptureMode::ExecutableName(exe) => find_by_needle(exe).ok_or_else(|| {
            format!("game capture executable '{exe}' has no visible window")
        }),
        GameCaptureMode::AnyFullscreen => {
            // Prefer any enumerated window covering >= 95% of a monitor (borderless or exclusive fullscreen).
            for w in windows {
                let wr = w.bounds.even();
                if wr.width < 2 || wr.height < 2 {
                    continue;
                }
                let w_area = u64::from(wr.width) * u64::from(wr.height);
                for m in monitors {
                    let m_area = u64::from(m.bounds.width.max(1)) * u64::from(m.bounds.height.max(1));
                    let same_origin = (wr.x - m.bounds.x).abs() <= 16 && (wr.y - m.bounds.y).abs() <= 16;
                    if same_origin && w_area * 100 >= m_area * 95 {
                        return Ok(wr);
                    }
                }
            }
            // Fall back to the active foreground window if available.
            if let Some((_aproc, atitle)) = active_window {
                if !atitle.is_empty() {
                    if let Some(w) = windows
                        .iter()
                        .find(|w| w.title.eq_ignore_ascii_case(atitle))
                    {
                        let r = w.bounds.even();
                        if r.width >= 2 && r.height >= 2 {
                            return Ok(r);
                        }
                    }
                }
            }
            // Fall back to the primary monitor capture rect.
            let mon = monitors
                .iter()
                .find(|m| m.primary)
                .or_else(|| monitors.first())
                .ok_or("game capture found no fullscreen window or display")?;
            let r = mon.bounds.even();
            if r.width < 2 || r.height < 2 {
                return Err("game capture display region is too small".into());
            }
            Ok(r)
        }
    }
}

/// Hook-free game capture source (`SourceKind::GameCapture`) built on native
/// display/window capture without DLL injection, plus an optional mock seam.
pub struct GameCaptureSource {
    pub mode: GameCaptureMode,
    clock: Arc<AtomicU64>,
    current_rect: Option<CaptureRect>,
    inner: Option<Box<dyn FrameSource>>,
}

impl GameCaptureSource {
    pub fn from_spec_id(id: &str, clock: Arc<AtomicU64>) -> Self {
        Self {
            mode: GameCaptureMode::parse_spec_id(id),
            clock,
            current_rect: None,
            inner: None,
        }
    }

    pub fn with_mock_backend(mode: GameCaptureMode, backend: Box<dyn FrameSource>) -> Self {
        Self {
            mode,
            clock: Arc::new(AtomicU64::new(0)),
            current_rect: None,
            inner: Some(backend),
        }
    }

    fn ensure_live_backend(&mut self) -> R<()> {
        let windows = devices::enumerate_windows();
        let monitors = devices::enumerate_monitors();
        let active = devices::active_window_info();
        let active_ref = active
            .as_ref()
            .map(|(proc_name, title)| (proc_name.as_str(), title.as_str()));
        let rect = resolve_game_capture_rect_from_state(&self.mode, &windows, &monitors, active_ref)?;
        if self.current_rect != Some(rect) || self.inner.is_none() {
            self.current_rect = Some(rect);
            self.inner = Some(Box::new(DisplaySource::new(rect, self.clock.clone())));
        }
        Ok(())
    }
}

impl FrameSource for GameCaptureSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        if self.inner.is_none() || self.current_rect.is_some() {
            self.ensure_live_backend()?;
        }
        let Some(inner) = self.inner.as_mut() else {
            return Ok(None);
        };
        inner.read_frame()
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

    /// Register a static or file-watched image source (`SourceKind::Image`).
    pub fn register_image(&mut self, id: &str, path: &Path) -> R<()> {
        let source = ImageFrameSource::open(path)?;
        self.register(id, Box::new(source));
        Ok(())
    }

    /// Register a pure-Rust text overlay source (`SourceKind::Text`).
    pub fn register_text(&mut self, id: &str, source: TextFrameSource) {
        self.register(id, Box::new(source));
    }

    /// Register a pure-Rust HTML/CSS overlay or web widget source (`SourceKind::Browser`).
    pub fn register_browser(&mut self, id: &str, source: BrowserFrameSource) {
        self.register(id, Box::new(source));
    }

    /// Register a hook-free game capture source (`SourceKind::GameCapture`).
    pub fn register_game_capture(&mut self, id: &str, source: GameCaptureSource) {
        self.register(id, Box::new(source));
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
            SourceKind::Camera,
            SourceKind::Microphone,
            SourceKind::MediaFile,
            SourceKind::Sdi,
            SourceKind::Color,
            SourceKind::Srt,
            SourceKind::NetworkStream,
            SourceKind::WhepStream,
            SourceKind::Browser,
            SourceKind::Image,
            SourceKind::Text,
            SourceKind::GameCapture,
        ] {
            assert_eq!(SourceKind::parse(kind.name()), Some(kind));
        }
        assert_eq!(SourceKind::parse("game"), Some(SourceKind::GameCapture));
        assert_eq!(SourceKind::parse("nonsense"), None);
    }

    #[test]
    fn image_text_browser_and_game_capture_sources_produce_real_studio_frames() {
        // 1. ImageFrameSource: write a real PPM image on disk, load, verify pixels, update on disk, reload.
        let dir = std::env::temp_dir().join(format!(
            "disc-studio-sources-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let ppm_path = dir.join("logo.ppm");
        // 2x2 solid red RGB image (P6)
        let mut ppm = b"P6\n2 2\n255\n".to_vec();
        for _ in 0..4 {
            ppm.extend_from_slice(&[240, 20, 10]);
        }
        fs::write(&ppm_path, &ppm).unwrap();
        let mut img_src = ImageFrameSource::open(&ppm_path).expect("open image source");
        let img_frame = img_src.read_frame().unwrap().unwrap();
        assert_eq!((img_frame.width, img_frame.height), (2, 2));
        // BGRA pixel must match red [10, 20, 240, 255]
        assert_eq!(img_frame.pixel(0, 0), [10, 20, 240, 255]);

        // 2. TextFrameSource: render text with transparent backdrop & file-watch update.
        let txt_path = dir.join("ticker.txt");
        fs::write(&txt_path, "LIVE NOW").unwrap();
        let mut txt_src = TextFrameSource::from_file(&txt_path).expect("open text file source");
        let txt_frame = txt_src.read_frame().unwrap().unwrap();
        assert!(txt_frame.width > 40 && txt_frame.height > 16);
        // Must have both transparent background pixels and lit white glyph pixels.
        assert_eq!(txt_frame.pixel(0, 0)[3], 0);
        assert!(txt_frame
            .bgra
            .chunks_exact(4)
            .any(|p| p[0] == 255 && p[1] == 255 && p[2] == 255 && p[3] == 255));

        // 3. BrowserFrameSource: inline HTML+CSS & live local HTTP overlay.
        let mut browser_inline = BrowserFrameSource::from_spec_id(
            r#"<div style="background-color:#102030;color:#ffffff"><h1>SCORE 42</h1><p>ROUND 2</p></div>"#,
            320,
            120,
        )
        .unwrap();
        let bframe = browser_inline.read_frame().unwrap().unwrap();
        assert_eq!((bframe.width, bframe.height), (320, 120));
        // Corner pixel carries CSS #102030 in BGRA = [0x30, 0x20, 0x10, 255].
        assert_eq!(bframe.pixel(319, 119), [0x30, 0x20, 0x10, 255]);
        assert!(bframe
            .bgra
            .chunks_exact(4)
            .any(|p| p == [255, 255, 255, 255]));

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = thread::spawn(move || {
            if let Ok((mut s, _)) = listener.accept() {
                let mut req = [0u8; 512];
                let _ = s.read(&mut req);
                let body = "<body style=\"background:#00ff00;color:#000000\"><h1>ALERT</h1></body>";
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = s.write_all(resp.as_bytes());
            }
        });
        let mut browser_http = BrowserFrameSource::from_spec_id(
            &format!("http://127.0.0.1:{port}/overlay"),
            200,
            80,
        )
        .unwrap();
        let http_frame = browser_http.read_frame().unwrap().unwrap();
        assert_eq!(http_frame.pixel(199, 79), [0, 255, 0, 255]);
        srv.join().unwrap();

        // 4. GameCaptureSource: fullscreen, window, and executable matching + mock backend.
        let monitors = vec![MonitorInfo {
            id: "mon:0".into(),
            index: 0,
            name: "Primary".into(),
            bounds: CaptureRect::new(0, 0, 1920, 1080),
            primary: true,
            scale_percent: 100,
            dpi_x1000: 96_000,
        }];
        let windows = vec![
            WindowInfo {
                id: 1001,
                title: "Desktop Notes".into(),
                pid: 101,
                bounds: CaptureRect::new(40, 40, 640, 480),
                visible: true,
                monitor_index: Some(0),
            },
            WindowInfo {
                id: 2002,
                title: "StarFlightArena.exe - Match".into(),
                pid: 202,
                bounds: CaptureRect::new(0, 0, 1920, 1080),
                visible: true,
                monitor_index: Some(0),
            },
        ];
        assert_eq!(
            resolve_game_capture_rect_from_state(
                &GameCaptureMode::AnyFullscreen,
                &windows,
                &monitors,
                None,
            )
            .unwrap(),
            CaptureRect::new(0, 0, 1920, 1080)
        );
        assert_eq!(
            resolve_game_capture_rect_from_state(
                &GameCaptureMode::parse_spec_id("exe:StarFlightArena.exe"),
                &windows,
                &monitors,
                None,
            )
            .unwrap(),
            CaptureRect::new(0, 0, 1920, 1080)
        );
        assert_eq!(
            resolve_game_capture_rect_from_state(
                &GameCaptureMode::parse_spec_id("window:Desktop Notes"),
                &windows,
                &monitors,
                None,
            )
            .unwrap(),
            CaptureRect::new(40, 40, 640, 480)
        );
        let mut game_src = GameCaptureSource::with_mock_backend(
            GameCaptureMode::AnyFullscreen,
            Box::new(MockFrameSource::new(
                "game",
                vec![Frame::solid([20, 140, 220, 255], 16, 16, 0)],
            )),
        );
        let gframe = game_src.read_frame().unwrap().unwrap();
        assert_eq!(gframe.pixel(4, 4), [20, 140, 220, 255]);

        let _ = fs::remove_dir_all(&dir);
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
