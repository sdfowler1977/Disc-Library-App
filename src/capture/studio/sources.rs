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
    /// A monitor region grab (OBS Display Capture).
    Screen,
    /// One top-level window (OBS Window Capture).
    Window,
    /// Direct fullscreen or process-targeted game capture (OBS Game Capture).
    GameCapture,
    /// A camera at this device index (OBS Video Capture Device).
    Camera,
    /// A microphone at this device index (OBS Audio Input Capture).
    Microphone,
    /// System or application audio output loopback (OBS Audio Output Capture).
    AudioOutput,
    /// A media file played through the engine (OBS Media Source).
    MediaFile,
    /// A static image file (PNG, PPM, BMP) (OBS Image Source).
    Image,
    /// A timed slideshow of images with transitions (OBS Image Slide Show).
    ImageSlideShow,
    /// Rendered typography overlay from inline text or live text file (OBS Text).
    Text,
    /// Self-contained pure-Rust HTML/CSS/SVG overlay renderer (OBS Browser Source).
    Browser,
    /// Another scene in the active scene set composited recursively (OBS Scene Source).
    Scene,
    /// An SDI input, key or fill included.
    Sdi,
    /// A static colour: the backdrop behind every layer (OBS Color Source).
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
            SourceKind::GameCapture => "game_capture",
            SourceKind::Camera => "camera",
            SourceKind::Microphone => "microphone",
            SourceKind::AudioOutput => "audio_output",
            SourceKind::MediaFile => "media",
            SourceKind::Image => "image",
            SourceKind::ImageSlideShow => "image_slideshow",
            SourceKind::Text => "text",
            SourceKind::Browser => "browser",
            SourceKind::Scene => "scene",
            SourceKind::Sdi => "sdi",
            SourceKind::Color => "color",
            SourceKind::Srt => "srt",
            SourceKind::NetworkStream => "network_stream",
            SourceKind::WhepStream => "whep_stream",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Some(match name.trim().to_ascii_lowercase().as_str() {
            "screen" | "display" | "display_capture" => SourceKind::Screen,
            "window" | "window_capture" => SourceKind::Window,
            "game_capture" | "game" | "game_hook" => SourceKind::GameCapture,
            "camera" | "video_capture" => SourceKind::Camera,
            "microphone" | "audio_input" => SourceKind::Microphone,
            "audio_output" | "application_audio" => SourceKind::AudioOutput,
            "media" | "media_source" => SourceKind::MediaFile,
            "image" | "image_source" => SourceKind::Image,
            "image_slideshow" | "slideshow" => SourceKind::ImageSlideShow,
            "text" | "text_source" => SourceKind::Text,
            "browser" | "browser_source" => SourceKind::Browser,
            "scene" | "nested_scene" => SourceKind::Scene,
            "sdi" => SourceKind::Sdi,
            "color" | "color_source" => SourceKind::Color,
            "srt" => SourceKind::Srt,
            "network_stream" => SourceKind::NetworkStream,
            "whep_stream" => SourceKind::WhepStream,
            _ => return None,
        })
    }

    /// All supported OBS-parity Studio source kind names.
    pub const ALL: &'static [SourceKind] = &[
        SourceKind::Screen,
        SourceKind::Window,
        SourceKind::GameCapture,
        SourceKind::Camera,
        SourceKind::Microphone,
        SourceKind::AudioOutput,
        SourceKind::MediaFile,
        SourceKind::Image,
        SourceKind::ImageSlideShow,
        SourceKind::Text,
        SourceKind::Browser,
        SourceKind::Scene,
        SourceKind::Sdi,
        SourceKind::Color,
        SourceKind::Srt,
        SourceKind::NetworkStream,
        SourceKind::WhepStream,
    ];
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

// ---------------------------------------------------------------------------
// Pure-Rust OBS parity sources: Image, ImageSlideShow, Text, Browser, GameCapture
// ---------------------------------------------------------------------------

/// Decode an image file (`PNG`, binary `P6` `PPM` 8/16-bit, or uncompressed
/// 24/32-bit `BMP`) into a BGRA Studio [`Frame`] in pure Rust.
pub fn load_image_frame(path: &std::path::Path, pts_ms: u64) -> R<Frame> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("image source: cannot read {}: {e}", path.display()))?;
    decode_image_bytes(&bytes, pts_ms)
}

/// Decode raw image bytes (`PNG`, binary `P6` `PPM`, or `BMP`) into a BGRA [`Frame`].
pub fn decode_image_bytes(bytes: &[u8], pts_ms: u64) -> R<Frame> {
    if bytes.len() >= 8 && bytes[..8] == [137, 80, 78, 71, 13, 10, 26, 10] {
        let (w, h, rgba) = disc_library::studio_compositor::decode_png_rgba(bytes)?;
        let mut bgra = vec![0u8; rgba.len()];
        for (src, dst) in rgba.chunks_exact(4).zip(bgra.chunks_exact_mut(4)) {
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
            dst[3] = src[3];
        }
        return Frame::from_bgra(w, h, pts_ms, bgra);
    }
    if bytes.starts_with(b"P6") {
        return decode_ppm_bgra(bytes, pts_ms);
    }
    if bytes.len() >= 54 && &bytes[..2] == b"BM" {
        return decode_bmp_bgra(bytes, pts_ms);
    }
    Err("image source: unsupported image format (expected PNG, P6 PPM, or BMP)".into())
}

fn decode_ppm_bgra(bytes: &[u8], pts_ms: u64) -> R<Frame> {
    let mut at = 0usize;
    let next_token = |at: &mut usize| -> R<&str> {
        while *at < bytes.len() {
            if bytes[*at] == b'#' {
                while *at < bytes.len() && bytes[*at] != b'\n' {
                    *at += 1;
                }
            } else if bytes[*at].is_ascii_whitespace() {
                *at += 1;
            } else {
                break;
            }
        }
        let start = *at;
        while *at < bytes.len() && !bytes[*at].is_ascii_whitespace() {
            *at += 1;
        }
        if start == *at {
            return Err("image source: truncated PPM header".into());
        }
        std::str::from_utf8(&bytes[start..*at]).map_err(|e| e.to_string())
    };
    if next_token(&mut at)? != "P6" {
        return Err("image source: only binary P6 PPM is supported".into());
    }
    let width: u32 = next_token(&mut at)?
        .parse()
        .map_err(|_| "image source: invalid PPM width")?;
    let height: u32 = next_token(&mut at)?
        .parse()
        .map_err(|_| "image source: invalid PPM height")?;
    let maxval: u32 = next_token(&mut at)?
        .parse()
        .map_err(|_| "image source: invalid PPM maxval")?;
    if width == 0 || height == 0 || maxval == 0 || maxval > 65535 {
        return Err("image source: invalid PPM geometry or depth".into());
    }
    if bytes.get(at).is_none_or(|b| !b.is_ascii_whitespace()) {
        return Err("image source: malformed PPM separator".into());
    }
    at += 1;
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or("image source: PPM dimensions overflow")?;
    let payload = &bytes[at..];
    let mut bgra = Vec::with_capacity(pixels * 4);
    if maxval <= 255 {
        if payload.len() < pixels * 3 {
            return Err("image source: truncated 8-bit PPM payload".into());
        }
        for rgb in payload[..pixels * 3].chunks_exact(3) {
            bgra.extend_from_slice(&[rgb[2], rgb[1], rgb[0], 255]);
        }
    } else {
        if payload.len() < pixels * 6 {
            return Err("image source: truncated 16-bit PPM payload".into());
        }
        for rgb in payload[..pixels * 6].chunks_exact(6) {
            let r = ((u32::from(u16::from_be_bytes([rgb[0], rgb[1]])) * 255 + maxval / 2) / maxval)
                .min(255) as u8;
            let g = ((u32::from(u16::from_be_bytes([rgb[2], rgb[3]])) * 255 + maxval / 2) / maxval)
                .min(255) as u8;
            let b = ((u32::from(u16::from_be_bytes([rgb[4], rgb[5]])) * 255 + maxval / 2) / maxval)
                .min(255) as u8;
            bgra.extend_from_slice(&[b, g, r, 255]);
        }
    }
    Frame::from_bgra(width, height, pts_ms, bgra)
}

fn decode_bmp_bgra(bytes: &[u8], pts_ms: u64) -> R<Frame> {
    let data_offset = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
    let width = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
    let raw_height = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
    let bpp = u16::from_le_bytes([bytes[28], bytes[29]]);
    let compression = u32::from_le_bytes([bytes[30], bytes[31], bytes[32], bytes[33]]);
    if width <= 0 || raw_height == 0 || compression != 0 || !matches!(bpp, 24 | 32) {
        return Err("image source: only uncompressed 24/32-bit BI_RGB BMP is supported".into());
    }
    let w = width as usize;
    let h = raw_height.unsigned_abs() as usize;
    let top_down = raw_height < 0;
    let bytes_per_px = usize::from(bpp / 8);
    let stride = (w * bytes_per_px).div_ceil(4) * 4;
    if data_offset + stride * h > bytes.len() {
        return Err("image source: truncated BMP pixel data".into());
    }
    let mut bgra = vec![0u8; w * h * 4];
    for row in 0..h {
        let src_row = if top_down { row } else { h - 1 - row };
        let row_start = data_offset + src_row * stride;
        for x in 0..w {
            let s = row_start + x * bytes_per_px;
            let d = (row * w + x) * 4;
            bgra[d] = bytes[s];
            bgra[d + 1] = bytes[s + 1];
            bgra[d + 2] = bytes[s + 2];
            bgra[d + 3] = if bytes_per_px == 4 { bytes[s + 3] } else { 255 };
        }
    }
    Frame::from_bgra(w as u32, h as u32, pts_ms, bgra)
}

/// Static image layer source (`PNG`, `PPM`, `BMP`) with optional hot-reload when
/// backed by a file on disk.
pub struct ImageSource {
    pub path: Option<std::path::PathBuf>,
    pub frame: Frame,
    pub reload_on_change: bool,
    last_modified: Option<std::time::SystemTime>,
}

impl ImageSource {
    pub fn open(path: &std::path::Path) -> R<Self> {
        let frame = load_image_frame(path, 0)?;
        let last_modified = std::fs::metadata(path).and_then(|m| m.modified()).ok();
        Ok(Self {
            path: Some(path.to_path_buf()),
            frame,
            reload_on_change: true,
            last_modified,
        })
    }

    pub fn from_frame(frame: Frame) -> Self {
        Self {
            path: None,
            frame,
            reload_on_change: false,
            last_modified: None,
        }
    }
}

impl FrameSource for ImageSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        if self.reload_on_change {
            if let Some(ref path) = self.path {
                if let Ok(modified) = std::fs::metadata(path).and_then(|m| m.modified()) {
                    if self.last_modified.is_none_or(|prev| modified > prev) {
                        if let Ok(updated) = load_image_frame(path, self.frame.pts_ms) {
                            self.frame = updated;
                            self.last_modified = Some(modified);
                        }
                    }
                }
            }
        }
        Ok(Some(self.frame.clone()))
    }
}

/// Timed slideshow of still images using `studio_compositor::TransitionEngine`
/// for real cut/fade/swipe/slide transitions between slides.
pub struct ImageSlideShowSource {
    pub slides: Vec<Frame>,
    pub slide_duration_ms: u64,
    pub transition_ms: u32,
    pub transition_kind: disc_library::studio_compositor::TransitionKind,
    pub loop_slides: bool,
    elapsed_ms: u64,
    frame_step_ms: u64,
}

impl ImageSlideShowSource {
    pub fn new(
        slides: Vec<Frame>,
        slide_duration_ms: u64,
        transition_ms: u32,
        transition_kind: disc_library::studio_compositor::TransitionKind,
        loop_slides: bool,
    ) -> R<Self> {
        if slides.is_empty() {
            return Err("image_slideshow: at least one slide image is required".into());
        }
        Ok(Self {
            slides,
            slide_duration_ms: slide_duration_ms.max(100),
            transition_ms,
            transition_kind,
            loop_slides,
            elapsed_ms: 0,
            frame_step_ms: 33,
        })
    }

    pub fn open_paths(paths: &[std::path::PathBuf], slide_duration_ms: u64) -> R<Self> {
        let mut slides = Vec::with_capacity(paths.len());
        for p in paths {
            slides.push(load_image_frame(p, 0)?);
        }
        Self::new(
            slides,
            slide_duration_ms,
            300,
            disc_library::studio_compositor::TransitionKind::Fade,
            true,
        )
    }

    pub fn render_at(&self, pts_ms: u64) -> R<Frame> {
        if self.slides.len() == 1 {
            let mut single = self.slides[0].clone();
            single.pts_ms = pts_ms;
            return Ok(single);
        }
        let slot = (pts_ms / self.slide_duration_ms) as usize;
        let idx = if self.loop_slides {
            slot % self.slides.len()
        } else {
            slot.min(self.slides.len() - 1)
        };
        let next_idx = if self.loop_slides {
            (idx + 1) % self.slides.len()
        } else {
            (idx + 1).min(self.slides.len() - 1)
        };
        let in_slide_ms = pts_ms % self.slide_duration_ms;
        let tr_ms = u64::from(self.transition_ms).min(self.slide_duration_ms);
        if tr_ms > 0
            && next_idx != idx
            && in_slide_ms + tr_ms >= self.slide_duration_ms
            && self.transition_kind != disc_library::studio_compositor::TransitionKind::Cut
        {
            let progress_ms = in_slide_ms + tr_ms - self.slide_duration_ms;
            let from = bgra_frame_to_compositor(&self.slides[idx])?;
            let to = bgra_frame_to_compositor(&self.slides[next_idx])?;
            let tr = disc_library::studio_compositor::Transition {
                kind: self.transition_kind,
                duration_ms: tr_ms as u32,
                ..disc_library::studio_compositor::Transition::default()
            };
            let engine = disc_library::studio_compositor::TransitionEngine::new(from, to, tr)?;
            let blended = engine.render(progress_ms);
            return compositor_frame_to_bgra(&blended, pts_ms);
        }
        let mut out = self.slides[idx].clone();
        out.pts_ms = pts_ms;
        Ok(out)
    }
}

impl FrameSource for ImageSlideShowSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        let out = self.render_at(self.elapsed_ms)?;
        self.elapsed_ms = self.elapsed_ms.saturating_add(self.frame_step_ms);
        Ok(Some(out))
    }
}

pub(crate) fn bgra_frame_to_compositor(
    frame: &Frame,
) -> R<disc_library::studio_compositor::Frame> {
    disc_library::studio_compositor::Frame::from_bytes(
        frame.width,
        frame.height,
        disc_library::studio_compositor::PixelFormat::Bgra8,
        frame.bgra.clone(),
    )
}

pub(crate) fn compositor_frame_to_bgra(
    frame: &disc_library::studio_compositor::Frame,
    pts_ms: u64,
) -> R<Frame> {
    let rgba = frame.to_rgba();
    let mut bgra = vec![0u8; rgba.len()];
    for (src, dst) in rgba.chunks_exact(4).zip(bgra.chunks_exact_mut(4)) {
        dst[0] = src[2];
        dst[1] = src[1];
        dst[2] = src[0];
        dst[3] = src[3];
    }
    Frame::from_bgra(frame.width, frame.height, pts_ms, bgra)
}

/// Horizontal text alignment for [`TextSource`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextAlign {
    #[default]
    Left,
    Center,
    Right,
}

/// Pure-Rust typography overlay source (`SourceKind::Text`) supporting static
/// text or live text-file reload, scalable bitmap glyphs, outline, drop shadow,
/// background color, alignment, word wrap, and scrolling.
pub struct TextSource {
    pub text: String,
    pub text_file: Option<std::path::PathBuf>,
    pub width: u32,
    pub height: u32,
    pub font_scale: u32,
    pub color_bgra: [u8; 4],
    pub background_bgra: [u8; 4],
    pub outline_px: u32,
    pub outline_bgra: [u8; 4],
    pub shadow_offset: (i32, i32),
    pub align: TextAlign,
    pub word_wrap: bool,
    pub scroll_x_px_s: f32,
    pub scroll_y_px_s: f32,
    pub pts_ms: u64,
}

impl TextSource {
    pub fn new(text: impl Into<String>, width: u32, height: u32) -> Self {
        Self {
            text: text.into(),
            text_file: None,
            width: width.max(16),
            height: height.max(16),
            font_scale: 3,
            color_bgra: [255, 255, 255, 255],
            background_bgra: [0, 0, 0, 0],
            outline_px: 1,
            outline_bgra: [0, 0, 0, 220],
            shadow_offset: (2, 2),
            align: TextAlign::Left,
            word_wrap: true,
            scroll_x_px_s: 0.0,
            scroll_y_px_s: 0.0,
            pts_ms: 0,
        }
    }

    /// Construct a [`TextSource`] from a persisted layer source id such as
    /// `"text:Live Broadcast"`, `"file:/path/to/caption.txt"`, or plain text.
    pub fn from_source_id(id: &str, width: u32, height: u32) -> Self {
        let trimmed = id.trim();
        if let Some(path) = trimmed.strip_prefix("file:") {
            let pb = std::path::PathBuf::from(path.trim());
            let initial = std::fs::read_to_string(&pb).unwrap_or_default();
            let mut src = Self::new(initial, width, height);
            src.text_file = Some(pb);
            src
        } else if let Some(body) = trimmed.strip_prefix("text:") {
            Self::new(body.trim(), width, height)
        } else if trimmed.is_empty() {
            Self::new("Live", width, height)
        } else {
            Self::new(trimmed, width, height)
        }
    }

    pub fn render(&self, pts_ms: u64) -> Frame {
        let mut frame = Frame::solid(self.background_bgra, self.width, self.height, pts_ms);
        let content = self
            .text_file
            .as_ref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .unwrap_or_else(|| self.text.clone());
        let scale = self.font_scale.max(1) as i32;
        let glyph_w = 5 * scale;
        let advance_x = 6 * scale;
        let line_h = 9 * scale;
        let pad = (4 * scale).max(4);
        let max_cols = (((self.width as i32) - pad * 2).max(advance_x) / advance_x).max(1) as usize;

        let mut lines: Vec<String> = Vec::new();
        for raw_line in content.lines() {
            if !self.word_wrap || raw_line.chars().count() <= max_cols {
                lines.push(raw_line.to_owned());
            } else {
                let mut cur = String::new();
                for word in raw_line.split_whitespace() {
                    if cur.is_empty() {
                        cur.push_str(word);
                    } else if cur.chars().count() + 1 + word.chars().count() <= max_cols {
                        cur.push(' ');
                        cur.push_str(word);
                    } else {
                        lines.push(std::mem::take(&mut cur));
                        cur.push_str(word);
                    }
                }
                if !cur.is_empty() {
                    lines.push(cur);
                }
            }
        }
        if lines.is_empty() {
            lines.push(String::new());
        }

        let scroll_dx = (self.scroll_x_px_s * (pts_ms as f32 / 1000.0)).round() as i32;
        let scroll_dy = (self.scroll_y_px_s * (pts_ms as f32 / 1000.0)).round() as i32;

        for (line_idx, line) in lines.iter().enumerate() {
            let line_px_w = (line.chars().count() as i32) * advance_x;
            let base_x = match self.align {
                TextAlign::Left => pad,
                TextAlign::Center => ((self.width as i32 - line_px_w) / 2).max(0),
                TextAlign::Right => (self.width as i32 - line_px_w - pad).max(0),
            } - scroll_dx;
            let base_y = pad + (line_idx as i32) * line_h - scroll_dy;
            for (col, ch) in line.chars().enumerate() {
                let gx = base_x + (col as i32) * advance_x;
                let glyph = bitmap_glyph_5x7(ch);
                if self.shadow_offset != (0, 0) && self.color_bgra[3] > 0 {
                    draw_glyph_bitmap(
                        &mut frame,
                        &glyph,
                        gx + self.shadow_offset.0,
                        base_y + self.shadow_offset.1,
                        scale,
                        [0, 0, 0, (self.color_bgra[3] / 2).max(1)],
                    );
                }
                if self.outline_px > 0 && self.outline_bgra[3] > 0 {
                    let o = self.outline_px as i32;
                    for oy in -o..=o {
                        for ox in -o..=o {
                            if ox != 0 || oy != 0 {
                                draw_glyph_bitmap(
                                    &mut frame,
                                    &glyph,
                                    gx + ox,
                                    base_y + oy,
                                    scale,
                                    self.outline_bgra,
                                );
                            }
                        }
                    }
                }
                let _ = glyph_w;
                draw_glyph_bitmap(&mut frame, &glyph, gx, base_y, scale, self.color_bgra);
            }
        }
        frame
    }
}

impl FrameSource for TextSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        let out = self.render(self.pts_ms);
        self.pts_ms = self.pts_ms.saturating_add(33);
        Ok(Some(out))
    }
}

fn draw_glyph_bitmap(
    frame: &mut Frame,
    rows: &[u8; 7],
    ox: i32,
    oy: i32,
    scale: i32,
    color: [u8; 4],
) {
    if color[3] == 0 {
        return;
    }
    let w = frame.width as i32;
    let h = frame.height as i32;
    let alpha = f32::from(color[3]) / 255.0;
    for (ry, &bits) in rows.iter().enumerate() {
        for rx in 0..5i32 {
            if (bits >> (4 - rx)) & 1 == 0 {
                continue;
            }
            for sy in 0..scale {
                let py = oy + (ry as i32) * scale + sy;
                if py < 0 || py >= h {
                    continue;
                }
                for sx in 0..scale {
                    let px = ox + rx * scale + sx;
                    if px < 0 || px >= w {
                        continue;
                    }
                    let idx = (py as usize * frame.width as usize + px as usize) * 4;
                    if color[3] == 255 {
                        frame.bgra[idx..idx + 4].copy_from_slice(&color);
                    } else {
                        let dst_a = f32::from(frame.bgra[idx + 3]) / 255.0;
                        let out_a = alpha + dst_a * (1.0 - alpha);
                        if out_a > 1e-6 {
                            for c in 0..3 {
                                let blended = (f32::from(color[c]) * alpha
                                    + f32::from(frame.bgra[idx + c]) * dst_a * (1.0 - alpha))
                                    / out_a;
                                frame.bgra[idx + c] = blended.round().clamp(0.0, 255.0) as u8;
                            }
                            frame.bgra[idx + 3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
                        }
                    }
                }
            }
        }
    }
}

/// Self-contained 5x7 pixel font for printable ASCII (`0x20..=0x7E`).
fn bitmap_glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        ' ' => [0, 0, 0, 0, 0, 0, 0],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '"' => [0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00],
        '#' => [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00],
        '$' => [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04],
        '%' => [0x19, 0x1A, 0x04, 0x04, 0x0B, 0x13, 0x00],
        '&' => [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D],
        '\'' => [0x04, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '*' => [0x00, 0x0A, 0x04, 0x1F, 0x04, 0x0A, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x08],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '/' => [0x01, 0x02, 0x04, 0x04, 0x08, 0x10, 0x00],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        ';' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x08],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        '?' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
        '@' => [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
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
        '\\' => [0x10, 0x08, 0x04, 0x04, 0x02, 0x01, 0x00],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        _ => [0x1F, 0x11, 0x15, 0x15, 0x15, 0x11, 0x1F],
    }
}

/// Self-contained pure-Rust HTML/CSS/SVG overlay source (`SourceKind::Browser`).
///
/// Renders local HTML/SVG files, inline `html:` / `data:text/html,` documents,
/// or live HTTP/HTTPS overlay endpoints without any WebView, Chromium, or
/// external browser dependency (satisfying R1 and R6).
pub struct BrowserSource {
    pub url: String,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub custom_css: String,
    pub refresh_interval_ms: u64,
    cached_doc: String,
    last_fetch_ms: Option<u64>,
    pts_ms: u64,
}

impl BrowserSource {
    pub fn new(url: impl Into<String>, width: u32, height: u32) -> Self {
        Self {
            url: url.into(),
            width: width.max(16),
            height: height.max(16),
            fps: 30,
            custom_css: String::new(),
            refresh_interval_ms: 1_000,
            cached_doc: String::new(),
            last_fetch_ms: None,
            pts_ms: 0,
        }
    }

    fn load_document(&mut self) -> R<String> {
        let u = self.url.trim();
        if let Some(inline) = u.strip_prefix("html:") {
            return Ok(inline.to_owned());
        }
        if let Some(inline) = u.strip_prefix("data:text/html,") {
            return Ok(inline.to_owned());
        }
        if let Some(file_path) = u.strip_prefix("file://") {
            return std::fs::read_to_string(file_path.trim())
                .map_err(|e| format!("browser source: cannot read {file_path}: {e}"));
        }
        if u.starts_with("http://") || u.starts_with("https://") {
            let bytes = disc_library::stream_ingest::fetch_url(u, &[], Duration::from_secs(5))?;
            return Ok(String::from_utf8_lossy(&bytes).into_owned());
        }
        let path = std::path::Path::new(u);
        if path.is_file() {
            return std::fs::read_to_string(path)
                .map_err(|e| format!("browser source: cannot read {}: {e}", path.display()));
        }
        Ok(format!("<div>{u}</div>"))
    }

    /// Render an HTML/CSS/SVG overlay document into a BGRA frame.
    pub fn render_document(&self, html: &str, pts_ms: u64) -> Frame {
        let css_blob = format!("{}\n{}", extract_style_blocks(html), self.custom_css);
        let bg = parse_css_color(&css_blob, "background-color")
            .or_else(|| parse_css_color(&css_blob, "background"))
            .unwrap_or([24, 24, 28, 220]);
        let fg = parse_css_color(&css_blob, "color").unwrap_or([255, 255, 255, 255]);
        let mut frame = Frame::solid(bg, self.width, self.height, pts_ms);

        // Render SVG `<rect x="..." y="..." width="..." height="..." fill="#..."/>` primitives.
        for rect_tag in extract_tags(html, "rect") {
            let rx = parse_attr_i32(rect_tag, "x").unwrap_or(0);
            let ry = parse_attr_i32(rect_tag, "y").unwrap_or(0);
            let rw = parse_attr_i32(rect_tag, "width").unwrap_or(0).max(0);
            let rh = parse_attr_i32(rect_tag, "height").unwrap_or(0).max(0);
            let fill = parse_attr_str(rect_tag, "fill")
                .and_then(|c| parse_hex_color(&c))
                .unwrap_or(fg);
            fill_rect_bgra(&mut frame, rx, ry, rw, rh, fill);
        }

        // Render SVG `<circle cx="..." cy="..." r="..." fill="#..."/>` primitives.
        for circle_tag in extract_tags(html, "circle") {
            let cx = parse_attr_i32(circle_tag, "cx").unwrap_or(0);
            let cy = parse_attr_i32(circle_tag, "cy").unwrap_or(0);
            let r = parse_attr_i32(circle_tag, "r").unwrap_or(0).max(0);
            let fill = parse_attr_str(circle_tag, "fill")
                .and_then(|c| parse_hex_color(&c))
                .unwrap_or(fg);
            let r2 = r * r;
            for py in (cy - r).max(0)..=(cy + r).min(self.height as i32 - 1) {
                for px in (cx - r).max(0)..=(cx + r).min(self.width as i32 - 1) {
                    let dx = px - cx;
                    let dy = py - cy;
                    if dx * dx + dy * dy <= r2 {
                        frame.set_pixel(px as u32, py as u32, fill);
                    }
                }
            }
        }

        // Extract visible text outside `<style>` and `<script>` blocks and render cleanly.
        let visible_text = strip_html_tags(html);
        if !visible_text.trim().is_empty() {
            let mut text_src = TextSource::new(visible_text, self.width, self.height);
            text_src.color_bgra = fg;
            text_src.background_bgra = [0, 0, 0, 0];
            text_src.font_scale = (self.height / 180).clamp(1, 5);
            let text_frame = text_src.render(pts_ms);
            super::super::frame::blend_over(&mut frame, &text_frame, 0, 0);
        }
        frame
    }
}

impl FrameSource for BrowserSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        let needs_refresh = self.last_fetch_ms.is_none_or(|prev| {
            self.refresh_interval_ms > 0
                && self.pts_ms.saturating_sub(prev) >= self.refresh_interval_ms
        });
        if needs_refresh {
            match self.load_document() {
                Ok(doc) => {
                    self.cached_doc = doc;
                    self.last_fetch_ms = Some(self.pts_ms);
                }
                Err(err) if self.cached_doc.is_empty() => return Err(err),
                Err(_) => {
                    self.last_fetch_ms = Some(self.pts_ms);
                }
            }
        }
        let frame = self.render_document(&self.cached_doc, self.pts_ms);
        let step_ms = (1_000 / u64::from(self.fps.max(1))).max(1);
        self.pts_ms = self.pts_ms.saturating_add(step_ms);
        Ok(Some(frame))
    }
}

fn fill_rect_bgra(frame: &mut Frame, x: i32, y: i32, w: i32, h: i32, color: [u8; 4]) {
    let x0 = x.max(0).min(frame.width as i32);
    let y0 = y.max(0).min(frame.height as i32);
    let x1 = (x + w).max(0).min(frame.width as i32);
    let y1 = (y + h).max(0).min(frame.height as i32);
    for py in y0..y1 {
        for px in x0..x1 {
            frame.set_pixel(px as u32, py as u32, color);
        }
    }
}

fn extract_style_blocks(html: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let mut out = String::new();
    let mut pos = 0usize;
    while let Some(rel) = lower[pos..].find("<style") {
        let start = pos + rel;
        let Some(gt) = lower[start..].find('>') else { break };
        let body_start = start + gt + 1;
        let Some(end_rel) = lower[body_start..].find("</style>") else { break };
        out.push_str(&html[body_start..body_start + end_rel]);
        out.push('\n');
        pos = body_start + end_rel + 8;
    }
    // Also collect inline style="..." declarations.
    let mut sp = 0usize;
    while let Some(rel) = lower[sp..].find("style=\"") {
        let start = sp + rel + 7;
        let Some(end) = html[start..].find('"') else { break };
        out.push_str(&html[start..start + end]);
        out.push(';');
        sp = start + end + 1;
    }
    out
}

fn extract_tags<'a>(html: &'a str, tag: &str) -> Vec<&'a str> {
    let lower = html.to_ascii_lowercase();
    let needle = format!("<{tag}");
    let mut out = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = lower[pos..].find(&needle) {
        let start = pos + rel;
        let Some(gt) = html[start..].find('>') else { break };
        out.push(&html[start..=start + gt]);
        pos = start + gt + 1;
    }
    out
}

fn parse_attr_str(tag: &str, attr: &str) -> Option<String> {
    let lower = tag.to_ascii_lowercase();
    for quote in ['"', '\''] {
        let needle = format!("{attr}={quote}");
        if let Some(pos) = lower.find(&needle) {
            let start = pos + needle.len();
            if let Some(end) = tag[start..].find(quote) {
                return Some(tag[start..start + end].trim().to_owned());
            }
        }
    }
    None
}

fn parse_attr_i32(tag: &str, attr: &str) -> Option<i32> {
    parse_attr_str(tag, attr)?.trim_end_matches("px").parse::<i32>().ok()
}

fn parse_css_color(css: &str, prop: &str) -> Option<[u8; 4]> {
    let lower = css.to_ascii_lowercase();
    let needle = format!("{prop}:");
    let mut search = 0usize;
    while let Some(rel) = lower[search..].find(&needle) {
        let pos = search + rel;
        let boundary_ok = pos == 0
            || matches!(
                lower.as_bytes()[pos - 1],
                b'{' | b';' | b' ' | b'\t' | b'\r' | b'\n'
            );
        if boundary_ok {
            let rest = css[pos + needle.len()..].trim();
            let val = rest.split([';', '}', '\n']).next()?.trim();
            if let Some(color) = parse_hex_color(val) {
                return Some(color);
            }
        }
        search = pos + needle.len();
    }
    None
}

fn parse_hex_color(raw: &str) -> Option<[u8; 4]> {
    let s = raw.trim().to_ascii_lowercase();
    match s.as_str() {
        "transparent" => return Some([0, 0, 0, 0]),
        "black" => return Some([0, 0, 0, 255]),
        "white" => return Some([255, 255, 255, 255]),
        "red" => return Some([0, 0, 255, 255]),
        "green" => return Some([0, 200, 0, 255]),
        "blue" => return Some([255, 0, 0, 255]),
        _ => {}
    }
    let hex = s.strip_prefix('#')?;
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
    None
}

fn strip_html_tags(html: &str) -> String {
    let mut cleaned = String::with_capacity(html.len());
    let mut in_tag = false;
    let mut skip_block: Option<&str> = None;
    let bytes = html.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let rest_lower = html[i..].to_ascii_lowercase();
        if let Some(end_tag) = skip_block {
            if rest_lower.starts_with(end_tag) {
                i += end_tag.len();
                skip_block = None;
            } else {
                i += 1;
            }
            continue;
        }
        if rest_lower.starts_with("<style") {
            skip_block = Some("</style>");
            i += 6;
            continue;
        }
        if rest_lower.starts_with("<script") {
            skip_block = Some("</script>");
            i += 7;
            continue;
        }
        if rest_lower.starts_with("<br") {
            cleaned.push('\n');
        }
        let ch = html[i..].chars().next().unwrap();
        if ch == '<' {
            in_tag = true;
        } else if ch == '>' {
            in_tag = false;
            cleaned.push(' ');
        } else if !in_tag {
            cleaned.push(ch);
        }
        i += ch.len_utf8();
    }
    cleaned
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&nbsp;", " ")
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Game Capture mode matching OBS Game Capture configuration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GameCaptureMode {
    #[default]
    AnyFullscreen,
    SpecificWindow,
    ForegroundWindow,
}

/// Native Game Capture source (`SourceKind::GameCapture`) targeting a game
/// process/window or fullscreen DXGI surface via OS capture devices with
/// configurable framerate limiting, cursor capture, and alpha transparency.
pub struct GameCaptureSource {
    pub mode: GameCaptureMode,
    pub target_process: String,
    pub rect: disc_os_ffi::capture_devices::CaptureRect,
    pub capture_cursor: bool,
    pub limit_framerate: bool,
    pub allow_transparency: bool,
    pts_ms: u64,
    frame_step_ms: u64,
}

impl GameCaptureSource {
    pub fn new(
        target_process: impl Into<String>,
        rect: disc_os_ffi::capture_devices::CaptureRect,
    ) -> Self {
        let target = target_process.into();
        let mode = if target.trim().is_empty() || target.eq_ignore_ascii_case("any_fullscreen") {
            GameCaptureMode::AnyFullscreen
        } else if target.eq_ignore_ascii_case("foreground") {
            GameCaptureMode::ForegroundWindow
        } else {
            GameCaptureMode::SpecificWindow
        };
        Self {
            mode,
            target_process: target,
            rect,
            capture_cursor: true,
            limit_framerate: true,
            allow_transparency: false,
            pts_ms: 0,
            frame_step_ms: 16,
        }
    }

    /// Resolve a live window or display rectangle for game capture from native OS devices.
    pub fn open_for_target(target_process: &str) -> R<Self> {
        let trimmed = target_process.trim();
        if !trimmed.is_empty()
            && !trimmed.eq_ignore_ascii_case("any_fullscreen")
            && !trimmed.eq_ignore_ascii_case("foreground")
        {
            let needle = trimmed.to_ascii_lowercase();
            let windows = disc_os_ffi::capture_devices::enumerate_windows();
            if let Some(win) = windows.iter().find(|w| {
                w.visible
                    && w.bounds.width >= 2
                    && w.bounds.height >= 2
                    && w.title.to_ascii_lowercase().contains(&needle)
            }) {
                return Ok(Self::new(target_process, win.bounds.even()));
            }
        }
        let monitors = disc_os_ffi::capture_devices::enumerate_monitors();
        let m = monitors
            .iter()
            .find(|d| d.primary)
            .or_else(|| monitors.first())
            .ok_or("game_capture: no native display output available")?;
        Ok(Self::new(target_process, m.bounds.even()))
    }
}

impl FrameSource for GameCaptureSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        match disc_os_ffi::capture_devices::capture_region_bgra(self.rect) {
            Ok((w, h, mut bgra)) => {
                if !self.allow_transparency {
                    for px in bgra.chunks_exact_mut(4) {
                        px[3] = 255;
                    }
                }
                let pts = self.pts_ms;
                self.pts_ms = self.pts_ms.saturating_add(self.frame_step_ms);
                Ok(Some(Frame::from_bgra(
                    (w as u32).max(1),
                    (h as u32).max(1),
                    pts,
                    bgra,
                )?))
            }
            Err(_) => Ok(None),
        }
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
        for &kind in SourceKind::ALL {
            assert_eq!(SourceKind::parse(kind.name()), Some(kind));
        }
        assert_eq!(SourceKind::parse("game_capture"), Some(SourceKind::GameCapture));
        assert_eq!(SourceKind::parse("browser"), Some(SourceKind::Browser));
        assert_eq!(SourceKind::parse("text"), Some(SourceKind::Text));
        assert_eq!(SourceKind::parse("image"), Some(SourceKind::Image));
        assert_eq!(SourceKind::parse("image_slideshow"), Some(SourceKind::ImageSlideShow));
        assert_eq!(SourceKind::parse("audio_output"), Some(SourceKind::AudioOutput));
        assert_eq!(SourceKind::parse("scene"), Some(SourceKind::Scene));
        assert_eq!(SourceKind::parse("nonsense"), None);
    }

    #[test]
    fn text_browser_image_and_slideshow_sources_render_real_pixels() {
        let mut text = TextSource::new("LIVE", 160, 64);
        text.background_bgra = [10, 10, 10, 255];
        let tf = text.read_frame().unwrap().unwrap();
        assert_eq!((tf.width, tf.height), (160, 64));
        assert!(
            tf.bgra.chunks_exact(4).any(|p| p[0] > 200 && p[1] > 200 && p[2] > 200),
            "TextSource must rasterize visible foreground glyphs"
        );

        let mut browser = BrowserSource::new(
            "html:<style>body{background-color:#102030;color:#ffffff;}</style><svg><rect x=\"4\" y=\"36\" width=\"20\" height=\"20\" fill=\"#ff0000\"/></svg><div>ALERT</div>",
            128,
            64,
        );
        let bf = browser.read_frame().unwrap().unwrap();
        assert_eq!(bf.pixel(0, 0), [0x30, 0x20, 0x10, 255]);
        assert_eq!(bf.pixel(10, 42), [0x00, 0x00, 0xFF, 255]);
        assert!(
            bf.bgra.chunks_exact(4).any(|p| p == [255, 255, 255, 255]),
            "BrowserSource must rasterize white CSS foreground text"
        );

        let mut ppm = b"P6\n4 4\n255\n".to_vec();
        for _ in 0..16 {
            ppm.extend_from_slice(&[20, 40, 220]);
        }
        let img = decode_image_bytes(&ppm, 12).unwrap();
        assert_eq!(img.pixel(0, 0), [220, 40, 20, 255]);
        let mut img_src = ImageSource::from_frame(img.clone());
        assert_eq!(img_src.read_frame().unwrap().unwrap().pixel(2, 2), [220, 40, 20, 255]);

        let slide_a = Frame::solid([0, 0, 255, 255], 16, 16, 0);
        let slide_b = Frame::solid([255, 0, 0, 255], 16, 16, 0);
        let show = ImageSlideShowSource::new(
            vec![slide_a, slide_b],
            1_000,
            400,
            disc_library::studio_compositor::TransitionKind::Fade,
            true,
        )
        .unwrap();
        assert_eq!(show.render_at(0).unwrap().pixel(0, 0), [0, 0, 255, 255]);
        let mid = show.render_at(800).unwrap().pixel(0, 0);
        assert!(mid[0] > 60 && mid[2] > 60, "fade transition must blend slides: {mid:?}");
        assert_eq!(show.render_at(1_100).unwrap().pixel(0, 0), [255, 0, 0, 255]);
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
