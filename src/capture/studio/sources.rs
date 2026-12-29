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

use disc_library::render_delay_filter::{RenderDelayBuffer, RenderDelayReport, RenderDelaySpec};
use disc_os_ffi::capture_devices::{list_cameras, probe_sdi_devices, DeviceKind, SdiDevice};

use super::super::frame::{Frame, R};
use super::super::upscale;
use super::encoder::PacketKind;
use super::stream::{RistStreamSource, SrtStreamSource};
use crate::media_pipeline::color::yuv420p_to_rgb24;
use crate::media_pipeline::h264::BaselineH264Decoder;
use crate::web_page::{PageAudio, WebPageRequest};
use std::time::{Duration, Instant};

#[path = "application_audio.rs"]
pub(super) mod application_audio;

/// The kinds of input a Studio scene layer can name (full Studio source set
/// including pure-Rust web page, markup/SVG, Game Capture, Image/Slideshow, Text,
/// Nested Scene, and Group sources, plus broadcast SDI, SRT, Network, and WHEP inputs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind {
    /// A monitor region grab (Display Capture).
    Screen,
    /// One top-level window (Window Capture).
    Window,
    /// Dedicated fullscreen or windowed game capture.
    GameCapture,
    /// A camera or video capture device at this device index.
    Camera,
    /// A microphone at this device index.
    Microphone,
    /// Dedicated audio input capture device.
    AudioInput,
    /// Dedicated desktop/loopback audio output capture device.
    AudioOutput,
    /// Per-application audio capture source.
    ApplicationAudio,
    /// A media file played through the engine.
    MediaFile,
    /// A static or live-reloading image overlay source (PNG/BMP/PPM/TGA).
    Image,
    /// A timed image slideshow source.
    ImageSlideshow,
    /// A pure-Rust text / lower-third / file-backed overlay source.
    Text,
    /// A self-contained pure-Rust HTML/CSS/SVG scene source.
    Browser,
    /// A nested scene rendered as a source layer (Scene-as-Source).
    NestedScene,
    /// A logical group of child sources sharing transform, visibility, and filters.
    Group,
    /// An SDI input, key or fill included.
    Sdi,
    /// A static colour: the backdrop behind every layer.
    Color,
    /// A live encoded feed received through the protected transport.
    Srt,
    /// A live encoded feed received over RIST (Simple or Main profile).
    Rist,
    /// A live network stream URL (HLS, MPEG-DASH, RTSP, ICY Radio, or MPEG-TS).
    NetworkStream,
    /// A live WebRTC WHEP viewer (`draft-ietf-wish-whep`) or WHIP ingest (RFC 9725) feed.
    WhepStream,
    /// A web page, local HTML document or image URL drawn in this process by
    /// the studio's own document engine.
    WebPage,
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
            SourceKind::AudioInput => "audio_input",
            SourceKind::AudioOutput => "audio_output",
            SourceKind::ApplicationAudio => "app_audio",
            SourceKind::MediaFile => "media",
            SourceKind::Image => "image",
            SourceKind::ImageSlideshow => "slideshow",
            SourceKind::Text => "text",
            SourceKind::Browser => "browser",
            SourceKind::NestedScene => "scene",
            SourceKind::Group => "group",
            SourceKind::Sdi => "sdi",
            SourceKind::Color => "color",
            SourceKind::Srt => "srt",
            SourceKind::Rist => "rist",
            SourceKind::NetworkStream => "network_stream",
            SourceKind::WhepStream => "whep_stream",
            SourceKind::WebPage => "web_page",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Some(match name.trim().to_ascii_lowercase().as_str() {
            "screen" | "display" => SourceKind::Screen,
            "window" => SourceKind::Window,
            "game" | "game_capture" | "game_hook" => SourceKind::GameCapture,
            "camera" | "video_capture" => SourceKind::Camera,
            "microphone" => SourceKind::Microphone,
            "audio_input" => SourceKind::AudioInput,
            "audio_output" => SourceKind::AudioOutput,
            "app_audio" | "application_audio" => SourceKind::ApplicationAudio,
            "media" => SourceKind::MediaFile,
            "image" | "picture" | "still" => SourceKind::Image,
            "slideshow" | "image_slideshow" => SourceKind::ImageSlideshow,
            "text" | "label" | "freetype" | "gdi_text" => SourceKind::Text,
            "browser" | "web" | "html" => SourceKind::Browser,
            "scene" | "nested_scene" => SourceKind::NestedScene,
            "group" => SourceKind::Group,
            "sdi" => SourceKind::Sdi,
            "color" => SourceKind::Color,
            "srt" => SourceKind::Srt,
            "rist" => SourceKind::Rist,
            "network_stream" => SourceKind::NetworkStream,
            "whep_stream" => SourceKind::WhepStream,
            "web_page" | "web-page" | "webpage" => SourceKind::WebPage,
            _ => return None,
        })
    }

    pub const ALL: [SourceKind; 22] = [
        SourceKind::Screen,
        SourceKind::Window,
        SourceKind::GameCapture,
        SourceKind::Camera,
        SourceKind::Microphone,
        SourceKind::AudioInput,
        SourceKind::AudioOutput,
        SourceKind::ApplicationAudio,
        SourceKind::MediaFile,
        SourceKind::Image,
        SourceKind::ImageSlideshow,
        SourceKind::Text,
        SourceKind::Browser,
        SourceKind::NestedScene,
        SourceKind::Group,
        SourceKind::Sdi,
        SourceKind::Color,
        SourceKind::Srt,
        SourceKind::Rist,
        SourceKind::NetworkStream,
        SourceKind::WhepStream,
        SourceKind::WebPage,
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
    let mut out = vec![
        SourceInfo {
            id: "screen".into(),
            kind: SourceKind::Screen,
            name: "Screen".into(),
        },
        SourceInfo {
            id: "game_capture:any_fullscreen".into(),
            kind: SourceKind::GameCapture,
            name: "Game Capture (Fullscreen)".into(),
        },
        SourceInfo {
            id: "image".into(),
            kind: SourceKind::Image,
            name: "Image / Slideshow".into(),
        },
        SourceInfo {
            id: "text".into(),
            kind: SourceKind::Text,
            name: "Text Overlay".into(),
        },
        SourceInfo {
            id: "browser".into(),
            kind: SourceKind::Browser,
            name: "Browser Source".into(),
        },
    ];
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
    if let Ok(devices) = disc_library::desktop_audio_loopback::list_devices() {
        for dev in devices {
            let (kind, prefix) = if dev.kind == "application" {
                (SourceKind::ApplicationAudio, "app_audio")
            } else {
                (SourceKind::AudioOutput, "audio_output")
            };
            let label = if dev.sample_rate > 0 && dev.channels > 0 {
                format!("{} ({}ch @ {} Hz)", dev.name, dev.channels, dev.sample_rate)
            } else {
                dev.name
            };
            out.push(SourceInfo {
                id: format!("{prefix}:{}", dev.id),
                kind,
                name: label,
            });
        }
    }
    out
}

/// A layer's pixel source. Implementations must never panic; `None` means no
/// frame is ready right now (a mock ran dry, hardware is busy), which the
/// compositor treats as "skip this layer", never as a failure.
pub trait FrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>>;
    /// Media sources can skip the time spent off air without emitting a backlog.
    fn take_audio_since(
        &mut self,
        _start_ms: u64,
        end_ms: u64,
    ) -> R<Option<super::super::analysis::AudioChunk>> {
        self.take_audio(end_ms)
    }

    fn take_audio(&mut self, _pts_ms: u64) -> R<Option<super::super::analysis::AudioChunk>> {
        Ok(None)
    }

    /// The picture this source shows at the given presentation time.
    ///
    /// A source that holds its pictures back answers with the picture that is
    /// due at that time; every other source answers with its newest picture.
    fn read_frame_at(&mut self, pts_ms: u64) -> R<Option<Frame>> {
        let _ = pts_ms;
        self.read_frame()
    }

    /// Hold this source's pictures back by the given delay.
    ///
    /// A source that cannot hold pictures back answers false and keeps the
    /// behaviour it had.
    fn set_render_delay(&mut self, _spec: &RenderDelaySpec) -> bool {
        false
    }

    /// What this source's delay is doing right now.
    ///
    /// A source that carries no delay answers nothing.
    fn render_delay_report(&self, _source: &str) -> Option<RenderDelayReport> {
        None
    }
}
/// A source whose pictures are held back so it lines up with the other
/// sources in the mix.
///
/// The holdback is a queue of the pictures that are not due yet. A picture
/// becomes due once the clock has reached its own timestamp plus the delay,
/// and it is presented then. The queue participates in the process-wide R16
/// memory budget ledger (Standard and Performance enforce measured headroom
/// while YOLO lifts software ceilings). Once a picture has been released,
/// static or lower-rate sources that keep repeating the same timestamp hold
/// that last released picture on screen until a newer timestamp becomes due,
/// so color backdrops and still layers never disappear under a global delay.
pub struct DelayedFrameSource {
    inner: Box<dyn FrameSource>,
    buffer: RenderDelayBuffer<Frame>,
    // Declared before `last_released_lease` so the held frame frees its heap
    // buffer before releasing its ledger reservation on drop.
    last_released: Option<Frame>,
    last_released_lease: disc_library::memory_budget::BudgetLease,
    last_released_epoch: u64,
}

impl DelayedFrameSource {
    /// Wrap a source so its pictures can be held back.
    pub fn new(inner: Box<dyn FrameSource>) -> Self {
        Self {
            inner,
            buffer: RenderDelayBuffer::new(RenderDelaySpec::disabled()),
            last_released: None,
            last_released_lease: disc_library::memory_budget::BudgetLease::empty(),
            last_released_epoch: disc_library::memory_budget::budget_config_epoch(),
        }
    }

    fn clear_last_released(&mut self) {
        self.last_released = None;
        self.last_released_lease.release();
    }

    fn fallible_clone_frame(frame: &Frame) -> R<Frame> {
        let mut bgra = Vec::new();
        bgra.try_reserve_exact(frame.bgra.len())
            .map_err(|err| format!("Could not allocate held frame copy: {err}"))?;
        bgra.extend_from_slice(&frame.bgra);
        Ok(Frame {
            width: frame.width,
            height: frame.height,
            pts_ms: frame.pts_ms,
            bgra,
        })
    }

    fn store_last_released(&mut self, frame: &Frame) {
        self.last_released_epoch = disc_library::memory_budget::budget_config_epoch();
        let bytes = frame.bgra.len() as u64;
        if self
            .last_released_lease
            .resize("render_delay_hold", bytes, false)
            .is_err()
        {
            self.clear_last_released();
            return;
        }
        match Self::fallible_clone_frame(frame) {
            Ok(cloned) => {
                let live = cloned.bgra.capacity().max(cloned.bgra.len()) as u64;
                if self
                    .last_released_lease
                    .resize("render_delay_hold", live, false)
                    .is_ok()
                {
                    self.last_released = Some(cloned);
                } else {
                    self.clear_last_released();
                }
            }
            Err(_) => {
                self.clear_last_released();
            }
        }
    }

    fn enforce_last_released_budget(&mut self) {
        let epoch = disc_library::memory_budget::budget_config_epoch();
        if self.last_released_epoch == epoch {
            return;
        }
        self.last_released_epoch = epoch;
        if disc_library::memory_budget::shared_mode().is_yolo() {
            self.last_released_lease.release();
            return;
        }
        let Some(ref frame) = self.last_released else {
            self.last_released_lease.release();
            return;
        };
        let live = frame.bgra.capacity().max(frame.bgra.len()) as u64;
        self.last_released_lease.release();
        if self
            .last_released_lease
            .resize("render_delay_hold", live, false)
            .is_err()
        {
            self.clear_last_released();
        }
    }
}

impl FrameSource for DelayedFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        self.inner.read_frame()
    }

    fn read_frame_at(&mut self, pts_ms: u64) -> R<Option<Frame>> {
        if !self.buffer.spec().is_effective() {
            // Nothing is held back, so the source answers with its newest
            // picture and the queue stays empty.
            self.buffer.clear();
            self.clear_last_released();
            return self.inner.read_frame_at(pts_ms);
        }
        self.enforce_last_released_budget();
        // Take the source's newest picture and hold it back until it is due.
        let incoming = self.inner.read_frame()?;
        let inner_produced = incoming.is_some();
        if let Some(frame) = incoming {
            let bytes = frame.bgra.capacity().max(frame.bgra.len()) as u64;
            let _ = self.buffer.try_push(frame.pts_ms, bytes, frame);
        }
        if let Some(held) = self.buffer.take_due(pts_ms) {
            self.store_last_released(&held.payload);
            return Ok(Some(held.payload));
        }
        if inner_produced || self.buffer.queued() > 0 {
            if let Some(ref held) = self.last_released {
                return Ok(Some(Self::fallible_clone_frame(held)?));
            }
        } else {
            // The source ran dry and no delayed frames remain queued.
            self.clear_last_released();
        }
        Ok(None)
    }

    fn set_render_delay(&mut self, spec: &RenderDelaySpec) -> bool {
        self.buffer.set_spec(*spec);
        if !spec.is_effective() {
            self.clear_last_released();
        }
        true
    }

    fn render_delay_report(&self, source: &str) -> Option<RenderDelayReport> {
        // A source that carries no delay is not listed: the report names the
        // sources that hold pictures back.
        if !self.buffer.spec().is_effective() {
            return None;
        }
        Some(RenderDelayReport {
            source: source.to_owned(),
            spec: *self.buffer.spec(),
            queued_frames: self.buffer.queued(),
            buffered_bytes: self.buffer.buffered_bytes(),
            reserved_bytes: self
                .buffer
                .reserved_bytes()
                .saturating_add(self.last_released_lease.reserved_bytes()),
            released_frames: self.buffer.released_frames(),
            dropped_frames: self.buffer.dropped_frames(),
            budget_evicted_frames: self.buffer.budget_evicted_frames(),
            allocation_failures: self.buffer.allocation_failures(),
            last_budget_error: self.buffer.last_budget_error().map(str::to_owned),
        })
    }

    fn take_audio_since(
        &mut self,
        start_ms: u64,
        end_ms: u64,
    ) -> R<Option<super::super::analysis::AudioChunk>> {
        self.inner.take_audio_since(start_ms, end_ms)
    }

    fn take_audio(&mut self, pts_ms: u64) -> R<Option<super::super::analysis::AudioChunk>> {
        self.inner.take_audio(pts_ms)
    }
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
        Self {
            input,
            decoder: None,
            picture: None,
            generation,
            local_ms: 0,
            origin: None,
            audio: std::collections::VecDeque::new(),
        }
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
                    let decoder = self
                        .decoder
                        .as_mut()
                        .ok_or("live video has no decoder configuration")?;
                    let decoded = decoder.decode_avcc_sample(&packet.bytes)?;
                    let rgb = yuv420p_to_rgb24(
                        &decoded.y,
                        &decoded.u,
                        &decoded.v,
                        decoded.width,
                        decoded.height,
                    )?;
                    self.picture = Some(Frame::from_bgra(
                        decoded.width as u32,
                        decoded.height as u32,
                        pts,
                        upscale::rgb24_to_bgra(&rgb),
                    )?);
                }
                PacketKind::Audio => {
                    if packet.bytes.len() % 4 != 0 {
                        return Err("SRT audio packet is not stereo PCM16".into());
                    }
                    let samples = packet
                        .bytes
                        .chunks_exact(2)
                        .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
                        .collect();
                    self.audio.push_back((
                        pts,
                        super::super::analysis::AudioChunk {
                            sample_rate: 48_000,
                            channels: 2,
                            samples,
                        },
                    ));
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
            if let Some(existing) = &mut mixed {
                existing.samples.extend(chunk.samples);
            } else {
                mixed = Some(chunk);
            }
        }
        Ok(mixed)
    }
}

/// Decoder-backed Studio frame source fed by a live RIST receiver (Simple or Main profile).
pub struct RistFrameSource {
    input: RistStreamSource,
    decoder: Option<BaselineH264Decoder>,
    packer: disc_os_ffi::h264_annexb::H264AnnexBPacker,
    picture: Option<Frame>,
    generation: u64,
    local_ms: u64,
    origin: Option<(u64, u64)>,
    audio: std::collections::VecDeque<(u64, super::super::analysis::AudioChunk)>,
}

impl RistFrameSource {
    pub fn new(input: RistStreamSource) -> Self {
        let generation = input.generation();
        Self {
            input,
            decoder: None,
            packer: disc_os_ffi::h264_annexb::H264AnnexBPacker::new(),
            picture: None,
            generation,
            local_ms: 0,
            origin: None,
            audio: std::collections::VecDeque::new(),
        }
    }
}

impl FrameSource for RistFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        let packets = self.input.receive(Duration::from_millis(8))?;
        if self.input.generation() != self.generation {
            self.decoder = None;
            self.picture = None;
            self.origin = None;
            self.audio.clear();
            self.generation = self.input.generation();
        }
        for packet in packets {
            let &(remote, local) = &*self.origin.get_or_insert((packet.pts_ms, self.local_ms));
            let pts = local.saturating_add(packet.pts_ms.saturating_sub(remote));
            match packet.kind {
                PacketKind::Config => {
                    self.decoder = Some(BaselineH264Decoder::from_avcc(&packet.bytes)?);
                }
                PacketKind::KeyFrame | PacketKind::DeltaFrame => {
                    // Support both AVCC length-prefixed samples and Annex-B access units.
                    let avcc_sample = if packet.bytes.starts_with(&[0, 0, 0, 1])
                        || packet.bytes.starts_with(&[0, 0, 1])
                    {
                        if let Some(packed) = self.packer.pack_annex_b(&packet.bytes) {
                            if let Some(avcc) = packed.avcc_record {
                                self.decoder = Some(BaselineH264Decoder::from_avcc(&avcc)?);
                            }
                            packed.avcc_sample
                        } else {
                            continue;
                        }
                    } else {
                        packet.bytes
                    };
                    let decoder = self
                        .decoder
                        .as_mut()
                        .ok_or("live RIST video has no decoder configuration")?;
                    let decoded = decoder.decode_avcc_sample(&avcc_sample)?;
                    let rgb = yuv420p_to_rgb24(
                        &decoded.y,
                        &decoded.u,
                        &decoded.v,
                        decoded.width,
                        decoded.height,
                    )?;
                    self.picture = Some(Frame::from_bgra(
                        decoded.width as u32,
                        decoded.height as u32,
                        pts,
                        upscale::rgb24_to_bgra(&rgb),
                    )?);
                }
                PacketKind::Audio => {
                    if packet.bytes.len() % 4 == 0 && !packet.bytes.is_empty() {
                        let samples = packet
                            .bytes
                            .chunks_exact(2)
                            .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
                            .collect();
                        self.audio.push_back((
                            pts,
                            super::super::analysis::AudioChunk {
                                sample_rate: 48_000,
                                channels: 2,
                                samples,
                            },
                        ));
                    }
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
            if let Some(existing) = &mut mixed {
                existing.samples.extend(chunk.samples);
            } else {
                mixed = Some(chunk);
            }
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
        Ok(Some(Frame::solid(
            self.color,
            self.width,
            self.height,
            self.pts_ms,
        )))
    }
}

/// Fold one page's sound to the stereo 48 kHz PCM the studio mixer carries:
/// a page's sound must never stall the mix on a rate the studio does not hold.
fn stereo_48k_pcm(audio: &PageAudio) -> Vec<i16> {
    let channels = audio.channels;
    if channels == 0 || audio.sample_rate == 0 {
        return Vec::new();
    }
    let frames = audio.samples.len() / channels;
    if channels == 0 || frames == 0 {
        return Vec::new();
    }
    let mut stereo = vec![0.0f32; frames * 2];
    for frame in 0..frames {
        let base = frame * channels;
        match channels {
            1 => {
                stereo[frame * 2] = audio.samples[base];
                stereo[frame * 2 + 1] = audio.samples[base];
            }
            2 => {
                stereo[frame * 2] = audio.samples[base];
                stereo[frame * 2 + 1] = audio.samples[base + 1];
            }
            _ => {
                let mut left = 0.0;
                let mut right = 0.0;
                for channel in 0..channels {
                    let value = audio.samples[base + channel];
                    if channel % 2 == 0 {
                        left += value;
                    } else {
                        right += value;
                    }
                }
                let half = (channels + 1) / 2;
                stereo[frame * 2] = left / half as f32;
                stereo[frame * 2 + 1] = right / half as f32;
            }
        }
    }
    if audio.sample_rate == 48_000 {
        return stereo
            .iter()
            .map(|sample| (sample.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16)
            .collect();
    }
    let total = stereo.len() / 2 * 48_000 / audio.sample_rate as usize;
    let mut out = vec![0i16; total * 2];
    for frame in 0..total {
        let position = frame as f64 * audio.sample_rate as f64 / 48_000.0;
        let first = position.floor() as usize;
        let next = (first + 1).min(frames - 1);
        let fraction = (position - first as f64) as f32;
        for channel in 0..2 {
            let low = stereo[first * 2 + channel];
            let high = stereo[next * 2 + channel];
            out[frame * 2 + channel] =
                ((low + (high - low) * fraction).clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
        }
    }
    out
}

/// A web page source: the studio's own document engine draws the page the
/// layer names inside this process. A page that asks for a refresh interval
/// is re-read once that interval has passed in real time; a page carrying
/// sound hands it to the mixer as the stereo 48 kHz PCM the studio carries.
pub struct WebPageFrameSource {
    request: WebPageRequest,
    clock: Arc<AtomicU64>,
    picture: Frame,
    rendered_at: Instant,
    pending: Option<Receiver<R<(Frame, Option<Vec<i16>>)>>>,
    audio: Option<Vec<i16>>,
    audio_at: u64,
}

fn frame_interval_for_fps(fps: u32) -> Duration {
    let nanos = (1_000_000_000u64 / u64::from(fps.max(1))).max(1);
    Duration::from_nanos(nanos)
}

impl WebPageFrameSource {
    /// Effective Studio refresh cadence combining `refresh_ms` with the
    /// source's per-source `fps`. Zero `refresh_ms` draws once; otherwise the
    /// source refreshes no faster than `max(refresh_ms, 1 / fps)`.
    pub fn refresh_interval(&self) -> Option<Duration> {
        if self.request.refresh_ms == 0 {
            return None;
        }
        let fps_interval = frame_interval_for_fps(self.request.fps);
        let refresh_interval = Duration::from_millis(self.request.refresh_ms);
        Some(refresh_interval.max(fps_interval))
    }

    /// Draw the page the request names and take up the frame source.
    pub fn open(request: WebPageRequest, clock: Arc<AtomicU64>) -> R<Self> {
        let page = crate::web_page::render(&request)?;
        let picture = Frame::from_bgra(
            request.width,
            request.height,
            clock.load(Ordering::Relaxed),
            page.bgra,
        )?;
        let audio = page.audio.as_ref().map(stereo_48k_pcm);
        Ok(Self {
            request,
            clock,
            picture,
            rendered_at: Instant::now(),
            pending: None,
            audio,
            audio_at: 0,
        })
    }

    // A single outstanding fetch per source. Never join a slow worker on
    // the capture thread. A failed fetch leaves the last frame and audio live.
    fn refresh(&mut self) {
        if let Some(rx) = &self.pending {
            let result = match rx.try_recv() {
                Ok(result) => result,
                Err(mpsc::TryRecvError::Empty) => return,
                Err(_) => Err("page refresh worker stopped".into()),
            };
            self.pending = None;
            self.rendered_at = Instant::now();
            match result {
                Ok((frame, audio)) => {
                    self.picture = frame;
                    if self.audio != audio {
                        self.audio = audio;
                        self.audio_at = 0;
                    }
                }
                Err(error) => eprintln!("Web page refresh failed: {error}"),
            }
        } else if let Some(interval) = self
            .refresh_interval()
            .filter(|interval| self.rendered_at.elapsed() >= *interval)
        {
            let _ = interval;
            let request = self.request.clone();
            let policy = crate::memory_budget::shared_system_policy();
            let limits = crate::web_page::effective_resource_limits(&request, &policy);
            let rx = crate::web_page::scheduler::submit_background(limits.max_workers, move || {
                crate::web_page::render(&request).and_then(|page| {
                    let frame = Frame::from_bgra(page.width, page.height, 0, page.bgra)?;
                    Ok((frame, page.audio.as_ref().map(stereo_48k_pcm)))
                })
            });
            self.pending = Some(rx);
        }
    }
}

impl FrameSource for WebPageFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        self.refresh();
        let pts = self.clock.load(Ordering::Relaxed);
        let mut frame = self.picture.clone();
        frame.pts_ms = pts;
        Ok(Some(frame))
    }

    fn take_audio(&mut self, pts_ms: u64) -> R<Option<super::super::analysis::AudioChunk>> {
        let Some(audio) = self.audio.as_ref() else {
            return Ok(None);
        };
        if audio.is_empty() || pts_ms <= self.audio_at {
            return Ok(None);
        }
        let start = self.audio_at.saturating_mul(96).min(audio.len() as u64) as usize;
        let end = pts_ms.saturating_mul(96).min(audio.len() as u64) as usize;
        self.audio_at = pts_ms;
        Ok(Some(super::super::analysis::AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: audio[start..end].to_vec(),
        }))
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
                                    if extracted.is_empty() {
                                        bytes
                                    } else {
                                        extracted
                                    }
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
                    let sei_triplets =
                        crate::captions_operation::extract_length_prefixed_sei_triplets(
                            &packed.avcc_sample,
                            4,
                            false,
                        );
                    if !sei_triplets.is_empty() {
                        crate::caption_burn_in::ingest_active_live_sei_triplets(
                            &sei_triplets,
                            self.pts_ms,
                        );
                    }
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
        // Every source is wrapped so it can carry a delay: the wrapper holds
        // nothing back until a delay is set on it.
        self.sources
            .insert(id.into(), Box::new(DelayedFrameSource::new(source)));
    }

    pub fn register_srt(&mut self, id: &str, source: SrtStreamSource) {
        self.register(id, Box::new(SrtFrameSource::new(source)));
    }

    pub fn register_rist(&mut self, id: &str, source: RistStreamSource) {
        self.register(id, Box::new(RistFrameSource::new(source)));
    }

    pub fn register_network_stream(&mut self, id: &str, url: &str, stop: Arc<AtomicBool>) -> R<()> {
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

    /// Register a broadcast SDI scene source (live OS SDI hardware or recorded
    /// SDI fixture) using the shared [`super::sdi::SdiFrameSource`] interface.
    pub fn register_sdi(
        &mut self,
        id: &str,
        config: &super::sdi::SdiSourceConfig,
    ) -> R<Arc<std::sync::Mutex<super::sdi::SdiLiveTelemetry>>> {
        let source = super::sdi::SdiFrameSource::open(config)?;
        let telemetry = source.telemetry();
        self.register(id, Box::new(source));
        Ok(telemetry)
    }

    /// Register an already-constructed [`super::sdi::SdiFrameSource`].
    pub fn register_sdi_source(&mut self, id: &str, source: super::sdi::SdiFrameSource) {
        self.register(id, Box::new(source));
    }

    /// Register an Image / Image Slideshow scene source (PNG/BMP/PPM/TGA).
    pub fn register_image(&mut self, id: &str, spec: &str) -> R<()> {
        let source = super::scene_sources::ImageFrameSource::open_spec(spec)?;
        self.register(id, Box::new(source));
        Ok(())
    }

    /// Register a pure-Rust Text / File-Backed Text overlay scene source.
    pub fn register_text(&mut self, id: &str, spec: &str, width: u32, height: u32) {
        let source = super::scene_sources::TextFrameSource::from_spec(spec, width, height);
        self.register(id, Box::new(source));
    }

    /// Register a pure-Rust HTML/CSS/SVG Browser scene source.
    pub fn register_browser(
        &mut self,
        id: &str,
        spec: &str,
        width: u32,
        height: u32,
        stop: Arc<AtomicBool>,
    ) -> R<()> {
        let source =
            super::scene_sources::BrowserFrameSource::open_spec(spec, width, height, stop)?;
        self.register(id, Box::new(source));
        Ok(())
    }

    /// Register a dedicated Game Capture scene source, honoring the saved
    /// game-capture settings from `registry` (or runtime settings when `None`)
    /// with any explicit switches in `spec` overriding only the fields they name.
    pub fn register_game_capture_with_settings(
        &mut self,
        id: &str,
        spec: &str,
        clock: crate::game_capture::source::Clock,
        registry: Option<&crate::settings_registry::SettingsRegistry>,
    ) -> R<Option<String>> {
        let loaded;
        let active_registry = match registry {
            Some(reg) => Some(reg),
            None => {
                loaded = crate::engine_cli::runtime_settings().ok();
                loaded.as_ref()
            }
        };
        let preferences =
            crate::game_capture::Preferences::from_spec_with_settings(spec, active_registry);
        match crate::game_capture::source::GameCaptureSource::open(preferences.clone(), clock) {
            Ok(source) => {
                let note = match source.note() {
                    Some(reason) => {
                        let described = source.describe();
                        Some(format!(
                            "follows {:?} through {}: {reason}",
                            described["title"], described["method"]
                        ))
                    }
                    None => None,
                };
                self.register(id, Box::new(source));
                Ok(note)
            }
            Err(reason) => {
                if !preferences.fallback {
                    return Err(reason);
                }
                let fallback_cfg = preferences.to_fallback_config(spec);
                let source = super::scene_sources::GameCaptureFrameSource::new(fallback_cfg);
                self.register(id, Box::new(source));
                Ok(Some(format!("no window to follow: {reason}")))
            }
        }
    }

    /// Register a dedicated Game Capture scene source using the active runtime
    /// settings registry.
    pub fn register_game_capture(
        &mut self,
        id: &str,
        spec: &str,
        clock: crate::game_capture::source::Clock,
    ) -> R<Option<String>> {
        self.register_game_capture_with_settings(id, spec, clock, None)
    }

    pub fn get_mut(&mut self, id: &str) -> Option<&mut (dyn FrameSource + '_)> {
        match self.sources.get_mut(id) {
            Some(source) => Some(&mut **source),
            None => None,
        }
    }

    /// Hold a source's pictures back by the given delay.
    ///
    /// The delay takes effect on the source's next picture, so a capture
    /// that is running picks the change up without being restarted.
    pub fn set_render_delay(&mut self, id: &str, spec: &RenderDelaySpec) -> bool {
        match self.sources.get_mut(id) {
            Some(source) => source.set_render_delay(spec),
            None => false,
        }
    }

    /// What every source's delay is doing right now.
    pub fn render_delay_reports(&self) -> Vec<RenderDelayReport> {
        let mut reports = Vec::new();
        for (id, source) in &self.sources {
            if let Some(report) = source.render_delay_report(id) {
                reports.push(report);
            }
        }
        reports.sort_by(|left, right| left.source.cmp(&right.source));
        reports
    }

    pub fn contains(&self, id: &str) -> bool {
        self.sources.contains_key(id)
    }

    pub fn ids(&self) -> Vec<String> {
        self.sources.keys().cloned().collect()
    }

    /// How many sources are registered.
    pub fn len(&self) -> usize {
        self.sources.len()
    }

    /// Whether no source is registered.
    pub fn is_empty(&self) -> bool {
        self.sources.is_empty()
    }
}

/// Pure-Rust static image frame source (wraps an owned BGRA frame for Studio Image sources).
pub struct ImageFrameSource {
    frame: Frame,
}

impl ImageFrameSource {
    pub fn new(frame: Frame) -> Self {
        Self { frame }
    }
}

impl FrameSource for ImageFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        Ok(Some(self.frame.clone()))
    }
}

/// Pure-Rust timed image slideshow source cycling through frames every `hold_ticks` frames.
pub struct SlideshowFrameSource {
    frames: Vec<Frame>,
    hold_ticks: usize,
    tick: usize,
}

impl SlideshowFrameSource {
    pub fn new(frames: Vec<Frame>, hold_ticks: usize) -> R<Self> {
        if frames.is_empty() {
            return Err("Slideshow source requires at least one image frame".into());
        }
        Ok(Self {
            frames,
            hold_ticks: hold_ticks.max(1),
            tick: 0,
        })
    }
}

impl FrameSource for SlideshowFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        let idx = (self.tick / self.hold_ticks) % self.frames.len();
        self.tick = self.tick.wrapping_add(1);
        Ok(Some(self.frames[idx].clone()))
    }
}

/// Pure-Rust text overlay source rendered via `motion_graphics` into a Studio BGRA frame.
pub struct TextFrameSource {
    frame: Frame,
}

impl TextFrameSource {
    pub fn new(text: &str, width: u32, height: u32, _font_size: u32, _color: [u8; 4]) -> R<Self> {
        let w = width.max(32);
        let h = height.max(32);
        let surface = super::render_lower_third_surface(text, w, h)?;
        let mut frame = Frame::solid([0, 0, 0, 0], w, h, 0);
        super::composite_motion_surface_bgra(&mut frame, &surface);
        Ok(Self { frame })
    }
}

impl FrameSource for TextFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        Ok(Some(self.frame.clone()))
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

    /// Three pictures, each with its own colour and timestamp.
    fn timed_frames() -> Vec<Frame> {
        vec![
            Frame::solid([255, 0, 0, 255], 4, 4, 0),
            Frame::solid([0, 255, 0, 255], 4, 4, 40),
            Frame::solid([0, 0, 255, 255], 4, 4, 80),
        ]
    }

    #[test]
    fn a_source_without_a_delay_hands_over_its_newest_picture() {
        let mut registry = SourceRegistry::new();
        registry.register(
            "camera:0",
            Box::new(MockFrameSource::new("camera", timed_frames())),
        );
        let source = registry
            .get_mut("camera:0")
            .expect("the source is registered");
        assert_eq!(
            source.read_frame_at(0).unwrap().unwrap().pixel(0, 0),
            [255, 0, 0, 255]
        );
        assert_eq!(
            source.read_frame_at(40).unwrap().unwrap().pixel(0, 0),
            [0, 255, 0, 255]
        );
        assert!(registry.render_delay_reports().is_empty());
    }

    #[test]
    fn a_source_with_a_delay_holds_its_pictures_back() {
        let mut registry = SourceRegistry::new();
        registry.register(
            "camera:0",
            Box::new(MockFrameSource::new("camera", timed_frames())),
        );
        assert!(
            registry.set_render_delay("camera:0", &RenderDelaySpec::milliseconds(100)),
            "the source must take the delay"
        );
        // The first picture is not due before the clock has passed the delay.
        let source = registry
            .get_mut("camera:0")
            .expect("the source is registered");
        assert!(source.read_frame_at(40).unwrap().is_none());
        // It is due once the clock reaches it.
        let source = registry
            .get_mut("camera:0")
            .expect("the source is registered");
        assert_eq!(
            source.read_frame_at(100).unwrap().unwrap().pixel(0, 0),
            [255, 0, 0, 255]
        );
        // The next picture follows one delay behind.
        let source = registry
            .get_mut("camera:0")
            .expect("the source is registered");
        assert_eq!(
            source.read_frame_at(140).unwrap().unwrap().pixel(0, 0),
            [0, 255, 0, 255]
        );
        // The report says what the delay is doing.
        let reports = registry.render_delay_reports();
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].source, "camera:0");
        assert_eq!(reports[0].spec.effective_delay_ms(), 100);
        assert_eq!(reports[0].released_frames, 2);
        assert_eq!(reports[0].queued_frames, 1);
    }

    #[test]
    fn the_delay_is_one_source_s_own() {
        let mut registry = SourceRegistry::new();
        registry.register(
            "camera:0",
            Box::new(MockFrameSource::new("camera", timed_frames())),
        );
        registry.register(
            "screen:0",
            Box::new(MockFrameSource::new("screen", timed_frames())),
        );
        assert!(registry.set_render_delay("camera:0", &RenderDelaySpec::milliseconds(100)));
        // The other source is untouched.
        let source = registry
            .get_mut("screen:0")
            .expect("the source is registered");
        assert_eq!(
            source.read_frame_at(0).unwrap().unwrap().pixel(0, 0),
            [255, 0, 0, 255]
        );
        // The delayed source holds its picture back.
        let source = registry
            .get_mut("camera:0")
            .expect("the source is registered");
        assert!(source.read_frame_at(40).unwrap().is_none());
        assert_eq!(registry.render_delay_reports().len(), 1);
        assert!(!registry.set_render_delay("camera:9", &RenderDelaySpec::milliseconds(10)));
    }

    #[test]
    fn delayed_color_source_stays_visible_after_first_release() {
        let mut registry = SourceRegistry::new();
        registry.register(
            "color:blue",
            Box::new(ColorSource {
                color: [220, 96, 32, 255],
                width: 8,
                height: 8,
                pts_ms: 0,
            }),
        );
        assert!(registry.set_render_delay("color:blue", &RenderDelaySpec::milliseconds(120)));
        let source = registry
            .get_mut("color:blue")
            .expect("color source registered");
        assert!(source.read_frame_at(0).unwrap().is_none());
        assert!(source.read_frame_at(40).unwrap().is_none());
        assert!(source.read_frame_at(80).unwrap().is_none());
        for pts in [120u64, 160, 200, 240, 400] {
            let frame = source
                .read_frame_at(pts)
                .unwrap()
                .unwrap_or_else(|| panic!("color layer disappeared at pts={pts}ms"));
            assert_eq!(frame.pixel(0, 0), [220, 96, 32, 255]);
        }
        // The held frame is accounted in the report and released when disabled.
        let reports = registry.render_delay_reports();
        assert_eq!(reports.len(), 1);
        assert!(reports[0].reserved_bytes >= 8 * 8 * 4);
        assert!(registry.set_render_delay("color:blue", &RenderDelaySpec::disabled()));
        assert!(registry.render_delay_reports().is_empty());
    }

    #[test]
    fn source_kind_names_round_trip() {
        for kind in [
            SourceKind::Screen,
            SourceKind::Window,
            SourceKind::GameCapture,
            SourceKind::Camera,
            SourceKind::Microphone,
            SourceKind::MediaFile,
            SourceKind::Image,
            SourceKind::Text,
            SourceKind::Browser,
            SourceKind::Sdi,
            SourceKind::Color,
            SourceKind::Srt,
            SourceKind::Rist,
            SourceKind::NetworkStream,
            SourceKind::WhepStream,
        ] {
            assert_eq!(SourceKind::parse(kind.name()), Some(kind));
        }
        assert_eq!(SourceKind::parse("game"), Some(SourceKind::GameCapture));
        assert_eq!(SourceKind::parse("html"), Some(SourceKind::Browser));
        assert_eq!(SourceKind::parse("nonsense"), None);
    }

    #[test]
    fn network_stream_source_decodes_live_h264_annex_b_into_studio_bgra_frame() {
        let (w, h) = (64usize, 64usize);
        let topo = crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());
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
        let mut src =
            NetworkStreamFrameSource::from_annex_b_receiver(rx, Arc::new(AtomicBool::new(false)));
        let frame = src
            .read_frame()
            .expect("NetworkStreamFrameSource decode must succeed")
            .expect("must yield decoded Studio BGRA frame");
        assert_eq!((frame.width, frame.height), (64, 64));
        assert!(
            frame.pixel(32, 32)[0] > 140,
            "decoded bright gray BGRA pixel"
        );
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
    fn rist_frame_source_receives_and_decodes_real_encrypted_h264_and_audio_over_udp() {
        use super::super::encoder::{Packet, PacketKind, PacketSink};
        use super::super::stream::{Endpoint, RistStreamSink, RistStreamSource, StreamTracks};

        let (w, h) = (64usize, 64usize);
        let topo = crate::media_pipeline::active_topology(false);
        let mut enc = crate::media_pipeline::h264::RealH264Encoder::new(w, h, 30, 800);
        let y = vec![190u8; w * h];
        let u = vec![128u8; (w / 2) * (h / 2)];
        let v = vec![128u8; (w / 2) * (h / 2)];
        let (encoded, _) = enc.encode_yuv420p(&topo, &y, &u, &v, 0, true);
        let avcc = enc.avcc_record();

        let pass = "studio-rist-capture-secret";
        let mut rx_cfg = crate::transport_rist::RistConfig::default();
        rx_cfg.profile = crate::transport_rist::RistProfile::Main;
        rx_cfg.encryption = crate::transport_rist::RistEncryption::Aes128;
        rx_cfg.passphrase = pass.to_string();
        rx_cfg.buffer_ms = 20;
        let rx_stream = RistStreamSource::open(
            crate::transport_rist::RistRole::Listener,
            "127.0.0.1:0".parse().unwrap(),
            None,
            rx_cfg,
        )
        .expect("open RIST stream source");
        let port = rx_stream.local_addr().unwrap().port();
        let mut frame_source = RistFrameSource::new(rx_stream);

        let ep = Endpoint::parse(&format!(
            "rist://127.0.0.1:{port}?profile=main&buffer=20&encryption=aes128"
        ))
        .unwrap();
        let mut sink = RistStreamSink::connect_with_passphrase(
            &ep,
            StreamTracks::BOTH,
            pass,
            Duration::from_secs(5),
        )
        .expect("connect RIST stream sink");

        sink.write_packet(&Packet {
            kind: PacketKind::Config,
            pts_ms: 0,
            bytes: avcc,
        })
        .unwrap();
        sink.write_packet(&Packet {
            kind: PacketKind::KeyFrame,
            pts_ms: 0,
            bytes: encoded.avcc_sample,
        })
        .unwrap();
        // 480 stereo PCM16 samples = 1920 bytes.
        let pcm = vec![0x10u8; 480 * 4];
        sink.write_packet(&Packet {
            kind: PacketKind::Audio,
            pts_ms: 0,
            bytes: pcm,
        })
        .unwrap();

        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        let mut decoded_frame = None;
        while std::time::Instant::now() < deadline {
            if let Some(frame) = frame_source.read_frame().expect("decode RIST frame") {
                decoded_frame = Some(frame);
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let frame = decoded_frame.expect("RistFrameSource must yield decoded BGRA frame");
        assert_eq!((frame.width, frame.height), (64, 64));
        assert!(
            frame.pixel(32, 32)[0] > 140,
            "decoded bright gray BGRA pixel"
        );
        let audio = frame_source
            .take_audio(100)
            .expect("take RIST audio")
            .expect("RistFrameSource must yield stereo PCM audio");
        assert_eq!(audio.channels, 2);
        assert_eq!(audio.samples.len(), 960);
    }

    #[test]
    fn register_game_capture_with_settings_honors_saved_overrides_and_fallback() {
        use crate::settings_registry::{SettingValue, SettingsRegistry};
        use std::sync::atomic::AtomicU64;

        let mut reg = SettingsRegistry::new();
        reg.set_user(
            crate::game_capture::METHOD_SETTING,
            SettingValue::Text("window".into()),
        )
        .unwrap();
        reg.set_user(
            crate::game_capture::TARGET_SETTING,
            SettingValue::Text("no-window-matches-saved-studio-target".into()),
        )
        .unwrap();
        reg.set_user(
            crate::game_capture::CURSOR_SETTING,
            SettingValue::Bool(true),
        )
        .unwrap();
        reg.set_user(
            crate::game_capture::FALLBACK_SETTING,
            SettingValue::Bool(false),
        )
        .unwrap();
        reg.set_user(
            crate::game_capture::FOLLOW_SETTING,
            SettingValue::Bool(false),
        )
        .unwrap();
        reg.set_user(crate::game_capture::POLL_SETTING, SettingValue::Int(50))
            .unwrap();

        let clock = Arc::new(AtomicU64::new(0));
        let mut sources = SourceRegistry::new();
        let err = sources
            .register_game_capture_with_settings(
                "game_capture:any_fullscreen",
                "game_capture:any_fullscreen",
                clock.clone(),
                Some(&reg),
            )
            .expect_err("fallback=false must refuse when the saved target is absent");
        assert!(
            err.contains("no-window-matches-saved-studio-target")
                || err.contains("No game or application window"),
            "unexpected error: {err}"
        );

        reg.set_user(
            crate::game_capture::FALLBACK_SETTING,
            SettingValue::Bool(true),
        )
        .unwrap();
        let note = sources
            .register_game_capture_with_settings(
                "game_capture:any_fullscreen",
                "game_capture:any_fullscreen",
                clock,
                Some(&reg),
            )
            .expect("fallback=true registers fallback source with note")
            .expect("missing window carries an honest note");
        assert!(note.contains("no window to follow"), "{note}");
        assert!(sources.contains("game_capture:any_fullscreen"));
    }
}

#[cfg(test)]
#[test]
fn web_page_refresh_survives_failure_and_recovers() {
    let path = std::env::temp_dir().join(format!("page-refresh-{}.html", std::process::id()));
    let write = |color: &str| {
        std::fs::write(&path, format!("<body style='background:{color}'></body>")).unwrap()
    };
    write("red");
    let clock = Arc::new(AtomicU64::new(0));
    let mut source = WebPageFrameSource::open(
        WebPageRequest {
            url: path.display().to_string(),
            width: 8,
            height: 8,
            refresh_ms: 1,
            ..Default::default()
        },
        clock.clone(),
    )
    .unwrap();
    let first = source.picture.clone();
    for (color, changed) in [("", false), ("blue", true)] {
        if changed {
            write(color);
        } else {
            std::fs::write(&path, b"broken").unwrap();
        }
        source.rendered_at = Instant::now() - Duration::from_secs(1);
        clock.store(42, Ordering::Relaxed);
        let frame = source.read_frame().unwrap().unwrap();
        assert_eq!(frame.pts_ms, 42);
        assert_eq!(frame.bgra, first.bgra);
        assert!(source.pending.is_some());
        let start = Instant::now();
        while source.pending.is_some() {
            assert!(start.elapsed() < Duration::from_secs(10));
            thread::sleep(Duration::from_millis(1));
            source.read_frame().unwrap();
        }
        assert_eq!(source.picture.bgra != first.bgra, changed);
    }
    let _ = std::fs::remove_file(&path);
}

#[cfg(test)]
#[test]
fn web_page_fps_controls_studio_refresh_cadence() {
    let path = std::env::temp_dir().join(format!("page-fps-cadence-{}.html", std::process::id()));
    let write = |color: &str| {
        std::fs::write(&path, format!("<body style='background:{color}'></body>")).unwrap()
    };
    write("red");
    let clock = Arc::new(AtomicU64::new(0));
    let url = path.display().to_string();

    let once = WebPageFrameSource::open(
        WebPageRequest {
            url: url.clone(),
            width: 8,
            height: 8,
            fps: 30,
            refresh_ms: 0,
            ..Default::default()
        },
        clock.clone(),
    )
    .unwrap();
    assert_eq!(once.refresh_interval(), None);

    let capped_by_refresh_ms = WebPageFrameSource::open(
        WebPageRequest {
            url: url.clone(),
            width: 8,
            height: 8,
            fps: 60,
            refresh_ms: 1_000,
            ..Default::default()
        },
        clock.clone(),
    )
    .unwrap();
    assert_eq!(
        capped_by_refresh_ms.refresh_interval(),
        Some(Duration::from_millis(1_000))
    );

    let mut slow = WebPageFrameSource::open(
        WebPageRequest {
            url: url.clone(),
            width: 8,
            height: 8,
            fps: 2,
            refresh_ms: 10,
            ..Default::default()
        },
        clock.clone(),
    )
    .unwrap();
    let mut fast = WebPageFrameSource::open(
        WebPageRequest {
            url,
            width: 8,
            height: 8,
            fps: 50,
            refresh_ms: 10,
            ..Default::default()
        },
        clock,
    )
    .unwrap();
    assert_eq!(slow.refresh_interval(), Some(Duration::from_millis(500)));
    assert_eq!(fast.refresh_interval(), Some(Duration::from_millis(20)));

    let initial_bgra = slow.picture.bgra.clone();
    assert_eq!(fast.picture.bgra, initial_bgra);

    // Update the document on disk and advance both sources by 60 ms:
    // past refresh_ms (10 ms) and fast's 50 fps interval (20 ms),
    // but well inside slow's 2 fps interval (500 ms).
    write("blue");
    let sixty_ms_ago = Instant::now() - Duration::from_millis(60);
    slow.rendered_at = sixty_ms_ago;
    fast.rendered_at = sixty_ms_ago;

    slow.read_frame().unwrap();
    fast.read_frame().unwrap();

    assert!(
        slow.pending.is_none(),
        "2 fps source must not start a refresh after only 60 ms"
    );
    assert_eq!(
        slow.picture.bgra, initial_bgra,
        "2 fps source must retain previous frame before 500 ms elapses"
    );
    assert!(
        fast.pending.is_some(),
        "50 fps source must start a refresh once 60 ms >= 20 ms"
    );

    let start = Instant::now();
    while fast.pending.is_some() {
        assert!(start.elapsed() < Duration::from_secs(10));
        thread::sleep(Duration::from_millis(1));
        fast.read_frame().unwrap();
    }
    assert_ne!(
        fast.picture.bgra, initial_bgra,
        "50 fps source must update to the new blue page"
    );

    // Now advance the slow 2 fps source past 500 ms and confirm it refreshes.
    slow.rendered_at = Instant::now() - Duration::from_millis(520);
    slow.read_frame().unwrap();
    assert!(
        slow.pending.is_some(),
        "2 fps source must refresh once 500 ms elapses"
    );
    let start = Instant::now();
    while slow.pending.is_some() {
        assert!(start.elapsed() < Duration::from_secs(10));
        thread::sleep(Duration::from_millis(1));
        slow.read_frame().unwrap();
    }
    assert_eq!(
        slow.picture.bgra, fast.picture.bgra,
        "2 fps source must converge to the updated blue page once its cadence permits"
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn multiple_web_page_sources_share_scheduler_instead_of_spawning_per_source() {
    use std::time::SystemTime;
    let suffix = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("dl-shared-web-sources-{suffix}"));
    let _ = std::fs::create_dir_all(&dir);
    let clock = Arc::new(AtomicU64::new(0));
    let mut sources = Vec::new();
    let mut paths = Vec::new();
    for idx in 0..8usize {
        let p = dir.join(format!("page-{idx}.html"));
        std::fs::write(
            &p,
            "<!DOCTYPE html><html><body style='margin:0;background:#ff0000'></body></html>",
        )
        .unwrap();
        let src = WebPageFrameSource::open(
            WebPageRequest {
                url: p.to_str().unwrap().to_owned(),
                width: 8,
                height: 8,
                fps: 60,
                refresh_ms: 10,
                max_workers: 2,
                ..Default::default()
            },
            clock.clone(),
        )
        .unwrap();
        paths.push(p);
        sources.push(src);
    }

    for p in &paths {
        std::fs::write(
            p,
            "<!DOCTYPE html><html><body style='margin:0;background:#00ff00'></body></html>",
        )
        .unwrap();
    }

    let before = crate::web_page::scheduler::stats();
    let stale = Instant::now() - Duration::from_millis(100);
    for src in &mut sources {
        src.rendered_at = stale;
        src.read_frame().unwrap();
        assert!(src.pending.is_some());
    }

    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let mut any_pending = false;
        for src in &mut sources {
            src.read_frame().unwrap();
            if src.pending.is_some() {
                any_pending = true;
            }
        }
        if !any_pending {
            break;
        }
        assert!(Instant::now() < deadline, "scheduled refreshes timed out");
        thread::sleep(Duration::from_millis(2));
    }

    let after = crate::web_page::scheduler::stats();
    assert!(
        after.completed_jobs >= before.completed_jobs + 8,
        "all 8 source refreshes must execute on the shared scheduler: before={before:?}, after={after:?}"
    );
    assert!(
        after.spawned_workers.saturating_sub(before.spawned_workers) <= 2,
        "shared scheduler with max_workers=2 must not spawn one thread per source: before={before:?}, after={after:?}"
    );
    for src in &sources {
        // Green in BGRA = [0, 255, 0, 255]
        assert_eq!(&src.picture.bgra[..4], &[0, 255, 0, 255]);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn concurrent_resource_bearing_web_page_refreshes_do_not_deadlock() {
    use std::time::SystemTime;
    let suffix = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("dl-nested-web-resources-{suffix}"));
    let _ = std::fs::create_dir_all(&dir);

    let make_bmp = |r: u8, g: u8, b: u8| -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"BM");
        out.extend_from_slice(&58u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&54u32.to_le_bytes());
        out.extend_from_slice(&40u32.to_le_bytes());
        out.extend_from_slice(&1i32.to_le_bytes());
        out.extend_from_slice(&1i32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&24u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&2835i32.to_le_bytes());
        out.extend_from_slice(&2835i32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&[b, g, r, 0]);
        out
    };

    std::fs::write(dir.join("imported.css"), "body { margin: 0; padding: 0; }").unwrap();
    std::fs::write(
        dir.join("theme.css"),
        "@import \"imported.css\"; html, body { background: #ff0000; }",
    )
    .unwrap();
    std::fs::write(
        dir.join("layout.css"),
        ".row { display: flex; } .bg { width: 16px; height: 16px; background-image: url(\"bg.bmp\"); }",
    )
    .unwrap();
    std::fs::write(dir.join("icon1.bmp"), make_bmp(255, 0, 0)).unwrap();
    std::fs::write(dir.join("icon2.bmp"), make_bmp(0, 255, 0)).unwrap();
    std::fs::write(dir.join("bg.bmp"), make_bmp(0, 0, 255)).unwrap();
    std::fs::write(
        dir.join("child.css"),
        "html, body { margin: 0; background: #ffff00; }",
    )
    .unwrap();
    std::fs::write(
        dir.join("frame.html"),
        "<!DOCTYPE html><html><head><link rel=\"stylesheet\" href=\"child.css\"></head>\
         <body><img src=\"icon1.bmp\" width=\"8\" height=\"8\"><img src=\"icon2.bmp\" width=\"8\" height=\"8\"></body></html>",
    )
    .unwrap();

    let clock = Arc::new(AtomicU64::new(0));
    let mut sources = Vec::new();
    for idx in 0..6usize {
        let p = dir.join(format!("rich-{idx}.html"));
        std::fs::write(
            &p,
            "<!DOCTYPE html><html><head>\
             <link rel=\"stylesheet\" href=\"theme.css\">\
             <link rel=\"stylesheet\" href=\"layout.css\">\
             </head><body><div class=\"row\">\
             <img src=\"icon1.bmp\" width=\"16\" height=\"16\">\
             <img src=\"icon2.bmp\" width=\"16\" height=\"16\">\
             <div class=\"bg\"></div>\
             <iframe src=\"frame.html\" width=\"16\" height=\"16\"></iframe>\
             </div></body></html>",
        )
        .unwrap();
        let src = WebPageFrameSource::open(
            WebPageRequest {
                url: p.to_str().unwrap().to_owned(),
                width: 64,
                height: 16,
                fps: 60,
                refresh_ms: 10,
                transparent: false,
                max_workers: 2,
                ..Default::default()
            },
            clock.clone(),
        )
        .unwrap();
        sources.push(src);
    }

    // Mutate external stylesheet & bitmap resources and trigger multiple rounds of
    // concurrent background refreshes where every refresh calls nested run_batch
    // for stylesheets, @import, images, background-image, and iframe subdocuments.
    for round in 0..3u8 {
        let (r, g, b) = match round {
            0 => (0u8, 255u8, 0u8),
            1 => (0u8, 0u8, 255u8),
            _ => (255u8, 0u8, 255u8),
        };
        std::fs::write(
            dir.join("theme.css"),
            format!(
                "@import \"imported.css\"; html, body {{ background: #{r:02x}{g:02x}{b:02x}; }}"
            ),
        )
        .unwrap();
        std::fs::write(dir.join("icon1.bmp"), make_bmp(r, g, b)).unwrap();
        std::fs::write(dir.join("bg.bmp"), make_bmp(r, g, b)).unwrap();

        let stale = Instant::now() - Duration::from_millis(100);
        for src in &mut sources {
            src.rendered_at = stale;
            src.read_frame().unwrap();
            assert!(src.pending.is_some());
        }

        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let mut any_pending = false;
            for src in &mut sources {
                src.read_frame().unwrap();
                if src.pending.is_some() {
                    any_pending = true;
                }
            }
            if !any_pending {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "concurrent resource-bearing refreshes deadlocked or timed out on round {round}"
            );
            thread::sleep(Duration::from_millis(2));
        }

        for src in &sources {
            // Pixel (4, 4) sits inside icon1.bmp (BGRA = [b, g, r, 255])
            let off = (4 * 64 + 4) * 4;
            assert_eq!(
                &src.picture.bgra[off..off + 4],
                &[b, g, r, 255],
                "round {round}: icon1 external bitmap must render after concurrent refresh"
            );
            // Pixel (36, 4) sits inside .bg background-image (BGRA = [b, g, r, 255])
            let bg_off = (4 * 64 + 36) * 4;
            assert_eq!(
                &src.picture.bgra[bg_off..bg_off + 4],
                &[b, g, r, 255],
                "round {round}: external CSS background-image must render after concurrent refresh"
            );
        }
    }

    // Verify helper panic inside run_batch propagates cleanly instead of deadlocking.
    let panic_res = std::panic::catch_unwind(|| {
        crate::web_page::scheduler::run_batch(Some(2), vec![0usize, 1, 2, 3], |i| {
            if i == 1 {
                panic!("synthetic batch item failure");
            }
            i * 2
        })
    });
    assert!(
        panic_res.is_err(),
        "helper panic must propagate without deadlocking run_batch"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
