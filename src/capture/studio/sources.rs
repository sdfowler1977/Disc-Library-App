//! Where Studio-mode layers get their pixels.
//!
//! A layer names a source kind and an id; the engine resolves that name
//! through a registry of [`FrameSource`] objects. The trait is the injection
//! seam: hardware sources (cameras, SDI, screen grabs) implement it against
//! the OS FFI, while [`MockFrameSource`] replays a prepared frame list so the
//! whole compositor is testable without a camera, a capture card or a
//! display.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    mpsc::{self, Receiver},
    Arc,
};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use disc_library::render_delay_filter::{RenderDelayBuffer, RenderDelayReport, RenderDelaySpec};
use disc_library::source_scroll_filter::{ScrollEngine, ScrollReport, ScrollSpec};
use disc_os_ffi::capture_devices::{
    self as devices, list_cameras, probe_sdi_devices, CaptureRect, DeviceKind, MonitorInfo,
    SdiDevice, WindowInfo,
};

use super::super::frame::{Frame, R};
use super::super::upscale;
use super::browser_engine::BrowserDocument;
use super::encoder::PacketKind;
use super::recorder::DisplaySource;
use super::stream::{RistStreamSource, SrtStreamSource};
use crate::media_pipeline::color::yuv420p_to_rgb24;
use crate::media_pipeline::h264::BaselineH264Decoder;
use crate::web_page::{PageAudio, WebPageRequest};

static NEXT_STUDIO_BUDGET_ID: AtomicU64 = AtomicU64::new(1);

/// RAII R16 shared memory-budget reservation guard for Studio sources
/// (`ImageFrameSource`, `BrowserFrameSource`, `GameCaptureSource`, and
/// transient HTTP/image decode buffers). Automatically releases its ledger
/// entry on drop or resize failure.
struct StudioBudgetGuard {
    name: String,
    bytes: u64,
}

impl StudioBudgetGuard {
    fn reserve(kind: &str, bytes: u64) -> R<Self> {
        let id = NEXT_STUDIO_BUDGET_ID.fetch_add(1, Ordering::Relaxed);
        let name = format!("studio_source:{kind}:{id}");
        if bytes > 0 {
            crate::memory_budget::load_shared(&name, bytes, 0).map_err(|fail| {
                format!(
                    "R16 memory budget refused {kind} allocation of {bytes} bytes (ceiling={} bytes, resident={} bytes)",
                    fail.ceiling, fail.resident
                )
            })?;
        }
        Ok(Self { name, bytes })
    }

    fn resize(&mut self, new_bytes: u64) -> R<()> {
        if new_bytes == self.bytes {
            return Ok(());
        }
        if new_bytes == 0 {
            if self.bytes > 0 {
                let _ = crate::memory_budget::unload_shared(&self.name);
                self.bytes = 0;
            }
            return Ok(());
        }
        let res = if self.bytes == 0 {
            crate::memory_budget::load_shared(&self.name, new_bytes, 0)
        } else {
            crate::memory_budget::resize_shared(&self.name, new_bytes, 0)
        };
        res.map_err(|fail| {
            format!(
                "R16 memory budget refused resize of '{}' to {new_bytes} bytes (ceiling={} bytes, resident={} bytes)",
                self.name, fail.ceiling, fail.resident
            )
        })?;
        self.bytes = new_bytes;
        Ok(())
    }
}

impl Drop for StudioBudgetGuard {
    fn drop(&mut self) {
        if self.bytes > 0 {
            let _ = crate::memory_budget::unload_shared(&self.name);
            self.bytes = 0;
        }
    }
}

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
    fn take_audio_since(&mut self, _start_ms: u64, end_ms: u64) -> R<Option<super::super::analysis::AudioChunk>> {
        self.take_audio(end_ms)
    }

    fn take_audio(&mut self, _pts_ms: u64) -> R<Option<super::super::analysis::AudioChunk>> { Ok(None) }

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

    /// Give this source's picture a scroll.
    ///
    /// A source that cannot scroll answers false and keeps the behaviour it
    /// had.
    fn set_scroll(&mut self, _spec: &ScrollSpec) -> bool {
        false
    }

    /// Take this source's picture back to its start, keeping the scroll it
    /// carries.
    ///
    /// A source that cannot reset answers false and keeps the position it
    /// had.
    fn reset_scroll(&mut self) -> bool {
        false
    }

    /// What this source's scroll is doing right now.
    ///
    /// A source that carries no scroll answers nothing.
    fn scroll_report(&self, _source: &str) -> Option<ScrollReport> {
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
    delay_policy: Option<std::sync::Arc<crate::private_data_redaction::Policy>>,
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
            delay_policy: None,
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
        // A newly protected desktop window may have moved since capture.
        // Never replay an older unprotected picture across a policy change.
        let policy = crate::private_data_redaction::live()?;
        if policy.enabled && self.delay_policy.as_ref().is_none_or(|old| !std::sync::Arc::ptr_eq(old, &policy)) {
            self.buffer.clear();
            self.clear_last_released();
        }
        self.delay_policy = Some(policy);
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

    fn take_audio_since(&mut self, start_ms: u64, end_ms: u64) -> R<Option<super::super::analysis::AudioChunk>> {
        self.inner.take_audio_since(start_ms, end_ms)
    }

    fn take_audio(&mut self, pts_ms: u64) -> R<Option<super::super::analysis::AudioChunk>> {
        self.inner.take_audio(pts_ms)
    }
}

/// A source whose picture is moved across the screen over time.
///
/// The scroll is a displacement integrated from the timeline's own
/// presentation times, so the preview, the recording and every streaming
/// output all show the same picture at the same moment: a given timeline
/// always produces the same displacement, whatever the frame rate or which
/// output asks for it. Changing a speed, pausing or resuming never restarts
/// the picture; only an explicit reset takes it back to its start.
///
/// The wrapper sits outside the delay wrapper, so a source that is held back
/// and scrolled scrolls the picture it holds, last.
pub struct ScrollingFrameSource {
    inner: Box<dyn FrameSource>,
    engine: ScrollEngine,
}

impl ScrollingFrameSource {
    /// Wrap a source so its picture can be scrolled.
    pub fn new(inner: Box<dyn FrameSource>) -> Self {
        Self {
            inner,
            engine: ScrollEngine::new(),
        }
    }
}

impl FrameSource for ScrollingFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        self.inner.read_frame()
    }

    fn set_render_delay(&mut self, spec: &RenderDelaySpec) -> bool {
        self.inner.set_render_delay(spec)
    }

    fn render_delay_report(&self, source: &str) -> Option<RenderDelayReport> {
        self.inner.render_delay_report(source)
    }

    fn read_frame_at(&mut self, pts_ms: u64) -> R<Option<Frame>> {
        let mut frame = match self.inner.read_frame_at(pts_ms)? {
            Some(frame) => frame,
            None => return Ok(None),
        };
        // Carry the picture forward by the time the timeline has moved since
        // the last picture. The first sight of a timeline only records where
        // the clock stands, so a source that comes on air never jumps.
        self.engine.advance(pts_ms);
        let Some(spec) = self.engine.spec() else {
            return Ok(Some(frame));
        };
        if !spec.enabled {
            return Ok(Some(frame));
        }
        frame.bgra = disc_library::source_scroll_filter::scroll_pixels(
            &frame.bgra,
            frame.width,
            frame.height,
            &spec,
            self.engine.offset(),
        );
        Ok(Some(frame))
    }

    fn set_scroll(&mut self, spec: &ScrollSpec) -> bool {
        // A scroll the source cannot carry is refused, and the scroll the
        // source already carries is kept.
        self.engine.set_spec(*spec).is_ok()
    }

    fn reset_scroll(&mut self) -> bool {
        self.engine.reset();
        true
    }

    fn scroll_report(&self, source: &str) -> Option<ScrollReport> {
        // A source that is not scrolling is not listed: the report names the
        // sources whose pictures are moving.
        if !self.engine.spec().is_some_and(|spec| spec.enabled) {
            return None;
        }
        self.engine.report(source)
    }

    fn take_audio_since(&mut self, start_ms: u64, end_ms: u64) -> R<Option<super::super::analysis::AudioChunk>> {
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
        Ok(Some(Frame::solid(self.color, self.width, self.height, self.pts_ms)))
    }
}

/// Fold one page's sound to the stereo 48 kHz PCM the studio mixer carries:
/// a page's sound must never stall the mix on a rate the studio does not hold.
fn stereo_48k_pcm(audio: &PageAudio) -> Vec<i16> {
    let channels = audio.channels;
    if channels == 0 || audio.sample_rate == 0 { return Vec::new(); }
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
                    let sei_triplets = crate::captions_operation::extract_length_prefixed_sei_triplets(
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

/// One decoded frame inside an [`ImageFrameSource`] (1 frame for static images,
/// multiple timed frames for animated GIFs).
#[derive(Clone)]
struct DecodedImageFrame {
    frame: Frame,
    delay_ms: u64,
}

/// A static, animated (GIF), or file-watched image source (PNG, JPEG, GIF,
/// BMP, TGA, or PPM) preserving alpha transparency for Studio layer
/// compositing. Enforces the shared R16 `memory_budget` BEFORE reading full
/// file payloads or allocating decoded BGRA framebuffers, and releases its
/// reservation automatically on reload or drop.
pub struct ImageFrameSource {
    path: PathBuf,
    reload_on_change: bool,
    last_stamp: Option<(u64, Option<SystemTime>)>,
    frames: Vec<DecodedImageFrame>,
    anim_index: usize,
    anim_elapsed_ms: u64,
    pts_ms: u64,
    budget: StudioBudgetGuard,
}

impl ImageFrameSource {
    pub fn open(path: &Path) -> R<Self> {
        let mut src = Self {
            path: path.to_path_buf(),
            reload_on_change: true,
            last_stamp: None,
            frames: Vec::new(),
            anim_index: 0,
            anim_elapsed_ms: 0,
            pts_ms: 0,
            budget: StudioBudgetGuard::reserve("image", 0)?,
        };
        src.load_now()?;
        Ok(src)
    }

    pub fn with_reload_on_change(mut self, reload: bool) -> Self {
        self.reload_on_change = reload;
        self
    }

    pub fn frame_count(&self) -> usize {
        self.frames.len()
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
        // Peek file size + image header dimensions BEFORE reading the file or
        // allocating any BGRA pixel buffer so R16 ceilings are enforced up front.
        let (file_bytes, est_w, est_h) = peek_image_dimensions(&self.path)?;
        let fb_bytes = u64::from(est_w)
            .checked_mul(u64::from(est_h))
            .and_then(|px| px.checked_mul(4))
            .ok_or("image dimensions overflow BGRA buffer size")?;
        let peak_bytes = file_bytes.saturating_add(fb_bytes);
        // Reserve full peak (raw file + decoded BGRA) before reading from disk.
        let _read_guard = StudioBudgetGuard::reserve("image_decode", peak_bytes)?;

        let raw = fs::read(&self.path)
            .map_err(|e| format!("image source '{}': {e}", self.path.display()))?;
        let decoded_frames = decode_studio_image_frames(&raw)?;
        let total_resident: u64 = decoded_frames
            .iter()
            .map(|(w, h, _)| u64::from(*w) * u64::from(*h) * 4)
            .sum();
        drop(_read_guard);
        self.budget.resize(total_resident)?;

        let mut built = Vec::with_capacity(decoded_frames.len());
        for (w, h, (bgra, delay_ms)) in decoded_frames {
            built.push(DecodedImageFrame {
                frame: Frame::from_bgra(w, h, self.pts_ms, bgra)?,
                delay_ms,
            });
        }
        self.last_stamp = self.current_stamp();
        self.frames = built;
        self.anim_index = 0;
        self.anim_elapsed_ms = 0;
        Ok(())
    }
}

/// Image slideshow source cycling through a list of image files or a directory
/// with configurable per-slide dwell time while keeping ONLY the currently
/// displayed image resident in the shared R16 memory budget.
pub struct ImageSlideshowSource {
    paths: Vec<PathBuf>,
    dwell_ms: u64,
    loop_playback: bool,
    current_idx: usize,
    slide_elapsed_ms: u64,
    active: Option<ImageFrameSource>,
    pts_ms: u64,
}

impl ImageSlideshowSource {
    pub fn from_paths(paths: Vec<PathBuf>, dwell_ms: u64, loop_playback: bool) -> R<Self> {
        if paths.is_empty() {
            return Err("image slideshow requires at least one image path".into());
        }
        let first = ImageFrameSource::open(&paths[0])?;
        Ok(Self {
            paths,
            dwell_ms: dwell_ms.max(100),
            loop_playback,
            current_idx: 0,
            slide_elapsed_ms: 0,
            active: Some(first),
            pts_ms: 0,
        })
    }

    pub fn from_directory(dir: &Path, dwell_ms: u64, loop_playback: bool) -> R<Self> {
        let mut paths = Vec::new();
        for entry in fs::read_dir(dir)
            .map_err(|e| format!("slideshow folder '{}': {e}", dir.display()))?
        {
            let Ok(entry) = entry else { continue };
            let p = entry.path();
            if p.is_file() {
                if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                    if matches!(
                        ext.to_ascii_lowercase().as_str(),
                        "png" | "jpg" | "jpeg" | "gif" | "bmp" | "tga" | "ppm"
                    ) {
                        paths.push(p);
                    }
                }
            }
        }
        paths.sort();
        Self::from_paths(paths, dwell_ms, loop_playback)
    }

    pub fn current_slide_index(&self) -> usize {
        self.current_idx
    }
}

impl FrameSource for ImageSlideshowSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        if self.slide_elapsed_ms >= self.dwell_ms && self.paths.len() > 1 {
            self.slide_elapsed_ms = 0;
            let next = if self.current_idx + 1 < self.paths.len() {
                Some(self.current_idx + 1)
            } else if self.loop_playback {
                Some(0)
            } else {
                None
            };
            if let Some(ni) = next {
                // Unload previous slide from R16 budget before loading next.
                self.active = None;
                self.active = Some(ImageFrameSource::open(&self.paths[ni])?);
                self.current_idx = ni;
            }
        }
        self.slide_elapsed_ms = self.slide_elapsed_ms.saturating_add(33);
        let Some(active) = self.active.as_mut() else {
            return Ok(None);
        };
        let mut frame = match active.read_frame()? {
            Some(f) => f,
            None => return Ok(None),
        };
        frame.pts_ms = self.pts_ms;
        self.pts_ms = self.pts_ms.saturating_add(33);
        Ok(Some(frame))
    }
}

/// Peek image file byte size and `(width, height)` from minimal header bytes on
/// disk WITHOUT loading the whole image into RAM (enforces R16 budget first).
fn peek_image_dimensions(path: &Path) -> R<(u64, u32, u32)> {
    let meta = fs::metadata(path)
        .map_err(|e| format!("image metadata '{}': {e}", path.display()))?;
    let file_len = meta.len();
    if file_len < 7 {
        return Err(format!("image source '{}' is too small", path.display()));
    }
    let mut f = File::open(path)
        .map_err(|e| format!("open image '{}': {e}", path.display()))?;
    let mut hdr = vec![0u8; (file_len as usize).min(4096)];
    let n = f.read(&mut hdr).map_err(|e| e.to_string())?;
    hdr.truncate(n);

    if let Some((w, h)) = peek_dimensions_from_bytes(&hdr) {
        return Ok((file_len, w, h));
    }
    // JPEG SOF marker may sit beyond the first 4 KiB (after EXIF/ICC APP markers):
    // walk marker lengths on disk without buffering the file.
    if hdr.len() >= 2 && hdr[0] == 0xFF && hdr[1] == 0xD8 {
        f.seek(SeekFrom::Start(2)).map_err(|e| e.to_string())?;
        let mut scanned = 2u64;
        let mut m = [0u8; 2];
        while scanned + 4 <= file_len {
            if f.read_exact(&mut m).is_err() {
                break;
            }
            scanned += 2;
            while m[0] != 0xFF {
                m[0] = m[1];
                let mut b = [0u8; 1];
                if f.read_exact(&mut b).is_err() {
                    return Err("JPEG missing SOF dimension header".into());
                }
                m[1] = b[0];
                scanned += 1;
            }
            let marker = m[1];
            if marker == 0xD9 || marker == 0xDA {
                break;
            }
            if marker == 0x00 || (0xD0..=0xD8).contains(&marker) {
                continue;
            }
            let mut lb = [0u8; 2];
            if f.read_exact(&mut lb).is_err() {
                break;
            }
            let seg_len = u16::from_be_bytes(lb) as u64;
            if seg_len < 2 {
                break;
            }
            if matches!(marker, 0xC0 | 0xC1 | 0xC2) && seg_len >= 7 {
                let mut sof = [0u8; 5];
                f.read_exact(&mut sof).map_err(|e| e.to_string())?;
                let h = u32::from(u16::from_be_bytes([sof[1], sof[2]]));
                let w = u32::from(u16::from_be_bytes([sof[3], sof[4]]));
                if w > 0 && h > 0 {
                    return Ok((file_len, w, h));
                }
            }
            let skip = (seg_len - 2) as i64;
            if f.seek(SeekFrom::Current(skip)).is_err() {
                break;
            }
            scanned = scanned.saturating_add(seg_len);
        }
        return Err("JPEG missing SOF dimension header".into());
    }
    Err("image source supports PNG, JPEG, GIF, BMP, TGA, and PPM files".into())
}

fn peek_dimensions_from_bytes(bytes: &[u8]) -> Option<(u32, u32)> {
    // PNG IHDR
    if bytes.len() >= 24 && bytes.starts_with(b"\x89PNG\r\n\x1a\n") && &bytes[12..16] == b"IHDR" {
        let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        return (w > 0 && h > 0).then_some((w, h));
    }
    // GIF87a / GIF89a Logical Screen Descriptor
    if bytes.len() >= 10 && (&bytes[0..6] == b"GIF87a" || &bytes[0..6] == b"GIF89a") {
        let w = u32::from(u16::from_le_bytes([bytes[6], bytes[7]]));
        let h = u32::from(u16::from_le_bytes([bytes[8], bytes[9]]));
        return (w > 0 && h > 0).then_some((w, h));
    }
    // BMP DIB header
    if bytes.len() >= 26 && &bytes[0..2] == b"BM" {
        let w = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
        let h = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]).unsigned_abs();
        return (w > 0 && h > 0).then_some((w as u32, h));
    }
    // PPM P6 / P3
    if bytes.len() >= 7 && (&bytes[0..2] == b"P6" || &bytes[0..2] == b"P3") {
        let mut i = 2usize;
        let next_tok = |pos: &mut usize| -> Option<u32> {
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
            let s = *pos;
            while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() && bytes[*pos] != b'#' {
                *pos += 1;
            }
            std::str::from_utf8(&bytes[s..*pos]).ok()?.parse().ok()
        };
        let w = next_tok(&mut i)?;
        let h = next_tok(&mut i)?;
        return (w > 0 && h > 0).then_some((w, h));
    }
    // JPEG SOF0/SOF1/SOF2 within buffer
    if bytes.len() >= 11 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        let mut p = 2usize;
        while p + 4 <= bytes.len() {
            if bytes[p] != 0xFF {
                p += 1;
                continue;
            }
            while p < bytes.len() && bytes[p] == 0xFF {
                p += 1;
            }
            if p >= bytes.len() {
                break;
            }
            let marker = bytes[p];
            p += 1;
            if marker == 0xD9 || marker == 0xDA {
                break;
            }
            if (0xD0..=0xD8).contains(&marker) {
                continue;
            }
            if p + 2 > bytes.len() {
                break;
            }
            let seg_len = u16::from_be_bytes([bytes[p], bytes[p + 1]]) as usize;
            if seg_len < 2 || p + seg_len > bytes.len() {
                break;
            }
            if matches!(marker, 0xC0 | 0xC1 | 0xC2) && seg_len >= 7 {
                let h = u32::from(u16::from_be_bytes([bytes[p + 3], bytes[p + 4]]));
                let w = u32::from(u16::from_be_bytes([bytes[p + 5], bytes[p + 6]]));
                if w > 0 && h > 0 {
                    return Some((w, h));
                }
            }
            p += seg_len;
        }
    }
    // TGA header (types 2, 3, 10, 11; 24/32/8-bit)
    if bytes.len() >= 18
        && bytes[1] == 0
        && matches!(bytes[2], 2 | 3 | 10 | 11)
        && matches!(bytes[16], 8 | 24 | 32)
    {
        let w = u32::from(u16::from_le_bytes([bytes[12], bytes[13]]));
        let h = u32::from(u16::from_le_bytes([bytes[14], bytes[15]]));
        if w > 0 && h > 0 && w <= 16_384 && h <= 16_384 {
            return Some((w, h));
        }
    }
    None
}

/// R16-budgeted single-frame image decoder used by `<img src>` in
/// `browser_engine.rs` and single-frame callers.
pub(super) fn decode_studio_image_to_bgra_budgeted(bytes: &[u8]) -> R<(u32, u32, Vec<u8>)> {
    let (w, h) = peek_dimensions_from_bytes(bytes)
        .ok_or("image source supports PNG, JPEG, GIF, BMP, TGA, and PPM files")?;
    let need = u64::from(w)
        .checked_mul(u64::from(h))
        .and_then(|px| px.checked_mul(4))
        .ok_or("image dimensions overflow")?;
    let _guard = StudioBudgetGuard::reserve("image_inline", need)?;
    let frames = decode_studio_image_frames(bytes)?;
    let (fw, fh, (bgra, _)) = frames
        .into_iter()
        .next()
        .ok_or("image decoded zero frames")?;
    Ok((fw, fh, bgra))
}

/// Pure-Rust multi-format image decoder for Studio `ImageFrameSource`
/// supporting PNG, baseline JPEG, animated GIF87a/GIF89a, BMP, TGA, and PPM.
fn decode_studio_image_frames(bytes: &[u8]) -> R<Vec<(u32, u32, (Vec<u8>, u64))>> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        let (w, h, bgra) = decode_png_to_bgra(bytes)?;
        return Ok(vec![(w, h, (bgra, 33))]);
    }
    if bytes.len() >= 10 && (&bytes[0..6] == b"GIF87a" || &bytes[0..6] == b"GIF89a") {
        return decode_gif_to_bgra_frames(bytes);
    }
    if bytes.len() >= 4 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        let (w, h, bgra) = decode_baseline_jpeg_to_bgra(bytes)?;
        return Ok(vec![(w, h, (bgra, 33))]);
    }
    if bytes.len() >= 54 && &bytes[0..2] == b"BM" {
        let (w, h, bgra) = decode_bmp_to_bgra(bytes)?;
        return Ok(vec![(w, h, (bgra, 33))]);
    }
    if bytes.len() >= 7 && (&bytes[0..2] == b"P6" || &bytes[0..2] == b"P3") {
        let (w, h, bgra) = decode_ppm_to_bgra(bytes)?;
        return Ok(vec![(w, h, (bgra, 33))]);
    }
    if bytes.len() >= 18
        && bytes[1] == 0
        && matches!(bytes[2], 2 | 3 | 10 | 11)
        && matches!(bytes[16], 8 | 24 | 32)
    {
        let (w, h, bgra) = decode_tga_to_bgra(bytes)?;
        return Ok(vec![(w, h, (bgra, 33))]);
    }
    Err("image source supports PNG, JPEG, GIF, BMP, TGA, and PPM files".into())
}

/// Pure-Rust TGA (uncompressed type 2/3 & RLE type 10/11; 8/24/32-bit) decoder.
fn decode_tga_to_bgra(bytes: &[u8]) -> R<(u32, u32, Vec<u8>)> {
    let id_len = usize::from(bytes[0]);
    let img_type = bytes[2];
    let w = usize::from(u16::from_le_bytes([bytes[12], bytes[13]]));
    let h = usize::from(u16::from_le_bytes([bytes[14], bytes[15]]));
    let bpp = usize::from(bytes[16]);
    let desc = bytes[17];
    if w == 0 || h == 0 {
        return Err("TGA has zero dimensions".into());
    }
    let bytes_per_px = bpp / 8;
    let top_down = (desc & 0x20) != 0;
    let mut pos = 18 + id_len;
    if pos > bytes.len() {
        return Err("TGA header truncated".into());
    }
    let total_px = w.checked_mul(h).ok_or("TGA dimensions overflow")?;
    let mut raw_px = Vec::with_capacity(total_px * 4);
    let read_px = |p: &mut usize| -> R<[u8; 4]> {
        if *p + bytes_per_px > bytes.len() {
            return Err("TGA pixel payload truncated".into());
        }
        let px = match bytes_per_px {
            1 => {
                let g = bytes[*p];
                [g, g, g, 255]
            }
            3 => [bytes[*p], bytes[*p + 1], bytes[*p + 2], 255],
            4 => [bytes[*p], bytes[*p + 1], bytes[*p + 2], bytes[*p + 3]],
            _ => return Err("TGA unsupported bit depth".into()),
        };
        *p += bytes_per_px;
        Ok(px)
    };
    if img_type == 10 || img_type == 11 {
        while raw_px.len() / 4 < total_px {
            let hdr = *bytes.get(pos).ok_or("TGA RLE packet truncated")?;
            pos += 1;
            let count = usize::from(hdr & 0x7F) + 1;
            if (hdr & 0x80) != 0 {
                let px = read_px(&mut pos)?;
                for _ in 0..count {
                    if raw_px.len() / 4 >= total_px {
                        break;
                    }
                    raw_px.extend_from_slice(&px);
                }
            } else {
                for _ in 0..count {
                    if raw_px.len() / 4 >= total_px {
                        break;
                    }
                    let px = read_px(&mut pos)?;
                    raw_px.extend_from_slice(&px);
                }
            }
        }
    } else {
        for _ in 0..total_px {
            raw_px.extend_from_slice(&read_px(&mut pos)?);
        }
    }
    if top_down {
        Ok((w as u32, h as u32, raw_px))
    } else {
        let mut flipped = vec![0u8; total_px * 4];
        for y in 0..h {
            let src_y = h - 1 - y;
            flipped[y * w * 4..(y + 1) * w * 4]
                .copy_from_slice(&raw_px[src_y * w * 4..(src_y + 1) * w * 4]);
        }
        Ok((w as u32, h as u32, flipped))
    }
}

/// Pure-Rust GIF87a / GIF89a decoder supporting global/local color tables,
/// LZW variable-code expansion, transparency index, graphic-control per-frame
/// delays, disposal methods, and full multi-frame animations.
fn decode_gif_to_bgra_frames(bytes: &[u8]) -> R<Vec<(u32, u32, (Vec<u8>, u64))>> {
    if bytes.len() < 13 {
        return Err("GIF header truncated".into());
    }
    let sw = usize::from(u16::from_le_bytes([bytes[6], bytes[7]]));
    let sh = usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
    if sw == 0 || sh == 0 {
        return Err("GIF has zero dimensions".into());
    }
    let packed = bytes[10];
    let has_gct = (packed & 0x80) != 0;
    let gct_len = if has_gct { 1usize << ((packed & 0x07) + 1) } else { 0 };
    let mut pos = 13usize;
    let mut gct: Vec<[u8; 3]> = Vec::with_capacity(gct_len);
    if has_gct {
        if pos + gct_len * 3 > bytes.len() {
            return Err("GIF global color table truncated".into());
        }
        for i in 0..gct_len {
            gct.push([bytes[pos + i * 3], bytes[pos + i * 3 + 1], bytes[pos + i * 3 + 2]]);
        }
        pos += gct_len * 3;
    }

    let mut canvas = vec![0u8; sw * sh * 4];
    let mut out_frames = Vec::new();
    let mut delay_ms = 100u64;
    let mut trans_idx: Option<u8> = None;
    let mut disposal = 0u8;

    let read_subblocks = |pos: &mut usize| -> Vec<u8> {
        let mut data = Vec::new();
        while *pos < bytes.len() {
            let len = usize::from(bytes[*pos]);
            *pos += 1;
            if len == 0 {
                break;
            }
            let end = (*pos + len).min(bytes.len());
            data.extend_from_slice(&bytes[*pos..end]);
            *pos = end;
        }
        data
    };

    while pos < bytes.len() {
        let intro = bytes[pos];
        pos += 1;
        match intro {
            0x3B => break, // GIF Trailer
            0x21 => {
                if pos >= bytes.len() {
                    break;
                }
                let label = bytes[pos];
                pos += 1;
                let sub = read_subblocks(&mut pos);
                if label == 0xF9 && sub.len() >= 4 {
                    disposal = (sub[0] >> 2) & 0x07;
                    let has_trans = (sub[0] & 0x01) != 0;
                    let cs = u64::from(u16::from_le_bytes([sub[1], sub[2]]));
                    delay_ms = if cs == 0 { 100 } else { (cs * 10).max(20) };
                    trans_idx = has_trans.then_some(sub[3]);
                }
            }
            0x2C => {
                if pos + 9 > bytes.len() {
                    return Err("GIF image descriptor truncated".into());
                }
                let left = usize::from(u16::from_le_bytes([bytes[pos], bytes[pos + 1]]));
                let top = usize::from(u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]));
                let iw = usize::from(u16::from_le_bytes([bytes[pos + 4], bytes[pos + 5]]));
                let ih = usize::from(u16::from_le_bytes([bytes[pos + 6], bytes[pos + 7]]));
                let lpacked = bytes[pos + 8];
                pos += 9;
                let has_lct = (lpacked & 0x80) != 0;
                let interlaced = (lpacked & 0x40) != 0;
                let lct = if has_lct {
                    let count = 1usize << ((lpacked & 0x07) + 1);
                    if pos + count * 3 > bytes.len() {
                        return Err("GIF local color table truncated".into());
                    }
                    let mut pal = Vec::with_capacity(count);
                    for i in 0..count {
                        pal.push([bytes[pos + i * 3], bytes[pos + i * 3 + 1], bytes[pos + i * 3 + 2]]);
                    }
                    pos += count * 3;
                    pal
                } else {
                    gct.clone()
                };
                if pos >= bytes.len() {
                    return Err("GIF missing LZW min code size".into());
                }
                let min_code_size = bytes[pos];
                pos += 1;
                let lzw_stream = read_subblocks(&mut pos);
                let indices = gif_lzw_decode(min_code_size, &lzw_stream, iw * ih)?;
                let prev_canvas = (disposal == 3).then(|| canvas.clone());

                let mut src_row = 0usize;
                let map_row = |r: usize| -> usize {
                    if !interlaced {
                        return r;
                    }
                    let mut acc = 0usize;
                    for (start, step) in [(0usize, 8usize), (4, 8), (2, 4), (1, 2)] {
                        let count = if ih > start { (ih - 1 - start) / step + 1 } else { 0 };
                        if r < acc + count {
                            return start + (r - acc) * step;
                        }
                        acc += count;
                    }
                    r.min(ih.saturating_sub(1))
                };
                for y in 0..ih {
                    let dy = top + map_row(src_row);
                    src_row += 1;
                    if dy >= sh {
                        continue;
                    }
                    for x in 0..iw {
                        let dx = left + x;
                        if dx >= sw {
                            continue;
                        }
                        let ci = indices[y * iw + x];
                        if trans_idx == Some(ci) {
                            continue;
                        }
                        let rgb = lct.get(usize::from(ci)).copied().unwrap_or([0, 0, 0]);
                        let dst = (dy * sw + dx) * 4;
                        canvas[dst] = rgb[2];
                        canvas[dst + 1] = rgb[1];
                        canvas[dst + 2] = rgb[0];
                        canvas[dst + 3] = 255;
                    }
                }
                out_frames.push((sw as u32, sh as u32, (canvas.clone(), delay_ms)));
                match disposal {
                    2 => {
                        for y in top..(top + ih).min(sh) {
                            for x in left..(left + iw).min(sw) {
                                let dst = (y * sw + x) * 4;
                                canvas[dst..dst + 4].fill(0);
                            }
                        }
                    }
                    3 => {
                        if let Some(prev) = prev_canvas {
                            canvas = prev;
                        }
                    }
                    _ => {}
                }
                delay_ms = 100;
                trans_idx = None;
                disposal = 0;
            }
            _ => break,
        }
    }
    if out_frames.is_empty() {
        return Err("GIF contained no image frames".into());
    }
    Ok(out_frames)
}

fn gif_lzw_decode(min_code_size: u8, data: &[u8], expected: usize) -> R<Vec<u8>> {
    if min_code_size < 2 || min_code_size > 11 {
        return Err("GIF invalid LZW minimum code size".into());
    }
    let clear = 1u16 << min_code_size;
    let eoi = clear + 1;
    let mut code_size = u32::from(min_code_size) + 1;
    let mut dict: Vec<Vec<u8>> = (0..clear).map(|i| vec![i as u8]).collect();
    dict.push(Vec::new()); // clear
    dict.push(Vec::new()); // eoi

    let mut bit_pos = 0usize;
    let read_code = |bit_pos: &mut usize, cs: u32| -> Option<u16> {
        if *bit_pos + cs as usize > data.len() * 8 {
            return None;
        }
        let mut val = 0u32;
        for b in 0..cs as usize {
            let byte = data[(*bit_pos + b) >> 3];
            val |= u32::from((byte >> ((*bit_pos + b) & 7)) & 1) << b;
        }
        *bit_pos += cs as usize;
        Some(val as u16)
    };

    let mut out = Vec::with_capacity(expected);
    let mut prev: Option<Vec<u8>> = None;
    while out.len() < expected {
        let Some(code) = read_code(&mut bit_pos, code_size) else {
            break;
        };
        if code == clear {
            dict.truncate(usize::from(eoi) + 1);
            code_size = u32::from(min_code_size) + 1;
            prev = None;
            continue;
        }
        if code == eoi {
            break;
        }
        let entry = if usize::from(code) < dict.len() {
            dict[usize::from(code)].clone()
        } else if usize::from(code) == dict.len() {
            let Some(mut p) = prev.clone() else {
                return Err("GIF LZW invalid initial code".into());
            };
            p.push(p[0]);
            p
        } else {
            return Err("GIF LZW code out of range".into());
        };
        out.extend_from_slice(&entry);
        if let Some(mut p) = prev {
            if dict.len() < 4096 {
                p.push(entry[0]);
                dict.push(p);
                if dict.len() == (1usize << code_size) && code_size < 12 {
                    code_size += 1;
                }
            }
        }
        prev = Some(entry);
    }
    out.resize(expected, 0);
    Ok(out)
}

/// Pure-Rust baseline DCT JPEG (SOF0, DQT, DHT, DRI, SOS) decoder supporting
/// grayscale and 4:4:4 / 4:2:2 / 4:2:0 / 4:4:0 YCbCr to BGRA.
fn decode_baseline_jpeg_to_bgra(bytes: &[u8]) -> R<(u32, u32, Vec<u8>)> {
    const ZIGZAG: [usize; 64] = [
         0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
        12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    ];
    #[derive(Clone, Default)]
    struct JpegHuff {
        counts: [u8; 16],
        syms: Vec<u8>,
        max_code: [i32; 16],
        val_offset: [i32; 16],
    }
    impl JpegHuff {
        fn build(counts: [u8; 16], syms: Vec<u8>) -> Self {
            let mut h = Self {
                counts,
                syms,
                max_code: [-1; 16],
                val_offset: [0; 16],
            };
            let mut code = 0i32;
            let mut k = 0i32;
            for i in 0..16 {
                let c = i32::from(counts[i]);
                if c > 0 {
                    h.val_offset[i] = k - code;
                    code += c;
                    h.max_code[i] = code - 1;
                    k += c;
                }
                code <<= 1;
            }
            h
        }
    }
    #[derive(Clone, Copy, Default)]
    struct Comp {
        id: u8,
        hs: usize,
        vs: usize,
        qt: usize,
        dc_t: usize,
        ac_t: usize,
        dc_pred: i32,
    }

    let mut qtables = [[1u16; 64]; 4];
    let mut dc_huff: [Option<JpegHuff>; 4] = Default::default();
    let mut ac_huff: [Option<JpegHuff>; 4] = Default::default();
    let mut width = 0usize;
    let mut height = 0usize;
    let mut comps: Vec<Comp> = Vec::new();
    let mut restart_interval = 0usize;
    let mut pos = 2usize;
    let mut sos_start = None;

    while pos + 2 <= bytes.len() {
        if bytes[pos] != 0xFF {
            pos += 1;
            continue;
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;
        if marker == 0xD9 {
            break;
        }
        if (0xD0..=0xD8).contains(&marker) {
            continue;
        }
        if pos + 2 > bytes.len() {
            break;
        }
        let seg_len = usize::from(u16::from_be_bytes([bytes[pos], bytes[pos + 1]]));
        if seg_len < 2 || pos + seg_len > bytes.len() {
            return Err("JPEG segment truncated".into());
        }
        let seg = &bytes[pos + 2..pos + seg_len];
        pos += seg_len;
        match marker {
            0xDB => {
                let mut qpos = 0usize;
                while qpos < seg.len() {
                    let info = seg[qpos];
                    qpos += 1;
                    let prec = info >> 4;
                    let id = usize::from(info & 0x0F);
                    if id >= 4 {
                        return Err("JPEG invalid DQT id".into());
                    }
                    if prec == 0 {
                        if qpos + 64 > seg.len() {
                            return Err("JPEG DQT truncated".into());
                        }
                        for i in 0..64 {
                            qtables[id][ZIGZAG[i]] = u16::from(seg[qpos + i]);
                        }
                        qpos += 64;
                    } else {
                        if qpos + 128 > seg.len() {
                            return Err("JPEG 16-bit DQT truncated".into());
                        }
                        for i in 0..64 {
                            qtables[id][ZIGZAG[i]] =
                                u16::from_be_bytes([seg[qpos + i * 2], seg[qpos + i * 2 + 1]]);
                        }
                        qpos += 128;
                    }
                }
            }
            0xC4 => {
                let mut hpos = 0usize;
                while hpos < seg.len() {
                    let info = seg[hpos];
                    hpos += 1;
                    let class = info >> 4;
                    let id = usize::from(info & 0x0F);
                    if id >= 4 || hpos + 16 > seg.len() {
                        return Err("JPEG DHT invalid".into());
                    }
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&seg[hpos..hpos + 16]);
                    hpos += 16;
                    let total: usize = counts.iter().map(|&c| usize::from(c)).sum();
                    if hpos + total > seg.len() {
                        return Err("JPEG DHT symbols truncated".into());
                    }
                    let syms = seg[hpos..hpos + total].to_vec();
                    hpos += total;
                    let table = JpegHuff::build(counts, syms);
                    if class == 0 {
                        dc_huff[id] = Some(table);
                    } else {
                        ac_huff[id] = Some(table);
                    }
                }
            }
            0xDD if seg.len() >= 2 => {
                restart_interval = usize::from(u16::from_be_bytes([seg[0], seg[1]]));
            }
            0xC0 | 0xC1 if seg.len() >= 6 => {
                let prec = seg[0];
                if prec != 8 {
                    return Err("JPEG only 8-bit baseline precision is supported".into());
                }
                height = usize::from(u16::from_be_bytes([seg[1], seg[2]]));
                width = usize::from(u16::from_be_bytes([seg[3], seg[4]]));
                let nc = usize::from(seg[5]);
                if nc != 1 && nc != 3 {
                    return Err("JPEG supports 1-component grayscale or 3-component YCbCr".into());
                }
                if seg.len() < 6 + nc * 3 {
                    return Err("JPEG SOF0 component table truncated".into());
                }
                comps.clear();
                for c in 0..nc {
                    let off = 6 + c * 3;
                    comps.push(Comp {
                        id: seg[off],
                        hs: usize::from(seg[off + 1] >> 4).max(1),
                        vs: usize::from(seg[off + 1] & 0x0F).max(1),
                        qt: usize::from(seg[off + 2]).min(3),
                        ..Comp::default()
                    });
                }
            }
            0xC2 => return Err("Progressive JPEG (SOF2) is not supported; use baseline JPEG".into()),
            0xDA if seg.len() >= 1 => {
                let ns = usize::from(seg[0]);
                if seg.len() < 1 + ns * 2 {
                    return Err("JPEG SOS truncated".into());
                }
                for c in 0..ns {
                    let cid = seg[1 + c * 2];
                    let td_ta = seg[2 + c * 2];
                    if let Some(comp) = comps.iter_mut().find(|x| x.id == cid) {
                        comp.dc_t = usize::from(td_ta >> 4).min(3);
                        comp.ac_t = usize::from(td_ta & 0x0F).min(3);
                    }
                }
                sos_start = Some(pos);
                break;
            }
            _ => {}
        }
    }

    let scan_off = sos_start.ok_or("JPEG missing SOS scan data")?;
    if width == 0 || height == 0 || comps.is_empty() {
        return Err("JPEG missing SOF0 dimensions".into());
    }

    struct JpegBits<'a> {
        data: &'a [u8],
        pos: usize,
        buf: u32,
        bits: u32,
    }
    impl<'a> JpegBits<'a> {
        fn new(data: &'a [u8]) -> Self {
            Self { data, pos: 0, buf: 0, bits: 0 }
        }
        fn fill(&mut self) {
            while self.bits <= 24 && self.pos < self.data.len() {
                let b = self.data[self.pos];
                self.pos += 1;
                if b == 0xFF {
                    if let Some(&next) = self.data.get(self.pos) {
                        if next == 0x00 {
                            self.pos += 1;
                        } else {
                            // Hit marker (RST or EOI): pad zeros and stop before marker
                            self.pos -= 1;
                            self.buf <<= 8;
                            self.bits += 8;
                            continue;
                        }
                    }
                }
                self.buf = (self.buf << 8) | u32::from(b);
                self.bits += 8;
            }
        }
        fn read_bit(&mut self) -> u32 {
            if self.bits == 0 {
                self.fill();
                if self.bits == 0 {
                    return 0;
                }
            }
            self.bits -= 1;
            (self.buf >> self.bits) & 1
        }
        fn read_bits(&mut self, n: u32) -> i32 {
            if n == 0 {
                return 0;
            }
            if self.bits < n {
                self.fill();
            }
            let avail = self.bits.min(n);
            let mut v = 0u32;
            if avail > 0 {
                self.bits -= avail;
                v = (self.buf >> self.bits) & ((1u32 << avail) - 1);
            }
            if avail < n {
                v <<= n - avail;
            }
            v as i32
        }
        fn decode_huff(&mut self, h: &JpegHuff) -> R<u8> {
            let mut code = 0i32;
            for len in 0..16 {
                code = (code << 1) | self.read_bit() as i32;
                if code <= h.max_code[len] {
                    let idx = (code + h.val_offset[len]) as usize;
                    return h.syms.get(idx).copied().ok_or_else(|| "JPEG Huffman lookup out of bounds".into());
                }
            }
            Err("JPEG invalid Huffman code".into())
        }
        fn align_restart(&mut self) {
            self.buf = 0;
            self.bits = 0;
            if self.pos + 1 < self.data.len()
                && self.data[self.pos] == 0xFF
                && (0xD0..=0xD7).contains(&self.data[self.pos + 1])
            {
                self.pos += 2;
            }
        }
    }

    let extend_sign = |val: i32, bits: u32| -> i32 {
        if bits == 0 {
            0
        } else if val < (1 << (bits - 1)) {
            val - ((1 << bits) - 1)
        } else {
            val
        }
    };

    // Exact 8x8 separable IDCT (IEEE 1180 cosine matrix).
    let mut cos_tbl = [[0.0f32; 8]; 8];
    for u in 0..8 {
        let alpha = if u == 0 { 0.707_106_77_f32 } else { 1.0f32 };
        for x in 0..8 {
            cos_tbl[u][x] = alpha
                * 0.5
                * (((2 * x + 1) * u) as f32 * std::f32::consts::PI / 16.0).cos();
        }
    }
    let idct_8x8 = |block: &[i32; 64]| -> [u8; 64] {
        let mut tmp = [0.0f32; 64];
        for y in 0..8 {
            for x in 0..8 {
                let mut s = 0.0f32;
                for u in 0..8 {
                    s += block[y * 8 + u] as f32 * cos_tbl[u][x];
                }
                tmp[y * 8 + x] = s;
            }
        }
        let mut out = [0u8; 64];
        for y in 0..8 {
            for x in 0..8 {
                let mut s = 0.0f32;
                for v in 0..8 {
                    s += tmp[v * 8 + x] * cos_tbl[v][y];
                }
                out[y * 8 + x] = (s + 128.5).clamp(0.0, 255.0) as u8;
            }
        }
        out
    };

    let h_max = comps.iter().map(|c| c.hs).max().unwrap_or(1);
    let v_max = comps.iter().map(|c| c.vs).max().unwrap_or(1);
    let mcu_w = h_max * 8;
    let mcu_h = v_max * 8;
    let mcu_cols = width.div_ceil(mcu_w);
    let mcu_rows = height.div_ceil(mcu_h);

    let mut planes: Vec<(usize, usize, Vec<u8>)> = comps
        .iter()
        .map(|c| {
            let pw = mcu_cols * c.hs * 8;
            let ph = mcu_rows * c.vs * 8;
            (pw, ph, vec![128u8; pw * ph])
        })
        .collect();

    let mut br = JpegBits::new(&bytes[scan_off..]);
    let mut mcu_done = 0usize;
    for my in 0..mcu_rows {
        for mx in 0..mcu_cols {
            if restart_interval > 0 && mcu_done > 0 && mcu_done % restart_interval == 0 {
                br.align_restart();
                for comp in &mut comps {
                    comp.dc_pred = 0;
                }
            }
            for (ci, comp) in comps.iter_mut().enumerate() {
                let dch = dc_huff[comp.dc_t]
                    .as_ref()
                    .ok_or("JPEG missing DC Huffman table")?;
                let ach = ac_huff[comp.ac_t]
                    .as_ref()
                    .ok_or("JPEG missing AC Huffman table")?;
                let qt = &qtables[comp.qt];
                let (pw, _, ref mut pbuf) = planes[ci];
                for vy in 0..comp.vs {
                    for hx in 0..comp.hs {
                        let mut block = [0i32; 64];
                        let dc_cat = u32::from(br.decode_huff(dch)? & 0x0F);
                        let dc_diff = extend_sign(br.read_bits(dc_cat), dc_cat);
                        comp.dc_pred += dc_diff;
                        block[0] = comp.dc_pred * i32::from(qt[0]);

                        let mut k = 1usize;
                        while k < 64 {
                            let rs = br.decode_huff(ach)?;
                            if rs == 0 {
                                break;
                            }
                            let run = usize::from(rs >> 4);
                            let cat = u32::from(rs & 0x0F);
                            k += run;
                            if k >= 64 {
                                break;
                            }
                            let val = extend_sign(br.read_bits(cat), cat);
                            let idx = ZIGZAG[k];
                            block[idx] = val * i32::from(qt[idx]);
                            k += 1;
                        }
                        let pixels = idct_8x8(&block);
                        let bx = (mx * comp.hs + hx) * 8;
                        let by = (my * comp.vs + vy) * 8;
                        for py in 0..8 {
                            let dst = (by + py) * pw + bx;
                            pbuf[dst..dst + 8].copy_from_slice(&pixels[py * 8..py * 8 + 8]);
                        }
                    }
                }
            }
            mcu_done += 1;
        }
    }

    let mut bgra = vec![0u8; width * height * 4];
    if comps.len() == 1 {
        let (pw, _, ref ybuf) = planes[0];
        for y in 0..height {
            for x in 0..width {
                let g = ybuf[y * pw + x];
                let di = (y * width + x) * 4;
                bgra[di..di + 4].copy_from_slice(&[g, g, g, 255]);
            }
        }
    } else {
        let (yw, _, ref yp) = planes[0];
        let (cw, _, ref cbp) = planes[1];
        let (rw, _, ref crp) = planes[2];
        let c1_hs = comps[1].hs;
        let c1_vs = comps[1].vs;
        let c2_hs = comps[2].hs;
        let c2_vs = comps[2].vs;
        for y in 0..height {
            let cy1 = (y * c1_vs) / v_max;
            let cy2 = (y * c2_vs) / v_max;
            for x in 0..width {
                let cx1 = (x * c1_hs) / h_max;
                let cx2 = (x * c2_hs) / h_max;
                let yy = f32::from(yp[y * yw + x]);
                let cb = f32::from(cbp[cy1 * cw + cx1]) - 128.0;
                let cr = f32::from(crp[cy2 * rw + cx2]) - 128.0;
                let r = (yy + 1.402 * cr).round().clamp(0.0, 255.0) as u8;
                let g = (yy - 0.344_136 * cb - 0.714_136 * cr)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                let b = (yy + 1.772 * cb).round().clamp(0.0, 255.0) as u8;
                let di = (y * width + x) * 4;
                bgra[di] = b;
                bgra[di + 1] = g;
                bgra[di + 2] = r;
                bgra[di + 3] = 255;
            }
        }
    }
    Ok((width as u32, height as u32, bgra))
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
        if self.frames.is_empty()
            || (self.reload_on_change && self.current_stamp() != self.last_stamp)
        {
            self.load_now()?;
        }
        if self.frames.is_empty() {
            return Ok(None);
        }
        if self.frames.len() > 1 {
            let cur_delay = self.frames[self.anim_index].delay_ms.max(20);
            if self.anim_elapsed_ms >= cur_delay {
                self.anim_elapsed_ms = 0;
                self.anim_index = (self.anim_index + 1) % self.frames.len();
            }
            self.anim_elapsed_ms = self.anim_elapsed_ms.saturating_add(33);
        }
        let mut frame = self.frames[self.anim_index].frame.clone();
        frame.pts_ms = self.pts_ms;
        self.pts_ms = self.pts_ms.saturating_add(33);
        Ok(Some(frame))
    }
}

/// 5x7 crisp monochrome bitmap glyph rows (top to bottom, 5 LSB bits, bit 4 = left).
pub(crate) fn glyph_5x7(ch: char) -> [u8; 7] {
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

/// Target for a pure-Rust HTML/CSS/SVG/Canvas/JS browser source (`SourceKind::Browser`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BrowserTarget {
    Url(String),
    File(PathBuf),
    InlineHtml(String),
}

/// Resolve a relative or absolute asset reference (`href`/`src`) against an
/// HTTP/HTTPS `base_url` for remote browser dependencies (stylesheets, scripts,
/// images).
pub(crate) fn resolve_browser_url(base_url: &str, href: &str) -> Option<String> {
    let trimmed = href.trim();
    if trimmed.is_empty()
        || trimmed.starts_with("data:")
        || trimmed.starts_with("javascript:")
        || trimmed.starts_with('#')
    {
        return None;
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Some(trimmed.to_owned());
    }
    let base = base_url.trim();
    let (scheme, rest) = if let Some(r) = base.strip_prefix("https://") {
        ("https", r)
    } else if let Some(r) = base.strip_prefix("http://") {
        ("http", r)
    } else {
        return None;
    };
    if let Some(after_slashes) = trimmed.strip_prefix("//") {
        return Some(format!("{scheme}://{after_slashes}"));
    }
    let (authority, base_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if trimmed.starts_with('/') {
        return Some(format!("{scheme}://{authority}{trimmed}"));
    }
    let base_no_query = base_path.split(['?', '#']).next().unwrap_or("/");
    let dir = match base_no_query.rfind('/') {
        Some(idx) => &base_no_query[..=idx],
        None => "/",
    };
    let (rel_path, suffix) = match trimmed.find(['?', '#']) {
        Some(idx) => (&trimmed[..idx], &trimmed[idx..]),
        None => (trimmed, ""),
    };
    let mut segments: Vec<&str> = Vec::new();
    for seg in dir.split('/').chain(rel_path.split('/')) {
        match seg {
            "" | "." => {}
            ".." => {
                segments.pop();
            }
            other => segments.push(other),
        }
    }
    Some(format!("{scheme}://{authority}/{}{suffix}", segments.join("/")))
}

fn decode_http_chunked(body: &[u8], max_bytes: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < body.len() && out.len() < max_bytes {
        let Some(crlf) = body[pos..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_line = std::str::from_utf8(&body[pos..pos + crlf]).unwrap_or("");
        let hex = size_line.split(';').next().unwrap_or("").trim();
        let Ok(chunk_len) = usize::from_str_radix(hex, 16) else {
            break;
        };
        pos += crlf + 2;
        if chunk_len == 0 {
            break;
        }
        let end = (pos + chunk_len).min(body.len());
        let take = (end - pos).min(max_bytes - out.len());
        out.extend_from_slice(&body[pos..pos + take]);
        pos = end;
        if body.get(pos..pos + 2) == Some(b"\r\n") {
            pos += 2;
        }
    }
    out
}

pub(crate) fn fetch_browser_url_bytes(
    url: &str,
    timeout: Duration,
    max_bytes: usize,
) -> R<Vec<u8>> {
    let cap = max_bytes.max(1);
    let _fetch_budget = StudioBudgetGuard::reserve("browser_http", cap as u64)?;
    let mut current = url.trim().to_owned();
    for _redirect in 0..4 {
        if let Some(rest) = current.strip_prefix("https://") {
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
                max_reply: cap,
            };
            let resp = disc_os_ffi::tls_http::send(&req)?;
            if matches!(resp.code, 301 | 302 | 303 | 307 | 308) {
                if let Some((_, loc)) = resp
                    .headers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case("location"))
                {
                    if let Some(next) = resolve_browser_url(&current, loc) {
                        current = next;
                        continue;
                    }
                }
            }
            if resp.code < 200 || resp.code >= 300 {
                return Err(format!("browser source HTTP {} for '{current}'", resp.code));
            }
            return Ok(resp.body);
        }
        let rest = current
            .strip_prefix("http://")
            .ok_or_else(|| format!("browser source unsupported URL '{current}'"))?;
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
            .map_err(|e| format!("browser source connect '{current}': {e}"))?;
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));
        let req = format!(
            "GET {path_and_query} HTTP/1.1\r\nHost: {authority}\r\nConnection: close\r\nAccept: */*\r\n\r\n"
        );
        stream
            .write_all(req.as_bytes())
            .map_err(|e| format!("browser source request '{current}': {e}"))?;
        let mut raw = Vec::new();
        let mut buf = [0u8; 4096];
        let header_slack = 16 * 1024;
        let max_total = cap.saturating_add(header_slack);
        while raw.len() < max_total {
            match stream.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    let take = n.min(max_total - raw.len());
                    raw.extend_from_slice(&buf[..take]);
                }
                Err(_) => break,
            }
        }
        let (head_bytes, body) = match raw.windows(4).position(|w| w == b"\r\n\r\n") {
            Some(p) => (&raw[..p], &raw[p + 4..]),
            None => (&[][..], &raw[..]),
        };
        let head = String::from_utf8_lossy(head_bytes);
        let status_code = head
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse::<u16>().ok())
            .unwrap_or(200);
        if matches!(status_code, 301 | 302 | 303 | 307 | 308) {
            let loc = head.lines().skip(1).find_map(|line| {
                let (k, v) = line.split_once(':')?;
                k.trim().eq_ignore_ascii_case("location").then(|| v.trim())
            });
            if let Some(loc) = loc {
                if let Some(next) = resolve_browser_url(&current, loc) {
                    current = next;
                    continue;
                }
            }
        }
        if !(200..300).contains(&status_code) {
            return Err(format!("browser source HTTP {status_code} for '{current}'"));
        }
        let is_chunked = head.lines().skip(1).any(|line| {
            line.split_once(':').is_some_and(|(k, v)| {
                k.trim().eq_ignore_ascii_case("transfer-encoding")
                    && v.to_ascii_lowercase().contains("chunked")
            })
        });
        let payload = if is_chunked {
            decode_http_chunked(body, cap)
        } else {
            body[..body.len().min(cap)].to_vec()
        };
        return Ok(payload);
    }
    Err(format!("browser source exceeded redirect limit for '{url}'"))
}

fn fetch_browser_url(url: &str, timeout: Duration) -> R<String> {
    const MAX_BROWSER_HTTP_BYTES: usize = 2 * 1024 * 1024;
    let bytes = fetch_browser_url_bytes(url, timeout, MAX_BROWSER_HTTP_BYTES)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// Pure-Rust HTML5 / CSS / SVG / Canvas / JS overlay & live web widget source
/// (`SourceKind::Browser`). Renders full DOM trees, CSS cascade/flexbox/gradients/
/// rounded borders/shadows, inline `<svg>`, `<canvas>`, `<img>`, and live
/// scripted `requestAnimationFrame`/`setInterval` animations directly into an
/// R16-budgeted BGRA framebuffer with zero external browser or WebView runtime.
pub struct BrowserFrameSource {
    pub target: BrowserTarget,
    pub width: u32,
    pub height: u32,
    pub custom_css: Option<String>,
    pub refresh_interval: Duration,
    last_fetch: Option<Instant>,
    last_file_stamp: Option<(u64, Option<SystemTime>)>,
    document: Option<BrowserDocument>,
    framebuffer: Vec<u8>,
    budget: StudioBudgetGuard,
    pts_ms: u64,
}

impl BrowserFrameSource {
    pub fn new(target: BrowserTarget, width: u32, height: u32) -> Self {
        let w = width.max(2);
        let h = height.max(2);
        let budget = StudioBudgetGuard::reserve("browser", 0).unwrap_or(StudioBudgetGuard {
            name: String::new(),
            bytes: 0,
        });
        Self {
            target,
            width: w,
            height: h,
            custom_css: None,
            refresh_interval: Duration::from_secs(2),
            last_fetch: None,
            last_file_stamp: None,
            document: None,
            framebuffer: Vec::new(),
            budget,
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
        self.document = None;
        self
    }

    pub fn has_live_animation(&self) -> bool {
        self.document
            .as_ref()
            .is_some_and(BrowserDocument::has_live_timers)
    }

    fn load_html_if_needed(&mut self) -> R<Option<(String, Option<PathBuf>, Option<String>)>> {
        match &self.target {
            BrowserTarget::InlineHtml(html) => {
                if self.document.is_some() {
                    Ok(None)
                } else {
                    Ok(Some((html.clone(), None, None)))
                }
            }
            BrowserTarget::File(path) => {
                let meta = fs::metadata(path)
                    .map_err(|e| format!("browser source file '{}': {e}", path.display()))?;
                let stamp = Some((meta.len(), meta.modified().ok()));
                if self.document.is_some() && stamp == self.last_file_stamp {
                    return Ok(None);
                }
                let _file_budget = StudioBudgetGuard::reserve("browser_html", meta.len())?;
                let html = fs::read_to_string(path)
                    .map_err(|e| format!("browser source file '{}': {e}", path.display()))?;
                self.last_file_stamp = stamp;
                Ok(Some((html, path.parent().map(Path::to_path_buf), None)))
            }
            BrowserTarget::Url(url) => {
                if self.document.is_some()
                    && self
                        .last_fetch
                        .is_some_and(|t| t.elapsed() < self.refresh_interval)
                {
                    return Ok(None);
                }
                let html = fetch_browser_url(url, Duration::from_secs(3))?;
                self.last_fetch = Some(Instant::now());
                Ok(Some((html, None, Some(url.clone()))))
            }
        }
    }
}

impl FrameSource for BrowserFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        let fb_bytes = u64::from(self.width)
            .checked_mul(u64::from(self.height))
            .and_then(|px| px.checked_mul(4))
            .ok_or("browser viewport dimensions overflow")?;
        self.budget.resize(fb_bytes)?;
        if self.framebuffer.len() != fb_bytes as usize {
            self.framebuffer.resize(fb_bytes as usize, 0);
        }

        if let Some((html, base_dir, base_url)) = self.load_html_if_needed()? {
            let doc = BrowserDocument::parse_with_base(
                &html,
                self.custom_css.as_deref(),
                base_dir.as_deref(),
                base_url.as_deref(),
            )?;
            self.document = Some(doc);
        }

        let Some(doc) = self.document.as_mut() else {
            return Ok(None);
        };
        if doc.has_live_timers() {
            let _ = doc.tick(self.pts_ms);
        }
        if doc.is_dirty() {
            doc.render_into(self.width, self.height, &mut self.framebuffer)?;
        }
        let frame = Frame::from_bgra(self.width, self.height, self.pts_ms, self.framebuffer.clone())?;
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
    /// Capture the window belonging to a matching executable / process name.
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

/// Tunable direct game-capture options (hook-free, anti-cheat compatible).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GameCaptureOptions {
    pub capture_cursor: bool,
    pub allow_transparency: bool,
    pub border_required: bool,
    pub force_scaling: Option<(u32, u32)>,
    pub limit_framerate: Option<u32>,
    pub anti_cheat_hookless: bool,
}

impl Default for GameCaptureOptions {
    fn default() -> Self {
        Self {
            capture_cursor: true,
            allow_transparency: false,
            border_required: false,
            force_scaling: None,
            limit_framerate: None,
            anti_cheat_hookless: true,
        }
    }
}

/// Resolved direct GPU capture target for [`GameCaptureSource`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResolvedGameTarget {
    /// Direct window GPU surface capture (`WGC` window session by `HWND`).
    Window(WindowInfo),
    /// Direct fullscreen display GPU capture (`DXGI` output duplication / `WGC` display).
    Display { index: usize, rect: CaptureRect },
}

impl ResolvedGameTarget {
    pub fn rect(&self) -> CaptureRect {
        match self {
            ResolvedGameTarget::Window(w) => w.bounds.even(),
            ResolvedGameTarget::Display { rect, .. } => rect.even(),
        }
    }
}

/// Resolve a direct game capture target against enumerated windows, monitors,
/// live foreground `(title, process)` info, and a PID->executable-name resolver.
pub fn resolve_game_capture_target_with_pids<F>(
    mode: &GameCaptureMode,
    windows: &[WindowInfo],
    monitors: &[MonitorInfo],
    active_window: Option<(&str, &str)>,
    mut pid_exe: F,
) -> R<ResolvedGameTarget>
where
    F: FnMut(u32) -> Option<String>,
{
    let strip_exe = |s: &str| -> String {
        let lower = s.trim().to_ascii_lowercase();
        lower.strip_suffix(".exe").unwrap_or(&lower).to_owned()
    };

    let find_window_by_title_or_id = |needle: &str| -> Option<WindowInfo> {
        let trimmed = needle.trim();
        let stem_lower = strip_exe(trimmed);
        let lower = trimmed.to_ascii_lowercase();
        let parsed_id = trimmed
            .strip_prefix("0x")
            .or_else(|| trimmed.strip_prefix("0X"))
            .and_then(|h| u64::from_str_radix(h, 16).ok())
            .or_else(|| trimmed.parse::<u64>().ok());
        windows
            .iter()
            .find(|w| w.bounds.even().width >= 2 && w.bounds.even().height >= 2 && parsed_id.is_some_and(|id| w.id == id))
            .or_else(|| {
                windows.iter().find(|w| {
                    w.bounds.even().width >= 2
                        && w.bounds.even().height >= 2
                        && w.title.eq_ignore_ascii_case(trimmed)
                })
            })
            .or_else(|| {
                windows.iter().find(|w| {
                    let tl = w.title.to_ascii_lowercase();
                    w.bounds.even().width >= 2
                        && w.bounds.even().height >= 2
                        && ((!lower.is_empty() && tl.contains(&lower))
                            || (!stem_lower.is_empty() && tl.contains(&stem_lower)))
                })
            })
            .cloned()
    };

    match mode {
        GameCaptureMode::SpecificWindow(target) => find_window_by_title_or_id(target)
            .map(ResolvedGameTarget::Window)
            .ok_or_else(|| format!("game capture target window '{target}' is unavailable")),
        GameCaptureMode::ExecutableName(exe) => {
            let want_full = exe.trim().to_ascii_lowercase();
            let want_stem = strip_exe(exe);
            // Primary: match actual OS executable name resolved from each window's PID.
            for w in windows {
                let r = w.bounds.even();
                if r.width < 2 || r.height < 2 {
                    continue;
                }
                if let Some(proc_name) = pid_exe(w.pid) {
                    let p_full = proc_name.trim().to_ascii_lowercase();
                    let p_stem = strip_exe(&proc_name);
                    if (!want_full.is_empty() && p_full == want_full)
                        || (!want_stem.is_empty() && p_stem == want_stem)
                    {
                        return Ok(ResolvedGameTarget::Window(w.clone()));
                    }
                }
            }
            // Secondary fallback: match window title when PID query is unavailable or synthetic.
            find_window_by_title_or_id(exe)
                .map(ResolvedGameTarget::Window)
                .ok_or_else(|| format!("game capture executable '{exe}' has no visible window"))
        }
        GameCaptureMode::AnyFullscreen => {
            // Prefer any enumerated window covering >= 95% of a monitor (borderless or fullscreen game).
            for w in windows {
                let wr = w.bounds.even();
                if wr.width < 2 || wr.height < 2 {
                    continue;
                }
                let w_area = u64::from(wr.width) * u64::from(wr.height);
                for m in monitors {
                    let m_area =
                        u64::from(m.bounds.width.max(1)) * u64::from(m.bounds.height.max(1));
                    let same_origin =
                        (wr.x - m.bounds.x).abs() <= 16 && (wr.y - m.bounds.y).abs() <= 16;
                    if same_origin && w_area * 100 >= m_area * 95 {
                        return Ok(ResolvedGameTarget::Window(w.clone()));
                    }
                }
            }
            // Next prefer the active foreground window (`active_window_info()` returns `(title, process)`).
            if let Some((atitle, aproc)) = active_window {
                if !atitle.is_empty() {
                    if let Some(w) = windows
                        .iter()
                        .find(|w| w.title.eq_ignore_ascii_case(atitle))
                    {
                        let r = w.bounds.even();
                        if r.width >= 2 && r.height >= 2 {
                            return Ok(ResolvedGameTarget::Window(w.clone()));
                        }
                    }
                }
                if !aproc.is_empty() {
                    let ap_stem = strip_exe(aproc);
                    for w in windows {
                        let r = w.bounds.even();
                        if r.width < 2 || r.height < 2 {
                            continue;
                        }
                        if let Some(p) = pid_exe(w.pid) {
                            if strip_exe(&p) == ap_stem {
                                return Ok(ResolvedGameTarget::Window(w.clone()));
                            }
                        }
                    }
                }
            }
            // Fall back to direct fullscreen display capture on the primary monitor.
            let mon = monitors
                .iter()
                .find(|m| m.primary)
                .or_else(|| monitors.first())
                .ok_or("game capture found no fullscreen window or display")?;
            let r = mon.bounds.even();
            if r.width < 2 || r.height < 2 {
                return Err("game capture display region is too small".into());
            }
            Ok(ResolvedGameTarget::Display {
                index: mon.index,
                rect: r,
            })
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
    resolve_game_capture_target_with_pids(
        mode,
        windows,
        monitors,
        active_window,
        devices::process_name_for_pid,
    )
    .map(|t| t.rect())
}

fn scale_bgra_nearest(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
    let swu = sw.max(1) as usize;
    let shu = sh.max(1) as usize;
    let dwu = dw.max(2) as usize;
    let dhu = dh.max(2) as usize;
    let mut out = vec![0u8; dwu * dhu * 4];
    for y in 0..dhu {
        let sy = (y * shu) / dhu;
        for x in 0..dwu {
            let sx = (x * swu) / dwu;
            let si = (sy * swu + sx) * 4;
            let di = (y * dwu + x) * 4;
            out[di..di + 4].copy_from_slice(&src[si..si + 4]);
        }
    }
    out
}

/// Direct GPU hook-free game capture source (`SourceKind::GameCapture`):
/// - On Windows, binds directly to the target game window's GPU surface via
///   Windows Graphics Capture (`WGC`, preserving transparency and unobstructed
///   capture without DLL injection) or directly to the fullscreen monitor's
///   `IDXGIOutputDuplication` surface, with R16 shared memory budgeting.
/// - Exposes a clean mock seam for deterministic headless testing.
pub struct GameCaptureSource {
    pub mode: GameCaptureMode,
    pub options: GameCaptureOptions,
    clock: Arc<AtomicU64>,
    current_target: Option<ResolvedGameTarget>,
    #[cfg(windows)]
    direct_gpu: Option<disc_os_ffi::capture_win::DirectGameCaptureSession>,
    fallback_region: Option<Box<dyn FrameSource>>,
    mock_backend: Option<Box<dyn FrameSource>>,
    bgra_buf: Vec<u8>,
    last_frame: Option<Frame>,
    frame_policy: Option<Arc<crate::private_data_redaction::Policy>>,
    last_emit: Option<Instant>,
    budget: StudioBudgetGuard,
}

impl GameCaptureSource {
    pub fn from_spec_id(id: &str, clock: Arc<AtomicU64>) -> Self {
        Self::with_options(
            GameCaptureMode::parse_spec_id(id),
            GameCaptureOptions::default(),
            clock,
        )
    }

    pub fn with_options(
        mode: GameCaptureMode,
        options: GameCaptureOptions,
        clock: Arc<AtomicU64>,
    ) -> Self {
        let budget = StudioBudgetGuard::reserve("game_capture", 0).unwrap_or(StudioBudgetGuard {
            name: String::new(),
            bytes: 0,
        });
        Self {
            mode,
            options,
            clock,
            current_target: None,
            #[cfg(windows)]
            direct_gpu: None,
            fallback_region: None,
            mock_backend: None,
            bgra_buf: Vec::new(),
            last_frame: None,
            frame_policy: None,
            last_emit: None,
            budget,
        }
    }

    pub fn with_mock_backend(mode: GameCaptureMode, backend: Box<dyn FrameSource>) -> Self {
        let mut src = Self::with_options(
            mode,
            GameCaptureOptions::default(),
            Arc::new(AtomicU64::new(0)),
        );
        src.mock_backend = Some(backend);
        src
    }

    /// Report the active capture backend path (`"wgc_window"`, `"wgc_display"`,
    /// `"dxgi_duplication"`, `"mock"`, `"region_fallback"`, or `"idle"`).
    pub fn capture_method(&self) -> &'static str {
        if self.mock_backend.is_some() {
            return "mock";
        }
        #[cfg(windows)]
        if let Some(ref gpu) = self.direct_gpu {
            return gpu.capture_method();
        }
        if self.fallback_region.is_some() {
            return "region_fallback";
        }
        "idle"
    }

    fn ensure_live_backend(&mut self) -> R<()> {
        let windows = devices::enumerate_windows();
        let monitors = devices::enumerate_monitors();
        let active = devices::active_window_info();
        let active_ref = active
            .as_ref()
            .map(|(title, proc_name)| (title.as_str(), proc_name.as_str()));
        let target = resolve_game_capture_target_with_pids(
            &self.mode,
            &windows,
            &monitors,
            active_ref,
            devices::process_name_for_pid,
        )?;
        let same_target = match (&self.current_target, &target) {
            (Some(ResolvedGameTarget::Window(a)), ResolvedGameTarget::Window(b)) => a.id == b.id,
            (
                Some(ResolvedGameTarget::Display { index: a, .. }),
                ResolvedGameTarget::Display { index: b, .. },
            ) => a == b,
            _ => false,
        };
        if same_target {
            #[cfg(windows)]
            if self.direct_gpu.is_some() {
                return Ok(());
            }
            if self.fallback_region.is_some() {
                return Ok(());
            }
        }

        self.current_target = Some(target.clone());
        self.fallback_region = None;

        #[cfg(windows)]
        {
            self.direct_gpu = None;
            let opened = match &target {
                ResolvedGameTarget::Window(w) => {
                    disc_os_ffi::capture_win::DirectGameCaptureSession::open_window(
                        w.id as isize,
                        self.options.capture_cursor,
                        self.options.border_required,
                    )
                }
                ResolvedGameTarget::Display { index, .. } => {
                    disc_os_ffi::capture_win::DirectGameCaptureSession::open_display(
                        *index,
                        self.options.capture_cursor,
                        self.options.border_required,
                    )
                }
            };
            if let Ok(session) = opened {
                self.direct_gpu = Some(session);
                return Ok(());
            }
        }

        // Non-Windows or headless fallback when direct GPU session cannot open.
        let rect = target.rect();
        self.fallback_region = Some(Box::new(DisplaySource::new(rect, self.clock.clone())));
        Ok(())
    }

    fn post_process_frame(&mut self, w: u32, h: u32, mut bgra: Vec<u8>, pts_ms: u64) -> R<Frame> {
        if let Some(policy) = self.frame_policy.as_ref().filter(|p| p.enabled) {
            let mut original = Frame::from_bgra(w, h, pts_ms, bgra)?;
            match &self.current_target {
                Some(ResolvedGameTarget::Window(window)) => {
                    policy.layer(&mut original, &window.id.to_string())?;
                }
                None => {
                    if let GameCaptureMode::SpecificWindow(id) = &self.mode {
                        policy.layer(&mut original, id)?;
                    }
                }
                Some(ResolvedGameTarget::Display { .. }) => {}
            }
            if self.options.force_scaling.is_some() {
                policy.source_text(&mut original)?;
            }
            bgra = original.bgra;
        }
        if !self.options.allow_transparency {
            for px in bgra.chunks_exact_mut(4) {
                px[3] = 255;
            }
        }
        let (out_w, out_h, out_bgra) = if let Some((sw, sh)) = self.options.force_scaling {
            let ew = sw.max(2) & !1;
            let eh = sh.max(2) & !1;
            if ew != w || eh != h {
                let scaled = scale_bgra_nearest(&bgra, w, h, ew, eh);
                (ew, eh, scaled)
            } else {
                (w, h, bgra)
            }
        } else {
            (w, h, bgra)
        };
        let frame = Frame::from_bgra(out_w, out_h, pts_ms, out_bgra)?;
        self.last_frame = Some(frame.clone());
        self.last_emit = Some(Instant::now());
        Ok(frame)
    }
}

impl FrameSource for GameCaptureSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        let policy = crate::private_data_redaction::live()?;
        if self.frame_policy.as_ref().is_none_or(|old| !Arc::ptr_eq(old, &policy)) {
            self.last_frame = None;
            self.last_emit = None;
            self.frame_policy = Some(policy.clone());
        }
        if let Some(limit_fps) = self.options.limit_framerate {
            if limit_fps > 0 {
                let min_gap = Duration::from_millis((1000 / u64::from(limit_fps)).max(1));
                if let Some(last_t) = self.last_emit {
                    if last_t.elapsed() < min_gap {
                        return Ok(self.last_frame.clone());
                    }
                }
            }
        }

        if let Some(mock) = self.mock_backend.as_mut() {
            let Some(frame) = mock.read_frame()? else {
                return Ok(None);
            };
            let need = u64::from(frame.width) * u64::from(frame.height) * 4;
            self.budget.resize(need)?;
            return self
                .post_process_frame(frame.width, frame.height, frame.bgra, frame.pts_ms)
                .map(Some);
        }

        self.ensure_live_backend()?;

        #[cfg(windows)]
        if let Some(ref mut gpu) = self.direct_gpu {
            let positions = policy.observe();
            let (ew, eh) = gpu.dimensions();
            if ew >= 2 && eh >= 2 {
                self.budget.resize(u64::from(ew) * u64::from(eh) * 4)?;
            }
            match gpu.acquire_bgra(16, &mut self.bgra_buf) {
                Ok(Some((w, h))) => {
                    let bytes = u64::from(w) * u64::from(h) * 4;
                    self.budget.resize(bytes)?;
                    let pts_ms = self.clock.load(Ordering::Relaxed);
                    let mut frame = Frame::from_bgra(w, h, pts_ms, self.bgra_buf[..bytes as usize].to_vec())?;
                    let target = self.current_target.as_ref().ok_or("No capture target")?;
                    if let ResolvedGameTarget::Display { rect, .. } = target {
                        policy.desktop(&mut frame, *rect, None, &positions, &policy.observe())?;
                    }
                    return self.post_process_frame(w, h, frame.bgra, pts_ms).map(Some);
                }
                Ok(None) => return Ok(self.last_frame.clone()),
                Err(_) => {
                    // Surface lost or window closed: reset handle so next tick re-acquires.
                    self.direct_gpu = None;
                    self.current_target = None;
                    return Ok(self.last_frame.clone());
                }
            }
        }

        let Some(fallback) = self.fallback_region.as_mut() else {
            return Ok(None);
        };
        let Some(frame) = fallback.read_frame()? else {
            return Ok(None);
        };
        let need = u64::from(frame.width) * u64::from(frame.height) * 4;
        self.budget.resize(need)?;
        self.post_process_frame(frame.width, frame.height, frame.bgra, frame.pts_ms)
            .map(Some)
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
        // Every source is wrapped so it can carry a delay and a scroll: the
        // wrappers hold nothing back and move nothing until they are given a
        // delay or a scroll. The scroll wrapper is the outermost, so a source
        // that is held back and scrolled scrolls the picture it holds, last.
        self.sources.insert(
            id.into(),
            Box::new(ScrollingFrameSource::new(Box::new(DelayedFrameSource::new(
                source,
            )))),
        );
    }

    pub fn register_srt(&mut self, id: &str, source: SrtStreamSource) {
        self.register(id, Box::new(SrtFrameSource::new(source)));
    }

    pub fn register_rist(&mut self, id: &str, source: RistStreamSource) {
        self.register(id, Box::new(RistFrameSource::new(source)));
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

    /// Register an Image / Image Slideshow scene source (PNG/BMP/PPM/TGA/GIF).
    pub fn register_image(&mut self, id: &str, spec: &str) -> R<()> {
        match super::scene_sources::ImageFrameSource::open_spec(spec) {
            Ok(source) => {
                self.register(id, Box::new(source));
                Ok(())
            }
            Err(spec_err) => {
                let path = Path::new(spec.strip_prefix("image:").unwrap_or(spec).trim());
                match ImageFrameSource::open(path) {
                    Ok(source) => {
                        self.register(id, Box::new(source));
                        Ok(())
                    }
                    Err(_) => Err(spec_err),
                }
            }
        }
    }

    /// Register a pre-constructed static or file-watched image source (`SourceKind::Image`).
    pub fn register_image_source(&mut self, id: &str, source: ImageFrameSource) {
        self.register(id, Box::new(source));
    }

    /// Register a pure-Rust Text / File-Backed Text overlay scene source.
    pub fn register_text(&mut self, id: &str, spec: &str, width: u32, height: u32) {
        let source = super::scene_sources::TextFrameSource::from_spec(spec, width, height);
        self.register(id, Box::new(source));
    }

    /// Register a pre-constructed pure-Rust text overlay source (`SourceKind::Text`).
    pub fn register_text_source(&mut self, id: &str, source: TextFrameSource) {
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
        let source = super::scene_sources::BrowserFrameSource::open_spec(spec, width, height, stop)?;
        self.register(id, Box::new(source));
        Ok(())
    }

    /// Register a pre-constructed pure-Rust HTML/CSS overlay or web widget source (`SourceKind::Browser`).
    pub fn register_browser_source(&mut self, id: &str, source: BrowserFrameSource) {
        self.register(id, Box::new(source));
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

    /// Register a pre-constructed hook-free game capture source (`SourceKind::GameCapture`).
    pub fn register_game_capture_source(&mut self, id: &str, source: GameCaptureSource) {
        self.register(id, Box::new(source));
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

    /// Give a source's picture a scroll.
    ///
    /// The scroll takes effect on the source's next picture, so a capture
    /// that is running picks the change up without being restarted.
    pub fn set_scroll(&mut self, id: &str, spec: &ScrollSpec) -> bool {
        match self.sources.get_mut(id) {
            Some(source) => source.set_scroll(spec),
            None => false,
        }
    }

    /// Take one source's picture back to its start, keeping its scroll.
    pub fn reset_scroll(&mut self, id: &str) -> bool {
        match self.sources.get_mut(id) {
            Some(source) => source.reset_scroll(),
            None => false,
        }
    }

    /// Take every source's picture back to its start, keeping their scrolls.
    pub fn reset_all_scroll(&mut self) {
        for source in self.sources.values_mut() {
            source.reset_scroll();
        }
    }

    /// What every source's scroll is doing right now.
    pub fn scroll_reports(&self) -> Vec<ScrollReport> {
        let mut reports = Vec::new();
        for (id, source) in &self.sources {
            if let Some(report) = source.scroll_report(id) {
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
        let source = registry.get_mut("camera:0").expect("the source is registered");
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
        let source = registry.get_mut("camera:0").expect("the source is registered");
        assert!(source.read_frame_at(40).unwrap().is_none());
        // It is due once the clock reaches it.
        let source = registry.get_mut("camera:0").expect("the source is registered");
        assert_eq!(
            source.read_frame_at(100).unwrap().unwrap().pixel(0, 0),
            [255, 0, 0, 255]
        );
        // The next picture follows one delay behind.
        let source = registry.get_mut("camera:0").expect("the source is registered");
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
        let source = registry.get_mut("screen:0").expect("the source is registered");
        assert_eq!(
            source.read_frame_at(0).unwrap().unwrap().pixel(0, 0),
            [255, 0, 0, 255]
        );
        // The delayed source holds its picture back.
        let source = registry.get_mut("camera:0").expect("the source is registered");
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
        let source = registry.get_mut("color:blue").expect("color source registered");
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
    fn source_kind_names_round_trip() {        for kind in [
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
            r#"<body style="background-color:#102030;color:#ffffff"><h1>SCORE 42</h1><p>ROUND 2</p></body>"#,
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

        // Live JS + CSS flexbox + SVG animation via BrowserFrameSource
        let mut browser_anim = BrowserFrameSource::from_spec_id(
            r##"<div style="display:flex;padding:8px;background:linear-gradient(90deg,#112233,#335577)"><svg width="24" height="24"><circle cx="12" cy="12" r="10" fill="#ff0000"/></svg><div id="t" style="color:#ffffff">0</div></div><script>let n=0; setInterval(() => { n += 1; document.getElementById("t").textContent = "TICK " + n; }, 30);</script>"##,
            240,
            64,
        )
        .unwrap();
        let f_anim0 = browser_anim.read_frame().unwrap().unwrap();
        assert!(browser_anim.has_live_animation());
        let f_anim1 = browser_anim.read_frame().unwrap().unwrap();
        assert_ne!(f_anim0.bgra, f_anim1.bgra, "JS setInterval must animate BrowserFrameSource");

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
        assert_eq!(game_src.capture_method(), "mock");
        let gframe = game_src.read_frame().unwrap().unwrap();
        assert_eq!(gframe.pixel(4, 4), [20, 140, 220, 255]);

        // Verify real PID-based executable matching (even when title does NOT contain the exe name!)
        let resolved_pid = resolve_game_capture_target_with_pids(
            &GameCaptureMode::parse_spec_id("exe:ArenaClient.exe"),
            &windows,
            &monitors,
            None,
            |pid| (pid == 202).then(|| "ArenaClient.exe".to_owned()),
        )
        .expect("PID executable match must succeed");
        assert!(matches!(resolved_pid, ResolvedGameTarget::Window(w) if w.id == 2002));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn image_source_supports_tga_animated_gif_slideshow_and_r16_memory_budget() {
        let dir = std::env::temp_dir().join(format!(
            "disc-studio-img-formats-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 1. 2x2 32-bit top-down TGA with alpha transparency.
        let tga_path = dir.join("overlay.tga");
        let mut tga = vec![0u8; 18];
        tga[2] = 2; // uncompressed true-color
        tga[12..14].copy_from_slice(&2u16.to_le_bytes());
        tga[14..16].copy_from_slice(&2u16.to_le_bytes());
        tga[16] = 32;
        tga[17] = 0x28; // top-down + 8 alpha bits
        for _ in 0..4 {
            tga.extend_from_slice(&[200, 100, 50, 180]); // BGRA
        }
        fs::write(&tga_path, &tga).unwrap();
        let mut tga_src = ImageFrameSource::open(&tga_path).expect("open TGA");
        let tga_f = tga_src.read_frame().unwrap().unwrap();
        assert_eq!((tga_f.width, tga_f.height), (2, 2));
        assert_eq!(tga_f.pixel(0, 0), [200, 100, 50, 180]);

        // 2. Animated 2-frame 2x2 GIF89a (frame 0 = red, frame 1 = blue).
        let gif_path = dir.join("anim.gif");
        let mut gif = Vec::new();
        gif.extend_from_slice(b"GIF89a");
        gif.extend_from_slice(&2u16.to_le_bytes());
        gif.extend_from_slice(&2u16.to_le_bytes());
        gif.push(0x80); // GCT present, 2 colors (size=2^(0+1))
        gif.push(0); // bg
        gif.push(0); // aspect
        gif.extend_from_slice(&[255, 0, 0]); // color 0: red
        gif.extend_from_slice(&[0, 0, 255]); // color 1: blue
        // Frame 0: GCE (delay 20ms) + Image Descriptor + LZW min=2: clear(4), 0,0,0,0(4b), eoi(5,4b)
        gif.extend_from_slice(&[0x21, 0xF9, 0x04, 0x00, 0x02, 0x00, 0x00, 0x00]);
        gif.extend_from_slice(&[0x2C, 0, 0, 0, 0, 2, 0, 2, 0, 0x00, 0x02, 0x03, 0x04, 0x00, 0x05, 0x00]);
        // Frame 1: GCE (delay 20ms) + Image Descriptor + LZW min=2: clear(4), 1,1,1,1(4b), eoi(5,4b)
        gif.extend_from_slice(&[0x21, 0xF9, 0x04, 0x00, 0x02, 0x00, 0x00, 0x00]);
        gif.extend_from_slice(&[0x2C, 0, 0, 0, 0, 2, 0, 2, 0, 0x00, 0x02, 0x03, 0x4C, 0x12, 0x05, 0x00]);
        gif.push(0x3B);
        fs::write(&gif_path, &gif).unwrap();
        let mut gif_src = ImageFrameSource::open(&gif_path).expect("open animated GIF");
        assert_eq!(gif_src.frame_count(), 2);
        let gf0 = gif_src.read_frame().unwrap().unwrap();
        assert_eq!(gf0.pixel(0, 0), [0, 0, 255, 255]); // red in BGRA
        let gf1 = gif_src.read_frame().unwrap().unwrap();
        assert_eq!(gf1.pixel(0, 0), [255, 0, 0, 255]); // blue in BGRA

        // 3. ImageSlideshowSource advances across slides.
        let mut show = ImageSlideshowSource::from_paths(vec![tga_path.clone(), gif_path.clone()], 100, true)
            .expect("create slideshow");
        assert_eq!(show.current_slide_index(), 0);
        for _ in 0..5 {
            let _ = show.read_frame().unwrap().unwrap();
        }
        assert_eq!(show.current_slide_index(), 1);

        // 4. R16 shared memory budget refuses oversized header BEFORE full decode.
        let huge_ppm = dir.join("huge_header.ppm");
        fs::write(&huge_ppm, b"P6\n1000000 1000000\n255\n").unwrap();
        let err = ImageFrameSource::open(&huge_ppm)
            .err()
            .expect("oversized image header must be rejected by R16 budget");
        assert!(
            err.contains("R16 memory budget") || err.contains("overflow"),
            "unexpected oversized error: {err}"
        );

        let _ = fs::remove_dir_all(&dir);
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
    fn browser_url_source_fetches_and_renders_remote_css_script_and_image() {
        use std::net::TcpListener;

        // Build a valid 4x4 bright-green 24-bit BMP image payload.
        let mut bmp = vec![0u8; 54 + 4 * 12];
        bmp[0..2].copy_from_slice(b"BM");
        let file_size = bmp.len() as u32;
        bmp[2..6].copy_from_slice(&file_size.to_le_bytes());
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&4i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&4i32.to_le_bytes());
        bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        for px in bmp[54..].chunks_exact_mut(3) {
            px[0] = 0;   // B
            px[1] = 240; // G
            px[2] = 0;   // R
        }

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let port = listener.local_addr().unwrap().port();
        let bmp_bytes = bmp.clone();
        let server = std::thread::spawn(move || {
            // Serve 4 sequential requests: /page/index.html, /assets/theme.css, /assets/app.js, /img/badge.bmp.
            for _ in 0..4 {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let mut req_buf = [0u8; 2048];
                let n = stream.read(&mut req_buf).unwrap_or(0);
                let req_str = String::from_utf8_lossy(&req_buf[..n]);
                let path = req_str
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("/");
                let (ct, body): (&str, Vec<u8>) = match path {
                    "/page/index.html" => (
                        "text/html",
                        b"<html><head><link rel=\"stylesheet\" href=\"../assets/theme.css\"></head><body><div id=\"banner\" class=\"themed\">init</div><img src=\"/img/badge.bmp\" width=\"16\" height=\"16\"><script src=\"../assets/app.js\"></script></body></html>".to_vec(),
                    ),
                    "/assets/theme.css" => (
                        "text/css",
                        b"body { margin: 0; background: #102030; } .themed { width: 64px; height: 24px; background: #cc2244; color: #ffffff; }".to_vec(),
                    ),
                    "/assets/app.js" => (
                        "application/javascript",
                        b"document.getElementById('banner').textContent = 'LIVE REMOTE';".to_vec(),
                    ),
                    "/img/badge.bmp" => ("image/bmp", bmp_bytes.clone()),
                    _ => ("text/plain", b"not found".to_vec()),
                };
                let header = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(header.as_bytes());
                let _ = stream.write_all(&body);
            }
        });

        let url = format!("http://127.0.0.1:{port}/page/index.html");
        let mut src = BrowserFrameSource::from_spec_id(&url, 64, 48).expect("url source");
        let frame = src
            .read_frame()
            .expect("render remote url")
            .expect("frame produced");
        server.join().expect("server thread");

        // Verify remote CSS background (#cc2244 => BGRA [0x44, 0x22, 0xcc, 0xff]) painted in the banner region.
        let banner_px = frame.pixel(2, 2);
        assert!(
            banner_px[2] > 180 && banner_px[0] < 100 && banner_px[1] < 80,
            "remote stylesheet failed to paint banner: got BGRA {banner_px:?}"
        );
        // Verify remote JS updated DOM text content.
        let doc = src.document.as_ref().expect("document loaded");
        let banner_text: String = doc
            .nodes
            .iter()
            .filter_map(|n| match &n.kind {
                super::super::browser_engine::NodeKind::Text(t) => Some(t.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            banner_text.contains("LIVE REMOTE"),
            "remote script did not mutate DOM text: {banner_text:?}"
        );
        // Verify remote <img> painted bright green pixels below the 24px banner.
        let mut saw_green_img = false;
        for y in 24..44 {
            for x in 0..20 {
                let px = frame.pixel(x, y);
                if px[1] > 200 && px[0] < 40 && px[2] < 40 {
                    saw_green_img = true;
                }
            }
        }
        assert!(saw_green_img, "remote <img> asset did not render into framebuffer");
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
        assert!(frame.pixel(32, 32)[0] > 140, "decoded bright gray BGRA pixel");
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
fn page_fixture_budget() -> crate::memory_budget::LocalBudgetGuard {
    use crate::memory_budget::{enter_local_config, BudgetConfig, ResourceMode};
    // These tiny local pages exercise scheduler behavior. Use the same
    // zero-byte reserve as the MP4 reader fixtures, retaining Standard
    // capacity accounting and actual allocation errors.
    let mut config = BudgetConfig::new(ResourceMode::Standard);
    config.reserve = Some(0);
    enter_local_config(config)
}

#[test]
fn page_refresh_and_nested_jobs_inherit_only_the_request_budget() {
    use crate::memory_budget::local_config;
    use crate::web_page::scheduler::{run_batch, submit_background};

    let before = local_config();
    let guard = page_fixture_budget();
    let expected = local_config();
    let jobs = ["stylesheet", "image", "frame"];
    let observed = submit_background(None, move || {
        (
            local_config(),
            run_batch(None, jobs.to_vec(), |_| local_config()),
        )
    });
    drop(guard);
    assert_eq!(local_config(), before);
    // Use the Standard page fetch deadline (10,000 ms).
    let timeout = Duration::from_millis(crate::web_page::DEFAULT_FETCH_TIMEOUT_MS);
    let (page, resources) = observed.recv_timeout(timeout).unwrap();
    assert_eq!(page, expected);
    assert_eq!(resources, vec![expected; jobs.len()]);
    let next = submit_background(None, local_config);
    assert_eq!(next.recv_timeout(timeout).unwrap(), before);
}

#[cfg(test)]
#[test]
fn web_page_refresh_survives_failure_and_recovers() {
    let _budget = page_fixture_budget();
    let path = std::env::temp_dir().join(format!("page-refresh-{}.html",std::process::id()));
    let write = |color: &str| std::fs::write(&path, format!("<body style='background:{color}'></body>")).unwrap();
    write("red");
    let clock = Arc::new(AtomicU64::new(0));
    let mut source = WebPageFrameSource::open(WebPageRequest {
        url:path.display().to_string(), width:8, height:8, refresh_ms:1, ..Default::default()
    },clock.clone()).unwrap();
    let first = source.picture.clone();
    for (color,changed) in [("",false),("blue",true)] {
        if changed { write(color); } else { std::fs::write(&path,b"broken").unwrap(); }
        source.rendered_at = Instant::now() - Duration::from_secs(1);
        clock.store(42,Ordering::Relaxed);
        let frame = source.read_frame().unwrap().unwrap();
        assert_eq!(frame.pts_ms,42);
        assert_eq!(frame.bgra,first.bgra);
        assert!(source.pending.is_some());
        let start = Instant::now();
        while source.pending.is_some() {
            assert!(start.elapsed() < Duration::from_secs(10));
            thread::sleep(Duration::from_millis(1));
            source.read_frame().unwrap();
        }
        assert_eq!(source.picture.bgra != first.bgra,changed);
    }
    let _ = std::fs::remove_file(&path);
}

#[cfg(test)]
#[test]
fn web_page_fps_controls_studio_refresh_cadence() {
    let _budget = page_fixture_budget();
    let path = std::env::temp_dir().join(format!(
        "page-fps-cadence-{}.html",
        std::process::id()
    ));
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

// Reading an idle source can start its next refresh. Poll only the requests
// submitted for this round, even when an earlier result is already stale.
#[cfg(test)]
fn poll_refresh_round(sources: &mut [WebPageFrameSource]) -> bool {
    for source in sources.iter_mut().filter(|s| s.pending.is_some()) {
        source.read_frame().unwrap();
    }
    sources.iter().any(|s| s.pending.is_some())
}

#[test]
fn multiple_web_page_sources_share_scheduler_instead_of_spawning_per_source() {
    // The spawn counter covers every page in the process. Keep all eight
    // sources concurrent on one scheduler without counting unrelated pages.
    super::with_private_process(check_shared_page_scheduler);
}

#[cfg(test)]
fn check_shared_page_scheduler() {
    let _budget = page_fixture_budget();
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
    while poll_refresh_round(&mut sources) {
        assert!(Instant::now() < deadline, "scheduled refreshes timed out");
        thread::sleep(Duration::from_millis(2));
    }

    // Deterministically simulate a poll delayed beyond the source cadence.
    for source in &mut sources {
        source.rendered_at = stale;
    }
    assert!(!poll_refresh_round(&mut sources));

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
    let _budget = page_fixture_budget();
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
    std::fs::write(dir.join("child.css"), "html, body { margin: 0; background: #ffff00; }").unwrap();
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
            format!("@import \"imported.css\"; html, body {{ background: #{r:02x}{g:02x}{b:02x}; }}"),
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
        while poll_refresh_round(&mut sources) {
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
