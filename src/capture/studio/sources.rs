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
    mpsc::{self, Receiver, TryRecvError},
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
use crate::web_page::{PageAudio, WebPageRequest};
use std::time::{Duration, Instant};

/// The kinds of input a Studio scene layer can name (full OBS Studio source
/// parity — browser view included — plus broadcast SDI, SRT, Network, and WHEP
/// inputs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind {
    /// A monitor region grab (Display Capture).
    Screen,
    /// One top-level window (Window Capture).
    Window,
    /// Dedicated fullscreen/application game capture.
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
    /// A static image overlay source.
    Image,
    /// A timed image slideshow source.
    ImageSlideshow,
    /// A native vector/bitmap text overlay source.
    Text,
    /// A nested scene rendered as a source layer (OBS Scene-as-Source).
    NestedScene,
    /// A logical group of child sources sharing transform, visibility, and filters.
    Group,
    /// An SDI input, key or fill included.
    Sdi,
    /// A static colour: the backdrop behind every layer.
    Color,
    /// A live encoded feed received through the protected transport.
    Srt,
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
            SourceKind::GameCapture => "game",
            SourceKind::Camera => "camera",
            SourceKind::Microphone => "microphone",
            SourceKind::AudioInput => "audio_input",
            SourceKind::AudioOutput => "audio_output",
            SourceKind::ApplicationAudio => "app_audio",
            SourceKind::MediaFile => "media",
            SourceKind::Image => "image",
            SourceKind::ImageSlideshow => "slideshow",
            SourceKind::Text => "text",
            SourceKind::NestedScene => "scene",
            SourceKind::Group => "group",
            SourceKind::Sdi => "sdi",
            SourceKind::Color => "color",
            SourceKind::Srt => "srt",
            SourceKind::NetworkStream => "network_stream",
            SourceKind::WhepStream => "whep_stream",
            SourceKind::WebPage => "web_page",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "screen" | "display" => SourceKind::Screen,
            "window" => SourceKind::Window,
            "game" | "game_capture" => SourceKind::GameCapture,
            "camera" | "video_capture" => SourceKind::Camera,
            "microphone" => SourceKind::Microphone,
            "audio_input" => SourceKind::AudioInput,
            "audio_output" => SourceKind::AudioOutput,
            "app_audio" | "application_audio" => SourceKind::ApplicationAudio,
            "media" => SourceKind::MediaFile,
            "image" => SourceKind::Image,
            "slideshow" | "image_slideshow" => SourceKind::ImageSlideshow,
            "text" => SourceKind::Text,
            "scene" | "nested_scene" => SourceKind::NestedScene,
            "group" => SourceKind::Group,
            "sdi" => SourceKind::Sdi,
            "color" => SourceKind::Color,
            "srt" => SourceKind::Srt,
            "network_stream" => SourceKind::NetworkStream,
            "whep_stream" => SourceKind::WhepStream,
            "web_page" | "web-page" | "webpage" | "browser" => SourceKind::WebPage,
            _ => return None,
        })
    }

    pub const ALL: [SourceKind; 20] = [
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
        SourceKind::NestedScene,
        SourceKind::Group,
        SourceKind::Sdi,
        SourceKind::Color,
        SourceKind::Srt,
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

/// Fold one page's sound to the stereo 48 kHz PCM the studio mixer carries:
/// a page's sound must never stall the mix on a rate the studio does not hold.
fn stereo_48k_pcm(audio: &PageAudio) -> Vec<i16> {
    let channels = audio.channels;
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
    renderer: Arc<dyn Fn(&WebPageRequest, u64, bool) -> R<(Frame, Option<Vec<i16>>)> + Send + Sync>,
    audio: Option<Vec<i16>>,
    audio_origin: u64,
    audio_at: u64,
}

impl WebPageFrameSource {
    /// Draw the page the request names and take up the frame source.
    pub fn open(request: WebPageRequest, clock: Arc<AtomicU64>) -> R<Self> {
        Self::open_with_renderer(request, clock, Arc::new(|request, pts, refresh| {
            let page = crate::web_page::render(request)?;
            if refresh && (page.document.pictures.iter().any(|picture| !picture.decoded)
                || page.document.media.iter().any(|media| !media.decoded)
                || page.warnings.iter().any(|warning| warning.contains("stylesheet") && warning.contains("not read"))) {
                return Err("web page refresh has an unreadable resource".into());
            }
            let picture = Frame::from_bgra(page.width, page.height, pts, page.bgra)?;
            Ok((picture, page.audio.as_ref().map(stereo_48k_pcm)))
        }))
    }

    fn open_with_renderer(
        request: WebPageRequest,
        clock: Arc<AtomicU64>,
        renderer: Arc<dyn Fn(&WebPageRequest, u64, bool) -> R<(Frame, Option<Vec<i16>>)> + Send + Sync>,
    ) -> R<Self> {
        // Initial open must still surface a bad URL or invalid document to the caller.
        let initial_pts = clock.load(Ordering::Relaxed);
        let (picture, audio) = renderer(&request, initial_pts, false)?;
        Ok(Self {
            request,
            clock,
            picture,
            rendered_at: Instant::now(),
            pending: None,
            renderer,
            audio,
            audio_origin: initial_pts,
            audio_at: initial_pts,
        })
    }

    fn accept_refresh(&mut self, picture: Frame, next: Option<Vec<i16>>) {
        self.picture = picture;
        let restart = match (&self.audio, &next) {
            (Some(old), Some(new)) => old != new,
            (None, Some(_)) => true,
            _ => false,
        };
        self.audio = next;
        if restart {
            self.audio_origin = self.clock.load(Ordering::Relaxed);
            self.audio_at = self.audio_origin;
        }
    }

    fn poll_refresh(&mut self, now: Instant) {
        if let Some(receiver) = &self.pending {
            match receiver.try_recv() {
                Ok(Ok((picture, audio))) => {
                    self.accept_refresh(picture, audio);
                    self.pending = None;
                    self.rendered_at = now;
                }
                Ok(Err(_)) | Err(TryRecvError::Disconnected) => {
                    // A transient fetch or decode failure is local to this source.
                    self.pending = None;
                    self.rendered_at = now;
                }
                Err(TryRecvError::Empty) => return,
            }
        }
        if self.request.refresh_ms == 0 || self.pending.is_some()
            || now.saturating_duration_since(self.rendered_at)
                < Duration::from_millis(self.request.refresh_ms)
        {
            return;
        }
        let request = self.request.clone();
        let renderer = self.renderer.clone();
        let pts = self.clock.load(Ordering::Relaxed);
        let (sender, receiver) = mpsc::sync_channel(1);
        if thread::Builder::new().name("web-page-refresh".into()).spawn(move || {
            let _ = sender.send(renderer(&request, pts, true));
        }).is_ok() {
            self.pending = Some(receiver);
            self.rendered_at = now;
        } else {
            self.rendered_at = now;
        }
    }
}

impl FrameSource for WebPageFrameSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        let pts = self.clock.load(Ordering::Relaxed);
        self.poll_refresh(Instant::now());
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
        let start = self.audio_at.saturating_sub(self.audio_origin)
            .saturating_mul(96).min(audio.len() as u64) as usize;
        let end = pts_ms.saturating_sub(self.audio_origin)
            .saturating_mul(96).min(audio.len() as u64) as usize;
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

/// Pure-Rust static image frame source (wraps an owned BGRA frame for OBS Image sources).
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

    fn page_source(refresh_ms: u64) -> WebPageFrameSource {
        let request = WebPageRequest {
            width: 2,
            height: 2,
            refresh_ms,
            ..WebPageRequest::default()
        };
        WebPageFrameSource::open_with_renderer(
            request,
            Arc::new(AtomicU64::new(0)),
            Arc::new(|_, _, _| Ok((Frame::solid([1, 2, 3, 255], 2, 2, 0), None))),
        ).unwrap()
    }

    #[test]
    fn web_page_blocked_refresh_keeps_frame_and_one_worker() {
        let (entered_tx, entered_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel::<()>(1);
        let release_rx = Arc::new(std::sync::Mutex::new(release_rx));
        let calls = Arc::new(AtomicU64::new(0));
        let worker_calls = calls.clone();
        let mut source = WebPageFrameSource::open_with_renderer(
            WebPageRequest { width: 2, height: 2, refresh_ms: 1, ..WebPageRequest::default() },
            Arc::new(AtomicU64::new(0)),
            Arc::new(move |_, _, _| {
                if worker_calls.fetch_add(1, Ordering::Relaxed) > 0 {
                    entered_tx.send(()).unwrap();
                    release_rx.lock().unwrap().recv().unwrap();
                }
                Ok((Frame::solid([1, 2, 3, 255], 2, 2, 0), None))
            }),
        ).unwrap();
        let due = source.rendered_at + Duration::from_millis(1);
        source.poll_refresh(due);
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        for _ in 0..3 {
            assert_eq!(source.read_frame().unwrap().unwrap().pixel(0, 0), [1, 2, 3, 255]);
            source.poll_refresh(due + Duration::from_secs(3600));
        }
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        release_tx.send(()).unwrap();
        // Completion is communicated by the worker's existing channel, not a timer.
        let result = source.pending.take().unwrap().recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(result.is_ok());
    }

    #[test]
    fn web_page_refresh_error_then_recovery_and_disabled_refresh() {
        let mut source = page_source(100_000);
        let base = source.rendered_at;
        let (tx, rx) = mpsc::sync_channel(1);
        source.pending = Some(rx);
        tx.send(Err("temporary fetch error".into())).unwrap();
        source.poll_refresh(base);
        assert_eq!(source.read_frame().unwrap().unwrap().pixel(0, 0), [1, 2, 3, 255]);
        assert!(source.pending.is_none());
        let (tx, rx) = mpsc::sync_channel(1);
        source.pending = Some(rx);
        tx.send(Ok((Frame::solid([4, 5, 6, 255], 2, 2, 0), None))).unwrap();
        source.poll_refresh(base);
        assert_eq!(source.read_frame().unwrap().unwrap().pixel(0, 0), [4, 5, 6, 255]);

        source.audio = Some((0..192).collect());
        let first = source.take_audio(1).unwrap().unwrap();
        assert_eq!(first.samples.len(), 96);
        assert_eq!(first.samples[0], 0);
        let second = source.take_audio(2).unwrap().unwrap();
        assert_eq!(second.samples.len(), 96);
        assert_eq!(second.samples[0], 96);

        source.clock.store(10_000, Ordering::Relaxed);
        source.accept_refresh(Frame::solid([7, 8, 9, 255], 2, 2, 0), Some((200..392).collect()));
        let restarted = source.take_audio(10_001).unwrap().unwrap();
        assert_eq!(restarted.samples.len(), 96);
        assert_eq!(restarted.samples[0], 200);

        let mut disabled = page_source(0);
        disabled.poll_refresh(disabled.rendered_at + Duration::from_secs(86_400));
        assert!(disabled.pending.is_none());
        let mut large = page_source(u64::MAX);
        large.poll_refresh(large.rendered_at + Duration::from_secs(86_400));
        assert!(large.pending.is_none());
    }

    #[test]
    fn web_page_initial_open_error_is_reported() {
        let result = WebPageFrameSource::open_with_renderer(
            WebPageRequest::default(),
            Arc::new(AtomicU64::new(0)),
            Arc::new(|_, _, _| Err("bad document".into())),
        );
        assert!(matches!(result, Err(message) if message == "bad document"));
    }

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
        ] {
            assert_eq!(SourceKind::parse(kind.name()), Some(kind));
        }
        assert_eq!(SourceKind::parse("nonsense"), None);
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
